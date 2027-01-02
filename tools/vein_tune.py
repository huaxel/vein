#!/usr/bin/env python3
"""The tuning-space contract between a Blood GPU kernel and a classical auto-tuner.

blood_gpu/tuning/<kernel>.space.json declares each knob, the tier it binds at,
its discrete domain, the feasibility predicates over knobs and target caps, the
launch-geometry formulas and the resource gate. This tool is the only writer of
kernel knob *values*: 'specialize' regenerates blood_gpu/pure/<kernel>/knobs.blood
from the schema, 'sweep' compiles the feasible configurations, gates them on the
AMDGPU resource metadata that blood_gpu/check_spills already parses, and reports
which knob values the constraints and the hardware actually bound.

Verbs:
  manifest    emit the tuning-space manifest the tuner consumes
  feasible    list the feasible configurations for a target
  validate    check one configuration against the schema predicates
  specialize  write a configuration's knobs into a package copy (or in place)
  sweep       specialize + compile + resource-gate every feasible configuration
  verify      run every feasible variant on a device, bit for bit (--bench also times it)
  lint        fail on hardcoded knob values or a stale knobs file

Exit codes: 0 ok, 1 the requested check failed, 2 usage/schema error, 3 the
target toolchain or device is unavailable (nothing was checked).

The tool never invents tuning values: a sweep reports measured *static*
resources only, because passing metadata does not prove a kernel computes the
right answer. 'verify' is the numeric gate; each target needs its own run, since
the SPIR-V build passing says nothing about the HSACO build.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

TOOL_VERSION = 1
_GATE_SERIAL = itertools.count()
ROOT = Path(__file__).resolve().parent.parent
SPACE_DIR = ROOT / "blood_gpu" / "tuning"


class SpaceError(Exception):
    """A tuning space or configuration that cannot be evaluated."""


class ToolchainError(Exception):
    """The compiler/LLVM toolchain for a target is not available."""


# --------------------------------------------------------------------------
# Safe predicate evaluation
# --------------------------------------------------------------------------

def _log2(value: int) -> int:
    if value <= 0 or (value & (value - 1)) != 0:
        raise SpaceError("log2(%r) is undefined for a non-positive or non-power-of-two value" % (value,))
    return value.bit_length() - 1


def _ceil_div(a: int, b: int) -> int:
    if b == 0:
        raise SpaceError("ceil_div by zero")
    return -((-a) // b)


_ALLOWED_CALLS = {
    "log2": _log2,
    "ceil_div": _ceil_div,
    "min": min,
    "max": max,
    "abs": abs,
}

_CMP_OPS = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
}

_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a // b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.BitAnd: lambda a, b: a & b,
    ast.BitOr: lambda a, b: a | b,
    ast.BitXor: lambda a, b: a ^ b,
    ast.LShift: lambda a, b: a << b,
    ast.RShift: lambda a, b: a >> b,
}


def _eval_node(node: ast.AST, env: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (bool, int)):
            return node.value
        raise SpaceError("only int and bool constants are allowed, got %r" % (node.value,))
    if isinstance(node, ast.Name):
        try:
            return env[node.id]
        except KeyError:
            raise SpaceError("unknown name %r" % (node.id,))
    if isinstance(node, ast.Attribute):
        # Exactly one level, only onto a mapping bound by name: how predicates
        # read target caps (target.max_threads_per_group) without opening up
        # attribute access on arbitrary objects.
        if not isinstance(node.value, ast.Name):
            raise SpaceError("only one level of attribute access is allowed in predicates")
        base = env.get(node.value.id)
        if not isinstance(base, dict):
            raise SpaceError("attribute access on a value that is not a mapping")
        if node.attr not in base:
            raise SpaceError("unknown field %r" % (node.attr,))
        return base[node.attr]
    if isinstance(node, ast.Subscript):
        raise SpaceError("subscripting is not allowed in predicates")
    if isinstance(node, ast.BoolOp):
        values = [_eval_node(v, env) for v in node.values]
        if isinstance(node.op, ast.And):
            return all(bool(v) for v in values)
        return any(bool(v) for v in values)
    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand, env)
        if isinstance(node.op, ast.Not):
            return not bool(operand)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.Invert):
            return ~operand
        raise SpaceError("unsupported unary operator")
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise SpaceError("unsupported binary operator %r" % (type(node.op).__name__,))
        return op(_eval_node(node.left, env), _eval_node(node.right, env))
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env)
        for op_node, comparator in zip(node.ops, node.comparators):
            op = _CMP_OPS.get(type(op_node))
            if op is None:
                raise SpaceError("unsupported comparison operator %r" % (type(op_node).__name__,))
            right = _eval_node(comparator, env)
            if not op(left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        return _eval_node(node.body, env) if _eval_node(node.test, env) else _eval_node(node.orelse, env)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise SpaceError("only named predicate helpers may be called")
        fn = _ALLOWED_CALLS.get(node.func.id)
        if fn is None:
            raise SpaceError("unknown predicate helper %r" % (node.func.id,))
        if node.keywords:
            raise SpaceError("keyword arguments are not allowed in predicates")
        return fn(*[_eval_node(arg, env) for arg in node.args])
    raise SpaceError("unsupported expression node %r" % (type(node).__name__,))


def evaluate(expr: str, env: Mapping[str, Any]) -> Any:
    """Evaluate a schema predicate.

    Reachable: ints, bools, names, arithmetic, comparisons, boolean operators and
    a fixed helper set. No attribute access, subscripts, comprehensions or
    arbitrary calls, so a schema file cannot execute code."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise SpaceError("cannot parse %r: %s" % (expr, exc))
    return _eval_node(tree, env)


# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Knob:
    name: str
    blood: str
    tier: int
    type: str
    domain: Tuple[Any, ...]
    doc: str = ""


@dataclass(frozen=True)
class Derived:
    name: str
    expr: str
    type: str
    blood: Optional[str] = None
    tier: int = 1


@dataclass(frozen=True)
class Space:
    kernel: str
    package: str
    entry: str
    symbol: str
    namespace: str
    knobs_file: str
    default: Mapping[str, Any]
    targets: Mapping[str, Mapping[str, Any]]
    knobs: Tuple[Knob, ...]
    derived: Tuple[Derived, ...]
    constraints: Tuple[Mapping[str, str], ...]
    limits: Mapping[str, Any]
    resource_gate: Mapping[str, Any]
    launch: Mapping[str, Any]
    invariants: Mapping[str, Sequence[str]]
    lint: Mapping[str, Any]
    tier_docs: Mapping[str, str]
    raw: Mapping[str, Any]
    path: Path
    root: Path

    @property
    def package_dir(self) -> Path:
        return self.root / self.package

    def source_files(self) -> List[Path]:
        """Package sources that hold kernel *structure* (the knobs file excluded)."""
        return sorted(p for p in self.package_dir.glob("*.blood") if p.name != self.knobs_file)

    def all_knob_names(self) -> List[str]:
        return [k.name for k in self.knobs]

    def target(self, name: str) -> Mapping[str, Any]:
        try:
            return self.targets[name]
        except KeyError:
            raise SpaceError(
                "unknown target %r (known: %s)" % (name, ", ".join(sorted(self.targets)))
            )

    def env(self, config: Mapping[str, Any], target_name: str) -> Dict[str, Any]:
        target = self.target(target_name)
        env: Dict[str, Any] = {}
        for knob in self.knobs:
            if knob.name not in config:
                raise SpaceError("configuration is missing knob %r" % (knob.name,))
            value = config[knob.name]
            self._check_domain(knob, value)
            env[knob.name] = value
        env["target"] = dict(target)
        env["limit"] = dict(self.limits)
        for d in self.derived:
            try:
                value = evaluate(d.expr, env)
            except SpaceError as exc:
                raise SpaceError("derived %r (%s): %s" % (d.name, d.expr, exc))
            if d.type == "int" and (isinstance(value, bool) or not isinstance(value, int)):
                raise SpaceError("derived %r is not an int: %r" % (d.name, value))
            env[d.name] = value
        return env

    def _check_domain(self, knob: Knob, value: Any) -> None:
        if knob.type == "bool":
            if not isinstance(value, bool):
                raise SpaceError("knob %r expects a bool, got %r" % (knob.name, value))
        elif knob.type == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise SpaceError("knob %r expects an int, got %r" % (knob.name, value))
        else:
            raise SpaceError("knob %r has unsupported type %r" % (knob.name, knob.type))
        if value not in knob.domain:
            raise SpaceError(
                "knob %r value %r is outside its domain %r"
                % (knob.name, value, list(knob.domain))
            )

    def violations(self, config: Mapping[str, Any], target_name: str) -> List[Dict[str, str]]:
        """Every predicate this configuration breaks, with its schema id."""
        out: List[Dict[str, str]] = []
        try:
            env = self.env(config, target_name)
        except SpaceError as exc:
            return [{"constraint": "<domain>", "message": str(exc)}]
        for c in self.constraints:
            try:
                ok = bool(evaluate(c["expr"], env))
            except SpaceError as exc:
                out.append({"constraint": c["id"],
                            "message": "%s (cannot evaluate: %s)" % (c["msg"], exc)})
                continue
            if not ok:
                out.append({"constraint": c["id"], "message": c["msg"]})
        return out

    def feasible(self, target_name: str) -> List[Dict[str, Any]]:
        names = self.all_knob_names()
        out: List[Dict[str, Any]] = []
        for combo in itertools.product(*[k.domain for k in self.knobs]):
            config = dict(zip(names, combo))
            if not self.violations(config, target_name):
                out.append(config)
        return out

    def launch_for(self, config: Mapping[str, Any], target_name: str) -> Dict[str, Any]:
        env = self.env(config, target_name)

        def render(value: Any) -> Any:
            if isinstance(value, int):
                return value
            if isinstance(value, str):
                try:
                    return evaluate(value, env)
                except SpaceError:
                    # Runtime names (m, n, k) stay symbolic, but every tile the
                    # schema already fixed is substituted so the emitted geometry
                    # never implies a hardcoded 16.
                    text = value
                    for name in sorted(env, key=len, reverse=True):
                        bound = env[name]
                        if isinstance(bound, int) and not isinstance(bound, bool):
                            text = re.sub(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])"
                                          % re.escape(name), str(bound), text)
                    return text
            return value

        return {
            "kind": self.launch.get("kind", "dispatch"),
            "local": [render(self.launch["local"].get(axis, 1)) for axis in ("x", "y", "z")],
            "grid": [render(self.launch["grid"].get(axis, 1)) for axis in ("x", "y", "z")],
        }


def load_space(kernel: str, root: Path = ROOT) -> Space:
    path = root / "blood_gpu" / "tuning" / ("%s.space.json" % kernel)
    if not path.is_file():
        raise SpaceError("no tuning space at %s" % path)
    raw = json.loads(path.read_text())
    if raw.get("kernel") != kernel:
        raise SpaceError("%s declares kernel %r, not %r" % (path, raw.get("kernel"), kernel))
    knobs = tuple(
        Knob(name=k["name"], blood=k["blood"], tier=int(k["tier"]), type=k["type"],
             domain=tuple(k["domain"]), doc=k.get("doc", ""))
        for k in raw["knobs"]
    )
    derived = tuple(
        Derived(name=d["name"], expr=d["expr"], type=d.get("type", "int"),
                blood=d.get("blood"), tier=int(d.get("tier", 1)))
        for d in raw.get("derived", [])
    )
    space = Space(
        kernel=kernel,
        package=raw["package"],
        entry=raw["entry"],
        symbol=raw["symbol"],
        namespace=raw["namespace"],
        knobs_file=raw["knobs_file"],
        default=raw["default"],
        targets=raw["targets"],
        knobs=knobs,
        derived=derived,
        constraints=tuple(raw["constraints"]),
        limits=raw.get("limits", {}),
        resource_gate=raw.get("resource_gate", {}),
        launch=raw.get("launch", {}),
        invariants=raw.get("invariants", {}),
        lint=raw.get("lint", {}),
        tier_docs=raw.get("tier_docs", {}),
        raw=raw,
        path=path,
        root=root,
    )
    # A schema whose default is malformed is a schema bug: fail at load rather
    # than halfway through a sweep.
    space.env(space.default, sorted(space.targets)[0])
    return space


# --------------------------------------------------------------------------
# Knob emission
# --------------------------------------------------------------------------

def _blood_literal(kind: str, value: Any) -> str:
    if kind == "bool":
        return "true" if value else "false"
    if kind == "int":
        return str(int(value))
    raise SpaceError("cannot emit a %r knob value" % (kind,))


def _blood_type(kind: str) -> str:
    return "bool" if kind == "bool" else "i32"


def knobs_blood(space: Space, config: Mapping[str, Any]) -> str:
    """The generated knobs.blood for one configuration.

    Values only: the kernel structure references these names, so re-specializing
    a configuration rewrites this file and nothing else."""
    env = space.env(config, sorted(space.targets)[0])
    lines = ["namespace %s;" % space.namespace, ""]
    lines.append("/// GENERATED FILE - do not edit. tools/vein_tune.py specialize rewrites this")
    lines.append("/// from blood_gpu/tuning/%s.space.json; tools/vein_tune.py lint %s"
                 % (space.kernel, space.kernel))
    lines.append("/// fails if it drifts from the schema's default configuration.")
    lines.append("///")
    tiers = sorted({k.tier for k in space.knobs} | {d.tier for d in space.derived if d.blood})
    for tier in tiers:
        doc = space.tier_docs.get(str(tier))
        lines.append("/// %s" % doc if doc else "/// Tier %d:" % tier)
        for knob in space.knobs:
            if knob.tier != tier:
                continue
            if knob.doc:
                lines.append("/// - %s: %s" % (knob.name, knob.doc))
            lines.append("pub const %s: %s = %s" % (
                knob.blood, _blood_type(knob.type), _blood_literal(knob.type, config[knob.name])))
        for d in space.derived:
            if d.tier != tier or not d.blood:
                continue
            lines.append("pub const %s: %s = %s" % (
                d.blood, _blood_type(d.type), _blood_literal(d.type, env[d.name])))
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


_WHEN_KEYS = ("m_min", "m_max", "n_min", "n_max", "k_min", "k_max")


def variant_name(space: Space, config: Mapping[str, Any]) -> str:
    """The hsaco file name of a non-default configuration."""
    parts = ["%s%d" % (knob.name, int(config[knob.name])) for knob in space.knobs]
    return "%s_%s.hsaco" % (space.kernel, "_".join(parts))


def dispatch_entries(space: Space, target_name: Optional[str] = None) -> List[Dict[str, Any]]:
    """The ordered dispatch rules, checked against the schema."""
    dispatch = space.raw.get("dispatch")
    if not dispatch:
        return []
    target_name = target_name or sorted(space.targets)[0]
    rules = dispatch.get("rules") or []
    if not rules:
        raise SpaceError("%s: dispatch has no rules" % space.path)
    out: List[Dict[str, Any]] = []
    for i, rule in enumerate(rules):
        when = rule.get("when") or {}
        unknown = sorted(set(when) - set(_WHEN_KEYS))
        if unknown:
            raise SpaceError("%s: dispatch rule %d has unknown conditions %s"
                             % (space.path, i, ", ".join(unknown)))
        for key, value in when.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SpaceError("%s: dispatch rule %d %s must be a non-negative int"
                                 % (space.path, i, key))
        config = dict(rule.get("config") or {})
        violations = space.violations(config, target_name)
        if violations:
            raise SpaceError("%s: dispatch rule %d uses an infeasible configuration: %s"
                             % (space.path, i, "; ".join(v["message"] for v in violations)))
        env = space.env(config, target_name)
        last = i == len(rules) - 1
        if last and (when or config != dict(space.default)):
            raise SpaceError("%s: the last dispatch rule must be the unbounded default"
                             % space.path)
        if not last and not when:
            raise SpaceError("%s: dispatch rule %d has no conditions, so later rules are dead"
                             % (space.path, i))
        is_default = config == dict(space.default)
        file = "%s.hsaco" % space.kernel if is_default else variant_name(space, config)
        symbol = space.symbol if is_default else "k_%s_kernel" % file[:-len(".hsaco")]
        out.append({
            "file": file,
            "symbol": symbol,
            "config": config,
            "when": when,
            "env": env,
            "default": is_default,
            "why": rule.get("why", ""),
        })
    return out


def dispatch_variants(space: Space, target_name: Optional[str] = None) -> List[Dict[str, Any]]:
    """The non-default configurations the dispatch table can launch, once each."""
    seen: Dict[str, Dict[str, Any]] = {}
    for entry in dispatch_entries(space, target_name):
        if entry["default"] or entry["file"] in seen:
            continue
        seen[entry["file"]] = entry
    return list(seen.values())


def variant_packages(space: Space, target_name: Optional[str] = None) -> List[Dict[str, Any]]:
    """The embeddable packages for the dispatch variants.

    Blood embeds a kernel package by package name, so each variant is a package
    whose name is the variant's hsaco file without the extension. The package is
    a copy of the kernel package with its own generated knobs.blood and a package
    file renamed to match; lint checks every file against the canonical source."""
    out: List[Dict[str, Any]] = []
    for entry in dispatch_variants(space, target_name):
        name = entry["file"][:-len(".hsaco")]
        package = ('Package {\n'
                   '    name: "%s"\n'
                   '    version: "0.1.0"\n'
                   '    entry: "%s.main"\n'
                   '    ffi: Ffi { symbols: ["k_*"] }\n'
                   '}\n' % (name, name))
        files = {"package.blood": package}
        knobs = knobs_blood(space, entry["config"])
        files["knobs.blood"] = knobs.replace("namespace %s;" % space.namespace,
                                             "namespace %s;" % name, 1)
        for src in space.source_files():
            if src.name == "package.blood":
                continue
            text = src.read_text().replace(
                "namespace %s;" % space.namespace, "namespace %s;" % name, 1)
            text = text.replace('@kernel("%s")' % space.symbol,
                                '@kernel("k_%s_kernel")' % name, 1)
            files[src.name] = text
        out.append({
            "name": name,
            "dir": "blood_gpu/tuning/generated/%s" % name,
            "files": files,
            "config": entry["config"],
        })
    return out


def materialize_variants(space: Space, target_name: Optional[str] = None) -> List[Path]:
    """Write the dispatch variant packages under the repository root."""
    written: List[Path] = []
    for pkg in variant_packages(space, target_name):
        pkg_dir = space.root / pkg["dir"]
        pkg_dir.mkdir(parents=True, exist_ok=True)
        for name, text in pkg["files"].items():
            (pkg_dir / name).write_text(text)
        written.append(pkg_dir)
    return written


def dispatch_header(space: Space, target_name: Optional[str] = None) -> str:
    """The C header a host includes to pick a variant and its launch geometry."""
    dispatch = space.raw.get("dispatch")
    if not dispatch:
        raise SpaceError("%s declares no dispatch block" % space.path)
    entries = dispatch_entries(space, target_name)
    guard = "VEIN_BLOOD_%s_DISPATCH_H_" % space.kernel.upper()
    table = dispatch["table"]
    lines = [
        "// GENERATED FILE - do not edit. tools/vein_tune.py dispatch %s" % space.kernel,
        "// writes it from blood_gpu/tuning/%s.space.json; tools/vein_tune.py lint" % space.kernel,
        "// fails if it drifts from the schema.",
        "#ifndef %s" % guard,
        "#define %s" % guard,
        "",
        "namespace vein_blood_%s_dispatch {" % space.kernel,
        "",
        "struct Variant {",
        "  const char* file;",
        "  const char* symbol;",
        "  unsigned tile_m;",
        "  unsigned tile_n;",
        "  unsigned threads;",
        "  int min_m, max_m, min_n, max_n, min_k, max_k;  // -1 = unbounded",
        "};",
        "",
        "// Ordered: the first entry whose bounds contain (m, n, k) and whose file loaded.",
        "static const Variant %s[] = {" % table,
    ]
    for entry in entries:
        when = entry["when"]
        bounds = [when.get("%s_%s" % (axis, side), -1)
                  for axis in ("m", "n", "k") for side in ("min", "max")]
        env = entry["env"]
        lines.append('  {"%s", "%s", %du, %du, %du, %s},' % (
            entry["file"], entry["symbol"], env["tile_m"], env["tile_n"], env["threads"],
            ", ".join(str(b) for b in bounds)))
    lines += [
        "};",
        "static const int %s_count = sizeof(%s) / sizeof(%s[0]);" % (table, table, table),
        "",
        "}  // namespace vein_blood_%s_dispatch" % space.kernel,
        "",
        "#endif  // %s" % guard,
        "",
    ]
    return "\n".join(lines)


def specialize(space: Space, config: Mapping[str, Any], out_dir: Path) -> Path:
    """Copy the package to out_dir and write the configuration's knobs."""
    pkg = out_dir / space.kernel
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)
    for src in sorted(space.package_dir.glob("*.blood")):
        if src.name == space.knobs_file:
            continue
        shutil.copy2(src, pkg / src.name)
    (pkg / space.knobs_file).write_text(knobs_blood(space, config))
    return pkg


# --------------------------------------------------------------------------
# Toolchain discovery
# --------------------------------------------------------------------------

def _which(name: str) -> Optional[str]:
    return shutil.which(name)


def _run(cmd: Sequence[str], *, cwd: Optional[Path] = None, env: Optional[Mapping[str, str]] = None,
         timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(cmd), cwd=str(cwd) if cwd else None, env=dict(env) if env else None,
        capture_output=True, text=True, timeout=timeout,
    )


def _nix_out(*attrs: str) -> List[str]:
    nix = _which("nix")
    if not nix:
        return []
    # A missing package downloads here, which can take minutes.
    slow = threading.Timer(5, lambda: print(
        "vein-tune: waiting for nix to provide %s" % " ".join(attrs), file=sys.stderr, flush=True))
    slow.daemon = True
    slow.start()
    try:
        res = _run([nix, "build", "--no-link", "--print-out-paths", *attrs], timeout=900)
    except (subprocess.SubprocessError, OSError) as exc:
        print("vein-tune: nix build failed: %s" % exc, file=sys.stderr)
        return []
    finally:
        slow.cancel()
    if res.returncode != 0:
        print("vein-tune: nix build failed: %s" % res.stderr.strip()[-400:], file=sys.stderr)
        return []
    return [line.strip() for line in res.stdout.splitlines() if line.strip().startswith("/nix/store")]


def _clang_has_amdgcn(clang: str) -> bool:
    try:
        res = _run([clang, "--print-targets"], timeout=120)
    except (subprocess.SubprocessError, OSError):
        return False
    return res.returncode == 0 and "amdgcn" in res.stdout


@dataclass
class Toolchain:
    blood: str
    target: str
    triple: str
    cpu: Optional[str]
    clang: Optional[str] = None
    lld_dir: Optional[str] = None
    llvm_bin: Optional[str] = None
    spirv_bin: Optional[str] = None

    @property
    def readobj(self) -> str:
        if self.llvm_bin:
            cand = Path(self.llvm_bin) / "llvm-readobj"
            if cand.is_file():
                return str(cand)
        found = _which("llvm-readobj")
        if found:
            return found
        raise ToolchainError("llvm-readobj not found (set VEIN_TUNE_READOBJ)")

    @property
    def spirv_val(self) -> Optional[str]:
        if self.spirv_bin:
            cand = Path(self.spirv_bin) / "spirv-val"
            if cand.is_file():
                return str(cand)
        return _which("spirv-val")

    def signature(self) -> str:
        version = ""
        try:
            version = (_run([self.blood, "--version"], timeout=120).stdout or "").strip()
        except (subprocess.SubprocessError, OSError):
            pass
        # The linker does AMDGPU code generation, so its version changes the kernel.
        # Resolve it: a profile path stays the same when the linker behind it changes.
        linker = os.path.realpath(Path(self.lld_dir) / "ld.lld") if self.lld_dir else None
        return json.dumps(
            [self.target, self.triple, self.cpu, self.clang, linker, self.llvm_bin, version,
             TOOL_VERSION], sort_keys=True)

    def compile_env(self) -> Dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("BLOOD_")}
        path_parts: List[str] = []
        if self.triple.startswith("amdgcn"):
            if not self.clang:
                raise ToolchainError("no clang with the amdgcn target (set VEIN_TUNE_CLANG)")
            env["BLOOD_CC"] = self.clang
            if self.lld_dir:
                path_parts.append(self.lld_dir)
        else:
            if self.clang:
                path_parts.append(str(Path(self.clang).parent))
            if self.llvm_bin:
                path_parts.append(self.llvm_bin)
            if self.spirv_bin:
                path_parts.append(self.spirv_bin)
        path_parts.append(str(Path(self.blood).parent))
        path_parts.append(os.environ.get("PATH", ""))
        env["PATH"] = os.pathsep.join(p for p in path_parts if p)
        return env


def find_blood() -> str:
    for cand in (os.environ.get("VEIN_TUNE_BLOOD"), os.environ.get("BLOOD_PURE")):
        if cand and Path(cand).is_file():
            return cand
    for cand in (Path.home() / ".blood" / "bin" / "blood-pr",
                 Path.home() / ".blood" / "bin" / "blood"):
        if cand.is_file():
            return str(cand)
    found = _which("blood")
    if found:
        return found
    raise ToolchainError("no Blood compiler found (set BLOOD_PURE or VEIN_TUNE_BLOOD)")


_LLD_VERSION_RE = re.compile(r"LLD\s+([0-9]+)\.([0-9]+)")
_CLANG_VERSION_RE = re.compile(r"clang version\s+([0-9]+)\.([0-9]+)")


def _release(binary: str, pattern: "re.Pattern[str]") -> Optional[Tuple[int, int]]:
    try:
        res = _run([binary, "--version"], timeout=120)
    except (subprocess.SubprocessError, OSError):
        return None
    match = pattern.search(res.stdout or "")
    return (int(match.group(1)), int(match.group(2))) if match else None


def _nix_lld_dir(release: Tuple[int, int]) -> Optional[str]:
    """The Nix lld of one LLVM release, as a directory to put on PATH."""
    for out in _nix_out("nixpkgs#llvmPackages_%d.lld^out" % release[0]):
        bin_dir = Path(out) / "bin"
        if (bin_dir / "ld.lld").is_file():
            return str(bin_dir)
    return None


def resolve_lld_dir(clang: str, found: Optional[str]) -> str:
    """The ld.lld directory to link with, kept on the clang's own LLVM release.

    The linker runs AMDGPU code generation, so a pair from two LLVM releases compiles
    the same source to different kernels (measured on gfx1151: 48 VGPRs with 22.1.8 and
    32 with 23.1.7 for one f32gemm configuration). A PATH `clang` and a PATH `ld.lld`
    are resolved separately, so they mix unless this keeps them together. Order:
    VEIN_TUNE_LLD_DIR, an `ld.lld` beside the clang, `ld.lld` on PATH, then the Nix lld
    of the clang's release. VEIN_TUNE_ALLOW_MIXED_LLVM=1 keeps whatever was found."""
    explicit = os.environ.get("VEIN_TUNE_LLD_DIR")
    if explicit:
        return str(Path(explicit).parent if Path(explicit).name == "ld.lld" else explicit)
    want = _release(clang, _CLANG_VERSION_RE)
    candidates: List[str] = []
    given = Path(found) if found else None
    if given is not None and given.name == "ld.lld":
        given = given.parent
    for source in (Path(clang).parent, given):
        if source is not None and (source / "ld.lld").is_file():
            candidates.append(str(source))
    for candidate in candidates:
        got = _release(str(Path(candidate) / "ld.lld"), _LLD_VERSION_RE)
        if want is None or got == want:
            return candidate
    mixed = candidates[0] if candidates else None
    if mixed is not None and os.environ.get("VEIN_TUNE_ALLOW_MIXED_LLVM"):
        return mixed
    if want is not None:
        pinned = _nix_lld_dir(want)
        if pinned:
            return pinned
    if mixed is None:
        raise ToolchainError("ld.lld not found (set VEIN_TUNE_LLD_DIR)")
    got = _release(str(Path(mixed) / "ld.lld"), _LLD_VERSION_RE)
    raise ToolchainError(
        "ld.lld is LLVM %s but clang is LLVM %s; the linker decides the emitted kernel, "
        "so this pairing compiles something the cache entry does not name. Set "
        "VEIN_TUNE_LLD_DIR to a matching lld, remove the PATH clang so the pinned Nix "
        "toolchain is used, or set VEIN_TUNE_ALLOW_MIXED_LLVM=1 to accept it"
        % (".".join(map(str, got)) if got else "of unknown version",
           ".".join(map(str, want))))


def discover_toolchain(space: Space, target_name: str) -> Toolchain:
    target = space.target(target_name)
    tc = Toolchain(blood=find_blood(), target=target_name, triple=target["triple"],
                   cpu=target.get("cpu"))
    if tc.triple.startswith("amdgcn"):
        clang = next((c for c in (os.environ.get("VEIN_TUNE_CLANG"), _which("clang"),
                                  "/opt/rocm/llvm/bin/clang")
                      if c and _clang_has_amdgcn(c)), None)
        if clang is None:
            for out in _nix_out("nixpkgs#llvmPackages_22.clang^out",
                                "nixpkgs#llvmPackages_22.llvm^out",
                                "nixpkgs#llvmPackages_22.lld^out"):
                bin_dir = Path(out) / "bin"
                cand = bin_dir / "clang"
                if clang is None and cand.is_file() and _clang_has_amdgcn(str(cand)):
                    clang = str(cand)
                if (bin_dir / "llvm-readobj").is_file():
                    tc.llvm_bin = str(bin_dir)
                if (bin_dir / "ld.lld").is_file():
                    tc.lld_dir = str(bin_dir)
        if clang is None:
            raise ToolchainError(
                "no clang with the amdgcn target for %s (set VEIN_TUNE_CLANG, or install "
                "LLVM 22 / ROCm clang)" % target_name)
        tc.clang = clang
        if not tc.lld_dir:
            tc.lld_dir = resolve_lld_dir(clang, _which("ld.lld"))
        if not tc.llvm_bin:
            ro = os.environ.get("VEIN_TUNE_READOBJ") or _which("llvm-readobj")
            if ro:
                tc.llvm_bin = str(Path(ro).parent)
    else:
        for out in _nix_out("nixpkgs#llvmPackages_22.llvm^out",
                            "nixpkgs#llvmPackages_22.clang^out",
                            "nixpkgs#spirv-tools^out"):
            bin_dir = Path(out) / "bin"
            if (bin_dir / "llvm-readobj").is_file():
                tc.llvm_bin = str(bin_dir)
            if (bin_dir / "clang").is_file() and not tc.clang:
                tc.clang = str(bin_dir / "clang")
            if (bin_dir / "spirv-val").is_file():
                tc.spirv_bin = str(bin_dir)
        if not tc.clang:
            tc.clang = _which("clang")
        if not tc.llvm_bin:
            ro = os.environ.get("VEIN_TUNE_READOBJ") or _which("llvm-readobj")
            if ro:
                tc.llvm_bin = str(Path(ro).parent)
    if not tc.llvm_bin:
        raise ToolchainError("llvm-readobj not found (set VEIN_TUNE_READOBJ)")
    return tc


# --------------------------------------------------------------------------
# Compile + resource gate
# --------------------------------------------------------------------------

_GATE_RE = re.compile(
    r"^spill-gate: (?P<base>.+?)::(?P<kernel>[^ ]+) vgpr=(?P<vgpr>[0-9]+) sgpr=(?P<sgpr>[0-9]+) "
    r"lds=(?P<lds>[0-9]+)B priv=(?P<priv>[0-9]+)B spill=[(]v:(?P<vspill>[0-9]+),s:(?P<sspill>[0-9]+)[)] "
    r"(?P<status>[^ ]+)$"
)

_INT_RE = re.compile(r"(?<![A-Za-z0-9_.])[0-9]+(?![A-Za-z0-9_.])")
_HOST_GRID_DEF_RE = re.compile(r"(?:const\s+)?unsigned\s+(\w+)\s*=")
_HOST_CEIL_RE = re.compile(r"\(\s*([a-z]+)\s*\+\s*([0-9]+)u?\s*\)\s*/\s*([0-9]+)u?")
_HOST_LAUNCH_RE = re.compile(r"hipModuleLaunchKernel\(\s*[^,]+,\s*[^,]+,\s*[^,]+,\s*1\s*,\s*([0-9]+)\s*,")


def cache_root() -> Path:
    explicit = os.environ.get("VEIN_TUNE_CACHE")
    if explicit:
        return Path(explicit)
    return Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "vein-tuning"


def cache_key(space: Space, config: Mapping[str, Any], toolchain: Toolchain) -> str:
    digest = hashlib.sha256()
    digest.update(space.path.read_bytes())
    for src in space.source_files():
        digest.update(src.name.encode())
        digest.update(src.read_bytes())
    digest.update(json.dumps(config, sort_keys=True).encode())
    digest.update(toolchain.signature().encode())
    return digest.hexdigest()[:32]


def gate_binary(root: Path, cache: Path, toolchain: Toolchain) -> Path:
    """The host-side gate, built with the compiler the sweep resolved for the target.

    A host without clang on PATH would otherwise fail here before any configuration
    is compiled, and the sweep calls this from several threads, so each build writes
    its own temporary file."""
    out = cache / "_tool" / "check_spills"
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    pkg = root / "blood_gpu" / "check_spills"
    env = toolchain.compile_env()
    tmp = out.with_suffix(".%d.%d.tmp" % (os.getpid(), next(_GATE_SERIAL)))
    res = _run([toolchain.blood, "build", "app.main", "-o", str(tmp)], cwd=pkg, env=env,
               timeout=900)
    if res.returncode != 0 or not tmp.is_file():
        if tmp.exists():
            tmp.unlink()
        raise ToolchainError("cannot build the resource gate: %s"
                             % ((res.stderr or res.stdout or "").strip().splitlines()[-1:] or ""))
    os.replace(tmp, out)
    return out


@dataclass
class BuildOutcome:
    config: Dict[str, Any]
    status: str  # ok | rejected | compile_error | unbuilt
    reason: str = ""
    resources: Optional[Dict[str, int]] = None
    artifact: Optional[str] = None
    cache_key: str = ""
    cached: bool = False
    launch: Optional[Dict[str, Any]] = None


def build_config(space: Space, config: Mapping[str, Any], target_name: str,
                 toolchain: Toolchain, cache: Path) -> BuildOutcome:
    config = dict(config)
    key = cache_key(space, config, toolchain)
    launch = space.launch_for(config, target_name)
    art_dir = cache / "artifacts" / key
    suffix = ".spv" if toolchain.triple.startswith("spirv") else ".hsaco"
    artifact = art_dir / (space.kernel + suffix)
    resources_file = art_dir / "resources.json"

    if artifact.is_file() and resources_file.is_file():
        data = json.loads(resources_file.read_text())
        return BuildOutcome(config, data.get("status", "compile_error"), data.get("reason", ""),
                            data.get("resources"), str(artifact) if data.get("status") == "ok" else None,
                            key, True, data.get("launch", launch))

    pkg = specialize(space, config, cache / "src" / key)
    art_dir.mkdir(parents=True, exist_ok=True)
    cmd = [toolchain.blood, "build", "--target", toolchain.triple]
    if toolchain.cpu:
        cmd += ["--cpu", toolchain.cpu]
    cmd += ["--release", space.entry, "-o", str(artifact)]
    try:
        res = _run(cmd, cwd=pkg, env=toolchain.compile_env(), timeout=900)
    except (subprocess.SubprocessError, OSError) as exc:
        return BuildOutcome(config, "compile_error", "blood build failed to run: %s" % exc,
                            None, None, key, False, launch)
    if res.returncode != 0 or not artifact.is_file():
        tail = (res.stderr or res.stdout or "").strip().splitlines()[-3:]
        return BuildOutcome(config, "compile_error", " | ".join(tail)[:400], None, None, key,
                            False, launch)

    status, reason, resources = "ok", "", None
    if toolchain.triple.startswith("spirv"):
        validator = toolchain.spirv_val
        if validator is None:
            reason = "spirv-val unavailable: the module was not validated"
        else:
            vres = _run([validator, "--target-env", "vulkan1.3", str(artifact)], timeout=300)
            if vres.returncode != 0:
                status = "rejected"
                reason = "spirv-val: %s" % " | ".join(
                    (vres.stderr or vres.stdout or "").strip().splitlines()[-2:])
    else:
        gate = gate_binary(space.root, cache, toolchain)
        gres = _run([str(gate), toolchain.readobj, str(artifact)], timeout=300)
        parsed = None
        for line in gres.stderr.splitlines():
            m = _GATE_RE.match(line.strip())
            if m and m.group("kernel") == space.symbol:
                parsed = m
                break
        if parsed is None:
            status = "compile_error"
            reason = "resource gate produced no metadata for %s" % space.symbol
        else:
            resources = {
                "vgpr": int(parsed.group("vgpr")),
                "sgpr": int(parsed.group("sgpr")),
                "lds_bytes": int(parsed.group("lds")),
                "private_bytes": int(parsed.group("priv")),
                "vgpr_spill": int(parsed.group("vspill")),
                "sgpr_spill": int(parsed.group("sspill")),
            }
            problems: List[str] = []
            gate_cfg = space.resource_gate
            if resources["vgpr_spill"] > int(gate_cfg.get("vgpr_spill_max", 0)):
                problems.append("vgpr_spill=%d" % resources["vgpr_spill"])
            if resources["sgpr_spill"] > int(gate_cfg.get("sgpr_spill_max", 0)):
                problems.append("sgpr_spill=%d" % resources["sgpr_spill"])
            if resources["private_bytes"] > int(gate_cfg.get("private_bytes_max", 0)):
                problems.append("private=%dB" % resources["private_bytes"])
            if "vgpr_max" in gate_cfg and resources["vgpr"] > int(gate_cfg["vgpr_max"]):
                problems.append("vgpr=%d>%d" % (resources["vgpr"], int(gate_cfg["vgpr_max"])))
            if "lds_max" in gate_cfg:
                lds_cap = evaluate(str(gate_cfg["lds_max"]), space.env(config, target_name))
                if resources["lds_bytes"] > int(lds_cap):
                    problems.append("lds=%dB>%dB" % (resources["lds_bytes"], int(lds_cap)))
            if problems:
                status, reason = "rejected", ", ".join(problems)
    resources_file.write_text(json.dumps({
        "status": status, "reason": reason, "resources": resources, "config": config,
        "target": target_name, "launch": launch,
    }, sort_keys=True, indent=2) + "\n")
    return BuildOutcome(config, status, reason, resources,
                        str(artifact) if status == "ok" else None, key, False, launch)


# --------------------------------------------------------------------------
# Sweep + report
# --------------------------------------------------------------------------

def apply_vgpr_cap(outcomes: Sequence[BuildOutcome], vgpr_max: int) -> None:
    """Tighten the accepted VGPR ceiling for this sweep only.

    Applied to the measured metadata rather than baked into the cached gate
    result, so a cache entry stays valid across different caps."""
    for o in outcomes:
        if o.status == "ok" and o.resources and o.resources["vgpr"] > vgpr_max:
            o.status = "rejected"
            o.reason = "vgpr=%d>%d (sweep --vgpr-max)" % (o.resources["vgpr"], vgpr_max)


def _resource_sensitivity(space: Space, outcomes: Sequence[BuildOutcome]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    measured = [o for o in outcomes if o.resources]
    for knob in space.knobs:
        rows = []
        for value in knob.domain:
            subset = [o for o in measured if o.config[knob.name] == value]
            if not subset:
                rows.append({"value": value, "measured": 0})
                continue
            vgprs = [o.resources["vgpr"] for o in subset]
            lds = [o.resources["lds_bytes"] for o in subset]
            rows.append({"value": value, "measured": len(subset), "vgpr_min": min(vgprs),
                         "vgpr_max": max(vgprs), "lds_min": min(lds), "lds_max": max(lds)})
        out[knob.name] = rows
    return out


def _boundary_saturation(space: Space, target_name: str) -> List[Dict[str, Any]]:
    feasible = space.feasible(target_name)
    names = space.all_knob_names()
    rows: List[Dict[str, Any]] = []
    for knob in space.knobs:
        others = [k for k in space.knobs if k.name != knob.name]
        values = []
        for value in knob.domain:
            subset = [c for c in feasible if c[knob.name] == value]
            entry: Dict[str, Any] = {"value": value, "feasible_configs": len(subset)}
            if not subset:
                ids: List[str] = []
                for combo in itertools.product(*[k.domain for k in others]):
                    config = dict(zip([k.name for k in others], combo))
                    config[knob.name] = value
                    for v in space.violations(config, target_name):
                        if v["constraint"] not in ids:
                            ids.append(v["constraint"])
                entry["blocked_by"] = ids
            values.append(entry)
        feasible_values = [v["value"] for v in values if v["feasible_configs"] > 0]
        rows.append({
            "knob": knob.name,
            "tier": knob.tier,
            "domain": list(knob.domain),
            "max_feasible": max(feasible_values) if feasible_values else None,
            "values": values,
        })
    del names
    return rows


def sweep(space: Space, target_name: str, *, jobs: int = 4, cache: Optional[Path] = None,
          build: bool = True, out_dir: Optional[Path] = None, limit: Optional[int] = None,
          vgpr_max: Optional[int] = None) -> Dict[str, Any]:
    cache = cache or cache_root()
    cache.mkdir(parents=True, exist_ok=True)
    configs = space.feasible(target_name)
    if limit is not None:
        configs = configs[:limit]
    toolchain: Optional[Toolchain] = None
    skip_reason = ""
    if build:
        try:
            toolchain = discover_toolchain(space, target_name)
        except ToolchainError as exc:
            skip_reason = str(exc)
            build = False

    outcomes: List[BuildOutcome] = []
    if build and toolchain:
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            futures = [pool.submit(build_config, space, c, target_name, toolchain, cache)
                       for c in configs]
            for fut in futures:
                outcomes.append(fut.result())
    else:
        for c in configs:
            outcomes.append(BuildOutcome(dict(c), "unbuilt",
                                         skip_reason or "compilation disabled", None, None, "",
                                         False, space.launch_for(c, target_name)))

    if vgpr_max is not None:
        apply_vgpr_cap(outcomes, vgpr_max)

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        for o in outcomes:
            if not o.artifact:
                continue
            src = Path(o.artifact)
            stamp = "_".join("%s%s" % (k, o.config[k]) for k in space.all_knob_names())
            dest = out_dir / ("%s_%s%s" % (space.kernel, stamp, src.suffix))
            shutil.copy2(src, dest)
            o.artifact = str(dest)

    ok = [o for o in outcomes if o.status == "ok"]
    ordered = sorted(ok, key=lambda o: ((o.resources or {}).get("vgpr", 0),
                                        (o.resources or {}).get("lds_bytes", 0)))
    return {
        "kernel": space.kernel,
        "symbol": space.symbol,
        "target": target_name,
        "target_caps": {k: v for k, v in space.target(target_name).items()
                        if k not in ("triple", "cpu")},
        "generated_by": "tools/vein_tune.py",
        "tool_version": TOOL_VERSION,
        "space_hash": hashlib.sha256(space.path.read_bytes()).hexdigest()[:32],
        "toolchain": None if toolchain is None else {
            "blood": toolchain.blood,
            "clang": toolchain.clang,
            "triple": toolchain.triple,
            "cpu": toolchain.cpu,
        },
        "skipped": skip_reason or None,
        "config_count": len(outcomes),
        "ok_count": len(ok),
        "rejected_count": len([o for o in outcomes if o.status == "rejected"]),
        "error_count": len([o for o in outcomes if o.status == "compile_error"]),
        "configs": [{
            "config": o.config,
            "status": o.status,
            "reason": o.reason,
            "resources": o.resources,
            "artifact": o.artifact,
            "cache_key": o.cache_key,
            "cached": o.cached,
            "launch": o.launch,
        } for o in outcomes],
        # Static resources are a ceiling, not a ranking: without the device the
        # report cannot say which candidate is fastest.
        "candidates_by_resource_pressure": [o.config for o in ordered],
        "requires_microbenchmark": True,
        "boundary_saturation": _boundary_saturation(space, target_name),
        "resource_sensitivity": _resource_sensitivity(space, outcomes),
        "timing": None,
        "numeric_gate": {
            "state": "unverified",
            "why": "resource metadata does not prove the kernel computes the right answer",
            "how": device_gate_command(space),
        },
    }


def device_gate_command(space: Space) -> str:
    """The command a device host must run before a tuned binary is promoted."""
    if space.raw.get("verify"):
        return "just space-verify %s" % space.kernel
    return "run the kernel's numeric gate on the target device (just kernels-verify)"


# --------------------------------------------------------------------------
# Numeric gate on a device
# --------------------------------------------------------------------------

def verify_cases(space: Space, config: Mapping[str, Any], target_name: str,
                 shapes: Optional[Sequence[Mapping[str, int]]] = None) -> List[Tuple[Dict[str, int], List[int]]]:
    """(shape, grid) pairs to run: the schema's shapes whose invariants hold."""
    env = space.env(config, target_name)
    cases: List[Tuple[Dict[str, int], List[int]]] = []
    for shape in space.raw["verify"]["shapes"] if shapes is None else shapes:
        scope = dict(env, **shape)
        needed = [e for knob, exprs in space.invariants.items() if config.get(knob)
                  for e in exprs]
        if not all(evaluate(e, scope) for e in needed):
            continue
        grid = [evaluate(str(space.launch["grid"].get(axis, 1)), scope) for axis in ("x", "y")]
        cases.append((dict(shape), grid))
    return cases


def rocm_env() -> Dict[str, str]:
    """HIP environment for the runner; mirrors blood_gpu/verify_pure.sh."""
    if not Path("/dev/kfd").exists():
        raise ToolchainError("no AMD GPU on this host (/dev/kfd is missing)")
    env = dict(os.environ)
    clr = _nix_out("nixpkgs#rocmPackages.clr^out")
    runtime = _nix_out("nixpkgs#rocmPackages.rocm-runtime^out")
    devlibs = _nix_out("nixpkgs#rocmPackages.rocm-device-libs^out")
    if clr and runtime and devlibs:
        env.update(HIP_PATH=clr[0], ROCM_PATH=clr[0],
                   HIP_DEVICE_LIB_PATH=devlibs[0] + "/amdgcn/bitcode")
        env["PATH"] = clr[0] + "/bin" + os.pathsep + env.get("PATH", "")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            p for p in (clr[0] + "/lib", runtime[0] + "/lib", env.get("LD_LIBRARY_PATH")) if p)
    if not shutil.which("hipcc", path=env.get("PATH")):
        raise ToolchainError("hipcc not found (need Nix rocmPackages or ROCm on PATH)")
    return env


def runner_arch(space: Space, target_name: str) -> str:
    arch = space.target(target_name)["triple"].split("-")[0]
    if arch not in space.raw["verify"]["runners"]:
        raise SpaceError("%s declares no device runner for %s" % (space.path, target_name))
    return arch


def build_runner(space: Space, cache: Path, arch: str, env: Mapping[str, str]) -> Path:
    source = space.root / space.raw["verify"]["runners"][arch]
    if arch == "amdgcn":
        hipcc = str(shutil.which("hipcc", path=env.get("PATH")))
        return _compile_runner(source, [hipcc, "-O2", "-ffp-contract=off", str(source)], cache, env)
    flags: List[str] = []
    for out in _nix_out("nixpkgs#vulkan-headers^out", "nixpkgs#vulkan-loader^out"):
        if (Path(out) / "include").is_dir():
            flags.append("-I%s/include" % out)
        if (Path(out) / "lib").is_dir():
            flags += ["-L%s/lib" % out, "-Wl,-rpath,%s/lib" % out]
    cc = os.environ.get("CC") or _which("cc")
    if not cc:
        raise ToolchainError("no C compiler for the Vulkan runner (set CC)")
    return _compile_runner(
        source, [cc, "-O2", "-ffp-contract=off", str(source), *flags, "-lvulkan"], cache, env)


def _compile_runner(source: Path, cmd: Sequence[str], cache: Path, env: Mapping[str, str]) -> Path:
    key = hashlib.sha256(source.read_bytes() + json.dumps(cmd).encode()).hexdigest()[:32]
    binary = cache / "runner" / key
    if not binary.is_file():
        binary.parent.mkdir(parents=True, exist_ok=True)
        tmp = binary.with_suffix(".%d" % os.getpid())
        res = _run([*cmd, "-o", str(tmp)], env=env)
        if res.returncode != 0:
            raise ToolchainError("cannot build %s: %s" % (source.name, res.stderr.strip()[-400:]))
        tmp.replace(binary)
    return binary


def vulkan_env() -> Dict[str, str]:
    """Honor the caller's driver; macOS has none by default, so use Mesa's there."""
    env = dict(os.environ)
    if sys.platform == "darwin" and not (env.get("VK_DRIVER_FILES") or env.get("VK_ICD_FILENAMES")):
        for out in _nix_out("nixpkgs#mesa^out"):
            for icd in sorted(Path(out).glob("share/vulkan/icd.d/kosmickrisp*.json")):
                env["VK_DRIVER_FILES"] = str(icd)
    return env


def verify(space: Space, target_name: str, *, jobs: int = 4, cache: Optional[Path] = None,
           bench: bool = False, rounds: int = 48) -> Dict[str, Any]:
    if not space.raw.get("verify"):
        raise SpaceError("%s declares no verify block" % space.path)
    arch = runner_arch(space, target_name)
    if bench and arch != "amdgcn":
        raise SpaceError("only the gfx1151 runner measures time")
    env = rocm_env() if arch == "amdgcn" else vulkan_env()
    cache = cache or cache_root()
    report = sweep(space, target_name, jobs=jobs, cache=cache)
    if report["skipped"]:
        raise ToolchainError(report["skipped"])
    runner = build_runner(space, cache, arch, env)
    args = space.raw["verify"]["shape_args"]

    def launch_args(config: Mapping[str, Any], grid: Sequence[int]) -> List[str]:
        # HIP takes the workgroup size at launch; SPIR-V carries it in the module.
        local = space.launch_for(config, target_name)["local"][:1] if arch == "amdgcn" else []
        return [str(v) for v in [*grid, *local]]

    def call(argv: Sequence[str]) -> Tuple[int, str]:
        res = _run([str(runner), *argv], env=env, timeout=900)
        if res.returncode in (2, 3):
            raise ToolchainError("device runner: %s" % (res.stderr.strip() or res.returncode))
        return res.returncode, (res.stdout.strip() or res.stderr.strip())

    def run(artifact: str, config: Mapping[str, Any], shape: Mapping[str, int],
            grid: Sequence[int]) -> Tuple[int, str]:
        return call([artifact, *[str(shape[a]) for a in args], *launch_args(config, grid)])

    rows: List[Dict[str, Any]] = []
    control: Optional[bool] = None
    for row in report["configs"]:
        config = row["config"]
        if row["status"] != "ok":
            rows.append({"config": config, "ok": False, "runs": [row["reason"]]})
            continue
        ok, runs = True, []
        cases = verify_cases(space, config, target_name)
        for shape, grid in cases:
            rc, line = run(row["artifact"], config, shape, grid)
            ok = ok and rc == 0
            runs.append(line)
            # Negative control: a grid one column short must be caught.
            if control is None and rc == 0 and grid[0] > 1:
                control = run(row["artifact"], config, shape, [grid[0] - 1, grid[1]])[0] == 1
        rows.append({"config": config, "ok": ok and bool(cases), "runs": runs})
    ok = bool(rows) and all(r["ok"] for r in rows) and bool(control)
    timings: List[Dict[str, Any]] = []
    if bench and ok:
        # The schema default goes first: the runner treats it as the baseline.
        entries = sorted(((r["config"], r["artifact"]) for r in report["configs"]),
                         key=lambda e: e[0] != dict(space.default))
        for shape in space.raw["verify"]["bench_shapes"]:
            variants: List[str] = []
            for config, artifact in entries:
                grid = dict((tuple(s.items()), g) for s, g in verify_cases(
                    space, config, target_name, [shape])).get(tuple(shape.items()))
                if grid is None:
                    raise SpaceError("bench shape %r breaks an invariant of %r" % (shape, config))
                variants += [artifact, *launch_args(config, grid)]
            rc, text = call(["--bench", str(rounds), *[str(shape[a]) for a in args], *variants])
            ok = ok and rc == 0
            timings.append({"shape": shape, "order": [c for c, _ in entries], "output": text})
    return {"kernel": space.kernel, "target": target_name, "configs": rows,
            "control_caught": bool(control), "timings": timings, "ok": ok}


# --------------------------------------------------------------------------
# Lint
# --------------------------------------------------------------------------

def strip_comments_and_strings(text: str) -> str:
    out: List[str] = []
    for line in text.splitlines():
        kept: List[str] = []
        in_str = False
        i = 0
        while i < len(line):
            ch = line[i]
            if in_str:
                if ch == chr(92):
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
                i += 1
                continue
            if ch == '"':
                in_str = True
                i += 1
                continue
            if ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
                break
            kept.append(ch)
            i += 1
        out.append("".join(kept))
    return "\n".join(out)


def tuner_owned_literals(space: Space, target_name: str) -> Dict[int, List[str]]:
    """Integer values the tuner owns, with every reason, for lint messages.

    Coincidence with one of these is the common way a tuning value gets pinned in
    kernel structure (a mask of tile_n - 1, a launch bound of threads), so the
    finding names it instead of printing a bare number."""
    owned: Dict[int, List[str]] = {}

    def add(value: Any, reason: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            return
        reasons = owned.setdefault(value, [])
        if reason not in reasons:
            reasons.append(reason)

    for knob in space.knobs:
        for value in knob.domain:
            add(value, "the domain of %s" % knob.name)
            # tile_n - 1 and friends are the same value in disguise.
            add(value - 1, "an offset of %s" % knob.name)
    for config in space.feasible(target_name):
        env = space.env(config, target_name)
        for d in space.derived:
            value = env.get(d.name)
            add(value, "the derived %s" % d.name)
            add(value - 1, "an offset of %s" % d.name)
    return owned


def allowed_literals(space: Space) -> set:
    """Structural constants a kernel may still spell out (indices, strides of 1)."""
    return {int(v) for v in space.lint.get("allow_literals", [0, 1])}


def host_launch_findings(space: Space, target_name: str) -> List[str]:
    """The C launcher hardcodes the launch geometry; it must match the schema default.

    A kernel whose tiles became knobs keeps working only while the host that launches
    it uses the same tile. Nothing else catches that: both halves compile, and the
    mismatch shows up as wrong answers on a device. So the space may name its launcher
    and this check reads the grid expressions and the thread count back out of it."""
    host = space.raw.get("host")
    if not host:
        return []
    path = space.root / host["file"]
    if not path.is_file():
        return ["%s: the space names this as its launcher, but it is missing" % path]
    text = strip_comments_and_strings(path.read_text())
    at = text.find(str(host["function"]) + "(")
    if at < 0:
        return ["%s: %s is gone; the space names it as the launcher of %s"
                % (path, host["function"], space.kernel)]
    body = text[at:text.find("\n}", at) if text.find("\n}", at) > at else len(text)]
    launch = space.launch_for(dict(space.default), target_name)
    findings: List[str] = []
    dispatch = space.raw.get("dispatch")
    if dispatch:
        table = str(dispatch["table"])
        header = Path(str(dispatch["header"])).name
        if table not in text:
            findings.append(
                "%s: %s does not use %s from %s; the launch geometry and per-shape "
                "choice must come from the generated dispatch table"
                % (path, host["function"], table, dispatch["header"]))
        if header not in path.read_text():
            findings.append(
                "%s: %s does not include %s; its geometry must come from the schema"
                % (path, host["function"], header))
        return findings
    defined = {}
    for line in body.splitlines():
        if _HOST_GRID_DEF_RE.match(line.strip()) is None:
            continue
        ceil = _HOST_CEIL_RE.search(line)
        if ceil is not None:
            defined[ceil.group(1)] = (int(ceil.group(2)), int(ceil.group(3)))
    # launch_for renders the tiles into the expression, so the axis and its tile are
    # both visible: ceil_div(m, 64) means one workgroup covers 64 rows.
    for axis in (0, 1):
        expr = str(launch["grid"][axis])
        match = re.match(r"ceil_div\((\w+),\s*([0-9]+)\)$", expr)
        if match is None:
            findings.append("%s: launch grid axis %d is %r, which this check cannot read"
                            % (space.path, axis, expr))
            continue
        runtime, tile = match.group(1), int(match.group(2))
        if runtime not in defined:
            findings.append("%s: %s does not compute an axis as ceil_div(%s, %d); grid axis "
                            "%d needs (x + %du) / %du"
                            % (path, host["function"], runtime, tile, axis, tile - 1, tile))
        elif defined[runtime] != (tile - 1, tile):
            offset, divisor = defined[runtime]
            findings.append("%s: %s divides %s by %d with offset %d, but the default tile is "
                            "%d, so the kernel would compute the wrong tile and return wrong "
                            "answers" % (path, host["function"], runtime, divisor, offset, tile))
    threads = int(launch["local"][0])
    call = _HOST_LAUNCH_RE.search(body)
    if call is None:
        findings.append("%s: %s does not launch through hipModuleLaunchKernel in a form "
                        "this check can read" % (path, host["function"]))
    elif int(call.group(1)) != threads:
        findings.append("%s: %s launches %s threads, but the default configuration has %d"
                        % (path, host["function"], call.group(1), threads))
    return findings


def lint(space: Space, target_name: Optional[str] = None) -> List[str]:
    target_name = target_name or sorted(space.targets)[0]
    findings: List[str] = []
    owned = tuner_owned_literals(space, target_name)
    allow = allowed_literals(space)
    files = space.lint.get("files") or [p.name for p in space.source_files()]
    for name in files:
        path = space.package_dir / name
        if not path.is_file():
            findings.append("%s: lint target is missing" % path)
            continue
        for lineno, line in enumerate(strip_comments_and_strings(path.read_text()).splitlines(), 1):
            for match in _INT_RE.finditer(line):
                value = int(match.group(0))
                if value in allow:
                    continue
                reasons = owned.get(value) or []
                hint = " or ".join(reasons[:2]) if reasons else ""
                findings.append(
                    "%s:%d: literal %d is not an allowed structural constant%s; reference the "
                    "knob const instead" % (path, lineno, value,
                                            " (it is %s)" % hint if hint else ""))
    expected = knobs_blood(space, space.default)
    knobs_path = space.package_dir / space.knobs_file
    if not knobs_path.is_file():
        findings.append("%s: missing generated knobs file" % knobs_path)
    elif knobs_path.read_text() != expected:
        findings.append("%s: drifts from the schema's default configuration; regenerate with "
                        "python3 tools/vein_tune.py specialize %s --in-place"
                        % (knobs_path, space.kernel))
    for knob in space.knobs:
        referenced = any(knob.blood in (space.package_dir / name).read_text()
                         for name in files if (space.package_dir / name).is_file())
        if not referenced:
            findings.append("knob %r (%s) is declared but never used by the kernel"
                            % (knob.name, knob.blood))
    dispatch = space.raw.get("dispatch")
    if dispatch:
        header_path = space.root / dispatch["header"]
        try:
            expected_header = dispatch_header(space, target_name)
        except SpaceError as exc:
            findings.append(str(exc))
        else:
            if not header_path.is_file():
                findings.append("%s: missing generated dispatch header" % header_path)
            elif header_path.read_text() != expected_header:
                findings.append(
                    "%s: drifts from the schema; regenerate with "
                    "python3 tools/vein_tune.py dispatch %s > %s"
                    % (header_path, space.kernel, dispatch["header"]))
        try:
            packages = variant_packages(space, target_name)
        except SpaceError as exc:
            findings.append(str(exc))
            packages = []
        host_pkg = dispatch.get("host_package")
        host_pkg_text = ""
        if host_pkg:
            host_pkg_path = space.root / host_pkg
            if not host_pkg_path.is_file():
                findings.append("%s: missing host package file" % host_pkg_path)
            else:
                host_pkg_text = host_pkg_path.read_text()
        for pkg in packages:
            pkg_dir = space.root / pkg["dir"]
            expected_files = dict(pkg["files"])
            if not pkg_dir.is_dir():
                findings.append(
                    "%s: missing generated variant package; regenerate with "
                    "python3 tools/vein_tune.py dispatch-variants %s --write"
                    % (pkg_dir, space.kernel))
            else:
                for name, text in expected_files.items():
                    path = pkg_dir / name
                    if not path.is_file():
                        findings.append("%s: missing from generated variant package" % path)
                    elif path.read_text() != text:
                        findings.append(
                            "%s: drifts from the schema or kernel source; regenerate with "
                            "python3 tools/vein_tune.py dispatch-variants %s --write"
                            % (path, space.kernel))
                extra = sorted(p.name for p in pkg_dir.iterdir()
                               if p.name not in expected_files)
                if extra:
                    findings.append("%s: unexpected files in generated variant package: %s"
                                    % (pkg_dir, ", ".join(extra)))
            if host_pkg:
                rel = os.path.relpath(pkg_dir, (space.root / host_pkg).parent)
                if ('name: "%s"' % pkg["name"]) not in host_pkg_text or rel not in host_pkg_text:
                    findings.append(
                        "%s: does not depend on generated variant package %s (%s); "
                        "the embedded kernel table would miss it"
                        % (host_pkg, pkg["name"], rel))
    findings.extend(host_launch_findings(space, target_name))
    return findings


# --------------------------------------------------------------------------
# Manifest / validation
# --------------------------------------------------------------------------

def _combination_count(space: Space) -> int:
    total = 1
    for knob in space.knobs:
        total *= len(knob.domain)
    return total


def manifest(space: Space, target_name: str) -> Dict[str, Any]:
    target = space.target(target_name)
    feasible = space.feasible(target_name)
    tiered: Dict[str, Dict[str, List[Any]]] = {}
    for knob in space.knobs:
        tiered.setdefault("tier%d" % knob.tier, {})[knob.name] = list(knob.domain)
    default_env = space.env(space.default, target_name)
    return {
        "kernel": space.kernel,
        "symbol": space.symbol,
        "target": target_name,
        "target_caps": {k: v for k, v in target.items() if k not in ("triple", "cpu")},
        "triple": target["triple"],
        "knobs": tiered,
        "derived": [{"name": d.name, "expr": d.expr, "type": d.type,
                     "default_value": default_env.get(d.name)} for d in space.derived],
        "constraints": [{"id": c["id"], "expr": c["expr"], "message": c["msg"]}
                        for c in space.constraints],
        "limits": dict(space.limits),
        "resource_gate": dict(space.resource_gate),
        "launch": dict(space.launch),
        "invariants": {k: list(v) for k, v in space.invariants.items()},
        "default": dict(space.default),
        "feasible_count": len(feasible),
        "combinations": _combination_count(space),
        "rejected_count": max(0, _combination_count(space) - len(feasible)),
        "space_hash": hashlib.sha256(space.path.read_bytes()).hexdigest()[:32],
        "validator": {
            "kind": "python",
            "module": "tools/vein_tune.py",
            "entry": "validate",
            "space_hash": hashlib.sha256(space.path.read_bytes()).hexdigest()[:32],
        },
        "generated_by": "tools/vein_tune.py",
        "tool_version": TOOL_VERSION,
    }


def validate(space: Space, config: Mapping[str, Any], target_name: str) -> Tuple[bool, List[str]]:
    violations = space.violations(config, target_name)
    return (not violations), ["%s: %s" % (v["constraint"], v["message"]) for v in violations]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _parse_config(text: str) -> Dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SpaceError("cannot parse --config JSON: %s" % exc)
    if not isinstance(data, dict):
        raise SpaceError("--config must be a JSON object of knob values")
    return data


def _print_table(report: Dict[str, Any]) -> None:
    print("%s -> %s: %d configs, %d ok, %d rejected, %d errors" % (
        report["kernel"], report["target"], report["config_count"], report["ok_count"],
        report["rejected_count"], report["error_count"]))
    if report.get("skipped"):
        print("skipped build: %s" % report["skipped"])
    for row in report["configs"]:
        cfg = " ".join("%s=%s" % (k, v) for k, v in row["config"].items())
        res = row["resources"]
        metrics = "" if not res else (
            " vgpr=%d sgpr=%d lds=%dB priv=%dB spill=(v:%d,s:%d)"
            % (res["vgpr"], res["sgpr"], res["lds_bytes"], res["private_bytes"],
               res["vgpr_spill"], res["sgpr_spill"]))
        extra = " (%s)" % row["reason"] if row["reason"] and row["status"] != "ok" else ""
        print("  %-46s %-13s%s%s%s" % (cfg, row["status"], metrics, extra,
                                       " [cached]" if row["cached"] else ""))
    for row in report["boundary_saturation"]:
        for v in row["values"]:
            if v["feasible_configs"] == 0:
                print("  saturated: %s=%s blocked by %s"
                      % (row["knob"], v["value"], ", ".join(v.get("blocked_by", [])) or "?"))
    print("timing: not measured (needs the target device); numeric gate: %s"
          % report["numeric_gate"]["how"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vein-tune", description="Tuning-space contract for Blood GPU kernels",
        epilog="space files live in blood_gpu/tuning/<kernel>.space.json")
    parser.add_argument("--root", default=str(ROOT), help="repository root")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    sub = parser.add_subparsers(dest="verb", required=True)

    for verb in ("manifest", "feasible", "lint", "dispatch", "dispatch-variants"):
        p = sub.add_parser(verb)
        p.add_argument("kernel")
        p.add_argument("--target", default=None)
        if verb == "dispatch-variants":
            p.add_argument("--write", action="store_true",
                           help="write the generated variant packages under the repo root")

    p = sub.add_parser("validate")
    p.add_argument("kernel")
    p.add_argument("--target", default=None)
    p.add_argument("--config", required=True, help="JSON object of knob values")

    p = sub.add_parser("specialize")
    p.add_argument("kernel")
    p.add_argument("--config", default=None, help="JSON object; defaults to the schema default")
    p.add_argument("--out", default=None, help="write a package copy here")
    p.add_argument("--in-place", action="store_true", help="rewrite the repository knobs file")

    p = sub.add_parser("sweep")
    p.add_argument("kernel")
    p.add_argument("--target", default=None)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--cache", default=None)
    p.add_argument("--out", default=None, help="copy accepted artifacts here")
    p.add_argument("--no-build", action="store_true", help="enumerate and report without compiling")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--vgpr-max", type=int, default=None,
                   help="tighten the schema's vgpr_max for this sweep")

    p = sub.add_parser("verify")
    p.add_argument("kernel")
    p.add_argument("--target", default=None, help="default: the first SPIR-V target")
    p.add_argument("--bench", action="store_true", help="gfx1151 only: also time the variants")
    p.add_argument("--rounds", type=int, default=48)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--cache", default=None)

    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    try:
        space = load_space(args.kernel, root)
        target = getattr(args, "target", None) or sorted(space.targets)[0]

        if args.verb == "manifest":
            print(json.dumps(manifest(space, target), indent=2))
            return 0

        if args.verb == "dispatch":
            sys.stdout.write(dispatch_header(space, target))
            return 0

        if args.verb == "dispatch-variants":
            variants = dispatch_variants(space, target)
            if getattr(args, "write", False):
                for pkg in materialize_variants(space, target):
                    print("wrote %s" % pkg)
                return 0
            if args.json:
                print(json.dumps([{"file": v["file"], "config": v["config"]} for v in variants],
                                 indent=2))
            else:
                for v in variants:
                    print("%s %s" % (v["file"], json.dumps(v["config"], sort_keys=True)))
            return 0

        if args.verb == "feasible":
            configs = space.feasible(target)
            if args.json:
                print(json.dumps(configs, indent=2))
                return 0
            print("%d feasible of %d combinations for %s"
                  % (len(configs), _combination_count(space), target))
            for c in configs:
                print("  " + " ".join("%s=%s" % (k, v) for k, v in c.items()))
                print("    launch %s" % json.dumps(space.launch_for(c, target)))
            return 0

        if args.verb == "validate":
            ok, messages = validate(space, _parse_config(args.config), target)
            if args.json:
                print(json.dumps({"ok": ok, "violations": messages}, indent=2))
            else:
                print("feasible" if ok else "infeasible")
                for m in messages:
                    print("  " + m)
            return 0 if ok else 1

        if args.verb == "specialize":
            config = _parse_config(args.config) if args.config else dict(space.default)
            ok, messages = validate(space, config, target)
            if not ok:
                for m in messages:
                    print("infeasible: %s" % m, file=sys.stderr)
                return 1
            if args.in_place:
                path = space.package_dir / space.knobs_file
                path.write_text(knobs_blood(space, config))
                print("wrote %s" % path)
                return 0
            pkg = specialize(space, config, Path(args.out) if args.out else Path.cwd())
            print("wrote %s" % (pkg / space.knobs_file))
            return 0

        if args.verb == "sweep":
            report = sweep(space, target, jobs=args.jobs,
                           cache=Path(args.cache) if args.cache else None,
                           build=not args.no_build,
                           out_dir=Path(args.out) if args.out else None,
                           limit=args.limit, vgpr_max=args.vgpr_max)
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                _print_table(report)
            if report.get("skipped") and not args.no_build:
                return 3
            if report["error_count"] or report["rejected_count"]:
                return 1
            return 0

        if args.verb == "verify":
            if args.target is None:
                target = next((t for t in sorted(space.targets)
                               if space.target(t)["triple"].startswith("spirv")), target)
            report = verify(space, target, jobs=args.jobs, bench=args.bench, rounds=args.rounds,
                            cache=Path(args.cache) if args.cache else None)
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                for row in report["configs"]:
                    print("%s %s" % ("PASS" if row["ok"] else "FAIL", " ".join(
                        "%s=%s" % kv for kv in row["config"].items())))
                    for line in row["runs"]:
                        print("    " + line)
                print("negative control (short grid): %s"
                      % ("caught" if report["control_caught"] else "NOT CAUGHT"))
                for t in report["timings"]:
                    for i, config in enumerate(t["order"]):
                        print("variant %d: %s" % (i, config))
                    print(t["output"])
            return 0 if report["ok"] else 1

        if args.verb == "lint":
            findings = lint(space, target)
            if args.json:
                print(json.dumps({"ok": not findings, "findings": findings}, indent=2))
            else:
                for f in findings:
                    print(f)
                if not findings:
                    print("lint ok: %s" % space.kernel)
            return 0 if not findings else 1
    except SpaceError as exc:
        print("vein-tune: %s" % exc, file=sys.stderr)
        return 2
    except ToolchainError as exc:
        print("vein-tune: %s" % exc, file=sys.stderr)
        return 3

    return 2


if __name__ == "__main__":
    sys.exit(main())
