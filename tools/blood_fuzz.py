#!/usr/bin/env python3
"""R02: differential fuzzer and delta-shrinker for Blood.

The `typed` family (`blood_fuzz_typed.py`) composes random types, functions and
control flow, and computes each program's result with its own Python model. The
other families are templates with random parameters.

* A program with a deliberate ownership violation must be refused, for `typed`
  with the diagnostic of the rule it breaks. Acceptance is a finding.
* Any other program runs on native `--dev` (-O0), the VM, `--release` (-O3),
  `--asan` and `--release --asan`. All must agree with each other, and `typed`
  programs also with the model. Refusing a valid `typed` program is a finding.

The GPU lanes live in `blood_fuzz_gpu.py` (SPIR-V on lavapipe, AMDGCN on
`gfx1151`), which fuzzes compute kernels against its own model; see R02 in
`docs/research-experiments.md`.

There is no UBSan lane: Blood's `--ubsan` instruments only linked C/Obj-C and
leaves Blood's own IR unchanged. `--self-test` feeds the oracle known-bad
programs, including a use-after-free read by Blood code, and fails if any lane
misses its control.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable


sys.path.insert(0, str(Path(__file__).resolve().parent))
import blood_fuzz_typed  # noqa: E402

BLOOD_BIN_DEFAULT = os.path.expanduser("~/.blood/bin/blood")

ICE_PATTERNS = (
    "panicked at",
    "internal compiler error",
    "ICE:",
    "SIGSEGV",
    "SIGABRT",
    "SIGBUS",
    "segmentation fault",
    "unreachable",
    "stack overflow",
)

ASAN_PATTERNS = (
    "AddressSanitizer",
    "ERROR: LeakSanitizer",
    "heap-use-after-free",
    "heap-buffer-overflow",
    "stack-buffer-overflow",
    "stack-use-after-return",
    "stack-use-after-scope",
    "SEGV on unknown address",
)

UBSAN_PATTERNS = (
    "UndefinedBehaviorSanitizer",
    "runtime error:",
)


@dataclass
class GeneratedCase:
    seed: int
    family: str
    helpers: str
    body: str  # must end with `let __res: i64 = ...`
    must_reject: bool = False  # holds a deliberate ownership violation
    rules: tuple[str, ...] = ()  # diagnostics that refuse it for the right reason; empty: any
    program: blood_fuzz_typed.Program | None = field(default=None, compare=False)
    model: int | None = None  # result computed without Blood

    @property
    def lanes(self) -> dict[str, list[str]]:
        """The VM refuses atomics: "host effects require native execution"."""
        return {k: v for k, v in LANES.items() if k != "vm" or "Atomic<" not in self.helpers}


@dataclass
class Finding:
    signature: str
    kind: str
    seed: int
    family: str
    blood_version: str
    oracle_cmd: str
    summary: str
    original_lines: int
    shrunk_lines: int
    source: str
    oracle_output: str


def blood_env() -> dict[str, str]:
    env = os.environ.copy()
    blood_dir = os.path.expanduser("~/.blood/bin")
    path = env.get("PATH", "")
    if blood_dir not in path.split(os.pathsep):
        env["PATH"] = f"{blood_dir}{os.pathsep}{path}" if path else blood_dir
    env["BLOOD_NO_VERDICT_CACHE"] = "1"
    return env


def get_blood_version(blood_bin: str) -> str:
    proc = subprocess.run(
        [blood_bin, "--version"],
        capture_output=True,
        text=True,
        env=blood_env(),
        timeout=15,
    )
    return (proc.stdout or proc.stderr).strip()


# ---------------------------------------------------------------------------
# Program generators (6 adversarial families)
# ---------------------------------------------------------------------------


def _gen_own_slice(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"f{idx}"
    helpers = f"""
struct Pair_{tag} {{
    a: Vec<i64>,
    b: Vec<i64>,
    k: i64,
}}

fn bump_vec_{tag}(mut v: Vec<i64>, delta: i64) -> i64 {{
    v.push(delta)
    let acc = 0i64
    let i = 0u64
    while i < v.len() {{
        acc = acc + v[i]
        i = i + 1
    }}
    acc
}}

fn consume_pair_{tag}(move p: Pair_{tag}) -> i64 {{
    let s = p.k
    if p.a.len() > 0 {{ s = s + p.a[0] }}
    if p.b.len() > 0 {{ s = s + p.b[p.b.len() - 1] }}
    s
}}

fn slice_sum_{tag}(xs: [i64]) -> i64 {{
    let acc = 0i64
    let i = 0u64
    while i < xs.len() {{
        acc = acc + xs[i] * (i.to_i64() + 1)
        i = i + 1
    }}
    acc
}}
"""
    init_vals = [rng.randint(-15, 25) for _ in range(rng.randint(3, 7))]
    branch_cond = rng.choice(["acc > 0", "acc % 2 == 0", "p.k < 10", "p.a.len() > 2"])
    use_replace = rng.choice([True, False])
    use_loop_refill = rng.choice([True, False])
    n_iters = rng.randint(2, 5)
    delta1 = rng.randint(-10, 15)
    delta2 = rng.randint(-10, 15)

    lines = [
        "    let v = Vec.new()",
    ]
    for x in init_vals:
        lines.append(f"    v.push({x}i64)")
    lines.extend(
        [
            "    let w = Vec.new()",
            f"    w.push({rng.randint(1, 9)}i64)",
            f"    w.push({rng.randint(-9, 9)}i64)",
            f"    let p = Pair_{tag} {{ a: move v, b: move w, k: {rng.randint(-5, 15)}i64 }}",
            f"    let acc = bump_vec_{tag}(mut p.a, {delta1}i64)",
            f"    acc = acc + slice_sum_{tag}(p.a[1..p.a.len()])",
        ]
    )
    if use_replace:
        lines.extend(
            [
                "    let fresh = Vec.new()",
                f"    fresh.push({delta2}i64)",
                "    let old_b = std.mem.replace(mut p.b, move fresh)",
                f"    acc = acc + bump_vec_{tag}(mut old_b, 3i64)",
            ]
        )
    if use_loop_refill:
        lines.extend(
            [
                "    let step = 0i64",
                f"    while step < {n_iters}i64 {{",
                "        let moved = p.a",
                "        moved.push(step * 7i64)",
                "        p.a = move moved",
                "        acc = acc + p.a[p.a.len() - 1]",
                "        step = step + 1",
                "    }",
            ]
        )
    lines.extend(
        [
            f"    if {branch_cond} {{",
            "        let tmp = std.mem.take(mut p.b)",
            "        tmp.push(acc % 17)",
            "        p.b = move tmp",
            "        acc = acc + p.b.len().to_i64()",
            "    } else {",
            f"        acc = acc - bump_vec_{tag}(mut p.b, {delta2}i64)",
            "    }",
            f"    let __res: i64 = acc + consume_pair_{tag}(move p)",
        ]
    )
    return GeneratedCase(seed=0, family="own_slice", helpers=helpers, body="\n".join(lines))


def _gen_enum_match(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"e{idx}"
    helpers = f"""
@derive(Copy)
struct Small_{tag} {{ x: i64, y: i64 }}

enum Node_{tag} {{
    Empty,
    Leaf {{ v: Small_{tag} }},
    Bag {{ items: Vec<i64>, bias: i64 }},
}}

fn mk_node_{tag}(k: i64) -> Node_{tag} {{
    if k % 3 == 0 {{
        Node_{tag}.Empty
    }} else if k % 3 == 1 {{
        Node_{tag}.Leaf {{ v: Small_{tag} {{ x: k, y: k * 2 - 3 }} }}
    }} else {{
        let xs = Vec.new()
        xs.push(k)
        xs.push(k + 5)
        xs.push(k * 3)
        Node_{tag}.Bag {{ items: move xs, bias: k - 1 }}
    }}
}}

fn score_node_{tag}(move n: Node_{tag}) -> i64 {{
    match n {{
        Node_{tag}.Empty => 7i64,
        Node_{tag}.Leaf {{ v }} => v.x * 3 - v.y,
        Node_{tag}.Bag {{ items, bias }} => {{
            let s = bias
            let i = 0u64
            while i < items.len() {{
                s = s + items[i]
                i = i + 1
            }}
            s
        }}
    }}
}}
"""
    start_k = rng.randint(0, 12)
    rounds = rng.randint(3, 6)
    use_if_is = rng.choice([True, False])
    use_rebind = rng.choice([True, False])

    lines = [
        "    let total = 0i64",
        f"    let r = {start_k}i64",
        f"    while r < {start_k + rounds}i64 {{",
        f"        let cur = mk_node_{tag}(r)",
    ]
    if use_if_is:
        lines.extend(
            [
                f"        if cur is Node_{tag}.Leaf {{ v }} {{",
                "            total = total + v.x + v.y",
                "        } else {",
                f"            total = total + score_node_{tag}(move cur)",
                "        }",
            ]
        )
    else:
        lines.extend(
            [
                "        let delta = match cur {",
                f"            Node_{tag}.Empty => r + 1,",
                f"            Node_{tag}.Leaf {{ v }} => v.x - v.y,",
                f"            Node_{tag}.Bag {{ items, bias }} => {{",
                "                let local = bias",
                "                if items.len() > 1 { local = local + items[1] }",
                "                local",
                "            }",
                "        }",
                "        total = total + delta",
            ]
        )
    if use_rebind:
        lines.extend(
            [
                f"        let n2 = mk_node_{tag}(r + 2)",
                f"        let n3 = mk_node_{tag}(r + 1)",
                f"        total = total + score_node_{tag}(move n2) - score_node_{tag}(move n3)",
            ]
        )
    lines.extend(
        [
            "        r = r + 1",
            "    }",
            "    let __res: i64 = total",
        ]
    )
    return GeneratedCase(seed=0, family="enum_match", helpers=helpers, body="\n".join(lines))


def _gen_closure_hof(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"c{idx}"
    helpers = f"""
fn apply2_{tag}(x: i64, f: i64 -> i64) -> i64 {{
    f(f(x))
}}

fn fold_vec_{tag}(xs: [i64], init: i64, f: (i64, i64) -> i64) -> i64 {{
    let acc = init
    let i = 0u64
    while i < xs.len() {{
        acc = f(acc, xs[i])
        i = i + 1
    }}
    acc
}}
"""
    k1 = rng.randint(-7, 13)
    k2 = rng.randint(1, 9)
    seed_x = rng.randint(-10, 20)
    vals = [rng.randint(-10, 10) for _ in range(rng.randint(3, 6))]
    lines = [
        f"    let bias = {k1}i64",
        f"    let scale = {k2}i64",
        f"    let a = apply2_{tag}({seed_x}i64, {{ v => v * scale + bias }})",
        "    let xs = Vec.new()",
    ]
    for v in vals:
        lines.append(f"    xs.push({v}i64)")
    lines.extend(
        [
            f"    let b = fold_vec_{tag}(xs[0..xs.len()], a, {{ acc, el => acc + el * scale - bias }})",
            "    let __res: i64 = a + b",
        ]
    )
    return GeneratedCase(seed=0, family="closure_hof", helpers=helpers, body="\n".join(lines))


def _gen_fail_errdefer(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"d{idx}"
    thresh = rng.randint(2, 6)
    helpers = f"""
struct BoomA_{tag} {{ code: i64 }}
struct BoomB_{tag} {{ code: i64 }}

fn step_fail_{tag}(x: i64, mut log: Vec<i64>) -> i64 fails {{ BoomA_{tag}, BoomB_{tag} }} {{
    defer {{ log.push(100i64 + x) }}
    errdefer {{ log.push(-200i64 - x) }}
    if x == {thresh}i64 {{
        fail BoomA_{tag} {{ code: x * 3 }}
    }}
    if x == {thresh + 2}i64 {{
        fail BoomB_{tag} {{ code: x * 5 }}
    }}
    log.push(x * 2)
    x * 10 + 1
}}
"""
    n_steps = rng.randint(thresh + 3, thresh + 6)
    lines = [
        "    let log = Vec.new()",
        "    let acc = 0i64",
        "    let i = 0i64",
        f"    while i < {n_steps}i64 {{",
        "        let got = try {",
        f"            step_fail_{tag}(i, mut log)?",
        "        } catch {",
        f"            BoomA_{tag} {{ code }} => code + 11,",
        f"            BoomB_{tag} {{ code }} => -code - 7,",
        "        }",
        "        acc = acc + got",
        "        i = i + 1",
        "    }",
        "    let j = 0u64",
        "    while j < log.len() {",
        "        acc = acc + log[j] * (j.to_i64() + 1)",
        "        j = j + 1",
        "    }",
        "    let __res: i64 = acc",
    ]
    return GeneratedCase(seed=0, family="fail_errdefer", helpers=helpers, body="\n".join(lines))


def _gen_arith_wrap(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"a{idx}"
    edges = [
        "0i64",
        "1i64",
        "-1i64",
        "7i64",
        "-7i64",
        "2147483647i64",
        "-2147483648i64",
        "9223372036854775807i64",
        "-9223372036854775807i64",
    ]
    init_a = rng.choice(edges)
    init_b = rng.choice(edges)
    iters = rng.randint(4, 10)
    shifts = [rng.randint(0, 62) for _ in range(3)]
    helpers = f"""
@overflow(wrap)
fn mix_{tag}(a: i64, b: i64, rounds: i64) -> i64 {{
    let x = a
    let y = b
    let i = 0i64
    while i < rounds {{
        let t = (x * 6364136223846793005i64) + (y ^ (i * 1442695040888963407i64))
        let u = (t >> {shifts[0]}) ^ (x << {shifts[1] % 31})
        let d = (i % 5) + 1
        let q = (y / d) + (y % d)
        x = u + q
        y = (y * 3i64) - (t >> {shifts[2] % 31})
        i = i + 1
    }}
    x ^ y
}}
"""
    lines = [
        f"    let r1 = mix_{tag}({init_a}, {init_b}, {iters}i64)",
        f"    let r2 = mix_{tag}(r1, {rng.choice(edges)}, {rng.randint(2, 6)}i64)",
        "    let f = (r1 % 1000).to_f64() / 3.0",
        "    let fi = (f * 100.0).to_i64()",
        "    let __res: i64 = r1 ^ r2 ^ fi",
    ]
    return GeneratedCase(seed=0, family="arith_wrap", helpers=helpers, body="\n".join(lines))


def _gen_cfg_shadow(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"g{idx}"
    limit = rng.randint(4, 9)
    helpers = f"""
fn rec_acc_{tag}(n: i64, move v: Vec<i64>) -> i64 {{
    if n <= 0 {{
        let s = 0i64
        let i = 0u64
        while i < v.len() {{
            s = s + v[i]
            i = i + 1
        }}
        return s
    }}
    v.push(n * n)
    rec_acc_{tag}(n - 1, move v)
}}
"""
    k = rng.randint(1, 5)
    lines = [
        "    let outer = 0i64",
        "    let i = 0i64",
        f"    let loop_val = loop {{",
        f"        if i >= {limit}i64 {{ break outer }}",
        "        let v = Vec.new()",
        "        v.push(i)",
        "        let inner = {",
        f"            let outer = i * {k}i64",
        "            if i % 2 == 0 {",
        "                outer + 3",
        "            } else {",
        "                let outer = outer - 5",
        "                outer * 2",
        "            }",
        "        }",
        "        outer = outer + inner + rec_acc_" + tag + "(i % 4, move v)",
        "        i = i + 1",
        "    }",
        "    let __res: i64 = loop_val + outer",
    ]
    return GeneratedCase(seed=0, family="cfg_shadow", helpers=helpers, body="\n".join(lines))


def _gen_str_view_cow(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"s{idx}"
    helpers = f"""
struct StrPair_{tag} {{
    left: str,
    right: str,
}}

fn view_score_{tag}(a: str, b: str) -> i64 {{
    let s = a.len().to_i64() * 7 + b.len().to_i64() * 13
    if a.len() >= 2 && b.len() >= 2 {{
        let va = a[0..2]
        let vb = b[1..b.len()]
        s = s + va.byte(0).to_i64() * 3 + vb.byte(vb.len() - 1).to_i64() * 5
    }}
    s
}}

fn mut_append_{tag}(mut s: str, extra: str) -> i64 {{
    s = std.text.concat(s, extra)
    s.len().to_i64()
}}
"""
    words = ["alpha", "beta", "gamma", "delta", "vein", "blood", "kz", "x"]
    w1 = rng.choice(words)
    w2 = rng.choice(words)
    w3 = rng.choice(words)
    rounds = rng.randint(2, 5)
    lines = [
        f'    let sp = StrPair_{tag} {{ left: std.text.concat("{w1}", "{w2}"), right: std.text.concat("{w2}", "{w3}") }}',
        f"    let acc = view_score_{tag}(sp.left, sp.right)",
        "    let bag = Vec.new()",
        f'    bag.push(std.text.concat("{w1}", "!"))',
        f'    bag.push(std.text.concat("{w3}", "?"))',
        "    let i = 0i64",
        f"    while i < {rounds}i64 {{",
        f'        acc = acc + mut_append_{tag}(mut sp.left, "{w3}")',
        f'        let prev = std.mem.replace(mut sp.right, std.text.concat("{w1}", "{w2}"))',
        "        bag.push(move prev)",
        "        i = i + 1",
        "    }",
        "    let j = 0u64",
        "    while j < bag.len() {",
        f"        acc = acc + view_score_{tag}(bag[j], sp.left)",
        "        j = j + 1",
        "    }",
        "    let __res: i64 = acc",
    ]
    return GeneratedCase(seed=0, family="str_view_cow", helpers=helpers, body="\n".join(lines))


def _gen_nested_vec_mut(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"m{idx}"
    helpers = f"""
fn row_sum_{tag}(v: Vec<i64>) -> i64 {{
    let s = 0i64
    let i = 0u64
    while i < v.len() {{
        s = s + v[i]
        i = i + 1
    }}
    s
}}

fn bump_grid_{tag}(mut g: Vec<Vec<i64>>, k: i64) -> i64 {{
    let total = 0i64
    let i = 0u64
    while i < g.len() {{
        g[i].push(k + i.to_i64())
        total = total + row_sum_{tag}(g[i])
        i = i + 1
    }}
    total
}}
"""
    rows = rng.randint(2, 5)
    cols = rng.randint(2, 5)
    k = rng.randint(-10, 20)
    lines = [
        "    let g: Vec<Vec<i64>> = Vec.new()",
        "    let r = 0i64",
        f"    while r < {rows}i64 {{",
        "        let row = Vec.new()",
        "        let c = 0i64",
        f"        while c < {cols}i64 {{",
        f"            row.push(r * 10 + c + {k}i64)",
        "            c = c + 1",
        "        }",
        "        g.push(move row)",
        "        r = r + 1",
        "    }",
        f"    let a = bump_grid_{tag}(mut g, {rng.randint(-5, 15)}i64)",
        "    let empty_row: Vec<i64> = Vec.new()",
        "    let taken = std.mem.replace(mut g[0], move empty_row)",
        "    taken.push(a % 97)",
        "    g[0] = move taken",
        f"    let b = bump_grid_{tag}(mut g, {rng.randint(1, 9)}i64)",
        "    let __res: i64 = a + b",
    ]
    return GeneratedCase(seed=0, family="nested_vec_mut", helpers=helpers, body="\n".join(lines))


def _gen_loop_defer_unwind(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"u{idx}"
    fail_at = rng.randint(1, 4)
    break_at = rng.randint(fail_at + 1, fail_at + 4)
    helpers = f"""
struct LoopErr_{tag} {{ v: i64 }}

fn inner_work_{tag}(n: i64, mut trace: Vec<i64>) -> i64 fails {{ LoopErr_{tag} }} {{
    let acc = 0i64
    let i = 0i64
    while i < n {{
        defer {{ trace.push(1000i64 + i) }}
        errdefer {{ trace.push(-5000i64 - i) }}
        let tmp = Vec.new()
        tmp.push(i * 3)
        if i == {fail_at}i64 {{
            fail LoopErr_{tag} {{ v: acc + tmp[0] }}
        }}
        if i == {break_at}i64 {{
            break
        }}
        acc = acc + tmp[0] + 1
        i = i + 1
    }}
    acc
}}
"""
    lines = [
        "    let trace = Vec.new()",
        "    let total = 0i64",
        "    let k = 0i64",
        f"    while k < {break_at + 2}i64 {{",
        "        let r = try {",
        f"            inner_work_{tag}(k, mut trace)?",
        "        } catch {",
        f"            LoopErr_{tag} {{ v }} => -v - 13,",
        "        }",
        "        total = total + r",
        "        k = k + 1",
        "    }",
        "    let j = 0u64",
        "    while j < trace.len() {",
        "        total = total + trace[j] * (j.to_i64() + 1)",
        "        j = j + 1",
        "    }",
        "    let __res: i64 = total",
    ]
    return GeneratedCase(seed=0, family="loop_defer_unwind", helpers=helpers, body="\n".join(lines))


def _gen_int_width_edge(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"w{idx}"
    v1 = rng.choice([-1, 0, 1, 127, -128, 255, 32767, -32768, 65535, 2147483647, -2147483648])
    v2 = rng.choice([-1, 0, 1, 127, -128, 255, 32767, -32768, 65535, 2147483647, -2147483648])
    sh = rng.randint(0, 7)
    helpers = f"""
@overflow(wrap)
fn narrow_mix_{tag}(x: i64, y: i64) -> i64 {{
    let a32 = x.to_i32()
    let b32 = y.to_i32()
    let c32 = (a32 * 3i32) ^ (b32 >> {sh})
    let u32v = c32.to_u32()
    let u16v = u32v.to_u16()
    let i8v = c32.to_i8()
    let u8v = u32v.to_u8()
    c32.to_i64() + u32v.to_i64() + u16v.to_i64() + i8v.to_i64() + u8v.to_i64()
}}
"""
    lines = [
        f"    let a = narrow_mix_{tag}({v1}i64, {v2}i64)",
        f"    let b = narrow_mix_{tag}(a, {v1}i64 ^ {v2}i64)",
        "    let __res: i64 = a ^ b",
    ]
    return GeneratedCase(seed=0, family="int_width_edge", helpers=helpers, body="\n".join(lines))


def _gen_effect_service_combo(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"sv{idx}"
    base = rng.randint(1, 20)
    inner = rng.randint(-15, 15)
    fail_on = rng.randint(2, 5)
    helpers = f"""
service Counter_{tag} {{
    fn add(n: i64) -> i64
}}

layer OuterCounter_{tag}: Counter_{tag} {{
    let acc: i64 = {base}i64
    fn add(n: i64) -> i64 {{
        acc + n * 3
    }}
}}

layer InnerCounter_{tag}: Counter_{tag} {{
    let acc: i64 = {inner}i64
    fn add(n: i64) -> i64 {{
        acc + n + 7
    }}
}}

struct SvcErr_{tag} {{ v: i64 }}

fn use_svc_{tag}(k: i64, mut log: Vec<i64>) -> i64 needs {{ Counter_{tag} }} fails {{ SvcErr_{tag} }} {{
    defer {{ log.push(k + 50) }}
    errdefer {{ log.push(-k - 90) }}
    let a = Counter_{tag}.add(k)
    if k == {fail_on}i64 {{
        fail SvcErr_{tag} {{ v: a }}
    }}
    let b = provide {{ InnerCounter_{tag} }} {{
        Counter_{tag}.add(k * 2) + Counter_{tag}.add(1i64)
    }}
    a + b
}}
"""
    lines = [
        "    let log = Vec.new()",
        "    let total = 0i64",
        f"    let res = provide {{ OuterCounter_{tag} }} {{",
        "        let i = 0i64",
        f"        while i < {fail_on + 3}i64 {{",
        "            let step = try {",
        f"                use_svc_{tag}(i, mut log)?",
        "            } catch {",
        f"                SvcErr_{tag} {{ v }} => -v - 1,",
        "            }",
        "            total = total + step",
        "            i = i + 1",
        "        }",
        "        total",
        "    }",
        "    let j = 0u64",
        "    while j < log.len() {",
        "        res = res + log[j] * (j.to_i64() + 1)",
        "        j = j + 1",
        "    }",
        "    let __res: i64 = res",
    ]
    return GeneratedCase(seed=0, family="effect_service_combo", helpers=helpers, body="\n".join(lines))


def _gen_generic_enum_closure(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"ge{idx}"
    k = rng.randint(-9, 15)
    helpers = f"""
enum Either_{tag}<L, R> {{
    Left {{ v: L }},
    Right {{ v: R }},
}}

struct Wrap_{tag}<T> {{
    item: T,
    tag: i64,
}}

fn unwrap_or_{tag}<T>(move e: Either_{tag}<T, i64>, f: T -> i64) -> i64 {{
    match e {{
        Either_{tag}.Left {{ v }} => f(v),
        Either_{tag}.Right {{ v }} => v * 2 + 1,
    }}
}}
"""
    rounds = rng.randint(3, 6)
    lines = [
        "    let acc = 0i64",
        "    let i = 0i64",
        f"    while i < {rounds}i64 {{",
        "        let v = Vec.new()",
        f"        v.push(i + {k}i64)",
        "        v.push(i * 3 - 2)",
        f"        let w = Wrap_{tag} {{ item: move v, tag: i + 1 }}",
        f"        let e1: Either_{tag}<Wrap_{tag}<Vec<i64>>, i64> = if i % 2 == 0 {{",
        f"            Either_{tag}.Left {{ v: move w }}",
        "        } else {",
        f"            Either_{tag}.Right {{ v: w.tag * 5 + w.item[0] }}",
        "        }",
        f"        acc = acc + unwrap_or_{tag}(move e1, {{ ww => ww.tag + ww.item[0] + ww.item[1] }})",
        "        i = i + 1",
        "    }",
        "    let __res: i64 = acc",
    ]
    return GeneratedCase(seed=0, family="generic_enum_closure", helpers=helpers, body="\n".join(lines))


def _gen_float_edge_bits(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"fl{idx}"
    vals = ["0.0", "-0.0", "1.0", "-1.0", "0.5", "1e-300", "1e300", "3.141592653589793", "-12345.6789"]
    a = rng.choice(vals)
    b = rng.choice(vals)
    c = rng.choice(vals)
    helpers = f"""
fn fp_score_{tag}(x: f64, y: f64, z: f64) -> i64 {{
    let acc = 0i64
    let s1 = x + y
    let s2 = (x * y) - z
    if s1 == s1 {{ acc = acc + 1 }}
    if s1 < s2 {{ acc = acc + 2 }}
    if s1 <= s2 {{ acc = acc + 4 }}
    if s1 > s2 {{ acc = acc + 8 }}
    if s1 >= s2 {{ acc = acc + 16 }}
    if s1 != s2 {{ acc = acc + 32 }}
    let nan: f64 = 0.0 / 0.0
    if nan == nan {{ acc = acc + 64 }}
    if nan != nan {{ acc = acc + 128 }}
    if nan < 0.0 {{ acc = acc + 256 }}
    if nan > 0.0 {{ acc = acc + 512 }}
    let nz: f64 = -0.0
    if nz == 0.0 {{ acc = acc + 1024 }}
    let inf: f64 = 1.0 / 0.0
    if inf > 1e300 {{ acc = acc + 2048 }}
    if -inf < -1e300 {{ acc = acc + 4096 }}
    let f32v = s1.to_f32()
    let back = f32v.to_f64()
    if back == back {{ acc = acc + 8192 }}
    acc
}}
"""
    lines = [
        f"    let r1 = fp_score_{tag}({a}, {b}, {c})",
        f"    let r2 = fp_score_{tag}({c}, {a}, {b})",
        "    let __res: i64 = r1 * 17 + r2",
    ]
    return GeneratedCase(seed=0, family="float_edge_bits", helpers=helpers, body="\n".join(lines))


def _gen_map_rebind_combo(rng: random.Random, idx: int) -> GeneratedCase:
    keys = ["k0", "k1", "k2", "k3", "k4"]
    ops = rng.randint(5, 10)
    lines = [
        "    let m: Map<str, Vec<i64>> = Map.new()",
        "    let acc = 0i64",
    ]
    for step in range(ops):
        key = rng.choice(keys)
        val = rng.randint(-20, 40)
        lines.extend(
            [
                "    let found = try {",
                f'        let existing = m.get("{key}")?',
                f"        existing.len().to_i64() * 3 + {val}i64",
                "    } catch {",
                "        std.NotFound { .. } => {",
                "            let nv = Vec.new()",
                f"            nv.push({val}i64)",
                f"            nv.push({val + step}i64)",
                f'            m.insert("{key}", move nv)',
                "            0i64",
                "        }",
                "    }",
                "    acc = acc + found",
            ]
        )
    lines.extend(
        [
            "    let rem_sum = if m.remove(\"" + rng.choice(keys) + "\") is .Some(removed) {",
            "        let s = 0i64",
            "        let i = 0u64",
            "        while i < removed.len() {",
            "            s = s + removed[i]",
            "            i = i + 1",
            "        }",
            "        s",
            "    } else {",
            "        -1i64",
            "    }",
            "    let __res: i64 = acc + rem_sum + m.len().to_i64() * 100",
        ]
    )
    return GeneratedCase(seed=0, family="map_rebind_combo", helpers="", body="\n".join(lines))


def _gen_arena_slice_escape(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"ar{idx}"
    n = rng.randint(4, 32)
    init_v = rng.randint(-10, 20)
    mutate_nested = rng.choice([True, False])
    try_alias = rng.choice([True, False])
    helpers = f"""
fn fill_two_{tag}(mut a: [i64], mut b: [i64], k: i64) -> i64 {{
    if a.len() > 0 {{ a[0] = k }}
    if b.len() > 0 {{ b[b.len() - 1] = k * 2 }}
    let s = 0i64
    let i = 0u64
    while i < a.len() {{ s = s + a[i]; i = i + 1 }}
    let j = 0u64
    while j < b.len() {{ s = s + b[j]; j = j + 1 }}
    s
}}

fn mk_arena_sum_{tag}(n: u64, init: i64) -> i64 needs {{ std.mem.Arena }} {{
    let a = std.slice.new<i64>(n, init)
    let b = std.slice.new<i64>(n, init + 3)
    let i = 0u64
    while i < n {{
        a[i] = init + i.to_i64() * 2
        b[i] = init - i.to_i64()
        i = i + 1
    }}
    fill_two_{tag}(mut a, mut b, init + 7)
}}
"""
    lines = [
        "    let total = provide { std.mem.Arena } {",
        f"        let s1 = mk_arena_sum_{tag}({n}u64, {init_v}i64)",
    ]
    if mutate_nested:
        lines.extend(
            [
                "        let s2 = provide { std.mem.Arena } {",
                f"            let inner = std.slice.new<i64>({n // 2 + 2}u64, {init_v - 1}i64)",
                "            inner[0] = s1 % 97",
                "            inner[0] + inner.len().to_i64()",
                "        }",
                "        s1 + s2",
            ]
        )
    elif try_alias:
        # Adversarial: attempt to pass the same arena slice twice as mut (should be rejected;
        # if accepted, ASan/UBSan/noalias/differential oracle catches it!)
        lines.extend(
            [
                f"        let buf = std.slice.new<i64>({n}u64, {init_v}i64)",
                f"        s1 + fill_two_{tag}(mut buf, mut buf, 11i64)",
            ]
        )
    else:
        lines.append("        s1")
    lines.extend(
        [
            "    }",
            "    let __res: i64 = total",
        ]
    )
    return GeneratedCase(seed=0, family="arena_slice_escape", helpers=helpers, body="\n".join(lines), must_reject=try_alias and not mutate_nested)


def _gen_view_reborrow_stress(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"vr{idx}"
    realloc_n = rng.randint(24, 64)
    mode = rng.choice(["safe_view", "view_then_realloc_use", "sibling_view_mut", "callback_after_if_is"])
    helpers = f"""
struct VBox_{tag} {{
    name: str,
    nums: Vec<i64>,
}}

fn borrow_name_{tag}(b: VBox_{tag}) -> view str from {{ b }} {{ b.name }}
fn call_cb_{tag}(f: () -> i64) -> i64 {{ f() }}
"""
    lines = [
        f'    let bx = VBox_{tag} {{ name: std.text.concat("hello_", "world"), nums: Vec.new() }}',
        "    bx.nums.push(10i64)",
        "    bx.nums.push(20i64)",
        "    let acc = 0i64",
    ]
    if mode == "safe_view":
        lines.extend(
            [
                f"    let vn = borrow_name_{tag}(bx)",
                "    acc = vn.byte(vn.len() - 1).to_i64() * 5 + bx.nums[0]",
                f"    let i = 0i64",
                f"    while i < {realloc_n}i64 {{ bx.nums.push(i); i = i + 1 }}",
                "    acc = acc + bx.nums[bx.nums.len() - 1]",
            ]
        )
    elif mode == "view_then_realloc_use":
        # Adversarial: take a view of bx.name, overwrite bx.name (freeing old buffer), then read view!
        lines.extend(
            [
                f"    let vn = borrow_name_{tag}(bx)",
                '    bx.name = std.text.concat(bx.name, "_reallocated_long_suffix_1234567890")',
                "    acc = vn.byte(vn.len() - 1).to_i64() + bx.name.len().to_i64()",
            ]
        )
    elif mode == "sibling_view_mut":
        # A direct field view leaves siblings writable; a view returned by a call locks the whole struct.
        lines.extend(
            [
                f"    let vn = bx.name[0..3]",
                "    let i = 0i64",
                f"    while i < {realloc_n}i64 {{ bx.nums.push(i * 3); i = i + 1 }}",
                "    acc = vn.byte(vn.len() - 1).to_i64() + bx.nums[bx.nums.len() - 1]",
            ]
        )
    else:
        # Callback after `if x is .Some(v)` pattern
        lines.extend(
            [
                "    let opt: Option<Vec<i64>> = Option.Some { value: Vec.new() }",
                "    if opt is .Some(v) {",
                f"        acc = call_cb_{tag}({{ => v.len().to_i64() + bx.nums[1] }})",
                "    }",
                "    if opt is .Some(v2) {",
                "        acc = acc + v2.len().to_i64()",
                "    }",
            ]
        )
    lines.append("    let __res: i64 = acc")
    return GeneratedCase(seed=0, family="view_reborrow_stress", helpers=helpers, body="\n".join(lines), must_reject=mode == "view_then_realloc_use")


def _gen_recursive_enum_drop(rng: random.Random, idx: int) -> GeneratedCase:
    tag = f"re{idx}"
    depth = rng.randint(3, 6)
    fail_depth = rng.randint(1, depth)
    helpers = f"""
enum Tree_{tag} {{
    Leaf {{ label: str, val: i64 }},
    Node {{ kids: Vec<Tree_{tag}>, bias: i64 }},
}}

struct TreeErr_{tag} {{ at: i64 }}

fn build_tree_{tag}(d: i64) -> Tree_{tag} {{
    if d <= 0 {{
        return Tree_{tag}.Leaf {{ label: std.text.concat("leaf", "_x"), val: d + 7 }}
    }}
    let kids: Vec<Tree_{tag}> = Vec.new()
    kids.push(build_tree_{tag}(d - 1))
    kids.push(Tree_{tag}.Leaf {{ label: std.text.concat("sib", "_y"), val: d * 3 }})
    Tree_{tag}.Node {{ kids: move kids, bias: d * 5 }}
}}

fn eval_tree_{tag}(move t: Tree_{tag}, fail_on: i64, mut drops: Vec<i64>) -> i64 fails {{ TreeErr_{tag} }} {{
    defer {{ drops.push(1i64) }}
    errdefer {{ drops.push(-9i64) }}
    match t {{
        Tree_{tag}.Leaf {{ label, val }} => label.len().to_i64() + val,
        Tree_{tag}.Node {{ kids, bias }} => {{
            if bias == fail_on * 5 {{
                fail TreeErr_{tag} {{ at: bias }}
            }}
            let acc = bias
            let k = kids
            while k.len() > 0 {{
                let child = try {{ k.pop()? }} catch {{ std.NotFound {{ .. }} => break }}
                acc = acc + eval_tree_{tag}(move child, fail_on, mut drops)?
            }}
            acc
        }}
    }}
}}
"""
    lines = [
        "    let drops = Vec.new()",
        f"    let t1 = build_tree_{tag}({depth}i64)",
        "    let a = try {",
        f"        eval_tree_{tag}(move t1, {fail_depth}i64, mut drops)?",
        "    } catch {",
        f"        TreeErr_{tag} {{ at }} => -at - 3,",
        "    }",
        f"    let t2 = build_tree_{tag}({depth - 1}i64)",
        "    let b = try {",
        f"        eval_tree_{tag}(move t2, 999i64, mut drops)?",
        "    } catch {",
        f"        TreeErr_{tag} {{ at }} => at,",
        "    }",
        "    let s = a + b",
        "    let i = 0u64",
        "    while i < drops.len() { s = s + drops[i] * (i.to_i64() + 1); i = i + 1 }",
        "    let __res: i64 = s",
    ]
    return GeneratedCase(seed=0, family="recursive_enum_drop", helpers=helpers, body="\n".join(lines))


def _gen_random_own_program(rng: random.Random, idx: int) -> GeneratedCase:
    """Stochastic statement-sequence synthesizer probing ownership, views, reallocs, and control flow."""
    tag = f"ro{idx}"
    helpers = f"""
struct Rec_{tag} {{
    v: Vec<i64>,
    s: str,
    n: i64,
}}

fn rd_vec_{tag}(v: Vec<i64>) -> i64 {{
    if v.len() == 0 {{ 0i64 }} else {{ v[0] + v[v.len() - 1] + v.len().to_i64() }}
}}

fn mut_vec_{tag}(mut v: Vec<i64>, x: i64) -> i64 {{
    v.push(x)
    v.len().to_i64()
}}

fn eat_vec_{tag}(move v: Vec<i64>) -> i64 {{
    rd_vec_{tag}(v)
}}

fn peek_str_{tag}(s: str) -> view str from {{ s }} {{
    if s.len() > 0 {{ s[0..1] }} else {{ s }}
}}
"""
    lines = [
        "    let a = Vec.new()",
        f"    a.push({rng.randint(-10, 10)}i64)",
        "    let b = Vec.new()",
        f"    b.push({rng.randint(-10, 10)}i64)",
        '    let s1 = std.text.concat("ab", "cd")',
        '    let s2 = std.text.concat("ef", "gh")',
        f"    let r = Rec_{tag} {{ v: Vec.new(), s: std.text.concat(\"x\", \"y\"), n: {rng.randint(1, 9)}i64 }}",
        "    r.v.push(5i64)",
        "    let acc = 0i64",
    ]
    must_reject = False
    n_stmts = rng.randint(6, 12)
    vecs = ["a", "b", "r.v"]
    strs = ["s1", "s2", "r.s"]
    for step in range(n_stmts):
        op = rng.choice(
            [
                "push",
                "push_realloc",
                "read_vec",
                "mut_vec",
                "replace_vec",
                "take_refill",
                "eat_refill",
                "view_str",
                "concat_str",
                "branch_move_refill",
                "loop_mut",
                "shadow_block",
                "defer_push",
            ]
        )
        v = rng.choice(vecs)
        s = rng.choice(strs)
        k = rng.randint(-15, 25)
        if op == "push":
            lines.append(f"    {v}.push({k}i64)")
        elif op == "push_realloc":
            lines.append(f"    let ri_{step} = 0i64")
            lines.append(f"    while ri_{step} < 20i64 {{ {v}.push(ri_{step} + {k}i64); ri_{step} = ri_{step} + 1 }}")
        elif op == "read_vec":
            lines.append(f"    acc = acc + rd_vec_{tag}({v})")
        elif op == "mut_vec":
            lines.append(f"    acc = acc + mut_vec_{tag}(mut {v}, {k}i64)")
        elif op == "replace_vec":
            lines.append(f"    let nv_{step} = Vec.new()")
            lines.append(f"    nv_{step}.push({k}i64)")
            lines.append(f"    let old_{step} = std.mem.replace(mut {v}, move nv_{step})")
            lines.append(f"    acc = acc + eat_vec_{tag}(move old_{step})")
        elif op == "take_refill":
            lines.append(f"    let tk_{step} = std.mem.take(mut {v})")
            lines.append(f"    tk_{step}.push({k}i64)")
            lines.append(f"    {v} = move tk_{step}")
        elif op == "eat_refill":
            lines.append(f"    acc = acc + eat_vec_{tag}(move {v})")
            lines.append(f"    let rf_{step} = Vec.new()")
            lines.append(f"    rf_{step}.push({k}i64)")
            lines.append(f"    {v} = move rf_{step}")
        elif op == "view_str":
            lines.append(f"    let vw_{step} = peek_str_{tag}({s})")
            if rng.random() < 0.25:
                must_reject = True
                # Deliberately mutate s while vw is still used after (probes compiler/own!)
                lines.append(f'    {s} = std.text.concat({s}, "_mutated_long_0123456789")')
            lines.append(f"    acc = acc + vw_{step}.byte(0).to_i64()")
        elif op == "concat_str":
            lines.append(f'    {s} = std.text.concat({s}, "z")')
            lines.append(f"    acc = acc + {s}.len().to_i64()")
        elif op == "branch_move_refill":
            lines.append(f"    if acc % 2 == 0 {{")
            lines.append(f"        let mv_{step} = {v}")
            lines.append(f"        mv_{step}.push({k}i64)")
            lines.append(f"        {v} = move mv_{step}")
            lines.append("    } else {")
            lines.append(f"        {v}.push({k + 1}i64)")
            lines.append("    }")
        elif op == "loop_mut":
            lines.append(f"    let li_{step} = 0i64")
            lines.append(f"    while li_{step} < 3i64 {{")
            lines.append(f"        acc = acc + mut_vec_{tag}(mut {v}, li_{step})")
            lines.append(f"        li_{step} = li_{step} + 1")
            lines.append("    }")
        elif op == "shadow_block":
            lines.append("    {")
            lines.append(f"        let a = Vec.new()")
            lines.append(f"        a.push({k}i64)")
            lines.append(f"        acc = acc + rd_vec_{tag}(a)")
            lines.append("    }")
        elif op == "defer_push":
            lines.append(f"    defer {{ {v}.push({k}i64) }}")

    lines.append(f"    let __res: i64 = acc + rd_vec_{tag}(a) + rd_vec_{tag}(b) + rd_vec_{tag}(r.v) + s1.len().to_i64() + s2.len().to_i64() + r.s.len().to_i64()")
    return GeneratedCase(seed=0, family="random_own_program", helpers=helpers, body="\n".join(lines), must_reject=must_reject)


def _gen_typed(rng: random.Random, idx: int) -> GeneratedCase:
    program = blood_fuzz_typed.generate(rng.randrange(2**48), f"t{idx}")
    case = GeneratedCase(0, "typed", "", "", program=program)
    holes = program.holes()
    if holes and rng.random() < 0.4:
        kind = rng.choice(sorted({h.hole for h in holes}))
        rng.choice([h for h in holes if h.hole == kind]).armed = True
        case.must_reject, case.rules = True, blood_fuzz_typed.HOLE_RULES[kind]
    refresh_typed(case)
    return case


def refresh_typed(case: GeneratedCase) -> None:
    case.helpers, case.body = case.program.helpers(), case.program.body()
    case.model = None if case.must_reject else case.program.expected()


GENERATORS: dict[str, Callable[[random.Random, int], GeneratedCase]] = {
    "own_slice": _gen_own_slice,
    "enum_match": _gen_enum_match,
    "closure_hof": _gen_closure_hof,
    "fail_errdefer": _gen_fail_errdefer,
    "arith_wrap": _gen_arith_wrap,
    "cfg_shadow": _gen_cfg_shadow,
    "str_view_cow": _gen_str_view_cow,
    "nested_vec_mut": _gen_nested_vec_mut,
    "loop_defer_unwind": _gen_loop_defer_unwind,
    "int_width_edge": _gen_int_width_edge,
    "effect_service_combo": _gen_effect_service_combo,
    "generic_enum_closure": _gen_generic_enum_closure,
    "float_edge_bits": _gen_float_edge_bits,
    "map_rebind_combo": _gen_map_rebind_combo,
    "arena_slice_escape": _gen_arena_slice_escape,
    "view_reborrow_stress": _gen_view_reborrow_stress,
    "recursive_enum_drop": _gen_recursive_enum_drop,
    "random_own_program": _gen_random_own_program,
    "typed": _gen_typed,
}


def generate_case(seed: int, family: str | None = None, idx: int = 0) -> GeneratedCase:
    rng = random.Random(seed)
    chosen = family or rng.choice(list(GENERATORS.keys()))
    case = GENERATORS[chosen](rng, idx)
    case.seed = seed
    return case


def render_single(case: GeneratedCase, expected: int | None = None) -> str:
    tail = "    let _ = dbg(__res)" if expected is None else f"    assert __res == {expected}i64"
    return (
        "namespace fuzz\n"
        f"{case.helpers.strip()}\n\n"
        f'test "case_{case.seed}" {{\n'
        f"{case.body}\n"
        f"{tail}\n"
        "}\n"
    )


def render_batch(cases: list[GeneratedCase], expected_map: dict[int, int] | None = None) -> str:
    parts = ["namespace fuzz\n"]
    for c in cases:
        if c.helpers.strip():
            parts.append(c.helpers.strip() + "\n")
    for c in cases:
        exp = None if expected_map is None else expected_map.get(c.seed)
        tail = "    let _ = dbg(__res)" if exp is None else f"    assert __res == {exp}i64"
        parts.append(f'test "case_{c.seed}" {{\n{c.body}\n{tail}\n}}\n')
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Oracle execution and classification
# ---------------------------------------------------------------------------


DEV_FLAGS = ["--engine", "native", "--dev", "--show-output"]
LANES: dict[str, list[str]] = {
    "vm": ["--engine", "vm"],
    "release": ["--engine", "native", "--release"],
    "asan": ["--engine", "native", "--asan"],
    "release_asan": ["--engine", "native", "--release", "--asan"],
}


def run_blood_test(
    source: str,
    args: list[str],
    blood_bin: str = BLOOD_BIN_DEFAULT,
    timeout: int = 30,
    files: dict[str, str] | None = None,
) -> tuple[int, str]:
    with tempfile.TemporaryDirectory(prefix="bfuzz.") as tmp:
        root = Path(tmp)
        (root / "package.blood").write_text('Package { name: "fuzz" }\n', encoding="utf-8")
        (root / "main.blood").write_text(source, encoding="utf-8")
        for name, text in (files or {}).items():
            (root / name).write_text(text, encoding="utf-8")
        try:
            proc = subprocess.run(
                [blood_bin, "test", *args],
                cwd=root,
                capture_output=True,
                text=True,
                env=blood_env(),
                timeout=timeout,
            )
            return proc.returncode, (proc.stdout + "\n" + proc.stderr).strip()
        except subprocess.TimeoutExpired as exc:
            out = (exc.stdout or "") + "\n" + (exc.stderr or "")
            return 124, f"TIMEOUT ({timeout}s)\n{out}".strip()


def parse_dbg_checksums(output: str) -> dict[int, int]:
    """Parse `fuzz.case_<seed> ...` blocks and their `main.blood:<line>: <int>` dbg values."""
    results: dict[int, int] = {}
    current_seed: int | None = None
    for line in output.splitlines():
        m_test = re.match(r"^fuzz\.case_(\d+)\b", line.strip())
        if m_test:
            current_seed = int(m_test.group(1))
            continue
        if current_seed is not None:
            m_dbg = re.match(r"^main\.blood:\d+:\s*(-?\d+)\s*$", line.strip())
            if m_dbg:
                results[current_seed] = int(m_dbg.group(1))
                current_seed = None
    return results


def classify_failure(rc: int, output: str, lane: str) -> str | None:
    if rc == 0:
        return None
    low = output.lower()
    if any(p.lower() in low for p in ASAN_PATTERNS):
        return "asan_error"
    if any(p.lower() in low for p in UBSAN_PATTERNS):
        return "ubsan_error"
    if any(p.lower() in low for p in ICE_PATTERNS):
        return "compiler_crash"
    if rc == 124:
        return f"timeout_{lane}"
    # Normal compiler rejection (type/own/parse error) is not a bug unless it
    # only happens on one lane after passing native --dev.
    if (
        "refused " in output
        and any(
            tag in output
            for tag in ("[load]", "[check]", "[parse]", "[own]", "[access]", "[resolve]")
        )
    ):
        return "rejected" if lane == "dev" else f"lane_reject_{lane}"
    if lane == "vm":
        return "vm_vs_native_mismatch"
    if lane == "release":
        return "opt_mismatch"
    if lane in ("asan", "release_asan"):
        return "asan_mismatch_or_crash"
    return "dev_failure"


def refused_for(case: GeneratedCase, output: str) -> bool:
    """Whether the refusal names the rule that `case` breaks."""
    if case.rules:
        return any(re.search(rf"\b{rule}\b", output) for rule in case.rules)
    return "[access] rejected" in output or "[own] rejected" in output


def check_single_case(
    case: GeneratedCase,
    blood_bin: str = BLOOD_BIN_DEFAULT,
    timeout: int = 30,
) -> tuple[str | None, str, str, str]:
    """Return (kind, oracle_cmd, source_that_failed, output).

    Kind is "rejected" when dev refuses the program (output holds the diagnostic),
    "accepted_unsound" when dev accepts a `must_reject` program, and None when every
    lane agrees.
    """
    dev_src = render_single(case, expected=None)
    rc, out = run_blood_test(dev_src, ["--engine", "native", "--dev", "--show-output"], blood_bin, timeout)
    kind = classify_failure(rc, out, "dev")
    if kind is not None:
        if kind == "rejected":
            if case.program and not (case.must_reject and refused_for(case, out)):
                kind = "wrong_diagnostic" if case.must_reject else "refused_valid"
                return kind, "blood test " + " ".join(DEV_FLAGS), dev_src, out
            return "rejected", "", "", out
        return kind, "blood test --engine native --dev --show-output", dev_src, out

    if case.must_reject:
        return "accepted_unsound", "blood test " + " ".join(DEV_FLAGS), dev_src, out

    checksums = parse_dbg_checksums(out)
    if case.seed not in checksums:
        return "missing_dbg", "blood test --engine native --dev --show-output", dev_src, out

    expected = checksums[case.seed]
    if case.model is not None and expected != case.model:
        out = f"model expected {case.model}, native --dev computed {expected}\n{out}"
        return "model_mismatch", "blood test " + " ".join(DEV_FLAGS), dev_src, out
    assert_src = render_single(case, expected=expected)

    for lane, flags in case.lanes.items():
        rc, out = run_blood_test(assert_src, flags, blood_bin, timeout)
        kind = classify_failure(rc, out, lane)
        if kind is not None:
            return kind, "blood test " + " ".join(flags), assert_src, out

    return None, "", "", ""


# ---------------------------------------------------------------------------
# Delta-shrinker (ddmin over source lines)
# ---------------------------------------------------------------------------


def shrink_source(
    source: str,
    target_kind: str,
    lane_flags: list[str],
    lane_name: str,
    blood_bin: str = BLOOD_BIN_DEFAULT,
    timeout: int = 20,
    max_probes: int = 80,
) -> str:
    """Line-level ddmin preserving exact failure kind."""
    lines = source.splitlines()
    if len(lines) <= 4:
        return source

    probes = 0

    def reproduces(candidate_lines: list[str]) -> bool:
        nonlocal probes
        if probes >= max_probes:
            return False
        probes += 1
        cand_src = "\n".join(candidate_lines) + "\n"
        rc, out = run_blood_test(cand_src, lane_flags, blood_bin, timeout)
        return classify_failure(rc, out, lane_name) == target_kind

    n = 2
    while len(lines) > 4 and probes < max_probes:
        chunk_size = max(1, len(lines) // n)
        reduced = False
        i = 0
        while i < len(lines) and probes < max_probes:
            cand = lines[:i] + lines[i + chunk_size :]
            # Always keep namespace header
            if cand and cand[0].startswith("namespace ") and reproduces(cand):
                lines = cand
                n = max(n - 1, 2)
                reduced = True
                break
            i += chunk_size
        if not reduced:
            if n >= len(lines):
                break
            n = min(len(lines), n * 2)

    return "\n".join(lines) + "\n"


def shrink_typed(case: GeneratedCase, kind: str, sig: str, blood_bin: str, timeout: int) -> str:
    """Shrink a valid typed program; the model recomputes the expected value at each step."""
    small = copy.deepcopy(case)
    last = render_single(small)

    def reproduces(_: blood_fuzz_typed.Program) -> bool:
        nonlocal last
        refresh_typed(small)
        got, _, src, out = check_single_case(small, blood_bin, timeout)
        if got != kind or failure_signature(got, out) != sig:
            return False
        last = src
        return True

    small.program.shrink(reproduces)
    return last


def failure_signature(kind: str, output: str) -> str:
    if kind in ("refused_valid", "wrong_diagnostic"):
        # The rule and message, without the program's own names.
        first = next((ln for ln in output.splitlines() if "refused " in ln), "")
        first = re.sub(r"\(fuzz.*", "", re.sub(r"`[^`]*`", "`_`", first.partition(": ")[2]))
        return hashlib.sha1(f"{kind}|{re.sub(r'[0-9]+', 'N', first)}".encode()).hexdigest()[:12]
    key_lines = []
    for line in output.splitlines():
        s = line.strip()
        if any(
            tok in s
            for tok in (
                "panicked",
                "ERROR:",
                "runtime error:",
                "failed",
                "assert",
                "rejected",
                "trap",
                "TIMEOUT",
            )
        ):
            # Normalize line/seed numbers for dedup
            norm = re.sub(r"\b\d+\b", "N", s)
            key_lines.append(norm)
            if len(key_lines) >= 3:
                break
    raw = kind + "|" + "|".join(key_lines)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Campaign runner
# ---------------------------------------------------------------------------


CACHE_BATCHES = 60  # batches between emptying `cache_dir`; a program leaves about 3.5 MB in it

# Every executed program lands in exactly one of these.
OUTCOMES = ("passed", "rejected_expected", "rejected_unexpected", "findings", "duplicate_findings")


def batch_agrees(batch: list[GeneratedCase], blood_bin: str, timeout: int) -> bool:
    """Whether every program in the batch passes every lane when compiled together."""
    rc, out = run_blood_test(render_batch(batch), DEV_FLAGS, blood_bin, timeout)
    checksums = parse_dbg_checksums(out)
    if rc != 0 or len(checksums) != len(batch):
        return False
    if any(c.model is not None and checksums[c.seed] != c.model for c in batch):
        return False
    src = render_batch(batch, expected_map=checksums)
    return all(run_blood_test(src, f, blood_bin, timeout)[0] == 0 for f in batch[0].lanes.values())


def run_campaign(
    count: int,
    base_seed: int,
    batch_size: int,
    families: list[str],
    out_dir: Path | None,
    blood_bin: str = BLOOD_BIN_DEFAULT,
    timeout: int = 30,
    shrink: bool = True,
    jobs: int = 1,
    cache_dir: Path | None = None,
) -> dict:
    blood_ver = get_blood_version(blood_bin)
    t0 = time.monotonic()
    stats = {
        "blood_version": blood_ver,
        "requested": count,
        "executed": 0,
        **{k: 0 for k in OUTCOMES},
        "by_family": {f: {"executed": 0, **{k: 0 for k in OUTCOMES}} for f in families},
        "without_vm_lane": 0,
        "unexpected_rejections": [],
        "elapsed_s": 0.0,
    }
    seen_sigs: set[str] = set()
    duplicates: list[dict] = []
    findings: list[Finding] = []

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    all_cases: list[GeneratedCase] = []
    for i in range(count):
        seed = base_seed + i
        fam = families[i % len(families)]
        all_cases.append(generate_case(seed=seed, family=fam, idx=i))

    def tally(case: GeneratedCase, outcome: str) -> None:
        for bucket in (stats, stats["by_family"][case.family]):
            bucket["executed"] += 1
            bucket[outcome] += 1

    # One refused program refuses its whole batch, so must_reject cases run alone.
    sound = [c for c in all_cases if not c.must_reject]
    groups = [[c for c in sound if ("vm" in c.lanes) == vm] for vm in (True, False)]
    batches = [g[i : i + batch_size] for g in groups for i in range(0, len(g), batch_size)]
    batches += [[c] for c in all_cases if c.must_reject]

    def evaluate(batch: list[GeneratedCase]) -> list[tuple]:
        if not batch[0].must_reject and batch_agrees(batch, blood_bin, timeout):
            return [(None, "", "", "")] * len(batch)
        return [check_single_case(c, blood_bin=blood_bin, timeout=timeout) for c in batch]

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        verdicts = []
        for i in range(0, len(batches), CACHE_BATCHES):
            verdicts += [v for vs in pool.map(evaluate, batches[i : i + CACHE_BATCHES]) for v in vs]
            if cache_dir is not None:
                shutil.rmtree(cache_dir, ignore_errors=True)
                cache_dir.mkdir(exist_ok=True)
    for c, (kind, cmd, src, fail_out) in zip([c for b in batches for c in b], verdicts):
        if kind is None:
            tally(c, "passed")
            stats["without_vm_lane"] += "vm" not in c.lanes
            continue
        if kind == "rejected":
            expected = c.must_reject and refused_for(c, fail_out)
            tally(c, "rejected_expected" if expected else "rejected_unexpected")
            if not expected:
                reason = next((ln for ln in fail_out.splitlines() if "refused " in ln), "")
                stats["unexpected_rejections"].append(
                    {"seed": c.seed, "family": c.family, "reason": reason[:300]}
                )
            continue

        by_rule = c.family + "|".join(c.rules)
        sig = failure_signature(kind, by_rule if kind == "accepted_unsound" else fail_out)
        if sig in seen_sigs:
            tally(c, "duplicate_findings")
            # A shared message is not a shared cause, so keep the seed to look at.
            duplicates.append({"seed": c.seed, "family": c.family, "signature": sig})
            continue
        seen_sigs.add(sig)
        tally(c, "findings")

        orig_lines = len(src.splitlines())
        shrunk = src
        if shrink and c.program and not c.must_reject:
            shrunk = shrink_typed(c, kind, sig, blood_bin, timeout)
        elif shrink and not c.must_reject:
            lane_flags = cmd.split()[2:]
            lane_name = next((n for n, f in LANES.items() if f == lane_flags), "dev")
            shrunk = shrink_source(
                src,
                target_kind=kind,
                lane_flags=lane_flags,
                lane_name=lane_name,
                blood_bin=blood_bin,
                timeout=min(timeout, 20),
            )

        finding = Finding(
            signature=sig,
            kind=kind,
            seed=c.seed,
            family=c.family,
            blood_version=blood_ver,
            oracle_cmd=cmd,
            summary=fail_out.splitlines()[0] if fail_out else kind,
            original_lines=orig_lines,
            shrunk_lines=len(shrunk.splitlines()),
            source=shrunk,
            oracle_output=fail_out[:4000],
        )
        findings.append(finding)
        if out_dir is not None:
            stem = f"{kind}_{c.family}_seed{c.seed}_{sig}"
            (out_dir / f"{stem}.blood").write_text(shrunk, encoding="utf-8")
            (out_dir / f"{stem}.json").write_text(
                json.dumps(asdict(finding), indent=2), encoding="utf-8"
            )

    stats["elapsed_s"] = round(time.monotonic() - t0, 2)
    stats["duplicate_summaries"] = duplicates
    stats["finding_summaries"] = [
        {
            "signature": f.signature,
            "kind": f.kind,
            "seed": f.seed,
            "family": f.family,
            "oracle_cmd": f.oracle_cmd,
            "lines": f"{f.original_lines}->{f.shrunk_lines}",
        }
        for f in findings
    ]
    return stats


CONTROL_PACKAGE = """Package {
    name: "fuzz"
    ffi: .Some { value: Ffi { symbols: ["ctl_free"], common: Link { c_sources: ["ctl.c"] } } }
}
"""
CONTROL_C = """#include <stdint.h>
#include <stdlib.h>
void ctl_free(const uint8_t *p) { free((void *)p); }
"""
# C frees the Vec's block; the stale read of v[50] is Blood-generated code.
CONTROL_UAF = """namespace fuzz
extern service C {
    fn release(@ptr bytes: [u8]) = "ctl_free"
}
test "case_1" {
    provide { C } {
        let v = Vec.filled<u8>(100u64, 7u8)
        C.release(v.view_of())
        assert v[50] == 7u8
    }
}
"""


def self_test(blood_bin: str = BLOOD_BIN_DEFAULT, timeout: int = 60) -> dict[str, bool]:
    """Feed each oracle a known-bad program; True means the oracle caught it."""
    results: dict[str, bool] = {}
    case = generate_case(seed=1, family="own_slice")
    rc, out = run_blood_test(render_single(case), DEV_FLAGS, blood_bin, timeout)
    value = parse_dbg_checksums(out)[case.seed]
    for lane, flags in LANES.items():
        good_rc, _ = run_blood_test(render_single(case, value), flags, blood_bin, timeout)
        rc, out = run_blood_test(render_single(case, value + 1), flags, blood_bin, timeout)
        kind = classify_failure(rc, out, lane)
        results[f"wrong_value_{lane}"] = good_rc == 0 and kind is not None and "mismatch" in kind
    files = {"package.blood": CONTROL_PACKAGE, "ctl.c": CONTROL_C}
    for lane in ("asan", "release_asan"):
        rc, out = run_blood_test(CONTROL_UAF, LANES[lane], blood_bin, timeout, files)
        results[f"blood_use_after_free_{lane}"] = (
            classify_failure(rc, out, lane) == "asan_error" and "heap-use-after-free" in out
        )
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R02: Blood differential fuzzer + delta-shrinker")
    ap.add_argument("--count", type=int, default=30, help="Number of generated programs")
    ap.add_argument("--seed", type=int, default=1000, help="Base RNG seed")
    ap.add_argument("--batch-size", type=int, default=10, help="Programs per batched blood test call")
    ap.add_argument(
        "--families",
        default=",".join(GENERATORS.keys()),
        help=f"Comma-separated families (available: {','.join(GENERATORS.keys())})",
    )
    ap.add_argument("--out-dir", type=Path, default=None, help="Directory to write shrunk reproducers")
    ap.add_argument("--blood-bin", default=BLOOD_BIN_DEFAULT, help="Path to blood binary")
    ap.add_argument("--timeout", type=int, default=30, help="Per-invocation timeout in seconds")
    ap.add_argument("--no-shrink", action="store_true", help="Disable delta-shrinking on findings")
    ap.add_argument("--jobs", type=int, default=4, help="Batches to run at once")
    ap.add_argument("--self-test", action="store_true", help="Check the oracle against known-bad programs")
    args = ap.parse_args(argv)

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    unknown = [f for f in families if f not in GENERATORS]
    if unknown:
        print(f"error: unknown families: {unknown}", file=sys.stderr)
        return 2

    if not shutil.which(args.blood_bin) and not Path(args.blood_bin).exists():
        print(f"error: blood binary not found: {args.blood_bin}", file=sys.stderr)
        return 2

    # Every program is new to the compiler, so its objects would only fill the shared cache.
    with tempfile.TemporaryDirectory(prefix="bfuzz-cache.", ignore_cleanup_errors=True) as cache:
        os.environ["BLOOD_CACHE_DIR"] = os.path.realpath(cache)
        return run(args, families)


def run(args: argparse.Namespace, families: list[str]) -> int:
    if args.self_test:
        results = self_test(args.blood_bin, max(args.timeout, 60))
        print(json.dumps(results, indent=2))
        return 0 if all(results.values()) else 1

    stats = run_campaign(
        count=args.count,
        base_seed=args.seed,
        batch_size=args.batch_size,
        families=families,
        out_dir=args.out_dir,
        blood_bin=args.blood_bin,
        timeout=args.timeout,
        shrink=not args.no_shrink,
        jobs=args.jobs,
        cache_dir=Path(os.environ["BLOOD_CACHE_DIR"]),
    )
    print(json.dumps(stats, indent=2))
    return 1 if stats["findings"] or stats["rejected_unexpected"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
