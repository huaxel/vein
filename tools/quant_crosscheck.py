#!/usr/bin/env python3
"""R03b: cross-check the proved SMT model against the shipped Blood dequant code.

tools/quant_equiv.py proves that its *model* of the gguf decode math equals an
independent layout specification.  That proof is only as good as the model's
fidelity to the code vein actually runs, so this tool closes the gap by
executing the real libs/gguf_quant functions and comparing their output, bit
for bit, with the model evaluated on the same concrete inputs.

Both sides are compared in the scaled-integer domain (value * 2**24), which is
exact for every finite binary16 scale (proved in R03):

* f16 lane - all 65536 binary16 bit patterns; the 63488 finite ones must decode
  to the model's scaled value (non-finite patterns are covered by the R03
  rejection lemma and by quant_oracle_tests.blood).
* dequant lane - eight deterministic blocks per format (zeros, all-ones, scale
  extremes, subnormals, packed scale bytes) and every element index, for Q4_K,
  Q5_K, Q6_K and Q8_0.

A temporary package under libs/ (the workspace member glob) depends on
libs/gguf_quant and holds the generated test; it is removed afterwards.

--self-test re-evaluates the model with a known-bad mutation and requires the
comparison to report mismatches, so a broken model or a swallowed comparison
cannot pass silently.

Usage::

    python3 tools/quant_crosscheck.py                 # needs z3 + Blood toolchain
    python3 tools/quant_crosscheck.py --self-test
    Z3_BIN=$(nix build --no-link --print-out-paths nixpkgs#z3)/bin/z3 \
      python3 tools/quant_crosscheck.py --self-test

Exit codes: 0 all lanes agree, 1 mismatch or wrong value count, 2 missing tool,
3 lane error (Blood refused or crashed).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quant_equiv as qe  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
BLOOD_BIN_DEFAULT = os.path.expanduser("~/.blood/bin/blood")
VALUE_SCALE = 1 << 24
PKG_PREFIX = "xcheck.tmp."

BLOCK_BYTES = {"q4k": 144, "q5k": 176, "q6k": 210, "q8_0": 34}
BLOCK_ELEMS = {"q4k": 256, "q5k": 256, "q6k": 256, "q8_0": 32}
BLOOD_FN = {
    "q4k": "q4k_dequant",
    "q5k": "q5k_dequant",
    "q6k": "q6k_dequant",
    "q8_0": "q8_0_dequant",
}
FMT_ORDER = ("q4k", "q5k", "q6k", "q8_0")
# Both optimization levels: the parity claim has to hold for the build that
# ships (-O3), not only for the unoptimized one.
LANES = ("dev", "release")

F16_CHUNK = 4096


# --- concrete block corpus -------------------------------------------------


def _put_half(b: bytearray, at: int, h: int) -> None:
    b[at] = h & 0xFF
    b[at + 1] = (h >> 8) & 0xFF


def _sweep_block(fmt: str, n: int, seed: int) -> bytes:
    """Deterministic pseudo-random block with finite f16 scales (LCG bytes)."""
    b = bytearray(n)
    state = (seed * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    for i in range(n):
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        b[i] = (state >> 33) & 0xFF
    for at in (208,) if fmt == "q6k" else (0, 2):
        # Keep the scale finite: replace the reserved exponent 31 with 30.
        h = b[at] | (b[at + 1] << 8)
        if ((h >> 10) & 31) == 31:
            h = (h & ~(31 << 10)) | (30 << 10)
        _put_half(b, at, h)
    return bytes(b)


def corpus(fmt: str, extra: int = 0) -> list[bytes]:
    """Nine deterministic blocks plus 'extra' pseudo-random ones; f16 scales finite."""
    n = BLOCK_BYTES[fmt]
    scales_at = (208,) if fmt == "q6k" else (0, 2)
    out: list[bytes] = []

    def add(fill: bytes, halves: tuple[int, ...]) -> None:
        b = bytearray(fill)
        for at, h in zip(scales_at, halves):
            _put_half(b, at, h)
        out.append(bytes(b))

    pattern = bytes((i * 73 + 11 + (i * i) % 97) % 251 for i in range(n))
    alt = bytes(0xAA if (i & 1) else 0x55 for i in range(n))
    ramp = bytes(i % 256 for i in range(n))
    packed = bytes(
        [0xC5, 0x02, 0x03, 0x04, 0x47, 0x06, 0x07, 0x08, 0xA9, 0x10, 0x11, 0x12]
        + [0x5A] * (n - 12)
    )

    # The fixed blocks are quoted in docs/quant-equivalence.md; changing them
    # changes the reported value counts, so update both together.
    add(bytes(n), (0x0000, 0x0000))                 # all zeros
    add(bytes([0xFF] * n), (0x7BFF, 0x7BFF))        # maximum finite magnitudes
    add(bytes([0x00] * n), (0xFBFF, 0x7BFF))        # negative maximum scale
    add(pattern, (0x3C00, 0x3400))                  # 1.0 and 0.25
    add(alt, (0xB800, 0x3800))                      # -0.5 and 0.5
    add(ramp, (0x0001, 0x0002))                     # subnormal scales
    add(bytes([0x80] * n), (0x3C00, 0x0000))        # signed scale bytes
    add(ramp, (0x7BFF, 0x3C00))                     # mixed exponents: f32 must round
    add(packed, (0x3555, 0xB555))                   # packed sub-block extremes
    for i in range(extra):
        out.append(_sweep_block(fmt, n, 0x9E3779B97F4A7C15 ^ (i * 2654435761)))
    return out


# --- model side: concrete scaled expressions -------------------------------


def _byte_const(s: qe.Smt, v: int) -> str:
    return s.val(8, f"#x{v:02x}", "cb")


def f16_scaled(s: qe.Smt, block: bytes, at: int, mut: str | None = None) -> str:
    """Model of f16_value on the concrete bytes at 'at', times 2**24."""
    h = block[at] | (block[at + 1] << 8)
    sign, e, m = (h >> 15) & 1, (h >> 10) & 31, h & 1023
    if e == 31:
        raise ValueError(f"non-finite scale 0x{h:04x} at {at}; corpus must stay finite")
    sx = s.val(1, "#b1" if sign else "#b0", "cs")
    mx = s.val(10, f"(_ bv{m} 10)", "cm")
    val, _fail = qe.f16_prod(s, e, sx, mx, mut)
    return val


def _scale_min(s: qe.Smt, block: bytes, j: int, mut: str | None) -> tuple[str, str]:
    scales: list[str | None] = [None] * 12
    for i in [j, j + 4] if j < 4 else [j - 4, j, j + 4]:
        scales[i] = _byte_const(s, block[4 + i])
    return qe.scale_min_prod(s, scales, j, mut)


def dequant_scaled(
    s: qe.Smt,
    fmt: str,
    block: bytes,
    k: int,
    mut: str | None = None,
    terms: list[str] | None = None,
) -> str:
    """Model of the production dequant of element k, times 2**24.

    When 'terms' is given, the scaled magnitudes of the additive terms are
    appended to it: two for the K-quants with a min term, one otherwise. The
    ggml lane needs them to bound ggml's float32 rounding rather than to allow
    a flat tolerance.
    """
    if fmt in ("q4k", "q5k"):
        j, l = divmod(k, 32)
        d = f16_scaled(s, block, 0, mut)
        dm = f16_scaled(s, block, 2, mut)
        sc, mn = _scale_min(s, block, j, mut)
        base = 16 if fmt == "q4k" else 48
        qb = _byte_const(s, block[base + 32 * (j // 2) + l])
        if mut == "q_nibble" or j % 2 == 0:
            q = s.v(f"(bvand {qe.zext8(qb)} {qe.bv(15)})", "q")
        else:
            q = s.v(f"(bvlshr {qe.zext8(qb)} {qe.bv(4)})", "q")
        bits = 4
        if fmt == "q5k":
            qh = _byte_const(s, block[16 + l])
            qh_bit = (j + 1) & 7 if mut == "q5k_qh_bit" else j
            q5 = s.v(f"(bvand (bvlshr {qe.zext8(qh)} {qe.bv(qh_bit)}) {qe.bv(1)})", "q")
            q = s.v(f"(bvor {q} {qe.shl(q5, 4)})", "q")
            bits = 5
        t1 = qe.mul_u(s, d, sc, 6)
        t2 = qe.mul_u(s, t1, q, bits)
        t3 = qe.mul_u(s, dm, mn, 6)
        if terms is not None:
            terms += [t2, t3]
        return s.v(f"(bvsub {t2} {t3})", "r")

    if fmt == "q6k":
        hb, kk = divmod(k, 128)
        g, l = divmod(kk, 32)
        isub = l // 16
        d = f16_scaled(s, block, 208, mut)
        scb = _byte_const(s, block[192 + hb * 8 + 2 * g + isub])
        t1 = qe.mul_s8(s, d, scb)
        qlb = _byte_const(s, block[hb * 64 + (g % 2) * 32 + l])
        nib = 0 if g < 2 else 4
        qlp = s.v(f"(bvlshr {qe.zext8(qlb)} {qe.bv(nib)})", "ql")
        qhb = _byte_const(s, block[128 + hb * 32 + l])
        qh_shift = ((2 * g + 1) & 7) if mut == "q6k_qh_shift" else 2 * g
        qhp = s.v(f"(bvand (bvlshr {qe.zext8(qhb)} {qe.bv(qh_shift)}) {qe.bv(3)})", "qh")
        q = s.v(f"(bvor (bvand {qlp} {qe.bv(15)}) {qe.shl(qhp, 4)})", "q")
        res = s.v(f"(bvsub {qe.mul_u(s, t1, q, 6)} {qe.shl(t1, 5)})", "r")
        if terms is not None:
            terms.append(res)
        return res

    if fmt == "q8_0":
        d = f16_scaled(s, block, 0, mut)
        code = _byte_const(s, block[2 + k])
        res = qe.mul_u(s, d, code, 8) if mut == "q8_sign" else qe.mul_s8(s, d, code)
        if terms is not None:
            terms.append(res)
        return res

    raise ValueError(fmt)


def _eval_script(z3_bin: str, script: str, count: int, timeout: int) -> list[int]:
    proc = subprocess.run(
        [z3_bin, "-in"], input=script, capture_output=True, text=True, timeout=timeout + 10
    )
    if proc.returncode != 0:
        raise RuntimeError(f"z3 failed ({proc.returncode}): {proc.stderr.strip()[:400]}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) != count:
        raise RuntimeError(f"z3 printed {len(lines)} values, expected {count}")
    return [_decode(ln) for ln in lines]


def _chunk_script(s: qe.Smt, names: list[str]) -> str:
    return "\n".join(
        ["(set-logic QF_BV)", *s.defs, *(f"(simplify {n})" for n in names)]
    ) + "\n"


def model_f16(
    z3_bin: str, mut: str | None = None, timeout: int = 180
) -> tuple[list[int], list[int]]:
    """Scaled values for every finite binary16 pattern, plus the pattern list."""
    pats = [h for h in range(65536) if ((h >> 10) & 31) != 31]
    out: list[int] = []
    for start in range(0, len(pats), F16_CHUNK):
        s = qe.Smt()
        names = [
            f16_scaled(s, bytes([h & 0xFF, (h >> 8) & 0xFF]), 0, mut)
            for h in pats[start : start + F16_CHUNK]
        ]
        out += _eval_script(z3_bin, _chunk_script(s, names), len(names), timeout)
    return out, pats


def model_values(
    z3_bin: str,
    fmt: str,
    blocks: list[bytes],
    mut: str | None = None,
    chunk: int = 256,
    timeout: int = 180,
    with_terms: bool = False,
) -> list[int] | tuple[list[int], list[list[int]]]:
    """Model values for every (block, element) in order, evaluated by z3.

    With 'with_terms', also returns the scaled magnitudes of each element's
    additive terms, in the same order.
    """
    out: list[int] = []
    all_terms: list[list[int]] = []
    elems = BLOCK_ELEMS[fmt]
    for block in blocks:
        for start in range(0, elems, chunk):
            s = qe.Smt()
            stop = min(start + chunk, elems)
            name_terms: list[list[str]] = [[] for _ in range(start, stop)]
            names = [
                dequant_scaled(s, fmt, block, k, mut, name_terms[k - start])
                for k in range(start, stop)
            ]
            flat = names + [t for group in name_terms for t in group]
            got = _eval_script(z3_bin, _chunk_script(s, flat), len(flat), timeout)
            out += got[: len(names)]
            if with_terms:
                cursor = len(names)
                for group in name_terms:
                    all_terms.append(got[cursor : cursor + len(group)])
                    cursor += len(group)
    return (out, all_terms) if with_terms else out


_NUM = re.compile(r"^#b([01]+)$")
_HEX = re.compile(r"^#x([0-9a-fA-F]+)$")
_SMT_BV = re.compile(r"^[(]_ bv([0-9]+) ([0-9]+)[)]$")


def _decode(lit: str, width: int = qe.W) -> int:
    lit = lit.strip()
    m = _SMT_BV.match(lit)
    if m:
        v, w = int(m.group(1)), int(m.group(2))
        return v - (1 << w) if v >= (1 << (w - 1)) else v
    m = _NUM.match(lit)
    if m:
        v = int(m.group(1), 2)
        return v - (1 << width) if v >= (1 << (width - 1)) else v
    m = _HEX.match(lit)
    if m:
        v = int(m.group(1), 16)
        return v - (1 << width) if v >= (1 << (width - 1)) else v
    raise ValueError(f"cannot decode {lit[:40]!r}")


# --- Blood side ------------------------------------------------------------


def blood_source(blocks: dict[str, list[bytes]]) -> str:
    parts = ["namespace xcheck"]
    parts.append(
        'test "xk_f16" {\n'
        "    let idx: u32 = 0u32\n"
        "    while idx < 65536u32 {\n"
        "        let e = (idx >> 10u32) & 31u32\n"
        "        if e != 31u32 {\n"
        "            let v = vein.gguf_quant.f16_value(idx)?\n"
        "            let _ = dbg((v * 16777216.0).to_i64())\n"
        "        }\n"
        "        idx = idx + 1u32\n"
        "    }\n"
        "}"
    )
    for fmt in FMT_ORDER:
        nb, elems, fn = BLOCK_BYTES[fmt], BLOCK_ELEMS[fmt], BLOOD_FN[fmt]
        lit = ", ".join(f"{b}u8" for b in b"".join(blocks[fmt]))
        parts.append(
            f'test "xk_{fmt}" {{\n'
            f"    let w: Vec<u8> = [{lit}]\n"
            "    let b: u64 = 0u64\n"
            f"    while b < {len(blocks[fmt])}u64 {{\n"
            f"        let blk = w[b * {nb}u64..(b + 1u64) * {nb}u64]\n"
            "        let k: u64 = 0u64\n"
            f"        while k < {elems}u64 {{\n"
            f"            let v = vein.gguf_quant.{fn}(blk, k)?\n"
            "            let _ = dbg((v * 16777216.0).to_i64())\n"
            "            k = k + 1u64\n"
            "        }\n"
            "        b = b + 1u64\n"
            "    }\n"
            "}"
        )
    return "\n\n".join(parts) + "\n"


def blood_source_assert(
    blocks: dict[str, list[bytes]],
    models: dict[str, list[int]],
    chunk: int = 1024,
    f16_pats: list[int] | None = None,
) -> str:
    """Assert-only source for the release lane.

    Blood strips dbg from release builds, so the optimized lane states the
    expected values instead of printing them: one test per chunk, so a failure
    names the range and the dev lane can localise it.
    """
    parts = ["namespace xcheck"]

    # f16: every finite pattern, in chunks, decoded from the shipped function.
    pats = f16_pats if f16_pats is not None else [h for h in range(65536) if ((h >> 10) & 31) != 31]
    f16_model = models["f16"]
    if len(f16_model) != len(pats):
        raise ValueError(f"f16 model has {len(f16_model)} values but {len(pats)} patterns")
    for fmt in FMT_ORDER:
        want = BLOCK_ELEMS[fmt] * len(blocks[fmt])
        if len(models[fmt]) != want:
            raise ValueError(f"{fmt} model has {len(models[fmt])} values but {want} blocks")
    for start in range(0, len(pats), chunk):
        group = pats[start : start + chunk]
        expected = f16_model[start : start + chunk]
        lit = ", ".join(f"{v}i64" for v in expected)
        parts.append(
            f'test "xk_rel_f16_{start}" {{\n'
            f"    let bits: Vec<u32> = [{', '.join(f'{h}u32' for h in group)}]\n"
            f"    let expect: Vec<i64> = [{lit}]\n"
            "    let n: u64 = 0u64\n"
            f"    while n < {len(group)}u64 {{\n"
            "        let v = vein.gguf_quant.f16_value(bits[n])?\n"
            "        assert (v * 16777216.0).to_i64() == expect[n]\n"
            "        n = n + 1u64\n"
            "    }\n"
            "}"
        )

    for fmt in FMT_ORDER:
        nb, elems, fn = BLOCK_BYTES[fmt], BLOCK_ELEMS[fmt], BLOOD_FN[fmt]
        values = models[fmt]
        wlit = ", ".join(f"{b}u8" for b in b"".join(blocks[fmt]))
        for start in range(0, len(values), chunk):
            stop = min(start + chunk, len(values))
            expected = values[start:stop]
            lit = ", ".join(f"{v}i64" for v in expected)
            # Elements are block-major; a chunk stays inside one block because
            # chunk divides the element count.
            first_block, first_k = divmod(start, elems)
            parts.append(
                f'test "xk_rel_{fmt}_{start}" {{\n'
                f"    let w: Vec<u8> = [{wlit}]\n"
                f"    let expect: Vec<i64> = [{lit}]\n"
                "    let n: u64 = 0u64\n"
                f"    while n < {stop - start}u64 {{\n"
                f"        let b = {first_block}u64 + n / {elems}u64\n"
                f"        let k = {first_k}u64 + n % {elems}u64\n"
                f"        let blk = w[b * {nb}u64..(b + 1u64) * {nb}u64]\n"
                f"        let v = vein.gguf_quant.{fn}(blk, k)?\n"
                "        assert (v * 16777216.0).to_i64() == expect[n]\n"
                "        n = n + 1u64\n"
                "    }\n"
                "}"
            )
    return "\n\n".join(parts) + "\n"


def blood_env() -> dict[str, str]:
    env = os.environ.copy()
    blood_dir = os.path.expanduser("~/.blood/bin")
    if blood_dir not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = f"{blood_dir}{os.pathsep}{env.get('PATH', '')}"
    env["BLOOD_NO_VERDICT_CACHE"] = "1"
    return env


HEADER = re.compile(r"^xcheck[.](xk_[A-Za-z0-9_]+) [(]depth")
VALUE = re.compile(r"main[.]blood:[0-9]+: (-?[0-9]+)$")


def parse_blood_output(text: str) -> dict[str, list[int]]:
    got: dict[str, list[int]] = {}
    current: str | None = None
    for line in text.splitlines():
        m = HEADER.match(line.strip())
        if m:
            current = m.group(1)
            got.setdefault(current, [])
            continue
        if current is None:
            continue
        m = VALUE.search(line.strip())
        if m:
            got[current].append(int(m.group(1)))
    return got


def run_blood(
    source: str,
    blood_bin: str,
    timeout: int,
    keep_dir: Path | None = None,
    lane: str = "dev",
) -> tuple[int, str, Path]:
    """Write a temporary package under libs/, run one lane, return (rc, output, dir).

    'lane' is dev (-O0) or release (-O3): the parity claim has to hold for the
    build that ships, not only for the unoptimized one.
    """
    pkg = keep_dir or (
        REPO / "libs" / (PKG_PREFIX + f"{os.getpid()}.{int(time.time()) % 100000}")
    )
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "package.blood").write_text(
        'Package {\n    name: "xcheck"\n'
        '    deps: [Dep { name: "gguf_quant", source: .Path { path: "../gguf_quant" } }]\n}\n',
        encoding="utf-8",
    )
    (pkg / "main.blood").write_text(source, encoding="utf-8")
    try:
        proc = subprocess.run(
            [
                blood_bin,
                "test",
                str(pkg.relative_to(REPO)),
                "--engine",
                "native",
                f"--{lane}",
                "--show-output",
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            env=blood_env(),
            timeout=timeout,
        )
        return proc.returncode, (proc.stdout or "") + "\n" + (proc.stderr or ""), pkg
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") + "\n" + (exc.stderr or "")
        return 124, f"TIMEOUT ({timeout}s)\n{out}", pkg


def cleanup(pkg: Path, keep: bool) -> None:
    if not keep:
        shutil.rmtree(pkg, ignore_errors=True)


def stale_packages() -> list[Path]:
    return sorted((REPO / "libs").glob(PKG_PREFIX + "*"))


# --- upstream ggml reference lane ------------------------------------------

# ggml dequantizes into float32, so its output cannot be bit-identical to the
# f64 value: each product and the final subtract round to nearest. With
# eps = 2**-24 and terms T (the exact scaled magnitudes being combined), the
# accumulated error is bounded by eps * (2*|T2| + |T3| + |T2 - T3|), i.e.
# 4 * eps * (|T2| + |T3|). The lane asserts that bound per element, so a real
# layout or scale bug cannot hide inside a loose tolerance.
EPS32 = 2.0 ** -24
ROUNDING_TERMS = 4.0

GGML_LIB_CANDIDATES = (
    os.path.expanduser("~/.nix-profile/lib/libggml-base.dylib"),
    os.path.expanduser("~/.nix-profile/lib/libggml-base.so"),
    "/usr/local/lib/libggml-base.dylib",
)


def find_ggml_lib(explicit: str | None) -> str | None:
    """Locate a libggml-base that exports the dequant entry points."""
    for cand in (explicit, os.environ.get("GGML_BASE_LIB"), *GGML_LIB_CANDIDATES):
        if cand and os.path.exists(cand):
            return cand
    return None


def build_ggml_harness(ggml_lib: str, out_dir: Path, cc: str = "cc") -> Path:
    """Compile tools/ggml_dequant.c against the reference library."""
    exe = out_dir / "ggml-dequant"
    libdir = Path(ggml_lib).parent
    proc = subprocess.run(
        [
            cc,
            "-O2",
            "-o",
            str(exe),
            str(REPO / "tools" / "ggml_dequant.c"),
            f"-L{libdir}",
            "-lggml-base",
            f"-Wl,-rpath,{libdir}",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"cannot build the ggml harness: {(proc.stderr or '').strip()[:600]}")
    return exe


def run_ggml(exe: Path, fmt: str, payload: bytes, timeout: int = 180) -> list[float]:
    """Reference values for a flat block sequence (or f16 patterns), as f32."""
    import struct
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        f.write(payload)
        f.flush()
        proc = subprocess.run(
            [str(exe), fmt, f.name], capture_output=True, text=True, timeout=timeout
        )
    if proc.returncode != 0:
        raise RuntimeError(f"ggml harness failed ({proc.returncode}): {proc.stderr.strip()[:400]}")
    return [struct.unpack(">f", bytes.fromhex(line))[0] for line in proc.stdout.split()]


# --- comparison ------------------------------------------------------------


def compare(lane: str, expected: list[int], actual: list[int], limit: int = 5) -> list[str]:
    problems: list[str] = []
    if len(expected) != len(actual):
        problems.append(f"{lane}: model has {len(expected)} values, blood printed {len(actual)}")
        return problems
    bad = [i for i, (e, a) in enumerate(zip(expected, actual)) if e != a]
    for i in bad[:limit]:
        problems.append(f"{lane}[{i}]: model {expected[i]}, blood {actual[i]}")
    if len(bad) > limit:
        problems.append(f"{lane}: ... {len(bad) - limit} more mismatches of {len(expected)}")
    return problems


def compare_ggml(
    lane: str, model_scaled: list[int], terms: list[list[int]], ref: list[float], limit: int = 5
) -> tuple[list[str], float]:
    """Bound ggml's float32 rounding against the exact scaled value.

    Returns the problems and the worst error-to-bound ratio over the lane.
    """
    problems: list[str] = []
    if len(model_scaled) != len(ref):
        problems.append(f"ggml {lane}: model has {len(model_scaled)} values, ggml {len(ref)}")
        return problems, float("inf")
    worst = 0.0
    shown = 0
    for i, (exact, value, group) in enumerate(zip(model_scaled, ref, terms)):
        got = value * VALUE_SCALE  # exact: 2**24 is a power of two
        basis = sum(abs(t) for t in group)
        bound = ROUNDING_TERMS * EPS32 * basis
        err = abs(got - exact)
        if bound <= 0.0:
            ratio = 0.0 if err == 0.0 else float("inf")
        else:
            ratio = err / bound
        worst = max(worst, ratio)
        if ratio > 1.0 and shown < limit:
            shown += 1
            problems.append(
                f"ggml {lane}[{i}]: model {exact}, ggml {got:.1f}, "
                f"error {err:.1f} > bound {bound:.1f}"
            )
    return problems, worst


def compare_ggml_f16(
    model_scaled: list[int], pats: list[int], ref: list[float], limit: int = 5
) -> list[str]:
    """binary16 decode is exact in float32, so this lane must agree exactly."""
    problems: list[str] = []
    if len(model_scaled) != len(ref):
        problems.append(f"ggml f16: model has {len(model_scaled)} values, ggml {len(ref)}")
        return problems
    bad = 0
    for i, (exact, value) in enumerate(zip(model_scaled, ref)):
        if int(value * VALUE_SCALE) != exact:
            bad += 1
            if bad <= limit:
                problems.append(
                    f"ggml f16[0x{pats[i]:04x}]: model {exact}, ggml {int(value * VALUE_SCALE)}"
                )
    if bad > limit:
        problems.append(f"ggml f16: ... {bad - limit} more mismatches of {len(model_scaled)}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="R03b: cross-check the proved model against shipped Blood code"
    )
    ap.add_argument("--z3", default=None, help="path to z3 binary (default: $Z3_BIN or PATH)")
    ap.add_argument("--blood-bin", default=BLOOD_BIN_DEFAULT, help="path to blood binary")
    ap.add_argument("--self-test", action="store_true", help="require mutated models to be caught")
    ap.add_argument("--timeout", type=int, default=900, help="Blood test timeout in seconds")
    ap.add_argument("--z3-timeout", type=int, default=180, help="per z3 call timeout in seconds")
    ap.add_argument(
        "--sweep",
        type=int,
        default=0,
        help="extra deterministic pseudo-random blocks per format (default 0)",
    )
    ap.add_argument(
        "--ggml",
        action="store_true",
        help="also compare with upstream ggml via libggml-base (anchors the spec)",
    )
    ap.add_argument("--ggml-lib", default=None, help="path to libggml-base (default: $GGML_BASE_LIB or ~/.nix-profile)")
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"), help="C compiler for the ggml harness")
    ap.add_argument("--keep", action="store_true", help="keep the temporary package")
    ap.add_argument("--json", action="store_true", help="emit a JSON summary")
    args = ap.parse_args(argv)

    z3_bin = qe.find_z3(args.z3)
    if not z3_bin:
        print("quant_crosscheck: z3 binary not found (use --z3 or Z3_BIN)", file=sys.stderr)
        return 2
    if not os.path.exists(args.blood_bin):
        print(f"quant_crosscheck: blood binary not found at {args.blood_bin}", file=sys.stderr)
        return 2

    for old in stale_packages():
        shutil.rmtree(old, ignore_errors=True)

    blocks = {fmt: corpus(fmt, args.sweep) for fmt in FMT_ORDER}

    failures: list[str] = []
    summary: dict[str, dict] = {}

    f16_model, pats = model_f16(z3_bin, timeout=args.z3_timeout)
    models: dict[str, list[int]] = {"f16": f16_model}
    for fmt in FMT_ORDER:
        models[fmt] = model_values(z3_bin, fmt, blocks[fmt], timeout=args.z3_timeout)

    # dev (-O0): dump every value and compare it with the model, so a mismatch
    # is reported with its index.
    keep_dir = (REPO / "libs" / (PKG_PREFIX + "keep-dev")) if args.keep else None
    rc, out, pkg = run_blood(blood_source(blocks), args.blood_bin, args.timeout, keep_dir, "dev")
    cleanup(pkg, args.keep)
    if rc != 0:
        print(out[-4000:], file=sys.stderr)
        print(f"quant_crosscheck: blood test failed on the dev lane (rc={rc})", file=sys.stderr)
        return 3
    actual = parse_blood_output(out)
    for fmt in ("f16",) + FMT_ORDER:
        key = "xk_f16" if fmt == "f16" else f"xk_{fmt}"
        got = actual.get(key, [])
        failures += compare(f"dev:{fmt}", models[fmt], got)
        summary[f"dev:{fmt}"] = {"values": len(models[fmt]), "blood": len(got)}

    # release (-O3, the build that ships): dbg is stripped there, so the same
    # values are asserted instead of printed. Any divergence from the dev lane
    # shows up here as a failed assertion.
    expected_total = sum(len(v) for v in models.values())
    rc, out, pkg = run_blood(
        blood_source_assert(blocks, models), args.blood_bin, args.timeout,
        (REPO / "libs" / (PKG_PREFIX + "keep-release")) if args.keep else None, "release",
    )
    cleanup(pkg, args.keep)
    summary["release:all"] = {
        "values": expected_total,
        "blood": expected_total if rc == 0 else 0,
    }
    if rc != 0:
        failing = [ln for ln in out.splitlines() if "fail" in ln or "assert" in ln][:6]
        for ln in failing:
            failures.append(f"release: {ln.strip()[:160]}")
        if not failing:
            failures.append(f"release: {expected_total} asserts failed (rc={rc})")

    controls: list[dict] = []
    ggml_info: dict[str, dict] = {}
    if args.ggml:
        ggml_lib = find_ggml_lib(args.ggml_lib)
        if not ggml_lib:
            print(
                "quant_crosscheck: libggml-base not found (use --ggml-lib or GGML_BASE_LIB)",
                file=sys.stderr,
            )
            return 2
        work = Path(tempfile.mkdtemp(prefix="ggmlref."))
        try:
            exe = build_ggml_harness(ggml_lib, work, args.cc)
            ref16 = run_ggml(exe, "f16", b"".join(struct.pack("<H", h) for h in pats))
            failures += compare_ggml_f16(f16_model, pats, ref16)
            ggml_info["f16"] = {"values": len(ref16), "bound": 0.0, "lib": ggml_lib}
            for fmt in FMT_ORDER:
                vals, terms = model_values(
                    z3_bin, fmt, blocks[fmt], timeout=args.z3_timeout, with_terms=True
                )
                ref = run_ggml(exe, fmt, b"".join(blocks[fmt]))
                problems, worst = compare_ggml(fmt, vals, terms, ref)
                failures += problems
                ggml_info[fmt] = {"values": len(ref), "worst_ratio": round(worst, 4)}
            if args.self_test:
                # The derived bound must catch a change far below float32 noise.
                vals, terms = model_values(
                    z3_bin, "q4k", blocks["q4k"], timeout=args.z3_timeout, with_terms=True
                )
                ref = run_ggml(exe, "q4k", b"".join(blocks["q4k"]))
                bumped = list(ref)
                bumped[0] = bumped[0] * (1.0 + 2.0 ** -18) if bumped[0] else 1.0
                caught = bool(compare_ggml("q4k", vals, terms, bumped)[0])
                controls.append({"mutation": "ggml_perturb", "lane": "ggml", "caught": caught})
                if not caught:
                    failures.append(
                        "mutation ggml_perturb: the bound did not notice a 2**-18 relative change"
                    )
        finally:
            shutil.rmtree(work, ignore_errors=True)

    if args.self_test:
        # A single wrong expected value must fail the release lane; otherwise a
        # stripped-print lane passing would mean nothing.
        bad_models = {k: list(v) for k, v in models.items()}
        bad_models["q4k"][0] += 1
        rc_bad, _out_bad, pkg_bad = run_blood(
            blood_source_assert(blocks, bad_models), args.blood_bin, args.timeout, None, "release"
        )
        cleanup(pkg_bad, False)
        caught = rc_bad != 0
        controls.append({"mutation": "release_assert_off_by_one", "lane": "release", "caught": caught})
        if not caught:
            failures.append("control: the release lane accepted a one-unit deviation")

        checks = (
            ("f16_subnormal", "f16"),
            ("q_nibble", "q4k"),
            ("q5k_qh_bit", "q5k"),
            ("q6k_qh_shift", "q6k"),
            ("q8_sign", "q8_0"),
        )
        for mut, fmt in checks:
            if fmt == "f16":
                bad_vals, _ = model_f16(z3_bin, mut, timeout=args.z3_timeout)
                lane = "xk_f16"
            else:
                bad_vals = model_values(
                    z3_bin, fmt, blocks[fmt], mut, timeout=args.z3_timeout
                )
                lane = f"xk_{fmt}"
            key = "xk_f16" if fmt == "f16" else f"xk_{fmt}"
            caught = bool(compare(fmt, bad_vals, actual.get(key, [])))
            controls.append({"mutation": mut, "lane": fmt, "caught": caught})
            if not caught:
                failures.append(f"mutation {mut}: comparison did not notice it ({fmt})")

    if args.json:
        print(
            json.dumps(
                {"lanes": summary, "ggml": ggml_info, "controls": controls, "failures": failures},
                indent=2,
            )
        )
        return 1 if failures else 0

    for lane, info in summary.items():
        bad = any(f.startswith(lane) for f in failures)
        print(
            f"{'MISMATCH' if bad else 'match':9s} {lane:22s} "
            f"{info['values']} values (blood {info['blood']})"
        )
    for lane, info in ggml_info.items():
        bad = any(f.startswith(f"ggml {lane}") for f in failures)
        if lane == "f16":
            note = "bit-exact"
        elif info["worst_ratio"] == 0.0:
            note = "exact in float32"
        else:
            note = f"max error {info['worst_ratio']:.3f} of the float32 bound"
        print(f"{'MISMATCH' if bad else 'match':9s} ggml {lane:5s} {info['values']} values ({note})")
    for c in controls:
        print(f"{'CAUGHT' if c['caught'] else 'MISSED':9s} mutation {c['mutation']} ({c['lane']})")
    if failures:
        print("\nfailures:")
        for f in failures:
            print(f"  {f}")
    else:
        total = sum(i["values"] for i in summary.values()) + sum(
            i["values"] for i in ggml_info.values()
        )
        print(
            f"\nall {total} values agree; controls "
            f"{sum(c['caught'] for c in controls)}/{len(controls)}"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
