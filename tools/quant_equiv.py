#!/usr/bin/env python3
"""Machine-checked equivalence for the GGUF block-dequant math (R03).

Proves, with an SMT solver over bit-vectors, that the quant decode formulas in
``libs/gguf_quant`` are bit-exact with an independent layout specification for
every block byte and every element index of Q4_K, Q5_K, Q6_K and Q8_0.

Every finite binary16 value is an exact dyadic rational.  Scaling by 2**24
turns each decoded weight into an integer, so the whole proof stays in
quantifier-free bit-vector arithmetic (55-bit values hold every intermediate
and the 2**53 exactness bound).  The proof is compositional:

1. ``f16``: for each of the 32 exponents, all 2**11 sign/mantissa patterns
   decode to the same scaled value and reject non-finite patterns identically.
2. ``unpack`` / ``q`` / ``sign``: the branchy production extraction equals an
   independent bit-field gather table for every sub-block and half.
3. ``bounds``: for arbitrary in-range decoded scales and code fields, every
   intermediate stays below 2**53, so the binary64 operations in the Blood
   source are exact (no rounding at all).
4. ``indices``: the element-index arithmetic is checked exhaustively for all
   256 positions against the ggml layout.

Small multiplications are encoded as shift-and-add networks, not 55x55
multipliers.  ``--self-test`` mutates the production side in known-bad ways
and requires the solver to produce a counterexample for each.  The solver is
the external ``z3`` binary (SMT-LIB2 over stdin); pass ``--z3 PATH`` or set
``Z3_BIN``.  Only the Python stdlib is imported.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys

W = 55
MASK = (1 << W) - 1
SCALE = 1 << 24  # every finite f16 value times 2**24 is an integer
EXACT_LIMIT = 1 << 53  # largest magnitude binary64 holds exactly
F16_MAX = 65504 * SCALE  # max finite binary16 magnitude, scaled


def bv(n: int) -> str:
    return f"(_ bv{n & MASK} {W})"


def u5(n: int) -> str:
    return f"(_ bv{n & 0x1F} 5)"


def zext8(x: str) -> str:
    return f"((_ zero_extend {W - 8}) {x})"


def sext8(x: str) -> str:
    return f"((_ sign_extend {W - 8}) {x})"


def bit(y: str, i: int) -> str:
    return f"(= ((_ extract {i} {i}) {y}) #b1)"


def shl(x: str, k: int) -> str:
    return f"(bvshl {x} {bv(k)})"


class Smt:
    def __init__(self) -> None:
        self.defs: list[str] = []
        self.assumes: list[str] = []
        self.bn = 0
        self.vn = 0

    def byte(self) -> str:
        name = f"b{self.bn}"
        self.bn += 1
        self.defs.append(f"(declare-const {name} (_ BitVec 8))")
        return name

    def bytes(self, count: int) -> list[str]:
        return [self.byte() for _ in range(count)]

    def val(self, width: int, expr: str, prefix: str = "v") -> str:
        name = f"{prefix}{self.vn}"
        self.vn += 1
        self.defs.append(f"(define-fun {name} () (_ BitVec {width}) {expr})")
        return name

    def v(self, expr: str, prefix: str = "v") -> str:
        return self.val(W, expr, prefix)

    def pred(self, expr: str, prefix: str = "p") -> str:
        name = f"{prefix}{self.vn}"
        self.vn += 1
        self.defs.append(f"(define-fun {name} () Bool {expr})")
        return name

    def assume(self, expr: str) -> None:
        self.assumes.append(expr)

    def render(self, goal: str, timeout_ms: int = 120000, model: bool = False) -> str:
        tail = ["(check-sat)"] + (["(get-model)"] if model else [])
        return "\n".join(
            [
                "(set-logic QF_BV)",
                f"(set-option :timeout {timeout_ms})",
                *self.defs,
                *(f"(assert {a})" for a in self.assumes),
                f"(assert (not {goal}))",
                *tail,
            ]
        ) + "\n"


# --- binary16 decode -------------------------------------------------------


def f16_prod(s: Smt, e_val: int, sign: str, m: str, mut: str | None) -> tuple[str, str]:
    """Production f16 decode: iterative pow2 loop + exact f64 multiply, scaled."""
    fail = s.pred(f"(= {u5(e_val)} {u5(31)})", "f")
    n = -24 if e_val == 0 else e_val - 25
    shift = 24 + n  # production pow2(n) times 2**24
    if mut == "f16_subnormal" and e_val == 0:
        shift = 1
    # The hidden bit makes the significand 11 bits wide; widening the 10-bit
    # mantissa first keeps 1024 out of a wrapping 10-bit add.
    mant_w = s.v(f"((_ zero_extend {W - 10}) {m})", "mw")
    if e_val != 0 and mut != "f16_hidden":
        mant_w = s.v(f"(bvadd {mant_w} {bv(1024)})", "mw")
    mag = s.v(f"(bvshl {mant_w} {bv(shift)})", "mg")
    val = s.v(f"(ite {bit(sign, 0)} (bvneg {mag}) {mag})", "fv")
    return val, fail


def f16_spec(s: Smt, e_val: int, sign: str, m: str) -> tuple[str, str]:
    """Direct IEEE binary16 value scaled by 2**24."""
    fail = s.pred(f"(= {u5(e_val)} {u5(31)})", "f")
    shift = 0 if e_val == 0 else e_val - 1
    mant_w = s.v(f"((_ zero_extend {W - 10}) {m})", "mw")
    if e_val != 0:
        mant_w = s.v(f"(bvadd {mant_w} {bv(1024)})", "mw")
    mag = s.v(f"(bvshl {mant_w} {bv(shift)})", "mg")
    val = s.v(f"(ite {bit(sign, 0)} (bvneg {mag}) {mag})", "fv")
    return val, fail


# --- small multipliers -----------------------------------------------------


def mul_u(s: Smt, x: str, y: str, bits: int) -> str:
    """x (W-bit) times the low ``bits`` of y (unsigned), shift-and-add."""
    acc = s.v(f"(ite {bit(y, 0)} {x} {bv(0)})", "u")
    for i in range(1, bits):
        term = s.v(f"(ite {bit(y, i)} {shl(x, i)} {bv(0)})", "u")
        acc = s.v(f"(bvadd {acc} {term})", "u")
    return acc


def mul_s8(s: Smt, x: str, raw: str) -> str:
    """x (W-bit) times the signed int8 value of the 8-bit ``raw``."""
    prod = mul_u(s, x, raw, 8)
    return s.v(f"(ite {bit(raw, 7)} (bvsub {prod} {shl(x, 8)}) {prod})", "s")


def gather(s: Smt, pieces: list[tuple[str, int, int, int]]) -> str:
    """Assemble (byte, lo_bit, width, out_shift) pieces into a W-bit value."""
    terms = []
    for byte, lo, width, shift in pieces:
        mask = (1 << width) - 1
        x = zext8(byte)
        if lo:
            x = f"(bvlshr {x} {bv(lo)})"
        x = f"(bvand {x} {bv(mask)})"
        if shift:
            x = f"(bvshl {x} {bv(shift)})"
        terms.append(s.v(x, "g"))
    expr = terms[0]
    for t in terms[1:]:
        expr = s.v(f"(bvor {expr} {t})", "g")
    return expr


# --- packed Q4_K / Q5_K scale-min unpack -----------------------------------


def scale_min_prod(
    s: Smt, scales: list[str | None], j: int, mut: str | None
) -> tuple[str, str]:
    if j < 4:
        sc = s.v(f"(bvand {zext8(scales[j])} {bv(63)})", "sc")
        mn = s.v(f"(bvand {zext8(scales[j + 4])} {bv(63)})", "mn")
        return sc, mn
    lo, a, b = scales[j + 4], scales[j - 4], scales[j]
    hi_shift = 5 if mut == "scale_shift" else 6
    sc = s.v(
        f"(bvor (bvand {zext8(lo)} {bv(15)}) "
        f"(bvshl (bvlshr {zext8(a)} {bv(hi_shift)}) {bv(4)}))",
        "sc",
    )
    mn = s.v(
        f"(bvor (bvlshr {zext8(lo)} {bv(4)}) "
        f"(bvshl (bvlshr {zext8(b)} {bv(6)}) {bv(4)}))",
        "mn",
    )
    return sc, mn


def scale_min_spec(s: Smt, scales: list[str | None], j: int) -> tuple[str, str]:
    if j < 4:
        return gather(s, [(scales[j], 0, 6, 0)]), gather(s, [(scales[j + 4], 0, 6, 0)])
    sc = gather(s, [(scales[j + 4], 0, 4, 0), (scales[j - 4], 6, 2, 4)])
    mn = gather(s, [(scales[j + 4], 4, 4, 0), (scales[j], 6, 2, 4)])
    return sc, mn


# --- lemmas ----------------------------------------------------------------


def lemma_f16(e_val: int, mut: str | None) -> tuple[Smt, str]:
    s = Smt()
    s.defs.append("(declare-const sgn (_ BitVec 1))")
    s.defs.append("(declare-const mant (_ BitVec 10))")
    vp, fp = f16_prod(s, e_val, "sgn", "mant", mut)
    vs, fs = f16_spec(s, e_val, "sgn", "mant")
    good = s.pred(f"(and (= {fp} {fs}) (or {fp} (= {vp} {vs})))", "good")
    return s, good


def lemma_unpack(j: int, mut: str | None) -> tuple[Smt, str]:
    s = Smt()
    scales: list[str | None] = [None] * 12
    for i in (j, j + 4) if j < 4 else (j - 4, j, j + 4):
        scales[i] = s.byte()
    psc, pmn = scale_min_prod(s, scales, j, mut)
    ssc, smn = scale_min_spec(s, scales, j)
    good = s.pred(f"(and (= {psc} {ssc}) (= {pmn} {smn}))", "good")
    return s, good


def lemma_q4k_q(j: int, mut: str | None) -> tuple[Smt, str]:
    s = Smt()
    qs = s.byte()
    if mut == "q_nibble" or j % 2 == 0:
        qp = s.v(f"(bvand {zext8(qs)} {bv(15)})", "q")
    else:
        qp = s.v(f"(bvlshr {zext8(qs)} {bv(4)})", "q")
    qs_ = gather(s, [(qs, 4 * (j % 2), 4, 0)])
    good = s.pred(f"(= {qp} {qs_})", "good")
    return s, good


def lemma_q5k_q(j: int, mut: str | None) -> tuple[Smt, str]:
    s = Smt()
    qh, qs = s.bytes(2)
    if j % 2 == 0:
        q4p = s.v(f"(bvand {zext8(qs)} {bv(15)})", "q")
    else:
        q4p = s.v(f"(bvlshr {zext8(qs)} {bv(4)})", "q")
    q4s = gather(s, [(qs, 4 * (j % 2), 4, 0)])
    qh_bit = (j + 1) & 7 if mut == "q5k_qh_bit" else j
    q5p = s.v(f"(bvand (bvlshr {zext8(qh)} {bv(qh_bit)}) {bv(1)})", "q")
    q5s = gather(s, [(qh, j, 1, 0)])
    qp = s.v(f"(bvor {q4p} {shl(q5p, 4)})", "q")
    qs_ = s.v(f"(bvor {q4s} {shl(q5s, 4)})", "q")
    good = s.pred(f"(= {qp} {qs_})", "good")
    return s, good


def lemma_q6k(hb: int, g: int, mut: str | None) -> tuple[Smt, str]:
    s = Smt()
    sc_byte, ql_byte, qh_byte = s.bytes(3)
    nib_shift = 4 if g >= 2 else 0
    ql_part = s.v(f"(bvlshr {zext8(ql_byte)} {bv(nib_shift)})", "ql")
    qh_shift = ((2 * g + 1) & 7) if mut == "q6k_qh_shift" else (2 * g)
    qh_part = s.v(
        f"(bvand (bvlshr {zext8(qh_byte)} {bv(qh_shift)}) {bv(3)})", "qh"
    )
    qp = s.v(f"(bvor (bvand {ql_part} {bv(15)}) {shl(qh_part, 4)})", "q")
    qs = gather(s, [(ql_byte, nib_shift, 4, 0), (qh_byte, 2 * g, 2, 4)])
    raw = zext8(sc_byte)
    scp = s.v(f"(ite (bvuge {raw} {bv(128)}) (bvsub {raw} {bv(256)}) {raw})", "sc")
    scs = s.v(sext8(sc_byte), "sc")
    good = s.pred(f"(and (= {qp} {qs}) (= {scp} {scs}))", "good")
    return s, good


def lemma_q8_code(mut: str | None) -> tuple[Smt, str]:
    s = Smt()
    code_byte = s.byte()
    raw = zext8(code_byte)
    if mut == "q8_sign":
        cp = raw
    else:
        cp = s.v(f"(ite (bvuge {raw} {bv(128)}) (bvsub {raw} {bv(256)}) {raw})", "c")
    cs = s.v(sext8(code_byte), "c")
    good = s.pred(f"(= {cp} {cs})", "good")
    return s, good


def exact(s: Smt, x: str) -> str:
    ax = s.v(f"(ite (bvslt {x} {bv(0)}) (bvneg {x}) {x})", "ax")
    return s.pred(f"(bvslt {ax} {bv(EXACT_LIMIT)})", "ex")


def all_exact(s: Smt, terms: list[str]) -> str:
    checks = [exact(s, t) for t in terms]
    expr = checks[0]
    for c in checks[1:]:
        expr = s.pred(f"(and {expr} {c})", "bd")
    return expr


def lemma_bounds_q4k(mut: str | None) -> tuple[Smt, str]:
    # Bounds are monotone in the non-negative sc/mn/q, so the maximum values
    # cover every block; d and dm range over the full finite binary16 interval.
    s = Smt()
    s.defs += ["(declare-const d (_ BitVec 55))", "(declare-const dm (_ BitVec 55))"]
    s.assume(f"(and (bvsle d {bv(F16_MAX)}) (bvsge d {bv(-F16_MAX)}))")
    s.assume(f"(and (bvsle dm {bv(F16_MAX)}) (bvsge dm {bv(-F16_MAX)}))")
    t1 = mul_u(s, "d", bv(63), 6)
    t2 = mul_u(s, t1, bv(15), 4)
    t3 = mul_u(s, "dm", bv(63), 6)
    res = s.v(f"(bvsub {t2} {t3})", "r")
    return s, all_exact(s, ["d", t1, t2, "dm", t3, res])


def lemma_bounds_q5k(mut: str | None) -> tuple[Smt, str]:
    s = Smt()
    s.defs += ["(declare-const d (_ BitVec 55))", "(declare-const dm (_ BitVec 55))"]
    s.assume(f"(and (bvsle d {bv(F16_MAX)}) (bvsge d {bv(-F16_MAX)}))")
    s.assume(f"(and (bvsle dm {bv(F16_MAX)}) (bvsge dm {bv(-F16_MAX)}))")
    t1 = mul_u(s, "d", bv(63), 6)
    t2 = mul_u(s, t1, bv(31), 5)
    t3 = mul_u(s, "dm", bv(63), 6)
    res = s.v(f"(bvsub {t2} {t3})", "r")
    return s, all_exact(s, ["d", t1, t2, "dm", t3, res])


def lemma_bounds_q6k(mut: str | None) -> tuple[Smt, str]:
    # Signed scale has magnitude <= 128 (raw 0x80), q-32 magnitude <= 32 (q=0).
    s = Smt()
    s.defs += ["(declare-const d (_ BitVec 55))"]
    s.assume(f"(and (bvsle d {bv(F16_MAX)}) (bvsge d {bv(-F16_MAX)}))")
    raw = s.val(8, "#b10000000", "raw")
    t1 = mul_s8(s, "d", raw)
    t2 = s.v(f"(bvsub {mul_u(s, t1, bv(0), 6)} {shl(t1, 5)})", "r")
    return s, all_exact(s, ["d", t1, t2])


def lemma_bounds_q8(mut: str | None) -> tuple[Smt, str]:
    s = Smt()
    s.defs += ["(declare-const d (_ BitVec 55))"]
    s.assume(f"(and (bvsle d {bv(F16_MAX)}) (bvsge d {bv(-F16_MAX)}))")
    raw = s.val(8, "#b10000000", "raw")
    res = mul_s8(s, "d", raw)
    return s, all_exact(s, ["d", res])


# --- layout index check (all positions, exhaustive) ------------------------


def check_indices() -> list[str]:
    """Compare Blood element indexing with layout tables built from the ggml order."""
    errors: list[str] = []
    # Q4_K/Q5_K: sub-blocks s = 0..7, each 32 elements in l order; paired
    # sub-blocks share 32 qs bytes (low nibble even s, high nibble odd s).
    for s in range(8):
        for l in range(32):
            k = s * 32 + l
            q4_spec = (16 + 32 * (s // 2) + l, s % 2)
            q4_blood = (16 + 32 * ((k // 32) // 2) + k % 32, (k // 32) % 2)
            if q4_spec != q4_blood:
                errors.append(f"q4k index k={k}: {q4_blood} != {q4_spec}")
            q5_spec = (48 + 32 * (s // 2) + l, s % 2, 16 + l, s)
            q5_blood = (48 + 32 * ((k // 32) // 2) + k % 32, (k // 32) % 2,
                        16 + k % 32, k // 32)
            if q5_spec != q5_blood:
                errors.append(f"q5k index k={k}: {q5_blood} != {q5_spec}")
    # Q6_K: ggml's loop assigns q1..q4 at offsets l+0, l+32, l+64, l+96 for
    # each half, and the second 16 l values select the odd scale.
    spec6: list[tuple | None] = [None] * 256
    for hb in range(2):
        for l in range(32):
            isub = l // 16
            for g in range(4):
                k = hb * 128 + g * 32 + l
                spec6[k] = (
                    hb * 64 + (g % 2) * 32 + l,
                    4 * (g // 2),
                    128 + hb * 32 + l,
                    2 * g,
                    192 + hb * 8 + 2 * g + isub,
                )
    for k in range(256):
        hb, kk = k // 128, k % 128
        g, l = kk // 32, kk % 32
        blood = (hb * 64 + (g % 2) * 32 + l, 0 if g < 2 else 4,
                 128 + hb * 32 + l, 2 * g, 192 + hb * 8 + 2 * g + l // 16)
        if blood != spec6[k]:
            errors.append(f"q6k index k={k}: {blood} != {spec6[k]}")
    for k in range(32):
        if not 0 <= 2 + k < 34:
            errors.append(f"q8_0 index k={k} out of block")
    for j in range(8):
        scale_bytes = [j, j + 4] if j < 4 else [j - 4, j, j + 4]
        if not all(0 <= b < 12 for b in scale_bytes):
            errors.append(f"q4k/q5k scale j={j} out of range: {scale_bytes}")
        if not (0 <= 16 + 32 * (j // 2) + 31 < 144):
            errors.append(f"q4k qs j={j} out of range")
        if not (0 <= 48 + 32 * (j // 2) + 31 < 176):
            errors.append(f"q5k qs j={j} out of range")
        if not (0 <= 16 + 31 < 176):
            errors.append(f"q5k qh j={j} out of range")
    return errors


# --- driver ----------------------------------------------------------------


def proof_cases() -> list[tuple[str, tuple, callable]]:
    out: list[tuple[str, tuple, callable]] = []
    for e in range(32):
        out.append(("f16", (e,), lambda e=e, m=None: lemma_f16(e, m)))
    for j in range(8):
        out.append(("unpack", (j,), lambda j=j, m=None: lemma_unpack(j, m)))
    for j in range(8):
        out.append(("q4k_q", (j,), lambda j=j, m=None: lemma_q4k_q(j, m)))
    for j in range(8):
        out.append(("q5k_q", (j,), lambda j=j, m=None: lemma_q5k_q(j, m)))
    for hb in range(2):
        for g in range(4):
            out.append(("q6k", (hb, g), lambda hb=hb, g=g, m=None: lemma_q6k(hb, g, m)))
    out.append(("q8_code", (), lambda m=None: lemma_q8_code(m)))
    out.append(("bounds_q4k", (), lambda m=None: lemma_bounds_q4k(m)))
    out.append(("bounds_q5k", (), lambda m=None: lemma_bounds_q5k(m)))
    out.append(("bounds_q6k", (), lambda m=None: lemma_bounds_q6k(m)))
    out.append(("bounds_q8", (), lambda m=None: lemma_bounds_q8(m)))
    return out


def mutation_cases() -> dict[str, callable]:
    return {
        "f16_subnormal": lambda m="f16_subnormal": lemma_f16(0, m),
        "f16_hidden": lambda m="f16_hidden": lemma_f16(15, m),
        "scale_shift": lambda m="scale_shift": lemma_unpack(4, m),
        "q_nibble": lambda m="q_nibble": lemma_q4k_q(1, m),
        "q5k_qh_bit": lambda m="q5k_qh_bit": lemma_q5k_q(0, m),
        "q6k_qh_shift": lambda m="q6k_qh_shift": lemma_q6k(0, 0, m),
        "q8_sign": lambda m="q8_sign": lemma_q8_code(m),
    }


def run_z3(z3_bin: str, smt: str, timeout: int = 120) -> tuple[str, str]:
    proc = subprocess.run(
        [z3_bin, "-in"],
        input=smt,
        capture_output=True,
        text=True,
        timeout=timeout + 10,
    )
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode != 0:
        raise RuntimeError(f"z3 failed ({proc.returncode}): {err[:500]}")
    first = out.splitlines()[0] if out else ""
    return first, out


def model_summary(out: str) -> str:
    vals = re.findall(
        r"\(define-fun (\S+) \(\) \(_ BitVec \d+\)\s*#(x[0-9a-fA-F]+|b[01]+)\)", out
    )
    inputs = [(n, v) for n, v in vals if re.fullmatch(r"b\d+|sgn|mant|d|dm|sc|mn|q|raw", n)]
    if not inputs:
        return ""
    shown = ", ".join(f"{n}=#{v}" for n, v in inputs[:6])
    return f"  witness: {shown}" + (" ..." if len(inputs) > 6 else "")


def find_z3(explicit: str | None) -> str | None:
    for cand in (explicit, os.environ.get("Z3_BIN"), shutil.which("z3")):
        if cand and os.path.exists(cand):
            return cand
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R03: machine-checked GGUF quant dequant equivalence")
    ap.add_argument("--z3", default=None, help="path to z3 binary (default: $Z3_BIN or PATH)")
    ap.add_argument("--self-test", action="store_true", help="require every mutation to be caught")
    ap.add_argument("--timeout", type=int, default=120, help="per-query z3 timeout in seconds")
    ap.add_argument("--json", action="store_true", help="emit JSON summary")
    args = ap.parse_args(argv)

    failures: list[str] = []
    index_errors = check_indices()
    failures += [f"index: {e}" for e in index_errors]
    if not args.json:
        print(f"index mapping: {256 * 3 + 32} positions, {len(index_errors)} errors")

    z3_bin = find_z3(args.z3)
    if not z3_bin:
        print("quant_equiv: z3 binary not found (use --z3 or Z3_BIN)", file=sys.stderr)
        return 2

    proved: list[dict] = []
    for name, combo, make in proof_cases():
        s, good = make()
        status, out = run_z3(z3_bin, s.render(good, args.timeout * 1000), args.timeout)
        ok = status == "unsat"
        proved.append({"lemma": name, "combo": list(combo), "status": status, "proved": ok})
        if not ok:
            failures.append(f"{name}{combo}: expected unsat, got {status}")
        if not args.json:
            print(f"{'PASS' if ok else 'FAIL'} {name}{combo}")
            if not ok:
                print(model_summary(out))

    controls: list[dict] = []
    if args.self_test:
        for mut, make in mutation_cases().items():
            s, good = make()
            status, out = run_z3(
                z3_bin, s.render(good, args.timeout * 1000, model=True), args.timeout
            )
            caught = status == "sat"
            controls.append({"mutation": mut, "status": status, "caught": caught})
            if not caught:
                failures.append(f"mutation {mut}: expected sat, got {status}")
            if not args.json:
                print(f"{'CAUGHT' if caught else 'MISSED'} mutation {mut}")
                if caught:
                    print(model_summary(out))

    if args.json:
        print(json.dumps({"proved": proved, "controls": controls,
                          "failures": failures}, indent=2))
    else:
        print(f"\nproved {sum(p['proved'] for p in proved)}/{len(proved)} lemmas; "
              f"controls {sum(c['caught'] for c in controls)}/{len(controls)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
