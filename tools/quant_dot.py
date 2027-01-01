#!/usr/bin/env python3
"""R03c: certified error budget for the GGUF row-dot reference.

The dequant lanes of R03 pin every decoded weight exactly. The value production
actually compares against GPU kernels is the row dot, libs/gguf_quant's
'q4k_row_dot_abs' and friends, which sums those products in binary64. That sum
rounds, so it has always been described as "tolerance-gated" with no statement
of how much of the tolerance the reference itself consumes.

This tool replaces that gap with a derived budget and an exact check:

* every product is exact - R03's bounds lemma keeps each scaled term below
  2**53, so a weight and a finite binary16 activation multiply exactly;
* the only rounding is the n-1 additions, so recursive summation gives
  |fl(sum) - sum| <= gamma_(n-1) * sum|p|, with gamma_k = k*eps/(1-k*eps) and
  eps = 2**-53 (Higham, Thm 3.1);
* the exact sum is computed with Fractions from the modelled values, so the
  reference is compared against exact arithmetic, not against another float
  implementation.

The same run reports the headroom between that budget and the 4*mag/2048 GPU
gate in 'routed_ok', i.e. how much of the kernel tolerance the reference can
possibly consume.

Usage::

    python3 tools/quant_dot.py            # needs z3 and the Blood toolchain
    python3 tools/quant_dot.py --self-test

Exit codes: 0 every case inside its budget, 1 budget or control failure,
2 missing tool, 3 Blood refused or crashed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quant_crosscheck as xc  # noqa: E402
import quant_equiv as qe  # noqa: E402

BLOOD_DOT = {
    "q4k": "q4k_row_dot_abs",
    "q5k": "q5k_row_dot_abs",
    "q6k": "q6k_row_dot_abs",
    "q8_0": "q8_0_row_dot_abs",
}

EPS64 = 2.0 ** -53
VALUE_SCALE = 1 << 24
GPU_GATE_FACTOR = 4.0 / 2048.0  # routed_ok: err <= 4*mag/2048 + 1e-6

# (format, blocks per row). 4096 elements is a real Qwen4/Gemma K dimension.
CASES = (
    ("q8_0", 1),
    ("q4k", 1),
    ("q4k", 4),
    ("q5k", 4),
    ("q6k", 4),
    ("q4k", 16),
)


def gamma(k: int) -> float:
    """Higham's gamma_k for unit roundoff eps64."""
    kk = k * EPS64
    return kk / (1.0 - kk) if kk < 1.0 else float("inf")


def x_bits(n: int) -> list[int]:
    """Deterministic finite binary16 activations, mixed magnitudes and signs."""
    halves = [
        0x3C00, 0xBC00, 0x3800, 0xB800, 0x3400, 0xB400, 0x3000, 0xB000,
        0x0001, 0x8001, 0x03FF, 0x7BFF, 0xFBFF, 0x3555, 0xB555, 0x0421,
    ]
    return [halves[(i * 5 + i // 7) % len(halves)] for i in range(n)]


def row_blocks(fmt: str, n_blocks: int) -> bytes:
    """A row of corpus blocks, cycled and starting past the all-zero block."""
    blocks = xc.corpus(fmt)
    return b"".join(blocks[(i + 1) % len(blocks)] for i in range(n_blocks))


def blood_source(cases: list[tuple[str, int]]) -> str:
    parts = ["namespace xcheck"]
    for fmt, n_blocks in cases:
        nb = xc.BLOCK_BYTES[fmt]
        k_dim = xc.BLOCK_ELEMS[fmt] * n_blocks
        weights = row_blocks(fmt, n_blocks)
        halves = x_bits(k_dim)
        wlit = ", ".join(f"{b}u8" for b in weights)
        xlit = ", ".join(f"{h}u16" for h in halves)
        # A row dot reaches ~1e14 in real units, so its 2**24-scaled form
        # overflows i64. Split each value into hi*2**32 + lo, which recovers the
        # binary64 result exactly from two integers.
        parts.append(
            f'test "xk_dot_{fmt}_{n_blocks}" {{\n'
            f"    let w: Vec<u8> = [{wlit}]\n"
            f"    let x: Vec<u16> = [{xlit}]\n"
            f"    let (a, m) = vein.gguf_quant.{BLOOD_DOT[fmt]}("
            f"w[..], 0u64, x[..], 0u64, {k_dim}u64)?\n"
            "    let sa = a * 16777216.0\n"
            "    let ha = (sa / 4294967296.0).to_i64()\n"
            "    let _ = dbg(ha)\n"
            "    let _ = dbg((sa - ha.to_f64() * 4294967296.0).to_i64())\n"
            "    let sm = m * 16777216.0\n"
            "    let hm = (sm / 4294967296.0).to_i64()\n"
            "    let _ = dbg(hm)\n"
            "    let _ = dbg((sm - hm.to_f64() * 4294967296.0).to_i64())\n"
            "}"
        )
    return "\n\n".join(parts) + "\n"


def blood_source_assert(
    cases: list[tuple[str, int]], expected: dict[str, tuple[float, float, float, float]]
) -> str:
    """Assert-only source for the release lane (Blood strips dbg there).

    expected maps the test name to (sum, mag, sum_bound, mag_bound) as floats.
    The bounds are the same gamma_(n-1) * mag budget the Python side uses, so the
    optimized build is checked against the exact value, not against -O0 output.
    """
    parts = ["namespace xcheck"]
    for fmt, n_blocks in cases:
        nb = xc.BLOCK_BYTES[fmt]
        k_dim = xc.BLOCK_ELEMS[fmt] * n_blocks
        weights = row_blocks(fmt, n_blocks)
        halves = x_bits(k_dim)
        wlit = ", ".join(f"{b}u8" for b in weights)
        xlit = ", ".join(f"{h}u16" for h in halves)
        name = f"xk_dot_{fmt}_{n_blocks}"
        want_sum, want_mag, sum_bound, mag_bound = expected[name]
        parts.append(
            f'test "xk_rel_{name}" {{\n'
            f"    let w: Vec<u8> = [{wlit}]\n"
            f"    let x: Vec<u16> = [{xlit}]\n"
            f"    let (a, m) = vein.gguf_quant.{BLOOD_DOT[fmt]}("
            f"w[..], 0u64, x[..], 0u64, {k_dim}u64)?\n"
            f"    let da = a - {want_sum!r}\n"
            "    assert (if da < 0.0 { 0.0 - da } else { da }) <= "
            f"{sum_bound!r}\n"
            f"    let dm = m - {want_mag!r}\n"
            "    assert (if dm < 0.0 { 0.0 - dm } else { dm }) <= "
            f"{mag_bound!r}\n"
            "}"
        )
    return "\n\n".join(parts) + "\n"


def model_terms(
    z3_bin: str, fmt: str, n_blocks: int, halves: list[int], timeout: int
) -> tuple[list[int], list[int]]:
    """Exact scaled weights (times 2**24) and activations (times 2**24)."""
    blocks = [row_blocks(fmt, n_blocks)[i * xc.BLOCK_BYTES[fmt] : (i + 1) * xc.BLOCK_BYTES[fmt]]
              for i in range(n_blocks)]
    weights: list[int] = []
    for block in blocks:
        s = qe.Smt()
        names = [xc.dequant_scaled(s, fmt, block, k) for k in range(xc.BLOCK_ELEMS[fmt])]
        weights += xc._eval_script(z3_bin, xc._chunk_script(s, names), len(names), timeout)
    acts: list[int] = []
    for start in range(0, len(halves), xc.F16_CHUNK):
        s = qe.Smt()
        group = halves[start : start + xc.F16_CHUNK]
        names = [
            xc.f16_scaled(s, bytes([h & 0xFF, (h >> 8) & 0xFF]), 0) for h in group
        ]
        acts += xc._eval_script(z3_bin, xc._chunk_script(s, names), len(names), timeout)
    return weights, acts


def exact_stats(weights: list[int], acts: list[int]) -> tuple[Fraction, Fraction]:
    """Exact sum of products and exact sum of |products|, scaled by 2**24."""
    total = sum(w * a for w, a in zip(weights, acts))
    mag = sum(abs(w * a) for w, a in zip(weights, acts))
    return Fraction(total, VALUE_SCALE), Fraction(mag, VALUE_SCALE)


def unpack(got: list[int]) -> tuple[Fraction, Fraction]:
    """Rebuild the exact scaled (acc, mag) from the hi*2**32 + lo pairs."""
    if len(got) != 4:
        raise ValueError(f"expected 4 printed integers, got {len(got)}")
    acc = Fraction(got[0]) * (1 << 32) + Fraction(got[1])
    mag = Fraction(got[2]) * (1 << 32) + Fraction(got[3])
    return acc, mag


def check_case(
    fmt: str, n_blocks: int, weights: list[int], acts: list[int], got: list[int]
) -> tuple[list[str], dict]:
    """Compare the printed (acc, mag) against exact arithmetic and the budget."""
    problems: list[str] = []
    if len(got) != 4:
        return [f"{fmt}/{n_blocks}: expected 4 printed integers, got {len(got)}"], {}
    n = len(weights)
    exact_sum, exact_mag = exact_stats(weights, acts)
    g = gamma(n - 1)
    budget = g * exact_mag
    acc, mag = unpack(got)
    acc_err = abs(acc - exact_sum)
    mag_err = abs(mag - exact_mag)
    # The split print is exact, so no truncation slack is needed.
    slack = Fraction(0)
    if acc_err > budget + slack:
        problems.append(
            f"{fmt}/{n_blocks}: sum error {float(acc_err):.3e} exceeds budget {float(budget):.3e}"
        )
    if mag_err > budget + slack:
        problems.append(
            f"{fmt}/{n_blocks}: magnitude error {float(mag_err):.3e} exceeds budget "
            f"{float(budget):.3e}"
        )
    ratio = float(acc_err / budget) if budget else 0.0
    headroom = float(budget / (GPU_GATE_FACTOR * exact_mag)) if exact_mag else 0.0
    return problems, {
        "format": fmt,
        "blocks": n_blocks,
        "terms": n,
        "budget_ratio": round(ratio, 6),
        "gate_fraction": headroom,
    }


# --- is the GPU gate big enough? -------------------------------------------
#
# 'routed_ok' allows err <= 4*mag/2048 = 2**-9 * mag. The budget above bounds the
# *reference*; this section bounds the *kernel* the gate is applied to, so the
# constant is derived instead of asserted.
#
# shaders/routed_q4k.comp - the kernel run_routed_probe gates - dequantizes each
# weight in f32, stores it to shared float16_t, multiplies f16 by f16 and
# accumulates in coopmat<float>. Relative to sum|w x| = mag that leaves three
# error sources:
#
#   weight rounded to f16        <= 2**-11                      (round-to-nearest)
#   n-1 f32 additions            <= gamma_(n-1) with u = 2**-24
#   f32 store of the result      <= 2**-24 * |sum| <= 2**-24 * mag
#
# so the gate covers the kernel when 2**-11 + gamma_(n-1) + 2**-24 <= 2**-9.
# The constant is therefore four times the f16 rounding floor, and the spare
# three quarters pay for f32 accumulation.

U16 = 2.0 ** -11  # binary16 unit roundoff: the dequantized weight is rounded
U32 = 2.0 ** -24  # binary32 unit roundoff: accumulation and the f32 store

# Widths vein's gated kernels actually run at: the 256-element block width,
# Qwen4 n_embd 4096 / FFN 5120, Gemma-4 n_embd 2816 / FFN 5632, and 8192 for
# long-context projections.
GATE_K_DIMS = (256, 1024, 2048, 2816, 4096, 5120, 5632, 8192)

SHADER = Path(__file__).resolve().parent.parent / "shaders" / "routed_q4k.comp"
SHADER_PREMISE = (
    ("layout(binding = 4) writeonly buffer Y { float y[]; };", "an f32 output buffer"),
    ("shared float16_t As[BM * LDS];", "weights staged as f16"),
    (
        "coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc[4];",
        "an f32 accumulator",
    ),
    ("coopMatMulAdd(a, b, acc[i]);", "an MMA accumulate step"),
)
SHADER_FORBIDDEN = (
    (
        "coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>",
        "an f16 accumulator, which this gate does not cover",
    ),
)


def acc_gamma(n_terms: int, u: float = U32) -> float:
    """Higham's gamma for n_terms-1 additions at unit roundoff u."""
    k = max(n_terms - 1, 0) * u
    return k / (1.0 - k) if k < 1.0 else float("inf")


def kernel_bound(n_terms: int, u_weight: float = U16, u_acc: float = U32) -> float:
    """Worst-case |gpu - exact| / mag for the gated kernel model."""
    return u_weight + acc_gamma(n_terms, u_acc) + u_acc


def gate_headroom(
    n_terms: int, u_weight: float = U16, gate: float = GPU_GATE_FACTOR, u_acc: float = U32
) -> float:
    """How many times the gate exceeds the kernel's worst-case error."""
    need = kernel_bound(n_terms, u_weight, u_acc)
    return gate / need if need > 0.0 else float("inf")


def max_covered_terms(
    u_weight: float = U16, gate: float = GPU_GATE_FACTOR, u_acc: float = U32
) -> int:
    """Largest term count the gate covers (solves gamma_(n-1) = gate - u_w - u_acc)."""
    spare = gate - u_weight - u_acc
    if spare <= 0.0:
        return 0
    return int(spare / (u_acc * (1.0 + spare))) + 1


def gate_report(
    u_weight: float = U16, gate: float = GPU_GATE_FACTOR, u_acc: float = U32
) -> list[dict]:
    rows = []
    for n in GATE_K_DIMS:
        need = kernel_bound(n, u_weight, u_acc)
        rows.append(
            {
                "terms": n,
                "need": need,
                "gate": gate,
                "headroom": gate / need if need > 0.0 else float("inf"),
                "covered": need <= gate,
            }
        )
    return rows


def check_shader_premise(text: str | None = None) -> list[str]:
    """The derivation assumes a precision model; verify the gated source holds it."""
    if text is None:
        if not SHADER.exists():
            return [f"missing {SHADER.name}"]
        text = SHADER.read_text(encoding="utf-8")
    problems = [
        f"shader lost {why}: no {need!r}" for need, why in SHADER_PREMISE if need not in text
    ]
    problems += [f"shader has {why}" for need, why in SHADER_FORBIDDEN if need in text]
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R03c: certified row-dot error budget")
    ap.add_argument("--z3", default=None, help="path to z3 binary (default: $Z3_BIN or PATH)")
    ap.add_argument("--blood-bin", default=xc.BLOOD_BIN_DEFAULT, help="path to blood binary")
    ap.add_argument("--self-test", action="store_true", help="require perturbed results to be caught")
    ap.add_argument("--timeout", type=int, default=900, help="Blood test timeout in seconds")
    ap.add_argument("--z3-timeout", type=int, default=180, help="per z3 call timeout in seconds")
    ap.add_argument("--json", action="store_true", help="emit a JSON summary")
    args = ap.parse_args(argv)

    # The gate's adequacy needs no solver or GPU: it is a derivation over the
    # constant, checked against the precision model of the shader it gates.
    gate_rows = gate_report()
    gate_failures = [f"gate: {p}" for p in check_shader_premise()]
    gate_failures += [
        f"gate: {r['terms']} terms need {r['need']:.3e} * mag but the gate is {r['gate']:.3e}"
        for r in gate_rows
        if not r["covered"]
    ]
    thin = [r for r in gate_rows if r["headroom"] < 1.5]
    gate_failures += [
        f"gate: {r['terms']} terms keep only {r['headroom']:.2f}x headroom" for r in thin
    ]
    gate_controls: list[dict] = []
    if args.self_test:
        # The gate is four times the f16 rounding floor; a constant that does not
        # have that relation has no derivation behind it.
        exact = GPU_GATE_FACTOR == 4.0 * U16
        gate_controls.append({"check": "gate is 4x the f16 floor", "caught": exact})
        if not exact:
            gate_failures.append("gate: the constant is no longer 4x the f16 rounding floor")
        # An f16 accumulator is uncovered at every width vein runs at; that is
        # the assumption this derivation exists to protect.
        covered = [r["terms"] for r in gate_report(u_acc=U16) if r["covered"]]
        gate_controls.append(
            {"check": "an f16 accumulator is uncovered at every width", "caught": not covered}
        )
        if covered:
            gate_failures.append(f"gate: an f16 accumulator would pass at {covered}")
        # Mutating the shader's accumulator type must invalidate the premise.
        try:
            text = SHADER.read_text(encoding="utf-8")
        except OSError:
            text = ""
        mutated = text.replace(
            "coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>",
            "coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>",
        )
        caught = bool(mutated) and bool(check_shader_premise(mutated))
        gate_controls.append({"check": "an f16 accumulator is rejected", "caught": caught})
        if not caught:
            gate_failures.append("gate: the premise check did not notice an f16 accumulator")

    z3_bin = qe.find_z3(args.z3)
    if not z3_bin:
        for g in gate_rows:
            print(
                f"gate      {g['terms']:5d} terms  kernel needs {g['need']:.3e} * mag  "
                f"headroom {g['headroom']:.2f}x"
            )
        print("quant_dot: z3 binary not found (use --z3 or Z3_BIN)", file=sys.stderr)
        return 2
    if not os.path.exists(args.blood_bin):
        print(f"quant_dot: blood binary not found at {args.blood_bin}", file=sys.stderr)
        return 2

    for old in xc.stale_packages():
        import shutil

        shutil.rmtree(old, ignore_errors=True)

    rc, out, pkg = xc.run_blood(
        blood_source(list(CASES)), args.blood_bin, args.timeout, None, "dev"
    )
    xc.cleanup(pkg, False)
    if rc != 0:
        print(out[-3000:], file=sys.stderr)
        print(f"quant_dot: blood test failed (rc={rc})", file=sys.stderr)
        return 3
    printed = xc.parse_blood_output(out)

    failures: list[str] = list(gate_failures)
    rows: list[dict] = []
    prepared: dict[str, tuple[float, float, float, float]] = {}
    for fmt, n_blocks in CASES:
        payload = row_blocks(fmt, n_blocks)
        halves = x_bits(xc.BLOCK_ELEMS[fmt] * n_blocks)
        weights, acts = model_terms(z3_bin, fmt, n_blocks, halves, args.z3_timeout)
        lane = f"xk_dot_{fmt}_{n_blocks}"
        problems, info = check_case(fmt, n_blocks, weights, acts, printed.get(lane, []))
        failures += problems
        if info:
            rows.append(info)
        # Bounds for the release-assert lane, in real units.
        exact_sum, exact_mag = exact_stats(weights, acts)
        spread = gamma(len(weights) - 1) * exact_mag
        slack = abs(exact_sum) * 1e-15 + 1e-12
        prepared[lane] = (
            float(exact_sum / VALUE_SCALE),
            float(exact_mag / VALUE_SCALE),
            float((spread + slack) / VALUE_SCALE),
            float((spread + slack) / VALUE_SCALE),
        )
        if args.self_test:
            got = printed.get(lane, [])
            if len(got) == 4:
                _exact_sum, exact_mag = exact_stats(weights, acts)
                bump = int(gamma(len(weights) - 1) * float(exact_mag)) * 4 + 8
                shifted = list(got)
                shifted[1] += bump
                caught = bool(check_case(fmt, n_blocks, weights, acts, shifted)[0])
                if not caught:
                    failures.append(f"control {lane}: a {bump}-unit shift was not noticed")
                else:
                    rows.append({"format": fmt, "blocks": n_blocks, "control": "shift caught"})

    # The optimized build must satisfy the same budget; assertions replace the
    # prints because Blood strips dbg from release builds.
    rc_rel, out_rel, pkg_rel = xc.run_blood(
        blood_source_assert(list(CASES), prepared), args.blood_bin, args.timeout, None, "release"
    )
    xc.cleanup(pkg_rel, False)
    if rc_rel != 0:
        for line in [ln for ln in out_rel.splitlines() if "fail" in ln or "assert" in ln][:6]:
            failures.append(f"release: {line.strip()[:160]}")
        if not any(f.startswith("release:") for f in failures):
            failures.append(f"release: dot asserts failed (rc={rc_rel})")
        rows.append({"format": "all", "blocks": 0, "release": "FAILED"})
    else:
        rows.append({"format": "all", "blocks": 0, "release": "match"})

    if args.self_test:
        broken = dict(prepared)
        first = next(iter(broken))
        want = list(broken[first])
        want[0] += 4.0 * want[2]
        broken[first] = tuple(want)
        rc_bad, _out, pkg_bad = xc.run_blood(
            blood_source_assert(list(CASES), broken), args.blood_bin, args.timeout, None, "release"
        )
        xc.cleanup(pkg_bad, False)
        caught = rc_bad != 0
        rows.append({"format": "control", "blocks": 0, "release": "CAUGHT" if caught else "MISSED"})
        if not caught:
            failures.append("control: the release lane accepted a 4x-budget shift")

    if args.json:
        print(
            json.dumps(
                {
                    "cases": rows,
                    "gate": gate_rows,
                    "gate_terms_covered": max_covered_terms(),
                    "gate_controls": gate_controls,
                    "failures": failures,
                },
                indent=2,
            )
        )
        return 1 if failures else 0

    for r in rows:
        if r.get("format") == "control":
            print(f"{r['release']:9s} release lane rejects a 4x-budget shift")
            continue
        if "control" in r:
            print(f"CAUGHT    {r['format']}/{r['blocks']} shifted sum")
            continue
        if "release" in r:
            print(f"{'match' if r['release'] == 'match' else r['release']:9s} release asserts (all cases)")
            continue
        print(
            f"match     {r['format']:4s} {r['terms']:5d} terms  "
            f"error {r['budget_ratio']:.2e} of budget  "
            f"budget = {r['gate_fraction']:.2e} of the GPU gate"
        )
    for g in gate_rows:
        print(
            f"gate      {g['terms']:5d} terms  kernel needs {g['need']:.3e} * mag  "
            f"headroom {g['headroom']:.2f}x"
        )
    print(
        f"gate      covers up to {max_covered_terms()} terms "
        f"(widest gated width here is {GATE_K_DIMS[-1]})"
    )
    for c in gate_controls:
        print(f"{'CAUGHT' if c['caught'] else 'MISSED':9s} control {c['check']}")
    if failures:
        print("\nfailures:")
        for f in failures:
            print(f"  {f}")
        return 1
    worst = max(
        (r["gate_fraction"] for r in rows if "gate_fraction" in r), default=0.0
    )
    print(
        f"\nall row dots inside their budget; the reference consumes at most "
        f"{worst:.2e} of the routed_ok gate"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
