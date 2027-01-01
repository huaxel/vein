#!/usr/bin/env python3
"""R03e: anchor the Metal parity suite's reference to the proved model.

tools/metal_check.m grades the shipped Metal quant GEMV kernels against
references it computes inline, for example ref_q6k_row. Those references are the
oracle for every Metal parity number, so "the Metal kernel agrees" means what the
documentation says only if the oracle is the same arithmetic the SMT proof covers.

This tool transcribes ref_q6k_row's dequant, written with a different index
formulation from the ones used elsewhere in this repository (half-block, quarter,
lane rather than half/group/position), and compares every weight with
tools/quant_crosscheck.dequant_scaled, the proved model, exactly.

IQ4_XS is not covered: link 1 proves Q4_K/Q5_K/Q6_K/Q8_0, and the Metal suite also
grades an IQ4_XS GEMV against ref_iq4xs_row, which therefore has no proved
counterpart to anchor against. That gap is stated rather than papered over.

Usage::

    python3 tools/quant_metal_ref.py --z3 "$Z3_BIN" --self-test

Exit codes: 0 agreement, 1 mismatch, 2 missing z3.
"""

from __future__ import annotations

import argparse
import struct
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quant_crosscheck as qc  # noqa: E402
import quant_equiv as qe  # noqa: E402

BLOCK_BYTES = 210
ELEMS = 256


def read_half(block: bytes, at: int) -> float:
    return struct.unpack("<e", block[at : at + 2])[0]


def i8(v: int) -> int:
    return v - 256 if v >= 128 else v


def metal_q6k_weights(block: bytes) -> list[Fraction]:
    """Transcription of ref_q6k_row (tools/metal_check.m) without the activation.

    The reference accumulates d * sc * qv * x in double; the weight is d * sc * qv.
    """
    d = Fraction(read_half(block, 208))
    w: list[Fraction] = [Fraction(0)] * ELEMS
    for hp in range(2):
        for q in range(4):
            for l in range(32):
                qlb = block[hp * 64 + l + (q & 1) * 32]
                low = (qlb >> 4) if (q >> 1) else (qlb & 0x0F)
                qhb = block[128 + hp * 32 + l]
                high = (qhb >> (2 * q)) & 3
                qv = (low | (high << 4)) - 32
                sc = i8(block[192 + hp * 8 + (l >> 4) + 2 * q])
                w[hp * 128 + q * 32 + l] = d * sc * qv
    return w


def corpus(blocks: int, sweep: bool) -> list[bytes]:
    """Deterministic Q6_K blocks: the cross-check corpus plus directed extremes."""
    out = list(qc.corpus("q6k", blocks))
    if sweep:
        zeros = bytearray(BLOCK_BYTES)
        # 0xFFFF is a NaN scale; the model rejects it exactly as the shipped code
        # does (link 1), so keep the body at 0xFF and pin a finite scale.
        ones = bytearray(b"\xff" * BLOCK_BYTES)
        ones[208:210] = struct.pack("<H", 0x3C00)
        big = bytearray(BLOCK_BYTES)
        for i in range(BLOCK_BYTES):
            big[i] = (i * 37) & 0xFF
        big[208:210] = struct.pack("<H", 0x7BFF)   # largest finite f16 scale
        tiny = bytearray(big)
        tiny[208:210] = struct.pack("<H", 0x0001)  # smallest subnormal scale
        out += [bytes(zeros), bytes(ones), bytes(big), bytes(tiny)]
    return out


def compare(blocks: list[bytes], scaled: list[int], limit: int = 3) -> list[str]:
    problems: list[str] = []
    if len(scaled) != len(blocks) * ELEMS:
        return [f"model has {len(scaled)} values, expected {len(blocks) * ELEMS}"]
    bad = 0
    first = None
    for bi, block in enumerate(blocks):
        want = metal_q6k_weights(block)
        for k in range(ELEMS):
            got = Fraction(scaled[bi * ELEMS + k], qc.VALUE_SCALE)
            if got != want[k]:
                bad += 1
                if first is None:
                    first = (bi, k, float(want[k]), float(got))
    if bad:
        problems.append(f"{bad} weights differ from the model, first {first}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R03e: anchor the Metal Q6_K reference to the model")
    ap.add_argument("--z3", default=None, help="path to z3 (default: $Z3_BIN or PATH)")
    ap.add_argument("--blocks", type=int, default=16, help="cross-check corpus blocks")
    ap.add_argument("--self-test", action="store_true", help="require a mutation to be caught")
    ap.add_argument("--timeout", type=int, default=180, help="per z3 call timeout")
    args = ap.parse_args(argv)

    sys.stdout.reconfigure(line_buffering=True)
    z3_bin = qe.find_z3(args.z3)
    if not z3_bin:
        print("quant_metal_ref: z3 binary not found (use --z3 or Z3_BIN)", file=sys.stderr)
        return 2

    blocks = corpus(args.blocks, sweep=True)
    scaled = qc.model_values(z3_bin, "q6k", blocks, timeout=args.timeout)
    failures = compare(blocks, scaled)
    print(f"{'MISMATCH' if failures else 'match':9s} metal q6k ref {len(blocks)} blocks "
          f"{len(scaled)} weights against the proved model")
    for f in failures:
        print(f"  {f}")

    if args.self_test:
        # A mutation must be visible to this comparison. Which block exposes it
        # depends on that block's bytes, so try a few and require at least one:
        # a mutation that happens to be a no-op on one block proves nothing.
        caught_on = None
        for bi in range(min(4, len(blocks))):
            s = qe.Smt()
            names = [
                qc.dequant_scaled(s, "q6k", blocks[bi], i, "q6k_qh_shift") for i in range(ELEMS)
            ]
            mutated = qc._eval_script(z3_bin, qc._chunk_script(s, names), len(names), args.timeout)
            if compare([blocks[bi]], mutated):
                caught_on = bi
                break
        print(f"{'CAUGHT' if caught_on is not None else 'MISSED':9s} "
              f"control model mutation 'q6k_qh_shift'"
              + (f" (block {caught_on})" if caught_on is not None else " (no block exposed it)"))
        if caught_on is None:
            failures.append("the comparison did not catch the model mutation")

    if failures:
        return 1
    print(f"\nall {len(scaled)} Metal reference weights equal the proved model")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
