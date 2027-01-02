#!/usr/bin/env python3
"""R03d: anchor the gfx1151 verify reference to the proved model.

blood_gpu/native/run_native.cpp checks the q4k/q6k GEMM kernels against a
double-precision dequant reference it computes inline. That reference is the
oracle behind every gfx1151 parity number, so "the GPU agrees" means what the
docs say only if the oracle is the same arithmetic the SMT proof covers.

This tool transcribes that reference and its corpus generator, then:

* regenerates the corpus (xorshift64, same seeds, same draw order) and checks
  the fingerprint the hardware run printed (max_mag for q4kwmma 64x64x256 and
  q6kwmma 64x64x512), so a transcription slip cannot pass silently;
* compares every reference weight with tools/quant_crosscheck.dequant_scaled,
  the proved model, exactly (both scaled by 2**24);
* plants model mutations and requires them to be caught.

No GPU is needed: this is the host-side oracle, not the kernel.

Usage::

    python3 tools/quant_gpu_ref.py --z3 "$Z3_BIN" --self-test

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

M64 = (1 << 64) - 1

# One mutation per format, taken from the model's own mutation vocabulary in
# tools/quant_crosscheck.dequant_scaled.
MUT = {"q4k": "q_nibble", "q6k": "q6k_qh_shift"}

# The shapes verify_pure.sh runs, and the max_mag each printed on gfx1151.
CASES = (
    ("q4k", 64, 64, 256, 2.04e3, "q4kwmma"),
    ("q6k", 64, 64, 512, 7.09e3, "q6kwmma"),
)


class XorShift:
    """The generator in run_native.cpp: s ^= s<<13; s ^= s>>7; s ^= s<<17."""

    def __init__(self, seed: int) -> None:
        self.s = seed & M64

    def next(self) -> int:
        s = self.s
        s ^= (s << 13) & M64
        s ^= s >> 7
        s ^= (s << 17) & M64
        self.s = s
        return s

    def byte(self) -> int:
        return self.next() & 0xFF


def f16(v: float) -> int:
    return struct.unpack("<H", struct.pack("<e", v))[0]


def from_f16(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h))[0]


def i8(v: int) -> int:
    return v - 256 if v >= 128 else v


# --- corpora, transcribed from RunQ4KWmmaGemm / RunQ6KWmmaGemm ---------------


def corpus(fmt: str, m: int, n: int, k: int) -> tuple[list[bytes], list[bytes]]:
    """The 'a' weight blocks and 'b' q8_0 activation blocks, in draw order."""
    blocks = k // 256
    if fmt == "q4k":
        g = XorShift(0x41C64E6D)
        a = []
        for _ in range(m):
            for _q in range(blocks):
                p = bytearray(144)
                d = 0.0078125 * (1.0 + (g.next() & 31) / 32.0)
                dm = 0.0078125 * (1.0 + (g.next() & 31) / 32.0)
                p[0:2] = struct.pack("<H", f16(d))
                p[2:4] = struct.pack("<H", f16(dm))
                for i in range(4, 144):
                    p[i] = g.byte()
                a.append(bytes(p))
    elif fmt == "q6k":
        g = XorShift(0x9E3779B9)
        a = []
        for _ in range(m):
            for _q in range(blocks):
                p = bytearray(210)
                for i in range(128):
                    p[i] = g.byte()
                for i in range(64):
                    p[128 + i] = g.byte()
                for i in range(16):
                    p[192 + i] = g.byte()
                d = 0.00390625 * (1.0 + (g.next() & 63) / 64.0)
                p[208:210] = struct.pack("<H", f16(d))
                a.append(bytes(p))
    else:
        raise ValueError(fmt)

    q8b = k // 32
    b = []
    for _ in range(n):
        for _q in range(q8b):
            p = bytearray(34)
            d = 0.015625 * (1.0 + (g.next() & 31) / 32.0)
            p[0:2] = struct.pack("<H", f16(d))
            for i in range(2, 34):
                p[i] = g.byte()
            b.append(bytes(p))
    return a, b


def acts(b: list[bytes], col: int, k: int) -> list[Fraction]:
    q8b = k // 32
    out: list[Fraction] = []
    for q in range(q8b):
        pb = b[col * q8b + q]
        da = Fraction(from_f16(pb[0] | (pb[1] << 8)))
        out += [da * i8(pb[2 + l]) for l in range(32)]
    return out


# --- reference arithmetic, transcribed from the verify functions ------------


def q4k_scale_min(sc: bytes, j: int) -> tuple[int, int]:
    if j < 4:
        return sc[j] & 63, sc[j + 4] & 63
    return (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)


def q4k_ref_weights(pa: bytes) -> list[Fraction]:
    d = Fraction(from_f16(pa[0] | (pa[1] << 8)))
    dm = Fraction(from_f16(pa[2] | (pa[3] << 8)))
    sc = pa[4:16]
    w: list[Fraction] = [Fraction(0)] * 256
    for j in range(8):
        ss, mm = q4k_scale_min(sc, j)
        base = 16 + 32 * (j // 2)
        qs = pa[base : base + 32]
        for l in range(32):
            qv = (qs[l] & 15) if j % 2 == 0 else (qs[l] >> 4)
            w[j * 32 + l] = d * ss * qv - dm * mm
    return w


def q6k_ref_weights(pa: bytes) -> list[Fraction]:
    d = Fraction(from_f16(pa[208] | (pa[209] << 8)))
    w: list[Fraction] = [Fraction(0)] * 256
    for gi in range(16):
        hb, jj = gi >> 3, gi & 7
        ql_off = 64 * hb + 16 * (jj & 3)
        qh_off = 128 + 32 * hb + 16 * (jj & 1)
        nib_hi = (jj & 4) != 0
        qshift = (jj & 2) + (jj & 4)
        sc = i8(pa[192 + gi])
        posbase = hb * 128 + jj * 16
        for l in range(16):
            ql = pa[ql_off + l]
            nib = (ql >> 4) if nib_hi else (ql & 15)
            qh = (pa[qh_off + l] >> qshift) & 3
            qint = (nib | (qh << 4)) - 32
            w[posbase + l] = d * sc * qint
    return w


def ref_weights(fmt: str, pa: bytes) -> list[Fraction]:
    return q4k_ref_weights(pa) if fmt == "q4k" else q6k_ref_weights(pa)


def fingerprint(fmt: str, m: int, n: int, k: int) -> float:
    """max_mag as the verify function defines it: max over (row,col) of sum |w*x|.

    The reference sums in double, so float here matches it; the exact comparison
    against the model is done separately in 'compare'.
    """
    a, b = corpus(fmt, m, n, k)
    blocks = k // 256
    worst = 0.0
    for col in range(n):
        av = [float(x) for x in acts(b, col, k)]
        for row in range(m):
            mag = 0.0
            for q in range(blocks):
                w = [float(x) for x in ref_weights(fmt, a[row * blocks + q])]
                off = q * 256
                for l in range(256):
                    v = w[l] * av[off + l]
                    mag += -v if v < 0 else v
            worst = max(worst, mag)
    return worst


# --- model comparison -------------------------------------------------------


def compare(fmt: str, blocks: list[bytes], scaled: list[int]) -> list[str]:
    """Every reference weight against the proved model, exactly."""
    problems: list[str] = []
    elems = qc.BLOCK_ELEMS[fmt]
    if len(scaled) != len(blocks) * elems:
        problems.append(f"{fmt}: model has {len(scaled)} values, expected {len(blocks) * elems}")
        return problems
    bad = 0
    first = None
    for bi, pa in enumerate(blocks):
        want = ref_weights(fmt, pa)
        for l in range(elems):
            got = Fraction(scaled[bi * elems + l], qc.VALUE_SCALE)
            if got != want[l]:
                bad += 1
                if first is None:
                    first = (bi, l, float(want[l]), float(got))
    if bad:
        problems.append(f"{fmt}: {bad} weights differ from the model, first {first}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R03d: anchor the gfx1151 oracle to the proved model")
    ap.add_argument("--z3", default=None, help="path to z3 (default: $Z3_BIN or PATH)")
    ap.add_argument("--self-test", action="store_true", help="require model mutations to be caught")
    ap.add_argument("--fingerprint", action="store_true", help="also recompute the corpus fingerprints")
    ap.add_argument(
        "--blocks",
        type=int,
        default=0,
        help="compare only the first N weight blocks per case (0 = every block)",
    )
    ap.add_argument("--timeout", type=int, default=180, help="per z3 call timeout")
    args = ap.parse_args(argv)

    # Progress must be visible when the output is redirected to a file.
    sys.stdout.reconfigure(line_buffering=True)

    z3_bin = qe.find_z3(args.z3)
    if not z3_bin:
        print("quant_gpu_ref: z3 binary not found (use --z3 or Z3_BIN)", file=sys.stderr)
        return 2

    failures: list[str] = []
    total = 0
    for fmt, m, n, k, printed_mag, name in CASES:
        a, _b = corpus(fmt, m, n, k)
        picked = a[: args.blocks] if args.blocks else a
        scaled = qc.model_values(z3_bin, fmt, picked, timeout=args.timeout)
        problems = compare(fmt, picked, scaled)
        failures += [f"{name}: {p}" for p in problems]
        total += len(scaled)
        print(f"{'MISMATCH' if problems else 'match':9s} {name:9s} {len(picked)} blocks "
              f"{len(scaled)} weights against the proved model")

        if args.fingerprint:
            mag = fingerprint(fmt, m, n, k)
            ratio = mag / printed_mag
            ok = 0.995 <= ratio <= 1.005
            print(f"{'match' if ok else 'MISMATCH':9s} {name:9s} corpus fingerprint "
                  f"max_mag {mag:.3g} vs {printed_mag:.3g} printed on gfx1151")
            if not ok:
                failures.append(f"{name}: corpus fingerprint {mag:.6g} != {printed_mag:.6g}")

        if args.self_test:
            # A mutation must be visible to this comparison, in this format.
            mut = MUT[fmt]
            s = qe.Smt()
            names = [qc.dequant_scaled(s, fmt, a[0], i, mut) for i in range(qc.BLOCK_ELEMS[fmt])]
            mutated = qc._eval_script(z3_bin, qc._chunk_script(s, names), len(names), args.timeout)
            caught = compare(fmt, a[:1], mutated)
            print(f"{'CAUGHT' if caught else 'MISSED':9s} control {fmt} mutation '{mut}'")
            if not caught:
                failures.append(f"{fmt}: the comparison did not catch the {mut} mutation")

    if failures:
        print("\nfailures:")
        for f in failures:
            print(f"  {f}")
        return 1
    print(f"\nall {total} gfx1151 reference weights equal the proved model")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
