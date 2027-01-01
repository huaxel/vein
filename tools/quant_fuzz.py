#!/usr/bin/env python3
"""R03c: boundary-dense adversarial corpora for the GGUF dequant equivalence claim.

tools/quant_crosscheck.py runs its dequant lane over nine hand-picked blocks per
format plus pseudo-random ones.  That corpus is broad, but it is still a
hand-picked list: it cannot say which *combinations* of block fields the check
would miss.  This tool builds corpora that are dense in the values that matter
at every field boundary, and it plants deviations the hand-picked corpus cannot
reach to show what the extra density buys.

Every block is generated per byte region taken from the proved model:

* the f16 scale (and min) fields are drawn from a boundary vocabulary: both
  zeros, both subnormal edges, the smallest normal, 1.0, the largest finite, and
  both signs;
* the packed scale and min bytes use their own vocabulary, so the 6-bit unpack
  and its shifts are exercised against extremes in every position;
* the quant bytes mix nibble patterns (0x0F, 0xF0, 0xAA, 0x55), single-bit
  values, and a vocabulary of arbitrary bytes, so nibble order and bit-plane
  extraction are exercised together with the scales above them.

Four structural strategies (dense vocabulary, sparse single element, alternating
nibble phase, mutation of a vocabulary block) plus pseudo-random bytes for
comparison.  Nothing about the layout is assumed: the regions come from the
proved model, and the values still have to agree with the code that runs.

--self-test plants four deviations that only a boundary-dense corpus can reach.
Each is a condition the hand-picked corpus does not contain (asserted, not
assumed), and the run then has to report the mismatch once it is planted.  That
is the difference between "we sampled a lot" and "we can say what this sampler
reaches that the old one did not".

Usage::

    python3 tools/quant_fuzz.py                       # needs z3 + Blood
    python3 tools/quant_fuzz.py --self-test --ggml
    Z3_BIN=$(nix build --no-link --print-out-paths nixpkgs#z3)/bin/z3 \
      python3 tools/quant_fuzz.py --self-test

Exit codes: 0 all lanes agree and every control is caught, 1 mismatch or a
control that was missed, 2 missing tool, 3 lane error (Blood refused or crashed).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quant_crosscheck as qc  # noqa: E402
import quant_equiv as qe  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
VALUE_SCALE = qc.VALUE_SCALE

# --- block layout, read off tools/quant_crosscheck.dequant_scaled -----------
# (region kind, byte offset, length).  Kinds are 'half', 'packed', 'body'.
REGIONS = {
    "q4k": [("half", 0, 2), ("half", 2, 2), ("packed", 4, 12), ("body", 16, 128)],
    "q5k": [("half", 0, 2), ("half", 2, 2), ("packed", 4, 12), ("body", 16, 32), ("body", 48, 128)],
    "q6k": [("body", 0, 128), ("body", 128, 64), ("packed", 192, 16), ("half", 208, 2)],
    "q8_0": [("half", 0, 2), ("body", 2, 32)],
}

# Every value is finite (exponent != 31), so the corpus never asks the shipped
# code to decode a non-finite scale: that rejection is proved separately.
HALF_VOCAB = (
    0x0000, 0x8000, 0x0001, 0x8001, 0x0002, 0x03FF, 0x0400, 0x0401,
    0x3400, 0x3555, 0x3800, 0x3C00, 0xB800, 0xBC00, 0x7BFE, 0x7BFF, 0xFBFF, 0xB555,
)
PACKED_VOCAB = (0x00, 0xFF, 0xAA, 0x55, 0x0F, 0xF0, 0xC5, 0x2F, 0x47, 0x80, 0x7F, 0x3F, 0xC0, 0x01)
BODY_VOCAB = (0x00, 0xFF, 0xAA, 0x55, 0x0F, 0xF0, 0x33, 0xCC, 0x80, 0x7F, 0x01, 0xFE, 0x1F, 0x2F)

VOCAB = {"half": HALF_VOCAB, "packed": PACKED_VOCAB, "body": BODY_VOCAB}


class Rng:
    """Deterministic 64-bit LCG: the tools must produce the same blocks anywhere."""

    MUL = 6364136223846793005
    ADD = 1442695040888963407
    MASK = (1 << 64) - 1

    def __init__(self, seed: int) -> None:
        self.s = seed & self.MASK

    def u64(self) -> int:
        self.s = (self.s * self.MUL + self.ADD) & self.MASK
        return self.s >> 17

    def below(self, n: int) -> int:
        return self.u64() % n

    def pick(self, seq):
        return seq[self.below(len(seq))]

    def byte(self) -> int:
        return self.u64() & 0xFF


def _put_half(b: bytearray, at: int, h: int) -> None:
    b[at] = h & 0xFF
    b[at + 1] = (h >> 8) & 0xFF


def _finite_random_half(rng: Rng) -> int:
    h = rng.u64() & 0xFFFF
    if ((h >> 10) & 31) == 31:
        h = (h & ~(31 << 10)) | (30 << 10)
    return h


def _vocab_block(fmt: str, rng: Rng) -> bytearray:
    b = bytearray(qc.BLOCK_BYTES[fmt])
    for kind, at, n in REGIONS[fmt]:
        if kind == "half":
            _put_half(b, at, rng.pick(HALF_VOCAB))
        else:
            for i in range(n):
                b[at + i] = rng.pick(VOCAB[kind])
    return b


def _sparse_block(fmt: str, rng: Rng) -> bytearray:
    """One to three quant bytes carry the extreme, everything else is zero."""
    b = bytearray(qc.BLOCK_BYTES[fmt])
    for kind, at, n in REGIONS[fmt]:
        if kind == "half":
            _put_half(b, at, rng.pick(HALF_VOCAB))
        elif kind == "packed":
            for i in range(n):
                b[at + i] = rng.pick(PACKED_VOCAB)
    bodies = [(at, n) for kind, at, n in REGIONS[fmt] if kind == "body"]
    for _ in range(1 + rng.below(3)):
        at, n = rng.pick(bodies)
        b[at + rng.below(n)] = rng.pick((0xFF, 0xF0, 0x0F, 0xCC, 0x33, 0x2F, 0x80))
    return b


def _phase_block(fmt: str, rng: Rng) -> bytearray:
    """Alternating nibble phase: the classic place a nibble-order bug hides."""
    b = bytearray(qc.BLOCK_BYTES[fmt])
    hi, lo = rng.pick(((0xAA, 0x55), (0x55, 0xAA), (0xF0, 0x0F), (0x0F, 0xF0)))
    phase = rng.below(2)
    for kind, at, n in REGIONS[fmt]:
        if kind == "half":
            _put_half(b, at, rng.pick(HALF_VOCAB))
        elif kind == "packed":
            for i in range(n):
                b[at + i] = rng.pick(PACKED_VOCAB)
        else:
            for i in range(n):
                b[at + i] = hi if (i + phase) % 2 == 0 else lo
    return b


def _random_block(fmt: str, rng: Rng) -> bytearray:
    """Uniform bytes with finite scales: the control for 'structured' itself."""
    b = bytearray(qc.BLOCK_BYTES[fmt])
    for kind, at, n in REGIONS[fmt]:
        if kind == "half":
            _put_half(b, at, _finite_random_half(rng))
        else:
            for i in range(n):
                b[at + i] = rng.byte()
    return b


def _mutated_block(fmt: str, rng: Rng, pool: list[bytes]) -> bytearray:
    """Take a vocabulary block and push a few fields to other vocabulary values."""
    b = bytearray(rng.pick(pool))
    halves = [(o, l) for kind, o, l in REGIONS[fmt] if kind == "half"]
    bodies = [(o, l) for kind, o, l in REGIONS[fmt] if kind in ("body", "packed")]
    for _ in range(1 + rng.below(6)):
        if rng.below(3) == 0:
            at, _n = rng.pick(halves)
            _put_half(b, at, rng.pick(HALF_VOCAB))
        else:
            at, n = rng.pick(bodies)
            b[at + rng.below(n)] = rng.pick(BODY_VOCAB)
    return b


STRATEGIES = 5


def corpus(fmt: str, count: int, seed: int) -> list[bytes]:
    """Deterministic boundary-dense corpus.

    Strategies cycle in a fixed order, and the scale field is additionally swept
    over HALF_VOCAB by block index, so every scale boundary appears combined with
    every strategy instead of whenever the stream happens to draw it.
    """
    rng = Rng(seed)
    d_at = next(at for kind, at, _n in REGIONS[fmt] if kind == "half")
    out: list[bytes] = []
    for i in range(count):
        which = i % STRATEGIES
        if which == 0:
            b = _vocab_block(fmt, rng)
        elif which == 1:
            b = _sparse_block(fmt, rng)
        elif which == 2:
            b = _phase_block(fmt, rng)
        elif which == 3:
            b = _random_block(fmt, rng)
        else:
            b = _mutated_block(fmt, rng, out or [_vocab_block(fmt, rng)])
        _put_half(b, d_at, HALF_VOCAB[i % len(HALF_VOCAB)])
        out.append(bytes(b))
    return out


# --- model side, batched over blocks ---------------------------------------


def model_many(
    z3_bin: str, fmt: str, blocks: list[bytes], per_script: int = 8, timeout: int = 180
) -> list[int]:
    """Model values for every (block, element), a few blocks per z3 process."""
    elems = qc.BLOCK_ELEMS[fmt]
    out: list[int] = []
    for start in range(0, len(blocks), per_script):
        s = qe.Smt()
        names: list[str] = []
        for block in blocks[start : start + per_script]:
            for k in range(elems):
                names.append(qc.dequant_scaled(s, fmt, block, k))
        out += qc._eval_script(z3_bin, qc._chunk_script(s, names), len(names), timeout)
    return out


# --- planted deviations (detection power) ----------------------------------
# (format, half offset, half value, region offsets, trigger byte).  A block of
# this class carries a scale at a boundary that the hand-picked corpus does not
# use, together with a quant byte from the body vocabulary.
CONTROLS = (
    ("q4k", 0, 0x0400, (16, 128), 0x2F, "smallest normal scale, 0x2f in qs"),
    ("q5k", 0, 0x0401, (16, 32), 0x2F, "smallest normal scale, 0x2f in qh"),
    ("q6k", 208, 0x0400, (0, 128), 0x2F, "smallest normal scale, 0x2f in ql"),
    ("q8_0", 0, 0x0002, (2, 32), 0x2F, "second subnormal scale, 0x2f in qs"),
)


def control_hits(fmt: str, half_at: int, half: int, region: tuple[int, int], trigger: int,
                 blocks: list[bytes]) -> list[int]:
    at, n = region
    out = []
    for i, b in enumerate(blocks):
        h = b[half_at] | (b[half_at + 1] << 8)
        if h == half and trigger in b[at : at + n]:
            out.append(i)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="R03c: boundary-dense adversarial corpora for the dequant proof"
    )
    ap.add_argument("--z3", default=None, help="path to z3 binary (default: $Z3_BIN or PATH)")
    ap.add_argument("--blood-bin", default=qc.BLOOD_BIN_DEFAULT, help="path to blood binary")
    ap.add_argument("--blocks", type=int, default=48, help="blocks per format per epoch")
    ap.add_argument("--epochs", type=int, default=2, help="epochs per format")
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=0xF0C0, help="corpus seed")
    ap.add_argument("--self-test", action="store_true", help="plant deviations and require detection")
    ap.add_argument("--ggml", action="store_true", help="also compare with upstream ggml")
    ap.add_argument("--ggml-lib", default=None, help="path to libggml-base")
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"), help="C compiler for the ggml harness")
    ap.add_argument("--timeout", type=int, default=1800, help="Blood test timeout in seconds")
    ap.add_argument("--z3-timeout", type=int, default=300, help="per z3 call timeout in seconds")
    ap.add_argument("--keep", action="store_true", help="keep the temporary package")
    ap.add_argument("--json", action="store_true", help="emit a JSON summary")
    args = ap.parse_args(argv)

    z3_bin = qe.find_z3(args.z3)
    if not z3_bin:
        print("quant_fuzz: z3 binary not found (use --z3 or Z3_BIN)", file=sys.stderr)
        return 2
    if not os.path.exists(args.blood_bin):
        print(f"quant_fuzz: blood binary not found at {args.blood_bin}", file=sys.stderr)
        return 2

    for old in qc.stale_packages():
        shutil.rmtree(old, ignore_errors=True)

    total = args.blocks * args.epochs
    blocks = {
        fmt: corpus(fmt, total, args.seed ^ (i * 0x9E3779B97F4A7C15))
        for i, fmt in enumerate(qc.FMT_ORDER)
    }

    failures: list[str] = []
    summary: dict[str, dict] = {}
    models: dict[str, list[int]] = {}
    for fmt in qc.FMT_ORDER:
        models[fmt] = model_many(z3_bin, fmt, blocks[fmt], timeout=args.z3_timeout)

    rc, out, pkg = qc.run_blood(qc.blood_source(blocks), args.blood_bin, args.timeout,
                                (REPO / "libs" / (qc.PKG_PREFIX + "fuzz")) if args.keep else None, "dev")
    qc.cleanup(pkg, args.keep)
    if rc != 0:
        print(out[-4000:], file=sys.stderr)
        print(f"quant_fuzz: blood test failed on the dev lane (rc={rc})", file=sys.stderr)
        return 3
    actual = qc.parse_blood_output(out)
    worst = 0
    for fmt in qc.FMT_ORDER:
        got = actual.get(f"xk_{fmt}", [])
        failures += qc.compare(f"fuzz:{fmt}", models[fmt], got)
        if len(got) == len(models[fmt]):
            worst = max(worst, max((abs(a - e) for a, e in zip(models[fmt], got)), default=0))
        summary[fmt] = {"values": len(models[fmt]), "blood": len(got)}

    ggml_info: dict[str, dict] = {}
    if args.ggml:
        ggml_lib = qc.find_ggml_lib(args.ggml_lib)
        if not ggml_lib:
            print("quant_fuzz: libggml-base not found (use --ggml-lib or GGML_BASE_LIB)",
                  file=sys.stderr)
            return 2
        work = Path(tempfile.mkdtemp(prefix="ggmlfuzz."))
        try:
            exe = qc.build_ggml_harness(ggml_lib, work, args.cc)
            for fmt in qc.FMT_ORDER:
                vals, terms = qc.model_values(z3_bin, fmt, blocks[fmt], timeout=args.z3_timeout,
                                              with_terms=True)
                ref = qc.run_ggml(exe, fmt, b"".join(blocks[fmt]))
                problems, ratio = qc.compare_ggml(fmt, vals, terms, ref)
                failures += problems
                ggml_info[fmt] = {"values": len(ref), "worst_ratio": round(ratio, 4)}
        finally:
            shutil.rmtree(work, ignore_errors=True)

    controls: list[dict] = []
    if args.self_test:
        baseline = {fmt: qc.corpus(fmt, 8) for fmt in qc.FMT_ORDER}
        for fmt, half_at, half, region, trigger, note in CONTROLS:
            before = control_hits(fmt, half_at, half, region, trigger, baseline[fmt])
            after = control_hits(fmt, half_at, half, region, trigger, blocks[fmt])
            first = (after[0] // max(1, args.blocks) + 1) if after else 0
            entry = {
                "control": f"{fmt}:{note}",
                "picked_corpus_hits": len(before),
                "adversarial_hits": len(after),
                "first_epoch": first,
                "caught": False,
            }
            if before:
                failures.append(
                    f"control {fmt}:{note}: the hand-picked corpus already reaches it "
                    f"({len(before)} blocks), so it cannot show what the extra density buys"
                )
            if not after:
                failures.append(f"control {fmt}:{note}: the adversarial corpus never reaches it")
            else:
                # Plant the deviation where the corpus reaches and require the
                # comparison to report it, so the detector is exercised too.
                planted = list(models[fmt])
                elems = qc.BLOCK_ELEMS[fmt]
                for i in after:
                    for k in range(elems):
                        planted[i * elems + k] += 1
                probed = qc.compare(f"planted:{fmt}", planted, actual.get(f"xk_{fmt}", []))
                entry["caught"] = bool(probed)
                if not probed:
                    failures.append(f"control {fmt}:{note}: the comparison did not report it")
            controls.append(entry)

    if args.json:
        print(json.dumps({"lanes": summary, "ggml": ggml_info, "controls": controls,
                          "worst": worst, "failures": failures}, indent=2))
        return 1 if failures else 0

    mode = f"{total} blocks/format x {len(qc.FMT_ORDER)} formats, seed 0x{args.seed:x}," \
           f" strategies {STRATEGIES}"
    print(f"corpus    {mode}")
    for fmt, info in summary.items():
        bad = any(f.startswith(f"fuzz:{fmt}") for f in failures)
        print(f"{'MISMATCH' if bad else 'match':9s} fuzz {fmt:5s} {info['values']} values "
              f"(blood {info['blood']})")
    for fmt, info in ggml_info.items():
        bad = any(f.startswith(f"ggml {fmt}") for f in failures)
        note = "exact in float32" if info["worst_ratio"] == 0.0 else \
               f"max error {info['worst_ratio']:.3f} of the float32 bound"
        print(f"{'MISMATCH' if bad else 'match':9s} ggml {fmt:5s} {info['values']} values ({note})")
    for c in controls:
        print(f"{'CAUGHT' if c['caught'] else 'MISSED':9s} control {c['control']}"
              f" (picked corpus {c['picked_corpus_hits']} blocks, adversarial {c['adversarial_hits']}"
              f", first epoch {c['first_epoch']})")
    if failures:
        print("\nfailures:")
        for f in failures:
            print(f"  {f}")
    else:
        total_values = sum(i["values"] for i in summary.values()) + sum(
            i["values"] for i in ggml_info.values())
        print(f"\nall {total_values} values agree, worst |diff| {worst}; controls "
              f"{sum(c['caught'] for c in controls)}/{len(controls)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
