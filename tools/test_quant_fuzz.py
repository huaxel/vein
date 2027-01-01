#!/usr/bin/env python3
"""Unit tests for tools/quant_fuzz.py (R03c boundary-dense corpora)."""

from __future__ import annotations

import unittest

import quant_crosscheck as qc
import quant_fuzz as qf


class CorpusTests(unittest.TestCase):
    def test_blocks_have_the_declared_size(self):
        for fmt in qc.FMT_ORDER:
            for b in qf.corpus(fmt, 10, 0xF0C0):
                self.assertEqual(len(b), qc.BLOCK_BYTES[fmt], fmt)

    def test_corpus_is_deterministic(self):
        # Same seed must give the same blocks on any machine, or a mismatch
        # report cannot be reproduced.
        for fmt in qc.FMT_ORDER:
            self.assertEqual(qf.corpus(fmt, 12, 0xF0C0), qf.corpus(fmt, 12, 0xF0C0), fmt)
        self.assertNotEqual(qf.corpus("q4k", 12, 0xF0C0), qf.corpus("q4k", 12, 0xF0C1))

    def test_scales_stay_finite(self):
        # The shipped code must never be asked to decode a non-finite scale:
        # that rejection is proved separately in tools/quant_equiv.py.
        for fmt in qc.FMT_ORDER:
            for b in qf.corpus(fmt, 64, 0x1234):
                for kind, at, _n in qf.REGIONS[fmt]:
                    if kind == "half":
                        h = b[at] | (b[at + 1] << 8)
                        self.assertNotEqual((h >> 10) & 31, 31, f"{fmt} {b.hex()}")

    def test_scale_sweep_covers_every_vocabulary_value(self):
        # The scale field is swept by block index, so every boundary value is
        # present in the first len(HALF_VOCAB) blocks of every format.
        for fmt in qc.FMT_ORDER:
            d_at = next(at for kind, at, _n in qf.REGIONS[fmt] if kind == "half")
            blocks = qf.corpus(fmt, len(qf.HALF_VOCAB), 0xF0C0)
            seen = {b[d_at] | (b[d_at + 1] << 8) for b in blocks}
            self.assertEqual(seen, set(qf.HALF_VOCAB), fmt)

    def test_every_strategy_produces_a_distinct_block(self):
        # Cycled strategies must not collapse to the same block, or the corpus
        # would be far smaller than it claims.
        for fmt in qc.FMT_ORDER:
            blocks = qf.corpus(fmt, qf.STRATEGIES, 0xF0C0)
            self.assertEqual(len(set(blocks)), qf.STRATEGIES, fmt)

    def test_self_test_controls_are_reachable_only_with_extra_density(self):
        # The point of the controls is that the hand-picked corpus misses them.
        # If that ever stops holding the control must fail loudly rather than
        # quietly stop proving anything.
        picked = {fmt: qc.corpus(fmt, 8) for fmt in qc.FMT_ORDER}
        adversarial = {
            fmt: qf.corpus(fmt, 96, 0xF0C0 ^ (i * 0x9E3779B97F4A7C15))
            for i, fmt in enumerate(qc.FMT_ORDER)
        }
        for fmt, half_at, half, region, trigger, note in qf.CONTROLS:
            with self.subTest(fmt=fmt, note=note):
                self.assertEqual(
                    qf.control_hits(fmt, half_at, half, region, trigger, picked[fmt]), [],
                    "hand-picked corpus now reaches this control",
                )
                self.assertTrue(
                    qf.control_hits(fmt, half_at, half, region, trigger, adversarial[fmt]),
                    "adversarial corpus does not reach this control",
                )

    def test_comparison_reports_a_planted_one_unit_deviation(self):
        # Detection power: the planted control must actually be caught by the
        # comparison the tool uses, not merely be present in the corpus.
        fmt = "q4k"
        elems = qc.BLOCK_ELEMS[fmt]
        blocks = qf.corpus(fmt, 4, 0xF0C0)
        model = [i for i in range(len(blocks) * elems)]
        self.assertEqual(qc.compare(f"planted:{fmt}", model, list(model)), [])
        planted = list(model)
        planted[0] += 1
        self.assertTrue(qc.compare(f"planted:{fmt}", planted, list(model)))


if __name__ == "__main__":
    unittest.main()
