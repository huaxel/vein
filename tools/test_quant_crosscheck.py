#!/usr/bin/env python3
"""Unit tests for tools/quant_crosscheck.py (R03b model-vs-Blood cross-check)."""

from __future__ import annotations

import unittest
from fractions import Fraction

import quant_crosscheck as xc
import quant_oracle as qo
import quant_equiv as qe

SAMPLE = """
query-v2 test scope=local
xcheck.xk_f16 (depth 0, Direct) native
  pass cases=1
libs/xcheck.tmp.1/main.blood:8: 0
libs/xcheck.tmp.1/main.blood:8: -1098974756864
xcheck.xk_q4k (depth 0, Direct) native
  pass cases=1
libs/xcheck.tmp.1/main.blood:10: 42
xcheck.xk_q8_0 (depth 0, Direct) native
  fail cases=1
libs/xcheck.tmp.1/main.blood:14: 7

ok listed=0 picked=3 executed=3 passed=2 failed=1 skipped=0 refused=0
"""


class CrossCheckTests(unittest.TestCase):
    def test_parse_groups_values_by_test_name(self):
        got = xc.parse_blood_output(SAMPLE)
        self.assertEqual(got["xk_f16"], [0, -1098974756864])
        self.assertEqual(got["xk_q4k"], [42])
        self.assertEqual(got["xk_q8_0"], [7])

    def test_compare_is_sensitive_to_a_blood_side_deviation(self):
        model = [1, 2, 3, 4]
        self.assertEqual(xc.compare("lane", model, [1, 2, 3, 4]), [])
        # A single wrong value printed by Blood must be reported with its index.
        problems = xc.compare("lane", model, [1, 2, 9, 4])
        self.assertEqual(len(problems), 1)
        self.assertIn("lane[2]", problems[0])
        self.assertIn("blood 9", problems[0])
        # A truncated run is a failure too, never a silent pass.
        self.assertTrue(xc.compare("lane", model, [1, 2, 3]))
        self.assertIn("model has 4 values", xc.compare("lane", model, [1, 2, 3])[0])

    def test_corpus_blocks_are_well_formed(self):
        for fmt, size in xc.BLOCK_BYTES.items():
            blocks = xc.corpus(fmt)
            self.assertEqual(len(blocks), 9)
            swept = xc.corpus(fmt, 8)
            self.assertEqual(len(swept), 17)
            self.assertEqual(swept[:9], blocks)
            for b in swept:
                self.assertEqual(len(b), size)
                at = 208 if fmt == "q6k" else 0
                fields = (at,) if fmt == "q6k" else (0, 2)
                for off in fields:
                    h = b[off] | (b[off + 1] << 8)
                    self.assertNotEqual((h >> 10) & 31, 31, f"{fmt} block has a non-finite scale")

    def test_sweep_blocks_are_deterministic(self):
        for fmt in xc.FMT_ORDER:
            self.assertEqual(xc.corpus(fmt, 4), xc.corpus(fmt, 4))
            self.assertNotEqual(xc.corpus(fmt, 4)[8:], xc.corpus(fmt, 4)[9:] + xc.corpus(fmt, 4)[8:9])

    def test_release_source_asserts_expected_values(self):
        blocks = {fmt: xc.corpus(fmt) for fmt in xc.FMT_ORDER}
        models = {"f16": [1, 2, 3]}
        for fmt in xc.FMT_ORDER:
            models[fmt] = [7] * (xc.BLOCK_ELEMS[fmt] * 9)
        pats = [0x3C00, 0x0001, 0x8001]
        models["f16"] = [1, 2, 3]
        src = xc.blood_source_assert(blocks, models, chunk=1024, f16_pats=pats)
        self.assertNotIn("dbg(", src)
        self.assertIn('test "xk_rel_f16_0"', src)
        self.assertIn('test "xk_rel_q4k_0"', src)
        # one test per 1024-element chunk, and the count matches the model
        # One assert per chunk, and the loop inside it covers every value.
        total_asserts = src.count("assert (v * 16777216.0).to_i64() == expect[n]")
        expected_chunks = sum((len(v) + 1023) // 1024 for v in models.values())
        self.assertEqual(total_asserts, expected_chunks)

        # A model that does not cover the corpus is a generator bug, not a pass.
        with self.assertRaises(ValueError):
            xc.blood_source_assert(blocks, {"f16": [1], **{f: models[f] for f in xc.FMT_ORDER}})

    def test_blood_source_names_every_lane(self):
        src = xc.blood_source({fmt: xc.corpus(fmt) for fmt in xc.FMT_ORDER})
        for fmt in xc.FMT_ORDER:
            self.assertIn(f'test "xk_{fmt}"', src)
            self.assertIn(f"vein.gguf_quant.{xc.BLOOD_FN[fmt]}(blk, k)?", src)
        self.assertIn('test "xk_f16"', src)
        self.assertIn("vein.gguf_quant.f16_value(idx)?", src)

    def test_decode_handles_every_solver_literal_form(self):
        self.assertEqual(xc._decode("#b1100"), 12)
        self.assertEqual(xc._decode("#b" + "1" * 55), -1)
        self.assertEqual(xc._decode("(_ bv5 55)"), 5)
        self.assertEqual(xc._decode("#xff"), 255)

    def test_ggml_bound_accepts_float32_rounding_and_rejects_more(self):
        exact, term = 63_000_001, 63_000_001
        ref = [exact / xc.VALUE_SCALE]
        problems, worst = xc.compare_ggml("q4k", [exact], [[term, 0]], ref)
        self.assertEqual(problems, [])
        self.assertLessEqual(worst, 1.0)
        # A relative change larger than the float32 bound must be reported.
        bumped = [ref[0] * (1.0 + 2.0 ** -18)]
        problems, worst = xc.compare_ggml("q4k", [exact], [[term, 0]], bumped)
        self.assertTrue(problems)
        self.assertIn("q4k[0]", problems[0])
        self.assertGreater(worst, 1.0)
        # A wrong count is a failure, never a silent pass.
        self.assertTrue(xc.compare_ggml("q4k", [exact], [[term, 0]], [])[0])

    def test_ggml_f16_lane_requires_bit_equality(self):
        pats = [0x3C00, 0x0001]
        scaled = [1 << 24, 1]
        good = [1.0, 2.0 ** -24]
        self.assertEqual(xc.compare_ggml_f16(scaled, pats, good), [])
        bad = [1.0, 2.0 ** -24 * 3.0]
        problems = xc.compare_ggml_f16(scaled, pats, bad)
        self.assertEqual(len(problems), 1)
        self.assertIn("0x0001", problems[0])

    def test_find_ggml_lib_ignores_a_missing_path(self):
        here = str(xc.Path(xc.__file__).resolve())
        self.assertEqual(xc.find_ggml_lib(here), here)
        bogus = "/nonexistent/libggml-base.dylib"
        self.assertNotEqual(xc.find_ggml_lib(bogus), bogus)

    def test_model_matches_the_independent_python_oracle(self):
        """The z3-evaluated model must agree with tools/quant_oracle.py."""
        z3_bin = qe.find_z3(None)
        if not z3_bin:
            self.skipTest("z3 not found; set Z3_BIN or put z3 on PATH")
        py = {"q4k": qo.q4k_dequant, "q5k": qo.q5k_dequant,
              "q6k": qo.q6k_dequant, "q8_0": qo.q8_0_dequant}
        for fmt in xc.FMT_ORDER:
            blocks = xc.corpus(fmt)[:3]
            vals = xc.model_values(z3_bin, fmt, blocks)
            for index, got in enumerate(vals):
                b, k = divmod(index, xc.BLOCK_ELEMS[fmt])
                value = py[fmt](blocks[b], k)
                exact = Fraction(value) * xc.VALUE_SCALE
                self.assertEqual(exact.denominator, 1, f"{fmt} b={b} k={k} is not an exact integer")
                self.assertEqual(int(exact), got, f"{fmt} b={b} k={k}")


if __name__ == "__main__":
    unittest.main()
