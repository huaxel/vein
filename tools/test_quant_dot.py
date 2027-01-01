#!/usr/bin/env python3
"""Unit tests for tools/quant_dot.py (R03c row-dot error budget)."""

from __future__ import annotations

import unittest
from fractions import Fraction

import quant_dot as qd


class DotBudgetTests(unittest.TestCase):
    def test_gamma_is_the_higham_factor(self):
        self.assertEqual(qd.gamma(0), 0.0)
        self.assertAlmostEqual(qd.gamma(4095) / (4095 * qd.EPS64), 1.0, places=12)
        # monotone, and it saturates rather than going negative
        self.assertLess(qd.gamma(10), qd.gamma(1000))
        self.assertEqual(qd.gamma(2 ** 60), float("inf"))

    def test_exact_stats_keeps_full_precision(self):
        # w = 1.0 and x = 1.0 in scaled units give a product of 2**24 scaled.
        weights, acts = [1 << 24], [1 << 24]
        total, mag = qd.exact_stats(weights, acts)
        self.assertEqual(total, Fraction(1 << 24))
        self.assertEqual(mag, Fraction(1 << 24))
        # A product that is not an integer in real units stays exact.
        total, mag = qd.exact_stats([1], [1])
        self.assertEqual(total, Fraction(1, 1 << 24))

    def test_unpack_reconstructs_signed_parts(self):
        acc, mag = qd.unpack([1, -5, 2, 7])
        self.assertEqual(acc, Fraction((1 << 32) - 5))
        self.assertEqual(mag, Fraction(2 * (1 << 32) + 7))

    def test_check_case_flags_only_above_budget(self):
        # Large products so gamma_1 * mag is above one unit and a perturbation
        # is representable in the printed integers.
        weights = [1 << 60, 1 << 60]
        acts = [1 << 30, 1 << 30]
        exact_sum, exact_mag = qd.exact_stats(weights, acts)
        budget = qd.gamma(1) * exact_mag
        self.assertGreater(budget, 0)

        def printed(acc: Fraction, mag: Fraction) -> list[int]:
            hi = int(acc) >> 32
            lo = int(acc) - (hi << 32)
            mhi = int(mag) >> 32
            mlo = int(mag) - (mhi << 32)
            return [hi, lo, mhi, mlo]

        problems, info = qd.check_case("q4k", 1, weights, acts, printed(exact_sum, exact_mag))
        self.assertEqual(problems, [])
        self.assertEqual(info["budget_ratio"], 0.0)

        # An error well past the budget must be reported.
        perturbed = printed(exact_sum + 10 * budget, exact_mag)
        problems, _ = qd.check_case("q4k", 1, weights, acts, perturbed)
        self.assertTrue(problems)
        self.assertIn("sum error", problems[0])

        # A short printout is a failure, never a silent pass.
        self.assertTrue(qd.check_case("q4k", 1, weights, acts, [1, 2])[0])

    def test_blood_source_prints_exact_halves(self):
        src = qd.blood_source([("q4k", 1)])
        self.assertIn('test "xk_dot_q4k_1"', src)
        self.assertIn("vein.gguf_quant.q4k_row_dot_abs(", src)
        self.assertEqual(src.count("dbg("), 4)
        self.assertIn("4294967296.0", src)
        self.assertNotIn("(a * 16777216.0).to_i64()", src)

    def test_gate_is_exactly_four_times_the_f16_floor(self):
        self.assertEqual(qd.GPU_GATE_FACTOR, 2.0 ** -9)
        self.assertEqual(qd.U16, 2.0 ** -11)
        self.assertEqual(qd.GPU_GATE_FACTOR, 4.0 * qd.U16)
        # gamma with no additions contributes nothing
        self.assertEqual(qd.acc_gamma(1), 0.0)
        self.assertEqual(qd.kernel_bound(1), qd.U16 + qd.U32)

    def test_gate_covers_every_width_vein_runs_at(self):
        rows = qd.gate_report()
        self.assertEqual([r["terms"] for r in rows], list(qd.GATE_K_DIMS))
        for r in rows:
            self.assertTrue(r["covered"], r)
            self.assertGreaterEqual(r["headroom"], 1.5, r)
        # headroom shrinks with width, because f32 accumulation grows with n
        self.assertGreater(rows[0]["headroom"], rows[-1]["headroom"])
        self.assertGreaterEqual(qd.max_covered_terms(), max(qd.GATE_K_DIMS))

    def test_f16_accumulator_is_uncovered_and_the_metal_down_kernels_are_that_case(self):
        # moe_down_grouped_tensor16 uses a half destination cooperative tensor, so
        # it accumulates in f16; the first-order bound is already vacuous at K=5632.
        self.assertEqual(qd.gate_headroom(5632, u_acc=qd.U16), 0.0)
        for r in qd.gate_report(u_acc=qd.U16):
            self.assertFalse(r["covered"], r)
        # ... while the same width under f32 accumulation is comfortably covered
        self.assertGreater(qd.gate_headroom(5632), 2.0)

    def test_shader_premise_holds_and_mutation_is_caught(self):
        self.assertEqual(qd.check_shader_premise(), [])
        text = qd.SHADER.read_text(encoding="utf-8")
        f16_acc = text.replace(
            "coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>",
            "coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>",
        )
        problems = qd.check_shader_premise(f16_acc)
        # Swapping the accumulator type breaks both the f32 premise and the guard.
        self.assertTrue(any("lost an f32 accumulator" in p for p in problems), problems)
        self.assertTrue(any("does not cover" in p for p in problems), problems)
        # A shader that stages weights in f32 no longer matches the f16 premise.
        problems = qd.check_shader_premise(text.replace("shared float16_t As", "shared float As"))
        self.assertTrue(problems)
        self.assertIn("weights staged as f16", problems[0])

    def test_release_source_asserts_without_printing(self):
        name = "xk_dot_q4k_1"
        src = qd.blood_source_assert(
            [("q4k", 1)], {name: (1.5, 2.5, 0.25, 0.25)}
        )
        self.assertIn('test "xk_rel_xk_dot_q4k_1"', src)
        self.assertEqual(src.count("assert"), 2)
        self.assertNotIn("dbg(", src)
        self.assertIn("1.5", src)
        self.assertIn("0.25", src)

    def test_row_blocks_start_past_the_zero_block(self):
        for fmt in ("q4k", "q6k"):
            row = qd.row_blocks(fmt, 1)
            self.assertEqual(len(row), qd.xc.BLOCK_BYTES[fmt])
            self.assertNotEqual(row, bytes(len(row)))

    def test_live_budget_run_when_tools_available(self):
        z3_bin = qd.qe.find_z3(None)
        if not z3_bin or not __import__("os").path.exists(qd.xc.BLOOD_BIN_DEFAULT):
            self.skipTest("needs z3 and the Blood toolchain")
        self.assertEqual(qd.main(["--z3", z3_bin, "--self-test"]), 0)


if __name__ == "__main__":
    unittest.main()
