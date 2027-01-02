#!/usr/bin/env python3
"""Unit tests for tools/prefill_floor.py (G1: the 326 ms outside matmul).

The byte and FLOP models are checked against values computed by hand from the
shapes in gufo_host/host/model.blood, the group totals against the pass recorded
in docs/roofline.md section 1, and every floor against its measured time.
"""

from __future__ import annotations

import unittest

import prefill_floor as pf

MIB = 1024**2


class Q8LayoutTests(unittest.TestCase):
    def test_tiled_q8_bytes_by_hand(self):
        # 4,096 rows = 256 tiles of 16 rows; 8,192 wide = 256 blocks of 32;
        # 576 bytes per block (kernels_common.hip.hpp:270-272).
        self.assertEqual(pf.q8_tiled_bytes(4096, 8192), 256 * 256 * 576)
        self.assertEqual(pf.q8_tiled_bytes(4096, 8192), 37_748_736)
        # 1.125 bytes per element, the Q8 block's 32 codes plus one scale.
        self.assertAlmostEqual(pf.q8_tiled_bytes(4096, 8192) / (4096 * 8192),
                               1.125, places=9)

    def test_tiled_q8_pads_to_128_rows(self):
        # 100 rows round up to one 128-row tile, not to 100/16 tiles.
        self.assertEqual(pf.q8_tiled_bytes(100, 64), 128 // 16 * 2 * 576)
        # An exact multiple is not padded further.
        self.assertEqual(pf.q8_tiled_bytes(128, 64), 128 // 16 * 2 * 576)


class MixerTrafficTests(unittest.TestCase):
    def kernels(self) -> dict:
        return {k.name: k for k in pf.mixers()}

    def test_combine_moe_next_reads_and_writes_by_hand(self):
        k = self.kernels()["combine_moe_next"]
        down = 4096 * 8 * 2048 * 2
        block_out = 4096 * 2048 * 4
        res16 = 4096 * 8192 * 2
        xn_q8 = 37_748_736
        # The combine reads one router logit per row, not the whole row.
        expected_read = (down + 4096 * 8 * 4 + block_out + 4096 * 4
                         + 131_072 + block_out + res16 + 8192 * 4)
        expected_write = res16 + res16 + xn_q8 + 131_072
        self.assertEqual(k.read, expected_read)
        self.assertEqual(k.write, expected_write)
        # 256.3 MiB in, 164.1 MiB out.
        self.assertAlmostEqual(k.read / MIB, 256.3, places=1)
        self.assertAlmostEqual(k.write / MIB, 164.1, places=1)

    def test_combine_call_counts(self):
        ks = pf.mixers()
        self.assertEqual(sum(k.calls for k in ks if "combine_mixer" in k.name),
                         pf.LAYERS)
        self.assertEqual(sum(k.calls for k in ks
                             if k.name.startswith("combine_moe")), pf.LAYERS)
        # Two of them settle inline: layer 0 and the last layer.
        self.assertEqual(len([k for k in ks
                              if k.name.startswith("combine_moe (")]), 2)
        # 38 deferring combines; layers 0 and 39 settle inline.
        self.assertEqual(self.kernels()["combine_moe_next"].calls, 38)

    def test_the_combine_floor_is_below_its_measured_time(self):
        g = pf.group_floor("mix")
        self.assertLess(g["best_ms"], g["measured_ms"])
        # Not much headroom: the recorded 144.5 ms is 1.18x its own floor.
        self.assertLess(g["measured_ms"] / g["best_ms"], 1.30)

    def test_both_halves_of_the_residual_are_counted(self):
        # A layer reads the residual in combine_mixer and again, with the
        # expert rows, in combine_moe_next: 64 MiB each way is not free.
        res16 = 4096 * 8192 * 2
        ks = self.kernels()
        self.assertGreaterEqual(ks["combine_moe_next"].read, res16)
        self.assertGreaterEqual(ks["combine_mixer[bf16 res]"].read, res16)


class AttentionTests(unittest.TestCase):
    def test_pairs_and_flops_by_hand(self):
        budget = 2048
        dense = budget * (budget + 1) // 2              # 2,098,176
        sparse = (4096 - budget) * (512 * 4 + 4)        # 2,048 x 2,052
        pairs = dense + sparse
        self.assertEqual(pairs, 6_300_672)
        # 16 heads, 2*d for QK plus 2*d for PV, d = 256.
        self.assertEqual(pairs * 16 * 4 * 256, 103_230_210_048)
        self.assertEqual(pf.attention()[0].flops, 103_230_210_048)

    def test_attention_is_compute_bound_not_traffic_bound(self):
        k = pf.attention()[0]
        self.assertGreater(k.wmma_ms, k.dram_ms)
        self.assertAlmostEqual(k.best_ms, k.wmma_ms)


class GroupAccountingTests(unittest.TestCase):
    def test_recorded_groups_add_up_to_the_pass(self):
        self.assertAlmostEqual(pf.RECORDED_TOTAL_MS, 1081.7, places=1)
        # 1,082 ms is the recorded kernel-busy time; the split is 0.3 ms off.
        self.assertLess(abs(pf.RECORDED_TOTAL_MS - 1082.0), 0.5)
        self.assertAlmostEqual(pf.RECORDED_MS["dense"] + pf.RECORDED_MS["moe"],
                               pf.MATMUL_MS, places=1)
        self.assertAlmostEqual(sum(pf.RECORDED_MS[g] for g in pf.NON_MATRIX),
                               325.6, places=1)
        # 756 + 326 is the pass.
        self.assertAlmostEqual(pf.MATMUL_MS
                               + sum(pf.RECORDED_MS[g] for g in pf.NON_MATRIX),
                               1081.7, places=1)

    def test_every_group_floor_is_below_its_measured_time(self):
        # A floor above the measurement means the byte model is wrong, since
        # the measurement has to be at or above its own floor.
        for key in pf.NON_MATRIX:
            g = pf.group_floor(key)
            self.assertLess(g["best_ms"], g["measured_ms"],
                            "%s floor %.1f ms >= measured %.1f ms"
                            % (key, g["best_ms"], g["measured_ms"]))

    def test_the_floors_reach_1_5x_at_the_ceiling_but_not_at_the_best_rate(self):
        floor = sum(pf.group_floor(k)["best_ms"] for k in pf.NON_MATRIX)
        self.assertAlmostEqual(floor, 221.0, places=1)
        self.assertLess(pf.pass_ms(pf.RATE_CEILING, floor), pf.TARGET_MS)
        self.assertGreater(pf.pass_ms(pf.RATE_BEST_DENSE, floor), pf.TARGET_MS)
        self.assertGreater(pf.pass_ms(pf.RATE_TODAY, floor), pf.TARGET_MS)

    def test_shader_rate_is_the_derived_half_of_wmma(self):
        self.assertEqual(pf.P_SHADER, pf.P_WMMA / 2)
        # Every non-matrix kernel here has an arithmetic intensity below one
        # FLOP per byte, so the shader rate never sets the floor except for
        # attention, which runs on the matrix cores.
        for key in ("mix", "gdn", "other"):
            g = pf.group_floor(key)
            self.assertLess(g["shader_ms"], g["dram_ms"], key)


class PassTableTests(unittest.TestCase):
    def test_matmul_time_reproduces_the_recorded_table(self):
        # docs/research.md G1: 1,082 / 901 / 758 ms at 31 / 41 / 54.5 TF.
        self.assertAlmostEqual(pf.matmul_ms(31.0), 760.8, places=1)
        self.assertAlmostEqual(pf.pass_ms(31.0, 325.6), 1086.4, places=1)
        self.assertLess(abs(pf.pass_ms(31.0, 325.6) - 1082.0), 5.0)
        self.assertAlmostEqual(pf.pass_ms(41.0, 325.6), 900.8, places=1)
        self.assertAlmostEqual(pf.pass_ms(54.5, 325.6), 758.3, places=1)

    def test_rate_needed_for_the_target(self):
        floor = sum(pf.group_floor(k)["best_ms"] for k in pf.NON_MATRIX)
        r = pf.rate_for(pf.TARGET_MS, floor)
        self.assertAlmostEqual(r, 47.2, places=1)
        self.assertLess(r, pf.RATE_CEILING)          # not ruled out outright
        self.assertGreater(r, pf.RATE_BEST_DENSE)    # above the best measured
        # With the rest left unchanged no rate is enough: the matrix work alone
        # would have to be faster than the ceiling.
        self.assertGreater(pf.rate_for(pf.TARGET_MS, 325.6), pf.RATE_CEILING)


class FusionTests(unittest.TestCase):
    def test_restructuring_lowers_the_rate_needed(self):
        rest, write = pf.restructured_savings_ms()
        self.assertAlmostEqual(rest, 23.5, places=1)
        self.assertAlmostEqual(write, 18.1, places=1)
        # 23.5842 TFLOP in 721 - (221.0 - 23.5) ms, then with 18.1 ms more.
        self.assertAlmostEqual(pf.rate_for(pf.TARGET_MS, 221.0 - rest), 45.04, delta=0.05)
        self.assertAlmostEqual(pf.rate_for(pf.TARGET_MS, 221.0 - rest - write), 43.53, delta=0.05)

    def savings(self) -> dict:
        return {name: (byts, note) for name, byts, note in pf.fusion_candidates()}

    def test_gdn_conv_round_trip_by_hand(self):
        conv = (4096 + 4) * 8192 * 4
        byts, _ = self.savings()["GDN: convolve inside gk_gdn_unconv "
                                 "(shim.cpp:331) instead of reading back what "
                                 "gk_ssm_in wrote"]
        self.assertEqual(byts, 2 * conv * 30)
        self.assertAlmostEqual(byts / pf.B_DRAM * 1e3, 36.2, places=1)

    def test_rf05_bound_is_recomputed_not_asserted(self):
        byts, _ = self.savings()["RF-05: MoE gate/up into down "
                                 "(512-wide intermediate)"]
        # 32,768 rows of 512 halves, written and read.
        self.assertEqual(byts, 2 * 4096 * 8 * 512 * 2)
        self.assertAlmostEqual(byts / pf.B_DRAM * 1e3, 0.30, places=2)

    def test_no_candidate_is_negative(self):
        for name, byts, _ in pf.fusion_candidates():
            self.assertGreater(byts, 0, name)


if __name__ == "__main__":
    unittest.main()
