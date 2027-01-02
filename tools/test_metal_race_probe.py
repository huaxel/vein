#!/usr/bin/env python3
"""Tests for tools/metal_race_probe.py.

The GPU half of the probe is a separate gate (python3 tools/metal_race_probe.py
--self-test, macOS only). These tests pin the parts that decide what the GPU is
asked to run, so a silent change to the transform cannot make the probe pass by
skewing nothing.
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metal_race_probe as probe


GEMMA4 = """struct RouterSelectParams {
    uint n_expert;
    uint top_k;
    uint pad0;
    uint pad1;
};

kernel void router_select(
    device const float* logits_in [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* wts [[buffer(2)]],
    constant RouterSelectParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float redv[4];
    mx = redv[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) ids[0] = p.top_k;
}

kernel void other_kernel(
    device float* out [[buffer(0)]],
    constant RouterSelectParams& p [[buffer(3)]])
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[0] = 1.0f;
}
"""


class SkewSourceTests(unittest.TestCase):
    def test_adds_a_sink_buffer(self):
        out = probe.skew_source(GEMMA4, "router_select")
        self.assertIn("device float* sink [[buffer(30)]],", out)
        # only the target kernel may grow the parameter
        self.assertEqual(out.count("buffer(30)"), 1)

    def test_one_skew_block_per_barrier_in_the_kernel(self):
        out = probe.skew_source(GEMMA4, "router_select")
        body = probe.kernel_text(out, "router_select")
        self.assertEqual(body.count(probe.BARRIER), 1)
        self.assertEqual(body.count("sink[tid] = skew_acc;"), 1)

    def test_other_kernels_are_untouched(self):
        out = probe.skew_source(GEMMA4, "router_select")
        self.assertEqual(probe.kernel_text(out, "other_kernel"),
                         probe.kernel_text(GEMMA4, "other_kernel"))

    def test_four_skew_blocks_for_four_barriers(self):
        src = GEMMA4.replace("if (tid == 0u) ids[0] = p.top_k;",
                             "ids[0] = 1u;\n    " + probe.BARRIER +
                             "\n    ids[1] = 2u;\n    " + probe.BARRIER +
                             "\n    ids[2] = 3u;\n    " + probe.BARRIER + "\n    ids[3] = 4u;")
        out = probe.skew_source(src, "router_select")
        body = probe.kernel_text(out, "router_select")
        self.assertEqual(body.count(probe.BARRIER), 4)
        self.assertEqual(body.count("sink[tid] = skew_acc;"), 4)

    def test_requires_a_constant_parameter_at_buffer_three(self):
        with self.assertRaises(SystemExit):
            probe.skew_source(GEMMA4.replace("& p [[buffer(3)]]", "& p [[buffer(9)]]"),
                              "router_select")

    def test_missing_kernel_is_an_error(self):
        with self.assertRaises(SystemExit):
            probe.skew_source(GEMMA4, "no_such_kernel")


class DropBarrierTests(unittest.TestCase):
    def test_removes_exactly_the_barrier_after_the_marker(self):
        out = probe.drop_barrier_after(GEMMA4, "router_select", "mx = redv[0];")
        body = probe.kernel_text(out, "router_select")
        self.assertEqual(body.count(probe.BARRIER), 0)
        self.assertIn("mx = redv[0];", body)

    def test_leaves_a_barrier_that_follows_something_else(self):
        out = probe.drop_barrier_after(GEMMA4, "router_select", "not_the_marker")
        self.assertEqual(probe.kernel_text(out, "router_select"),
                         probe.kernel_text(GEMMA4, "router_select"))


class ReferenceTests(unittest.TestCase):
    def test_top_k_is_descending_and_weights_sum_to_one(self):
        logits = [0.1 * index for index in range(32)]
        ids, weights = probe.reference(logits, 4)
        self.assertEqual(ids, [31, 30, 29, 28])
        self.assertAlmostEqual(sum(weights), 1.0, places=12)
        self.assertGreater(weights[0], weights[1])

    def test_a_tie_takes_the_lower_index(self):
        ids, _ = probe.reference([0.0, 5.0, 5.0, 1.0], 2)
        self.assertEqual(ids, [1, 2])

    def test_weights_match_a_direct_softmax(self):
        logits = [1.0, 2.0, 3.0, -1.0]
        ids, weights = probe.reference(logits, 2)
        exps = [math.exp(value - 3.0) for value in logits]
        chosen = [exps[index] for index in ids]
        scale = sum(chosen)
        for got, want in zip(weights, chosen):
            self.assertAlmostEqual(got, want / scale, places=12)

    def test_parse_reads_the_inputs_the_harness_used(self):
        # The reference is built from the logits the harness reports, not from a
        # second copy of its generator, so a drift between the two is impossible.
        parsed = probe.parse("IN 0 0 0.5" + chr(10) + "IN 0 1 -2" + chr(10) +
                             "ID 0 0 1" + chr(10) + "W 0 0 0.25" + chr(10))
        self.assertEqual(parsed[0][0], 0.5)
        self.assertEqual(parsed[0][1], -2.0)
        self.assertEqual(parsed[0]["out"][0], {"ID": "1", "W": "0.25"})

    def test_parse_keeps_float32_precision(self):
        parsed = probe.parse("IN 0 0 0.100000001" + chr(10))
        self.assertEqual(parsed[0][0], probe.f32(0.1))


class CompareTests(unittest.TestCase):
    def case(self):
        return probe.Case("unit", "x.metal", "k", 4, 2, 128, 1, False)

    def parsed(self, ids, weights, logits):
        out = {"out": {0: {"ID": str(ids[0]), "W": repr(weights[0])},
                       1: {"ID": str(ids[1]), "W": repr(weights[1])}}}
        entry = {"out": out["out"]}
        for index, value in enumerate(logits):
            entry[index] = value
        return {0: entry}

    def test_agreement_reports_nothing(self):
        logits = [0.0, 1.0, 2.0, 3.0]
        ids, weights = probe.reference(logits, 2)
        self.assertEqual(probe.compare(self.case(), self.parsed(ids, weights, logits)), [])

    def test_a_wrong_id_is_reported(self):
        logits = [0.0, 1.0, 2.0, 3.0]
        ids, weights = probe.reference(logits, 2)
        ids = [ids[1], ids[0]]
        problems = probe.compare(self.case(), self.parsed(ids, weights, logits))
        self.assertTrue(problems)
        self.assertIn("id", problems[0])

    def test_a_wrong_weight_is_reported(self):
        logits = [0.0, 1.0, 2.0, 3.0]
        ids, weights = probe.reference(logits, 2)
        weights = [weights[0] + 0.5, weights[1]]
        problems = probe.compare(self.case(), self.parsed(ids, weights, logits))
        self.assertTrue(problems)
        self.assertIn("weight", problems[0])

    def test_a_row_without_output_is_reported(self):
        problems = probe.compare(self.case(), {0: {index: 0.0 for index in range(4)}})
        self.assertTrue(problems)


if __name__ == "__main__":
    unittest.main()
