import unittest

import shaders_reduction_audit as audit

BAD = """
kernel void router_select(device const float* logits_in [[buffer(0)]],
                          device float* wts [[buffer(2)]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float redv[4];
    float mx = simd_max(logits_in[tid]);
    if (lane == 0u) redv[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 4u) ? redv[lane] : -INFINITY;
        if (lane == 0u) redv[0] = simd_max(m);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = redv[0];
    float e = exp(logits_in[tid] - mx);
    float sum = simd_sum(e);
    if (lane == 0u) redv[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) redv[0] = simd_sum(redv[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    wts[tid] = e / redv[0];
}
"""

FIXED = BAD.replace(
    "    mx = redv[0];\n",
    "    mx = redv[0];\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n")

SAFE = """
kernel void warp_cooperative(device float* out [[buffer(0)]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float red[8];
    if (sg == 0u) {
        float v = (lane < 8u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[0] = red[0];
}
"""

LOOP = """
kernel void topk(uint tid [[thread_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint redi[4];
    float val = 1.0f;
    for (uint k = 0; k < 4u; ++k) {
        if (lane == 0u) { redi[sg] = tid; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == redi[0]) val = 0.0f;
    }
}
"""


class AuditTests(unittest.TestCase):
    def test_flags_the_known_bad_shape(self):
        findings = audit.audit_text(BAD)
        self.assertTrue(findings, 'the audit must catch the missing barrier')
        kernels = {f['kernel'] for f in findings}
        self.assertIn('router_select', kernels)
        symbols = {f['symbol'] for f in findings}
        self.assertEqual(symbols, {'redv'})
        guards = {(f['first_guard'], f['second_guard']) for f in findings}
        self.assertIn(('<all threads>', 'if (lane == 0u)'), guards)

    def test_clean_when_the_barrier_is_present(self):
        self.assertEqual(audit.audit_text(FIXED), [])

    def test_ignores_a_warp_cooperative_reduction(self):
        # Same outermost guard: the inner sub-group runs in lockstep.
        self.assertEqual(audit.audit_text(SAFE), [])

    def test_ignores_commented_out_accesses(self):
        # With the sum write commented out there is no hazard to report.
        text = BAD.replace('    if (lane == 0u) redv[sg] = sum;',
                           '    // if (lane == 0u) redv[sg] = sum;')
        self.assertEqual(audit.audit_text(text), [])

    def test_kernel_without_threadgroup_memory_is_ignored(self):
        text = 'kernel void k(device float* o [[buffer(0)]]) { o[0] = 1.0f; }'
        self.assertEqual(audit.audit_text(text), [])

    def test_flags_a_loop_back_edge(self):
        # Read at the end of one iteration, written at the start of the next.
        findings = audit.audit_text(LOOP)
        self.assertEqual([(f['symbol'], f['first_kind'], f['second_kind'])
                          for f in findings], [('redi', 'read', 'write')])

    def test_clean_when_the_loop_ends_with_a_barrier(self):
        fixed = LOOP.replace('val = 0.0f;\n',
                             'val = 0.0f;\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n')
        self.assertNotEqual(fixed, LOOP)
        self.assertEqual(audit.audit_text(fixed), [])

    def test_loop_does_not_hide_a_hazard_in_its_body(self):
        start, end = BAD.index('    float mx'), BAD.rindex('}')
        looped = (BAD[:start] + '    for (uint t = 0; t < 4u; ++t) {\n'
                  + BAD[start:end] + '    }\n}\n')
        self.assertTrue(audit.audit_text(looped))

    def test_audits_helpers_taking_threadgroup_pointers(self):
        helper = BAD.replace('kernel void router_select(', 'static inline void helper(threadgroup float* redv,\n')
        helper = helper.replace('    threadgroup float redv[4];\n', '')
        self.assertEqual({f['kernel'] for f in audit.audit_text(helper)}, {'helper'})

    def test_shipped_shaders_are_clean(self):
        self.assertEqual(audit.main([]), 0)


if __name__ == '__main__':
    unittest.main()
