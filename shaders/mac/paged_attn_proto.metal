// E46 standalone prototype: Metal paged decode attention (DeepInfer-Mac style
// page-table KV sharing) plus a matched contiguous FP16 KV baseline.
//
// Compiled at runtime by tools/paged_attn_bench.m with -DHD=256|512.
// Intentionally not part of the production shader set.
//
// Page layout: K/V pages are stored once in a shared pool indexed as
//   k_pool[((phys_page * n_kv + kv_head) * page_size + row_in_page) * HD + d]
// Each sequence owns a page table (logical page -> physical page id). Shared
// prompt-prefix pages are referenced by multiple sequences without copying and
// are read-only in this kernel (const device pointers).
//
// Work decomposition: one threadgroup owns (sequence, KV head). The group has
// R = n_q / n_kv simdgroups; simdgroup r owns query head kv_head * R + r. All
// simdgroups walk the same page table / K/V rows, so a GQA group shares the
// KV page walk and keeps K/V hot. Within a simdgroup, lane owns coordinates
// d = lane + i * 32 (i in [0, HD/32)), giving coalesced loads and stores.
//
// Online softmax: fp16 K/V and Q are converted to float; dot products are
// reduced with simd_sum; max/sum/output accumulators are fp32. Scores are
// multiplied by scale * log2(e) so exp2 can be used.
//
// base_pos semantics: the query sits at absolute position base_pos; keys in
// [0, min(seq_len, base_pos + 1)) are attended (causal decode mask). A normal
// decode call sets base_pos = seq_len - 1.

#include <metal_stdlib>
using namespace metal;

#ifndef HD
#define HD 256
#endif

#define ND (HD / 32)

struct PagedParams {
    uint n_q;
    uint n_kv;
    uint n_seq;
    uint page_size;
    uint max_pages;
    uint contig_T;
    float scale_log2e;
    uint pad;
};

// Walk pages outer, rows inner: one page-table lookup per page (not per token).
kernel void paged_attn(
    device const half *q [[buffer(0)]],
    device const half *k_pool [[buffer(1)]],
    device const half *v_pool [[buffer(2)]],
    device const uint *page_table [[buffer(3)]],
    device const uint *seq_len [[buffer(4)]],
    device const uint *seq_base_pos [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant PagedParams &p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint seq = tgid / p.n_kv;
    const uint kvh = tgid % p.n_kv;
    const uint R = p.n_q / p.n_kv;
    const uint r = tid / 32;
    const uint lane = tid % 32;
    if (seq >= p.n_seq || r >= R) return;

    const uint qh = kvh * R + r;
    const uint T = seq_len[seq];
    const uint bp = seq_base_pos[seq];
    const uint t_lim = min(T, bp + 1);

    const device half *qrow = q + ((size_t)seq * p.n_q + qh) * HD;
    float qreg[ND];
#pragma unroll
    for (uint i = 0; i < ND; ++i)
        qreg[i] = float(qrow[lane + i * 32]);

    float m = -1e30f;
    float l = 0.0f;
    float o[ND];
#pragma unroll
    for (uint i = 0; i < ND; ++i)
        o[i] = 0.0f;

    const uint page_size = p.page_size;
    const uint n_pages_used = (t_lim + page_size - 1) / page_size;
    const device uint *pt = page_table + (size_t)seq * p.max_pages;

    for (uint pg = 0; pg < n_pages_used; ++pg) {
        const uint phys = pt[pg];
        const uint rows = min(page_size, t_lim - pg * page_size);
        const size_t pbase = (((size_t)phys * p.n_kv + kvh) * page_size) * HD;
        for (uint row = 0; row < rows; ++row) {
            const device half *kp = k_pool + pbase + (size_t)row * HD;
            const device half *vp = v_pool + pbase + (size_t)row * HD;

            float dot = 0.0f;
#pragma unroll
            for (uint i = 0; i < ND; ++i)
                dot += qreg[i] * float(kp[lane + i * 32]);
            const float s = simd_sum(dot) * p.scale_log2e;

            const float m_new = max(m, s);
            const float alpha = exp2(m - m_new);
            const float w = exp2(s - m_new);
            l = l * alpha + w;
#pragma unroll
            for (uint i = 0; i < ND; ++i)
                o[i] = o[i] * alpha + w * float(vp[lane + i * 32]);
            m = m_new;
        }
    }

    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float *orow = out + ((size_t)seq * p.n_q + qh) * HD;
#pragma unroll
    for (uint i = 0; i < ND; ++i)
        orow[lane + i * 32] = o[i] * inv;
}

// Matched contiguous baseline: same work decomposition and softmax, K/V stored
// as [n_kv][contig_T][HD] per sequence. Used to isolate page-table indirection.
kernel void contig_attn(
    device const half *q [[buffer(0)]],
    device const half *k [[buffer(1)]],
    device const half *v [[buffer(2)]],
    device const uint *seq_len [[buffer(3)]],
    device const uint *seq_base_pos [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant PagedParams &p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint seq = tgid / p.n_kv;
    const uint kvh = tgid % p.n_kv;
    const uint R = p.n_q / p.n_kv;
    const uint r = tid / 32;
    const uint lane = tid % 32;
    if (seq >= p.n_seq || r >= R) return;

    const uint qh = kvh * R + r;
    const uint T = seq_len[seq];
    const uint bp = seq_base_pos[seq];
    const uint t_lim = min(T, bp + 1);

    const device half *qrow = q + ((size_t)seq * p.n_q + qh) * HD;
    float qreg[ND];
#pragma unroll
    for (uint i = 0; i < ND; ++i)
        qreg[i] = float(qrow[lane + i * 32]);

    float m = -1e30f;
    float l = 0.0f;
    float o[ND];
#pragma unroll
    for (uint i = 0; i < ND; ++i)
        o[i] = 0.0f;

    // Contiguous baseline has one private [n_kv][contig_T][HD] slab per
    // sequence; all sequences use the same contig_T stride.
    const size_t seq_base = (size_t)seq * p.n_kv * p.contig_T * HD;
    const size_t kv_base = seq_base + (size_t)kvh * p.contig_T * HD;

    for (uint t = 0; t < t_lim; ++t) {
        const device half *kp = k + kv_base + (size_t)t * HD;
        const device half *vp = v + kv_base + (size_t)t * HD;

        float dot = 0.0f;
#pragma unroll
        for (uint i = 0; i < ND; ++i)
            dot += qreg[i] * float(kp[lane + i * 32]);
        const float s = simd_sum(dot) * p.scale_log2e;

        const float m_new = max(m, s);
        const float alpha = exp2(m - m_new);
        const float w = exp2(s - m_new);
        l = l * alpha + w;
#pragma unroll
        for (uint i = 0; i < ND; ++i)
            o[i] = o[i] * alpha + w * float(vp[lane + i * 32]);
        m = m_new;
    }

    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float *orow = out + ((size_t)seq * p.n_q + qh) * HD;
#pragma unroll
    for (uint i = 0; i < ND; ++i)
        orow[lane + i * 32] = o[i] * inv;
}
