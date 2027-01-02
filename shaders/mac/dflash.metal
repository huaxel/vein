// DFlash draft model kernels (gemma-4-26B-A4B dflash, 5 layers, Q8_0).

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// ---- token embedding (target Q8_0 token_embd, no scale) -------------------

struct D4EmbedParams {
    uint N;
    uint K;
    uint row_stride;
    float scale;
};

kernel void d4_embed_q8(
    device const uchar* W [[buffer(0)]],
    device const uint* tokens [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant D4EmbedParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tg.x >= p.N) return;
    const uint tok = tokens[tg.x];
    const device uchar* row = W + (size_t)tok * p.row_stride;
    device float* dst = out + (size_t)tg.x * p.K;
    for (uint i = tid; i < p.K; i += 256u) {
        const uint b = i >> 5;
        const uint j = i & 31u;
        const device uchar* blk = row + (size_t)b * 34u;
        const half d = *(const device half*)blk;
        const device char* qs = (const device char*)(blk + 2u);
        dst[i] = float(d) * float(qs[j]) * p.scale;
    }
}

// ---- Q8_0 TensorOps GEMM: Y[N,M] = X[N,K] * W^T[M,K] -----------------------

struct D4GemmParams {
    uint M;
    uint N;
    uint K;
    uint row_stride;
};

kernel void d4_gemm_q8(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant D4GemmParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint m0 = tg.x * 64u;
    const uint n0 = tg.y * 32u;
    threadgroup half sa[64 * 32];
    const uint nblocks = p.K >> 5;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 32), strides_t{1, (int)p.K});
    auto tB0 = metal::tensor(sa, extents_t(32, 64), strides_t{1, 32});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    const uint n_rem = min(32u, p.N - n0);
    for (uint b = 0; b < nblocks; ++b) {
        for (uint work = tid; work < 64u * 2u; work += 128u) {
            const uint row = work / 2u;
            const uint kh = work % 2u;
            const uint m = m0 + row;
            half dv = half(0.0f);
            const device char* qs = nullptr;
            if (m < p.M) {
                const device uchar* blk = W + (size_t)m * p.row_stride + (size_t)b * 34u;
                dv = *(const device half*)blk;
                qs = (const device char*)(blk + 2u);
            }
            const float df = float(dv);
            #pragma unroll
            for (uint j = 0; j < 16u; ++j) {
                const uint k = kh * 16u + j;
                sa[row * 32u + k] = (m < p.M) ? half(df * float(qs[k])) : half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tAv = metal::tensor((device half*)(X + (size_t)n0 * p.K + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        auto tBv = metal::tensor(sa, extents_t(32, 64), strides_t{1, 32});
        op.run(tAv, tBv, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint m_rem = min(64u, p.M - m0);
    device float* yp = Y + (size_t)n0 * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}

// ---- elementwise helpers ---------------------------------------------------

struct D4ElemParams {
    uint n;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void d4_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant D4ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) out[gid] = a[gid] + b[gid];
}

kernel void d4_silu_mul_h(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant D4ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    const float x = gate[gid];
    const float s = x / (1.0f + exp(-x));
    out[gid] = half(s * up[gid]);
}

kernel void d4_f32_to_half(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant D4ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) dst[gid] = half(src[gid]);
}

// ---- RMSNorm f32 -> half (one threadgroup per row) -------------------------

struct D4NormParams {
    uint K;
    float eps;
    uint pad0;
    uint pad1;
};

kernel void d4_rmsnorm_h(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant D4NormParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg.x;
    const device float* xr = x + (size_t)row * p.K;
    device half* orow = out + (size_t)row * p.K;
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < p.K; i += 256u) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(p.K) + p.eps);
    for (uint i = tid; i < p.K; i += 256u) {
        orow[i] = half(xr[i] * inv * w[i]);
    }
}

// ---- Q/K/V post: per-head norm + NEOX RoPE + KV store ----------------------

struct D4QkvPostParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint pos0;
    float freq_base;
    uint max_ctx;
    float eps;
    uint pad;
};

kernel void d4_qkv_post(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device float* v [[buffer(2)]],
    device const float* qw [[buffer(3)]],
    device const float* kw [[buffer(4)]],
    device half* kc [[buffer(5)]],
    device half* vc [[buffer(6)]],
    constant D4QkvPostParams& p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint n = tg.y;
    const uint pos = p.pos0 + n;
    const uint total = p.n_head + 2u * p.n_kv;
    if (h >= total) return;
    const uint hd = p.hd;
    device float* x;
    const device float* w;
    uint has_w;
    uint is_q = 0u;
    uint is_k = 0u;
    uint is_v = 0u;
    if (h < p.n_head) {
        x = q + ((size_t)n * p.n_head + h) * hd;
        w = qw;
        has_w = 1u;
        is_q = 1u;
    } else if (h < p.n_head + p.n_kv) {
        x = k + ((size_t)n * p.n_kv + (h - p.n_head)) * hd;
        w = kw;
        has_w = 1u;
        is_k = 1u;
    } else {
        x = v + ((size_t)n * p.n_kv + (h - p.n_head - p.n_kv)) * hd;
        w = kw;
        has_w = 0u;
        is_v = 1u;
    }
    if (has_w != 0u) {
        threadgroup float red[8];
        float ss = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            const float val = x[i];
            ss += val * val;
        }
        ss = simd_sum(ss);
        if (lane == 0u) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float val = (lane < 8u) ? red[lane] : 0.0f;
            val = simd_sum(val);
            if (lane == 0u) red[0] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt(red[0] / float(hd) + p.eps);
        for (uint i = tid; i < hd; i += 256u) {
            x[i] = x[i] * inv * w[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (is_q != 0u || is_k != 0u) {
        const uint hd2 = hd >> 1;
        for (uint i = tid; i < hd2; i += 256u) {
            const float theta = float(pos) * pow(p.freq_base, -2.0f * float(i) / float(hd));
            const float c = cos(theta);
            const float s = sin(theta);
            const float a = x[i];
            const float b = x[i + hd2];
            x[i] = a * c - b * s;
            x[i + hd2] = a * s + b * c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (is_k != 0u || is_v != 0u) {
        const uint kvh = is_k != 0u ? (h - p.n_head) : (h - p.n_head - p.n_kv);
        device half* cache = is_k != 0u ? kc : vc;
        for (uint d = tid; d < hd; d += 256u) {
            cache[(size_t)kvh * p.max_ctx * hd + (size_t)pos * hd + d] = half(x[d]);
        }
    }
}

// ---- block-diffusion attention: non-causal over context + noise block ------

struct D4AttnParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint N;
    uint pos0;
    uint window;
    uint max_ctx;
    float scale;
};

kernel void d4_attn(
    device const float* q [[buffer(0)]],
    device const half* kcache [[buffer(1)]],
    device const half* vcache [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant D4AttnParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint n = tg.y;
    const uint hd = p.hd;
    const uint total = p.pos0 + p.N;
    const uint pos = p.pos0 + n;
    uint start = 0u;
    if (p.window > 0u && pos + 1u > p.window) start = pos + 1u - p.window;
    if (start >= total) start = 0u;
    const uint count = total - start;
    const uint group = p.n_head / p.n_kv;
    const uint kvh = h / group;
    const device float* qh = q + ((size_t)n * p.n_head + h) * hd;
    const device half* kh = kcache + (size_t)kvh * p.max_ctx * hd;
    const device half* vh = vcache + (size_t)kvh * p.max_ctx * hd;
    threadgroup float scores[1024];
    threadgroup float red[8];
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;
    for (uint t0 = 0u; t0 < count; t0 += 1024u) {
        const uint tile_n = min(1024u, count - t0);
        for (uint j = tid; j < tile_n; j += 256u) {
            const device half* kj = kh + (size_t)(start + t0 + j) * hd;
            float dot = 0.0f;
            for (uint d = 0; d < hd; ++d) dot += qh[d] * float(kj[d]);
            scores[j] = dot * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mx = -INFINITY;
        for (uint j = tid; j < tile_n; j += 256u) mx = max(mx, scores[j]);
        mx = simd_max(mx);
        if (lane == 0u) red[sg] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < 8u) ? red[lane] : -INFINITY;
            v = simd_max(v);
            if (lane == 0u) red[0] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float new_m = max(m_run, red[0]);
        // The sum phase below reuses red[]; finish reading the max first.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = 0.0f;
        for (uint j = tid; j < tile_n; j += 256u) {
            const float e = exp(scores[j] - new_m);
            scores[j] = e;
            sum += e;
        }
        sum = simd_sum(sum);
        if (lane == 0u) red[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < 8u) ? red[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0u) red[0] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rescale = exp(m_run - new_m);
        l_run = l_run * rescale + red[0];
        m_run = new_m;
        if (tid < hd) {
            float a = acc0 * rescale;
            for (uint j = 0; j < tile_n; ++j) {
                a += scores[j] * float(vh[(size_t)(start + t0 + j) * hd + tid]);
            }
            acc0 = a;
        }
        if (tid + 256u < hd) {
            float a = acc1 * rescale;
            for (uint j = 0; j < tile_n; ++j) {
                a += scores[j] * float(vh[(size_t)(start + t0 + j) * hd + tid + 256u]);
            }
            acc1 = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = 1.0f / l_run;
    device half* oh = out + ((size_t)n * p.n_head + h) * hd;
    if (tid < hd) oh[tid] = half(acc0 * inv);
    if (tid + 256u < hd) oh[tid + 256u] = half(acc1 * inv);
}

// ---- context injection: K norm + RoPE, V raw, store to draft KV cache -----

struct D4InjectParams {
    uint n_kv;
    uint hd;
    uint pos0;
    uint max_ctx;
    float freq_base;
    uint pad0;
    float eps;
    uint pad1;
};

kernel void d4_inject_post(
    device float* k [[buffer(0)]],
    device float* v [[buffer(1)]],
    device const float* kw [[buffer(2)]],
    device half* kc [[buffer(3)]],
    device half* vc [[buffer(4)]],
    constant D4InjectParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint kvh = tg.x;
    const uint row = tg.y;
    const uint pos = p.pos0 + row;
    const uint hd = p.hd;
    device float* kp = k + ((size_t)row * p.n_kv + kvh) * hd;
    device float* vp = v + ((size_t)row * p.n_kv + kvh) * hd;
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        const float val = kp[i];
        ss += val * val;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float val = (lane < 8u) ? red[lane] : 0.0f;
        val = simd_sum(val);
        if (lane == 0u) red[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(hd) + p.eps);
    for (uint i = tid; i < hd; i += 256u) kp[i] = kp[i] * inv * kw[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hd2 = hd >> 1;
    for (uint i = tid; i < hd2; i += 256u) {
        const float theta = float(pos) * pow(p.freq_base, -2.0f * float(i) / float(hd));
        const float c = cos(theta);
        const float s = sin(theta);
        const float a = kp[i];
        const float b = kp[i + hd2];
        kp[i] = a * c - b * s;
        kp[i + hd2] = a * s + b * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* kdst = kc + ((size_t)kvh * p.max_ctx + pos) * hd;
    device half* vdst = vc + ((size_t)kvh * p.max_ctx + pos) * hd;
    for (uint d = tid; d < hd; d += 256u) {
        kdst[d] = half(kp[d]);
        vdst[d] = half(vp[d]);
    }
}

// ---- Q4_0 TensorOps head (fragment decode, 16 rows x 16 tokens / sg) -------

struct D4HeadParams {
    uint M;
    uint N;
    uint K;
    uint row_stride;
};

template <typename Frag>
inline void d4_head_decode_frag16(
    const device uchar* row0, const device uchar* row1, bool va, bool vb,
    uint b, uint widx, thread Frag& rg)
{
    half d0 = half(0.0f), d1 = half(0.0f);
    uint w0 = 0u, w1 = 0u;
    if (va) {
        const device uchar* p = row0 + (size_t)b * 18u;
        d0 = *(const device half*)p;
        const device ushort* qp = (const device ushort*)(p + 2u + widx * 4u);
        w0 = uint(qp[0]) | (uint(qp[1]) << 16u);
    }
    if (vb) {
        const device uchar* p = row1 + (size_t)b * 18u;
        d1 = *(const device half*)p;
        const device ushort* qp = (const device ushort*)(p + 2u + widx * 4u);
        w1 = uint(qp[0]) | (uint(qp[1]) << 16u);
    }
    const half2 sc0 = half2(d0, d0);
    const half2 bv0 = half2(half(-8.0f) * d0, half(-8.0f) * d0);
    const half2 q0 = sc0 * half2(half(w0 & 0x000Fu), half((w0 >> 8u) & 0x000Fu)) + bv0;
    const half2 q1 = sc0 * half2(half((w0 >> 16u) & 0x000Fu), half((w0 >> 24u) & 0x000Fu)) + bv0;
    const half2 q2 = sc0 * half2(half((w0 >> 4u) & 0x000Fu), half((w0 >> 12u) & 0x000Fu)) + bv0;
    const half2 q3 = sc0 * half2(half((w0 >> 20u) & 0x000Fu), half((w0 >> 28u) & 0x000Fu)) + bv0;
    const half2 sc1 = half2(d1, d1);
    const half2 bv1 = half2(half(-8.0f) * d1, half(-8.0f) * d1);
    const half2 r0 = sc1 * half2(half(w1 & 0x000Fu), half((w1 >> 8u) & 0x000Fu)) + bv1;
    const half2 r1 = sc1 * half2(half((w1 >> 16u) & 0x000Fu), half((w1 >> 24u) & 0x000Fu)) + bv1;
    const half2 r2 = sc1 * half2(half((w1 >> 4u) & 0x000Fu), half((w1 >> 12u) & 0x000Fu)) + bv1;
    const half2 r3 = sc1 * half2(half((w1 >> 20u) & 0x000Fu), half((w1 >> 28u) & 0x000Fu)) + bv1;
    rg[0] = q0.x; rg[1] = q0.y; rg[2] = q1.x; rg[3] = q1.y;
    rg[4] = r0.x; rg[5] = r0.y; rg[6] = r1.x; rg[7] = r1.y;
    rg[8] = q2.x; rg[9] = q2.y; rg[10] = q3.x; rg[11] = q3.y;
    rg[12] = r2.x; rg[13] = r2.y; rg[14] = r3.x; rg[15] = r3.y;
}

kernel void d4_head_q4(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant D4HeadParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = (tg.x * 4u + sg) * 16u;
    if (m0 >= p.M) return;
    const uint n_rem = min(16u, p.N);
    const uint m_rem = min(16u, p.M - m0);
    const uint nblocks = p.K >> 5u;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 16, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto rg = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 16), strides_t{1, (int)p.K});
    using rgt_t = mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(rg)>;
    auto ct_c = op.template get_destination_cooperative_tensor<
        mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>, rgt_t, float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    const uint nbase = ((lane >> 1u) & 3u) | ((lane >> 4u) << 2u);
    const uint ma = m0 + nbase;
    const uint mb = ma + 8u;
    const bool va = ma < p.M;
    const bool vb = mb < p.M;
    const device uchar* row0 = va ? W + (size_t)ma * p.row_stride : W;
    const device uchar* row1 = vb ? W + (size_t)mb * p.row_stride : W;
    const uint widx = (lane & 1u) | (((lane >> 3u) & 1u) << 1u);
    for (uint b = 0; b < nblocks; ++b) {
        d4_head_decode_frag16(row0, row1, va, vb, b, widx, rg);
        auto tAv = metal::tensor((device half*)(X + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        op.run(tAv, rg, ct_c);
    }
    device float* yp = Y + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}

// 8-token tile variant: halves TensorOps work when only 4..8 draft rows are
// needed (e.g. n_draft=7). Same Q4 fragment decode; only the token tile differs.
kernel void d4_head_q4_8(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant D4HeadParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = (tg.x * 4u + sg) * 16u;
    if (m0 >= p.M) return;
    const uint n_rem = min(8u, p.N);
    const uint m_rem = min(16u, p.M - m0);
    const uint nblocks = p.K >> 5u;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        8, 16, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto rg = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 8), strides_t{1, (int)p.K});
    using rgt_t = mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(rg)>;
    auto ct_c = op.template get_destination_cooperative_tensor<
        mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>, rgt_t, float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    const uint nbase = ((lane >> 1u) & 3u) | ((lane >> 4u) << 2u);
    const uint ma = m0 + nbase;
    const uint mb = ma + 8u;
    const bool va = ma < p.M;
    const bool vb = mb < p.M;
    const device uchar* row0 = va ? W + (size_t)ma * p.row_stride : W;
    const device uchar* row1 = vb ? W + (size_t)mb * p.row_stride : W;
    const uint widx = (lane & 1u) | (((lane >> 3u) & 1u) << 1u);
    for (uint b = 0; b < nblocks; ++b) {
        d4_head_decode_frag16(row0, row1, va, vb, b, widx, rg);
        auto tAv = metal::tensor((device half*)(X + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        op.run(tAv, rg, ct_c);
    }
    device float* yp = Y + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}

// ---- batched argmax over logits rows --------------------------------------

struct D4ArgmaxParams {
    uint n_vocab;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void d4_argmax_rows(
    device const float* logits [[buffer(0)]],
    device uint* out [[buffer(1)]],
    constant D4ArgmaxParams& p [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint row = tg.x;
    const device float* s = logits + (size_t)row * p.n_vocab;
    float best = -INFINITY;
    uint bidx = 0u;
    for (uint i = tid; i < p.n_vocab; i += 1024u) {
        const float v = s[i];
        if (v > best) { best = v; bidx = i; }
    }
    threadgroup float bval[1024];
    threadgroup uint bid[1024];
    bval[tid] = best;
    bid[tid] = bidx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 512u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            if (bval[tid + stride] > bval[tid]) {
                bval[tid] = bval[tid + stride];
                bid[tid] = bid[tid + stride];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out[row] = bid[0];
}

// ---- small-batch draft GEMV (Q8_0 layers, Q4_0 head) ----------------------

struct D4BatchParams {
    uint M;
    uint N;
    uint K;
    uint row_stride;
};

template <uint NB>
inline void d4_q8_batch_impl(
    const device uchar* W,
    const device half* X,
    device float* Y,
    constant D4BatchParams& p,
    uint row,
    uint lane)
{
    const uint nblocks = p.K >> 5u;
    const device uchar* wrow = W + (size_t)row * p.row_stride;
    float acc[NB];
    #pragma unroll
    for (uint n = 0; n < NB; ++n) acc[n] = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const device uchar* blk = wrow + (size_t)b * 34u;
        const half d = *(const device half*)blk;
        const device char2* qh = (const device char2*)(blk + 2u);
        char2 q[16];
        #pragma unroll
        for (uint j = 0; j < 16u; ++j) q[j] = qh[j];
        const float df = float(d);
        #pragma unroll
        for (uint n = 0; n < NB; ++n) {
            const device half2* xh = (const device half2*)(X + (size_t)n * p.K + ((size_t)b << 5u));
            float sum = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 16u; ++j) {
                const float2 a = float2(xh[j]);
                sum += float(q[j].x) * a.x + float(q[j].y) * a.y;
            }
            acc[n] += sum * df;
        }
    }
    #pragma unroll
    for (uint n = 0; n < NB; ++n) {
        acc[n] = simd_sum(acc[n]);
        if (lane == 0u && n < p.N) Y[(size_t)n * p.M + row] = acc[n];
    }
}

kernel void d4_q8_batch4(device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]], constant D4BatchParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) d4_q8_batch_impl<4>(W, X, Y, p, row, lane);
}
kernel void d4_q8_batch8(device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]], constant D4BatchParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) d4_q8_batch_impl<8>(W, X, Y, p, row, lane);
}
kernel void d4_q8_batch16(device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]], constant D4BatchParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) d4_q8_batch_impl<16>(W, X, Y, p, row, lane);
}

template <uint NB>
inline void d4_q4_batch_impl(
    const device uchar* W,
    const device half* X,
    device float* Y,
    constant D4BatchParams& p,
    uint row,
    uint lane)
{
    const uint nblocks = p.K >> 5u;
    const device uchar* wrow = W + (size_t)row * p.row_stride;
    float acc[NB];
    #pragma unroll
    for (uint n = 0; n < NB; ++n) acc[n] = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const device uchar* blk = wrow + (size_t)b * 18u;
        const half d = *(const device half*)blk;
        const device ushort* qs = (const device ushort*)(blk + 2u);
        ushort q[8];
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) q[j] = qs[j];
        const float df = float(d);
        #pragma unroll
        for (uint n = 0; n < NB; ++n) {
            const device half2* xh = (const device half2*)(X + (size_t)n * p.K + ((size_t)b << 5u));
            float sum = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                const ushort qv = q[j];
                const uint b0 = qv & 0xFFu;
                const uint b1 = qv >> 8;
                const float2 a = float2(xh[j]);
                const float2 c = float2(xh[8u + j]);
                sum += (float(b0 & 0x0Fu) - 8.0f) * a.x;
                sum += (float(b0 >> 4) - 8.0f) * c.x;
                sum += (float(b1 & 0x0Fu) - 8.0f) * a.y;
                sum += (float(b1 >> 4) - 8.0f) * c.y;
            }
            acc[n] += sum * df;
        }
    }
    #pragma unroll
    for (uint n = 0; n < NB; ++n) {
        acc[n] = simd_sum(acc[n]);
        if (lane == 0u && n < p.N) Y[(size_t)n * p.M + row] = acc[n];
    }
}

kernel void d4_q4_batch3(device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]], constant D4BatchParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) d4_q4_batch_impl<3>(W, X, Y, p, row, lane);
}
kernel void d4_q4_batch4(device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]], constant D4BatchParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) d4_q4_batch_impl<4>(W, X, Y, p, row, lane);
}
kernel void d4_q4_batch8(device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]], constant D4BatchParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) d4_q4_batch_impl<8>(W, X, Y, p, row, lane);
}
kernel void d4_q4_batch16(device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]], constant D4BatchParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) d4_q4_batch_impl<16>(W, X, Y, p, row, lane);
}
