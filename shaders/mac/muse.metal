// Muse Glimmer 1.5 30B dense decode/prefill kernels for vein on Metal.
//
// Trunk: 52 dense layers, hidden 6656, FFN 19968 SwiGLU, GQA 32 Q / 2 KV
// heads with head_dim 128, gated attention, 39 SWA-2048 layers + 13 NoPE
// global layers, Q4_K weights (native ggml block_q4_k), F32 norms, f16 KV.
// Decode uses f32 activations + Q4_K GEMV; prefill uses half activations +
// Metal 4 TensorOps dequant-GEMM and fused online-softmax FlashAttention.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// ---- ggml Q4_K block decode ----------------------------------------------

inline void muse_q4k_scale_min(const device uchar* scales, uint j, thread uint& sc, thread uint& mn) {
    if (j < 4u) {
        sc = uint(scales[j]) & 63u;
        mn = uint(scales[j + 4u]) & 63u;
    } else {
        sc = (uint(scales[j + 4u]) & 0xFu) | ((uint(scales[j - 4u]) >> 6) << 4);
        mn = (uint(scales[j + 4u]) >> 4) | ((uint(scales[j]) >> 6) << 4);
    }
}

inline float muse_q4k_dq(const device uchar* block, uint kk) {
    const uint sub = kk >> 5;
    const uint l = kk & 31u;
    const uint byte = block[16u + (sub >> 1) * 32u + l];
    const uint nib = (sub & 1u) ? (byte >> 4) : (byte & 0xFu);
    uint sc, mn;
    muse_q4k_scale_min(block + 4u, sub, sc, mn);
    const float d = float(*(const device half*)block);
    const float dmin = float(*(const device half*)(block + 2u));
    return d * float(sc) * float(nib) - dmin * float(mn);
}

// ---- Q4_K decode GEMV (2 rows/simdgroup, 2 simdgroups/tg) ----------------
//
// Native ggml block_q4_K layout. Adapted from llama.cpp's Metal
// kernel_mul_mv_q4_K_f32: each simdgroup computes 2 output rows sharing one
// activation load, 4 lanes (ir) cover each 32-element sub-block, and scales
// are applied per sub-block after accumulating masked nibble products, with
// the min term factored into four precomputed activation sub-block sums.

struct MuseGemvParams {
    uint M;
    uint K;
    uint row_stride;
    uint pad;
};

kernel void muse_gemv_q4k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float*       Y [[buffer(2)]],
    constant MuseGemvParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint16_t kmask1 = 0x3f3fu;
    constexpr uint16_t kmask2 = 0x0f0fu;
    constexpr uint16_t kmask3 = 0xc0c0u;

    const uint ix = lane / 8u;   // 0..3: block group
    const uint it = lane % 8u;   // 0..7
    const uint iq = it / 4u;     // 0 or 1
    const uint ir = it % 4u;     // 0..3

    const uint nb = p.K >> 8u;
    // Muse shapes are all multiples of 4 rows, so every simdgroup pair is full.
    const uint first_row = tg * 4u + sg * 2u;
    if (first_row >= p.M) return;

    device const uchar* xbase = W + (size_t)first_row * p.row_stride;
    const device float* y = X;

    float yl[16];
    float yh[16];
    float sumf[2] = { 0.0f, 0.0f };

    const device float* y4 = y + ix * 256u + 64u * iq + 8u * ir;
    uint16_t sc16[4];
    thread const uchar* sc8 = (thread const uchar*)sc16;

    device const uchar* blk = xbase + (size_t)ix * 144u;
    for (uint ib = ix; ib < nb; ib += 4u) {
        float4 sumy = { 0.0f, 0.0f, 0.0f, 0.0f };
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            yl[i + 0] = y4[i + 0];   sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i + 32];  sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }

        const device uint16_t* sc = (const device uint16_t*)(blk + 4u) + iq;
        const device uint16_t* q1 = (const device uint16_t*)(blk + 16u) + 16u * iq + 4u * ir;
        const device half* dh = (const device half*)blk;

        #pragma unroll
        for (uint row = 0; row < 2u; ++row) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            const device uint16_t* q2 = q1 + 32u;
            float4 acc1 = { 0.0f, 0.0f, 0.0f, 0.0f };
            float4 acc2 = { 0.0f, 0.0f, 0.0f, 0.0f };

            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                acc1[0] += yl[2u * i + 0] * float(q1[i] & 0x000Fu);
                acc1[1] += yl[2u * i + 1] * float(q1[i] & 0x0F00u);
                acc1[2] += yl[2u * i + 8] * float(q1[i] & 0x00F0u);
                acc1[3] += yl[2u * i + 9] * float(q1[i] & 0xF000u);
                acc2[0] += yh[2u * i + 0] * float(q2[i] & 0x000Fu);
                acc2[1] += yh[2u * i + 1] * float(q2[i] & 0x0F00u);
                acc2[2] += yh[2u * i + 8] * float(q2[i] & 0x00F0u);
                acc2[3] += yh[2u * i + 9] * float(q2[i] & 0xF000u);
            }

            sumf[row] += float(dh[0]) * (
                (acc1[0] + 1.0f / 256.0f * acc1[1]) * float(sc8[0]) +
                (acc1[2] + 1.0f / 256.0f * acc1[3]) * float(sc8[1]) * (1.0f / 16.0f) +
                (acc2[0] + 1.0f / 256.0f * acc2[1]) * float(sc8[4]) +
                (acc2[2] + 1.0f / 256.0f * acc2[3]) * float(sc8[5]) * (1.0f / 16.0f))
                - float(dh[1]) * (
                    sumy[0] * float(sc8[2]) + sumy[1] * float(sc8[3]) +
                    sumy[2] * float(sc8[6]) + sumy[3] * float(sc8[7]));

            q1 += p.row_stride / 2u;
            sc += p.row_stride / 2u;
            dh += p.row_stride / 2u;
        }

        y4 += 4u * 256u;
        blk += 4u * 144u;
    }

    #pragma unroll
    for (uint row = 0; row < 2u; ++row) {
        const float s = simd_sum(sumf[row]);
        if (lane == 0u) Y[first_row + row] = s;
    }
}

// ---- Q4_K prefill TensorOps GEMM (64 rows x 128 tokens, BK=128) -----------

struct MuseGemmParams {
    uint M;
    uint N;
    uint K;
    uint row_stride;
};

kernel void muse_gemm_tensor_q4k(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MuseGemmParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint m0 = tg.x * 64u;
    const uint n0 = tg.y * 128u;
    threadgroup half sa[4 * 64 * 40];
    const uint nblocks = p.K >> 8;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        128, 64, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 128), strides_t{1, (int)p.K});
    auto tB0 = metal::tensor(sa, extents_t(32, 64), strides_t{1, 40});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    const uint n_rem = min(128u, p.N - n0);
    const uint m_rem = min(64u, p.M - m0);
    const uint row = tid & 63u;
    const uint pair = tid >> 6u;
    const uint m = m0 + row;

    for (uint blk = 0; blk < nblocks; ++blk) {
        const device uchar* block = W + (size_t)m * p.row_stride + (size_t)blk * 144u;
        const float d = (m < p.M) ? float(*(const device half*)block) : 0.0f;
        const float dmin = (m < p.M) ? float(*(const device half*)(block + 2u)) : 0.0f;
        const device uchar* scales = block + 4u;
        #pragma unroll
        for (uint phase = 0; phase < 2u; ++phase) {
            const uint sub0 = phase * 4u + pair * 2u;
            const uint sub1 = sub0 + 1u;
            const uint slot0 = pair * 2u;
            const uint slot1 = slot0 + 1u;
            threadgroup half* s0 = sa + (size_t)slot0 * (64u * 40u) + row * 40u;
            threadgroup half* s1 = sa + (size_t)slot1 * (64u * 40u) + row * 40u;
            if (m < p.M) {
                uint sc0, mn0, sc1, mn1;
                muse_q4k_scale_min(scales, sub0, sc0, mn0);
                muse_q4k_scale_min(scales, sub1, sc1, mn1);
                const float sd0 = d * float(sc0);
                const float sm0 = dmin * float(mn0);
                const float sd1 = d * float(sc1);
                const float sm1 = dmin * float(mn1);
                const device uchar* qrow = block + 16u + (phase * 2u + pair) * 32u;
                const uint4 w0 = *(const device uint4*)qrow;
                const uint4 w1 = *(const device uint4*)(qrow + 16u);
                const uint words[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
                #pragma unroll
                for (uint wi = 0; wi < 8u; ++wi) {
                    const uint qw = words[wi];
                    const uint b0 = qw & 0xFFu;
                    const uint b1 = (qw >> 8) & 0xFFu;
                    const uint b2 = (qw >> 16) & 0xFFu;
                    const uint b3 = qw >> 24;
                    const uint i = wi << 2u;
                    *(threadgroup half4*)(s0 + i) = half4(
                        half(sd0 * float(b0 & 0xFu) - sm0),
                        half(sd0 * float(b1 & 0xFu) - sm0),
                        half(sd0 * float(b2 & 0xFu) - sm0),
                        half(sd0 * float(b3 & 0xFu) - sm0));
                    *(threadgroup half4*)(s1 + i) = half4(
                        half(sd1 * float(b0 >> 4) - sm1),
                        half(sd1 * float(b1 >> 4) - sm1),
                        half(sd1 * float(b2 >> 4) - sm1),
                        half(sd1 * float(b3 >> 4) - sm1));
                }
            } else {
                #pragma unroll
                for (uint i = 0; i < 32u; ++i) {
                    s0[i] = half(0.0f);
                    s1[i] = half(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                const uint koff = blk * 256u + phase * 128u + j * 32u;
                auto tAv = metal::tensor((device half*)(X + (size_t)n0 * p.K + koff),
                                         extents_t(32, n_rem), strides_t{1, (int)p.K});
                auto tBv = metal::tensor(sa + (size_t)j * (64u * 40u),
                                         extents_t(32, 64), strides_t{1, 40});
                op.run(tAv, tBv, ct_c);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device float* yp = Y + (size_t)n0 * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}

// Up to 16 tokens: 32 rows per threadgroup, blocks split across the four
// simdgroups. Each simdgroup decodes and multiplies its own blocks, so it only
// synchronises with itself until the partial sums are added at the end.
kernel void muse_gemm_q4k_skinny(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MuseGemmParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tg.x * 32u;
    const uint nblocks = p.K >> 8;
    const uint n_rem = min(16u, p.N);
    const uint m_rem = min(32u, p.M - m0);
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    threadgroup half sa[4 * 2 * 32 * 40];
    threadgroup float red[4 * 16 * 32];
    threadgroup half* lo = sa + (size_t)sg * (2u * 32u * 40u);
    threadgroup half* hi = lo + 32u * 40u;
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 16), strides_t{1, (int)p.K});
    auto tB0 = metal::tensor(lo, extents_t(32, 32), strides_t{1, 40});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    const bool live = lane < m_rem;
    threadgroup half* rlo = lo + lane * 40u;
    threadgroup half* rhi = hi + lane * 40u;
    if (!live) {
        for (uint j = 0; j < 32u; ++j) { rlo[j] = 0.0h; rhi[j] = 0.0h; }
    }
    const device uchar* wrow = W + (size_t)(m0 + (live ? lane : 0u)) * p.row_stride;
    for (uint b = sg; b < nblocks; b += 4u) {
        const device uchar* block = wrow + (size_t)b * 144u;
        const uint4 hdr = *(const device uint4*)block;
        const float2 dd = float2(as_type<half2>(hdr.x));
        // hdr.y, hdr.z, hdr.w hold the 12 bytes of 6-bit scales and mins.
        const uint4 sc_lo = (uint4(hdr.y) >> uint4(0u, 8u, 16u, 24u)) & 63u;
        const uint4 mn_lo = (uint4(hdr.z) >> uint4(0u, 8u, 16u, 24u)) & 63u;
        const uint4 tail = (uint4(hdr.w) >> uint4(0u, 8u, 16u, 24u)) & 255u;
        const uint4 sc_hi = (tail & 15u) | (((uint4(hdr.y) >> uint4(6u, 14u, 22u, 30u)) & 3u) << 4u);
        const uint4 mn_hi = (tail >> 4u) | (((uint4(hdr.z) >> uint4(6u, 14u, 22u, 30u)) & 3u) << 4u);
        #pragma unroll
        for (uint q = 0; q < 4u; ++q) {
            if (live) {
                const uint4 sc = q < 2u ? sc_lo : sc_hi;
                const uint4 mn = q < 2u ? mn_lo : mn_hi;
                const uint j = (q & 1u) * 2u;
                const float2 sd = dd.x * float2(sc[j], sc[j + 1u]);
                const float2 sm = dd.y * float2(mn[j], mn[j + 1u]);
                const device uint4* qp = (const device uint4*)(block + 16u + q * 32u);
                const uint4 w[2] = { qp[0], qp[1] };
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) {
                    const uint4 by = (uint4(w[i >> 2u][i & 3u]) >> uint4(0u, 8u, 16u, 24u)) & 255u;
                    *(threadgroup half4*)(rlo + i * 4u) = half4(sd.x * float4(by & 15u) - sm.x);
                    *(threadgroup half4*)(rhi + i * 4u) = half4(sd.y * float4(by >> 4u) - sm.y);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const device half* xp = X + (size_t)b * 256u + q * 64u;
            auto tAl = metal::tensor((device half*)xp, extents_t(32, n_rem), strides_t{1, (int)p.K});
            auto tAh = metal::tensor((device half*)(xp + 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
            auto tBl = metal::tensor(lo, extents_t(32, 32), strides_t{1, 40});
            auto tBh = metal::tensor(hi, extents_t(32, 32), strides_t{1, 40});
            op.run(tAl, tBl, ct_c);
            op.run(tAh, tBh, ct_c);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup float* red_sg = red + (size_t)sg * (16u * 32u);
    for (uint i = 0; i < ct_c.get_capacity(); ++i) {
        if (ct_c.is_valid_element(i)) {
            auto idx = ct_c.get_multidimensional_index(i);
            red_sg[idx[1] * 32u + idx[0]] = ct_c[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_rem * 32u; i += 128u) {
        const uint m = i & 31u;
        if (m < m_rem) {
            Y[(size_t)(i >> 5u) * p.M + m0 + m] = red[i] + red[512u + i] + red[1024u + i] + red[1536u + i];
        }
    }
}

// ---- embeddings -----------------------------------------------------------

struct MuseEmbedParams { uint n_embd; uint row_stride; uint pad0; uint pad1; };
struct MuseEmbedBatchParams { uint n_embd; uint row_stride; uint nt; uint pad; };

kernel void muse_embed_q4k(
    device const uchar* W [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant MuseEmbedParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n_embd) return;
    const uint blk = gid >> 8u;
    const uint kk = gid & 255u;
    out[gid] = muse_q4k_dq(W + (size_t)blk * 144u, kk);
}

kernel void muse_embed_q4k_batch(
    device const uchar* W [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MuseEmbedBatchParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = p.nt * p.n_embd;
    if (gid >= total) return;
    const uint t = gid / p.n_embd;
    const uint d = gid - t * p.n_embd;
    const uint tok = ids[t];
    const device uchar* row = W + (size_t)tok * p.row_stride;
    out[gid] = muse_q4k_dq(row + (size_t)(d >> 8u) * 144u, d & 255u);
}

// ---- RMSNorm / elementwise -------------------------------------------------

struct MuseNormParams { uint n; float eps; uint has_weight; uint pad; };

kernel void muse_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MuseNormParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device float* xr = x + (size_t)tg * n;
    device float* yr = y + (size_t)tg * n;
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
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
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += 256u) {
        float v = xr[i] * inv;
        if (p.has_weight != 0u) v *= w[i];
        yr[i] = v;
    }
}

kernel void muse_rmsnorm_add(
    device const float* src [[buffer(0)]],
    device float* x [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant MuseNormParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device float* sr = src + (size_t)tg * n;
    device float* xr = x + (size_t)tg * n;
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        const float v = sr[i];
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
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += 256u) {
        float v = sr[i] * inv;
        if (p.has_weight != 0u) v *= w[i];
        xr[i] += v;
    }
}

struct MuseElemParams { uint n; uint pad0; uint pad1; uint pad2; };

kernel void muse_f32_to_half(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant MuseElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint base = gid * 4u;
    if (base + 3u < p.n) {
        const float4 v = ((const device float4*)src)[gid];
        ((device half4*)dst)[gid] = half4(half(v.x), half(v.y), half(v.z), half(v.w));
    } else if (base < p.n) {
        for (uint j = 0; base + j < p.n; ++j) dst[base + j] = half(src[base + j]);
    }
}

kernel void muse_swiglu(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MuseElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    const float x = g[gid];
    out[gid] = (x / (1.0f + exp(-x))) * u[gid];
}

kernel void muse_swiglu_h(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant MuseElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    const float x = g[gid];
    out[gid] = half((x / (1.0f + exp(-x))) * u[gid]);
}

// ---- QK norm + RoPE (adjacent pairs, NORM layout) + gate sigmoid ----------

struct MuseQPrepParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint pos;
    float freq_base;
    float eps;
    uint rope_dim;
    uint is_swa;
    uint cache_slots;
    uint pad;
};

kernel void muse_q_prep(
    device const float* q_in [[buffer(0)]],
    device const float* wq [[buffer(1)]],
    device const float* gate_in [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    device float* gate_out [[buffer(4)]],
    constant MuseQPrepParams& p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint hd = p.hd;
    const uint h = tg;
    const device float* in = q_in + (size_t)h * hd;
    device float* out = q_out + (size_t)h * hd;
    threadgroup float tmp[256];
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        const float v = in[i];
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
    const float inv = rsqrt(red[0] / float(hd) + p.eps);
    for (uint i = tid; i < hd; i += 256u) {
        tmp[i] = in[i] * inv * wq[i];
        const float gv = gate_in[(size_t)h * hd + i];
        gate_out[(size_t)h * hd + i] = 1.0f / (1.0f + exp(-gv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.is_swa != 0u) {
        if (tid < p.rope_dim / 2u) {
            const uint i = tid;
            const float theta = float(p.pos) * powr(p.freq_base, -2.0f * float(i) / float(p.rope_dim));
            const float c = cos(theta);
            const float s = sin(theta);
            const float x0 = tmp[2u * i];
            const float x1 = tmp[2u * i + 1u];
            out[2u * i] = x0 * c - x1 * s;
            out[2u * i + 1u] = x0 * s + x1 * c;
        }
        for (uint i = tid; i < hd; i += 256u) {
            if (i >= p.rope_dim) out[i] = tmp[i];
        }
    } else {
        for (uint i = tid; i < hd; i += 256u) out[i] = tmp[i];
    }
}

kernel void muse_k_store(
    device const float* k_in [[buffer(0)]],
    device const float* wk [[buffer(1)]],
    device half* kcache [[buffer(2)]],
    constant MuseQPrepParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint hd = p.hd;
    const uint h = tg;
    const device float* in = k_in + (size_t)h * hd;
    threadgroup float tmp[256];
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        const float v = in[i];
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
    const float inv = rsqrt(red[0] / float(hd) + p.eps);
    for (uint i = tid; i < hd; i += 256u) tmp[i] = in[i] * inv * wk[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint slot = p.pos % p.cache_slots;
    device half* out = kcache + ((size_t)h * p.cache_slots + slot) * hd;
    if (p.is_swa != 0u) {
        if (tid < p.rope_dim / 2u) {
            const uint i = tid;
            const float theta = float(p.pos) * powr(p.freq_base, -2.0f * float(i) / float(p.rope_dim));
            const float c = cos(theta);
            const float s = sin(theta);
            const float x0 = tmp[2u * i];
            const float x1 = tmp[2u * i + 1u];
            out[2u * i] = half(x0 * c - x1 * s);
            out[2u * i + 1u] = half(x0 * s + x1 * c);
        }
        for (uint i = tid; i < hd; i += 256u) {
            if (i >= p.rope_dim) out[i] = half(tmp[i]);
        }
    } else {
        for (uint i = tid; i < hd; i += 256u) out[i] = half(tmp[i]);
    }
}

struct MuseVStoreParams { uint hd; uint pos; uint cache_slots; uint pad; };

kernel void muse_v_store(
    device const float* v_in [[buffer(0)]],
    device half* vcache [[buffer(1)]],
    constant MuseVStoreParams& p [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid >= p.hd) return;
    const uint slot = p.pos % p.cache_slots;
    vcache[((size_t)tg * p.cache_slots + slot) * p.hd + tid] =
        half(v_in[(size_t)tg * p.hd + tid]);
}

// Batched Q/K/V prep for prefill chunks.

struct MuseQPrepBatchParams {
    uint n_head;
    uint hd;
    uint base_pos;
    float freq_base;
    float eps;
    uint rope_dim;
    uint is_swa;
    uint pad;
};

kernel void muse_q_prep_batch(
    device const float* q_in [[buffer(0)]],
    device const float* wq [[buffer(1)]],
    device const float* gate_in [[buffer(2)]],
    device half* q_out [[buffer(3)]],
    device float* gate_out [[buffer(4)]],
    constant MuseQPrepBatchParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint ti = tg.y;
    const uint hd = p.hd;
    const uint pos = p.base_pos + ti;
    const uint qdim = p.n_head * hd;
    const device float* in = q_in + (size_t)ti * qdim + (size_t)h * hd;
    device half* out = q_out + (size_t)ti * qdim + (size_t)h * hd;
    device float* gout = gate_out + (size_t)ti * qdim + (size_t)h * hd;
    threadgroup float tmp[256];
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        const float v = in[i];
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
    const float inv = rsqrt(red[0] / float(hd) + p.eps);
    for (uint i = tid; i < hd; i += 256u) {
        tmp[i] = in[i] * inv * wq[i];
        const float gv = gate_in[(size_t)ti * qdim + (size_t)h * hd + i];
        gout[i] = 1.0f / (1.0f + exp(-gv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.is_swa != 0u) {
        if (tid < p.rope_dim / 2u) {
            const uint i = tid;
            const float theta = float(pos) * powr(p.freq_base, -2.0f * float(i) / float(p.rope_dim));
            const float c = cos(theta);
            const float s = sin(theta);
            const float x0 = tmp[2u * i];
            const float x1 = tmp[2u * i + 1u];
            out[2u * i] = half(x0 * c - x1 * s);
            out[2u * i + 1u] = half(x0 * s + x1 * c);
        }
        for (uint i = tid; i < hd; i += 256u) {
            if (i >= p.rope_dim) out[i] = half(tmp[i]);
        }
    } else {
        for (uint i = tid; i < hd; i += 256u) out[i] = half(tmp[i]);
    }
}

struct MuseKStoreBatchParams {
    uint n_kv;
    uint hd;
    uint base_pos;
    uint cache_slots;
    float freq_base;
    float eps;
    uint rope_dim;
    uint is_swa;
};

kernel void muse_k_store_batch(
    device const float* k_in [[buffer(0)]],
    device const float* wk [[buffer(1)]],
    device half* kcache [[buffer(2)]],
    constant MuseKStoreBatchParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint ti = tg.y;
    const uint hd = p.hd;
    const uint pos = p.base_pos + ti;
    const uint kdim = p.n_kv * hd;
    const device float* in = k_in + (size_t)ti * kdim + (size_t)h * hd;
    threadgroup float tmp[256];
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        const float v = in[i];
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
    const float inv = rsqrt(red[0] / float(hd) + p.eps);
    for (uint i = tid; i < hd; i += 256u) tmp[i] = in[i] * inv * wk[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint slot = pos % p.cache_slots;
    device half* out = kcache + ((size_t)h * p.cache_slots + slot) * hd;
    if (p.is_swa != 0u) {
        if (tid < p.rope_dim / 2u) {
            const uint i = tid;
            const float theta = float(pos) * powr(p.freq_base, -2.0f * float(i) / float(p.rope_dim));
            const float c = cos(theta);
            const float s = sin(theta);
            const float x0 = tmp[2u * i];
            const float x1 = tmp[2u * i + 1u];
            out[2u * i] = half(x0 * c - x1 * s);
            out[2u * i + 1u] = half(x0 * s + x1 * c);
        }
        for (uint i = tid; i < hd; i += 256u) {
            if (i >= p.rope_dim) out[i] = half(tmp[i]);
        }
    } else {
        for (uint i = tid; i < hd; i += 256u) out[i] = half(tmp[i]);
    }
}

struct MuseVStoreBatchParams { uint n_kv; uint hd; uint base_pos; uint cache_slots; };

kernel void muse_v_store_batch(
    device const float* v_in [[buffer(0)]],
    device half* vcache [[buffer(1)]],
    constant MuseVStoreBatchParams& p [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint ti = tg.y;
    if (h >= p.n_kv || tid >= p.hd) return;
    const uint pos = p.base_pos + ti;
    const uint slot = pos % p.cache_slots;
    vcache[((size_t)h * p.cache_slots + slot) * p.hd + tid] =
        half(v_in[((size_t)ti * p.n_kv + h) * p.hd + tid]);
}

// ---- decode attention (gated GQA, SWA window, hd=128) ----------------------

struct MuseAttnParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint pos;
    uint cache_slots;
    uint window;
    float scale;
    uint pad;
};

kernel void muse_attention(
    device const float* q [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const half* kcache [[buffer(2)]],
    device const half* vcache [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant MuseAttnParams& p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tg;
    const uint hd = p.hd;
    const uint kvh = h / (p.n_head / p.n_kv);
    const uint dbase = lane * 4u;
    const device float* qr = q + (size_t)h * hd;
    const device float* gr = gate + (size_t)h * hd;
    const device half* kr = kcache + (size_t)kvh * p.cache_slots * hd;
    const device half* vr = vcache + (size_t)kvh * p.cache_slots * hd;
    float qreg[4];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) qreg[i] = qr[dbase + i];
    float acc[4];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) acc[i] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const uint n_kv = p.pos + 1u;
    const uint start = (p.window > 0u && n_kv > p.window) ? (n_kv - p.window) : 0u;
    for (uint j = start; j < n_kv; ++j) {
        const uint slot = j % p.cache_slots;
        const device half* kj = kr + (size_t)slot * hd + dbase;
        const float4 k0 = float4(*(const device half4*)kj);
        float dot = qreg[0] * k0.x + qreg[1] * k0.y + qreg[2] * k0.z + qreg[3] * k0.w;
        dot = simd_sum(dot) * p.scale;
        const device half* vj = vr + (size_t)slot * hd + dbase;
        const float4 v0 = float4(*(const device half4*)vj);
        if (dot > m) {
            const float a = exp(m - dot);
            l = l * a + 1.0f;
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) acc[i] *= a;
            m = dot;
            acc[0] += v0.x; acc[1] += v0.y; acc[2] += v0.z; acc[3] += v0.w;
        } else {
            const float w = exp(dot - m);
            l += w;
            acc[0] += w * v0.x; acc[1] += w * v0.y; acc[2] += w * v0.z; acc[3] += w * v0.w;
        }
    }
    const float inv = 1.0f / l;
    device float* orow = out + (size_t)h * hd + dbase;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) orow[i] = acc[i] * inv * gr[dbase + i];
}

// ---- prefill fused online-softmax attention (hd=128, gated, SWA) ----------

struct MuseFlashParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint N;
    uint cache_slots;
    uint base_pos;
    uint scale_bits;
    uint window;
};

kernel void muse_attn_flash(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device const float* G [[buffer(3)]],
    device half* Oh [[buffer(4)]],
    constant MuseFlashParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint qt = tg.y;
    const uint q0 = qt * 32u;
    const uint hd = p.hd;
    const uint group = p.n_head / p.n_kv;
    const uint kvh = h / group;
    const float scale = as_type<float>(p.scale_bits);
    const uint last_key = p.base_pos + min(q0 + 31u, p.N - 1u);
    const uint start_min = (p.window > 0u && p.base_pos + q0 + 1u > p.window)
        ? (p.base_pos + q0 + 1u - p.window) : 0u;
    const uint kstart = (start_min >> 6u) << 6u;

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, static_cast<int>(metal::dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroups<8>> op_qk;
    auto tQ = metal::tensor((device half*)(Q + (size_t)q0 * p.n_head * hd + (size_t)h * hd),
        extents_t((int)hd, 32), strides_t{1, (int)(p.n_head * hd)});

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 64, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroups<8>> op_pv;

    threadgroup float S[32 * 64];
    threadgroup half P[32 * 64];
    threadgroup float tg_m[32];
    threadgroup float tg_l[32];
    threadgroup float tg_alpha[32];

    auto tP = metal::tensor(P, extents_t(64, 32), strides_t{1, 64});
    auto tVd = metal::tensor((device half*)(V + (size_t)kvh * p.cache_slots * hd),
        extents_t(64, 64), strides_t{1, (int)hd});
    auto O0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVd), float>();
    auto O1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVd), float>();
    for (uint i = 0; i < O0.get_capacity(); ++i) {
        O0[i] = 0.0f; O1[i] = 0.0f;
    }
    if (tid < 32u) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tid >> 3u;
    const uint sub = tid & 7u;
    const uint kbase = sub * 8u;
    const uint qpos = q0 + row;
    const uint causal_end = p.base_pos + qpos;
    const uint wstart = (p.window > 0u && causal_end + 1u > p.window)
        ? (causal_end + 1u - p.window) : 0u;

    for (uint k0 = kstart; k0 <= last_key; k0 += 64u) {
        const uint kslot = k0 % p.cache_slots;
        auto tK = metal::tensor((device half*)(K + (size_t)kvh * p.cache_slots * hd + (size_t)kslot * hd),
            extents_t((int)hd, 64), strides_t{1, (int)hd});
        auto ct_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        for (uint i = 0; i < ct_s.get_capacity(); ++i) ct_s[i] = 0.0f;
        op_qk.run(tQ, tK, ct_s);
        for (uint i = 0; i < ct_s.get_capacity(); ++i) {
            if (ct_s.is_valid_element(i)) {
                auto ix = ct_s.get_multidimensional_index(i);
                S[ix[1] * 64u + ix[0]] = ct_s[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[8];
        float lmax = -INFINITY;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const uint kk = kbase + i;
            const uint kglob = k0 + kk;
            const bool valid = (qpos < p.N) && (kglob <= causal_end) && (kglob >= wstart);
            const float v = valid ? (S[row * 64u + kk] * scale) : -INFINITY;
            sc[i] = v;
            lmax = max(lmax, v);
        }
        lmax = max(lmax, simd_shuffle_xor(lmax, 1));
        lmax = max(lmax, simd_shuffle_xor(lmax, 2));
        lmax = max(lmax, simd_shuffle_xor(lmax, 4));
        const float m_old = tg_m[row];
        float new_m = max(m_old, lmax);
        float alpha = 1.0f;
        if (lmax == -INFINITY) {
            new_m = m_old;
        } else if (m_old == -INFINITY) {
            alpha = 0.0f;
        } else {
            alpha = exp(m_old - new_m);
        }
        float lsum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const uint kk = kbase + i;
            float e = 0.0f;
            if (sc[i] != -INFINITY) e = exp(sc[i] - new_m);
            const half ph = half(e);
            P[row * 64u + kk] = ph;
            lsum += float(ph);
        }
        lsum += simd_shuffle_xor(lsum, 1);
        lsum += simd_shuffle_xor(lsum, 2);
        lsum += simd_shuffle_xor(lsum, 4);
        if (sub == 0u) {
            tg_m[row] = new_m;
            tg_l[row] = tg_l[row] * alpha + lsum;
            tg_alpha[row] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < O0.get_capacity(); ++i) {
            if (O0.is_valid_element(i)) {
                auto ix = O0.get_multidimensional_index(i);
                const float a = tg_alpha[ix[1]];
                O0[i] *= a; O1[i] *= a;
            }
        }
        const uint k_rem = min(64u, p.base_pos + p.N - k0);
        const uint vslot = k0 % p.cache_slots;
        auto tV0 = metal::tensor((device half*)(V + (size_t)kvh * p.cache_slots * hd + (size_t)vslot * hd),
            extents_t(64, (int)k_rem), strides_t{1, (int)hd});
        auto tV1 = metal::tensor((device half*)(V + (size_t)kvh * p.cache_slots * hd + (size_t)vslot * hd + 64u),
            extents_t(64, (int)k_rem), strides_t{1, (int)hd});
        op_pv.run(tP, tV0, O0);
        op_pv.run(tP, tV1, O1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #define MUSE_FLASH_STORE(O, DOFF) \
        for (uint i = 0; i < (O).get_capacity(); ++i) { \
            if ((O).is_valid_element(i)) { \
                auto ix = (O).get_multidimensional_index(i); \
                const uint r = ix[1]; \
                const uint qp = q0 + r; \
                if (qp < p.N) { \
                    const size_t off = ((size_t)qp * p.n_head + h) * hd + (DOFF) + ix[0]; \
                    Oh[off] = half((O)[i] / tg_l[r] * G[off]); \
                } \
            } \
        }
    MUSE_FLASH_STORE(O0, 0u)
    MUSE_FLASH_STORE(O1, 64u)
    #undef MUSE_FLASH_STORE
}

// ---- logits post-processing + argmax --------------------------------------

struct MuseLogitParams { uint n; float scale; float softcap; uint pad; };

kernel void muse_logit_post(
    device float* logits [[buffer(0)]],
    constant MuseLogitParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    const float v = logits[gid] * p.scale;
    logits[gid] = p.softcap * tanh(v / p.softcap);
}

struct MuseArgmaxParams { uint n; uint n_part; uint pad0; uint pad1; };

kernel void muse_argmax_partial(
    device const float* logits [[buffer(0)]],
    device float* vals [[buffer(1)]],
    device uint* idxs [[buffer(2)]],
    constant MuseArgmaxParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    float best = -INFINITY;
    uint bi = 0u;
    for (uint i = tg * 256u + tid; i < p.n; i += p.n_part * 256u) {
        const float v = logits[i];
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    threadgroup float rv[8];
    threadgroup uint ri[8];
    float sv = best;
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_down(sv, off);
        const uint oi = simd_shuffle_down(bi, off);
        if (ov > sv || (ov == sv && oi < bi)) { sv = ov; bi = oi; }
    }
    if (lane == 0u) { rv[sg] = sv; ri[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = rv[0]; uint bix = ri[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (rv[s] > bv || (rv[s] == bv && ri[s] < bix)) { bv = rv[s]; bix = ri[s]; }
        }
        vals[tg] = bv;
        idxs[tg] = bix;
    }
}

kernel void muse_argmax_final(
    device const float* vals [[buffer(0)]],
    device const uint* idxs [[buffer(1)]],
    device uint* out [[buffer(2)]],
    constant MuseArgmaxParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid == 0u) {
        float bv = vals[0]; uint bi = idxs[0];
        for (uint s = 1u; s < p.n_part; ++s) {
            if (vals[s] > bv || (vals[s] == bv && idxs[s] < bi)) { bv = vals[s]; bi = idxs[s]; }
        }
        out[0] = bi;
    }
}

// ---- target feature taps + batched argmax for speculative verify -----------

struct MuseTapCopyParams { uint n_embd; uint n_taps; uint tap_slot; uint pad; };

kernel void muse_tap_copy(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant MuseTapCopyParams& p [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint row = tg.x;
    const size_t so = (size_t)row * p.n_embd;
    const size_t doff = ((size_t)row * p.n_taps + p.tap_slot) * p.n_embd;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        dst[doff + d] = src[so + d];
    }
}

kernel void muse_argmax_rows(
    device const float* logits [[buffer(0)]],
    device uint* out [[buffer(1)]],
    constant MuseArgmaxParams& p [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint row = tg.x;
    const device float* s = logits + (size_t)row * p.n;
    float best = -INFINITY;
    uint bi = 0u;
    for (uint i = tid; i < p.n; i += 1024u) {
        const float v = s[i];
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    threadgroup float bv[1024];
    threadgroup uint bid[1024];
    bv[tid] = best;
    bid[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 512u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            if (bv[tid + stride] > bv[tid] || (bv[tid + stride] == bv[tid] && bid[tid + stride] < bid[tid])) {
                bv[tid] = bv[tid + stride];
                bid[tid] = bid[tid + stride];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out[row] = bid[0];
}
