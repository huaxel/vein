// Muse Glimmer 1.5 30B DFlash2 drafter kernels for vein on Metal.
//
// DFlash2 draft: 5 layers, hidden 6656, FFN 19968, GQA 32Q/8KV hd=128,
// grouped dynamic 2-tap convolution (group 16), non-causal block attention
// over a 2048 window + current block, NEOX RoPE, BF16 selector projections and
// codebooks, Q4_K layer/encoder weights. Activations are f32; KV is f16.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

inline void md_q4k_scale_min(const device uchar* scales, uint j, thread uint& sc, thread uint& mn) {
    if (j < 4u) {
        sc = uint(scales[j]) & 63u;
        mn = uint(scales[j + 4u]) & 63u;
    } else {
        sc = (uint(scales[j + 4u]) & 0xFu) | ((uint(scales[j - 4u]) >> 6) << 4);
        mn = (uint(scales[j + 4u]) >> 4) | ((uint(scales[j]) >> 6) << 4);
    }
}

inline float md_q4k_dq(const device uchar* block, uint kk) {
    const uint sub = kk >> 5;
    const uint l = kk & 31u;
    const uint byte = block[16u + (sub >> 1) * 32u + l];
    const uint nib = (sub & 1u) ? (byte >> 4) : (byte & 0xFu);
    uint sc, mn;
    md_q4k_scale_min(block + 4u, sub, sc, mn);
    const float d = float(*(const device half*)block);
    const float dmin = float(*(const device half*)(block + 2u));
    return d * float(sc) * float(nib) - dmin * float(mn);
}

inline float md_bf16(ushort h) {
    return as_type<float>(uint(h) << 16);
}

// ---- Q4_K batch GEMV: Y[N,M] = X[N,K] * W^T[M,K], N <= 16, 2 rows/TG -----

struct MdGemvParams { uint M; uint K; uint row_stride; uint N; };

kernel void muse_dflash_gemv_q4k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MdGemvParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = tg * 2u;
    if (row0 >= p.M) return;
    const uint row1 = (row0 + 1u < p.M) ? (row0 + 1u) : row0;
    const device uchar* r0 = W + (size_t)row0 * p.row_stride;
    const device uchar* r1 = W + (size_t)row1 * p.row_stride;
    float acc0[16];
    float acc1[16];
    #pragma unroll
    for (uint n = 0; n < 16u; ++n) { acc0[n] = 0.0f; acc1[n] = 0.0f; }
    const uint nblocks = p.K >> 8u;
    for (uint b = 0; b < nblocks; ++b) {
        const device uchar* b0 = r0 + (size_t)b * 144u;
        const device uchar* b1 = r1 + (size_t)b * 144u;
        const float w0a = md_q4k_dq(b0, tid);
        const float w0b = md_q4k_dq(b0, tid + 128u);
        const float w1a = md_q4k_dq(b1, tid);
        const float w1b = md_q4k_dq(b1, tid + 128u);
        const size_t kbase = (size_t)b * 256u + tid;
        #pragma unroll
        for (uint n = 0; n < 16u; ++n) {
            if (n < p.N) {
                const device float* xr = X + (size_t)n * p.K;
                const float xa = xr[kbase];
                const float xb = xr[kbase + 128u];
                acc0[n] = fma(w0a, xa, fma(w0b, xb, acc0[n]));
                acc1[n] = fma(w1a, xa, fma(w1b, xb, acc1[n]));
            }
        }
    }
    threadgroup float red[4][32];
    #pragma unroll
    for (uint n = 0; n < 16u; ++n) {
        if (n < p.N) {
            const float s0 = simd_sum(acc0[n]);
            const float s1 = simd_sum(acc1[n]);
            if (lane == 0u) { red[sg][n] = s0; red[sg][16u + n] = s1; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const float v = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
        const uint n = tid & 15u;
        const uint r = tid >> 4u;
        const uint row = row0 + r;
        if (n < p.N && row < p.M) Y[(size_t)n * p.M + row] = v;
    }
}

// ---- BF16 batch GEMV: Y[N,M] = X[N,K] * W^T[M,K], N <= 16, 2 rows/TG -----

struct MdBf16Params { uint M; uint K; uint N; uint pad; };

kernel void muse_dflash_gemv_bf16(
    device const ushort* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MdBf16Params& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row0 = tg * 2u;
    if (row0 >= p.M) return;
    const uint row1 = (row0 + 1u < p.M) ? (row0 + 1u) : row0;
    const device ushort* r0 = W + (size_t)row0 * p.K;
    const device ushort* r1 = W + (size_t)row1 * p.K;
    float acc0[16];
    float acc1[16];
    #pragma unroll
    for (uint n = 0; n < 16u; ++n) { acc0[n] = 0.0f; acc1[n] = 0.0f; }
    const uint nblocks = p.K >> 8u;
    for (uint b = 0; b < nblocks; ++b) {
        const uint k0 = b * 256u + tid;
        const float w0a = md_bf16(r0[k0]);
        const float w0b = md_bf16(r0[k0 + 128u]);
        const float w1a = md_bf16(r1[k0]);
        const float w1b = md_bf16(r1[k0 + 128u]);
        #pragma unroll
        for (uint n = 0; n < 16u; ++n) {
            if (n < p.N) {
                const device float* xr = X + (size_t)n * p.K;
                const float xa = xr[k0];
                const float xb = xr[k0 + 128u];
                acc0[n] = fma(w0a, xa, fma(w0b, xb, acc0[n]));
                acc1[n] = fma(w1a, xa, fma(w1b, xb, acc1[n]));
            }
        }
    }
    threadgroup float red[4][32];
    #pragma unroll
    for (uint n = 0; n < 16u; ++n) {
        if (n < p.N) {
            const float s0 = simd_sum(acc0[n]);
            const float s1 = simd_sum(acc1[n]);
            if (lane == 0u) { red[sg][n] = s0; red[sg][16u + n] = s1; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const float v = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
        const uint n = tid & 15u;
        const uint r = tid >> 4u;
        const uint row = row0 + r;
        if (n < p.N && row < p.M) Y[(size_t)n * p.M + row] = v;
    }
}


// ---- BF16 TensorOps GEMM, 16-token tile (draft conv_proj/selector) --------

struct MdGemmParams { uint M; uint N; uint K; uint pad; };

kernel void muse_dflash_gemm_bf16_n16(
    device const ushort* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MdGemmParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint m0 = tg.x * 64u;
    const uint n0 = tg.y * 16u;
    threadgroup half sa[4 * 64 * 40];
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 16), strides_t{1, (int)p.K});
    auto tB0 = metal::tensor(sa, extents_t(32, 64), strides_t{1, 40});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    const uint n_rem = min(16u, p.N - n0);
    const uint m_rem = min(64u, p.M - m0);
    const uint row = tid & 63u;
    const uint pair = tid >> 6u;
    const uint m = m0 + row;

    for (uint kc = 0; kc < p.K; kc += 128u) {
        #pragma unroll
        for (uint s = 0; s < 2u; ++s) {
            const uint slot = pair * 2u + s;
            const uint kbase = kc + slot * 32u;
            threadgroup half* dst = sa + (size_t)slot * (64u * 40u) + row * 40u;
            if (m < p.M && kbase + 32u <= p.K) {
                const device ushort* src = W + (size_t)m * p.K + kbase;
                #pragma unroll
                for (uint i = 0; i < 32u; ++i) dst[i] = half(md_bf16(src[i]));
            } else {
                #pragma unroll
                for (uint i = 0; i < 32u; ++i) dst[i] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            const uint koff = kc + j * 32u;
            auto tAv = metal::tensor((device half*)(X + (size_t)n0 * p.K + koff),
                                     extents_t(32, n_rem), strides_t{1, (int)p.K});
            auto tBv = metal::tensor(sa + (size_t)j * (64u * 40u),
                                     extents_t(32, 64), strides_t{1, 40});
            op.run(tAv, tBv, ct_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* yp = Y + (size_t)n0 * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}

// ---- grouped dynamic 2-tap convolution ------------------------------------

struct MdConvParams { uint rows; uint H; uint group; uint side; uint dyn_stride; uint pad0; uint pad1; uint pad2; };

kernel void muse_dflash_conv(
    device const float* x [[buffer(0)]],
    device const float* dyn [[buffer(1)]],
    device const float* base [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MdConvParams& p [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    const uint total = p.rows * p.H;
    if (i >= total) return;
    const uint b = i / p.H;
    const uint c = i - b * p.H;
    const uint groups = p.H / p.group;
    const uint g = c / p.group;
    float acc = 0.0f;
    for (uint o = 0; o < 2u; ++o) {
        if (b < o) continue;
        const float k = base[p.side * 2u * p.H + o * p.H + c]
            + dyn[b * p.dyn_stride + p.side * 2u * groups + o * groups + g];
        acc = fma(k, x[(b - o) * p.H + c], acc);
    }
    out[i] = acc;
}

struct MdAddParams { uint n; uint pad0; uint pad1; uint pad2; };

kernel void muse_dflash_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MdAddParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) out[gid] = a[gid] + b[gid];
}

// ---- QK RMSNorm + NEOX RoPE + KV ring store -------------------------------

struct MdQkPostParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint N;
    uint pos0;
    uint slots;
    float freq_base;
    float eps;
};

kernel void muse_dflash_qk_post(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* qw [[buffer(2)]],
    device const float* kw [[buffer(3)]],
    device half* kcache [[buffer(4)]],
    constant MdQkPostParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint row = tg.y;
    const bool is_q = h < p.n_head;
    const uint hh = is_q ? h : (h - p.n_head);
    const uint d = tid;
    if (d >= p.hd) return;
    const uint pos = p.pos0 + row;
    device float* x;
    const device float* w;
    if (is_q) {
        x = q + ((size_t)row * p.n_head + h) * p.hd;
        w = qw;
    } else {
        x = k + ((size_t)row * p.n_kv + hh) * p.hd;
        w = kw;
    }
    threadgroup float red[4];
    threadgroup float tmp[128];
    const float val = x[d];
    float ss = simd_sum(val * val);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = red[0] + red[1] + red[2] + red[3];
    const float inv = rsqrt(tot / float(p.hd) + p.eps);
    const float v = val * inv * w[d];
    tmp[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = d & 63u;
    const float theta = float(pos) * powr(p.freq_base, -2.0f * float(i) / float(p.hd));
    const float c = cos(theta);
    const float s = sin(theta);
    float res;
    if (d < 64u) {
        res = v * c - tmp[d + 64u] * s;
    } else {
        res = v * c + tmp[d - 64u] * s;
    }
    if (is_q) {
        x[d] = res;
    } else {
        const uint slot = pos % p.slots;
        kcache[((size_t)hh * p.slots + slot) * p.hd + d] = half(res);
    }
}

struct MdVStoreParams { uint n_kv; uint hd; uint N; uint pos0; uint slots; uint pad0; uint pad1; uint pad2; };

kernel void muse_dflash_v_store(
    device const float* v [[buffer(0)]],
    device half* vcache [[buffer(1)]],
    constant MdVStoreParams& p [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint row = tg.y;
    const uint d = tid;
    if (d >= p.hd) return;
    const uint pos = p.pos0 + row;
    const uint slot = pos % p.slots;
    vcache[((size_t)h * p.slots + slot) * p.hd + d] =
        half(v[((size_t)row * p.n_kv + h) * p.hd + d]);
}

struct MdInjectParams {
    uint n_kv;
    uint hd;
    uint pos0;
    uint slots;
    float freq_base;
    float eps;
    uint pad0;
    uint pad1;
};

kernel void muse_dflash_inject_kv(
    device const float* k [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device const float* kw [[buffer(2)]],
    device half* kcache [[buffer(3)]],
    device half* vcache [[buffer(4)]],
    constant MdInjectParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint row = tg.y;
    const uint d = tid;
    if (d >= p.hd) return;
    const uint pos = p.pos0 + row;
    const device float* kp = k + ((size_t)row * p.n_kv + h) * p.hd;
    const device float* vp = v + ((size_t)row * p.n_kv + h) * p.hd;
    threadgroup float red[4];
    threadgroup float tmp[128];
    const float val = kp[d];
    float ss = simd_sum(val * val);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = red[0] + red[1] + red[2] + red[3];
    const float inv = rsqrt(tot / float(p.hd) + p.eps);
    const float kv = val * inv * kw[d];
    tmp[d] = kv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = d & 63u;
    const float theta = float(pos) * powr(p.freq_base, -2.0f * float(i) / float(p.hd));
    const float c = cos(theta);
    const float s = sin(theta);
    float res;
    if (d < 64u) {
        res = kv * c - tmp[d + 64u] * s;
    } else {
        res = kv * c + tmp[d - 64u] * s;
    }
    const uint slot = pos % p.slots;
    kcache[((size_t)h * p.slots + slot) * p.hd + d] = half(res);
    vcache[((size_t)h * p.slots + slot) * p.hd + d] = half(vp[d]);
}

// ---- non-causal draft attention over ring + block -------------------------

struct MdAttnParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint N;
    uint pos0;
    uint slots;
    uint window;
    uint scale_bits;
};

kernel void muse_dflash_attention(
    device const float* q [[buffer(0)]],
    device const half* kcache [[buffer(1)]],
    device const half* vcache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MdAttnParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tg.x;
    const uint row = tg.y;
    const uint hd = p.hd;
    const uint kvh = h / (p.n_head / p.n_kv);
    const uint dbase = lane * 4u;
    const uint pos = p.pos0 + row;
    const device float* qr = q + ((size_t)row * p.n_head + h) * hd;
    const device half* kr = kcache + (size_t)kvh * p.slots * hd;
    const device half* vr = vcache + (size_t)kvh * p.slots * hd;
    const float scale = as_type<float>(p.scale_bits);
    float qreg[4];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) qreg[i] = qr[dbase + i];
    float acc[4];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) acc[i] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const uint end = p.pos0 + p.N - 1u;
    const uint start = (p.window > 0u && pos + 1u > p.window) ? (pos + 1u - p.window) : 0u;
    for (uint j = start; j <= end; ++j) {
        const uint slot = j % p.slots;
        const device half* kj = kr + (size_t)slot * hd + dbase;
        const float4 k0 = float4(*(const device half4*)kj);
        float dot = qreg[0] * k0.x + qreg[1] * k0.y + qreg[2] * k0.z + qreg[3] * k0.w;
        dot = simd_sum(dot) * scale;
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
    device float* orow = out + ((size_t)row * p.n_head + h) * hd + dbase;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) orow[i] = acc[i] * inv;
}

// ---- top-16 logits per row ------------------------------------------------

struct MdTopkParams { uint n_vocab; uint pad0; uint pad1; uint pad2; };

kernel void muse_dflash_topk16(
    device float* logits [[buffer(0)]],
    device float* unary [[buffer(1)]],
    device uint* cand [[buffer(2)]],
    constant MdTopkParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg;
    device float* s = logits + (size_t)row * p.n_vocab;
    threadgroup float rv[8];
    threadgroup uint ri[8];
    for (uint k = 0; k < 16u; ++k) {
        float best = -INFINITY;
        uint bi = 0u;
        for (uint i = tid; i < p.n_vocab; i += 256u) {
            const float v = s[i];
            if (v > best || (v == best && i < bi)) { best = v; bi = i; }
        }
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(best, off);
            const uint oi = simd_shuffle_down(bi, off);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (lane == 0u) { rv[sg] = best; ri[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = rv[0];
            uint bix = ri[0];
            for (uint q = 1u; q < 8u; ++q) {
                if (rv[q] > bv || (rv[q] == bv && ri[q] < bix)) { bv = rv[q]; bix = ri[q]; }
            }
            unary[row * 16u + k] = bv;
            cand[row * 16u + k] = bix;
            s[bix] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
}

// ---- selector walk --------------------------------------------------------

struct MdSelectParams { uint rank; uint rows; uint anchor; uint pad; };

kernel void muse_dflash_select(
    device const float* hp [[buffer(0)]],
    device const float* unary [[buffer(1)]],
    device const uint* cand [[buffer(2)]],
    device const ushort* pred_cb [[buffer(3)]],
    device const ushort* succ_cb [[buffer(4)]],
    device uint* out_tok [[buffer(5)]],
    constant MdSelectParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float vp[256];
    threadgroup float sc[16];
    threadgroup uint prev;
    if (tid == 0u) prev = p.anchor;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < p.rows; ++i) {
        vp[tid] = md_bf16(pred_cb[(size_t)prev * 256u + tid]) * hp[i * 256u + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = sg * 2u; j < sg * 2u + 2u; ++j) {
            const uint t = cand[i * 16u + j];
            const device ushort* sr = succ_cb + (size_t)t * 256u + lane * 8u;
            const uint4 raw = *(const device uint4*)sr;
            float acc = 0.0f;
            acc = fma(md_bf16((ushort)(raw.x & 0xffffu)), vp[lane * 8u + 0u], acc);
            acc = fma(md_bf16((ushort)(raw.x >> 16u)),     vp[lane * 8u + 1u], acc);
            acc = fma(md_bf16((ushort)(raw.y & 0xffffu)), vp[lane * 8u + 2u], acc);
            acc = fma(md_bf16((ushort)(raw.y >> 16u)),     vp[lane * 8u + 3u], acc);
            acc = fma(md_bf16((ushort)(raw.z & 0xffffu)), vp[lane * 8u + 4u], acc);
            acc = fma(md_bf16((ushort)(raw.z >> 16u)),     vp[lane * 8u + 5u], acc);
            acc = fma(md_bf16((ushort)(raw.w & 0xffffu)), vp[lane * 8u + 6u], acc);
            acc = fma(md_bf16((ushort)(raw.w >> 16u)),     vp[lane * 8u + 7u], acc);
            acc = simd_sum(acc);
            if (lane == 0u) sc[j] = unary[i * 16u + j] + acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint bj = 0u;
            float bv = sc[0];
            for (uint j = 1u; j < 16u; ++j) {
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            }
            const uint chosen = cand[i * 16u + bj];
            out_tok[i] = chosen;
            prev = chosen;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
