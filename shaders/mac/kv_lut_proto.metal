// E44 prototype: GQA-packed 2/3-bit SRFT+Lloyd-Max LUT KV decode (Metal).
//
// Standalone prototype compiled at runtime by tools/kv_lut_bench.m with
// -DHD=..., -DR=..., -DQBITS=2|3, -DNSG=... . It is intentionally not part of
// the production shader set.
//
// Layout (per KV head, per token):
//   QBITS=2: HD/4 bytes  (4 coords per byte, lane owns NG groups of 4 coords)
//   QBITS=3: HD*3/8 bytes (12-bit group per 4 coords, tightly packed)
//   K/V scales: one half per token (K per-token RMS, V per-token RMS)
//
// Attention is split-K over prefix parts (one simdgroup per part) and reduced
// with exact online LSE. The last W tokens can be served from an exact FP16
// local window distributed across the same parts; an optional attention sink
// logit is merged in the reducer.

#include <metal_stdlib>
using namespace metal;

#ifndef HD
#define HD 128
#endif
#ifndef R
#define R 8
#endif
#ifndef QBITS
#define QBITS 2
#endif
#ifndef NSG
#define NSG 4
#endif
#ifndef LUT_MODE
#define LUT_MODE 1
#endif
#ifndef BLK
#define BLK 8
#endif

#define NG (HD / 128)
#define ROW_BYTES (NG * (QBITS == 2 ? 32 : 48))

struct KvLutParams {
    uint n_q;
    uint n_kv;
    uint n_prefix;
    uint cap;
    uint chunk;
    uint nparts;
    uint n_window;
    uint has_sink;
    float scale_log2e;
    float pad;
};

struct KvQuantParams {
    uint n_rows;
};

constant half kC2[4] = {
    half(-1.5104176085f), half(-0.4527800346f),
    half(0.4527800346f), half(1.5104176085f)
};

constant half kC3[8] = {
    half(-2.1519457045f), half(-1.3439092785f),
    half(-0.7560052812f), half(-0.2450941789f),
    half(0.2450941789f), half(0.7560052812f),
    half(1.3439092785f), half(2.1519457045f)
};

static inline uchar q2(float v) {
    uchar c = (v >= -0.9815988216f) ? 1u : 0u;
    c += (v >= 0.0f) ? 1u : 0u;
    c += (v >= 0.9815988216f) ? 1u : 0u;
    return c;
}

static inline uchar q3(float v) {
    uchar c = 0u;
    c += (v >= -1.7479274915f) ? 1u : 0u;
    c += (v >= -1.0499572799f) ? 1u : 0u;
    c += (v >= -0.5005497301f) ? 1u : 0u;
    c += (v >= 0.0f) ? 1u : 0u;
    c += (v >= 0.5005497301f) ? 1u : 0u;
    c += (v >= 1.0499572799f) ? 1u : 0u;
    c += (v >= 1.7479274915f) ? 1u : 0u;
    return c;
}

static inline uchar quant_code(float v) {
#if QBITS == 2
    return q2(v);
#else
    return q3(v);
#endif
}

static inline void store_group(device uchar* row_codes, uint gg, ushort code) {
#if QBITS == 2
    row_codes[gg] = code;
#else
    const uint bitoff = gg * 12u;
    const uint byteoff = bitoff >> 3;
    const uint shift = bitoff & 7u;
    if (shift == 0u) {
        row_codes[byteoff] = code & 0xFFu;
        row_codes[byteoff + 1u] = (code >> 8u) & 0x0Fu;
    } else {
        row_codes[byteoff] = (row_codes[byteoff] & 0x0Fu) | ((code & 0x0Fu) << 4u);
        row_codes[byteoff + 1u] = (code >> 4u) & 0xFFu;
    }
#endif
}

// One row (token) per threadgroup of 32 lanes. Each lane owns NG groups of 4
// coords. K and V each get a per-token RMS scale.
kernel void kv_lut_quant(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device uchar* k_codes [[buffer(2)]],
    device half* k_scale [[buffer(3)]],
    device uchar* v_codes [[buffer(4)]],
    device half* v_scale [[buffer(5)]],
    constant KvQuantParams& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const uint row = tg.x;
    if (row >= p.n_rows) return;

    const uint coord_base = row * HD + lane * 4u * NG;
    device uchar* krow = k_codes + (ulong)row * ROW_BYTES;
    device uchar* vrow = v_codes + (ulong)row * ROW_BYTES;

    float kx[4 * NG];
    float vx[4 * NG];
    float ksq = 0.0f, vsq = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u * NG; ++i) {
        kx[i] = k_in[coord_base + i];
        vx[i] = v_in[coord_base + i];
        ksq += kx[i] * kx[i];
        vsq += vx[i] * vx[i];
    }
    const float k_rms = sqrt(simd_sum(ksq) * (1.0f / float(HD)) + 1e-12f);
    const float v_rms = sqrt(simd_sum(vsq) * (1.0f / float(HD)) + 1e-12f);
    const half k_sh = half(k_rms);
    const half v_sh = half(v_rms);
    if (lane == 0u) {
        k_scale[row] = k_sh;
        v_scale[row] = v_sh;
    }
    const float inv_k = 1.0f / max(float(k_sh), 1e-12f);
    const float inv_v = 1.0f / max(float(v_sh), 1e-12f);

    ushort kc[NG];
    ushort vc[NG];
    #pragma unroll
    for (uint g = 0u; g < NG; ++g) {
        ushort kb = 0u, vb = 0u;
        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            const uchar qk = quant_code(kx[g * 4u + t] * inv_k);
            const uchar qv = quant_code(vx[g * 4u + t] * inv_v);
#if QBITS == 2
            kb |= (ushort)(qk << (2u * t));
            vb |= (ushort)(qv << (2u * t));
#else
            kb |= (ushort)(qk << (3u * t));
            vb |= (ushort)(qv << (3u * t));
#endif
        }
        kc[g] = kb;
        vc[g] = vb;
    }

    const uint gg0 = lane * NG;
#if QBITS == 2
    #pragma unroll
    for (uint g = 0u; g < NG; ++g) {
        krow[gg0 + g] = uchar(kc[g]);
        vrow[gg0 + g] = uchar(vc[g]);
    }
#else
    // 12-bit groups straddle byte boundaries between lanes: stage and let lane 0
    // pack sequentially. Quantization is outside the decode hot path.
    threadgroup ushort kstage[32 * NG];
    threadgroup ushort vstage[32 * NG];
    #pragma unroll
    for (uint g = 0u; g < NG; ++g) {
        kstage[gg0 + g] = kc[g];
        vstage[gg0 + g] = vc[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        const uint nbytes = 48u * NG;
        for (uint b = 0u; b < nbytes; ++b) {
            krow[b] = 0u;
            vrow[b] = 0u;
        }
        for (uint gg = 0u; gg < 32u * NG; ++gg) {
            store_group(krow, gg, kstage[gg]);
            store_group(vrow, gg, vstage[gg]);
        }
    }
#endif
}

static inline half4 decode_k2(threadgroup const half4* lut, device const uchar* row, uint gg) {
#if LUT_MODE
    return lut[row[gg]];
#else
    const uchar b = row[gg];
    return half4(kC2[b & 3u], kC2[(b >> 2u) & 3u],
                 kC2[(b >> 4u) & 3u], kC2[(b >> 6u) & 3u]);
#endif
}

static inline half4 decode_k3(threadgroup const half2* lut, device const uchar* row, uint gg) {
    const uint bitoff = gg * 12u;
    const uint byteoff = bitoff >> 3;
    const uint shift = bitoff & 7u;
    const ushort raw = ushort(row[byteoff]) | (ushort(row[byteoff + 1u]) << 8);
    const uint code = (uint(raw) >> shift) & 0xFFFu;
#if LUT_MODE
    const half2 lo = lut[code & 63u];
    const half2 hi = lut[code >> 6u];
    return half4(lo.x, lo.y, hi.x, hi.y);
#else
    return half4(kC3[code & 7u], kC3[(code >> 3u) & 7u],
                 kC3[(code >> 6u) & 7u], kC3[(code >> 9u) & 7u]);
#endif
}

// Split-K quantized attention. Grid: (n_tgs * NSG, n_kv, 1), TG: (32 * NSG,1,1).
// Each simdgroup processes one part of one KV head, serving all R query heads
// in that GQA group from one LUT decode per token.
kernel void kv_lut_attn(
    device const half* q [[buffer(0)]],
    device const uchar* k_codes [[buffer(1)]],
    device const half* k_scale [[buffer(2)]],
    device const uchar* v_codes [[buffer(3)]],
    device const half* v_scale [[buffer(4)]],
    device const half* k_win [[buffer(5)]],
    device const half* v_win [[buffer(6)]],
    device float* opart [[buffer(7)]],
    device float* mlpart [[buffer(8)]],
    constant KvLutParams& p [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
#if QBITS == 2
    threadgroup half4 lut2[256];
#else
    threadgroup half2 lut3[64];
#endif
    const uint nthr = 32u * NSG;
    for (uint idx = tid; idx < (QBITS == 2 ? 256u : 64u); idx += nthr) {
#if QBITS == 2
        lut2[idx] = half4(kC2[idx & 3u], kC2[(idx >> 2u) & 3u],
                          kC2[(idx >> 4u) & 3u], kC2[(idx >> 6u) & 3u]);
#else
        lut3[idx] = half2(kC3[idx & 7u], kC3[(idx >> 3u) & 7u]);
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kvh = tg.y;
    const uint part = tg.x * NSG + sg;
    const uint nparts = p.nparts;
    const uint t0 = part * p.chunk;
    const uint t1 = min(p.n_prefix, t0 + p.chunk);

    half4 qv[R][NG];
    #pragma unroll
    for (uint h = 0u; h < R; ++h) {
        const uint qoff = (kvh * R + h) * HD + lane * 4u * NG;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) {
            const half4 qh = *(device const half4*)(q + qoff + g * 4u);
            qv[h][g] = half4(float(qh.x) * p.scale_log2e,
                             float(qh.y) * p.scale_log2e,
                             float(qh.z) * p.scale_log2e,
                             float(qh.w) * p.scale_log2e);
        }
    }

    float m[R];
    float l[R];
    float4 o[R][NG];
    #pragma unroll
    for (uint h = 0u; h < R; ++h) {
        m[h] = -1e30f;
        l[h] = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) o[h][g] = float4(0.0f);
    }

    const device uchar* kbase = k_codes + (ulong)kvh * p.cap * ROW_BYTES;
    const device uchar* vbase = v_codes + (ulong)kvh * p.cap * ROW_BYTES;
    const device half* ksb = k_scale + (ulong)kvh * p.cap;
    const device half* vsb = v_scale + (ulong)kvh * p.cap;

    uint t = t0;
    for (; t + BLK <= t1; t += BLK) {
        half4 kv[BLK][NG];
        half4 vv[BLK][NG];
        float ks[BLK];
        float vs[BLK];
        #pragma unroll
        for (uint j = 0u; j < BLK; ++j) {
            const uint tok = t + j;
            const device uchar* kr = kbase + (ulong)tok * ROW_BYTES;
            const device uchar* vr = vbase + (ulong)tok * ROW_BYTES;
            ks[j] = float(ksb[tok]);
            vs[j] = float(vsb[tok]);
            #pragma unroll
            for (uint g = 0u; g < NG; ++g) {
                const uint gg = lane * NG + g;
#if QBITS == 2
                kv[j][g] = decode_k2(lut2, kr, gg);
                vv[j][g] = decode_k2(lut2, vr, gg);
#else
                kv[j][g] = decode_k3(lut3, kr, gg);
                vv[j][g] = decode_k3(lut3, vr, gg);
#endif
            }
        }
        #pragma unroll
        for (uint h = 0u; h < R; ++h) {
            float s[BLK];
            float bm = -1e30f;
            #pragma unroll
            for (uint j = 0u; j < BLK; ++j) {
                float acc = 0.0f;
                #pragma unroll
                for (uint g = 0u; g < NG; ++g)
                    acc += float(dot(qv[h][g], kv[j][g]));
                s[j] = simd_sum(acc) * ks[j];
                bm = max(bm, s[j]);
            }
            const float nm = max(m[h], bm);
            const float a = exp2(m[h] - nm);
            l[h] *= a;
            m[h] = nm;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g) o[h][g] *= a;
            #pragma unroll
            for (uint j = 0u; j < BLK; ++j) {
                const float w = exp2(s[j] - m[h]);
                l[h] += w;
                const float wv = w * vs[j];
                #pragma unroll
                for (uint g = 0u; g < NG; ++g)
                    o[h][g] = fma(float4(wv), float4(vv[j][g]), o[h][g]);
            }
        }
    }
    for (; t < t1; ++t) {
        half4 kv[NG];
        half4 vv[NG];
        const device uchar* kr = kbase + (ulong)t * ROW_BYTES;
        const device uchar* vr = vbase + (ulong)t * ROW_BYTES;
        const float ks = float(ksb[t]);
        const float vs = float(vsb[t]);
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) {
            const uint gg = lane * NG + g;
#if QBITS == 2
            kv[g] = decode_k2(lut2, kr, gg);
            vv[g] = decode_k2(lut2, vr, gg);
#else
            kv[g] = decode_k3(lut3, kr, gg);
            vv[g] = decode_k3(lut3, vr, gg);
#endif
        }
        #pragma unroll
        for (uint h = 0u; h < R; ++h) {
            float acc = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g)
                acc += float(dot(qv[h][g], kv[g]));
            const float s = simd_sum(acc) * ks;
            const float nm = max(m[h], s);
            const float a = exp2(m[h] - nm);
            const float w = exp2(s - nm);
            l[h] = l[h] * a + w;
            m[h] = nm;
            const float wv = w * vs;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g)
                o[h][g] = fma(float4(wv), float4(vv[g]), o[h][g] * a);
        }
    }

    // Exact FP16 local window, distributed across parts so the reducer merges
    // it with the quantized prefix via online LSE.
    if (p.n_window > 0u) {
        const uint wchunk = (p.n_window + nparts - 1u) / nparts;
        const uint w0 = part * wchunk;
        const uint w1 = min(p.n_window, w0 + wchunk);
        const device half* kw = k_win + (ulong)kvh * p.n_window * HD;
        const device half* vw = v_win + (ulong)kvh * p.n_window * HD;
        for (uint wt = w0; wt < w1; ++wt) {
            half4 kv[NG];
            half4 vv[NG];
            const uint off = wt * HD + lane * 4u * NG;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g) {
                kv[g] = *(device const half4*)(kw + off + g * 4u);
                vv[g] = *(device const half4*)(vw + off + g * 4u);
            }
            #pragma unroll
            for (uint h = 0u; h < R; ++h) {
                float acc = 0.0f;
                #pragma unroll
                for (uint g = 0u; g < NG; ++g)
                    acc += float(dot(qv[h][g], kv[g]));
                const float s = simd_sum(acc);
                const float nm = max(m[h], s);
                const float a = exp2(m[h] - nm);
                const float w = exp2(s - nm);
                l[h] = l[h] * a + w;
                m[h] = nm;
                #pragma unroll
                for (uint g = 0u; g < NG; ++g)
                    o[h][g] = fma(float4(w), float4(vv[g]), o[h][g] * a);
            }
        }
    }

    const ulong pbase = ((ulong)kvh * nparts + part) * R;
    #pragma unroll
    for (uint h = 0u; h < R; ++h) {
        const ulong ooff = (pbase + h) * HD + lane * 4u * NG;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) {
            const float4 ov = o[h][g];
            opart[ooff + g * 4u + 0u] = ov.x;
            opart[ooff + g * 4u + 1u] = ov.y;
            opart[ooff + g * 4u + 2u] = ov.z;
            opart[ooff + g * 4u + 3u] = ov.w;
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint h = 0u; h < R; ++h) {
            const ulong moff = (pbase + h) * 2ul;
            mlpart[moff + 0ul] = m[h];
            mlpart[moff + 1ul] = l[h];
        }
    }
}

// FP16 KV baseline with the same GQA packing, split-K partition, block-8
// online rescaling and reducer, so timing isolates the KV format/unpack.
kernel void kv_fp16_attn(
    device const half* q [[buffer(0)]],
    device const half* kcache [[buffer(1)]],
    device const half* vcache [[buffer(2)]],
    device float* opart [[buffer(3)]],
    device float* mlpart [[buffer(4)]],
    constant KvLutParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint kvh = tg.y;
    const uint part = tg.x * NSG + sg;
    const uint nparts = p.nparts;
    const uint t0 = part * p.chunk;
    const uint t1 = min(p.n_prefix, t0 + p.chunk);

    half4 qv[R][NG];
    #pragma unroll
    for (uint h = 0u; h < R; ++h) {
        const uint qoff = (kvh * R + h) * HD + lane * 4u * NG;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) {
            const half4 qh = *(device const half4*)(q + qoff + g * 4u);
            qv[h][g] = half4(float(qh.x) * p.scale_log2e,
                             float(qh.y) * p.scale_log2e,
                             float(qh.z) * p.scale_log2e,
                             float(qh.w) * p.scale_log2e);
        }
    }

    float m[R];
    float l[R];
    float4 o[R][NG];
    #pragma unroll
    for (uint h = 0u; h < R; ++h) {
        m[h] = -1e30f;
        l[h] = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) o[h][g] = float4(0.0f);
    }

    const device half* kbase = kcache + (ulong)kvh * p.cap * HD;
    const device half* vbase = vcache + (ulong)kvh * p.cap * HD;

    uint t = t0;
    for (; t + BLK <= t1; t += BLK) {
        half4 kv[BLK][NG];
        half4 vv[BLK][NG];
        #pragma unroll
        for (uint j = 0u; j < BLK; ++j) {
            const uint off = (t + j) * HD + lane * 4u * NG;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g) {
                kv[j][g] = *(device const half4*)(kbase + off + g * 4u);
                vv[j][g] = *(device const half4*)(vbase + off + g * 4u);
            }
        }
        #pragma unroll
        for (uint h = 0u; h < R; ++h) {
            float s[BLK];
            float bm = -1e30f;
            #pragma unroll
            for (uint j = 0u; j < BLK; ++j) {
                float acc = 0.0f;
                #pragma unroll
                for (uint g = 0u; g < NG; ++g)
                    acc += float(dot(qv[h][g], kv[j][g]));
                s[j] = simd_sum(acc);
                bm = max(bm, s[j]);
            }
            const float nm = max(m[h], bm);
            const float a = exp2(m[h] - nm);
            l[h] *= a;
            m[h] = nm;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g) o[h][g] *= a;
            #pragma unroll
            for (uint j = 0u; j < BLK; ++j) {
                const float w = exp2(s[j] - m[h]);
                l[h] += w;
                #pragma unroll
                for (uint g = 0u; g < NG; ++g)
                    o[h][g] = fma(float4(w), float4(vv[j][g]), o[h][g]);
            }
        }
    }
    for (; t < t1; ++t) {
        half4 kv[NG];
        half4 vv[NG];
        const uint off = t * HD + lane * 4u * NG;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) {
            kv[g] = *(device const half4*)(kbase + off + g * 4u);
            vv[g] = *(device const half4*)(vbase + off + g * 4u);
        }
        #pragma unroll
        for (uint h = 0u; h < R; ++h) {
            float acc = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g)
                acc += float(dot(qv[h][g], kv[g]));
            const float s = simd_sum(acc);
            const float nm = max(m[h], s);
            const float a = exp2(m[h] - nm);
            const float w = exp2(s - nm);
            l[h] = l[h] * a + w;
            m[h] = nm;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g)
                o[h][g] = fma(float4(w), float4(vv[g]), o[h][g] * a);
        }
    }

    const ulong pbase = ((ulong)kvh * nparts + part) * R;
    #pragma unroll
    for (uint h = 0u; h < R; ++h) {
        const ulong ooff = (pbase + h) * HD + lane * 4u * NG;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) {
            const float4 ov = o[h][g];
            opart[ooff + g * 4u + 0u] = ov.x;
            opart[ooff + g * 4u + 1u] = ov.y;
            opart[ooff + g * 4u + 2u] = ov.z;
            opart[ooff + g * 4u + 3u] = ov.w;
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint h = 0u; h < R; ++h) {
            const ulong moff = (pbase + h) * 2ul;
            mlpart[moff + 0ul] = m[h];
            mlpart[moff + 1ul] = l[h];
        }
    }
}

// Merge split-K partials with exact online LSE, optional attention sink, and
// normalize. Grid: (n_q,1,1), TG: (HD,1,1).
kernel void kv_lut_reduce(
    device const float* opart [[buffer(0)]],
    device const float* mlpart [[buffer(1)]],
    device const float* sink [[buffer(2)]],
    device float* out [[buffer(3)]],
    device float* lse [[buffer(4)]],
    constant KvLutParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint qh = tg.x;
    const uint kvh = qh / R;
    const uint h = qh - kvh * R;
    const uint nparts = p.nparts;
    const ulong pbase = (ulong)kvh * nparts;

    float M = -1e30f;
    for (uint part = 0u; part < nparts; ++part) {
        const ulong moff = (pbase + part) * R * 2ul + h * 2ul;
        if (mlpart[moff + 1ul] > 0.0f)
            M = max(M, mlpart[moff + 0ul]);
    }
    const float sink_l2 = (p.has_sink != 0u) ? sink[qh] * 1.4426950408889634f : -1e30f;
    if (sink_l2 > -1e29f) M = max(M, sink_l2);

    float L = 0.0f;
    float acc = 0.0f;
    for (uint part = 0u; part < nparts; ++part) {
        const ulong moff = (pbase + part) * R * 2ul + h * 2ul;
        const float lp = mlpart[moff + 1ul];
        if (lp > 0.0f) {
            const float w = exp2(mlpart[moff + 0ul] - M);
            L += w * lp;
            const ulong ooff = ((pbase + part) * R + h) * HD + tid;
            acc += w * opart[ooff];
        }
    }
    if (sink_l2 > -1e29f) L += exp2(sink_l2 - M);
    const float inv = 1.0f / max(L, 1e-30f);
    out[qh * HD + tid] = acc * inv;
    if (tid == 0u)
        lse[qh] = (M + log2(max(L, 1e-30f))) * 0.6931471805599453f;
}
