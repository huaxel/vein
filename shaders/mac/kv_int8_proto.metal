// E28 prototype: GQA-grouped INT8 KV decode attention with bf16/fp16 queries
// (Splash-style), plus a matched FP16 KV baseline and an optional Q4 KV variant.
//
// Standalone prototype compiled at runtime by tools/kv_int8_bench.m with
// -DHD=..., -DGQA_R=..., -DHSG=..., -DBLK=..., -DQBF16=0|1, -DKV_GRP=...
// Intentionally not part of the production shader set.
//
// Work decomposition: one threadgroup owns a (KV head, split-K part) and has
// NSG = GQA_R / HSG simdgroups. Each simdgroup owns HSG query heads that share
// the KV head; all simdgroups sweep the same K/V rows so every KV head's query
// heads are processed in one pass and KV stays hot in L1/L2. Keeping HSG small
// keeps per-thread accumulator registers low enough for high occupancy.
//
// INT8 KV: symmetric per-(token, KV head, KV_GRP-coord group) scale, signed
// byte per coord. The K scale folds into the per-group partial dot; the V scale
// folds into the softmax weight, so the inner loops only convert int8 -> float.
// Q4 KV: same group layout, 4-bit two's complement nibbles, scale maxabs/7.
// FP16 KV: half K/V with the same work decomposition and reducer for a fair
// baseline.
//
// Coordinate ownership per lane: coord = g * 128 + lane * 4, g in [0, HD/128),
// so vector loads across the 32 lanes are contiguous and coalesced.

#include <metal_stdlib>
using namespace metal;

#ifndef HD
#define HD 256
#endif
#ifndef GQA_R
#define GQA_R 8
#endif
#ifndef HSG
#define HSG 2
#endif
#ifndef BLK
#define BLK 4
#endif
#ifndef QBF16
#define QBF16 0
#endif
#ifndef KV_GRP
#define KV_GRP 8
#endif
#ifndef SMEM_HALF
#define SMEM_HALF 0
#endif

#define NG (HD / 128)
#define NSG (GQA_R / HSG)
#define NGRP (HD / KV_GRP)
#define LPG (KV_GRP / 4)
#define GPR (128 / KV_GRP)

#if QBF16
typedef bfloat qtype;
typedef bfloat4 qtype4;
#else
typedef half qtype;
typedef half4 qtype4;
#endif

struct KvInt8Params {
    uint n_q;
    uint n_kv;
    uint n_prefix;
    uint cap;
    uint chunk;
    uint nparts;
    float scale_log2e;
    float pad;
};

struct KvQuantParams {
    uint n_rows;
};

// ---- group helpers --------------------------------------------------------

static inline float group_max_lanes(float m) {
#if KV_GRP >= 8
    m = max(m, simd_shuffle_xor(m, 1u));
#endif
#if KV_GRP >= 16
    m = max(m, simd_shuffle_xor(m, 2u));
#endif
#if KV_GRP >= 32
    m = max(m, simd_shuffle_xor(m, 4u));
#endif
    return m;
}

static inline float group_min_lanes(float m) {
#if KV_GRP >= 8
    m = min(m, simd_shuffle_xor(m, 1u));
#endif
#if KV_GRP >= 16
    m = min(m, simd_shuffle_xor(m, 2u));
#endif
#if KV_GRP >= 32
    m = min(m, simd_shuffle_xor(m, 4u));
#endif
    return m;
}

static inline uint scale_index(uint row, uint g, uint lane) {
    return row * NGRP + g * GPR + lane / LPG;
}

// ---- quantizers (outside the decode hot path) -----------------------------

static inline uchar quant_affine(float v, float inv, float minv) {
    return (uchar)clamp(rint((v - minv) * inv), 0.0f, 255.0f);
}

kernel void kv_int8_quant(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device uchar* k_q [[buffer(2)]],
    device half* k_scale [[buffer(3)]],
    device half* k_min [[buffer(4)]],
    device uchar* v_q [[buffer(5)]],
    device half* v_scale [[buffer(6)]],
    device half* v_min [[buffer(7)]],
    constant KvQuantParams& p [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const uint row = tg.x;
    if (row >= p.n_rows) return;

    float4 kx[NG];
    float4 vx[NG];
    const ulong base = (ulong)row * HD;
    float klmin[NG], klmax[NG], vlmin[NG], vlmax[NG];
    #pragma unroll
    for (uint g = 0u; g < NG; ++g) {
        const uint coord = g * 128u + lane * 4u;
        kx[g] = *(device const float4*)(k_in + base + coord);
        vx[g] = *(device const float4*)(v_in + base + coord);
        float kmn = min(min(kx[g].x, kx[g].y), min(kx[g].z, kx[g].w));
        float kmx = max(max(kx[g].x, kx[g].y), max(kx[g].z, kx[g].w));
        float vmn = min(min(vx[g].x, vx[g].y), min(vx[g].z, vx[g].w));
        float vmx = max(max(vx[g].x, vx[g].y), max(vx[g].z, vx[g].w));
        klmin[g] = group_min_lanes(kmn);
        klmax[g] = group_max_lanes(kmx);
        vlmin[g] = group_min_lanes(vmn);
        vlmax[g] = group_max_lanes(vmx);
    }
    #pragma unroll
    for (uint g = 0u; g < NG; ++g) {
        const half ksh = half(max(klmax[g] - klmin[g], 1e-4f) / 255.0f);
        const half vsh = half(max(vlmax[g] - vlmin[g], 1e-4f) / 255.0f);
        const half kmh = half(klmin[g]);
        const half vmh = half(vlmin[g]);
        const float ks = max(float(ksh), 1e-12f);
        const float vs = max(float(vsh), 1e-12f);
        const float kmn = float(kmh);
        const float vmn = float(vmh);
        if ((lane % LPG) == 0u) {
            const uint si = scale_index(row, g, lane);
            k_scale[si] = ksh;
            v_scale[si] = vsh;
            k_min[si] = kmh;
            v_min[si] = vmh;
        }
        const float kinv = 1.0f / ks;
        const float vinv = 1.0f / vs;
        const uint coord = g * 128u + lane * 4u;
        uchar4 kq;
        kq.x = quant_affine(kx[g].x, kinv, kmn);
        kq.y = quant_affine(kx[g].y, kinv, kmn);
        kq.z = quant_affine(kx[g].z, kinv, kmn);
        kq.w = quant_affine(kx[g].w, kinv, kmn);
        uchar4 vq;
        vq.x = quant_affine(vx[g].x, vinv, vmn);
        vq.y = quant_affine(vx[g].y, vinv, vmn);
        vq.z = quant_affine(vx[g].z, vinv, vmn);
        vq.w = quant_affine(vx[g].w, vinv, vmn);
        *(device uchar4*)(k_q + base + coord) = kq;
        *(device uchar4*)(v_q + base + coord) = vq;
    }
}

static inline char4 quant4_char4(float4 v, float inv) {
    char4 q;
    q.x = (char)clamp(rint(v.x * inv), -7.0f, 7.0f);
    q.y = (char)clamp(rint(v.y * inv), -7.0f, 7.0f);
    q.z = (char)clamp(rint(v.z * inv), -7.0f, 7.0f);
    q.w = (char)clamp(rint(v.w * inv), -7.0f, 7.0f);
    return q;
}

kernel void kv_q4_quant(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device uchar* k_q [[buffer(2)]],
    device half* k_scale [[buffer(3)]],
    device uchar* v_q [[buffer(4)]],
    device half* v_scale [[buffer(5)]],
    constant KvQuantParams& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const uint row = tg.x;
    if (row >= p.n_rows) return;

    float4 kx[NG];
    float4 vx[NG];
    const ulong base = (ulong)row * HD;
    const ulong rowbytes = HD / 2ul;
    float klmax[NG], vlmax[NG];
    #pragma unroll
    for (uint g = 0u; g < NG; ++g) {
        const uint coord = g * 128u + lane * 4u;
        kx[g] = *(device const float4*)(k_in + base + coord);
        vx[g] = *(device const float4*)(v_in + base + coord);
        float km = max(max(fabs(kx[g].x), fabs(kx[g].y)),
                       max(fabs(kx[g].z), fabs(kx[g].w)));
        float vm = max(max(fabs(vx[g].x), fabs(vx[g].y)),
                       max(fabs(vx[g].z), fabs(vx[g].w)));
        klmax[g] = group_max_lanes(km);
        vlmax[g] = group_max_lanes(vm);
    }
    #pragma unroll
    for (uint g = 0u; g < NG; ++g) {
        const half ksh = half(max(klmax[g], 1e-8f) / 7.0f);
        const half vsh = half(max(vlmax[g], 1e-8f) / 7.0f);
        if ((lane % LPG) == 0u) {
            k_scale[scale_index(row, g, lane)] = ksh;
            v_scale[scale_index(row, g, lane)] = vsh;
        }
        const float kinv = 1.0f / max(float(ksh), 1e-12f);
        const float vinv = 1.0f / max(float(vsh), 1e-12f);
        const char4 kq = quant4_char4(kx[g], kinv);
        const char4 vq = quant4_char4(vx[g], vinv);
        const uint boff = g * 64u + lane * 2u;
        const ulong bbase = (ulong)row * rowbytes + boff;
        k_q[bbase + 0ul] = (uchar)((kq.x & 0xF) | ((kq.y & 0xF) << 4u));
        k_q[bbase + 1ul] = (uchar)((kq.z & 0xF) | ((kq.w & 0xF) << 4u));
        v_q[bbase + 0ul] = (uchar)((vq.x & 0xF) | ((vq.y & 0xF) << 4u));
        v_q[bbase + 1ul] = (uchar)((vq.z & 0xF) | ((vq.w & 0xF) << 4u));
    }
}

// ---- decode attention -----------------------------------------------------

static inline float4 unpack_q4_byte(uchar b) {
    int x = (int)(b & 0xFu); if (x >= 8) x -= 16;
    int y = (int)(b >> 4u);  if (y >= 8) y -= 16;
    return float4((float)x, (float)y, 0.0f, 0.0f);
}

static inline float4 unpack_q4_pair(uchar b0, uchar b1) {
    const float4 a = unpack_q4_byte(b0);
    const float4 b = unpack_q4_byte(b1);
    return float4(a.x, a.y, b.x, b.y);
}

// INT8 KV, GQA-grouped. Grid (nparts, n_kv, 1), TG (32*NSG, 1, 1).
// Affine per-group INT8 (scale + zero point); each threadgroup cooperatively
// unpacks BLK K/V rows into shared float once (scales/zero points baked in)
// and all simdgroups reuse that shared tile across their query heads.
kernel void kv_int8_attn(
    device const qtype* q [[buffer(0)]],
    device const uchar* k_q [[buffer(1)]],
    device const half* k_scale [[buffer(2)]],
    device const half* k_min [[buffer(3)]],
    device const uchar* v_q [[buffer(4)]],
    device const half* v_scale [[buffer(5)]],
    device const half* v_min [[buffer(6)]],
    device float* opart [[buffer(7)]],
    device float* mlpart [[buffer(8)]],
    constant KvInt8Params& p [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint kvh = tg.y;
    const uint part = tg.x;
    const uint nparts = p.nparts;
    const uint t0 = part * p.chunk;
    const uint t1 = min(p.n_prefix, t0 + p.chunk);
    const uint h0 = sg * HSG;

    const ulong pbase = ((ulong)kvh * nparts + part) * GQA_R;
    if (t0 >= t1) {
        if (lane == 0u && sg == 0u) {
            #pragma unroll
            for (uint h = 0u; h < GQA_R; ++h) {
                mlpart[(pbase + h) * 2ul + 0ul] = -1e30f;
                mlpart[(pbase + h) * 2ul + 1ul] = 0.0f;
            }
        }
        return;
    }

#if SMEM_HALF
    threadgroup half ksh[BLK][HD];
    threadgroup half vsh[BLK][HD];
#else
    threadgroup float ksh[BLK][HD];
    threadgroup float vsh[BLK][HD];
#endif

    qtype4 qv[HSG][NG];
    #pragma unroll
    for (uint hi = 0u; hi < HSG; ++hi) {
        const uint qoff = (kvh * GQA_R + h0 + hi) * HD;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g)
            qv[hi][g] = *(device const qtype4*)(q + qoff + g * 128u + lane * 4u);
    }

    float m[HSG];
    float l[HSG];
    float4 o[HSG][NG];
    #pragma unroll
    for (uint hi = 0u; hi < HSG; ++hi) {
        m[hi] = -1e30f;
        l[hi] = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) o[hi][g] = float4(0.0f);
    }

    const ulong kvbase = (ulong)kvh * p.cap;
    const uint tid = sg * 32u + lane;
    const uint nthreads = 32u * NSG;

    uint t = t0;
    for (; t + BLK <= t1; t += BLK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid * 4u; idx < HD; idx += nthreads * 4u) {
            const uint g = idx / 128u;
            const uint grp = (idx % 128u) / KV_GRP;
            #pragma unroll
            for (uint j = 0u; j < BLK; ++j) {
                const uint row = (uint)(kvbase + t + j);
                const ulong roff = (ulong)row * HD;
                const uint si = row * NGRP + g * GPR + grp;
                const float ks = float(k_scale[si]) * p.scale_log2e;
                const float vs = float(v_scale[si]);
                const float koff = float(k_min[si]) * p.scale_log2e;
                const float voff = float(v_min[si]);
                const uchar4 kc = *(device const uchar4*)(k_q + roff + idx);
                const uchar4 vc = *(device const uchar4*)(v_q + roff + idx);
                const float4 kf = float4((float)kc.x, (float)kc.y,
                                         (float)kc.z, (float)kc.w) * ks + koff;
                const float4 vf = float4((float)vc.x, (float)vc.y,
                                         (float)vc.z, (float)vc.w) * vs + voff;
#if SMEM_HALF
                *(threadgroup half4*)(&ksh[j][idx]) = half4(kf);
                *(threadgroup half4*)(&vsh[j][idx]) = half4(vf);
#else
                *(threadgroup float4*)(&ksh[j][idx]) = kf;
                *(threadgroup float4*)(&vsh[j][idx]) = vf;
#endif
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s[HSG][BLK];
        #pragma unroll
        for (uint j = 0u; j < BLK; ++j) {
            float acc[HSG];
            #pragma unroll
            for (uint hi = 0u; hi < HSG; ++hi) acc[hi] = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g) {
#if SMEM_HALF
                const float4 kf = float4(*(threadgroup const half4*)(&ksh[j][g * 128u + lane * 4u]));
#else
                const float4 kf = *(threadgroup const float4*)(&ksh[j][g * 128u + lane * 4u]);
#endif
                #pragma unroll
                for (uint hi = 0u; hi < HSG; ++hi)
                    acc[hi] += dot(float4(qv[hi][g]), kf);
            }
            #pragma unroll
            for (uint hi = 0u; hi < HSG; ++hi)
                s[hi][j] = simd_sum(acc[hi]);
        }

        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) {
            float bm = -1e30f;
            #pragma unroll
            for (uint j = 0u; j < BLK; ++j) bm = max(bm, s[hi][j]);
            const float nm = max(m[hi], bm);
            const float a = exp2(m[hi] - nm);
            l[hi] *= a;
            m[hi] = nm;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g) o[hi][g] *= a;
        }

        #pragma unroll
        for (uint j = 0u; j < BLK; ++j) {
            float4 vf[NG];
            #pragma unroll
            for (uint g = 0u; g < NG; ++g) {
#if SMEM_HALF
                vf[g] = float4(*(threadgroup const half4*)(&vsh[j][g * 128u + lane * 4u]));
#else
                vf[g] = *(threadgroup const float4*)(&vsh[j][g * 128u + lane * 4u]);
#endif
            }
            #pragma unroll
            for (uint hi = 0u; hi < HSG; ++hi) {
                const float w = exp2(s[hi][j] - m[hi]);
                l[hi] += w;
                #pragma unroll
                for (uint g = 0u; g < NG; ++g)
                    o[hi][g] = fma(float4(w), vf[g], o[hi][g]);
            }
        }
    }

    for (; t < t1; ++t) {
        const uint row = (uint)(kvbase + t);
        const ulong roff = (ulong)row * HD;
        float acc[HSG];
        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) acc[hi] = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) {
            const uint si = scale_index(row, g, lane);
            const float ks = float(k_scale[si]) * p.scale_log2e;
            const float koff = float(k_min[si]) * p.scale_log2e;
            const uchar4 kch = *(device const uchar4*)(k_q + roff + g * 128u + lane * 4u);
            const float4 kf = float4((float)kch.x, (float)kch.y,
                                     (float)kch.z, (float)kch.w) * ks + koff;
            #pragma unroll
            for (uint hi = 0u; hi < HSG; ++hi)
                acc[hi] += dot(float4(qv[hi][g]), kf);
        }
        float s[HSG];
        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) s[hi] = simd_sum(acc[hi]);
        float4 vf[NG];
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) {
            const uint si = scale_index(row, g, lane);
            const float vs = float(v_scale[si]);
            const float voff = float(v_min[si]);
            const uchar4 vch = *(device const uchar4*)(v_q + roff + g * 128u + lane * 4u);
            vf[g] = float4((float)vch.x, (float)vch.y,
                           (float)vch.z, (float)vch.w) * vs + voff;
        }
        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) {
            const float nm = max(m[hi], s[hi]);
            const float a = exp2(m[hi] - nm);
            const float w = exp2(s[hi] - nm);
            l[hi] = l[hi] * a + w;
            m[hi] = nm;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g)
                o[hi][g] = fma(float4(w), vf[g], o[hi][g] * a);
        }
    }

    #pragma unroll
    for (uint hi = 0u; hi < HSG; ++hi) {
        const ulong ooff = (pbase + h0 + hi) * HD;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g)
            *(device float4*)(opart + ooff + g * 128u + lane * 4u) = o[hi][g];
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) {
            mlpart[(pbase + h0 + hi) * 2ul + 0ul] = m[hi];
            mlpart[(pbase + h0 + hi) * 2ul + 1ul] = l[hi];
        }
    }
}

// Q4 KV, GQA-grouped (same layout and reducer as INT8).
kernel void kv_q4_attn(
    device const qtype* q [[buffer(0)]],
    device const uchar* k_q [[buffer(1)]],
    device const half* k_scale [[buffer(2)]],
    device const uchar* v_q [[buffer(3)]],
    device const half* v_scale [[buffer(4)]],
    device float* opart [[buffer(5)]],
    device float* mlpart [[buffer(6)]],
    constant KvInt8Params& p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint kvh = tg.y;
    const uint part = tg.x;
    const uint nparts = p.nparts;
    const uint t0 = part * p.chunk;
    const uint t1 = min(p.n_prefix, t0 + p.chunk);
    const uint h0 = sg * HSG;

    const ulong pbase = ((ulong)kvh * nparts + part) * GQA_R;
    if (t0 >= t1) {
        if (lane == 0u && sg == 0u) {
            #pragma unroll
            for (uint h = 0u; h < GQA_R; ++h) {
                mlpart[(pbase + h) * 2ul + 0ul] = -1e30f;
                mlpart[(pbase + h) * 2ul + 1ul] = 0.0f;
            }
        }
        return;
    }

    qtype4 qv[HSG][NG];
    #pragma unroll
    for (uint hi = 0u; hi < HSG; ++hi) {
        const uint qoff = (kvh * GQA_R + h0 + hi) * HD;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g)
            qv[hi][g] = *(device const qtype4*)(q + qoff + g * 128u + lane * 4u);
    }

    float m[HSG];
    float l[HSG];
    float4 o[HSG][NG];
    #pragma unroll
    for (uint hi = 0u; hi < HSG; ++hi) {
        m[hi] = -1e30f;
        l[hi] = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) o[hi][g] = float4(0.0f);
    }

    const ulong kvbase = (ulong)kvh * p.cap;
    const ulong rowbytes = HD / 2ul;

    uint t = t0;
    for (; t + BLK <= t1; t += BLK) {
        float s[HSG][BLK];
        #pragma unroll
        for (uint j = 0u; j < BLK; ++j) {
            const uint row = (uint)(kvbase + t + j);
            const ulong roff = (ulong)row * rowbytes;
            float acc[HSG];
            #pragma unroll
            for (uint hi = 0u; hi < HSG; ++hi) acc[hi] = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g) {
                const float ks = float(k_scale[scale_index(row, g, lane)]) * p.scale_log2e;
                const uint boff = g * 64u + lane * 2u;
                const float4 kf = unpack_q4_pair(k_q[roff + boff + 0u],
                                                 k_q[roff + boff + 1u]);
                #pragma unroll
                for (uint hi = 0u; hi < HSG; ++hi)
                    acc[hi] += dot(float4(qv[hi][g]), kf) * ks;
            }
            #pragma unroll
            for (uint hi = 0u; hi < HSG; ++hi)
                s[hi][j] = simd_sum(acc[hi]);
        }

        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) {
            float bm = -1e30f;
            #pragma unroll
            for (uint j = 0u; j < BLK; ++j) bm = max(bm, s[hi][j]);
            const float nm = max(m[hi], bm);
            const float a = exp2(m[hi] - nm);
            l[hi] *= a;
            m[hi] = nm;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g) o[hi][g] *= a;
        }

        #pragma unroll
        for (uint j = 0u; j < BLK; ++j) {
            const uint row = (uint)(kvbase + t + j);
            const ulong roff = (ulong)row * rowbytes;
            float vs[NG];
            float4 vf[NG];
            #pragma unroll
            for (uint g = 0u; g < NG; ++g) {
                const uint boff = g * 64u + lane * 2u;
                vs[g] = float(v_scale[scale_index(row, g, lane)]);
                vf[g] = unpack_q4_pair(v_q[roff + boff + 0u], v_q[roff + boff + 1u]);
            }
            #pragma unroll
            for (uint hi = 0u; hi < HSG; ++hi) {
                const float w = exp2(s[hi][j] - m[hi]);
                l[hi] += w;
                #pragma unroll
                for (uint g = 0u; g < NG; ++g)
                    o[hi][g] = fma(float4(w * vs[g]), vf[g], o[hi][g]);
            }
        }
    }

    for (; t < t1; ++t) {
        const uint row = (uint)(kvbase + t);
        const ulong roff = (ulong)row * rowbytes;
        float acc[HSG];
        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) acc[hi] = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) {
            const float ks = float(k_scale[scale_index(row, g, lane)]) * p.scale_log2e;
            const uint boff = g * 64u + lane * 2u;
            const float4 kf = unpack_q4_pair(k_q[roff + boff + 0u],
                                             k_q[roff + boff + 1u]);
            #pragma unroll
            for (uint hi = 0u; hi < HSG; ++hi)
                acc[hi] += dot(float4(qv[hi][g]), kf) * ks;
        }
        float s[HSG];
        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) s[hi] = simd_sum(acc[hi]);
        float vs[NG];
        float4 vf[NG];
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) {
            const uint boff = g * 64u + lane * 2u;
            vs[g] = float(v_scale[scale_index(row, g, lane)]);
            vf[g] = unpack_q4_pair(v_q[roff + boff + 0u], v_q[roff + boff + 1u]);
        }
        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) {
            const float nm = max(m[hi], s[hi]);
            const float a = exp2(m[hi] - nm);
            const float w = exp2(s[hi] - nm);
            l[hi] = l[hi] * a + w;
            m[hi] = nm;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g)
                o[hi][g] = fma(float4(w * vs[g]), vf[g], o[hi][g] * a);
        }
    }

    #pragma unroll
    for (uint hi = 0u; hi < HSG; ++hi) {
        const ulong ooff = (pbase + h0 + hi) * HD;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g)
            *(device float4*)(opart + ooff + g * 128u + lane * 4u) = o[hi][g];
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) {
            mlpart[(pbase + h0 + hi) * 2ul + 0ul] = m[hi];
            mlpart[(pbase + h0 + hi) * 2ul + 1ul] = l[hi];
        }
    }
}

// FP16 KV baseline with the same cooperative shared-tile decomposition,
// so timing isolates the KV format and unpack cost.
kernel void kv_fp16_attn(
    device const qtype* q [[buffer(0)]],
    device const half* kcache [[buffer(1)]],
    device const half* vcache [[buffer(2)]],
    device float* opart [[buffer(3)]],
    device float* mlpart [[buffer(4)]],
    constant KvInt8Params& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint kvh = tg.y;
    const uint part = tg.x;
    const uint nparts = p.nparts;
    const uint t0 = part * p.chunk;
    const uint t1 = min(p.n_prefix, t0 + p.chunk);
    const uint h0 = sg * HSG;

    const ulong pbase = ((ulong)kvh * nparts + part) * GQA_R;
    if (t0 >= t1) {
        if (lane == 0u && sg == 0u) {
            #pragma unroll
            for (uint h = 0u; h < GQA_R; ++h) {
                mlpart[(pbase + h) * 2ul + 0ul] = -1e30f;
                mlpart[(pbase + h) * 2ul + 1ul] = 0.0f;
            }
        }
        return;
    }

#if SMEM_HALF
    threadgroup half ksh[BLK][HD];
    threadgroup half vsh[BLK][HD];
#else
    threadgroup float ksh[BLK][HD];
    threadgroup float vsh[BLK][HD];
#endif

    qtype4 qv[HSG][NG];
    #pragma unroll
    for (uint hi = 0u; hi < HSG; ++hi) {
        const uint qoff = (kvh * GQA_R + h0 + hi) * HD;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g)
            qv[hi][g] = *(device const qtype4*)(q + qoff + g * 128u + lane * 4u);
    }

    float m[HSG];
    float l[HSG];
    float4 o[HSG][NG];
    #pragma unroll
    for (uint hi = 0u; hi < HSG; ++hi) {
        m[hi] = -1e30f;
        l[hi] = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) o[hi][g] = float4(0.0f);
    }

    const ulong base = (ulong)kvh * p.cap * HD;
    const uint tid = sg * 32u + lane;
    const uint nthreads = 32u * NSG;

    uint t = t0;
    for (; t + BLK <= t1; t += BLK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid * 4u; idx < HD; idx += nthreads * 4u) {
            #pragma unroll
            for (uint j = 0u; j < BLK; ++j) {
                const ulong roff = base + (ulong)(t + j) * HD + idx;
                const half4 kh = *(device const half4*)(kcache + roff);
                const half4 vh = *(device const half4*)(vcache + roff);
                const float4 kf =
                    float4((float)kh.x, (float)kh.y, (float)kh.z, (float)kh.w) * p.scale_log2e;
                const float4 vf =
                    float4((float)vh.x, (float)vh.y, (float)vh.z, (float)vh.w);
#if SMEM_HALF
                *(threadgroup half4*)(&ksh[j][idx]) = half4(kf);
                *(threadgroup half4*)(&vsh[j][idx]) = half4(vf);
#else
                *(threadgroup float4*)(&ksh[j][idx]) = kf;
                *(threadgroup float4*)(&vsh[j][idx]) = vf;
#endif
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s[HSG][BLK];
        #pragma unroll
        for (uint j = 0u; j < BLK; ++j) {
            float acc[HSG];
            #pragma unroll
            for (uint hi = 0u; hi < HSG; ++hi) acc[hi] = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g) {
#if SMEM_HALF
                const float4 kf = float4(*(threadgroup const half4*)(&ksh[j][g * 128u + lane * 4u]));
#else
                const float4 kf = *(threadgroup const float4*)(&ksh[j][g * 128u + lane * 4u]);
#endif
                #pragma unroll
                for (uint hi = 0u; hi < HSG; ++hi)
                    acc[hi] += dot(float4(qv[hi][g]), kf);
            }
            #pragma unroll
            for (uint hi = 0u; hi < HSG; ++hi)
                s[hi][j] = simd_sum(acc[hi]);
        }

        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) {
            float bm = -1e30f;
            #pragma unroll
            for (uint j = 0u; j < BLK; ++j) bm = max(bm, s[hi][j]);
            const float nm = max(m[hi], bm);
            const float a = exp2(m[hi] - nm);
            l[hi] *= a;
            m[hi] = nm;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g) o[hi][g] *= a;
        }

        #pragma unroll
        for (uint j = 0u; j < BLK; ++j) {
            float4 vf[NG];
            #pragma unroll
            for (uint g = 0u; g < NG; ++g) {
#if SMEM_HALF
                vf[g] = float4(*(threadgroup const half4*)(&vsh[j][g * 128u + lane * 4u]));
#else
                vf[g] = *(threadgroup const float4*)(&vsh[j][g * 128u + lane * 4u]);
#endif
            }
            #pragma unroll
            for (uint hi = 0u; hi < HSG; ++hi) {
                const float w = exp2(s[hi][j] - m[hi]);
                l[hi] += w;
                #pragma unroll
                for (uint g = 0u; g < NG; ++g)
                    o[hi][g] = fma(float4(w), vf[g], o[hi][g]);
            }
        }
    }

    for (; t < t1; ++t) {
        const ulong roff = base + (ulong)t * HD;
        float acc[HSG];
        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) acc[hi] = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) {
            const half4 k_h = *(device const half4*)(kcache + roff + g * 128u + lane * 4u);
            const float4 kf = float4((float)k_h.x, (float)k_h.y,
                                     (float)k_h.z, (float)k_h.w) * p.scale_log2e;
            #pragma unroll
            for (uint hi = 0u; hi < HSG; ++hi)
                acc[hi] += dot(float4(qv[hi][g]), kf);
        }
        float s[HSG];
        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) s[hi] = simd_sum(acc[hi]);
        float4 vf[NG];
        #pragma unroll
        for (uint g = 0u; g < NG; ++g) {
            const half4 v_h = *(device half4*)(vcache + roff + g * 128u + lane * 4u);
            vf[g] = float4((float)v_h.x, (float)v_h.y, (float)v_h.z, (float)v_h.w);
        }
        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) {
            const float nm = max(m[hi], s[hi]);
            const float a = exp2(m[hi] - nm);
            const float w = exp2(s[hi] - nm);
            l[hi] = l[hi] * a + w;
            m[hi] = nm;
            #pragma unroll
            for (uint g = 0u; g < NG; ++g)
                o[hi][g] = fma(float4(w), vf[g], o[hi][g] * a);
        }
    }

    #pragma unroll
    for (uint hi = 0u; hi < HSG; ++hi) {
        const ulong ooff = (pbase + h0 + hi) * HD;
        #pragma unroll
        for (uint g = 0u; g < NG; ++g)
            *(device float4*)(opart + ooff + g * 128u + lane * 4u) = o[hi][g];
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint hi = 0u; hi < HSG; ++hi) {
            mlpart[(pbase + h0 + hi) * 2ul + 0ul] = m[hi];
            mlpart[(pbase + h0 + hi) * 2ul + 1ul] = l[hi];
        }
    }
}

// Merge split-K partials with exact online LSE and normalize.
// Grid: (n_q, 1, 1), TG: (HD, 1, 1).
kernel void kv_int8_reduce(
    device const float* opart [[buffer(0)]],
    device const float* mlpart [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant KvInt8Params& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint qh = tg.x;
    const uint kvh = qh / GQA_R;
    const uint h = qh - kvh * GQA_R;
    const uint nparts = p.nparts;
    const ulong pbase = (ulong)kvh * nparts;

    float M = -1e30f;
    for (uint part = 0u; part < nparts; ++part) {
        const ulong moff = (pbase + part) * GQA_R * 2ul + h * 2ul;
        if (mlpart[moff + 1ul] > 0.0f)
            M = max(M, mlpart[moff + 0ul]);
    }
    float L = 0.0f;
    float acc = 0.0f;
    for (uint part = 0u; part < nparts; ++part) {
        const ulong moff = (pbase + part) * GQA_R * 2ul + h * 2ul;
        const float lp = mlpart[moff + 1ul];
        if (lp > 0.0f) {
            const float w = exp2(mlpart[moff + 0ul] - M);
            L += w * lp;
            const ulong ooff = ((pbase + part) * GQA_R + h) * HD + tid;
            acc += w * opart[ooff];
        }
    }
    const float inv = 1.0f / max(L, 1e-30f);
    out[qh * HD + tid] = acc * inv;
}
