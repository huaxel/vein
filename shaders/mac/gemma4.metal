// gemma-4-26B-A4B forward-pass kernels for vein on Metal.
//
// Activations are f32 throughout (small: 2816 floats = 11 KB, cache-resident);
// weights stay in their GGUF quantized layout and are read directly from the
// mmap'd file. All kernels take explicit byte offsets / base pointers so one
// MTLBuffer wraps the whole model file.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Overflow-safe tanh: fast-math tanh overflows to Inf/Inf = NaN for |x| > ~44.
inline float tanh_safe(float x) {
    const float ax = fabs(x);
    const float e = exp(-2.0f * ax);
    const float t = (1.0f - e) / (1.0f + e);
    return x >= 0.0f ? t : -t;
}

// ---- elementwise ----------------------------------------------------------

struct ElemParams {
    uint n;
    uint pad;
};

struct ScaleParams {
    float s;
    uint n;
};

struct SoftcapParams {
    float cap;
    uint n;
};

// ---- RMSNorm --------------------------------------------------------------
// One threadgroup of 256 threads per row. `has_weight` 0 normalizes without a
// weight vector (V norm, router input).

struct NormParams {
    uint n;
    float eps;
    uint has_weight;
    uint pad;
};

kernel void rms_norm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device float* xr = x + (size_t)tg * n;
    device float* yr = y + (size_t)tg * n;
    threadgroup float red[32];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 1024u) {
        float v = xr[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = red[lane];
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += 1024u) {
        float v = xr[i] * inv;
        if (p.has_weight != 0u) v *= w[i];
        yr[i] = v;
    }
}

// ---- RoPE (NEOX, split halves) --------------------------------------------

struct RopeParams {
    uint n_heads;
    uint head_dim;
    uint pos;
    float freq_base;
    uint has_factors;
    uint pad;
};

// ---- decode attention -----------------------------------------------------
// One threadgroup of 256 threads per Q head. Scores live in threadgroup memory
// (window <= 1024, context <= 1024 for M1).

struct AttnParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint n_kv;      // valid positions (pos + 1)
    uint window;    // 0 = full attention
    uint max_ctx;
    float scale;
    uint pad;
};

kernel void attention_decode(
    device const float* q [[buffer(0)]],
    device const half* kcache [[buffer(1)]],
    device const half* vcache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnParams& p [[buffer(4)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float scores[1024];
    threadgroup float red[8];
    const uint n_kv = p.n_kv;
    const uint start = (p.window > 0u && n_kv > p.window) ? (n_kv - p.window) : 0u;
    const uint count = n_kv - start;
    const uint group = p.n_heads / p.n_kv_heads;
    const uint kvh = h / group;
    const device float* qh = q + (size_t)h * p.head_dim;
    const device half* kh = kcache + (size_t)kvh * p.max_ctx * p.head_dim;
    const device half* vh = vcache + (size_t)kvh * p.max_ctx * p.head_dim;
    const uint hd = p.head_dim;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;
    for (uint t0 = 0u; t0 < count; t0 += 1024u) {
        const uint tile_n = min(1024u, count - t0);
        for (uint j = tid; j < tile_n; j += 256u) {
            const device half* kj = kh + (size_t)(start + t0 + j) * hd;
            float dot = 0.0f;
            if ((hd & 3u) == 0u) {
                const uint hd4 = hd >> 2;
                for (uint d4 = 0; d4 < hd4; ++d4) {
                    const float4 qv = *(const device float4*)(qh + (d4 << 2));
                    const half4 kv = *(const device half4*)(kj + (d4 << 2));
                    dot += qv.x * float(kv.x);
                    dot += qv.y * float(kv.y);
                    dot += qv.z * float(kv.z);
                    dot += qv.w * float(kv.w);
                }
            } else {
                for (uint d = 0; d < hd; ++d) dot += qh[d] * float(kj[d]);
            }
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
            uint j = 0;
            for (; j + 4u <= tile_n; j += 4u) {
                const uint base = start + t0 + j;
                const float v0 = float(vh[(size_t)(base + 0u) * hd + tid]);
                const float v1 = float(vh[(size_t)(base + 1u) * hd + tid]);
                const float v2 = float(vh[(size_t)(base + 2u) * hd + tid]);
                const float v3 = float(vh[(size_t)(base + 3u) * hd + tid]);
                a += scores[j] * v0;
                a += scores[j + 1u] * v1;
                a += scores[j + 2u] * v2;
                a += scores[j + 3u] * v3;
            }
            for (; j < tile_n; ++j) {
                a += scores[j] * float(vh[(size_t)(start + t0 + j) * hd + tid]);
            }
            acc0 = a;
        }
        if (tid + 256u < hd) {
            float a = acc1 * rescale;
            uint j = 0;
            for (; j + 4u <= tile_n; j += 4u) {
                const uint base = start + t0 + j;
                const float v0 = float(vh[(size_t)(base + 0u) * hd + tid + 256u]);
                const float v1 = float(vh[(size_t)(base + 1u) * hd + tid + 256u]);
                const float v2 = float(vh[(size_t)(base + 2u) * hd + tid + 256u]);
                const float v3 = float(vh[(size_t)(base + 3u) * hd + tid + 256u]);
                a += scores[j] * v0;
                a += scores[j + 1u] * v1;
                a += scores[j + 2u] * v2;
                a += scores[j + 3u] * v3;
            }
            for (; j < tile_n; ++j) {
                a += scores[j] * float(vh[(size_t)(start + t0 + j) * hd + tid + 256u]);
            }
            acc1 = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = 1.0f / l_run;
    device float* oh = out + (size_t)h * hd;
    if (tid < hd) oh[tid] = acc0 * inv;
    if (tid + 256u < hd) oh[tid + 256u] = acc1 * inv;
}

// Batched decode attention over per-sequence KV caches: grid = (n_head, B).
// Q is [B, n_heads * head_dim] f32; KV caches are [B][n_kv_heads][max_ctx][hd].
struct AttnSeqParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint window;
    uint max_ctx;
    float scale;
    uint seq_stride;
    uint pad;
};

kernel void attention_decode_seq(
    device const float* q [[buffer(0)]],
    device const half* kcache [[buffer(1)]],
    device const half* vcache [[buffer(2)]],
    device float* out [[buffer(3)]],
    device const uint* positions [[buffer(4)]],
    constant AttnSeqParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint seq = tg.y;
    threadgroup float scores[1024];
    threadgroup float red[8];
    const uint n_kv = positions[seq] + 1u;
    const uint start = (p.window > 0u && n_kv > p.window) ? (n_kv - p.window) : 0u;
    const uint count = n_kv - start;
    const uint group = p.n_heads / p.n_kv_heads;
    const uint kvh = h / group;
    const device float* qh = q + ((size_t)seq * p.n_heads + h) * p.head_dim;
    const device half* kh = kcache + (size_t)seq * p.seq_stride + (size_t)kvh * p.max_ctx * p.head_dim;
    const device half* vh = vcache + (size_t)seq * p.seq_stride + (size_t)kvh * p.max_ctx * p.head_dim;
    const uint hd = p.head_dim;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;
    for (uint t0 = 0u; t0 < count; t0 += 1024u) {
        const uint tile_n = min(1024u, count - t0);
        for (uint j = tid; j < tile_n; j += 256u) {
            const device half* kj = kh + (size_t)(start + t0 + j) * hd;
            float dot = 0.0f;
            if ((hd & 3u) == 0u) {
                const uint hd4 = hd >> 2;
                for (uint d4 = 0; d4 < hd4; ++d4) {
                    const float4 qv = *(const device float4*)(qh + (d4 << 2));
                    const half4 kv = *(const device half4*)(kj + (d4 << 2));
                    dot += qv.x * float(kv.x);
                    dot += qv.y * float(kv.y);
                    dot += qv.z * float(kv.z);
                    dot += qv.w * float(kv.w);
                }
            } else {
                for (uint d = 0; d < hd; ++d) dot += qh[d] * float(kj[d]);
            }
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
            uint j = 0;
            for (; j + 4u <= tile_n; j += 4u) {
                const uint base = start + t0 + j;
                const float v0 = float(vh[(size_t)(base + 0u) * hd + tid]);
                const float v1 = float(vh[(size_t)(base + 1u) * hd + tid]);
                const float v2 = float(vh[(size_t)(base + 2u) * hd + tid]);
                const float v3 = float(vh[(size_t)(base + 3u) * hd + tid]);
                a += scores[j] * v0;
                a += scores[j + 1u] * v1;
                a += scores[j + 2u] * v2;
                a += scores[j + 3u] * v3;
            }
            for (; j < tile_n; ++j) {
                a += scores[j] * float(vh[(size_t)(start + t0 + j) * hd + tid]);
            }
            acc0 = a;
        }
        if (tid + 256u < hd) {
            float a = acc1 * rescale;
            uint j = 0;
            for (; j + 4u <= tile_n; j += 4u) {
                const uint base = start + t0 + j;
                const float v0 = float(vh[(size_t)(base + 0u) * hd + tid + 256u]);
                const float v1 = float(vh[(size_t)(base + 1u) * hd + tid + 256u]);
                const float v2 = float(vh[(size_t)(base + 2u) * hd + tid + 256u]);
                const float v3 = float(vh[(size_t)(base + 3u) * hd + tid + 256u]);
                a += scores[j] * v0;
                a += scores[j + 1u] * v1;
                a += scores[j + 2u] * v2;
                a += scores[j + 3u] * v3;
            }
            for (; j < tile_n; ++j) {
                a += scores[j] * float(vh[(size_t)(start + t0 + j) * hd + tid + 256u]);
            }
            acc1 = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = 1.0f / l_run;
    device float* oh = out + ((size_t)seq * p.n_heads + h) * hd;
    if (tid < hd) oh[tid] = acc0 * inv;
    if (tid + 256u < hd) oh[tid + 256u] = acc1 * inv;
}

// ---- GQA-grouped decode attention ----------------------------------------
// Process G query heads sharing one KV head in a single threadgroup. Each K/V
// tile is loaded once and scored/accumulated for all G heads, cutting KV DRAM
// traffic by G. Q is staged in threadgroup memory (broadcast on read); scores
// stay in threadgroup memory. The 512-thread group accelerates K dot and PV,
// while softmax reduction keeps the original 256-thread summation order so
// TILE=1024 matches attention_decode bitwise.

template <uint G, uint HD, uint TILE, uint NT>
static void attn_decode_gqa_impl(
    device const float* q,
    device const half* kcache,
    device const half* vcache,
    device float* out,
    constant AttnParams& p,
    threadgroup float* scores,
    threadgroup float* red,
    threadgroup float* qs,
    uint gx,
    uint tid,
    uint lane,
    uint sg)
{
    const uint n_kv = p.n_kv;
    const uint start = (p.window > 0u && n_kv > p.window) ? (n_kv - p.window) : 0u;
    const uint count = n_kv - start;
    const uint group = p.n_heads / p.n_kv_heads;
    const uint sub_groups = group / G;
    const uint kvh = gx / sub_groups;
    const uint h0 = kvh * group + (gx - kvh * sub_groups) * G;
    const device half* kh = kcache + (size_t)kvh * p.max_ctx * HD;
    const device half* vh = vcache + (size_t)kvh * p.max_ctx * HD;
    for (uint i = tid; i < G * HD; i += NT) {
        const uint g = i / HD;
        const uint d = i - g * HD;
        qs[i] = q[(size_t)(h0 + g) * HD + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc0[G];
    float acc1[G];
    float m_run[G];
    float l_run[G];
    #pragma unroll
    for (uint g = 0; g < G; ++g) {
        acc0[g] = 0.0f;
        acc1[g] = 0.0f;
        m_run[g] = -INFINITY;
        l_run[g] = 0.0f;
    }
    for (uint t0 = 0u; t0 < count; t0 += TILE) {
        const uint tile_n = min(TILE, count - t0);
        for (uint j = tid; j < tile_n; j += NT) {
            const device half* kj = kh + (size_t)(start + t0 + j) * HD;
            float dot[G];
            #pragma unroll
            for (uint g = 0; g < G; ++g) dot[g] = 0.0f;
            if ((HD & 3u) == 0u) {
                const uint hd4 = HD >> 2;
                for (uint d4 = 0; d4 < hd4; ++d4) {
                    const half4 kv = *(const device half4*)(kj + (d4 << 2));
                    const float k0 = float(kv.x);
                    const float k1 = float(kv.y);
                    const float k2 = float(kv.z);
                    const float k3 = float(kv.w);
                    #pragma unroll
                    for (uint g = 0; g < G; ++g) {
                        const float4 qv = *(const threadgroup float4*)(qs + g * HD + (d4 << 2));
                        dot[g] += qv.x * k0;
                        dot[g] += qv.y * k1;
                        dot[g] += qv.z * k2;
                        dot[g] += qv.w * k3;
                    }
                }
            } else {
                for (uint d = 0; d < HD; ++d) {
                    const float kv = float(kj[d]);
                    #pragma unroll
                    for (uint g = 0; g < G; ++g) dot[g] += qs[g * HD + d] * kv;
                }
            }
            #pragma unroll
            for (uint g = 0; g < G; ++g) scores[g * TILE + j] = dot[g] * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Softmax reduction uses the first 256 threads with stride 256 so the
        // per-head summation order matches attention_decode exactly.
        const uint RNT = (NT > 256u) ? 256u : NT;
        const uint RSG = RNT / 32u;
        if (tid < RNT) {
            #pragma unroll
            for (uint g = 0; g < G; ++g) {
                float mx = -INFINITY;
                for (uint j = tid; j < tile_n; j += RNT) mx = max(mx, scores[g * TILE + j]);
                mx = simd_max(mx);
                if (lane == 0u) red[g * RSG + (tid >> 5)] = mx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            #pragma unroll
            for (uint g = 0; g < G; ++g) {
                float v = (lane < RSG) ? red[g * RSG + lane] : -INFINITY;
                v = simd_max(v);
                if (lane == 0u) red[g * RSG] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float new_m[G];
        #pragma unroll
        for (uint g = 0; g < G; ++g) new_m[g] = max(m_run[g], red[g * RSG]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < RNT) {
            #pragma unroll
            for (uint g = 0; g < G; ++g) {
                float sum = 0.0f;
                for (uint j = tid; j < tile_n; j += RNT) {
                    const float e = exp(scores[g * TILE + j] - new_m[g]);
                    scores[g * TILE + j] = e;
                    sum += e;
                }
                sum = simd_sum(sum);
                if (lane == 0u) red[g * RSG + (tid >> 5)] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            #pragma unroll
            for (uint g = 0; g < G; ++g) {
                float v = (lane < RSG) ? red[g * RSG + lane] : 0.0f;
                v = simd_sum(v);
                if (lane == 0u) red[g * RSG] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float a0[G];
        float a1[G];
        #pragma unroll
        for (uint g = 0; g < G; ++g) {
            const float rescale = exp(m_run[g] - new_m[g]);
            l_run[g] = l_run[g] * rescale + red[g * RSG];
            m_run[g] = new_m[g];
            a0[g] = acc0[g] * rescale;
            a1[g] = acc1[g] * rescale;
        }
        if (tid < HD) {
            for (uint j = 0u; j + 4u <= tile_n; j += 4u) {
                const uint base = start + t0 + j;
                const float v0 = float(vh[(size_t)(base + 0u) * HD + tid]);
                const float v1 = float(vh[(size_t)(base + 1u) * HD + tid]);
                const float v2 = float(vh[(size_t)(base + 2u) * HD + tid]);
                const float v3 = float(vh[(size_t)(base + 3u) * HD + tid]);
                #pragma unroll
                for (uint g = 0; g < G; ++g) {
                    a0[g] += scores[g * TILE + j] * v0;
                    a0[g] += scores[g * TILE + j + 1u] * v1;
                    a0[g] += scores[g * TILE + j + 2u] * v2;
                    a0[g] += scores[g * TILE + j + 3u] * v3;
                }
            }
            for (uint j = (tile_n & ~3u); j < tile_n; ++j) {
                const float v0 = float(vh[(size_t)(start + t0 + j) * HD + tid]);
                #pragma unroll
                for (uint g = 0; g < G; ++g) a0[g] += scores[g * TILE + j] * v0;
            }
        }
        if (NT < HD && tid + NT < HD) {
            const uint d1 = tid + NT;
            for (uint j = 0u; j + 4u <= tile_n; j += 4u) {
                const uint base = start + t0 + j;
                const float v0 = float(vh[(size_t)(base + 0u) * HD + d1]);
                const float v1 = float(vh[(size_t)(base + 1u) * HD + d1]);
                const float v2 = float(vh[(size_t)(base + 2u) * HD + d1]);
                const float v3 = float(vh[(size_t)(base + 3u) * HD + d1]);
                #pragma unroll
                for (uint g = 0; g < G; ++g) {
                    a1[g] += scores[g * TILE + j] * v0;
                    a1[g] += scores[g * TILE + j + 1u] * v1;
                    a1[g] += scores[g * TILE + j + 2u] * v2;
                    a1[g] += scores[g * TILE + j + 3u] * v3;
                }
            }
            for (uint j = (tile_n & ~3u); j < tile_n; ++j) {
                const float v0 = float(vh[(size_t)(start + t0 + j) * HD + d1]);
                #pragma unroll
                for (uint g = 0; g < G; ++g) a1[g] += scores[g * TILE + j] * v0;
            }
        }
        #pragma unroll
        for (uint g = 0; g < G; ++g) {
            acc0[g] = a0[g];
            acc1[g] = a1[g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint g = 0; g < G; ++g) {
        const float inv = 1.0f / l_run[g];
        device float* oh = out + (size_t)(h0 + g) * HD;
        if (tid < HD) oh[tid] = acc0[g] * inv;
        if (NT < HD && tid + NT < HD) oh[tid + NT] = acc1[g] * inv;
    }
}

#define G4_GQA_KERNEL(NAME, G, HD, TILE, NT) \
kernel void NAME( \
    device const float* q [[buffer(0)]], \
    device const half* kcache [[buffer(1)]], \
    device const half* vcache [[buffer(2)]], \
    device float* out [[buffer(3)]], \
    constant AttnParams& p [[buffer(4)]], \
    uint gx [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup float scores[(G) * (TILE)]; \
    threadgroup float red[(G) * 8u]; \
    threadgroup float qs[(G) * (HD)]; \
    attn_decode_gqa_impl<G, HD, TILE, NT>(q, kcache, vcache, out, p, scores, red, qs, gx, tid, lane, sg); \
}

G4_GQA_KERNEL(attention_decode_gqa2_256, 2u, 256u, 1024u, 512u)
G4_GQA_KERNEL(attention_decode_gqa2_512, 2u, 512u, 1024u, 512u)

// ---- GELU * up ------------------------------------------------------------

// MoE gate_up layout: per slot, [n_ff gate | n_ff up].
struct MoeGeluParams {
    uint n_ff;
    uint n_slots;
};

kernel void moe_gelu_mul(
    device const float* gu [[buffer(0)]],
    device float* act [[buffer(1)]],
    constant MoeGeluParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = p.n_slots * p.n_ff;
    if (gid >= total) return;
    const uint slot = gid / p.n_ff;
    const uint j = gid % p.n_ff;
    const device float* g = gu + (size_t)slot * (2u * p.n_ff);
    const float x = g[j];
    const float gelu = 0.5f * x * (1.0f + tanh_safe(0.7978845608f * (x + 0.044715f * x * x * x)));
    act[gid] = gelu * g[p.n_ff + j];
}

// ---- GEMV with f32 activations --------------------------------------------

struct GemvParams {
    uint M;
    uint K;
    uint row_stride;
    uint pad;
};

kernel void gemv_q4_0_f32x(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float*       Y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg * 4u + sg;
    if (row >= p.M) return;
    const uint nblocks = p.K >> 5;
    const device uchar* wrow = W + (size_t)row * p.row_stride;
    float acc = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const device uchar* blk = wrow + (size_t)b * 18u;
        const half d = *(const device half*)blk;
        const device ushort* qs = (const device ushort*)(blk + 2u);
        const device float* xb = X + ((size_t)b << 5);
        float sum = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            const ushort q = qs[j];
            const uint b0 = q & 0xFFu;
            const uint b1 = q >> 8;
            const uint i = j * 2u;
            sum += (float(b0 & 0x0Fu) - 8.0f) * xb[i];
            sum += (float(b0 >> 4) - 8.0f) * xb[i + 16u];
            sum += (float(b1 & 0x0Fu) - 8.0f) * xb[i + 1u];
            sum += (float(b1 >> 4) - 8.0f) * xb[i + 17u];
        }
        acc += sum * float(d);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = acc;
}

kernel void gemv_q8_0_f32x(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float*       Y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg * 4u + sg;
    if (row >= p.M) return;
    const uint nblocks = p.K >> 5;
    const device uchar* wrow = W + (size_t)row * p.row_stride;
    float acc = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const device uchar* blk = wrow + (size_t)b * 34u;
        const half d = *(const device half*)blk;
        const device char* qs = (const device char*)(blk + 2u);
        const device float* xb = X + ((size_t)b << 5);
        float sum = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 32u; ++j) {
            sum += float(qs[j]) * xb[j];
        }
        acc += sum * float(d);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = acc;
}


// ---- repacked MoE Q4_0 layout helpers ------------------------------------
// Per expert weight matrix M x K (Q4_0, K multiple of 32) is repacked into
// rows of groups of 8 blocks: each group holds up to 8 blocks of 16 qs bytes
// followed by their half scales. This keeps qs aligned for uint4 loads while
// keeping scales in the same cache-line stream as qs and the same total size
// as the GGUF layout (M * K/32 * 18).
struct MoePackParams {
    uint M;
    uint K;
    uint row_stride;
    uint expert_bytes;
    uint n_expert;
    uint pad;
};

inline half q4r_scale(const device uchar* We, uint rows, uint K, uint row, uint b) {
    const uint nb = K >> 5u;
    const uint rs = nb * 18u;
    const uint g = b >> 3u;
    const uint bin = b & 7u;
    const uint ng = min(8u, nb - (g << 3u));
    return *((const device half*)(We + (size_t)row * rs + (size_t)g * 144u + ng * 16u) + bin);
}

inline uint4 q4r_qs(const device uchar* We, uint K, uint row, uint b) {
    const uint rs = (K >> 5u) * 18u;
    const uint g = b >> 3u;
    const uint bin = b & 7u;
    return *((const device uint4*)(We + (size_t)row * rs + (size_t)g * 144u + bin * 16u));
}

inline void q4r_store_q(ushort q, uint i, half2 sc, half2 bv, threadgroup half* srow) {
    const half2 p0 = sc * half2(half(q & 0x000Fu), half((q >> 8) & 0x000Fu)) + bv;
    const half2 p1 = sc * half2(half((q >> 4) & 0x000Fu), half((q >> 12) & 0x000Fu)) + bv;
    *((threadgroup half2*)(srow + 2u * i)) = p0;
    *((threadgroup half2*)(srow + 16u + 2u * i)) = p1;
}

inline void q4r_dequant_shared(
    const device uchar* We, uint rows, uint K, uint row, uint b, threadgroup half* srow)
{
    const half d = q4r_scale(We, rows, K, row, b);
    const uint4 q4 = q4r_qs(We, K, row, b);
    const half2 sc = half2(d, d);
    const half2 bv = half2(half(-8.0f) * d, half(-8.0f) * d);
    q4r_store_q(ushort(q4.x), 0u, sc, bv, srow);
    q4r_store_q(ushort(q4.x >> 16u), 1u, sc, bv, srow);
    q4r_store_q(ushort(q4.y), 2u, sc, bv, srow);
    q4r_store_q(ushort(q4.y >> 16u), 3u, sc, bv, srow);
    q4r_store_q(ushort(q4.z), 4u, sc, bv, srow);
    q4r_store_q(ushort(q4.z >> 16u), 5u, sc, bv, srow);
    q4r_store_q(ushort(q4.w), 6u, sc, bv, srow);
    q4r_store_q(ushort(q4.w >> 16u), 7u, sc, bv, srow);
}

inline void q4r_zero_shared(threadgroup half* srow) {
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        *((threadgroup half2*)(srow + 2u * i)) = half2(0.0f);
        *((threadgroup half2*)(srow + 16u + 2u * i)) = half2(0.0f);
    }
}

inline void q4r_unpack(const uint4 q4, ushort qs[8]) {
    qs[0] = ushort(q4.x);
    qs[1] = ushort(q4.x >> 16u);
    qs[2] = ushort(q4.y);
    qs[3] = ushort(q4.y >> 16u);
    qs[4] = ushort(q4.z);
    qs[5] = ushort(q4.z >> 16u);
    qs[6] = ushort(q4.w);
    qs[7] = ushort(q4.w >> 16u);
}

kernel void q4_moe_pack(
    device const uchar* W [[buffer(0)]],
    device uchar* D [[buffer(1)]],
    constant MoePackParams& p [[buffer(2)]],
    uint gid0 [[thread_position_in_grid]])
{
    const uint nb = p.K >> 5u;
    const uint qbytes = p.K >> 1u;
    const uint total = p.n_expert * p.M * nb;
    const uint stride = 32768u * 256u;
    for (uint gid = gid0; gid < total; gid += stride) {
    const uint b = gid % nb;
    const uint tmp = gid / nb;
    const uint m = tmp % p.M;
    const uint e = tmp / p.M;
    const device uchar* blk = W + (size_t)e * p.expert_bytes + (size_t)m * p.row_stride + (size_t)b * 18u;
    const half d = *(const device half*)blk;
    const device ushort* qs = (const device ushort*)(blk + 2u);
    uint4 q;
    q.x = uint(qs[0]) | (uint(qs[1]) << 16u);
    q.y = uint(qs[2]) | (uint(qs[3]) << 16u);
    q.z = uint(qs[4]) | (uint(qs[5]) << 16u);
    q.w = uint(qs[6]) | (uint(qs[7]) << 16u);
    const uint g = b >> 3u;
    const uint bin = b & 7u;
    const uint ng = min(8u, nb - (g << 3u));
    device uchar* db = D + (size_t)e * p.expert_bytes + (size_t)m * p.row_stride;
    *((device uint4*)(db + (size_t)g * 144u + bin * 16u)) = q;
    ((device half*)(db + (size_t)g * 144u + ng * 16u))[bin] = d;
    }
}

kernel void q4_repack_copy(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant uint& nwords [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint stride = 32768u * 256u;
    for (uint i = gid; i < nwords; i += stride) {
        ((device uint4*)dst)[i] = ((const device uint4*)src)[i];
    }
}

// ---- MoE expert GEMV (indirect expert id per slot) ------------------------

struct MoeParams {
    uint M;
    uint K;
    uint row_stride;
    uint expert_bytes;
    uint n_slots;
    uint pad;
};

// gate_up: X is shared across slots, Y is [n_slots, M].
kernel void gemv_q4_0_moe_f32x(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float*       Y [[buffer(2)]],
    device const uint*  ids [[buffer(3)]],
    device const float* wts [[buffer(4)]],
    constant MoeParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint e = ids[slot];
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint nblocks = p.K >> 5;
    const device uchar* We = W + (size_t)e * p.expert_bytes;
    float acc = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const half d = q4r_scale(We, p.M, p.K, row, b);
        const uint4 q4 = q4r_qs(We, p.K, row, b);
        ushort qs[8];
        q4r_unpack(q4, qs);
        const device float* xb = X + ((size_t)b << 5);
        float sum = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            const ushort q = qs[j];
            const uint b0 = q & 0xFFu;
            const uint b1 = q >> 8;
            const uint i = j * 2u;
            sum += (float(b0 & 0x0Fu) - 8.0f) * xb[i];
            sum += (float(b0 >> 4) - 8.0f) * xb[i + 16u];
            sum += (float(b1 & 0x0Fu) - 8.0f) * xb[i + 1u];
            sum += (float(b1 >> 4) - 8.0f) * xb[i + 17u];
        }
        acc += sum * float(d);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[(size_t)slot * p.M + row] = acc;
}

// down: X is per-slot [n_slots, K], Y is [n_slots, M].
kernel void gemv_q4_0_moe_down_f32x(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float*       Y [[buffer(2)]],
    device const uint*  ids [[buffer(3)]],
    device const float* wts [[buffer(4)]],
    constant MoeParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint e = ids[slot];
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint nblocks = p.K >> 5;
    const device uchar* We = W + (size_t)e * p.expert_bytes;
    const device float* xs = X + (size_t)slot * p.K;
    float acc = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const half d = q4r_scale(We, p.M, p.K, row, b);
        const uint4 q4 = q4r_qs(We, p.K, row, b);
        ushort qs[8];
        q4r_unpack(q4, qs);
        const device float* xb = xs + ((size_t)b << 5);
        float sum = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            const ushort q = qs[j];
            const uint b0 = q & 0xFFu;
            const uint b1 = q >> 8;
            const uint i = j * 2u;
            sum += (float(b0 & 0x0Fu) - 8.0f) * xb[i];
            sum += (float(b0 >> 4) - 8.0f) * xb[i + 16u];
            sum += (float(b1 & 0x0Fu) - 8.0f) * xb[i + 1u];
            sum += (float(b1 >> 4) - 8.0f) * xb[i + 17u];
        }
        acc += sum * float(d);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[(size_t)slot * p.M + row] = acc * wts[slot];
}

struct MoeCombineParams {
    uint n;
    uint n_slots;
};

// ---- router ---------------------------------------------------------------
// One threadgroup of 128 threads. Computes tmp = rms_norm(x) * inv_sqrt *
// scale in threadgroup memory, one expert logit per thread, then thread 0
// does softmax + top-k + renormalize.

struct RouterParams {
    uint n_embd;
    uint n_expert;
    uint top_k;
    float eps;
    float inv_sqrt;
    uint pad;
};

// ---- embedding lookup (Q8_0 row -> f32, scaled) ---------------------------

struct EmbedParams {
    uint token;
    uint K;
    uint row_stride;
    float scale;
};

kernel void embed_q8_0(
    device const uchar* W [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant EmbedParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.K) return;
    const uint b = gid >> 5;
    const uint j = gid & 31u;
    const device uchar* blk = W + (size_t)p.token * p.row_stride + (size_t)b * 34u;
    const half d = *(const device half*)blk;
    const device char* qs = (const device char*)(blk + 2u);
    out[gid] = float(d) * float(qs[j]) * p.scale;
}

// ---- KV cache store -------------------------------------------------------
// src is [n_kv_heads, head_dim]; dst is [n_kv_heads, max_ctx, head_dim].
struct KvParams {
    uint n_kv_heads;
    uint head_dim;
    uint pos;
    uint max_ctx;
};

// ---- fused kernels for the decode hot path --------------------------------

// QKV in one dispatch: rows [0,q_dim) -> Q, [q_dim,q_dim+kv_dim) -> K, rest -> V.
struct QkvParams {
    uint q_dim;
    uint kv_dim;
    uint K;
    uint row_stride;
};

kernel void gemv_q4_0_qkv(
    device const uchar* Wq [[buffer(0)]],
    device const uchar* Wk [[buffer(1)]],
    device const uchar* Wv [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K [[buffer(5)]],
    device float* V [[buffer(6)]],
    constant QkvParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg * 4u + sg;
    const uint total = p.q_dim + 2u * p.kv_dim;
    if (row >= total) return;
    const device uchar* W;
    device float* Y;
    uint r;
    if (row < p.q_dim) {
        W = Wq; Y = Q; r = row;
    } else if (row < p.q_dim + p.kv_dim) {
        W = Wk; Y = K; r = row - p.q_dim;
    } else {
        W = Wv; Y = V; r = row - p.q_dim - p.kv_dim;
    }
    const uint nblocks = p.K >> 5;
    const device uchar* wrow = W + (size_t)r * p.row_stride;
    float acc = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const device uchar* blk = wrow + (size_t)b * 18u;
        const half d = *(const device half*)blk;
        const device ushort* qs = (const device ushort*)(blk + 2u);
        const device float* xb = X + ((size_t)b << 5);
        float sum = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            const ushort q = qs[j];
            const uint b0 = q & 0xFFu;
            const uint b1 = q >> 8;
            const uint i = j * 2u;
            sum += (float(b0 & 0x0Fu) - 8.0f) * xb[i];
            sum += (float(b0 >> 4) - 8.0f) * xb[i + 16u];
            sum += (float(b1 & 0x0Fu) - 8.0f) * xb[i + 1u];
            sum += (float(b1 >> 4) - 8.0f) * xb[i + 17u];
        }
        acc += sum * float(d);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[r] = acc;
}

// Dense FFN gate+up+gelu in one dispatch: Y = gelu(Wg @ X) * (Wu @ X).
struct GateUpParams {
    uint n_ff;
    uint K;
    uint row_stride;
    uint pad;
};

kernel void gemv_q4_0_gate_up_gelu(
    device const uchar* Wg [[buffer(0)]],
    device const uchar* Wu [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant GateUpParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg * 4u + sg;
    if (row >= p.n_ff) return;
    const uint nblocks = p.K >> 5;
    const device uchar* wg = Wg + (size_t)row * p.row_stride;
    const device uchar* wu = Wu + (size_t)row * p.row_stride;
    float ag = 0.0f;
    float au = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const device float* xb = X + ((size_t)b << 5);
        {
            const device uchar* blk = wg + (size_t)b * 18u;
            const half d = *(const device half*)blk;
            const device ushort* qs = (const device ushort*)(blk + 2u);
            float sum = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                const ushort q = qs[j];
                const uint b0 = q & 0xFFu;
                const uint b1 = q >> 8;
                const uint i = j * 2u;
                sum += (float(b0 & 0x0Fu) - 8.0f) * xb[i];
                sum += (float(b0 >> 4) - 8.0f) * xb[i + 16u];
                sum += (float(b1 & 0x0Fu) - 8.0f) * xb[i + 1u];
                sum += (float(b1 >> 4) - 8.0f) * xb[i + 17u];
            }
            ag += sum * float(d);
        }
        {
            const device uchar* blk = wu + (size_t)b * 18u;
            const half d = *(const device half*)blk;
            const device ushort* qs = (const device ushort*)(blk + 2u);
            float sum = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                const ushort q = qs[j];
                const uint b0 = q & 0xFFu;
                const uint b1 = q >> 8;
                const uint i = j * 2u;
                sum += (float(b0 & 0x0Fu) - 8.0f) * xb[i];
                sum += (float(b0 >> 4) - 8.0f) * xb[i + 16u];
                sum += (float(b1 & 0x0Fu) - 8.0f) * xb[i + 1u];
                sum += (float(b1 >> 4) - 8.0f) * xb[i + 17u];
            }
            au += sum * float(d);
        }
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0u) {
        const float x = ag;
        const float g = 0.5f * x * (1.0f + tanh_safe(0.7978845608f * (x + 0.044715f * x * x * x)));
        Y[row] = g * au;
    }
}

// MoE gate_up + gelu in one dispatch: per slot, rows [0,n_ff) are gate and
// [n_ff,2*n_ff) are up; Y[slot][row] = gelu(gate) * up.
kernel void gemv_q4_0_moe_gate_up_gelu(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    constant MoeParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint e = ids[slot];
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint nblocks = p.K >> 5;
    const device uchar* base = W + (size_t)e * p.expert_bytes;
    float ag = 0.0f;
    float au = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const device float* xb = X + ((size_t)b << 5);
        {
            const half d = q4r_scale(base, 2u * p.M, p.K, row, b);
            const uint4 q4 = q4r_qs(base, p.K, row, b);
            ushort qs[8];
            q4r_unpack(q4, qs);
            float sum = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                const ushort q = qs[j];
                const uint b0 = q & 0xFFu;
                const uint b1 = q >> 8;
                const uint i = j * 2u;
                sum += (float(b0 & 0x0Fu) - 8.0f) * xb[i];
                sum += (float(b0 >> 4) - 8.0f) * xb[i + 16u];
                sum += (float(b1 & 0x0Fu) - 8.0f) * xb[i + 1u];
                sum += (float(b1 >> 4) - 8.0f) * xb[i + 17u];
            }
            ag += sum * float(d);
        }
        {
            const half d = q4r_scale(base, 2u * p.M, p.K, row + p.M, b);
            const uint4 q4 = q4r_qs(base, p.K, row + p.M, b);
            ushort qs[8];
            q4r_unpack(q4, qs);
            float sum = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                const ushort q = qs[j];
                const uint b0 = q & 0xFFu;
                const uint b1 = q >> 8;
                const uint i = j * 2u;
                sum += (float(b0 & 0x0Fu) - 8.0f) * xb[i];
                sum += (float(b0 >> 4) - 8.0f) * xb[i + 16u];
                sum += (float(b1 & 0x0Fu) - 8.0f) * xb[i + 1u];
                sum += (float(b1 >> 4) - 8.0f) * xb[i + 17u];
            }
            au += sum * float(d);
        }
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0u) {
        const float x = ag;
        const float g = 0.5f * x * (1.0f + tanh_safe(0.7978845608f * (x + 0.044715f * x * x * x)));
        Y[(size_t)slot * p.M + row] = g * au;
    }
}

// Q/K/V per-head RMSNorm in one dispatch: Q and K with weight, V without.
struct QkvNormParams {
    uint n_head;
    uint n_kv;
    uint hd;
    float eps;
};

// RoPE for Q and K in one dispatch.
struct RopeQkParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint pos;
    float freq_base;
    uint has_factors;
};

// Store K and V into their caches at pos in one dispatch.
struct KvStoreParams {
    uint n_kv;
    uint hd;
    uint pos;
    uint max_ctx;
};

// y = (rms_norm(x) * w + res) * scale (fuses norm + residual add + scale).
struct NormAddParams {
    uint n;
    float eps;
    uint has_weight;
    float scale;
};

// out = (a + b) * s
struct AddScaleParams {
    float s;
    uint n;
};

// ---- GPU argmax -----------------------------------------------------------

struct ArgmaxParams {
    uint n;
    uint chunk;
};

kernel void argmax_partial(
    device const float* x [[buffer(0)]],
    device float* vals [[buffer(1)]],
    device uint* idxs [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint start = tg * p.chunk;
    const uint end = min(start + p.chunk, p.n);
    float best = -INFINITY;
    uint bi = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = x[i];
        if (v > best) {
            best = v;
            bi = i;
        }
    }
    threadgroup float tval[256];
    threadgroup uint tidx[256];
    tval[tid] = best;
    tidx[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = -INFINITY;
        uint bix = 0u;
        for (uint i = 0; i < 256u; ++i) {
            if (tval[i] > bv) {
                bv = tval[i];
                bix = tidx[i];
            }
        }
        vals[tg] = bv;
        idxs[tg] = bix;
    }
}

kernel void argmax_final(
    device const float* vals [[buffer(0)]],
    device const uint* idxs [[buffer(1)]],
    device uint* out_idx [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float tval[256];
    threadgroup uint tidx[256];
    float v = (tid < n) ? vals[tid] : -INFINITY;
    uint ix = (tid < n) ? idxs[tid] : 0u;
    tval[tid] = v;
    tidx[tid] = ix;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = -INFINITY;
        uint bix = 0u;
        for (uint i = 0; i < n; ++i) {
            if (tval[i] > bv) {
                bv = tval[i];
                bix = tidx[i];
            }
        }
        out_idx[0] = bix;
    }
}

// ---- fast router: prep (rmsnorm+scale) -> f32 gemv -> softmax/top-k --------

struct RouterPrepParams {
    uint n;
    float eps;
    float inv_sqrt;
    uint pad;
};

struct F32GemvParams {
    uint M;
    uint K;
    uint pad0;
    uint pad1;
};

struct RouterSelectParams {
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
    threadgroup uint redi[4];
    const float v = (tid < p.n_expert) ? logits_in[tid] : -INFINITY;
    float mx = simd_max(v);
    if (lane == 0u) redv[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 4u) ? redv[lane] : -INFINITY;
        m = simd_max(m);
        if (lane == 0u) redv[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = redv[0];
    // Every thread must have copied the max out of redv[0] before the sum phase
    // writes partial sums into the same slot, or a simdgroup that runs ahead
    // makes the others exponentiate against a partial sum. The Qwen router had
    // this exact shape and produced different prefill logits on every run.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float e = (tid < p.n_expert) ? exp(v - mx) : 0.0f;
    float sum = simd_sum(e);
    if (lane == 0u) redv[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float sm = (lane < 4u) ? redv[lane] : 0.0f;
        sm = simd_sum(sm);
        if (lane == 0u) redv[0] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invsum = 1.0f / redv[0];
    // Same hazard as above: the top-k loop below writes redv[sg], so no thread
    // may still be reading redv[0].
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float val = (tid < p.n_expert) ? e * invsum : -INFINITY;
    uint idx = tid;
    const uint top_k = p.top_k;
    for (uint k = 0; k < top_k; ++k) {
        float bv = val;
        uint bi = idx;
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { redv[sg] = bv; redi[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float rv = (lane < 4u) ? redv[lane] : -INFINITY;
            uint ri = (lane < 4u) ? redi[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (ushort off = 2; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(rv, off);
                const uint oi = simd_shuffle_xor(ri, off);
                if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
            }
            if (lane == 0u) {
                redv[0] = rv;
                redi[0] = ri;
                ids[k] = ri;
                wts[k] = rv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (idx == redi[0]) val = -INFINITY;
        // The next iteration writes redi[sg]; finish reading redi[0] first.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0; k < top_k; ++k) wsum += wts[k];
        const float invw = 1.0f / wsum;
        for (uint k = 0; k < top_k; ++k) wts[k] *= invw;
    }
}

// Q8_0 GEMV with the final logit softcap fused into the epilogue.
struct GemvCapParams {
    uint M;
    uint K;
    uint row_stride;
    float cap;
};

// ---- fused norm epilogues -------------------------------------------------

// y = (rms_norm(x)*w + res)*scale; y2 = rms_norm(y)*w2; y3 = rms_norm(y)*w3
struct NormEpi3Params {
    uint n;
    float eps;
    float scale;
    uint pad;
};

kernel void rms_norm_epilogue3(
    device const float* x [[buffer(0)]],
    device const float* res [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* w2 [[buffer(3)]],
    device const float* w3 [[buffer(4)]],
    device float* y [[buffer(5)]],
    device float* y2 [[buffer(6)]],
    device float* y3 [[buffer(7)]],
    device const float* router_s [[buffer(8)]],
    device float* router_x [[buffer(9)]],
    constant NormEpi3Params& p [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device float* xr = x + (size_t)tg * n;
    const device float* rr = res + (size_t)tg * n;
    device float* yr = y + (size_t)tg * n;
    device float* y2r = y2 + (size_t)tg * n;
    device float* y3r = y3 + (size_t)tg * n;
    device float* rxr = router_x + (size_t)tg * n;
    threadgroup float red[32];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 1024u) {
        float val = xr[i];
        ss += val * val;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float val = red[lane];
        val = simd_sum(val);
        if (lane == 0u) red[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    float yv[4];
    float ss2 = 0.0f;
    uint k = 0u;
    for (uint i = tid; i < n; i += 1024u) {
        float val = (xr[i] * inv * w[i] + rr[i]) * p.scale;
        yr[i] = val;
        if (k < 4u) yv[k] = val;
        k += 1u;
        ss2 += val * val;
    }
    ss2 = simd_sum(ss2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float val = red[lane];
        val = simd_sum(val);
        if (lane == 0u) red[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv2 = rsqrt(red[0] / float(n) + p.eps);
    // Router norm reduction matches the original 256-thread router_gemv
    // order so routing stays bit-identical.
    threadgroup float redR[8];
    float ssR = 0.0f;
    if (tid < 256u) {
        for (uint i = tid; i < n; i += 256u) {
            const float v = yr[i];
            ssR += v * v;
        }
    }
    ssR = simd_sum(ssR);
    if (tid < 256u && lane == 0u) redR[sg] = ssR;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? redR[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) redR[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invr = rsqrt(redR[0] / float(n) + p.eps) * as_type<float>(p.pad);
    k = 0u;
    for (uint i = tid; i < n; i += 1024u) {
        const float raw = (k < 4u) ? yv[k] : yr[i];
        k += 1u;
        const float val = raw * inv2;
        y2r[i] = val * w2[i];
        y3r[i] = val * w3[i];
        rxr[i] = raw * invr * router_s[i];
    }
}

// y = (rms_norm(x)*w + res)*scale; y2 = rms_norm(y)*w2
kernel void rms_norm_epilogue2(
    device const float* x [[buffer(0)]],
    device const float* res [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* w2 [[buffer(3)]],
    device float* y [[buffer(4)]],
    device float* y2 [[buffer(5)]],
    constant NormEpi3Params& p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device float* xr = x + (size_t)tg * n;
    const device float* rr = res + (size_t)tg * n;
    device float* yr = y + (size_t)tg * n;
    device float* y2r = y2 + (size_t)tg * n;
    threadgroup float red[32];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 1024u) {
        float val = xr[i];
        ss += val * val;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float val = red[lane];
        val = simd_sum(val);
        if (lane == 0u) red[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    float yv[4];
    float ss2 = 0.0f;
    uint k = 0u;
    for (uint i = tid; i < n; i += 1024u) {
        float val = (xr[i] * inv * w[i] + rr[i]) * p.scale;
        yr[i] = val;
        if (k < 4u) yv[k] = val;
        k += 1u;
        ss2 += val * val;
    }
    ss2 = simd_sum(ss2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float val = red[lane];
        val = simd_sum(val);
        if (lane == 0u) red[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv2 = rsqrt(red[0] / float(n) + p.eps);
    k = 0u;
    for (uint i = tid; i < n; i += 1024u) {
        float val = (k < 4u) ? yv[k] : yr[i];
        k += 1u;
        y2r[i] = val * inv2 * w2[i];
    }
}

// y = (rms_norm(sum_s partials[s])*w + res)*scale
struct NormMoeParams {
    uint n;
    float eps;
    float scale;
    uint n_slots;
};

kernel void rms_norm_epilogue_moe(
    device const float* partials [[buffer(0)]],
    device const float* res [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant NormMoeParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device float* pr = partials + (size_t)tg * n;
    const device float* rr = res + (size_t)tg * n;
    device float* yr = y + (size_t)tg * n;
    threadgroup float red[32];
    float vals[4];
    float ss = 0.0f;
    uint k = 0u;
    for (uint i = tid; i < n; i += 1024u) {
        float val = 0.0f;
        for (uint s = 0; s < p.n_slots; ++s) val += pr[(size_t)s * n + i];
        if (k < 4u) vals[k] = val;
        k += 1u;
        ss += val * val;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float val = red[lane];
        val = simd_sum(val);
        if (lane == 0u) red[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    k = 0u;
    for (uint i = tid; i < n; i += 1024u) {
        float val;
        if (k < 4u) {
            val = vals[k];
        } else {
            val = 0.0f;
            for (uint s = 0; s < p.n_slots; ++s) val += pr[(size_t)s * n + i];
        }
        k += 1u;
        yr[i] = (val * inv * w[i] + rr[i]) * p.scale;
    }
}

// ---- repacked Q4_0 kernels ------------------------------------------------
// Layout per row: d[nb] (f16, padded to dstride bytes) then qs[nb*16] bytes.
// Two lanes share a block (8 bytes each); 8 rows per threadgroup (8 simdgroups
// of 1 row, 256 threads). Measured 152 GB/s on M5.

inline float repacked_dot_row(
    const device uchar* rb,
    const device float* X,
    uint nb,
    uint dstride,
    uint lane)
{
    const uint b0 = lane >> 1;
    const uint h = lane & 1u;
    float acc = 0.0f;
    for (uint bb = b0; bb < nb; bb += 16u) {
        const device float* xb = X + (size_t)bb * 32u + h * 8u;
        float x0[8], x1[8];
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            x0[i] = xb[i];
            x1[i] = xb[i + 16u];
        }
        const half d = *(const device half*)(rb + (size_t)bb * 2u);
        const device uint2* qs = (const device uint2*)(rb + dstride + (size_t)bb * 16u + h * 8u);
        const uint2 q = *qs;
        float sum = 0.0f;
        uint words[2] = {q.x, q.y};
        #pragma unroll
        for (uint w = 0; w < 2u; ++w) {
            uint v = words[w];
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                uint byte = (v >> (j * 8u)) & 0xFFu;
                uint i = w * 4u + j;
                sum += (float(byte & 0x0Fu) - 8.0f) * x0[i];
                sum += (float(byte >> 4) - 8.0f) * x1[i];
            }
        }
        acc += sum * float(d);
    }
    return acc;
}

struct RepackParams {
    uint M;
    uint K;
    uint nb;
    uint dstride;
    uint qstride;
    uint pad;
};

struct RepackQkvParams {
    uint q_dim;
    uint kv_dim;
    uint nb;
    uint dstride;
    uint qstride;
    uint pad;
};

// gate_up (M = 2*n_ff rows) with gelu(gate)*up fused: rows [0,n_ff) are gate,
// [n_ff,2*n_ff) are up. Each threadgroup computes 8 gate rows and the
// matching 8 up rows, then applies gelu*up.
struct RepackMoeParams {
    uint M;
    uint nb;
    uint dstride;
    uint qstride;
    uint expert_bytes;
    uint n_slots;
};

// ---- fused qkv_post: per-head norm + RoPE + KV store in one dispatch ------
struct QkvPostParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint pos;
    float freq_base;
    uint has_factors;
    uint max_ctx;
    float eps;
};

kernel void qkv_post(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device float* v [[buffer(2)]],
    device const float* wq [[buffer(3)]],
    device const float* wk [[buffer(4)]],
    device const float* factors [[buffer(5)]],
    device half* kc [[buffer(6)]],
    device half* vc [[buffer(7)]],
    constant QkvPostParams& p [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint total = p.n_head + 2u * p.n_kv;
    if (tg >= total) return;
    device float* x;
    const device float* w;
    uint has_w;
    uint is_q = 0u;
    uint is_k = 0u;
    uint is_v = 0u;
    if (tg < p.n_head) {
        x = q + (size_t)tg * p.hd;
        w = wq;
        has_w = 1u;
        is_q = 1u;
    } else if (tg < p.n_head + p.n_kv) {
        x = k + (size_t)(tg - p.n_head) * p.hd;
        w = wk;
        has_w = 1u;
        is_k = 1u;
    } else {
        x = v + (size_t)(tg - p.n_head - p.n_kv) * p.hd;
        w = wk;
        has_w = 0u;
        is_v = 1u;
    }
    const uint n = p.hd;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float val = x[i];
        ss += val * val;
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float val = (lane < 8u) ? red[lane] : 0.0f;
        val = simd_sum(val);
        if (lane == 0u) red[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += 256u) {
        float val = x[i] * inv;
        if (has_w != 0u) val *= w[i];
        x[i] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_q != 0u || is_k != 0u) {
        const uint hd2 = n >> 1;
        for (uint i = tid; i < hd2; i += 256u) {
            float theta = float(p.pos) * pow(float(p.freq_base), -2.0f * float(i) / float(n));
            if (p.has_factors != 0u) theta /= factors[i];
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
        const uint h = is_k != 0u ? (tg - p.n_head) : (tg - p.n_head - p.n_kv);
        device half* cache = is_k != 0u ? kc : vc;
        for (uint d = tid; d < n; d += 256u) {
            cache[(size_t)h * p.max_ctx * n + (size_t)p.pos * n + d] = half(x[d]);
        }
    }
}

// Batched per-sequence qkv_post: grid = (n_head + 2*n_kv, B), 256 threads.
struct QkvPostSeqParams {
    uint n_head;
    uint n_kv;
    uint hd;
    float freq_base;
    uint has_factors;
    uint max_ctx;
    float eps;
    uint seq_stride;
};

kernel void qkv_post_seq(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device float* v [[buffer(2)]],
    device const float* wq [[buffer(3)]],
    device const float* wk [[buffer(4)]],
    device const float* factors [[buffer(5)]],
    device half* kc [[buffer(6)]],
    device half* vc [[buffer(7)]],
    device const uint* positions [[buffer(8)]],
    constant QkvPostSeqParams& p [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tgp.x;
    const uint seq = tgp.y;
    const uint total = p.n_head + 2u * p.n_kv;
    if (h >= total) return;
    const uint pos = positions[seq];
    device float* x;
    const device float* w;
    uint has_w;
    uint is_q = 0u;
    uint is_k = 0u;
    uint is_v = 0u;
    if (h < p.n_head) {
        x = q + ((size_t)seq * p.n_head + h) * p.hd;
        w = wq;
        has_w = 1u;
        is_q = 1u;
    } else if (h < p.n_head + p.n_kv) {
        x = k + ((size_t)seq * p.n_kv + (h - p.n_head)) * p.hd;
        w = wk;
        has_w = 1u;
        is_k = 1u;
    } else {
        x = v + ((size_t)seq * p.n_kv + (h - p.n_head - p.n_kv)) * p.hd;
        w = wk;
        has_w = 0u;
        is_v = 1u;
    }
    const uint n = p.hd;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float val = x[i];
        ss += val * val;
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float val = (lane < 8u) ? red[lane] : 0.0f;
        val = simd_sum(val);
        if (lane == 0u) red[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += 256u) {
        float val = x[i] * inv;
        if (has_w != 0u) val *= w[i];
        x[i] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_q != 0u || is_k != 0u) {
        const uint hd2 = n >> 1;
        for (uint i = tid; i < hd2; i += 256u) {
            float theta = float(pos) * pow(float(p.freq_base), -2.0f * float(i) / float(n));
            if (p.has_factors != 0u) theta /= factors[i];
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
        device half* base = cache + (size_t)seq * p.seq_stride + (size_t)kvh * p.max_ctx * n;
        for (uint d = tid; d < n; d += 256u) {
            base[(size_t)pos * n + d] = half(x[d]);
        }
    }
}

// ---- fused router: rmsnorm+scale in shared memory, then one expert dot ----
struct RouterGemvParams {
    uint n_embd;
    uint n_expert;
    float eps;
    float inv_sqrt;
};

kernel void router_gemv(
    device const float* x [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RouterGemvParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    // 8 simdgroups: each handles one expert row. The normalized/scaled
    // activation is written by the preceding norm epilogue.
    const uint n = p.n_embd;
    const uint row = tg * 8u + sg;
    if (row >= p.n_expert) return;
    const device uint4* wr8 = (const device uint4*)(W + (size_t)row * n);
    const device float4* x4 = (const device float4*)x;
    const uint n8 = n >> 3;
    float4 acc = float4(0.0f);
    for (uint i = lane; i < n8; i += 32u) {
        const uint4 raw = wr8[i];
        const half4 a = as_type<half4>(raw.xy);
        const half4 b = as_type<half4>(raw.zw);
        const float4 t0 = x4[2u * i];
        const float4 t1 = x4[2u * i + 1u];
        acc.x += float(a.x) * t0.x + float(b.x) * t1.x;
        acc.y += float(a.y) * t0.y + float(b.y) * t1.y;
        acc.z += float(a.z) * t0.z + float(b.z) * t1.z;
        acc.w += float(a.w) * t0.w + float(b.w) * t1.w;
    }
    float accf = acc.x + acc.y + acc.z + acc.w;
    accf = simd_sum(accf);
    if (lane == 0u) Y[row] = accf;
}

// ---- prefill GEMM: Y[N, M] = X[N, K] * W[M, K]^T --------------------------
// Q4_0 weights x f32 activations, simdgroup_matrix (half inputs, float acc).
// Threadgroup: 4 simdgroups (128 threads), tile 32 features x 32 tokens.
// Each simdgroup owns a 16x16 sub-tile (2x2 8x8 accumulators).

struct GemmParams {
    uint M;
    uint N;
    uint K;
    uint row_stride;
};

kernel void gemm_q4_0_f32x(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    // tile: 64 features x 32 tokens, 128 threads (4 simdgroups)
    const uint m0 = tg.x * 64u;
    const uint n0 = tg.y * 32u;
    threadgroup half ws[64 * 40];
    threadgroup half xs[32 * 40];
    simdgroup_matrix<float, 8, 8> c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_matrix<float, 8, 8> c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);

    const uint nblocks = p.K >> 5;
    for (uint b = 0; b < nblocks; ++b) {
        // W tile: 64 features x 32 values, 2 threads per feature (16 values each)
        {
            const uint f = tid / 2u;
            const uint h = tid % 2u;
            const uint m = m0 + f;
            const device uchar* blk = W + (size_t)m * p.row_stride + (size_t)b * 18u;
            const half d = (m < p.M) ? *(const device half*)blk : half(0.0f);
            const device ushort* qs = (const device ushort*)(blk + 2u + h * 8u);
            const uint w0 = uint(qs[0]) | (uint(qs[1]) << 16);
            const uint w1 = uint(qs[2]) | (uint(qs[3]) << 16);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                const uint byte = (w0 >> (j * 8u)) & 0xFFu;
                ws[f * 40u + h * 8u + j] = half(float(byte & 0x0Fu) - 8.0f) * d;
                ws[f * 40u + 16u + h * 8u + j] = half(float(byte >> 4u) - 8.0f) * d;
            }
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                const uint byte = (w1 >> (j * 8u)) & 0xFFu;
                ws[f * 40u + h * 8u + 4u + j] = half(float(byte & 0x0Fu) - 8.0f) * d;
                ws[f * 40u + 16u + h * 8u + 4u + j] = half(float(byte >> 4u) - 8.0f) * d;
            }
        }
        // X tile: 32 tokens x 32 values, 4 threads per token (8 values each)
        {
            const uint t = tid / 4u;
            const uint q = tid % 4u;
            const uint n = n0 + t;
            const device float* xr = X + (size_t)n * p.K + b * 32u + q * 8u;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                xs[t * 40u + q * 8u + j] = (n < p.N) ? half(xr[j]) : half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint fb = (sg % 2u) * 32u;
        const uint tb = (sg / 2u) * 16u;
        #pragma unroll
        for (uint kk = 0; kk < 4u; ++kk) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, xs + (tb + 0u) * 40u + kk * 8u, 40u);
            simdgroup_load(a1, xs + (tb + 8u) * 40u + kk * 8u, 40u);
            simdgroup_load(b0, ws + (fb + 0u) * 40u + kk * 8u, 40u, 0, true);
            simdgroup_load(b1, ws + (fb + 8u) * 40u + kk * 8u, 40u, 0, true);
            simdgroup_load(b2, ws + (fb + 16u) * 40u + kk * 8u, 40u, 0, true);
            simdgroup_load(b3, ws + (fb + 24u) * 40u + kk * 8u, 40u, 0, true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02);
            simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12);
            simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint fb = (sg % 2u) * 32u;
    const uint tb = (sg / 2u) * 16u;
    const uint ns = n0 + tb;
    const uint ms = m0 + fb;
    if (ns + 8u <= p.N) {
        if (ms + 8u <= p.M) simdgroup_store(c00, Y + (size_t)ns * p.M + ms, p.M);
        if (ms + 16u <= p.M) simdgroup_store(c01, Y + (size_t)ns * p.M + ms + 8u, p.M);
        if (ms + 24u <= p.M) simdgroup_store(c02, Y + (size_t)ns * p.M + ms + 16u, p.M);
        if (ms + 32u <= p.M) simdgroup_store(c03, Y + (size_t)ns * p.M + ms + 24u, p.M);
    }
    if (ns + 16u <= p.N) {
        if (ms + 8u <= p.M) simdgroup_store(c10, Y + (size_t)(ns + 8u) * p.M + ms, p.M);
        if (ms + 16u <= p.M) simdgroup_store(c11, Y + (size_t)(ns + 8u) * p.M + ms + 8u, p.M);
        if (ms + 24u <= p.M) simdgroup_store(c12, Y + (size_t)(ns + 8u) * p.M + ms + 16u, p.M);
        if (ms + 32u <= p.M) simdgroup_store(c13, Y + (size_t)(ns + 8u) * p.M + ms + 24u, p.M);
    }
}

// ---- batched prefill kernels ----------------------------------------------

// Embedding lookup for N tokens: X[n, :] = dequant(W[tokens[n]]) * scale.
struct EmbedBatchParams {
    uint N;
    uint K;
    uint row_stride;
    float scale;
};

kernel void embed_q8_0_batch(
    device const uchar* W [[buffer(0)]],
    device const uint* tokens [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedBatchParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tg >= p.N) return;
    const uint tok = tokens[tg];
    const device uchar* row = W + (size_t)tok * p.row_stride;
    device float* dst = out + (size_t)tg * p.K;
    for (uint i = tid; i < p.K; i += 256u) {
        const uint b = i >> 5;
        const uint j = i & 31u;
        const device uchar* blk = row + (size_t)b * 34u;
        const half d = *(const device half*)blk;
        const device char* qs = (const device char*)(blk + 2u);
        dst[i] = float(d) * float(qs[j]) * p.scale;
    }
}

// qkv_post for N tokens: grid = (n_head + 2*n_kv, N).
struct QkvPostBatchParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint pos0;
    float freq_base;
    uint has_factors;
    uint max_ctx;
    float eps;
    uint skip_q;
};

struct RopeTableParams {
    uint N;
    uint hd2;
    float freq_base;
    uint has_factors;
    uint pos0;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void rope_table_batch(
    device const float* factors [[buffer(0)]],
    device float* cos_tab [[buffer(1)]],
    device float* sin_tab [[buffer(2)]],
    constant RopeTableParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint n = tg;
    if (tid >= p.hd2) return;
    const uint pos = p.pos0 + n;
    float theta = float(pos) * pow(p.freq_base, -2.0f * float(tid) / float(p.hd2 * 2u));
    if (p.has_factors != 0u) theta /= factors[tid];
    cos_tab[(size_t)n * p.hd2 + tid] = cos(theta);
    sin_tab[(size_t)n * p.hd2 + tid] = sin(theta);
}

kernel void qkv_post_batch(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device float* v [[buffer(2)]],
    device const float* wq [[buffer(3)]],
    device const float* wk [[buffer(4)]],
    device const float* factors [[buffer(5)]],
    device half* kc [[buffer(6)]],
    device half* vc [[buffer(7)]],
    device half* qh [[buffer(8)]],
    device const float* cos_tab [[buffer(9)]],
    device const float* sin_tab [[buffer(10)]],
    constant QkvPostBatchParams& p [[buffer(11)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = sg;
    const uint n = tg;
    const uint total = p.n_head + 2u * p.n_kv;
    if (h >= total) return;
    const uint pos = p.pos0 + n;
    device float* x;
    const device float* w;
    uint has_w;
    uint is_q = 0u;
    uint is_k = 0u;
    uint is_v = 0u;
    if (h < p.n_head) {
        x = q + ((size_t)n * p.n_head + h) * p.hd;
        w = wq;
        has_w = 1u;
        is_q = 1u;
    } else if (h < p.n_head + p.n_kv) {
        x = k + ((size_t)n * p.n_kv + (h - p.n_head)) * p.hd;
        w = wk;
        has_w = 1u;
        is_k = 1u;
    } else {
        x = v + ((size_t)n * p.n_kv + (h - p.n_head - p.n_kv)) * p.hd;
        w = wk;
        has_w = 0u;
        is_v = 1u;
    }
    const uint hd = p.hd;
    const uint step = hd >> 5;
    const uint i0 = lane * step;
    float vals[16];
    float ss = 0.0f;
    const uint step4 = step >> 2u;
    if ((step & 3u) == 0u) {
        const device float4* x4 = (const device float4*)(x + i0);
        #pragma unroll
        for (uint q = 0; q < step4; ++q) {
            const float4 v = x4[q];
            vals[q * 4u + 0u] = v.x;
            vals[q * 4u + 1u] = v.y;
            vals[q * 4u + 2u] = v.z;
            vals[q * 4u + 3u] = v.w;
            ss += v.x * v.x;
            ss += v.y * v.y;
            ss += v.z * v.z;
            ss += v.w * v.w;
        }
    } else {
        for (uint t = 0; t < step; ++t) {
            const float val = x[i0 + t];
            vals[t] = val;
            ss += val * val;
        }
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / float(hd) + p.eps);
    for (uint t = 0; t < step; ++t) {
        float val = vals[t] * inv;
        if (has_w != 0u) val *= w[i0 + t];
        vals[t] = val;
    }
    if (is_q != 0u || is_k != 0u) {
        const uint half_hd = hd >> 1;
        const uint base = (lane & 15u) * step;
        const device float* ct = cos_tab + (size_t)n * half_hd;
        const device float* st = sin_tab + (size_t)n * half_hd;
        #pragma unroll
        for (uint t = 0; t < 16u; ++t) {
            if (t < step) {
                const float partner = simd_shuffle_xor(vals[t], 16);
                const uint idx = base + t;
                const float c = ct[idx];
                const float s = st[idx];
                if (lane < 16u) {
                    vals[t] = vals[t] * c - partner * s;
                } else {
                    vals[t] = partner * s + vals[t] * c;
                }
            }
        }
    }
    if (is_k != 0u || is_v != 0u) {
        const uint kvh = is_k != 0u ? (h - p.n_head) : (h - p.n_head - p.n_kv);
        device half* cache = is_k != 0u ? kc : vc;
        device half* dst = cache + ((size_t)kvh * p.max_ctx * hd) + (size_t)pos * hd + i0;
        if ((step & 3u) == 0u) {
            device half4* d4 = (device half4*)dst;
            #pragma unroll
            for (uint q = 0; q < step4; ++q) {
                d4[q] = half4(half(vals[q * 4u]), half(vals[q * 4u + 1u]), half(vals[q * 4u + 2u]), half(vals[q * 4u + 3u]));
            }
        } else {
            for (uint t = 0; t < step; ++t) dst[t] = half(vals[t]);
        }
    } else {
        device half* qhr = qh + ((size_t)n * p.n_head + h) * hd + i0;
        if ((step & 3u) == 0u) {
            device half4* q4 = (device half4*)qhr;
            if (p.skip_q == 0u) {
                device float4* x4 = (device float4*)(x + i0);
                #pragma unroll
                for (uint q = 0; q < step4; ++q) {
                    const float4 v = float4(vals[q * 4u], vals[q * 4u + 1u], vals[q * 4u + 2u], vals[q * 4u + 3u]);
                    x4[q] = v;
                    q4[q] = half4(half(v.x), half(v.y), half(v.z), half(v.w));
                }
            } else {
                #pragma unroll
                for (uint q = 0; q < step4; ++q) {
                    q4[q] = half4(half(vals[q * 4u]), half(vals[q * 4u + 1u]), half(vals[q * 4u + 2u]), half(vals[q * 4u + 3u]));
                }
            }
        } else {
            for (uint t = 0; t < step; ++t) {
                const float val = vals[t];
                if (p.skip_q == 0u) x[i0 + t] = val;
                qhr[t] = half(val);
            }
        }
    }
}

// Causal attention for N tokens: grid = (n_head, N).
struct AttnBatchParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint pos0;
    uint window;
    uint max_ctx;
    float scale;
    uint pad;
};

// Norm epilogues for N rows: grid = N threadgroups (tg = row).
kernel void rms_norm_epilogue3_batch(
    device const float* x [[buffer(0)]],
    device const float* res [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* w2 [[buffer(3)]],
    device const float* w3 [[buffer(4)]],
    device float* y [[buffer(5)]],
    device float* y2 [[buffer(6)]],
    device half* y3 [[buffer(7)]],
    device half* y2h [[buffer(8)]],
    device const float* rscale [[buffer(9)]],
    device half* rh [[buffer(10)]],
    constant NormEpi3Params& p [[buffer(11)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device float* xr = x + (size_t)tg * n;
    const device float* rr = res + (size_t)tg * n;
    device float* yr = y + (size_t)tg * n;
    device float* y2r = y2 + (size_t)tg * n;
    device half* y3r = y3 + (size_t)tg * n;
    device half* y2hr = y2h + (size_t)tg * n;
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float val = xr[i];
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
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    float ss2 = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float val = (xr[i] * inv * w[i] + rr[i]) * p.scale;
        yr[i] = val;
        ss2 += val * val;
    }
    ss2 = simd_sum(ss2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float val = (lane < 8u) ? red[lane] : 0.0f;
        val = simd_sum(val);
        if (lane == 0u) red[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv2 = rsqrt(red[0] / float(n) + p.eps);
    float sr = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        const float v = yr[i];
        sr += v * v;
    }
    sr = simd_sum(sr);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = sr;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invr = rsqrt(red[0] / float(n) + p.eps) * as_type<float>(p.pad);
    device half* rhr = rh + (size_t)tg * n;
    for (uint i = tid; i < n; i += 256u) {
        const float y0 = yr[i];
        float val = y0 * inv2;
        y2hr[i] = half(val * w2[i]);
        y3r[i] = half(val * w3[i]);
        rhr[i] = half(y0 * invr * rscale[i]);
    }
}

// Float-activation batch epilogue3: one threadgroup per token, 1024 threads,
// same reduction order as the single-token rms_norm_epilogue3.
kernel void rms_norm_epilogue3_batch_f32(
    device const float* x [[buffer(0)]],
    device const float* res [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* w2 [[buffer(3)]],
    device const float* w3 [[buffer(4)]],
    device float* y [[buffer(5)]],
    device float* y2 [[buffer(6)]],
    device float* y3 [[buffer(7)]],
    device const float* router_s [[buffer(8)]],
    device float* router_x [[buffer(9)]],
    constant NormEpi3Params& p [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device float* xr = x + (size_t)tg * n;
    const device float* rr = res + (size_t)tg * n;
    device float* yr = y + (size_t)tg * n;
    device float* y2r = y2 + (size_t)tg * n;
    device float* y3r = y3 + (size_t)tg * n;
    device float* rxr = router_x + (size_t)tg * n;
    threadgroup float red[32];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 1024u) {
        float val = xr[i];
        ss += val * val;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float val = red[lane];
        val = simd_sum(val);
        if (lane == 0u) red[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    float yv[4];
    float ss2 = 0.0f;
    uint k = 0u;
    for (uint i = tid; i < n; i += 1024u) {
        float val = (xr[i] * inv * w[i] + rr[i]) * p.scale;
        yr[i] = val;
        if (k < 4u) yv[k] = val;
        k += 1u;
        ss2 += val * val;
    }
    ss2 = simd_sum(ss2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float val = red[lane];
        val = simd_sum(val);
        if (lane == 0u) red[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv2 = rsqrt(red[0] / float(n) + p.eps);
    threadgroup float redR[8];
    float ssR = 0.0f;
    if (tid < 256u) {
        for (uint i = tid; i < n; i += 256u) {
            const float v = yr[i];
            ssR += v * v;
        }
    }
    ssR = simd_sum(ssR);
    if (tid < 256u && lane == 0u) redR[sg] = ssR;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? redR[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) redR[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invr = rsqrt(redR[0] / float(n) + p.eps) * as_type<float>(p.pad);
    k = 0u;
    for (uint i = tid; i < n; i += 1024u) {
        const float raw = (k < 4u) ? yv[k] : yr[i];
        k += 1u;
        const float val = raw * inv2;
        y2r[i] = val * w2[i];
        y3r[i] = val * w3[i];
        rxr[i] = raw * invr * router_s[i];
    }
}

kernel void rms_norm_epilogue2_batch(
    device const float* x [[buffer(0)]],
    device const float* res [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* w2 [[buffer(3)]],
    device float* y [[buffer(4)]],
    device float* y2 [[buffer(5)]],
    device half* y2h [[buffer(6)]],
    constant NormEpi3Params& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device float* xr = x + (size_t)tg * n;
    const device float* rr = res + (size_t)tg * n;
    device float* yr = y + (size_t)tg * n;
    device float* y2r = y2 + (size_t)tg * n;
    device half* y2hr = y2h + (size_t)tg * n;
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float val = xr[i];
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
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    float ss2 = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float val = (xr[i] * inv * w[i] + rr[i]) * p.scale;
        yr[i] = val;
        ss2 += val * val;
    }
    ss2 = simd_sum(ss2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float val = (lane < 8u) ? red[lane] : 0.0f;
        val = simd_sum(val);
        if (lane == 0u) red[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv2 = rsqrt(red[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += 256u) {
        float v = yr[i] * inv2 * w2[i];
        if (p.pad == 0u) y2r[i] = v;
        y2hr[i] = half(v);
    }
}

// MoE combine + post_norm_2 + residual for N tokens: grid = N threadgroups.
kernel void rms_norm_epilogue_moe_batch(
    device const half* partials [[buffer(0)]],
    device const float* res [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* y [[buffer(3)]],
    device const uint* pos_of [[buffer(4)]],
    device const float* sorted_weights [[buffer(5)]],
    constant NormMoeParams& p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device uint* po = pos_of + (size_t)tg * p.n_slots;
    const device float* rr = res + (size_t)tg * n;
    device float* yr = y + (size_t)tg * n;
    threadgroup float red[8];
    uint pos[8];
    float wt[8];
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) {
        if (s < p.n_slots) {
            pos[s] = po[s];
            wt[s] = sorted_weights[pos[s]];
        } else {
            pos[s] = 0u;
            wt[s] = 0.0f;
        }
    }
    float vals[12];
    float ss = 0.0f;
    uint k = 0u;
    for (uint i = tid; i < n; i += 256u) {
        float val = 0.0f;
        #pragma unroll
        for (uint s = 0; s < 8u; ++s) {
            if (s < p.n_slots) val += float(partials[(size_t)pos[s] * n + i]) * wt[s];
        }
        if (k < 12u) vals[k] = val;
        k += 1u;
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
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    k = 0u;
    for (uint i = tid; i < n; i += 256u) {
        float val;
        if (k < 12u) {
            val = vals[k];
        } else {
            val = 0.0f;
            #pragma unroll
            for (uint s = 0; s < 8u; ++s) {
                if (s < p.n_slots) val += float(partials[(size_t)pos[s] * n + i]) * wt[s];
            }
        }
        k += 1u;
        yr[i] = (val * inv * w[i] + rr[i]) * p.scale;
    }
}

// Fused decode epilogue: dense post_norm_1 + moe combine + post_norm_2 -> ffn,
// then rms_norm(ffn)*ffn_post_norm + attn_out -> x, rms_norm(x)*next_norm -> xn.
struct NormMoeFusedDecodeParams {
    uint n;
    float eps;
    float scale;
    uint n_slots;
};

kernel void rms_norm_epilogue_moe_fused(
    device const float* partials [[buffer(0)]],
    device float* dense [[buffer(1)]],
    device const float* res_attn [[buffer(2)]],
    device const float* w_post1 [[buffer(3)]],
    device const float* w_post2 [[buffer(4)]],
    device const float* w_post [[buffer(5)]],
    device const float* w_next [[buffer(6)]],
    device float* out_x [[buffer(7)]],
    device float* out_xn [[buffer(8)]],
    constant NormMoeFusedDecodeParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    threadgroup float red[32];
    // dense post_norm_1 in place (matches rms_norm)
    float ss0 = 0.0f;
    for (uint i = tid; i < n; i += 1024u) {
        const float v = dense[i];
        ss0 += v * v;
    }
    ss0 = simd_sum(ss0);
    if (lane == 0u) red[sg] = ss0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = red[lane];
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv0 = rsqrt(red[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += 1024u) {
        float v = dense[i] * inv0;
        v *= w_post1[i];
        dense[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // moe combine + post_norm_2 -> ffn (in dense buffer); out_x holds the
    // combined partial sum until epilogue2 overwrites it with x.
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 1024u) {
        float val = 0.0f;
        for (uint s = 0; s < p.n_slots; ++s) val += partials[(size_t)s * n + i];
        out_x[i] = val;
        ss += val * val;
    }
    ss = simd_sum(ss);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = red[lane];
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += 1024u) {
        dense[i] = (out_x[i] * inv * w_post2[i] + dense[i]) * 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // epilogue2: x, xn
    float ss2 = 0.0f;
    for (uint i = tid; i < n; i += 1024u) {
        const float val = dense[i];
        ss2 += val * val;
    }
    ss2 = simd_sum(ss2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = red[lane];
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv2 = rsqrt(red[0] / float(n) + p.eps);
    float ss3 = 0.0f;
    for (uint i = tid; i < n; i += 1024u) {
        const float val = (dense[i] * inv2 * w_post[i] + res_attn[i]) * p.scale;
        out_x[i] = val;
        ss3 += val * val;
    }
    ss3 = simd_sum(ss3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = ss3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = red[lane];
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv3 = rsqrt(red[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += 1024u) {
        out_xn[i] = out_x[i] * inv3 * w_next[i];
    }
}

// Batched float fused decode epilogue: same math/reduction order as
// rms_norm_epilogue_moe_fused, one row per threadgroup, combine in slot order
// via pos_of (weighted partials already live in sorted order).
kernel void rms_norm_epilogue_moe_fused_batch_f32(
    device const float* partials [[buffer(0)]],
    device float* dense [[buffer(1)]],
    device const float* res_attn [[buffer(2)]],
    device const float* w_post1 [[buffer(3)]],
    device const float* w_post2 [[buffer(4)]],
    device const float* w_post [[buffer(5)]],
    device const float* w_next [[buffer(6)]],
    device const uint* pos_of [[buffer(7)]],
    device float* out_x [[buffer(8)]],
    device float* out_xn [[buffer(9)]],
    constant NormMoeFusedDecodeParams& p [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const uint row = tg;
    device float* dense_r = dense + (size_t)row * n;
    const device float* res_r = res_attn + (size_t)row * n;
    device float* out_x_r = out_x + (size_t)row * n;
    device float* out_xn_r = out_xn + (size_t)row * n;
    const device uint* po = pos_of + (size_t)row * p.n_slots;
    threadgroup float red[32];
    float ss0 = 0.0f;
    for (uint i = tid; i < n; i += 1024u) {
        const float v = dense_r[i];
        ss0 += v * v;
    }
    ss0 = simd_sum(ss0);
    if (lane == 0u) red[sg] = ss0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = red[lane];
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv0 = rsqrt(red[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += 1024u) {
        float v = dense_r[i] * inv0;
        v *= w_post1[i];
        dense_r[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 1024u) {
        float val = 0.0f;
        for (uint s = 0; s < p.n_slots; ++s) val += partials[(size_t)po[s] * n + i];
        out_x_r[i] = val;
        ss += val * val;
    }
    ss = simd_sum(ss);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = red[lane];
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += 1024u) {
        dense_r[i] = (out_x_r[i] * inv * w_post2[i] + dense_r[i]) * 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss2 = 0.0f;
    for (uint i = tid; i < n; i += 1024u) {
        const float val = dense_r[i];
        ss2 += val * val;
    }
    ss2 = simd_sum(ss2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = red[lane];
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv2 = rsqrt(red[0] / float(n) + p.eps);
    float ss3 = 0.0f;
    for (uint i = tid; i < n; i += 1024u) {
        const float val = (dense_r[i] * inv2 * w_post[i] + res_r[i]) * p.scale;
        out_x_r[i] = val;
        ss3 += val * val;
    }
    ss3 = simd_sum(ss3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = ss3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = red[lane];
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv3 = rsqrt(red[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += 1024u) {
        out_xn_r[i] = out_x_r[i] * inv3 * w_next[i];
    }
}

// Fused prefill epilogue: moe combine + post_norm_2 -> ffn, then
// rms_norm(ffn)*ffn_post_norm + attn_out -> x, rms_norm(x)*next_norm -> xn.
struct NormMoeFusedParams {
    uint n;
    float eps;
    float scale_x;
    uint n_slots;
    uint write_xn;
    float scale_moe;
};

kernel void rms_norm_epilogue_moe_fused_batch(
    device const half* partials [[buffer(0)]],
    device const float* ffn_res [[buffer(1)]],
    device const float* w2 [[buffer(2)]],
    device const float* res2 [[buffer(3)]],
    device const float* w [[buffer(4)]],
    device const float* wnext [[buffer(5)]],
    device const uint* pos_of [[buffer(6)]],
    device const float* sorted_weights [[buffer(7)]],
    device float* out_x [[buffer(8)]],
    device float* out_xn [[buffer(9)]],
    device half* out_xn_h [[buffer(10)]],
    constant NormMoeFusedParams& p [[buffer(11)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device uint* po = pos_of + (size_t)tg * p.n_slots;
    const device float* fr = ffn_res + (size_t)tg * n;
    const device float* rr2 = res2 + (size_t)tg * n;
    device float* xr = out_x + (size_t)tg * n;
    device float* xnr = out_xn + (size_t)tg * n;
    device half* xnhr = out_xn_h + (size_t)tg * n;
    threadgroup float red[8];
    uint pos[8];
    float wt[8];
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) {
        if (s < p.n_slots) {
            pos[s] = po[s];
            wt[s] = sorted_weights[pos[s]];
        } else {
            pos[s] = 0u;
            wt[s] = 0.0f;
        }
    }
    float vals[12];
    // 1) moe combine + post_ffw_norm_2 -> ffn
    float ss = 0.0f;
    uint k = 0u;
    for (uint i = tid; i < n; i += 256u) {
        float val = 0.0f;
        #pragma unroll
        for (uint s = 0; s < 8u; ++s) {
            if (s < p.n_slots) val += float(partials[(size_t)pos[s] * n + i]) * wt[s];
        }
        if (k < 12u) vals[k] = val;
        k += 1u;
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
    const float inv = rsqrt(red[0] / float(n) + p.eps);
    float ss2 = 0.0f;
    k = 0u;
    for (uint i = tid; i < n; i += 256u) {
        float val;
        if (k < 12u) {
            val = vals[k];
        } else {
            val = 0.0f;
            #pragma unroll
            for (uint s = 0; s < 8u; ++s) {
                if (s < p.n_slots) val += float(partials[(size_t)pos[s] * n + i]) * wt[s];
            }
        }
        const float y0 = (val * inv * w2[i] + fr[i]) * p.scale_moe;
        if (k < 12u) vals[k] = y0;
        k += 1u;
        ss2 += y0 * y0;
    }
    // 2) norm of ffn + residual attn_out -> x
    ss2 = simd_sum(ss2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float val = (lane < 8u) ? red[lane] : 0.0f;
        val = simd_sum(val);
        if (lane == 0u) red[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv2 = rsqrt(red[0] / float(n) + p.eps);
    float ss3 = 0.0f;
    k = 0u;
    for (uint i = tid; i < n; i += 256u) {
        float ffn;
        if (k < 12u) {
            ffn = vals[k];
        } else {
            float val = 0.0f;
            #pragma unroll
            for (uint s = 0; s < 8u; ++s) {
                if (s < p.n_slots) val += float(partials[(size_t)pos[s] * n + i]) * wt[s];
            }
            ffn = (val * inv * w2[i] + fr[i]) * p.scale_moe;
        }
        const float xv = (ffn * inv2 * w[i] + rr2[i]) * p.scale_x;
        if (k < 12u) vals[k] = xv;
        k += 1u;
        xr[i] = xv;
        ss3 += xv * xv;
    }
    // 3) norm of x * next_norm -> xn / xn_h
    ss3 = simd_sum(ss3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg] = ss3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float val = (lane < 8u) ? red[lane] : 0.0f;
        val = simd_sum(val);
        if (lane == 0u) red[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv3 = rsqrt(red[0] / float(n) + p.eps);
    k = 0u;
    for (uint i = tid; i < n; i += 256u) {
        float xv;
        if (k < 12u) {
            xv = vals[k];
        } else {
            float val = 0.0f;
            #pragma unroll
            for (uint s = 0; s < 8u; ++s) {
                if (s < p.n_slots) val += float(partials[(size_t)pos[s] * n + i]) * wt[s];
            }
            const float ffn = (val * inv * w2[i] + fr[i]) * p.scale_moe;
            xv = (ffn * inv2 * w[i] + rr2[i]) * p.scale_x;
        }
        k += 1u;
        const float v = xv * inv3 * wnext[i];
        if (p.write_xn == 0u) xnr[i] = v;
        xnhr[i] = half(v);
    }
}

// Router for N tokens: grid = (n_expert, N), one threadgroup per (expert, token).
// Router select for N tokens: grid = N threadgroups.
kernel void router_select_batch(
    device const float* logits_in [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* wts [[buffer(2)]],
    constant RouterSelectParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const device float* li = logits_in + (size_t)tg * p.n_expert;
    device uint* idr = ids + (size_t)tg * p.top_k;
    device float* wtr = wts + (size_t)tg * p.top_k;
    threadgroup float logits[256];
    threadgroup float red[4];
    const float v = (tid < p.n_expert) ? li[tid] : -INFINITY;
    float mx = simd_max(v);
    if (lane == 0u) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 4u) ? red[lane] : -INFINITY;
        m = simd_max(m);
        if (lane == 0u) red[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float e = (tid < p.n_expert) ? exp(v - mx) : 0.0f;
    float sum = simd_sum(e);
    if (lane == 0u) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float sm = (lane < 4u) ? red[lane] : 0.0f;
        sm = simd_sum(sm);
        if (lane == 0u) red[0] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invsum = 1.0f / red[0];
    if (tid < 256u) logits[tid] = -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.n_expert) logits[tid] = e * invsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float topv[8];
        uint topi[8];
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) {
            topv[k] = -1.0f;
            topi[k] = 0u;
        }
        for (uint ee = 0; ee < p.n_expert; ++ee) {
            const float val = logits[ee];
            if (val > topv[7]) {
                uint pos = 7u;
                while (pos > 0u && val > topv[pos - 1u]) {
                    topv[pos] = topv[pos - 1u];
                    topi[pos] = topi[pos - 1u];
                    pos -= 1u;
                }
                topv[pos] = val;
                topi[pos] = ee;
            }
        }
        float wsum = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) {
            idr[k] = topi[k];
            wtr[k] = topv[k];
            wsum += topv[k];
        }
        const float invw = 1.0f / wsum;
        for (uint k = 0; k < p.top_k; ++k) wtr[k] *= invw;
    }
}

// MoE gate_up for N tokens: grid = (M/4, n_slots, N).
// MoE down for N tokens: grid = (M/4, n_slots, N).
// MoE gelu_mul for N tokens: gid over N * n_slots * n_ff_exp.
struct MoeGeluBatchParams {
    uint n_ff;
    uint n_slots;
    uint N;
    uint pad;
};

kernel void moe_gelu_mul_batch(
    device const float* gu [[buffer(0)]],
    device float* act [[buffer(1)]],
    device half* acth [[buffer(2)]],
    constant MoeGeluBatchParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if ((p.n_ff & 3u) == 0u) {
        const uint nf4 = p.n_ff >> 2;
        const uint total4 = p.N * p.n_slots * nf4;
        if (gid >= total4) return;
        const uint pair = gid / nf4;
        const uint j4 = gid % nf4;
        const device float4* g4 = (const device float4*)(gu + (size_t)pair * (2u * p.n_ff));
        const float4 gv = g4[j4];
        const float4 uv = g4[nf4 + j4];
        const float x0 = gv.x, x1 = gv.y, x2 = gv.z, x3 = gv.w;
        const float y0 = 0.5f * x0 * (1.0f + tanh_safe(0.7978845608f * (x0 + 0.044715f * x0 * x0 * x0))) * uv.x;
        const float y1 = 0.5f * x1 * (1.0f + tanh_safe(0.7978845608f * (x1 + 0.044715f * x1 * x1 * x1))) * uv.y;
        const float y2 = 0.5f * x2 * (1.0f + tanh_safe(0.7978845608f * (x2 + 0.044715f * x2 * x2 * x2))) * uv.z;
        const float y3 = 0.5f * x3 * (1.0f + tanh_safe(0.7978845608f * (x3 + 0.044715f * x3 * x3 * x3))) * uv.w;
        device half4* a4 = (device half4*)(acth + (size_t)pair * p.n_ff);
        a4[j4] = half4(half(y0), half(y1), half(y2), half(y3));
        device float4* af4 = (device float4*)(act + (size_t)pair * p.n_ff);
        af4[j4] = float4(y0, y1, y2, y3);
        return;
    }
    const uint total = p.N * p.n_slots * p.n_ff;
    if (gid >= total) return;
    const uint pair = gid / p.n_ff;
    const uint j = gid % p.n_ff;
    const device float* g = gu + (size_t)pair * (2u * p.n_ff);
    const float x = g[j];
    const float gelu = 0.5f * x * (1.0f + tanh_safe(0.7978845608f * (x + 0.044715f * x * x * x)));
    const float v = gelu * g[p.n_ff + j];
    act[gid] = v;
    acth[gid] = half(v);
}

// Dense FFN gelu_mul for N tokens: gid over N * n_ff.
struct GeluBatchParams {
    uint n_ff;
    uint N;
};

kernel void gelu_mul_batch(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* act [[buffer(2)]],
    device half* acth [[buffer(3)]],
    constant GeluBatchParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if ((p.n_ff & 3u) == 0u) {
        const uint nf4 = p.n_ff >> 2;
        const uint total4 = p.N * nf4;
        if (gid >= total4) return;
        const device float4* g4 = (const device float4*)gate;
        const device float4* u4 = (const device float4*)up;
        const float4 gv = g4[gid];
        const float4 uv = u4[gid];
        const float x0 = gv.x, x1 = gv.y, x2 = gv.z, x3 = gv.w;
        const float y0 = 0.5f * x0 * (1.0f + tanh_safe(0.7978845608f * (x0 + 0.044715f * x0 * x0 * x0))) * uv.x;
        const float y1 = 0.5f * x1 * (1.0f + tanh_safe(0.7978845608f * (x1 + 0.044715f * x1 * x1 * x1))) * uv.y;
        const float y2 = 0.5f * x2 * (1.0f + tanh_safe(0.7978845608f * (x2 + 0.044715f * x2 * x2 * x2))) * uv.z;
        const float y3 = 0.5f * x3 * (1.0f + tanh_safe(0.7978845608f * (x3 + 0.044715f * x3 * x3 * x3))) * uv.w;
        ((device half4*)acth)[gid] = half4(half(y0), half(y1), half(y2), half(y3));
        ((device float4*)act)[gid] = float4(y0, y1, y2, y3);
        return;
    }
    const uint total = p.N * p.n_ff;
    if (gid >= total) return;
    const float x = gate[gid];
    const float gelu = 0.5f * x * (1.0f + tanh_safe(0.7978845608f * (x + 0.044715f * x * x * x)));
    const float v = gelu * up[gid];
    act[gid] = v;
    acth[gid] = half(v);
}

// ---- grouped MoE ----------------------------------------------------------

struct MoeGroupParams {
    uint n_assign;
    uint n_expert;
    uint pad0;
    uint pad1;
};

kernel void moe_group(
    device const uint* ids [[buffer(0)]],
    device const float* wts [[buffer(1)]],
    device uint* counts [[buffer(2)]],
    device uint* offsets [[buffer(3)]],
    device uint* cursor [[buffer(4)]],
    device uint* sorted_tokens [[buffer(5)]],
    device float* sorted_weights [[buffer(6)]],
    device uint* pos_of [[buffer(7)]],
    constant MoeGroupParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint ne = p.n_expert;
    if (tid < ne) counts[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < p.n_assign; i += 128u) {
        const uint e = ids[i];
        atomic_fetch_add_explicit((device atomic_uint*)&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint sum = 0u;
        for (uint e = 0; e < ne; ++e) {
            offsets[e] = sum;
            sum += counts[e];
        }
        offsets[ne] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < ne) cursor[tid] = offsets[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < p.n_assign; i += 128u) {
        const uint e = ids[i];
        const uint pos = atomic_fetch_add_explicit((device atomic_uint*)&cursor[e], 1u, memory_order_relaxed);
        sorted_tokens[pos] = i;
        sorted_weights[pos] = wts[i];
        pos_of[i] = pos;
    }
}

kernel void moe_group_seq(
    device const uint* ids [[buffer(0)]],
    device const float* wts [[buffer(1)]],
    device uint* counts [[buffer(2)]],
    device uint* offsets [[buffer(3)]],
    device uint* cursor [[buffer(4)]],
    device uint* sorted_tokens [[buffer(5)]],
    device float* sorted_weights [[buffer(6)]],
    device uint* pos_of [[buffer(7)]],
    constant MoeGroupParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid != 0u) return;
    const uint ne = p.n_expert;
    for (uint e = 0; e < ne; ++e) counts[e] = 0u;
    for (uint i = 0; i < p.n_assign; ++i) counts[ids[i]] += 1u;
    uint sum = 0u;
    for (uint e = 0; e < ne; ++e) {
        offsets[e] = sum;
        sum += counts[e];
    }
    offsets[ne] = sum;
    for (uint e = 0; e < ne; ++e) cursor[e] = offsets[e];
    for (uint i = 0; i < p.n_assign; ++i) {
        const uint e = ids[i];
        const uint pos = cursor[e];
        cursor[e] = pos + 1u;
        sorted_tokens[pos] = i;
        sorted_weights[pos] = wts[i];
        pos_of[i] = pos;
    }
}

struct MoeGroupGemmParams {
    uint M;
    uint K;
    uint row_stride;
    uint expert_bytes;
    uint n_slots;
    uint pad;
};

// Small-count grouped MoE: 128 features x 8 tokens per threadgroup, all 4
// simdgroups active. Handles experts with 1..8 assigned tokens.
// ---- TensorOps (Neural Accelerator) GEMM ----------------------------------

struct GemmTensorParams {
    uint M;
    uint N;
    uint K;
    uint row_stride;
};

kernel void f32_to_half(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) dst[gid] = half(src[gid]);
}

kernel void gemm_tensor_q4_0(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmTensorParams& p [[buffer(3)]],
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
            const uint kc = work % 2u;
            const uint m = m0 + row;
            const ushort mask0 = (kc == 0u) ? 0x000Fu : 0x00F0u;
            const ushort mask1 = (ushort)(mask0 << 8);
            if (m < p.M) {
                const device uchar* blk = W + (size_t)m * p.row_stride + (size_t)b * 18u;
                const half d = *(const device half*)blk;
                const float df = float(d);
                const float md = -8.0f * df;
                const device ushort* qs = (const device ushort*)(blk + 2u);
                const float d1 = (kc == 0u) ? df : df / 16.0f;
                const float d2 = d1 / 256.0f;
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) {
                    const ushort q = qs[i];
                    sa[row * 32u + kc * 16u + 2u * i] = half(d1 * float(q & mask0) + md);
                    sa[row * 32u + kc * 16u + 2u * i + 1u] = half(d2 * float(q & mask1) + md);
                }
            } else {
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) {
                    sa[row * 32u + kc * 16u + 2u * i] = half(0.0f);
                    sa[row * 32u + kc * 16u + 2u * i + 1u] = half(0.0f);
                }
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

// 128-token x 64-feature TensorOps GEMM with BK=64 (padded shared stride 72).
// Doubles weight reuse per load vs the 64-token tile (kernel name retained).
kernel void gemm_tensor_q4_0_n64(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmTensorParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint m0 = tg.x * 32u;
    const uint n0 = tg.y * 128u;
    threadgroup half sa[32 * 72];
    const uint nblocks = p.K >> 5;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        128, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<2>> op;
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 64), strides_t{1, (int)p.K});
    auto tB0 = metal::tensor(sa, extents_t(32, 32), strides_t{1, 72});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    const uint n_rem = min(128u, p.N - n0);
    for (uint b = 0; b < nblocks; b += 2u) {
        if (tid < 64u) {
            const uint row = tid / 2u;
            const uint bk = tid & 1u;
            const uint m = m0 + row;
            const uint blk_idx = b + bk;
            threadgroup half* srow = sa + row * 72u + bk * 32u;
            if (blk_idx < nblocks) {
                if (m < p.M) {
                    const device uchar* blk = W + (size_t)m * p.row_stride + (size_t)blk_idx * 18u;
                    const half d = *(const device half*)blk;
                    const half2 sc = half2(d, d);
                    const half2 bv = half2(half(-8.0f) * d, half(-8.0f) * d);
                    const device ushort* qs = (const device ushort*)(blk + 2u);
                    #pragma unroll
                    for (uint i = 0; i < 8u; ++i) {
                        const ushort q = qs[i];
                        const half2 p0 = sc * half2(half(q & 0x000Fu), half((q >> 8) & 0x000Fu)) + bv;
                        const half2 p1 = sc * half2(half((q >> 4) & 0x000Fu), half((q >> 12) & 0x000Fu)) + bv;
                        *((threadgroup half2*)(srow + 2u * i)) = p0;
                        *((threadgroup half2*)(srow + 16u + 2u * i)) = p1;
                    }
                } else {
                    #pragma unroll
                    for (uint i = 0; i < 8u; ++i) {
                        *((threadgroup half2*)(srow + 2u * i)) = half2(0.0f);
                        *((threadgroup half2*)(srow + 16u + 2u * i)) = half2(0.0f);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tAv0 = metal::tensor((device half*)(X + (size_t)n0 * p.K + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        auto tBv0 = metal::tensor(sa, extents_t(32, 32), strides_t{1, 72});
        op.run(tAv0, tBv0, ct_c);
        if (b + 1u < nblocks) {
            auto tAv1 = metal::tensor((device half*)(X + (size_t)n0 * p.K + (b + 1u) * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
            auto tBv1 = metal::tensor(sa + 32u, extents_t(32, 32), strides_t{1, 72});
            op.run(tAv1, tBv1, ct_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint m_rem = min(32u, p.M - m0);
    device float* yp = Y + (size_t)n0 * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}

// ---- optimized router -----------------------------------------------------

struct RouterPrepBatchParams {
    uint n_embd;
    float eps;
    float inv_sqrt;
    uint pad;
};

kernel void router_prep_batch(
    device const float* x [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant RouterPrepBatchParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n_embd;
    const device float* xr = x + (size_t)tg * n;
    device half* orow = out + (size_t)tg * n;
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
    const float inv = rsqrt(red[0] / float(n) + p.eps) * p.inv_sqrt;
    for (uint i = tid; i < n; i += 256u) {
        orow[i] = half(xr[i] * inv * scale[i]);
    }
}

struct GemmHalfParams {
    uint M;
    uint N;
    uint K;
    uint pad;
};

kernel void gemm_tensor_half(
    device const half* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmHalfParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint m0 = tg.x * 64u;
    const uint n0 = tg.y * 32u;
    threadgroup half sa[64 * 72];
    const uint nblocks = p.K >> 5;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 32), strides_t{1, (int)p.K});
    auto tB0 = metal::tensor(sa, extents_t(32, 64), strides_t{1, 72});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    const uint n_rem = min(32u, p.N - n0);
    for (uint b = 0; b < nblocks; b += 2u) {
        for (uint work = tid; work < 64u * 16u; work += 128u) {
            const uint row = work / 16u;
            const uint c4 = work % 16u;
            const uint m = m0 + row;
            const device half4* wp = (const device half4*)(W + (size_t)m * p.K + b * 32u) + c4;
            const half4 v = (m < p.M) ? wp[0] : half4(0.0f);
            const uint col = c4 * 4u;
            sa[row * 72u + col + 0u] = v.x;
            sa[row * 72u + col + 1u] = v.y;
            sa[row * 72u + col + 2u] = v.z;
            sa[row * 72u + col + 3u] = v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tAv0 = metal::tensor((device half*)(X + (size_t)n0 * p.K + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        auto tBv0 = metal::tensor(sa, extents_t(32, 64), strides_t{1, 72});
        op.run(tAv0, tBv0, ct_c);
        if (b + 1u < nblocks) {
            auto tAv1 = metal::tensor((device half*)(X + (size_t)n0 * p.K + (b + 1u) * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
            auto tBv1 = metal::tensor(sa + 32u, extents_t(32, 64), strides_t{1, 72});
            op.run(tAv1, tBv1, ct_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint m_rem = min(64u, p.M - m0);
    device float* yp = Y + (size_t)n0 * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}

// 64-token variant for router GEMM at N > 32.
kernel void gemm_tensor_half_n64(
    device const half* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmHalfParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint m0 = tg.x * 64u;
    const uint n0 = tg.y * 64u;
    threadgroup half sa[64 * 72];
    const uint nblocks = p.K >> 5;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 64), strides_t{1, (int)p.K});
    auto tB0 = metal::tensor(sa, extents_t(32, 64), strides_t{1, 72});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    const uint n_rem = min(64u, p.N - n0);
    for (uint b = 0; b < nblocks; b += 2u) {
        for (uint work = tid; work < 64u * 16u; work += 128u) {
            const uint row = work / 16u;
            const uint c4 = work % 16u;
            const uint m = m0 + row;
            const device half4* wp = (const device half4*)(W + (size_t)m * p.K + b * 32u) + c4;
            const half4 v = (m < p.M) ? wp[0] : half4(0.0f);
            const uint col = c4 * 4u;
            sa[row * 72u + col + 0u] = v.x;
            sa[row * 72u + col + 1u] = v.y;
            sa[row * 72u + col + 2u] = v.z;
            sa[row * 72u + col + 3u] = v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tAv0 = metal::tensor((device half*)(X + (size_t)n0 * p.K + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        auto tBv0 = metal::tensor(sa, extents_t(32, 64), strides_t{1, 72});
        op.run(tAv0, tBv0, ct_c);
        if (b + 1u < nblocks) {
            auto tAv1 = metal::tensor((device half*)(X + (size_t)n0 * p.K + (b + 1u) * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
            auto tBv1 = metal::tensor(sa + 32u, extents_t(32, 64), strides_t{1, 72});
            op.run(tAv1, tBv1, ct_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint m_rem = min(64u, p.M - m0);
    device float* yp = Y + (size_t)n0 * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}


// ---- TensorOps grouped MoE ------------------------------------------------

struct MoeGatherParams {
    uint K;
    uint n_slots;
    uint pad0;
    uint pad1;
};

kernel void moe_gather_x_half(
    device const half* X [[buffer(0)]],
    device const uint* sorted_tokens [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant MoeGatherParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint pos = tg.y;
    const uint idx = sorted_tokens[pos];
    const uint tok = idx / p.n_slots;
    const device half* src = X + (size_t)tok * p.K;
    device half* dst = out + (size_t)pos * p.K;
    const uint k = (tg.x * 256u + tid) * 8u;
    if (k + 8u <= p.K) {
        *((device uint4*)(dst + k)) = *((const device uint4*)(src + k));
    } else if (k < p.K) {
        for (uint j = 0; j < 8u; ++j) {
            if (k + j < p.K) dst[k + j] = src[k + j];
        }
    }
}

struct MoeTileParams {
    uint n_expert;
    uint n_slots;
    uint n_assign;
    uint pad;
};

kernel void moe_tiles(
    device const uint* offsets [[buffer(0)]],
    device uint* tiles [[buffer(1)]],
    device uint* num_tiles [[buffer(2)]],
    constant MoeTileParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid != 0u) return;
    uint n16 = 0u;
    uint n32 = 0u;
    for (uint e = 0; e < p.n_expert; ++e) {
        const uint start = offsets[e];
        const uint count = offsets[e + 1u] - start;
        if (count == 0u || count > 16u) continue;
        tiles[n16 * 3u + 0u] = e;
        tiles[n16 * 3u + 1u] = start;
        tiles[n16 * 3u + 2u] = count;
        n16 += 1u;
    }
    for (uint e = 0; e < p.n_expert; ++e) {
        const uint start = offsets[e];
        const uint count = offsets[e + 1u] - start;
        if (count <= 16u) continue;
        for (uint t0 = 0; t0 < count; t0 += 32u) {
            const uint idx = n16 + n32;
            tiles[idx * 3u + 0u] = e;
            tiles[idx * 3u + 1u] = start + t0;
            tiles[idx * 3u + 2u] = min(32u, count - t0);
            n32 += 1u;
        }
    }
    num_tiles[0] = n16;
    num_tiles[1] = n32;
}

// Direct-to-fragment dequant: each simdgroup owns a 16-feature x 16-token
// matmul2d tile and decodes its Q4_0 weight block straight into the right-input
// cooperative tensor, skipping threadgroup staging and its barriers. The four
// simdgroups in a threadgroup cover 64 features (same grid as before).
template <typename Frag>
inline void q4r_decode_frag16(
    const device uchar* row0, const device uchar* row1, bool va, bool vb,
    uint K, uint b, uint widx, thread Frag& rg)
{
    const uint nb = K >> 5u;
    const uint g = b >> 3u;
    const uint bin = b & 7u;
    const uint ng = min(8u, nb - (g << 3u));
    const uint goff = g * 144u;
    uint w0 = 0u, w1 = 0u;
    half d0 = half(0.0f), d1 = half(0.0f);
    if (va) {
        const device uchar* p = row0 + goff;
        d0 = *((const device half*)(p + ng * 16u) + bin);
        w0 = *(const device uint*)(p + bin * 16u + widx * 4u);
    }
    if (vb) {
        const device uchar* p = row1 + goff;
        d1 = *((const device half*)(p + ng * 16u) + bin);
        w1 = *(const device uint*)(p + bin * 16u + widx * 4u);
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

template <typename Frag>
inline void q4r_decode_frag32(
    const device uchar* row0, const device uchar* row1,
    const device uchar* row2, const device uchar* row3,
    bool va, bool vb, bool vc, bool vd,
    uint K, uint b, uint widx, thread Frag& rg)
{
    const uint nb = K >> 5u;
    const uint g = b >> 3u;
    const uint bin = b & 7u;
    const uint ng = min(8u, nb - (g << 3u));
    const uint goff = g * 144u;
    uint w[4] = {0u, 0u, 0u, 0u};
    half d[4] = {half(0.0f), half(0.0f), half(0.0f), half(0.0f)};
    const device uchar* rp[4] = {row0, row1, row2, row3};
    const bool vv[4] = {va, vb, vc, vd};
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        if (vv[j]) {
            const device uchar* p = rp[j] + goff;
            d[j] = *((const device half*)(p + ng * 16u) + bin);
            w[j] = *(const device uint*)(p + bin * 16u + widx * 4u);
        }
    }
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        const half dj = d[j];
        const uint wj = w[j];
        const half2 sc = half2(dj, dj);
        const half2 bv = half2(half(-8.0f) * dj, half(-8.0f) * dj);
        const half2 p0 = sc * half2(half(wj & 0x000Fu), half((wj >> 8u) & 0x000Fu)) + bv;
        const half2 p1 = sc * half2(half((wj >> 16u) & 0x000Fu), half((wj >> 24u) & 0x000Fu)) + bv;
        const half2 p2 = sc * half2(half((wj >> 4u) & 0x000Fu), half((wj >> 12u) & 0x000Fu)) + bv;
        const half2 p3 = sc * half2(half((wj >> 20u) & 0x000Fu), half((wj >> 28u) & 0x000Fu)) + bv;
        const uint i = j * 4u;
        rg[i + 0u] = p0.x; rg[i + 1u] = p0.y; rg[i + 2u] = p1.x; rg[i + 3u] = p1.y;
        const uint k = i + 16u;
        rg[k + 0u] = p2.x; rg[k + 1u] = p2.y; rg[k + 2u] = p3.x; rg[k + 3u] = p3.y;
    }
}

kernel void moe_gu_grouped_tensor16(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* tiles [[buffer(3)]],
    device const uint* num_tiles [[buffer(4)]],
    constant MoeGroupGemmParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint tile = tg.y;
    if (tile >= num_tiles[0]) return;
    const uint m0 = (tg.x * 4u + sg) * 16u;
    if (m0 >= p.M) return;
    const uint e = tiles[tile * 3u + 0u];
    const uint start = tiles[tile * 3u + 1u];
    const uint n_tok = tiles[tile * 3u + 2u];
    const uint n_rem = min(16u, n_tok);
    const uint m_rem = min(16u, p.M - m0);
    const uint nblocks = p.K >> 5;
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
    const device uchar* We = W + (size_t)e * p.expert_bytes;
    const uint rs = nblocks * 18u;
    const uint nbase = ((lane >> 1u) & 3u) | ((lane >> 4u) << 2u);
    const uint ma = m0 + nbase;
    const uint mb = ma + 8u;
    const bool va = ma < p.M;
    const bool vb = mb < p.M;
    const device uchar* row0 = va ? We + (size_t)ma * rs : We;
    const device uchar* row1 = vb ? We + (size_t)mb * rs : We;
    const uint widx = (lane & 1u) | (((lane >> 3u) & 1u) << 1u);
    for (uint b = 0; b < nblocks; ++b) {
        q4r_decode_frag16(row0, row1, va, vb, p.K, b, widx, rg);
        auto tAv = metal::tensor((device half*)(X + (size_t)start * p.K + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        op.run(tAv, rg, ct_c);
    }
    device float* yp = Y + (size_t)start * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}

kernel void moe_down_grouped_tensor16(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device half* Y [[buffer(2)]],
    device const uint* tiles [[buffer(3)]],
    device const uint* num_tiles [[buffer(4)]],
    constant MoeGroupGemmParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint tile = tg.y;
    if (tile >= num_tiles[0]) return;
    const uint m0 = (tg.x * 4u + sg) * 16u;
    if (m0 >= p.M) return;
    const uint e = tiles[tile * 3u + 0u];
    const uint start = tiles[tile * 3u + 1u];
    const uint n_tok = tiles[tile * 3u + 2u];
    const uint n_rem = min(16u, n_tok);
    const uint m_rem = min(16u, p.M - m0);
    const uint nblocks = p.K >> 5;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 16, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto rg = op.template get_right_input_cooperative_tensor<half, half, half>();
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 16), strides_t{1, (int)p.K});
    using rgt_t = mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(rg)>;
    auto ct_c = op.template get_destination_cooperative_tensor<
        mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>, rgt_t, half>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    const device uchar* We = W + (size_t)e * p.expert_bytes;
    const uint rs = nblocks * 18u;
    const uint nbase = ((lane >> 1u) & 3u) | ((lane >> 4u) << 2u);
    const uint ma = m0 + nbase;
    const uint mb = ma + 8u;
    const bool va = ma < p.M;
    const bool vb = mb < p.M;
    const device uchar* row0 = va ? We + (size_t)ma * rs : We;
    const device uchar* row1 = vb ? We + (size_t)mb * rs : We;
    const uint widx = (lane & 1u) | (((lane >> 3u) & 1u) << 1u);
    for (uint b = 0; b < nblocks; ++b) {
        q4r_decode_frag16(row0, row1, va, vb, p.K, b, widx, rg);
        auto tAv = metal::tensor((device half*)(X + (size_t)start * p.K + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        op.run(tAv, rg, ct_c);
    }
    device half* yp = Y + (size_t)start * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}

kernel void moe_gu_grouped_tensor(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* tiles [[buffer(3)]],
    device const uint* num_tiles [[buffer(4)]],
    constant MoeGroupGemmParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint tile = tg.y;
    if (tile >= num_tiles[1]) return;
    const uint m0 = (tg.x * 4u + sg) * 16u;
    if (m0 >= p.M) return;
    const uint idx = num_tiles[0] + tile;
    const uint e = tiles[idx * 3u + 0u];
    const uint start = tiles[idx * 3u + 1u];
    const uint n_tok = tiles[idx * 3u + 2u];
    const uint n_rem = min(32u, n_tok);
    const uint m_rem = min(16u, p.M - m0);
    const uint nblocks = p.K >> 5;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 16, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto rg = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 32), strides_t{1, (int)p.K});
    using rgt_t = mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(rg)>;
    auto ct_c = op.template get_destination_cooperative_tensor<
        mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>, rgt_t, float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    const device uchar* We = W + (size_t)e * p.expert_bytes;
    const uint rs = nblocks * 18u;
    const uint nbase = ((lane >> 1u) & 3u) | ((lane >> 4u) << 2u);
    const uint ma = m0 + nbase;
    const uint mb = ma + 8u;
    const bool va = ma < p.M;
    const bool vb = mb < p.M;
    const device uchar* row0 = va ? We + (size_t)ma * rs : We;
    const device uchar* row1 = vb ? We + (size_t)mb * rs : We;
    const uint widx = (lane & 1u) | (((lane >> 3u) & 1u) << 1u);
    for (uint b = 0; b < nblocks; ++b) {
        q4r_decode_frag16(row0, row1, va, vb, p.K, b, widx, rg);
        auto tAv = metal::tensor((device half*)(X + (size_t)start * p.K + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        op.run(tAv, rg, ct_c);
    }
    device float* yp = Y + (size_t)start * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}

kernel void moe_down_grouped_tensor(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device half* Y [[buffer(2)]],
    device const uint* tiles [[buffer(3)]],
    device const uint* num_tiles [[buffer(4)]],
    constant MoeGroupGemmParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint tile = tg.y;
    if (tile >= num_tiles[1]) return;
    const uint m0 = (tg.x * 4u + sg) * 32u;
    if (m0 >= p.M) return;
    const uint idx = num_tiles[0] + tile;
    const uint e = tiles[idx * 3u + 0u];
    const uint start = tiles[idx * 3u + 1u];
    const uint n_tok = tiles[idx * 3u + 2u];
    const uint n_rem = min(32u, n_tok);
    const uint m_rem = min(32u, p.M - m0);
    const uint nblocks = p.K >> 5;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto rg = op.template get_right_input_cooperative_tensor<half, half, half>();
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 32), strides_t{1, (int)p.K});
    using rgt_t = mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(rg)>;
    auto ct_c = op.template get_destination_cooperative_tensor<
        mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>, rgt_t, half>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    const device uchar* We = W + (size_t)e * p.expert_bytes;
    const uint rs = nblocks * 18u;
    const uint nbase = ((lane >> 1u) & 3u) | ((lane >> 4u) << 2u);
    const uint m0r = m0 + nbase;
    const bool v0 = m0r < p.M, v1 = m0r + 8u < p.M, v2 = m0r + 16u < p.M, v3 = m0r + 24u < p.M;
    const device uchar* row0 = v0 ? We + (size_t)(m0r) * rs : We;
    const device uchar* row1 = v1 ? We + (size_t)(m0r + 8u) * rs : We;
    const device uchar* row2 = v2 ? We + (size_t)(m0r + 16u) * rs : We;
    const device uchar* row3 = v3 ? We + (size_t)(m0r + 24u) * rs : We;
    const uint widx = (lane & 1u) | (((lane >> 3u) & 1u) << 1u);
    for (uint b = 0; b < nblocks; ++b) {
        q4r_decode_frag32(row0, row1, row2, row3, v0, v1, v2, v3, p.K, b, widx, rg);
        auto tAv = metal::tensor((device half*)(X + (size_t)start * p.K + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        op.run(tAv, rg, ct_c);
    }
    device half* yp = Y + (size_t)start * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}

// 64-token grouped MoE gate_up / down using TensorOps 64x64x32 with BK=64.


// ---- fast batched attention (one simdgroup per head/token) ----------------

template <uint NQ>
inline void attn_fast_impl(
    const device float* qh,
    const device half* kh,
    const device half* vh,
    device float* oh,
    threadgroup float* scores,
    uint start,
    uint count,
    uint hd,
    float scale,
    uint lane)
{
    float qreg[NQ];
    #pragma unroll
    for (uint i = 0; i < NQ; ++i) qreg[i] = qh[lane + i * 32u];
    for (uint j = 0; j < count; ++j) {
        const device half* kj = kh + (size_t)(start + j) * hd;
        float dot = 0.0f;
        #pragma unroll
        for (uint i = 0; i < NQ; ++i) dot += qreg[i] * float(kj[lane + i * 32u]);
        dot = simd_sum(dot);
        if (lane == 0u) scores[j] = dot * scale;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY;
    for (uint j = lane; j < count; j += 32u) mx = max(mx, scores[j]);
    mx = simd_max(mx);
    float sum = 0.0f;
    for (uint j = lane; j < count; j += 32u) sum += exp(scores[j] - mx);
    sum = simd_sum(sum);
    const float inv = 1.0f / sum;
    float acc[NQ];
    #pragma unroll
    for (uint i = 0; i < NQ; ++i) acc[i] = 0.0f;
    for (uint j = 0; j < count; ++j) {
        const float w = exp(scores[j] - mx) * inv;
        const device half* vj = vh + (size_t)(start + j) * hd;
        #pragma unroll
        for (uint i = 0; i < NQ; ++i) acc[i] += w * float(vj[lane + i * 32u]);
    }
    #pragma unroll
    for (uint i = 0; i < NQ; ++i) oh[lane + i * 32u] = acc[i];
}

// ---- query-tiled attention: 16 query tokens share K/V tiles ----------------

template <uint NQ, uint KBLK>
inline void attn_tiled_impl(
    const device float* q,
    const device half* kcache,
    const device half* vcache,
    device float* out,
    device half* outh,
    threadgroup half* ktile,
    threadgroup half* vtile,
    uint h,
    uint q_base,
    uint n_tokens,
    uint pos0,
    uint window,
    uint max_ctx,
    uint hd,
    float scale,
    uint n_heads,
    uint n_kv_heads,
    uint sg,
    uint lane,
    uint tid)
{
    const uint group = n_heads / n_kv_heads;
    const uint kvh = h / group;
    const uint q_idx = q_base + sg;
    const bool active = q_idx < n_tokens;
    const uint pos = pos0 + q_idx;
    const uint n_kv = active ? (pos + 1u) : 0u;
    const uint start = (window > 0u && n_kv > window) ? (n_kv - window) : 0u;
    const device float* qh = q + ((size_t)q_idx * n_heads + h) * hd;
    const device half* kh = kcache + (size_t)kvh * max_ctx * hd;
    const device half* vh = vcache + (size_t)kvh * max_ctx * hd;
    device float* oh = out + ((size_t)q_idx * n_heads + h) * hd;
    device half* ohh = outh + ((size_t)q_idx * n_heads + h) * hd;
    float qreg[NQ];
    #pragma unroll
    for (uint i = 0; i < NQ; ++i) qreg[i] = active ? qh[lane + i * 32u] : 0.0f;
    float acc[NQ];
    #pragma unroll
    for (uint i = 0; i < NQ; ++i) acc[i] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const uint last_q = min(q_base + 15u, n_tokens - 1u);
    const uint last_nkv = pos0 + last_q + 1u;
    const uint block_start = (window > 0u && last_nkv > window) ? (last_nkv - window) : 0u;
    const uint block_end = last_nkv;
    const uint nthreads = 512u;
    for (uint j0 = block_start; j0 < block_end; j0 += KBLK) {
        const uint kcount = min(KBLK, block_end - j0);
        for (uint idx = tid; idx < KBLK * hd; idx += nthreads) {
            const uint kk = idx / hd;
            const uint d = idx % hd;
            ktile[kk * hd + (d % 32u) * NQ + (d / 32u)] = (kk < kcount) ? kh[(size_t)(j0 + kk) * hd + d] : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc[KBLK];
        #pragma unroll
        for (uint kk = 0; kk < KBLK; ++kk) {
            const uint j = j0 + kk;
            if (active && j >= start && j < n_kv) {
                float dot = 0.0f;
                const threadgroup half* kj = ktile + kk * hd + lane * NQ;
                #pragma unroll
                for (uint i = 0; i < NQ; ++i) dot += qreg[i] * float(kj[i]);
                dot = simd_sum(dot);
                sc[kk] = dot * scale;
            } else {
                sc[kk] = -INFINITY;
            }
        }
        float mt = -INFINITY;
        #pragma unroll
        for (uint kk = 0; kk < KBLK; ++kk) mt = max(mt, sc[kk]);
        const float m_new = max(m, mt);
        const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float psum = 0.0f;
        float p[KBLK];
        #pragma unroll
        for (uint kk = 0; kk < KBLK; ++kk) {
            p[kk] = (sc[kk] == -INFINITY) ? 0.0f : exp(sc[kk] - m_new);
            psum += p[kk];
        }
        l = l * alpha + psum;
        #pragma unroll
        for (uint i = 0; i < NQ; ++i) acc[i] *= alpha;
        m = m_new;
        for (uint idx = tid; idx < KBLK * hd; idx += nthreads) {
            const uint kk = idx / hd;
            const uint d = idx % hd;
            vtile[kk * hd + (d % 32u) * NQ + (d / 32u)] = (kk < kcount) ? vh[(size_t)(j0 + kk) * hd + d] : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < KBLK; ++kk) {
            const float w = p[kk];
            if (w != 0.0f) {
                const threadgroup half* vj = vtile + kk * hd + lane * NQ;
                #pragma unroll
                for (uint i = 0; i < NQ; ++i) acc[i] += w * float(vj[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        const float inv = 1.0f / l;
        #pragma unroll
        for (uint i = 0; i < NQ; ++i) {
            const float v = acc[i] * inv;
            oh[lane + i * 32u] = v;
            ohh[lane + i * 32u] = half(v);
        }
    }
}

kernel void attention_batch_tiled(
    device const float* q [[buffer(0)]],
    device const half* kcache [[buffer(1)]],
    device const half* vcache [[buffer(2)]],
    device float* out [[buffer(3)]],
    device half* outh [[buffer(4)]],
    constant AttnBatchParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint q_base = tg.y * 16u;
    const uint hd = p.head_dim;
    const uint n_tokens = p.pad;
    if (hd == 256u) {
        threadgroup half ktile[4 * 256];
        threadgroup half vtile[4 * 256];
        attn_tiled_impl<8, 4>(q, kcache, vcache, out, outh, ktile, vtile, h, q_base, n_tokens, p.pos0, p.window, p.max_ctx, hd, p.scale, p.n_heads, p.n_kv_heads, sg, lane, tid);
    } else {
        threadgroup half ktile[4 * 512];
        threadgroup half vtile[4 * 512];
        attn_tiled_impl<16, 4>(q, kcache, vcache, out, outh, ktile, vtile, h, q_base, n_tokens, p.pos0, p.window, p.max_ctx, hd, p.scale, p.n_heads, p.n_kv_heads, sg, lane, tid);
    }
}

// ---- TensorOps 3-kernel attention -----------------------------------------

struct AttnQkParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint N;
    uint max_ctx;
    uint pad;
};

kernel void attn_qk_tensor(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device float* S [[buffer(2)]],
    constant AttnQkParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const uint h = tg.x;
    const uint qt = tg.y;
    const uint kt = tg.z;
    const uint q0 = qt * 32u;
    const uint k0 = kt * 32u;
    if (k0 > q0 + 31u) return;
    const uint group = p.n_head / p.n_kv;
    const uint kvh = h / group;
    const uint hd = p.hd;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, static_cast<int>(metal::dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto tQ = metal::tensor((device half*)(Q + (size_t)q0 * p.n_head * hd + (size_t)h * hd),
        extents_t((int)hd, 32), strides_t{1, (int)(p.n_head * hd)});
    auto tK = metal::tensor((device half*)(K + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd),
        extents_t((int)hd, 32), strides_t{1, (int)hd});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    op.run(tQ, tK, ct_c);
    device float* sp = S + (size_t)h * p.pad * p.pad + (size_t)q0 * p.pad + k0;
    auto tD = metal::tensor(sp, extents_t(32, 32), strides_t{1, (int)p.pad});
    ct_c.store(tD);
}

kernel void attn_qk_tensor128(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device float* S [[buffer(2)]],
    constant AttnQkParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const uint h = tg.x;
    const uint qt = tg.y;
    const uint kt = tg.z;
    const uint q0 = qt * 32u;
    const uint k0 = kt * 128u;
    if (k0 > q0 + 31u) return;
    const uint group = p.n_head / p.n_kv;
    const uint kvh = h / group;
    const uint hd = p.hd;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 128, static_cast<int>(metal::dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto tQ = metal::tensor((device half*)(Q + (size_t)q0 * p.n_head * hd + (size_t)h * hd),
        extents_t((int)hd, 32), strides_t{1, (int)(p.n_head * hd)});
    auto tK = metal::tensor((device half*)(K + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd),
        extents_t((int)hd, 128), strides_t{1, (int)hd});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    op.run(tQ, tK, ct_c);
    device float* sp = S + (size_t)h * p.pad * p.pad + (size_t)q0 * p.pad + k0;
    auto tD = metal::tensor(sp, extents_t(128, 32), strides_t{1, (int)p.pad});
    ct_c.store(tD);
}

kernel void attn_qk_tensor64(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device float* S [[buffer(2)]],
    constant AttnQkParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const uint h = tg.x;
    const uint qt = tg.y;
    const uint kt = tg.z;
    const uint q0 = qt * 32u;
    const uint k0 = kt * 64u;
    if (k0 > q0 + 31u) return;
    const uint group = p.n_head / p.n_kv;
    const uint kvh = h / group;
    const uint hd = p.hd;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, static_cast<int>(metal::dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto tQ = metal::tensor((device half*)(Q + (size_t)q0 * p.n_head * hd + (size_t)h * hd),
        extents_t((int)hd, 32), strides_t{1, (int)(p.n_head * hd)});
    auto tK = metal::tensor((device half*)(K + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd),
        extents_t((int)hd, 64), strides_t{1, (int)hd});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    op.run(tQ, tK, ct_c);
    device float* sp = S + (size_t)h * p.pad * p.pad + (size_t)q0 * p.pad + k0;
    auto tD = metal::tensor(sp, extents_t(64, 32), strides_t{1, (int)p.pad});
    ct_c.store(tD);
}

struct AttnSoftmaxParams {
    uint N;
    uint scale_bits;
    uint pad0;
    uint pad1;
};

kernel void attn_softmax(
    device const float* S [[buffer(0)]],
    device half* P [[buffer(1)]],
    constant AttnSoftmaxParams& p [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint q = tg.y;
    const uint N = p.N;
    const uint pad = p.pad0;
    const uint kend = min(((q >> 5u) + 1u) << 5u, N);
    const float scale = as_type<float>(p.scale_bits);
    const device float* srow = S + ((size_t)h * pad + q) * pad;
    device half* prow = P + ((size_t)h * pad + q) * pad;
    threadgroup float scores[1024];
    threadgroup float red[8];
    float mx = -INFINITY;
    for (uint k = tid; k < kend; k += 256u) {
        const float v = (k <= q) ? (srow[k] * scale) : -INFINITY;
        scores[k] = v;
        mx = max(mx, v);
    }
    mx = simd_max(mx);
    if (lane == 0u) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? red[lane] : -INFINITY;
        v = simd_max(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint k = tid; k < kend; k += 256u) {
        const float e = (k <= q) ? exp(scores[k] - mx) : 0.0f;
        scores[k] = e;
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
    const float inv = 1.0f / red[0];
    for (uint k = tid; k < kend; k += 256u) {
        prow[k] = half(scores[k] * inv);
    }
}

struct AttnPvParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint N;
    uint max_ctx;
    uint pad;
};

kernel void attn_pv_tensor(
    device const half* P [[buffer(0)]],
    device const half* V [[buffer(1)]],
    device float* O [[buffer(2)]],
    device half* Oh [[buffer(3)]],
    constant AttnPvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const uint h = tg.x;
    const uint qt = tg.y;
    const uint dt = tg.z;
    const uint q0 = qt * 32u;
    const uint d0 = dt * 64u;
    const uint group = p.n_head / p.n_kv;
    const uint kvh = h / group;
    const uint hd = p.hd;
    const uint K = min(q0 + 32u, p.N);
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, static_cast<int>(metal::dynamic_extent), false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto tP = metal::tensor((device half*)(P + (size_t)h * p.pad * p.pad + (size_t)q0 * p.pad),
        extents_t((int)K, 32), strides_t{1, (int)p.pad});
    auto tV = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd + d0),
        extents_t(64, (int)K), strides_t{1, (int)hd});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    op.run(tP, tV, ct_c);
    device float* op_ = O + (size_t)q0 * p.n_head * hd + (size_t)h * hd + d0;
    auto tD = metal::tensor(op_, extents_t(64, 32), strides_t{1, (int)(p.n_head * hd)});
    ct_c.store(tD);
    auto ct_h = op.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), half>();
    for (uint i = 0; i < ct_h.get_capacity(); ++i) ct_h[i] = half(ct_c[i]);
    device half* oph = Oh + (size_t)q0 * p.n_head * hd + (size_t)h * hd + d0;
    auto tDh = metal::tensor(oph, extents_t(64, 32), strides_t{1, (int)(p.n_head * hd)});
    ct_h.store(tDh);
}


// ---- Fused online-softmax FlashAttention (TensorOps matmul2d) -------------

struct G4AttnFlashParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint N;
    uint max_ctx;
    uint base_pos;
    uint scale_bits;
    uint window;
};

// Fused causal + sliding-window prefill attention for head_dim 256: one
// 128-thread threadgroup handles 32 queries of one head with in-threadgroup
// online softmax over 64-key tiles and no global S/P scratch.
kernel void g4_attn_flash(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device half* Oh [[buffer(3)]],
    constant G4AttnFlashParams& p [[buffer(4)]],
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
    auto tVd = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd),
        extents_t(64, 64), strides_t{1, (int)hd});
    auto O0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVd), float>();
    auto O1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVd), float>();
    auto O2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVd), float>();
    auto O3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVd), float>();
    for (uint i = 0; i < O0.get_capacity(); ++i) {
        O0[i] = 0.0f; O1[i] = 0.0f; O2[i] = 0.0f; O3[i] = 0.0f;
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
        auto tK = metal::tensor((device half*)(K + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd),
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
                O0[i] *= a; O1[i] *= a; O2[i] *= a; O3[i] *= a;
            }
        }
        const uint k_rem = min(64u, p.base_pos + p.N - k0);
        auto tV0 = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd + 0u),
            extents_t(64, (int)k_rem), strides_t{1, (int)hd});
        auto tV1 = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd + 64u),
            extents_t(64, (int)k_rem), strides_t{1, (int)hd});
        auto tV2 = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd + 128u),
            extents_t(64, (int)k_rem), strides_t{1, (int)hd});
        auto tV3 = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd + 192u),
            extents_t(64, (int)k_rem), strides_t{1, (int)hd});
        op_pv.run(tP, tV0, O0);
        op_pv.run(tP, tV1, O1);
        op_pv.run(tP, tV2, O2);
        op_pv.run(tP, tV3, O3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #define G4_FLASH_STORE(O, DOFF) \
        for (uint i = 0; i < (O).get_capacity(); ++i) { \
            if ((O).is_valid_element(i)) { \
                auto ix = (O).get_multidimensional_index(i); \
                const uint r = ix[1]; \
                const uint qp = q0 + r; \
                if (qp < p.N) { \
                    const size_t off = ((size_t)qp * p.n_head + h) * hd + (DOFF) + ix[0]; \
                    Oh[off] = half((O)[i] / tg_l[r]); \
                } \
            } \
        }
    G4_FLASH_STORE(O0, 0u)
    G4_FLASH_STORE(O1, 64u)
    G4_FLASH_STORE(O2, 128u)
    G4_FLASH_STORE(O3, 192u)
    #undef G4_FLASH_STORE
}

// Fused causal prefill attention for head_dim 512 (Gemma-4 full-attention
// layers): same online-softmax scheme with eight 64-column PV tiles.
kernel void g4_attn_flash512(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device half* Oh [[buffer(3)]],
    constant G4AttnFlashParams& p [[buffer(4)]],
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
    auto tVd = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd),
        extents_t(64, 64), strides_t{1, (int)hd});
    auto O0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVd), float>();
    auto O1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVd), float>();
    auto O2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVd), float>();
    auto O3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVd), float>();
    auto O4 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVd), float>();
    auto O5 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVd), float>();
    auto O6 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVd), float>();
    auto O7 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tVd), float>();
    for (uint i = 0; i < O0.get_capacity(); ++i) {
        O0[i] = 0.0f; O1[i] = 0.0f; O2[i] = 0.0f; O3[i] = 0.0f; O4[i] = 0.0f; O5[i] = 0.0f; O6[i] = 0.0f; O7[i] = 0.0f;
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
        auto tK = metal::tensor((device half*)(K + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd),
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
                O0[i] *= a; O1[i] *= a; O2[i] *= a; O3[i] *= a; O4[i] *= a; O5[i] *= a; O6[i] *= a; O7[i] *= a;
            }
        }
        const uint k_rem = min(64u, p.base_pos + p.N - k0);
        auto tV0 = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd + 0u),
            extents_t(64, (int)k_rem), strides_t{1, (int)hd});
        auto tV1 = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd + 64u),
            extents_t(64, (int)k_rem), strides_t{1, (int)hd});
        auto tV2 = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd + 128u),
            extents_t(64, (int)k_rem), strides_t{1, (int)hd});
        auto tV3 = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd + 192u),
            extents_t(64, (int)k_rem), strides_t{1, (int)hd});
        auto tV4 = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd + 256u),
            extents_t(64, (int)k_rem), strides_t{1, (int)hd});
        auto tV5 = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd + 320u),
            extents_t(64, (int)k_rem), strides_t{1, (int)hd});
        auto tV6 = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd + 384u),
            extents_t(64, (int)k_rem), strides_t{1, (int)hd});
        auto tV7 = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd + 448u),
            extents_t(64, (int)k_rem), strides_t{1, (int)hd});
        op_pv.run(tP, tV0, O0);
        op_pv.run(tP, tV1, O1);
        op_pv.run(tP, tV2, O2);
        op_pv.run(tP, tV3, O3);
        op_pv.run(tP, tV4, O4);
        op_pv.run(tP, tV5, O5);
        op_pv.run(tP, tV6, O6);
        op_pv.run(tP, tV7, O7);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #define G4_FLASH_STORE(O, DOFF) \
        for (uint i = 0; i < (O).get_capacity(); ++i) { \
            if ((O).is_valid_element(i)) { \
                auto ix = (O).get_multidimensional_index(i); \
                const uint r = ix[1]; \
                const uint qp = q0 + r; \
                if (qp < p.N) { \
                    const size_t off = ((size_t)qp * p.n_head + h) * hd + (DOFF) + ix[0]; \
                    Oh[off] = half((O)[i] / tg_l[r]); \
                } \
            } \
        }
    G4_FLASH_STORE(O0, 0u)
    G4_FLASH_STORE(O1, 64u)
    G4_FLASH_STORE(O2, 128u)
    G4_FLASH_STORE(O3, 192u)
    G4_FLASH_STORE(O4, 256u)
    G4_FLASH_STORE(O5, 320u)
    G4_FLASH_STORE(O6, 384u)
    G4_FLASH_STORE(O7, 448u)
    #undef G4_FLASH_STORE
}

// ---- Q4_0 output head (converted from the Q8_0 tied embedding) ------------

kernel void q8_to_q4(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant uint& nblocks [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= nblocks) return;
    const device uchar* sb = src + (size_t)gid * 34u;
    device uchar* db = dst + (size_t)gid * 18u;
    const half d8 = *(const device half*)sb;
    const device char* qs = (const device char*)(sb + 2u);
    int maxq = 0;
    #pragma unroll
    for (uint j = 0; j < 32u; ++j) {
        const int v = int(qs[j]);
        const int a = (v < 0) ? -v : v;
        maxq = max(maxq, a);
    }
    const float scale = (maxq > 0) ? (float(maxq) / 8.0f) : 1.0f;
    *(device half*)db = (maxq > 0) ? half(float(d8) * scale) : half(0.0f);
    device uchar* out = db + 2u;
    #pragma unroll
    for (uint j = 0; j < 16u; ++j) {
        int lo = int(round(float(qs[j]) / scale));
        int hi = int(round(float(qs[j + 16u]) / scale));
        lo = max(-8, min(7, lo));
        hi = max(-8, min(7, hi));
        out[j] = uchar((lo + 8) | ((hi + 8) << 4));
    }
}

kernel void gemv_q4_0_f32x_softcap(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float*       Y [[buffer(2)]],
    constant GemvCapParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg * 4u + sg;
    if (row >= p.M) return;
    const uint nblocks = p.K >> 5;
    const device uchar* wrow = W + (size_t)row * p.row_stride;
    float acc = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const device uchar* blk = wrow + (size_t)b * 18u;
        const half d = *(const device half*)blk;
        const device ushort* qs = (const device ushort*)(blk + 2u);
        const device float* xb = X + ((size_t)b << 5);
        float sum = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            const ushort q = qs[j];
            const uint b0 = q & 0xFFu;
            const uint b1 = q >> 8;
            const uint i = j * 2u;
            sum += (float(b0 & 0x0Fu) - 8.0f) * xb[i];
            sum += (float(b0 >> 4) - 8.0f) * xb[i + 16u];
            sum += (float(b1 & 0x0Fu) - 8.0f) * xb[i + 1u];
            sum += (float(b1 >> 4) - 8.0f) * xb[i + 17u];
        }
        acc += sum * float(d);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = tanh_safe(acc / p.cap) * p.cap;
}

// ---- feature taps and batched argmax (speculative verification) ------------

struct TapParams {
    uint K;
    uint n_taps;
    uint tap;
    uint pad;
};

kernel void tap_copy(
    device const float* x [[buffer(0)]],
    device float* feats [[buffer(1)]],
    constant TapParams& p [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint row = tg.x;
    const device float* src = x + (size_t)row * p.K;
    device float* dst = feats + (size_t)row * p.n_taps * p.K + (size_t)p.tap * p.K;
    for (uint i = tid; i < p.K; i += 256u) dst[i] = src[i];
}

kernel void softcap_rows(
    device float* logits [[buffer(0)]],
    constant SoftcapParams& p [[buffer(1)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint idx = tg.x * 256u + tid;
    if (idx >= p.n) return;
    logits[idx] = tanh_safe(logits[idx] / p.cap) * p.cap;
}

struct ArgmaxRowsParams {
    uint n_vocab;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void argmax_rows(
    device const float* logits [[buffer(0)]],
    device uint* out [[buffer(1)]],
    constant ArgmaxRowsParams& p [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint row = tg.x;
    const device float* s = logits + (size_t)row * p.n_vocab;
    float best = -INFINITY;
    uint bidx = 0u;
    for (uint i = tid; i < p.n_vocab; i += 256u) {
        const float v = s[i];
        if (v > best) { best = v; bidx = i; }
    }
    threadgroup float bval[256];
    threadgroup uint bid[256];
    bval[tid] = best;
    bid[tid] = bidx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1) {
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

// ---- small-batch dense GEMV (reuse weights across N <= 16 tokens) ----------

struct BatchGemvParams {
    uint M;
    uint N;
    uint K;
    uint row_stride;
};

template <uint NB>
inline void gemv_q4_batch_impl(
    const device uchar* W,
    const device half* X,
    device float* Y,
    constant BatchGemvParams& p,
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
        if (lane == 0u && n < p.N) {
            Y[(size_t)n * p.M + row] = acc[n];
        }
    }
}

kernel void gemv_q4_0_batch4(device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]], constant BatchGemvParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) gemv_q4_batch_impl<4>(W, X, Y, p, row, lane);
}
kernel void gemv_q4_0_batch8(device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]], constant BatchGemvParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) gemv_q4_batch_impl<8>(W, X, Y, p, row, lane);
}
kernel void gemv_q4_0_batch16(device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]], constant BatchGemvParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) gemv_q4_batch_impl<16>(W, X, Y, p, row, lane);
}

// ---- float-activation small-batch dense GEMV ------------------------------
// Same per-token accumulation order as gemv_q4_0_f32x so B-token rows match
// the B=1 decode path bitwise.
template <uint NB>
inline void gemv_q4_f32_batch_impl(
    const device uchar* W,
    const device float* X,
    device float* Y,
    constant BatchGemvParams& p,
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
        #pragma unroll
        for (uint n = 0; n < NB; ++n) {
            const device float* xb = X + (size_t)n * p.K + ((size_t)b << 5u);
            float sum = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                const ushort q = qs[j];
                const uint b0 = q & 0xFFu;
                const uint b1 = q >> 8;
                const uint i = j * 2u;
                sum += (float(b0 & 0x0Fu) - 8.0f) * xb[i];
                sum += (float(b0 >> 4) - 8.0f) * xb[i + 16u];
                sum += (float(b1 & 0x0Fu) - 8.0f) * xb[i + 1u];
                sum += (float(b1 >> 4) - 8.0f) * xb[i + 17u];
            }
            acc[n] += sum * float(d);
        }
    }
    #pragma unroll
    for (uint n = 0; n < NB; ++n) {
        acc[n] = simd_sum(acc[n]);
        if (lane == 0u && n < p.N) {
            Y[(size_t)n * p.M + row] = acc[n];
        }
    }
}

kernel void gemv_q4_0_f32x_batch4(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], constant BatchGemvParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) gemv_q4_f32_batch_impl<4>(W, X, Y, p, row, lane);
}
kernel void gemv_q4_0_f32x_batch2(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], constant BatchGemvParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) gemv_q4_f32_batch_impl<2>(W, X, Y, p, row, lane);
}
kernel void gemv_q4_0_f32x_batch8(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], constant BatchGemvParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) gemv_q4_f32_batch_impl<8>(W, X, Y, p, row, lane);
}

// ---- small-batch router GEMV (W f32 [M,K], X half [N,K]) ------------------

struct RouterBatchParams {
    uint M;
    uint N;
    uint K;
    uint pad;
};

template <uint NB>
inline void router_batch_impl(
    const device float* W,
    const device half* X,
    device float* Y,
    constant RouterBatchParams& p,
    threadgroup float* red,
    uint row,
    uint tid,
    uint lane,
    uint sg)
{
    const device float* wr = W + (size_t)row * p.K;
    float acc[NB];
    #pragma unroll
    for (uint n = 0; n < NB; ++n) acc[n] = 0.0f;
    for (uint k = tid; k < p.K; k += 128u) {
        const float w = wr[k];
        #pragma unroll
        for (uint n = 0; n < NB; ++n) {
            acc[n] += w * float(X[(size_t)n * p.K + k]);
        }
    }
    #pragma unroll
    for (uint n = 0; n < NB; ++n) {
        const float v = simd_sum(acc[n]);
        if (lane == 0u) red[n * 4u + sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        #pragma unroll
        for (uint n = 0; n < NB; ++n) {
            if (n < p.N) {
                Y[(size_t)n * p.M + row] = red[n * 4u + 0u] + red[n * 4u + 1u] + red[n * 4u + 2u] + red[n * 4u + 3u];
            }
        }
    }
}

kernel void router_gemv_batch4(device const float* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]], constant RouterBatchParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[16];
    if (tg.x < p.M) router_batch_impl<4>(W, X, Y, p, red, tg.x, tid, lane, sg);
}
kernel void router_gemv_batch8(device const float* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]], constant RouterBatchParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[32];
    if (tg.x < p.M) router_batch_impl<8>(W, X, Y, p, red, tg.x, tid, lane, sg);
}
kernel void router_gemv_batch16(device const float* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]], constant RouterBatchParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[64];
    if (tg.x < p.M) router_batch_impl<16>(W, X, Y, p, red, tg.x, tid, lane, sg);
}

// Per-token router GEMV over half router weights: grid = ((M+7)/8, B).
// Each threadgroup row computes one token with the same math as router_gemv.
inline void router_half_f32_seq_impl(
    const device half* W,
    const device float* X,
    device float* Y,
    constant RouterBatchParams& p,
    uint row,
    uint seq,
    uint lane)
{
    if (seq >= p.N) return;
    const uint n = p.K;
    const device uint4* wr8 = (const device uint4*)(W + (size_t)row * n);
    const device float4* x4 = (const device float4*)(X + (size_t)seq * n);
    const uint n8 = n >> 3;
    float4 acc = float4(0.0f);
    for (uint i = lane; i < n8; i += 32u) {
        const uint4 raw = wr8[i];
        const half4 a = as_type<half4>(raw.xy);
        const half4 b = as_type<half4>(raw.zw);
        const float4 t0 = x4[2u * i];
        const float4 t1 = x4[2u * i + 1u];
        acc.x += float(a.x) * t0.x + float(b.x) * t1.x;
        acc.y += float(a.y) * t0.y + float(b.y) * t1.y;
        acc.z += float(a.z) * t0.z + float(b.z) * t1.z;
        acc.w += float(a.w) * t0.w + float(b.w) * t1.w;
    }
    float accf = acc.x + acc.y + acc.z + acc.w;
    accf = simd_sum(accf);
    if (lane == 0u) Y[(size_t)seq * p.M + row] = accf;
}

kernel void router_gemv_half_f32_batch4(device const half* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], constant RouterBatchParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 8u + sg;
    if (row < p.M) router_half_f32_seq_impl(W, X, Y, p, row, tg.y, lane);
}
kernel void router_gemv_half_f32_batch8(device const half* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], constant RouterBatchParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 8u + sg;
    if (row < p.M) router_half_f32_seq_impl(W, X, Y, p, row, tg.y, lane);
}

// ---- small-batch grouped MoE GEMV -----------------------------------------

template <bool OUT_HALF>
inline void moe_gemv_rows4(
    const device uchar* W,
    const device half* X,
    device float* Yf,
    device half* Yh,
    constant MoeGroupGemmParams& p,
    uint e,
    uint start,
    uint n_tok,
    uint row_base,
    uint lane,
    uint M)
{
    const uint nblocks = p.K >> 5u;
    const device uchar* We = W + (size_t)e * p.expert_bytes;
    if (n_tok == 1u) {
        const device half* xr = X + (size_t)start * p.K;
        float acc[4];
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) acc[r] = 0.0f;
        const uint tasks = 4u * nblocks;
        for (uint t = lane; t < tasks; t += 32u) {
            const uint r = t / nblocks;
            const uint b = t - r * nblocks;
            const uint row = row_base + r;
            if (row < M) {
                const half d = q4r_scale(We, p.M, p.K, row, b);
                const uint4 q4 = q4r_qs(We, p.K, row, b);
                ushort qs[8];
                q4r_unpack(q4, qs);
                const device half2* xh = (const device half2*)(xr + ((size_t)b << 5u));
                float sum = 0.0f;
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    const ushort q = qs[j];
                    const uint b0 = q & 0xFFu;
                    const uint b1 = q >> 8;
                    const float2 a = float2(xh[j]);
                    const float2 c = float2(xh[8u + j]);
                    sum += (float(b0 & 0x0Fu) - 8.0f) * a.x;
                    sum += (float(b0 >> 4) - 8.0f) * c.x;
                    sum += (float(b1 & 0x0Fu) - 8.0f) * a.y;
                    sum += (float(b1 >> 4) - 8.0f) * c.y;
                }
                acc[r] += sum * float(d);
            }
        }
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            const float v = simd_sum(acc[r]);
            const uint row = row_base + r;
            if (lane == 0u && row < M) {
                if (OUT_HALF) Yh[(size_t)start * p.M + row] = half(v);
                else Yf[(size_t)start * p.M + row] = v;
            }
        }
        return;
    }
    for (uint rr = 0; rr < 4u; ++rr) {
        const uint row = row_base + rr;
        if (row >= M) continue;
        float acc[8];
        #pragma unroll
        for (uint n = 0; n < 8u; ++n) acc[n] = 0.0f;
        for (uint b = lane; b < nblocks; b += 32u) {
            const half d = q4r_scale(We, p.M, p.K, row, b);
            const uint4 q4 = q4r_qs(We, p.K, row, b);
            ushort q[8];
            q4r_unpack(q4, q);
            const float df = float(d);
            #pragma unroll
            for (uint n = 0; n < 16u; ++n) {
                if (n < n_tok) {
                    const device half2* xh = (const device half2*)(X + (size_t)(start + n) * p.K + ((size_t)b << 5u));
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
        }
        #pragma unroll
        for (uint n = 0; n < 16u; ++n) {
            if (n < n_tok) {
                const float v = simd_sum(acc[n]);
                if (lane == 0u) {
                    if (OUT_HALF) Yh[(size_t)(start + n) * p.M + row] = half(v);
                    else Yf[(size_t)(start + n) * p.M + row] = v;
                }
            }
        }
    }
}

kernel void moe_gu_grouped_gemv(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* tiles [[buffer(3)]],
    device const uint* num_tiles [[buffer(4)]],
    constant MoeGroupGemmParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint tile = tg.y;
    if (tile >= num_tiles[0]) return;
    const uint e = tiles[tile * 3u];
    const uint start = tiles[tile * 3u + 1u];
    const uint n_tok = tiles[tile * 3u + 2u];
    const uint row = tg.x * 16u + sg * 4u;
    if (row < p.M) moe_gemv_rows4<false>(W, X, Y, nullptr, p, e, start, n_tok, row, lane, p.M);
}

kernel void moe_down_grouped_gemv(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device half* Y [[buffer(2)]],
    device const uint* tiles [[buffer(3)]],
    device const uint* num_tiles [[buffer(4)]],
    constant MoeGroupGemmParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint tile = tg.y;
    if (tile >= num_tiles[0]) return;
    const uint e = tiles[tile * 3u];
    const uint start = tiles[tile * 3u + 1u];
    const uint n_tok = tiles[tile * 3u + 2u];
    const uint row = tg.x * 16u + sg * 4u;
    if (row < p.M) moe_gemv_rows4<true>(W, X, nullptr, Y, p, e, start, n_tok, row, lane, p.M);
}

struct MoeGatherF32Params {
    uint K;
    uint n_slots;
    uint pad0;
    uint pad1;
};

kernel void moe_gather_x_f32(
    device const float* X [[buffer(0)]],
    device const uint* sorted_tokens [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MoeGatherF32Params& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint pos = tg.y;
    const uint idx = sorted_tokens[pos];
    const uint tok = idx / p.n_slots;
    const device float* src = X + (size_t)tok * p.K;
    device float* dst = out + (size_t)pos * p.K;
    const uint k = (tg.x * 256u + tid) * 4u;
    if (k + 4u <= p.K) {
        *((device float4*)(dst + k)) = *((const device float4*)(src + k));
    } else if (k < p.K) {
        for (uint j = 0; j < 4u; ++j) {
            if (k + j < p.K) dst[k + j] = src[k + j];
        }
    }
}

template <bool WEIGHTED>
inline void moe_gemv_row_f32(
    const device uchar* W,
    const device float* X,
    device float* Y,
    const device float* wts,
    constant MoeGroupGemmParams& p,
    uint e,
    uint start,
    uint n_tok,
    uint row,
    uint lane,
    uint M)
{
    const uint nblocks = p.K >> 5u;
    const device uchar* We = W + (size_t)e * p.expert_bytes;
    float acc[8];
    #pragma unroll
    for (uint n = 0; n < 8u; ++n) acc[n] = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const half d = q4r_scale(We, p.M, p.K, row, b);
        const uint4 q4 = q4r_qs(We, p.K, row, b);
        ushort qs[8];
        q4r_unpack(q4, qs);
        #pragma unroll
        for (uint n = 0; n < 8u; ++n) {
            if (n < n_tok) {
                const device float* xb = X + (size_t)(start + n) * p.K + ((size_t)b << 5u);
                float sum = 0.0f;
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    const ushort q = qs[j];
                    const uint b0 = q & 0xFFu;
                    const uint b1 = q >> 8;
                    const uint i = j * 2u;
                    sum += (float(b0 & 0x0Fu) - 8.0f) * xb[i];
                    sum += (float(b0 >> 4) - 8.0f) * xb[i + 16u];
                    sum += (float(b1 & 0x0Fu) - 8.0f) * xb[i + 1u];
                    sum += (float(b1 >> 4) - 8.0f) * xb[i + 17u];
                }
                acc[n] += sum * float(d);
            }
        }
    }
    #pragma unroll
    for (uint n = 0; n < 8u; ++n) {
        if (n < n_tok) {
            float v = simd_sum(acc[n]);
            if (lane == 0u) {
                if (WEIGHTED) v *= wts[start + n];
                Y[(size_t)(start + n) * M + row] = v;
            }
        }
    }
}

kernel void moe_gu_grouped_gemv_f32(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* tiles [[buffer(3)]],
    device const uint* num_tiles [[buffer(4)]],
    constant MoeGroupGemmParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint tile = tg.y;
    if (tile >= num_tiles[0]) return;
    const uint e = tiles[tile * 3u];
    const uint start = tiles[tile * 3u + 1u];
    const uint n_tok = tiles[tile * 3u + 2u];
    const uint row = tg.x * 4u + sg;
    if (row < p.M) moe_gemv_row_f32<false>(W, X, Y, nullptr, p, e, start, n_tok, row, lane, p.M);
}

kernel void moe_down_grouped_gemv_f32(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* tiles [[buffer(3)]],
    device const uint* num_tiles [[buffer(4)]],
    device const float* sorted_weights [[buffer(5)]],
    constant MoeGroupGemmParams& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint tile = tg.y;
    if (tile >= num_tiles[0]) return;
    const uint e = tiles[tile * 3u];
    const uint start = tiles[tile * 3u + 1u];
    const uint n_tok = tiles[tile * 3u + 2u];
    const uint row = tg.x * 4u + sg;
    if (row < p.M) moe_gemv_row_f32<true>(W, X, Y, sorted_weights, p, e, start, n_tok, row, lane, p.M);
}
