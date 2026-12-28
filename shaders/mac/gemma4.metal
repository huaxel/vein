// gemma-4-26B-A4B forward-pass kernels for vein on Metal.
//
// Activations are f32 throughout (small: 2816 floats = 11 KB, cache-resident);
// weights stay in their GGUF quantized layout and are read directly from the
// mmap'd file. All kernels take explicit byte offsets / base pointers so one
// MTLBuffer wraps the whole model file.

#include <metal_stdlib>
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

kernel void add_inplace(
    device float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) a[gid] += b[gid];
}

kernel void mul_inplace(
    device float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) a[gid] *= b[gid];
}

struct ScaleParams {
    float s;
    uint n;
};

kernel void scale_inplace(
    device float* a [[buffer(0)]],
    constant ScaleParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) a[gid] *= p.s;
}

kernel void copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) dst[gid] = src[gid];
}

struct SoftcapParams {
    float cap;
    uint n;
};

kernel void softcap(
    device float* a [[buffer(0)]],
    constant SoftcapParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) a[gid] = tanh_safe(a[gid] / p.cap) * p.cap;
}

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
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float v = xr[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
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

// ---- RoPE (NEOX, split halves) --------------------------------------------

struct RopeParams {
    uint n_heads;
    uint head_dim;
    uint pos;
    float freq_base;
    uint has_factors;
    uint pad;
};

kernel void rope_neox(
    device float* x [[buffer(0)]],
    device const float* factors [[buffer(1)]],
    constant RopeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint hd2 = p.head_dim >> 1;
    const uint total = p.n_heads * hd2;
    if (gid >= total) return;
    const uint h = gid / hd2;
    const uint i = gid % hd2;
    float theta = float(p.pos) * pow(float(p.freq_base), -2.0f * float(i) / float(p.head_dim));
    if (p.has_factors != 0u) theta /= factors[i];
    const float c = cos(theta);
    const float s = sin(theta);
    device float* xr = x + (size_t)h * p.head_dim;
    const float a = xr[i];
    const float b = xr[i + hd2];
    xr[i] = a * c - b * s;
    xr[i + hd2] = a * s + b * c;
}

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
    device const float* kcache [[buffer(1)]],
    device const float* vcache [[buffer(2)]],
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
    const device float* kh = kcache + (size_t)kvh * p.max_ctx * p.head_dim;
    const device float* vh = vcache + (size_t)kvh * p.max_ctx * p.head_dim;

    for (uint j = tid; j < count; j += 256u) {
        const device float* kj = kh + (size_t)(start + j) * p.head_dim;
        float dot = 0.0f;
        for (uint d = 0; d < p.head_dim; ++d) dot += qh[d] * kj[d];
        scores[j] = dot * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mx = -INFINITY;
    for (uint j = tid; j < count; j += 256u) mx = max(mx, scores[j]);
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
    for (uint j = tid; j < count; j += 256u) {
        float e = exp(scores[j] - mx);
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
    const float inv = 1.0f / red[0];
    for (uint j = tid; j < count; j += 256u) scores[j] *= inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* oh = out + (size_t)h * p.head_dim;
    for (uint d = tid; d < p.head_dim; d += 256u) {
        float acc = 0.0f;
        for (uint j = 0; j < count; ++j) {
            acc += scores[j] * vh[(size_t)(start + j) * p.head_dim + d];
        }
        oh[d] = acc;
    }
}

// ---- GELU * up ------------------------------------------------------------

kernel void gelu_mul(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    const float x = gate[gid];
    const float g = 0.5f * x * (1.0f + tanh_safe(0.7978845608f * (x + 0.044715f * x * x * x)));
    out[gid] = g * up[gid];
}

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
    const device uchar* wrow = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride;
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
    const device uchar* wrow = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride;
    const device float* xs = X + (size_t)slot * p.K;
    float acc = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const device uchar* blk = wrow + (size_t)b * 18u;
        const half d = *(const device half*)blk;
        const device ushort* qs = (const device ushort*)(blk + 2u);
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

kernel void moe_combine(
    device const float* partials [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant MoeCombineParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    float acc = 0.0f;
    for (uint s = 0; s < p.n_slots; ++s) acc += partials[(size_t)s * p.n + gid];
    out[gid] = acc;
}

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

kernel void router_topk(
    device const float* x [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const float* W [[buffer(2)]],
    device uint* ids [[buffer(3)]],
    device float* wts [[buffer(4)]],
    constant RouterParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tmp[4096];
    threadgroup float red[4];
    threadgroup float logits[256];
    const uint n = p.n_embd;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 128u) {
        float v = x[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 4u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(n) + p.eps) * p.inv_sqrt;
    for (uint i = tid; i < n; i += 128u) tmp[i] = x[i] * inv * scale[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 256u) logits[tid] = -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.n_expert) {
        const device float* wr = W + (size_t)tid * n;
        float acc = 0.0f;
        for (uint i = 0; i < n; ++i) acc += wr[i] * tmp[i];
        logits[tid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float mx = -INFINITY;
        for (uint e = 0; e < p.n_expert; ++e) mx = max(mx, logits[e]);
        float sum = 0.0f;
        for (uint e = 0; e < p.n_expert; ++e) {
            logits[e] = exp(logits[e] - mx);
            sum += logits[e];
        }
        const float invsum = 1.0f / sum;
        for (uint e = 0; e < p.n_expert; ++e) logits[e] *= invsum;
        float wsum = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) {
            uint best = 0u;
            float bv = -1.0f;
            for (uint e = 0; e < p.n_expert; ++e) {
                if (logits[e] > bv) {
                    bv = logits[e];
                    best = e;
                }
            }
            ids[k] = best;
            wts[k] = bv;
            wsum += bv;
            logits[best] = -1.0f;
        }
        const float invw = 1.0f / wsum;
        for (uint k = 0; k < p.top_k; ++k) wts[k] *= invw;
    }
}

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

kernel void kv_store(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant KvParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = p.n_kv_heads * p.head_dim;
    if (gid >= total) return;
    const uint h = gid / p.head_dim;
    const uint d = gid % p.head_dim;
    dst[(size_t)h * p.max_ctx * p.head_dim + (size_t)p.pos * p.head_dim + d] = src[gid];
}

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
    const device uchar* wg = base + (size_t)row * p.row_stride;
    const device uchar* wu = base + (size_t)(row + p.M) * p.row_stride;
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

kernel void qkv_norm(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device float* v [[buffer(2)]],
    device const float* wq [[buffer(3)]],
    device const float* wk [[buffer(4)]],
    constant QkvNormParams& p [[buffer(5)]],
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
    if (tg < p.n_head) {
        x = q + (size_t)tg * p.hd;
        w = wq;
        has_w = 1u;
    } else if (tg < p.n_head + p.n_kv) {
        x = k + (size_t)(tg - p.n_head) * p.hd;
        w = wk;
        has_w = 1u;
    } else {
        x = v + (size_t)(tg - p.n_head - p.n_kv) * p.hd;
        w = wk;
        has_w = 0u;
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
}

// RoPE for Q and K in one dispatch.
struct RopeQkParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint pos;
    float freq_base;
    uint has_factors;
};

kernel void rope_qk(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* factors [[buffer(2)]],
    constant RopeQkParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint hd2 = p.hd >> 1;
    const uint total = (p.n_head + p.n_kv) * hd2;
    if (gid >= total) return;
    const uint row = gid / hd2;
    const uint i = gid % hd2;
    device float* xr;
    if (row < p.n_head) xr = q + (size_t)row * p.hd;
    else xr = k + (size_t)(row - p.n_head) * p.hd;
    float theta = float(p.pos) * pow(float(p.freq_base), -2.0f * float(i) / float(p.hd));
    if (p.has_factors != 0u) theta /= factors[i];
    const float c = cos(theta);
    const float s = sin(theta);
    const float a = xr[i];
    const float b = xr[i + hd2];
    xr[i] = a * c - b * s;
    xr[i + hd2] = a * s + b * c;
}

// Store K and V into their caches at pos in one dispatch.
struct KvStoreParams {
    uint n_kv;
    uint hd;
    uint pos;
    uint max_ctx;
};

kernel void kv_store_kv(
    device const float* k [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device float* kc [[buffer(2)]],
    device float* vc [[buffer(3)]],
    constant KvStoreParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = p.n_kv * p.hd;
    if (gid >= total) return;
    const uint h = gid / p.hd;
    const uint d = gid % p.hd;
    const size_t off = (size_t)h * p.max_ctx * p.hd + (size_t)p.pos * p.hd + d;
    kc[off] = k[gid];
    vc[off] = v[gid];
}

// y = (rms_norm(x) * w + res) * scale (fuses norm + residual add + scale).
struct NormAddParams {
    uint n;
    float eps;
    uint has_weight;
    float scale;
};

kernel void rms_norm_epilogue(
    device const float* x [[buffer(0)]],
    device const float* res [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant NormAddParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device float* xr = x + (size_t)tg * n;
    const device float* rr = res + (size_t)tg * n;
    device float* yr = y + (size_t)tg * n;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float val = xr[i];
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
        float val = xr[i] * inv;
        if (p.has_weight != 0u) val *= w[i];
        yr[i] = (val + rr[i]) * p.scale;
    }
}

// out = (a + b) * s
struct AddScaleParams {
    float s;
    uint n;
};

kernel void add_scale(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant AddScaleParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) out[gid] = (a[gid] + b[gid]) * p.s;
}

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

kernel void router_prep(
    device const float* x [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device float* tmp [[buffer(2)]],
    constant RouterPrepParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float v = x[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(n) + p.eps) * p.inv_sqrt;
    for (uint i = tid; i < n; i += 256u) tmp[i] = x[i] * inv * scale[i];
}

struct F32GemvParams {
    uint M;
    uint K;
    uint pad0;
    uint pad1;
};

kernel void gemv_f32(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant F32GemvParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tg >= p.M) return;
    const device float* wr = W + (size_t)tg * p.K;
    float acc = 0.0f;
    for (uint i = tid; i < p.K; i += 128u) acc += wr[i] * X[i];
    acc = simd_sum(acc);
    threadgroup float red[4];
    if (lane == 0u) red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 4u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) Y[tg] = v;
    }
}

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
    threadgroup float logits[256];
    threadgroup float red[4];
    const float v = (tid < p.n_expert) ? logits_in[tid] : -INFINITY;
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
        // single-pass insertion into a sorted top-8 (one read per expert)
        float topv[8];
        uint topi[8];
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) {
            topv[k] = -1.0f;
            topi[k] = 0u;
        }
        for (uint ee = 0; ee < p.n_expert; ++ee) {
            const float v = logits[ee];
            if (v > topv[7]) {
                uint pos = 7u;
                while (pos > 0u && v > topv[pos - 1u]) {
                    topv[pos] = topv[pos - 1u];
                    topi[pos] = topi[pos - 1u];
                    pos -= 1u;
                }
                topv[pos] = v;
                topi[pos] = ee;
            }
        }
        float wsum = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) {
            ids[k] = topi[k];
            wts[k] = topv[k];
            wsum += topv[k];
        }
        const float invw = 1.0f / wsum;
        for (uint k = 0; k < p.top_k; ++k) wts[k] *= invw;
    }
}

// Q8_0 GEMV with the final logit softcap fused into the epilogue.
struct GemvCapParams {
    uint M;
    uint K;
    uint row_stride;
    float cap;
};

kernel void gemv_q8_0_f32x_softcap(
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
    if (lane == 0u) Y[row] = tanh_safe(acc / p.cap) * p.cap;
}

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
    constant NormEpi3Params& p [[buffer(8)]],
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
        float val = yr[i] * inv2;
        y2r[i] = val * w2[i];
        y3r[i] = val * w3[i];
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
        y2r[i] = yr[i] * inv2 * w2[i];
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
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float val = 0.0f;
        for (uint s = 0; s < p.n_slots; ++s) val += pr[(size_t)s * n + i];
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
    for (uint i = tid; i < n; i += 256u) {
        float val = 0.0f;
        for (uint s = 0; s < p.n_slots; ++s) val += pr[(size_t)s * n + i];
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

kernel void gemv_q4_0_repacked_f32x(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float*       Y [[buffer(2)]],
    constant RepackParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg * 8u + sg;
    if (row >= p.M) return;
    const device uchar* rb = W + (size_t)row * (p.dstride + p.qstride);
    float acc = repacked_dot_row(rb, X, p.nb, p.dstride, lane);
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = acc;
}

struct RepackQkvParams {
    uint q_dim;
    uint kv_dim;
    uint nb;
    uint dstride;
    uint qstride;
    uint pad;
};

kernel void gemv_q4_0_qkv_repacked(
    device const uchar* Wq [[buffer(0)]],
    device const uchar* Wk [[buffer(1)]],
    device const uchar* Wv [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K [[buffer(5)]],
    device float* V [[buffer(6)]],
    constant RepackQkvParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg * 8u + sg;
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
    const device uchar* rb = W + (size_t)r * (p.dstride + p.qstride);
    float acc = repacked_dot_row(rb, X, p.nb, p.dstride, lane);
    acc = simd_sum(acc);
    if (lane == 0u) Y[r] = acc;
}

// gate_up (M = 2*n_ff rows) with gelu(gate)*up fused: rows [0,n_ff) are gate,
// [n_ff,2*n_ff) are up. Each threadgroup computes 8 gate rows and the
// matching 8 up rows, then applies gelu*up.
kernel void gemv_q4_0_gate_up_gelu_repacked(
    device const uchar* Wg [[buffer(0)]],
    device const uchar* Wu [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant RepackParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg * 8u + sg;
    if (row >= p.M) return;
    const uint rs = p.dstride + p.qstride;
    const device uchar* rg = Wg + (size_t)row * rs;
    const device uchar* ru = Wu + (size_t)row * rs;
    float ag = repacked_dot_row(rg, X, p.nb, p.dstride, lane);
    float au = repacked_dot_row(ru, X, p.nb, p.dstride, lane);
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0u) {
        const float x = ag;
        const float g = 0.5f * x * (1.0f + tanh_safe(0.7978845608f * (x + 0.044715f * x * x * x)));
        Y[row] = g * au;
    }
}

struct RepackMoeParams {
    uint M;
    uint nb;
    uint dstride;
    uint qstride;
    uint expert_bytes;
    uint n_slots;
};

kernel void gemv_q4_0_moe_repacked(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    device const float* wts [[buffer(4)]],
    constant RepackMoeParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint e = ids[slot];
    const uint row = tg.x * 8u + sg;
    if (row >= p.M) return;
    const device uchar* rb = W + (size_t)e * p.expert_bytes + (size_t)row * (p.dstride + p.qstride);
    float acc = repacked_dot_row(rb, X, p.nb, p.dstride, lane);
    acc = simd_sum(acc);
    if (lane == 0u) Y[(size_t)slot * p.M + row] = acc;
}

kernel void gemv_q4_0_moe_down_repacked(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    device const float* wts [[buffer(4)]],
    constant RepackMoeParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint e = ids[slot];
    const uint row = tg.x * 8u + sg;
    if (row >= p.M) return;
    const device uchar* rb = W + (size_t)e * p.expert_bytes + (size_t)row * (p.dstride + p.qstride);
    const device float* xs = X + (size_t)slot * p.nb * 32u;
    float acc = repacked_dot_row(rb, xs, p.nb, p.dstride, lane);
    acc = simd_sum(acc);
    if (lane == 0u) Y[(size_t)slot * p.M + row] = acc * wts[slot];
}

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
    device float* kc [[buffer(6)]],
    device float* vc [[buffer(7)]],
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
        device float* cache = is_k != 0u ? kc : vc;
        for (uint d = tid; d < n; d += 256u) {
            cache[(size_t)h * p.max_ctx * n + (size_t)p.pos * n + d] = x[d];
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
    device const float* scale [[buffer(1)]],
    device const float* W [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant RouterGemvParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tmp[4096];
    threadgroup float red[4];
    const uint n = p.n_embd;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 128u) {
        float v = x[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 4u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(n) + p.eps) * p.inv_sqrt;
    for (uint i = tid; i < n; i += 128u) tmp[i] = x[i] * inv * scale[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float* wr = W + (size_t)tg * n;
    float acc = 0.0f;
    for (uint i = tid; i < n; i += 128u) acc += wr[i] * tmp[i];
    acc = simd_sum(acc);
    if (lane == 0u) red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 4u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) Y[tg] = v;
    }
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
};

kernel void qkv_post_batch(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device float* v [[buffer(2)]],
    device const float* wq [[buffer(3)]],
    device const float* wk [[buffer(4)]],
    device const float* factors [[buffer(5)]],
    device float* kc [[buffer(6)]],
    device float* vc [[buffer(7)]],
    constant QkvPostBatchParams& p [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint n = tg.y;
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
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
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
    const float inv = rsqrt(red[0] / float(hd) + p.eps);
    for (uint i = tid; i < hd; i += 256u) {
        float val = x[i] * inv;
        if (has_w != 0u) val *= w[i];
        x[i] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_q != 0u || is_k != 0u) {
        const uint hd2 = hd >> 1;
        for (uint i = tid; i < hd2; i += 256u) {
            float theta = float(pos) * pow(float(p.freq_base), -2.0f * float(i) / float(hd));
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
        device float* cache = is_k != 0u ? kc : vc;
        for (uint d = tid; d < hd; d += 256u) {
            cache[(size_t)kvh * p.max_ctx * hd + (size_t)pos * hd + d] = x[d];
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

kernel void attention_batch(
    device const float* q [[buffer(0)]],
    device const float* kcache [[buffer(1)]],
    device const float* vcache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnBatchParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint n = tg.y;
    const uint pos = p.pos0 + n;
    const uint n_kv = pos + 1u;
    const uint start = (p.window > 0u && n_kv > p.window) ? (n_kv - p.window) : 0u;
    const uint count = n_kv - start;
    const uint group = p.n_heads / p.n_kv_heads;
    const uint kvh = h / group;
    const device float* qh = q + ((size_t)n * p.n_heads + h) * p.head_dim;
    const device float* kh = kcache + (size_t)kvh * p.max_ctx * p.head_dim;
    const device float* vh = vcache + (size_t)kvh * p.max_ctx * p.head_dim;
    device float* oh = out + ((size_t)n * p.n_heads + h) * p.head_dim;
    threadgroup float scores[1024];
    threadgroup float red[8];
    for (uint j = tid; j < count; j += 256u) {
        const device float* kj = kh + (size_t)(start + j) * p.head_dim;
        float dot = 0.0f;
        for (uint d = 0; d < p.head_dim; ++d) dot += qh[d] * kj[d];
        scores[j] = dot * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY;
    for (uint j = tid; j < count; j += 256u) mx = max(mx, scores[j]);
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
    for (uint j = tid; j < count; j += 256u) {
        float e = exp(scores[j] - mx);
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
    const float inv = 1.0f / red[0];
    for (uint j = tid; j < count; j += 256u) scores[j] *= inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < p.head_dim; d += 256u) {
        float acc = 0.0f;
        for (uint j = 0; j < count; ++j) {
            acc += scores[j] * vh[(size_t)(start + j) * p.head_dim + d];
        }
        oh[d] = acc;
    }
}

// Norm epilogues for N rows: grid = N threadgroups (tg = row).
kernel void rms_norm_epilogue3_batch(
    device const float* x [[buffer(0)]],
    device const float* res [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* w2 [[buffer(3)]],
    device const float* w3 [[buffer(4)]],
    device float* y [[buffer(5)]],
    device float* y2 [[buffer(6)]],
    device float* y3 [[buffer(7)]],
    constant NormEpi3Params& p [[buffer(8)]],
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
        float val = yr[i] * inv2;
        y2r[i] = val * w2[i];
        y3r[i] = val * w3[i];
    }
}

kernel void rms_norm_epilogue2_batch(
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
        y2r[i] = yr[i] * inv2 * w2[i];
    }
}

// MoE combine + post_norm_2 + residual for N tokens: grid = N threadgroups.
kernel void rms_norm_epilogue_moe_batch(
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
    const device float* pr = partials + (size_t)tg * p.n_slots * n;
    const device float* rr = res + (size_t)tg * n;
    device float* yr = y + (size_t)tg * n;
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float val = 0.0f;
        for (uint s = 0; s < p.n_slots; ++s) val += pr[(size_t)s * n + i];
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
    for (uint i = tid; i < n; i += 256u) {
        float val = 0.0f;
        for (uint s = 0; s < p.n_slots; ++s) val += pr[(size_t)s * n + i];
        yr[i] = (val * inv * w[i] + rr[i]) * p.scale;
    }
}

// Router for N tokens: grid = (n_expert, N), one threadgroup per (expert, token).
kernel void router_gemv_batch(
    device const float* x [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const float* W [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant RouterGemvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint e = tg.x;
    const uint n = tg.y;
    const device float* xr = x + (size_t)n * p.n_embd;
    threadgroup float tmp[4096];
    threadgroup float red[4];
    const uint ne = p.n_embd;
    float ss = 0.0f;
    for (uint i = tid; i < ne; i += 128u) {
        float v = xr[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 4u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(ne) + p.eps) * p.inv_sqrt;
    for (uint i = tid; i < ne; i += 128u) tmp[i] = xr[i] * inv * scale[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float* wr = W + (size_t)e * ne;
    float acc = 0.0f;
    for (uint i = tid; i < ne; i += 128u) acc += wr[i] * tmp[i];
    acc = simd_sum(acc);
    if (lane == 0u) red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 4u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) Y[(size_t)n * p.n_expert + e] = v;
    }
}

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
kernel void gemv_q4_0_moe_batch(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    device const float* wts [[buffer(4)]],
    constant MoeParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    const uint n = tg.z;
    if (slot >= p.n_slots) return;
    const uint e = ids[(size_t)n * p.n_slots + slot];
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint nblocks = p.K >> 5;
    const device uchar* wrow = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride;
    const device float* xs = X + (size_t)n * p.K;
    float acc = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const device uchar* blk = wrow + (size_t)b * 18u;
        const half d = *(const device half*)blk;
        const device ushort* qs = (const device ushort*)(blk + 2u);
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
    if (lane == 0u) Y[((size_t)n * p.n_slots + slot) * p.M + row] = acc;
}

// MoE down for N tokens: grid = (M/4, n_slots, N).
kernel void gemv_q4_0_moe_down_batch(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    device const float* wts [[buffer(4)]],
    constant MoeParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    const uint n = tg.z;
    if (slot >= p.n_slots) return;
    const uint e = ids[(size_t)n * p.n_slots + slot];
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint nblocks = p.K >> 5;
    const device uchar* wrow = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride;
    const device float* xs = X + ((size_t)n * p.n_slots + slot) * p.K;
    float acc = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const device uchar* blk = wrow + (size_t)b * 18u;
        const half d = *(const device half*)blk;
        const device ushort* qs = (const device ushort*)(blk + 2u);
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
    if (lane == 0u) Y[((size_t)n * p.n_slots + slot) * p.M + row] = acc * wts[(size_t)n * p.n_slots + slot];
}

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
    constant MoeGeluBatchParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = p.N * p.n_slots * p.n_ff;
    if (gid >= total) return;
    const uint pair = gid / p.n_ff;
    const uint j = gid % p.n_ff;
    const device float* g = gu + (size_t)pair * (2u * p.n_ff);
    const float x = g[j];
    const float gelu = 0.5f * x * (1.0f + tanh_safe(0.7978845608f * (x + 0.044715f * x * x * x)));
    act[gid] = gelu * g[p.n_ff + j];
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
    constant GeluBatchParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = p.N * p.n_ff;
    if (gid >= total) return;
    const float x = gate[gid];
    const float gelu = 0.5f * x * (1.0f + tanh_safe(0.7978845608f * (x + 0.044715f * x * x * x)));
    act[gid] = gelu * up[gid];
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
    constant MoeGroupParams& p [[buffer(7)]],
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

kernel void moe_gu_grouped(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* offsets [[buffer(3)]],
    device const uint* sorted_tokens [[buffer(4)]],
    constant MoeGroupGemmParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint e = tg.y;
    const uint start = offsets[e];
    const uint count = offsets[e + 1u] - start;
    if (count <= 8u) return;
    const uint t0 = tg.z * 32u;
    if (t0 >= count) return;
    const uint n_tok = min(32u, count - t0);
    const uint m0 = tg.x * 64u;
    threadgroup half ws[64 * 32];
    threadgroup half xs[32 * 32];
    threadgroup float out[32 * 64];
    simdgroup_matrix<float, 8, 8> c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_matrix<float, 8, 8> c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    const uint nblocks = p.K >> 5;
    const device uchar* We = W + (size_t)e * p.expert_bytes;
    for (uint b = 0; b < nblocks; ++b) {
        {
            const uint f = tid / 2u;
            const uint h = tid % 2u;
            const uint m = m0 + f;
            const device uchar* blk = We + (size_t)m * p.row_stride + (size_t)b * 18u;
            const half d = (m < p.M) ? *(const device half*)blk : half(0.0f);
            const device ushort* qs = (const device ushort*)(blk + 2u + h * 8u);
            const uint w0 = uint(qs[0]) | (uint(qs[1]) << 16);
            const uint w1 = uint(qs[2]) | (uint(qs[3]) << 16);
            const uint fb = f / 8u;
            const uint fr = f % 8u;
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                const uint byte = (w0 >> (j * 8u)) & 0xFFu;
                ws[((h * 8u) + fb) * 64u + j * 8u + fr] = half(float(byte & 0x0Fu) - 8.0f) * d;
                ws[(((2u + h) * 8u) + fb) * 64u + j * 8u + fr] = half(float(byte >> 4u) - 8.0f) * d;
            }
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                const uint byte = (w1 >> (j * 8u)) & 0xFFu;
                ws[((h * 8u) + fb) * 64u + (4u + j) * 8u + fr] = half(float(byte & 0x0Fu) - 8.0f) * d;
                ws[(((2u + h) * 8u) + fb) * 64u + (4u + j) * 8u + fr] = half(float(byte >> 4u) - 8.0f) * d;
            }
        }
        {
            const uint t = tid / 4u;
            const uint q = tid % 4u;
            const uint tb = t / 8u;
            const uint tr = t % 8u;
            if (t < n_tok) {
                const uint idx = sorted_tokens[start + t0 + t];
                const uint tok = idx / p.n_slots;
                const device float* xr = X + (size_t)tok * p.K + b * 32u + q * 8u;
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    xs[(tb * 4u + q) * 64u + tr * 8u + j] = half(xr[j]);
                }
            } else {
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    xs[(tb * 4u + q) * 64u + tr * 8u + j] = half(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint fb = (sg % 2u) * 4u;
        const uint tb = (sg / 2u) * 2u;
        const bool has0 = (tb * 8u) < n_tok;
        const bool has1 = ((tb + 1u) * 8u) < n_tok;
        #pragma unroll
        for (uint kk = 0; kk < 4u; ++kk) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
            if (has0 || has1) {
                simdgroup_load(b0, ws + (kk * 8u + fb + 0u) * 64u, 8u);
                simdgroup_load(b1, ws + (kk * 8u + fb + 1u) * 64u, 8u);
                simdgroup_load(b2, ws + (kk * 8u + fb + 2u) * 64u, 8u);
                simdgroup_load(b3, ws + (kk * 8u + fb + 3u) * 64u, 8u);
            }
            if (has0) {
                simdgroup_load(a0, xs + (tb * 4u + kk) * 64u, 8u);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c02, a0, b2, c02);
                simdgroup_multiply_accumulate(c03, a0, b3, c03);
            }
            if (has1) {
                simdgroup_load(a1, xs + ((tb + 1u) * 4u + kk) * 64u, 8u);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
                simdgroup_multiply_accumulate(c12, a1, b2, c12);
                simdgroup_multiply_accumulate(c13, a1, b3, c13);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint fb = (sg % 2u) * 32u;
    const uint tb = (sg / 2u) * 16u;
    simdgroup_store(c00, out + tb * 64u + fb, 64u);
    simdgroup_store(c01, out + tb * 64u + fb + 8u, 64u);
    simdgroup_store(c02, out + tb * 64u + fb + 16u, 64u);
    simdgroup_store(c03, out + tb * 64u + fb + 24u, 64u);
    simdgroup_store(c10, out + (tb + 8u) * 64u + fb, 64u);
    simdgroup_store(c11, out + (tb + 8u) * 64u + fb + 8u, 64u);
    simdgroup_store(c12, out + (tb + 8u) * 64u + fb + 16u, 64u);
    simdgroup_store(c13, out + (tb + 8u) * 64u + fb + 24u, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total = n_tok * 64u;
    for (uint i = tid; i < total; i += 128u) {
        const uint t = i / 64u;
        const uint f = i % 64u;
        const uint m = m0 + f;
        if (m < p.M) {
            const uint pos = start + t0 + t;
            Y[(size_t)pos * p.M + m] = out[t * 64u + f];
        }
    }
}

kernel void moe_down_grouped(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* offsets [[buffer(3)]],
    device const uint* sorted_tokens [[buffer(4)]],
    device const float* sorted_weights [[buffer(5)]],
    constant MoeGroupGemmParams& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint e = tg.y;
    const uint start = offsets[e];
    const uint count = offsets[e + 1u] - start;
    if (count <= 8u) return;
    const uint t0 = tg.z * 32u;
    if (t0 >= count) return;
    const uint n_tok = min(32u, count - t0);
    const uint m0 = tg.x * 64u;
    threadgroup half ws[64 * 32];
    threadgroup half xs[32 * 32];
    threadgroup float out[32 * 64];
    simdgroup_matrix<float, 8, 8> c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
    simdgroup_matrix<float, 8, 8> c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
    const uint nblocks = p.K >> 5;
    const device uchar* We = W + (size_t)e * p.expert_bytes;
    for (uint b = 0; b < nblocks; ++b) {
        {
            const uint f = tid / 2u;
            const uint h = tid % 2u;
            const uint m = m0 + f;
            const device uchar* blk = We + (size_t)m * p.row_stride + (size_t)b * 18u;
            const half d = (m < p.M) ? *(const device half*)blk : half(0.0f);
            const device ushort* qs = (const device ushort*)(blk + 2u + h * 8u);
            const uint w0 = uint(qs[0]) | (uint(qs[1]) << 16);
            const uint w1 = uint(qs[2]) | (uint(qs[3]) << 16);
            const uint fb = f / 8u;
            const uint fr = f % 8u;
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                const uint byte = (w0 >> (j * 8u)) & 0xFFu;
                ws[((h * 8u) + fb) * 64u + j * 8u + fr] = half(float(byte & 0x0Fu) - 8.0f) * d;
                ws[(((2u + h) * 8u) + fb) * 64u + j * 8u + fr] = half(float(byte >> 4u) - 8.0f) * d;
            }
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                const uint byte = (w1 >> (j * 8u)) & 0xFFu;
                ws[((h * 8u) + fb) * 64u + (4u + j) * 8u + fr] = half(float(byte & 0x0Fu) - 8.0f) * d;
                ws[(((2u + h) * 8u) + fb) * 64u + (4u + j) * 8u + fr] = half(float(byte >> 4u) - 8.0f) * d;
            }
        }
        {
            const uint t = tid / 4u;
            const uint q = tid % 4u;
            const uint tb = t / 8u;
            const uint tr = t % 8u;
            if (t < n_tok) {
                const uint pos = start + t0 + t;
                const device float* xr = X + (size_t)pos * p.K + b * 32u + q * 8u;
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    xs[(tb * 4u + q) * 64u + tr * 8u + j] = half(xr[j]);
                }
            } else {
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    xs[(tb * 4u + q) * 64u + tr * 8u + j] = half(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint fb = (sg % 2u) * 4u;
        const uint tb = (sg / 2u) * 2u;
        const bool has0 = (tb * 8u) < n_tok;
        const bool has1 = ((tb + 1u) * 8u) < n_tok;
        #pragma unroll
        for (uint kk = 0; kk < 4u; ++kk) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
            if (has0 || has1) {
                simdgroup_load(b0, ws + (kk * 8u + fb + 0u) * 64u, 8u);
                simdgroup_load(b1, ws + (kk * 8u + fb + 1u) * 64u, 8u);
                simdgroup_load(b2, ws + (kk * 8u + fb + 2u) * 64u, 8u);
                simdgroup_load(b3, ws + (kk * 8u + fb + 3u) * 64u, 8u);
            }
            if (has0) {
                simdgroup_load(a0, xs + (tb * 4u + kk) * 64u, 8u);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c02, a0, b2, c02);
                simdgroup_multiply_accumulate(c03, a0, b3, c03);
            }
            if (has1) {
                simdgroup_load(a1, xs + ((tb + 1u) * 4u + kk) * 64u, 8u);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
                simdgroup_multiply_accumulate(c12, a1, b2, c12);
                simdgroup_multiply_accumulate(c13, a1, b3, c13);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint fb = (sg % 2u) * 32u;
    const uint tb = (sg / 2u) * 16u;
    simdgroup_store(c00, out + tb * 64u + fb, 64u);
    simdgroup_store(c01, out + tb * 64u + fb + 8u, 64u);
    simdgroup_store(c02, out + tb * 64u + fb + 16u, 64u);
    simdgroup_store(c03, out + tb * 64u + fb + 24u, 64u);
    simdgroup_store(c10, out + (tb + 8u) * 64u + fb, 64u);
    simdgroup_store(c11, out + (tb + 8u) * 64u + fb + 8u, 64u);
    simdgroup_store(c12, out + (tb + 8u) * 64u + fb + 16u, 64u);
    simdgroup_store(c13, out + (tb + 8u) * 64u + fb + 24u, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total = n_tok * 64u;
    for (uint i = tid; i < total; i += 128u) {
        const uint t = i / 64u;
        const uint f = i % 64u;
        const uint m = m0 + f;
        if (m < p.M) {
            const uint pos = start + t0 + t;
            const uint idx = sorted_tokens[pos];
            Y[(size_t)idx * p.M + m] = out[t * 64u + f] * sorted_weights[pos];
        }
    }
}

// Small-count grouped MoE: 128 features x 8 tokens per threadgroup, all 4
// simdgroups active. Handles experts with 1..8 assigned tokens.
kernel void moe_gu_grouped_small(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* offsets [[buffer(3)]],
    device const uint* sorted_tokens [[buffer(4)]],
    constant MoeGroupGemmParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint e = tg.y;
    const uint start = offsets[e];
    const uint count = offsets[e + 1u] - start;
    if (count == 0u || count > 8u) return;
    const uint n_tok = count;
    const uint m0 = tg.x * 128u;
    threadgroup half ws[128 * 32];
    threadgroup half xs[8 * 32];
    threadgroup float out[8 * 128];
    simdgroup_matrix<float, 8, 8> c0(0.0f), c1(0.0f), c2(0.0f), c3(0.0f);
    const uint nblocks = p.K >> 5;
    const device uchar* We = W + (size_t)e * p.expert_bytes;
    // token ids for this expert
    uint tok[8];
    #pragma unroll
    for (uint t = 0; t < 8u; ++t) {
        tok[t] = (t < n_tok) ? (sorted_tokens[start + t] / p.n_slots) : 0u;
    }
    for (uint b = 0; b < nblocks; ++b) {
        {
            const uint f = tid;
            const uint m = m0 + f;
            const device uchar* blk = We + (size_t)m * p.row_stride + (size_t)b * 18u;
            const half d = (m < p.M) ? *(const device half*)blk : half(0.0f);
            const device uchar* qs = blk + 2u;
            const uint fb = f / 8u;
            const uint fr = f % 8u;
            #pragma unroll
            for (uint j = 0; j < 16u; ++j) {
                const uint byte = qs[j];
                const uint kb = j / 8u;
                const uint kr = j % 8u;
                ws[(kb * 16u + fb) * 64u + kr * 8u + fr] = half(float(byte & 0x0Fu) - 8.0f) * d;
                ws[((2u + kb) * 16u + fb) * 64u + kr * 8u + fr] = half(float(byte >> 4u) - 8.0f) * d;
            }
        }
        {
            const uint t = tid / 16u;
            const uint q = tid % 16u;
            const uint k = q * 2u;
            const uint kb = k / 8u;
            const uint kr = k % 8u;
            if (t < n_tok) {
                const device float* xr = X + (size_t)tok[t] * p.K + b * 32u + k;
                xs[kb * 64u + t * 8u + kr] = half(xr[0]);
                xs[kb * 64u + t * 8u + kr + 1u] = half(xr[1]);
            } else {
                xs[kb * 64u + t * 8u + kr] = half(0.0f);
                xs[kb * 64u + t * 8u + kr + 1u] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint fb = sg * 4u;
        #pragma unroll
        for (uint kk = 0; kk < 4u; ++kk) {
            simdgroup_matrix<half, 8, 8> a0, b0, b1, b2, b3;
            simdgroup_load(a0, xs + kk * 64u, 8u);
            simdgroup_load(b0, ws + (kk * 16u + fb + 0u) * 64u, 8u);
            simdgroup_load(b1, ws + (kk * 16u + fb + 1u) * 64u, 8u);
            simdgroup_load(b2, ws + (kk * 16u + fb + 2u) * 64u, 8u);
            simdgroup_load(b3, ws + (kk * 16u + fb + 3u) * 64u, 8u);
            simdgroup_multiply_accumulate(c0, a0, b0, c0);
            simdgroup_multiply_accumulate(c1, a0, b1, c1);
            simdgroup_multiply_accumulate(c2, a0, b2, c2);
            simdgroup_multiply_accumulate(c3, a0, b3, c3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint fb = sg * 32u;
    simdgroup_store(c0, out + fb, 128u);
    simdgroup_store(c1, out + fb + 8u, 128u);
    simdgroup_store(c2, out + fb + 16u, 128u);
    simdgroup_store(c3, out + fb + 24u, 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint f = tid;
    const uint m = m0 + f;
    if (m < p.M) {
        for (uint t = 0; t < n_tok; ++t) {
            Y[(size_t)(start + t) * p.M + m] = out[t * 128u + f];
        }
    }
}

kernel void moe_down_grouped_small(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* offsets [[buffer(3)]],
    device const uint* sorted_tokens [[buffer(4)]],
    device const float* sorted_weights [[buffer(5)]],
    constant MoeGroupGemmParams& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint e = tg.y;
    const uint start = offsets[e];
    const uint count = offsets[e + 1u] - start;
    if (count == 0u || count > 8u) return;
    const uint n_tok = count;
    const uint m0 = tg.x * 128u;
    threadgroup half ws[128 * 32];
    threadgroup half xs[8 * 32];
    threadgroup float out[8 * 128];
    simdgroup_matrix<float, 8, 8> c0(0.0f), c1(0.0f), c2(0.0f), c3(0.0f);
    const uint nblocks = p.K >> 5;
    const device uchar* We = W + (size_t)e * p.expert_bytes;
    for (uint b = 0; b < nblocks; ++b) {
        {
            const uint f = tid;
            const uint m = m0 + f;
            const device uchar* blk = We + (size_t)m * p.row_stride + (size_t)b * 18u;
            const half d = (m < p.M) ? *(const device half*)blk : half(0.0f);
            const device uchar* qs = blk + 2u;
            const uint fb = f / 8u;
            const uint fr = f % 8u;
            #pragma unroll
            for (uint j = 0; j < 16u; ++j) {
                const uint byte = qs[j];
                const uint kb = j / 8u;
                const uint kr = j % 8u;
                ws[(kb * 16u + fb) * 64u + kr * 8u + fr] = half(float(byte & 0x0Fu) - 8.0f) * d;
                ws[((2u + kb) * 16u + fb) * 64u + kr * 8u + fr] = half(float(byte >> 4u) - 8.0f) * d;
            }
        }
        {
            const uint t = tid / 16u;
            const uint q = tid % 16u;
            const uint k = q * 2u;
            const uint kb = k / 8u;
            const uint kr = k % 8u;
            if (t < n_tok) {
                const device float* xr = X + (size_t)(start + t) * p.K + b * 32u + k;
                xs[kb * 64u + t * 8u + kr] = half(xr[0]);
                xs[kb * 64u + t * 8u + kr + 1u] = half(xr[1]);
            } else {
                xs[kb * 64u + t * 8u + kr] = half(0.0f);
                xs[kb * 64u + t * 8u + kr + 1u] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint fb = sg * 4u;
        #pragma unroll
        for (uint kk = 0; kk < 4u; ++kk) {
            simdgroup_matrix<half, 8, 8> a0, b0, b1, b2, b3;
            simdgroup_load(a0, xs + kk * 64u, 8u);
            simdgroup_load(b0, ws + (kk * 16u + fb + 0u) * 64u, 8u);
            simdgroup_load(b1, ws + (kk * 16u + fb + 1u) * 64u, 8u);
            simdgroup_load(b2, ws + (kk * 16u + fb + 2u) * 64u, 8u);
            simdgroup_load(b3, ws + (kk * 16u + fb + 3u) * 64u, 8u);
            simdgroup_multiply_accumulate(c0, a0, b0, c0);
            simdgroup_multiply_accumulate(c1, a0, b1, c1);
            simdgroup_multiply_accumulate(c2, a0, b2, c2);
            simdgroup_multiply_accumulate(c3, a0, b3, c3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint fb = sg * 32u;
    simdgroup_store(c0, out + fb, 128u);
    simdgroup_store(c1, out + fb + 8u, 128u);
    simdgroup_store(c2, out + fb + 16u, 128u);
    simdgroup_store(c3, out + fb + 24u, 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint f = tid;
    const uint m = m0 + f;
    if (m < p.M) {
        for (uint t = 0; t < n_tok; ++t) {
            const uint pos = start + t;
            const uint idx = sorted_tokens[pos];
            Y[(size_t)idx * p.M + m] = out[t * 128u + f] * sorted_weights[pos];
        }
    }
}
