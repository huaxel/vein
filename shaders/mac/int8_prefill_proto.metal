// E25 standalone prototype: INT8 prefill path for synthetic GGUF Q4_0 weights.
//
// Pipeline:
//   1. q4_0_row_scale: per-row symmetric weight scale from Q4_0 block d values
//      (conservative bound max|w| <= 8 * max|d|).
//   2. q4_0_unpack_i8: per-block affine Q4_0 -> INT8 weight unpack into a
//      recycled row-major M x K int8 scratch buffer, using the per-row scale.
//   3. quantize_a_i8: per-row symmetric INT8 activation quantization of the
//      f32 A matrix (N x K), one threadgroup per row.
//   4. gemm_i8_i8: INT8 x INT8 Metal 4 TensorOps matmul2d (128 tokens x 64
//      features x BK=32) reading int8 device tensors directly, accumulating in
//      an int32 cooperative destination tensor, with fused per-row dequant
//      scaling in the epilogue (Y[n,m] = sum_k A8[n,k]*W8[m,k] * sA[n] * sW[m]).
//
// The fp16 Q4_0 TensorOps baseline kernel is included for same-machine
// comparison (copied from gemma4.metal's gemm_tensor_q4_0_n64).

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct Int8Params {
    uint M;          // weight rows / output features
    uint N;          // tokens
    uint K;          // reduction dim (multiple of 32)
    uint row_stride; // Q4_0 bytes per weight row = (K / 32) * 18
};

// ---- stage 1: per-row weight scale from Q4_0 block scales ----------------

kernel void q4_0_row_scale(
    device const uchar* W [[buffer(0)]],
    device float* wscale [[buffer(1)]],
    constant Int8Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    // One simdgroup per row: 32 lanes scan the block d headers in parallel.
    const uint row = gid >> 5u;
    if (row >= p.M) return;
    const uint nb = p.K >> 5u;
    const device uchar* r = W + (size_t)row * p.row_stride;
    float max_d = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        const float d = fabs(float(*(const device half*)(r + (size_t)b * 18u)));
        if (d > max_d) max_d = d;
    }
    max_d = simd_max(max_d);
    if (lane == 0u) {
        float s = (max_d * 8.0f) / 127.0f;
        if (!(s > 0.0f)) s = 1.0f;
        wscale[row] = s;
    }
}

// ---- stage 2: Q4_0 -> INT8 weight unpack ---------------------------------
// Four threads per 32-element Q4_0 block; each handles 4 qs bytes -> 4 low
// nibble elements (0..15) and 4 high nibble elements (16..31), with 32-bit
// coalesced loads/stores. w = d * (q - 8); unpacked as
// w8 = clamp(rint(w / s_row), -127, 127).

inline uint pack_i8x4(int a, int b, int c, int d) {
    return (uint)(uchar)(int8_t)a |
           ((uint)(uchar)(int8_t)b << 8u) |
           ((uint)(uchar)(int8_t)c << 16u) |
           ((uint)(uchar)(int8_t)d << 24u);
}

inline int quant_i8_ratio(float ratio, uint q) {
    return int(rint(clamp(ratio * float(int(q) - 8), -127.0f, 127.0f)));
}

kernel void q4_0_unpack_i8(
    device const uchar* W [[buffer(0)]],
    device const float* wscale [[buffer(1)]],
    device int8_t* W8 [[buffer(2)]],
    constant Int8Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint nb = p.K >> 5u;
    const uint block = gid >> 2u;
    const uint sub = gid & 3u;
    const uint total_blocks = p.M * nb;
    if (block >= total_blocks) return;
    const uint row = block / nb;
    const uint b = block - row * nb;
    const device uchar* blk = W + (size_t)row * p.row_stride + (size_t)b * 18u;
    const float ratio = float(*(const device half*)blk) / wscale[row];
    // blk + 2 is 2-byte aligned (18-byte blocks), so use two ushort loads.
    const device ushort* qs = (const device ushort*)(blk + 2u + sub * 4u);
    const uint lo = uint(qs[0]);
    const uint hi = uint(qs[1]);
    const uint b0 = lo & 0xFFu;
    const uint b1 = lo >> 8u;
    const uint b2 = hi & 0xFFu;
    const uint b3 = hi >> 8u;
    device int8_t* out = W8 + (size_t)row * p.K + (size_t)b * 32u;
    *(device uint*)(out + sub * 4u) = pack_i8x4(
        quant_i8_ratio(ratio, b0 & 0xFu), quant_i8_ratio(ratio, b1 & 0xFu),
        quant_i8_ratio(ratio, b2 & 0xFu), quant_i8_ratio(ratio, b3 & 0xFu));
    *(device uint*)(out + 16u + sub * 4u) = pack_i8x4(
        quant_i8_ratio(ratio, b0 >> 4u), quant_i8_ratio(ratio, b1 >> 4u),
        quant_i8_ratio(ratio, b2 >> 4u), quant_i8_ratio(ratio, b3 >> 4u));
}

// ---- stage 3: per-row INT8 activation quantization -----------------------
// One 256-thread threadgroup per token row. Max-abs is reduced in threadgroup
// memory, then the row is quantized with sA = max_abs / 127.

kernel void quantize_a_i8(
    device const float* A [[buffer(0)]],
    device int8_t* A8 [[buffer(1)]],
    device float* ascale [[buffer(2)]],
    constant Int8Params& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (row >= p.N) return;
    threadgroup float smem[256];
    const device float* arow = A + (size_t)row * p.K;
    float mx = 0.0f;
    for (uint i = tid; i < p.K; i += 256u) {
        const float v = fabs(arow[i]);
        if (v > mx) mx = v;
    }
    smem[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) smem[tid] = max(smem[tid], smem[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float s = smem[0] / 127.0f;
    if (!(s > 0.0f)) s = 1.0f;
    if (tid == 0u) ascale[row] = s;
    const float inv = 1.0f / s;
    device int8_t* out = A8 + (size_t)row * p.K;
    for (uint i = tid; i < p.K; i += 256u) {
        const float v = rint(clamp(arow[i] * inv, -127.0f, 127.0f));
        out[i] = (int8_t)(int)v;
    }
}

// ---- stage 4: INT8 x INT8 TensorOps GEMM with fused scale epilogue --------
// Tile: 128 tokens (descriptor M) x 64 features (descriptor N), BK=32.
// A8 is N x K row-major, W8 is M x K row-major; both are addressed directly
// as K x tile device tensors with strides {1, K}. The int32 cooperative
// destination is scaled per (token, feature) row scale pair while storing Y.

kernel void gemm_i8_i8(
    device const int8_t* A8 [[buffer(0)]],
    device const int8_t* W8 [[buffer(1)]],
    device const float* ascale [[buffer(2)]],
    device const float* wscale [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant Int8Params& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const uint m0 = tg.x * 64u;
    const uint n0 = tg.y * 128u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint m_rem = min(64u, p.M - m0);
    const uint n_rem = min(128u, p.N - n0);

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        128, 64, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    auto tA0 = metal::tensor((device int8_t*)A8, extents_t(32, n_rem), strides_t{1, (int)p.K});
    auto tB0 = metal::tensor((device int8_t*)W8, extents_t(32, m_rem), strides_t{1, (int)p.K});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), int32_t>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0;

    for (uint k = 0; k < p.K; k += 32u) {
        auto tA = metal::tensor((device int8_t*)(A8 + (size_t)n0 * p.K + k),
                                extents_t(32, n_rem), strides_t{1, (int)p.K});
        auto tB = metal::tensor((device int8_t*)(W8 + (size_t)m0 * p.K + k),
                                extents_t(32, m_rem), strides_t{1, (int)p.K});
        op.run(tA, tB, ct_c);
    }

    const uint cap = ct_c.get_capacity();
    for (uint i = 0; i < cap; ++i) {
        if (!ct_c.is_valid_element(i)) continue;
        auto idx = ct_c.get_multidimensional_index(i);
        const int fm = idx[0];
        const int tn = idx[1];
        if (fm < 0 || tn < 0 || (uint)fm >= m_rem || (uint)tn >= n_rem) continue;
        const uint m = m0 + (uint)fm;
        const uint n = n0 + (uint)tn;
        Y[(size_t)n * p.M + m] = float(ct_c[i]) * ascale[n] * wscale[m];
    }
}

// ---- fp16 Q4_0 TensorOps baseline (same kernel as gemma4.metal) ----------

struct BaselineParams {
    uint M;
    uint N;
    uint K;
    uint row_stride;
};

kernel void gemm_fp16_q4_0_n64(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant BaselineParams& p [[buffer(3)]],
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
