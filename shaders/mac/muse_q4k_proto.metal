// E55 prototype: native ggml Q4_K Metal kernels for Muse Glimmer 1.5 30B.
//
// Layout (ggml block_q4_K, 144 bytes, 256 elements):
//   bytes  0..1   f16 d     super-block scale
//   bytes  2..3   f16 dmin  super-block min scale
//   bytes  4..15  12 packed scale/min bytes (6-bit fields)
//   bytes 16..143 qs[128]   four rows of 32 bytes; row i holds low nibbles
//                           for sub-block 2i and high nibbles for 2i+1
//
// For sub-block j (0..7) of 32 elements, element l (0..31):
//   get_scale_min_k4(j, scales) -> (sc, mn) (6-bit each)
//   q  = (j even ? qs[(j/2)*32 + l] & 0xF : qs[(j/2)*32 + l] >> 4)
//   w  = d * sc * q - dmin * mn
//
// Decode kernel takes f32 activations (x) and writes f32 output (y = W x).
// Prefill kernel takes half activations (X, N x K row-major) and writes f32
// output (Y, N x M row-major), dequantizing 64-row x 128-element tiles into
// threadgroup half and running Metal 4 TensorOps matmul2d (BK=32).

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

inline void q4k_scale_min(const device uchar* scales, uint j, thread uint& sc, thread uint& mn) {
    if (j < 4u) {
        sc = uint(scales[j]) & 63u;
        mn = uint(scales[j + 4u]) & 63u;
    } else {
        sc = (uint(scales[j + 4u]) & 0xFu) | ((uint(scales[j - 4u]) >> 6) << 4);
        mn = (uint(scales[j + 4u]) >> 4) | ((uint(scales[j]) >> 6) << 4);
    }
}

// ---- decode GEMV ----------------------------------------------------------
// One simdgroup per output row (4 rows per threadgroup). Each lane owns four
// qs bytes (8 elements) from one nibble-row pair, so a whole 256-element Q4_K
// block is covered by the 32 lanes of the simdgroup. This gives one coalesced
// uint32 weight load, two coalesced float4 activation loads, and only two
// scale/min extractions per lane per block (rather than all eight).

struct GemvParams {
    uint M;
    uint K;
    uint row_stride;
    uint pad;
};

kernel void gemv_q4k_f32x(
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
    const uint nblocks = p.K >> 8;
    const device uchar* wrow = W + (size_t)row * p.row_stride;
    // Lane mapping inside one Q4_K block: 8 lanes per 32-byte qs row, each
    // lane handles 4 consecutive bytes (both nibbles -> 8 elements).
    const uint qs_row = lane >> 3u;          // 0..3 -> sub-block pair 2*qs_row, +1
    const uint pos = (lane & 7u) << 2u;      // 0,4,...,28 within the 32 elements
    const uint j0 = qs_row * 2u;
    const uint j1 = j0 + 1u;
    float acc = 0.0f;
    for (uint blk = 0; blk < nblocks; ++blk) {
        const device uchar* block = wrow + (size_t)blk * 144u;
        const float d = float(*(const device half*)block);
        const float dmin = float(*(const device half*)(block + 2u));
        const uint s0 = *(const device uint*)(block + 4u);
        const uint s1 = *(const device uint*)(block + 8u);
        const uint s2 = *(const device uint*)(block + 12u);
        uint sc0, mn0, sc1, mn1;
        if (qs_row < 2u) {
            const uint sh0 = qs_row * 16u;
            const uint sh1 = sh0 + 8u;
            sc0 = (s0 >> sh0) & 63u;
            sc1 = (s0 >> sh1) & 63u;
            mn0 = (s1 >> sh0) & 63u;
            mn1 = (s1 >> sh1) & 63u;
        } else {
            const uint sh0 = (qs_row - 2u) * 16u;
            const uint sh1 = sh0 + 8u;
            sc0 = (((s0 >> sh0) & 0xC0u) >> 2u) | ((s2 >> sh0) & 0x0Fu);
            sc1 = (((s0 >> sh1) & 0xC0u) >> 2u) | ((s2 >> sh1) & 0x0Fu);
            mn0 = (((s1 >> sh0) & 0xC0u) >> 2u) | (((s2 >> sh0) & 0xF0u) >> 4u);
            mn1 = (((s1 >> sh1) & 0xC0u) >> 2u) | (((s2 >> sh1) & 0xF0u) >> 4u);
        }
        const float sd0 = d * float(sc0);
        const float sm0 = dmin * float(mn0);
        const float sd1 = d * float(sc1);
        const float sm1 = dmin * float(mn1);
        const uint qw = *(const device uint*)(block + 16u + qs_row * 32u + pos);
        const device float* xb = X + ((size_t)blk << 8);
        const float4 x0 = *(const device float4*)(xb + j0 * 32u + pos);
        const float4 x1 = *(const device float4*)(xb + j1 * 32u + pos);
        const uint b0 = qw & 0xFFu;
        const uint b1 = (qw >> 8) & 0xFFu;
        const uint b2 = (qw >> 16) & 0xFFu;
        const uint b3 = qw >> 24;
        float sum = 0.0f;
        sum += (sd0 * float(b0 & 0xFu) - sm0) * x0.x;
        sum += (sd1 * float(b0 >> 4) - sm1) * x1.x;
        sum += (sd0 * float(b1 & 0xFu) - sm0) * x0.y;
        sum += (sd1 * float(b1 >> 4) - sm1) * x1.y;
        sum += (sd0 * float(b2 & 0xFu) - sm0) * x0.z;
        sum += (sd1 * float(b2 >> 4) - sm1) * x1.z;
        sum += (sd0 * float(b3 & 0xFu) - sm0) * x0.w;
        sum += (sd1 * float(b3 >> 4) - sm1) * x1.w;
        acc += sum;
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = acc;
}

// ---- prefill TensorOps GEMM ----------------------------------------------
// Tile: 64 output rows (M) x 128 tokens (N), BK=128 (four 32-element
// sub-blocks) per barrier. 128 threads: row = tid & 63, pair = tid >> 6.
// Each thread reads one 32-byte qs row and writes both its low- and high-nibble
// sub-blocks, so every weight byte is read once per tile.

struct GemmTensorParams {
    uint M;
    uint N;
    uint K;
    uint row_stride;
};

kernel void gemm_tensor_q4k(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant GemmTensorParams& p [[buffer(3)]],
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
                q4k_scale_min(scales, sub0, sc0, mn0);
                q4k_scale_min(scales, sub1, sc1, mn1);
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
