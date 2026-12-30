// Q4_0 GEMV kernels for Apple Silicon, copied from vein's
// shaders/mac/gemv.metal (draft Hub kernel repo).
//
// Original layout: GGUF/ggml Q4_0 rows, 18 bytes per 32 values.
// Repacked layout: per row, d[nb] (f16, padded to a 16-byte multiple) then
// qs[nb*16] (16-byte blocks). See repack_q4_0() in the Python wrapper.

#include <metal_stdlib>
using namespace metal;

struct GemvParams {
    uint M;
    uint K;
    uint row_stride;
    uint pad;
};

struct RepackParams {
    uint M;
    uint K;
    uint nb;
    uint dstride;
    uint qstride;
    uint pad;
};

// ggml Q4_0: 18 bytes per 32 values: half d, then 16 bytes qs.
// value[j] = d * ((qs[j] & 0xF) - 8), value[j+16] = d * ((qs[j] >> 4) - 8).
kernel void gemv_q4_0(
    device const uchar* W [[buffer(0)]],
    device const half*  X [[buffer(1)]],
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
        const device half* xb = X + ((size_t)b << 5);
        float sum = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            const ushort q = qs[j];
            const uint b0 = q & 0xFFu;
            const uint b1 = q >> 8;
            const uint i = j * 2u;
            sum += (float(b0 & 0x0Fu) - 8.0f) * float(xb[i]);
            sum += (float(b0 >> 4) - 8.0f) * float(xb[i + 16u]);
            sum += (float(b1 & 0x0Fu) - 8.0f) * float(xb[i + 1u]);
            sum += (float(b1 >> 4) - 8.0f) * float(xb[i + 17u]);
        }
        acc += sum * float(d);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = acc;
}

// Repacked Q4_0: per row, d[nb] (f16, padded to dstride bytes) then qs[nb*16]
// (16-byte blocks). Two lanes share a block (8 bytes each), so 32 lanes read
// 16 consecutive blocks with uint2 loads; 8 rows per threadgroup (8 simdgroups
// of 1 row). Measured 152 GB/s on M5 (memory-bandwidth ceiling).
kernel void gemv_q4_0_repacked(
    device const uchar* W [[buffer(0)]],
    device const half*  X [[buffer(1)]],
    device float*       Y [[buffer(2)]],
    constant RepackParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg * 8u + sg;
    if (row >= p.M) return;
    const uint b0 = lane >> 1;
    const uint h = lane & 1u;
    const device uchar* rb = W + (size_t)row * (p.dstride + p.qstride);
    float acc = 0.f;
    for (uint bb = b0; bb < p.nb; bb += 16u) {
        const device half* xb = X + (size_t)bb * 32u + h * 8u;
        float x0[8], x1[8];
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            x0[i] = float(xb[i]);
            x1[i] = float(xb[i + 16u]);
        }
        const half d = *(const device half*)(rb + (size_t)bb * 2u);
        const device uint2* qs = (const device uint2*)(rb + p.dstride + (size_t)bb * 16u + h * 8u);
        const uint2 q = *qs;
        float sum = 0.f;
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
    acc = simd_sum(acc);
    if (lane == 0u) Y[row] = acc;
}
