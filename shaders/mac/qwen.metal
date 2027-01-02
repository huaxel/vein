// Qwen3.6-35B-A3B (qwen35moe) decode kernels for vein on Metal.
// Activations are f32; weights stay in their GGUF quantized layout.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

constant uint iq3s_grid[512] = {
0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};
constant uint kmask_iq2xs[8] = { 1,2,4,8,16,32,64,128 };
constant float kvalues_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113, };

struct QGemvParams {
    uint M;
    uint K;
    uint row_stride;
    uint expert_bytes;
    uint n_slots;
    uint x_stride;
};

struct QMoeRepackParams {
    uint K;
    uint row_stride;
    uint n_rows;
    uint pad;
};

struct QMoeRepackCopyParams {
    uint nwords;
    uint pad;
};

// Repack routed IQ4_XS rows: per-row headers [nb][8] followed by qs [nb][128].
kernel void q_repack_iq4xs(
    device const uchar* W [[buffer(0)]],
    device uchar* D [[buffer(1)]],
    constant QMoeRepackParams& p [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr uint NR = 4u;
    const uint ru4 = p.row_stride >> 4u;
    const uint nb = p.K >> 8u;
    const uint qs_b = nb * 128u;
    threadgroup uint4 sbuf[NR * 68u];
    const threadgroup uchar* sbytes = (const threadgroup uchar*)sbuf;
    for (uint row0 = tg * NR; row0 < p.n_rows; row0 += p.pad * NR) {
    const uint nr = min(NR, p.n_rows - row0);
    const uint total = nr * ru4;
    const device uint4* src = (const device uint4*)(W + (size_t)row0 * p.row_stride);
    for (uint i = tid; i < total; i += 256u) sbuf[i] = src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint4* dst = (device uint4*)(D + (size_t)row0 * p.row_stride);
    for (uint i = tid; i < total; i += 256u) {
        const uint r = i / ru4;
        const uint j = i - r * ru4;
        const threadgroup uchar* srow = sbytes + r * p.row_stride;
        const uint dbase = j * 16u;
        uchar tmp[16];
        #pragma unroll
        for (uint b = 0; b < 16u; ++b) {
            const uint dp = dbase + b;
            uint sp;
            if (dp < qs_b) {
                const uint qb = dp >> 7u;
                sp = qb * 136u + 8u + (dp & 127u);
            } else {
                const uint d2 = dp - qs_b;
                const uint qb = d2 >> 3u;
                sp = qb * 136u + (d2 & 7u);
            }
            tmp[b] = srow[sp];
        }
        uint4 out;
        out.x = uint(tmp[0]) | (uint(tmp[1]) << 8u) | (uint(tmp[2]) << 16u) | (uint(tmp[3]) << 24u);
        out.y = uint(tmp[4]) | (uint(tmp[5]) << 8u) | (uint(tmp[6]) << 16u) | (uint(tmp[7]) << 24u);
        out.z = uint(tmp[8]) | (uint(tmp[9]) << 8u) | (uint(tmp[10]) << 16u) | (uint(tmp[11]) << 24u);
        out.w = uint(tmp[12]) | (uint(tmp[13]) << 8u) | (uint(tmp[14]) << 16u) | (uint(tmp[15]) << 24u);
        dst[i] = out;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void q_repack_copy(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant QMoeRepackCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint stride = 32768u * 256u;
    for (uint i = gid; i < p.nwords; i += stride) {
        ((device uint4*)dst)[i] = ((const device uint4*)src)[i];
    }
}

// Generic f32-activation GEMV over slot-indexed rows (expert id from ids[slot]).
// Dense tensors use gy=1 and ids[0]=0, x_stride=0.

kernel void q_gemv_q8(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    constant QGemvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint e = ids[slot];
    const uint nblocks = p.K >> 5;
    const device uchar* wrow = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride;
    const device float* xs = X + (size_t)slot * p.x_stride;
    float acc = 0.0f;
    for (uint b = lane; b < nblocks; b += 32u) {
        const device uchar* blk = wrow + (size_t)b * 34u;
        const half d = *(const device half*)blk;
        const device char* qs = (const device char*)(blk + 2u);
        const device float* xb = xs + ((size_t)b << 5);
        float sum = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 32u; ++j) sum += float(qs[j]) * xb[j];
        acc += sum * float(d);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[(size_t)slot * p.M + row] = acc;
}

kernel void q_gemv_f32(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    constant QGemvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint e = ids[slot];
    const uint k = p.K;
    const device float* wrow = W + ((size_t)e * p.expert_bytes + (size_t)row * p.row_stride) / 4u;
    const device float* xs = X + (size_t)slot * p.x_stride;
    float acc = 0.0f;
    const uint k4 = k >> 2;
    const device float4* w4 = (const device float4*)wrow;
    const device float4* x4 = (const device float4*)xs;
    for (uint t = lane; t < k4; t += 32u) {
        const float4 a = w4[t];
        const float4 b = x4[t];
        acc += dot(a, b);
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[(size_t)slot * p.M + row] = acc;
}

kernel void q_gemv_half(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    constant QGemvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint e = ids[slot];
    const uint k = p.K;
    const device half* wrow = (const device half*)(W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride);
    const device float* xs = X + (size_t)slot * p.x_stride;
    const device half4* w4 = (const device half4*)wrow;
    const device float4* x4 = (const device float4*)xs;
    const uint k4 = k >> 2;
    float acc = 0.0f;
    for (uint t = lane; t < k4; t += 32u) {
        const half4 a = w4[t];
        const float4 b = x4[t];
        acc += float(a.x) * b.x + float(a.y) * b.y + float(a.z) * b.z + float(a.w) * b.w;
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[(size_t)slot * p.M + row] = acc;
}

kernel void q_gemv_f32_dual(
    device const float* Wa [[buffer(0)]],
    device const float* Wb [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Ya [[buffer(3)]],
    device float* Yb [[buffer(4)]],
    device const uint* ids [[buffer(5)]],
    constant QGemvParams& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint e = ids[slot];
    const uint k = p.K;
    const size_t off = ((size_t)e * p.expert_bytes + (size_t)row * p.row_stride) / 4u;
    const device float* wa = Wa + off;
    const device float* wb = Wb + off;
    const device float* xs = X + (size_t)slot * p.x_stride;
    float aa = 0.0f;
    float ab = 0.0f;
    const uint k4 = k >> 2;
    const device float4* wa4 = (const device float4*)wa;
    const device float4* wb4 = (const device float4*)wb;
    const device float4* x4 = (const device float4*)xs;
    for (uint t = lane; t < k4; t += 32u) {
        const float4 xv = x4[t];
        aa += dot(wa4[t], xv);
        ab += dot(wb4[t], xv);
    }
    aa = simd_sum(aa);
    ab = simd_sum(ab);
    if (lane == 0u) {
        Ya[(size_t)slot * p.M + row] = aa;
        Yb[(size_t)slot * p.M + row] = ab;
    }
}

kernel void q_gemv_iq3s(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    constant QGemvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint e = ids[slot];
    const uint b = lane >> 2u;
    const uint sub = lane & 3u;
    const device uchar* wrow = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride;
    const device float* xs = X + (size_t)slot * p.x_stride;
    const device uchar* block = wrow + (size_t)b * 110u;
    const device float* xb = xs + (size_t)b * 256u;
    const float d = float(*(const device half*)block);
    const device uchar* qhb = block + 66u;
    const device uchar* signs = block + 74u;
    const device uchar* scales = block + 106u;
    float acc = 0.0f;
    for (uint pid = 0; pid < 4u; ++pid) {
        const uint scbyte = scales[pid];
        #pragma unroll
        for (uint halfid = 0; halfid < 2u; ++halfid) {
            const float db = d * (1.0f + 2.0f * float(halfid ? (scbyte >> 4) : (scbyte & 0xFu)));
            const uint qbase = 2u + pid * 16u + halfid * 8u;
            const uint sbase = pid * 8u + halfid * 4u + sub;
            const uint qhbyte = qhb[pid * 2u + halfid];
            const uint l = sub;
            const uint qidx1 = uint(block[qbase + 2u * l]) | ((qhbyte << (8u - 2u * l)) & 256u);
            const uint qidx2 = uint(block[qbase + 2u * l + 1u]) | ((qhbyte << (7u - 2u * l)) & 256u);
            const uint g1 = iq3s_grid[qidx1];
            const uint g2 = iq3s_grid[qidx2];
            const uint sb = signs[sbase];
            const device float* xp = xb + (pid * 2u + halfid) * 32u + sub * 8u;
            float dot = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                const float v1 = float((g1 >> (8u * j)) & 0xFFu) * ((sb & (1u << j)) ? -1.0f : 1.0f);
                const float v2 = float((g2 >> (8u * j)) & 0xFFu) * ((sb & (16u << j)) ? -1.0f : 1.0f);
                dot += v1 * xp[j] + v2 * xp[4u + j];
            }
            acc += db * dot;
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[(size_t)slot * p.M + row] = acc;
}

kernel void q_gemv_iq4xs(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    constant QGemvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint e = ids[slot];
    const uint nb = p.K >> 8u;
    const uint b = (nb == 2u) ? (lane >> 4u) : (lane >> 2u);
    const uint sub = (nb == 2u) ? (lane & 15u) : (lane & 3u);
    if (b >= nb) return;
    const device uchar* wrow = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride;
    const device float* xs = X + (size_t)slot * p.x_stride;
    const device uchar* hdr = wrow + nb * 128u + b * 8u;
    const device uchar* qs = wrow + b * 128u;
    const device float* xb = xs + (size_t)b * 256u;
    const float d = float(*(const device half*)hdr);
    const uint sh = uint(*(const device ushort*)(hdr + 2u));
    float acc = 0.0f;
    if (nb == 2u) {
        const uint ib = sub >> 1u;
        const uint jj = (sub & 1u) * 8u;
        const uint2 q8 = *(const device uint2*)(qs + sub * 8u);
        const uint scbyte = uint(hdr[4u + (ib >> 1u)]);
        const uint ls = ((scbyte >> (4u * (ib & 1u))) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
        const float dl = d * (float(ls) - 32.0f);
        const device float4* xa = (const device float4*)(xb + ib * 32u + jj);
        const device float4* xc = (const device float4*)(xb + ib * 32u + 16u + jj);
        const float4 a0 = xa[0];
        const float4 a1 = xa[1];
        const float4 c0 = xc[0];
        const float4 c1 = xc[1];
        const uint w0 = q8.x;
        const uint w1 = q8.y;
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            const uint word = (j < 4u) ? w0 : w1;
            const uint qb = (word >> ((j & 3u) * 8u)) & 0xFFu;
            const float xlo = (j == 0u) ? a0.x : (j == 1u) ? a0.y : (j == 2u) ? a0.z : (j == 3u) ? a0.w : (j == 4u) ? a1.x : (j == 5u) ? a1.y : (j == 6u) ? a1.z : a1.w;
            const float xhi = (j == 0u) ? c0.x : (j == 1u) ? c0.y : (j == 2u) ? c0.z : (j == 3u) ? c0.w : (j == 4u) ? c1.x : (j == 5u) ? c1.y : (j == 6u) ? c1.z : c1.w;
            acc += dl * (kvalues_iq4nl[qb & 0xFu] * xlo + kvalues_iq4nl[qb >> 4] * xhi);
        }
    } else {
        for (uint k = 0; k < 32u; ++k) {
            const uint idx = sub + k * 4u;
            const uint ib = idx >> 4;
            const uint jj = idx & 15u;
            const uchar qb = qs[idx];
            const uint scbyte = uint(hdr[4u + (ib >> 1u)]);
            const uint ls = ((scbyte >> (4u * (ib & 1u))) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
            const float dl = d * (float(ls) - 32.0f);
            const device float* xp = xb + ib * 32u + jj;
            acc += dl * (kvalues_iq4nl[qb & 0xFu] * xp[0] + kvalues_iq4nl[qb >> 4] * xp[16]);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[(size_t)slot * p.M + row] = acc;
}

kernel void q_gemv_q6k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    constant QGemvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint e = ids[slot];
    const uint nb = p.K >> 8;
    const uint lpb = 32u / nb;
    const uint b = lane / lpb;
    const uint sub = lane - b * lpb;
    if (b >= nb) return;
    const device uchar* wrow = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride;
    const device float* xs = X + (size_t)slot * p.x_stride;
    const device uchar* block = wrow + (size_t)b * 210u;
    const device float* xb = xs + (size_t)b * 256u;
    const float d = float(*(const device half*)(block + 208u));
    const uint q = sub & 3u;
    const uint g = sub >> 2;
    const uint ng = lpb >> 2;
    const uint lpc = 32u / ng;
    const uint lstart = g * lpc;
    const uint nibble = q >> 1;
    const uint qlo = q & 1u;
    float acc = 0.0f;
    #pragma unroll
    for (uint hp = 0; hp < 2u; ++hp) {
        const uint qlbase = hp * 64u;
        const uint qhbase = 128u + hp * 32u;
        const uint scbase = 192u + hp * 8u;
        for (uint li = 0; li < lpc; ++li) {
            const uint l = lstart + li;
            const uint qlb = block[qlbase + l + qlo * 32u];
            const uint low = nibble ? (qlb >> 4) : (qlb & 0xFu);
            const uint qhb = block[qhbase + l];
            const uint high = (qhb >> (2u * q)) & 3u;
            const int qv = int(low | (high << 4)) - 32;
            const int8_t sc = (int8_t)block[scbase + (l >> 4) + 2u * q];
            acc += d * float(sc) * float(qv) * xb[hp * 128u + q * 32u + l];
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[(size_t)slot * p.M + row] = acc;
}

kernel void q_gemv_q4(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    constant QGemvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint row0 = (tg.x * 4u + sg) * 4u;
    if (row0 >= p.M) return;
    const uint nblocks = p.K >> 5u;
    const device uchar* wbase = W + (size_t)row0 * p.row_stride;
    const device float* xs = X + (size_t)slot * p.x_stride;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = lane; b < nblocks; b += 32u) {
        uint4 q4[4];
        float sc[4];
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            if (row0 + r < p.M) {
                const device uchar* wrow = wbase + (size_t)r * p.row_stride;
                q4[r] = *(const device uint4*)(wrow + (size_t)b * 16u);
                sc[r] = float(*(const device half*)(wrow + (size_t)nblocks * 16u + (size_t)b * 2u));
            } else {
                q4[r] = uint4(0u, 0u, 0u, 0u);
                sc[r] = 0.0f;
            }
        }
        const device float* xb = xs + ((size_t)b << 5);
        float qdot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float xsum = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 4u; ++k) {
            const float4 xlo = *(const device float4*)(xb + k * 4u);
            const float4 xhi = *(const device float4*)(xb + 16u + k * 4u);
            const float x8[8] = {xlo.x, xhi.x, xlo.y, xhi.y, xlo.z, xhi.z, xlo.w, xhi.w};
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) xsum += x8[j];
            #pragma unroll
            for (uint r = 0; r < 4u; ++r) {
                const uint word = (k == 0u) ? q4[r].x : (k == 1u) ? q4[r].y : (k == 2u) ? q4[r].z : q4[r].w;
                float qd = 0.0f;
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    const uint nib = (word >> (4u * j)) & 15u;
                    qd += float(nib) * x8[j];
                }
                qdot[r] += qd;
            }
        }
        for (uint r = 0; r < 4u; ++r) acc[r] += sc[r] * (qdot[r] - 8.0f * xsum);
    }
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < p.M) Y[(size_t)slot * p.M + row0 + r] = v;
    }
}

struct Q8Q4Params { uint nblocks; uint row_blocks; };

kernel void q_q8_to_q4(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant Q8Q4Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.nblocks) return;
    const device uchar* sb = src + (size_t)gid * 34u;
    const uint row = gid / p.row_blocks;
    const uint blk = gid - row * p.row_blocks;
    device uchar* row_base = dst + (size_t)row * ((size_t)p.row_blocks * 18u);
    device uchar* db = row_base + (size_t)blk * 16u;
    const float d8 = float(*(const device half*)sb);
    const device char* qs = (const device char*)(sb + 2u);
    float vals[32];
    float minv = 0.0f;
    float maxv = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 32u; ++j) {
        const float v = d8 * float(qs[j]);
        vals[j] = v;
        minv = min(minv, v);
        maxv = max(maxv, v);
    }
    float scale = max(maxv / 7.0f, -minv / 8.0f);
    if (scale > 0.0f) {
        for (uint it = 0; it < 2u; ++it) {
            float s1 = 0.0f;
            float s2 = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 32u; ++j) {
                int qi = int(round(vals[j] / scale));
                qi = max(-8, min(7, qi));
                s1 += vals[j] * float(qi);
                s2 += float(qi * qi);
            }
            if (s2 > 0.0f) {
                const float ns = s1 / s2;
                if (ns > 0.0f) scale = ns;
            }
        }
    }
    const float dq = scale > 0.0f ? scale : 1.0f;
    *(device half*)(row_base + (size_t)p.row_blocks * 16u + (size_t)blk * 2u) = scale > 0.0f ? half(scale) : half(0.0f);
    device uchar* out = db;
    #pragma unroll
    for (uint j = 0; j < 16u; ++j) {
        int lo = int(round(vals[j] / dq));
        int hi = int(round(vals[j + 16u] / dq));
        lo = max(-8, min(7, lo));
        hi = max(-8, min(7, hi));
        out[j] = uchar((lo + 8) | ((hi + 8) << 4));
    }
}

struct QConvertParams { uint M; uint src_rs; uint dst_rs; uint pad; };
kernel void q_q6k_to_q8(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant QConvertParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint nb_row = p.dst_rs / 34u;
    if (gid >= p.M * nb_row) return;
    const uint row = gid / nb_row;
    const uint blk = gid - row * nb_row;
    const uint q6blk = blk >> 3;
    const uint within = blk & 7u;
    const uint hp = within >> 2;
    const uint q = within & 3u;
    const device uchar* block = src + (size_t)row * p.src_rs + (size_t)q6blk * 210u;
    const float d = float(*(const device half*)(block + 208u));
    const uint qlbase = hp * 64u;
    const uint qhbase = 128u + hp * 32u;
    const uint scbase = 192u + hp * 8u;
    float vals[32];
    float amax = 0.0f;
    for (uint l = 0; l < 32u; ++l) {
        const uint qlb = block[qlbase + l + (q & 1u) * 32u];
        const uint low = (q < 2u) ? (qlb & 0xFu) : (qlb >> 4);
        const uint qhb = block[qhbase + l];
        const uint high = (qhb >> (2u * q)) & 3u;
        const int qv = int(low | (high << 4)) - 32;
        const int8_t sc = (int8_t)block[scbase + (l >> 4) + 2u * q];
        const float v = d * float(sc) * float(qv);
        vals[l] = v;
        amax = max(amax, fabs(v));
    }
    const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    device uchar* out = dst + (size_t)row * p.dst_rs + (size_t)blk * 34u;
    *(device half*)out = amax > 0.0f ? half(scale) : half(0.0f);
    device char* qs = (device char*)(out + 2u);
    for (uint l = 0; l < 32u; ++l) {
        int qv = int(round(vals[l] / scale));
        qv = max(-127, min(127, qv));
        qs[l] = char(qv);
    }
}


kernel void q_q6k_to_q4(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant QConvertParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint nb_row = p.src_rs / 210u * 8u; // Q4 blocks per row (K/32)
    if (gid >= p.M * nb_row) return;
    const uint row = gid / nb_row;
    const uint blk = gid - row * nb_row;
    const uint q6blk = blk >> 3;
    const uint within = blk & 7u;
    const uint hp = within >> 2;
    const uint q = within & 3u;
    const device uchar* block = src + (size_t)row * p.src_rs + (size_t)q6blk * 210u;
    const float d = float(*(const device half*)(block + 208u));
    const uint qlbase = hp * 64u;
    const uint qhbase = 128u + hp * 32u;
    const uint scbase = 192u + hp * 8u;
    float vals[32];
    float minv = 0.0f;
    float maxv = 0.0f;
    for (uint l = 0; l < 32u; ++l) {
        const uint qlb = block[qlbase + l + (q & 1u) * 32u];
        const uint low = (q < 2u) ? (qlb & 0xFu) : (qlb >> 4);
        const uint qhb = block[qhbase + l];
        const uint high = (qhb >> (2u * q)) & 3u;
        const int qv = int(low | (high << 4)) - 32;
        const int8_t sc = (int8_t)block[scbase + (l >> 4) + 2u * q];
        const float v = d * float(sc) * float(qv);
        vals[l] = v;
        minv = min(minv, v);
        maxv = max(maxv, v);
    }
    float scale = max(maxv / 7.0f, -minv / 8.0f);
    if (scale > 0.0f) {
        // Two least-squares refinements of the block scale (same as q_q8_to_q4).
        for (uint it = 0; it < 2u; ++it) {
            float s1 = 0.0f;
            float s2 = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 32u; ++j) {
                int qi = int(round(vals[j] / scale));
                qi = max(-8, min(7, qi));
                s1 += vals[j] * float(qi);
                s2 += float(qi * qi);
            }
            if (s2 > 0.0f) {
                const float ns = s1 / s2;
                if (ns > 0.0f) scale = ns;
            }
        }
    }
    const float dq = scale > 0.0f ? scale : 1.0f;
    const uint row_blocks = p.dst_rs / 18u;
    device uchar* row_base = dst + (size_t)row * p.dst_rs;
    device uchar* packed = row_base + (size_t)blk * 16u;
    *(device half*)(row_base + (size_t)row_blocks * 16u + (size_t)blk * 2u) = scale > 0.0f ? half(scale) : half(0.0f);
    for (uint j = 0; j < 16u; ++j) {
        int lo = int(round(vals[j] / dq));
        int hi = int(round(vals[j + 16u] / dq));
        lo = max(-8, min(7, lo));
        hi = max(-8, min(7, hi));
        packed[j] = uchar((lo + 8) | ((hi + 8) << 4));
    }
}

// ---- elementwise / norm ----------------------------------------------------

struct QElemParams { uint n; uint pad; };

kernel void q_add_inplace(
    device float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant QElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.n) a[gid] += b[gid];
}

struct QZeroParams { uint n; uint stride; };

kernel void q_zero(
    device float* a [[buffer(0)]],
    constant QZeroParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    for (uint i = gid; i < p.n; i += p.stride) a[i] = 0.0f;
}

struct QNormParams { uint n; float eps; uint pad; };

kernel void q_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant QNormParams& p [[buffer(3)]],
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
        const float v = xr[i];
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
    for (uint i = tid; i < n; i += 256u) yr[i] = xr[i] * inv * w[i];
}

// Q8_0 row -> f32 embedding.
kernel void q_embed_q8(
    device const uchar* W [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant QGemvParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.K) return;
    const uint blk = gid >> 5;
    const uint j = gid & 31u;
    const device uchar* b = W + (size_t)p.expert_bytes * 0u + (size_t)blk * 34u;
    const float d = float(*(const device half*)b);
    const device char* qs = (const device char*)(b + 2u);
    out[gid] = d * float(qs[j]);
}

// ---- GDN ------------------------------------------------------------------

kernel void q_conv_silu(
    device const float* proj [[buffer(0)]],
    device float* state [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant QElemParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    const uint c = gid;
    const uint n = p.n;
    if (c >= n) return;
    const float h0 = state[c];
    const float h1 = state[n + c];
    const float h2 = state[2u * n + c];
    const float x = proj[c];
    const device float* wc = w + (size_t)c * 4u;
    float s = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x;
    s = s / (1.0f + exp(-s));
    out[c] = s;
    state[c] = h1;
    state[n + c] = h2;
    state[2u * n + c] = x;
}

struct QL2Params { uint n_heads; uint head_dim; float eps; uint pad; };

kernel void q_l2_heads(
    device const float* qkv [[buffer(0)]],
    device float* qn [[buffer(1)]],
    device float* kn [[buffer(2)]],
    constant QL2Params& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint hd = p.head_dim;
    const uint h = tg;
    const device float* qr = qkv + (size_t)h * hd;
    const device float* kr = qkv + (size_t)p.n_heads * hd + (size_t)h * hd;
    float sq = 0.0f;
    float sk = 0.0f;
    for (uint i = tid; i < hd; i += 128u) {
        const float qv = qr[i];
        const float kv = kr[i];
        sq += qv * qv;
        sk += kv * kv;
    }
    sq = simd_sum(sq);
    sk = simd_sum(sk);
    threadgroup float red[8];
    if (lane == 0u) { red[sg] = sq; red[4u + sg] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float vq = (lane < 4u) ? red[lane] : 0.0f;
        float vk = (lane < 4u) ? red[4u + lane] : 0.0f;
        vq = simd_sum(vq);
        vk = simd_sum(vk);
        if (lane == 0u) { red[0] = vq; red[4] = vk; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invq = rsqrt(red[0] + p.eps);
    const float invk = rsqrt(red[4] + p.eps);
    for (uint i = tid; i < hd; i += 128u) {
        qn[(size_t)h * hd + i] = qr[i] * invq;
        kn[(size_t)h * hd + i] = kr[i] * invk;
    }
}

kernel void q_gdn_gate(
    device const float* alpha [[buffer(0)]],
    device const float* beta [[buffer(1)]],
    device const float* ssm_a [[buffer(2)]],
    device const float* ssm_dt [[buffer(3)]],
    device float* beta_sig [[buffer(4)]],
    device float* gate [[buffer(5)]],
    constant QElemParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    const float b = beta[gid];
    beta_sig[gid] = 1.0f / (1.0f + exp(-b));
    const float a = alpha[gid] + ssm_dt[gid];
    const float sp = a > 20.0f ? a : log(1.0f + exp(a));
    gate[gid] = sp * ssm_a[gid];
}

struct QGdnStepParams { uint n_v_heads; uint n_k_heads; uint head_dim; float scale; };

kernel void q_gdn_step(
    device const float* qn [[buffer(0)]],
    device const float* kn [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* gate [[buffer(4)]],
    device half* state [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant QGdnStepParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tg;
    const uint hd = p.head_dim;
    const uint kh = h % p.n_k_heads;
    const uint j = tid;
    const float bg = beta[h];
    const float d = exp(gate[h]);
    const device float* kr = kn + (size_t)kh * hd;
    const device float* qr = qn + (size_t)kh * hd;
    const device float* vr = v + (size_t)h * hd;
    device half* st = state + (size_t)h * hd * hd;
    float row[128];
    float dot = 0.0f;
    for (uint i = 0; i < hd; ++i) {
        const float s = float(st[(size_t)i * hd + j]) * d;
        row[i] = s;
        dot += s * kr[i];
    }
    const float delta = (vr[j] - dot) * bg;
    float osum = 0.0f;
    for (uint i = 0; i < hd; ++i) {
        const float nv = row[i] + kr[i] * delta;
        st[(size_t)i * hd + j] = half(nv);
        osum += nv * qr[i];
    }
    out[(size_t)h * hd + j] = osum * p.scale;
}

kernel void q_gdn_norm_gate(
    device const float* x [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant QNormParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint hd = p.n;
    const device float* xr = x + (size_t)tg * hd;
    const device float* zr = z + (size_t)tg * hd;
    device float* yr = out + (size_t)tg * hd;
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 128u) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float red[4];
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 4u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(hd) + p.eps);
    for (uint i = tid; i < hd; i += 128u) {
        const float zv = zr[i];
        const float silu = zv / (1.0f + exp(-zv));
        yr[i] = xr[i] * inv * w[i] * silu;
    }
}

// ---- MoE / FFN -------------------------------------------------------------

kernel void q_swiglu(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant QElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    const float x = g[gid];
    out[gid] = (x / (1.0f + exp(-x))) * u[gid];
}

struct QMoeCombineParams { uint n; uint n_slots; };

kernel void q_moe_combine(
    device const float* partials [[buffer(0)]],
    device const float* wts [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant QMoeCombineParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    float acc = 0.0f;
    for (uint s = 0; s < p.n_slots; ++s) acc += partials[(size_t)s * p.n + gid] * wts[s];
    out[gid] = acc;
}

struct QFinishParams { uint n; uint K; uint pad0; uint pad1; };

kernel void q_finish_ffn(
    device const float* gate_w [[buffer(0)]],
    device const float* post_norm [[buffer(1)]],
    device const float* moe_out [[buffer(2)]],
    device const float* shexp_out [[buffer(3)]],
    device float* x [[buffer(4)]],
    device float* gate_scalar [[buffer(5)]],
    constant QFinishParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    float dot = 0.0f;
    for (uint i = tid; i < p.K; i += 256u) dot += gate_w[i] * post_norm[i];
    dot = simd_sum(dot);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) gate_scalar[0] = 1.0f / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g = gate_scalar[0];
    for (uint i = tid; i < p.n; i += 256u) x[i] = x[i] + moe_out[i] + shexp_out[i] * g;
}

struct QRouterParams { uint n_exp; uint n_used; uint pad0; uint pad1; };

kernel void q_router_select(
    device const float* logits [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* wts [[buffer(2)]],
    constant QRouterParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float red[8];
    threadgroup uint redi[8];
    threadgroup uint sel[8];
    threadgroup float selw[8];
    threadgroup float tcand[256];
    const uint e = tid;
    float myv = e < p.n_exp ? logits[e] : -INFINITY;
    // max
    float m = myv;
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) m = max(m, simd_shuffle_down(m, off));
    if (lane == 0u) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? red[lane] : -INFINITY;
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) v = max(v, simd_shuffle_down(v, off));
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = red[0];
    // Every thread must have copied the max out of red[] before the sum phase
    // reuses the same slot; without this a fast simdgroup overwrites red[0] under
    // a slow one and that thread normalises by a partial sum.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ex = e < p.n_exp ? exp(myv - mx) : 0.0f;
    float s = ex;
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) s += simd_shuffle_down(s, off);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? red[lane] : 0.0f;
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) v += simd_shuffle_down(v, off);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invsum = 1.0f / red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tcand[e & 255u] = myv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < p.n_used; ++k) {
        float bv = tcand[e & 255u];
        uint bi = e;
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(bv, off);
            const uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { red[sg] = bv; redi[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tv = (lane < 8u) ? red[lane] : -INFINITY;
            uint ti = (lane < 8u) ? redi[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (uint off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_down(tv, off);
                const uint oi = simd_shuffle_down(ti, off);
                if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
            }
            if (lane == 0u) { red[0] = tv; redi[0] = ti; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint best = redi[0];
        if (tid == 0u) {
            sel[k] = best;
            selw[k] = exp(logits[best & 255u] - mx) * invsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == best) tcand[best & 255u] = -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0; k < p.n_used; ++k) wsum += selw[k];
        for (uint k = 0; k < p.n_used; ++k) {
            ids[k] = sel[k];
            wts[k] = selw[k] / wsum;
        }
    }
}

// ---- full attention --------------------------------------------------------

struct QAttnPrepParams {
    uint n_heads;
    uint hd;
    uint n_rot;
    uint pos;
    uint max_ctx;
    float freq_base;
    float eps;
    uint in_stride;
};

kernel void q_attn_q_prep(
    device const float* qg [[buffer(0)]],
    device const float* wq [[buffer(1)]],
    device float* qout [[buffer(2)]],
    device float* gate [[buffer(3)]],
    constant QAttnPrepParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint hd = p.hd;
    const uint h = tg;
    const device float* in = qg + (size_t)h * p.in_stride;
    device float* out = qout + (size_t)h * hd;
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        const float v = in[i];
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
    const float inv = rsqrt(red[0] / float(hd) + p.eps);
    for (uint i = tid; i < hd; i += 256u) {
        out[i] = in[i] * inv * wq[i];
        const float gv = in[hd + i];
        gate[(size_t)h * hd + i] = 1.0f / (1.0f + exp(-gv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.n_rot / 2u) {
        const uint i = tid;
        const float theta = float(p.pos) * powr(p.freq_base, -2.0f * float(i) / float(p.n_rot));
        const float c = cos(theta);
        const float s = sin(theta);
        const float x0 = out[i];
        const float x1 = out[i + p.n_rot / 2u];
        out[i] = x0 * c - x1 * s;
        out[i + p.n_rot / 2u] = x0 * s + x1 * c;
    }
}

kernel void q_attn_k_store(
    device const float* kin [[buffer(0)]],
    device const float* wk [[buffer(1)]],
    device half* kcache [[buffer(2)]],
    constant QAttnPrepParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint hd = p.hd;
    const uint h = tg;
    const device float* in = kin + (size_t)h * hd;
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        const float v = in[i];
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
    const float inv = rsqrt(red[0] / float(hd) + p.eps);
    threadgroup float tmp[256];
    for (uint i = tid; i < hd; i += 256u) tmp[i] = in[i] * inv * wk[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.n_rot / 2u) {
        const uint i = tid;
        const float theta = float(p.pos) * powr(p.freq_base, -2.0f * float(i) / float(p.n_rot));
        const float c = cos(theta);
        const float s = sin(theta);
        const float x0 = tmp[i];
        const float x1 = tmp[i + p.n_rot / 2u];
        tmp[i] = x0 * c - x1 * s;
        tmp[i + p.n_rot / 2u] = x0 * s + x1 * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* out = kcache + ((size_t)h * p.max_ctx + p.pos) * hd;
    for (uint i = tid; i < hd; i += 256u) out[i] = half(tmp[i]);
}

kernel void q_attn_v_store(
    device const float* vin [[buffer(0)]],
    device half* vcache [[buffer(1)]],
    constant QAttnPrepParams& p [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tg >= p.n_heads || tid >= p.hd) return;
    vcache[((size_t)tg * p.max_ctx + p.pos) * p.hd + tid] = half(vin[(size_t)tg * p.hd + tid]);
}

struct QAttnParams { uint n_heads; uint n_kv_heads; uint hd; uint pos; uint max_ctx; float scale; float pad0; float pad1; };

kernel void q_attention(
    device const float* q [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const half* kcache [[buffer(2)]],
    device const half* vcache [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant QAttnParams& p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tg;
    const uint hd = p.hd;
    const uint kvh = h / (p.n_heads / p.n_kv_heads);
    const uint dbase = lane * 8u;
    const device float* qr = q + (size_t)h * hd;
    const device float* gr = gate + (size_t)h * hd;
    const device half* kr = kcache + ((size_t)kvh * p.max_ctx) * hd;
    const device half* vr = vcache + ((size_t)kvh * p.max_ctx) * hd;
    float qreg[8];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) qreg[i] = qr[dbase + i];
    float acc[8];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) acc[i] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (uint j = 0; j <= p.pos; ++j) {
        const device half* kj = kr + (size_t)j * hd + dbase;
        const float4 k0 = float4(*(const device half4*)kj);
        const float4 k1 = float4(*(const device half4*)(kj + 4));
        float dot = qreg[0] * k0.x + qreg[1] * k0.y + qreg[2] * k0.z + qreg[3] * k0.w
                  + qreg[4] * k1.x + qreg[5] * k1.y + qreg[6] * k1.z + qreg[7] * k1.w;
        dot = simd_sum(dot) * p.scale;
        if (dot > m) {
            const float a = exp(m - dot);
            l = l * a + 1.0f;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) acc[i] *= a;
            m = dot;
            const device half* vj = vr + (size_t)j * hd + dbase;
            const float4 v0 = float4(*(const device half4*)vj);
            const float4 v1 = float4(*(const device half4*)(vj + 4));
            acc[0] += v0.x; acc[1] += v0.y; acc[2] += v0.z; acc[3] += v0.w;
            acc[4] += v1.x; acc[5] += v1.y; acc[6] += v1.z; acc[7] += v1.w;
        } else {
            const float w = exp(dot - m);
            l += w;
            const device half* vj = vr + (size_t)j * hd + dbase;
            const float4 v0 = float4(*(const device half4*)vj);
            const float4 v1 = float4(*(const device half4*)(vj + 4));
            acc[0] += w * v0.x; acc[1] += w * v0.y; acc[2] += w * v0.z; acc[3] += w * v0.w;
            acc[4] += w * v1.x; acc[5] += w * v1.y; acc[6] += w * v1.z; acc[7] += w * v1.w;
        }
    }
    const float inv = 1.0f / l;
    device float* orow = out + (size_t)h * hd + dbase;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) orow[i] = acc[i] * inv * gr[dbase + i];
}

// ---- argmax ---------------------------------------------------------------

struct QArgmaxParams { uint n; uint n_part; uint pad0; uint pad1; };

kernel void q_argmax_partial(
    device const float* logits [[buffer(0)]],
    device float* vals [[buffer(1)]],
    device uint* idxs [[buffer(2)]],
    constant QArgmaxParams& p [[buffer(3)]],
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

kernel void q_argmax_final(
    device const float* vals [[buffer(0)]],
    device const uint* idxs [[buffer(1)]],
    device uint* out [[buffer(2)]],
    constant QArgmaxParams& p [[buffer(3)]],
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


// ===================== prefill (batched) kernels ============================

struct QEmbedBatchParams { uint nt; uint K; uint row_stride; uint pad; };

kernel void q_embed_q8_batch(
    device const uchar* W [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant QEmbedBatchParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint n = p.nt * p.K;
    if (gid >= n) return;
    const uint t = gid / p.K;
    const uint d = gid - t * p.K;
    const uint tok = ids[t];
    const uint blk = d >> 5;
    const uint j = d & 31u;
    const device uchar* b = W + (size_t)tok * p.row_stride + (size_t)blk * 34u;
    const float sc = float(*(const device half*)b);
    const device char* qs = (const device char*)(b + 2u);
    out[gid] = sc * float(qs[j]);
}

kernel void q_f32_to_half(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant QElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint base = gid * 4u;
    if (base + 3u < p.n) {
        const float4 v = ((const device float4*)src)[gid];
        const half4 h = half4(half(v.x), half(v.y), half(v.z), half(v.w));
        ((device half4*)dst)[gid] = h;
    } else if (base < p.n) {
        for (uint j = 0; base + j < p.n; ++j) dst[base + j] = half(src[base + j]);
    }
}

inline void q4t_store(ushort q, uint i, half2 sc, half2 bv, threadgroup half* srow) {
    const half2 p0 = sc * half2(half(q & 0x000Fu), half((q >> 8) & 0x000Fu)) + bv;
    const half2 p1 = sc * half2(half((q >> 4) & 0x000Fu), half((q >> 12) & 0x000Fu)) + bv;
    *((threadgroup half2*)(srow + 2u * i)) = p0;
    *((threadgroup half2*)(srow + 16u + 2u * i)) = p1;
}

inline void q4t_dequant_shared(uint4 q4, half d, threadgroup half* srow) {
    const half2 sc = half2(d, d);
    const half2 bv = half2(half(-8.0f) * d, half(-8.0f) * d);
    q4t_store(ushort(q4.x), 0u, sc, bv, srow);
    q4t_store(ushort(q4.x >> 16u), 1u, sc, bv, srow);
    q4t_store(ushort(q4.y), 2u, sc, bv, srow);
    q4t_store(ushort(q4.y >> 16u), 3u, sc, bv, srow);
    q4t_store(ushort(q4.z), 4u, sc, bv, srow);
    q4t_store(ushort(q4.z >> 16u), 5u, sc, bv, srow);
    q4t_store(ushort(q4.w), 6u, sc, bv, srow);
    q4t_store(ushort(q4.w >> 16u), 7u, sc, bv, srow);
}

struct QGemmTensorParams { uint M; uint N; uint K; uint row_stride; };

kernel void q_gemm_q4_tensor(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant QGemmTensorParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint m0 = tg.x * 64u;
    const uint n0 = tg.y * 128u;
    threadgroup half sa[2 * 64 * 40];
    const uint nblocks = p.K >> 5;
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
    const uint slot = tid >> 6u;
    const uint m = m0 + row;
    for (uint b = 0; b < nblocks; b += 2u) {
        const uint bb = b + slot;
        if (bb < nblocks) {
            if (m < p.M) {
                const device uchar* wrow = W + (size_t)m * p.row_stride;
                const half d = *(const device half*)(wrow + (size_t)nblocks * 16u + (size_t)bb * 2u);
                const uint4 q4 = *(const device uint4*)(wrow + (size_t)bb * 16u);
                q4t_dequant_shared(q4, d, sa + (size_t)slot * (64u * 40u) + row * 40u);
            } else {
                #pragma unroll
                for (uint j = 0; j < 32u; ++j) sa[(size_t)slot * (64u * 40u) + row * 40u + j] = half(0.0f);
            }
        } else if (slot == 0u && m >= p.M) {
            #pragma unroll
            for (uint j = 0; j < 32u; ++j) sa[row * 40u + j] = half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tAv = metal::tensor((device half*)(X + (size_t)n0 * p.K + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        auto tBv = metal::tensor(sa, extents_t(32, 64), strides_t{1, 40});
        op.run(tAv, tBv, ct_c);
        if (b + 1u < nblocks) {
            auto tAv1 = metal::tensor((device half*)(X + (size_t)n0 * p.K + (b + 1u) * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
            auto tBv1 = metal::tensor(sa + 64u * 40u, extents_t(32, 64), strides_t{1, 40});
            op.run(tAv1, tBv1, ct_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* yp = Y + (size_t)n0 * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}

struct QGemmF32Params { uint M; uint K; uint T; uint pad; };

kernel void q_gemm_f32_batch(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant QGemmF32Params& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint n0 = tg.y * 32u;
    const uint n_rem = min(32u, p.T - n0);
    const uint k4 = p.K >> 2;
    const device float4* w4 = (const device float4*)(W + (size_t)row * p.K);
    float acc[32];
    #pragma unroll
    for (uint j = 0; j < 32u; ++j) acc[j] = 0.0f;
    for (uint t = lane; t < k4; t += 32u) {
        const float4 a = w4[t];
        if (n_rem == 32u) {
            #pragma unroll
            for (uint j = 0; j < 32u; ++j) {
                const device float4* x4 = (const device float4*)(X + (size_t)(n0 + j) * p.K);
                acc[j] += dot(a, x4[t]);
            }
        } else {
            for (uint j = 0; j < n_rem; ++j) {
                const device float4* x4 = (const device float4*)(X + (size_t)(n0 + j) * p.K);
                acc[j] += dot(a, x4[t]);
            }
        }
    }
    if (n_rem == 32u) {
        #pragma unroll
        for (uint j = 0; j < 32u; ++j) {
            const float v = simd_sum(acc[j]);
            if (lane == 0u) Y[(size_t)(n0 + j) * p.M + row] = v;
        }
    } else {
        for (uint j = 0; j < n_rem; ++j) {
            const float v = simd_sum(acc[j]);
            if (lane == 0u) Y[(size_t)(n0 + j) * p.M + row] = v;
        }
    }
}

struct QConvBatchParams {
    uint n; uint T; uint snap_layer; uint snap_tstride;
    uint snap_lstride; uint snap_on; uint pad0; uint pad1;
};

kernel void q_conv_silu_batch(
    device const float* proj [[buffer(0)]],
    device const float* state_in [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    device float* state_out [[buffer(4)]],
    constant QConvBatchParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    const uint c = gid;
    if (c >= p.n) return;
    const uint n = p.n;
    float h0 = state_in[c];
    float h1 = state_in[n + c];
    float h2 = state_in[2u * n + c];
    const device float* wc = w + (size_t)c * 4u;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    for (uint t = 0; t < p.T; ++t) {
        const float x = proj[(size_t)t * n + c];
        float s = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        s = s / (1.0f + exp(-s));
        out[(size_t)t * n + c] = s;
        h0 = h1; h1 = h2; h2 = x;
    }
    state_out[c] = h0;
    state_out[n + c] = h1;
    state_out[2u * n + c] = h2;
}

struct QL2BatchParams { uint n_heads; uint head_dim; float eps; uint T; uint qkv_stride; uint qk_dim; };

kernel void q_l2_heads_batch(
    device const float* qkv [[buffer(0)]],
    device float* qn [[buffer(1)]],
    device float* kn [[buffer(2)]],
    constant QL2BatchParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint t = tg.y;
    const uint hd = p.head_dim;
    const device float* qr = qkv + (size_t)t * p.qkv_stride + (size_t)h * hd;
    const device float* kr = qr + p.qk_dim;
    float sq = 0.0f, sk = 0.0f;
    for (uint i = tid; i < hd; i += 128u) {
        sq += qr[i] * qr[i];
        sk += kr[i] * kr[i];
    }
    sq = simd_sum(sq);
    sk = simd_sum(sk);
    threadgroup float red[8];
    if (lane == 0u) { red[sg] = sq; red[4u + sg] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float vq = (lane < 4u) ? red[lane] : 0.0f;
        float vk = (lane < 4u) ? red[4u + lane] : 0.0f;
        vq = simd_sum(vq);
        vk = simd_sum(vk);
        if (lane == 0u) { red[0] = vq; red[4] = vk; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invq = rsqrt(red[0] + p.eps);
    const float invk = rsqrt(red[4] + p.eps);
    device float* qo = qn + (size_t)t * p.qk_dim + (size_t)h * hd;
    device float* ko = kn + (size_t)t * p.qk_dim + (size_t)h * hd;
    for (uint i = tid; i < hd; i += 128u) {
        qo[i] = qr[i] * invq;
        ko[i] = kr[i] * invk;
    }
}

struct QGdnGateBatchParams { uint n_heads; uint T; uint pad0; uint pad1; };

kernel void q_gdn_gate_batch(
    device const float* alpha [[buffer(0)]],
    device const float* beta [[buffer(1)]],
    device const float* ssm_a [[buffer(2)]],
    device const float* ssm_dt [[buffer(3)]],
    device float* beta_sig [[buffer(4)]],
    device float* gate [[buffer(5)]],
    constant QGdnGateBatchParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    const uint tot = p.n_heads * p.T;
    if (gid >= tot) return;
    const uint h = gid % p.n_heads;
    const float b = beta[gid];
    beta_sig[gid] = 1.0f / (1.0f + exp(-b));
    const float a = alpha[gid] + ssm_dt[h];
    const float sp = a > 20.0f ? a : log(1.0f + exp(a));
    gate[gid] = sp * ssm_a[h];
}

struct QGdnStepBatchParams {
    uint n_v_heads;
    uint n_k_heads;
    uint head_dim;
    float scale;
    uint T;
    uint qk_dim;
    uint v_stride;
    uint out_stride;
    uint snap_layer;
    uint snap_tstride;
    uint snap_lstride;
    uint snap_on;
};

kernel void q_gdn_step_batch(
    device const float* qn [[buffer(0)]],
    device const float* kn [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* gate [[buffer(4)]],
    device const half* state_in [[buffer(5)]],
    device float* out [[buffer(6)]],
    device half* state_out [[buffer(7)]],
    constant QGdnStepBatchParams& p [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tg;
    const uint j = tid >> 2u;
    const uint g = tid & 3u;
    const uint lane = tid & 31u;
    const uint kh = h % p.n_k_heads;
    const device half* st = state_in + (size_t)h * 128u * 128u;
    device half* sto = state_out + (size_t)h * 128u * 128u;
    float row[32];
    #pragma unroll
    for (uint k = 0; k < 32u; ++k) row[k] = float(st[(size_t)(g * 32u + k) * 128u + j]);
    for (uint t = 0; t < p.T; ++t) {
        const float bg = beta[(size_t)t * p.n_v_heads + h];
        const float d = exp(gate[(size_t)t * p.n_v_heads + h]);
        const device float* kr = kn + (size_t)t * p.qk_dim + (size_t)kh * 128u + g * 32u;
        const device float* qr = qn + (size_t)t * p.qk_dim + (size_t)kh * 128u + g * 32u;
        const float vj = v[(size_t)t * p.v_stride + (size_t)h * 128u + j];
        float dot = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 32u; ++k) {
            const float s = row[k] * d;
            row[k] = s;
            dot += s * kr[k];
        }
        dot += simd_shuffle_down(dot, 1u);
        dot += simd_shuffle_down(dot, 2u);
        const uint base_lane = lane & ~3u;
        const float total = simd_shuffle(dot, (ushort)base_lane);
        const float delta = (vj - total) * bg;
        float osum = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 32u; ++k) {
            const float nv = row[k] + kr[k] * delta;
            row[k] = nv;
            osum += nv * qr[k];
        }
        osum += simd_shuffle_down(osum, 1u);
        osum += simd_shuffle_down(osum, 2u);
        if (g == 0u) out[(size_t)t * p.out_stride + (size_t)h * 128u + j] = osum * p.scale;
    }
    #pragma unroll
    for (uint k = 0; k < 32u; ++k) sto[(size_t)(g * 32u + k) * 128u + j] = half(row[k]);
}

struct QGdnNormBatchParams { uint n_heads; uint hd; float eps; uint T; uint write_f32; uint pad0; uint pad1; uint pad2; };

kernel void q_gdn_norm_gate_batch(
    device const float* x [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    device half* out_h [[buffer(4)]],
    constant QGdnNormBatchParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint t = tg.y;
    const uint hd = p.hd;
    const size_t off = ((size_t)t * p.n_heads + h) * hd;
    const device float* xr = x + off;
    const device float* zr = z + off;
    device float* yr = out + off;
    device half* yhr = out_h + off;
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 128u) ss += xr[i] * xr[i];
    ss = simd_sum(ss);
    threadgroup float red[4];
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 4u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(red[0] / float(hd) + p.eps);
    for (uint i = tid; i < hd; i += 128u) {
        const float zv = zr[i];
        const float silu = zv / (1.0f + exp(-zv));
        const float val = xr[i] * inv * w[i] * silu;
        if (p.write_f32 != 0u) yr[i] = val;
        yhr[i] = half(val);
    }
}

// Router selection, one threadgroup (256 threads) per token.
kernel void q_router_select_batch(
    device const float* logits_all [[buffer(0)]],
    device uint* ids_all [[buffer(1)]],
    device float* wts_all [[buffer(2)]],
    constant QRouterParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float red[8];
    threadgroup uint redi[8];
    threadgroup uint sel[8];
    threadgroup float selw[8];
    // Candidates live in threadgroup memory so that retiring a winner is
    // visible to every thread at the next barrier; a per-thread register
    // mutated inside a divergent branch made the selected set and its weights
    // vary between otherwise identical runs.
    threadgroup float tcand[256];
    const device float* logits = logits_all + (size_t)tg * p.n_exp;
    device uint* ids = ids_all + (size_t)tg * p.n_used;
    device float* wts = wts_all + (size_t)tg * p.n_used;
    const uint e = tid;
    float myv = e < p.n_exp ? logits[e] : -INFINITY;
    float m = myv;
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) m = max(m, simd_shuffle_down(m, off));
    if (lane == 0u) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? red[lane] : -INFINITY;
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) v = max(v, simd_shuffle_down(v, off));
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = red[0];
    // Every thread must have copied the max out of red[] before the sum phase
    // reuses the same slot; without this a fast simdgroup overwrites red[0] under
    // a slow one and that thread normalises by a partial sum.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ex = e < p.n_exp ? exp(myv - mx) : 0.0f;
    float s = ex;
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) s += simd_shuffle_down(s, off);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? red[lane] : 0.0f;
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) v += simd_shuffle_down(v, off);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invsum = 1.0f / red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tcand[e & 255u] = myv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < p.n_used; ++k) {
        float bv = tcand[e & 255u];
        uint bi = e;
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(bv, off);
            const uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { red[sg] = bv; redi[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tv = (lane < 8u) ? red[lane] : -INFINITY;
            uint ti = (lane < 8u) ? redi[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (uint off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_down(tv, off);
                const uint oi = simd_shuffle_down(ti, off);
                if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
            }
            if (lane == 0u) { red[0] = tv; redi[0] = ti; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint best = redi[0];
        if (tid == 0u) {
            sel[k] = best;
            selw[k] = exp(logits[best & 255u] - mx) * invsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == best) tcand[best & 255u] = -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0; k < p.n_used; ++k) wsum += selw[k];
        for (uint k = 0; k < p.n_used; ++k) {
            ids[k] = sel[k];
            wts[k] = selw[k] / wsum;
        }
    }
}

// ---- grouped MoE batch (tasks on GPU) -------------------------------------

struct QMoeTaskParams {
    uint M;
    uint K;
    uint row_stride;
    uint expert_bytes;
    uint n_slots;
    uint x_stride;
    uint task_grid;
    uint total_slots;
};

kernel void q_moe_hist(
    device const uint* ids [[buffer(0)]],
    device uint* hist [[buffer(1)]],
    constant QMoeTaskParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total_slots) return;
    atomic_fetch_add_explicit((device atomic_uint*)&hist[ids[gid]], 1u, memory_order_relaxed);
}

kernel void q_moe_build_tasks(
    device const uint* hist [[buffer(0)]],
    device uint* cursor [[buffer(1)]],
    device uint* task_expert [[buffer(2)]],
    device uint* task_start [[buffer(3)]],
    device uint* task_count [[buffer(4)]],
    device uint* task_n [[buffer(5)]],
    constant QMoeTaskParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint sh[256];
    const uint ne = 256u;
    const uint val = tid < ne ? hist[tid] : 0u;
    sh[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint off = 1u; off < 256u; off <<= 1u) {
        const uint add = (tid >= off) ? sh[tid - off] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh[tid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < ne) cursor[tid] = sh[tid] - val;
    if (tid == 0u) {
        uint nt = 0u;
        const uint mt = p.M;
        for (uint e = 0; e < ne; ++e) {
            const uint c = hist[e];
            if (c == 0u || c > 16u) continue;
            const uint base = sh[e] - c;
            task_expert[nt] = e;
            task_start[nt] = base;
            task_count[nt] = c;
            nt += 1u;
        }
        const uint n_small = nt;
        for (uint e = 0; e < ne; ++e) {
            const uint c = hist[e];
            if (c <= 16u) continue;
            const uint base = sh[e] - c;
            for (uint j = 0; j < c; j += mt) {
                task_expert[nt] = e;
                task_start[nt] = base + j;
                const uint rem = c - j;
                task_count[nt] = rem < mt ? rem : mt;
                nt += 1u;
            }
        }
        task_n[0] = n_small;
        task_n[1] = nt - n_small;
    }
}

kernel void q_moe_scatter(
    device const uint* ids [[buffer(0)]],
    device uint* cursor [[buffer(1)]],
    device uint* sorted_q [[buffer(2)]],
    device uint* q_pos [[buffer(3)]],
    constant QMoeTaskParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total_slots) return;
    const uint e = ids[gid];
    const uint pos = atomic_fetch_add_explicit((device atomic_uint*)&cursor[e], 1u, memory_order_relaxed);
    sorted_q[pos] = gid;
    q_pos[gid] = pos;
}

kernel void q_moe_iq3s_batch(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* task_expert [[buffer(3)]],
    device const uint* task_start [[buffer(4)]],
    device const uint* task_count [[buffer(5)]],
    device const uint* sorted_q [[buffer(6)]],
    device const uint* task_n [[buffer(7)]],
    constant QMoeTaskParams& p [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint b = lane >> 2u;
    const uint sub = lane & 3u;
    for (uint task = tg.y; task < task_n[0]; task += p.task_grid) {
        const uint e = task_expert[task];
        const uint start = task_start[task];
        const uint cnt = task_count[task];
        uint qv[16];
        uint tokv[16];
        float acc[16];
        #pragma unroll
        for (uint ti = 0; ti < 16u; ++ti) {
            if (ti < cnt) {
                const uint q = sorted_q[start + ti];
                qv[ti] = q;
                tokv[ti] = q / p.n_slots;
            } else {
                qv[ti] = 0u;
                tokv[ti] = 0u;
            }
            acc[ti] = 0.0f;
        }
        const device uchar* block = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride + (size_t)b * 110u;
        const float d = float(*(const device half*)block);
        const device uchar* qhb = block + 66u;
        const device uchar* signs = block + 74u;
        const device uchar* scales = block + 106u;
        for (uint pid = 0; pid < 4u; ++pid) {
            const uint scbyte = scales[pid];
            #pragma unroll
            for (uint halfid = 0; halfid < 2u; ++halfid) {
                const float db = d * (1.0f + 2.0f * float(halfid ? (scbyte >> 4) : (scbyte & 0xFu)));
                const uint qbase = 2u + pid * 16u + halfid * 8u;
                const uint sbase = pid * 8u + halfid * 4u + sub;
                const uint qhbyte = qhb[pid * 2u + halfid];
                const uint l = sub;
                const uint qidx1 = uint(block[qbase + 2u * l]) | ((qhbyte << (8u - 2u * l)) & 256u);
                const uint qidx2 = uint(block[qbase + 2u * l + 1u]) | ((qhbyte << (7u - 2u * l)) & 256u);
                const uint g1 = iq3s_grid[qidx1];
                const uint g2 = iq3s_grid[qidx2];
                const uint sb = signs[sbase];
                float wv[8];
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    wv[j] = float((g1 >> (8u * j)) & 0xFFu) * ((sb & (1u << j)) ? -1.0f : 1.0f);
                    wv[4u + j] = float((g2 >> (8u * j)) & 0xFFu) * ((sb & (16u << j)) ? -1.0f : 1.0f);
                }
                const uint xbase = b * 256u + (pid * 2u + halfid) * 32u + sub * 8u;
                #pragma unroll
                for (uint ti = 0; ti < 16u; ++ti) {
                    if (ti < cnt) {
                        const device float* xp = X + (size_t)tokv[ti] * p.x_stride + xbase;
                        float dot = 0.0f;
                        #pragma unroll
                        for (uint j = 0; j < 4u; ++j) {
                            dot += wv[j] * xp[j] + wv[4u + j] * xp[4u + j];
                        }
                        acc[ti] += db * dot;
                    }
                }
            }
        }
        #pragma unroll
        for (uint ti = 0; ti < 16u; ++ti) {
            if (ti < cnt) {
                const float v = simd_sum(acc[ti]);
                if (lane == 0u) Y[(size_t)qv[ti] * p.M + row] = v;
            }
        }
    }
}

kernel void q_moe_iq4xs_batch(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* task_expert [[buffer(3)]],
    device const uint* task_start [[buffer(4)]],
    device const uint* task_count [[buffer(5)]],
    device const uint* sorted_q [[buffer(6)]],
    device const uint* task_n [[buffer(7)]],
    constant QMoeTaskParams& p [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint nb = p.K >> 8;
    const uint b = (nb == 2u) ? (lane >> 4u) : (lane >> 2u);
    const uint sub = (nb == 2u) ? (lane & 15u) : (lane & 3u);
    for (uint task = tg.y; task < task_n[0]; task += p.task_grid) {
        const uint e = task_expert[task];
        const uint start = task_start[task];
        const uint cnt = task_count[task];
        uint qv[16];
        uint tokv[16];
        float acc[16];
        #pragma unroll
        for (uint ti = 0; ti < 16u; ++ti) {
            if (ti < cnt) {
                const uint q = sorted_q[start + ti];
                qv[ti] = q;
                tokv[ti] = q / p.n_slots;
            } else {
                qv[ti] = 0u;
                tokv[ti] = 0u;
            }
            acc[ti] = 0.0f;
        }
        const device uchar* block = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride + (size_t)b * 136u;
        const float d = float(*(const device half*)block);
        const uint sh = uint(*(const device ushort*)(block + 2u));
        const uint iters = (nb == 2u) ? 8u : 32u;
        for (uint k = 0; k < iters; ++k) {
            const uint idx = (nb == 2u) ? (k * 16u + sub) : (sub + k * 4u);
            const uint ib = idx >> 4;
            const uint jj = idx & 15u;
            const uchar qb = block[8u + idx];
            const uint ls = ((uint(block[4u + (ib >> 1)]) >> (4u * (ib & 1u))) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
            const float dl = d * (float(ls) - 32.0f);
            const float w0 = dl * kvalues_iq4nl[qb & 0xFu];
            const float w1 = dl * kvalues_iq4nl[qb >> 4];
            const uint xbase = b * 256u + ib * 32u + jj;
            #pragma unroll
            for (uint ti = 0; ti < 16u; ++ti) {
                if (ti < cnt) {
                    const device float* xp = X + (size_t)tokv[ti] * p.x_stride + xbase;
                    acc[ti] += w0 * xp[0] + w1 * xp[16];
                }
            }
        }
        #pragma unroll
        for (uint ti = 0; ti < 16u; ++ti) {
            if (ti < cnt) {
                const float v = simd_sum(acc[ti]);
                if (lane == 0u) Y[(size_t)qv[ti] * p.M + row] = v;
            }
        }
    }
}

kernel void q_moe_q6k_batch(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* task_expert [[buffer(3)]],
    device const uint* task_start [[buffer(4)]],
    device const uint* task_count [[buffer(5)]],
    device const uint* sorted_q [[buffer(6)]],
    device const uint* task_n [[buffer(7)]],
    constant QMoeTaskParams& p [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint nb = p.K >> 8;
    const uint lpb = 32u / nb;
    const uint b = lane / lpb;
    const uint sub = lane - b * lpb;
    if (b >= nb) return;
    const uint q = sub & 3u;
    const uint g = sub >> 2;
    const uint ng = lpb >> 2;
    const uint lpc = 32u / ng;
    const uint lstart = g * lpc;
    const uint nibble = q >> 1;
    const uint qlo = q & 1u;
    for (uint task = tg.y; task < task_n[0]; task += p.task_grid) {
        const uint e = task_expert[task];
        const uint start = task_start[task];
        const uint cnt = task_count[task];
        uint qv[16];
        uint tokv[16];
        float acc[16];
        #pragma unroll
        for (uint ti = 0; ti < 16u; ++ti) {
            if (ti < cnt) {
                const uint qq = sorted_q[start + ti];
                qv[ti] = qq;
                tokv[ti] = qq / p.n_slots;
            } else {
                qv[ti] = 0u;
                tokv[ti] = 0u;
            }
            acc[ti] = 0.0f;
        }
        const device uchar* block = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride + (size_t)b * 210u;
        const float d = float(*(const device half*)(block + 208u));
        #pragma unroll
        for (uint hp = 0; hp < 2u; ++hp) {
            const uint qlbase = hp * 64u;
            const uint qhbase = 128u + hp * 32u;
            const uint scbase = 192u + hp * 8u;
            for (uint li = 0; li < lpc; ++li) {
                const uint l = lstart + li;
                const uint qlb = block[qlbase + l + qlo * 32u];
                const uint low = nibble ? (qlb >> 4) : (qlb & 0xFu);
                const uint qhb = block[qhbase + l];
                const uint high = (qhb >> (2u * q)) & 3u;
                const int qvi = int(low | (high << 4)) - 32;
                const int8_t sc = (int8_t)block[scbase + (l >> 4) + 2u * q];
                const float w = d * float(sc) * float(qvi);
                const uint xbase = b * 256u + hp * 128u + q * 32u + l;
                #pragma unroll
                for (uint ti = 0; ti < 16u; ++ti) {
                    if (ti < cnt) {
                        acc[ti] += w * X[(size_t)tokv[ti] * p.x_stride + xbase];
                    }
                }
            }
        }
        #pragma unroll
        for (uint ti = 0; ti < 16u; ++ti) {
            if (ti < cnt) {
                const float v = simd_sum(acc[ti]);
                if (lane == 0u) Y[(size_t)qv[ti] * p.M + row] = v;
            }
        }
    }
}

struct QMoeCombineBatchParams { uint n; uint n_slots; uint T; uint pad; };

kernel void q_moe_combine_batch(
    device const float* partials [[buffer(0)]],
    device const float* wts [[buffer(1)]],
    device const uint* q_pos [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant QMoeCombineBatchParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    const uint n4 = p.n >> 2;
    const uint tot = p.T * n4;
    if (gid >= tot) return;
    const uint t = gid / n4;
    const uint d4 = gid - t * n4;
    float4 acc = float4(0.0f);
    for (uint s = 0; s < p.n_slots; ++s) {
        const size_t q = (size_t)t * p.n_slots + s;
        const uint pos = q_pos[q];
        const float w = wts[q];
        const float4 v = float4(((const device half4*)partials)[(size_t)pos * n4 + d4]);
        acc += v * w;
    }
    ((device float4*)out)[gid] = acc;
}

struct QFinishBatchParams { uint n; uint T; uint pad0; uint pad1; };

kernel void q_finish_ffn_batch(
    device const float* gate_w [[buffer(0)]],
    device const float* post_norm [[buffer(1)]],
    device const float* moe_out [[buffer(2)]],
    device const float* shexp_out [[buffer(3)]],
    device float* x [[buffer(4)]],
    constant QFinishBatchParams& p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device float* pn = post_norm + (size_t)tg * n;
    float dot = 0.0f;
    for (uint i = tid; i < n; i += 256u) dot += gate_w[i] * pn[i];
    dot = simd_sum(dot);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? red[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g = 1.0f / (1.0f + exp(-red[0]));
    const size_t off = (size_t)tg * n;
    for (uint i = tid; i < n; i += 256u) {
        x[off + i] = x[off + i] + moe_out[off + i] + shexp_out[off + i] * g;
    }
}

// ---- batched full attention -----------------------------------------------

struct QAttnBatchParams {
    uint n_heads;
    uint hd;
    uint n_rot;
    uint base_pos;
    uint max_ctx;
    float freq_base;
    float eps;
    uint in_stride;
    uint n_head_kv;
    uint pad0;
};

kernel void q_attn_q_prep_batch(
    device const float* qg_all [[buffer(0)]],
    device const float* wq [[buffer(1)]],
    device float* qout_all [[buffer(2)]],
    device float* gate_all [[buffer(3)]],
    constant QAttnBatchParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint t = tg.y;
    const uint hd = p.hd;
    const uint pos = p.base_pos + t;
    const uint qdim = p.n_heads * hd;
    const device float* in = qg_all + (size_t)t * (p.n_heads * p.in_stride) + (size_t)h * p.in_stride;
    device float* out = qout_all + (size_t)t * qdim + (size_t)h * hd;
    device float* gate = gate_all + (size_t)t * qdim + (size_t)h * hd;
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 256u) ss += in[i] * in[i];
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
    const float inv = rsqrt(red[0] / float(hd) + p.eps);
    for (uint i = tid; i < hd; i += 256u) {
        out[i] = in[i] * inv * wq[i];
        const float gv = in[hd + i];
        gate[i] = 1.0f / (1.0f + exp(-gv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.n_rot / 2u) {
        const uint i = tid;
        const float theta = float(pos) * powr(p.freq_base, -2.0f * float(i) / float(p.n_rot));
        const float c = cos(theta);
        const float s = sin(theta);
        const float x0 = out[i];
        const float x1 = out[i + p.n_rot / 2u];
        out[i] = x0 * c - x1 * s;
        out[i + p.n_rot / 2u] = x0 * s + x1 * c;
    }
}

kernel void q_attn_k_store_batch(
    device const float* kin_all [[buffer(0)]],
    device const float* wk [[buffer(1)]],
    device half* kcache [[buffer(2)]],
    constant QAttnBatchParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint t = tg.y;
    const uint hd = p.hd;
    const uint pos = p.base_pos + t;
    const device float* in = kin_all + (size_t)t * (p.n_head_kv * hd) + (size_t)h * hd;
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 256u) ss += in[i] * in[i];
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
    const float inv = rsqrt(red[0] / float(hd) + p.eps);
    threadgroup float tmp[256];
    for (uint i = tid; i < hd; i += 256u) tmp[i] = in[i] * inv * wk[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.n_rot / 2u) {
        const uint i = tid;
        const float theta = float(pos) * powr(p.freq_base, -2.0f * float(i) / float(p.n_rot));
        const float c = cos(theta);
        const float s = sin(theta);
        const float x0 = tmp[i];
        const float x1 = tmp[i + p.n_rot / 2u];
        tmp[i] = x0 * c - x1 * s;
        tmp[i + p.n_rot / 2u] = x0 * s + x1 * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* out = kcache + ((size_t)h * p.max_ctx + pos) * hd;
    for (uint i = tid; i < hd; i += 256u) out[i] = half(tmp[i]);
}

kernel void q_attn_v_store_batch(
    device const float* vin_all [[buffer(0)]],
    device half* vcache [[buffer(1)]],
    constant QAttnBatchParams& p [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint t = tg.y;
    const uint hd = p.hd;
    const uint pos = p.base_pos + t;
    if (h >= p.n_head_kv || tid >= hd) return;
    vcache[(size_t)h * p.max_ctx * hd + (size_t)pos * hd + tid] =
        half(vin_all[((size_t)t * p.n_head_kv + h) * hd + tid]);
}

// ---- TensorOps prefill attention (QK -> softmax -> PV + gate) -------------
//
// Chunk of N query tokens starting at base_pos attends keys 0..base_pos+N-1
// with causal mask k <= base_pos + q. S/P are stored per head as
// ceil32(N) x ceil32(base_pos+N) tiles; padded key tails are masked to zero.

struct QAttnQkParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint N;
    uint max_ctx;
    uint base_pos;
};

kernel void q_attn_qk_tensor(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device float* S [[buffer(2)]],
    constant QAttnQkParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const uint h = tg.x;
    const uint qt = tg.y;
    const uint kt = tg.z;
    const uint q0 = qt * 32u;
    const uint k0 = kt * 32u;
    if (k0 > p.base_pos + q0 + 31u) return;
    const uint qpad = (p.N + 31u) & ~31u;
    const uint kpad = (p.base_pos + p.N + 31u) & ~31u;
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
    device float* sp = S + (size_t)h * qpad * kpad + (size_t)q0 * kpad + k0;
    auto tD = metal::tensor(sp, extents_t(32, 32), strides_t{1, (int)kpad});
    ct_c.store(tD);
}

struct QAttnSoftmaxParams {
    uint N;
    uint scale_bits;
    uint base_pos;
    uint pad1;
};

kernel void q_attn_softmax(
    device float* S [[buffer(0)]],
    device half* P [[buffer(1)]],
    constant QAttnSoftmaxParams& p [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint q = tg.y;
    const uint N = p.N;
    const uint qpad = (N + 31u) & ~31u;
    const uint kpad = (p.base_pos + N + 31u) & ~31u;
    const uint kend = p.base_pos + min(((q >> 5u) + 1u) << 5u, N);
    const uint last = p.base_pos + q;
    const float scale = as_type<float>(p.scale_bits);
    device float* srow = S + ((size_t)h * qpad + q) * kpad;
    device half* prow = P + ((size_t)h * qpad + q) * kpad;
    threadgroup float red[8];
    if (kend <= 1024u) {
        threadgroup float scores[1024];
        float mx = -INFINITY;
        for (uint k = tid; k < kend; k += 256u) {
            const float v = (k <= last) ? (srow[k] * scale) : -INFINITY;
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
            const float e = (k <= last) ? exp(scores[k] - mx) : 0.0f;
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
    } else {
        float mx = -INFINITY;
        for (uint k = tid; k < kend; k += 256u) {
            const float v = (k <= last) ? (srow[k] * scale) : -INFINITY;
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
            const float e = (k <= last) ? exp(srow[k] * scale - mx) : 0.0f;
            srow[k] = e;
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
            prow[k] = half(srow[k] * inv);
        }
    }
}

struct QAttnPvParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint N;
    uint max_ctx;
    uint base_pos;
};

kernel void q_attn_pv_tensor(
    device const half* P [[buffer(0)]],
    device const half* V [[buffer(1)]],
    device float* O [[buffer(2)]],
    device half* Oh [[buffer(3)]],
    constant QAttnPvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const uint h = tg.x;
    const uint qt = tg.y;
    const uint dt = tg.z;
    const uint q0 = qt * 32u;
    const uint d0 = dt * 64u;
    const uint qpad = (p.N + 31u) & ~31u;
    const uint kpad = (p.base_pos + p.N + 31u) & ~31u;
    const uint group = p.n_head / p.n_kv;
    const uint kvh = h / group;
    const uint hd = p.hd;
    const uint K = p.base_pos + min(q0 + 32u, p.N);
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, static_cast<int>(metal::dynamic_extent), false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto tP = metal::tensor((device half*)(P + (size_t)h * qpad * kpad + (size_t)q0 * kpad),
        extents_t((int)K, 32), strides_t{1, (int)kpad});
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

struct QAttnGateParams { uint n4; uint pad; };

kernel void q_attn_gate_half(
    device const float* O [[buffer(0)]],
    device const float* G [[buffer(1)]],
    device half* H [[buffer(2)]],
    constant QAttnGateParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n4) return;
    const float4 o = ((const device float4*)O)[gid];
    const float4 g = ((const device float4*)G)[gid];
    ((device half4*)H)[gid] = half4(half(o.x * g.x), half(o.y * g.y), half(o.z * g.z), half(o.w * g.w));
}

struct QAttnFlashParams {
    uint n_head;
    uint n_kv;
    uint hd;
    uint N;
    uint max_ctx;
    uint base_pos;
    uint scale_bits;
    uint pad;
};

// Fused causal prefill attention: matmul2d QK^T -> online softmax in
// threadgroup shared memory -> matmul2d PV, with no global S/P scratch.
// One 128-thread threadgroup (4 SIMD groups) handles 32 queries of one head
// across the full hd=256 output (four 64-column PV tiles).
kernel void q_attn_flash(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device const float* G [[buffer(3)]],
    device half* Oh [[buffer(4)]],
    constant QAttnFlashParams& p [[buffer(5)]],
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

    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, static_cast<int>(metal::dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroups<4>> op_qk;
    auto tQ = metal::tensor((device half*)(Q + (size_t)q0 * p.n_head * hd + (size_t)h * hd),
        extents_t((int)hd, 32), strides_t{1, (int)(p.n_head * hd)});

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroups<4>> op_pv;

    threadgroup float S[32 * 32];
    threadgroup half P[32 * 32];
    threadgroup float tg_m[32];
    threadgroup float tg_l[32];
    threadgroup float tg_alpha[32];

    auto tP = metal::tensor(P, extents_t(32, 32), strides_t{1, 32});
    auto tVd = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd),
        extents_t(64, 32), strides_t{1, (int)hd});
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

    const uint row = tid >> 2u;
    const uint sub = tid & 3u;
    const uint kbase = sub * 8u;
    const uint qpos = q0 + row;
    const uint causal_end = p.base_pos + qpos;

    for (uint k0 = 0u; k0 <= last_key; k0 += 32u) {
        auto tK = metal::tensor((device half*)(K + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd),
            extents_t((int)hd, 32), strides_t{1, (int)hd});
        auto ct_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        for (uint i = 0; i < ct_s.get_capacity(); ++i) ct_s[i] = 0.0f;
        op_qk.run(tQ, tK, ct_s);
        for (uint i = 0; i < ct_s.get_capacity(); ++i) {
            if (ct_s.is_valid_element(i)) {
                auto ix = ct_s.get_multidimensional_index(i);
                S[ix[1] * 32u + ix[0]] = ct_s[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[8];
        float lmax = -INFINITY;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const uint kk = kbase + i;
            const uint kglob = k0 + kk;
            const bool valid = (qpos < p.N) && (kglob <= causal_end);
            const float v = valid ? (S[row * 32u + kk] * scale) : -INFINITY;
            sc[i] = v;
            lmax = max(lmax, v);
        }
        lmax = max(lmax, simd_shuffle_xor(lmax, 1));
        lmax = max(lmax, simd_shuffle_xor(lmax, 2));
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
            P[row * 32u + kk] = ph;
            lsum += float(ph);
        }
        lsum += simd_shuffle_xor(lsum, 1);
        lsum += simd_shuffle_xor(lsum, 2);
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
        const uint k_rem = min(32u, p.base_pos + p.N - k0);
        auto tV0 = metal::tensor((device half*)(V + (size_t)kvh * p.max_ctx * hd + (size_t)k0 * hd),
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

    #define Q_FLASH_STORE(O, DOFF) \
        for (uint i = 0; i < (O).get_capacity(); ++i) { \
            if ((O).is_valid_element(i)) { \
                auto ix = (O).get_multidimensional_index(i); \
                const uint r = ix[1]; \
                const uint qp = q0 + r; \
                if (qp < p.N) { \
                    const size_t off = ((size_t)qp * p.n_head + h) * hd + (DOFF) + ix[0]; \
                    const float val = (O)[i] / tg_l[r] * G[off]; \
                    Oh[off] = half(val); \
                } \
            } \
        }
    Q_FLASH_STORE(O0, 0u)
    Q_FLASH_STORE(O1, 64u)
    Q_FLASH_STORE(O2, 128u)
    Q_FLASH_STORE(O3, 192u)
    #undef Q_FLASH_STORE
}

struct QAttnBatchRunParams {
    uint n_heads;
    uint n_kv_heads;
    uint hd;
    uint base_pos;
    uint max_ctx;
    float scale;
    uint pad0;
    uint pad1;
};

kernel void q_attention_batch(
    device const float* q_all [[buffer(0)]],
    device const float* gate_all [[buffer(1)]],
    device const half* kcache [[buffer(2)]],
    device const half* vcache [[buffer(3)]],
    device half* out_all [[buffer(4)]],
    constant QAttnBatchRunParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tg.x;
    const uint t0 = tg.y * 4u;
    const uint T = p.pad0;
    const uint hd = p.hd;
    const uint kvh = h / (p.n_heads / p.n_kv_heads);
    const uint dbase = lane * 8u;
    const device half* kr = kcache + ((size_t)kvh * p.max_ctx) * hd;
    const device half* vr = vcache + ((size_t)kvh * p.max_ctx) * hd;
    float qreg[4][8];
    float acc[4][8];
    float m[4];
    float l[4];
    uint pos[4];
    #pragma unroll
    for (uint q = 0; q < 4u; ++q) {
        const uint t = t0 + q;
        const bool valid = t < T;
        const size_t qoff = valid ? (((size_t)t * p.n_heads + h) * hd) : 0u;
        pos[q] = p.base_pos + t;
        m[q] = -INFINITY;
        l[q] = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            qreg[q][i] = valid ? q_all[qoff + dbase + i] : 0.0f;
            acc[q][i] = 0.0f;
        }
    }
    const uint qn = min(4u, T - t0);
    const uint maxpos = p.base_pos + t0 + qn - 1u;
    for (uint j = 0; j <= maxpos; ++j) {
        const device half* kj = kr + (size_t)j * hd + dbase;
        const float4 k0 = float4(*(const device half4*)kj);
        const float4 k1 = float4(*(const device half4*)(kj + 4));
        const device half* vj = vr + (size_t)j * hd + dbase;
        const float4 v0 = float4(*(const device half4*)vj);
        const float4 v1 = float4(*(const device half4*)(vj + 4));
        #pragma unroll
        for (uint q = 0; q < 4u; ++q) {
            if (q < qn && j <= pos[q]) {
                float dot = qreg[q][0] * k0.x + qreg[q][1] * k0.y + qreg[q][2] * k0.z + qreg[q][3] * k0.w
                          + qreg[q][4] * k1.x + qreg[q][5] * k1.y + qreg[q][6] * k1.z + qreg[q][7] * k1.w;
                dot = simd_sum(dot) * p.scale;
                if (dot > m[q]) {
                    const float a = exp(m[q] - dot);
                    l[q] = l[q] * a + 1.0f;
                    #pragma unroll
                    for (uint i = 0; i < 8u; ++i) acc[q][i] *= a;
                    m[q] = dot;
                    acc[q][0] += v0.x; acc[q][1] += v0.y; acc[q][2] += v0.z; acc[q][3] += v0.w;
                    acc[q][4] += v1.x; acc[q][5] += v1.y; acc[q][6] += v1.z; acc[q][7] += v1.w;
                } else {
                    const float w = exp(dot - m[q]);
                    l[q] += w;
                    acc[q][0] += w * v0.x; acc[q][1] += w * v0.y; acc[q][2] += w * v0.z; acc[q][3] += w * v0.w;
                    acc[q][4] += w * v1.x; acc[q][5] += w * v1.y; acc[q][6] += w * v1.z; acc[q][7] += w * v1.w;
                }
            }
        }
    }
    #pragma unroll
    for (uint q = 0; q < 4u; ++q) {
        const uint t = t0 + q;
        if (t < T) {
            const size_t qoff = ((size_t)t * p.n_heads + h) * hd;
            const float inv = 1.0f / l[q];
            const device float* gr = gate_all + qoff;
            device half* orow = out_all + qoff + dbase;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) orow[i] = half(acc[q][i] * inv * gr[dbase + i]);
        }
    }
}


struct QMoeGatherParams { uint K; uint n_slots; uint total_slots; uint pad; };

kernel void q_moe_gather_x(
    device const half* X [[buffer(0)]],
    device const uint* sorted_q [[buffer(1)]],
    device half* Y [[buffer(2)]],
    constant QMoeGatherParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint k4 = p.K >> 2;
    const uint total = p.total_slots * k4;
    if (gid >= total) return;
    const uint pos = gid / k4;
    const uint j = gid - pos * k4;
    const uint q = sorted_q[pos];
    const uint tok = q / p.n_slots;
    const half4 h = ((const device half4*)X)[(size_t)tok * k4 + j];
    ((device half4*)Y)[gid] = h;
}

inline float dq_iq3s(const device uchar* wrow, uint kb, uint t) {
    const uint qb = kb >> 3;
    const uint group = kb & 7u;
    const uint pid = group >> 1;
    const uint halfid = group & 1u;
    const device uchar* block = wrow + (size_t)qb * 110u;
    const uint sub = t >> 3;
    const uint j = t & 7u;
    const float d = float(*(const device half*)block);
    const uint qhb = block[66u + group];
    const uint qbase = 2u + group * 8u;
    const uint l = sub;
    const uint qidx1 = uint(block[qbase + 2u * l]) | ((qhb << (8u - 2u * l)) & 256u);
    const uint qidx2 = uint(block[qbase + 2u * l + 1u]) | ((qhb << (7u - 2u * l)) & 256u);
    const uint g = (j < 4u) ? iq3s_grid[qidx1] : iq3s_grid[qidx2];
    const uint sb = block[74u + group * 4u + sub];
    const uint val = (g >> (8u * (j & 3u))) & 0xFFu;
    const float sgn = ((j < 4u) ? (sb & (1u << j)) : (sb & (16u << (j - 4u)))) ? -1.0f : 1.0f;
    const uint scb = block[106u + pid];
    const float db = d * (1.0f + 2.0f * float(halfid ? (scb >> 4) : (scb & 0xFu)));
    return db * float(val) * sgn;
}

inline float dq_iq4xs(const device uchar* wrow, uint kb, uint t) {
    const uint qb = kb >> 3;
    const uint ib = kb & 7u;
    const device uchar* block = wrow + (size_t)qb * 136u;
    const float d = float(*(const device half*)block);
    const uint sh = uint(*(const device ushort*)(block + 2u));
    const uint jj = t & 15u;
    const uchar byte = block[8u + ib * 16u + jj];
    const uint nib = (t < 16u) ? (byte & 0xFu) : (byte >> 4);
    const uint ls = ((uint(block[4u + (ib >> 1)]) >> (4u * (ib & 1u))) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
    const float dl = d * (float(ls) - 32.0f);
    return dl * kvalues_iq4nl[nib];
}

inline float dq_q6k(const device uchar* wrow, uint kb, uint t) {
    const uint qb = kb >> 3;
    const uint tb = kb & 7u;
    const uint hp = tb >> 2;
    const uint q = tb & 3u;
    const device uchar* block = wrow + (size_t)qb * 210u;
    const float d = float(*(const device half*)(block + 208u));
    const uint l = t;
    const uint nibble = q >> 1;
    const uint qlo = q & 1u;
    const uint qlb = block[hp * 64u + l + qlo * 32u];
    const uint low = nibble ? (qlb >> 4) : (qlb & 0xFu);
    const uint qhb = block[128u + hp * 32u + l];
    const uint high = (qhb >> (2u * q)) & 3u;
    const int qv = int(low | (high << 4)) - 32;
    const int8_t sc = (int8_t)block[192u + hp * 8u + (l >> 4) + 2u * q];
    return d * float(sc) * float(qv);
}

struct QMoeTensorParams {
    uint M;
    uint K;
    uint row_stride;
    uint expert_bytes;
    uint task_grid;
    uint pad0;
    uint pad1;
    uint pad2;
};

template <int KIND, int NT>
inline void q_moe_tensor_impl(
    device const uchar* W,
    device const half* X,
    device float* Y,
    device const uint* task_expert,
    device const uint* task_start,
    device const uint* task_count,
    device const uint* task_n,
    constant QMoeTensorParams& p,
    uint3 tg,
    uint tid,
    threadgroup half* sa)
{
    const uint m0 = tg.x * 64u;
    const uint nblocks = p.K >> 5;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        NT, 64, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto tA0 = metal::tensor((device half*)X, extents_t(32, NT), strides_t{1, (int)p.K});
    auto tB0 = metal::tensor(sa, extents_t(32, 64), strides_t{1, 40});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    const uint task_off = (p.pad0 == 0u) ? 0u : task_n[0];
    const uint task_lim = (p.pad0 == 0u) ? task_n[0] : task_n[1];
    for (uint ti = tg.y; ti < task_lim; ti += p.task_grid) {
        const uint task = task_off + ti;
        const uint e = task_expert[task];
        const uint start = task_start[task];
        const uint cnt = task_count[task];
        for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
        for (uint kb = 0; kb < nblocks; ++kb) {
            const uint row = tid >> 1u;
            const uint kc = tid & 1u;
            const device uchar* wrow = W + (size_t)e * p.expert_bytes + (size_t)(m0 + row) * p.row_stride;
            if (KIND == 0) {
                const uint qb = kb >> 3;
                const uint group = kb & 7u;
                const uint pid = group >> 1;
                const uint halfid = group & 1u;
                const device uchar* block = wrow + (size_t)qb * 110u;
                const float d = float(*(const device half*)block);
                const uint scb = block[106u + pid];
                const float db = d * (1.0f + 2.0f * float(halfid ? (scb >> 4) : (scb & 0xFu)));
                const uint qhbyte = block[66u + group];
                const uint qbase = 2u + group * 8u;
                #pragma unroll
                for (uint subi = 0; subi < 2u; ++subi) {
                    const uint sub = kc * 2u + subi;
                    const uint l = sub;
                    const ushort qp = *(const device ushort*)(block + qbase + 2u * l);
                    const uint qidx1 = uint(qp & 0xFFu) | ((qhbyte << (8u - 2u * l)) & 256u);
                    const uint qidx2 = uint(qp >> 8) | ((qhbyte << (7u - 2u * l)) & 256u);
                    const uint g1 = iq3s_grid[qidx1];
                    const uint g2 = iq3s_grid[qidx2];
                    const uint sb = block[74u + group * 4u + sub];
                    const uint base_t = kc * 16u + subi * 8u;
                    threadgroup half* sd = sa + row * 40u + base_t;
                    const half2 hdb = half2(half(db), half(db));
                    half a0 = half(float(g1 & 0xFFu)); if (sb & 1u) a0 = -a0;
                    half a1 = half(float((g1 >> 8u) & 0xFFu)); if (sb & 2u) a1 = -a1;
                    half a2 = half(float((g1 >> 16u) & 0xFFu)); if (sb & 4u) a2 = -a2;
                    half a3 = half(float((g1 >> 24u) & 0xFFu)); if (sb & 8u) a3 = -a3;
                    half b0 = half(float(g2 & 0xFFu)); if (sb & 16u) b0 = -b0;
                    half b1 = half(float((g2 >> 8u) & 0xFFu)); if (sb & 32u) b1 = -b1;
                    half b2 = half(float((g2 >> 16u) & 0xFFu)); if (sb & 64u) b2 = -b2;
                    half b3 = half(float((g2 >> 24u) & 0xFFu)); if (sb & 128u) b3 = -b3;
                    *((threadgroup half2*)(sd)) = hdb * half2(a0, a1);
                    *((threadgroup half2*)(sd + 2u)) = hdb * half2(a2, a3);
                    *((threadgroup half2*)(sd + 4u)) = hdb * half2(b0, b1);
                    *((threadgroup half2*)(sd + 6u)) = hdb * half2(b2, b3);
                }
            } else if (KIND == 1) {
                const uint qb = kb >> 3;
                const uint ib = kb & 7u;
                const uint nb = p.K >> 8u;
                const device uchar* hdr = wrow + nb * 128u + (size_t)qb * 8u;
                const float d = float(*(const device half*)hdr);
                const uint sh = uint(*(const device ushort*)(hdr + 2u));
                const uint scbyte = uint(hdr[4u + (ib >> 1u)]);
                const uint ls = ((scbyte >> (4u * (ib & 1u))) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
                const float dl = d * (float(ls) - 32.0f);
                const uint4 qv = *(const device uint4*)(wrow + (size_t)qb * 128u + ib * 16u);
                const uint words[4] = {qv.x, qv.y, qv.z, qv.w};
                const uint shift = kc * 4u;
                const uint base_t = kc * 16u;
                threadgroup half* sd = sa + row * 40u + base_t;
                const half2 hdl = half2(half(dl), half(dl));
                #pragma unroll
                for (uint j = 0; j < 16u; j += 2u) {
                    const uint b0 = (words[j >> 2] >> (8u * (j & 3u))) & 0xFFu;
                    const uint b1 = (words[(j + 1u) >> 2] >> (8u * ((j + 1u) & 3u))) & 0xFFu;
                    const uint n0 = (b0 >> shift) & 0xFu;
                    const uint n1 = (b1 >> shift) & 0xFu;
                    *((threadgroup half2*)(sd + j)) = hdl * half2(half(kvalues_iq4nl[n0]), half(kvalues_iq4nl[n1]));
                }
            } else {
                const uint qb = kb >> 3;
                const uint tb = kb & 7u;
                const uint hp = tb >> 2;
                const uint q = tb & 3u;
                const uint nibble = q >> 1;
                const uint qlo = q & 1u;
                const device uchar* block = wrow + (size_t)qb * 210u;
                const float d = float(*(const device half*)(block + 208u));
                const int sc = int((int8_t)block[192u + hp * 8u + kc + 2u * q]);
                const float ds = d * float(sc);
                const device uchar* qlo_p = block + hp * 64u + kc * 16u + qlo * 32u;
                const device uchar* qhi_p = block + 128u + hp * 32u + kc * 16u;
                const uint base_t = kc * 16u;
                #pragma unroll
                for (uint j = 0; j < 16u; ++j) {
                    const uint qlb = qlo_p[j];
                    const uint low = nibble ? (qlb >> 4) : (qlb & 0xFu);
                    const uint high = (uint(qhi_p[j]) >> (2u * q)) & 3u;
                    const int qv = int(low | (high << 4)) - 32;
                    sa[row * 40u + base_t + j] = half(ds * float(qv));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tAv = metal::tensor((device half*)(X + (size_t)start * p.K + kb * 32u), extents_t(32, cnt), strides_t{1, (int)p.K});
            auto tBv = metal::tensor(sa, extents_t(32, 64), strides_t{1, 40});
            op.run(tAv, tBv, ct_c);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.pad1 != 0u) {
            auto ct_h = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), half>();
            for (uint i = 0; i < ct_h.get_capacity(); ++i) ct_h[i] = half(ct_c[i]);
            device half* yp = (device half*)Y + (size_t)start * p.M + m0;
            auto tD = metal::tensor(yp, extents_t(64, cnt), strides_t{1, (int)p.M});
            ct_h.store(tD);
        } else {
            device float* yp = Y + (size_t)start * p.M + m0;
            auto tD = metal::tensor(yp, extents_t(64, cnt), strides_t{1, (int)p.M});
            ct_c.store(tD);
        }
    }
}

kernel void q_moe_t_iq3s(
    device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]],
    device const uint* task_expert [[buffer(3)]], device const uint* task_start [[buffer(4)]],
    device const uint* task_count [[buffer(5)]], device const uint* task_n [[buffer(6)]],
    constant QMoeTensorParams& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half sa[64 * 40];
    q_moe_tensor_impl<0, 32>(W, X, Y, task_expert, task_start, task_count, task_n, p, tg, tid, sa);
}

kernel void q_moe_t_iq4xs(
    device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]],
    device const uint* task_expert [[buffer(3)]], device const uint* task_start [[buffer(4)]],
    device const uint* task_count [[buffer(5)]], device const uint* task_n [[buffer(6)]],
    constant QMoeTensorParams& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half sa[64 * 40];
    q_moe_tensor_impl<1, 32>(W, X, Y, task_expert, task_start, task_count, task_n, p, tg, tid, sa);
}

kernel void q_moe_t_q6k(
    device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]],
    device const uint* task_expert [[buffer(3)]], device const uint* task_start [[buffer(4)]],
    device const uint* task_count [[buffer(5)]], device const uint* task_n [[buffer(6)]],
    constant QMoeTensorParams& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half sa[64 * 40];
    q_moe_tensor_impl<2, 32>(W, X, Y, task_expert, task_start, task_count, task_n, p, tg, tid, sa);
}


kernel void q_gemm_half_tensor(
    device const half* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant QGemmTensorParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const uint m0 = tg.x * 64u;
    const uint n0 = tg.y * 128u;
    const uint nblocks = p.K >> 5;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        128, 64, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 128), strides_t{1, (int)p.K});
    auto tB0 = metal::tensor((device half*)W, extents_t(32, 64), strides_t{1, (int)p.K});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    const uint n_rem = min(128u, p.N - n0);
    const uint m_rem = min(64u, p.M - m0);
    for (uint b = 0; b < nblocks; ++b) {
        auto tAv = metal::tensor((device half*)(X + (size_t)n0 * p.K + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        auto tBv = metal::tensor((device half*)(W + (size_t)m0 * p.K + b * 32u), extents_t(32, m_rem), strides_t{1, (int)p.K});
        op.run(tAv, tBv, ct_c);
    }
    device float* yp = Y + (size_t)n0 * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}

kernel void q_moe_t16_iq3s(
    device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]],
    device const uint* task_expert [[buffer(3)]], device const uint* task_start [[buffer(4)]],
    device const uint* task_count [[buffer(5)]], device const uint* task_n [[buffer(6)]],
    constant QMoeTensorParams& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half sa[64 * 40];
    q_moe_tensor_impl<0, 16>(W, X, Y, task_expert, task_start, task_count, task_n, p, tg, tid, sa);
}

kernel void q_moe_t16_iq4xs(
    device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]],
    device const uint* task_expert [[buffer(3)]], device const uint* task_start [[buffer(4)]],
    device const uint* task_count [[buffer(5)]], device const uint* task_n [[buffer(6)]],
    constant QMoeTensorParams& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half sa[64 * 40];
    q_moe_tensor_impl<1, 16>(W, X, Y, task_expert, task_start, task_count, task_n, p, tg, tid, sa);
}

kernel void q_moe_t16_q6k(
    device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]],
    device const uint* task_expert [[buffer(3)]], device const uint* task_start [[buffer(4)]],
    device const uint* task_count [[buffer(5)]], device const uint* task_n [[buffer(6)]],
    constant QMoeTensorParams& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half sa[64 * 40];
    q_moe_tensor_impl<2, 16>(W, X, Y, task_expert, task_start, task_count, task_n, p, tg, tid, sa);
}

kernel void q_gemm_q4_tensor16(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant QGemmTensorParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint m0 = tg.x * 64u;
    const uint n0 = tg.y * 16u;
    threadgroup half sa[64 * 40];
    const uint nblocks = p.K >> 5;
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
    for (uint b = 0; b < nblocks; ++b) {
        const uint row = tid & 63u;
        const uint m = m0 + row;
        if (tid < 64u) {
            if (m < p.M) {
                const device uchar* wrow = W + (size_t)m * p.row_stride;
                const half d = *(const device half*)(wrow + (size_t)nblocks * 16u + (size_t)b * 2u);
                const uint4 q4 = *(const device uint4*)(wrow + (size_t)b * 16u);
                q4t_dequant_shared(q4, d, sa + row * 40u);
            } else {
                #pragma unroll
                for (uint j = 0; j < 32u; ++j) sa[row * 40u + j] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tAv = metal::tensor((device half*)(X + (size_t)n0 * p.K + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        auto tBv = metal::tensor(sa, extents_t(32, 64), strides_t{1, 40});
        op.run(tAv, tBv, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* yp = Y + (size_t)n0 * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}


// NAX-style skinny QMM: a threadgroup owns 32 output columns and all token rows
// (N <= 16); four simdgroups split K and reduce partial tiles in threadgroup memory.
kernel void q_gemm_q4_skinny(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant QGemmTensorParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tg.x * 32u;
    const uint nblocks = p.K >> 5;
    const uint n_rem = min(16u, p.N);
    const uint m_rem = min(32u, p.M - m0);
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    threadgroup half sa[4 * 32 * 40];
    threadgroup float red[4 * 16 * 32];
    threadgroup half* sa_sg = sa + (size_t)sg * (32u * 40u);
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 16), strides_t{1, (int)p.K});
    auto tB0 = metal::tensor(sa_sg, extents_t(32, 32), strides_t{1, 40});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    for (uint b = sg; b < nblocks; b += 4u) {
        const uint m = m0 + lane;
        threadgroup half* srow = sa_sg + (size_t)lane * 40u;
        if (m < p.M) {
            const device uchar* wrow = W + (size_t)m * p.row_stride;
            const half d = *(const device half*)(wrow + (size_t)nblocks * 16u + (size_t)b * 2u);
            const uint4 q4 = *(const device uint4*)(wrow + (size_t)b * 16u);
            q4t_dequant_shared(q4, d, srow);
        } else {
            #pragma unroll
            for (uint j = 0; j < 32u; ++j) srow[j] = half(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto tAv = metal::tensor((device half*)(X + (size_t)b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        auto tBv = metal::tensor(sa_sg, extents_t(32, 32), strides_t{1, 40});
        op.run(tAv, tBv, ct_c);
        simdgroup_barrier(mem_flags::mem_threadgroup);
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
        const uint n = i >> 5u;
        if (m < m_rem) {
            float sum = red[i] + red[512u + i] + red[1024u + i] + red[1536u + i];
            Y[(size_t)n * p.M + m0 + m] = sum;
        }
    }
}

kernel void q_gemm_half_skinny(
    device const half* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant QGemmTensorParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tg.x * 32u;
    const uint nblocks = p.K >> 5;
    const uint n_rem = min(16u, p.N);
    const uint m_rem = min(32u, p.M - m0);
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    threadgroup float red[4 * 16 * 32];
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 16), strides_t{1, (int)p.K});
    auto tB0 = metal::tensor((device half*)(W + (size_t)m0 * p.K), extents_t(32, 32), strides_t{1, (int)p.K});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    for (uint b = sg; b < nblocks; b += 4u) {
        auto tAv = metal::tensor((device half*)(X + (size_t)b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        auto tBv = metal::tensor((device half*)(W + (size_t)m0 * p.K + (size_t)b * 32u), extents_t(32, m_rem), strides_t{1, (int)p.K});
        op.run(tAv, tBv, ct_c);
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
        const uint n = i >> 5u;
        if (m < m_rem) {
            float sum = red[i] + red[512u + i] + red[1024u + i] + red[1536u + i];
            Y[(size_t)n * p.M + m0 + m] = sum;
        }
    }
}


kernel void q_gemm_half_tensor16(
    device const half* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant QGemmTensorParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const uint m0 = tg.x * 64u;
    const uint n0 = tg.y * 8u;
    const uint nblocks = p.K >> 5;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        8, 64, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 8), strides_t{1, (int)p.K});
    auto tB0 = metal::tensor((device half*)W, extents_t(32, 64), strides_t{1, (int)p.K});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    const uint n_rem = min(8u, p.N - n0);
    const uint m_rem = min(64u, p.M - m0);
    for (uint b = 0; b < nblocks; ++b) {
        auto tAv = metal::tensor((device half*)(X + (size_t)n0 * p.K + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        auto tBv = metal::tensor((device half*)(W + (size_t)m0 * p.K + b * 32u), extents_t(32, m_rem), strides_t{1, (int)p.K});
        op.run(tAv, tBv, ct_c);
    }
    device float* yp = Y + (size_t)n0 * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}


kernel void q_gemm_q8_tensor16(
    device const uchar* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant QGemmTensorParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint m0 = tg.x * 128u;
    const uint n0 = tg.y * 16u;
    threadgroup half sa[128 * 40];
    const uint nblocks = p.K >> 5;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 128, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto tA0 = metal::tensor((device half*)X, extents_t(32, 16), strides_t{1, (int)p.K});
    auto tB0 = metal::tensor(sa, extents_t(32, 128), strides_t{1, 40});
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (uint i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;
    const uint n_rem = min(16u, p.N - n0);
    const uint m_rem = min(128u, p.M - m0);
    for (uint b = 0; b < nblocks; ++b) {
        const uint row = tid;
        const uint m = m0 + row;
        if (m < p.M) {
            const device uchar* blk = W + (size_t)m * p.row_stride + (size_t)b * 34u;
            const float d = float(*(const device half*)blk);
            const device char* qs = (const device char*)(blk + 2u);
            #pragma unroll
            for (uint j = 0; j < 32u; ++j)
                sa[row * 40u + j] = half(d * float(qs[j]));
        } else {
            #pragma unroll
            for (uint j = 0; j < 32u; ++j) sa[row * 40u + j] = half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tAv = metal::tensor((device half*)(X + (size_t)n0 * p.K + b * 32u), extents_t(32, n_rem), strides_t{1, (int)p.K});
        auto tBv = metal::tensor(sa, extents_t(32, 128), strides_t{1, 40});
        op.run(tAv, tBv, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* yp = Y + (size_t)n0 * p.M + m0;
    auto tD = metal::tensor(yp, extents_t(m_rem, n_rem), strides_t{1, (int)p.M});
    ct_c.store(tD);
}

inline float q3k_dq(const device uchar* block, uint kk) {
    const uint n = kk >> 7;
    const uint j = (kk >> 5) & 3u;
    const uint l = kk & 31u;
    const uint a0 = uint(block[96]) | (uint(block[97]) << 8) | (uint(block[98]) << 16) | (uint(block[99]) << 24);
    const uint a1 = uint(block[100]) | (uint(block[101]) << 8) | (uint(block[102]) << 16) | (uint(block[103]) << 24);
    const uint tmp = uint(block[104]) | (uint(block[105]) << 8) | (uint(block[106]) << 16) | (uint(block[107]) << 24);
    const uint km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
    const uint a2 = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    const uint a3 = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    const uint a0n = (a0 & km2) | ((tmp & km1) << 4);
    const uint a1n = (a1 & km2) | (((tmp >> 2) & km1) << 4);
    const uint is = n * 8u + j * 2u + (l >= 16u ? 1u : 0u);
    const uint word = (is < 4u) ? a0n : (is < 8u) ? a1n : (is < 12u) ? a2 : a3;
    const int sc = int((word >> (8u * (is & 3u))) & 0xFFu);
    const int8_t scv = (int8_t)sc;
    const uint qb = uint(block[32u + n * 32u + l]);
    const uint low2 = (qb >> (2u * j)) & 3u;
    const bool present = (block[l] & (1u << (n * 4u + j))) != 0u;
    const int val = int(low2) - (present ? 0 : 4);
    const float d = float(*(const device half*)(block + 108u));
    return d * float(int(scv) - 32) * float(val);
}

inline float q4k_dq(const device uchar* block, uint kk) {
    const uint sub = kk >> 5;
    const uint l = kk & 31u;
    const uint byte = block[16u + (sub >> 1) * 32u + l];
    const uint nib = (sub & 1u) ? (byte >> 4) : (byte & 0xFu);
    uint sc, mn;
    if (sub < 4u) {
        sc = block[4u + sub] & 63u;
        mn = block[8u + sub] & 63u;
    } else {
        sc = (block[4u + sub + 4u] & 0xFu) | ((block[4u + sub - 4u] >> 6) << 4);
        mn = (block[4u + sub + 4u] >> 4) | ((block[4u + sub] >> 6) << 4);
    }
    const float d = float(*(const device half*)block);
    const float dmin = float(*(const device half*)(block + 2u));
    return d * float(sc) * float(nib) - dmin * float(mn);
}

kernel void q_gemv_q3k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    constant QGemvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint e = ids[slot];
    const device uchar* wrow = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride;
    const device float* xs = X + (size_t)slot * p.x_stride;
    const uint nb = p.K >> 8;
    float acc = 0.0f;
    const uint l = lane;
    for (uint blk = 0; blk < nb; ++blk) {
        const device uchar* block = wrow + (size_t)blk * 110u;
        const float d = float(*(const device half*)(block + 108u));
        const uint a0 = uint(block[96]) | (uint(block[97]) << 8) | (uint(block[98]) << 16) | (uint(block[99]) << 24);
        const uint a1 = uint(block[100]) | (uint(block[101]) << 8) | (uint(block[102]) << 16) | (uint(block[103]) << 24);
        const uint tmp = uint(block[104]) | (uint(block[105]) << 8) | (uint(block[106]) << 16) | (uint(block[107]) << 24);
        const uint km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
        const uint a2 = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
        const uint a3 = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);
        const uint a0n = (a0 & km2) | ((tmp & km1) << 4);
        const uint a1n = (a1 & km2) | (((tmp >> 2) & km1) << 4);
        const uint hm = block[l];
        const uint halfsel = (l >= 16u) ? 1u : 0u;
        #pragma unroll
        for (uint t = 0; t < 8u; ++t) {
            const uint is = t * 2u + halfsel;
            const uint word = (is < 4u) ? a0n : (is < 8u) ? a1n : (is < 12u) ? a2 : a3;
            const int sc = int((word >> (8u * (is & 3u))) & 0xFFu);
            const int8_t scv = (int8_t)sc;
            const uint n = t >> 2;
            const uint j = t & 3u;
            const uint qb = uint(block[32u + n * 32u + l]);
            const uint low2 = (qb >> (2u * j)) & 3u;
            const int val = int(low2) - ((hm & (1u << t)) ? 0 : 4);
            const uint kl = t * 32u + l;
            acc += d * float(int(scv) - 32) * float(val) * xs[blk * 256u + kl];
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[(size_t)slot * p.M + row] = acc;
}

kernel void q_gemv_q4k(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    constant QGemvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint e = ids[slot];
    const device uchar* wrow = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride;
    const device float* xs = X + (size_t)slot * p.x_stride;
    const uint nb = p.K >> 8;
    float acc = 0.0f;
    const uint l = lane;
    for (uint blk = 0; blk < nb; ++blk) {
        const device uchar* block = wrow + (size_t)blk * 144u;
        const float d = float(*(const device half*)block);
        const float dmin = float(*(const device half*)(block + 2u));
        const uint base = 16u + ((l >> 5) * 0u);
        #pragma unroll
        for (uint sub = 0; sub < 8u; ++sub) {
            const uint byte = block[16u + (sub >> 1) * 32u + l];
            const uint nib = (sub & 1u) ? (byte >> 4) : (byte & 0xFu);
            uint sc, mn;
            if (sub < 4u) {
                sc = block[4u + sub] & 63u;
                mn = block[8u + sub] & 63u;
            } else {
                sc = (block[4u + sub + 4u] & 0xFu) | ((block[4u + sub - 4u] >> 6) << 4);
                mn = (block[4u + sub + 4u] >> 4) | ((block[4u + sub] >> 6) << 4);
            }
            acc += (d * float(sc) * float(nib) - dmin * float(mn)) * xs[blk * 256u + sub * 32u + l];
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) Y[(size_t)slot * p.M + row] = acc;
}

// MTP concat: [enorm(embed), hnorm(h_prev)] -> f32 + half
struct QMtpConcatParams { uint n; uint T; uint base_pos; float eps; uint pad; };

kernel void q_mtp_concat_batch(
    device const float* emb [[buffer(0)]],
    device const float* h_all [[buffer(1)]],
    device const float* enorm [[buffer(2)]],
    device const float* hnorm [[buffer(3)]],
    device float* out_f [[buffer(4)]],
    device half* out_h [[buffer(5)]],
    constant QMtpConcatParams& p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const uint t = tg;
    const uint gpos = p.base_pos + t;
    const device float* er = emb + (size_t)t * n;
    const device float* hr = (gpos == 0u) ? nullptr : h_all + (size_t)(gpos - 1u) * n;
    float se = 0.0f, sh = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        const float ev = er[i];
        se += ev * ev;
        const float hv = (hr == nullptr) ? 0.0f : hr[i];
        sh += hv * hv;
    }
    se = simd_sum(se);
    sh = simd_sum(sh);
    threadgroup float re[8];
    threadgroup float rh[8];
    if (lane == 0u) { re[sg] = se; rh[sg] = sh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float ve = (lane < 8u) ? re[lane] : 0.0f;
        float vh = (lane < 8u) ? rh[lane] : 0.0f;
        ve = simd_sum(ve);
        vh = simd_sum(vh);
        if (lane == 0u) { re[0] = ve; rh[0] = vh; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inve = rsqrt(re[0] / float(n) + p.eps);
    const float invh = rsqrt(rh[0] / float(n) + p.eps);
    device float* of = out_f + (size_t)t * 2u * n;
    device half* oh = out_h + (size_t)t * 2u * n;
    for (uint i = tid; i < n; i += 256u) {
        const float ev = er[i] * inve * enorm[i];
        const float hv = ((hr == nullptr) ? 0.0f : hr[i]) * invh * hnorm[i];
        of[i] = ev;
        of[n + i] = hv;
        oh[i] = half(ev);
        oh[n + i] = half(hv);
    }
}

kernel void q_mtp_concat_one(
    device const float* emb [[buffer(0)]],
    device const float* hprev [[buffer(1)]],
    device const float* enorm [[buffer(2)]],
    device const float* hnorm [[buffer(3)]],
    device float* out_f [[buffer(4)]],
    constant QMtpConcatParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device float* hr = (p.base_pos == 0u) ? nullptr : hprev;
    float se = 0.0f, sh = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        const float ev = emb[i];
        const float hv = (hr == nullptr) ? 0.0f : hr[i];
        se += ev * ev;
        sh += hv * hv;
    }
    se = simd_sum(se);
    sh = simd_sum(sh);
    threadgroup float re[8];
    threadgroup float rh[8];
    if (lane == 0u) { re[sg] = se; rh[sg] = sh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float ve = (lane < 8u) ? re[lane] : 0.0f;
        float vh = (lane < 8u) ? rh[lane] : 0.0f;
        ve = simd_sum(ve);
        vh = simd_sum(vh);
        if (lane == 0u) { re[0] = ve; rh[0] = vh; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inve = rsqrt(re[0] / float(n) + p.eps);
    const float invh = rsqrt(rh[0] / float(n) + p.eps);
    for (uint i = tid; i < n; i += 256u) {
        out_f[i] = emb[i] * inve * enorm[i];
        out_f[n + i] = ((hr == nullptr) ? 0.0f : hr[i]) * invh * hnorm[i];
    }
}

struct QCopyParams { uint n; uint pad0; uint pad1; uint pad2; };

kernel void q_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant QCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint base = gid * 4u;
    if (base + 3u < p.n) {
        const float4 v = ((const device float4*)src)[gid];
        ((device float4*)dst)[gid] = v;
    } else if (base < p.n) {
        for (uint j = 0; base + j < p.n; ++j) dst[base + j] = src[base + j];
    }
}

kernel void q_bf16_to_f32(
    device const uchar* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant QElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    const uint lo = uint(src[2u * gid]) | (uint(src[2u * gid + 1u]) << 8);
    dst[gid] = as_type<float>(lo << 16);
}

struct QRepackParams { uint M; uint nb; uint pad0; uint pad1; };

kernel void q_moe_t8_iq3s(
    device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]],
    device const uint* task_expert [[buffer(3)]], device const uint* task_start [[buffer(4)]],
    device const uint* task_count [[buffer(5)]], device const uint* task_n [[buffer(6)]],
    constant QMoeTensorParams& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half sa[64 * 40];
    q_moe_tensor_impl<0, 8>(W, X, Y, task_expert, task_start, task_count, task_n, p, tg, tid, sa);
}

kernel void q_moe_t8_iq4xs(
    device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]],
    device const uint* task_expert [[buffer(3)]], device const uint* task_start [[buffer(4)]],
    device const uint* task_count [[buffer(5)]], device const uint* task_n [[buffer(6)]],
    constant QMoeTensorParams& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half sa[64 * 40];
    q_moe_tensor_impl<1, 8>(W, X, Y, task_expert, task_start, task_count, task_n, p, tg, tid, sa);
}

kernel void q_moe_t8_q6k(
    device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]], device float* Y [[buffer(2)]],
    device const uint* task_expert [[buffer(3)]], device const uint* task_start [[buffer(4)]],
    device const uint* task_count [[buffer(5)]], device const uint* task_n [[buffer(6)]],
    constant QMoeTensorParams& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half sa[64 * 40];
    q_moe_tensor_impl<2, 8>(W, X, Y, task_expert, task_start, task_count, task_n, p, tg, tid, sa);
}

struct QGatherFParams { uint K; uint n_slots; uint total_slots; uint pad; };

kernel void q_moe_gather_xf(
    device const float* X [[buffer(0)]],
    device float* Y [[buffer(1)]],
    constant QGatherFParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint k4 = p.K >> 2;
    const uint total = p.total_slots * k4;
    if (gid >= total) return;
    const uint pos = gid / k4;
    const uint j = gid - pos * k4;
    const uint tok = pos / p.n_slots;
    const float4 v = ((const device float4*)X)[(size_t)tok * k4 + j];
    ((device float4*)Y)[gid] = v;
}

struct QCombineTokParams { uint n; uint n_slots; uint T; uint pad; };

kernel void q_moe_combine_tokens(
    device const float* partials [[buffer(0)]],
    device const float* wts [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant QCombineTokParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint tot = p.T * p.n;
    if (gid >= tot) return;
    const uint t = gid / p.n;
    const uint d = gid - t * p.n;
    float acc = 0.0f;
    for (uint s = 0; s < p.n_slots; ++s) {
        const size_t q = (size_t)t * p.n_slots + s;
        acc += partials[q * p.n + d] * wts[q];
    }
    out[gid] = acc;
}


// ---- fused prefill elementwise kernels (write half consumers directly) ----

kernel void q_rmsnorm_batch_h(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    device half* yh [[buffer(3)]],
    constant QNormParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    const device float* xr = x + (size_t)tg * n;
    device float* yr = y + (size_t)tg * n;
    device half* yhr = yh + (size_t)tg * n;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        const float v = xr[i];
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
        const float val = xr[i] * inv * w[i];
        yr[i] = val;
        yhr[i] = half(val);
    }
}

kernel void q_rmsnorm_add_batch_h(
    device float* x [[buffer(0)]],
    device const float* res [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* yn [[buffer(3)]],
    device half* yh [[buffer(4)]],
    constant QNormParams& p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n = p.n;
    device float* xr = x + (size_t)tg * n;
    const device float* rr = res + (size_t)tg * n;
    device float* ynr = yn + (size_t)tg * n;
    device half* yhr = yh + (size_t)tg * n;
    float ss = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        const float v = xr[i] + rr[i];
        xr[i] = v;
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
        const float val = xr[i] * inv * w[i];
        ynr[i] = val;
        yhr[i] = half(val);
    }
}

kernel void q_swiglu_h(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant QElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    const float x = g[gid];
    out[gid] = half((x / (1.0f + exp(-x))) * u[gid]);
}

// E22: inferrax-style 4-row/SIMD decode GEMV variants.
// Each simdgroup produces 4 output rows, reusing activation loads across rows.

kernel void q_gemv_iq4xs_r4(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    constant QGemvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint row0 = (tg.x * 4u + sg) * 4u;
    if (row0 >= p.M) return;
    const uint e = ids[slot];
    const uint nb = p.K >> 8u;
    const device float* xs = X + (size_t)slot * p.x_stride;
    const device uchar* wbase = W + (size_t)e * p.expert_bytes + (size_t)row0 * p.row_stride;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (nb == 2u) {
        const uint b = lane >> 4u;
        const uint sub = lane & 15u;
        const uint ib = sub >> 1u;
        const uint jj = (sub & 1u) * 8u;
        const device float* xb = xs + (size_t)b * 256u;
        const device float4* xa = (const device float4*)(xb + ib * 32u + jj);
        const device float4* xc = (const device float4*)(xb + ib * 32u + 16u + jj);
        const float4 a0 = xa[0], a1 = xa[1], c0 = xc[0], c1 = xc[1];
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            if (row0 + r < p.M) {
                const device uchar* wrow = wbase + (size_t)r * p.row_stride;
                const device uchar* hdr = wrow + nb * 128u + b * 8u;
                const device uchar* qs = wrow + b * 128u;
                const float d = float(*(const device half*)hdr);
                const uint sh = uint(*(const device ushort*)(hdr + 2u));
                const uint2 q8 = *(const device uint2*)(qs + sub * 8u);
                const uint scbyte = uint(hdr[4u + (ib >> 1u)]);
                const uint ls = ((scbyte >> (4u * (ib & 1u))) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
                const float dl = d * (float(ls) - 32.0f);
                float dot = 0.0f;
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    const uint word = (j < 4u) ? q8.x : q8.y;
                    const uint qb = (word >> ((j & 3u) * 8u)) & 0xFFu;
                    const float xlo = (j == 0u) ? a0.x : (j == 1u) ? a0.y : (j == 2u) ? a0.z : (j == 3u) ? a0.w : (j == 4u) ? a1.x : (j == 5u) ? a1.y : (j == 6u) ? a1.z : a1.w;
                    const float xhi = (j == 0u) ? c0.x : (j == 1u) ? c0.y : (j == 2u) ? c0.z : (j == 3u) ? c0.w : (j == 4u) ? c1.x : (j == 5u) ? c1.y : (j == 6u) ? c1.z : c1.w;
                    dot += kvalues_iq4nl[qb & 0xFu] * xlo + kvalues_iq4nl[qb >> 4] * xhi;
                }
                acc[r] += dl * dot;
            }
        }
    } else {
        const uint b = lane >> 2u;
        const uint sub = lane & 3u;
        if (b < nb) {
            const device float* xb = xs + (size_t)b * 256u;
            #pragma unroll
            for (uint r = 0; r < 4u; ++r) {
                if (row0 + r < p.M) {
                    const device uchar* wrow = wbase + (size_t)r * p.row_stride;
                    const device uchar* hdr = wrow + nb * 128u + b * 8u;
                    const device uchar* qs = wrow + b * 128u;
                    const float d = float(*(const device half*)hdr);
                    const uint sh = uint(*(const device ushort*)(hdr + 2u));
                    for (uint k = 0; k < 32u; ++k) {
                        const uint idx = sub + k * 4u;
                        const uint ib = idx >> 4;
                        const uint jj = idx & 15u;
                        const uchar qb = qs[idx];
                        const uint scbyte = uint(hdr[4u + (ib >> 1u)]);
                        const uint ls = ((scbyte >> (4u * (ib & 1u))) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
                        const float dl = d * (float(ls) - 32.0f);
                        const device float* xp = xb + ib * 32u + jj;
                        acc[r] += dl * (kvalues_iq4nl[qb & 0xFu] * xp[0] + kvalues_iq4nl[qb >> 4] * xp[16]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < p.M) Y[(size_t)slot * p.M + row0 + r] = v;
    }
}

kernel void q_gemv_q6k_r4(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    constant QGemvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint slot = tg.y;
    if (slot >= p.n_slots) return;
    const uint row0 = (tg.x * 4u + sg) * 4u;
    if (row0 >= p.M) return;
    const uint e = ids[slot];
    const uint nb = p.K >> 8u;
    const uint lpb = 32u / nb;
    const uint b = lane / lpb;
    const uint sub = lane - b * lpb;
    const device float* xs = X + (size_t)slot * p.x_stride;
    const device uchar* wbase = W + (size_t)e * p.expert_bytes + (size_t)row0 * p.row_stride;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (b < nb) {
        const uint q = sub & 3u;
        const uint g = sub >> 2u;
        const uint ng = lpb >> 2u;
        const uint lpc = 32u / ng;
        const uint lstart = g * lpc;
        const uint nibble = q >> 1u;
        const uint qlo = q & 1u;
        const device float* xb = xs + (size_t)b * 256u;
        float dr[4];
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            if (row0 + r < p.M) {
                const device uchar* block = wbase + (size_t)r * p.row_stride + (size_t)b * 210u;
                dr[r] = float(*(const device half*)(block + 208u));
            } else {
                dr[r] = 0.0f;
            }
        }
        #pragma unroll
        for (uint hp = 0; hp < 2u; ++hp) {
            const uint qlbase = hp * 64u;
            const uint qhbase = 128u + hp * 32u;
            const uint scbase = 192u + hp * 8u;
            for (uint li = 0; li < lpc; ++li) {
                const uint l = lstart + li;
                const float xv = xb[hp * 128u + q * 32u + l];
                #pragma unroll
                for (uint r = 0; r < 4u; ++r) {
                    if (row0 + r < p.M) {
                        const device uchar* block = wbase + (size_t)r * p.row_stride + (size_t)b * 210u;
                        const uint qlb = block[qlbase + l + qlo * 32u];
                        const uint low = nibble ? (qlb >> 4) : (qlb & 0xFu);
                        const uint qhb = block[qhbase + l];
                        const uint high = (qhb >> (2u * q)) & 3u;
                        const int qv = int(low | (high << 4)) - 32;
                        const int8_t sc = (int8_t)block[scbase + (l >> 4) + 2u * q];
                        acc[r] += dr[r] * float(sc) * float(qv) * xv;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < p.M) Y[(size_t)slot * p.M + row0 + r] = v;
    }
}

// ===================== batched decode (independent sequences) ================

struct QBatchGemvParams { uint M; uint N; uint K; uint row_stride; };

// Batched Q4_0 dense GEMV over NB f32 activations, reusing each repacked
// weight block across tokens. Accumulation order mirrors q_gemv_q4 per token.
template <uint NB>
inline void q_gemv_q4_f32_batch_impl(
    const device uchar* W,
    const device float* X,
    device float* Y,
    constant QBatchGemvParams& p,
    uint row0,
    uint lane)
{
    const uint nblocks = p.K >> 5u;
    const device uchar* wbase = W + (size_t)row0 * p.row_stride;
    float acc[2][NB];
    #pragma unroll
    for (uint r = 0; r < 2u; ++r) {
        #pragma unroll
        for (uint n = 0; n < NB; ++n) acc[r][n] = 0.0f;
    }
    for (uint b = lane; b < nblocks; b += 32u) {
        uint4 q4[2];
        float sc[2];
        #pragma unroll
        for (uint r = 0; r < 2u; ++r) {
            if (row0 + r < p.M) {
                const device uchar* wrow = wbase + (size_t)r * p.row_stride;
                q4[r] = *(const device uint4*)(wrow + (size_t)b * 16u);
                sc[r] = float(*(const device half*)(wrow + (size_t)nblocks * 16u + (size_t)b * 2u));
            } else {
                q4[r] = uint4(0u, 0u, 0u, 0u);
                sc[r] = 0.0f;
            }
        }
        float qdot[2][NB];
        float xsum[NB];
        #pragma unroll
        for (uint r = 0; r < 2u; ++r) {
            #pragma unroll
            for (uint n = 0; n < NB; ++n) qdot[r][n] = 0.0f;
        }
        #pragma unroll
        for (uint n = 0; n < NB; ++n) xsum[n] = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 4u; ++k) {
            float wv[2][8];
            #pragma unroll
            for (uint r = 0; r < 2u; ++r) {
                const uint word = (k == 0u) ? q4[r].x : (k == 1u) ? q4[r].y : (k == 2u) ? q4[r].z : q4[r].w;
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) wv[r][j] = float((word >> (4u * j)) & 15u);
            }
            #pragma unroll
            for (uint n = 0; n < NB; ++n) {
                if (n < p.N) {
                    const device float* xb = X + (size_t)n * p.K + ((size_t)b << 5);
                    const float4 xlo = *(const device float4*)(xb + k * 4u);
                    const float4 xhi = *(const device float4*)(xb + 16u + k * 4u);
                    const float x8[8] = {xlo.x, xhi.x, xlo.y, xhi.y, xlo.z, xhi.z, xlo.w, xhi.w};
                    #pragma unroll
                    for (uint j = 0; j < 8u; ++j) xsum[n] += x8[j];
                    #pragma unroll
                    for (uint r = 0; r < 2u; ++r) {
                        float qd = 0.0f;
                        #pragma unroll
                        for (uint j = 0; j < 8u; ++j) qd += wv[r][j] * x8[j];
                        qdot[r][n] += qd;
                    }
                }
            }
        }
        #pragma unroll
        for (uint r = 0; r < 2u; ++r) {
            #pragma unroll
            for (uint n = 0; n < NB; ++n) {
                if (n < p.N) acc[r][n] += sc[r] * (qdot[r][n] - 8.0f * xsum[n]);
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < 2u; ++r) {
        #pragma unroll
        for (uint n = 0; n < NB; ++n) {
            if (n < p.N) {
                const float v = simd_sum(acc[r][n]);
                if (lane == 0u && row0 + r < p.M) Y[(size_t)n * p.M + row0 + r] = v;
            }
        }
    }
}

kernel void q_gemv_q4_f32_batch2(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], constant QBatchGemvParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 < p.M) q_gemv_q4_f32_batch_impl<2>(W, X, Y, p, row0, lane);
}
kernel void q_gemv_q4_f32_batch4(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], constant QBatchGemvParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 < p.M) q_gemv_q4_f32_batch_impl<4>(W, X, Y, p, row0, lane);
}
kernel void q_gemv_q4_f32_batch8(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], constant QBatchGemvParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 < p.M) q_gemv_q4_f32_batch_impl<8>(W, X, Y, p, row0, lane);
}

struct QBatchHalfParams { uint M; uint N; uint K; uint row_stride; uint expert_bytes; uint x_stride; uint pad0; uint pad1; };

// Batched half-weight f32-activation GEMV for the router (compile-time NB).
template <uint NB>
inline void q_gemv_half_f32_batch_impl(
    const device uchar* W,
    const device float* X,
    device float* Y,
    constant QBatchHalfParams& p,
    uint row,
    uint lane)
{
    const uint k4 = p.K >> 2;
    const device half* wrow = (const device half*)(W + (size_t)row * p.row_stride);
    const device half4* w4 = (const device half4*)wrow;
    float acc[NB];
    #pragma unroll
    for (uint n = 0; n < NB; ++n) acc[n] = 0.0f;
    for (uint t = lane; t < k4; t += 32u) {
        const half4 a = w4[t];
        const float fa = float(a.x), fb = float(a.y), fc = float(a.z), fd = float(a.w);
        #pragma unroll
        for (uint n = 0; n < NB; ++n) {
            if (n < p.N) {
                const device float4* x4 = (const device float4*)(X + (size_t)n * p.x_stride);
                const float4 b = x4[t];
                acc[n] += fa * b.x + fb * b.y + fc * b.z + fd * b.w;
            }
        }
    }
    #pragma unroll
    for (uint n = 0; n < NB; ++n) {
        if (n < p.N) {
            const float v = simd_sum(acc[n]);
            if (lane == 0u) Y[(size_t)n * p.M + row] = v;
        }
    }
}
kernel void q_gemv_half_f32_batch1(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], constant QBatchHalfParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) q_gemv_half_f32_batch_impl<1>(W, X, Y, p, row, lane);
}
kernel void q_gemv_half_f32_batch2(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], constant QBatchHalfParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) q_gemv_half_f32_batch_impl<2>(W, X, Y, p, row, lane);
}
kernel void q_gemv_half_f32_batch4(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], constant QBatchHalfParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) q_gemv_half_f32_batch_impl<4>(W, X, Y, p, row, lane);
}
kernel void q_gemv_half_f32_batch8(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], constant QBatchHalfParams& p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg.x * 4u + sg;
    if (row < p.M) q_gemv_half_f32_batch_impl<8>(W, X, Y, p, row, lane);
}

struct QConvSeqParams { uint n; uint seq_stride; uint total; uint pad; };

// Independent per-sequence conv1d step (state [B][3][n] at layer offset).
kernel void q_conv_silu_seq(
    device const float* proj [[buffer(0)]],
    device float* state [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant QConvSeqParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total) return;
    const uint n = p.n;
    const uint b = gid / n;
    const uint c = gid - b * n;
    device float* st = state + (size_t)b * p.seq_stride;
    const float h0 = st[c];
    const float h1 = st[n + c];
    const float h2 = st[2u * n + c];
    const float x = proj[(size_t)b * n + c];
    const device float* wc = w + (size_t)c * 4u;
    float s = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x;
    s = s / (1.0f + exp(-s));
    out[(size_t)b * n + c] = s;
    st[c] = h1;
    st[n + c] = h2;
    st[2u * n + c] = x;
}

struct QGdnStepSeqParams {
    uint n_v_heads;
    uint n_k_heads;
    uint head_dim;
    float scale;
    uint qk_dim;
    uint state_stride;
    uint v_stride;
    uint out_stride;
};

// Independent per-sequence GDN delta-rule step; mirrors q_gdn_step math order.
kernel void q_gdn_step_seq(
    device const float* qn [[buffer(0)]],
    device const float* kn [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* gate [[buffer(4)]],
    device half* state [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant QGdnStepSeqParams& p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint b = tg.y;
    const uint hd = p.head_dim;
    const uint kh = h % p.n_k_heads;
    const uint j = tid;
    const float bg = beta[(size_t)b * p.n_v_heads + h];
    const float d = exp(gate[(size_t)b * p.n_v_heads + h]);
    const device float* kr = kn + (size_t)b * p.qk_dim + (size_t)kh * hd;
    const device float* qr = qn + (size_t)b * p.qk_dim + (size_t)kh * hd;
    const device float* vr = v + (size_t)b * p.v_stride + (size_t)h * hd;
    device half* st = state + (size_t)b * p.state_stride + (size_t)h * hd * hd;
    float row[128];
    float dot = 0.0f;
    for (uint i = 0; i < hd; ++i) {
        const float s = float(st[(size_t)i * hd + j]) * d;
        row[i] = s;
        dot += s * kr[i];
    }
    const float delta = (vr[j] - dot) * bg;
    float osum = 0.0f;
    for (uint i = 0; i < hd; ++i) {
        const float nv = row[i] + kr[i] * delta;
        st[(size_t)i * hd + j] = half(nv);
        osum += nv * qr[i];
    }
    out[(size_t)b * p.out_stride + (size_t)h * hd + j] = osum * p.scale;
}

struct QAttnSeqParams {
    uint n_heads;
    uint hd;
    uint n_rot;
    uint max_ctx;
    float freq_base;
    float eps;
    uint in_stride;
    uint n_head_kv;
    uint seq_stride;
    uint pad;
};

kernel void q_attn_q_prep_seq(
    device const float* qg_all [[buffer(0)]],
    device const float* wq [[buffer(1)]],
    device float* qout_all [[buffer(2)]],
    device float* gate_all [[buffer(3)]],
    device const uint* positions [[buffer(4)]],
    constant QAttnSeqParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint seq = tg.y;
    const uint hd = p.hd;
    const uint pos = positions[seq];
    const uint qdim = p.n_heads * hd;
    const device float* in = qg_all + (size_t)seq * (p.n_heads * p.in_stride) + (size_t)h * p.in_stride;
    device float* out = qout_all + ((size_t)seq * p.n_heads + h) * hd;
    device float* gate = gate_all + ((size_t)seq * p.n_heads + h) * hd;
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 256u) ss += in[i] * in[i];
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
    const float inv = rsqrt(red[0] / float(hd) + p.eps);
    for (uint i = tid; i < hd; i += 256u) {
        out[i] = in[i] * inv * wq[i];
        const float gv = in[hd + i];
        gate[i] = 1.0f / (1.0f + exp(-gv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.n_rot / 2u) {
        const uint i = tid;
        const float theta = float(pos) * powr(p.freq_base, -2.0f * float(i) / float(p.n_rot));
        const float c = cos(theta);
        const float s = sin(theta);
        const float x0 = out[i];
        const float x1 = out[i + p.n_rot / 2u];
        out[i] = x0 * c - x1 * s;
        out[i + p.n_rot / 2u] = x0 * s + x1 * c;
    }
}

kernel void q_attn_k_store_seq(
    device const float* kin_all [[buffer(0)]],
    device const float* wk [[buffer(1)]],
    device half* kcache [[buffer(2)]],
    device const uint* positions [[buffer(3)]],
    constant QAttnSeqParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint seq = tg.y;
    const uint hd = p.hd;
    const uint pos = positions[seq];
    const device float* in = kin_all + (size_t)seq * (p.n_head_kv * hd) + (size_t)h * hd;
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 256u) ss += in[i] * in[i];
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
    const float inv = rsqrt(red[0] / float(hd) + p.eps);
    threadgroup float tmp[256];
    for (uint i = tid; i < hd; i += 256u) tmp[i] = in[i] * inv * wk[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.n_rot / 2u) {
        const uint i = tid;
        const float theta = float(pos) * powr(p.freq_base, -2.0f * float(i) / float(p.n_rot));
        const float c = cos(theta);
        const float s = sin(theta);
        const float x0 = tmp[i];
        const float x1 = tmp[i + p.n_rot / 2u];
        tmp[i] = x0 * c - x1 * s;
        tmp[i + p.n_rot / 2u] = x0 * s + x1 * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* out = kcache + (size_t)seq * p.seq_stride + ((size_t)h * p.max_ctx + pos) * hd;
    for (uint i = tid; i < hd; i += 256u) out[i] = half(tmp[i]);
}

kernel void q_attn_v_store_seq(
    device const float* vin_all [[buffer(0)]],
    device half* vcache [[buffer(1)]],
    device const uint* positions [[buffer(2)]],
    constant QAttnSeqParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint seq = tg.y;
    const uint hd = p.hd;
    const uint pos = positions[seq];
    if (h >= p.n_head_kv || tid >= hd) return;
    vcache[(size_t)seq * p.seq_stride + ((size_t)h * p.max_ctx + pos) * hd + tid] =
        half(vin_all[((size_t)seq * p.n_head_kv + h) * hd + tid]);
}

struct QAttnSeqRunParams {
    uint n_heads;
    uint n_head_kv;
    uint hd;
    uint max_ctx;
    float scale;
    uint pad0;
    uint seq_stride;
    uint pad1;
};

kernel void q_attn_seq(
    device const float* q [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const half* kcache [[buffer(2)]],
    device const half* vcache [[buffer(3)]],
    device float* out [[buffer(4)]],
    device const uint* positions [[buffer(5)]],
    constant QAttnSeqRunParams& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tg.x;
    const uint seq = tg.y;
    const uint hd = p.hd;
    const uint pos = positions[seq];
    const uint kvh = h / (p.n_heads / p.n_head_kv);
    const uint dbase = lane * 8u;
    const device float* qr = q + ((size_t)seq * p.n_heads + h) * hd;
    const device float* gr = gate + ((size_t)seq * p.n_heads + h) * hd;
    const device half* kr = kcache + (size_t)seq * p.seq_stride + ((size_t)kvh * p.max_ctx) * hd;
    const device half* vr = vcache + (size_t)seq * p.seq_stride + ((size_t)kvh * p.max_ctx) * hd;
    float qreg[8];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) qreg[i] = qr[dbase + i];
    float acc[8];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) acc[i] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (uint j = 0; j <= pos; ++j) {
        const device half* kj = kr + (size_t)j * hd + dbase;
        const float4 k0 = float4(*(const device half4*)kj);
        const float4 k1 = float4(*(const device half4*)(kj + 4));
        float dot = qreg[0] * k0.x + qreg[1] * k0.y + qreg[2] * k0.z + qreg[3] * k0.w
                  + qreg[4] * k1.x + qreg[5] * k1.y + qreg[6] * k1.z + qreg[7] * k1.w;
        dot = simd_sum(dot) * p.scale;
        if (dot > m) {
            const float a = exp(m - dot);
            l = l * a + 1.0f;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) acc[i] *= a;
            m = dot;
            const device half* vj = vr + (size_t)j * hd + dbase;
            const float4 v0 = float4(*(const device half4*)vj);
            const float4 v1 = float4(*(const device half4*)(vj + 4));
            acc[0] += v0.x; acc[1] += v0.y; acc[2] += v0.z; acc[3] += v0.w;
            acc[4] += v1.x; acc[5] += v1.y; acc[6] += v1.z; acc[7] += v1.w;
        } else {
            const float w = exp(dot - m);
            l += w;
            const device half* vj = vr + (size_t)j * hd + dbase;
            const float4 v0 = float4(*(const device half4*)vj);
            const float4 v1 = float4(*(const device half4*)(vj + 4));
            acc[0] += w * v0.x; acc[1] += w * v0.y; acc[2] += w * v0.z; acc[3] += w * v0.w;
            acc[4] += w * v1.x; acc[5] += w * v1.y; acc[6] += w * v1.z; acc[7] += w * v1.w;
        }
    }
    const float inv = 1.0f / l;
    device float* orow = out + ((size_t)seq * p.n_heads + h) * hd + dbase;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) orow[i] = acc[i] * inv * gr[dbase + i];
}

// ---- float-activation grouped MoE tasks over B <= 8 tokens ----------------

struct QMoeF32TaskParams {
    uint M;
    uint K;
    uint row_stride;
    uint expert_bytes;
    uint n_slots;
    uint x_stride;
    uint task_grid;
    uint slot_x;
};

inline uint q_task_xidx(uint qv, uint n_slots, uint slot_x) {
    return slot_x != 0u ? qv : (qv / n_slots);
}

template <uint NB>
inline void q_moe_iq3s_f32_impl(
    const device uchar* W,
    const device float* X,
    device float* Y,
    device const uint* task_expert,
    device const uint* task_start,
    device const uint* task_count,
    device const uint* sorted_q,
    device const uint* task_n,
    constant QMoeF32TaskParams& p,
    uint3 tg,
    uint lane,
    uint sg)
{
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint nb = p.K >> 8u;
    const uint b = lane >> 2u;
    const uint sub = lane & 3u;
    for (uint task = tg.y; task < task_n[0]; task += p.task_grid) {
        const uint e = task_expert[task];
        const uint start = task_start[task];
        const uint cnt = task_count[task];
        uint qv[NB];
        float acc[NB];
        #pragma unroll
        for (uint ti = 0; ti < NB; ++ti) {
            qv[ti] = (ti < cnt) ? sorted_q[start + ti] : 0u;
            acc[ti] = 0.0f;
        }
        if (b < nb) {
            const device uchar* wrow = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride;
            const device uchar* block = wrow + (size_t)b * 110u;
            const float d = float(*(const device half*)block);
            const device uchar* qhb = block + 66u;
            const device uchar* signs = block + 74u;
            const device uchar* scales = block + 106u;
            for (uint pid = 0; pid < 4u; ++pid) {
                const uint scbyte = scales[pid];
                #pragma unroll
                for (uint halfid = 0; halfid < 2u; ++halfid) {
                    const float db = d * (1.0f + 2.0f * float(halfid ? (scbyte >> 4) : (scbyte & 0xFu)));
                    const uint qbase = 2u + pid * 16u + halfid * 8u;
                    const uint sbase = pid * 8u + halfid * 4u + sub;
                    const uint qhbyte = qhb[pid * 2u + halfid];
                    const uint l = sub;
                    const uint qidx1 = uint(block[qbase + 2u * l]) | ((qhbyte << (8u - 2u * l)) & 256u);
                    const uint qidx2 = uint(block[qbase + 2u * l + 1u]) | ((qhbyte << (7u - 2u * l)) & 256u);
                    const uint g1 = iq3s_grid[qidx1];
                    const uint g2 = iq3s_grid[qidx2];
                    const uint sb = signs[sbase];
                    float wv[8];
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) {
                        wv[j] = float((g1 >> (8u * j)) & 0xFFu) * ((sb & (1u << j)) ? -1.0f : 1.0f);
                        wv[4u + j] = float((g2 >> (8u * j)) & 0xFFu) * ((sb & (16u << j)) ? -1.0f : 1.0f);
                    }
                    const uint xoff = b * 256u + (pid * 2u + halfid) * 32u + sub * 8u;
                    #pragma unroll
                    for (uint ti = 0; ti < NB; ++ti) {
                        if (ti < cnt) {
                            const uint xi = q_task_xidx(qv[ti], p.n_slots, p.slot_x);
                            const device float* xp = X + (size_t)xi * p.x_stride + xoff;
                            float dot = 0.0f;
                            #pragma unroll
                            for (uint j = 0; j < 4u; ++j) dot += wv[j] * xp[j] + wv[4u + j] * xp[4u + j];
                            acc[ti] += db * dot;
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (uint ti = 0; ti < NB; ++ti) {
            if (ti < cnt) {
                const float v = simd_sum(acc[ti]);
                if (lane == 0u) Y[(size_t)qv[ti] * p.M + row] = v;
            }
        }
    }
}

template <uint NB>
inline void q_moe_iq4xs_f32_impl(
    const device uchar* W,
    const device float* X,
    device float* Y,
    device const uint* task_expert,
    device const uint* task_start,
    device const uint* task_count,
    device const uint* sorted_q,
    device const uint* task_n,
    constant QMoeF32TaskParams& p,
    uint3 tg,
    uint lane,
    uint sg)
{
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint nb = p.K >> 8u;
    for (uint task = tg.y; task < task_n[0]; task += p.task_grid) {
        const uint e = task_expert[task];
        const uint start = task_start[task];
        const uint cnt = task_count[task];
        uint qv[NB];
        float acc[NB];
        #pragma unroll
        for (uint ti = 0; ti < NB; ++ti) {
            qv[ti] = (ti < cnt) ? sorted_q[start + ti] : 0u;
            acc[ti] = 0.0f;
        }
        const device uchar* wrow = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride;
        if (nb == 2u) {
            const uint b = lane >> 4u;
            const uint sub = lane & 15u;
            const uint ib = sub >> 1u;
            const uint jj = (sub & 1u) * 8u;
            const device uchar* hdr = wrow + nb * 128u + b * 8u;
            const device uchar* qs = wrow + b * 128u;
            const float d = float(*(const device half*)hdr);
            const uint sh = uint(*(const device ushort*)(hdr + 2u));
            const uint2 q8 = *(const device uint2*)(qs + sub * 8u);
            const uint scbyte = uint(hdr[4u + (ib >> 1u)]);
            const uint ls = ((scbyte >> (4u * (ib & 1u))) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
            const float dl = d * (float(ls) - 32.0f);
            float w0[8];
            float w1[8];
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                const uint word = (j < 4u) ? q8.x : q8.y;
                const uint qb = (word >> ((j & 3u) * 8u)) & 0xFFu;
                w0[j] = kvalues_iq4nl[qb & 0xFu];
                w1[j] = kvalues_iq4nl[qb >> 4];
            }
            #pragma unroll
            for (uint ti = 0; ti < NB; ++ti) {
                if (ti < cnt) {
                    const uint xi = q_task_xidx(qv[ti], p.n_slots, p.slot_x);
                    const device float* xp = X + (size_t)xi * p.x_stride + (size_t)b * 256u + ib * 32u + jj;
                    float dot = 0.0f;
                    #pragma unroll
                    for (uint j = 0; j < 8u; ++j) dot += w0[j] * xp[j] + w1[j] * xp[16u + j];
                    acc[ti] += dl * dot;
                }
            }
        } else {
            const uint b = lane >> 2u;
            const uint sub = lane & 3u;
            if (b < nb) {
                const device uchar* hdr = wrow + nb * 128u + b * 8u;
                const device uchar* qs = wrow + b * 128u;
                const float d = float(*(const device half*)hdr);
                const uint sh = uint(*(const device ushort*)(hdr + 2u));
                for (uint k = 0; k < 32u; ++k) {
                    const uint idx = sub + k * 4u;
                    const uint ib = idx >> 4;
                    const uint jj = idx & 15u;
                    const uchar qb = qs[idx];
                    const uint scbyte = uint(hdr[4u + (ib >> 1u)]);
                    const uint ls = ((scbyte >> (4u * (ib & 1u))) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4);
                    const float dl = d * (float(ls) - 32.0f);
                    const float w0 = kvalues_iq4nl[qb & 0xFu];
                    const float w1 = kvalues_iq4nl[qb >> 4];
                    #pragma unroll
                    for (uint ti = 0; ti < NB; ++ti) {
                        if (ti < cnt) {
                            const uint xi = q_task_xidx(qv[ti], p.n_slots, p.slot_x);
                            const device float* xp = X + (size_t)xi * p.x_stride + (size_t)b * 256u + ib * 32u + jj;
                            acc[ti] += dl * (w0 * xp[0] + w1 * xp[16]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (uint ti = 0; ti < NB; ++ti) {
            if (ti < cnt) {
                const float v = simd_sum(acc[ti]);
                if (lane == 0u) Y[(size_t)qv[ti] * p.M + row] = v;
            }
        }
    }
}

template <uint NB>
inline void q_moe_q6k_f32_impl(
    const device uchar* W,
    const device float* X,
    device float* Y,
    device const uint* task_expert,
    device const uint* task_start,
    device const uint* task_count,
    device const uint* sorted_q,
    device const uint* task_n,
    constant QMoeF32TaskParams& p,
    uint3 tg,
    uint lane,
    uint sg)
{
    const uint row = tg.x * 4u + sg;
    if (row >= p.M) return;
    const uint nb = p.K >> 8u;
    const uint lpb = 32u / nb;
    const uint b = lane / lpb;
    const uint sub = lane - b * lpb;
    if (b >= nb) return;
    const uint q = sub & 3u;
    const uint g = sub >> 2u;
    const uint ng = lpb >> 2u;
    const uint lpc = 32u / ng;
    const uint lstart = g * lpc;
    const uint nibble = q >> 1u;
    const uint qlo = q & 1u;
    for (uint task = tg.y; task < task_n[0]; task += p.task_grid) {
        const uint e = task_expert[task];
        const uint start = task_start[task];
        const uint cnt = task_count[task];
        uint qv[NB];
        float acc[NB];
        #pragma unroll
        for (uint ti = 0; ti < NB; ++ti) {
            qv[ti] = (ti < cnt) ? sorted_q[start + ti] : 0u;
            acc[ti] = 0.0f;
        }
        const device uchar* block = W + (size_t)e * p.expert_bytes + (size_t)row * p.row_stride + (size_t)b * 210u;
        const float d = float(*(const device half*)(block + 208u));
        #pragma unroll
        for (uint hp = 0; hp < 2u; ++hp) {
            const uint qlbase = hp * 64u;
            const uint qhbase = 128u + hp * 32u;
            const uint scbase = 192u + hp * 8u;
            for (uint li = 0; li < lpc; ++li) {
                const uint l = lstart + li;
                const uint qlb = block[qlbase + l + qlo * 32u];
                const uint low = nibble ? (qlb >> 4) : (qlb & 0xFu);
                const uint qhb = block[qhbase + l];
                const uint high = (qhb >> (2u * q)) & 3u;
                const int qvi = int(low | (high << 4)) - 32;
                const int8_t sc = (int8_t)block[scbase + (l >> 4) + 2u * q];
                const float wv = d * float(sc) * float(qvi);
                const uint xoff = b * 256u + hp * 128u + q * 32u + l;
                #pragma unroll
                for (uint ti = 0; ti < NB; ++ti) {
                    if (ti < cnt) {
                        const uint xi = q_task_xidx(qv[ti], p.n_slots, p.slot_x);
                        acc[ti] += wv * X[(size_t)xi * p.x_stride + xoff];
                    }
                }
            }
        }
        #pragma unroll
        for (uint ti = 0; ti < NB; ++ti) {
            if (ti < cnt) {
                const float v = simd_sum(acc[ti]);
                if (lane == 0u) Y[(size_t)qv[ti] * p.M + row] = v;
            }
        }
    }
}

#define Q_MOE_F32_KERNELS(NAME, IMPL) \
kernel void NAME##1(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], device const uint* task_expert [[buffer(3)]], device const uint* task_start [[buffer(4)]], device const uint* task_count [[buffer(5)]], device const uint* sorted_q [[buffer(6)]], device const uint* task_n [[buffer(7)]], constant QMoeF32TaskParams& p [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { IMPL<1>(W, X, Y, task_expert, task_start, task_count, sorted_q, task_n, p, tg, lane, sg); } \
kernel void NAME##2(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], device const uint* task_expert [[buffer(3)]], device const uint* task_start [[buffer(4)]], device const uint* task_count [[buffer(5)]], device const uint* sorted_q [[buffer(6)]], device const uint* task_n [[buffer(7)]], constant QMoeF32TaskParams& p [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { IMPL<2>(W, X, Y, task_expert, task_start, task_count, sorted_q, task_n, p, tg, lane, sg); } \
kernel void NAME##4(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], device const uint* task_expert [[buffer(3)]], device const uint* task_start [[buffer(4)]], device const uint* task_count [[buffer(5)]], device const uint* sorted_q [[buffer(6)]], device const uint* task_n [[buffer(7)]], constant QMoeF32TaskParams& p [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { IMPL<4>(W, X, Y, task_expert, task_start, task_count, sorted_q, task_n, p, tg, lane, sg); } \
kernel void NAME##8(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]], device const uint* task_expert [[buffer(3)]], device const uint* task_start [[buffer(4)]], device const uint* task_count [[buffer(5)]], device const uint* sorted_q [[buffer(6)]], device const uint* task_n [[buffer(7)]], constant QMoeF32TaskParams& p [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { IMPL<8>(W, X, Y, task_expert, task_start, task_count, sorted_q, task_n, p, tg, lane, sg); }

Q_MOE_F32_KERNELS(q_moe_iq3s_f32_task, q_moe_iq3s_f32_impl)
Q_MOE_F32_KERNELS(q_moe_iq4xs_f32_task, q_moe_iq4xs_f32_impl)
Q_MOE_F32_KERNELS(q_moe_q6k_f32_task, q_moe_q6k_f32_impl)
