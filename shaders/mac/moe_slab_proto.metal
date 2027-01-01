// E46b standalone prototype: routed-expert compute from a fixed Metal slab pool.
//
// Compiled at runtime by tools/moe_slab_bench.m. Intentionally not part of the
// production shader set.
//
// Slab layout: a shared MTLBuffer holds `n_slots` expert records, each
// `slot_bytes` bytes (default 1 MiB = SLAB_ROWS * SLAB_K int8 weights).
// The routing list is a uint array of slot ids for one token / batch; the
// kernel reads each routed expert once and computes an int8 dot-product GEMV
// against a shared int8 activation vector. This is the slab-hit compute path
// that sits behind the cyclic-reuse cache policy simulated on the host.

#include <metal_stdlib>
using namespace metal;

#ifndef SLAB_ROWS
#define SLAB_ROWS 64
#endif

#ifndef SLAB_K
#define SLAB_K 16384
#endif

#ifndef SLAB_TG_THREADS
#define SLAB_TG_THREADS 256
#endif

struct SlabParams {
    uint n_routed;
    uint slot_bytes;
    uint rows;
    uint k;
};

// One threadgroup per routed expert instance. The group has 256 threads =
// 8 simdgroups; simdgroup sg owns rows sg, sg+8, ... Each lane reads uchar4
// (4 int8 weights) so a 32-lane simdgroup issues 128-byte coalesced loads.
kernel void moe_slab_gemv(
    device const char *slab [[buffer(0)]],
    device const char *act [[buffer(1)]],
    device const uint *slot_ids [[buffer(2)]],
    device int *out [[buffer(3)]],
    constant SlabParams &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tgid >= p.n_routed) return;

    const uint lane = tid % 32;
    const uint sg = tid / 32;
    const uint n_sg = SLAB_TG_THREADS / 32;

    const uint slot = slot_ids[tgid];
    const device char *base = slab + (size_t)slot * (size_t)p.slot_bytes;
    const device uchar4 *a4 = (const device uchar4 *)act;
    const uint vec_words = p.k / 4;

    for (uint row = sg; row < p.rows; row += n_sg) {
        const device uchar4 *w4 =
            (const device uchar4 *)(base + (size_t)row * (size_t)p.k);
        int acc = 0;
        for (uint i = lane; i < vec_words; i += 32) {
            uchar4 w = w4[i];
            uchar4 a = a4[i];
            acc += (int)(signed char)w.x * (int)(signed char)a.x;
            acc += (int)(signed char)w.y * (int)(signed char)a.y;
            acc += (int)(signed char)w.z * (int)(signed char)a.z;
            acc += (int)(signed char)w.w * (int)(signed char)a.w;
        }
        int sum = simd_sum(acc);
        if (lane == 0) {
            out[(size_t)tgid * p.rows + row] = sum;
        }
    }
}
