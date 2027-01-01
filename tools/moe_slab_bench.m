// E46b standalone prototype: cyclic-reuse MoE expert slab cache policy
// simulation + Metal slab compute / page-aligned stream benchmark.
//
// Build:
//   clang++ -O2 -fobjc-arc -framework Foundation -framework Metal \
//     tools/moe_slab_bench.m -o /tmp/moe_slab_bench
// Run (GPU lock):
//   flock -x /tmp/vein-gpu.lock /tmp/moe_slab_bench \
//     [shader-path] [--quick]
// Exits non-zero on Metal setup/parity failure or bad file I/O.
//
// Policy model follows DeepInfer-Mac deepinfer_mac/store.py:
//   * shared slab pool across layers with identical expert layout
//   * `cycle` evicts the expert with largest expected next use in layers:
//       E = dist + N * (1 - p) / p
//     where dist = (layer - current_layer) mod N (N for the current layer),
//     p is an exponentially decayed per-expert use rate (prior top_k/E,
//     half-life 4 layer sweeps, updated by p*lam + (1-lam) on each route).
//   * LRU / FIFO / decayed-LFU and Belady OPT (upper bound) are baselines.
//
// Traces are deterministic synthetic routing sequences: uniform, per-layer
// Zipf(1.1), and a sticky-topic Zipf mixture (real-ish temporal locality).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

// ---- model / trace configuration ----
#define N_LAYERS 48
#define N_EXPERTS 128
#define TOPK 6
#define EXPERT_BYTES (1u << 20)
#define TOTAL_KEYS (N_LAYERS * N_EXPERTS)
#define N_TOKENS 384
#define N_ACCESS (N_TOKENS * N_LAYERS * TOPK)
#define CYCLE_HALF_LIFE 4.0
#define SLAB_BYTES (256ull << 20)
#define SLAB_SLOTS 256
#define SLAB_ROWS 64
#define SLAB_K 16384
#define SLAB_TG_THREADS 256
#define STREAM_FILE_BYTES (128u << 20)
#define BENCH_TOKENS 16

typedef enum {
    POL_FIFO = 0,
    POL_LRU,
    POL_LFU,
    POL_CYCLE,
    POL_OPT,
    N_POLICIES
} Policy;

static const char *policy_name(Policy p) {
    switch (p) {
        case POL_FIFO: return "FIFO";
        case POL_LRU: return "LRU";
        case POL_LFU: return "LFU-decay";
        case POL_CYCLE: return "cycle";
        case POL_OPT: return "OPT";
        default: return "?";
    }
}

// ---- deterministic RNG ----
typedef struct { uint64_t s; } Rng;

static uint32_t rng32(Rng *r) {
    uint64_t x = r->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}

static double rngf(Rng *r) {
    return (double)(rng32(r) >> 8) * (1.0 / 16777216.0);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double median3(double a, double b, double c) {
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) { double t = b; b = c; c = t; }
    if (a > b) { double t = a; a = b; b = t; }
    return b;
}

// ---- trace generation ----
typedef struct {
    const char *name;
    uint16_t *keys; // N_ACCESS, key = layer * N_EXPERTS + expert
} Trace;

static void shuffle_int(int *a, int n, Rng *r) {
    for (int i = n - 1; i > 0; --i) {
        int j = (int)(rng32(r) % (uint32_t)(i + 1));
        int t = a[i]; a[i] = a[j]; a[j] = t;
    }
}

static void sample_uniform(Rng *r, uint16_t *dst) {
    uint8_t used[N_EXPERTS];
    memset(used, 0, sizeof(used));
    for (int j = 0; j < TOPK; ++j) {
        int e;
        do { e = (int)(rng32(r) % N_EXPERTS); } while (used[e]);
        used[e] = 1;
        dst[j] = (uint16_t)e;
    }
}

// Sample TOPK distinct experts from weights w[E], without replacement.
static void sample_weighted(Rng *r, const double *w, double total, uint16_t *dst) {
    uint8_t used[N_EXPERTS];
    memset(used, 0, sizeof(used));
    double rem = total;
    for (int j = 0; j < TOPK; ++j) {
        double u = rngf(r) * rem;
        int chosen = -1;
        for (int e = 0; e < N_EXPERTS; ++e) {
            if (used[e]) continue;
            u -= w[e];
            if (u <= 0.0) { chosen = e; break; }
        }
        if (chosen < 0) {
            for (int e = N_EXPERTS - 1; e >= 0; --e)
                if (!used[e]) { chosen = e; break; }
        }
        used[chosen] = 1;
        rem -= w[chosen];
        dst[j] = (uint16_t)chosen;
    }
}

static void gen_layer_zipf(Rng *r, double s, double *w) {
    int perm[N_EXPERTS];
    for (int e = 0; e < N_EXPERTS; ++e) perm[e] = e;
    shuffle_int(perm, N_EXPERTS, r);
    for (int rank = 0; rank < N_EXPERTS; ++rank) {
        w[perm[rank]] = pow(1.0 / (double)(rank + 1), s);
    }
}

static Trace make_trace(int kind) {
    Trace t;
    memset(&t, 0, sizeof(t));
    t.keys = (uint16_t *)malloc((size_t)N_ACCESS * sizeof(uint16_t));
    if (!t.keys) { fprintf(stderr, "moe_slab_bench: out of memory\n"); exit(1); }

    Rng rng;
    if (kind == 0) {
        t.name = "uniform";
        rng.s = 0x9e3779b97f4a7c15ULL;
        uint16_t tmp[TOPK];
        size_t idx = 0;
        for (int tok = 0; tok < N_TOKENS; ++tok) {
            for (int l = 0; l < N_LAYERS; ++l) {
                sample_uniform(&rng, tmp);
                for (int j = 0; j < TOPK; ++j)
                    t.keys[idx++] = (uint16_t)(l * N_EXPERTS + tmp[j]);
            }
        }
    } else if (kind == 1) {
        t.name = "zipf1.1";
        rng.s = 0x243f6a8885a308d3ULL;
        double *w = (double *)malloc((size_t)N_LAYERS * N_EXPERTS * sizeof(double));
        double totals[N_LAYERS];
        if (!w) exit(1);
        for (int l = 0; l < N_LAYERS; ++l) {
            double *wl = w + (size_t)l * N_EXPERTS;
            gen_layer_zipf(&rng, 1.1, wl);
            double sum = 0.0;
            for (int e = 0; e < N_EXPERTS; ++e) sum += wl[e];
            totals[l] = sum;
        }
        uint16_t tmp[TOPK];
        size_t idx = 0;
        for (int tok = 0; tok < N_TOKENS; ++tok) {
            for (int l = 0; l < N_LAYERS; ++l) {
                sample_weighted(&rng, w + (size_t)l * N_EXPERTS, totals[l], tmp);
                for (int j = 0; j < TOPK; ++j)
                    t.keys[idx++] = (uint16_t)(l * N_EXPERTS + tmp[j]);
            }
        }
        free(w);
    } else {
        t.name = "topic-zipf";
        rng.s = 0x13198a2e03707344ULL;
        enum { N_TOPICS = 4 };
        double *w = (double *)malloc((size_t)N_TOPICS * N_LAYERS * N_EXPERTS * sizeof(double));
        double totals[N_TOPICS][N_LAYERS];
        if (!w) exit(1);
        for (int tp = 0; tp < N_TOPICS; ++tp) {
            for (int l = 0; l < N_LAYERS; ++l) {
                double *wl = w + ((size_t)tp * N_LAYERS + l) * N_EXPERTS;
                gen_layer_zipf(&rng, 1.2, wl);
                double sum = 0.0;
                for (int e = 0; e < N_EXPERTS; ++e) sum += wl[e];
                totals[tp][l] = sum;
            }
        }
        int topic = 0;
        uint16_t tmp[TOPK];
        size_t idx = 0;
        for (int tok = 0; tok < N_TOKENS; ++tok) {
            if (rngf(&rng) < 0.03) {
                topic = (topic + 1 + (int)(rng32(&rng) % (N_TOPICS - 1))) % N_TOPICS;
            }
            for (int l = 0; l < N_LAYERS; ++l) {
                const double *wl = w + ((size_t)topic * N_LAYERS + l) * N_EXPERTS;
                sample_weighted(&rng, wl, totals[topic][l], tmp);
                for (int j = 0; j < TOPK; ++j)
                    t.keys[idx++] = (uint16_t)(l * N_EXPERTS + tmp[j]);
            }
        }
        free(w);
    }
    return t;
}

// ---- cache policy simulation ----
typedef struct {
    double hits;
    double misses;
} SimStats;

// Doubly linked LRU/insertion-order list over TOTAL_KEYS.
typedef struct {
    int prev[TOTAL_KEYS];
    int next[TOTAL_KEYS];
    int head, tail, count;
    uint8_t in_cache[TOTAL_KEYS];
} KeyList;

static void list_init(KeyList *L) {
    for (int i = 0; i < TOTAL_KEYS; ++i) {
        L->prev[i] = -1;
        L->next[i] = -1;
        L->in_cache[i] = 0;
    }
    L->head = L->tail = -1;
    L->count = 0;
}

static void list_push_tail(KeyList *L, int k) {
    L->prev[k] = L->tail;
    L->next[k] = -1;
    if (L->tail >= 0) L->next[L->tail] = k;
    else L->head = k;
    L->tail = k;
    L->in_cache[k] = 1;
    L->count++;
}

static void list_remove(KeyList *L, int k) {
    int p = L->prev[k], n = L->next[k];
    if (p >= 0) L->next[p] = n; else L->head = n;
    if (n >= 0) L->prev[n] = p; else L->tail = p;
    L->prev[k] = L->next[k] = -1;
    L->in_cache[k] = 0;
    L->count--;
}

static void list_move_tail(KeyList *L, int k) {
    if (L->tail == k) return;
    list_remove(L, k);
    list_push_tail(L, k);
}

// Replay trace under one policy. OPT uses per-access next-use (Belady) and
// permits bypass; other policies process each layer's routed batch as one
// demand with all requested keys protected from eviction, matching
// ExpertStore.get_slots() / _take_slots().
static SimStats simulate_policy(const Trace *tr, Policy pol, int cap) {
    SimStats st = {0.0, 0.0};
    KeyList L;
    list_init(&L);

    int protect_tag[TOTAL_KEYS];
    for (int i = 0; i < TOTAL_KEYS; ++i) protect_tag[i] = 0;
    int tag = 0;

    double lam = pow(0.5, 1.0 / CYCLE_HALF_LIFE);
    double p0 = (double)TOPK / (double)N_EXPERTS;
    double lam_pow[1024];
    lam_pow[0] = 1.0;
    for (int i = 1; i < 1024; ++i) lam_pow[i] = lam_pow[i - 1] * lam;
    double rate[TOTAL_KEYS];
    int rate_sweep[TOTAL_KEYS];
    for (int i = 0; i < TOTAL_KEYS; ++i) { rate[i] = p0; rate_sweep[i] = -1; }
    int sweep = 0, at = -1;

    if (pol == POL_OPT) {
        uint32_t *next_use = (uint32_t *)malloc((size_t)N_ACCESS * sizeof(uint32_t));
        uint32_t last[TOTAL_KEYS];
        uint32_t cached_next[TOTAL_KEYS];
        int opt_keys[512];
        if (!next_use) exit(1);
        for (int i = 0; i < TOTAL_KEYS; ++i) last[i] = UINT32_MAX;
        for (int i = N_ACCESS - 1; i >= 0; --i) {
            int k = tr->keys[i];
            next_use[i] = last[k];
            last[k] = (uint32_t)i;
        }
        for (int i = 0; i < TOTAL_KEYS; ++i) { cached_next[i] = UINT32_MAX; L.in_cache[i] = 0; }
        int n_cached = 0;
        for (int i = 0; i < N_ACCESS; ++i) {
            int k = tr->keys[i];
            if (L.in_cache[k]) {
                st.hits += 1.0;
                cached_next[k] = next_use[i];
                continue;
            }
            st.misses += 1.0;
            if (n_cached >= cap) {
                int vi = 0;
                uint32_t vnext = cached_next[opt_keys[0]];
                for (int j = 1; j < n_cached; ++j) {
                    uint32_t cn = cached_next[opt_keys[j]];
                    if (cn > vnext) { vnext = cn; vi = j; }
                }
                if (vnext < next_use[i]) {
                    // Bypass: newcomer is used later than every resident key.
                    continue;
                }
                int victim = opt_keys[vi];
                L.in_cache[victim] = 0;
                opt_keys[vi] = opt_keys[n_cached - 1];
                n_cached--;
            }
            L.in_cache[k] = 1;
            cached_next[k] = next_use[i];
            opt_keys[n_cached++] = k;
        }
        free(next_use);
        return st;
    }

    for (int tok = 0; tok < N_TOKENS; ++tok) {
        for (int l = 0; l < N_LAYERS; ++l) {
            const uint16_t *batch = tr->keys + ((size_t)tok * N_LAYERS + l) * TOPK;
            // Advance the layer-cycle clock once per layer visit.
            if (l < at) sweep++;
            at = l;

            // Touch use rates for all routed experts in this layer.
            if (pol == POL_CYCLE || pol == POL_LFU) {
                for (int j = 0; j < TOPK; ++j) {
                    int k = batch[j];
                    double p;
                    if (rate_sweep[k] < 0) {
                        p = p0;
                    } else {
                        int d = sweep - rate_sweep[k];
                        if (d < 0) d = 0;
                        if (d > 1023) d = 1023;
                        p = rate[k] * lam_pow[d];
                    }
                    if (p < 1e-4) p = 1e-4;
                    rate[k] = p * lam + (1.0 - lam);
                    rate_sweep[k] = sweep;
                }
            }

            tag++;
            for (int j = 0; j < TOPK; ++j) {
                int k = batch[j];
                protect_tag[k] = tag;
                if (L.in_cache[k]) st.hits += 1.0;
                else st.misses += 1.0;
            }

            // Load misses; all keys in this layer's batch stay protected.
            for (int j = 0; j < TOPK; ++j) {
                int k = batch[j];
                if (L.in_cache[k]) continue;
                if (L.count >= cap) {
                    int victim = -1;
                    if (pol == POL_FIFO || pol == POL_LRU) {
                        for (int c = L.head; c >= 0; c = L.next[c]) {
                            if (protect_tag[c] != tag) { victim = c; break; }
                        }
                    } else if (pol == POL_LFU) {
                        double best = 1e300;
                        for (int c = L.head; c >= 0; c = L.next[c]) {
                            if (protect_tag[c] == tag) continue;
                            double p;
                            if (rate_sweep[c] < 0) p = p0;
                            else {
                                int d = sweep - rate_sweep[c];
                                if (d < 0) d = 0;
                                if (d > 1023) d = 1023;
                                p = rate[c] * lam_pow[d];
                            }
                            if (p < 1e-4) p = 1e-4;
                            if (p < best) { best = p; victim = c; }
                        }
                    } else { // POL_CYCLE: evict max expected next use
                        double best = -1.0;
                        for (int c = L.head; c >= 0; c = L.next[c]) {
                            if (protect_tag[c] == tag) continue;
                            int cl = c / N_EXPERTS;
                            int dist = (cl - at) % N_LAYERS;
                            if (dist <= 0) dist += N_LAYERS;
                            double p;
                            if (rate_sweep[c] < 0) p = p0;
                            else {
                                int d = sweep - rate_sweep[c];
                                if (d < 0) d = 0;
                                if (d > 1023) d = 1023;
                                p = rate[c] * lam_pow[d];
                            }
                            if (p < 1e-4) p = 1e-4;
                            double score = (double)dist + (double)N_LAYERS * (1.0 - p) / p;
                            if (score > best) { best = score; victim = c; }
                        }
                    }
                    if (victim < 0) {
                        // All residents are in the current batch; fall back to oldest.
                        victim = L.head;
                    }
                    list_remove(&L, victim);
                }
                list_push_tail(&L, k);
            }

            // DeepInfer _pin() moves all routed keys to the LRU end after loads.
            if (pol != POL_FIFO) {
                for (int j = 0; j < TOPK; ++j)
                    list_move_tail(&L, batch[j]);
            }
        }
    }
    return st;
}

// ---- Metal slab compute ----
typedef struct {
    uint32_t n_routed;
    uint32_t slot_bytes;
    uint32_t rows;
    uint32_t k;
} SlabParams;

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_pipe;

static int compile_shader(NSString *src) {
    NSError *e = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:opts error:&e];
    if (!lib) {
        fprintf(stderr, "moe_slab_bench: compile shader: %s\n",
                e ? e.localizedDescription.UTF8String : "failed");
        return 1;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"moe_slab_gemv"];
    if (!fn) {
        fprintf(stderr, "moe_slab_bench: missing kernel moe_slab_gemv\n");
        return 1;
    }
    g_pipe = [g_dev newComputePipelineStateWithFunction:fn error:&e];
    if (!g_pipe) {
        fprintf(stderr, "moe_slab_bench: pipeline: %s\n",
                e ? e.localizedDescription.UTF8String : "failed");
        return 1;
    }
    return 0;
}

static void fill_slab(int8_t *p, size_t bytes) {
    // Pattern period 15; fill first expert then replicate.
    for (size_t i = 0; i < EXPERT_BYTES; ++i)
        p[i] = (int8_t)(((i * 37 + 11) % 15) - 7);
    for (size_t off = EXPERT_BYTES; off < bytes; off += EXPERT_BYTES) {
        size_t n = bytes - off;
        if (n > EXPERT_BYTES) n = EXPERT_BYTES;
        memcpy(p + off, p, n);
    }
}

static void fill_act(int8_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        p[i] = (int8_t)(((i * 53 + 7) % 15) - 7);
}

static int run_metal_slab(id<MTLBuffer> slab, id<MTLBuffer> act,
                          id<MTLBuffer> slot_ids, id<MTLBuffer> out,
                          uint32_t n_routed) {
    SlabParams params;
    params.n_routed = n_routed;
    params.slot_bytes = EXPERT_BYTES;
    params.rows = SLAB_ROWS;
    params.k = SLAB_K;

    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:g_pipe];
    [enc setBuffer:slab offset:0 atIndex:0];
    [enc setBuffer:act offset:0 atIndex:1];
    [enc setBuffer:slot_ids offset:0 atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n_routed, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(SLAB_TG_THREADS, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "moe_slab_bench: Metal command buffer failed\n");
        return 1;
    }
    return 0;
}

static int bench_metal_slab(id<MTLBuffer> slab, id<MTLBuffer> act,
                            double *out_bw_gbs, double *out_expert_us) {
    const int8_t *slab_ptr = (const int8_t *)slab.contents;
    const int8_t *act_ptr = (const int8_t *)act.contents;

    // Correctness check on 4 routed experts against a host int8 dot product.
    uint32_t check_slots[4] = {0, 1, 2, 3};
    id<MTLBuffer> chk_ids = [g_dev newBufferWithBytes:check_slots
                                               length:sizeof(check_slots)
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> chk_out = [g_dev newBufferWithLength:(4 * SLAB_ROWS * sizeof(int32_t))
                                               options:MTLResourceStorageModeShared];
    if (run_metal_slab(slab, act, chk_ids, chk_out, 4)) return 1;
    const int32_t *gpu_out = (const int32_t *)chk_out.contents;
    int max_err = 0;
    for (uint32_t e = 0; e < 4; ++e) {
        const int8_t *base = slab_ptr + (size_t)check_slots[e] * EXPERT_BYTES;
        for (uint32_t r = 0; r < SLAB_ROWS; ++r) {
            const int8_t *w = base + (size_t)r * SLAB_K;
            int32_t acc = 0;
            for (uint32_t i = 0; i < SLAB_K; ++i)
                acc += (int32_t)w[i] * (int32_t)act_ptr[i];
            int32_t diff = acc - gpu_out[(size_t)e * SLAB_ROWS + r];
            if (diff < 0) diff = -diff;
            if (diff > max_err) max_err = diff;
        }
    }
    printf("Metal slab kernel parity: 4 experts x %u rows x %u int8, max_abs_err=%d\n",
           (unsigned)SLAB_ROWS, (unsigned)SLAB_K, max_err);
    if (max_err != 0) {
        fprintf(stderr, "moe_slab_bench: slab kernel parity failed\n");
        return 1;
    }

    // Throughput: BENCH_TOKENS tokens x (N_LAYERS * TOPK) routed experts.
    uint32_t n_routed = (uint32_t)(BENCH_TOKENS * N_LAYERS * TOPK);
    uint32_t *ids = (uint32_t *)malloc((size_t)n_routed * sizeof(uint32_t));
    if (!ids) exit(1);
    Rng rng = {0xa4093822299f31d0ULL};
    for (uint32_t i = 0; i < n_routed; ++i)
        ids[i] = rng32(&rng) % SLAB_SLOTS;
    id<MTLBuffer> bench_ids = [g_dev newBufferWithBytes:ids
                                                 length:(size_t)n_routed * sizeof(uint32_t)
                                                options:MTLResourceStorageModeShared];
    id<MTLBuffer> bench_out = [g_dev newBufferWithLength:(size_t)n_routed * SLAB_ROWS * sizeof(int32_t)
                                                 options:MTLResourceStorageModeShared];
    free(ids);

    double times[3];
    for (int rep = 0; rep < 3; ++rep) {
        double t0 = now_sec();
        if (run_metal_slab(slab, act, bench_ids, bench_out, n_routed)) return 1;
        times[rep] = now_sec() - t0;
    }
    double med = median3(times[0], times[1], times[2]);
    double bytes = (double)n_routed * (double)EXPERT_BYTES;
    double bw = bytes / med / 1e9;
    double expert_us = med / (double)n_routed * 1e6;
    printf("Metal slab compute: %u tokens, %u routed experts, %.3f s median, "
           "%.1f GB/s, %.1f us/routed-expert\n",
           BENCH_TOKENS, n_routed, med, bw, expert_us);
    *out_bw_gbs = bw;
    *out_expert_us = expert_us;
    return 0;
}

// ---- page-aligned file -> Metal buffer streaming ----
static ssize_t pread_full(int fd, void *buf, size_t n, off_t off) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, (char *)buf + done, n - done, off + (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        done += (size_t)r;
    }
    return (ssize_t)done;
}

static int bench_stream(id<MTLBuffer> slab, double *out_seq16k_gbs) {
    char path[PATH_MAX];
    const char *tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = "/tmp";
    snprintf(path, sizeof(path), "%s/vein-moe-slab.XXXXXX", tmp);
    int fd = mkstemp(path);
    if (fd < 0) {
        fprintf(stderr, "moe_slab_bench: mkstemp: %s\n", strerror(errno));
        return 1;
    }

    // Write a deterministic 128 MiB file once.
    size_t chunk = 1u << 20;
    char *wbuf = NULL;
    if (posix_memalign((void **)&wbuf, 16384, chunk) != 0 || !wbuf) {
        close(fd); unlink(path);
        fprintf(stderr, "moe_slab_bench: aligned alloc failed\n");
        return 1;
    }
    for (size_t i = 0; i < chunk; ++i) wbuf[i] = (char)((i * 29 + 3) & 0xff);
    for (size_t off = 0; off < STREAM_FILE_BYTES; off += chunk) {
        size_t left = chunk;
        size_t done = 0;
        while (left) {
            ssize_t w = write(fd, wbuf + done, left);
            if (w < 0) {
                if (errno == EINTR) continue;
                close(fd); unlink(path); free(wbuf);
                fprintf(stderr, "moe_slab_bench: write temp: %s\n", strerror(errno));
                return 1;
            }
            done += (size_t)w;
            left -= (size_t)w;
        }
    }
    fsync(fd);
    if (fcntl(fd, F_NOCACHE, 1) != 0) {
        fprintf(stderr, "moe_slab_bench: F_NOCACHE: %s\n", strerror(errno));
    }
    free(wbuf);

    char *slab_ptr = (char *)slab.contents;
    printf("\nSlab stream benchmark: %u MiB temp file (%s), F_NOCACHE, "
           "slab align=%zu bytes\n",
           (unsigned)(STREAM_FILE_BYTES >> 20), path,
           (size_t)((uintptr_t)slab_ptr & (uintptr_t)0x3fff));
    printf("%-32s %8s %10s %10s\n", "path", "chunk", "median_ms", "GB/s");

    // Mode 1/2: sequential direct pread into shared MTLBuffer, 4K and 16K.
    size_t chunks[2] = {4096, 16384};
    for (int ci = 0; ci < 2; ++ci) {
        size_t cs = chunks[ci];
        double times[3];
        for (int rep = 0; rep < 3; ++rep) {
            double t0 = now_sec();
            for (size_t off = 0; off < STREAM_FILE_BYTES; off += cs) {
                size_t dst_off = off % SLAB_BYTES;
                if (pread_full(fd, slab_ptr + dst_off, cs, (off_t)off) != (ssize_t)cs) {
                    close(fd); unlink(path);
                    fprintf(stderr, "moe_slab_bench: pread short read\n");
                    return 1;
                }
            }
            times[rep] = now_sec() - t0;
        }
        double med = median3(times[0], times[1], times[2]);
        double gbs = (double)STREAM_FILE_BYTES / med / 1e9;
        printf("file->MTLBuffer direct          %6zu KiB %10.3f %10.2f\n",
               cs >> 10, med * 1e3, gbs);
        if (cs == 16384) *out_seq16k_gbs = gbs;
    }

    // Mode 3: 16K pread into aligned bounce buffer + memcpy into slab.
    {
        size_t cs = 16384;
        char *bounce = NULL;
        if (posix_memalign((void **)&bounce, 16384, cs) != 0 || !bounce) {
            close(fd); unlink(path);
            fprintf(stderr, "moe_slab_bench: bounce alloc failed\n");
            return 1;
        }
        double times[3];
        for (int rep = 0; rep < 3; ++rep) {
            double t0 = now_sec();
            for (size_t off = 0; off < STREAM_FILE_BYTES; off += cs) {
                if (pread_full(fd, bounce, cs, (off_t)off) != (ssize_t)cs) {
                    free(bounce); close(fd); unlink(path);
                    fprintf(stderr, "moe_slab_bench: pread short read\n");
                    return 1;
                }
                memcpy(slab_ptr + (off % SLAB_BYTES), bounce, cs);
            }
            times[rep] = now_sec() - t0;
        }
        double med = median3(times[0], times[1], times[2]);
        double gbs = (double)STREAM_FILE_BYTES / med / 1e9;
        printf("file->bounce->MTLBuffer memcpy  %6zu KiB %10.3f %10.2f\n",
               cs >> 10, med * 1e3, gbs);
        free(bounce);
    }

    // Mode 4: random 1 MiB expert records direct into slab slots.
    {
        enum { N_EXP = STREAM_FILE_BYTES / EXPERT_BYTES };
        int perm[N_EXP];
        for (int i = 0; i < N_EXP; ++i) perm[i] = i;
        Rng rng = {0x082efa98ec4e6c89ULL};
        shuffle_int(perm, N_EXP, &rng);
        double times[3];
        for (int rep = 0; rep < 3; ++rep) {
            double t0 = now_sec();
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i < N_EXP; ++i) {
                    int e = perm[(i + pass * 17) % N_EXP];
                    size_t dst_off = ((size_t)(i % SLAB_SLOTS)) * EXPERT_BYTES;
                    if (pread_full(fd, slab_ptr + dst_off, EXPERT_BYTES,
                                   (off_t)e * (off_t)EXPERT_BYTES) != (ssize_t)EXPERT_BYTES) {
                        close(fd); unlink(path);
                        fprintf(stderr, "moe_slab_bench: pread short read\n");
                        return 1;
                    }
                }
            }
            times[rep] = now_sec() - t0;
        }
        double med = median3(times[0], times[1], times[2]);
        double bytes = 2.0 * (double)STREAM_FILE_BYTES;
        double gbs = bytes / med / 1e9;
        printf("file->MTLBuffer random 1MiB    %6d KiB %10.3f %10.2f\n",
               1024, med * 1e3, gbs);
    }

    // Mode 5: memory-backed ring -> MTLBuffer memcpy (no file I/O).
    {
        size_t cs = 16384;
        char *src = NULL;
        if (posix_memalign((void **)&src, 16384, STREAM_FILE_BYTES) != 0 || !src) {
            close(fd); unlink(path);
            fprintf(stderr, "moe_slab_bench: ring alloc failed\n");
            return 1;
        }
        for (size_t i = 0; i < STREAM_FILE_BYTES; ++i) src[i] = (char)((i * 31 + 5) & 0xff);
        double times[3];
        for (int rep = 0; rep < 3; ++rep) {
            double t0 = now_sec();
            for (size_t off = 0; off < STREAM_FILE_BYTES; off += cs) {
                memcpy(slab_ptr + (off % SLAB_BYTES), src + off, cs);
            }
            times[rep] = now_sec() - t0;
        }
        double med = median3(times[0], times[1], times[2]);
        double gbs = (double)STREAM_FILE_BYTES / med / 1e9;
        printf("memory ring->MTLBuffer memcpy  %6zu KiB %10.3f %10.2f\n",
               cs >> 10, med * 1e3, gbs);
        free(src);
    }

    close(fd);
    unlink(path);
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        int quick = 0;
        NSString *shader_path = @"shaders/mac/moe_slab_proto.metal";
        for (int i = 1; i < argc; ++i) {
            if (strcmp(argv[i], "--quick") == 0) quick = 1;
            else shader_path = [NSString stringWithUTF8String:argv[i]];
        }
        (void)quick;

        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) {
            fprintf(stderr, "moe_slab_bench: no Metal device\n");
            return 1;
        }
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) {
            fprintf(stderr, "moe_slab_bench: no Metal command queue\n");
            return 1;
        }
        printf("device: %s | run under flock -x /tmp/vein-gpu.lock\n",
               g_dev.name.UTF8String);

        NSError *e = nil;
        NSString *src = [NSString stringWithContentsOfFile:shader_path
                                                   encoding:NSUTF8StringEncoding
                                                      error:&e];
        if (!src) {
            fprintf(stderr, "moe_slab_bench: read %s: %s\n",
                    shader_path.UTF8String,
                    e ? e.localizedDescription.UTF8String : "failed");
            return 1;
        }
        if (compile_shader(src)) return 1;
        if (g_pipe.maxTotalThreadsPerThreadgroup < SLAB_TG_THREADS) {
            fprintf(stderr, "moe_slab_bench: threadgroup size %d unsupported\n",
                    SLAB_TG_THREADS);
            return 1;
        }

        id<MTLBuffer> slab = [g_dev newBufferWithLength:SLAB_BYTES
                                                options:MTLResourceStorageModeShared];
        if (!slab || !slab.contents) {
            fprintf(stderr, "moe_slab_bench: slab buffer allocation failed\n");
            return 1;
        }
        fill_slab((int8_t *)slab.contents, SLAB_BYTES);

        id<MTLBuffer> act = [g_dev newBufferWithLength:SLAB_K
                                               options:MTLResourceStorageModeShared];
        if (!act) return 1;
        fill_act((int8_t *)act.contents, SLAB_K);

        double slab_bw = 0.0, slab_expert_us = 0.0;
        if (bench_metal_slab(slab, act, &slab_bw, &slab_expert_us)) return 1;

        double stream_bw = 0.0;
        if (bench_stream(slab, &stream_bw)) return 1;

        // ---- policy simulation ----
        Trace traces[3];
        for (int i = 0; i < 3; ++i) traces[i] = make_trace(i);

        int caps[3] = {192, 256, 384}; // MiB == slots (1 MiB/expert)
        SimStats stats[3][3][N_POLICIES];
        for (int ti = 0; ti < 3; ++ti) {
            for (int ci = 0; ci < 3; ++ci) {
                for (int pi = 0; pi < N_POLICIES; ++pi) {
                    stats[ti][ci][pi] =
                        simulate_policy(&traces[ti], (Policy)pi, caps[ci]);
                }
            }
        }

        double hit_us = slab_expert_us;
        double miss_us = hit_us + ((double)EXPERT_BYTES / (stream_bw * 1e9)) * 1e6;
        printf("\nPolicy simulation: %d layers x %d experts, top-k %d, 1 MiB/expert "
               "(model %.0f MiB), %d tokens\n",
               N_LAYERS, N_EXPERTS, TOPK,
               (double)N_LAYERS * N_EXPERTS, N_TOKENS);
        printf("cycle: E = dist + N*(1-p)/p, half-life %.1f sweeps, p0=%.5f; "
               "latency model: hit %.1f us, miss %.1f us (slab %.1f GB/s, stream %.2f GB/s)\n",
               CYCLE_HALF_LIFE, (double)TOPK / N_EXPERTS,
               hit_us, miss_us, slab_bw, stream_bw);
        printf("%-12s %7s %-10s %7s %11s %10s %9s %9s\n",
               "trace", "cap_MiB", "policy", "hit%", "stream_MiB",
               "avg_us", "tok_ms", "eff_GB/s");

        for (int ti = 0; ti < 3; ++ti) {
            for (int ci = 0; ci < 3; ++ci) {
                for (int pi = 0; pi < N_POLICIES; ++pi) {
                    SimStats s = stats[ti][ci][pi];
                    double total = s.hits + s.misses;
                    double hr = s.hits / total;
                    double avg_us = hr * hit_us + (1.0 - hr) * miss_us;
                    double tok_ms = avg_us * (double)(N_LAYERS * TOPK) / 1000.0;
                    double eff_gbs = (double)EXPERT_BYTES / (avg_us * 1e-6) / 1e9;
                    printf("%-12s %7d %-10s %6.2f %11.0f %10.1f %9.2f %9.2f\n",
                           traces[ti].name, caps[ci], policy_name((Policy)pi),
                           hr * 100.0, s.misses * (double)(EXPERT_BYTES >> 20),
                           avg_us, tok_ms, eff_gbs);
                }
                printf("\n");
            }
        }

        // Compact cycle-vs-LRU summary.
        printf("cycle vs LRU summary:\n");
        for (int ti = 0; ti < 3; ++ti) {
            for (int ci = 0; ci < 3; ++ci) {
                SimStats lru = stats[ti][ci][POL_LRU];
                SimStats cyc = stats[ti][ci][POL_CYCLE];
                SimStats fifo = stats[ti][ci][POL_FIFO];
                double total = lru.hits + lru.misses;
                double dhr = (cyc.hits - lru.hits) / total * 100.0;
                double dbytes = lru.misses > 0.0
                    ? (cyc.misses - lru.misses) / lru.misses * 100.0 : 0.0;
                printf("  %-12s %3d MiB: cycle-LRU hit %+6.2f pp, stream bytes %+6.1f%% "
                       "(FIFO hit %.2f%%, LRU hit %.2f%%, cycle hit %.2f%%)\n",
                       traces[ti].name, caps[ci], dhr, dbytes,
                       fifo.hits / total * 100.0,
                       lru.hits / total * 100.0,
                       cyc.hits / total * 100.0);
            }
        }

        for (int i = 0; i < 3; ++i) free(traces[i].keys);
    }
    return 0;
}
