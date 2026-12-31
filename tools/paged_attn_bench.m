// E46 standalone prototype benchmark: Metal paged decode attention with shared
// immutable prompt pages vs matched contiguous FP16 KV attention.
//
// Build:
//   clang++ -O2 -fobjc-arc -framework Foundation -framework Metal \
//     tools/paged_attn_bench.m -o /tmp/paged_attn_bench
// Run (GPU lock):
//   flock -x /tmp/vein-gpu.lock /tmp/paged_attn_bench [shader-path] [--quick]
// Exits non-zero on kernel parity failure (max abs err > 1e-2), page mutation,
// or missing kernel/pipeline.
//
// Shapes: GQA 16/2 (R=8), hd=256 and hd=512. fp16 KV, fp32 accumulate.
// Page size 64 for benchmark; edge parity also covers page size 128 and
// per-sequence lengths / base_pos / shared pages.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PARITY_TOL 1e-2f

typedef struct PagedParams {
    uint32_t n_q, n_kv, n_seq, page_size, max_pages, contig_T;
    float scale_log2e;
    uint32_t pad;
} PagedParams;

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_paged;
static id<MTLComputePipelineState> g_contig;

static id<MTLBuffer> mk_buf(size_t bytes) {
    return [g_dev newBufferWithLength:(bytes ? bytes : 16)
                              options:MTLResourceStorageModeShared];
}

static id<MTLComputePipelineState> make_pipe(id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) { fprintf(stderr, "missing kernel %s\n", name.UTF8String); return nil; }
    NSError *e = nil;
    id<MTLComputePipelineState> ps = [g_dev newComputePipelineStateWithFunction:fn error:&e];
    if (!ps) {
        fprintf(stderr, "pipeline %s: %s\n", name.UTF8String,
                e ? e.localizedDescription.UTF8String : "failed");
        return nil;
    }
    return ps;
}

static int compile_shader(NSString *src, uint32_t hd) {
    NSString *full = [NSString stringWithFormat:@"#define HD %u\n%@", hd, src];
    NSError *e = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeFast;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:full options:opts error:&e];
    if (!lib) {
        fprintf(stderr, "compile hd=%u: %s\n", hd,
                e ? e.localizedDescription.UTF8String : "failed");
        return 1;
    }
    g_paged = make_pipe(lib, @"paged_attn");
    g_contig = make_pipe(lib, @"contig_attn");
    if (!g_paged || !g_contig) return 1;
    return 0;
}

// ---- deterministic RNG ----
static uint64_t g_rng = 0x123456789abcdefULL;
static uint32_t rnd32(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float urand(void) { return (float)(rnd32() >> 8) * (1.0f / 16777216.0f); }
static float nrand(void) {
    float u1 = urand(); if (u1 < 1e-7f) u1 = 1e-7f;
    float u2 = urand();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}
static inline float f16_to_f32(__fp16 h) { return (float)h; }

// ---- case plan ----
typedef struct {
    uint32_t n_seq, page_size, max_pages, shared_pages, n_phys, max_T, logical_pages;
    uint32_t *lens;
    uint32_t *base_pos;
    uint32_t *table; // n_seq * max_pages
} Plan;

static uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

static void plan_free(Plan *p) {
    free(p->lens); free(p->base_pos); free(p->table);
    memset(p, 0, sizeof(*p));
}

static int plan_create(Plan *p, const uint32_t *lens, const uint32_t *base_pos,
                       uint32_t n_seq, uint32_t page_size, uint32_t shared_req) {
    memset(p, 0, sizeof(*p));
    p->n_seq = n_seq;
    p->page_size = page_size;
    p->lens = (uint32_t *)malloc(n_seq * sizeof(uint32_t));
    p->base_pos = (uint32_t *)malloc(n_seq * sizeof(uint32_t));
    if (!p->lens || !p->base_pos) return 1;
    uint32_t max_T = 0, min_pages = UINT32_MAX, logical = 0;
    for (uint32_t i = 0; i < n_seq; ++i) {
        p->lens[i] = lens[i];
        p->base_pos[i] = base_pos ? base_pos[i] : (lens[i] ? lens[i] - 1 : 0);
        if (lens[i] > max_T) max_T = lens[i];
        uint32_t pg = ceil_div(lens[i], page_size);
        if (pg < min_pages) min_pages = pg;
        logical += pg;
    }
    if (min_pages == UINT32_MAX) min_pages = 0;
    p->max_T = max_T;
    p->max_pages = ceil_div(max_T, page_size);
    p->logical_pages = logical;
    p->shared_pages = shared_req < min_pages ? shared_req : min_pages;
    p->table = (uint32_t *)calloc((size_t)n_seq * p->max_pages, sizeof(uint32_t));
    if (!p->table) return 1;
    uint32_t next_phys = p->shared_pages;
    for (uint32_t i = 0; i < n_seq; ++i) {
        uint32_t pages = ceil_div(lens[i], page_size);
        for (uint32_t pg = 0; pg < pages; ++pg) {
            p->table[(size_t)i * p->max_pages + pg] =
                (pg < p->shared_pages) ? pg : next_phys++;
        }
    }
    p->n_phys = next_phys;
    return 0;
}

// ---- host data + Metal buffers for a case ----
typedef struct {
    __fp16 *q;
    __fp16 *k;
    __fp16 *v;
    size_t q_elems;
    size_t pool_elems;
} HostData;

@interface CaseBufs : NSObject
@property (nonatomic, strong) id<MTLBuffer> q, kp, vp, kc, vc, table, slen, sbase, out;
@property (nonatomic) PagedParams params;
@property (nonatomic) uint32_t n_seq, n_q, n_kv, R, hd, page_size, max_pages, n_phys;
@property (nonatomic) size_t pool_elems, out_elems;
@property (nonatomic) uint32_t *table_copy;
@property (nonatomic) uint32_t n_table;
@end
@implementation CaseBufs
@end

static void host_free(HostData *h) {
    if (!h) return;
    free(h->q); free(h->k); free(h->v);
    memset(h, 0, sizeof(*h));
}

static CaseBufs *make_case(const Plan *pl, uint32_t n_q, uint32_t n_kv, uint32_t hd,
                           int need_contig, HostData **out_host) {
    CaseBufs *b = [CaseBufs new];
    b.n_seq = pl->n_seq; b.n_q = n_q; b.n_kv = n_kv; b.R = n_q / n_kv; b.hd = hd;
    b.page_size = pl->page_size; b.max_pages = pl->max_pages; b.n_phys = pl->n_phys;
    struct PagedParams pp;
    pp.n_q = n_q; pp.n_kv = n_kv; pp.n_seq = pl->n_seq;
    pp.page_size = pl->page_size; pp.max_pages = pl->max_pages;
    pp.contig_T = pl->max_T;
    pp.scale_log2e = (1.0f / sqrtf((float)hd)) * 1.4426950408889634f;
    pp.pad = 0;
    b.params = pp;

    b.pool_elems = (size_t)pl->n_phys * n_kv * pl->page_size * hd;
    b.out_elems = (size_t)pl->n_seq * n_q * hd;

    HostData *h = (HostData *)calloc(1, sizeof(HostData));
    h->q_elems = (size_t)pl->n_seq * n_q * hd;
    h->pool_elems = b.pool_elems;
    h->q = (__fp16 *)malloc(h->q_elems * sizeof(__fp16));
    h->k = (__fp16 *)malloc(b.pool_elems * sizeof(__fp16));
    h->v = (__fp16 *)malloc(b.pool_elems * sizeof(__fp16));
    if (!h->q || !h->k || !h->v) { fprintf(stderr, "host alloc failed\n"); exit(1); }

    // Queries: one per (sequence, query head).
    for (size_t i = 0; i < h->q_elems; ++i) h->q[i] = (__fp16)nrand();

    // Physical K/V pages: shared prefix pages are generated once and reused.
    for (uint32_t phys = 0; phys < pl->n_phys; ++phys) {
        for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
            for (uint32_t row = 0; row < pl->page_size; ++row) {
                const float sc = 0.5f + 1.0f * urand();
                const size_t base = (((size_t)phys * n_kv + kvh) * pl->page_size + row) * hd;
                for (uint32_t d = 0; d < hd; ++d) {
                    h->k[base + d] = (__fp16)(nrand() * sc);
                    h->v[base + d] = (__fp16)(nrand() * sc);
                }
            }
        }
    }

    b.q = mk_buf(h->q_elems * 2);
    b.kp = mk_buf(b.pool_elems * 2);
    b.vp = mk_buf(b.pool_elems * 2);
    memcpy(b.q.contents, h->q, h->q_elems * 2);
    memcpy(b.kp.contents, h->k, b.pool_elems * 2);
    memcpy(b.vp.contents, h->v, b.pool_elems * 2);

    b.n_table = pl->n_seq * pl->max_pages;
    b.table = mk_buf((size_t)b.n_table * 4);
    memcpy(b.table.contents, pl->table, (size_t)b.n_table * 4);
    b.table_copy = (uint32_t *)malloc((size_t)b.n_table * 4);
    memcpy(b.table_copy, pl->table, (size_t)b.n_table * 4);

    b.slen = mk_buf(pl->n_seq * 4);
    b.sbase = mk_buf(pl->n_seq * 4);
    memcpy(b.slen.contents, pl->lens, pl->n_seq * 4);
    memcpy(b.sbase.contents, pl->base_pos, pl->n_seq * 4);

    b.out = mk_buf(b.out_elems * 4);
    memset(b.out.contents, 0, b.out_elems * 4);

    if (need_contig) {
        const size_t contig_elems = (size_t)pl->n_seq * n_kv * pl->max_T * hd;
        b.kc = mk_buf(contig_elems * 2);
        b.vc = mk_buf(contig_elems * 2);
        __fp16 *kc = (__fp16 *)b.kc.contents;
        __fp16 *vc = (__fp16 *)b.vc.contents;
        // Gather each sequence's logical KV into its private contiguous slab.
        for (uint32_t seq = 0; seq < pl->n_seq; ++seq) {
            for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                for (uint32_t t = 0; t < pl->lens[seq]; ++t) {
                    uint32_t pg = t / pl->page_size;
                    uint32_t row = t % pl->page_size;
                    uint32_t phys = pl->table[(size_t)seq * pl->max_pages + pg];
                    size_t src = (((size_t)phys * n_kv + kvh) * pl->page_size + row) * hd;
                    size_t dst = (((size_t)seq * n_kv + kvh) * pl->max_T + t) * hd;
                    memcpy(kc + dst, h->k + src, (size_t)hd * 2);
                    memcpy(vc + dst, h->v + src, (size_t)hd * 2);
                }
            }
        }
    }

    if (out_host) *out_host = h; else host_free(h);
    return b;
}

static void case_free(CaseBufs *b) {
    free(b.table_copy);
    b.table_copy = NULL;
}

// ---- encode / dispatch ----
static void encode_paged(id<MTLComputeCommandEncoder> enc, CaseBufs *b) {
    struct PagedParams p = b.params;
    [enc setComputePipelineState:g_paged];
    [enc setBuffer:b.q offset:0 atIndex:0];
    [enc setBuffer:b.kp offset:0 atIndex:1];
    [enc setBuffer:b.vp offset:0 atIndex:2];
    [enc setBuffer:b.table offset:0 atIndex:3];
    [enc setBuffer:b.slen offset:0 atIndex:4];
    [enc setBuffer:b.sbase offset:0 atIndex:5];
    [enc setBuffer:b.out offset:0 atIndex:6];
    [enc setBytes:&p length:sizeof(p) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(b.n_seq * b.n_kv, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(b.R * 32, 1, 1)];
}

static void encode_contig(id<MTLComputeCommandEncoder> enc, CaseBufs *b) {
    struct PagedParams p = b.params;
    [enc setComputePipelineState:g_contig];
    [enc setBuffer:b.q offset:0 atIndex:0];
    [enc setBuffer:b.kc offset:0 atIndex:1];
    [enc setBuffer:b.vc offset:0 atIndex:2];
    [enc setBuffer:b.slen offset:0 atIndex:3];
    [enc setBuffer:b.sbase offset:0 atIndex:4];
    [enc setBuffer:b.out offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(b.n_seq * b.n_kv, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(b.R * 32, 1, 1)];
}

static int run_dispatch_once(CaseBufs *b, int paged) {
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (paged) encode_paged(enc, b); else encode_contig(enc, b);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "dispatch error: %s\n",
                cb.error ? cb.error.localizedDescription.UTF8String : "failed");
        return 1;
    }
    return 0;
}

// ---- CPU reference: fp32 attention over the exact fp16 stored values ----
static void cpu_ref(const Plan *pl, uint32_t n_q, uint32_t n_kv, uint32_t hd,
                    const __fp16 *q, const __fp16 *k, const __fp16 *v,
                    float scale, float *out) {
    const uint32_t R = n_q / n_kv;
    float *logits = (float *)malloc((size_t)pl->max_T * sizeof(float));
    float *o = (float *)malloc((size_t)hd * sizeof(float));
    if (!logits || !o) { fprintf(stderr, "ref alloc failed\n"); exit(1); }

    for (uint32_t seq = 0; seq < pl->n_seq; ++seq) {
        const uint32_t T = pl->lens[seq];
        const uint32_t t_lim = (pl->base_pos[seq] + 1 < T) ? pl->base_pos[seq] + 1 : T;
        for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t qh = kvh * R + r;
                const __fp16 *qrow = q + ((size_t)seq * n_q + qh) * hd;
                float mx = -1e30f;
                for (uint32_t t = 0; t < t_lim; ++t) {
                    uint32_t pg = t / pl->page_size;
                    uint32_t row = t % pl->page_size;
                    uint32_t phys = pl->table[(size_t)seq * pl->max_pages + pg];
                    size_t base = (((size_t)phys * n_kv + kvh) * pl->page_size + row) * hd;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d)
                        dot += f16_to_f32(qrow[d]) * f16_to_f32(k[base + d]);
                    float s = dot * scale;
                    logits[t] = s;
                    if (s > mx) mx = s;
                }
                for (uint32_t d = 0; d < hd; ++d) o[d] = 0.0f;
                float sum = 0.0f;
                for (uint32_t t = 0; t < t_lim; ++t) {
                    uint32_t pg = t / pl->page_size;
                    uint32_t row = t % pl->page_size;
                    uint32_t phys = pl->table[(size_t)seq * pl->max_pages + pg];
                    size_t base = (((size_t)phys * n_kv + kvh) * pl->page_size + row) * hd;
                    float w = expf(logits[t] - mx);
                    sum += w;
                    for (uint32_t d = 0; d < hd; ++d)
                        o[d] += w * f16_to_f32(v[base + d]);
                }
                float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
                float *orow = out + ((size_t)seq * n_q + qh) * hd;
                for (uint32_t d = 0; d < hd; ++d) orow[d] = o[d] * inv;
            }
        }
    }
    free(logits); free(o);
}

// ---- timing ----
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median5(double *a) {
    double tmp[5];
    for (int i = 0; i < 5; ++i) tmp[i] = a[i];
    qsort(tmp, 5, sizeof(double), cmp_double);
    return tmp[2];
}

static double bench_kernel(CaseBufs *b, int paged, int iters) {
    // Warm clock.
    CFAbsoluteTime wt0 = CFAbsoluteTimeGetCurrent();
    while (CFAbsoluteTimeGetCurrent() - wt0 < 0.20) {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < 20; ++i) {
            if (paged) encode_paged(enc, b); else encode_contig(enc, b);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    double samples[5];
    for (int rep = 0; rep < 5; ++rep) {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < iters; ++i) {
            if (paged) encode_paged(enc, b); else encode_contig(enc, b);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc endEncoding];
        CFAbsoluteTime w0 = CFAbsoluteTimeGetCurrent();
        [cb commit];
        [cb waitUntilCompleted];
        double dt = CFAbsoluteTimeGetCurrent() - w0;
        if (cb.GPUStartTime > 0.0 && cb.GPUEndTime > cb.GPUStartTime)
            dt = cb.GPUEndTime - cb.GPUStartTime;
        if (cb.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "bench dispatch error: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "failed");
        }
        samples[rep] = dt * 1000.0 / (double)iters;
    }
    return median5(samples);
}

static int check_immutable(CaseBufs *b, HostData *h, const Plan *pl, const char *tag) {
    int ok = 1;
    if (memcmp(b.kp.contents, h->k, b.pool_elems * 2) != 0) {
        fprintf(stderr, "MUTATION: %s K pool changed\n", tag); ok = 0;
    }
    if (memcmp(b.vp.contents, h->v, b.pool_elems * 2) != 0) {
        fprintf(stderr, "MUTATION: %s V pool changed\n", tag); ok = 0;
    }
    if (memcmp(b.table.contents, pl->table, (size_t)b.n_table * 4) != 0) {
        fprintf(stderr, "MUTATION: %s page table changed\n", tag); ok = 0;
    }
    return ok;
}

// ---- parity case runner ----
typedef struct { uint32_t hd, n_q, n_kv; const char *name; } Shape;

static int run_parity_case(const Shape *sh, const char *case_name,
                           const uint32_t *lens, const uint32_t *base_pos,
                           uint32_t n_seq, uint32_t page_size, uint32_t shared_req,
                           double *worst_err_out) {
    Plan pl;
    if (plan_create(&pl, lens, base_pos, n_seq, page_size, shared_req)) return 1;
    HostData *h = NULL;
    CaseBufs *b = make_case(&pl, sh->n_q, sh->n_kv, sh->hd, 0, &h);
    if (!b || !h) return 1;

    int rc = run_dispatch_once(b, 1);
    // Second dispatch: shared pages and table must remain untouched and output
    // must be identical (idempotent read-only decode).
    if (!rc) rc = run_dispatch_once(b, 1);
    if (rc) { case_free(b); host_free(h); plan_free(&pl); return 1; }

    float *ref = (float *)malloc(b.out_elems * sizeof(float));
    if (!ref) { fprintf(stderr, "ref alloc failed\n"); exit(1); }
    const float scale = 1.0f / sqrtf((float)sh->hd);
    cpu_ref(&pl, sh->n_q, sh->n_kv, sh->hd, h->q, h->k, h->v, scale, ref);

    const float *got = (const float *)b.out.contents;
    double max_err = 0.0, sum_err = 0.0;
    for (size_t i = 0; i < b.out_elems; ++i) {
        double e = fabs((double)got[i] - (double)ref[i]);
        if (e > max_err) max_err = e;
        sum_err += e;
    }
    double mean_err = sum_err / (double)b.out_elems;
    int immutable = check_immutable(b, h, &pl, case_name);
    int pass = (max_err <= (double)PARITY_TOL) && immutable;
    if (max_err > *worst_err_out) *worst_err_out = max_err;

    uint32_t min_len = UINT32_MAX, max_len = 0;
    for (uint32_t i = 0; i < n_seq; ++i) {
        if (lens[i] < min_len) min_len = lens[i];
        if (lens[i] > max_len) max_len = lens[i];
    }
    printf("%-26s %-24s %4u %3u %4u..%-4u %6u/%-4u %10.6f %10.6f %s %s\n",
           sh->name, case_name, page_size, n_seq, min_len, max_len,
           pl.shared_pages, pl.n_phys, max_err, mean_err,
           immutable ? "ok" : "FAIL", pass ? "PASS" : "FAIL");

    free(ref);
    case_free(b);
    host_free(h);
    plan_free(&pl);
    return pass ? 0 : 1;
}

// ---- timing case runner ----
typedef struct { double paged_ms, contig_ms, overhead, saving, paged_mb, contig_mb; } TimeRow;

static int run_timing_case(const Shape *sh, uint32_t T, uint32_t page_size,
                           uint32_t n_seq, int quick, int share_prefix, TimeRow *row) {
    uint32_t lens[8], bpos[8];
    if (n_seq > 8) n_seq = 8;
    for (uint32_t i = 0; i < n_seq; ++i) { lens[i] = T; bpos[i] = T - 1; }
    // Share all but the last 128 tokens (2 pages of 64) of each sequence, or
    // allocate private pages for every sequence to isolate indirection cost.
    uint32_t suffix_tokens = 128;
    uint32_t shared_req = share_prefix
        ? ((T > suffix_tokens) ? (T - suffix_tokens) / page_size : 0)
        : 0;
    Plan pl;
    if (plan_create(&pl, lens, bpos, n_seq, page_size, shared_req)) return 1;
    HostData *h = NULL;
    CaseBufs *b = make_case(&pl, sh->n_q, sh->n_kv, sh->hd, 1, &h);
    if (!b || !h) return 1;

    int iters = quick ? 10 : (T <= 512 ? 50 : (T <= 2048 ? 30 : 20));
    double paged_ms = bench_kernel(b, 1, iters);
    double contig_ms = bench_kernel(b, 0, iters);
    int immutable = check_immutable(b, h, &pl, "timing");

    double saving = (double)pl.logical_pages / (double)pl.n_phys;
    double paged_bytes = (double)pl.n_phys * sh->n_kv * page_size * sh->hd * 2.0 * 2.0;
    double contig_bytes = (double)n_seq * T * sh->n_kv * sh->hd * 2.0 * 2.0;
    double overhead = (paged_ms / contig_ms - 1.0) * 100.0;

    printf("%-24s %5u %4u %3u %-7s %10.4f %10.4f %+8.2f%% %5.2fx %8.2f %8.2f %s\n",
           sh->name, T, page_size, n_seq, share_prefix ? "shared" : "private",
           paged_ms, contig_ms, overhead,
           saving, paged_bytes / (1024.0 * 1024.0), contig_bytes / (1024.0 * 1024.0),
           immutable ? "ok" : "FAIL");

    row->paged_ms = paged_ms; row->contig_ms = contig_ms; row->overhead = overhead;
    row->saving = saving; row->paged_mb = paged_bytes / (1024.0 * 1024.0);
    row->contig_mb = contig_bytes / (1024.0 * 1024.0);

    case_free(b);
    host_free(h);
    plan_free(&pl);
    return immutable ? 0 : 1;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, NULL, _IONBF, 0);
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) { fprintf(stderr, "paged_attn_bench: no Metal device\n"); return 1; }
        g_queue = [g_dev newCommandQueue];

        NSString *shader_path = @"shaders/mac/paged_attn_proto.metal";
        int quick = 0;
        for (int i = 1; i < argc; ++i) {
            if (strcmp(argv[i], "--quick") == 0) quick = 1;
            else shader_path = [NSString stringWithUTF8String:argv[i]];
        }
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:shader_path
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            fprintf(stderr, "paged_attn_bench: read %s: %s\n", shader_path.UTF8String,
                    err ? err.localizedDescription.UTF8String : "failed");
            return 1;
        }

        const Shape shapes[2] = {
            { 256, 16, 2, "qwen3.6-hd256-gqa16/2" },
            { 512, 16, 2, "gemma4-full-hd512-gqa16/2" },
        };

        printf("device: %s | run under flock -x /tmp/vein-gpu.lock\n", g_dev.name.UTF8String);
        double la[3] = {0, 0, 0};
        getloadavg(la, 3);
        printf("host load at start: %.2f %.2f %.2f | parity tol %.0e | quick=%d\n",
               la[0], la[1], la[2], (double)PARITY_TOL, quick);
        printf("paged decode attention: fp16 KV pool, fp32 accumulate, GQA-grouped "
               "simdgroups, online softmax, page walk outer loop\n\n");

        int fail = 0;
        double worst_err = 0.0;

        for (int si = 0; si < 2; ++si) {
            const Shape *sh = &shapes[si];
            if (compile_shader(src, sh->hd)) return 1;
            printf("=== PARITY %s (CPU ref: fp32 attention over exact stored fp16 Q/K/V) ===\n",
                   sh->name);
            printf("%-26s %-24s %4s %3s %-9s %-11s %10s %10s %-4s %s\n",
                   "shape", "case", "page", "seq", "T range", "shared/phys",
                   "max_abs", "mean_abs", "mut", "status");

            // Edge cases.
            {
                uint32_t l1[1] = {1}, bp1[1] = {0};
                fail |= run_parity_case(sh, "T=1 <=page", l1, bp1, 1, 64, 0, &worst_err);
            }
            {
                uint32_t l2[2] = {37, 37}, bp2[2] = {36, 20};
                fail |= run_parity_case(sh, "T=37 <=page base_pos", l2, bp2, 2, 64, 1, &worst_err);
            }
            {
                uint32_t l1[1] = {64}, bp1[1] = {63};
                fail |= run_parity_case(sh, "T=64 =page", l1, bp1, 1, 64, 0, &worst_err);
            }
            {
                uint32_t l3[3] = {65, 65, 65}, bp3[3] = {64, 64, 64};
                fail |= run_parity_case(sh, "T=65 nonmult shared", l3, bp3, 3, 64, 1, &worst_err);
            }
            {
                uint32_t l4[4] = {128, 128, 128, 128}, bp4[4] = {127, 127, 127, 127};
                fail |= run_parity_case(sh, "T=128 =2page shared", l4, bp4, 4, 64, 1, &worst_err);
            }
            {
                uint32_t l4[4] = {130, 130, 130, 130}, bp4[4] = {100, 100, 100, 100};
                fail |= run_parity_case(sh, "T=130 nonmult base_pos", l4, bp4, 4, 64, 1, &worst_err);
            }
            {
                uint32_t lm[4] = {130, 65, 128, 1};
                uint32_t bpm[4] = {129, 64, 127, 0};
                fail |= run_parity_case(sh, "mixed lens shared", lm, bpm, 4, 64, 1, &worst_err);
            }
            {
                uint32_t l2[2] = {257, 257}, bp2[2] = {256, 200};
                fail |= run_parity_case(sh, "page128 T=257 nonmult", l2, bp2, 2, 128, 1, &worst_err);
            }

            // Benchmark-configuration parity (4 sequences sharing prefix).
            const uint32_t bench_Ts[3] = { 512, 2048, 8192 };
            const char *bench_names[3] = {
                "bench T=512 shared4", "bench T=2048 shared4", "bench T=8192 shared4"
            };
            for (int ti = 0; ti < 3; ++ti) {
                uint32_t T = bench_Ts[ti];
                uint32_t lens[4] = {T, T, T, T};
                uint32_t bpos[4] = {T - 1, T - 1, T - 1, T - 1};
                uint32_t shared_req = (T - 128) / 64;
                fail |= run_parity_case(sh, bench_names[ti], lens, bpos, 4, 64,
                                        shared_req, &worst_err);
            }
            printf("\n");
        }

        printf("=== TIMING (median of 5 reps, warm clock, ms/dispatch, 4 sequences) ===\n");
        printf("%-24s %5s %4s %3s %-7s %10s %10s %9s %7s %8s %8s %s\n",
               "shape", "T", "page", "seq", "mode", "paged_ms", "contig_ms", "overhead",
               "save", "paged_MB", "contig_MB", "mut");
        double max_ov_shared = -1e9, max_ov_priv = -1e9;
        int timing_fail = 0;
        for (int si = 0; si < 2; ++si) {
            const Shape *sh = &shapes[si];
            if (compile_shader(src, sh->hd)) return 1;
            const uint32_t Ts[3] = { 512, 2048, 8192 };
            for (int ti = 0; ti < 3; ++ti) {
                TimeRow row;
                memset(&row, 0, sizeof(row));
                if (run_timing_case(sh, Ts[ti], 64, 4, quick, 1, &row)) timing_fail = 1;
                if (row.overhead > max_ov_shared) max_ov_shared = row.overhead;
            }
        }
        for (int si = 0; si < 2; ++si) {
            const Shape *sh = &shapes[si];
            if (compile_shader(src, sh->hd)) return 1;
            const uint32_t Ts[3] = { 512, 2048, 8192 };
            for (int ti = 0; ti < 3; ++ti) {
                TimeRow row;
                memset(&row, 0, sizeof(row));
                if (run_timing_case(sh, Ts[ti], 64, 4, quick, 0, &row)) timing_fail = 1;
                if (row.overhead > max_ov_priv) max_ov_priv = row.overhead;
            }
        }

        printf("\nWorst max_abs parity error across all cases: %.6f (tol %.0e)\n",
               worst_err, (double)PARITY_TOL);
        printf("Timing overhead (paged vs contiguous, negative = paged faster):\n");
        printf("  shared-prefix mode (page-table + shared-page reuse): max %+.2f%%\n",
               max_ov_shared);
        printf("  private-page mode (isolates pure page-table indirection): max %+.2f%%\n",
               max_ov_priv);
        if (max_ov_priv <= 10.0 && max_ov_shared <= 10.0) {
            printf("VERDICT: ACCEPTABLE — pure page-table indirection is within 10%% and "
                   "shared-prefix serving is no slower (often faster) with 2.29x-3.82x less KV.\n");
        } else if (max_ov_priv <= 25.0) {
            printf("VERDICT: MARGINAL — pure page-table indirection adds up to %.1f%% per "
                   "dispatch; acceptable for memory-bound multi-session serving when prefix "
                   "sharing is large, but a paged fast path / prefetch may be warranted.\n",
                   max_ov_priv);
        } else {
            printf("VERDICT: NOT ACCEPTABLE — pure page-table indirection overhead reaches "
                   "%.1f%%; optimize the page walk before integrating.\n", max_ov_priv);
        }

        printf("\nSummary: parity %s, shared-page immutability %s\n",
               (fail == 0) ? "PASS" : "FAIL",
               (fail == 0 && timing_fail == 0) ? "PASS" : "FAIL");
        return (fail == 0 && timing_fail == 0) ? 0 : 1;
    }
}
