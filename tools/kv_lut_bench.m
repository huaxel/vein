// E44 standalone prototype benchmark: GQA-packed 2/3-bit SRFT+Lloyd-Max LUT KV
// decode vs FP16 KV baseline on Apple Metal.
//
// usage: kv_lut_bench [shader-path] [--quick]
//   default shader path: shaders/mac/kv_lut_proto.metal
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const float kC2[4] = { -1.5104176085f, -0.4527800346f, 0.4527800346f, 1.5104176085f };
static const float kC3[8] = {
    -2.1519457045f, -1.3439092785f, -0.7560052812f, -0.2450941789f,
     0.2450941789f,  0.7560052812f,  1.3439092785f,  2.1519457045f
};

struct KvLutParams {
    uint32_t n_q, n_kv, n_prefix, cap, chunk, nparts, n_window, has_sink;
    float scale_log2e, pad;
};

struct KvQuantParams { uint32_t n_rows; };

static id<MTLDevice> g_dev;
static int g_lut_mode = 1;
static int g_blk = 8;

static id<MTLBuffer> mk_buf(size_t bytes) {
    return [g_dev newBufferWithLength:(bytes ? bytes : 16) options:MTLResourceStorageModeShared];
}

@interface Variant : NSObject
@property (nonatomic, strong) id<MTLComputePipelineState> quant, attn, reduce, fp16;
@property (nonatomic) uint32_t hd, nq, nkv, R, qbits;
@end
@implementation Variant
@end

@interface Bufs : NSObject
@property (nonatomic, strong) id<MTLBuffer> q, kc, ks, vc, vs, kwin, vwin, opart, mlpart, sink, out, lse, fk, fv;
@property (nonatomic) struct KvLutParams p;
@property (nonatomic) uint32_t n_tgs, n_kv, n_q, hd, R, NSG;
@end
@implementation Bufs
@end

static id<MTLComputePipelineState> make_pipe(id<MTLLibrary> lib, NSString *name, NSError **errp) {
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

static Variant *compile_variant(NSString *src, uint32_t hd, uint32_t R, uint32_t qbits) {
    NSString *full = [NSString stringWithFormat:
        @"#define HD %u\n#define R %u\n#define QBITS %u\n#define NSG 4\n#define LUT_MODE %d\n#define BLK %d\n%@",
        hd, R, qbits, g_lut_mode, g_blk, src];
    NSError *e = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeFast;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:full options:opts error:&e];
    if (!lib) {
        fprintf(stderr, "compile hd=%u R=%u q=%u: %s\n", hd, R, qbits,
                e ? e.localizedDescription.UTF8String : "failed");
        return nil;
    }
    Variant *v = [Variant new];
    v.hd = hd; v.R = R; v.qbits = qbits;
    v.quant = make_pipe(lib, @"kv_lut_quant", &e);
    v.attn = make_pipe(lib, @"kv_lut_attn", &e);
    v.reduce = make_pipe(lib, @"kv_lut_reduce", &e);
    v.fp16 = make_pipe(lib, @"kv_fp16_attn", &e);
    if (!v.quant || !v.attn || !v.reduce || !v.fp16) return nil;
    return v;
}

static void encode_lut_ops(id<MTLComputeCommandEncoder> enc, Variant *v, Bufs *b,
                            struct KvLutParams p) {
    [enc setComputePipelineState:v.attn];
    [enc setBuffer:b.q offset:0 atIndex:0];
    [enc setBuffer:b.kc offset:0 atIndex:1];
    [enc setBuffer:b.ks offset:0 atIndex:2];
    [enc setBuffer:b.vc offset:0 atIndex:3];
    [enc setBuffer:b.vs offset:0 atIndex:4];
    [enc setBuffer:b.kwin offset:0 atIndex:5];
    [enc setBuffer:b.vwin offset:0 atIndex:6];
    [enc setBuffer:b.opart offset:0 atIndex:7];
    [enc setBuffer:b.mlpart offset:0 atIndex:8];
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(b.n_tgs, b.n_kv, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * b.NSG, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:v.reduce];
    [enc setBuffer:b.opart offset:0 atIndex:0];
    [enc setBuffer:b.mlpart offset:0 atIndex:1];
    [enc setBuffer:b.sink offset:0 atIndex:2];
    [enc setBuffer:b.out offset:0 atIndex:3];
    [enc setBuffer:b.lse offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(b.n_q, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(b.hd, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void encode_fp16_ops(id<MTLComputeCommandEncoder> enc, Variant *v, Bufs *b,
                            struct KvLutParams p) {
    [enc setComputePipelineState:v.fp16];
    [enc setBuffer:b.q offset:0 atIndex:0];
    [enc setBuffer:b.fk offset:0 atIndex:1];
    [enc setBuffer:b.fv offset:0 atIndex:2];
    [enc setBuffer:b.opart offset:0 atIndex:3];
    [enc setBuffer:b.mlpart offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(b.n_tgs, b.n_kv, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * b.NSG, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:v.reduce];
    [enc setBuffer:b.opart offset:0 atIndex:0];
    [enc setBuffer:b.mlpart offset:0 atIndex:1];
    [enc setBuffer:b.sink offset:0 atIndex:2];
    [enc setBuffer:b.out offset:0 atIndex:3];
    [enc setBuffer:b.lse offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(b.n_q, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(b.hd, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static double bench_ops(id<MTLCommandQueue> q, int iters, BOOL fp16, Variant *v, Bufs *b) {
    struct KvLutParams p = b.p;
    for (int i = 0; i < 3; ++i) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (fp16) encode_fp16_ops(enc, v, b, p);
        else encode_lut_ops(enc, v, b, p);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (int i = 0; i < iters; ++i) {
        if (fp16) encode_fp16_ops(enc, v, b, p);
        else encode_lut_ops(enc, v, b, p);
    }
    [enc endEncoding];
    CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
    [cb commit];
    [cb waitUntilCompleted];
    double dt = CFAbsoluteTimeGetCurrent() - t0;
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "bench dispatch error: %s\n",
                cb.error ? cb.error.localizedDescription.UTF8String : "failed");
    }
    if (cb.GPUStartTime > 0.0 && cb.GPUEndTime > cb.GPUStartTime)
        dt = cb.GPUEndTime - cb.GPUStartTime;
    return dt * 1000.0 / (double)iters;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *a, int n) {
    double tmp[16];
    for (int i = 0; i < n; ++i) tmp[i] = a[i];
    qsort(tmp, (size_t)n, sizeof(double), cmp_double);
    return tmp[n / 2];
}

static int run_sync(id<MTLCommandQueue> q, void (^enc)(id<MTLCommandBuffer>)) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    enc(cb);
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "dispatch error: %s\n",
                cb.error ? cb.error.localizedDescription.UTF8String : "failed");
        return 1;
    }
    return 0;
}

// ---- deterministic data / SRFT (FWHT + signs + permutation) ----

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

typedef struct {
    int hd;
    int *perm;
    float *sign;
    float inv_sqrt;
} Rot;

static void rot_init(Rot *r, int hd) {
    r->hd = hd;
    r->inv_sqrt = 1.0f / sqrtf((float)hd);
    r->perm = (int *)malloc((size_t)hd * sizeof(int));
    r->sign = (float *)malloc((size_t)hd * sizeof(float));
    for (int i = 0; i < hd; ++i) { r->perm[i] = i; r->sign[i] = (rnd32() & 1u) ? 1.0f : -1.0f; }
    for (int i = hd - 1; i > 0; --i) {
        int j = (int)(rnd32() % (uint32_t)(i + 1));
        int t = r->perm[i]; r->perm[i] = r->perm[j]; r->perm[j] = t;
    }
}
static void rot_free(Rot *r) { free(r->perm); free(r->sign); }

static void fwht(float *x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                float a = x[i + j], b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
}

static void rot_fwd(const Rot *r, float *x, float *tmp) {
    const int n = r->hd;
    for (int i = 0; i < n; ++i) x[i] *= r->sign[i];
    fwht(x, n);
    for (int i = 0; i < n; ++i) tmp[i] = x[r->perm[i]] * r->inv_sqrt;
    memcpy(x, tmp, (size_t)n * sizeof(float));
}

static void rot_inv(const Rot *r, float *x, float *tmp) {
    const int n = r->hd;
    for (int i = 0; i < n; ++i) tmp[r->perm[i]] = x[i];
    memcpy(x, tmp, (size_t)n * sizeof(float));
    fwht(x, n);
    for (int i = 0; i < n; ++i) x[i] *= r->sign[i] * r->inv_sqrt;
}

// ---- CPU references ----

static void ref_attn_f32(const float *q, const float *k, const float *v,
                         uint32_t nq, uint32_t nkv, uint32_t T, uint32_t hd,
                         float scale, const float *sink, float *out, int *top1)
{
    const uint32_t R = nq / nkv;
    double *o = (double *)malloc((size_t)R * hd * sizeof(double));
    double *m = (double *)malloc((size_t)R * sizeof(double));
    double *l = (double *)malloc((size_t)R * sizeof(double));
    double *bs = (double *)malloc((size_t)R * sizeof(double));
    int *best = (int *)malloc((size_t)R * sizeof(int));
    for (uint32_t kvh = 0; kvh < nkv; ++kvh) {
        for (uint32_t r = 0; r < R; ++r) {
            o[(size_t)r * hd] = 0.0; // clear below
            for (uint32_t d = 0; d < hd; ++d) o[(size_t)r * hd + d] = 0.0;
            if (sink) { m[r] = (double)sink[kvh * R + r]; l[r] = 1.0; }
            else { m[r] = -1e300; l[r] = 0.0; }
            bs[r] = -1e300; best[r] = -1;
        }
        for (uint32_t t = 0; t < T; ++t) {
            const float *kt = k + ((size_t)kvh * T + t) * hd;
            const float *vt = v + ((size_t)kvh * T + t) * hd;
            for (uint32_t r = 0; r < R; ++r) {
                const float *qr = q + (size_t)(kvh * R + r) * hd;
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; ++d) dot += (double)qr[d] * (double)kt[d];
                double s = dot * (double)scale;
                if (s > bs[r]) { bs[r] = s; best[r] = (int)t; }
                double *orr = o + (size_t)r * hd;
                if (s > m[r]) {
                    double a = exp(m[r] - s);
                    l[r] = l[r] * a + 1.0;
                    for (uint32_t d = 0; d < hd; ++d) orr[d] = orr[d] * a + (double)vt[d];
                    m[r] = s;
                } else {
                    double w = exp(s - m[r]);
                    l[r] += w;
                    for (uint32_t d = 0; d < hd; ++d) orr[d] += w * (double)vt[d];
                }
            }
        }
        for (uint32_t r = 0; r < R; ++r) {
            double inv = 1.0 / l[r];
            for (uint32_t d = 0; d < hd; ++d)
                out[(size_t)(kvh * R + r) * hd + d] = (float)(o[(size_t)r * hd + d] * inv);
            if (top1) top1[kvh * R + r] = best[r];
        }
    }
    free(o); free(m); free(l); free(bs); free(best);
}

static void ref_attn_dequant(const __fp16 *q_half, uint32_t nq, uint32_t nkv,
                             uint32_t T, uint32_t hd, uint32_t qbits,
                             const uint8_t *kc, const __fp16 *ks,
                             const uint8_t *vc, const __fp16 *vs,
                             uint32_t cap, uint32_t n_prefix, uint32_t n_window,
                             const __fp16 *kwin, const __fp16 *vwin,
                             float scale, const float *sink,
                             float *out, int *top1)
{
    const uint32_t R = nq / nkv;
    const uint32_t NG = hd / 128u;
    const uint32_t row_bytes = NG * (qbits == 2 ? 32u : 48u);
    double *o = (double *)malloc((size_t)R * hd * sizeof(double));
    double *m = (double *)malloc((size_t)R * sizeof(double));
    double *l = (double *)malloc((size_t)R * sizeof(double));
    double *bs = (double *)malloc((size_t)R * sizeof(double));
    int *best = (int *)malloc((size_t)R * sizeof(int));
    float *kdec = (float *)malloc((size_t)hd * sizeof(float));
    float *vdec = (float *)malloc((size_t)hd * sizeof(float));
    for (uint32_t kvh = 0; kvh < nkv; ++kvh) {
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t d = 0; d < hd; ++d) o[(size_t)r * hd + d] = 0.0;
            if (sink) { m[r] = (double)sink[kvh * R + r]; l[r] = 1.0; }
            else { m[r] = -1e300; l[r] = 0.0; }
            bs[r] = -1e300; best[r] = -1;
        }
        for (uint32_t t = 0; t < T; ++t) {
            if (t < n_prefix) {
                const uint64_t row = (uint64_t)kvh * cap + t;
                const uint8_t *kr = kc + row * row_bytes;
                const uint8_t *vr = vc + row * row_bytes;
                const float ksc = (float)ks[row], vsc = (float)vs[row];
                for (uint32_t gg = 0; gg < 32u * NG; ++gg) {
                    if (qbits == 2) {
                        uint8_t kb = kr[gg], vb = vr[gg];
                        for (uint32_t i = 0; i < 4u; ++i) {
                            kdec[gg * 4u + i] = kC2[(kb >> (2u * i)) & 3u] * ksc;
                            vdec[gg * 4u + i] = kC2[(vb >> (2u * i)) & 3u] * vsc;
                        }
                    } else {
                        uint32_t bitoff = gg * 12u, byteoff = bitoff >> 3, shift = bitoff & 7u;
                        uint16_t kraw = (uint16_t)kr[byteoff] | ((uint16_t)kr[byteoff + 1u] << 8);
                        uint16_t vraw = (uint16_t)vr[byteoff] | ((uint16_t)vr[byteoff + 1u] << 8);
                        uint32_t kb = (uint32_t)(kraw >> shift) & 0xFFFu;
                        uint32_t vb = (uint32_t)(vraw >> shift) & 0xFFFu;
                        for (uint32_t i = 0; i < 4u; ++i) {
                            kdec[gg * 4u + i] = kC3[(kb >> (3u * i)) & 7u] * ksc;
                            vdec[gg * 4u + i] = kC3[(vb >> (3u * i)) & 7u] * vsc;
                        }
                    }
                }
            } else {
                uint32_t wt = t - n_prefix;
                const uint64_t off = ((uint64_t)kvh * n_window + wt) * hd;
                for (uint32_t d = 0; d < hd; ++d) {
                    kdec[d] = (float)kwin[off + d];
                    vdec[d] = (float)vwin[off + d];
                }
            }
            for (uint32_t r = 0; r < R; ++r) {
                const __fp16 *qr = q_half + (size_t)(kvh * R + r) * hd;
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; ++d) dot += (double)(float)qr[d] * (double)kdec[d];
                double s = dot * (double)scale;
                if (s > bs[r]) { bs[r] = s; best[r] = (int)t; }
                double *orr = o + (size_t)r * hd;
                if (s > m[r]) {
                    double a = exp(m[r] - s);
                    l[r] = l[r] * a + 1.0;
                    for (uint32_t d = 0; d < hd; ++d) orr[d] = orr[d] * a + (double)vdec[d];
                    m[r] = s;
                } else {
                    double w = exp(s - m[r]);
                    l[r] += w;
                    for (uint32_t d = 0; d < hd; ++d) orr[d] += w * (double)vdec[d];
                }
            }
        }
        for (uint32_t r = 0; r < R; ++r) {
            double inv = 1.0 / l[r];
            for (uint32_t d = 0; d < hd; ++d)
                out[(size_t)(kvh * R + r) * hd + d] = (float)(o[(size_t)r * hd + d] * inv);
            if (top1) top1[kvh * R + r] = best[r];
        }
    }
    free(o); free(m); free(l); free(bs); free(best); free(kdec); free(vdec);
}

static void plan_parts(uint32_t N, uint32_t NSG, uint32_t *nparts, uint32_t *n_tgs) {
    uint32_t target = (N >= 262144u) ? 256u : ((N >= 65536u) ? 128u : 64u);
    uint32_t max_tgs = (N + 127u) / 128u;
    if (max_tgs < 1u) max_tgs = 1u;
    uint32_t ntgs = target / NSG;
    if (ntgs < 1u) ntgs = 1u;
    if (ntgs > max_tgs) ntgs = max_tgs;
    *n_tgs = ntgs;
    *nparts = ntgs * NSG;
}

static double cosine(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return dot / (sqrt(na * nb) + 1e-30);
}

static void diff_stats(const float *a, const float *b, size_t n, double *maxe, double *meane) {
    double mx = 0.0, sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double e = fabs((double)a[i] - (double)b[i]);
        if (e > mx) mx = e;
        sum += e;
    }
    *maxe = mx;
    *meane = sum / (double)n;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, NULL, _IONBF, 0);
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) { fprintf(stderr, "kv_lut_bench: no Metal device\n"); return 1; }
        id<MTLCommandQueue> queue = [g_dev newCommandQueue];

        NSString *shader_path = @"shaders/mac/kv_lut_proto.metal";
        int quick = 0;
        for (int i = 1; i < argc; ++i) {
            if (strcmp(argv[i], "--quick") == 0) quick = 1;
            else if (strcmp(argv[i], "--direct") == 0) g_lut_mode = 0;
            else if (strcmp(argv[i], "--blk4") == 0) g_blk = 4;
            else shader_path = [NSString stringWithUTF8String:argv[i]];
        }
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:shader_path encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            fprintf(stderr, "kv_lut_bench: read %s: %s\n", shader_path.UTF8String,
                    err ? err.localizedDescription.UTF8String : "failed");
            return 1;
        }

        typedef struct { uint32_t hd, nq, nkv, R; const char *name; } Shape;
        const Shape shapes[2] = {
            { 128, 16, 2, 8, "qwen-hd128-gqa16/2" },
            { 256, 16, 8, 2, "gemma-hd256-gqa16/8" },
        };
        const uint32_t Ns[4] = { 512, 2048, 8192, 16384 };
        const uint32_t nT = quick ? 2u : 4u;
        const uint32_t W = 128u;
        const uint32_t NSG = 4u;
        const float sink_logit = -1.0f;

        printf("device: %s | lock: run under flock -x /tmp/vein-gpu.lock\n", g_dev.name.UTF8String);
        printf("LUT: GQA-packed 2/3-bit Lloyd-Max + block-8 online LSE; window=%u FP16; "
               "baseline=GQA-packed FP16 with same split-K/reducer; decode=%s blk=%d\n",
               W, g_lut_mode ? "256-entry LUT" : "direct 4/8-entry register decode", g_blk);
        double la[3] = {0, 0, 0};
        getloadavg(la, 3);
        printf("host load at start: %.2f %.2f %.2f\n", la[0], la[1], la[2]);
        printf("%-22s %-5s %-6s %-6s %-9s %-9s %-9s %-9s %-6s %-9s\n",
               "shape", "qbits", "T", "parts", "parityMax", "e2eMax", "e2eMean",
               "cos", "top1", "fp16Max");

        for (int si = 0; si < 2; ++si) {
            const Shape sh = shapes[si];
            Variant *vars[2] = { nil, nil };
            vars[0] = compile_variant(src, sh.hd, sh.R, 2);
            vars[1] = compile_variant(src, sh.hd, sh.R, 3);
            if (!vars[0] || !vars[1]) return 1;
            Variant *v0 = vars[0];
            Variant *v1 = vars[1];

            const float scale = 1.0f / sqrtf((float)sh.hd);
            const float scale_log2e = scale * 1.4426950408889634f;
            Rot rot;
            g_rng = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)sh.hd << 32);
            rot_init(&rot, (int)sh.hd);
            float sink_buf[64];
            for (uint32_t i = 0; i < sh.nq; ++i) sink_buf[i] = sink_logit;

            for (uint32_t ti = 0; ti < nT; ++ti) {
                const uint32_t T = Ns[ti];
                g_rng = 0x243f6a8885a308d3ULL ^ ((uint64_t)sh.hd << 40) ^ ((uint64_t)T << 8) ^ 0x55ULL;
                const size_t nkv_tok = (size_t)sh.nkv * T;
                const size_t kv_elems = nkv_tok * sh.hd;
                float *K = (float *)malloc(kv_elems * sizeof(float));
                float *V = (float *)malloc(kv_elems * sizeof(float));
                float *Q = (float *)malloc((size_t)sh.nq * sh.hd * sizeof(float));
                if (!K || !V || !Q) { fprintf(stderr, "alloc failed\n"); return 1; }
                for (uint32_t kvh = 0; kvh < sh.nkv; ++kvh) {
                    for (uint32_t t = 0; t < T; ++t) {
                        const float sc = 0.5f + 1.5f * urand();
                        const size_t off = ((size_t)kvh * T + t) * sh.hd;
                        for (uint32_t d = 0; d < sh.hd; ++d) {
                            K[off + d] = nrand() * sc;
                            V[off + d] = nrand() * sc;
                        }
                    }
                }
                for (uint32_t qh = 0; qh < sh.nq; ++qh) {
                    const uint32_t kvh = qh / sh.R;
                    const uint32_t target = (qh * 131u + 7u) % T;
                    const float *kt = K + ((size_t)kvh * T + target) * sh.hd;
                    float *qr = Q + (size_t)qh * sh.hd;
                    for (uint32_t d = 0; d < sh.hd; ++d)
                        qr[d] = 0.5f * kt[d] + nrand();
                }

                // Original (unrotated) FP32 reference.
                float *ref_out = (float *)malloc((size_t)sh.nq * sh.hd * sizeof(float));
                int *ref_top1 = (int *)malloc((size_t)sh.nq * sizeof(int));
                ref_attn_f32(Q, K, V, sh.nq, sh.nkv, T, sh.hd, scale, sink_buf,
                             ref_out, ref_top1);

                // Rotate Q and store as half (as the engine would).
                __fp16 *q_half = (__fp16 *)malloc((size_t)sh.nq * sh.hd * sizeof(__fp16));
                float *tmp = (float *)malloc((size_t)sh.hd * sizeof(float));
                for (uint32_t qh = 0; qh < sh.nq; ++qh) {
                    float *qr = Q + (size_t)qh * sh.hd;
                    rot_fwd(&rot, qr, tmp);
                    for (uint32_t d = 0; d < sh.hd; ++d)
                        q_half[(size_t)qh * sh.hd + d] = (__fp16)qr[d];
                }

                // Rotate K/V in place for quantization and FP16 baseline.
                for (size_t row = 0; row < nkv_tok; ++row) {
                    rot_fwd(&rot, K + row * sh.hd, tmp);
                    rot_fwd(&rot, V + row * sh.hd, tmp);
                }

                // FP16 rotated caches and local window.
                const size_t f_elems = kv_elems;
                id<MTLBuffer> fk = mk_buf(f_elems * 2);
                id<MTLBuffer> fv = mk_buf(f_elems * 2);
                id<MTLBuffer> kwin = mk_buf((size_t)sh.nkv * W * sh.hd * 2);
                id<MTLBuffer> vwin = mk_buf((size_t)sh.nkv * W * sh.hd * 2);
                __fp16 *fkp = (__fp16 *)fk.contents, *fvp = (__fp16 *)fv.contents;
                __fp16 *kwinp = (__fp16 *)kwin.contents, *vwinp = (__fp16 *)vwin.contents;
                for (size_t i = 0; i < kv_elems; ++i) {
                    fkp[i] = (__fp16)K[i];
                    fvp[i] = (__fp16)V[i];
                }
                for (uint32_t kvh = 0; kvh < sh.nkv; ++kvh) {
                    for (uint32_t w = 0; w < W; ++w) {
                        const uint32_t t = T - W + w;
                        const size_t src = ((size_t)kvh * T + t) * sh.hd;
                        const size_t dst = ((size_t)kvh * W + w) * sh.hd;
                        for (uint32_t d = 0; d < sh.hd; ++d) {
                            kwinp[dst + d] = fkp[src + d];
                            vwinp[dst + d] = fvp[src + d];
                        }
                    }
                }

                // Upload rotated float K/V for the quantizer.
                id<MTLBuffer> kf = mk_buf(kv_elems * 4);
                id<MTLBuffer> vf = mk_buf(kv_elems * 4);
                memcpy(kf.contents, K, kv_elems * 4);
                memcpy(vf.contents, V, kv_elems * 4);

                id<MTLBuffer> qb = mk_buf((size_t)sh.nq * sh.hd * 2);
                memcpy(qb.contents, q_half, (size_t)sh.nq * sh.hd * 2);
                id<MTLBuffer> sinkb = mk_buf((size_t)sh.nq * 4);
                memcpy(sinkb.contents, sink_buf, (size_t)sh.nq * 4);

                uint32_t nparts = 0, n_tgs = 0;
                plan_parts(T, NSG, &nparts, &n_tgs);
                id<MTLBuffer> opart = mk_buf((size_t)sh.nkv * nparts * sh.R * sh.hd * 4);
                id<MTLBuffer> mlpart = mk_buf((size_t)sh.nkv * nparts * sh.R * 2 * 4);
                id<MTLBuffer> outb = mk_buf((size_t)sh.nq * sh.hd * 4);
                id<MTLBuffer> lseb = mk_buf((size_t)sh.nq * 4);

                Bufs *b = [Bufs new];
                b.q = qb; b.kwin = kwin; b.vwin = vwin; b.opart = opart;
                b.mlpart = mlpart; b.sink = sinkb; b.out = outb; b.lse = lseb;
                b.fk = fk; b.fv = fv;
                b.n_tgs = n_tgs; b.n_kv = sh.nkv; b.n_q = sh.nq;
                b.hd = sh.hd; b.R = sh.R; b.NSG = NSG;

                // ---- FP16 baseline validation ----
                struct KvLutParams base_p;
                memset(&base_p, 0, sizeof(base_p));
                base_p.n_q = sh.nq; base_p.n_kv = sh.nkv;
                base_p.n_prefix = T; base_p.cap = T;
                base_p.chunk = (T + nparts - 1u) / nparts;
                base_p.nparts = nparts; base_p.n_window = 0;
                base_p.has_sink = 1; base_p.scale_log2e = scale_log2e;
                b.p = base_p;
                if (run_sync(queue, ^(id<MTLCommandBuffer> cb) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_fp16_ops(enc, v0, b, b.p);
                    [enc endEncoding];
                })) return 1;
                float *fp_out = (float *)malloc((size_t)sh.nq * sh.hd * sizeof(float));
                memcpy(fp_out, outb.contents, (size_t)sh.nq * sh.hd * 4);
                for (uint32_t qh = 0; qh < sh.nq; ++qh)
                    rot_inv(&rot, fp_out + (size_t)qh * sh.hd, tmp);
                double fp_max, fp_mean;
                diff_stats(fp_out, ref_out, (size_t)sh.nq * sh.hd, &fp_max, &fp_mean);
                free(fp_out);
                printf("%-22s %-5s %-6u %-6u %-9s %-9s %-9s %-9s %-6s %-9.5f\n",
                       sh.name, "fp16", T, nparts, "-", "-", "-", "-", "-", fp_max);

                // ---- LUT variants (2-bit, 3-bit): quantize + validate ----
                id<MTLBuffer> kc_arr[2], ks_arr[2], vc_arr[2], vs_arr[2];
                struct KvLutParams lp_saved;
                memset(&lp_saved, 0, sizeof(lp_saved));
                lp_saved = base_p;
                lp_saved.n_prefix = T - W;
                lp_saved.chunk = ((T - W) + nparts - 1u) / nparts;
                lp_saved.n_window = W;
                for (int qi = 0; qi < 2; ++qi) {
                    Variant *v = (qi == 0) ? v0 : v1;
                    const uint32_t qbits = (uint32_t)(qi + 2);
                    const uint32_t NG = sh.hd / 128u;
                    const uint32_t row_bytes = NG * (qbits == 2 ? 32u : 48u);
                    const uint32_t n_rows = sh.nkv * T;
                    id<MTLBuffer> kc = mk_buf((size_t)n_rows * row_bytes);
                    id<MTLBuffer> vc = mk_buf((size_t)n_rows * row_bytes);
                    id<MTLBuffer> ks = mk_buf((size_t)n_rows * 2);
                    id<MTLBuffer> vs = mk_buf((size_t)n_rows * 2);
                    kc_arr[qi] = kc; ks_arr[qi] = ks; vc_arr[qi] = vc; vs_arr[qi] = vs;
                    b.kc = kc; b.ks = ks; b.vc = vc; b.vs = vs;

                    struct KvQuantParams qp = { n_rows };
                    if (run_sync(queue, ^(id<MTLCommandBuffer> cb) {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:v.quant];
                        [enc setBuffer:kf offset:0 atIndex:0];
                        [enc setBuffer:vf offset:0 atIndex:1];
                        [enc setBuffer:kc offset:0 atIndex:2];
                        [enc setBuffer:ks offset:0 atIndex:3];
                        [enc setBuffer:vc offset:0 atIndex:4];
                        [enc setBuffer:vs offset:0 atIndex:5];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc endEncoding];
                    })) return 1;

                    struct KvLutParams lp = lp_saved;
                    lp.has_sink = 1;
                    b.p = lp;
                    if (run_sync(queue, ^(id<MTLCommandBuffer> cb) {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        encode_lut_ops(enc, v, b, b.p);
                        [enc endEncoding];
                    })) return 1;

                    float *lut_out = (float *)malloc((size_t)sh.nq * sh.hd * 4);
                    memcpy(lut_out, outb.contents, (size_t)sh.nq * sh.hd * 4);

                    // Dequantized rotated-domain reference (same codes/scales/window/q_half).
                    float *dq_out = (float *)malloc((size_t)sh.nq * sh.hd * 4);
                    int *dq_top1 = (int *)malloc((size_t)sh.nq * sizeof(int));
                    ref_attn_dequant(q_half, sh.nq, sh.nkv, T, sh.hd, qbits,
                                     (const uint8_t *)kc.contents, (const __fp16 *)ks.contents,
                                     (const uint8_t *)vc.contents, (const __fp16 *)vs.contents,
                                     T, T - W, W,
                                     (const __fp16 *)kwin.contents, (const __fp16 *)vwin.contents,
                                     scale, sink_buf, dq_out, dq_top1);
                    double parity_max, parity_mean;
                    diff_stats(lut_out, dq_out, (size_t)sh.nq * sh.hd, &parity_max, &parity_mean);

                    // End-to-end vs original FP32 attention (inverse-rotate output).
                    float *inv_out = (float *)malloc((size_t)sh.nq * sh.hd * 4);
                    memcpy(inv_out, lut_out, (size_t)sh.nq * sh.hd * 4);
                    for (uint32_t qh = 0; qh < sh.nq; ++qh)
                        rot_inv(&rot, inv_out + (size_t)qh * sh.hd, tmp);
                    double e2e_max, e2e_mean;
                    diff_stats(inv_out, ref_out, (size_t)sh.nq * sh.hd, &e2e_max, &e2e_mean);
                    double cos = cosine(inv_out, ref_out, (size_t)sh.nq * sh.hd);
                    int top1_match = 0;
                    for (uint32_t qh = 0; qh < sh.nq; ++qh)
                        if (dq_top1[qh] == ref_top1[qh]) top1_match++;

                    printf("%-22s %-5u %-6u %-6u %-9.5f %-9.5f %-9.5f %-9.6f %-6d %-9s\n",
                           sh.name, qbits, T, nparts, parity_max, e2e_max, e2e_mean,
                           cos, top1_match, "-");

                    free(lut_out); free(dq_out); free(dq_top1); free(inv_out);
                }

                // ---- Timing: interleaved reps, median GPU time ----
                {
                    const int nrep = 5;
                    const int iters = (T <= 2048) ? 40 : 20;
                    double s_fp16[8], s_l2w[8], s_l20[8], s_l3w[8], s_l30[8];
                    struct KvLutParams bp = base_p;
                    bp.has_sink = 0;
                    struct KvLutParams lpw = lp_saved;
                    lpw.has_sink = 0;
                    struct KvLutParams lp0 = lpw;
                    lp0.n_prefix = T; lp0.chunk = (T + nparts - 1u) / nparts; lp0.n_window = 0;
                    for (int rep = 0; rep < nrep; ++rep) {
                        b.kc = kc_arr[0]; b.ks = ks_arr[0];
                        b.vc = vc_arr[0]; b.vs = vs_arr[0];
                        b.p = bp;
                        s_fp16[rep] = bench_ops(queue, iters, YES, v0, b);
                        b.p = lpw;
                        s_l2w[rep] = bench_ops(queue, iters, NO, v0, b);
                        b.p = lp0;
                        s_l20[rep] = bench_ops(queue, iters, NO, v0, b);
                        b.kc = kc_arr[1]; b.ks = ks_arr[1];
                        b.vc = vc_arr[1]; b.vs = vs_arr[1];
                        b.p = lpw;
                        s_l3w[rep] = bench_ops(queue, iters, NO, v1, b);
                        b.p = lp0;
                        s_l30[rep] = bench_ops(queue, iters, NO, v1, b);
                    }
                    double fp16_ms = median(s_fp16, nrep);
                    double l2w_ms = median(s_l2w, nrep);
                    double l20_ms = median(s_l20, nrep);
                    double l3w_ms = median(s_l3w, nrep);
                    double l30_ms = median(s_l30, nrep);
                    double fp_bytes = (double)sh.nkv * T * sh.hd * 2.0 * 2.0;
                    double l2_bytes = (double)sh.nkv * T * sh.hd * (2.0 * 2.0 / 8.0) +
                                      (double)sh.nkv * T * 2.0 * 2.0;
                    double l3_bytes = (double)sh.nkv * T * sh.hd * (3.0 * 2.0 / 8.0) +
                                      (double)sh.nkv * T * 2.0 * 2.0;
                    printf("  TIMING %-20s T=%-5u fp16=%.4fms (%.0f GB/s) | "
                           "lut2W=%.4fms (%.0f GB/s, %.2fx) lut2_0=%.4fms | "
                           "lut3W=%.4fms (%.0f GB/s, %.2fx) lut3_0=%.4fms\n",
                           sh.name, T, fp16_ms, fp_bytes / (fp16_ms * 1e6),
                           l2w_ms, l2_bytes / (l2w_ms * 1e6), fp16_ms / l2w_ms, l20_ms,
                           l3w_ms, l3_bytes / (l3w_ms * 1e6), fp16_ms / l3w_ms, l30_ms);
                }

                free(ref_out); free(ref_top1); free(q_half); free(tmp);
                free(K); free(V); free(Q);
                (void)sh.name;
            }
            rot_free(&rot);
        }
        double la2[3] = {0, 0, 0};
        getloadavg(la2, 3);
        printf("host load at end: %.2f %.2f %.2f\n", la2[0], la2[1], la2[2]);
        return 0;
    }
}
