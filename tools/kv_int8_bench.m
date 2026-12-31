// E28 standalone prototype benchmark: GQA-grouped INT8 (and optional Q4) KV
// decode attention with bf16/fp16 queries vs matched FP16 KV attention on Apple
// Metal.
//
// Build:
//   clang++ -O2 -fobjc-arc -framework Foundation -framework Metal \
//     tools/kv_int8_bench.m -o /tmp/kv_int8_bench
// Run (GPU lock):
//   flock -x /tmp/vein-gpu.lock /tmp/kv_int8_bench [shader-path] [--quick] [--q4]
//   options: --hsg=N --grp=N --blk=N --parts=N --one=T --no-parity
// Exits non-zero on kernel parity failure or missing kernel/pipeline.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct KvInt8Params {
    uint32_t n_q, n_kv, n_prefix, cap, chunk, nparts;
    float scale_log2e, pad;
};

struct KvQuantParams { uint32_t n_rows; };

static id<MTLDevice> g_dev;
static uint32_t g_hsg = 2;
static uint32_t g_kvgrp = 16;
static uint32_t g_blk_override = 0;
static uint32_t g_smem_half = 1;
static uint32_t g_one_T = 0;
static int g_no_parity = 0;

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

@interface Variant : NSObject
@property (nonatomic, strong) id<MTLComputePipelineState> quant, q4quant;
@property (nonatomic, strong) id<MTLComputePipelineState> int8attn, q4attn, fp16attn, reduce;
@property (nonatomic) uint32_t hd, R, blk, qbf16, hsg, kvgrp;
@end
@implementation Variant
@end

@interface Bufs : NSObject
@property (nonatomic, strong) id<MTLBuffer> qf16, qbf16;
@property (nonatomic, strong) id<MTLBuffer> fk, fv;
@property (nonatomic, strong) id<MTLBuffer> kq8, ks8, kmin8, vq8, vs8, vmin8;
@property (nonatomic, strong) id<MTLBuffer> kq4, ks4, vq4, vs4;
@property (nonatomic, strong) id<MTLBuffer> opart, mlpart, out;
@property (nonatomic) uint32_t n_tgs, n_kv, n_q, hd, R, NSG, nparts;
@property (nonatomic) struct KvInt8Params p;
@end
@implementation Bufs
@end

static Variant *compile_variant(NSString *src, uint32_t hd, uint32_t R, uint32_t blk,
                                uint32_t qbf16, uint32_t hsg, uint32_t kvgrp) {
    NSString *full = [NSString stringWithFormat:
        @"#define HD %u\n#define GQA_R %u\n#define HSG %u\n#define BLK %u\n"
        @"#define QBF16 %u\n#define KV_GRP %u\n#define SMEM_HALF %u\n%@",
        hd, R, hsg, blk, qbf16, kvgrp, g_smem_half, src];
    NSError *e = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeFast;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:full options:opts error:&e];
    if (!lib) {
        fprintf(stderr, "compile hd=%u R=%u blk=%u bf16=%u: %s\n", hd, R, blk, qbf16,
                e ? e.localizedDescription.UTF8String : "failed");
        return nil;
    }
    Variant *v = [Variant new];
    v.hd = hd; v.R = R; v.blk = blk; v.qbf16 = qbf16; v.hsg = hsg; v.kvgrp = kvgrp;
    v.quant = make_pipe(lib, @"kv_int8_quant");
    v.q4quant = make_pipe(lib, @"kv_q4_quant");
    v.int8attn = make_pipe(lib, @"kv_int8_attn");
    v.q4attn = make_pipe(lib, @"kv_q4_attn");
    v.fp16attn = make_pipe(lib, @"kv_fp16_attn");
    v.reduce = make_pipe(lib, @"kv_int8_reduce");
    if (!v.quant || !v.q4quant || !v.int8attn || !v.q4attn || !v.fp16attn || !v.reduce)
        return nil;
    return v;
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

static void encode_attn(id<MTLComputeCommandEncoder> enc, Variant *v, Bufs *b,
                        struct KvInt8Params p, int mode) {
    // mode: 0 = fp16, 1 = int8, 2 = q4
    if (mode == 0) {
        [enc setComputePipelineState:v.fp16attn];
        [enc setBuffer:b.qf16 offset:0 atIndex:0];
        [enc setBuffer:b.fk offset:0 atIndex:1];
        [enc setBuffer:b.fv offset:0 atIndex:2];
        [enc setBuffer:b.opart offset:0 atIndex:3];
        [enc setBuffer:b.mlpart offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
    } else if (mode == 1) {
        [enc setComputePipelineState:v.int8attn];
        [enc setBuffer:(v.qbf16 ? b.qbf16 : b.qf16) offset:0 atIndex:0];
        [enc setBuffer:b.kq8 offset:0 atIndex:1];
        [enc setBuffer:b.ks8 offset:0 atIndex:2];
        [enc setBuffer:b.kmin8 offset:0 atIndex:3];
        [enc setBuffer:b.vq8 offset:0 atIndex:4];
        [enc setBuffer:b.vs8 offset:0 atIndex:5];
        [enc setBuffer:b.vmin8 offset:0 atIndex:6];
        [enc setBuffer:b.opart offset:0 atIndex:7];
        [enc setBuffer:b.mlpart offset:0 atIndex:8];
        [enc setBytes:&p length:sizeof(p) atIndex:9];
    } else {
        [enc setComputePipelineState:v.q4attn];
        [enc setBuffer:(v.qbf16 ? b.qbf16 : b.qf16) offset:0 atIndex:0];
        [enc setBuffer:b.kq4 offset:0 atIndex:1];
        [enc setBuffer:b.ks4 offset:0 atIndex:2];
        [enc setBuffer:b.vq4 offset:0 atIndex:3];
        [enc setBuffer:b.vs4 offset:0 atIndex:4];
        [enc setBuffer:b.opart offset:0 atIndex:5];
        [enc setBuffer:b.mlpart offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
    }
    [enc dispatchThreadgroups:MTLSizeMake(p.nparts, b.n_kv, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * b.NSG, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:v.reduce];
    [enc setBuffer:b.opart offset:0 atIndex:0];
    [enc setBuffer:b.mlpart offset:0 atIndex:1];
    [enc setBuffer:b.out offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(b.n_q, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(b.hd, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static double bench_ops(id<MTLCommandQueue> q, int iters, Variant *v, Bufs *b, int mode) {
    struct KvInt8Params p = b.p;
    for (int i = 0; i < 3; ++i) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_attn(enc, v, b, p, mode);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (int i = 0; i < iters; ++i)
        encode_attn(enc, v, b, p, mode);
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

static void warm_gpu(id<MTLCommandQueue> q, Variant *v, Bufs *b, int mode, double seconds) {
    struct KvInt8Params p = b.p;
    const CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
    while (CFAbsoluteTimeGetCurrent() - t0 < seconds) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < 200; ++i)
            encode_attn(enc, v, b, p, mode);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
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

// ---- bf16 helpers ----

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static float f16_to_f32(__fp16 h) { return (float)h; }

// ---- CPU reference: fp32/double attention over dequantized K/V ----

static void ref_attn_f32(const float *q, const float *k, const float *v,
                         uint32_t nq, uint32_t nkv, uint32_t T, uint32_t hd,
                         float scale, float *out)
{
    const uint32_t R = nq / nkv;
    double *logits = (double *)malloc((size_t)T * sizeof(double));
    double *o = (double *)malloc((size_t)hd * sizeof(double));
    for (uint32_t kvh = 0; kvh < nkv; ++kvh) {
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t qh = kvh * R + r;
            const float *qr = q + (size_t)qh * hd;
            double mx = -1e300;
            for (uint32_t t = 0; t < T; ++t) {
                const float *kt = k + ((size_t)kvh * T + t) * hd;
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; ++d) dot += (double)qr[d] * (double)kt[d];
                const double s = dot * (double)scale;
                logits[t] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (uint32_t d = 0; d < hd; ++d) o[d] = 0.0;
            for (uint32_t t = 0; t < T; ++t) {
                const double w = exp(logits[t] - mx);
                sum += w;
                const float *vt = v + ((size_t)kvh * T + t) * hd;
                for (uint32_t d = 0; d < hd; ++d) o[d] += w * (double)vt[d];
            }
            const double inv = 1.0 / sum;
            for (uint32_t d = 0; d < hd; ++d)
                out[(size_t)qh * hd + d] = (float)(o[d] * inv);
        }
    }
    free(logits); free(o);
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

static uint32_t g_parts_override = 0;

static uint32_t plan_parts(uint32_t N) {
    uint32_t parts = g_parts_override ? g_parts_override : ((N <= 2048u) ? 16u : 64u);
    if (parts < 1u) parts = 1u;
    if (parts > N) parts = N;
    return parts;
}

static void dequant_int8(const uint8_t *kc, const __fp16 *ks, const __fp16 *kmn_arr,
                         const uint8_t *vc, const __fp16 *vs, const __fp16 *vmn_arr,
                         size_t rows, uint32_t hd, uint32_t kvgrp,
                         float *kd, float *vd) {
    const uint32_t NG = hd / 128u;
    const uint32_t NGRP = hd / kvgrp;
    const uint32_t GPR = 128u / kvgrp;
    for (size_t row = 0; row < rows; ++row) {
        const uint8_t *kr = kc + row * hd;
        const uint8_t *vr = vc + row * hd;
        for (uint32_t g = 0; g < NG; ++g) {
            for (uint32_t grp = 0; grp < GPR; ++grp) {
                const size_t idx = row * NGRP + g * GPR + grp;
                const float ksc = f16_to_f32(ks[idx]);
                const float vsc = f16_to_f32(vs[idx]);
                const float kmn = f16_to_f32(kmn_arr[idx]);
                const float vmn = f16_to_f32(vmn_arr[idx]);
                for (uint32_t i = 0; i < kvgrp; ++i) {
                    const uint32_t d = g * 128u + grp * kvgrp + i;
                    kd[row * hd + d] = kmn + (float)kr[d] * ksc;
                    vd[row * hd + d] = vmn + (float)vr[d] * vsc;
                }
            }
        }
    }
}

static void dequant_q4(const uint8_t *kc, const __fp16 *ks,
                       const uint8_t *vc, const __fp16 *vs,
                       size_t rows, uint32_t hd, uint32_t kvgrp,
                       float *kd, float *vd) {
    const uint32_t NG = hd / 128u;
    const uint32_t NGRP = hd / kvgrp;
    const uint32_t GPR = 128u / kvgrp;
    const uint32_t rowbytes = hd / 2u;
    for (size_t row = 0; row < rows; ++row) {
        const uint8_t *kr = kc + row * rowbytes;
        const uint8_t *vr = vc + row * rowbytes;
        for (uint32_t g = 0; g < NG; ++g) {
            for (uint32_t grp = 0; grp < GPR; ++grp) {
                const size_t idx = row * NGRP + g * GPR + grp;
                const float ksc = f16_to_f32(ks[idx]);
                const float vsc = f16_to_f32(vs[idx]);
                for (uint32_t i = 0; i < kvgrp; ++i) {
                    const uint32_t d = g * 128u + grp * kvgrp + i;
                    const uint32_t b = d / 2u;
                    const uint32_t nib = d & 1u;
                    int x = (int)((kr[b] >> (4u * nib)) & 0xFu);
                    if (x >= 8) x -= 16;
                    int y = (int)((vr[b] >> (4u * nib)) & 0xFu);
                    if (y >= 8) y -= 16;
                    kd[row * hd + d] = (float)x * ksc;
                    vd[row * hd + d] = (float)y * vsc;
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, NULL, _IONBF, 0);
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) { fprintf(stderr, "kv_int8_bench: no Metal device\n"); return 1; }
        id<MTLCommandQueue> queue = [g_dev newCommandQueue];

        NSString *shader_path = @"shaders/mac/kv_int8_proto.metal";
        int quick = 0;
        int run_q4 = 0;
        for (int i = 1; i < argc; ++i) {
            if (strcmp(argv[i], "--quick") == 0) quick = 1;
            else if (strcmp(argv[i], "--q4") == 0) run_q4 = 1;
            else if (strcmp(argv[i], "--no-q4") == 0) run_q4 = 0;
            else if (strncmp(argv[i], "--hsg=", 6) == 0) g_hsg = (uint32_t)atoi(argv[i] + 6);
            else if (strncmp(argv[i], "--grp=", 6) == 0) g_kvgrp = (uint32_t)atoi(argv[i] + 6);
            else if (strncmp(argv[i], "--blk=", 6) == 0) g_blk_override = (uint32_t)atoi(argv[i] + 6);
            else if (strncmp(argv[i], "--parts=", 8) == 0) g_parts_override = (uint32_t)atoi(argv[i] + 8);
            else if (strcmp(argv[i], "--halfshared") == 0) g_smem_half = 1;
            else if (strcmp(argv[i], "--float-shared") == 0) g_smem_half = 0;
            else if (strncmp(argv[i], "--one=", 6) == 0) g_one_T = (uint32_t)atoi(argv[i] + 6);
            else if (strcmp(argv[i], "--no-parity") == 0) g_no_parity = 1;
            else shader_path = [NSString stringWithUTF8String:argv[i]];
        }
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:shader_path
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            fprintf(stderr, "kv_int8_bench: read %s: %s\n", shader_path.UTF8String,
                    err ? err.localizedDescription.UTF8String : "failed");
            return 1;
        }

        // Qwen3.6-35B-A3B full-attention: GQA 16/2, hd=256.
        // Gemma-4-26B-A4B full-attention: GQA 16/2, hd=512.
        // (Sliding layers are hd=256 GQA 16/8, capped at 1024.)
        typedef struct { uint32_t hd, nq, nkv, R, blk; const char *name; } Shape;
        const Shape shapes[2] = {
            { 256, 16, 2, 8, 8, "qwen3.6-hd256-gqa16/2" },
            { 512, 16, 2, 8, 4, "gemma4-full-hd512-gqa16/2" },
        };
        uint32_t Ns[4] = { 512, 2048, 8192, 16384 };
        uint32_t nT = quick ? 2u : 4u;
        if (g_one_T) { Ns[0] = g_one_T; nT = 1u; }

        printf("device: %s | run under flock -x /tmp/vein-gpu.lock\n", g_dev.name.UTF8String);
        double la[3] = {0, 0, 0};
        getloadavg(la, 3);
        printf("host load at start: %.2f %.2f %.2f | q4=%s hsg=%u grp=%u parts=%u\n",
               la[0], la[1], la[2], run_q4 ? "on" : "off", g_hsg, g_kvgrp, g_parts_override);
        printf("INT8 KV: affine per-(token,KV-head,group%u) scale+min, GQA R heads across %u "
               "simdgroups (%u heads/sg), cooperative shared-tile unpack, split-K + exact LSE reducer\n",
               g_kvgrp, 8u / g_hsg, g_hsg);
        printf("\n=== PARITY (max abs err vs CPU fp32 attention over same stored values) ===\n");
        printf("%-26s %-6s %-9s %-9s %-9s %-9s %-9s %-9s %-9s %-9s %-9s\n",
               "shape", "T", "fp16Par", "fp16E2e", "i8Par", "i8E2eMax", "i8E2eMean",
               "bf16Par", "bf16E2e", "q4Par", "q4E2e");

        double t_fp16[2][4], t_i8[2][4], t_bf[2][4], t_q4[2][4];
        memset(t_fp16, 0, sizeof(t_fp16)); memset(t_i8, 0, sizeof(t_i8));
        memset(t_bf, 0, sizeof(t_bf)); memset(t_q4, 0, sizeof(t_q4));

        int fail = 0;
        for (int si = 0; si < 2; ++si) {
            const Shape sh = shapes[si];
            const uint32_t blk = g_blk_override ? g_blk_override : sh.blk;
            Variant *v_f16 = compile_variant(src, sh.hd, sh.R, blk, 0, g_hsg, g_kvgrp);
            Variant *v_bf16 = compile_variant(src, sh.hd, sh.R, blk, 1, g_hsg, g_kvgrp);
            if (!v_f16 || !v_bf16) return 1;

            const float scale = 1.0f / sqrtf((float)sh.hd);
            const float scale_log2e = scale * 1.4426950408889634f;

            for (uint32_t ti = 0; ti < nT; ++ti) {
                const uint32_t T = Ns[ti];
                g_rng = 0x243f6a8885a308d3ULL ^ ((uint64_t)sh.hd << 40) ^
                        ((uint64_t)T << 8) ^ 0x55ULL;
                const size_t nkv_tok = (size_t)sh.nkv * T;
                const size_t kv_elems = nkv_tok * sh.hd;
                float *K = (float *)malloc(kv_elems * sizeof(float));
                float *V = (float *)malloc(kv_elems * sizeof(float));
                float *Q = (float *)malloc((size_t)sh.nq * sh.hd * sizeof(float));
                if (!K || !V || !Q) { fprintf(stderr, "alloc failed\n"); return 1; }
                for (uint32_t kvh = 0; kvh < sh.nkv; ++kvh) {
                    for (uint32_t t = 0; t < T; ++t) {
                        const float sc = 0.5f + 1.0f * urand();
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
                    const float alpha = (qh & 1u) ? 0.15f : 0.5f;
                    float *qr = Q + (size_t)qh * sh.hd;
                    for (uint32_t d = 0; d < sh.hd; ++d)
                        qr[d] = alpha * kt[d] + nrand();
                }

                // Original fp32 reference.
                const size_t out_n = (size_t)sh.nq * sh.hd;
                float *ref_f32 = (float *)malloc(out_n * sizeof(float));
                ref_attn_f32(Q, K, V, sh.nq, sh.nkv, T, sh.hd, scale, ref_f32);

                // Query buffers: half and bf16.
                __fp16 *q_f16 = (__fp16 *)malloc(out_n * sizeof(__fp16));
                uint16_t *q_bf16 = (uint16_t *)malloc(out_n * sizeof(uint16_t));
                for (size_t i = 0; i < out_n; ++i) {
                    q_f16[i] = (__fp16)Q[i];
                    q_bf16[i] = f32_to_bf16(Q[i]);
                }
                float *q_f16_f32 = (float *)malloc(out_n * sizeof(float));
                float *q_bf16_f32 = (float *)malloc(out_n * sizeof(float));
                for (size_t i = 0; i < out_n; ++i) {
                    q_f16_f32[i] = f16_to_f32(q_f16[i]);
                    q_bf16_f32[i] = bf16_to_f32(q_bf16[i]);
                }

                // Buffers.
                id<MTLBuffer> qf16b = mk_buf(out_n * 2);
                id<MTLBuffer> qbf16b = mk_buf(out_n * 2);
                memcpy(qf16b.contents, q_f16, out_n * 2);
                memcpy(qbf16b.contents, q_bf16, out_n * 2);

                __fp16 *fk_h = (__fp16 *)malloc(kv_elems * sizeof(__fp16));
                __fp16 *fv_h = (__fp16 *)malloc(kv_elems * sizeof(__fp16));
                float *fk_f32 = (float *)malloc(kv_elems * sizeof(float));
                float *fv_f32 = (float *)malloc(kv_elems * sizeof(float));
                for (size_t i = 0; i < kv_elems; ++i) {
                    fk_h[i] = (__fp16)K[i];
                    fv_h[i] = (__fp16)V[i];
                    fk_f32[i] = f16_to_f32(fk_h[i]);
                    fv_f32[i] = f16_to_f32(fv_h[i]);
                }
                id<MTLBuffer> fk = mk_buf(kv_elems * 2);
                id<MTLBuffer> fv = mk_buf(kv_elems * 2);
                memcpy(fk.contents, fk_h, kv_elems * 2);
                memcpy(fv.contents, fv_h, kv_elems * 2);

                id<MTLBuffer> kf = mk_buf(kv_elems * 4);
                id<MTLBuffer> vf = mk_buf(kv_elems * 4);
                memcpy(kf.contents, K, kv_elems * 4);
                memcpy(vf.contents, V, kv_elems * 4);

                id<MTLBuffer> kq8 = mk_buf(nkv_tok * sh.hd);
                id<MTLBuffer> vq8 = mk_buf(nkv_tok * sh.hd);
                const size_t ngrp = sh.hd / g_kvgrp;
                id<MTLBuffer> ks8 = mk_buf(nkv_tok * ngrp * 2);
                id<MTLBuffer> vs8 = mk_buf(nkv_tok * ngrp * 2);
                id<MTLBuffer> kmin8 = mk_buf(nkv_tok * ngrp * 2);
                id<MTLBuffer> vmin8 = mk_buf(nkv_tok * ngrp * 2);
                id<MTLBuffer> kq4 = mk_buf(nkv_tok * sh.hd / 2);
                id<MTLBuffer> vq4 = mk_buf(nkv_tok * sh.hd / 2);
                id<MTLBuffer> ks4 = mk_buf(nkv_tok * ngrp * 2);
                id<MTLBuffer> vs4 = mk_buf(nkv_tok * ngrp * 2);

                struct KvQuantParams qp = { (uint32_t)nkv_tok };
                if (run_sync(queue, ^(id<MTLCommandBuffer> cb) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:v_f16.quant];
                    [enc setBuffer:kf offset:0 atIndex:0];
                    [enc setBuffer:vf offset:0 atIndex:1];
                    [enc setBuffer:kq8 offset:0 atIndex:2];
                    [enc setBuffer:ks8 offset:0 atIndex:3];
                    [enc setBuffer:kmin8 offset:0 atIndex:4];
                    [enc setBuffer:vq8 offset:0 atIndex:5];
                    [enc setBuffer:vs8 offset:0 atIndex:6];
                    [enc setBuffer:vmin8 offset:0 atIndex:7];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(nkv_tok, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                })) return 1;
                if (run_sync(queue, ^(id<MTLCommandBuffer> cb) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:v_f16.q4quant];
                    [enc setBuffer:kf offset:0 atIndex:0];
                    [enc setBuffer:vf offset:0 atIndex:1];
                    [enc setBuffer:kq4 offset:0 atIndex:2];
                    [enc setBuffer:ks4 offset:0 atIndex:3];
                    [enc setBuffer:vq4 offset:0 atIndex:4];
                    [enc setBuffer:vs4 offset:0 atIndex:5];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(nkv_tok, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                })) return 1;

                const uint32_t nparts = plan_parts(T);
                id<MTLBuffer> opart = mk_buf((size_t)sh.nkv * nparts * sh.R * sh.hd * 4);
                id<MTLBuffer> mlpart = mk_buf((size_t)sh.nkv * nparts * sh.R * 2 * 4);
                id<MTLBuffer> outb = mk_buf(out_n * 4);

                Bufs *b = [Bufs new];
                b.qf16 = qf16b; b.qbf16 = qbf16b;
                b.fk = fk; b.fv = fv;
                b.kq8 = kq8; b.ks8 = ks8; b.kmin8 = kmin8;
                b.vq8 = vq8; b.vs8 = vs8; b.vmin8 = vmin8;
                b.kq4 = kq4; b.ks4 = ks4; b.vq4 = vq4; b.vs4 = vs4;
                b.opart = opart; b.mlpart = mlpart; b.out = outb;
                b.n_tgs = nparts; b.n_kv = sh.nkv; b.n_q = sh.nq;
                b.hd = sh.hd; b.R = sh.R; b.NSG = sh.R / g_hsg; b.nparts = nparts;
                struct KvInt8Params p;
                memset(&p, 0, sizeof(p));
                p.n_q = sh.nq; p.n_kv = sh.nkv; p.n_prefix = T; p.cap = T;
                p.chunk = (T + nparts - 1u) / nparts;
                p.nparts = nparts; p.scale_log2e = scale_log2e;
                b.p = p;

                float *gpu_out = (float *)malloc(out_n * sizeof(float));
                float *ref_dq = (float *)malloc(out_n * sizeof(float));

                double fp16_par = 0.0, fp16_e2e = 0.0, i8_par = 0.0, i8_e2e = 0.0, i8_e2e_mean = 0.0;
                double bf_par = 0.0, bf_e2e = 0.0, q4_par = 0.0, q4_e2e = 0.0;
                if (!g_no_parity) {
                // ---- FP16 parity ----
                if (run_sync(queue, ^(id<MTLCommandBuffer> cb) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_attn(enc, v_f16, b, p, 0);
                    [enc endEncoding];
                })) return 1;
                memcpy(gpu_out, outb.contents, out_n * 4);
                ref_attn_f32(q_f16_f32, fk_f32, fv_f32, sh.nq, sh.nkv, T, sh.hd, scale, ref_dq);
                double fp16_mean;
                diff_stats(gpu_out, ref_dq, out_n, &fp16_par, &fp16_mean);
                diff_stats(gpu_out, ref_f32, out_n, &fp16_e2e, &fp16_mean);

                // ---- INT8 fp16-Q parity ----
                if (run_sync(queue, ^(id<MTLCommandBuffer> cb) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_attn(enc, v_f16, b, p, 1);
                    [enc endEncoding];
                })) return 1;
                memcpy(gpu_out, outb.contents, out_n * 4);
                float *kd = (float *)malloc(kv_elems * sizeof(float));
                float *vd = (float *)malloc(kv_elems * sizeof(float));
                dequant_int8((const uint8_t *)kq8.contents, (const __fp16 *)ks8.contents,
                             (const __fp16 *)kmin8.contents,
                             (const uint8_t *)vq8.contents, (const __fp16 *)vs8.contents,
                             (const __fp16 *)vmin8.contents,
                             nkv_tok, sh.hd, g_kvgrp, kd, vd);
                ref_attn_f32(q_f16_f32, kd, vd, sh.nq, sh.nkv, T, sh.hd, scale, ref_dq);
                double i8_mean;
                diff_stats(gpu_out, ref_dq, out_n, &i8_par, &i8_mean);
                diff_stats(gpu_out, ref_f32, out_n, &i8_e2e, &i8_e2e_mean);

                // ---- INT8 bf16-Q parity ----
                if (run_sync(queue, ^(id<MTLCommandBuffer> cb) {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_attn(enc, v_bf16, b, p, 1);
                    [enc endEncoding];
                })) return 1;
                memcpy(gpu_out, outb.contents, out_n * 4);
                ref_attn_f32(q_bf16_f32, kd, vd, sh.nq, sh.nkv, T, sh.hd, scale, ref_dq);
                double bf_mean, bf_e2e_mean;
                diff_stats(gpu_out, ref_dq, out_n, &bf_par, &bf_mean);
                diff_stats(gpu_out, ref_f32, out_n, &bf_e2e, &bf_e2e_mean);

                // ---- Q4 parity ----
                if (run_q4) {
                    if (run_sync(queue, ^(id<MTLCommandBuffer> cb) {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        encode_attn(enc, v_f16, b, p, 2);
                        [enc endEncoding];
                    })) return 1;
                    memcpy(gpu_out, outb.contents, out_n * 4);
                    dequant_q4((const uint8_t *)kq4.contents, (const __fp16 *)ks4.contents,
                               (const uint8_t *)vq4.contents, (const __fp16 *)vs4.contents,
                               nkv_tok, sh.hd, g_kvgrp, kd, vd);
                    ref_attn_f32(q_f16_f32, kd, vd, sh.nq, sh.nkv, T, sh.hd, scale, ref_dq);
                    double q4_mean, q4_e2e_mean;
                    diff_stats(gpu_out, ref_dq, out_n, &q4_par, &q4_mean);
                    diff_stats(gpu_out, ref_f32, out_n, &q4_e2e, &q4_e2e_mean);
                }
                free(kd); free(vd);
                }
                printf("%-26s %-6u %-9.5f %-9.5f %-9.5f %-9.5f %-9.5f %-9.5f %-9.5f %-9.5f %-9.5f\n",
                       sh.name, T, fp16_par, fp16_e2e, i8_par, i8_e2e, i8_e2e_mean,
                       bf_par, bf_e2e, q4_par, q4_e2e);

                if (!(fp16_par <= 2e-3)) {
                    fprintf(stderr, "FAIL fp16 parity %s T=%u max=%.6f\n", sh.name, T, fp16_par);
                    fail = 1;
                }
                if (!(i8_par <= 2e-3 && i8_e2e <= 2e-2)) {
                    fprintf(stderr, "FAIL int8 parity %s T=%u par=%.6f e2e=%.6f\n",
                            sh.name, T, i8_par, i8_e2e);
                    fail = 1;
                }
                if (!(bf_par <= 2e-3 && bf_e2e <= 2e-2)) {
                    fprintf(stderr, "FAIL int8/bf16 parity %s T=%u par=%.6f e2e=%.6f\n",
                            sh.name, T, bf_par, bf_e2e);
                    fail = 1;
                }
                if (run_q4 && !(q4_par <= 5e-3)) {
                    fprintf(stderr, "FAIL q4 parity %s T=%u par=%.6f\n", sh.name, T, q4_par);
                    fail = 1;
                }

                // ---- Timing: interleaved, warm, median of 5 ----
                {
                    const int nrep = 5;
                    const int iters = (T <= 2048) ? 40 : 20;
                    warm_gpu(queue, v_f16, b, 0, 1.50);
                    warm_gpu(queue, v_f16, b, 1, 1.50);
                    double s_fp16[8], s_i8[8], s_bf[8], s_q4[8];
                    for (int rep = 0; rep < nrep; ++rep) {
                        s_fp16[rep] = bench_ops(queue, iters, v_f16, b, 0);
                        s_i8[rep] = bench_ops(queue, iters, v_f16, b, 1);
                        s_bf[rep] = bench_ops(queue, iters, v_bf16, b, 1);
                        if (run_q4) s_q4[rep] = bench_ops(queue, iters, v_f16, b, 2);
                    }
                    double fp16_ms = median(s_fp16, nrep);
                    double i8_ms = median(s_i8, nrep);
                    double bf_ms = median(s_bf, nrep);
                    double q4_ms = run_q4 ? median(s_q4, nrep) : 0.0;
                    t_fp16[si][ti] = fp16_ms;
                    t_i8[si][ti] = i8_ms;
                    t_bf[si][ti] = bf_ms;
                    t_q4[si][ti] = q4_ms;
                }

                free(gpu_out); free(ref_dq);
                free(ref_f32); free(q_f16); free(q_bf16);
                free(q_f16_f32); free(q_bf16_f32);
                free(fk_h); free(fv_h); free(fk_f32); free(fv_f32);
                free(K); free(V); free(Q);
            }
        }
        printf("\n=== TIMING (warm, median of 5, GPU ms/dispatch) ===\n");
        printf("%-26s %-6s %-9s %-9s %-8s %-9s %-9s %-9s %-8s %-9s\n",
               "shape", "T", "fp16ms", "i8ms", "i8x", "i8GB/s", "fp16GB/s",
               "q4ms", "q4x", "q4GB/s");
        for (int si = 0; si < 2; ++si) {
            const Shape sh = shapes[si];
            for (uint32_t ti = 0; ti < nT; ++ti) {
                const uint32_t T = Ns[ti];
                const double fp16_ms = t_fp16[si][ti];
                const double i8_ms = t_i8[si][ti];
                const double bf_ms = t_bf[si][ti];
                const double q4_ms = t_q4[si][ti];
                const double fp16_bytes = (double)sh.nkv * T * sh.hd * 2.0 * 2.0;
                const double i8_bytes = (double)sh.nkv * T * sh.hd * 1.0 * 2.0 +
                                        (double)sh.nkv * T * (sh.hd / g_kvgrp) * 4.0 * 2.0;
                const double q4_bytes = (double)sh.nkv * T * sh.hd * 0.5 * 2.0 +
                                        (double)sh.nkv * T * (sh.hd / g_kvgrp) * 2.0 * 2.0;
                printf("%-26s %-6u %-9.4f %-9.4f %-8.2f %-9.0f %-9.0f %-9.4f %-8.2f %-9.0f\n",
                       sh.name, T, fp16_ms, i8_ms, fp16_ms / i8_ms,
                       i8_bytes / (i8_ms * 1e6), fp16_bytes / (fp16_ms * 1e6),
                       q4_ms, (run_q4 && q4_ms > 0) ? fp16_ms / q4_ms : 0.0,
                       (run_q4 && q4_ms > 0) ? q4_bytes / (q4_ms * 1e6) : 0.0);
                printf("  bf16-Q int8: %.4fms (%.2fx vs fp16, %.0f GB/s)\n",
                       bf_ms, fp16_ms / bf_ms, i8_bytes / (bf_ms * 1e6));
            }
        }
        double la2[3] = {0, 0, 0};
        getloadavg(la2, 3);
        printf("host load at end: %.2f %.2f %.2f\n", la2[0], la2[1], la2[2]);
        printf(fail ? "RESULT: FAIL\n" : "RESULT: PASS\n");
        return fail ? 1 : 0;
    }
}
