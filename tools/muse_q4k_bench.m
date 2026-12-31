// E55 standalone prototype benchmark: native ggml Q4_K Metal kernels
// (decode GEMV + prefill TensorOps GEMM) on synthetic weights with CPU f32
// reference parity.
//
// Build:
//   clang++ -O2 -fobjc-arc -framework Foundation -framework Metal \
//     tools/muse_q4k_bench.m -o /tmp/muse_q4k_bench
// Run (GPU lock):
//   flock -x /tmp/vein-gpu.lock /tmp/muse_q4k_bench [shader-path]
// Exits non-zero on kernel parity failure or missing kernel/pipeline.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- half helpers ---------------------------------------------------------

static inline float f16_to_f32(uint16_t h) {
    __fp16 v;
    memcpy(&v, &h, 2);
    return (float)v;
}

static inline uint16_t f32_to_f16(float f) {
    __fp16 v = (__fp16)f;
    uint16_t h;
    memcpy(&h, &v, 2);
    return h;
}

// ---- deterministic RNG ----------------------------------------------------

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;

static uint64_t rng_next(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float rng_unit(void) {
    return (float)((rng_next() >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f;
}

// ---- ggml Q4_K reference (exact layout) ----------------------------------

static const uint32_t Q4K_BLOCK_BYTES = 144;
static const uint32_t Q4K_BLOCK_ELEMS = 256;

static inline void get_scale_min_k4(uint32_t j, const uint8_t *q,
                                    uint32_t *d, uint32_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Generate a synthetic Q4_K matrix (M x K, K multiple of 256). All 12 scale
// bytes and all 128 qs bytes are random, so every 6-bit scale/min packing path
// and both nibbles are exercised. d/dmin are chosen to give ~0.02 weight std.
static void gen_q4k(uint8_t *W, uint32_t M, uint32_t K, float d, float dmin, uint64_t seed) {
    g_rng = seed;
    const uint32_t nblocks = K / Q4K_BLOCK_ELEMS;
    const uint16_t dh = f32_to_f16(d);
    const uint16_t dmh = f32_to_f16(dmin);
    for (uint32_t row = 0; row < M; ++row) {
        for (uint32_t b = 0; b < nblocks; ++b) {
            uint8_t *blk = W + ((size_t)row * nblocks + b) * Q4K_BLOCK_BYTES;
            memcpy(blk, &dh, 2);
            memcpy(blk + 2, &dmh, 2);
            for (uint32_t i = 0; i < 12; ++i) blk[4 + i] = (uint8_t)rng_next();
            for (uint32_t i = 0; i < 128; ++i) blk[16 + i] = (uint8_t)rng_next();
        }
    }
}

static void dequant_row_q4_K(const uint8_t *row, uint32_t K, float *out) {
    const uint32_t nb = K / Q4K_BLOCK_ELEMS;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = row + (size_t)b * Q4K_BLOCK_BYTES;
        const float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        const float dmin = f16_to_f32((uint16_t)(blk[2] | (blk[3] << 8)));
        const uint8_t *scales = blk + 4;
        const uint8_t *q = blk + 16;
        for (uint32_t j = 0; j < 8; j += 2) {
            uint32_t sc, mn;
            get_scale_min_k4(j, scales, &sc, &mn);
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)mn;
            get_scale_min_k4(j + 1, scales, &sc, &mn);
            const float d2 = d * (float)sc;
            const float m2 = dmin * (float)mn;
            float *o = out + b * Q4K_BLOCK_ELEMS + j * 32;
            for (uint32_t l = 0; l < 32; ++l) o[l] = d1 * (float)(q[l] & 0xF) - m1;
            for (uint32_t l = 0; l < 32; ++l) o[32 + l] = d2 * (float)(q[l] >> 4) - m2;
            q += 32;
        }
    }
}

static float cpu_gemv_dot(const uint8_t *row, uint32_t K, const float *x) {
    float acc = 0.0f;
    const uint32_t nb = K / Q4K_BLOCK_ELEMS;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = row + (size_t)b * Q4K_BLOCK_BYTES;
        const float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
        const float dmin = f16_to_f32((uint16_t)(blk[2] | (blk[3] << 8)));
        const uint8_t *scales = blk + 4;
        const uint8_t *q = blk + 16;
        const float *xb = x + b * Q4K_BLOCK_ELEMS;
        for (uint32_t j = 0; j < 8; j += 2) {
            uint32_t sc, mn;
            get_scale_min_k4(j, scales, &sc, &mn);
            const float sd0 = d * (float)sc;
            const float sm0 = dmin * (float)mn;
            get_scale_min_k4(j + 1, scales, &sc, &mn);
            const float sd1 = d * (float)sc;
            const float sm1 = dmin * (float)mn;
            const float *x0 = xb + j * 32;
            const float *x1 = x0 + 32;
            for (uint32_t l = 0; l < 32; ++l) {
                const uint8_t qb = q[l];
                acc += (sd0 * (float)(qb & 0xF) - sm0) * x0[l];
                acc += (sd1 * (float)(qb >> 4) - sm1) * x1[l];
            }
            q += 32;
        }
    }
    return acc;
}

// ---- Metal setup ----------------------------------------------------------

struct GemvParams { uint32_t M, K, row_stride, pad; };
struct GemmTensorParams { uint32_t M, N, K, row_stride; };

static id<MTLDevice> g_dev;

static id<MTLBuffer> mk_buf(size_t bytes) {
    return [g_dev newBufferWithLength:(bytes ? bytes : 16) options:MTLResourceStorageModeShared];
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

static int run_once(id<MTLCommandQueue> q, id<MTLComputePipelineState> ps,
                         id<MTLBuffer> b0, id<MTLBuffer> b1, id<MTLBuffer> b2,
                         void *params, size_t plen, uint32_t gx, uint32_t gy, uint32_t tx) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:b0 offset:0 atIndex:0];
    [enc setBuffer:b1 offset:0 atIndex:1];
    [enc setBuffer:b2 offset:0 atIndex:2];
    [enc setBytes:params length:plen atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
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

static double bench_reps(id<MTLCommandQueue> q, id<MTLComputePipelineState> ps,
                         id<MTLBuffer> b0, id<MTLBuffer> b1, id<MTLBuffer> b2,
                         void *params, size_t plen, uint32_t gx, uint32_t gy,
                         uint32_t tx, int reps) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:b0 offset:0 atIndex:0];
    [enc setBuffer:b1 offset:0 atIndex:1];
    [enc setBuffer:b2 offset:0 atIndex:2];
    [enc setBytes:params length:plen atIndex:3];
    for (int i = 0; i < reps; ++i) {
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
    }
    [enc endEncoding];
    CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
    [cb commit];
    [cb waitUntilCompleted];
    double dt = CFAbsoluteTimeGetCurrent() - t0;
    if (cb.GPUStartTime > 0.0 && cb.GPUEndTime > cb.GPUStartTime) {
        dt = cb.GPUEndTime - cb.GPUStartTime;
    }
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "bench dispatch error: %s\n",
                cb.error ? cb.error.localizedDescription.UTF8String : "failed");
        return -1.0;
    }
    return dt;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median5(double *v, int n) {
    double tmp[8];
    for (int i = 0; i < n; ++i) tmp[i] = v[i];
    qsort(tmp, (size_t)n, sizeof(double), cmp_double);
    return tmp[n / 2];
}

// ---- parity checks --------------------------------------------------------

static int check_decode_parity(id<MTLCommandQueue> q, id<MTLComputePipelineState> pipe) {
    const uint32_t M = 6656, K = 6656;
    const uint32_t nblocks = K / Q4K_BLOCK_ELEMS;
    const uint32_t rs = nblocks * Q4K_BLOCK_BYTES;
    uint8_t *W = (uint8_t *)malloc((size_t)M * rs);
    float *X = (float *)malloc((size_t)K * sizeof(float));
    float *Ycpu = (float *)malloc((size_t)M * sizeof(float));
    if (!W || !X || !Ycpu) { fprintf(stderr, "decode parity alloc failed\n"); return 1; }
    gen_q4k(W, M, K, 1.0f / 16384.0f, 1.0f / 32768.0f, 0xE55D0E0CULL);
    for (uint32_t k = 0; k < K; ++k) X[k] = rng_unit();

    id<MTLBuffer> Wb = mk_buf((size_t)M * rs);
    id<MTLBuffer> Xb = mk_buf((size_t)K * sizeof(float));
    id<MTLBuffer> Yb = mk_buf((size_t)M * sizeof(float));
    memcpy(Wb.contents, W, (size_t)M * rs);
    memcpy(Xb.contents, X, (size_t)K * sizeof(float));
    struct GemvParams p = { M, K, rs, 0 };
    uint32_t gx = (M + 3) / 4;
    if (run_once(q, pipe, Wb, Xb, Yb, &p, sizeof(p), gx, 1, 128)) return 1;
    const float *Ygpu = (const float *)Yb.contents;

    double max_err = 0.0, max_ref = 0.0;
    for (uint32_t row = 0; row < M; ++row) {
        Ycpu[row] = cpu_gemv_dot(W + (size_t)row * rs, K, X);
        double e = fabs((double)Ygpu[row] - (double)Ycpu[row]);
        if (e > max_err) max_err = e;
        if (fabs((double)Ycpu[row]) > max_ref) max_ref = fabs((double)Ycpu[row]);
        if (!isfinite((double)Ygpu[row])) { fprintf(stderr, "decode NaN/Inf at row %u\n", row); return 1; }
    }
    printf("[parity] decode GEMV M=%u K=%u (full hidden shape): max_abs_err=%.3e  max_|ref|=%.4f  tol=1e-3  %s\n",
           M, K, max_err, max_ref, max_err <= 1e-3 ? "PASS" : "FAIL");
    free(W); free(X); free(Ycpu);
    return max_err <= 1e-3 ? 0 : 1;
}

static int check_prefill_parity(id<MTLCommandQueue> q, id<MTLComputePipelineState> pipe) {
    const uint32_t M = 256, N = 128, K = 6656;
    const uint32_t nblocks = K / Q4K_BLOCK_ELEMS;
    const uint32_t rs = nblocks * Q4K_BLOCK_BYTES;
    uint8_t *W = (uint8_t *)malloc((size_t)M * rs);
    float *Xf = (float *)malloc((size_t)N * K * sizeof(float));
    float *Xh = (float *)malloc((size_t)N * K * sizeof(float));
    uint16_t *Xhalf = (uint16_t *)malloc((size_t)N * K * sizeof(uint16_t));
    float *Ycpu = (float *)malloc((size_t)N * M * sizeof(float));
    float *Ygpu = (float *)malloc((size_t)N * M * sizeof(float));
    float *Wf = (float *)malloc((size_t)M * K * sizeof(float));
    if (!W || !Xf || !Xh || !Xhalf || !Ycpu || !Ygpu || !Wf) {
        fprintf(stderr, "prefill parity alloc failed\n"); return 1;
    }
    gen_q4k(W, M, K, 1.0f / 16384.0f, 1.0f / 32768.0f, 0xE55F4E11ULL);
    g_rng = 0xE55AC71ULL;
    for (size_t i = 0; i < (size_t)N * K; ++i) {
        float v = 0.5f * rng_unit();
        Xf[i] = v;
        uint16_t h = f32_to_f16(v);
        Xhalf[i] = h;
        Xh[i] = f16_to_f32(h);
    }
    for (uint32_t row = 0; row < M; ++row) {
        dequant_row_q4_K(W + (size_t)row * rs, K, Wf + (size_t)row * K);
    }
    for (uint32_t n = 0; n < N; ++n) {
        const float *xn = Xh + (size_t)n * K;
        for (uint32_t m = 0; m < M; ++m) {
            const float *wm = Wf + (size_t)m * K;
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += wm[k] * xn[k];
            Ycpu[(size_t)n * M + m] = acc;
        }
    }

    id<MTLBuffer> Wb = mk_buf((size_t)M * rs);
    id<MTLBuffer> Xb = mk_buf((size_t)N * K * sizeof(uint16_t));
    id<MTLBuffer> Yb = mk_buf((size_t)N * M * sizeof(float));
    memcpy(Wb.contents, W, (size_t)M * rs);
    memcpy(Xb.contents, Xhalf, (size_t)N * K * sizeof(uint16_t));
    struct GemmTensorParams p = { M, N, K, rs };
    uint32_t gx = (M + 63) / 64, gy = (N + 127) / 128;
    if (run_once(q, pipe, Wb, Xb, Yb, &p, sizeof(p), gx, gy, 128)) return 1;
    memcpy(Ygpu, Yb.contents, (size_t)N * M * sizeof(float));

    double max_err = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < (size_t)N * M; ++i) {
        double e = fabs((double)Ygpu[i] - (double)Ycpu[i]);
        if (e > max_err) max_err = e;
        if (fabs((double)Ycpu[i]) > max_ref) max_ref = fabs((double)Ycpu[i]);
        if (!isfinite((double)Ygpu[i])) { fprintf(stderr, "prefill NaN/Inf at %zu\n", i); return 1; }
    }
    printf("[parity] prefill TensorOps M=%u N=%u K=%u: max_abs_err=%.3e  max_|ref|=%.4f  tol=1e-3  %s\n",
           M, N, K, max_err, max_ref, max_err <= 1e-3 ? "PASS" : "FAIL");
    free(W); free(Xf); free(Xh); free(Xhalf); free(Ycpu); free(Ygpu); free(Wf);
    return max_err <= 1e-3 ? 0 : 1;
}

// ---- benchmarks -----------------------------------------------------------

static void bench_decode(id<MTLCommandQueue> q, id<MTLComputePipelineState> pipe,
                         uint32_t M, uint32_t K) {
    const uint32_t nblocks = K / Q4K_BLOCK_ELEMS;
    const uint32_t rs = nblocks * Q4K_BLOCK_BYTES;
    const double wbytes = (double)M * rs;
    const double bytes = wbytes + (double)K * 4.0 + (double)M * 4.0;
    uint8_t *W = (uint8_t *)malloc((size_t)M * rs);
    float *X = (float *)malloc((size_t)K * sizeof(float));
    if (!W || !X) { fprintf(stderr, "decode bench alloc failed\n"); return; }
    gen_q4k(W, M, K, 1.0f / 16384.0f, 1.0f / 32768.0f, 0xD0C0DE00ULL + M + K);
    g_rng = 0xD0C0DE01ULL;
    for (uint32_t k = 0; k < K; ++k) X[k] = rng_unit();
    id<MTLBuffer> Wb = mk_buf((size_t)M * rs);
    id<MTLBuffer> Xb = mk_buf((size_t)K * sizeof(float));
    id<MTLBuffer> Yb = mk_buf((size_t)M * sizeof(float));
    memcpy(Wb.contents, W, (size_t)M * rs);
    memcpy(Xb.contents, X, (size_t)K * sizeof(float));
    struct GemvParams p = { M, K, rs, 0 };
    const uint32_t gx = (M + 3) / 4;

    int warm_reps = (int)ceil(20.0e9 / wbytes);
    if (warm_reps < 20) warm_reps = 20;
    if (warm_reps > 5000) warm_reps = 5000;
    bench_reps(q, pipe, Wb, Xb, Yb, &p, sizeof(p), gx, 1, 128, warm_reps);

    int reps = (int)ceil(2.0e9 / wbytes);
    if (reps < 10) reps = 10;
    if (reps > 500) reps = 500;
    double ms[5];
    for (int t = 0; t < 5; ++t) {
        double dt = bench_reps(q, pipe, Wb, Xb, Yb, &p, sizeof(p), gx, 1, 128, reps);
        if (dt < 0) return;
        ms[t] = dt * 1000.0 / (double)reps;
    }
    double med = median5(ms, 5);
    double gbs = bytes / (med * 1.0e-3) / 1.0e9;
    printf("[decode] M=%u K=%u  %.3f ms/dispatch  %.2f GB/s (weight %.2f GB/s)  %.1f%% of 121.6 GB/s DRAM roof\n",
           M, K, med, gbs, wbytes / (med * 1.0e-3) / 1.0e9, gbs / 121.6 * 100.0);
    free(W); free(X);
}

static void bench_prefill(id<MTLCommandQueue> q, id<MTLComputePipelineState> pipe,
                          uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t nblocks = K / Q4K_BLOCK_ELEMS;
    const uint32_t rs = nblocks * Q4K_BLOCK_BYTES;
    const double flops = 2.0 * (double)M * N * K;
    uint8_t *W = (uint8_t *)malloc((size_t)M * rs);
    uint16_t *X = (uint16_t *)malloc((size_t)N * K * sizeof(uint16_t));
    if (!W || !X) { fprintf(stderr, "prefill bench alloc failed\n"); return; }
    gen_q4k(W, M, K, 1.0f / 16384.0f, 1.0f / 32768.0f, 0xBEEF0000ULL + M + N + K);
    g_rng = 0xBEEF0001ULL;
    for (size_t i = 0; i < (size_t)N * K; ++i) X[i] = f32_to_f16(0.5f * rng_unit());
    id<MTLBuffer> Wb = mk_buf((size_t)M * rs);
    id<MTLBuffer> Xb = mk_buf((size_t)N * K * sizeof(uint16_t));
    id<MTLBuffer> Yb = mk_buf((size_t)N * M * sizeof(float));
    memcpy(Wb.contents, W, (size_t)M * rs);
    memcpy(Xb.contents, X, (size_t)N * K * sizeof(uint16_t));
    struct GemmTensorParams p = { M, N, K, rs };
    const uint32_t gx = (M + 63) / 64, gy = (N + 127) / 128;

    int warm_reps = (int)ceil(1.5e12 / flops);
    if (warm_reps < 5) warm_reps = 5;
    if (warm_reps > 2000) warm_reps = 2000;
    bench_reps(q, pipe, Wb, Xb, Yb, &p, sizeof(p), gx, gy, 128, warm_reps);

    int reps = (int)ceil(0.25e12 / flops);
    if (reps < 3) reps = 3;
    if (reps > 500) reps = 500;
    double ms[5];
    for (int t = 0; t < 5; ++t) {
        double dt = bench_reps(q, pipe, Wb, Xb, Yb, &p, sizeof(p), gx, gy, 128, reps);
        if (dt < 0) return;
        ms[t] = dt * 1000.0 / (double)reps;
    }
    double med = median5(ms, 5);
    double tflops = flops / (med * 1.0e-3) / 1.0e12;
    printf("[prefill] M=%u N=%u K=%u  %.3f ms/dispatch  %.2f TFLOPS\n", M, N, K, med, tflops);
    free(W); free(X);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSString *shaderPath = argc > 1
            ? [NSString stringWithUTF8String:argv[1]]
            : @"shaders/mac/muse_q4k_proto.metal";
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) { fprintf(stderr, "no Metal device\n"); return 2; }
        printf("device: %s\n", g_dev.name.UTF8String);

        NSError *e = nil;
        NSString *src = [NSString stringWithContentsOfFile:shaderPath
                                                  encoding:NSUTF8StringEncoding error:&e];
        if (!src) {
            fprintf(stderr, "read %s: %s\n", shaderPath.UTF8String,
                    e ? e.localizedDescription.UTF8String : "failed");
            return 2;
        }
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:opts error:&e];
        if (!lib) {
            fprintf(stderr, "compile %s: %s\n", shaderPath.UTF8String,
                    e ? e.localizedDescription.UTF8String : "failed");
            return 2;
        }
        id<MTLComputePipelineState> p_gemv = make_pipe(lib, @"gemv_q4k_f32x");
        id<MTLComputePipelineState> p_gemm = make_pipe(lib, @"gemm_tensor_q4k");
        if (!p_gemv || !p_gemm) return 2;
        id<MTLCommandQueue> q = [g_dev newCommandQueue];
        if (!q) { fprintf(stderr, "no command queue\n"); return 2; }

        int rc = 0;
        rc |= check_decode_parity(q, p_gemv);
        rc |= check_prefill_parity(q, p_gemm);

        printf("\n-- decode benchmarks (warm clock, median of 5 trials) --\n");
        bench_decode(q, p_gemv, 6656, 6656);
        bench_decode(q, p_gemv, 19968, 6656);
        bench_decode(q, p_gemv, 6656, 19968);

        printf("\n-- prefill TensorOps benchmarks (warm clock, median of 5 trials) --\n");
        bench_prefill(q, p_gemm, 6656, 128, 6656);
        bench_prefill(q, p_gemm, 6656, 512, 6656);

        if (rc != 0) {
            fprintf(stderr, "\nPARITY FAILURE\n");
            return 1;
        }
        printf("\nparity PASS\n");
        return 0;
    }
}
