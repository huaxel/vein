// E25 standalone prototype benchmark: INT8 prefill path for synthetic GGUF
// Q4_0 weights (per-row W8A8 unpack + per-row activation quant + int8xint8
// Metal 4 TensorOps matmul2d), with CPU f32 reference parity and same-machine
// fp16 Q4_0 TensorOps baseline.
//
// Build:
//   clang++ -O2 -fobjc-arc -framework Foundation -framework Metal \
//     tools/int8_prefill_bench.m -o /tmp/int8_prefill_bench
// Run (GPU lock):
//   flock -x /tmp/vein-gpu.lock /tmp/int8_prefill_bench [shader-path]
// Exits non-zero on parity failure or missing kernel/pipeline.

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

// ---- synthetic GGUF Q4_0 weights -----------------------------------------
// Block layout: 18 bytes = f16 d (2 bytes) + qs[16]. Element i (0..15) is the
// low nibble of qs[i]; element 16+i is the high nibble of qs[i]. Dequant:
// w = d * (q - 8). Per-block d varies so the per-row scale is exercised.

static const uint32_t Q4_0_BLOCK_BYTES = 18;
static const uint32_t Q4_0_BLOCK_ELEMS = 32;

static void gen_q4_0(uint8_t *W, uint32_t M, uint32_t K, uint64_t seed) {
    g_rng = seed;
    const uint32_t nb = K / Q4_0_BLOCK_ELEMS;
    for (uint32_t row = 0; row < M; ++row) {
        for (uint32_t b = 0; b < nb; ++b) {
            uint8_t *blk = W + ((size_t)row * nb + b) * Q4_0_BLOCK_BYTES;
            float d = 0.002f + 0.004f * (float)((rng_next() >> 40) * (1.0 / 16777216.0));
            uint16_t dh = f32_to_f16(d);
            memcpy(blk, &dh, 2);
            for (uint32_t i = 0; i < 16; ++i) blk[2 + i] = (uint8_t)rng_next();
        }
    }
}

static void dequant_row_q4_0(const uint8_t *row, uint32_t K, float *out) {
    const uint32_t nb = K / Q4_0_BLOCK_ELEMS;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = row + (size_t)b * Q4_0_BLOCK_BYTES;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = f16_to_f32(dh);
        float *o = out + (size_t)b * 32u;
        for (uint32_t i = 0; i < 16; ++i) {
            const uint8_t q = blk[2 + i];
            o[i] = d * ((float)(q & 0xFu) - 8.0f);
            o[16 + i] = d * ((float)(q >> 4u) - 8.0f);
        }
    }
}

static float row_scale_q4_0(const uint8_t *row, uint32_t K) {
    const uint32_t nb = K / Q4_0_BLOCK_ELEMS;
    float max_d = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = row + (size_t)b * Q4_0_BLOCK_BYTES;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = fabsf(f16_to_f32(dh));
        if (d > max_d) max_d = d;
    }
    float s = (max_d * 8.0f) / 127.0f;
    if (!(s > 0.0f)) s = 1.0f;
    return s;
}

static inline int quant_i8(float v) {
    float c = v;
    if (c > 127.0f) c = 127.0f;
    if (c < -127.0f) c = -127.0f;
    return (int)rintf(c);
}

// ---- Metal setup ----------------------------------------------------------

struct Int8Params { uint32_t M, N, K, row_stride; };
struct BaselineParams { uint32_t M, N, K, row_stride; };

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

// ---- encoders -------------------------------------------------------------

static void enc_row_scale(id<MTLComputeCommandEncoder> enc,
                          id<MTLComputePipelineState> ps,
                          id<MTLBuffer> Wb, id<MTLBuffer> wsb,
                          const struct Int8Params *p, uint32_t M) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:Wb offset:0 atIndex:0];
    [enc setBuffer:wsb offset:0 atIndex:1];
    [enc setBytes:p length:sizeof(*p) atIndex:2];
    // 32 lanes per row, 4 rows per 128-thread threadgroup.
    uint32_t gx = (M + 3u) / 4u;
    [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_unpack(id<MTLComputeCommandEncoder> enc,
                       id<MTLComputePipelineState> ps,
                       id<MTLBuffer> Wb, id<MTLBuffer> wsb, id<MTLBuffer> W8b,
                       const struct Int8Params *p) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:Wb offset:0 atIndex:0];
    [enc setBuffer:wsb offset:0 atIndex:1];
    [enc setBuffer:W8b offset:0 atIndex:2];
    [enc setBytes:p length:sizeof(*p) atIndex:3];
    // 4 threads per Q4_0 block.
    uint64_t total = (uint64_t)p->M * (p->K / 32u) * 4u;
    uint32_t gx = (uint32_t)((total + 255u) / 256u);
    [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_quant_a(id<MTLComputeCommandEncoder> enc,
                        id<MTLComputePipelineState> ps,
                        id<MTLBuffer> Ab, id<MTLBuffer> A8b, id<MTLBuffer> asb,
                        const struct Int8Params *p) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:Ab offset:0 atIndex:0];
    [enc setBuffer:A8b offset:0 atIndex:1];
    [enc setBuffer:asb offset:0 atIndex:2];
    [enc setBytes:p length:sizeof(*p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(p->N, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_gemm_i8(id<MTLComputeCommandEncoder> enc,
                        id<MTLComputePipelineState> ps,
                        id<MTLBuffer> A8b, id<MTLBuffer> W8b,
                        id<MTLBuffer> asb, id<MTLBuffer> wsb, id<MTLBuffer> Yb,
                        const struct Int8Params *p) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:A8b offset:0 atIndex:0];
    [enc setBuffer:W8b offset:0 atIndex:1];
    [enc setBuffer:asb offset:0 atIndex:2];
    [enc setBuffer:wsb offset:0 atIndex:3];
    [enc setBuffer:Yb offset:0 atIndex:4];
    [enc setBytes:p length:sizeof(*p) atIndex:5];
    uint32_t gx = (p->M + 63u) / 64u;
    uint32_t gy = (p->N + 127u) / 128u;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_gemm_fp16(id<MTLComputeCommandEncoder> enc,
                          id<MTLComputePipelineState> ps,
                          id<MTLBuffer> Wb, id<MTLBuffer> Xhb, id<MTLBuffer> Yb,
                          const struct BaselineParams *p) {
    [enc setComputePipelineState:ps];
    [enc setBuffer:Wb offset:0 atIndex:0];
    [enc setBuffer:Xhb offset:0 atIndex:1];
    [enc setBuffer:Yb offset:0 atIndex:2];
    [enc setBytes:p length:sizeof(*p) atIndex:3];
    uint32_t gx = (p->M + 31u) / 32u;
    uint32_t gy = (p->N + 127u) / 128u;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// ---- command / benchmark helpers -----------------------------------------

static double bench_block(id<MTLCommandQueue> q, int reps,
                          void (^encode)(id<MTLComputeCommandEncoder>)) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (int i = 0; i < reps; ++i) encode(enc);
    [enc endEncoding];
    CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
    [cb commit];
    [cb waitUntilCompleted];
    double dt = CFAbsoluteTimeGetCurrent() - t0;
    if (cb.GPUStartTime > 0.0 && cb.GPUEndTime > cb.GPUStartTime) {
        dt = cb.GPUEndTime - cb.GPUStartTime;
    }
    if (cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "dispatch error: %s\n",
                cb.error ? cb.error.localizedDescription.UTF8String : "failed");
        return -1.0;
    }
    return dt;
}

static int run_once(id<MTLCommandQueue> q,
                    void (^encode)(id<MTLComputeCommandEncoder>)) {
    double dt = bench_block(q, 1, encode);
    return dt < 0.0 ? 1 : 0;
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

static int reps_for_flops(double flops) {
    int r = (int)ceil(0.25e12 / flops);
    if (r < 3) r = 3;
    if (r > 200) r = 200;
    return r;
}

static int warm_for_flops(double flops) {
    int r = (int)ceil(1.0e12 / flops);
    if (r < 8) r = 8;
    if (r > 300) r = 300;
    return r;
}

static int reps_for_bytes(double bytes) {
    int r = (int)ceil(2.0e9 / bytes);
    if (r < 10) r = 10;
    if (r > 400) r = 400;
    return r;
}

// ---- parity check ---------------------------------------------------------

static int check_parity(id<MTLCommandQueue> q,
                        id<MTLComputePipelineState> p_row_scale,
                        id<MTLComputePipelineState> p_unpack,
                        id<MTLComputePipelineState> p_quant,
                        id<MTLComputePipelineState> p_gemm_i8,
                        id<MTLComputePipelineState> p_gemm_fp16,
                        uint32_t M, uint32_t N, uint32_t K, uint64_t seed) {
    const uint32_t nb = K / Q4_0_BLOCK_ELEMS;
    const uint32_t rs = nb * Q4_0_BLOCK_BYTES;
    uint8_t *W = (uint8_t *)malloc((size_t)M * rs);
    float *A = (float *)malloc((size_t)N * K * sizeof(float));
    float *Aq = (float *)malloc((size_t)N * K * sizeof(float));
    int8_t *A8 = (int8_t *)malloc((size_t)N * K);
    float *as = (float *)malloc((size_t)N * sizeof(float));
    float *ws = (float *)malloc((size_t)M * sizeof(float));
    float *Wf = (float *)malloc((size_t)M * K * sizeof(float));
    int8_t *W8 = (int8_t *)malloc((size_t)M * K);
    float *Wqf = (float *)malloc((size_t)M * K * sizeof(float));
    float *Ygpu = (float *)malloc((size_t)N * M * sizeof(float));
    float *YrefA = (float *)malloc((size_t)N * M * sizeof(float));
    float *YrefB = (float *)malloc((size_t)N * M * sizeof(float));
    uint16_t *Xhalf = (uint16_t *)malloc((size_t)N * K * sizeof(uint16_t));
    if (!W || !A || !Aq || !A8 || !as || !ws || !Wf || !W8 || !Wqf ||
        !Ygpu || !YrefA || !YrefB || !Xhalf) {
        fprintf(stderr, "parity alloc failed\n");
        return 1;
    }

    gen_q4_0(W, M, K, seed);
    g_rng = seed ^ 0xA5A5A5A5ULL;
    for (size_t i = 0; i < (size_t)N * K; ++i) {
        float v = 0.5f * rng_unit();
        A[i] = v;
        Xhalf[i] = f32_to_f16(v);
    }

    // CPU reference: exact 4-bit dequant + per-row symmetric weight quant (W8)
    // and per-row activation quant (A8).
    for (uint32_t row = 0; row < M; ++row) {
        const uint8_t *wrow = W + (size_t)row * rs;
        dequant_row_q4_0(wrow, K, Wf + (size_t)row * K);
        ws[row] = row_scale_q4_0(wrow, K);
        const float inv = 1.0f / ws[row];
        for (uint32_t k = 0; k < K; ++k) {
            int q = quant_i8(Wf[(size_t)row * K + k] * inv);
            W8[(size_t)row * K + k] = (int8_t)q;
            Wqf[(size_t)row * K + k] = (float)q * ws[row];
        }
    }
    for (uint32_t row = 0; row < N; ++row) {
        const float *arow = A + (size_t)row * K;
        float amax = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            float v = fabsf(arow[k]);
            if (v > amax) amax = v;
        }
        float s = amax / 127.0f;
        if (!(s > 0.0f)) s = 1.0f;
        as[row] = s;
        const float inv = 1.0f / s;
        for (uint32_t k = 0; k < K; ++k) {
            int q = quant_i8(arow[k] * inv);
            A8[(size_t)row * K + k] = (int8_t)q;
            Aq[(size_t)row * K + k] = (float)q * s;
        }
    }

    // Ref A: dequantized f32 Q4_0 weights x quantized-dequantized activations
    // (W4A8 reference matching "4-bit dequant + activation quantization").
    // Ref B: int8-quantized weights x quantized activations (bit-exact W8A8).
    for (uint32_t n = 0; n < N; ++n) {
        const float *an = Aq + (size_t)n * K;
        for (uint32_t m = 0; m < M; ++m) {
            const float *wf = Wf + (size_t)m * K;
            const float *wq = Wqf + (size_t)m * K;
            float accA = 0.0f, accB = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                accA += wf[k] * an[k];
                accB += wq[k] * an[k];
            }
            YrefA[(size_t)n * M + m] = accA;
            YrefB[(size_t)n * M + m] = accB;
        }
    }

    id<MTLBuffer> Wb = mk_buf((size_t)M * rs);
    id<MTLBuffer> wsb = mk_buf((size_t)M * sizeof(float));
    id<MTLBuffer> W8b = mk_buf((size_t)M * K);
    id<MTLBuffer> Ab = mk_buf((size_t)N * K * sizeof(float));
    id<MTLBuffer> A8b = mk_buf((size_t)N * K);
    id<MTLBuffer> asb = mk_buf((size_t)N * sizeof(float));
    id<MTLBuffer> Yb = mk_buf((size_t)N * M * sizeof(float));
    id<MTLBuffer> Xhb = mk_buf((size_t)N * K * sizeof(uint16_t));
    memcpy(Wb.contents, W, (size_t)M * rs);
    memcpy(Ab.contents, A, (size_t)N * K * sizeof(float));
    memcpy(Xhb.contents, Xhalf, (size_t)N * K * sizeof(uint16_t));

    struct Int8Params p = { M, N, K, rs };
    int rc = run_once(q, ^(id<MTLComputeCommandEncoder> enc) {
        enc_row_scale(enc, p_row_scale, Wb, wsb, &p, M);
        enc_unpack(enc, p_unpack, Wb, wsb, W8b, &p);
        enc_quant_a(enc, p_quant, Ab, A8b, asb, &p);
        enc_gemm_i8(enc, p_gemm_i8, A8b, W8b, asb, wsb, Yb, &p);
    });
    if (rc) return 1;
    memcpy(Ygpu, Yb.contents, (size_t)N * M * sizeof(float));

    double maxA = 0.0, maxB = 0.0, refmax = 0.0, sumsqA = 0.0, sumsqRef = 0.0;
    for (size_t i = 0; i < (size_t)N * M; ++i) {
        if (!isfinite(Ygpu[i])) { fprintf(stderr, "int8 NaN/Inf at %zu\n", i); return 1; }
        double r = (double)YrefA[i];
        double eA = fabs((double)Ygpu[i] - r);
        double eB = fabs((double)Ygpu[i] - (double)YrefB[i]);
        if (eA > maxA) maxA = eA;
        if (eB > maxB) maxB = eB;
        if (fabs(r) > refmax) refmax = fabs(r);
        sumsqA += eA * eA;
        sumsqRef += r * r;
    }
    double relA = maxA / (refmax > 0.0 ? refmax : 1.0);
    double rmsA = sqrt(sumsqA) / (sqrt(sumsqRef) > 0.0 ? sqrt(sumsqRef) : 1.0);
    double relB = maxB / (refmax > 0.0 ? refmax : 1.0);
    printf("[parity] int8 W8A8 M=%u N=%u K=%u: max_abs_err=%.3e max_|ref|=%.4f\n",
           M, N, K, maxA, refmax);
    printf("         vs W4A8 f32-dequant ref: rel_max=%.3e rel_rms=%.3e tol=1e-2 %s\n",
           relA, rmsA, (relA <= 1e-2 && rmsA <= 1e-2) ? "PASS" : "FAIL");
    printf("         vs W8A8 int8-quant ref: rel_max=%.3e tol=1e-3 %s\n",
           relB, relB <= 1e-3 ? "PASS" : "FAIL");
    int ok = (relA <= 1e-2 && rmsA <= 1e-2 && relB <= 1e-3);

    // Also check the fp16 baseline kernel parity (half activations, f32 dequant
    // weights) against a CPU reference.
    struct BaselineParams bp = { M, N, K, rs };
    rc = run_once(q, ^(id<MTLComputeCommandEncoder> enc) {
        enc_gemm_fp16(enc, p_gemm_fp16, Wb, Xhb, Yb, &bp);
    });
    if (rc) return 1;
    memcpy(Ygpu, Yb.contents, (size_t)N * M * sizeof(float));
    double maxF = 0.0, refmaxF = 0.0;
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t m = 0; m < M; ++m) {
            const float *wf = Wf + (size_t)m * K;
            const uint16_t *xh = Xhalf + (size_t)n * K;
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += wf[k] * f16_to_f32(xh[k]);
            double e = fabs((double)Ygpu[(size_t)n * M + m] - (double)acc);
            if (e > maxF) maxF = e;
            if (fabs((double)acc) > refmaxF) refmaxF = fabs((double)acc);
        }
    }
    double relF = maxF / (refmaxF > 0.0 ? refmaxF : 1.0);
    printf("[parity] fp16 Q4_0 n64 M=%u N=%u K=%u: rel_max=%.3e tol=1e-2 %s\n",
           M, N, K, relF, relF <= 1e-2 ? "PASS" : "FAIL");
    if (relF > 1e-2) ok = 0;

    free(W); free(A); free(Aq); free(A8); free(as); free(ws);
    free(Wf); free(W8); free(Wqf); free(Ygpu); free(YrefA); free(YrefB); free(Xhalf);
    return ok ? 0 : 1;
}

// ---- benchmark ------------------------------------------------------------

static void bench_shape(id<MTLCommandQueue> q,
                        id<MTLComputePipelineState> p_row_scale,
                        id<MTLComputePipelineState> p_unpack,
                        id<MTLComputePipelineState> p_quant,
                        id<MTLComputePipelineState> p_gemm_i8,
                        id<MTLComputePipelineState> p_gemm_fp16,
                        uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t nb = K / Q4_0_BLOCK_ELEMS;
    const uint32_t rs = nb * Q4_0_BLOCK_BYTES;
    const double flops = 2.0 * (double)M * N * K;
    const double wbytes = (double)M * rs;          // 4.5 bpw Q4_0 weight bytes
    const double scratch_bytes = (double)M * K;    // int8 unpacked scratch
    const double a_bytes = (double)N * K * 4.0;    // f32 activations
    uint8_t *W = (uint8_t *)malloc((size_t)M * rs);
    float *A = (float *)malloc((size_t)N * K * sizeof(float));
    uint16_t *Xh = (uint16_t *)malloc((size_t)N * K * sizeof(uint16_t));
    if (!W || !A || !Xh) { fprintf(stderr, "bench alloc failed\n"); return; }
    gen_q4_0(W, M, K, 0xBEEF0000ULL + M + N + K);
    g_rng = 0xBEEF0001ULL + M + K;
    for (size_t i = 0; i < (size_t)N * K; ++i) {
        float v = 0.5f * rng_unit();
        A[i] = v;
        Xh[i] = f32_to_f16(v);
    }

    id<MTLBuffer> Wb = mk_buf((size_t)M * rs);
    id<MTLBuffer> wsb = mk_buf((size_t)M * sizeof(float));
    id<MTLBuffer> W8b = mk_buf((size_t)M * K);
    id<MTLBuffer> Ab = mk_buf((size_t)N * K * sizeof(float));
    id<MTLBuffer> A8b = mk_buf((size_t)N * K);
    id<MTLBuffer> asb = mk_buf((size_t)N * sizeof(float));
    id<MTLBuffer> Yb = mk_buf((size_t)N * M * sizeof(float));
    id<MTLBuffer> Xhb = mk_buf((size_t)N * K * sizeof(uint16_t));
    memcpy(Wb.contents, W, (size_t)M * rs);
    memcpy(Ab.contents, A, (size_t)N * K * sizeof(float));
    memcpy(Xhb.contents, Xh, (size_t)N * K * sizeof(uint16_t));

    struct Int8Params p = { M, N, K, rs };
    struct BaselineParams bp = { M, N, K, rs };

    // Populate scratch once and run one full pass for validity/warmup.
    if (run_once(q, ^(id<MTLComputeCommandEncoder> enc) {
        enc_row_scale(enc, p_row_scale, Wb, wsb, &p, M);
        enc_unpack(enc, p_unpack, Wb, wsb, W8b, &p);
        enc_quant_a(enc, p_quant, Ab, A8b, asb, &p);
        enc_gemm_i8(enc, p_gemm_i8, A8b, W8b, asb, wsb, Yb, &p);
    })) return;

    // Warm clock with full-path iterations.
    int warm = warm_for_flops(flops);
    if (bench_block(q, warm, ^(id<MTLComputeCommandEncoder> enc) {
        enc_row_scale(enc, p_row_scale, Wb, wsb, &p, M);
        enc_unpack(enc, p_unpack, Wb, wsb, W8b, &p);
        enc_quant_a(enc, p_quant, Ab, A8b, asb, &p);
        enc_gemm_i8(enc, p_gemm_i8, A8b, W8b, asb, wsb, Yb, &p);
    }) < 0.0) return;

    int reps_gemm = reps_for_flops(flops);
    int reps_unpack = reps_for_bytes(wbytes);
    int reps_quant = reps_for_bytes((double)N * K * 5.0);
    double ms_rs[5], ms_unpack[5], ms_quant[5], ms_gemm[5], ms_full[5], ms_fp16[5];

    for (int t = 0; t < 5; ++t) {
        double dt = bench_block(q, reps_unpack, ^(id<MTLComputeCommandEncoder> enc) {
            enc_row_scale(enc, p_row_scale, Wb, wsb, &p, M);
        });
        if (dt < 0.0) return;
        ms_rs[t] = dt * 1000.0 / (double)reps_unpack;
    }
    for (int t = 0; t < 5; ++t) {
        double dt = bench_block(q, reps_unpack, ^(id<MTLComputeCommandEncoder> enc) {
            enc_unpack(enc, p_unpack, Wb, wsb, W8b, &p);
        });
        if (dt < 0.0) return;
        ms_unpack[t] = dt * 1000.0 / (double)reps_unpack;
    }
    for (int t = 0; t < 5; ++t) {
        double dt = bench_block(q, reps_quant, ^(id<MTLComputeCommandEncoder> enc) {
            enc_quant_a(enc, p_quant, Ab, A8b, asb, &p);
        });
        if (dt < 0.0) return;
        ms_quant[t] = dt * 1000.0 / (double)reps_quant;
    }
    for (int t = 0; t < 5; ++t) {
        double dt = bench_block(q, reps_gemm, ^(id<MTLComputeCommandEncoder> enc) {
            enc_gemm_i8(enc, p_gemm_i8, A8b, W8b, asb, wsb, Yb, &p);
        });
        if (dt < 0.0) return;
        ms_gemm[t] = dt * 1000.0 / (double)reps_gemm;
    }
    // Warm fp16 baseline, then interleave full_i8 and fp16 trials so clock
    // drift/thermal state affects both paths similarly.
    if (bench_block(q, warm, ^(id<MTLComputeCommandEncoder> enc) {
        enc_gemm_fp16(enc, p_gemm_fp16, Wb, Xhb, Yb, &bp);
    }) < 0.0) return;
    for (int t = 0; t < 5; ++t) {
        double dt = bench_block(q, reps_gemm, ^(id<MTLComputeCommandEncoder> enc) {
            enc_row_scale(enc, p_row_scale, Wb, wsb, &p, M);
                enc_unpack(enc, p_unpack, Wb, wsb, W8b, &p);
                enc_quant_a(enc, p_quant, Ab, A8b, asb, &p);
                enc_gemm_i8(enc, p_gemm_i8, A8b, W8b, asb, wsb, Yb, &p);
            });
        if (dt < 0.0) return;
        ms_full[t] = dt * 1000.0 / (double)reps_gemm;
        dt = bench_block(q, reps_gemm, ^(id<MTLComputeCommandEncoder> enc) {
            enc_gemm_fp16(enc, p_gemm_fp16, Wb, Xhb, Yb, &bp);
        });
        if (dt < 0.0) return;
        ms_fp16[t] = dt * 1000.0 / (double)reps_gemm;
    }

    double mrs = median5(ms_rs, 5);
    double mup = median5(ms_unpack, 5);
    double mu = mrs + mup;
    double mq = median5(ms_quant, 5);
    double mg = median5(ms_gemm, 5);
    double mf = median5(ms_full, 5);
    double m16 = median5(ms_fp16, 5);
    double tf_g = flops / (mg * 1.0e-3) / 1.0e12;
    double tf_f = flops / (mf * 1.0e-3) / 1.0e12;
    double tf_16 = flops / (m16 * 1.0e-3) / 1.0e12;
    double gbs_unpack = wbytes / (mu * 1.0e-3) / 1.0e9;
    double gbs_quant = ((double)N * K * 5.0) / (mq * 1.0e-3) / 1.0e9;
    double gbs_full_w = wbytes / (mf * 1.0e-3) / 1.0e9;
    // Nominal fp16 baseline weight re-reads: ceil(N/128) token tiles.
    double fp16_weight_reads = wbytes * (double)((N + 127u) / 128u);
    double gbs_fp16_w = fp16_weight_reads / (m16 * 1.0e-3) / 1.0e9;
    printf("\n[bench] M=%u N=%u K=%u  flops=%.2f GFLOP  Q4_0 weight=%.2f MB (4.5 bpw)  int8 scratch=%.2f MB\n",
           M, N, K, flops / 1.0e9, wbytes / 1.0e6, scratch_bytes / 1.0e6);
    printf("  row_scale:                 %7.3f ms\n", mrs);
    printf("  unpack_i8:                 %7.3f ms\n", mup);
    printf("  unpack (row_scale+unpack): %7.3f ms  %.2f GB/s weight  (read %.1f MB + write %.1f MB)\n",
           mu, gbs_unpack, wbytes / 1.0e6, scratch_bytes / 1.0e6);
    printf("  quant_a (f32->int8 rows):  %7.3f ms  %.2f GB/s  (f32 read + int8 write)\n",
           mq, gbs_quant);
    printf("  gemm_i8_i8 (W8A8 TensorOps): %7.3f ms  %.2f TFLOPS  (GEMM only)\n", mg, tf_g);
    printf("  full_i8 (unpack+quant+gemm): %7.3f ms  %.2f TFLOPS  eff weight BW %.2f GB/s\n",
           mf, tf_f, gbs_full_w);
    printf("  fp16 Q4_0 n64 baseline:    %7.3f ms  %.2f TFLOPS  eff weight BW %.2f GB/s\n",
           m16, tf_16, gbs_fp16_w);
    printf("  full_i8 vs fp16 baseline:  %.2fx  (GEMM-only: %.2fx)\n",
           m16 / mf, m16 / mg);
    printf("  arithmetic intensity vs Q4_0 bytes: %.1f flops/byte\n", flops / wbytes);

    free(W); free(A); free(Xh);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSString *shaderPath = argc > 1
            ? [NSString stringWithUTF8String:argv[1]]
            : @"shaders/mac/int8_prefill_proto.metal";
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
        id<MTLComputePipelineState> p_row_scale = make_pipe(lib, @"q4_0_row_scale");
        id<MTLComputePipelineState> p_unpack = make_pipe(lib, @"q4_0_unpack_i8");
        id<MTLComputePipelineState> p_quant = make_pipe(lib, @"quantize_a_i8");
        id<MTLComputePipelineState> p_gemm_i8 = make_pipe(lib, @"gemm_i8_i8");
        id<MTLComputePipelineState> p_gemm_fp16 = make_pipe(lib, @"gemm_fp16_q4_0_n64");
        if (!p_row_scale || !p_unpack || !p_quant || !p_gemm_i8 || !p_gemm_fp16) return 2;
        id<MTLCommandQueue> q = [g_dev newCommandQueue];
        if (!q) { fprintf(stderr, "no command queue\n"); return 2; }

        int rc = 0;
        rc |= check_parity(q, p_row_scale, p_unpack, p_quant, p_gemm_i8, p_gemm_fp16,
                           192, 96, 2816, 0xE25A11CEULL);
        rc |= check_parity(q, p_row_scale, p_unpack, p_quant, p_gemm_i8, p_gemm_fp16,
                           130, 40, 6656, 0xE25B22DFULL);

        printf("\n-- INT8 prefill benchmarks (warm clock, median of 5 trials) --\n");
        bench_shape(q, p_row_scale, p_unpack, p_quant, p_gemm_i8, p_gemm_fp16, 4096, 128, 2816);
        bench_shape(q, p_row_scale, p_unpack, p_quant, p_gemm_i8, p_gemm_fp16, 4096, 512, 2816);
        bench_shape(q, p_row_scale, p_unpack, p_quant, p_gemm_i8, p_gemm_fp16, 6656, 128, 6656);
        bench_shape(q, p_row_scale, p_unpack, p_quant, p_gemm_i8, p_gemm_fp16, 6656, 512, 6656);

        if (rc != 0) {
            fprintf(stderr, "\nPARITY FAILURE\n");
            return 1;
        }
        printf("\nparity PASS\n");
        return 0;
    }
}
