// Model-free macOS Metal check: compiles every runtime shader and compares the
// Gemma4 grouped-MoE kernels (moe_tiles + gate_up/down grouped) against a CPU
// Q4_0 reference over synthetic weights and skewed expert counts. It also runs
// fast synthetic-tensor parity checks for the Qwen IQ4_XS/Q6_K GEMVs, the Qwen
// skinny verify QMM (N=1,4,8,16), the Gemma-4 fused decode epilogue, the
// online-softmax FlashAttention kernels (q_attn_flash, g4_attn_flash,
// g4_attn_flash512), and the TensorOps QK tile kernels.
//
// usage: metal-check [shader-dir]   (default: shaders/mac)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static id<MTLDevice> g_dev;

static id<MTLLibrary> load_lib(NSString *path, char *err, size_t errlen) {
    NSError *e = nil;
    NSString *src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&e];
    if (!src) {
        snprintf(err, errlen, "read %s: %s", path.UTF8String, e ? e.localizedDescription.UTF8String : "failed");
        return nil;
    }
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeFast;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:opts error:&e];
    if (!lib) {
        snprintf(err, errlen, "compile %s: %s", path.UTF8String,
                 e ? e.localizedDescription.UTF8String : "failed");
        return nil;
    }
    return lib;
}

static id<MTLComputePipelineState> make_pipe(id<MTLLibrary> lib, NSString *name, char *err, size_t errlen) {
    NSError *e = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        snprintf(err, errlen, "missing kernel %s", name.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> ps = [g_dev newComputePipelineStateWithFunction:fn error:&e];
    if (!ps) {
        snprintf(err, errlen, "pipeline %s: %s", name.UTF8String,
                 e ? e.localizedDescription.UTF8String : "failed");
        return nil;
    }
    return ps;
}

static id<MTLBuffer> buf(size_t n) {
    return [g_dev newBufferWithLength:(n ? n : 16) options:MTLResourceStorageModeShared];
}

static void dispatch3d(id<MTLCommandQueue> q, id<MTLComputePipelineState> ps,
                       NSArray<id<MTLBuffer>> *bufs, void *params, size_t params_len,
                       uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx,
                       char *err, size_t errlen) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    NSUInteger nbufs = bufs.count;
    for (NSUInteger i = 0; i < nbufs; ++i) [enc setBuffer:bufs[i] offset:0 atIndex:i];
    [enc setBytes:params length:params_len atIndex:nbufs];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        snprintf(err, errlen, "dispatch failed: %s",
                 cb.error ? cb.error.localizedDescription.UTF8String : "command buffer failed");
    }
}

static void dispatch(id<MTLCommandQueue> q, id<MTLComputePipelineState> ps,
                     NSArray<id<MTLBuffer>> *bufs, void *params, size_t params_len,
                     uint32_t gx, uint32_t gy, uint32_t tx, char *err, size_t errlen) {
    dispatch3d(q, ps, bufs, params, params_len, gx, gy, 1u, tx, err, errlen);
}

struct TileParams { uint32_t n_expert, n_slots, n_assign, pad; };
struct GroupParams { uint32_t M, K, row_stride, expert_bytes, n_slots, pad; };
struct MoePackParams { uint32_t M, K, row_stride, expert_bytes, n_expert, pad; };

static int check_moe(id<MTLLibrary> lib, id<MTLCommandQueue> q, char *err, size_t errlen) {
    const uint32_t E = 6, M = 64, K = 64, rs = (K / 32) * 18, eb = M * rs;
    const uint32_t counts[E] = { 10, 24, 40, 0, 64, 65 };
    uint32_t tot = 0;
    for (uint32_t i = 0; i < E; ++i) tot += counts[i];

    id<MTLComputePipelineState> p_tiles = make_pipe(lib, @"moe_tiles", err, errlen);
    id<MTLComputePipelineState> p_gu16 = make_pipe(lib, @"moe_gu_grouped_tensor16", err, errlen);
    id<MTLComputePipelineState> p_gu32 = make_pipe(lib, @"moe_gu_grouped_tensor", err, errlen);
    id<MTLComputePipelineState> p_dn16 = make_pipe(lib, @"moe_down_grouped_tensor16", err, errlen);
    id<MTLComputePipelineState> p_dn32 = make_pipe(lib, @"moe_down_grouped_tensor", err, errlen);
    id<MTLComputePipelineState> p_pack = make_pipe(lib, @"q4_moe_pack", err, errlen);
    id<MTLComputePipelineState> p_copy = make_pipe(lib, @"q4_repack_copy", err, errlen);
    if (!p_tiles || !p_gu16 || !p_gu32 || !p_dn16 || !p_dn32 || !p_pack || !p_copy) return 1;

    id<MTLBuffer> Wraw = buf((size_t)E * eb), W = buf((size_t)E * eb), Tmp = buf((size_t)E * eb);
    id<MTLBuffer> X = buf((size_t)(tot + 8) * K * 2);
    id<MTLBuffer> Yg = buf((size_t)(tot + 8) * M * 4), Yd = buf((size_t)(tot + 8) * M * 2);
    id<MTLBuffer> offs = buf((E + 1) * 4), tiles = buf(65536), nt = buf(16);
    if (!Wraw || !W || !Tmp || !X || !Yg || !Yd || !offs || !tiles || !nt) { snprintf(err, errlen, "allocation failed"); return 1; }

    uint8_t *w = Wraw.contents;
    srand(7);
    for (uint32_t b = 0; b < E * M * (K / 32); ++b) {
        __fp16 s = (__fp16)(0.01f * (1 + rand() % 20));
        memcpy(w + b * 18, &s, 2);
        for (int j = 0; j < 16; ++j) w[b * 18 + 2 + j] = (uint8_t)rand();
    }
    struct MoePackParams mp = { M, K, rs, eb, E, 0 };
    const uint32_t gblocks = E * M * (K / 32);
    dispatch(q, p_pack, @[Wraw, Tmp], &mp, sizeof(mp), (gblocks + 255) / 256, 1, 256, err, errlen);
    if (err[0]) return 1;
    uint32_t nwords = E * eb / 16;
    dispatch(q, p_copy, @[Tmp, W], &nwords, sizeof(nwords), (nwords + 255) / 256, 1, 256, err, errlen);
    if (err[0]) return 1;
    __fp16 *xp = X.contents;
    for (uint32_t i = 0; i < tot * K; ++i) xp[i] = (__fp16)(((rand() % 2001) - 1000) / 1000.0f);
    uint32_t *o = offs.contents;
    o[0] = 0;
    for (uint32_t i = 0; i < E; ++i) o[i + 1] = o[i] + counts[i];
    float *yg = Yg.contents;
    __fp16 *yd = Yd.contents;
    for (uint32_t i = 0; i < (tot + 8) * M; ++i) { yg[i] = NAN; yd[i] = NAN; }

    struct TileParams tp = { E, 8, tot, 0 };
    struct GroupParams gp = { M, K, rs, eb, 8, 0 };
    const uint32_t bound = 2 * E + (tot + 31) / 32;

    dispatch(q, p_tiles, @[offs, tiles, nt], &tp, sizeof(tp), 1, 1, 128, err, errlen);
    if (err[0]) return 1;
    dispatch(q, p_gu16, @[W, X, Yg, tiles, nt], &gp, sizeof(gp), (M + 63) / 64, E, 128, err, errlen);
    if (err[0]) return 1;
    dispatch(q, p_gu32, @[W, X, Yg, tiles, nt], &gp, sizeof(gp), (M + 63) / 64, bound, 128, err, errlen);
    if (err[0]) return 1;
    dispatch(q, p_dn16, @[W, X, Yd, tiles, nt], &gp, sizeof(gp), (M + 63) / 64, E, 128, err, errlen);
    if (err[0]) return 1;
    dispatch(q, p_dn32, @[W, X, Yd, tiles, nt], &gp, sizeof(gp), (M + 63) / 64, bound, 128, err, errlen);
    if (err[0]) return 1;

    uint32_t *n = nt.contents;
    uint32_t expect_tiles = 0;
    for (uint32_t e = 0; e < E; ++e) {
        uint32_t c = counts[e];
        if (c == 0) continue;
        if (c <= 16) expect_tiles += 1;
        else if (c <= 32) expect_tiles += 1;
        else expect_tiles += (c + 31) / 32;
    }
    uint32_t got_tiles = 0;
    for (int i = 0; i < 4; ++i) got_tiles += n[i];
    if (got_tiles != expect_tiles) {
        snprintf(err, errlen, "moe_tiles: got %u tiles (%u,%u,%u,%u), expected %u",
                 got_tiles, n[0], n[1], n[2], n[3], expect_tiles);
        return 1;
    }

    int bad = 0;
    for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t t = 0; t < counts[e]; ++t) {
            for (uint32_t m = 0; m < M; ++m) {
                double ref = 0.0;
                for (uint32_t b = 0; b < K / 32; ++b) {
                    const uint8_t *q = w + e * eb + m * rs + b * 18;
                    __fp16 s;
                    memcpy(&s, q, 2);
                    double sd = (double)s;
                    for (int j = 0; j < 16; ++j) {
                        ref += sd * ((q[2 + j] & 15) - 8.0) * (double)xp[(o[e] + t) * K + b * 32 + j];
                        ref += sd * ((q[2 + j] >> 4) - 8.0) * (double)xp[(o[e] + t) * K + b * 32 + j + 16];
                    }
                }
                double tol = 0.02 + 0.01 * fabs(ref);
                double g = (double)yg[(o[e] + t) * M + m];
                double d = (double)yd[(o[e] + t) * M + m];
                if (!(fabs(g - ref) < tol) || !(fabs(d - ref) < tol)) {
                    if (bad < 5) fprintf(stderr, "  wrong row expert=%u tok=%u m=%u ref=%.5f gate_up=%.5f down=%.5f\n",
                                         e, t, m, ref, g, d);
                    bad++;
                }
            }
        }
    }
    if (bad) {
        snprintf(err, errlen, "grouped MoE: %d wrong outputs", bad);
        return 1;
    }
    return 0;
}

struct SoftcapParams { float cap; uint32_t n; };

static int check_softcap(id<MTLLibrary> lib, id<MTLCommandQueue> q, char *err, size_t errlen) {
    id<MTLComputePipelineState> ps = make_pipe(lib, @"softcap_rows", err, errlen);
    if (!ps) return 1;
    const uint32_t n = 1000;
    id<MTLBuffer> out = buf((size_t)n * 4);
    if (!out) { snprintf(err, errlen, "allocation failed"); return 1; }
    float *v = out.contents;
    for (uint32_t i = 0; i < n; ++i) v[i] = (float)((int)i - 500);
    struct SoftcapParams p = { 30.0f, n };
    dispatch(q, ps, @[out], &p, sizeof(p), (n + 255) / 256, 1, 256, err, errlen);
    if (err[0]) return 1;
    int bad = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const double x = (double)i - 500.0;
        const double ref = tanh(x / 30.0) * 30.0;
        if (!(fabs((double)v[i] - ref) < 0.01)) bad++;
    }
    if (bad) {
        snprintf(err, errlen, "softcap_rows: %d wrong outputs", bad);
        return 1;
    }
    return 0;
}


struct AttnParams { uint32_t n_heads, n_kv_heads, head_dim, n_kv, window, max_ctx; float scale; uint32_t pad; };
struct D4AttnParams { uint32_t n_head, n_kv, hd, N, pos0, window, max_ctx; float scale; };

static int check_long_attention(id<MTLLibrary> g4, id<MTLLibrary> df, id<MTLCommandQueue> q, char *err, size_t errlen) {
    const uint32_t hd = 256, n_kv = 2500, max_ctx = 2600;
    id<MTLComputePipelineState> p_attn = make_pipe(g4, @"attention_decode", err, errlen);
    id<MTLComputePipelineState> p_d4 = make_pipe(df, @"d4_attn", err, errlen);
    if (!p_attn || !p_d4) return 1;
    const size_t kv_n = (size_t)max_ctx * hd;
    id<MTLBuffer> qb = buf((size_t)hd * 4), kb = buf(kv_n * 2), vb = buf(kv_n * 2);
    id<MTLBuffer> ob = buf((size_t)hd * 4), od = buf((size_t)hd * 2);
    if (!qb || !kb || !vb || !ob || !od) { snprintf(err, errlen, "allocation failed"); return 1; }
    float *qp = qb.contents;
    __fp16 *kp = kb.contents, *vp = vb.contents;
    for (uint32_t d = 0; d < hd; ++d) qp[d] = (float)((int)d - 128) / 64.0f;
    for (uint32_t t = 0; t < n_kv; ++t) {
        for (uint32_t d = 0; d < hd; ++d) {
            kp[(size_t)t * hd + d] = (__fp16)((((int)(t * 7 + d * 3) % 200) - 100) / 200.0f);
            vp[(size_t)t * hd + d] = (__fp16)((((int)(t * 5 + d * 11) % 160) - 80) / 80.0f);
        }
    }
    const float scale = 1.0f / sqrtf((float)hd);
    struct AttnParams ap = { 1, 1, hd, n_kv, 0, max_ctx, scale, 0 };
    dispatch(q, p_attn, @[qb, kb, vb, ob], &ap, sizeof(ap), 1, 1, 256, err, errlen);
    if (err[0]) return 1;
    struct D4AttnParams dp = { 1, 1, hd, 1, n_kv - 1, 0, max_ctx, scale };
    dispatch(q, p_d4, @[qb, kb, vb, od], &dp, sizeof(dp), 1, 1, 256, err, errlen);
    if (err[0]) return 1;
    double mx = -1e30, sum = 0.0;
    double *w = (double *)malloc(n_kv * sizeof(double));
    if (!w) { snprintf(err, errlen, "allocation failed"); return 1; }
    for (uint32_t t = 0; t < n_kv; ++t) {
        double dot = 0.0;
        for (uint32_t d = 0; d < hd; ++d) dot += (double)qp[d] * (double)kp[(size_t)t * hd + d];
        w[t] = dot * (double)scale;
        if (w[t] > mx) mx = w[t];
    }
    for (uint32_t t = 0; t < n_kv; ++t) { w[t] = exp(w[t] - mx); sum += w[t]; }
    int bad = 0;
    const float *og = ob.contents;
    const __fp16 *odh = od.contents;
    for (uint32_t d = 0; d < hd; ++d) {
        double ref = 0.0;
        for (uint32_t t = 0; t < n_kv; ++t) ref += w[t] / sum * (double)vp[(size_t)t * hd + d];
        double e1 = fabs((double)og[d] - ref), e2 = fabs((double)odh[d] - ref);
        if (e1 > 2e-3 || e2 > 4e-3) bad++;
    }
    free(w);
    if (bad) {
        snprintf(err, errlen, "long attention: %d wrong outputs", bad);
        return 1;
    }
    return 0;
}


// ---- model-free parity checks for high-churn kernels ----------------------

static const float kIq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct QGemvParamsC { uint32_t M, K, row_stride, expert_bytes, n_slots, x_stride; };
struct QGemmTensorParamsC { uint32_t M, N, K, row_stride; };
struct NormMoeFusedDecodeParamsC { uint32_t n; float eps; float scale; uint32_t n_slots; };

static double read_half(const uint8_t *p) {
    __fp16 h;
    memcpy(&h, p, 2);
    return (double)h;
}

static uint16_t read_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static double ref_iq4xs_row(const uint8_t *wrow, const float *x, uint32_t K) {
    const uint32_t nb = K / 256;
    double acc = 0.0;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *qs = wrow + (size_t)b * 128u;
        const uint8_t *hdr = wrow + (size_t)nb * 128u + (size_t)b * 8u;
        const double d = read_half(hdr);
        const uint32_t sh = read_u16(hdr + 2);
        for (uint32_t ib = 0; ib < 8; ++ib) {
            const uint32_t scbyte = hdr[4u + (ib >> 1)];
            const uint32_t ls = ((scbyte >> (4u * (ib & 1u))) & 0xFu) |
                                (((sh >> (2u * ib)) & 3u) << 4);
            const double dl = d * ((double)ls - 32.0);
            const float *xb = x + (size_t)b * 256u + (size_t)ib * 32u;
            for (uint32_t t = 0; t < 16; ++t) {
                const uint8_t qb = qs[ib * 16u + t];
                acc += dl * ((double)kIq4nl[qb & 0xFu] * xb[t] +
                             (double)kIq4nl[qb >> 4] * xb[16u + t]);
            }
        }
    }
    return acc;
}

static double ref_q6k_row(const uint8_t *wrow, const float *x, uint32_t K) {
    const uint32_t nb = K / 256;
    double acc = 0.0;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *block = wrow + (size_t)b * 210u;
        const double d = read_half(block + 208u);
        const float *xb = x + (size_t)b * 256u;
        for (uint32_t hp = 0; hp < 2; ++hp) {
            for (uint32_t q = 0; q < 4; ++q) {
                for (uint32_t l = 0; l < 32; ++l) {
                    const uint32_t qlb = block[hp * 64u + l + (q & 1u) * 32u];
                    const uint32_t low = (q >> 1) ? (qlb >> 4) : (qlb & 0xFu);
                    const uint32_t qhb = block[128u + hp * 32u + l];
                    const uint32_t high = (qhb >> (2u * q)) & 3u;
                    const int qv = (int)(low | (high << 4)) - 32;
                    const int8_t sc = (int8_t)block[192u + hp * 8u + (l >> 4) + 2u * q];
                    acc += d * (double)sc * (double)qv * xb[hp * 128u + q * 32u + l];
                }
            }
        }
    }
    return acc;
}

static int check_qwen_gemv(id<MTLLibrary> lib, id<MTLCommandQueue> q, char *err, size_t errlen) {
    id<MTLComputePipelineState> p_iq4_r4 = make_pipe(lib, @"q_gemv_iq4xs_r4", err, errlen);
    id<MTLComputePipelineState> p_iq4 = make_pipe(lib, @"q_gemv_iq4xs", err, errlen);
    id<MTLComputePipelineState> p_q6k_r4 = make_pipe(lib, @"q_gemv_q6k_r4", err, errlen);
    id<MTLComputePipelineState> p_q6k = make_pipe(lib, @"q_gemv_q6k", err, errlen);
    if (!p_iq4_r4 || !p_iq4 || !p_q6k_r4 || !p_q6k) return 1;

    const uint32_t M = 70, E = 3, S = 2, ids_host[2] = { 2, 0 };
    const uint32_t Ks[2] = { 512, 1024 };
    for (int ki = 0; ki < 2; ++ki) {
        const uint32_t K = Ks[ki];
        for (int kind = 0; kind < 2; ++kind) {
            const bool iq4 = (kind == 0);
            const uint32_t nb = K / 256;
            const uint32_t rs = iq4 ? nb * 136u : nb * 210u;
            const uint32_t eb = M * rs;
            id<MTLBuffer> W = buf((size_t)E * eb);
            id<MTLBuffer> X = buf((size_t)S * K * 4);
            id<MTLBuffer> Yr4 = buf((size_t)S * M * 4);
            id<MTLBuffer> Yorig = buf((size_t)S * M * 4);
            id<MTLBuffer> ids = buf((size_t)S * 4);
            if (!W || !X || !Yr4 || !Yorig || !ids) { snprintf(err, errlen, "allocation failed"); return 1; }
            uint8_t *w = W.contents;
            srand(101 + ki * 10 + kind);
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t r = 0; r < M; ++r) {
                    uint8_t *row = w + (size_t)e * eb + (size_t)r * rs;
                    if (iq4) {
                        for (uint32_t b = 0; b < nb; ++b) {
                            uint8_t *qs = row + (size_t)b * 128u;
                            for (uint32_t i = 0; i < 128; ++i) qs[i] = (uint8_t)rand();
                            uint8_t *hdr = row + (size_t)nb * 128u + (size_t)b * 8u;
                            __fp16 d = (__fp16)(0.005f * (1 + rand() % 10));
                            memcpy(hdr, &d, 2);
                            uint16_t sh = (uint16_t)rand();
                            memcpy(hdr + 2, &sh, 2);
                            for (uint32_t i = 4; i < 8; ++i) hdr[i] = (uint8_t)rand();
                        }
                    } else {
                        for (uint32_t b = 0; b < nb; ++b) {
                            uint8_t *block = row + (size_t)b * 210u;
                            for (uint32_t i = 0; i < 192; ++i) block[i] = (uint8_t)rand();
                            for (uint32_t i = 192; i < 208; ++i)
                                block[i] = (uint8_t)(int8_t)((rand() % 17) - 8);
                            __fp16 d = (__fp16)(0.005f * (1 + rand() % 10));
                            memcpy(block + 208, &d, 2);
                        }
                    }
                }
            }
            float *xp = X.contents;
            for (uint32_t i = 0; i < S * K; ++i) xp[i] = (float)((rand() % 2001) - 1000) / 1000.0f;
            uint32_t *ip = ids.contents;
            for (uint32_t s = 0; s < S; ++s) ip[s] = ids_host[s];
            float *yr = Yr4.contents, *yo = Yorig.contents;
            for (uint32_t i = 0; i < S * M; ++i) { yr[i] = NAN; yo[i] = NAN; }

            struct QGemvParamsC p = { M, K, rs, eb, S, K };
            dispatch(q, iq4 ? p_iq4_r4 : p_q6k_r4, @[W, X, Yr4, ids], &p, sizeof(p),
                     (M + 15) / 16, S, 128, err, errlen);
            if (err[0]) return 1;
            dispatch(q, iq4 ? p_iq4 : p_q6k, @[W, X, Yorig, ids], &p, sizeof(p),
                     (M + 3) / 4, S, 128, err, errlen);
            if (err[0]) return 1;

            int bad = 0;
            double maxerr = 0.0;
            for (uint32_t s = 0; s < S; ++s) {
                const uint32_t e = ids_host[s];
                for (uint32_t r = 0; r < M; ++r) {
                    const uint8_t *wrow = w + (size_t)e * eb + (size_t)r * rs;
                    const double ref = iq4 ? ref_iq4xs_row(wrow, xp + (size_t)s * K, K)
                                           : ref_q6k_row(wrow, xp + (size_t)s * K, K);
                    const double g = (double)yr[(size_t)s * M + r];
                    const double o = (double)yo[(size_t)s * M + r];
                    const double tol = 0.02 + 0.002 * fabs(ref);
                    const double er = fabs(g - ref), eo = fabs(o - ref);
                    if (er > maxerr) maxerr = er;
                    if (!(er < tol) || !(eo < tol) || fabs(g - o) > tol) {
                        if (bad < 5)
                            fprintf(stderr, "  wrong %s row K=%u slot=%u m=%u ref=%.5f r4=%.5f orig=%.5f\n",
                                    iq4 ? "iq4xs" : "q6k", K, s, r, ref, g, o);
                        bad++;
                    }
                }
            }
            if (bad) {
                snprintf(err, errlen, "%s GEMV K=%u: %d wrong outputs (maxerr=%.5f)",
                         iq4 ? "iq4xs" : "q6k", K, bad, maxerr);
                return 1;
            }
        }
    }
    return 0;
}

struct QGemmDetParams { uint32_t M, N, K, row_stride; };

// Every prefill layer runs this batched Q4_0 projection, so it has to be a pure
// function of its inputs: two dispatches of the same buffers must agree bit for
// bit, and so must a repeat encoded into one command buffer the way a layer's
// dispatches are.
static int check_qwen_gemm_determinism(id<MTLLibrary> lib, id<MTLCommandQueue> q,
                                      char *err, size_t errlen) {
    id<MTLComputePipelineState> p = make_pipe(lib, @"q_gemm_q4_tensor", err, errlen);
    if (!p) return 1;
    const uint32_t shapes[3][2] = { { 512u, 1024u }, { 4096u, 2048u }, { 8192u, 2816u } };
    for (int si = 0; si < 3; ++si) {
    const uint32_t M = shapes[si][0], K = shapes[si][1], T = 128;
    const uint32_t nb = K / 32u, rs = nb * 18u;
    id<MTLBuffer> W = buf((size_t)M * rs);
    id<MTLBuffer> X = buf((size_t)T * K * 2);
    id<MTLBuffer> Y1 = buf((size_t)T * M * 4);
    id<MTLBuffer> Y2 = buf((size_t)T * M * 4);
    if (!W || !X || !Y1 || !Y2) { snprintf(err, errlen, "allocation failed"); return 1; }
    uint8_t *w = W.contents;
    srand(7);
    for (uint32_t r = 0; r < M; ++r) {
        uint8_t *row = w + (size_t)r * rs;
        for (uint32_t b = 0; b < nb; ++b) {
            uint8_t *qs = row + (size_t)b * 16u;
            for (uint32_t i = 0; i < 16u; ++i) qs[i] = (uint8_t)rand();
            __fp16 d = (__fp16)(0.002f * (1 + rand() % 10));
            memcpy(row + (size_t)nb * 16u + (size_t)b * 2u, &d, 2);
        }
    }
    __fp16 *xh = X.contents;
    for (size_t i = 0; i < (size_t)T * K; ++i)
        xh[i] = (__fp16)(((int)(rand() % 2001) - 1000) / 1000.0f);
    struct QGemmDetParams pp = { M, T, K, rs };
    const uint32_t gx = (M + 63u) / 64u;
    const size_t bytes = (size_t)T * M * 4;
    float *ref = malloc(bytes);
    if (!ref) { snprintf(err, errlen, "allocation failed"); return 1; }
    dispatch3d(q, p, @[W, X, Y1], &pp, sizeof(pp), gx, 1, 1, 128, err, errlen);
    if (err[0]) { free(ref); return 1; }
    memcpy(ref, Y1.contents, bytes);
    dispatch3d(q, p, @[W, X, Y2], &pp, sizeof(pp), gx, 1, 1, 128, err, errlen);
    if (err[0]) { free(ref); return 1; }
    uint32_t dirty = 0;
    const float *y2 = Y2.contents;
    for (size_t i = 0; i < (size_t)T * M; ++i) if (memcmp(&ref[i], &y2[i], 4)) ++dirty;
    if (dirty) {
        snprintf(err, errlen,
                 "q_gemm_q4_tensor is not reproducible: %u of %zu outputs differ "
                 "between two identical dispatches", dirty, (size_t)T * M);
        free(ref);
        return 1;
    }
    // Repeat inside one command buffer, as a layer's dispatches are encoded.
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    [enc setBuffer:W offset:0 atIndex:0];
    [enc setBuffer:X offset:0 atIndex:1];
    [enc setBuffer:Y1 offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    dirty = 0;
    const float *y1 = Y1.contents;
    for (size_t i = 0; i < (size_t)T * M; ++i) if (memcmp(&ref[i], &y1[i], 4)) ++dirty;
    if (dirty) {
        snprintf(err, errlen,
                 "q_gemm_q4_tensor is not reproducible within one command "
                 "buffer at M=%u K=%u: %u of %zu outputs differ", M, K, dirty,
                 (size_t)T * M);
        free(ref);
        return 1;
    }
    free(ref);
    }
    return 0;
}

// Dispatch the same buffers twice and require bit-identical output. Grouped
// kernels on this GPU must be a pure function of their inputs: the engine runs
// them in one command buffer per chunk, and a threadgroup-order dependence
// makes prefill logits irreproducible.
static int check_twice(id<MTLCommandQueue> q, id<MTLComputePipelineState> p,
                       NSArray<id<MTLBuffer>> *bufs, void *params, size_t plen,
                       uint32_t gx, uint32_t gy, uint32_t tx, int out_index,
                       size_t out_bytes, const char *what, char *err, size_t errlen) {
    id<MTLBuffer> out = bufs[out_index];
    dispatch3d(q, p, bufs, params, plen, gx, gy, 1, tx, err, errlen);
    if (err[0]) return 1;
    void *ref = malloc(out_bytes);
    if (!ref) { snprintf(err, errlen, "allocation failed"); return 1; }
    memcpy(ref, out.contents, out_bytes);
    dispatch3d(q, p, bufs, params, plen, gx, gy, 1, tx, err, errlen);
    if (err[0]) { free(ref); return 1; }
    const unsigned char *got = out.contents;
    const unsigned char *want = ref;
    size_t bad = 0;
    for (size_t i = 0; i < out_bytes; i += 4)
        if (memcmp(want + i, got + i, 4)) ++bad;
    free(ref);
    if (bad) {
        snprintf(err, errlen, "%s is not reproducible: %zu of %zu floats differ "
                 "between two identical dispatches", what, bad, out_bytes / 4);
        return 1;
    }
    return 0;
}

// Gemma-4 router: 128 experts, one per thread across four simdgroups, top-k by
// warp reduction. Every thread reads redv[0] to get the max before the exp-sum
// phase reuses that slot, so the two phases need a barrier between them — the
// same shape that made Qwen prefill differ on every logit on 2027-01-01.
static int check_gemma4_router(id<MTLLibrary> lib, id<MTLCommandQueue> q,
                               char *err, size_t errlen) {
    id<MTLComputePipelineState> p = make_pipe(lib, @"router_select", err, errlen);
    if (!p) return 1;
    const uint32_t E = 128, K = 4;
    id<MTLBuffer> lg = buf((size_t)E * 4);
    id<MTLBuffer> ids = buf((size_t)K * 4);
    id<MTLBuffer> wts = buf((size_t)K * 4);
    if (!lg || !ids || !wts) { snprintf(err, errlen, "allocation failed"); return 1; }
    srand(43);
    float *lp = lg.contents;
    for (uint32_t i = 0; i < E; ++i) lp[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
    // A near-tie makes the retirement order and the top-k weights observable.
    lp[7] = 0.5f;
    lp[19] = 0.5f;
    struct { uint32_t n_expert, top_k, pad0, pad1; } pp = { E, K, 0, 0 };
    NSArray *bufs = @[ lg, ids, wts ];
    if (check_twice(q, p, bufs, &pp, sizeof(pp), 1, 1, 128, 2, (size_t)K * 4,
                    "gemma4 router_select weights", err, errlen)) return 1;
    if (check_twice(q, p, bufs, &pp, sizeof(pp), 1, 1, 128, 1, (size_t)K * 4,
                    "gemma4 router_select ids", err, errlen)) return 1;
    // Weights must be a normalized descending top-k, with distinct experts.
    {
        const float *gw = wts.contents;
        float sum = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            sum += gw[k];
            if (k && gw[k] > gw[k - 1] + 1e-6f) {
                snprintf(err, errlen, "gemma4 router_select weights are not descending");
                return 1;
            }
        }
        if (fabsf(sum - 1.0f) > 1e-4f) {
            snprintf(err, errlen, "gemma4 router_select weights sum to %.6g", sum);
            return 1;
        }
    }
    {
        const uint32_t *gi = ids.contents;
        for (uint32_t a = 0; a < K; ++a)
            for (uint32_t b = a + 1; b < K; ++b)
                if (gi[a] == gi[b]) {
                    snprintf(err, errlen, "gemma4 router_select picked expert %u twice", gi[a]);
                    return 1;
                }
        for (uint32_t k = 0; k < K; ++k)
            if (gi[k] >= E) {
                snprintf(err, errlen, "gemma4 router_select picked expert %u of %u", gi[k], E);
                return 1;
            }
    }
    return 0;
}

static int check_qwen_batch_determinism(id<MTLLibrary> lib, id<MTLCommandQueue> q,
                                        char *err, size_t errlen) {
    // GDN recurrence: 32 value heads sharing 16 key heads, T=128 rows.
    {
        id<MTLComputePipelineState> p = make_pipe(lib, @"q_gdn_step_batch", err, errlen);
        if (!p) return 1;
        const uint32_t HV = 32, HK = 16, HD = 128, T = 128;
        const uint32_t qk_dim = HK * HD, vdim = HV * HD;
        id<MTLBuffer> qn = buf((size_t)T * qk_dim * 4);
        id<MTLBuffer> kn = buf((size_t)T * qk_dim * 4);
        id<MTLBuffer> v = buf((size_t)T * vdim * 4);
        id<MTLBuffer> beta = buf((size_t)T * HV * 4);
        id<MTLBuffer> gate = buf((size_t)T * HV * 4);
        id<MTLBuffer> sin = buf((size_t)HV * HD * HD * 2);
        id<MTLBuffer> out = buf((size_t)T * vdim * 4);
        id<MTLBuffer> sout = buf((size_t)HV * HD * HD * 2);
        if (!qn || !kn || !v || !beta || !gate || !sin || !out || !sout) {
            snprintf(err, errlen, "allocation failed"); return 1;
        }
        srand(11);
        float *qnp = qn.contents, *knp = kn.contents, *vp = v.contents;
        for (size_t i = 0; i < (size_t)T * qk_dim; ++i) {
            qnp[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
            knp[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
        }
        for (size_t i = 0; i < (size_t)T * vdim; ++i) vp[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
        float *bp = beta.contents, *gp = gate.contents;
        for (size_t i = 0; i < (size_t)T * HV; ++i) {
            bp[i] = 0.5f + 0.001f * (rand() % 100);
            gp[i] = -0.05f * (rand() % 100);
        }
        __fp16 *sp = sin.contents;
        for (size_t i = 0; i < (size_t)HV * HD * HD; ++i)
            sp[i] = (__fp16)(((int)(rand() % 201) - 100) / 1000.0f);
        struct { uint32_t n_v_heads, n_k_heads, head_dim; float scale; uint32_t T,
                 qk_dim, v_stride, out_stride, snap_layer, snap_tstride,
                 snap_lstride, snap_on; } pp =
            { HV, HK, HD, 0.088388347f, T, qk_dim, vdim, vdim, 0, 0, 0, 0 };
        NSArray *bufs = @[ qn, kn, v, beta, gate, sin, out, sout ];
        if (check_twice(q, p, bufs, &pp, sizeof(pp), HV, 1, 512, 6,
                        (size_t)T * vdim * 4, "q_gdn_step_batch", err, errlen)) return 1;
        if (check_twice(q, p, bufs, &pp, sizeof(pp), HV, 1, 512, 7,
                        (size_t)HV * HD * HD * 2, "q_gdn_step_batch state", err, errlen)) return 1;
    }
    // Per-head L2 normalization over a q/k/v projection.
    {
        id<MTLComputePipelineState> p = make_pipe(lib, @"q_l2_heads_batch", err, errlen);
        if (!p) return 1;
        const uint32_t HK = 16, HD = 128, T = 128;
        const uint32_t qk_dim = HK * HD;
        const uint32_t stride = (qk_dim * 2 + HK * HD * 2);
        id<MTLBuffer> qkv = buf((size_t)T * stride * 4);
        id<MTLBuffer> qn = buf((size_t)T * qk_dim * 4);
        id<MTLBuffer> kn = buf((size_t)T * qk_dim * 4);
        if (!qkv || !qn || !kn) { snprintf(err, errlen, "allocation failed"); return 1; }
        srand(13);
        float *xp = qkv.contents;
        for (size_t i = 0; i < (size_t)T * stride; ++i) xp[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
        struct { uint32_t n_heads, head_dim; float eps; uint32_t T, qkv_stride, qk_dim; } pp =
            { HK, HD, 1e-6f, T, stride, qk_dim };
        NSArray *bufs = @[ qkv, qn, kn ];
        if (check_twice(q, p, bufs, &pp, sizeof(pp), HK, T, 128, 1,
                        (size_t)T * qk_dim * 4, "q_l2_heads_batch", err, errlen)) return 1;
    }
    // Residual add + RMSNorm + half copy: in-place on x, so restore it between
    // passes like the finish epilogue.
    {
        id<MTLComputePipelineState> p = make_pipe(lib, @"q_rmsnorm_add_batch_h", err, errlen);
        if (!p) return 1;
        const uint32_t N = 2048, T = 128;
        id<MTLBuffer> x = buf((size_t)T * N * 4);
        id<MTLBuffer> res = buf((size_t)T * N * 4);
        id<MTLBuffer> w = buf((size_t)N * 4);
        id<MTLBuffer> yn = buf((size_t)T * N * 4);
        id<MTLBuffer> yh = buf((size_t)T * N * 2);
        if (!x || !res || !w || !yn || !yh) { snprintf(err, errlen, "allocation failed"); return 1; }
        srand(31);
        float *xp = x.contents, *rp = res.contents, *wp = w.contents;
        for (size_t i = 0; i < (size_t)T * N; ++i) {
            xp[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
            rp[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
        }
        for (size_t i = 0; i < (size_t)N; ++i) wp[i] = 0.5f + 0.001f * (rand() % 100);
        struct { uint32_t n; float eps; uint32_t pad; } pp = { N, 1e-6f, 0 };
        NSArray *bufs = @[ x, res, w, yn, yh ];
        const size_t xbytes = (size_t)T * N * 4;
        float *pristine = malloc(xbytes), *snap = malloc(xbytes);
        if (!pristine || !snap) { free(pristine); free(snap); snprintf(err, errlen, "allocation failed"); return 1; }
        memcpy(pristine, x.contents, xbytes);
        dispatch3d(q, p, bufs, &pp, sizeof(pp), T, 1, 1, 256, err, errlen);
        if (err[0]) { free(pristine); free(snap); return 1; }
        memcpy(snap, yn.contents, xbytes);
        memcpy(x.contents, pristine, xbytes);
        dispatch3d(q, p, bufs, &pp, sizeof(pp), T, 1, 1, 256, err, errlen);
        if (err[0]) { free(pristine); free(snap); return 1; }
        size_t bad = 0;
        for (size_t i = 0; i < (size_t)T * N; ++i)
            if (memcmp(&snap[i], &((const float *)yn.contents)[i], 4)) ++bad;
        free(pristine); free(snap);
        if (bad) {
            snprintf(err, errlen, "q_rmsnorm_add_batch_h is not reproducible: %zu of "
                     "%zu floats differ", bad, (size_t)T * N);
            return 1;
        }
    }
    // Router half-precision projection (TensorOps).
    {
        id<MTLComputePipelineState> p = make_pipe(lib, @"q_gemm_half_tensor", err, errlen);
        if (!p) return 1;
        const uint32_t M = 256, K = 2048, T = 128;
        id<MTLBuffer> W = buf((size_t)M * K * 2);
        id<MTLBuffer> X = buf((size_t)T * K * 2);
        id<MTLBuffer> Y = buf((size_t)T * M * 4);
        if (!W || !X || !Y) { snprintf(err, errlen, "allocation failed"); return 1; }
        srand(37);
        __fp16 *wp = W.contents, *xph = X.contents;
        for (size_t i = 0; i < (size_t)M * K; ++i) wp[i] = (__fp16)(((int)(rand() % 2001) - 1000) / 1000.0f);
        for (size_t i = 0; i < (size_t)T * K; ++i) xph[i] = (__fp16)(((int)(rand() % 2001) - 1000) / 1000.0f);
        struct { uint32_t M, N, K, row_stride; } pp = { M, T, K, K };
        NSArray *bufs = @[ W, X, Y ];
        if (check_twice(q, p, bufs, &pp, sizeof(pp), (M + 63u) / 64u,
                        (T + 127u) / 128u, 128, 2, (size_t)T * M * 4,
                        "q_gemm_half_tensor", err, errlen)) return 1;
    }
    // Router top-k selection over 256 experts.
    {
        id<MTLComputePipelineState> p = make_pipe(lib, @"q_router_select_batch", err, errlen);
        if (!p) return 1;
        const uint32_t E = 256, K = 8, T = 128;
        id<MTLBuffer> lg = buf((size_t)T * E * 4);
        id<MTLBuffer> ids = buf((size_t)T * K * 4);
        id<MTLBuffer> wts = buf((size_t)T * K * 4);
        if (!lg || !ids || !wts) { snprintf(err, errlen, "allocation failed"); return 1; }
        srand(41);
        float *lp = lg.contents;
        for (size_t i = 0; i < (size_t)T * E; ++i) lp[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
        struct { uint32_t n_exp, n_used, pad0, pad1; } pp = { E, K, 0, 0 };
        NSArray *bufs = @[ lg, ids, wts ];
        if (check_twice(q, p, bufs, &pp, sizeof(pp), T, 1, 256, 1,
                        (size_t)T * K * 4, "q_router_select_batch ids", err, errlen)) return 1;
        // The weights must be a normalized, descending top-k: a partial-sum
        // normalisation (the old missing-barrier bug) breaks the sum.
        {
            const float *gw = wts.contents;
            for (uint32_t row = 0; row < T; ++row) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    sum += gw[row * K + k];
                    if (k && gw[row * K + k] > gw[row * K + k - 1] + 1e-6f) {
                        snprintf(err, errlen, "q_router_select_batch weights are not descending in row %u", row);
                        return 1;
                    }
                }
                if (fabsf(sum - 1.0f) > 1e-4f) {
                    snprintf(err, errlen, "q_router_select_batch weights sum to %.6g in row %u", sum, row);
                    return 1;
                }
            }
        }
        // A repeated expert in one row means the winner's logit was not retired.
        {
            const uint32_t *got = ids.contents;
            for (uint32_t row = 0; row < T; ++row) {
                for (uint32_t a = 0; a < K; ++a) {
                    for (uint32_t b = a + 1; b < K; ++b) {
                        if (got[row * K + a] == got[row * K + b]) {
                            snprintf(err, errlen, "q_router_select_batch picked expert "
                                     "%u twice in row %u", got[row * K + a], row);
                            return 1;
                        }
                    }
                }
            }
        }
        // Compare the weights directly so a mismatch shows which rows moved.
        dispatch3d(q, p, bufs, &pp, sizeof(pp), T, 1, 1, 256, err, errlen);
        if (err[0]) return 1;
        float *first = malloc((size_t)T * K * 4);
        if (!first) { snprintf(err, errlen, "allocation failed"); return 1; }
        memcpy(first, wts.contents, (size_t)T * K * 4);
        dispatch3d(q, p, bufs, &pp, sizeof(pp), T, 1, 1, 256, err, errlen);
        if (err[0]) { free(first); return 1; }
        const float *second = wts.contents;
        size_t bad = 0;
        for (size_t i = 0; i < (size_t)T * K; ++i) {
            if (memcmp(&first[i], &second[i], 4)) {
                if (bad < 4)
                    fprintf(stderr, "router wts[%zu] (row %zu k %zu): %.9g vs %.9g\n",
                            i, i / K, i % K, first[i], second[i]);
                ++bad;
            }
        }
        free(first);
        if (bad) {
            snprintf(err, errlen, "q_router_select_batch wts is not reproducible: "
                     "%zu of %zu floats differ", bad, (size_t)T * K);
            return 1;
        }
    }
    // Causal conv + SiLU over a chunk, with the ring state the engine keeps per
    // layer (in and out in separate buffers, as q_prefill dispatches it).
    {
        id<MTLComputePipelineState> p = make_pipe(lib, @"q_conv_silu_batch", err, errlen);
        if (!p) return 1;
        const uint32_t N = 8192, T = 128;
        id<MTLBuffer> proj = buf((size_t)T * N * 4);
        id<MTLBuffer> sin = buf((size_t)3 * N * 4);
        id<MTLBuffer> cw = buf((size_t)N * 4 * 4);
        id<MTLBuffer> out = buf((size_t)T * N * 4);
        id<MTLBuffer> sout = buf((size_t)3 * N * 4);
        if (!proj || !sin || !cw || !out || !sout) { snprintf(err, errlen, "allocation failed"); return 1; }
        srand(29);
        float *pp2 = proj.contents, *sp = sin.contents, *wp = cw.contents;
        for (size_t i = 0; i < (size_t)T * N; ++i) pp2[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
        for (size_t i = 0; i < (size_t)3 * N; ++i) sp[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
        for (size_t i = 0; i < (size_t)N * 4; ++i) wp[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
        struct { uint32_t n, T, snap_layer, snap_tstride, snap_lstride, snap_on,
                 pad0, pad1; } pp = { N, T, 0, 0, 0, 1, 0, 0 };
        NSArray *bufs = @[ proj, sin, cw, out, sout ];
        if (check_twice(q, p, bufs, &pp, sizeof(pp), (N + 255u) / 256u, 1, 256, 3,
                        (size_t)T * N * 4, "q_conv_silu_batch", err, errlen)) return 1;
        if (check_twice(q, p, bufs, &pp, sizeof(pp), (N + 255u) / 256u, 1, 256, 4,
                        (size_t)3 * N * 4, "q_conv_silu_batch state", err, errlen)) return 1;
    }
    // RMSNorm with the half copy that every prefill GEMM consumes.
    {
        id<MTLComputePipelineState> p = make_pipe(lib, @"q_rmsnorm_batch_h", err, errlen);
        if (!p) return 1;
        const uint32_t N = 2048, T = 128;
        id<MTLBuffer> x = buf((size_t)T * N * 4);
        id<MTLBuffer> w = buf((size_t)N * 4);
        id<MTLBuffer> y = buf((size_t)T * N * 4);
        id<MTLBuffer> yh = buf((size_t)T * N * 2);
        if (!x || !w || !y || !yh) { snprintf(err, errlen, "allocation failed"); return 1; }
        srand(19);
        float *xp = x.contents, *wp = w.contents;
        for (size_t i = 0; i < (size_t)T * N; ++i) xp[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
        for (size_t i = 0; i < (size_t)N; ++i) wp[i] = 0.5f + 0.001f * (rand() % 100);
        struct { uint32_t n; float eps; uint32_t pad; } pp = { N, 1e-6f, 0 };
        NSArray *bufs = @[ x, w, y, yh ];
        if (check_twice(q, p, bufs, &pp, sizeof(pp), T, 1, 256, 2,
                        (size_t)T * N * 4, "q_rmsnorm_batch_h float", err, errlen)) return 1;
        if (check_twice(q, p, bufs, &pp, sizeof(pp), T, 1, 256, 3,
                        (size_t)T * N * 2, "q_rmsnorm_batch_h half", err, errlen)) return 1;
    }
    // Fused MoE combine + residual + next norm epilogue.
    {
        id<MTLComputePipelineState> p = make_pipe(lib, @"q_finish_ffn_batch", err, errlen);
        if (!p) return 1;
        const uint32_t N = 2048, T = 128;
        id<MTLBuffer> gw = buf((size_t)N * 4);
        id<MTLBuffer> pn = buf((size_t)T * N * 4);
        id<MTLBuffer> mo = buf((size_t)T * N * 4);
        id<MTLBuffer> sx = buf((size_t)T * N * 4);
        id<MTLBuffer> xx = buf((size_t)T * N * 4);
        if (!gw || !pn || !mo || !sx || !xx) { snprintf(err, errlen, "allocation failed"); return 1; }
        srand(23);
        float *a = gw.contents, *b = pn.contents, *c = mo.contents, *d = sx.contents, *e2 = xx.contents;
        for (size_t i = 0; i < (size_t)N; ++i) a[i] = 0.5f + 0.001f * (rand() % 100);
        for (size_t i = 0; i < (size_t)T * N; ++i) {
            b[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
            c[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
            d[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
            e2[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
        }
        struct { uint32_t n, T, pad0, pad1; } pp = { N, T, 0, 0 };
        NSArray *bufs = @[ gw, pn, mo, sx, xx ];
        // x is an in-place accumulator here, so restore it between dispatches
        // instead of running the second pass on the first pass's output.
        const size_t xbytes = (size_t)T * N * 4;
        float *pristine = malloc(xbytes);
        float *snap = malloc(xbytes);
        if (!pristine || !snap) { free(pristine); free(snap); snprintf(err, errlen, "allocation failed"); return 1; }
        memcpy(pristine, xx.contents, xbytes);
        dispatch3d(q, p, bufs, &pp, sizeof(pp), T, 1, 1, 256, err, errlen);
        if (err[0]) { free(pristine); free(snap); return 1; }
        memcpy(snap, xx.contents, xbytes);
        memcpy(xx.contents, pristine, xbytes);
        dispatch3d(q, p, bufs, &pp, sizeof(pp), T, 1, 1, 256, err, errlen);
        if (err[0]) { free(pristine); free(snap); return 1; }
        size_t bad = 0;
        const float *got = xx.contents;
        for (size_t i = 0; i < (size_t)T * N; ++i) if (memcmp(&snap[i], &got[i], 4)) ++bad;
        free(pristine); free(snap);
        if (bad) {
            snprintf(err, errlen, "q_finish_ffn_batch is not reproducible: %zu of %zu "
                     "floats differ", bad, (size_t)T * N);
            return 1;
        }
    }
    // F32 projection used for alpha/beta.
    {
        id<MTLComputePipelineState> p = make_pipe(lib, @"q_gemm_f32_batch", err, errlen);
        if (!p) return 1;
        const uint32_t M = 64, K = 2048, T = 128;
        id<MTLBuffer> W = buf((size_t)M * K * 4);
        id<MTLBuffer> X = buf((size_t)T * K * 4);
        id<MTLBuffer> Y = buf((size_t)T * M * 4);
        if (!W || !X || !Y) { snprintf(err, errlen, "allocation failed"); return 1; }
        srand(17);
        float *wp = W.contents, *xp = X.contents;
        for (size_t i = 0; i < (size_t)M * K; ++i) wp[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
        for (size_t i = 0; i < (size_t)T * K; ++i) xp[i] = ((int)(rand() % 2001) - 1000) / 1000.0f;
        struct { uint32_t M, K, T, pad; } pp = { M, K, T, 0 };
        NSArray *bufs = @[ W, X, Y ];
        if (check_twice(q, p, bufs, &pp, sizeof(pp), (M + 3u) / 4u, (T + 31u) / 32u,
                        128, 2, (size_t)T * M * 4, "q_gemm_f32_batch", err, errlen)) return 1;
    }
    return 0;
}

// CPU softmax + top-k with the tie-break both router kernels use (larger value
// wins, smaller index wins a tie), with the chosen weights renormalised. The
// selection is done on the logits: softmax is monotone in the logit, so rounding
// in the kernel's exp cannot reorder two distinct logits.
static void cpu_router_topk(const float* logits, uint32_t n, uint32_t k,
                            uint32_t* ids, float* wts) {
    double p[256];
    double mx = -INFINITY;
    for (uint32_t i = 0; i < n; ++i)
        if ((double)logits[i] > mx) mx = (double)logits[i];
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        p[i] = exp((double)logits[i] - mx);
        sum += p[i];
    }
    for (uint32_t j = 0; j < k; ++j) {
        uint32_t bi = 0;
        bool found = false;
        for (uint32_t i = 0; i < n; ++i) {
            bool taken = false;
            for (uint32_t t = 0; t < j; ++t)
                if (ids[t] == i) { taken = true; break; }
            if (taken) continue;
            if (!found || logits[i] > logits[bi]) { bi = i; found = true; }
        }
        ids[j] = bi;
        wts[j] = (float)p[bi];
    }
    double wsum = 0.0;
    for (uint32_t j = 0; j < k; ++j) wsum += (double)wts[j];
    for (uint32_t j = 0; j < k; ++j) wts[j] = (float)((double)wts[j] / wsum);
}

// Both routers select top-k weights through a two-phase threadgroup reduction
// that reuses one threadgroup slot for the maximum and then for the sums. Without
// a barrier between the phases a thread reads a partial maximum and normalises by
// a partial sum, which is how Qwen prefill came to differ on every logit. The
// wrong value depends on threadgroup scheduling, so one dispatch can come out
// right: compare many dispatches against a CPU softmax top-k and require the
// selected ids to match and the weights to agree within float slop.
static int check_router_topk(id<MTLLibrary> lib, id<MTLCommandQueue> q,
                             NSString* kernel, const char* what, uint32_t rows,
                             uint32_t n_exp, uint32_t k, uint32_t threads,
                             uint32_t reps, char* err, size_t errlen) {
    if (n_exp > 256u || rows > 256u || k > 8u) {
        snprintf(err, errlen, "%s: %u rows, %u experts, k %u exceeds the harness",
                 what, rows, n_exp, k);
        return 1;
    }
    id<MTLComputePipelineState> ps = make_pipe(lib, kernel, err, errlen);
    if (!ps) return 1;
    id<MTLBuffer> lg = buf((size_t)rows * n_exp * 4);
    id<MTLBuffer> ids = buf((size_t)rows * k * 4);
    id<MTLBuffer> wts = buf((size_t)rows * k * 4);
    if (!lg || !ids || !wts) { snprintf(err, errlen, "allocation failed"); return 1; }
    srand(101 + rows + n_exp);
    float* lp = lg.contents;
    for (size_t i = 0; i < (size_t)rows * n_exp; ++i)
        lp[i] = (float)((int)(rand() % 20001) - 10000) / 1000.0f;
    uint32_t ref_ids[256 * 8];
    float ref_wts[256 * 8];
    for (uint32_t r = 0; r < rows; ++r)
        cpu_router_topk(lp + (size_t)r * n_exp, n_exp, k,
                        ref_ids + (size_t)r * k, ref_wts + (size_t)r * k);
    struct { uint32_t n_exp, k, pad0, pad1; } pp = { n_exp, k, 0, 0 };
    NSArray* bufs = @[ lg, ids, wts ];
    for (uint32_t it = 0; it < reps; ++it) {
        dispatch3d(q, ps, bufs, &pp, sizeof(pp), rows, 1, 1, threads, err, errlen);
        if (err[0]) return 1;
        const uint32_t* got_ids = ids.contents;
        const float* got_wts = wts.contents;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t j = 0; j < k; ++j) {
                const size_t i = (size_t)r * k + j;
                if (got_ids[i] != ref_ids[i]) {
                    snprintf(err, errlen,
                             "%s picked expert %u at row %u k %u where the softmax "
                             "top-k has %u (repeat %u)", what, got_ids[i], r, j,
                             ref_ids[i], it);
                    return 1;
                }
                if (!(fabsf(got_wts[i] - ref_wts[i]) <= 1e-4f)) {
                    snprintf(err, errlen,
                             "%s weight %.7g at row %u k %u against softmax top-k "
                             "%.7g (repeat %u)", what, (double)got_wts[i], r, j,
                             (double)ref_wts[i], it);
                    return 1;
                }
            }
        }
    }
    return 0;
}

static int check_qwen_skinny(id<MTLLibrary> lib, id<MTLCommandQueue> q, char *err, size_t errlen) {
    id<MTLComputePipelineState> p_q4 = make_pipe(lib, @"q_gemm_q4_skinny", err, errlen);
    id<MTLComputePipelineState> p_half = make_pipe(lib, @"q_gemm_half_skinny", err, errlen);
    if (!p_q4 || !p_half) return 1;

    const uint32_t M = 70, K = 128, nb = K / 32;
    const uint32_t rs = nb * 18u;
    const uint32_t Ns[4] = { 1, 4, 8, 16 };
    id<MTLBuffer> Wq4 = buf((size_t)M * rs);
    id<MTLBuffer> Wh = buf((size_t)M * K * 2);
    if (!Wq4 || !Wh) { snprintf(err, errlen, "allocation failed"); return 1; }
    uint8_t *wq = Wq4.contents;
    __fp16 *wh = Wh.contents;
    srand(303);
    for (uint32_t r = 0; r < M; ++r) {
        uint8_t *row = wq + (size_t)r * rs;
        for (uint32_t b = 0; b < nb; ++b) {
            uint8_t *qs = row + (size_t)b * 16u;
            for (uint32_t i = 0; i < 16; ++i) qs[i] = (uint8_t)rand();
            __fp16 d = (__fp16)(0.002f * (1 + rand() % 10));
            memcpy(row + (size_t)nb * 16u + (size_t)b * 2u, &d, 2);
        }
        for (uint32_t k = 0; k < K; ++k)
            wh[(size_t)r * K + k] = (__fp16)(((rand() % 2001) - 1000) / 1000.0f);
    }

    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t N = Ns[ni];
        id<MTLBuffer> X = buf((size_t)N * K * 2);
        id<MTLBuffer> Yq4 = buf((size_t)N * M * 4);
        id<MTLBuffer> Yh = buf((size_t)N * M * 4);
        if (!X || !Yq4 || !Yh) { snprintf(err, errlen, "allocation failed"); return 1; }
        __fp16 *xh = X.contents;
        for (uint32_t i = 0; i < N * K; ++i)
            xh[i] = (__fp16)(((rand() % 2001) - 1000) / 1000.0f);
        float *yq = Yq4.contents, *yh = Yh.contents;
        for (uint32_t i = 0; i < N * M; ++i) { yq[i] = NAN; yh[i] = NAN; }

        struct QGemmTensorParamsC pq = { M, N, K, rs };
        struct QGemmTensorParamsC ph = { M, N, K, 0 };
        const uint32_t gx = (M + 31) / 32;
        dispatch(q, p_q4, @[Wq4, X, Yq4], &pq, sizeof(pq), gx, 1, 128, err, errlen);
        if (err[0]) return 1;
        dispatch(q, p_half, @[Wh, X, Yh], &ph, sizeof(ph), gx, 1, 128, err, errlen);
        if (err[0]) return 1;

        int bad = 0;
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t m = 0; m < M; ++m) {
                const uint8_t *wrow = wq + (size_t)m * rs;
                double rq = 0.0, rh = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    const double xv = (double)xh[(size_t)n * K + k];
                    const uint32_t b = k / 32u, t = k % 32u;
                    const uint8_t *block = wrow + (size_t)b * 16u;
                    const uint32_t byte = block[t < 16u ? t : t - 16u];
                    const uint32_t nib = (t < 16u) ? (byte & 0xFu) : (byte >> 4);
                    const double d = read_half(wrow + (size_t)nb * 16u + (size_t)b * 2u);
                    rq += xv * d * ((double)nib - 8.0);
                    rh += xv * (double)wh[(size_t)m * K + k];
                }
                const double gq = (double)yq[(size_t)n * M + m];
                const double gh = (double)yh[(size_t)n * M + m];
                const double tolq = 0.01 + 0.005 * fabs(rq);
                const double tolh = 0.005 + 0.005 * fabs(rh);
                if (!(fabs(gq - rq) < tolq) || !(fabs(gh - rh) < tolh)) {
                    if (bad < 5)
                        fprintf(stderr, "  wrong skinny N=%u n=%u m=%u refq=%.5f gotq=%.5f refh=%.5f goth=%.5f\n",
                                N, n, m, rq, gq, rh, gh);
                    bad++;
                }
            }
        }
        if (bad) {
            snprintf(err, errlen, "skinny QMM N=%u: %d wrong outputs", N, bad);
            return 1;
        }
    }
    return 0;
}

static int check_gemma_fused_epilogue(id<MTLLibrary> lib, id<MTLCommandQueue> q, char *err, size_t errlen) {
    id<MTLComputePipelineState> ps = make_pipe(lib, @"rms_norm_epilogue_moe_fused", err, errlen);
    if (!ps) return 1;
    const uint32_t n = 2816, S = 8;
    const float eps = 1e-5f, scale = 0.7f;
    id<MTLBuffer> partials = buf((size_t)S * n * 4);
    id<MTLBuffer> dense = buf((size_t)n * 4);
    id<MTLBuffer> res = buf((size_t)n * 4);
    id<MTLBuffer> w1 = buf((size_t)n * 4);
    id<MTLBuffer> w2 = buf((size_t)n * 4);
    id<MTLBuffer> wp = buf((size_t)n * 4);
    id<MTLBuffer> wn = buf((size_t)n * 4);
    id<MTLBuffer> outx = buf((size_t)n * 4);
    id<MTLBuffer> outxn = buf((size_t)n * 4);
    if (!partials || !dense || !res || !w1 || !w2 || !wp || !wn || !outx || !outxn) {
        snprintf(err, errlen, "allocation failed");
        return 1;
    }
    float *pp = partials.contents, *dp = dense.contents, *rp = res.contents;
    float *p1 = w1.contents, *p2 = w2.contents, *pwp = wp.contents, *pwn = wn.contents;
    srand(404);
    for (uint32_t i = 0; i < S * n; ++i) pp[i] = (float)((rand() % 2001) - 1000) / 1000.0f;
    for (uint32_t i = 0; i < n; ++i) {
        dp[i] = (float)((rand() % 2001) - 1000) / 1000.0f;
        rp[i] = (float)((rand() % 2001) - 1000) / 1000.0f;
        p1[i] = 0.5f + (float)(rand() % 1001) / 1000.0f;
        p2[i] = 0.5f + (float)(rand() % 1001) / 1000.0f;
        pwp[i] = 0.5f + (float)(rand() % 1001) / 1000.0f;
        pwn[i] = 0.5f + (float)(rand() % 1001) / 1000.0f;
    }

    double *norm1 = malloc((size_t)n * sizeof(double));
    double *comb = malloc((size_t)n * sizeof(double));
    double *ffn = malloc((size_t)n * sizeof(double));
    double *refx = malloc((size_t)n * sizeof(double));
    double *refxn = malloc((size_t)n * sizeof(double));
    if (!norm1 || !comb || !ffn || !refx || !refxn) {
        free(norm1); free(comb); free(ffn); free(refx); free(refxn);
        snprintf(err, errlen, "allocation failed");
        return 1;
    }
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += (double)dp[i] * (double)dp[i];
    double inv1 = 1.0 / sqrt(ss / (double)n + (double)eps);
    for (uint32_t i = 0; i < n; ++i) norm1[i] = (double)dp[i] * inv1 * (double)p1[i];
    ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        double v = 0.0;
        for (uint32_t s = 0; s < S; ++s) v += (double)pp[(size_t)s * n + i];
        comb[i] = v;
        ss += v * v;
    }
    double inv2 = 1.0 / sqrt(ss / (double)n + (double)eps);
    for (uint32_t i = 0; i < n; ++i) ffn[i] = comb[i] * inv2 * (double)p2[i] + norm1[i];
    ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += ffn[i] * ffn[i];
    double inv3 = 1.0 / sqrt(ss / (double)n + (double)eps);
    for (uint32_t i = 0; i < n; ++i)
        refx[i] = (ffn[i] * inv3 * (double)pwp[i] + (double)rp[i]) * (double)scale;
    ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += refx[i] * refx[i];
    double inv4 = 1.0 / sqrt(ss / (double)n + (double)eps);
    for (uint32_t i = 0; i < n; ++i) refxn[i] = refx[i] * inv4 * (double)pwn[i];

    float *ox = outx.contents, *oxn = outxn.contents;
    for (uint32_t i = 0; i < n; ++i) { ox[i] = NAN; oxn[i] = NAN; }
    struct NormMoeFusedDecodeParamsC p = { n, eps, scale, S };
    dispatch(q, ps, @[partials, dense, res, w1, w2, wp, wn, outx, outxn], &p, sizeof(p),
             1, 1, 1024, err, errlen);
    if (err[0]) {
        free(norm1); free(comb); free(ffn); free(refx); free(refxn);
        return 1;
    }
    int bad = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const double ex = fabs((double)ox[i] - refx[i]);
        const double en = fabs((double)oxn[i] - refxn[i]);
        const double tx = 2e-4 + 2e-4 * fabs(refx[i]);
        const double tn = 2e-4 + 2e-4 * fabs(refxn[i]);
        if (!(ex < tx) || !(en < tn)) {
            if (bad < 5)
                fprintf(stderr, "  wrong fused epilogue i=%u refx=%.6f gotx=%.6f refxn=%.6f gotxn=%.6f\n",
                        i, refx[i], (double)ox[i], refxn[i], (double)oxn[i]);
            bad++;
        }
    }
    free(norm1); free(comb); free(ffn); free(refx); free(refxn);
    if (bad) {
        snprintf(err, errlen, "fused decode epilogue: %d wrong outputs", bad);
        return 1;
    }
    return 0;
}


// ---- Online-softmax attention and TensorOps QK parity checks --------------

struct FlashAttnParamsC {
    uint32_t n_head, n_kv, hd, N, max_ctx, base_pos, scale_bits, pad;
};
struct G4FlashAttnParamsC {
    uint32_t n_head, n_kv, hd, N, max_ctx, base_pos, scale_bits, window;
};
struct QwenQkParamsC {
    uint32_t n_head, n_kv, hd, N, max_ctx, base_pos;
};
struct G4QkParamsC {
    uint32_t n_head, n_kv, hd, N, max_ctx, pad;
};

static uint32_t float_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static uint32_t pad_up(uint32_t x, uint32_t a) {
    return ((x + a - 1u) / a) * a;
}

static uint32_t next_u32(uint32_t *st) {
    *st = *st * 1664525u + 1013904223u;
    return *st;
}

static float rand_sym(uint32_t *st) {
    const int v = (int)((next_u32(st) >> 8) & 0xFFFFu);
    return ((float)v / 32768.0f - 1.0f) * 0.5f;
}

static double g_attn_maxerr;

static int compare_attn_output(const char *label, const __fp16 *got, const double *ref,
                               size_t count, double tol_abs, double tol_rel, int quiet,
                               char *err, size_t errlen) {
    int bad = 0;
    double maxerr = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double g = (double)got[i];
        const double r = ref[i];
        const double e = fabs(g - r);
        if (!(e <= maxerr)) maxerr = e;
        const double tol = tol_abs + tol_rel * fabs(r);
        if (!(e <= tol)) {
            if (!quiet && bad < 5)
                fprintf(stderr, "  wrong %s idx=%zu ref=%.6f got=%.6f err=%.6f tol=%.6f\n",
                        label, i, r, g, e, tol);
            bad++;
        }
    }
    if (!quiet && maxerr > g_attn_maxerr) g_attn_maxerr = maxerr;
    if (bad) {
        snprintf(err, errlen, "%s: %d wrong outputs (maxerr=%.6f)", label, bad, maxerr);
        return 1;
    }
    return 0;
}

// CPU reference for causal (+ optional sliding window) prefill attention with
// GQA head mapping and an optional per-element gate (Qwen).
static void ref_attention(const __fp16 *Q, const __fp16 *K, const __fp16 *V,
                          uint32_t n_head, uint32_t n_kv, uint32_t hd,
                          uint32_t N, uint32_t max_ctx, uint32_t base_pos,
                          uint32_t window, float scale, const float *G,
                          double *ref) {
    const uint32_t group = n_head / n_kv;
    double *w = (double *)malloc((size_t)max_ctx * sizeof(double));
    for (uint32_t q = 0; q < N; ++q) {
        for (uint32_t h = 0; h < n_head; ++h) {
            const uint32_t kvh = h / group;
            const uint32_t causal_end = base_pos + q;
            const uint32_t wstart = (window > 0u && causal_end + 1u > window)
                ? (causal_end + 1u - window) : 0u;
            double mx = -1e300;
            for (uint32_t k = wstart; k <= causal_end; ++k) {
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    const size_t qi = ((size_t)q * n_head + h) * hd + d;
                    const size_t ki = ((size_t)kvh * max_ctx + k) * hd + d;
                    dot += (double)Q[qi] * (double)K[ki];
                }
                const double s = dot * (double)scale;
                w[k] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (uint32_t k = wstart; k <= causal_end; ++k) {
                w[k] = exp(w[k] - mx);
                sum += w[k];
            }
            for (uint32_t d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (uint32_t k = wstart; k <= causal_end; ++k) {
                    const size_t vi = ((size_t)kvh * max_ctx + k) * hd + d;
                    acc += w[k] / sum * (double)V[vi];
                }
                const size_t oi = ((size_t)q * n_head + h) * hd + d;
                if (G) acc *= (double)G[oi];
                ref[oi] = acc;
            }
        }
    }
    free(w);
}

static int check_flash_attention(id<MTLLibrary> qwlib, id<MTLLibrary> g4lib,
                                 id<MTLCommandQueue> q, char *err, size_t errlen,
                                 int *negative_done, int gemma_only) {
    id<MTLComputePipelineState> p_qwen = gemma_only ? nil : make_pipe(qwlib, @"q_attn_flash", err, errlen);
    id<MTLComputePipelineState> p_g4 = gemma_only ? make_pipe(g4lib, @"g4_attn_flash", err, errlen) : nil;
    id<MTLComputePipelineState> p_g4_512 = gemma_only ? make_pipe(g4lib, @"g4_attn_flash512", err, errlen) : nil;
    if (gemma_only) {
        if (!p_g4 || !p_g4_512) return 1;
    } else {
        if (!p_qwen) return 1;
    }

    struct Case {
        int kind; // 0 qwen, 1 g4-256, 2 g4-512
        uint32_t N, base_pos, window, n_head, n_kv;
    };
    const struct Case cases[] = {
        { 0, 32, 0, 0, 4, 2 },
        { 0, 64, 0, 0, 4, 2 },
        { 0, 100, 0, 0, 4, 2 },
        { 0, 64, 13, 0, 4, 2 },
        { 1, 32, 0, 0, 4, 2 },
        { 1, 64, 0, 16, 4, 2 },
        { 1, 100, 0, 0, 4, 2 },
        { 1, 64, 32, 0, 4, 2 },
        { 1, 100, 45, 40, 4, 2 },
        { 1, 64, 0, 128, 4, 2 },
        { 2, 32, 0, 0, 4, 2 },
        { 2, 64, 0, 20, 4, 2 },
        { 2, 100, 20, 0, 4, 2 },
        { 2, 64, 64, 32, 4, 2 },
    };
    const int n_cases = (int)(sizeof(cases) / sizeof(cases[0]));
    for (int ci = 0; ci < n_cases; ++ci) {
        const struct Case c = cases[ci];
        const bool qwen = (c.kind == 0);
        if (gemma_only && qwen) continue;
        if (!gemma_only && !qwen) continue;
        const uint32_t hd = (c.kind == 2) ? 512u : 256u;
        const uint32_t N = c.N, base_pos = c.base_pos, window = c.window;
        const uint32_t n_head = c.n_head, n_kv = c.n_kv;
        const uint32_t max_ctx = pad_up(base_pos + N, 64u);
        const uint32_t qpad = pad_up(N, 32u);
        const bool has_gate = qwen;
        const uint32_t tx = qwen ? 128u : 256u;
        const float scale = qwen ? (1.0f / sqrtf((float)hd)) : 1.0f;
        const char *kname = qwen ? "q_attn_flash" : (c.kind == 1 ? "g4_attn_flash" : "g4_attn_flash512");
        id<MTLComputePipelineState> ps = qwen ? p_qwen : (c.kind == 1 ? p_g4 : p_g4_512);

        const size_t q_elems = (size_t)qpad * n_head * hd;
        const size_t kv_elems = (size_t)n_kv * max_ctx * hd;
        const size_t o_elems = (size_t)N * n_head * hd;
        id<MTLBuffer> Qb = buf(q_elems * 2), Kb = buf(kv_elems * 2), Vb = buf(kv_elems * 2);
        id<MTLBuffer> Ob = buf(o_elems * 2), Gb = buf(has_gate ? o_elems * 4 : 16);
        if (!Qb || !Kb || !Vb || !Ob || !Gb) { snprintf(err, errlen, "allocation failed"); return 1; }
        __fp16 *Q = Qb.contents, *K = Kb.contents, *V = Vb.contents, *O = Ob.contents;
        float *G = Gb.contents;
        uint32_t st = 0xE62u + (uint32_t)ci * 977u;
        memset(Q, 0, q_elems * 2);
        for (size_t i = 0; i < (size_t)N * n_head * hd; ++i) Q[i] = (__fp16)rand_sym(&st);
        for (size_t i = 0; i < kv_elems; ++i) {
            K[i] = (__fp16)rand_sym(&st);
            V[i] = (__fp16)rand_sym(&st);
        }
        for (size_t i = 0; i < o_elems; ++i) {
            O[i] = (__fp16)NAN;
            if (has_gate) G[i] = rand_sym(&st) * 2.0f;
        }
        const uint32_t sb = float_bits(scale);
        if (qwen) {
            struct FlashAttnParamsC p = { n_head, n_kv, hd, N, max_ctx, base_pos, sb, 0u };
            dispatch(q, ps, @[Qb, Kb, Vb, Gb, Ob], &p, sizeof(p), n_head, (N + 31u) / 32u, tx, err, errlen);
        } else {
            struct G4FlashAttnParamsC p = { n_head, n_kv, hd, N, max_ctx, base_pos, sb, window };
            dispatch(q, ps, @[Qb, Kb, Vb, Ob], &p, sizeof(p), n_head, (N + 31u) / 32u, tx, err, errlen);
        }
        if (err[0]) return 1;

        double *ref = (double *)malloc(o_elems * sizeof(double));
        if (!ref) { snprintf(err, errlen, "allocation failed"); return 1; }
        ref_attention(Q, K, V, n_head, n_kv, hd, N, max_ctx, base_pos, window, scale,
                      has_gate ? G : NULL, ref);
        char label[128];
        snprintf(label, sizeof(label), "%s N=%u base=%u win=%u hd=%u", kname, N, base_pos, window, hd);
        const int rc = compare_attn_output(label, O, ref, o_elems, 4e-3, 4e-3, 0, err, errlen);
        if (rc != 0) { free(ref); return 1; }

        // Negative control: corrupt one output and verify the comparator rejects it.
        if (negative_done && !*negative_done) {
            const __fp16 saved = O[0];
            O[0] = (__fp16)((double)saved + 0.25);
            char nerr[256] = {0};
            const int nrc = compare_attn_output("negative-control", O, ref, o_elems, 4e-3, 4e-3,
                                                1, nerr, sizeof(nerr));
            O[0] = saved;
            if (nrc == 0) {
                free(ref);
                snprintf(err, errlen, "negative control failed to catch a 0.25 output corruption");
                return 1;
            }
            *negative_done = 1;
        }
        free(ref);
    }
    return 0;
}

static int check_g4_qk_tensor(id<MTLLibrary> lib, id<MTLCommandQueue> q, char *err, size_t errlen) {
    id<MTLComputePipelineState> p32 = make_pipe(lib, @"attn_qk_tensor", err, errlen);
    id<MTLComputePipelineState> p64 = make_pipe(lib, @"attn_qk_tensor64", err, errlen);
    id<MTLComputePipelineState> p128 = make_pipe(lib, @"attn_qk_tensor128", err, errlen);
    if (!p32 || !p64 || !p128) return 1;

    struct QkCase { uint32_t tile, N, pad, hd; };
    const struct QkCase cases[] = {
        { 32, 100, 128, 256 },
        { 32, 64, 64, 512 },
        { 64, 64, 64, 256 },
        { 64, 100, 128, 256 },
        { 64, 128, 128, 512 },
        { 128, 100, 128, 256 },
        { 128, 128, 128, 512 },
    };
    const int n_cases = (int)(sizeof(cases) / sizeof(cases[0]));
    for (int ci = 0; ci < n_cases; ++ci) {
        const struct QkCase c = cases[ci];
        const uint32_t tile = c.tile, N = c.N, pad = c.pad, hd = c.hd;
        const uint32_t n_head = 4, n_kv = 2, group = n_head / n_kv;
        const uint32_t qpad = pad_up(N, 32u);
        if (pad < qpad || (pad % tile) != 0u) { snprintf(err, errlen, "bad qk test pad"); return 1; }
        id<MTLComputePipelineState> ps = tile == 32 ? p32 : (tile == 64 ? p64 : p128);
        const size_t q_elems = (size_t)qpad * n_head * hd;
        const size_t k_elems = (size_t)n_kv * pad * hd;
        const size_t s_elems = (size_t)n_head * pad * pad;
        id<MTLBuffer> Qb = buf(q_elems * 2), Kb = buf(k_elems * 2), Sb = buf(s_elems * 4);
        if (!Qb || !Kb || !Sb) { snprintf(err, errlen, "allocation failed"); return 1; }
        __fp16 *Q = Qb.contents, *K = Kb.contents;
        float *S = Sb.contents;
        uint32_t st = 0x9620u + (uint32_t)ci * 131u;
        memset(Q, 0, q_elems * 2);
        for (size_t i = 0; i < (size_t)N * n_head * hd; ++i) Q[i] = (__fp16)rand_sym(&st);
        for (size_t i = 0; i < k_elems; ++i) K[i] = (__fp16)rand_sym(&st);
        for (size_t i = 0; i < s_elems; ++i) S[i] = NAN;
        struct G4QkParamsC p = { n_head, n_kv, hd, N, pad, pad };
        dispatch3d(q, ps, @[Qb, Kb, Sb], &p, sizeof(p), n_head, qpad / 32u, pad / tile, 128u, err, errlen);
        if (err[0]) return 1;

        int bad = 0;
        double maxerr = 0.0;
        for (uint32_t h = 0; h < n_head; ++h) {
            const uint32_t kvh = h / group;
            for (uint32_t q0 = 0; q0 < qpad; q0 += 32u) {
                for (uint32_t k0 = 0; k0 < pad; k0 += tile) {
                    const bool skip = (k0 > q0 + 31u);
                    for (uint32_t r = 0; r < 32u; ++r) {
                        for (uint32_t cidx = 0; cidx < tile; ++cidx) {
                            const uint32_t qq = q0 + r, kk = k0 + cidx;
                            if (qq >= qpad || kk >= pad) continue;
                            float got = S[((size_t)h * pad + qq) * pad + kk];
                            if (skip) {
                                if (!isnan(got)) {
                                    if (bad < 5)
                                        fprintf(stderr, "  %s wrote skipped tile h=%u q=%u k=%u\n",
                                                tile == 32 ? "attn_qk_tensor" : (tile == 64 ? "attn_qk_tensor64" : "attn_qk_tensor128"),
                                                h, qq, kk);
                                    bad++;
                                }
                                continue;
                            }
                            double dot = 0.0;
                            for (uint32_t d = 0; d < hd; ++d) {
                                const size_t qi = ((size_t)qq * n_head + h) * hd + d;
                                const size_t ki = ((size_t)kvh * pad + kk) * hd + d;
                                dot += (double)Q[qi] * (double)K[ki];
                            }
                            const double e = fabs((double)got - dot);
                            if (e > maxerr) maxerr = e;
                            if (!(e <= 5e-3 + 5e-3 * fabs(dot))) {
                                if (bad < 5)
                                    fprintf(stderr, "  wrong qk tile=%u N=%u pad=%u hd=%u h=%u q=%u k=%u ref=%.6f got=%.6f\n",
                                            tile, N, pad, hd, h, qq, kk, dot, (double)got);
                                bad++;
                            }
                        }
                    }
                }
            }
        }
        if (maxerr > g_attn_maxerr) g_attn_maxerr = maxerr;
        if (bad) {
            snprintf(err, errlen, "Gemma attn_qk_tensor%u N=%u pad=%u hd=%u: %d wrong outputs",
                     tile == 32 ? 0u : tile, N, pad, hd, bad);
            return 1;
        }
    }
    return 0;
}

static int check_qwen_qk_tensor(id<MTLLibrary> lib, id<MTLCommandQueue> q, char *err, size_t errlen) {
    id<MTLComputePipelineState> ps = make_pipe(lib, @"q_attn_qk_tensor", err, errlen);
    if (!ps) return 1;
    struct QCase { uint32_t N, base_pos, hd; };
    const struct QCase cases[] = {
        { 64, 0, 256 },
        { 100, 17, 256 },
        { 32, 33, 256 },
    };
    const int n_cases = (int)(sizeof(cases) / sizeof(cases[0]));
    for (int ci = 0; ci < n_cases; ++ci) {
        const struct QCase c = cases[ci];
        const uint32_t N = c.N, base_pos = c.base_pos, hd = c.hd;
        const uint32_t n_head = 4, n_kv = 2, group = n_head / n_kv;
        const uint32_t qpad = pad_up(N, 32u);
        const uint32_t kpad = pad_up(base_pos + N, 32u);
        const size_t q_elems = (size_t)qpad * n_head * hd;
        const size_t kv_elems = (size_t)n_kv * kpad * hd;
        const size_t s_elems = (size_t)n_head * qpad * kpad;
        id<MTLBuffer> Qb = buf(q_elems * 2), Kb = buf(kv_elems * 2), Sb = buf(s_elems * 4);
        if (!Qb || !Kb || !Sb) { snprintf(err, errlen, "allocation failed"); return 1; }
        __fp16 *Q = Qb.contents, *K = Kb.contents;
        float *S = Sb.contents;
        uint32_t st = 0x9260u + (uint32_t)ci * 173u;
        memset(Q, 0, q_elems * 2);
        for (size_t i = 0; i < (size_t)N * n_head * hd; ++i) Q[i] = (__fp16)rand_sym(&st);
        for (size_t i = 0; i < kv_elems; ++i) K[i] = (__fp16)rand_sym(&st);
        for (size_t i = 0; i < s_elems; ++i) S[i] = NAN;
        struct QwenQkParamsC p = { n_head, n_kv, hd, N, kpad, base_pos };
        dispatch3d(q, ps, @[Qb, Kb, Sb], &p, sizeof(p), n_head, qpad / 32u, kpad / 32u, 128u, err, errlen);
        if (err[0]) return 1;

        int bad = 0;
        double maxerr = 0.0;
        for (uint32_t h = 0; h < n_head; ++h) {
            const uint32_t kvh = h / group;
            for (uint32_t q0 = 0; q0 < qpad; q0 += 32u) {
                for (uint32_t k0 = 0; k0 < kpad; k0 += 32u) {
                    const bool skip = (k0 > base_pos + q0 + 31u);
                    for (uint32_t r = 0; r < 32u; ++r) {
                        for (uint32_t cc = 0; cc < 32u; ++cc) {
                            const uint32_t qq = q0 + r, kk = k0 + cc;
                            if (qq >= qpad || kk >= kpad) continue;
                            float got = S[((size_t)h * qpad + qq) * kpad + kk];
                            if (skip) {
                                if (!isnan(got)) {
                                    if (bad < 5)
                                        fprintf(stderr, "  q_attn_qk_tensor wrote skipped tile h=%u q=%u k=%u\n",
                                                h, qq, kk);
                                    bad++;
                                }
                                continue;
                            }
                            double dot = 0.0;
                            for (uint32_t d = 0; d < hd; ++d) {
                                const size_t qi = ((size_t)qq * n_head + h) * hd + d;
                                const size_t ki = ((size_t)kvh * kpad + kk) * hd + d;
                                dot += (double)Q[qi] * (double)K[ki];
                            }
                            const double e = fabs((double)got - dot);
                            if (e > maxerr) maxerr = e;
                            if (!(e <= 5e-3 + 5e-3 * fabs(dot))) {
                                if (bad < 5)
                                    fprintf(stderr, "  wrong q_attn_qk N=%u base=%u h=%u q=%u k=%u ref=%.6f got=%.6f\n",
                                            N, base_pos, h, qq, kk, dot, (double)got);
                                bad++;
                            }
                        }
                    }
                }
            }
        }
        if (maxerr > g_attn_maxerr) g_attn_maxerr = maxerr;
        if (bad) {
            snprintf(err, errlen, "Qwen q_attn_qk_tensor N=%u base=%u: %d wrong outputs", N, base_pos, bad);
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) { fprintf(stderr, "metal-check: no Metal device\n"); return 1; }
        id<MTLCommandQueue> q = [g_dev newCommandQueue];
        NSString *dir = argc > 1 ? [NSString stringWithUTF8String:argv[1]] : @"shaders/mac";
        char err[2048] = {0};
        const char *names[] = { "gemma4.metal", "qwen.metal", "dflash.metal", "gemv.metal" };
        id<MTLLibrary> g4 = nil, qw = nil, df = nil;
        for (int i = 0; i < 4; ++i) {
            NSString *p = [dir stringByAppendingPathComponent:[NSString stringWithUTF8String:names[i]]];
            err[0] = 0;
            id<MTLLibrary> lib = load_lib(p, err, sizeof(err));
            if (!lib) { fprintf(stderr, "metal-check: %s\n", err); return 1; }
            printf("ok: compiled %s\n", names[i]);
            if (i == 0) g4 = lib;
            if (i == 1) qw = lib;
            if (i == 2) df = lib;
        }
        err[0] = 0;
        if (check_moe(g4, q, err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        printf("ok: grouped MoE kernels match the CPU reference\n");
        err[0] = 0;
        if (check_softcap(g4, q, err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        printf("ok: softcap_rows matches the CPU reference\n");
        err[0] = 0;
        if (check_long_attention(g4, df, q, err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        printf("ok: long-context attention kernels match the CPU reference\n");
        err[0] = 0;
        if (check_qwen_gemv(qw, q, err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        printf("ok: Qwen IQ4_XS/Q6_K GEMV kernels (r4 and original) match the CPU reference\n");
        err[0] = 0;
        if (check_qwen_gemm_determinism(qw, q, err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        printf("ok: Qwen dense Q4 prefill GEMM is reproducible across dispatches\n");
        err[0] = 0;
        if (check_qwen_batch_determinism(qw, q, err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        printf("ok: Qwen conv, GDN step, L2, norm, finish and f32 batch kernels are reproducible\n");
        err[0] = 0;
        if (check_gemma4_router(g4, q, err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        printf("ok: Gemma-4 router selection is reproducible and normalized\n");
        err[0] = 0;
        // router_select computes one row per dispatch: it takes no row index and
        // gemma4.blood dispatches it with a 1,1,1 grid, so a 4-threadgroup grid
        // leaves rows 1..3 untouched and compares zeros. Measured directly: with
        // grid 4 the ids beyond row 0 stay zero while the same logits at offset 0
        // give row 1 its real top-k. The 24 repeats are what the coverage here is.
        if (check_router_topk(g4, q, @"router_select", "gemma4 router_select",
                              1u, 128u, 4u, 128u, 24u, err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        err[0] = 0;
        if (check_router_topk(qw, q, @"q_router_select", "q_router_select",
                              1u, 256u, 8u, 256u, 24u, err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        err[0] = 0;
        if (check_router_topk(qw, q, @"q_router_select_batch",
                              "q_router_select_batch", 32u, 256u, 8u, 256u, 24u,
                              err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        // A pass here means the reduction arithmetic is right. It does NOT mean the
        // threadgroup barriers in the two-phase reduction are unnecessary: without
        // any skew the simdgroups stay in step and the race cannot show. Measured
        // by generating two copies of router_select that differ only by those
        // barriers and burning busy cycles in simdgroups 1..3 before the max is
        // read: at zero skew both agree with the CPU reference, and at 4,000 cycles
        // and above the copy without the barriers returns ids 39 66 63 112 against
        // the correct 26 39 66 63 while the copy with them stays exact, up to
        // 4,000,000 cycles. So removing a barrier has to be argued from the memory
        // model, not inferred from this check going green.
        printf("ok: router top-k matches a CPU softmax top-k over 24 dispatches\n");
        err[0] = 0;
        if (check_qwen_skinny(qw, q, err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        printf("ok: Qwen skinny verify QMM (N=1,4,8,16) matches the CPU reference\n");
        err[0] = 0;
        if (check_gemma_fused_epilogue(g4, q, err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        printf("ok: Gemma-4 fused decode epilogue matches the CPU reference\n");
        g_attn_maxerr = 0.0;
        int negative_done = 0;
        err[0] = 0;
        if (check_flash_attention(qw, g4, q, err, sizeof(err), &negative_done, 0) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        printf("ok: Qwen q_attn_flash matches the CPU reference (max abs err %.2e)\n", g_attn_maxerr);
        g_attn_maxerr = 0.0;
        err[0] = 0;
        if (check_flash_attention(qw, g4, q, err, sizeof(err), NULL, 1) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        printf("ok: Gemma-4 g4_attn_flash/g4_attn_flash512 match the CPU reference (max abs err %.2e)\n", g_attn_maxerr);
        g_attn_maxerr = 0.0;
        err[0] = 0;
        if (check_g4_qk_tensor(g4, q, err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        printf("ok: Gemma-4 attn_qk_tensor/64/128 match the CPU reference (max abs err %.2e)\n", g_attn_maxerr);
        g_attn_maxerr = 0.0;
        err[0] = 0;
        if (check_qwen_qk_tensor(qw, q, err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        printf("ok: Qwen q_attn_qk_tensor matches the CPU reference (max abs err %.2e)\n", g_attn_maxerr);
        if (!negative_done) {
            fprintf(stderr, "metal-check: negative control did not run\n");
            return 1;
        }
        printf("ok: negative control catches a corrupted attention output\n");
        return 0;
    }
}
