// Model-free macOS Metal check: compiles every runtime shader and compares the
// Gemma4 grouped-MoE kernels (moe_tiles + gate_up/down grouped) against a CPU
// Q4_0 reference over synthetic weights and skewed expert counts. It also runs
// fast synthetic-tensor parity checks for the Qwen IQ4_XS/Q6_K GEMVs, the Qwen
// skinny verify QMM (N=1,4,8,16), and the Gemma-4 fused decode epilogue.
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

static void dispatch(id<MTLCommandQueue> q, id<MTLComputePipelineState> ps,
                     NSArray<id<MTLBuffer>> *bufs, void *params, size_t params_len,
                     uint32_t gx, uint32_t gy, uint32_t tx, char *err, size_t errlen) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    NSUInteger nbufs = bufs.count;
    for (NSUInteger i = 0; i < nbufs; ++i) [enc setBuffer:bufs[i] offset:0 atIndex:i];
    [enc setBytes:params length:params_len atIndex:nbufs];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        snprintf(err, errlen, "dispatch failed: %s",
                 cb.error ? cb.error.localizedDescription.UTF8String : "command buffer failed");
    }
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
        return 0;
    }
}
