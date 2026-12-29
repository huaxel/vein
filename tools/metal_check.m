// Model-free macOS Metal check: compiles every runtime shader and compares the
// Gemma4 grouped-MoE kernels (moe_tiles + gate_up/down grouped) against a CPU
// Q4_0 reference over synthetic weights and skewed expert counts.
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
    if (!p_tiles || !p_gu16 || !p_gu32 || !p_dn16 || !p_dn32) return 1;

    id<MTLBuffer> W = buf((size_t)E * eb), X = buf((size_t)(tot + 8) * K * 2);
    id<MTLBuffer> Yg = buf((size_t)(tot + 8) * M * 4), Yd = buf((size_t)(tot + 8) * M * 2);
    id<MTLBuffer> offs = buf((E + 1) * 4), tiles = buf(65536), nt = buf(16);
    if (!W || !X || !Yg || !Yd || !offs || !tiles || !nt) { snprintf(err, errlen, "allocation failed"); return 1; }

    uint8_t *w = W.contents;
    srand(7);
    for (uint32_t b = 0; b < E * M * (K / 32); ++b) {
        __fp16 s = (__fp16)(0.01f * (1 + rand() % 20));
        memcpy(w + b * 18, &s, 2);
        for (int j = 0; j < 16; ++j) w[b * 18 + 2 + j] = (uint8_t)rand();
    }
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

int main(int argc, char **argv) {
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) { fprintf(stderr, "metal-check: no Metal device\n"); return 1; }
        id<MTLCommandQueue> q = [g_dev newCommandQueue];
        NSString *dir = argc > 1 ? [NSString stringWithUTF8String:argv[1]] : @"shaders/mac";
        char err[2048] = {0};
        const char *names[] = { "gemma4.metal", "qwen.metal", "dflash.metal", "gemv.metal" };
        id<MTLLibrary> g4 = nil;
        for (int i = 0; i < 4; ++i) {
            NSString *p = [dir stringByAppendingPathComponent:[NSString stringWithUTF8String:names[i]]];
            err[0] = 0;
            id<MTLLibrary> lib = load_lib(p, err, sizeof(err));
            if (!lib) { fprintf(stderr, "metal-check: %s\n", err); return 1; }
            printf("ok: compiled %s\n", names[i]);
            if (i == 0) g4 = lib;
        }
        err[0] = 0;
        if (check_moe(g4, q, err, sizeof(err)) != 0) {
            fprintf(stderr, "metal-check: %s\n", err);
            return 1;
        }
        printf("ok: grouped MoE kernels match the CPU reference\n");
        return 0;
    }
}
