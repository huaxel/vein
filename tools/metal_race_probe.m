// Skew harness for tools/metal_race_probe.py.
//
// Loads one Metal source file, compiles it at runtime, runs a single router-style
// kernel (params are {n_a, n_b, pad0, pad1} with pad0 carrying the burn count),
// and prints every selected id and weight so the Python side can compare them
// with an exact reference. It does not judge anything itself.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 9) {
            fprintf(stderr, "usage: metal_race_probe <source.metal> <kernel> <n_exp> <n_used> "
                            "<threads> <rows> <burn> <batched> [seed]\n");
            return 2;
        }
        NSString *src_path = [NSString stringWithUTF8String:argv[1]];
        NSString *kname = [NSString stringWithUTF8String:argv[2]];
        const uint32_t n_exp = (uint32_t)atoi(argv[3]);
        const uint32_t n_used = (uint32_t)atoi(argv[4]);
        const uint32_t threads = (uint32_t)atoi(argv[5]);
        const uint32_t rows = (uint32_t)atoi(argv[6]);
        const uint32_t burn = (uint32_t)atoi(argv[7]);
        const int batched = atoi(argv[8]);
        uint32_t seed = (argc > 9) ? (uint32_t)strtoul(argv[9], NULL, 0) : 7u;

        if (n_used > 8u || n_exp > 4096u || rows == 0u) {
            fprintf(stderr, "metal_race_probe: n_exp %u, n_used %u or rows %u out of range\n",
                    n_exp, n_used, rows);
            return 2;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "metal_race_probe: no Metal device\n"); return 2; }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        NSError *e = nil;
        NSString *src = [NSString stringWithContentsOfFile:src_path
                                                  encoding:NSUTF8StringEncoding error:&e];
        if (!src) {
            fprintf(stderr, "metal_race_probe: read %s\n", src_path.UTF8String);
            return 2;
        }
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&e];
        if (!lib) {
            fprintf(stderr, "metal_race_probe: compile: %s\n",
                    e ? e.localizedDescription.UTF8String : "failed");
            return 2;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:kname];
        if (!fn) {
            fprintf(stderr, "metal_race_probe: missing kernel %s\n", kname.UTF8String);
            return 2;
        }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
        if (!p) {
            fprintf(stderr, "metal_race_probe: pipeline: %s\n",
                    e ? e.localizedDescription.UTF8String : "failed");
            return 2;
        }

        struct { uint32_t a, b, pad0, pad1; } params = { n_exp, n_used, burn, 0u };
        // Bound for every run so a skewed copy can sink its burn; unused otherwise.
        id<MTLBuffer> sink = [dev newBufferWithLength:(size_t)threads * 4u
                                              options:MTLResourceStorageModeShared];
        if (!sink) { fprintf(stderr, "metal_race_probe: allocation failed\n"); return 2; }

        for (uint32_t r = 0; r < rows; ++r) {
            id<MTLBuffer> lg, ib, wb;
            if (batched) {
                lg = [dev newBufferWithLength:(size_t)rows * n_exp * 4u
                                      options:MTLResourceStorageModeShared];
                ib = [dev newBufferWithLength:(size_t)rows * n_used * 4u
                                      options:MTLResourceStorageModeShared];
                wb = [dev newBufferWithLength:(size_t)rows * n_used * 4u
                                      options:MTLResourceStorageModeShared];
            } else {
                lg = [dev newBufferWithLength:(size_t)n_exp * 4u
                                      options:MTLResourceStorageModeShared];
                ib = [dev newBufferWithLength:(size_t)n_used * 4u
                                      options:MTLResourceStorageModeShared];
                wb = [dev newBufferWithLength:(size_t)n_used * 4u
                                      options:MTLResourceStorageModeShared];
            }
            if (!lg || !ib || !wb) { fprintf(stderr, "metal_race_probe: allocation failed\n"); return 2; }

            // The reference is built from the IN lines this prints, so the two sides
            // cannot drift.
            uint32_t x = seed + r * 7919u;
            float *lp = lg.contents;
            for (size_t i = 0; i < (size_t)(batched ? rows : 1u) * n_exp; ++i) {
                x = x * 1103515245u + 12345u;
                lp[i] = (float)((int)(x % 20001u) - 10000) / 1000.0f;
            }

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p];
            [enc setBuffer:lg offset:0 atIndex:0];
            [enc setBuffer:ib offset:0 atIndex:1];
            [enc setBuffer:wb offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            [enc setBuffer:sink offset:0 atIndex:30];
            [enc dispatchThreadgroups:MTLSizeMake(batched ? rows : 1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(threads, 1u, 1u)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                fprintf(stderr, "metal_race_probe: dispatch failed: %s\n",
                        cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
                return 2;
            }

            const uint32_t *gi = ib.contents;
            const float *gw = wb.contents;
            for (uint32_t row = 0; row < (batched ? rows : 1u); ++row) {
                const uint32_t rr = batched ? row : r;
                for (uint32_t k = 0; k < n_used; ++k) {
                    const size_t off = (batched ? (size_t)row * n_used : 0u) + k;
                    printf("ID %u %u %u\n", rr, k, gi[off]);
                    printf("W %u %u %.9g\n", rr, k, (double)gw[off]);
                }
                for (uint32_t i = 0; i < n_exp; ++i)
                    printf("IN %u %u %.9g\n", rr, i,
                           (double)lp[(batched ? (size_t)row * n_exp : 0u) + i]);
            }
            if (batched) break;  // the grid covered every row in one dispatch
        }
        return 0;
    }
}
