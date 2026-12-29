// Metal compute host for vein (macOS arm64).
//
// Thin C-ABI shim over Metal: device/queue, shared-storage buffers, zero-copy
// wrapping of mmap'd GGUF weights, runtime MSL compilation, compute pipelines,
// and command-buffer batching. Blood owns the engine logic and calls these
// functions through `extern service MetalSys` (metal.blood).
//
// Handles are opaque pointers passed through Blood as u64. Byte slices cross
// as (const void*, size_t); the shim never keeps a pointer to caller memory
// past the call.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

typedef struct {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
    id<MTLCommandBuffer> last;
    char err[512];
} VmCtx;

typedef struct {
    id<MTLBuffer> buf;
    void *ptr;
    size_t len;
    int wrapped;
} VmBuf;

typedef struct {
    id<MTLLibrary> lib;
} VmLib;

typedef struct {
    id<MTLComputePipelineState> pipe;
    uint32_t max_threads;
} VmPipe;

static char g_err[1024];

static void vm_set_err(char *err, size_t errlen, const char *msg) {
    snprintf(g_err, sizeof(g_err), "%s", msg ? msg : "");
    if (!err || errlen == 0) return;
    snprintf(err, errlen, "%s", msg ? msg : "");
}

void vm_err_copy(char *out, size_t outlen) {
    vm_set_err(out, outlen, g_err);
}

static char *vm_copy_cstr(const char *src, size_t len) {
    char *s = (char *)malloc(len + 1);
    if (!s) return NULL;
    memcpy(s, src, len);
    s[len] = '\0';
    return s;
}

void *vm_ctx_new(char *err, size_t errlen) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            vm_set_err(err, errlen, "no Metal device");
            return NULL;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            vm_set_err(err, errlen, "no command queue");
            return NULL;
        }
        VmCtx *c = (VmCtx *)calloc(1, sizeof(VmCtx));
        c->dev = dev;
        c->queue = q;
        return (void *)c;
    }
}

void vm_ctx_info(void *h, char *out, size_t outlen) {
    VmCtx *c = (VmCtx *)h;
    if (!c || !out || outlen == 0) return;
    int metal4 = 0;
    if (@available(macOS 26.0, *)) {
        metal4 = (int)[c->dev supportsFamily:MTLGPUFamilyMetal4];
    }
    snprintf(out, outlen,
             "name=%s max_buffer=%llu working_set=%llu unified=%d metal3=%d metal4=%d",
             [[c->dev name] UTF8String],
             (unsigned long long)[c->dev maxBufferLength],
             (unsigned long long)[c->dev recommendedMaxWorkingSetSize],
             (int)[c->dev hasUnifiedMemory],
             (int)[c->dev supportsFamily:MTLGPUFamilyMetal3],
             metal4);
}

void vm_ctx_free(void *h) {
    VmCtx *c = (VmCtx *)h;
    if (!c) return;
    @autoreleasepool {
        if (c->enc) {
            [c->enc endEncoding];
            c->enc = nil;
        }
        c->cb = nil;
        c->last = nil;
        c->queue = nil;
        c->dev = nil;
    }
    free(c);
}

void *vm_buf_new(void *h, size_t bytes) {
    VmCtx *c = (VmCtx *)h;
    if (!c || bytes == 0) return NULL;
    @autoreleasepool {
        id<MTLBuffer> b = [c->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) return NULL;
        VmBuf *vb = (VmBuf *)calloc(1, sizeof(VmBuf));
        vb->buf = b;
        vb->ptr = [b contents];
        vb->len = bytes;
        vb->wrapped = 0;
        return (void *)vb;
    }
}

void *vm_buf_wrap(void *h, void *ptr, size_t bytes) {
    VmCtx *c = (VmCtx *)h;
    if (!c || !ptr || bytes == 0) return NULL;
    @autoreleasepool {
        id<MTLBuffer> b = [c->dev newBufferWithBytesNoCopy:ptr
                                                    length:bytes
                                                   options:MTLResourceStorageModeShared
                                               deallocator:nil];
        if (!b) return NULL;
        VmBuf *vb = (VmBuf *)calloc(1, sizeof(VmBuf));
        vb->buf = b;
        vb->ptr = ptr;
        vb->len = bytes;
        vb->wrapped = 1;
        return (void *)vb;
    }
}

void *vm_buf_ptr(void *b) {
    VmBuf *vb = (VmBuf *)b;
    return vb ? vb->ptr : NULL;
}

size_t vm_buf_len(void *b) {
    VmBuf *vb = (VmBuf *)b;
    return vb ? vb->len : 0;
}

void vm_buf_free(void *b) {
    VmBuf *vb = (VmBuf *)b;
    if (!vb) return;
    vb->buf = nil;
    free(vb);
}

// mmap a file read-only. Returns the page-aligned pointer and the mapped
// length (rounded up to the page size) in *out_len. The caller wraps it with
// vm_buf_wrap and later calls vm_unmap_file.
void *vm_map_file(const char *path, size_t pathlen, size_t *out_len, char *err, size_t errlen) {
    char *p = vm_copy_cstr(path, pathlen);
    if (!p) {
        vm_set_err(err, errlen, "oom");
        return NULL;
    }
    int fd = open(p, O_RDONLY);
    free(p);
    if (fd < 0) {
        vm_set_err(err, errlen, "open failed");
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        vm_set_err(err, errlen, "fstat failed");
        return NULL;
    }
    size_t len = (size_t)st.st_size;
    long page = sysconf(_SC_PAGESIZE);
    size_t mapped = (len + (size_t)page - 1) / (size_t)page * (size_t)page;
    void *ptr = mmap(NULL, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) {
        vm_set_err(err, errlen, "mmap failed");
        return NULL;
    }
    if (out_len) *out_len = mapped;
    return ptr;
}

void vm_unmap_file(void *ptr, size_t len) {
    if (ptr && len) munmap(ptr, len);
}

// Create/truncate a file and mmap it read-write (for the repack cache).
void *vm_map_file_rw(const char *path, size_t pathlen, size_t len, size_t *out_len, char *err, size_t errlen) {
    char *p = vm_copy_cstr(path, pathlen);
    if (!p) {
        vm_set_err(err, errlen, "oom");
        return NULL;
    }
    int fd = open(p, O_RDWR | O_CREAT, 0644);
    free(p);
    if (fd < 0) {
        vm_set_err(err, errlen, "open rw failed");
        return NULL;
    }
    if (ftruncate(fd, (off_t)len) != 0) {
        close(fd);
        vm_set_err(err, errlen, "ftruncate failed");
        return NULL;
    }
    void *ptr = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) {
        vm_set_err(err, errlen, "mmap rw failed");
        return NULL;
    }
    if (out_len) *out_len = len;
    return ptr;
}

void *vm_lib_new(void *h, const char *src, size_t len, char *err, size_t errlen) {
    VmCtx *c = (VmCtx *)h;
    if (!c) return NULL;
    @autoreleasepool {
        char *s = vm_copy_cstr(src, len);
        if (!s) {
            vm_set_err(err, errlen, "oom");
            return NULL;
        }
        NSString *ns = [NSString stringWithUTF8String:s];
        free(s);
        if (!ns) {
            vm_set_err(err, errlen, "source not utf8");
            return NULL;
        }
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        NSError *e = nil;
        id<MTLLibrary> lib = [c->dev newLibraryWithSource:ns options:opts error:&e];
        if (!lib) {
            vm_set_err(err, errlen, e ? [[e localizedDescription] UTF8String] : "compile failed");
            return NULL;
        }
        VmLib *vl = (VmLib *)calloc(1, sizeof(VmLib));
        vl->lib = lib;
        return (void *)vl;
    }
}

void *vm_pipe_new(void *h, void *lib, const char *name, size_t len, char *err, size_t errlen) {
    VmCtx *c = (VmCtx *)h;
    VmLib *vl = (VmLib *)lib;
    if (!c || !vl) return NULL;
    @autoreleasepool {
        char *s = vm_copy_cstr(name, len);
        if (!s) {
            vm_set_err(err, errlen, "oom");
            return NULL;
        }
        NSString *ns = [NSString stringWithUTF8String:s];
        free(s);
        id<MTLFunction> fn = [vl->lib newFunctionWithName:ns];
        if (!fn) {
            vm_set_err(err, errlen, "function not found");
            return NULL;
        }
        NSError *e = nil;
        id<MTLComputePipelineState> ps = [c->dev newComputePipelineStateWithFunction:fn error:&e];
        if (!ps) {
            vm_set_err(err, errlen, e ? [[e localizedDescription] UTF8String] : "pipeline failed");
            return NULL;
        }
        VmPipe *vp = (VmPipe *)calloc(1, sizeof(VmPipe));
        vp->pipe = ps;
        vp->max_threads = (uint32_t)ps.maxTotalThreadsPerThreadgroup;
        return (void *)vp;
    }
}

uint32_t vm_pipe_max_threads(void *pipe) {
    VmPipe *vp = (VmPipe *)pipe;
    return vp ? vp->max_threads : 0;
}

void vm_pipe_free(void *pipe) {
    VmPipe *vp = (VmPipe *)pipe;
    if (!vp) return;
    vp->pipe = nil;
    free(vp);
}

void vm_lib_free(void *lib) {
    VmLib *vl = (VmLib *)lib;
    if (!vl) return;
    vl->lib = nil;
    free(vl);
}

void vm_cmd_begin(void *h) {
    VmCtx *c = (VmCtx *)h;
    if (!c) return;
    @autoreleasepool {
        if (c->enc) {
            [c->enc endEncoding];
            c->enc = nil;
        }
        c->cb = [c->queue commandBuffer];
        c->enc = [c->cb computeCommandEncoder];
    }
}

static int vm_encode(VmCtx *c, void *pipe, const uint64_t *bufs, size_t nbufs,
                     const uint64_t *offs, size_t noffs, uint32_t gx, uint32_t gy, uint32_t gz,
                     uint32_t tx, uint32_t ty, uint32_t tz, const void *params, size_t params_len,
                     size_t smem, int threads) {
    if (!c || !c->cb || !c->enc) return -1;
    VmPipe *vp = (VmPipe *)pipe;
    if (!vp) return -2;
    if (nbufs > 0 && (!bufs || noffs != nbufs)) return -3;
    id<MTLComputeCommandEncoder> enc = c->enc;
    [enc setComputePipelineState:vp->pipe];
    if (smem > 0) [enc setThreadgroupMemoryLength:smem atIndex:0];
    for (size_t i = 0; i < nbufs; ++i) {
        VmBuf *vb = (VmBuf *)bufs[i];
        if (!vb) return -5;
        [enc setBuffer:vb->buf offset:offs[i] atIndex:i];
    }
    if (params && params_len > 0) {
        [enc setBytes:params length:params_len atIndex:nbufs];
    }
    MTLSize grid = MTLSizeMake(gx, gy, gz);
    MTLSize tg = MTLSizeMake(tx, ty, tz);
    if (threads) {
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    } else {
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
    return 0;
}

int vm_cmd_dispatch(void *h, void *pipe, const uint64_t *bufs, size_t nbufs,
                    const uint64_t *offs, size_t noffs, uint32_t gx, uint32_t gy, uint32_t gz,
                    uint32_t tx, uint32_t ty, uint32_t tz, const void *params, size_t params_len) {
    return vm_encode((VmCtx *)h, pipe, bufs, nbufs, offs, noffs, gx, gy, gz, tx, ty, tz,
                     params, params_len, 0, 0);
}

int vm_cmd_dispatch_smem(void *h, void *pipe, const uint64_t *bufs, size_t nbufs,
                         const uint64_t *offs, size_t noffs, uint32_t gx, uint32_t gy, uint32_t gz,
                         uint32_t tx, uint32_t ty, uint32_t tz, const void *params, size_t params_len,
                         size_t smem) {
    return vm_encode((VmCtx *)h, pipe, bufs, nbufs, offs, noffs, gx, gy, gz, tx, ty, tz,
                     params, params_len, smem, 0);
}

int vm_cmd_dispatch_threads(void *h, void *pipe, const uint64_t *bufs, size_t nbufs,
                            const uint64_t *offs, size_t noffs, uint32_t gx, uint32_t gy, uint32_t gz,
                            uint32_t tx, uint32_t ty, uint32_t tz, const void *params, size_t params_len) {
    return vm_encode((VmCtx *)h, pipe, bufs, nbufs, offs, noffs, gx, gy, gz, tx, ty, tz,
                     params, params_len, 0, 1);
}

int vm_cmd_commit(void *h) {
    VmCtx *c = (VmCtx *)h;
    if (!c || !c->cb) return -1;
    @autoreleasepool {
        if (c->enc) {
            [c->enc endEncoding];
            c->enc = nil;
        }
        [c->cb commit];
        c->last = c->cb;
        c->cb = nil;
    }
    return 0;
}

int vm_cmd_wait(void *h) {
    VmCtx *c = (VmCtx *)h;
    if (!c || !c->last) return -1;
    @autoreleasepool {
        [c->last waitUntilCompleted];
        if ([c->last status] == MTLCommandBufferStatusError) {
            NSError *e = [c->last error];
            vm_set_err(c->err, sizeof(c->err), e ? [[e localizedDescription] UTF8String] : "command buffer error");
            return -2;
        }
    }
    return 0;
}

double vm_cmd_gpu_ms(void *h) {
    VmCtx *c = (VmCtx *)h;
    if (!c || !c->last) return 0.0;
    return ([c->last GPUEndTime] - [c->last GPUStartTime]) * 1000.0;
}

const char *vm_last_error(void *h) {
    VmCtx *c = (VmCtx *)h;
    return c ? c->err : "";
}

void vm_last_error_copy(void *h, char *out, size_t outlen) {
    VmCtx *c = (VmCtx *)h;
    vm_set_err(out, outlen, c ? c->err : "");
}

// ---- Load-time weight repacking -------------------------------------------
// Q4_0 rows are 18-byte blocks (2-byte f16 scale + 16 quant bytes), so rows
// are only 2-byte aligned and a kernel cannot use vector loads. Repack each
// row as: d[nb] (f16, padded to a 16-byte multiple) followed by qs[nb*16]
// (16-byte blocks). The repacked kernel then reads uint2 (8 B) per lane and
// reaches the memory-bandwidth ceiling (measured 152 GB/s vs 118 GB/s on the
// original layout on M5).

size_t vm_q4_0_repack_row_bytes(size_t K) {
    size_t nb = K / 32;
    size_t dstride = ((nb * 2 + 15) / 16) * 16;
    return dstride + nb * 16;
}

size_t vm_q4_0_repack_bytes(size_t M, size_t K) {
    return M * vm_q4_0_repack_row_bytes(K);
}

void vm_copy_bytes(void *dst, const void *src, size_t n) {
    memcpy(dst, src, n);
}

void vm_repack_q4_0(void *dst, const void *src, size_t M, size_t K) {
    size_t nb = K / 32;
    size_t dstride = ((nb * 2 + 15) / 16) * 16;
    size_t rowbytes = dstride + nb * 16;
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    for (size_t r = 0; r < M; ++r) {
        unsigned char *dr = d + r * rowbytes;
        const unsigned char *sr = s + r * nb * 18;
        for (size_t b = 0; b < nb; ++b) {
            memcpy(dr + b * 2, sr + b * 18, 2);
            memcpy(dr + dstride + b * 16, sr + b * 18 + 2, 16);
        }
    }
}
