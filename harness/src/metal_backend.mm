#include "metal_backend.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstring>

namespace vharness {
namespace {

// The only declarations a Metal candidate may rely on. Prepended so agent source
// is just the kernel.
const char *kPrelude =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct vein_dims { int m; int n; int k; float eps; };\n";

struct Dims {
  int m;
  int n;
  int k;
  float eps;
};

}  // namespace

struct MetalRunner::Impl {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> pipeline = nil;
  std::vector<id<MTLBuffer>> a;
  std::vector<id<MTLBuffer>> b;
  std::vector<id<MTLBuffer>> out;
  long long cap_a = 0;
  long long cap_b = 0;
  long long cap_out = 0;
  double last_ms = 0.0;
  int threads_per_group = 0;
};

MetalRunner::MetalRunner() : impl_(new Impl()) {}

MetalRunner::~MetalRunner() {
  if (impl_) {
    impl_->pipeline = nil;
    impl_->queue = nil;
    impl_->dev = nil;
    delete impl_;
    impl_ = nullptr;
  }
}

bool metal_available() {
  @autoreleasepool {
    return MTLCreateSystemDefaultDevice() != nil;
  }
}

std::string metal_device_name() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    return dev ? std::string([[dev name] UTF8String]) : std::string();
  }
}

bool metal_subnormals_preserved() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return false;
    const char *src =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void k_probe(device const float* a [[buffer(0)]],\n"
        "                    device float* o [[buffer(1)]],\n"
        "                    uint gid [[thread_position_in_grid]]) {\n"
        "  if (gid == 0) o[0] = a[0] * 2.0f;\n"
        "}\n";
    NSError *error = nil;
    id<MTLLibrary> lib =
        [dev newLibraryWithSource:[NSString stringWithUTF8String:src]
                          options:nil
                            error:&error];
    if (!lib) return false;
    id<MTLFunction> fn = [lib newFunctionWithName:@"k_probe"];
    id<MTLComputePipelineState> ps =
        [dev newComputePipelineStateWithFunction:fn error:&error];
    if (!ps) return false;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    // Smallest positive denormal.
    uint32_t bits = 1;
    float denormal = 0.0f;
    std::memcpy(&denormal, &bits, sizeof(bits));
    id<MTLBuffer> ba = [dev newBufferWithBytes:&denormal
                                        length:sizeof(float)
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithLength:sizeof(float)
                                        options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:ba offset:0 atIndex:0];
    [enc setBuffer:bo offset:0 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const float got = *static_cast<const float *>([bo contents]);
    return got != 0.0f;
  }
}

const MetalKernelInfo &MetalRunner::info() const { return info_; }

bool MetalRunner::prepare(const std::string &source, const std::string &entry,
                          int threads_per_group, bool fast_math,
                          std::string &err) {
  @autoreleasepool {
    info_ = MetalKernelInfo{};
    info_.entry = entry;
    info_.requested_threads_per_group = threads_per_group;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      err = "no Metal device available";
      info_.error = err;
      return false;
    }
    impl_->dev = dev;
    info_.device_name = std::string([[dev name] UTF8String]);
    info_.unified_memory = [dev hasUnifiedMemory];
    info_.recommended_working_set = (long)[dev recommendedMaxWorkingSetSize];

    MTLCompileOptions *opts = [MTLCompileOptions new];
    // Fast math stays off unless the contract asks for it: it changes NaN/Inf
    // behaviour, which is exactly what the numerical gates police.
    if (@available(macOS 15.0, *)) {
      opts.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
    } else {
      opts.fastMathEnabled = fast_math ? YES : NO;
    }
    NSString *full = [NSString stringWithFormat:@"%s%s", kPrelude, source.c_str()];
    NSError *error = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:full options:opts error:&error];
    if (!lib) {
      info_.compile_log = error ? [[error description] UTF8String] : "unknown";
      err = "Metal compile failed";
      info_.error = err + ": " + info_.compile_log;
      return false;
    }
    id<MTLFunction> fn =
        [lib newFunctionWithName:[NSString stringWithUTF8String:entry.c_str()]];
    if (!fn) {
      err = "no kernel function named '" + entry + "'";
      info_.error = err;
      return false;
    }
    id<MTLComputePipelineState> ps =
        [dev newComputePipelineStateWithFunction:fn error:&error];
    if (!ps) {
      info_.compile_log = error ? [[error description] UTF8String] : "unknown";
      err = "pipeline creation failed";
      info_.error = err + ": " + info_.compile_log;
      return false;
    }
    impl_->pipeline = ps;
    impl_->queue = [dev newCommandQueue];
    if (!impl_->queue) {
      err = "cannot create a Metal command queue";
      info_.error = err;
      return false;
    }
    info_.max_total_threads_per_threadgroup =
        int([ps maxTotalThreadsPerThreadgroup]);
    info_.execution_width = int([ps threadExecutionWidth]);
    info_.static_threadgroup_bytes = int([ps staticThreadgroupMemoryLength]);
    int tpg = threads_per_group > 0 ? threads_per_group : 256;
    if (tpg > info_.max_total_threads_per_threadgroup) {
      tpg = info_.max_total_threads_per_threadgroup;
    }
    impl_->threads_per_group = tpg;
    info_.threadgroup_capacity = tpg;
    info_.ok = true;
    return true;
  }
}

bool MetalRunner::configure(int slots, long long a_bytes, long long b_bytes,
                            long long out_bytes, std::string &err) {
  @autoreleasepool {
    if (!impl_->dev) {
      err = "Metal device not prepared";
      return false;
    }
    if (slots < 1) slots = 1;
    auto make = [&](long long bytes) -> id<MTLBuffer> {
      if (bytes <= 0) return nil;
      return [impl_->dev newBufferWithLength:NSUInteger(bytes)
                                     options:MTLResourceStorageModeShared];
    };
    impl_->a.assign(NSUInteger(slots), nil);
    impl_->b.assign(NSUInteger(slots), nil);
    impl_->out.assign(NSUInteger(slots), nil);
    for (int s = 0; s < slots; ++s) {
      impl_->a[NSUInteger(s)] = make(a_bytes);
      impl_->b[NSUInteger(s)] = make(b_bytes);
      // The output arena always carries guard slack, so the verifier can put a
      // sentinel tail after the payload and read it back to catch an
      // out-of-bounds device write.
      impl_->out[NSUInteger(s)] = make(out_bytes > 0 ? out_bytes + 4096 : 0);
      if ((a_bytes > 0 && impl_->a[NSUInteger(s)] == nil) ||
          (b_bytes > 0 && impl_->b[NSUInteger(s)] == nil) ||
          (out_bytes > 0 && impl_->out[NSUInteger(s)] == nil)) {
        err = "cannot allocate Metal buffers";
        return false;
      }
    }
    impl_->cap_a = a_bytes;
    impl_->cap_b = b_bytes;
    impl_->cap_out = out_bytes;
    return true;
  }
}

bool MetalRunner::upload(int slot, const float *a, long long a_bytes,
                         const float *b, long long b_bytes, std::string &err) {
  @autoreleasepool {
    const size_t idx = size_t(slot);
    if (idx >= impl_->a.size()) {
      err = "slot out of range";
      return false;
    }
    if (a && a_bytes > 0) {
      if (a_bytes > impl_->cap_a) {
        err = "input larger than configured arena";
        return false;
      }
      std::memcpy([impl_->a[idx] contents], a, size_t(a_bytes));
    }
    if (b && b_bytes > 0) {
      if (b_bytes > impl_->cap_b) {
        err = "weights larger than configured arena";
        return false;
      }
      std::memcpy([impl_->b[idx] contents], b, size_t(b_bytes));
    }
    return true;
  }
}

bool MetalRunner::dispatch(int slot, int m, int n, int k, float eps,
                           int out_elems, int elements_per_thread,
                           std::string &err) {
  @autoreleasepool {
    const size_t idx = size_t(slot);
    if (!impl_->pipeline || !impl_->queue || idx >= impl_->out.size()) {
      err = "Metal runner not configured";
      return false;
    }
    Dims dims = {m, n, k, eps};
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:impl_->pipeline];
    if (impl_->a[idx] != nil) [enc setBuffer:impl_->a[idx] offset:0 atIndex:0];
    if (impl_->b[idx] != nil) [enc setBuffer:impl_->b[idx] offset:0 atIndex:1];
    [enc setBuffer:impl_->out[idx] offset:0 atIndex:2];
    [enc setBytes:&dims length:sizeof(dims) atIndex:3];
    const int ept = elements_per_thread > 0 ? elements_per_thread : 1;
    const NSUInteger threads = NSUInteger((out_elems + ept - 1) / ept);
    [enc dispatchThreads:MTLSizeMake(threads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(NSUInteger(impl_->threads_per_group), 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] == MTLCommandBufferStatusError) {
      NSError *e = [cb error];
      err = std::string("Metal command buffer error: ") +
            (e ? [[e description] UTF8String] : "unknown");
      return false;
    }
    impl_->last_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
    return true;
  }
}

bool MetalRunner::write_out(int slot, long long offset, const void *src,
                           long long bytes, std::string &err) {
  @autoreleasepool {
    const size_t idx = size_t(slot);
    if (idx >= impl_->out.size()) {
      err = "slot out of range";
      return false;
    }
    if (bytes <= 0) return true;
    if (offset < 0 || offset + bytes > impl_->cap_out + 4096) {
      err = "write outside the output arena";
      return false;
    }
    std::memcpy(static_cast<unsigned char *>([impl_->out[idx] contents]) + offset,
                src, size_t(bytes));
    return true;
  }
}

bool MetalRunner::read_back(int slot, int which, long long offset, void *dst,
                           long long bytes, std::string &err) {
  @autoreleasepool {
    const size_t idx = size_t(slot);
    const std::vector<id<MTLBuffer>> *arena =
        which == 0 ? &impl_->a : (which == 1 ? &impl_->b : &impl_->out);
    const long long cap = which == 0 ? impl_->cap_a
                                     : (which == 1 ? impl_->cap_b : impl_->cap_out);
    if (idx >= arena->size()) {
      err = "slot out of range";
      return false;
    }
    if (bytes <= 0) return true;
    if (offset < 0 || offset + bytes > cap + (which == 2 ? 4096 : 0)) {
      err = "read outside the arena";
      return false;
    }
    if ((*arena)[idx] == nil) {
      err = "arena buffer is missing";
      return false;
    }
    std::memcpy(dst, static_cast<const unsigned char *>([(*arena)[idx] contents]) + offset,
                size_t(bytes));
    return true;
  }
}

bool MetalRunner::download(int slot, float *out, long long out_bytes,
                           std::string &err) {
  return read_back(slot, 2, 0, out, out_bytes, err);
}

double MetalRunner::last_gpu_ms() const { return impl_ ? impl_->last_ms : 0.0; }

}  // namespace vharness
