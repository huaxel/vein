// Optional Blood GPU dense prefill paths (env-gated by VEIN_BLOOD_DENSE_DIR).
// Loads q8f16reg_wmma.hsaco (Q8_0 x F16 dense, k multiple of 64, contiguous or
// padded F16 rows) and w8a8gemm_wmma.hsaco (Q8_0 x Gufo tiled-Q8, k multiple
// of 32) from that directory. Falls back to Gufo's DenseF16Gemm / W8A8Gemm
// otherwise.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "blood_hsaco_util.h"

namespace {

struct BloodDenseState {
  int init_state = 0;  // 0 = uninitialized, 1 = ready, -1 = disabled/failed
  int arg_size = 0;    // 36 (contiguous-only) or 40 (strided ABI)
  hipModule_t mod = nullptr;
  hipFunction_t fn = nullptr;
};

BloodDenseState g_dense;
BloodDenseState g_w8a8;

void CleanupDense() {
  if (g_dense.mod != nullptr) {
    (void)hipModuleUnload(g_dense.mod);
    g_dense.mod = nullptr;
  }
  if (g_w8a8.mod != nullptr) {
    (void)hipModuleUnload(g_w8a8.mod);
    g_w8a8.mod = nullptr;
  }
  g_dense.fn = nullptr;
  g_w8a8.fn = nullptr;
  g_dense.arg_size = 0;
}

bool EnsureInit() {
  if (g_dense.init_state != 0) {
    return g_dense.init_state == 1;
  }
  const char* dir = std::getenv("VEIN_BLOOD_DENSE_DIR");
  if (!dir || dir[0] == '\0') {
    g_dense.init_state = -1;
    return false;
  }
  const std::string path = std::string(dir) + "/q8f16reg_wmma.hsaco";
  const int ksize = vein_blood::ReadKernargSize(path);
  if (ksize != 36 && ksize != 40) {
    std::fprintf(stderr,
                 "blood_dense: %s has kernarg size %d, expected 36 or 40 (incompatible Blood "
                 "kernel ABI; rebuild with blood_gpu/build_pure.sh); disabling Blood dense\n",
                 path.c_str(), ksize);
    g_dense.init_state = -1;
    return false;
  }
  hipError_t e = hipModuleLoad(&g_dense.mod, path.c_str());
  if (e != hipSuccess) {
    std::fprintf(stderr, "blood_dense: hipModuleLoad(%s) failed: %s\n", path.c_str(),
                 hipGetErrorString(e));
    (void)hipGetLastError();
    g_dense.init_state = -1;
    return false;
  }
  e = hipModuleGetFunction(&g_dense.fn, g_dense.mod, "k_q8f16reg_wmma_kernel");
  if (e != hipSuccess) {
    std::fprintf(stderr, "blood_dense: hipModuleGetFunction failed: %s\n", hipGetErrorString(e));
    (void)hipModuleUnload(g_dense.mod);
    g_dense.mod = nullptr;
    g_dense.fn = nullptr;
    g_dense.arg_size = 0;
    (void)hipGetLastError();
    g_dense.init_state = -1;
    return false;
  }
  g_dense.arg_size = ksize;
  g_dense.init_state = 1;
  std::atexit(CleanupDense);
  return true;
}

bool EnsureW8A8Init() {
  if (g_w8a8.init_state != 0) {
    return g_w8a8.init_state == 1;
  }
  const char* dir = std::getenv("VEIN_BLOOD_DENSE_DIR");
  if (!dir || dir[0] == '\0') {
    g_w8a8.init_state = -1;
    return false;
  }
  const std::string path = std::string(dir) + "/w8a8gemm_wmma.hsaco";
  const int ksize = vein_blood::ReadKernargSize(path);
  if (ksize != 36) {
    if (ksize >= 0) {
      std::fprintf(stderr,
                   "blood_w8a8: %s has kernarg size %d, expected 36 (incompatible Blood kernel "
                   "ABI; rebuild with blood_gpu/build_pure.sh); disabling Blood W8A8\n",
                   path.c_str(), ksize);
    }
    g_w8a8.init_state = -1;
    return false;
  }
  hipError_t e = hipModuleLoad(&g_w8a8.mod, path.c_str());
  if (e != hipSuccess) {
    std::fprintf(stderr, "blood_w8a8: hipModuleLoad(%s) failed: %s\n", path.c_str(),
                 hipGetErrorString(e));
    (void)hipGetLastError();
    g_w8a8.init_state = -1;
    return false;
  }
  e = hipModuleGetFunction(&g_w8a8.fn, g_w8a8.mod, "k_w8a8gemm_wmma_kernel");
  if (e != hipSuccess) {
    std::fprintf(stderr, "blood_w8a8: hipModuleGetFunction failed: %s\n", hipGetErrorString(e));
    (void)hipModuleUnload(g_w8a8.mod);
    g_w8a8.mod = nullptr;
    g_w8a8.fn = nullptr;
    (void)hipGetLastError();
    g_w8a8.init_state = -1;
    return false;
  }
  g_w8a8.init_state = 1;
  std::atexit(CleanupDense);
  return true;
}

struct DenseArgs {
  const void* a;
  const void* b;
  void* y;
  std::int32_t m;
  std::int32_t n;
  std::int32_t k;
};

struct DenseArgsStrided {
  const void* a;
  const void* b;
  void* y;
  std::int32_t m;
  std::int32_t n;
  std::int32_t k;
  std::int32_t stride;
};

}  // namespace

// Returns 1 if handled, 0 if unsupported/disabled (fall back to Gufo), -1 on error.
extern "C" int blood_dense_f16(const void* w, const void* x, void* out, std::uint64_t n,
                               std::uint64_t m, std::uint64_t k, std::uint64_t stride,
                               hipStream_t stream) {
  if ((k & 63u) != 0 || m == 0 || n == 0 || k == 0 || m > 0x7fffffffu ||
      n > 0x7fffffffu || k > 0x7fffffffu || stride > 0x7fffffffu ||
      (stride != 0 && stride < k)) {
    return 0;
  }
  if (!EnsureInit()) {
    return 0;
  }
  if (stride != 0 && g_dense.arg_size != 40) {
    return 0;
  }
  const unsigned gx = static_cast<unsigned>((m + 255u) / 256u);
  const unsigned gy = static_cast<unsigned>((n + 127u) / 128u);
  hipError_t e;
  if (g_dense.arg_size == 40) {
    DenseArgsStrided args{w, x, out, static_cast<std::int32_t>(m), static_cast<std::int32_t>(n),
                          static_cast<std::int32_t>(k), static_cast<std::int32_t>(stride)};
    std::size_t arg_sz = 40;  // 3 pointers + 4 int32
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_sz,
                   HIP_LAUNCH_PARAM_END};
    e = hipModuleLaunchKernel(g_dense.fn, gx, gy, 1, 256, 1, 1, 0, stream, nullptr, cfg);
  } else {
    DenseArgs args{w, x, out, static_cast<std::int32_t>(m), static_cast<std::int32_t>(n),
                   static_cast<std::int32_t>(k)};
    std::size_t arg_sz = 36;  // 3 pointers + 3 int32
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_sz,
                   HIP_LAUNCH_PARAM_END};
    e = hipModuleLaunchKernel(g_dense.fn, gx, gy, 1, 256, 1, 1, 0, stream, nullptr, cfg);
  }
  if (e != hipSuccess) {
    std::fprintf(stderr, "blood_dense: launch failed: %s\n", hipGetErrorString(e));
    return -1;
  }
  return 1;
}

// Q8_0 weights x Gufo tiled-Q8 activations -> token-major F32 [batch][m].
// Returns 1 if handled, 0 if unsupported/disabled (fall back to Gufo), -1 on error.
extern "C" int blood_w8a8_gemm(const void* w, const void* x_tiled, void* out,
                               std::uint64_t batch, std::uint64_t m, std::uint64_t k,
                               hipStream_t stream) {
  // Narrow projections (attn_down, m=256) use Gufo's 64x128 BK=4 kernel; the
  // shared-expert gate/up shape (m=512) matches it, and this kernel is faster
  // on tail token counts (1038, 1025) because it does not split off a tail
  // launch. Short token counts use Gufo's small-token routes.
  if ((k & 31u) != 0 || k < 64 || m < 512 || batch < 96 || m > 0x7fffffffu ||
      batch > 0x7fffffffu || k > 0x7fffffffu) {
    return 0;
  }
  if (!EnsureW8A8Init()) {
    return 0;
  }
  DenseArgs args{w, x_tiled, out, static_cast<std::int32_t>(m),
                 static_cast<std::int32_t>(batch), static_cast<std::int32_t>(k)};
  std::size_t arg_sz = 36;  // 3 pointers + 3 int32
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_sz,
                 HIP_LAUNCH_PARAM_END};
  const unsigned gx = static_cast<unsigned>((m + 127u) / 128u);
  const unsigned gy = static_cast<unsigned>((batch + 127u) / 128u);
  const hipError_t e =
      hipModuleLaunchKernel(g_w8a8.fn, gx, gy, 1, 256, 1, 1, 0, stream, nullptr, cfg);
  if (e != hipSuccess) {
    std::fprintf(stderr, "blood_w8a8: launch failed: %s\n", hipGetErrorString(e));
    return -1;
  }
  return 1;
}
