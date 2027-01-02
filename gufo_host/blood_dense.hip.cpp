// Optional Blood GPU dense prefill paths.
// Loads q8f16reg_wmma.hsaco (Q8_0 x F16 dense, k multiple of 64, contiguous or
// padded F16 rows), w8a8gemm_wmma.hsaco (Q8_0 x Gufo tiled-Q8, k multiple of
// 32), w8a8_hcdown_wmma.hsaco (narrow-m W8A8 HcDown with fused ScaledSilu +
// F16 output), hcmix_to.hsaco (Q8_0 x F16 fused 4-stream HcMix gate/SiLU +
// F32/F16/Q8 epilogue), and f16gemm_wmma.hsaco (F16 x F16 small projections,
// k multiple of 32) from VEIN_BLOOD_DENSE_DIR, kernels/ beside the executable,
// or the Blood BLDGPU01 table embedded in the host executable. Falls back to
// Gufo's DenseF16Gemm / W8A8Gemm / HcMixF16Gemm / UnquantizedF16Gemm otherwise.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "blood_hsaco_util.h"
#include "blood_f16_dispatch.h"

namespace {

struct BloodDenseState {
  int init_state = 0;  // 0 = uninitialized, 1 = ready, -1 = disabled/failed
  int arg_size = 0;    // 36 (contiguous-only) or 40 (strided ABI)
  hipModule_t mod = nullptr;
  hipFunction_t fn = nullptr;
};

BloodDenseState g_dense;
BloodDenseState g_w8a8;
BloodDenseState g_w8a8_hcdown;
BloodDenseState g_hcmix;

namespace f16d = vein_blood_f16gemm_wmma_dispatch;

struct SmallVariant {
  int init_state = 0;  // 0 = unloaded, 1 = ready, -1 = absent or failed
  hipModule_t mod = nullptr;
  hipFunction_t fn = nullptr;
};

SmallVariant g_small[f16d::kF16Variants_count];

void CleanupDense() {
  if (g_dense.mod != nullptr) {
    (void)hipModuleUnload(g_dense.mod);
    g_dense.mod = nullptr;
  }
  if (g_w8a8.mod != nullptr) {
    (void)hipModuleUnload(g_w8a8.mod);
    g_w8a8.mod = nullptr;
  }
  if (g_w8a8_hcdown.mod != nullptr) {
    (void)hipModuleUnload(g_w8a8_hcdown.mod);
    g_w8a8_hcdown.mod = nullptr;
  }
  if (g_hcmix.mod != nullptr) {
    (void)hipModuleUnload(g_hcmix.mod);
    g_hcmix.mod = nullptr;
  }
  for (SmallVariant& v : g_small) {
    if (v.mod != nullptr) {
      (void)hipModuleUnload(v.mod);
      v.mod = nullptr;
    }
    v.fn = nullptr;
    v.init_state = 0;
  }
  g_dense.fn = nullptr;
  g_w8a8.fn = nullptr;
  g_w8a8_hcdown.fn = nullptr;
  g_hcmix.fn = nullptr;
  g_dense.arg_size = 0;
  g_hcmix.arg_size = 0;
}

bool LoadDenseKernel(const std::string& dir, const char* name, const char* sym, const char* who,
                     hipModule_t* mod, hipFunction_t* fn) {
  const bool embedded = dir.empty() || access((dir + "/" + name).c_str(), R_OK) != 0;
  hipError_t e;
  if (embedded) {
    const unsigned char* data = nullptr;
    std::size_t len = 0;
    if (!vein_blood::EmbeddedKernel(name, &data, &len)) {
      std::fprintf(stderr, "%s: kernel %s not found\n", who, name);
      return false;
    }
    e = hipModuleLoadData(mod, data);
    if (e != hipSuccess) {
      std::fprintf(stderr, "%s: hipModuleLoadData(%s) failed: %s\n", who, name,
                   hipGetErrorString(e));
      (void)hipGetLastError();
      return false;
    }
  } else {
    const std::string path = dir + "/" + name;
    e = hipModuleLoad(mod, path.c_str());
    if (e != hipSuccess) {
      std::fprintf(stderr, "%s: hipModuleLoad(%s) failed: %s\n", who, path.c_str(),
                   hipGetErrorString(e));
      (void)hipGetLastError();
      return false;
    }
  }
  e = hipModuleGetFunction(fn, *mod, sym);
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: hipModuleGetFunction(%s) failed: %s\n", who, sym,
                 hipGetErrorString(e));
    (void)hipModuleUnload(*mod);
    *mod = nullptr;
    *fn = nullptr;
    (void)hipGetLastError();
    return false;
  }
  return true;
}

bool EnsureInit() {
  if (g_dense.init_state != 0) {
    return g_dense.init_state == 1;
  }
  const std::string dir = vein_blood::KernelDir("VEIN_BLOOD_DENSE_DIR");
  if (dir.empty() && !vein_blood::HasKernel(dir, "q8f16reg_wmma.hsaco")) {
    g_dense.init_state = -1;
    return false;
  }
  const int ksize = vein_blood::KernelKernargSize(dir, "q8f16reg_wmma.hsaco");
  if (ksize != 36 && ksize != 40) {
    std::fprintf(stderr,
                 "blood_dense: q8f16reg_wmma.hsaco has kernarg size %d, expected 36 or 40 "
                 "(incompatible Blood kernel ABI; rebuild with blood_gpu/build_pure.sh); "
                 "disabling Blood dense\n", ksize);
    g_dense.init_state = -1;
    return false;
  }
  if (!LoadDenseKernel(dir, "q8f16reg_wmma.hsaco", "k_q8f16reg_wmma_kernel", "blood_dense",
                       &g_dense.mod, &g_dense.fn)) {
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
  const std::string dir = vein_blood::KernelDir("VEIN_BLOOD_DENSE_DIR");
  if (dir.empty() && !vein_blood::HasKernel(dir, "w8a8gemm_wmma.hsaco")) {
    g_w8a8.init_state = -1;
    return false;
  }
  const int ksize = vein_blood::KernelKernargSize(dir, "w8a8gemm_wmma.hsaco");
  if (ksize != 36) {
    if (ksize >= 0) {
      std::fprintf(stderr,
                   "blood_w8a8: w8a8gemm_wmma.hsaco has kernarg size %d, expected 36 "
                   "(incompatible Blood kernel ABI; rebuild with blood_gpu/build_pure.sh); "
                   "disabling Blood W8A8\n", ksize);
    }
    g_w8a8.init_state = -1;
    return false;
  }
  if (!LoadDenseKernel(dir, "w8a8gemm_wmma.hsaco", "k_w8a8gemm_wmma_kernel", "blood_w8a8",
                       &g_w8a8.mod, &g_w8a8.fn)) {
    g_w8a8.init_state = -1;
    return false;
  }
  g_w8a8.init_state = 1;
  std::atexit(CleanupDense);
  return true;
}

bool EnsureW8A8HcDownInit() {
  if (g_w8a8_hcdown.init_state != 0) {
    return g_w8a8_hcdown.init_state == 1;
  }
  const std::string dir = vein_blood::KernelDir("VEIN_BLOOD_DENSE_DIR");
  if (dir.empty() && !vein_blood::HasKernel(dir, "w8a8_hcdown_wmma.hsaco")) {
    g_w8a8_hcdown.init_state = -1;
    return false;
  }
  const int ksize = vein_blood::KernelKernargSize(dir, "w8a8_hcdown_wmma.hsaco");
  // The compiler adds 260 bytes of hidden arguments to this kernel; HIP fills them.
  if (ksize != 36 && ksize != 36 + 260) {
    if (ksize >= 0) {
      std::fprintf(stderr,
                   "blood_w8a8_hcdown: w8a8_hcdown_wmma.hsaco has kernarg size %d, expected 36 "
                   "(incompatible Blood kernel ABI; rebuild with blood_gpu/build_pure.sh); "
                   "disabling Blood W8A8 HcDown\n", ksize);
    }
    g_w8a8_hcdown.init_state = -1;
    return false;
  }
  if (!LoadDenseKernel(dir, "w8a8_hcdown_wmma.hsaco", "k_w8a8_hcdown_wmma_kernel",
                       "blood_w8a8_hcdown", &g_w8a8_hcdown.mod, &g_w8a8_hcdown.fn)) {
    g_w8a8_hcdown.init_state = -1;
    return false;
  }
  g_w8a8_hcdown.init_state = 1;
  std::atexit(CleanupDense);
  return true;
}

bool EnsureHcmixInit() {
  if (g_hcmix.init_state != 0) {
    return g_hcmix.init_state == 1;
  }
  const std::string dir = vein_blood::KernelDir("VEIN_BLOOD_DENSE_DIR");
  if (dir.empty() && !vein_blood::HasKernel(dir, "hcmix_to.hsaco")) {
    g_hcmix.init_state = -1;
    return false;
  }
  const int ksize = vein_blood::KernelKernargSize(dir, "hcmix_to.hsaco");
  if (ksize != 68) {
    if (ksize >= 0) {
      std::fprintf(stderr,
                   "blood_hcmix: hcmix_to.hsaco has kernarg size %d, expected 68 "
                   "(incompatible Blood kernel ABI; rebuild with blood_gpu/build_pure.sh); "
                   "disabling Blood HcMix\n", ksize);
    }
    g_hcmix.init_state = -1;
    return false;
  }
  if (!LoadDenseKernel(dir, "hcmix_to.hsaco", "k_hcmix_to_kernel", "blood_hcmix",
                       &g_hcmix.mod, &g_hcmix.fn)) {
    g_hcmix.init_state = -1;
    return false;
  }
  g_hcmix.arg_size = ksize;
  g_hcmix.init_state = 1;
  std::atexit(CleanupDense);
  return true;
}

bool EnsureSmallInit() {
  bool any = false;
  bool first = false;
  for (int i = 0; i < f16d::kF16Variants_count; ++i) {
    SmallVariant& v = g_small[i];
    if (v.init_state == 1) {
      any = true;
      continue;
    }
    if (v.init_state == -1) {
      continue;
    }
    first = first || i == 0;
    const char* file = f16d::kF16Variants[i].file;
    const std::string dir = vein_blood::KernelDir("VEIN_BLOOD_DENSE_DIR");
    if (!vein_blood::HasKernel(dir, file)) {
      v.init_state = -1;
      continue;
    }
    const int ksize = vein_blood::KernelKernargSize(dir, file);
    if (ksize != 36) {
      if (ksize >= 0) {
        std::fprintf(stderr,
                     "blood_f16: %s has kernarg size %d, expected 36 "
                     "(incompatible Blood kernel ABI; rebuild with blood_gpu/build_pure.sh); "
                     "disabling this Blood small F16 variant\n", file, ksize);
      }
      v.init_state = -1;
      continue;
    }
    if (!LoadDenseKernel(dir, file, f16d::kF16Variants[i].symbol, "blood_f16", &v.mod, &v.fn)) {
      v.init_state = -1;
      continue;
    }
    v.init_state = 1;
    any = true;
  }
  if (any && first) {
    std::atexit(CleanupDense);
  }
  return any;
}

int SmallVariantFor(std::uint64_t n, std::uint64_t m, std::uint64_t k) {
  const std::int64_t sm = static_cast<std::int64_t>(m);
  const std::int64_t sn = static_cast<std::int64_t>(n);
  const std::int64_t sk = static_cast<std::int64_t>(k);
  for (int i = 0; i < f16d::kF16Variants_count; ++i) {
    const f16d::Variant& v = f16d::kF16Variants[i];
    if (v.min_m >= 0 && sm < v.min_m) continue;
    if (v.max_m >= 0 && sm > v.max_m) continue;
    if (v.min_n >= 0 && sn < v.min_n) continue;
    if (v.max_n >= 0 && sn > v.max_n) continue;
    if (v.min_k >= 0 && sk < v.min_k) continue;
    if (v.max_k >= 0 && sk > v.max_k) continue;
    if (g_small[i].init_state == 1) {
      return i;
    }
  }
  return -1;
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
// Narrow-m W8A8 HcDown (Q8_0 weights x Gufo tiled-Q8 activations -> token-major
// F16 [batch][m] with fused half(Silu(0.25 * acc))). Returns 1 if handled,
// 0 if unsupported/disabled (fall back to Gufo), -1 on error.
extern "C" int blood_w8a8_hcdown(const void* w, const void* x_tiled, void* out,
                                 std::uint64_t batch, std::uint64_t m, std::uint64_t k,
                                 hipStream_t stream) {
  if ((k & 31u) != 0 || k == 0 || k > 10240u || m == 0 || m > 512u ||
      (m & 63u) != 0 || batch < 96 || m > 0x7fffffffu || batch > 0x7fffffffu ||
      k > 0x7fffffffu) {
    return 0;
  }
  if (!EnsureW8A8HcDownInit()) {
    return 0;
  }
  DenseArgs args{w, x_tiled, out, static_cast<std::int32_t>(m),
                 static_cast<std::int32_t>(batch), static_cast<std::int32_t>(k)};
  std::size_t arg_sz = 36;  // 3 pointers + 3 int32
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_sz,
                 HIP_LAUNCH_PARAM_END};
  const unsigned gx = static_cast<unsigned>((batch + 127u) / 128u);
  const unsigned gy = static_cast<unsigned>((m + 63u) / 64u);
  const hipError_t e =
      hipModuleLaunchKernel(g_w8a8_hcdown.fn, gx, gy, 1, 256, 1, 1, 0, stream, nullptr, cfg);
  if (e != hipSuccess) {
    std::fprintf(stderr, "blood_w8a8_hcdown: launch failed: %s\n", hipGetErrorString(e));
    return -1;
  }
  return 1;
}

namespace {
struct HcmixArgs {
  const void* up;
  const void* low_rank;
  const void* xn;
  void* mixed;
  void* mixed_half;
  void* mixed_q8;
  std::int32_t n;
  std::int32_t hidden;
  std::int32_t rank;
  std::int32_t half_stride;
  std::int32_t xn_pad;
};
}  // namespace

// Q8_0 up weights [4*hidden, rank] x F16 low-rank [n, rank], fused with the
// 4-stream gate/SiLU epilogue and optional F32/F16/tiled-Q8 outputs.
// Returns 1 if handled, 0 if unsupported/disabled (fall back to Gufo), -1 on error.
extern "C" int blood_hcmix_f16(const void* up, const void* low_rank, const void* xn,
                               void* mixed, void* mixed_half, void* mixed_q8,
                               std::uint64_t n, std::uint64_t hidden, std::uint64_t rank,
                               std::uint64_t half_stride, std::uint64_t xn_pad,
                               hipStream_t stream) {
  if (n < 96 || hidden == 0 || (hidden & 63u) != 0 || rank == 0 || (rank & 31u) != 0 ||
      hidden > 0x7fffffffu || n > 0x7fffffffu || rank > 0x7fffffffu ||
      half_stride > 0x7fffffffu || xn_pad > 0x7fffffffu || up == nullptr ||
      low_rank == nullptr || xn == nullptr ||
      (mixed == nullptr && mixed_half == nullptr && mixed_q8 == nullptr)) {
    return 0;
  }
  if (!EnsureHcmixInit()) {
    return 0;
  }
  HcmixArgs args{up, low_rank, xn, mixed, mixed_half, mixed_q8,
                 static_cast<std::int32_t>(n), static_cast<std::int32_t>(hidden),
                 static_cast<std::int32_t>(rank), static_cast<std::int32_t>(half_stride),
                 static_cast<std::int32_t>(xn_pad)};
  std::size_t arg_sz = 68;  // 6 pointers + 5 int32
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_sz,
                 HIP_LAUNCH_PARAM_END};
  const unsigned gx = static_cast<unsigned>((n + 127u) / 128u);
  const unsigned gy = static_cast<unsigned>(hidden / 32u);
  const hipError_t e =
      hipModuleLaunchKernel(g_hcmix.fn, gx, gy, 1, 256, 1, 1, 0, stream, nullptr, cfg);
  if (e != hipSuccess) {
    std::fprintf(stderr, "blood_hcmix: launch failed: %s\n", hipGetErrorString(e));
    return -1;
  }
  return 1;
}

// F16 weights x F16 activations -> token-major F32 [batch][m] for the small
// router / ssm_ab projections. Returns 1 if handled, 0 if unsupported/disabled
// (fall back to Gufo's UnquantizedF16Gemm), -1 on error.
extern "C" int blood_small_f16(const void* w, const void* x, void* out, std::uint64_t n,
                               std::uint64_t m, std::uint64_t k, hipStream_t stream) {
  if ((k & 31u) != 0 || m == 0 || n == 0 || k == 0 || m > 0x7fffffffu ||
      n > 0x7fffffffu || k > 0x7fffffffu) {
    return 0;
  }
  if (!EnsureSmallInit()) {
    return 0;
  }
  const int pick = SmallVariantFor(n, m, k);
  if (pick < 0) {
    return 0;
  }
  const f16d::Variant& v = f16d::kF16Variants[pick];
  DenseArgs args{w, x, out, static_cast<std::int32_t>(m), static_cast<std::int32_t>(n),
                 static_cast<std::int32_t>(k)};
  std::size_t arg_sz = 36;  // 3 pointers + 3 int32
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_sz,
                 HIP_LAUNCH_PARAM_END};
  const unsigned gx = static_cast<unsigned>((m + v.tile_m - 1u) / v.tile_m);
  const unsigned gy = static_cast<unsigned>((n + v.tile_n - 1u) / v.tile_n);
  const hipError_t e =
      hipModuleLaunchKernel(g_small[pick].fn, gx, gy, 1, v.threads, 1, 1, 0, stream, nullptr, cfg);
  if (e != hipSuccess) {
    std::fprintf(stderr, "blood_f16: launch failed: %s\n", hipGetErrorString(e));
    return -1;
  }
  return 1;
}

// Test hook: the hsaco file blood_small_f16 would launch for this shape, or null.
extern "C" const char* blood_small_f16_choice(std::uint64_t n, std::uint64_t m,
                                              std::uint64_t k) {
  if ((k & 31u) != 0 || m == 0 || n == 0 || k == 0 || m > 0x7fffffffu ||
      n > 0x7fffffffu || k > 0x7fffffffu) {
    return nullptr;
  }
  if (!EnsureSmallInit()) {
    return nullptr;
  }
  const int pick = SmallVariantFor(n, m, k);
  return pick < 0 ? nullptr : f16d::kF16Variants[pick].file;
}
