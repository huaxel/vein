// Optional Blood GPU dense Q8_0 x F16 prefill path (env-gated by
// VEIN_BLOOD_DENSE_DIR). Loads q8f16reg_wmma.hsaco from that directory and
// uses it for row-major (stride == 0) Q8_0 weights x F16 activations when
// k is a multiple of 64. Falls back to Gufo's DenseF16Gemm otherwise.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

struct BloodDenseState {
  int init_state = 0;  // 0 = uninitialized, 1 = ready, -1 = disabled/failed
  hipModule_t mod = nullptr;
  hipFunction_t fn = nullptr;
};

BloodDenseState g_dense;

int ReadKernargSize(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    return -1;
  }
  std::vector<unsigned char> buf(65536);
  const std::size_t n = std::fread(buf.data(), 1, buf.size(), f);
  std::fclose(f);
  if (n == 0) {
    return -1;
  }
  static const char kKey[] = "kernarg_segment_size";
  const std::size_t klen = sizeof(kKey) - 1;
  for (std::size_t i = 0; i + klen < n; ++i) {
    bool match = true;
    for (std::size_t j = 0; j < klen; ++j) {
      if (buf[i + j] != static_cast<unsigned char>(kKey[j])) {
        match = false;
        break;
      }
    }
    if (!match) {
      continue;
    }
    const std::size_t v = i + klen;
    if (v >= n) {
      return -1;
    }
    const unsigned char b = buf[v];
    if (b <= 0x7fu) {
      return static_cast<int>(b);
    }
    if (b == 0xccu && v + 1 < n) {
      return static_cast<int>(buf[v + 1]);
    }
    if (b == 0xcdu && v + 2 < n) {
      return static_cast<int>(buf[v + 1]) | (static_cast<int>(buf[v + 2]) << 8);
    }
    if (b == 0xceu && v + 4 < n) {
      return static_cast<int>(buf[v + 1]) | (static_cast<int>(buf[v + 2]) << 8) |
             (static_cast<int>(buf[v + 3]) << 16) | (static_cast<int>(buf[v + 4]) << 24);
    }
    return -1;
  }
  return -1;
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
  const int ksize = ReadKernargSize(path);
  if (ksize != 36) {
    std::fprintf(stderr,
                 "blood_dense: %s has kernarg size %d, expected 36 (incompatible Blood kernel "
                 "ABI; rebuild with blood_gpu/build.sh); disabling Blood dense\n",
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
    (void)hipGetLastError();
    g_dense.init_state = -1;
    return false;
  }
  g_dense.init_state = 1;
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

}  // namespace

// Returns 1 if handled, 0 if unsupported/disabled (fall back to Gufo), -1 on error.
extern "C" int blood_dense_f16(const void* w, const void* x, void* out, std::uint64_t n,
                               std::uint64_t m, std::uint64_t k, std::uint64_t stride,
                               hipStream_t stream) {
  if (stride != 0 || (k & 63u) != 0 || m == 0 || n == 0 || k == 0 || m > 0x7fffffffu ||
      n > 0x7fffffffu || k > 0x7fffffffu) {
    return 0;
  }
  if (!EnsureInit()) {
    return 0;
  }
  DenseArgs args{w, x, out, static_cast<std::int32_t>(m), static_cast<std::int32_t>(n),
                 static_cast<std::int32_t>(k)};
  std::size_t arg_sz = 36;  // 3 pointers + 3 int32
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_sz,
                 HIP_LAUNCH_PARAM_END};
  const unsigned gx = static_cast<unsigned>((m + 255u) / 256u);
  const unsigned gy = static_cast<unsigned>((n + 127u) / 128u);
  const hipError_t e =
      hipModuleLaunchKernel(g_dense.fn, gx, gy, 1, 256, 1, 1, 0, stream, nullptr, cfg);
  if (e != hipSuccess) {
    std::fprintf(stderr, "blood_dense: launch failed: %s\n", hipGetErrorString(e));
    return -1;
  }
  return 1;
}
