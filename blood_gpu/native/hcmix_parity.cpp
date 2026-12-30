// Parity test for k_hcmix_to_kernel against Gufo's HcMixF16Gemm wrapper
// (gk_hc_mix_to, built in libgufokernels.so from the pinned Gufo checkout).
// Runs both kernels on the same synthetic Qwen4 HcMix shapes and compares the
// F32, F16 and tiled-Q8 outputs.
// usage: hcmix_parity OUT/hcmix_to.hsaco
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" int gk_hc_mix_to(const void* up, const void* lo, const void* xn, float* mixed,
                            void* mixed_half, void* mixed_q8, uint32_t n);

namespace {

std::uint16_t f2h(float f) {
  _Float16 h = f;
  std::uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}

float h2f(std::uint16_t h) {
  _Float16 f;
  std::memcpy(&f, &h, 2);
  return float(f);
}

void ck(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}

struct Args {
  const void* up;
  const void* lo;
  const void* xn;
  void* mixed;
  void* mixed_half;
  void* mixed_q8;
  std::int32_t n;
  std::int32_t hidden;
  std::int32_t k;
  std::int32_t half_stride;
  std::int32_t xn_pad;
};

int run_case(const char* module, const char* name, int hidden, int n, int k) {
  const int m = 4 * hidden;
  const int q8b = k / 32;
  const std::size_t q8row = std::size_t(q8b) * 34;
  std::vector<std::uint8_t> up(std::size_t(m) * q8row);
  std::uint64_t st = 0x123456789ULL + std::size_t(hidden) * 131 + n * 17 + k;
  auto rnd = [](std::uint64_t& s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return std::uint32_t(s >> 32);
  };
  for (int r = 0; r < m; ++r) {
    for (int q = 0; q < q8b; ++q) {
      std::uint8_t* p = &up[std::size_t(r) * q8row + std::size_t(q) * 34];
      std::uint32_t v = rnd(st);
      float d = ((v & 1) ? -1.0f : 1.0f) * 0.0078125f * (1.0f + float((v >> 1) & 15) / 16.0f);
      std::uint16_t hd = f2h(d);
      std::memcpy(p, &hd, 2);
      for (int i = 0; i < 32; ++i) p[2 + i] = std::uint8_t(rnd(st) & 255);
    }
  }
  std::vector<std::uint16_t> lo(std::size_t(n) * k);
  for (std::size_t i = 0; i < lo.size(); ++i) {
    std::uint32_t v = rnd(st);
    lo[i] = f2h(float(std::int32_t(v & 255) - 128) / 128.0f);
  }
  std::vector<std::uint16_t> xn(std::size_t(n) * m);
  for (std::size_t i = 0; i < xn.size(); ++i) {
    std::uint32_t v = rnd(st);
    xn[i] = f2h(float(std::int32_t(v & 255) - 128) / 128.0f);
  }
  const std::size_t q8_bytes = std::size_t((n + 15) / 16) * std::size_t(hidden / 32) * 576;
  void *dup, *dlo, *dxn, *dm1, *dh1, *dq1, *dm2, *dh2, *dq2;
  ck(hipMalloc(&dup, up.size()), "malloc");
  ck(hipMalloc(&dlo, lo.size() * 2), "malloc");
  ck(hipMalloc(&dxn, xn.size() * 2), "malloc");
  ck(hipMalloc(&dm1, std::size_t(n) * hidden * 4), "malloc");
  ck(hipMalloc(&dh1, std::size_t(n) * hidden * 2), "malloc");
  ck(hipMalloc(&dq1, q8_bytes), "malloc");
  ck(hipMalloc(&dm2, std::size_t(n) * hidden * 4), "malloc");
  ck(hipMalloc(&dh2, std::size_t(n) * hidden * 2), "malloc");
  ck(hipMalloc(&dq2, q8_bytes), "malloc");
  ck(hipMemcpy(dup, up.data(), up.size(), hipMemcpyHostToDevice), "h2d");
  ck(hipMemcpy(dlo, lo.data(), lo.size() * 2, hipMemcpyHostToDevice), "h2d");
  ck(hipMemcpy(dxn, xn.data(), xn.size() * 2, hipMemcpyHostToDevice), "h2d");
  ck(hipMemset(dm1, 0xaa, std::size_t(n) * hidden * 4), "memset");
  ck(hipMemset(dh1, 0xaa, std::size_t(n) * hidden * 2), "memset");
  ck(hipMemset(dq1, 0xaa, q8_bytes), "memset");
  ck(hipMemset(dm2, 0xaa, std::size_t(n) * hidden * 4), "memset");
  ck(hipMemset(dh2, 0xaa, std::size_t(n) * hidden * 2), "memset");
  ck(hipMemset(dq2, 0xaa, q8_bytes), "memset");
  if (gk_hc_mix_to(dup, dlo, dxn, static_cast<float*>(dm1), dh1, dq1, n) != 0) {
    std::fprintf(stderr, "gufo HcMix failed\n");
    return 2;
  }
  hipModule_t mod;
  hipFunction_t fn;
  ck(hipModuleLoad(&mod, module), "module load");
  ck(hipModuleGetFunction(&fn, mod, "k_hcmix_to_kernel"), "get function");
  Args args{dup, dlo, dxn, dm2, dh2, dq2, n, hidden, k, 0, 0};
  std::size_t asz = sizeof(args);
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &asz,
                 HIP_LAUNCH_PARAM_END};
  const unsigned gx = static_cast<unsigned>((n + 127) / 128);
  const unsigned gy = static_cast<unsigned>(hidden / 32);
  ck(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  ck(hipDeviceSynchronize(), "sync");
  std::vector<float> m1(std::size_t(n) * hidden), m2(std::size_t(n) * hidden);
  std::vector<std::uint16_t> h1(std::size_t(n) * hidden), h2(std::size_t(n) * hidden);
  std::vector<std::uint8_t> q1(q8_bytes), q2(q8_bytes);
  ck(hipMemcpy(m1.data(), dm1, m1.size() * 4, hipMemcpyDeviceToHost), "d2h");
  ck(hipMemcpy(m2.data(), dm2, m2.size() * 4, hipMemcpyDeviceToHost), "d2h");
  ck(hipMemcpy(h1.data(), dh1, h1.size() * 2, hipMemcpyDeviceToHost), "d2h");
  ck(hipMemcpy(h2.data(), dh2, h2.size() * 2, hipMemcpyDeviceToHost), "d2h");
  ck(hipMemcpy(q1.data(), dq1, q1.size(), hipMemcpyDeviceToHost), "d2h");
  ck(hipMemcpy(q2.data(), dq2, q2.size(), hipMemcpyDeviceToHost), "d2h");
  double max_f = 0, max_h = 0, max_q_scale = 0;
  int bad_f = 0, bad_h = 0, bad_hbits = 0, bad_q = 0, max_q_diff = 0;
  for (std::size_t i = 0; i < m1.size(); ++i) {
    const double df = std::fabs(double(m1[i]) - double(m2[i]));
    if (df > max_f) max_f = df;
    if (df > 1e-4 * std::fabs(double(m1[i])) + 1e-5) ++bad_f;
    const double dh = std::fabs(double(h2f(h1[i])) - double(h2f(h2[i])));
    if (dh > max_h) max_h = dh;
    if (h1[i] != h2[i]) ++bad_hbits;
    if (dh > 1e-3 * std::fabs(double(h2f(h1[i]))) + 1e-4) ++bad_h;
  }
  for (std::size_t t = 0; t < std::size_t(n); ++t) {
    for (int kb = 0; kb < hidden / 32; ++kb) {
      const std::size_t tt = t / 16, tl = t % 16;
      const std::size_t base = ((tt * std::size_t(hidden / 32) + kb) * 576);
      float s1, s2;
      std::memcpy(&s1, &q1[base + 512 + tl * 4], 4);
      std::memcpy(&s2, &q2[base + 512 + tl * 4], 4);
      const double ds = std::fabs(double(s1) - double(s2));
      if (ds > max_q_scale) max_q_scale = ds;
      if (ds > 1e-5 * std::fabs(double(s1)) + 1e-6) ++bad_q;
      for (int i = 0; i < 32; ++i) {
        const int pos = i;
        const std::size_t off = base + (pos >> 4) * 256 + tl * 16 + (pos & 15);
        const int d = int(q1[off]) - int(q2[off]);
        const int ad = d < 0 ? -d : d;
        if (ad > max_q_diff) max_q_diff = ad;
        if (ad > 1) ++bad_q;
      }
    }
  }
  std::printf("parity %-10s hidden=%d n=%d k=%d bad_f=%d bad_h=%d bad_hbits=%d bad_q=%d "
              "max_f=%.3g max_h=%.3g max_qscale=%.3g max_qdiff=%d\n",
              name, hidden, n, k, bad_f, bad_h, bad_hbits, bad_q, max_f, max_h, max_q_scale,
              max_q_diff);
  ck(hipModuleUnload(mod), "unload");
  ck(hipFree(dup), "free");
  ck(hipFree(dlo), "free");
  ck(hipFree(dxn), "free");
  ck(hipFree(dm1), "free");
  ck(hipFree(dh1), "free");
  ck(hipFree(dq1), "free");
  ck(hipFree(dm2), "free");
  ck(hipFree(dh2), "free");
  ck(hipFree(dq2), "free");
  return (bad_f || bad_h || bad_q) ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s OUT/hcmix_to.hsaco\n", argv[0]);
    return 2;
  }
  bool ok = true;
  ok = run_case(argv[1], "qwen4_128", 2048, 128, 256) == 0 && ok;
  ok = run_case(argv[1], "qwen4_100", 2048, 100, 256) == 0 && ok;
  ok = run_case(argv[1], "qwen4_1024", 2048, 1024, 256) == 0 && ok;
  ok = run_case(argv[1], "qwen4_4096", 2048, 4096, 256) == 0 && ok;
  return ok ? 0 : 1;
}
