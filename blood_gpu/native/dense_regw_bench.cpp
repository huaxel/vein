#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace q = gufo::models::qwen4exp::rocm;

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); return 1; } } while (0)

static uint16_t ToF16(float f) {
  uint32_t u; std::memcpy(&u, &f, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) return uint16_t(sign);
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}
static float FromF16(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t u;
  if (exp == 0) { u = sign; }
  else if (exp == 31) { u = sign | 0x7F800000u | (mant << 13); }
  else { u = sign | ((exp + 127 - 15) << 23) | (mant << 13); }
  float f; std::memcpy(&f, &u, 4); return f;
}

struct Args { uint8_t* a; uint16_t* b; float* y; int32_t m; int32_t n; int32_t k; int32_t stride; };

static int RunCase(hipModule_t mod, hipFunction_t fn, size_t m, size_t n, size_t k, int reps, bool verbose) {
  if (k % 64 != 0) { std::fprintf(stderr, "k must be multiple of 64\n"); return 2; }
  const size_t q8b = k / 32, q8row = q8b * 34;
  std::vector<uint8_t> a(m * q8row);
  std::vector<uint16_t> b(n * k);
  uint64_t s = 0x8F16A5A5u ^ (m * 1315423911u) ^ (n * 2654435761u) ^ k;
  auto rnd = [](uint64_t& st) -> uint32_t {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    return uint32_t(st >> 32);
  };
  for (size_t row = 0; row < m; ++row) {
    for (size_t qb = 0; qb < q8b; ++qb) {
      uint8_t* p = &a[row * q8row + qb * 34];
      uint32_t r = rnd(s);
      float d = ((r & 1) ? -1.0f : 1.0f) * 0.0078125f * (1.0f + float((r >> 1) & 31) / 32.0f);
      uint16_t hd = ToF16(d);
      p[0] = uint8_t(hd & 255); p[1] = uint8_t(hd >> 8);
      for (int j = 0; j < 32; ++j) p[2 + j] = uint8_t(int8_t(int(rnd(s) & 255) - 128));
    }
  }
  for (size_t i = 0; i < n * k; ++i) {
    uint32_t r = rnd(s);
    float v = (float(int(r & 0xFFFF)) / 32768.0f - 1.0f);
    b[i] = ToF16(v);
  }
  std::vector<float> y_ref(n * m), y_ours(n * m);
  uint8_t* da = nullptr; uint16_t* db = nullptr; float* dref = nullptr; float* dours = nullptr;
  CK(hipMalloc(&da, a.size())); CK(hipMalloc(&db, b.size() * 2));
  CK(hipMalloc(&dref, y_ref.size() * 4)); CK(hipMalloc(&dours, y_ours.size() * 4));
  CK(hipMemcpy(da, a.data(), a.size(), hipMemcpyHostToDevice));
  CK(hipMemcpy(db, b.data(), b.size() * 2, hipMemcpyHostToDevice));
  CK(hipMemset(dref, 0, y_ref.size() * 4)); CK(hipMemset(dours, 0, y_ours.size() * 4));

  bool ok_gufo = q::DenseF16Gemm(da, reinterpret_cast<const __half*>(db), dref, n, m, k, nullptr, 0);
  if (!ok_gufo) { std::fprintf(stderr, "Gufo DenseF16Gemm returned false for m=%zu n=%zu k=%zu\n", m, n, k); return 3; }
  Args args{da, db, dours, int32_t(m), int32_t(n), int32_t(k), 0};
  size_t sz = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END};
  unsigned gx = unsigned((m + 255) / 256), gy = unsigned((n + 127) / 128);
  CK(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg));
  CK(hipDeviceSynchronize());
  CK(hipMemcpy(y_ref.data(), dref, y_ref.size() * 4, hipMemcpyDeviceToHost));
  CK(hipMemcpy(y_ours.data(), dours, y_ours.size() * 4, hipMemcpyDeviceToHost));

  double max_err = 0, max_mag = 0; size_t bad = 0;
  for (size_t i = 0; i < y_ref.size(); ++i) {
    double r = y_ref[i], o = y_ours[i];
    double e = std::fabs(r - o);
    max_mag = std::max(max_mag, std::fabs(r));
    max_err = std::max(max_err, e);
    if (e > 2e-3 * std::fabs(r) + 2e-3) ++bad;
  }
  double tf = (2.0 * double(m) * double(n) * double(k)) / 1e9;
  double ms_g = 0, ms_o = 0;
  if (reps > 0) {
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    for (int w = 0; w < 10; ++w) {
      q::DenseF16Gemm(da, reinterpret_cast<const __half*>(db), dref, n, m, k, nullptr, 0);
      CK(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg));
    }
    CK(hipDeviceSynchronize());
    // interleave 2 rounds
    double best_g = 1e30, best_o = 1e30;
    for (int round = 0; round < 2; ++round) {
      CK(hipEventRecord(e0));
      for (int r = 0; r < reps; ++r) q::DenseF16Gemm(da, reinterpret_cast<const __half*>(db), dref, n, m, k, nullptr, 0);
      CK(hipEventRecord(e1)); CK(hipDeviceSynchronize());
      float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
      best_g = std::min(best_g, double(ms) / reps);
      CK(hipEventRecord(e0));
      for (int r = 0; r < reps; ++r) CK(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg));
      CK(hipEventRecord(e1)); CK(hipDeviceSynchronize());
      CK(hipEventElapsedTime(&ms, e0, e1));
      best_o = std::min(best_o, double(ms) / reps);
    }
    ms_g = best_g; ms_o = best_o;
    CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1));
  }
  if (verbose || reps > 0) {
    std::printf("m=%5zu n=%4zu k=%4zu  bad=%6zu max_err=%.3g max_mag=%.3g  gufo=%.3f ms (%.1f TF)  blood=%.3f ms (%.1f TF)  blood/gufo=%.3f  %s\n",
                m, n, k, bad, max_err, max_mag, ms_g, tf / (ms_g > 0 ? ms_g : 1), ms_o, tf / (ms_o > 0 ? ms_o : 1),
                ms_o > 0 ? ms_g / ms_o : 0.0, bad == 0 ? "PASS" : "FAIL");
  }
  (void)hipFree(da); (void)hipFree(db); (void)hipFree(dref); (void)hipFree(dours);
  return bad == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s module.hsaco [verify|bench]\n", argv[0]); return 2; }
  hipModule_t mod; CK(hipModuleLoad(&mod, argv[1]));
  hipFunction_t fn; CK(hipModuleGetFunction(&fn, mod, "k_q8f16reg_wmma_kernel"));
  int rc = 0;
  if (argc > 2 && std::strcmp(argv[2], "bench") == 0) {
    struct Shape { size_t m, n, k; };
    Shape shapes[] = {
      {2048, 4096, 4096}, {2048, 4096, 512}, {8192, 4096, 256}, {12288, 4096, 2048},
      {4096, 4096, 4096}, {2048, 1024, 4096}, {12288, 1024, 2048}, {2048, 1024, 512},
      {8192, 1024, 256},
    };
    for (auto& sh : shapes) {
      int r = RunCase(mod, fn, sh.m, sh.n, sh.k, 20, true);
      if (r) rc = r;
    }
  } else {
    struct Shape { size_t m, n, k; };
    Shape shapes[] = {
      {128, 128, 64}, {271, 77, 512}, {256, 256, 1024}, {512, 300, 2048}, {2048, 512, 512}, {1024, 512, 4096},
    };
    for (auto& sh : shapes) {
      int r = RunCase(mod, fn, sh.m, sh.n, sh.k, 0, true);
      if (r) rc = r;
    }
  }
  (void)hipModuleUnload(mod);
  return rc;
}
