// Host-glue test for gufo_host/blood_dense.hip.cpp: exercises the 36-byte
// contiguous and 40-byte padded-stride ABIs of k_q8f16reg_wmma against a CPU
// reference. Built and run by blood_gpu/verify_pure.sh.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" int blood_dense_f16(const void*, const void*, void*, std::uint64_t,
                               std::uint64_t, std::uint64_t, std::uint64_t,
                               hipStream_t);
extern "C" int blood_small_f16(const void*, const void*, void*, std::uint64_t,
                               std::uint64_t, std::uint64_t, hipStream_t);

namespace {

std::uint16_t f2h(float f) {
  std::uint32_t x;
  std::memcpy(&x, &f, 4);
  std::uint32_t sign = (x >> 16) & 0x8000u;
  int exp = int((x >> 23) & 0xffu) - 127 + 15;
  std::uint32_t mant = x & 0x7fffffu;
  if (exp <= 0) return std::uint16_t(sign);
  if (exp >= 31) return std::uint16_t(sign | 0x7c00u);
  return std::uint16_t(sign | (std::uint32_t(exp) << 10) | (mant >> 13));
}

float h2f(std::uint16_t h) {
  std::uint32_t sign = (h & 0x8000u) << 16;
  int exp = (h >> 10) & 0x1fu;
  std::uint32_t mant = h & 0x3ffu;
  std::uint32_t x;
  if (exp == 0) {
    if (mant == 0) {
      x = sign;
    } else {
      exp = 127 - 15 + 1;
      while (!(mant & 0x400u)) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3ffu;
      x = sign | (std::uint32_t(exp) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    x = sign | 0x7f800000u | (mant << 13);
  } else {
    x = sign | (std::uint32_t(exp - 15 + 127) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

bool run_case(const char* name, int m, int n, int k, int stride, int t_step,
              int r_step) {
  std::vector<std::uint8_t> w(size_t(m) * (k / 32) * 34);
  for (int r = 0; r < m; ++r) {
    for (int b = 0; b < k / 32; ++b) {
      std::uint8_t* p = &w[(size_t(r) * (k / 32) + b) * 34];
      std::uint16_t dh = f2h(0.01f + 0.0001f * float((r + b) % 7));
      std::memcpy(p, &dh, 2);
      for (int i = 0; i < 32; ++i)
        p[2 + i] = std::uint8_t((r * 13 + b * 7 + i * 3) & 0xff);
    }
  }
  const int row_vals = stride != 0 ? stride : k;
  std::vector<std::uint16_t> x(size_t(n) * row_vals);
  for (int t = 0; t < n; ++t) {
    // NaN padding proves the kernel ignores values past k on padded rows.
    for (int j = 0; j < row_vals; ++j) x[size_t(t) * row_vals + j] = 0x7e00u;
    for (int j = 0; j < k; ++j)
      x[size_t(t) * row_vals + j] =
          f2h(0.5f * std::sin(float(t * 7 + j * 3) * 0.01f));
  }

  void *dw = nullptr, *dx = nullptr, *dy = nullptr;
  auto release = [&]() {
    if (dw) (void)hipFree(dw);
    if (dx) (void)hipFree(dx);
    if (dy) (void)hipFree(dy);
  };
  if (hipMalloc(&dw, w.size()) != hipSuccess ||
      hipMalloc(&dx, x.size() * 2) != hipSuccess ||
      hipMalloc(&dy, size_t(n) * m * 4) != hipSuccess) {
    std::fprintf(stderr, "%s: malloc failed\n", name);
    release();
    return false;
  }
  if (hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice) != hipSuccess) {
    std::fprintf(stderr, "%s: h2d failed\n", name);
    release();
    return false;
  }
  const int rc = blood_dense_f16(dw, dx, dy, n, m, k, stride, nullptr);
  if (rc != 1) {
    std::fprintf(stderr, "%s: blood_dense_f16 returned %d\n", name, rc);
    release();
    return false;
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "%s: sync failed\n", name);
    release();
    return false;
  }
  std::vector<float> y(size_t(n) * m);
  if (hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost) != hipSuccess) {
    std::fprintf(stderr, "%s: d2h failed\n", name);
    release();
    return false;
  }

  double max_err = 0.0, max_mag = 0.0;
  int bad = 0;
  for (int t = 0; t < n; t += t_step) {
    for (int r = 0; r < m; r += r_step) {
      double want = 0.0, mag = 0.0;
      for (int b = 0; b < k / 32; ++b) {
        const std::uint8_t* p = &w[(size_t(r) * (k / 32) + b) * 34];
        std::uint16_t dh;
        std::memcpy(&dh, p, 2);
        const double d = h2f(dh);
        for (int i = 0; i < 32; ++i) {
          const double q = d * double(std::int8_t(p[2 + i]));
          const double xv = h2f(x[size_t(t) * row_vals + b * 32 + i]);
          want += q * xv;
          mag += std::fabs(q * xv);
        }
      }
      const double err = std::fabs(y[size_t(t) * m + r] - want);
      if (err > max_err) max_err = err;
      if (mag > max_mag) max_mag = mag;
      if (err > 5e-4 * mag + 1e-4) ++bad;
    }
  }
  release();
  std::printf("dense host %-10s m=%d n=%d k=%d stride=%d bad=%d max_err=%.4g %s\n",
              name, m, n, k, stride, bad, max_err, bad == 0 ? "PASS" : "FAIL");
  return bad == 0;
}


bool run_small_case(const char* name, int m, int n, int k) {
  std::vector<std::uint16_t> w(size_t(m) * k), x(size_t(n) * k);
  for (size_t i = 0; i < w.size(); ++i)
    w[i] = f2h(0.25f * std::sin(float(i * 13 % 97) * 0.37f));
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = f2h(0.25f * std::sin(float(i * 7 % 89) * 0.53f));
  void *dw = nullptr, *dx = nullptr, *dy = nullptr;
  auto release = [&]() {
    if (dw) (void)hipFree(dw);
    if (dx) (void)hipFree(dx);
    if (dy) (void)hipFree(dy);
  };
  if (hipMalloc(&dw, w.size() * 2) != hipSuccess ||
      hipMalloc(&dx, x.size() * 2) != hipSuccess ||
      hipMalloc(&dy, size_t(n) * m * 4) != hipSuccess) {
    std::fprintf(stderr, "%s: malloc failed\n", name);
    release();
    return false;
  }
  if (hipMemcpy(dw, w.data(), w.size() * 2, hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice) != hipSuccess) {
    std::fprintf(stderr, "%s: h2d failed\n", name);
    release();
    return false;
  }
  const int rc = blood_small_f16(dw, dx, dy, n, m, k, nullptr);
  if (rc != 1) {
    std::fprintf(stderr, "%s: blood_small_f16 returned %d\n", name, rc);
    release();
    return false;
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "%s: sync failed\n", name);
    release();
    return false;
  }
  std::vector<float> y(size_t(n) * m);
  if (hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost) != hipSuccess) {
    std::fprintf(stderr, "%s: d2h failed\n", name);
    release();
    return false;
  }
  double max_err = 0.0, max_mag = 0.0;
  int bad = 0;
  for (int t = 0; t < n; ++t)
    for (int r = 0; r < m; ++r) {
      double want = 0.0, mag = 0.0;
      for (int kk = 0; kk < k; ++kk) {
        const double p = double(h2f(w[size_t(r) * k + kk])) *
                         double(h2f(x[size_t(t) * k + kk]));
        want += p;
        mag += std::fabs(p);
      }
      const double err = std::fabs(y[size_t(t) * m + r] - want);
      if (err > max_err) max_err = err;
      if (mag > max_mag) max_mag = mag;
      if (err > 1e-4 * mag + 1e-4) ++bad;
    }
  release();
  std::printf("small host %-10s m=%d n=%d k=%d bad=%d max_err=%.4g %s\n",
              name, m, n, k, bad, max_err, bad == 0 ? "PASS" : "FAIL");
  return bad == 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s KERNEL_DIR\n", argv[0]);
    return 2;
  }
  if (std::strcmp(argv[1], "-") != 0) {
    setenv("VEIN_BLOOD_DENSE_DIR", argv[1], 1);
  } else {
    unsetenv("VEIN_BLOOD_DENSE_DIR");
  }
  bool ok = true;
  ok = run_case("contiguous", 256, 128, 256, 0, 7, 5) && ok;
  ok = run_case("padded", 256, 128, 256, 288, 7, 5) && ok;
  ok = run_case("ssm_out", 2048, 1024, 4096, 4128, 97, 113) && ok;
  ok = run_small_case("tiny", 1, 1, 32) && ok;
  ok = run_small_case("odd", 17, 23, 64) && ok;
  ok = run_small_case("ssm_ab", 64, 128, 256) && ok;
  ok = run_small_case("router", 257, 77, 256) && ok;
  return ok ? 0 : 1;
}
