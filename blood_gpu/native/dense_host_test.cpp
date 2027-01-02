// Host-glue test for gufo_host/blood_dense.hip.cpp: exercises the 36-byte
// contiguous and 40-byte padded-stride ABIs of k_q8f16reg_wmma against a CPU
// reference. Built and run by blood_gpu/verify_pure.sh.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" int blood_dense_f16(const void*, const void*, void*, std::uint64_t,
                               std::uint64_t, std::uint64_t, std::uint64_t,
                               hipStream_t);
extern "C" int blood_hcmix_f16(const void*, const void*, const void*, void*, void*, void*,
                               std::uint64_t, std::uint64_t, std::uint64_t,
                               std::uint64_t, std::uint64_t, hipStream_t);
extern "C" int blood_small_f16(const void*, const void*, void*, std::uint64_t,
                               std::uint64_t, std::uint64_t, hipStream_t);
extern "C" const char* blood_small_f16_choice(std::uint64_t n, std::uint64_t m,
                                              std::uint64_t k);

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

bool run_hcmix_case(const char* name, int hidden, int n, int k, int xn_pad) {
  const int m = 4 * hidden;
  const int q8b = k / 32;
  const std::size_t q8row = std::size_t(q8b) * 34;
  std::vector<std::uint8_t> up(std::size_t(m) * q8row);
  uint64_t st = 0x48434D4958ULL;
  auto rnd = [](uint64_t& s) -> uint32_t {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return uint32_t(s >> 32);
  };
  for (int r = 0; r < m; ++r) {
    for (int q = 0; q < q8b; ++q) {
      std::uint8_t* p = &up[std::size_t(r) * q8row + std::size_t(q) * 34];
      uint32_t v = rnd(st);
      float d = ((v & 1) ? -1.0f : 1.0f) * 0.0078125f * (1.0f + float((v >> 1) & 15) / 16.0f);
      uint16_t hd = f2h(d);
      std::memcpy(p, &hd, 2);
      for (int i = 0; i < 32; ++i) p[2 + i] = std::uint8_t(rnd(st) & 255);
    }
  }
  std::vector<std::uint16_t> lo(std::size_t(n) * k);
  for (std::size_t i = 0; i < lo.size(); ++i) {
    uint32_t v = rnd(st);
    lo[i] = f2h(float(int32_t(v & 255) - 128) / 128.0f);
  }
  const int xn_stride = m + xn_pad;
  std::vector<std::uint16_t> xn(std::size_t(n) * xn_stride);
  for (int t = 0; t < n; ++t) {
    for (int j = 0; j < xn_stride; ++j) xn[std::size_t(t) * xn_stride + j] = 0x7e00u;
    for (int j = 0; j < m; ++j) {
      uint32_t v = rnd(st);
      xn[std::size_t(t) * xn_stride + j] = f2h(float(int32_t(v & 255) - 128) / 128.0f);
    }
  }
  const std::size_t q8_bytes = std::size_t((n + 15) / 16) * std::size_t(hidden / 32) * 576;
  std::vector<float> mixed(std::size_t(n) * hidden);
  std::vector<std::uint16_t> mixed_half(std::size_t(n) * hidden);
  std::vector<std::uint8_t> mixed_q8(q8_bytes);
  void *dup = nullptr, *dlo = nullptr, *dxn = nullptr, *dmix = nullptr, *dhalf = nullptr, *dq8 = nullptr;
  auto release = [&]() {
    if (dup) (void)hipFree(dup);
    if (dlo) (void)hipFree(dlo);
    if (dxn) (void)hipFree(dxn);
    if (dmix) (void)hipFree(dmix);
    if (dhalf) (void)hipFree(dhalf);
    if (dq8) (void)hipFree(dq8);
  };
  if (hipMalloc(&dup, up.size()) != hipSuccess ||
      hipMalloc(&dlo, lo.size() * 2) != hipSuccess ||
      hipMalloc(&dxn, xn.size() * 2) != hipSuccess ||
      hipMalloc(&dmix, mixed.size() * 4) != hipSuccess ||
      hipMalloc(&dhalf, mixed_half.size() * 2) != hipSuccess ||
      hipMalloc(&dq8, mixed_q8.size()) != hipSuccess) {
    std::fprintf(stderr, "%s: malloc failed\n", name);
    release();
    return false;
  }
  if (hipMemcpy(dup, up.data(), up.size(), hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(dlo, lo.data(), lo.size() * 2, hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(dxn, xn.data(), xn.size() * 2, hipMemcpyHostToDevice) != hipSuccess) {
    std::fprintf(stderr, "%s: h2d failed\n", name);
    release();
    return false;
  }
  const int rc = blood_hcmix_f16(dup, dlo, dxn, dmix, dhalf, dq8, n, hidden, k, 0, xn_pad, nullptr);
  if (rc != 1) {
    std::fprintf(stderr, "%s: blood_hcmix_f16 returned %d\n", name, rc);
    release();
    return false;
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "%s: sync failed\n", name);
    release();
    return false;
  }
  if (hipMemcpy(mixed.data(), dmix, mixed.size() * 4, hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(mixed_half.data(), dhalf, mixed_half.size() * 2, hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(mixed_q8.data(), dq8, mixed_q8.size(), hipMemcpyDeviceToHost) != hipSuccess) {
    std::fprintf(stderr, "%s: d2h failed\n", name);
    release();
    return false;
  }
  int bad_f = 0, bad_h = 0, bad_q = 0;
  double max_f = 0.0, max_h = 0.0, max_q = 0.0;
  std::vector<double> ref(std::size_t(n) * hidden);
  for (int t = 0; t < n; ++t) {
    for (int h = 0; h < hidden; ++h) {
      double value = 0.0;
      for (int s = 0; s < 4; ++s) {
        const int r = s * hidden + h;
        double dot = 0.0;
        for (int q = 0; q < q8b; ++q) {
          const std::uint8_t* p = &up[std::size_t(r) * q8row + std::size_t(q) * 34];
          std::uint16_t dh;
          std::memcpy(&dh, p, 2);
          const double d = h2f(dh);
          for (int i = 0; i < 32; ++i) {
            dot += d * double(std::int8_t(p[2 + i])) * double(h2f(lo[std::size_t(t) * k + q * 32 + i]));
          }
        }
        const double sig = 1.0 / (1.0 + std::exp(-dot));
        value += double(h2f(xn[std::size_t(t) * xn_stride + s * hidden + h])) * sig;
      }
      value *= 0.25;
      ref[std::size_t(t) * hidden + h] = value;
      const double got_f = double(mixed[std::size_t(t) * hidden + h]);
      const double mag = std::fabs(value);
      const double ef = std::fabs(got_f - value);
      if (ef > max_f) max_f = ef;
      if (ef > 2e-3 * mag + 5e-4) ++bad_f;
      const double got_h = double(h2f(mixed_half[std::size_t(t) * hidden + h]));
      const double eh = std::fabs(got_h - value);
      if (eh > max_h) max_h = eh;
      if (eh > 3e-3 * mag + 1e-3) ++bad_h;
    }
  }
  for (int t = 0; t < n; ++t) {
    for (int kb = 0; kb < hidden / 32; ++kb) {
      const int tt = t / 16, tl = t % 16;
      const std::uint8_t* tile =
          &mixed_q8[(std::size_t(tt) * std::size_t(hidden / 32) + kb) * 576];
      const float d = [&]() {
        float v;
        std::memcpy(&v, tile + 512 + tl * 4, 4);
        return v;
      }();
      double ref_max = 0.0;
      for (int i = 0; i < 32; ++i) {
        const double a = std::fabs(ref[std::size_t(t) * hidden + kb * 32 + i]);
        if (a > ref_max) ref_max = a;
      }
      const double want_d = ref_max / 127.0;
      if (std::fabs(double(d) - want_d) > 2e-3 * want_d + 1e-5) ++bad_q;
      for (int i = 0; i < 32; ++i) {
        const int pos = i;
        const std::uint8_t code =
            tile[(pos >> 4) * 256 + tl * 16 + (pos & 15)];
        const double got = double(float(std::int8_t(code))) * double(d);
        const double want = ref[std::size_t(t) * hidden + kb * 32 + i];
        const double err = std::fabs(got - want);
        if (err > max_q) max_q = err;
        if (err > 0.6 * double(d) + 2e-3 * std::fabs(want) + 1e-4) ++bad_q;
      }
    }
  }
  release();
  const bool ok = bad_f == 0 && bad_h == 0 && bad_q == 0;
  std::printf("hcmix host %-10s hidden=%d n=%d k=%d xn_pad=%d bad=%d/%d/%d max=%.4g/%.4g/%.4g %s\n",
              name, hidden, n, k, xn_pad, bad_f, bad_h, bad_q, max_f, max_h, max_q,
              ok ? "PASS" : "FAIL");
  return ok;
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

// The launcher must pick the dispatch rule that matches the shape, falling back to
// the default when that variant is not in the kernel directory.
bool check_choice(const char* arg, int m, int n, int k, const char* variant) {
  std::string dir = arg;
  if (dir == "-") {
    char buf[4096];
    const ssize_t len = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
      buf[len] = '\0';
      std::string exe(buf);
      const std::size_t slash = exe.find_last_of('/');
      dir = (slash == std::string::npos ? std::string(".") : exe.substr(0, slash)) + "/kernels";
    }
  }
  const bool have_variant = access((dir + "/" + variant).c_str(), R_OK) == 0;
  const char* want = have_variant ? variant : "f16gemm_wmma.hsaco";
  const char* got = blood_small_f16_choice(std::uint64_t(n), std::uint64_t(m),
                                           std::uint64_t(k));
  const bool ok = got != nullptr && std::strcmp(got, want) == 0;
  std::printf("small choice m=%d n=%d k=%d -> %s (want %s) %s\n", m, n, k,
              got ? got : "(none)", want, ok ? "PASS" : "FAIL");
  return ok;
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
  ok = run_hcmix_case("hcmix_64", 64, 100, 64, 0) && ok;
  ok = run_hcmix_case("hcmix_128", 128, 129, 96, 0) && ok;
  ok = run_hcmix_case("hcmix_pad", 128, 300, 64, 32) && ok;
  ok = run_hcmix_case("hcmix_320", 128, 100, 320, 0) && ok;
  ok = run_small_case("tiny", 1, 1, 32) && ok;
  ok = run_small_case("odd", 17, 23, 64) && ok;
  ok = run_small_case("ssm_ab", 64, 128, 256) && ok;
  ok = run_small_case("router", 257, 77, 256) && ok;
  ok = run_small_case("ssm_wide", 64, 256, 256) && ok;
  ok = run_small_case("router_many", 257, 1024, 256) && ok;
  ok = run_small_case("router_few", 257, 256, 256) && ok;
  ok = check_choice(argv[1], 64, 256, 256,
                    "f16gemm_wmma_tile_m32_tile_n32_bk1.hsaco") && ok;
  ok = check_choice(argv[1], 257, 2048, 2048,
                    "f16gemm_wmma_tile_m64_tile_n64_bk2.hsaco") && ok;
  ok = check_choice(argv[1], 257, 256, 2048,
                    "f16gemm_wmma_tile_m128_tile_n64_bk2.hsaco") && ok;
  ok = check_choice(argv[1], 64, 64, 2048, "f16gemm_wmma.hsaco") && ok;
  ok = check_choice(argv[1], 64, 256, 128, "f16gemm_wmma.hsaco") && ok;
  return ok ? 0 : 1;
}
