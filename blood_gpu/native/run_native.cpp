// Runs the native gfx1151 builds of the lane-mapped Blood kernels
// (simd8.hsaco: Y = k_rms8(x, w), M = k_absmax8(x); escape8.hsaco:
// Y = k_escape8(cx = x, cy = w)) through HIP's module API, and checks every
// output bit for bit against an independent C reference written from the
// Blood source (IEEE ops in Blood's order; built with -ffp-contract=off).
// usage: run_native simd8.hsaco|escape8.hsaco norm|escape [n]
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static void Ok(hipError_t e, const char* what) {
  if (e != hipSuccess) { std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e)); std::exit(2); }
}
static uint32_t Bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static void Rms8(const float* x, const float* w, float* y) {
  float ss = x[0] * x[0];
  for (int i = 1; i < 8; ++i) ss = ss + x[i] * x[i];
  const float r = ss * 0.125f + 0.000001f;
  const float inv = 1.0f / std::sqrt(r);
  for (int i = 0; i < 8; ++i) y[i] = (x[i] * inv) * w[i];
}
static float Absmax8(const float* x) {
  float m = std::fabs(x[0]);
  for (int i = 1; i < 8; ++i) { const float a = std::fabs(x[i]); m = a > m ? a : m; }
  return m;
}
static void Escape8(const float* cx, const float* cy, float* out) {
  float x[8] = {}, y[8] = {}, c[8] = {};
  for (int it = 0; it < 1000; ++it) {
    bool inside[8], any = false;
    float x2[8], y2[8];
    for (int i = 0; i < 8; ++i) { x2[i] = x[i] * x[i]; y2[i] = y[i] * y[i]; inside[i] = x2[i] + y2[i] <= 4.0f; any |= inside[i]; }
    if (!any) break;
    for (int i = 0; i < 8; ++i) {
      if (inside[i]) c[i] = c[i] + 1.0f;
      const float xy = x[i] * y[i];
      x[i] = (x2[i] - y2[i]) + cx[i];
      y[i] = (xy + xy) + cy[i];
    }
  }
  std::memcpy(out, c, sizeof c);
}

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  const bool escape = std::strcmp(argv[2], "escape") == 0;
  const size_t n = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : (escape ? 1u << 20 : 1u << 20);
  std::vector<float> x(n), w(n), y(n), m(n / 8);
  uint64_t s = 0x51D8;
  const size_t side = 1024;
  for (size_t i = 0; i < n; ++i) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    if (escape) {
      x[i] = -2.0f + float(i % side) * (2.5f / side);
      w[i] = -1.25f + float(i / side) * (2.5f / side);
    } else {
      const double sc = (i / 8) % 97 == 0 ? 0.0 : (s & 31) == 0 ? 1e6 : (s & 31) == 1 ? 1e-6 : 1.0;
      x[i] = float(((s >> 11) / 9007199254740992.0 * 8.0 - 4.0) * sc);
      w[i] = float(((s >> 3) & 0xFFFFF) / 1048576.0 * 2.0 - 1.0);
    }
  }
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, argv[1]), "module load");
  Ok(hipModuleGetFunction(&fn, mod, "blood_simd8"), "get function");
  float *dx, *dw, *dy, *dm;
  Ok(hipMalloc(&dx, n * 4), "malloc"); Ok(hipMalloc(&dw, n * 4), "malloc");
  Ok(hipMalloc(&dy, n * 4), "malloc"); Ok(hipMalloc(&dm, n / 8 * 4), "malloc");
  Ok(hipMemcpy(dx, x.data(), n * 4, hipMemcpyHostToDevice), "h2d");
  Ok(hipMemcpy(dw, w.data(), n * 4, hipMemcpyHostToDevice), "h2d");
  struct { float *x, *w, *y, *m; } args{dx, dw, dy, dm};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  hipEvent_t a, b; Ok(hipEventCreate(&a), "event"); Ok(hipEventCreate(&b), "event");
  Ok(hipEventRecord(a), "record");
  Ok(hipModuleLaunchKernel(fn, unsigned(n / 64), 1, 1, 64, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(b), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, a, b), "elapsed");
  Ok(hipMemcpy(y.data(), dy, n * 4, hipMemcpyDeviceToHost), "d2h");
  Ok(hipMemcpy(m.data(), dm, n / 8 * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad_y = 0, bad_m = 0;
  for (size_t g = 0; g < n / 8; ++g) {
    float want[8];
    if (escape) Escape8(&x[g * 8], &w[g * 8], want); else Rms8(&x[g * 8], &w[g * 8], want);
    for (int i = 0; i < 8; ++i) bad_y += Bits(want[i]) != Bits(y[g * 8 + i]);
    if (!escape) bad_m += Bits(Absmax8(&x[g * 8])) != Bits(m[g]);
  }
  std::printf("native gfx1151 %s: n=%zu Y mismatches=%zu M mismatches=%zu ms=%.3f %s\n", argv[2], n, bad_y, bad_m, ms,
              bad_y == 0 && bad_m == 0 ? "PASS" : "FAIL");
  return bad_y || bad_m;
}
