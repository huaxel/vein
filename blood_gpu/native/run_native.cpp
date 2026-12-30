// Runs the native gfx1151 builds of the lane-mapped Blood kernels
// (simd8.hsaco: Y = k_rms8(x, w), M = k_absmax8(x); escape8.hsaco:
// Y = k_escape8(cx = x, cy = w)) through HIP's module API, and checks every
// output bit for bit against an independent C reference written from the
// Blood source (IEEE ops in Blood's order; built with -ffp-contract=off).
// usage: run_native simd8.hsaco|escape8.hsaco norm|escape [n]
//        run_native blocksum.hsaco blocksum [n]   (or blocksum_wave.hsaco wave [n])
//        run_native i8gemm.hsaco gemm [m n k]
//        run_native f32sum.hsaco f32sum [n]
//        run_native f32gemm.hsaco f32gemm [m n k]
//        run_native rmsnorm.hsaco rmsnorm [rows]
//        run_native bf16gemm_wmma.hsaco wmma [m n k]
//        run_native i8gemm_wmma.hsaco i8wmma [m n k]
//        run_native q8gemm_wmma.hsaco q8wmma [m n k]
//        run_native q4kgemm_wmma.hsaco q4kwmma [m n k]
//        run_native q6kgemm_wmma.hsaco q6kwmma [m n k]
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void Ok(hipError_t e, const char* what) {
  if (e != hipSuccess) { std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e)); std::exit(2); }
}
static uint32_t Bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static uint16_t ToBf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t(u >> 16); }
static float FromBf16(uint16_t h) { uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint16_t ToF16(float f) { _Float16 h = f; uint16_t u; std::memcpy(&u, &h, 2); return u; }
static float FromF16(uint16_t h) { _Float16 f; std::memcpy(&f, &h, 2); return float(f); }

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

// Runs the gfx1151 build of the cooperative Blood kernel k_blocksum / k_blocksum_wave
// (blocksum*.hsaco): args (u32* x, u32* out, i32 n), 256 threads per workgroup.
// out[block] must equal the exact CPU sum of that block's 256 inputs.
static int RunBlocksum(const char* module, const char* symbol, size_t n) {
  if (n == 0) { std::fprintf(stderr, "blocksum: n must be > 0\n"); return 2; }
  const size_t blocks = (n + 255) / 256;
  std::vector<uint32_t> x(n), out(blocks);
  uint64_t s = 0xB10C5;
  for (size_t i = 0; i < n; ++i) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    x[i] = uint32_t(s >> 40);  // < 2^24: a 256-element block sum stays below 2^32
  }
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, symbol), "get function");
  uint32_t *dx, *dout;
  Ok(hipMalloc(&dx, n * 4), "malloc"); Ok(hipMalloc(&dout, blocks * 4), "malloc");
  Ok(hipMemcpy(dx, x.data(), n * 4, hipMemcpyHostToDevice), "h2d");
  struct { uint32_t* x; uint32_t* out; int32_t n; } args{dx, dout, int32_t(n)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  hipEvent_t a, b; Ok(hipEventCreate(&a), "event"); Ok(hipEventCreate(&b), "event");
  Ok(hipEventRecord(a), "record");
  Ok(hipModuleLaunchKernel(fn, unsigned(blocks), 1, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(b), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, a, b), "elapsed");
  Ok(hipMemcpy(out.data(), dout, blocks * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  for (size_t blk = 0; blk < blocks; ++blk) {
    uint32_t want = 0;
    const size_t end = std::min(n, (blk + 1) * 256);
    for (size_t i = blk * 256; i < end; ++i) want += x[i];
    bad += out[blk] != want;
  }
  std::printf("native gfx1151 %s: n=%zu blocks=%zu bad=%zu ms=%.3f %s\n", symbol, n, blocks, bad, ms,
              bad == 0 ? "PASS" : "FAIL");
  return bad != 0;
}

// Runs the gfx1151 build of the tiled INT8 GEMM kernel k_i8gemm_kernel (i8gemm.hsaco):
// args (u8* a, u8* w, i32* y, i32 m, i32 n, i32 k), grid (ceil(n/16), ceil(m/16)),
// 256 threads. Every y[m,n] is checked exactly against the CPU int32 dot product.
static int RunGemm(const char* module, size_t m, size_t n, size_t k) {
  if (m == 0 || n == 0 || k == 0) { std::fprintf(stderr, "gemm: m, n, k must be > 0\n"); return 2; }
  std::vector<int8_t> a(m * k), w(n * k);
  std::vector<int32_t> y(m * n);
  uint64_t s = 0x1A8E5;
  auto next_byte = [&]() {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return int8_t(s & 0xFF);
  };
  for (auto& v : a) v = next_byte();
  for (auto& v : w) v = next_byte();
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, "k_i8gemm_kernel"), "get function");
  int8_t *da, *dw; int32_t* dy;
  Ok(hipMalloc(&da, m * k), "malloc"); Ok(hipMalloc(&dw, n * k), "malloc");
  Ok(hipMalloc(&dy, m * n * 4), "malloc");
  Ok(hipMemcpy(da, a.data(), m * k, hipMemcpyHostToDevice), "h2d");
  Ok(hipMemcpy(dw, w.data(), n * k, hipMemcpyHostToDevice), "h2d");
  struct { int8_t* a; int8_t* w; int32_t* y; int32_t m; int32_t n; int32_t k; } args{
      da, dw, dy, int32_t(m), int32_t(n), int32_t(k)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, unsigned((n + 15) / 16), unsigned((m + 15) / 16), 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  Ok(hipMemcpy(y.data(), dy, m * n * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  for (size_t row = 0; row < m; ++row)
    for (size_t col = 0; col < n; ++col) {
      int32_t want = 0;
      for (size_t t = 0; t < k; ++t) want += int32_t(a[row * k + t]) * int32_t(w[col * k + t]);
      bad += y[row * n + col] != want;
    }
  std::printf("native gfx1151 k_i8gemm_kernel: m=%zu n=%zu k=%zu bad=%zu ms=%.3f %s\n", m, n, k, bad, ms,
              bad == 0 ? "PASS" : "FAIL");
  return bad != 0;
}

// Runs the gfx1151 build of the deterministic f32 reduction kernel k_f32sum_kernel
// (f32sum.hsaco): args (float* x, float* out, i32 n), 256 threads per workgroup.
// out[b] must match the host tree sum (stride 128..1) bit for bit.
static int RunF32Sum(const char* module, size_t n) {
  if (n == 0) { std::fprintf(stderr, "f32sum: n must be > 0\n"); return 2; }
  const size_t blocks = (n + 255) / 256;
  std::vector<float> x(n), out(blocks);
  uint64_t s = 0xF325;
  for (size_t i = 0; i < n; ++i) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    x[i] = float((s >> 11) / 9007199254740992.0 * 8.0 - 4.0);
  }
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, "k_f32sum_kernel"), "get function");
  float *dx, *dout;
  Ok(hipMalloc(&dx, n * 4), "malloc"); Ok(hipMalloc(&dout, blocks * 4), "malloc");
  Ok(hipMemcpy(dx, x.data(), n * 4, hipMemcpyHostToDevice), "h2d");
  struct { float* x; float* out; int32_t n; } args{dx, dout, int32_t(n)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, unsigned(blocks), 1, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  Ok(hipMemcpy(out.data(), dout, blocks * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  for (size_t b = 0; b < blocks; ++b) {
    float t[256];
    for (size_t k = 0; k < 256; ++k) { const size_t i = b * 256 + k; t[k] = i < n ? x[i] : 0.0f; }
    for (size_t stride = 128; stride > 0; stride /= 2)
      for (size_t j = 0; j < stride; ++j) t[j] = t[j] + t[j + stride];
    bad += Bits(t[0]) != Bits(out[b]);
  }
  std::printf("native gfx1151 k_f32sum_kernel: n=%zu blocks=%zu bad=%zu ms=%.3f %s\n", n, blocks, bad, ms,
              bad == 0 ? "PASS" : "FAIL");
  return bad != 0;
}

// Runs the gfx1151 build of the tiled f32 GEMM kernel k_f32gemm_kernel (f32gemm.hsaco):
// args (float* a, float* w, float* y, i32 m, i32 n, i32 k), grid (ceil(n/16), ceil(m/16)),
// 256 threads. Every y[m,n] is checked bit for bit against the CPU ascending-k sum.
static int RunF32Gemm(const char* module, size_t m, size_t n, size_t k) {
  if (m == 0 || n == 0 || k == 0) { std::fprintf(stderr, "f32gemm: m, n, k must be > 0\n"); return 2; }
  std::vector<float> a(m * k), w(n * k), y(m * n);
  uint64_t s = 0xF86E1;
  auto next_f = [&]() {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return float((s >> 11) / 9007199254740992.0 * 4.0 - 2.0);
  };
  for (auto& v : a) v = next_f();
  for (auto& v : w) v = next_f();
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, "k_f32gemm_kernel"), "get function");
  float *da, *dw, *dy;
  Ok(hipMalloc(&da, m * k * 4), "malloc"); Ok(hipMalloc(&dw, n * k * 4), "malloc");
  Ok(hipMalloc(&dy, m * n * 4), "malloc");
  Ok(hipMemcpy(da, a.data(), m * k * 4, hipMemcpyHostToDevice), "h2d");
  Ok(hipMemcpy(dw, w.data(), n * k * 4, hipMemcpyHostToDevice), "h2d");
  struct { float* a; float* w; float* y; int32_t m; int32_t n; int32_t k; } args{
      da, dw, dy, int32_t(m), int32_t(n), int32_t(k)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, unsigned((n + 15) / 16), unsigned((m + 15) / 16), 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  Ok(hipMemcpy(y.data(), dy, m * n * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  for (size_t row = 0; row < m; ++row)
    for (size_t col = 0; col < n; ++col) {
      float want = 0.0f;
      for (size_t t = 0; t < k; ++t) want = want + a[row * k + t] * w[col * k + t];
      bad += Bits(want) != Bits(y[row * n + col]);
    }
  std::printf("native gfx1151 k_f32gemm_kernel: m=%zu n=%zu k=%zu bad=%zu ms=%.3f %s\n", m, n, k, bad, ms,
              bad == 0 ? "PASS" : "FAIL");
  return bad != 0;
}

// Runs the gfx1151 build of the BF16 WMMA GEMM kernel k_bf16gemm_wmma_kernel
// (bf16gemm_wmma.hsaco): args (uint16_t* a, uint16_t* b, float* y, i32 m, i32 n, i32 k),
// grid (ceil(m/32), ceil(n/32)), 32 threads. k must be a multiple of 16. Inputs are exact
// nonnegative small-integer BF16 values (0..3) so both CPU and matrix-unit sums are exact;
// every y[m,n] is checked bit for bit against the CPU ascending-k dot product.
static int RunBf16WmmaGemm(const char* module, size_t m, size_t n, size_t k) {
  if (m == 0 || n == 0 || k == 0) { std::fprintf(stderr, "wmma: m, n, k must be > 0\n"); return 2; }
  if (k % 16 != 0) { std::fprintf(stderr, "wmma: k must be a multiple of 16\n"); return 2; }
  std::vector<uint16_t> a(m * k), b(n * k);
  std::vector<float> y(m * n);
  uint64_t s = 0xBF16A5;
  auto next_bf16 = [&]() {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return ToBf16(float((s >> 8) % 4));
  };
  for (auto& v : a) v = next_bf16();
  for (auto& v : b) v = next_bf16();
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, "k_bf16gemm_wmma_kernel"), "get function");
  uint16_t *da, *db; float* dy;
  Ok(hipMalloc(&da, m * k * 2), "malloc"); Ok(hipMalloc(&db, n * k * 2), "malloc");
  Ok(hipMalloc(&dy, m * n * 4), "malloc");
  Ok(hipMemcpy(da, a.data(), m * k * 2, hipMemcpyHostToDevice), "h2d");
  Ok(hipMemcpy(db, b.data(), n * k * 2, hipMemcpyHostToDevice), "h2d");
  struct { uint16_t* a; uint16_t* b; float* y; int32_t m; int32_t n; int32_t k; } args{
      da, db, dy, int32_t(m), int32_t(n), int32_t(k)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, unsigned((m + 31) / 32), unsigned((n + 31) / 32), 1, 32, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  Ok(hipMemcpy(y.data(), dy, m * n * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  for (size_t row = 0; row < m; ++row)
    for (size_t col = 0; col < n; ++col) {
      float want = 0.0f;
      for (size_t t = 0; t < k; ++t)
        want = want + FromBf16(a[row * k + t]) * FromBf16(b[col * k + t]);
      if (Bits(y[row * n + col]) != Bits(want)) ++bad;
    }
  std::printf("native gfx1151 k_bf16gemm_wmma_kernel: m=%zu n=%zu k=%zu bad=%zu ms=%.3f %s\n",
              m, n, k, bad, ms, bad == 0 ? "PASS" : "FAIL");
  Ok(hipModuleUnload(mod), "unload");
  return bad != 0;
}

// Runs the gfx1151 build of the INT8 WMMA GEMM kernel k_i8gemm_wmma_kernel
// (i8gemm_wmma.hsaco): args (int8_t* a, int8_t* b, int32_t* y, i32 m, i32 n, i32 k),
// grid (ceil(m/32), ceil(n/32)), 32 threads. k must be a multiple of 16. Full-range
// signed int8 inputs; every y[m,n] is checked exactly against the CPU int32 dot product.
static int RunI8WmmaGemm(const char* module, size_t m, size_t n, size_t k) {
  if (k % 16 != 0) { std::fprintf(stderr, "i8wmma: k must be a multiple of 16\n"); return 2; }
  std::vector<int8_t> a(m * k), b(n * k);
  std::vector<int32_t> y(m * n);
  uint64_t s = 0x18A55;
  auto next_byte = [&]() {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return int8_t(s & 0xFF);
  };
  for (auto& v : a) v = next_byte();
  for (auto& v : b) v = next_byte();
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, "k_i8gemm_wmma_kernel"), "get function");
  int8_t *da, *db; int32_t* dy;
  Ok(hipMalloc(&da, m * k), "malloc"); Ok(hipMalloc(&db, n * k), "malloc");
  Ok(hipMalloc(&dy, m * n * 4), "malloc");
  Ok(hipMemcpy(da, a.data(), m * k, hipMemcpyHostToDevice), "h2d");
  Ok(hipMemcpy(db, b.data(), n * k, hipMemcpyHostToDevice), "h2d");
  struct { int8_t* a; int8_t* b; int32_t* y; int32_t m; int32_t n; int32_t k; } args{
      da, db, dy, int32_t(m), int32_t(n), int32_t(k)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, unsigned((m + 31) / 32), unsigned((n + 31) / 32), 1, 32, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  Ok(hipMemcpy(y.data(), dy, m * n * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  for (size_t row = 0; row < m; ++row)
    for (size_t col = 0; col < n; ++col) {
      int32_t want = 0;
      for (size_t t = 0; t < k; ++t)
        want += int32_t(a[row * k + t]) * int32_t(b[col * k + t]);
      if (y[row * n + col] != want) ++bad;
    }
  std::printf("native gfx1151 k_i8gemm_wmma_kernel: m=%zu n=%zu k=%zu bad=%zu ms=%.3f %s\n",
              m, n, k, bad, ms, bad == 0 ? "PASS" : "FAIL");
  Ok(hipModuleUnload(mod), "unload");
  return bad != 0;
}

// Runs the gfx1151 build of the fused Q8_0xQ8_0 WMMA kernel k_q8gemm_wmma_kernel
// (q8gemm_wmma.hsaco): args (uint8_t* a, uint8_t* b, float* y, i32 m, i32 n, i32 k),
// grid (ceil(m/32), ceil(n/32)), 32 threads. Inputs are ggml block_q8_0 rows (34 bytes per
// 32 values: f16 scale + 32 i8 codes); k must be a multiple of 32. Every f32 output is
// checked bit for bit against the CPU reference in ascending block order.
static int RunQ8WmmaGemm(const char* module, size_t m, size_t n, size_t k) {
  if (k % 32 != 0) { std::fprintf(stderr, "q8wmma: k must be a multiple of 32\n"); return 2; }
  const size_t blocks = k / 32;
  const size_t row_bytes = blocks * 34;
  std::vector<uint8_t> a(m * row_bytes), b(n * row_bytes);
  std::vector<float> y(m * n);
  auto fill = [&](std::vector<uint8_t>& mat, size_t rows, uint64_t& s) {
    for (size_t r = 0; r < rows; ++r) {
      for (size_t blk = 0; blk < blocks; ++blk) {
        uint8_t* p = &mat[r * row_bytes + blk * 34];
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        float d = 0.015625f * (1.0f + float(s & 4095) / 4096.0f);
        if (s & 0x10000u) d = -d;
        const uint16_t sc = ToF16(d);
        p[0] = uint8_t(sc & 0xFF); p[1] = uint8_t(sc >> 8);
        for (size_t j = 0; j < 32; ++j) {
          s ^= s << 13; s ^= s >> 7; s ^= s << 17;
          p[2 + j] = uint8_t(s & 0xFF);
        }
      }
    }
  };
  uint64_t s = 0x08A5A;
  fill(a, m, s); fill(b, n, s);
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, "k_q8gemm_wmma_kernel"), "get function");
  uint8_t *da, *db; float* dy;
  Ok(hipMalloc(&da, m * row_bytes), "malloc"); Ok(hipMalloc(&db, n * row_bytes), "malloc");
  Ok(hipMalloc(&dy, m * n * 4), "malloc");
  Ok(hipMemcpy(da, a.data(), m * row_bytes, hipMemcpyHostToDevice), "h2d");
  Ok(hipMemcpy(db, b.data(), n * row_bytes, hipMemcpyHostToDevice), "h2d");
  struct { uint8_t* a; uint8_t* b; float* y; int32_t m; int32_t n; int32_t k; } args{
      da, db, dy, int32_t(m), int32_t(n), int32_t(k)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, unsigned((m + 31) / 32), unsigned((n + 31) / 32), 1, 32, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  Ok(hipMemcpy(y.data(), dy, m * n * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  for (size_t row = 0; row < m; ++row)
    for (size_t col = 0; col < n; ++col) {
      float want = 0.0f;
      for (size_t blk = 0; blk < blocks; ++blk) {
        const uint8_t* pa = &a[row * row_bytes + blk * 34];
        const uint8_t* pb = &b[col * row_bytes + blk * 34];
        uint16_t ha = uint16_t(pa[0]) | (uint16_t(pa[1]) << 8);
        uint16_t hb = uint16_t(pb[0]) | (uint16_t(pb[1]) << 8);
        int32_t dot = 0;
        for (size_t j = 0; j < 32; ++j)
          dot += int32_t(int8_t(pa[2 + j])) * int32_t(int8_t(pb[2 + j]));
        const float s = FromF16(ha) * FromF16(hb);
        want = want + s * float(dot);
      }
      if (Bits(y[row * n + col]) != Bits(want)) ++bad;
    }
  std::printf("native gfx1151 k_q8gemm_wmma_kernel: m=%zu n=%zu k=%zu bad=%zu ms=%.3f %s\n",
              m, n, k, bad, ms, bad == 0 ? "PASS" : "FAIL");
  Ok(hipModuleUnload(mod), "unload");
  return bad != 0;
}

// Runs k_q8q8gemm_wmma_kernel (q8q8gemm_wmma.hsaco): args (uint8_t* a, uint8_t* b,
// float* y, i32 m, i32 n, i32 k), grid (ceil(m/256), ceil(n/64)), 256 threads.
// Inputs are ggml block_q8_0 rows (34 bytes per 32 values); every f32 output is
// checked against the CPU ascending-block reference.
static int RunQ8Q8WgGemm(const char* module, size_t m, size_t n, size_t k, int reps) {
  if (k % 32 != 0) { std::fprintf(stderr, "q8q8wmma: k must be a multiple of 32\n"); return 2; }
  const size_t blocks = k / 32;
  const size_t row_bytes = blocks * 34;
  std::vector<uint8_t> a(m * row_bytes), b(n * row_bytes);
  std::vector<float> y(m * n);
  auto fill = [&](std::vector<uint8_t>& mat, size_t rows, uint64_t& s) {
    for (size_t r = 0; r < rows; ++r) {
      for (size_t blk = 0; blk < blocks; ++blk) {
        uint8_t* p = &mat[r * row_bytes + blk * 34];
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        float d = 0.015625f * (1.0f + float(s & 4095) / 4096.0f);
        if (s & 0x10000u) d = -d;
        const uint16_t sc = ToF16(d);
        p[0] = uint8_t(sc & 0xFF); p[1] = uint8_t(sc >> 8);
        for (size_t j = 0; j < 32; ++j) {
          s ^= s << 13; s ^= s >> 7; s ^= s << 17;
          p[2 + j] = uint8_t(s & 0xFF);
        }
      }
    }
  };
  uint64_t s = 0x08A5A;
  fill(a, m, s); fill(b, n, s);
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, "k_q8q8gemm_wmma_kernel"), "get function");
  uint8_t *da, *db; float* dy;
  Ok(hipMalloc(&da, m * row_bytes ? m * row_bytes : 16), "malloc");
  Ok(hipMalloc(&db, n * row_bytes ? n * row_bytes : 16), "malloc");
  Ok(hipMalloc(&dy, m * n * 4 ? m * n * 4 : 16), "malloc");
  if (m * row_bytes) Ok(hipMemcpy(da, a.data(), m * row_bytes, hipMemcpyHostToDevice), "h2d");
  if (n * row_bytes) Ok(hipMemcpy(db, b.data(), n * row_bytes, hipMemcpyHostToDevice), "h2d");
  struct { uint8_t* a; uint8_t* b; float* y; int32_t m; int32_t n; int32_t k; } args{
      da, db, dy, int32_t(m), int32_t(n), int32_t(k)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  const unsigned gx = unsigned((m + 255) / 256);
  const unsigned gy = unsigned((n + 63) / 64);
  if (reps > 0) {
    for (int w = 0; w < 5; ++w)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "warmup");
    Ok(hipDeviceSynchronize(), "sync");
    hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
    Ok(hipEventRecord(e0), "record");
    for (int r = 0; r < reps; ++r)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "bench");
    Ok(hipEventRecord(e1), "record");
    Ok(hipDeviceSynchronize(), "sync");
    float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
    const double per_ms = double(ms) / double(reps);
    const double tf = (2.0 * double(m) * double(n) * double(k)) / (per_ms * 1e9);
    std::printf("q8q8_wmma m=%zu n=%zu k=%zu grid=%ux%u reps=%d per_ms=%.4f TF=%.2f\n",
                m, n, k, gx, gy, reps, per_ms, tf);
    Ok(hipModuleUnload(mod), "unload");
    return 0;
  }
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  if (m * n) Ok(hipMemcpy(y.data(), dy, m * n * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  for (size_t row = 0; row < m; ++row)
    for (size_t col = 0; col < n; ++col) {
      float want = 0.0f;
      for (size_t blk = 0; blk < blocks; ++blk) {
        const uint8_t* pa = &a[row * row_bytes + blk * 34];
        const uint8_t* pb = &b[col * row_bytes + blk * 34];
        uint16_t ha = uint16_t(pa[0]) | (uint16_t(pa[1]) << 8);
        uint16_t hb = uint16_t(pb[0]) | (uint16_t(pb[1]) << 8);
        int32_t dot = 0;
        for (size_t j = 0; j < 32; ++j)
          dot += int32_t(int8_t(pa[2 + j])) * int32_t(int8_t(pb[2 + j]));
        const float sc = FromF16(ha) * FromF16(hb);
        want = want + sc * float(dot);
      }
      if (Bits(y[row * n + col]) != Bits(want)) ++bad;
    }
  std::printf("native gfx1151 k_q8q8gemm_wmma_kernel: m=%zu n=%zu k=%zu bad=%zu ms=%.3f %s\n",
              m, n, k, bad, ms, bad == 0 ? "PASS" : "FAIL");
  Ok(hipModuleUnload(mod), "unload");
  return bad != 0;
}

// Runs k_w8a8gemm_wmma_kernel (w8a8gemm_wmma.hsaco): args (uint8_t* w,
// uint8_t* x_tiled, float* y, i32 m, i32 n, i32 k). `w` is row-major Q8_0
// weights [m][k] and `x_tiled` is Gufo's 16-token tiled Q8 layout
// (576 bytes per tile per K32 block: 256 low-code bytes, 256 high-code bytes,
// 16 f32 block scales). y is token-major [n][m]. Checked against a
// float reference with the same block order ((dx * dot) * da + acc).
static int RunW8A8TiledGemm(const char* module, size_t m, size_t n, size_t k, int reps) {
  if (k % 32 != 0 || k == 0) { std::fprintf(stderr, "w8a8wmma: k must be a positive multiple of 32\n"); return 2; }
  const size_t blocks = k / 32;
  const size_t wrow = blocks * 34;
  const size_t tiles = (n + 15) / 16;
  const size_t xbytes = tiles * blocks * 576;
  std::vector<uint8_t> w(m * wrow), xt(xbytes, 0);
  std::vector<float> y(n * m);
  uint64_t s = 0x08A5A123ULL;
  auto rnd = [](uint64_t& st) {
    st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st;
  };
  for (size_t r = 0; r < m; ++r) {
    for (size_t b = 0; b < blocks; ++b) {
      uint8_t* p = &w[r * wrow + b * 34];
      float d = 0.015625f * (1.0f + float(rnd(s) & 4095) / 4096.0f);
      if (rnd(s) & 0x10000u) d = -d;
      const uint16_t sc = ToF16(d);
      p[0] = uint8_t(sc & 0xFF); p[1] = uint8_t(sc >> 8);
      for (size_t j = 0; j < 32; ++j) p[2 + j] = uint8_t(rnd(s) & 0xFF);
    }
  }
  for (size_t t = 0; t < n; ++t) {
    const size_t tt = t / 16, tl = t % 16;
    for (size_t b = 0; b < blocks; ++b) {
      uint8_t* tile = &xt[((tt * blocks + b) * 576)];
      int8_t q[32];
      for (size_t j = 0; j < 32; ++j) q[j] = int8_t(rnd(s) & 0xFF);
      for (size_t j = 0; j < 16; ++j) tile[tl * 16 + j] = uint8_t(q[j]);
      for (size_t j = 0; j < 16; ++j) tile[256 + tl * 16 + j] = uint8_t(q[16 + j]);
      float d = 0.0078125f * (1.0f + float(rnd(s) & 1023) / 1024.0f);
      std::memcpy(tile + 512 + tl * 4, &d, 4);
    }
  }
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, "k_w8a8gemm_wmma_kernel"), "get function");
  uint8_t *dw, *dx; float* dy;
  Ok(hipMalloc(&dw, w.size() ? w.size() : 16), "malloc");
  Ok(hipMalloc(&dx, xbytes ? xbytes : 16), "malloc");
  Ok(hipMalloc(&dy, n * m * 4 ? n * m * 4 : 16), "malloc");
  if (!w.empty()) Ok(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice), "h2d");
  if (xbytes) Ok(hipMemcpy(dx, xt.data(), xbytes, hipMemcpyHostToDevice), "h2d");
  struct { uint8_t* a; uint8_t* b; float* y; int32_t m; int32_t n; int32_t k; } args{
      dw, dx, dy, int32_t(m), int32_t(n), int32_t(k)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  const unsigned gx = unsigned((m + 127) / 128);
  const unsigned gy = unsigned((n + 127) / 128);
  if (reps > 0) {
    for (int wrm = 0; wrm < 5; ++wrm)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "warmup");
    Ok(hipDeviceSynchronize(), "sync");
    hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
    Ok(hipEventRecord(e0), "record");
    for (int r = 0; r < reps; ++r)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "bench");
    Ok(hipEventRecord(e1), "record");
    Ok(hipDeviceSynchronize(), "sync");
    float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
    const double per_ms = double(ms) / double(reps);
    const double tf = (2.0 * double(m) * double(n) * double(k)) / (per_ms * 1e9);
    std::printf("w8a8_wmma m=%zu n=%zu k=%zu grid=%ux%u reps=%d per_ms=%.4f TF=%.2f\n",
                m, n, k, gx, gy, reps, per_ms, tf);
    Ok(hipModuleUnload(mod), "unload");
    return 0;
  }
  Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipDeviceSynchronize(), "sync");
  if (!y.empty()) Ok(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  double max_err = 0.0;
  for (size_t t = 0; t < n; ++t) {
    const size_t tt = t / 16, tl = t % 16;
    for (size_t r = 0; r < m; ++r) {
      float want = 0.0f;
      for (size_t b = 0; b < blocks; ++b) {
        const uint8_t* wp = &w[r * wrow + b * 34];
        const uint16_t ha = uint16_t(wp[0]) | (uint16_t(wp[1]) << 8);
        const uint8_t* tile = &xt[((tt * blocks + b) * 576)];
        int32_t dot = 0;
        for (size_t j = 0; j < 16; ++j) {
          dot += int32_t(int8_t(wp[2 + j])) * int32_t(int8_t(tile[tl * 16 + j]));
          dot += int32_t(int8_t(wp[2 + 16 + j])) * int32_t(int8_t(tile[256 + tl * 16 + j]));
        }
        float dx = 0.0f; std::memcpy(&dx, tile + 512 + tl * 4, 4);
        const float dxs = dx * float(dot);
        const float da = FromF16(ha);
        want = std::fma(dxs, da, want);
      }
      const float got = y[t * m + r];
      const double err = std::fabs(double(got) - double(want));
      if (err > max_err) max_err = err;
      if (Bits(got) != Bits(want)) ++bad;
    }
  }
  std::printf("native gfx1151 k_w8a8gemm_wmma_kernel: m=%zu n=%zu k=%zu bad=%zu max_err=%.3g %s\n",
              m, n, k, bad, max_err, bad == 0 ? "PASS" : "FAIL");
  Ok(hipModuleUnload(mod), "unload");
  return bad != 0;
}


// Runs k_w8a8_hcdown_wmma_kernel (w8a8_hcdown_wmma.hsaco): args (uint8_t* w,
// uint8_t* x_tiled, __half* y, i32 m, i32 n, i32 k). `w` is row-major Q8_0
// weights [m][k], `x_tiled` is Gufo's 16-token tiled Q8 layout, and y is
// token-major F16 [n][m] = half(Silu(0.25 * acc)). Checked against a CPU
// reference with the same block accumulation order (tolerance for F16 output).
static int RunW8A8HcDownGemm(const char* module, size_t m, size_t n, size_t k, int reps) {
  if (k % 32 != 0 || k == 0) { std::fprintf(stderr, "w8a8hcdown: k must be a positive multiple of 32\n"); return 2; }
  const size_t blocks = k / 32;
  const size_t wrow = blocks * 34;
  const size_t tiles = (n + 15) / 16;
  const size_t xbytes = tiles * blocks * 576;
  std::vector<uint8_t> w(m * wrow), xt(xbytes, 0);
  std::vector<uint16_t> y(n * m);
  uint64_t s = 0x08A5A123ULL;
  auto rnd = [](uint64_t& st) {
    st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st;
  };
  for (size_t r = 0; r < m; ++r) {
    for (size_t b = 0; b < blocks; ++b) {
      uint8_t* p = &w[r * wrow + b * 34];
      float d = 0.015625f * (1.0f + float(rnd(s) & 4095) / 4096.0f);
      if (rnd(s) & 0x10000u) d = -d;
      const uint16_t sc = ToF16(d);
      p[0] = uint8_t(sc & 0xFF); p[1] = uint8_t(sc >> 8);
      for (size_t j = 0; j < 32; ++j) p[2 + j] = uint8_t(rnd(s) & 0xFF);
    }
  }
  for (size_t t = 0; t < n; ++t) {
    const size_t tt = t / 16, tl = t % 16;
    for (size_t b = 0; b < blocks; ++b) {
      uint8_t* tile = &xt[((tt * blocks + b) * 576)];
      int8_t q[32];
      for (size_t j = 0; j < 32; ++j) q[j] = int8_t(rnd(s) & 0xFF);
      for (size_t j = 0; j < 16; ++j) tile[tl * 16 + j] = uint8_t(q[j]);
      for (size_t j = 0; j < 16; ++j) tile[256 + tl * 16 + j] = uint8_t(q[16 + j]);
      float d = 0.0078125f * (1.0f + float(rnd(s) & 1023) / 1024.0f);
      std::memcpy(tile + 512 + tl * 4, &d, 4);
    }
  }
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, "k_w8a8_hcdown_wmma_kernel"), "get function");
  uint8_t *dw, *dx; uint16_t* dy;
  Ok(hipMalloc(&dw, w.size() ? w.size() : 16), "malloc");
  Ok(hipMalloc(&dx, xbytes ? xbytes : 16), "malloc");
  Ok(hipMalloc(&dy, n * m * 2 ? n * m * 2 : 16), "malloc");
  if (!w.empty()) Ok(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice), "h2d");
  if (xbytes) Ok(hipMemcpy(dx, xt.data(), xbytes, hipMemcpyHostToDevice), "h2d");
  struct { uint8_t* a; uint8_t* b; uint16_t* y; int32_t m; int32_t n; int32_t k; } args{
      dw, dx, dy, int32_t(m), int32_t(n), int32_t(k)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  const unsigned gx = unsigned((n + 127) / 128);
  const unsigned gy = unsigned((m + 63) / 64);
  if (reps > 0) {
    for (int wrm = 0; wrm < 5; ++wrm)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "warmup");
    Ok(hipDeviceSynchronize(), "sync");
    hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
    Ok(hipEventRecord(e0), "record");
    for (int r = 0; r < reps; ++r)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "bench");
    Ok(hipEventRecord(e1), "record");
    Ok(hipDeviceSynchronize(), "sync");
    float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
    const double per_ms = double(ms) / double(reps);
    const double tf = (2.0 * double(m) * double(n) * double(k)) / (per_ms * 1e9);
    std::printf("w8a8_hcdown m=%zu n=%zu k=%zu grid=%ux%u reps=%d per_ms=%.4f TF=%.2f\n",
                m, n, k, gx, gy, reps, per_ms, tf);
    Ok(hipModuleUnload(mod), "unload");
    return 0;
  }
  Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipDeviceSynchronize(), "sync");
  if (!y.empty()) Ok(hipMemcpy(y.data(), dy, y.size() * 2, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  double max_err = 0.0, max_mag = 0.0;
  for (size_t t = 0; t < n; ++t) {
    const size_t tt = t / 16, tl = t % 16;
    for (size_t r = 0; r < m; ++r) {
      float acc = 0.0f;
      for (size_t b = 0; b < blocks; ++b) {
        const uint8_t* wp = &w[r * wrow + b * 34];
        const uint16_t ha = uint16_t(wp[0]) | (uint16_t(wp[1]) << 8);
        const uint8_t* tile = &xt[((tt * blocks + b) * 576)];
        int32_t dot = 0;
        for (size_t j = 0; j < 16; ++j) {
          dot += int32_t(int8_t(wp[2 + j])) * int32_t(int8_t(tile[tl * 16 + j]));
          dot += int32_t(int8_t(wp[2 + 16 + j])) * int32_t(int8_t(tile[256 + tl * 16 + j]));
        }
        float dx = 0.0f; std::memcpy(&dx, tile + 512 + tl * 4, 4);
        const float dxs = dx * float(dot);
        const float da = FromF16(ha);
        acc = std::fmaf(dxs, da, acc);
      }
      const double scaled = 0.25 * double(acc);
      const double want = scaled / (1.0 + std::exp(-scaled));
      const double mag = std::fabs(want);
      const double got = double(FromF16(y[t * m + r]));
      const double err = std::fabs(got - want);
      if (err > max_err) max_err = err;
      if (mag > max_mag) max_mag = mag;
      if (err > 2e-3 * mag + 2e-4) ++bad;
    }
  }
  std::printf("native gfx1151 k_w8a8_hcdown_wmma_kernel: m=%zu n=%zu k=%zu bad=%zu max_err=%.3g max_mag=%.3g %s\n",
              m, n, k, bad, max_err, max_mag, bad == 0 ? "PASS" : "FAIL");
  Ok(hipModuleUnload(mod), "unload");
  return bad != 0;
}

// Runs k_q6kgemm_wmma_kernel (q6kgemm_wmma.hsaco): args (uint8_t* a, uint8_t* b,
// float* y, i32 m, i32 n, i32 k), grid (ceil(m/32), ceil(n/32)), 32 threads (2x2 tile block).
// a is ggml block_q6_K rows (210 bytes per 256 values, k multiple of 256),
// b is ggml block_q8_0 rows (34 bytes per 32 values). Each f32 output is
// checked against a double-precision dequant reference.
static int RunQ6KWmmaGemm(const char* module, size_t m, size_t n, size_t k) {
  if (k % 256 != 0) { std::fprintf(stderr, "q6kwmma: k must be a multiple of 256\n"); return 2; }
  const size_t q6b = k / 256, q6row = q6b * 210;
  const size_t q8b = k / 32, q8row = q8b * 34;
  std::vector<uint8_t> a(m * q6row), b(n * q8row);
  std::vector<float> y(m * n);
  auto rnd = [](uint64_t& s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
  };
  uint64_t s = 0x9E3779B9;
  for (size_t r = 0; r < m; ++r) {
    for (size_t q = 0; q < q6b; ++q) {
      uint8_t* p = &a[r * q6row + q * 210];
      for (size_t i = 0; i < 128; ++i) p[i] = uint8_t(rnd(s) & 255);
      for (size_t i = 0; i < 64; ++i) p[128 + i] = uint8_t(rnd(s) & 255);
      for (size_t i = 0; i < 16; ++i) p[192 + i] = uint8_t(rnd(s) & 255);
      rnd(s); float d = 0.00390625f * (1.0f + float(s & 63) / 64.0f);
      uint16_t hd = ToF16(d);
      p[208] = hd & 255; p[209] = hd >> 8;
    }
  }
  for (size_t r = 0; r < n; ++r) {
    for (size_t q = 0; q < q8b; ++q) {
      uint8_t* p = &b[r * q8row + q * 34];
      rnd(s); float d = 0.015625f * (1.0f + float(s & 31) / 32.0f);
      uint16_t hd = ToF16(d);
      p[0] = hd & 255; p[1] = hd >> 8;
      for (size_t i = 2; i < 34; ++i) p[i] = uint8_t(rnd(s) & 255);
    }
  }
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, "k_q6kgemm_wmma_kernel"), "get function");
  uint8_t *da, *db; float* dy;
  Ok(hipMalloc(&da, m * q6row), "malloc"); Ok(hipMalloc(&db, n * q8row), "malloc");
  Ok(hipMalloc(&dy, m * n * 4), "malloc");
  Ok(hipMemcpy(da, a.data(), m * q6row, hipMemcpyHostToDevice), "h2d");
  Ok(hipMemcpy(db, b.data(), n * q8row, hipMemcpyHostToDevice), "h2d");
  struct { uint8_t* a; uint8_t* b; float* y; int32_t m; int32_t n; int32_t k; } args{
      da, db, dy, int32_t(m), int32_t(n), int32_t(k)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, unsigned((m + 31) / 32), unsigned((n + 31) / 32), 1, 32, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  Ok(hipMemcpy(y.data(), dy, m * n * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  double max_err = 0.0, max_mag = 0.0;
  for (size_t row = 0; row < m; ++row)
    for (size_t col = 0; col < n; ++col) {
      double want = 0.0, mag = 0.0;
      for (size_t q = 0; q < q6b; ++q) {
        const uint8_t* pa = &a[row * q6row + q * 210];
        double d = FromF16(uint16_t(pa[208]) | (uint16_t(pa[209]) << 8));
        for (int g = 0; g < 16; ++g) {
          int hb = g >> 3, jj = g & 7;
          int ql_off = 64 * hb + 16 * (jj & 3);
          int qh_off = 128 + 32 * hb + 16 * (jj & 1);
          int nib_hi = (jj & 4) != 0;
          int qshift = (jj & 2) + (jj & 4);
          double sc = double(int8_t(pa[192 + g]));
          int posbase = hb * 128 + jj * 16;
          for (int l = 0; l < 16; ++l) {
            int ql = pa[ql_off + l];
            int nib = nib_hi ? (ql >> 4) : (ql & 15);
            int qh = (pa[qh_off + l] >> qshift) & 3;
            int qint = (nib | (qh << 4)) - 32;
            double wk = d * sc * qint;
            size_t kk = q * 256 + size_t(posbase + l);
            const uint8_t* pb = &b[col * q8row + (kk / 32) * 34];
            double db = FromF16(uint16_t(pb[0]) | (uint16_t(pb[1]) << 8));
            double xv = db * double(int8_t(pb[2 + (kk % 32)]));
            want += wk * xv;
            mag += wk * xv >= 0 ? wk * xv : -wk * xv;
          }
        }
      }
      const double got = double(y[row * n + col]);
      const double err = got > want ? got - want : want - got;
      if (err > max_err) max_err = err;
      if (mag > max_mag) max_mag = mag;
      if (err > 1.0e-4 * mag + 1.0e-5) ++bad;
    }
  std::printf("native gfx1151 k_q6kgemm_wmma_kernel: m=%zu n=%zu k=%zu bad=%zu max_err=%.3g max_mag=%.3g ms=%.3f %s\n",
              m, n, k, bad, max_err, max_mag, ms, bad == 0 ? "PASS" : "FAIL");
  Ok(hipModuleUnload(mod), "unload");
  return bad != 0;
}

static void Q4KScaleMin(const uint8_t* sc, int j, int& s, int& m) {
  if (j < 4) {
    s = sc[j] & 63;
    m = sc[j + 4] & 63;
  } else {
    s = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);
    m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
  }
}

// Runs k_q4kgemm_wmma_kernel (q4kgemm_wmma.hsaco): args (uint8_t* a, uint8_t* b,
// float* y, i32 m, i32 n, i32 k), grid (ceil(m/32), ceil(n/32)), 32 threads.
// a is ggml block_q4_K rows (144 bytes per 256 values, k multiple of 256),
// b is ggml block_q8_0 rows (34 bytes per 32 values). Each f32 output is checked
// against a double-precision dequant reference with a tight relative tolerance.
static int RunQ4KWmmaGemm(const char* module, size_t m, size_t n, size_t k) {
  if (k % 256 != 0) { std::fprintf(stderr, "q4kwmma: k must be a multiple of 256\n"); return 2; }
  const size_t q4b = k / 256, q4row = q4b * 144;
  const size_t q8b = k / 32, q8row = q8b * 34;
  std::vector<uint8_t> a(m * q4row), b(n * q8row);
  std::vector<float> y(m * n);
  auto rnd = [](uint64_t& s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
  };
  uint64_t s = 0x41C64E6D;
  for (size_t r = 0; r < m; ++r) {
    for (size_t q = 0; q < q4b; ++q) {
      uint8_t* p = &a[r * q4row + q * 144];
      rnd(s); float d = 0.0078125f * (1.0f + float(s & 31) / 32.0f);
      rnd(s); float dm = 0.0078125f * (1.0f + float(s & 31) / 32.0f);
      uint16_t hd = ToF16(d), hdm = ToF16(dm);
      p[0] = hd & 255; p[1] = hd >> 8; p[2] = hdm & 255; p[3] = hdm >> 8;
      for (size_t i = 4; i < 144; ++i) p[i] = uint8_t(rnd(s) & 255);
    }
  }
  for (size_t r = 0; r < n; ++r) {
    for (size_t q = 0; q < q8b; ++q) {
      uint8_t* p = &b[r * q8row + q * 34];
      rnd(s); float d = 0.015625f * (1.0f + float(s & 31) / 32.0f);
      uint16_t hd = ToF16(d);
      p[0] = hd & 255; p[1] = hd >> 8;
      for (size_t i = 2; i < 34; ++i) p[i] = uint8_t(rnd(s) & 255);
    }
  }
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, "k_q4kgemm_wmma_kernel"), "get function");
  uint8_t *da, *db; float* dy;
  Ok(hipMalloc(&da, m * q4row), "malloc"); Ok(hipMalloc(&db, n * q8row), "malloc");
  Ok(hipMalloc(&dy, m * n * 4), "malloc");
  Ok(hipMemcpy(da, a.data(), m * q4row, hipMemcpyHostToDevice), "h2d");
  Ok(hipMemcpy(db, b.data(), n * q8row, hipMemcpyHostToDevice), "h2d");
  struct { uint8_t* a; uint8_t* b; float* y; int32_t m; int32_t n; int32_t k; } args{
      da, db, dy, int32_t(m), int32_t(n), int32_t(k)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, unsigned((m + 31) / 32), unsigned((n + 31) / 32), 1, 32, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  Ok(hipMemcpy(y.data(), dy, m * n * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  double max_err = 0.0, max_mag = 0.0;
  for (size_t row = 0; row < m; ++row)
    for (size_t col = 0; col < n; ++col) {
      double want = 0.0, mag = 0.0;
      for (size_t q = 0; q < q4b; ++q) {
        const uint8_t* pa = &a[row * q4row + q * 144];
        const uint8_t* sc = pa + 4;
        double d = FromF16(uint16_t(pa[0]) | (uint16_t(pa[1]) << 8));
        double dm = FromF16(uint16_t(pa[2]) | (uint16_t(pa[3]) << 8));
        for (int j = 0; j < 8; ++j) {
          const uint8_t* pb = &b[col * q8row + (q * 8 + j) * 34];
          double da = FromF16(uint16_t(pb[0]) | (uint16_t(pb[1]) << 8));
          int ss, mm; Q4KScaleMin(sc, j, ss, mm);
          const uint8_t* qs = pa + 16 + 32 * (j / 2);
          for (int l = 0; l < 32; ++l) {
            int qv = (j % 2 == 0) ? (qs[l] & 15) : (qs[l] >> 4);
            double w = d * ss * qv - dm * mm;
            double xv = da * double(int8_t(pb[2 + l]));
            want += w * xv;
            mag += w * xv >= 0 ? w * xv : -w * xv;
          }
        }
      }
      const double got = double(y[row * n + col]);
      const double err = got > want ? got - want : want - got;
      if (err > max_err) max_err = err;
      if (mag > max_mag) max_mag = mag;
      if (err > 1.0e-4 * mag + 1.0e-5) ++bad;
    }
  std::printf("native gfx1151 k_q4kgemm_wmma_kernel: m=%zu n=%zu k=%zu bad=%zu max_err=%.3g max_mag=%.3g ms=%.3f %s\n",
              m, n, k, bad, max_err, max_mag, ms, bad == 0 ? "PASS" : "FAIL");
  Ok(hipModuleUnload(mod), "unload");
  return bad != 0;
}

// Runs k_q4kf16gemm_wmma_kernel (q4kf16gemm_wmma.hsaco): args (uint8_t* a, uint16_t* b,
// float* y, i32 m, i32 n, i32 k), grid (ceil(m/128), ceil(n/128)), 256 threads.
// a is ggml block_q4_K rows (144 bytes per 256 values, k multiple of 256),
// b is row-major f16 activations (n rows x k halfs).
static int RunQ4KF16WmmaGemm(const char* module, size_t m, size_t n, size_t k, int reps, bool half = false) {
  if (k % 256 != 0) { std::fprintf(stderr, "q4kf16wmma: k must be a multiple of 256\n"); return 2; }
  const size_t q4b = k / 256, q4row = q4b * 144;
  std::vector<uint8_t> a(m * q4row);
  std::vector<uint16_t> b(n * k);
  std::vector<float> y(half ? 0 : m * n);
  std::vector<uint16_t> yh(half ? m * n : 0);
  auto rnd = [](uint64_t& s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
  };
  uint64_t s = 0x41C64E6D;
  for (size_t r = 0; r < m; ++r) {
    for (size_t q = 0; q < q4b; ++q) {
      uint8_t* p = &a[r * q4row + q * 144];
      rnd(s); float d = 0.0078125f * (1.0f + float(s & 31) / 32.0f);
      rnd(s); float dm = 0.0078125f * (1.0f + float(s & 31) / 32.0f);
      uint16_t hd = ToF16(d), hdm = ToF16(dm);
      p[0] = hd & 255; p[1] = hd >> 8; p[2] = hdm & 255; p[3] = hdm >> 8;
      for (size_t i = 4; i < 144; ++i) p[i] = uint8_t(rnd(s) & 255);
    }
  }
  for (size_t r = 0; r < n; ++r) {
    for (size_t i = 0; i < k; ++i) {
      rnd(s);
      float v = (float(int(s & 255) - 128) / 64.0f);
      b[r * k + i] = ToF16(v);
    }
  }
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, half ? "k_q4kf16gemm_wmma_h_kernel" : "k_q4kf16gemm_wmma_kernel"), "get function");
  uint8_t* da; uint16_t* db; void* dy;
  Ok(hipMalloc(&da, m * q4row ? m * q4row : 16), "malloc");
  Ok(hipMalloc(&db, n * k * 2 ? n * k * 2 : 16), "malloc");
  Ok(hipMalloc(&dy, (m * n * (half ? 2 : 4)) ? m * n * (half ? 2 : 4) : 16), "malloc");
  if (m * q4row) Ok(hipMemcpy(da, a.data(), m * q4row, hipMemcpyHostToDevice), "h2d");
  if (n * k) Ok(hipMemcpy(db, b.data(), n * k * 2, hipMemcpyHostToDevice), "h2d");
  struct { uint8_t* a; uint16_t* b; void* y; int32_t m; int32_t n; int32_t k; } args{
      da, db, dy, int32_t(m), int32_t(n), int32_t(k)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  const unsigned gx = unsigned((m + 255) / 256);
  const unsigned gy = unsigned((n + 63) / 64);
  if (reps > 0) {
    for (int w = 0; w < 25; ++w)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "warmup");
    Ok(hipDeviceSynchronize(), "sync");
    hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
    Ok(hipEventRecord(e0), "record");
    for (int r = 0; r < reps; ++r)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "bench");
    Ok(hipEventRecord(e1), "record");
    Ok(hipDeviceSynchronize(), "sync");
    float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
    const double per_ms = double(ms) / double(reps);
    const double tf = (2.0 * double(m) * double(n) * double(k)) / (per_ms * 1e9);
    std::printf("%s m=%zu n=%zu k=%zu grid=%ux%u reps=%d per_ms=%.4f TF=%.2f\n",
                half ? "q4kf16h_wmma" : "q4kf16_wmma", m, n, k, gx, gy, reps, per_ms, tf);
    Ok(hipModuleUnload(mod), "unload");
    return 0;
  }
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  if (m * n) Ok(hipMemcpy(half ? (void*)yh.data() : (void*)y.data(), dy,
                         m * n * (half ? 2 : 4), hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  double max_err = 0.0, max_mag = 0.0;
  for (size_t row = 0; row < m; ++row)
    for (size_t col = 0; col < n; ++col) {
      double want = 0.0, mag = 0.0;
      for (size_t q = 0; q < q4b; ++q) {
        const uint8_t* pa = &a[row * q4row + q * 144];
        const uint8_t* sc = pa + 4;
        double d = FromF16(uint16_t(pa[0]) | (uint16_t(pa[1]) << 8));
        double dm = FromF16(uint16_t(pa[2]) | (uint16_t(pa[3]) << 8));
        for (int j = 0; j < 8; ++j) {
          int ss, mm; Q4KScaleMin(sc, j, ss, mm);
          const uint8_t* qs = pa + 16 + 32 * (j / 2);
          for (int l = 0; l < 32; ++l) {
            int qv = (j % 2 == 0) ? (qs[l] & 15) : (qs[l] >> 4);
            double w = d * ss * qv - dm * mm;
            double xv = FromF16(b[col * k + q * 256 + j * 32 + l]);
            want += w * xv;
            mag += w * xv >= 0 ? w * xv : -w * xv;
          }
        }
      }
      const double got = half ? FromF16(yh[row * n + col]) : double(y[row * n + col]);
      const double err = got > want ? got - want : want - got;
      if (err > max_err) max_err = err;
      if (mag > max_mag) max_mag = mag;
      if (err > (half ? 1.2e-3 : 5.0e-4) * mag + 1.0e-4) ++bad;
    }
  std::printf("native gfx1151 %s: m=%zu n=%zu k=%zu bad=%zu max_err=%.3g max_mag=%.3g ms=%.3f %s\n",
              half ? "k_q4kf16gemm_wmma_h_kernel" : "k_q4kf16gemm_wmma_kernel",
              m, n, k, bad, max_err, max_mag, ms, bad == 0 ? "PASS" : "FAIL");
  Ok(hipModuleUnload(mod), "unload");
  return bad != 0;
}

// Runs k_q8f16gemm_wmma_kernel (q8f16gemm_wmma.hsaco): args (uint8_t* a, uint16_t* b,
// float* y, i32 m, i32 n, i32 k), grid (ceil(m/256), ceil(n/64)), 256 threads.
// a is ggml block_q8_0 rows (34 bytes per 32 values, k multiple of 32),
// b is row-major f16 activations (n rows x k halfs).
static int RunQ8F16WmmaGemm(const char* module, size_t m, size_t n, size_t k, int reps, bool reg = false) {
  const size_t k_mult = reg ? 64 : 32;
  if (k % k_mult != 0) {
    std::fprintf(stderr, "q8f16wmma requires k multiple of %zu, got %zu\n", k_mult, k);
    return 2;
  }
  const size_t q8b = k / 32;
  const size_t q8row = q8b * 34;
  std::vector<uint8_t> a(m * q8row);
  std::vector<uint16_t> b(n * k);
  std::vector<float> y(m * n);
  uint64_t s = 0x8F16A5A5u;
  auto rnd = [](uint64_t& st) -> uint32_t {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    return uint32_t(st >> 32);
  };
  for (size_t row = 0; row < m; ++row) {
    for (size_t q = 0; q < q8b; ++q) {
      uint8_t* p = &a[row * q8row + q * 34];
      uint32_t r = rnd(s);
      float d = ((r & 1) ? -1.0f : 1.0f) * 0.0078125f * (1.0f + float((r >> 1) & 31) / 32.0f);
      uint16_t hd = ToF16(d);
      p[0] = hd & 255; p[1] = hd >> 8;
      for (size_t i = 2; i < 34; ++i) p[i] = uint8_t(rnd(s) & 255);
    }
  }
  for (size_t i = 0; i < n * k; ++i) {
    uint32_t r = rnd(s);
    float v = (float(int32_t(r & 255) - 128)) / 128.0f;
    b[i] = ToF16(v);
  }
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, reg ? "k_q8f16reg_wmma_kernel" : "k_q8f16gemm_wmma_kernel"), "get function");
  uint8_t* da = nullptr; uint16_t* db = nullptr; float* dy = nullptr;
  Ok(hipMalloc(&da, a.empty() ? 64 : a.size()), "malloc");
  Ok(hipMalloc(&db, b.empty() ? 64 : b.size() * 2), "malloc");
  Ok(hipMalloc(&dy, y.empty() ? 64 : y.size() * 4), "malloc");
  if (!a.empty()) Ok(hipMemcpy(da, a.data(), a.size(), hipMemcpyHostToDevice), "h2d");
  if (!b.empty()) Ok(hipMemcpy(db, b.data(), b.size() * 2, hipMemcpyHostToDevice), "h2d");
  struct {
    uint8_t* a;
    uint16_t* b;
    float* y;
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t stride;
  } args{da, db, dy, int32_t(m), int32_t(n), int32_t(k), 0};
  size_t size = reg ? sizeof args : sizeof args - sizeof(int32_t);
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  const unsigned gx = unsigned((m + 255) / 256);
  const unsigned gy = unsigned((n + (reg ? 127 : 63)) / (reg ? 128 : 64));
  if (reps > 0) {
    for (int w = 0; w < 25; ++w)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "warmup");
    Ok(hipDeviceSynchronize(), "sync");
    hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
    Ok(hipEventRecord(e0), "record");
    for (int r = 0; r < reps; ++r)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "bench");
    Ok(hipEventRecord(e1), "record");
    Ok(hipDeviceSynchronize(), "sync");
    float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
    const double per_ms = double(ms) / double(reps);
    const double tf = (2.0 * double(m) * double(n) * double(k)) / (per_ms * 1e9);
    std::printf("%s m=%zu n=%zu k=%zu grid=%ux%u reps=%d per_ms=%.4f TF=%.2f\n",
                reg ? "q8f16reg_wmma" : "q8f16_wmma", m, n, k, gx, gy, reps, per_ms, tf);
    Ok(hipModuleUnload(mod), "unload");
    return 0;
  }
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  if (m * n) Ok(hipMemcpy(y.data(), dy, m * n * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  double max_err = 0.0, max_mag = 0.0;
  for (size_t row = 0; row < m; ++row)
    for (size_t col = 0; col < n; ++col) {
      double want = 0.0, mag = 0.0;
      for (size_t q = 0; q < q8b; ++q) {
        const uint8_t* pa = &a[row * q8row + q * 34];
        double d = FromF16(uint16_t(pa[0]) | (uint16_t(pa[1]) << 8));
        for (int l = 0; l < 32; ++l) {
          double wk = d * double(int8_t(pa[2 + l]));
          double xv = FromF16(b[col * k + q * 32 + size_t(l)]);
          want += wk * xv;
          mag += wk * xv >= 0 ? wk * xv : -wk * xv;
        }
      }
      const double got = double(reg ? y[col * m + row] : y[row * n + col]);
      const double err = got > want ? got - want : want - got;
      if (err > max_err) max_err = err;
      if (mag > max_mag) max_mag = mag;
      if (err > 5.0e-4 * mag + 1.0e-4) ++bad;
    }
  std::printf("native gfx1151 %s: m=%zu n=%zu k=%zu bad=%zu max_err=%.3g max_mag=%.3g ms=%.3f %s\n",
              reg ? "k_q8f16reg_wmma_kernel" : "k_q8f16gemm_wmma_kernel",
              m, n, k, bad, max_err, max_mag, ms, bad == 0 ? "PASS" : "FAIL");
  Ok(hipModuleUnload(mod), "unload");
  return bad != 0;
}

// Runs k_f16gemm_wmma_kernel (f16gemm_wmma.hsaco): args (uint16_t* a, uint16_t* b,
// float* y, i32 m, i32 n, i32 k), grid (ceil(m/64), ceil(n/128)), 256 threads.
// a is row-major F16 weights [m][k] (k multiple of 32), b is row-major F16
// activations [n][k], y is token-major F32 [n][m].
static int RunF16WmmaGemm(const char* module, size_t m, size_t n, size_t k, int reps) {
  if (k % 32 != 0) {
    std::fprintf(stderr, "f16wmma requires k multiple of 32, got %zu\n", k);
    return 2;
  }
  std::vector<uint16_t> a(m * k), b(n * k);
  std::vector<float> y(n * m);
  uint64_t s = 0xF16E771u ^ (m * 1315423911u) ^ (n * 2654435761u) ^ k;
  auto rnd = [](uint64_t& st) -> uint32_t {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    return uint32_t(st >> 32);
  };
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t r = rnd(s);
    float v = (float(int32_t(r & 0xFFFF) - 32768) / 32768.0f);
    if ((r >> 16) & 7u) v *= 0.03125f;
    a[i] = ToF16(v);
  }
  for (size_t i = 0; i < b.size(); ++i) {
    uint32_t r = rnd(s);
    float v = (float(int32_t(r & 0xFFFF) - 32768) / 32768.0f);
    if ((r >> 16) & 7u) v *= 0.03125f;
    b[i] = ToF16(v);
  }
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, "k_f16gemm_wmma_kernel"), "get function");
  uint16_t *da = nullptr, *db = nullptr; float* dy = nullptr;
  Ok(hipMalloc(&da, a.empty() ? 64 : a.size() * 2), "malloc");
  Ok(hipMalloc(&db, b.empty() ? 64 : b.size() * 2), "malloc");
  Ok(hipMalloc(&dy, y.empty() ? 64 : y.size() * 4), "malloc");
  if (!a.empty()) Ok(hipMemcpy(da, a.data(), a.size() * 2, hipMemcpyHostToDevice), "h2d");
  if (!b.empty()) Ok(hipMemcpy(db, b.data(), b.size() * 2, hipMemcpyHostToDevice), "h2d");
  struct { uint16_t* a; uint16_t* b; float* y; int32_t m; int32_t n; int32_t k; } args{
      da, db, dy, int32_t(m), int32_t(n), int32_t(k)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  const unsigned gx = unsigned((m + 63) / 64);
  const unsigned gy = unsigned((n + 127) / 128);
  if (reps > 0) {
    for (int w = 0; w < 25; ++w)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "warmup");
    Ok(hipDeviceSynchronize(), "sync");
    hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
    Ok(hipEventRecord(e0), "record");
    for (int r = 0; r < reps; ++r)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "bench");
    Ok(hipEventRecord(e1), "record");
    Ok(hipDeviceSynchronize(), "sync");
    float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
    const double per_ms = double(ms) / double(reps);
    const double tf = (2.0 * double(m) * double(n) * double(k)) / (per_ms * 1e9);
    std::printf("f16_wmma m=%zu n=%zu k=%zu grid=%ux%u reps=%d per_ms=%.4f TF=%.2f\n",
                m, n, k, gx, gy, reps, per_ms, tf);
    Ok(hipModuleUnload(mod), "unload");
    return 0;
  }
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  if (!y.empty()) Ok(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  double max_err = 0.0, max_mag = 0.0;
  for (size_t t = 0; t < n; ++t)
    for (size_t r = 0; r < m; ++r) {
      double want = 0.0, mag = 0.0;
      for (size_t kk = 0; kk < k; ++kk) {
        const double wv = FromF16(a[r * k + kk]);
        const double xv = FromF16(b[t * k + kk]);
        want += wv * xv;
        mag += wv * xv >= 0 ? wv * xv : -wv * xv;
      }
      const double got = double(y[t * m + r]);
      const double err = got > want ? got - want : want - got;
      if (err > max_err) max_err = err;
      if (mag > max_mag) max_mag = mag;
      if (err > 1.0e-4 * mag + 1.0e-4) ++bad;
    }
  std::printf("native gfx1151 k_f16gemm_wmma_kernel: m=%zu n=%zu k=%zu bad=%zu max_err=%.3g max_mag=%.3g ms=%.3f %s\n",
              m, n, k, bad, max_err, max_mag, ms, bad == 0 ? "PASS" : "FAIL");
  Ok(hipModuleUnload(mod), "unload");
  return bad != 0;
}

// Runs k_q5kf16gemm_wmma_kernel (q5kf16gemm_wmma.hsaco): args (uint8_t* a, uint16_t* b,
// float* y, i32 m, i32 n, i32 k), grid (ceil(m/128), ceil(n/128)), 256 threads.
// a is ggml block_q5_K rows (176 bytes per 256 values, k multiple of 256),
// b is row-major f16 activations (n rows x k halfs).
static int RunQ5KF16WmmaGemm(const char* module, size_t m, size_t n, size_t k, int reps, bool half = false) {
  if (k % 256 != 0) { std::fprintf(stderr, "q5kf16wmma: k must be a multiple of 256\n"); return 2; }
  const size_t q5b = k / 256, q5row = q5b * 176;
  std::vector<uint8_t> a(m * q5row);
  std::vector<uint16_t> b(n * k);
  std::vector<float> y(half ? 0 : m * n);
  std::vector<uint16_t> yh(half ? m * n : 0);
  uint64_t s = 0x5F16D3A1u;
  auto rnd = [](uint64_t& st) -> uint32_t {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    return uint32_t(st >> 32);
  };
  for (size_t row = 0; row < m; ++row) {
    for (size_t q = 0; q < q5b; ++q) {
      uint8_t* p = &a[row * q5row + q * 176];
      uint32_t r = rnd(s);
      float d = ((r & 1) ? -1.0f : 1.0f) * 0.00390625f * (1.0f + float((r >> 1) & 31) / 32.0f);
      r = rnd(s);
      float dm = ((r & 1) ? -1.0f : 1.0f) * 0.00390625f * (1.0f + float((r >> 1) & 31) / 32.0f);
      uint16_t hd = ToF16(d), hdm = ToF16(dm);
      p[0] = hd & 255; p[1] = hd >> 8;
      p[2] = hdm & 255; p[3] = hdm >> 8;
      for (size_t i = 4; i < 176; ++i) p[i] = uint8_t(rnd(s) & 255);
    }
  }
  for (size_t i = 0; i < n * k; ++i) {
    uint32_t r = rnd(s);
    float v = (float(int32_t(r & 255) - 128)) / 128.0f;
    b[i] = ToF16(v);
  }
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, half ? "k_q5kf16gemm_wmma_h_kernel" : "k_q5kf16gemm_wmma_kernel"), "get function");
  uint8_t* da = nullptr; uint16_t* db = nullptr; void* dy = nullptr;
  Ok(hipMalloc(&da, a.empty() ? 64 : a.size()), "malloc");
  Ok(hipMalloc(&db, b.empty() ? 64 : b.size() * 2), "malloc");
  Ok(hipMalloc(&dy, m * n ? m * n * (half ? 2 : 4) : 64), "malloc");
  if (!a.empty()) Ok(hipMemcpy(da, a.data(), a.size(), hipMemcpyHostToDevice), "h2d");
  if (!b.empty()) Ok(hipMemcpy(db, b.data(), b.size() * 2, hipMemcpyHostToDevice), "h2d");
  struct { uint8_t* a; uint16_t* b; void* y; int32_t m; int32_t n; int32_t k; } args{
      da, db, dy, int32_t(m), int32_t(n), int32_t(k)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  const unsigned gx = unsigned((m + 127) / 128);
  const unsigned gy = unsigned((n + 127) / 128);
  if (reps > 0) {
    for (int w = 0; w < 25; ++w)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "warmup");
    Ok(hipDeviceSynchronize(), "sync");
    hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
    Ok(hipEventRecord(e0), "record");
    for (int r = 0; r < reps; ++r)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "bench");
    Ok(hipEventRecord(e1), "record");
    Ok(hipDeviceSynchronize(), "sync");
    float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
    const double per_ms = double(ms) / double(reps);
    const double tf = (2.0 * double(m) * double(n) * double(k)) / (per_ms * 1e9);
    std::printf("%s m=%zu n=%zu k=%zu grid=%ux%u reps=%d per_ms=%.4f TF=%.2f\n",
                half ? "q5kf16h_wmma" : "q5kf16_wmma", m, n, k, gx, gy, reps, per_ms, tf);
    Ok(hipModuleUnload(mod), "unload");
    return 0;
  }
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  if (m * n) Ok(hipMemcpy(half ? (void*)yh.data() : (void*)y.data(), dy,
                         m * n * (half ? 2 : 4), hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  double max_err = 0.0, max_mag = 0.0;
  for (size_t row = 0; row < m; ++row)
    for (size_t col = 0; col < n; ++col) {
      double want = 0.0, mag = 0.0;
      for (size_t q = 0; q < q5b; ++q) {
        const uint8_t* pa = &a[row * q5row + q * 176];
        double d = FromF16(uint16_t(pa[0]) | (uint16_t(pa[1]) << 8));
        double dm = FromF16(uint16_t(pa[2]) | (uint16_t(pa[3]) << 8));
        const uint8_t* sc = pa + 4;
        for (int gg = 0; gg < 4; ++gg) {
          for (int lohalf = 0; lohalf < 2; ++lohalf) {
            int sis = 2 * gg + lohalf;
            int ssc, mmn; Q4KScaleMin(sc, sis, ssc, mmn);
            for (int lane = 0; lane < 32; ++lane) {
              int qb = pa[48 + gg * 32 + lane];
              int q4 = lohalf ? (qb >> 4) : (qb & 15);
              int qhb = pa[16 + lane];
              int q5 = q4 + (((qhb >> sis) & 1) ? 16 : 0);
              double wk = d * double(ssc) * double(q5) - dm * double(mmn);
              size_t kk = q * 256 + size_t(gg * 64 + lohalf * 32 + lane);
              double xv = FromF16(b[col * k + kk]);
              want += wk * xv;
              mag += wk * xv >= 0 ? wk * xv : -wk * xv;
            }
          }
        }
      }
      const double got = half ? FromF16(yh[row * n + col]) : double(y[row * n + col]);
      const double err = got > want ? got - want : want - got;
      if (err > max_err) max_err = err;
      if (mag > max_mag) max_mag = mag;
      if (err > (half ? 1.2e-3 : 5.0e-4) * mag + 1.0e-4) ++bad;
    }
  std::printf("native gfx1151 %s: m=%zu n=%zu k=%zu bad=%zu max_err=%.3g max_mag=%.3g ms=%.3f %s\n",
              half ? "k_q5kf16gemm_wmma_h_kernel" : "k_q5kf16gemm_wmma_kernel",
              m, n, k, bad, max_err, max_mag, ms, bad == 0 ? "PASS" : "FAIL");
  Ok(hipModuleUnload(mod), "unload");
  return bad != 0;
}

// Runs k_q6kf16gemm_wmma_kernel (q6kf16gemm_wmma.hsaco): args (uint8_t* a, uint16_t* b,
// float* y, i32 m, i32 n, i32 k), grid (ceil(m/128), ceil(n/128)), 256 threads.
// a is ggml block_q6_K rows (210 bytes per 256 values, k multiple of 256),
// b is row-major f16 activations (n rows x k halfs).
static int RunQ6KF16WmmaGemm(const char* module, size_t m, size_t n, size_t k, int reps, bool half = false) {
  if (k % 256 != 0) { std::fprintf(stderr, "q6kf16wmma: k must be a multiple of 256\n"); return 2; }
  const size_t q6b = k / 256, q6row = q6b * 210;
  std::vector<uint8_t> a(m * q6row);
  std::vector<uint16_t> b(n * k);
  std::vector<float> y(half ? 0 : m * n);
  std::vector<uint16_t> yh(half ? m * n : 0);
  auto rnd = [](uint64_t& s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
  };
  uint64_t s = 0x6A09E667;
  for (size_t r = 0; r < m; ++r) {
    for (size_t q = 0; q < q6b; ++q) {
      uint8_t* p = &a[r * q6row + q * 210];
      for (size_t i = 0; i < 208; ++i) p[i] = uint8_t(rnd(s) & 255);
      rnd(s); float d = 0.00390625f * (1.0f + float(s & 31) / 32.0f);
      uint16_t hd = ToF16(d);
      p[208] = hd & 255; p[209] = hd >> 8;
    }
  }
  for (size_t r = 0; r < n; ++r) {
    for (size_t i = 0; i < k; ++i) {
      rnd(s);
      float v = (float(int(s & 255) - 128) / 64.0f);
      b[r * k + i] = ToF16(v);
    }
  }
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, half ? "k_q6kf16gemm_wmma_h_kernel" : "k_q6kf16gemm_wmma_kernel"), "get function");
  uint8_t* da; uint16_t* db; void* dy;
  Ok(hipMalloc(&da, m * q6row ? m * q6row : 16), "malloc");
  Ok(hipMalloc(&db, n * k * 2 ? n * k * 2 : 16), "malloc");
  Ok(hipMalloc(&dy, m * n ? m * n * (half ? 2 : 4) : 16), "malloc");
  if (m * q6row) Ok(hipMemcpy(da, a.data(), m * q6row, hipMemcpyHostToDevice), "h2d");
  if (n * k) Ok(hipMemcpy(db, b.data(), n * k * 2, hipMemcpyHostToDevice), "h2d");
  struct { uint8_t* a; uint16_t* b; void* y; int32_t m; int32_t n; int32_t k; } args{
      da, db, dy, int32_t(m), int32_t(n), int32_t(k)};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  const unsigned gx = unsigned((m + 127) / 128);
  const unsigned gy = unsigned((n + 127) / 128);
  if (reps > 0) {
    for (int w = 0; w < 25; ++w)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "warmup");
    Ok(hipDeviceSynchronize(), "sync");
    hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
    Ok(hipEventRecord(e0), "record");
    for (int r = 0; r < reps; ++r)
      Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "bench");
    Ok(hipEventRecord(e1), "record");
    Ok(hipDeviceSynchronize(), "sync");
    float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
    const double per_ms = double(ms) / double(reps);
    const double tf = (2.0 * double(m) * double(n) * double(k)) / (per_ms * 1e9);
    std::printf("%s m=%zu n=%zu k=%zu grid=%ux%u reps=%d per_ms=%.4f TF=%.2f\n",
                half ? "q6kf16h_wmma" : "q6kf16_wmma", m, n, k, gx, gy, reps, per_ms, tf);
    Ok(hipModuleUnload(mod), "unload");
    return 0;
  }
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  if (m * n) Ok(hipMemcpy(half ? (void*)yh.data() : (void*)y.data(), dy, m * n * (half ? 2 : 4), hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  double max_err = 0.0, max_mag = 0.0;
  for (size_t row = 0; row < m; ++row)
    for (size_t col = 0; col < n; ++col) {
      double want = 0.0, mag = 0.0;
      for (size_t q = 0; q < q6b; ++q) {
        const uint8_t* pa = &a[row * q6row + q * 210];
        double d = FromF16(uint16_t(pa[208]) | (uint16_t(pa[209]) << 8));
        for (int g = 0; g < 16; ++g) {
          int hb = g >> 3, jj = g & 7;
          int ql_off = 64 * hb + 16 * (jj & 3);
          int qh_off = 128 + 32 * hb + 16 * (jj & 1);
          int nib_hi = (jj & 4) != 0;
          int qshift = (jj & 2) + (jj & 4);
          double sc = double(int8_t(pa[192 + g]));
          int posbase = hb * 128 + jj * 16;
          for (int l = 0; l < 16; ++l) {
            int ql = pa[ql_off + l];
            int nib = nib_hi ? (ql >> 4) : (ql & 15);
            int qh = (pa[qh_off + l] >> qshift) & 3;
            int qint = (nib | (qh << 4)) - 32;
            double wk = d * sc * qint;
            double xv = FromF16(b[col * k + q * 256 + size_t(posbase + l)]);
            want += wk * xv;
            mag += wk * xv >= 0 ? wk * xv : -wk * xv;
          }
        }
      }
      const double got = half ? double(FromF16(yh[row * n + col])) : double(y[row * n + col]);
      const double err = got > want ? got - want : want - got;
      if (err > max_err) max_err = err;
      if (mag > max_mag) max_mag = mag;
      if (err > (half ? 1.2e-3 : 5.0e-4) * mag + 1.0e-4) ++bad;
    }
  std::printf("native gfx1151 %s: m=%zu n=%zu k=%zu bad=%zu max_err=%.3g max_mag=%.3g ms=%.3f %s\n",
              half ? "k_q6kf16gemm_wmma_h_kernel" : "k_q6kf16gemm_wmma_kernel",
              m, n, k, bad, max_err, max_mag, ms, bad == 0 ? "PASS" : "FAIL");
  Ok(hipModuleUnload(mod), "unload");
  return bad != 0;
}

// Runs the gfx1151 build of the row-wise RMSNorm kernel k_rmsnorm_kernel (rmsnorm.hsaco):
// args (float* x, float* w, float* y, i32 rows, float eps), grid rows blocks of 256 threads.
// y[row,t] must equal ((x * 1/sqrt(sum(x^2)/256 + eps)) * w) bit for bit, with the same tree
// sum order (stride 128..1) as the kernel.
static int RunRmsNorm(const char* module, size_t rows) {
  const size_t h = 256;
  const float eps = 1e-6f;
  std::vector<float> x(rows * h), w(h), y(rows * h);
  uint64_t s = 0x5253;
  auto next_f = [&]() {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return float((s >> 11) / 9007199254740992.0 * 4.0 - 2.0);
  };
  for (auto& v : x) v = next_f();
  for (auto& v : w) v = float((next_f() + 2.0) * 0.5 - 0.0);  // keep in a small range
  for (auto& v : w) v = v * 0.5f;
  Ok(hipInit(0), "init");
  hipModule_t mod; hipFunction_t fn;
  Ok(hipModuleLoad(&mod, module), "module load");
  Ok(hipModuleGetFunction(&fn, mod, "k_rmsnorm_kernel"), "get function");
  float *dx, *dw, *dy;
  Ok(hipMalloc(&dx, rows * h * 4), "malloc"); Ok(hipMalloc(&dw, h * 4), "malloc");
  Ok(hipMalloc(&dy, rows * h * 4), "malloc");
  Ok(hipMemcpy(dx, x.data(), rows * h * 4, hipMemcpyHostToDevice), "h2d");
  Ok(hipMemcpy(dw, w.data(), h * 4, hipMemcpyHostToDevice), "h2d");
  struct { float* x; float* w; float* y; int32_t rows; float eps; } args{
      dx, dw, dy, int32_t(rows), eps};
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  hipEvent_t e0, e1; Ok(hipEventCreate(&e0), "event"); Ok(hipEventCreate(&e1), "event");
  Ok(hipEventRecord(e0), "record");
  Ok(hipModuleLaunchKernel(fn, unsigned(rows), 1, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch");
  Ok(hipEventRecord(e1), "record");
  Ok(hipDeviceSynchronize(), "sync");
  float ms = 0; Ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
  Ok(hipMemcpy(y.data(), dy, rows * h * 4, hipMemcpyDeviceToHost), "d2h");
  size_t bad = 0;
  for (size_t row = 0; row < rows; ++row) {
    float t[256];
    for (size_t k = 0; k < h; ++k) t[k] = x[row * h + k] * x[row * h + k];
    for (size_t stride = 128; stride > 0; stride /= 2)
      for (size_t j = 0; j < stride; ++j) t[j] = t[j] + t[j + stride];
    const float r = t[0] / 256.0f + eps;
    const float inv = 1.0f / std::sqrt(r);
    for (size_t k = 0; k < h; ++k) {
      const float want = (x[row * h + k] * inv) * w[k];
      bad += Bits(want) != Bits(y[row * h + k]);
    }
  }
  std::printf("native gfx1151 k_rmsnorm_kernel: rows=%zu bad=%zu ms=%.3f %s\n", rows, bad, ms,
              bad == 0 ? "PASS" : "FAIL");
  return bad != 0;
}

int main(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[2], "f16wmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 257u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 128u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 256u;
    return RunF16WmmaGemm(argv[1], m, n, k, 0);
  }
  if (argc >= 3 && std::strcmp(argv[2], "f16bench") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 257u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 4096u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 2048u;
    const int reps = argc > 6 ? std::atoi(argv[6]) : 100;
    return RunF16WmmaGemm(argv[1], m, n, k, reps);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q5kf16wmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 256u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 64u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 256u;
    return RunQ5KF16WmmaGemm(argv[1], m, n, k, 0);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q5kf16bench") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 512u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 1024u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 2048u;
    const int reps = argc > 6 ? std::atoi(argv[6]) : 100;
    return RunQ5KF16WmmaGemm(argv[1], m, n, k, reps);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q5kf16hwmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 256u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 64u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 256u;
    return RunQ5KF16WmmaGemm(argv[1], m, n, k, 0, true);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q5kf16hbench") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 512u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 1024u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 2048u;
    const int reps = argc > 6 ? std::atoi(argv[6]) : 100;
    return RunQ5KF16WmmaGemm(argv[1], m, n, k, reps, true);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q6kf16wmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 256u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 64u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 256u;
    return RunQ6KF16WmmaGemm(argv[1], m, n, k, 0);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q6kf16bench") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 512u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 1024u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 2048u;
    const int reps = argc > 6 ? std::atoi(argv[6]) : 100;
    return RunQ6KF16WmmaGemm(argv[1], m, n, k, reps);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q6kf16hwmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 256u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 64u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 256u;
    return RunQ6KF16WmmaGemm(argv[1], m, n, k, 0, true);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q6kf16hbench") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 512u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 1024u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 2048u;
    const int reps = argc > 6 ? std::atoi(argv[6]) : 100;
    return RunQ6KF16WmmaGemm(argv[1], m, n, k, reps, true);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q6kwmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 64u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 64u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 256u;
    return RunQ6KWmmaGemm(argv[1], m, n, k);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q4kf16wmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 128u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 128u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 256u;
    return RunQ4KF16WmmaGemm(argv[1], m, n, k, 0);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q4kf16bench") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 512u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 1024u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 2048u;
    const int reps = argc > 6 ? std::atoi(argv[6]) : 100;
    return RunQ4KF16WmmaGemm(argv[1], m, n, k, reps);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q4kf16hwmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 128u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 128u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 256u;
    return RunQ4KF16WmmaGemm(argv[1], m, n, k, 0, true);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q4kf16hbench") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 512u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 1024u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 2048u;
    const int reps = argc > 6 ? std::atoi(argv[6]) : 100;
    return RunQ4KF16WmmaGemm(argv[1], m, n, k, reps, true);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q4kwmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 64u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 64u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 256u;
    return RunQ4KWmmaGemm(argv[1], m, n, k);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q8f16wmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 256u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 64u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 256u;
    return RunQ8F16WmmaGemm(argv[1], m, n, k, 0);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q8f16regwmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 256u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 128u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 256u;
    return RunQ8F16WmmaGemm(argv[1], m, n, k, 0, true);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q8f16regbench") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 512u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 1024u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 2048u;
    const int reps = argc > 6 ? std::atoi(argv[6]) : 100;
    return RunQ8F16WmmaGemm(argv[1], m, n, k, reps, true);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q8f16bench") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 512u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 1024u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 2048u;
    const int reps = argc > 6 ? std::atoi(argv[6]) : 100;
    return RunQ8F16WmmaGemm(argv[1], m, n, k, reps);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q8q8wmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 64u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 64u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 64u;
    return RunQ8Q8WgGemm(argv[1], m, n, k, 0);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q8q8bench") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 512u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 1024u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 2048u;
    const int reps = argc > 6 ? std::atoi(argv[6]) : 100;
    return RunQ8Q8WgGemm(argv[1], m, n, k, reps);
  }
  if (argc >= 3 && std::strcmp(argv[2], "w8a8wmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 256u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 128u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 256u;
    return RunW8A8TiledGemm(argv[1], m, n, k, 0);
  }
  if (argc >= 3 && std::strcmp(argv[2], "w8a8bench") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 2048u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 4096u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 4096u;
    const int reps = argc > 6 ? std::atoi(argv[6]) : 50;
    return RunW8A8TiledGemm(argv[1], m, n, k, reps);
  }
  if (argc >= 3 && std::strcmp(argv[2], "w8a8hcdownwmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 256u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 128u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 512u;
    return RunW8A8HcDownGemm(argv[1], m, n, k, 0);
  }
  if (argc >= 3 && std::strcmp(argv[2], "w8a8hcdownbench") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 256u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 4096u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 8192u;
    const int reps = argc > 6 ? std::atoi(argv[6]) : 50;
    return RunW8A8HcDownGemm(argv[1], m, n, k, reps);
  }
  if (argc >= 3 && std::strcmp(argv[2], "q8wmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 64u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 64u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 64u;
    return RunQ8WmmaGemm(argv[1], m, n, k);
  }
  if (argc >= 3 && std::strcmp(argv[2], "i8wmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 64u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 64u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 64u;
    return RunI8WmmaGemm(argv[1], m, n, k);
  }
  if (argc >= 3 && std::strcmp(argv[2], "wmma") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 64u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 64u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 64u;
    return RunBf16WmmaGemm(argv[1], m, n, k);
  }
  if (argc >= 3 && std::strcmp(argv[2], "rmsnorm") == 0) {
    const size_t rows = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 64u;
    return RunRmsNorm(argv[1], rows);
  }
  if (argc >= 3 && std::strcmp(argv[2], "f32gemm") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 64u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 64u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 64u;
    return RunF32Gemm(argv[1], m, n, k);
  }
  if (argc >= 3 && std::strcmp(argv[2], "f32sum") == 0) {
    const size_t n = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 65537u;
    return RunF32Sum(argv[1], n);
  }
  if (argc >= 3 && std::strcmp(argv[2], "gemm") == 0) {
    const size_t m = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 64u;
    const size_t n = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 64u;
    const size_t k = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 64u;
    return RunGemm(argv[1], m, n, k);
  }
  if (argc >= 3 && (std::strcmp(argv[2], "blocksum") == 0 || std::strcmp(argv[2], "wave") == 0)) {
    const size_t n = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 65537u;
    const char* symbol = std::strcmp(argv[2], "wave") == 0 ? "k_blocksum_wave_kernel" : "k_blocksum_kernel";
    return RunBlocksum(argv[1], symbol, n);
  }
  if (argc < 3) return 2;
  const bool escape = std::strcmp(argv[2], "escape") == 0;
  const size_t n = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : (escape ? 1u << 20 : 1u << 20);
  if (n == 0 || n % 64 != 0) {
    std::fprintf(stderr, "simd probe n must be a positive multiple of 64\n");
    return 2;
  }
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
