// Checks and times f32gemm and f16gemm_wmma HSACO variants on a gfx1151 GPU. The
// kernel is recognized by the symbol in the code object.
//
//   gemm_variants VARIANT.hsaco M N K GRID_X GRID_Y THREADS
//   gemm_variants --bench ROUNDS M N K (VARIANT.hsaco GRID_X GRID_Y THREADS)...
//
// Grid and threads are arguments because they depend on the variant's tiles;
// tools/vein_tune.py derives them from the tuning space's launch block. Each
// output is compared bit for bit, f32gemm with the uncontracted ascending-k CPU sum. The
// output buffer starts as a NaN pattern and ends in a guard band, so unwritten
// elements and writes past y fail too. Reads past a or w are not detected.
//
// --bench checks every variant, then times them interleaved with the order
// rotated each round. The first variant is the baseline and is timed twice per
// round: the "A/A" row is the noise floor for the paired ratios below it.
//
// WMMA F16 arithmetic is not IEEE-exact (a sum of +-1 products can return
// 2.99999928), so no CPU sum matches f16gemm_wmma bit for bit. It is checked in two
// ways. The single-variant form uses integer inputs: each output must lie within 0.25
// of the exact integer, and a wrong, missing or repeated product moves it by at least
// 1. --bench uses fractional inputs, holds the first variant to a rounding-error bound,
// and requires every other variant to equal the first bit for bit.
//
// f16gemm_wmma is timed over a ring of buffer sets larger than the GPU caches,
// because in the model each call reads activations that are not cached.
//
// Exit: 0 pass, 1 wrong result, 2 usage or I/O, 3 no usable device.
// Build: hipcc -O2 -ffp-contract=off
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr uint32_t kPoison = 0x7fc0dead;
static constexpr size_t kGuard = 4096;
static constexpr double kSampleMs = 5.0;
static constexpr size_t kColdBytes = size_t(256) << 20;  // well above the 32 MiB last-level cache

static void Ok(hipError_t e, const char* what, int code = 2) {
  if (e != hipSuccess) { std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e)); std::exit(code); }
}
static unsigned Num(const char* s) {
  char* end;
  const unsigned long v = std::strtoul(s, &end, 10);
  if (*end || v == 0 || v > 65536) { std::fprintf(stderr, "bad number '%s' (1..65536)\n", s); std::exit(2); }
  return unsigned(v);
}

struct Variant { const char* path; unsigned gx, gy, threads; hipModule_t mod; hipFunction_t fn; bool f16; };
struct Args { void* a; void* w; uint32_t* y; int32_t m, n, k; };

static Variant Load(char** v) {
  Variant r{v[0], Num(v[1]), Num(v[2]), Num(v[3]), nullptr, nullptr, false};
  Ok(hipModuleLoad(&r.mod, r.path), r.path);
  r.f16 = hipModuleGetFunction(&r.fn, r.mod, "k_f16gemm_wmma_kernel") == hipSuccess;
  if (!r.f16) Ok(hipModuleGetFunction(&r.fn, r.mod, "k_f32gemm_kernel"), "get function");
  return r;
}
static void Launch(const Variant& v, Args& args) {
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  Ok(hipModuleLaunchKernel(v.fn, v.gx, v.gy, 1, v.threads, 1, 1, 0, nullptr, nullptr, cfg), "launch");
}
static double Sample(const Variant& v, std::vector<Args>& ring, unsigned launches) {
  static size_t turn = 0;  // continues across samples, so a buffer set is always the oldest
  const auto t0 = std::chrono::steady_clock::now();
  for (unsigned i = 0; i < launches; ++i) Launch(v, ring[turn++ % ring.size()]);
  Ok(hipDeviceSynchronize(), "sync");
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / launches;
}
static double Quantile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  return v[size_t(q * double(v.size() - 1) + 0.5)];
}

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
  if (bench ? (argc < 10 || (argc - 6) % 4 != 0) : argc != 8) {
    std::fprintf(stderr, "usage: %s VARIANT M N K GRID_X GRID_Y THREADS\n"
                 "       %s --bench ROUNDS M N K (VARIANT GRID_X GRID_Y THREADS)...\n", argv[0], argv[0]);
    return 2;
  }
  const size_t m = Num(argv[bench ? 3 : 2]), n = Num(argv[bench ? 4 : 3]), k = Num(argv[bench ? 5 : 4]);
  Ok(hipInit(0), "init", 3);
  hipDeviceProp_t prop;
  Ok(hipGetDeviceProperties(&prop, 0), "device", 3);

  std::vector<Variant> vs;
  if (bench) {
    for (int i = 6; i < argc; i += 4) vs.push_back(Load(argv + i));
  } else {
    char* one[] = {argv[1], argv[5], argv[6], argv[7]};
    vs.push_back(Load(one));
  }

  const bool f16 = vs[0].f16;
  for (const Variant& v : vs)
    if (v.f16 != f16) { std::fprintf(stderr, "variants of different kernels\n"); return 2; }
  if (f16 && k % 32 != 0) { std::fprintf(stderr, "f16gemm_wmma needs k %% 32 == 0\n"); return 2; }

  std::vector<float> a(m * k), w(n * k);
  uint64_t rng = 0xF86E1;
  auto next = [&]() {
    uint64_t z = rng += 0x9E3779B97F4A7C15u;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
    z ^= z >> 31;
    return float(double(z >> 11) / 9007199254740992.0 * 4.0 - 2.0);
  };
  for (auto& x : a) x = next();
  for (auto& x : w) x = next();
  if (f16 && !bench) {
    // |product| <= 64, so the CPU sum is exact and the WMMA error stays far below 0.25.
    if (k > 4096) { std::fprintf(stderr, "the integer f16gemm_wmma check needs k <= 4096\n"); return 2; }
    for (auto& x : a) x = std::nearbyint(x * 4.0f);
    for (auto& x : w) x = std::nearbyint(x * 4.0f);
  }
  std::vector<_Float16> ha, hw;
  if (f16) {
    ha.assign(a.begin(), a.end());
    hw.assign(w.begin(), w.end());
    a.assign(ha.begin(), ha.end());
    w.assign(hw.begin(), hw.end());
  }
  std::vector<uint32_t> want(m * n + kGuard, kPoison), got(want.size());
  std::vector<float> bound(f16 ? m * n : 0);
  for (size_t r = 0; r < m; ++r)
    for (size_t c = 0; c < n; ++c) {
      float s = 0.0f, mag = 0.0f;
      for (size_t t = 0; t < k; ++t) {
        const float p = a[r * k + t] * w[c * k + t];
        s = s + p;
        mag += std::fabs(p);
      }
      const size_t at = f16 ? c * m + r : r * n + c;
      std::memcpy(&want[at], &s, 4);
      if (f16) bound[at] = !bench ? 0.25f : 2.0f * float(k + 2) * 0x1p-24f * mag;  // both sums may round
    }

  const size_t elem = f16 ? 2 : 4;
  const size_t set_bytes = (a.size() + w.size()) * elem + got.size() * 4;
  std::vector<Args> ring(bench && f16 ? kColdBytes / set_bytes + 1 : 1);
  for (Args& s : ring) {
    s = Args{nullptr, nullptr, nullptr, int32_t(m), int32_t(n), int32_t(k)};
    Ok(hipMalloc(&s.a, a.size() * elem), "malloc");
    Ok(hipMalloc(&s.w, w.size() * elem), "malloc");
    Ok(hipMalloc(&s.y, got.size() * 4), "malloc");
    Ok(hipMemcpy(s.a, f16 ? static_cast<void*>(ha.data()) : a.data(), a.size() * elem, hipMemcpyHostToDevice), "h2d");
    Ok(hipMemcpy(s.w, f16 ? static_cast<void*>(hw.data()) : w.data(), w.size() * elem, hipMemcpyHostToDevice), "h2d");
  }
  Args& args = ring[0];

  bool pass = true;
  for (const Variant& v : vs) {
    std::fill(got.begin(), got.end(), kPoison);
    Ok(hipMemcpy(args.y, got.data(), got.size() * 4, hipMemcpyHostToDevice), "h2d");
    Launch(v, args);
    Ok(hipDeviceSynchronize(), "sync");
    Ok(hipMemcpy(got.data(), args.y, got.size() * 4, hipMemcpyDeviceToHost), "d2h");
    size_t bad = 0, unwritten = 0, guard = 0;
    const bool bounded = &v == &vs[0] && !bound.empty();
    for (size_t i = 0; i < m * n; ++i) {
      float g, c;
      std::memcpy(&g, &got[i], 4);
      std::memcpy(&c, &want[i], 4);
      bad += bounded ? !(std::fabs(g - c) <= bound[i]) : got[i] != want[i];
      unwritten += got[i] == kPoison;
    }
    for (size_t i = m * n; i < got.size(); ++i) guard += got[i] != kPoison;
    const bool ok = bad == 0 && guard == 0;
    pass = pass && ok;
    if (bounded) std::copy_n(got.begin(), m * n, want.begin());  // the others must equal it
    std::printf("m=%zu n=%zu k=%zu bad=%zu/%zu unwritten=%zu guard=%zu device=\"%s\" %s\n", m, n, k, bad, m * n,
                unwritten, guard, prop.name, ok ? "PASS" : "FAIL");
  }
  if (!pass || !bench) return pass ? 0 : 1;

  const unsigned rounds = Num(argv[2]);
  vs.push_back(vs[0]);  // A/A control
  for (const Variant& v : vs) Sample(v, ring, 20);
  const unsigned launches = unsigned(std::min(10000.0, std::max(1.0, kSampleMs / Sample(vs[0], ring, 20) + 1)));
  std::vector<std::vector<double>> ms(vs.size());
  for (unsigned r = 0; r < rounds; ++r)
    for (size_t i = 0; i < vs.size(); ++i) {
      const size_t j = (i + r) % vs.size();
      // Reverse every other cycle so a variant does not always follow the same neighbor.
      const size_t at = (r / vs.size()) % 2 ? vs.size() - 1 - j : j;
      ms[at].push_back(Sample(vs[at], ring, launches));
    }
  std::printf("bench rounds=%u launches=%u speedup=baseline/variant, median [p25 p75]\n", rounds, launches);
  for (size_t i = 0; i < vs.size(); ++i) {
    std::vector<double> ratio;
    for (unsigned r = 0; r < rounds; ++r) ratio.push_back(ms[0][r] / ms[i][r]);
    std::printf("time %zu ms=%.5f speedup=%.4f [%.4f %.4f]%s\n", i, Quantile(ms[i], 0.5), Quantile(ratio, 0.5),
                Quantile(ratio, 0.25), Quantile(ratio, 0.75), i + 1 == vs.size() ? " A/A" : i == 0 ? " baseline" : "");
  }
  return 0;
}
