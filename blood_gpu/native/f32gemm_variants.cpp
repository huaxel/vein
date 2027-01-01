// Checks and times f32gemm HSACO variants on a gfx1151 GPU.
//
//   f32gemm_variants VARIANT.hsaco M N K GRID_X GRID_Y THREADS
//   f32gemm_variants --bench ROUNDS M N K (VARIANT.hsaco GRID_X GRID_Y THREADS)...
//
// Grid and threads are arguments because they depend on the variant's tiles;
// tools/vein_tune.py derives them from the tuning space's launch block. Each
// output is compared bit for bit with the uncontracted ascending-k CPU sum. The
// output buffer starts as a NaN pattern and ends in a guard band, so unwritten
// elements and writes past y fail too. Reads past a or w are not detected.
//
// --bench checks every variant, then times them interleaved with the order
// rotated each round. The first variant is the baseline and is timed twice per
// round: the "A/A" row is the noise floor for the paired ratios below it.
//
// Exit: 0 pass, 1 wrong result, 2 usage or I/O, 3 no usable device.
// Build: hipcc -O2 -ffp-contract=off
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr uint32_t kPoison = 0x7fc0dead;
static constexpr size_t kGuard = 4096;
static constexpr double kSampleMs = 5.0;

static void Ok(hipError_t e, const char* what, int code = 2) {
  if (e != hipSuccess) { std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e)); std::exit(code); }
}
static unsigned Num(const char* s) {
  char* end;
  const unsigned long v = std::strtoul(s, &end, 10);
  if (*end || v == 0 || v > 65536) { std::fprintf(stderr, "bad number '%s' (1..65536)\n", s); std::exit(2); }
  return unsigned(v);
}

struct Variant { const char* path; unsigned gx, gy, threads; hipModule_t mod; hipFunction_t fn; };
struct Args { float* a; float* w; uint32_t* y; int32_t m, n, k; };

static Variant Load(char** v) {
  Variant r{v[0], Num(v[1]), Num(v[2]), Num(v[3]), nullptr, nullptr};
  Ok(hipModuleLoad(&r.mod, r.path), r.path);
  Ok(hipModuleGetFunction(&r.fn, r.mod, "k_f32gemm_kernel"), "get function");
  return r;
}
static void Launch(const Variant& v, Args& args) {
  size_t size = sizeof args;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  Ok(hipModuleLaunchKernel(v.fn, v.gx, v.gy, 1, v.threads, 1, 1, 0, nullptr, nullptr, cfg), "launch");
}
static double Sample(const Variant& v, Args& args, unsigned launches) {
  const auto t0 = std::chrono::steady_clock::now();
  for (unsigned i = 0; i < launches; ++i) Launch(v, args);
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
  std::vector<uint32_t> want(m * n + kGuard, kPoison), got(want.size());
  for (size_t r = 0; r < m; ++r)
    for (size_t c = 0; c < n; ++c) {
      float s = 0.0f;
      for (size_t t = 0; t < k; ++t) s = s + a[r * k + t] * w[c * k + t];
      std::memcpy(&want[r * n + c], &s, 4);
    }

  Args args{nullptr, nullptr, nullptr, int32_t(m), int32_t(n), int32_t(k)};
  Ok(hipMalloc(&args.a, a.size() * 4), "malloc");
  Ok(hipMalloc(&args.w, w.size() * 4), "malloc");
  Ok(hipMalloc(&args.y, got.size() * 4), "malloc");
  Ok(hipMemcpy(args.a, a.data(), a.size() * 4, hipMemcpyHostToDevice), "h2d");
  Ok(hipMemcpy(args.w, w.data(), w.size() * 4, hipMemcpyHostToDevice), "h2d");

  bool pass = true;
  for (const Variant& v : vs) {
    std::fill(got.begin(), got.end(), kPoison);
    Ok(hipMemcpy(args.y, got.data(), got.size() * 4, hipMemcpyHostToDevice), "h2d");
    Launch(v, args);
    Ok(hipDeviceSynchronize(), "sync");
    Ok(hipMemcpy(got.data(), args.y, got.size() * 4, hipMemcpyDeviceToHost), "d2h");
    size_t bad = 0, unwritten = 0, guard = 0;
    for (size_t i = 0; i < m * n; ++i) { bad += got[i] != want[i]; unwritten += got[i] == kPoison; }
    for (size_t i = m * n; i < got.size(); ++i) guard += got[i] != kPoison;
    const bool ok = bad == 0 && guard == 0;
    pass = pass && ok;
    std::printf("m=%zu n=%zu k=%zu bad=%zu/%zu unwritten=%zu guard=%zu device=\"%s\" %s\n", m, n, k, bad, m * n,
                unwritten, guard, prop.name, ok ? "PASS" : "FAIL");
  }
  if (!pass || !bench) return pass ? 0 : 1;

  const unsigned rounds = Num(argv[2]);
  vs.push_back(vs[0]);  // A/A control
  for (const Variant& v : vs) Sample(v, args, 20);
  const unsigned launches = unsigned(std::min(10000.0, std::max(1.0, kSampleMs / Sample(vs[0], args, 20) + 1)));
  std::vector<std::vector<double>> ms(vs.size());
  for (unsigned r = 0; r < rounds; ++r)
    for (size_t i = 0; i < vs.size(); ++i) {
      const size_t j = (i + r) % vs.size();
      // Reverse every other cycle so a variant does not always follow the same neighbor.
      const size_t at = (r / vs.size()) % 2 ? vs.size() - 1 - j : j;
      ms[at].push_back(Sample(vs[at], args, launches));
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
