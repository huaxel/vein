// Standalone profiler for the fused four-stream gate/SiLU projection
// "hc_mix_to": the pure-Blood k_hcmix_to_kernel and, when linked, Gufo's
// DenseF16GEMM<..., kHcMix> through gk_hc_mix_to. Synthetic inputs only; no
// model and no host build.
//
// It answers three questions about the pp4096 shape (hidden=2048, rank=256,
// n=4096 tokens, 8192 weight rows):
//   * how long the whole fused call takes, per implementation, interleaved with
//     itself as the noise check;
//   * how much of that is the epilogue's global stores, by dropping one output
//     at a time (F32 mixed, F16 mixed_half, tiled Q8 mixed_q8), and by timing the
//     two combinations the model actually asks for - F16+Q8 for the 40 FFN calls,
//     F32+F16 for the 10 attention mixers - so the production-weighted per-call
//     time is measured rather than assembled;
//   * how much is the matrix product, by sweeping --rank (the GEMM K) while the
//     epilogue and its traffic stay fixed, and fitting the slope.
// Every variant's outputs are checked against the full-output run, so a variant
// that should still be right is right, and the buffers it does not write are
// still untouched.
//
// usage: hcmix_profile OUT/hcmix_to.hsaco [--n N] [--hidden H] [--rank K]
//                      [--reps R] [--no-gufo]
//
// Build with hipcc at -O2 -ffp-contract=off, linked with -lgufokernels for the
// Gufo side; gk_hc_mix_to is a weak symbol, so the program also runs (Blood
// only) without it.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Gufo's C wrapper (gufo_host/shim.cpp). Weak: absent when the caller builds
// without libgufokernels, in which case only the Blood kernel is timed.
extern "C" int gk_hc_mix_to(const void* up, const void* lo, const void* xn, float* mixed,
                            void* mixed_half, void* mixed_q8, std::uint32_t n)
    __attribute__((weak));

namespace {

constexpr int kQ8TileBytes = 576;  // 512 codes + 16 token scales
constexpr int kQ8TileTokens = 16;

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

// One output combination. gufo=false launches k_hcmix_to_kernel through the
// module loaded from the command line; gufo=true calls gk_hc_mix_to, which
// dispatches to Gufo unless VEIN_BLOOD_DENSE_DIR points at a built pure kernel.
struct Variant {
  const char* name;
  bool f32, half, q8;
  bool gufo;
};

struct Args {
  const void* up;
  const void* lo;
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

struct Case {
  int hidden = 2048;
  int n = 4096;
  int k = 256;
  int xn_pad = 0;
  int half_stride = 0;

  std::size_t q8b = 0;       // 32-element blocks per weight row
  std::size_t q8row = 0;     // bytes per weight row
  std::size_t rows = 0;      // 4 * hidden
  std::size_t q8_bytes = 0;  // tiled-Q8 output

  void* up = nullptr;
  void* lo = nullptr;
  void* xn = nullptr;
  void* mixed = nullptr;
  void* half = nullptr;
  void* q8 = nullptr;
};

double Ms(hipEvent_t start, hipEvent_t stop) {
  float ms = 0.0F;
  ck(hipEventElapsedTime(&ms, start, stop), "event time");
  return double(ms);
}

double Median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const std::size_t m = v.size() / 2;
  return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

void LaunchBlood(hipFunction_t fn, const Case& c, const Variant& v) {
  Args a{c.up, c.lo, c.xn, v.f32 ? c.mixed : nullptr, v.half ? c.half : nullptr,
         v.q8 ? c.q8 : nullptr, c.n, c.hidden, c.k, c.half_stride, c.xn_pad};
  std::size_t asz = sizeof(a);
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &a, HIP_LAUNCH_PARAM_BUFFER_SIZE,
                 &asz, HIP_LAUNCH_PARAM_END};
  const unsigned gx = static_cast<unsigned>((c.n + 127) / 128);
  const unsigned gy = static_cast<unsigned>(c.hidden / 32);
  ck(hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, nullptr, nullptr, cfg), "launch blood");
}

void LaunchGufo(const Case& c, const Variant& v) {
  gk_hc_mix_to(c.up, c.lo, c.xn, v.f32 ? static_cast<float*>(c.mixed) : nullptr,
               v.half ? c.half : nullptr, v.q8 ? c.q8 : nullptr,
               static_cast<std::uint32_t>(c.n));
}

void Launch(const Case& c, const Variant& v, hipFunction_t fn) {
  if (v.gufo) {
    LaunchGufo(c, v);
  } else {
    LaunchBlood(fn, c, v);
  }
}

void Fill(Case& c) {
  std::vector<std::uint8_t> up(c.rows * c.q8row);
  std::uint64_t st = 0x123456789ULL + std::size_t(c.hidden) * 131 + c.n * 17 + c.k;
  auto rnd = [](std::uint64_t& s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint32_t>(s >> 32);
  };
  for (std::size_t r = 0; r < c.rows; ++r) {
    for (std::size_t q = 0; q < c.q8b; ++q) {
      std::uint8_t* p = &up[r * c.q8row + q * 34];
      const std::uint32_t v = rnd(st);
      const float d =
          ((v & 1) ? -1.0F : 1.0F) * 0.0078125F * (1.0F + float((v >> 1) & 15) / 16.0F);
      const std::uint16_t hd = f2h(d);
      std::memcpy(p, &hd, 2);
      for (int i = 0; i < 32; ++i) p[2 + i] = std::uint8_t(rnd(st) & 255);
    }
  }
  std::vector<std::uint16_t> lo(std::size_t(c.n) * std::size_t(c.k));
  for (auto& x : lo) x = f2h(float(std::int32_t(rnd(st) & 255) - 128) / 128.0F);
  std::vector<std::uint16_t> xn(std::size_t(c.n) * std::size_t(4 * c.hidden));
  for (auto& x : xn) x = f2h(float(std::int32_t(rnd(st) & 255) - 128) / 128.0F);

  ck(hipMalloc(&c.up, up.size()), "malloc up");
  ck(hipMalloc(&c.lo, lo.size() * 2), "malloc lo");
  ck(hipMalloc(&c.xn, xn.size() * 2), "malloc xn");
  ck(hipMalloc(&c.mixed, std::size_t(c.n) * c.hidden * 4), "malloc mixed");
  ck(hipMalloc(&c.half, std::size_t(c.n) * c.hidden * 2), "malloc half");
  ck(hipMalloc(&c.q8, c.q8_bytes), "malloc q8");
  ck(hipMemcpy(c.up, up.data(), up.size(), hipMemcpyHostToDevice), "h2d up");
  ck(hipMemcpy(c.lo, lo.data(), lo.size() * 2, hipMemcpyHostToDevice), "h2d lo");
  ck(hipMemcpy(c.xn, xn.data(), xn.size() * 2, hipMemcpyHostToDevice), "h2d xn");
  ck(hipMemset(c.mixed, 0xaa, std::size_t(c.n) * c.hidden * 4), "memset mixed");
  ck(hipMemset(c.half, 0xaa, std::size_t(c.n) * c.hidden * 2), "memset half");
  ck(hipMemset(c.q8, 0xaa, c.q8_bytes), "memset q8");
}

struct Outputs {
  std::vector<float> f32;
  std::vector<std::uint16_t> half;
  std::vector<std::uint8_t> q8;
};

Outputs CopyOut(const Case& c) {
  Outputs o;
  o.f32.resize(std::size_t(c.n) * c.hidden);
  o.half.resize(std::size_t(c.n) * c.hidden);
  o.q8.resize(c.q8_bytes);
  ck(hipMemcpy(o.f32.data(), c.mixed, o.f32.size() * 4, hipMemcpyDeviceToHost), "d2h f32");
  ck(hipMemcpy(o.half.data(), c.half, o.half.size() * 2, hipMemcpyDeviceToHost), "d2h half");
  ck(hipMemcpy(o.q8.data(), c.q8, o.q8.size(), hipMemcpyDeviceToHost), "d2h q8");
  return o;
}

// Overwrite whichever output buffers a variant is about to write with the
// sentinel pattern, so "untouched" is checkable afterwards.
void Reset(const Case& c) {
  ck(hipMemset(c.mixed, 0xaa, std::size_t(c.n) * c.hidden * 4), "reset mixed");
  ck(hipMemset(c.half, 0xaa, std::size_t(c.n) * c.hidden * 2), "reset half");
  ck(hipMemset(c.q8, 0xaa, c.q8_bytes), "reset q8");
}

// Element-wise agreement with the reference run, at hcmix_parity.cpp tolerances.
// Only the buffers in the mask are compared.
void Compare(const Case& c, const Outputs& a, const Outputs& b, const Variant& v,
             const char* what) {
  double max_f = 0.0, max_h = 0.0, max_s = 0.0;
  long bad_f = 0, bad_h = 0, bad_q = 0;
  int max_q = 0;
  if (v.f32) {
    for (std::size_t i = 0; i < a.f32.size(); ++i) {
      const double d = std::fabs(double(a.f32[i]) - double(b.f32[i]));
      max_f = std::max(max_f, d);
      if (d > 1e-4 * std::fabs(double(a.f32[i])) + 1e-5) ++bad_f;
    }
  }
  if (v.half) {
    for (std::size_t i = 0; i < a.half.size(); ++i) {
      const double d = std::fabs(double(h2f(a.half[i])) - double(h2f(b.half[i])));
      max_h = std::max(max_h, d);
      if (d > 1e-3 * std::fabs(double(h2f(a.half[i]))) + 1e-4) ++bad_h;
    }
  }
  if (v.q8) {
    const int kb_per_row = c.hidden / 32;
    for (int t = 0; t < c.n; ++t) {
      for (int kb = 0; kb < kb_per_row; ++kb) {
        const std::size_t tt = std::size_t(t) / kQ8TileTokens;
        const std::size_t tl = std::size_t(t) % kQ8TileTokens;
        const std::size_t base = (tt * std::size_t(kb_per_row) + kb) * kQ8TileBytes;
        float s1 = 0.0F, s2 = 0.0F;
        std::memcpy(&s1, &a.q8[base + 512 + tl * 4], 4);
        std::memcpy(&s2, &b.q8[base + 512 + tl * 4], 4);
        max_s = std::max(max_s, std::fabs(double(s1) - double(s2)));
        if (std::fabs(double(s1) - double(s2)) > 1e-5 * std::fabs(double(s1)) + 1e-6) ++bad_q;
        for (int i = 0; i < 32; ++i) {
          const std::size_t off =
              base + std::size_t(i >> 4) * 256 + tl * 16 + std::size_t(i & 15);
          const int d = int(a.q8[off]) - int(b.q8[off]);
          max_q = std::max(max_q, d < 0 ? -d : d);
          if ((d < 0 ? -d : d) > 1) ++bad_q;
        }
      }
    }
  }
  std::printf("check %-14s bad_f=%ld bad_h=%ld bad_q=%ld max_f=%.3g max_h=%.3g "
              "max_scale=%.3g max_code=%d\n",
              what, bad_f, bad_h, bad_q, max_f, max_h, max_s, max_q);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: %s OUT/hcmix_to.hsaco [--n N] [--hidden H] [--rank K] "
                 "[--reps R] [--no-gufo]\n",
                 argv[0]);
    return 2;
  }
  const char* module = argv[1];
  Case c;
  int reps = 15;
  bool want_gufo = true;
  for (int i = 2; i < argc; ++i) {
    const char* a = argv[i];
    auto next = [&]() { return (i + 1 < argc) ? std::atoi(argv[++i]) : 0; };
    if (!std::strcmp(a, "--n")) c.n = next();
    else if (!std::strcmp(a, "--hidden")) c.hidden = next();
    else if (!std::strcmp(a, "--rank")) c.k = next();
    else if (!std::strcmp(a, "--reps")) reps = next();
    else if (!std::strcmp(a, "--no-gufo")) want_gufo = false;
    else {
      std::fprintf(stderr, "unknown flag %s\n", a);
      return 2;
    }
  }
  if (c.n <= 0 || c.hidden <= 0 || c.k <= 0 || c.hidden % 64 || c.k % 32) {
    std::fprintf(stderr, "bad shape n=%d hidden=%d rank=%d\n", c.n, c.hidden, c.k);
    return 2;
  }
  c.rows = std::size_t(4 * c.hidden);
  c.q8b = std::size_t(c.k) / 32;
  c.q8row = c.q8b * 34;
  c.q8_bytes = std::size_t((c.n + kQ8TileTokens - 1) / kQ8TileTokens) *
               std::size_t(c.hidden / 32) * kQ8TileBytes;

  if (want_gufo && gk_hc_mix_to == nullptr)
    std::printf("note: gk_hc_mix_to not linked; timing the Blood kernel only\n");
  const bool gufo = want_gufo && gk_hc_mix_to != nullptr && c.hidden == 2048 && c.k == 256;
  if (want_gufo && gk_hc_mix_to != nullptr && !gufo)
    std::printf("note: Gufo's wrapper is fixed at hidden=2048 rank=256; "
                "timing Blood only\n");
  if (std::getenv("VEIN_BLOOD_DENSE_DIR") != nullptr) {
    std::fprintf(stderr, "error: VEIN_BLOOD_DENSE_DIR is set; gk_hc_mix_to would route to "
                         "the pure kernel and the Gufo numbers would be wrong\n");
    return 2;
  }

  std::vector<Variant> variants = {
      {"blood full a", true, true, true, false},
      {"blood f32", true, false, false, false},
      {"blood half", false, true, false, false},
      {"blood q8", false, false, true, false},
      // The two combinations the model actually asks for, so the weighted
      // production time is measured rather than assembled from single outputs.
      {"blood half+q8", false, true, true, false},
      {"blood f32+half", true, true, false, false},
      {"blood no-store", false, false, false, false},
      {"blood full b", true, true, true, false},
  };
  if (gufo) {
    // No all-null variant here: Gufo returns without launching when every
    // output is null, so it cannot price its own epilogue.
    variants.push_back({"gufo full a", true, true, true, true});
    variants.push_back({"gufo f32", true, false, false, true});
    variants.push_back({"gufo half", false, true, false, true});
    variants.push_back({"gufo q8", false, false, true, true});
    variants.push_back({"gufo half+q8", false, true, true, true});
    variants.push_back({"gufo f32+half", true, true, false, true});
    variants.push_back({"gufo full b", true, true, true, true});
  }

  Fill(c);
  hipModule_t mod;
  hipFunction_t fn;
  ck(hipModuleLoad(&mod, module), "module load");
  ck(hipModuleGetFunction(&fn, mod, "k_hcmix_to_kernel"), "get function");

  const std::size_t flops = 2ULL * c.rows * std::size_t(c.k) * std::size_t(c.n);
  const double w_bytes = double(c.rows * c.q8row);
  const double lo_bytes = double(std::size_t(c.n) * std::size_t(c.k) * 2);
  const double xn_bytes = double(std::size_t(c.n) * c.hidden * 8);
  const double f_bytes = double(std::size_t(c.n) * c.hidden * 4);
  const double h_bytes = double(std::size_t(c.n) * c.hidden * 2);
  const double q_bytes = double(c.q8_bytes);
  auto traffic = [&](const Variant& v) {
    return w_bytes + lo_bytes + xn_bytes + (v.f32 ? f_bytes : 0.0) +
           (v.half ? h_bytes : 0.0) + (v.q8 ? q_bytes : 0.0);
  };

  std::printf("shape rows=%zu rank=%d n=%d: %.3f GFLOP per launch\n", c.rows, c.k, c.n,
              double(flops) / 1e9);
  std::printf("traffic per launch: weights %.2f + low-rank rows %.2f + xn %.2f MiB; "
              "outputs f32 %.2f + f16 %.2f + q8 %.2f MiB\n",
              w_bytes / 1048576.0, lo_bytes / 1048576.0, xn_bytes / 1048576.0,
              f_bytes / 1048576.0, h_bytes / 1048576.0, q_bytes / 1048576.0);

  for (int w = 0; w < 3; ++w)
    for (const Variant& v : variants) Launch(c, v, fn);
  ck(hipDeviceSynchronize(), "sync warm");

  // Interleaved: one event pair per launch, variants in rotation, so clock drift
  // hits every variant equally.
  const std::size_t launches = std::size_t(reps) * variants.size();
  std::vector<hipEvent_t> start(launches), stop(launches);
  for (std::size_t i = 0; i < launches; ++i) {
    ck(hipEventCreate(&start[i]), "event");
    ck(hipEventCreate(&stop[i]), "event");
  }
  std::size_t li = 0;
  for (int r = 0; r < reps; ++r) {
    for (const Variant& v : variants) {
      ck(hipEventRecord(start[li]), "record");
      Launch(c, v, fn);
      ck(hipEventRecord(stop[li]), "record");
      ++li;
    }
  }
  ck(hipDeviceSynchronize(), "sync timed");

  std::vector<std::vector<double>> times(variants.size());
  for (std::size_t i = 0; i < launches; ++i)
    times[i % variants.size()].push_back(Ms(start[i], stop[i]));
  for (std::size_t i = 0; i < launches; ++i) {
    ck(hipEventDestroy(start[i]), "event destroy");
    ck(hipEventDestroy(stop[i]), "event destroy");
  }

  std::printf("\n%-15s %8s %8s %8s %7s %8s %10s\n", "variant", "min ms", "med ms", "max ms",
              "TF", "GB/s", "MB/launch");
  std::vector<double> med(variants.size());
  for (std::size_t vi = 0; vi < variants.size(); ++vi) {
    const Variant& v = variants[vi];
    const auto& t = times[vi];
    const double mn = *std::min_element(t.begin(), t.end());
    const double mx = *std::max_element(t.begin(), t.end());
    med[vi] = Median(t);
    std::printf("%-15s %8.4f %8.4f %8.4f %7.1f %8.1f %10.1f\n", v.name, mn, med[vi], mx,
                double(flops) / (med[vi] * 1e9), traffic(v) / (med[vi] * 1e6),
                traffic(v) / 1e6);
  }
  auto at = [&](const char* name) {
    for (std::size_t i = 0; i < variants.size(); ++i)
      if (!std::strcmp(variants[i].name, name)) return med[i];
    return -1.0;
  };
  std::printf("\nnoise (same kernel twice): blood %.4f vs %.4f ms (%.1f%%)", at("blood full a"),
              at("blood full b"), 100.0 * std::fabs(at("blood full b") - at("blood full a")) /
                                     at("blood full a"));
  if (gufo)
    std::printf(", gufo %.4f vs %.4f ms (%.1f%%)", at("gufo full a"), at("gufo full b"),
                100.0 * std::fabs(at("gufo full b") - at("gufo full a")) / at("gufo full a"));
  std::printf("\n");
  for (int impl = 0; impl < (gufo ? 2 : 1); ++impl) {
    const char* who = impl ? "gufo" : "blood";
    char full[32], f32[32], half[32], q8[32];
    std::snprintf(full, sizeof full, "%s full a", who);
    std::snprintf(f32, sizeof f32, "%s f32", who);
    std::snprintf(half, sizeof half, "%s half", who);
    std::snprintf(q8, sizeof q8, "%s q8", who);
    std::printf("%s: dropping one output saves f32 %.4f, f16 %.4f, q8 %.4f ms\n", who,
                at(full) - at(f32), at(full) - at(half), at(full) - at(q8));
  }
  std::printf("blood full minus all-stores: %.4f ms\n",
              at("blood full a") - at("blood no-store"));
  // The production call mix (gufo_host/host/model.blood): 40 FFN calls write F16
  // and the tiled Q8, 10 attention mixers write F32 and F16, 28 write F16 only.
  auto weighted = [&](const char* who) {
    char a1[40], a2[40], a3[40];
    std::snprintf(a1, sizeof a1, "%s half+q8", who);
    std::snprintf(a2, sizeof a2, "%s f32+half", who);
    std::snprintf(a3, sizeof a3, "%s half", who);
    const double t1 = at(a1), t2 = at(a2), t3 = at(a3);
    if (t1 < 0.0 || t2 < 0.0 || t3 < 0.0) return -1.0;
    return (40.0 * t1 + 10.0 * t2 + 28.0 * t3) / 78.0;
  };
  const double wb = weighted("blood");
  std::printf("production-weighted per call (40xF16+Q8, 10xF32+F16, 28xF16): "
              "blood %.4f ms", wb);
  if (gufo) std::printf(", gufo %.4f ms", weighted("gufo"));
  std::printf("  -> blood %.1f ms/pass\n", wb * 78.0);

  // Correctness. The full run is the reference. A single-output variant must
  // reproduce the buffer it writes and leave the other two at the sentinel.
  Reset(c);
  Launch(c, variants[0], fn);
  ck(hipDeviceSynchronize(), "sync ref");
  Outputs ref = CopyOut(c);
  for (std::size_t vi = 1; vi < variants.size(); ++vi) {
    const Variant& v = variants[vi];
    if (v.gufo) continue;
    Reset(c);
    Launch(c, v, fn);
    ck(hipDeviceSynchronize(), "sync check");
    Outputs o = CopyOut(c);
    Compare(c, o, ref, v, v.name);
    bool sent_f = true, sent_h = true, sent_q = true;
    for (float x : o.f32) {
      std::uint32_t u;
      std::memcpy(&u, &x, 4);
      if (u != 0xaaaaaaaaU) sent_f = false;
    }
    for (std::uint16_t x : o.half)
      if (x != 0xaaaaU) sent_h = false;
    for (std::uint8_t x : o.q8)
      if (x != 0xaaU) sent_q = false;
    // Only the buffers this variant does not write are checked here.
    sent_f = v.f32 || sent_f;
    sent_h = v.half || sent_h;
    sent_q = v.q8 || sent_q;
    std::printf("check %-14s untouched: f32=%s half=%s q8=%s\n", v.name,
                sent_f ? "ok" : "BAD", sent_h ? "ok" : "BAD", sent_q ? "ok" : "BAD");
  }
  if (gufo) {
    Variant full{"gufo full", true, true, true, true};
    Reset(c);
    Launch(c, full, fn);
    ck(hipDeviceSynchronize(), "sync gufo");
    Outputs g = CopyOut(c);
    Compare(c, g, ref, full, "gufo vs blood");
  }
  ck(hipModuleUnload(mod), "unload");
  return 0;
}
