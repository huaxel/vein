// Fails when a host call that can use a Blood kernel is slower than the Gufo
// kernel it would otherwise use.
//   route_bench ROUNDS [NAME_SUBSTRING]
// Each case times the production gk_* entry point, the Gufo function behind it,
// and Gufo again (A/A) in interleaved rounds on the same synthetic Qwen4-shaped
// inputs. Needs VEIN_BLOOD_DENSE_DIR and VEIN_BLOOD_FFN_DIR.
// exit: 0 pass, 1 slow, wrong or declined route, 2 setup error, 3 too noisy to judge.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "gufo_host/shim_abi.h"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

extern "C" {
std::int32_t gk_dense_f16(const void*, const __half*, float*, std::uint64_t, std::uint64_t,
                          std::uint64_t, std::uint64_t);
std::int32_t gk_small_f16(const void*, const __half*, float*, std::uint64_t, std::uint64_t,
                          std::uint64_t);
std::int32_t gk_hc_down(const void*, const void*, __half*, std::uint32_t);
std::int32_t gk_hc_mix_to(const void*, const __half*, const __half*, float*, __half*, void*,
                          std::uint32_t);
std::uint64_t gk_padded_stride(std::uint64_t, std::uint64_t, std::uint64_t);
std::int32_t gk_moe_gated(std::uint64_t, const void*, const void*, std::uint32_t, const void*,
                          const void*, std::uint32_t, const void*, const void*, const void*, void*,
                          std::uint64_t, std::uint64_t);
std::int32_t gk_moe_down(std::uint64_t, const void*, std::uint32_t, const __half*,
                         const std::int32_t*, std::uint32_t, const std::int32_t*,
                         const std::int32_t*, __half*);
}

namespace q = gufo::models::qwen4exp::rocm;
using u8 = std::uint8_t; using u16 = std::uint16_t; using u32 = std::uint32_t; using u64 = std::uint64_t;
using i32 = std::int32_t;
constexpr u64 kHidden = 2048, kHc = 8192, kRank = 256, kExperts = 256, kUsed = 8, kFfn = 512;
constexpr double kSlower = 0.97;    // speedup below this is a regression
constexpr double kNoise = 0.03;     // A/A further than this from 1 is not a measurement
constexpr double kSampleMs = 8.0;   // launches are batched to about this long

static void Need(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "route_bench: %s failed\n", what); std::exit(2); }
}
static void Hip(hipError_t e, const char* what) { Need(e == hipSuccess, what); }
static u64 g_seed = 0x5EED;
static u32 Rnd() { g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull; return u32(g_seed >> 32); }
static u16 Bits(float f) { const __half h = __float2half(f); u16 u; std::memcpy(&u, &h, 2); return u; }
static float Val(u16 u) { __half h; std::memcpy(&h, &u, 2); return __half2float(h); }

struct Dev {  // device allocation freed at scope exit
  void* p = nullptr;
  explicit Dev(std::size_t n) { Hip(hipMalloc(&p, n), "hipMalloc"); Hip(hipMemset(p, 0, n), "memset"); }
  template <typename T> explicit Dev(const std::vector<T>& v) {
    Hip(hipMalloc(&p, v.size() * sizeof(T)), "hipMalloc");
    Hip(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
  }
  Dev(const Dev&) = delete; Dev& operator=(const Dev&) = delete;
  ~Dev() { (void)hipFree(p); }
  template <typename T> T* as() const { return static_cast<T*>(p); }
};

static std::vector<u8> Noise(std::size_t n) {
  std::vector<u8> v(n); for (auto& b : v) b = u8(Rnd()); return v;
}
static std::vector<u8> Q8Weights(u64 rows, u64 k) {
  auto v = Noise(rows * (k / 32) * 34);
  for (std::size_t i = 0; i < v.size(); i += 34) {
    const u16 d = Bits(0.001f * (1.0f + float(Rnd() & 15) / 16.0f)); std::memcpy(&v[i], &d, 2);
  }
  return v;
}
static std::vector<u8> KWeights(int type, u64 weights) {  // Q4_K 12, Q5_K 13, Q6_K 14
  const std::size_t bytes = type == 12 ? 144 : type == 13 ? 176 : 210, at = type == 14 ? 208 : 0;
  auto v = Noise(weights / 256 * bytes);
  for (std::size_t i = 0; i < v.size(); i += bytes) {
    const u16 d = Bits(0.0001f * (1.0f + float(Rnd() & 15) / 16.0f));
    std::memcpy(&v[i + at], &d, 2);
    if (type != 14) std::memcpy(&v[i + 2], &d, 2);
  }
  return v;
}
static std::vector<u16> Halves(u64 n, float scale) {
  std::vector<u16> v(n); for (auto& h : v) h = Bits(float(i32(Rnd() & 255) - 128) / 128.0f * scale); return v;
}
static std::vector<u8> TiledQ8(u64 n, u64 k) {  // 576-byte tiles: 512 codes, 16 F32 scales
  auto v = Noise(gk_q8_bytes(n, k));
  for (std::size_t i = 0; i + 576 <= v.size(); i += 576)
    for (int j = 0; j < 16; ++j) { const float d = 0.0078125f; std::memcpy(&v[i + 512 + 4 * j], &d, 4); }
  return v;
}
static double Quantile(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end()); return v[std::size_t(p * double(v.size() - 1) + 0.5)];
}

static int g_rounds = 0, g_bad = 0, g_noisy = 0, g_cases = 0;
static const char* g_filter = "";

// `served` runs the Blood kernel directly and says whether it accepted the call.
// `expect` is whether the host is meant to use Blood here by default.
static void Case(const char* name, u64 n, void* out, std::size_t bytes, bool half, bool expect,
                 const std::function<bool()>& host, const std::function<bool()>& gufo,
                 const std::function<bool()>& served) {
  if (std::strstr(name, g_filter) == nullptr) return;
  ++g_cases;
  const auto sync = [] { Hip(hipDeviceSynchronize(), "sync"); };
  const bool accepted = served(); sync();
  std::vector<u8> got[2] = {std::vector<u8>(bytes), std::vector<u8>(bytes)};
  for (int i = 0; i < 2; ++i) {
    Hip(hipMemset(out, 0, bytes), "memset"); Need(i == 0 ? gufo() : host(), name); sync();
    Hip(hipMemcpy(got[i].data(), out, bytes, hipMemcpyDeviceToHost), "download");
  }
  double diff = 0, peak = 0; bool finite = true;
  for (std::size_t i = 0; i < bytes; i += half ? 2 : 4) {
    float v[2];
    for (int s = 0; s < 2; ++s) {
      if (half) { u16 u; std::memcpy(&u, &got[s][i], 2); v[s] = Val(u); } else std::memcpy(&v[s], &got[s][i], 4);
      finite = finite && std::isfinite(v[s]);
    }
    diff = std::max(diff, double(std::fabs(v[0] - v[1]))); peak = std::max(peak, double(std::fabs(v[0])));
  }
  const auto time = [&](const std::function<bool()>& f, int launches) {
    sync(); const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < launches; ++i) Need(f(), name);
    sync();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / launches;
  };
  time(host, 3); time(gufo, 3);
  const int launches = std::max(1, int(kSampleMs / time(gufo, 3)));
  std::vector<double> ms[3], speed, aa;  // 0 Gufo, 1 host, 2 Gufo again
  double median = 0, upper = 0, control = 0; bool noisy = true;
  for (int attempt = 0; attempt < 3 && noisy; ++attempt) {
    for (auto& m : ms) m.clear();
    speed.clear(); aa.clear();
    for (int r = 0; r < g_rounds; ++r)
      for (int i = 0; i < 3; ++i) {
        int j = (i + r) % 3; if ((r / 3) % 2) j = 2 - j;
        ms[j].push_back(time(j == 1 ? host : gufo, launches));
      }
    for (int r = 0; r < g_rounds; ++r) { speed.push_back(ms[0][r] / ms[1][r]); aa.push_back(ms[0][r] / ms[2][r]); }
    median = Quantile(speed, 0.5); upper = Quantile(speed, 0.75); control = Quantile(aa, 0.5);
    noisy = std::fabs(control - 1.0) > kNoise || Quantile(aa, 0.75) - Quantile(aa, 0.25) > 2 * kNoise;
  }
  const char* verdict = "ok";
  if (!finite || peak == 0 || diff > 0.01 * peak) { verdict = "WRONG OUTPUT"; ++g_bad; }
  else if (expect && !accepted) { verdict = "BLOOD DECLINED"; ++g_bad; }
  else if (noisy) { verdict = "NOISY"; ++g_noisy; }
  else if (median < kSlower && upper < kSlower) { verdict = "SLOWER THAN GUFO"; ++g_bad; }
  std::printf("%-26s n=%-5llu default=%-5s gufo=%8.4f ms host=%8.4f ms speedup=%.3f [%.3f %.3f] A/A=%.3f  %s\n",
              name, (unsigned long long)n, expect ? "blood" : "gufo", Quantile(ms[0], 0.5), Quantile(ms[1], 0.5),
              median, Quantile(speed, 0.25), upper, control, verdict);
  std::fflush(stdout);
}

static void DenseQ8(const char* name, u64 n, u64 m, u64 k) {
  if (std::strstr(name, g_filter) == nullptr) return;
  const Dev w(Q8Weights(m, k)), x(TiledQ8(n, k)), y(n * m * 4);
  // Blood's w8a8 tile loses at every size it accepts, so Gufo answers by default.
  Case(name, n, y.p, n * m * 4, false, false, [&] { return gk_dense_q8(w.p, x.p, y.p, n, m, k) == 0; },
       [&] { return q::W8A8Gemm(w.p, x.p, y.as<float>(), n, m, k, nullptr); },
       [&] { return blood_w8a8_gemm(w.p, x.p, y.p, n, m, k, nullptr) == 1; });
}
static void DenseF16(const char* name, u64 n, u64 m, u64 k, bool padded) {
  if (std::strstr(name, g_filter) == nullptr) return;
  const u64 stride = padded ? gk_padded_stride(n, m, k) : 0;
  const Dev w(Halves(m * k, 0.05f)), x(Halves(n * (stride ? stride : k), 1.0f)), y(n * m * 4);
  const auto* h = x.as<const __half>();
  // Only the padded mix_out path beats Gufo, and only from 1024 tokens.
  Case(name, n, y.p, n * m * 4, false, padded && n >= 1024,
       [&] { return gk_dense_f16(w.p, h, y.as<float>(), n, m, k, stride) == 0; },
       [&] { return q::DenseF16Gemm(w.p, h, y.as<float>(), n, m, k, nullptr, stride); },
       [&] { return blood_dense_f16(w.p, h, y.p, n, m, k, stride, nullptr) == 1; });
}
static void SmallF16(const char* name, u64 n, u64 m) {
  if (std::strstr(name, g_filter) == nullptr) return;
  const Dev w(Halves(m * kHidden, 0.05f)), x(Halves(n * kHidden, 1.0f)), y(n * m * 4);
  const auto* h = x.as<const __half>();
  Case(name, n, y.p, n * m * 4, false, n >= 1024,
       [&] { return gk_small_f16(w.p, h, y.as<float>(), n, m, kHidden) == 0; },
       [&] { return q::UnquantizedF16Gemm(w.p, h, y.as<float>(), n, m, kHidden, nullptr); },
       [&] { return blood_small_f16(w.p, h, y.p, n, m, kHidden, nullptr) == 1; });
}
static void Mixers(u64 n) {
  {
    const Dev w(Q8Weights(kRank, kHc)), x(TiledQ8(n, kHc)), y(n * kRank * 2);
    Case("hc_down", n, y.p, n * kRank * 2, true, false,
         [&] { return gk_hc_down(w.p, x.p, y.as<__half>(), u32(n)) == 0; },
         [&] { return q::HcDownF16Gemm(w.p, x.p, y.as<__half>(), n, kRank, kHc, nullptr); },
         [&] { return blood_w8a8_hcdown(w.p, x.p, y.p, n, kRank, kHc, nullptr) == 1; });
  }
  const Dev w(Q8Weights(kHc, kRank)), lo(Halves(n * kRank, 1.0f)), xn(Halves(n * kHc, 1.0f)),
      y(n * kHidden * 2), q8(gk_q8_bytes(n, kHidden));
  for (void* out_q8 : {static_cast<void*>(nullptr), q8.p})
    Case(out_q8 ? "hc_mix half+q8" : "hc_mix half", n, y.p, n * kHidden * 2, true, false,
         [&] { return gk_hc_mix_to(w.p, lo.as<__half>(), xn.as<__half>(), nullptr, y.as<__half>(), out_q8, u32(n)) == 0; },
         [&] { return q::HcMixF16Gemm(w.p, lo.as<__half>(), xn.as<__half>(), nullptr, nullptr, y.as<__half>(), out_q8,
                                      nullptr, n, kHidden, kRank, nullptr); },
         [&] { return blood_hcmix_f16(w.p, lo.p, xn.p, nullptr, y.p, out_q8, n, kHidden, kRank, 0, 0, nullptr) == 1; });
}
// Gate/up + SwiGLU, then gate/up + down: the down kernel reads what the gate wrote.
static void Moe(u32 gate_type, u32 down_type, const std::vector<u64>& tokens) {
  const std::string tag = "moe q" + std::to_string(gate_type - 8) + "k/q" + std::to_string(down_type - 8) + "k";
  if (tag.find(g_filter) == std::string::npos) return;
  const Dev g(KWeights(int(gate_type), kExperts * kFfn * kHidden)), u(KWeights(int(gate_type), kExperts * kFfn * kHidden)),
      d(KWeights(int(down_type), kExperts * kHidden * kFfn));
  void *blood = blood_ffn_ctx_new(), *plain = blood_ffn_ctx_new_gufo();
  for (u64 n : tokens) {
    std::vector<i32> ids, tiles; std::vector<u32> counts(kExperts);
    for (u64 t = 0; t < n; ++t)
      for (u64 have = 0; have < kUsed;) {
        const i32 e = i32(Rnd() % kExperts);
        if (std::find(ids.end() - std::ptrdiff_t(have), ids.end(), e) != ids.end()) continue;
        ids.push_back(e); ++counts[e]; ++have;
      }
    for (u32 e = 0; e < kExperts; ++e)
      for (u32 j = 0; j < (counts[e] + 127) / 128; ++j) tiles.push_back(i32(e | (j << 16)));
    const u32 nt = u32(tiles.size()); const u64 slots = n * kUsed, rows = gk_compact_rows(slots, kExperts);
    const Dev x(Halves(n * kHidden, 1.0f)), di(ids), dc(counts), dt(tiles), bounds((kExperts + 1) * 4),
        cursors(kExperts * 4), rt(rows * 4), rs(rows * 4), up(rows * kFfn * 2), out(slots * kHidden * 2);
    Need(gk_compact(di.p, dc.p, bounds.p, cursors.p, rt.p, rs.p, u32(n), kUsed, kExperts) == 0, "compact");
    const auto gate = [&](void* c) {
      return gk_moe_gated(reinterpret_cast<u64>(c), g.p, u.p, gate_type, x.p, dt.p, nt, bounds.p, rt.p, rs.p, up.p,
                          kFfn, kHidden) == 0;
    };
    const auto down = [&](void* c) {
      return gk_moe_down(reinterpret_cast<u64>(c), d.p, down_type, up.as<__half>(), dt.as<i32>(), nt, bounds.as<i32>(),
                         rs.as<i32>(), out.as<__half>()) == 0;
    };
    const auto served = [&] {
      return blood_moe_gated(blood, g.p, u.p, gate_type, x.p, dt.p, nt, bounds.p, rt.p, rs.p, up.p, kFfn, kHidden,
                             nullptr) == 0 &&
             blood_moe_down(blood, d.p, down_type, up.p, dt.p, nt, bounds.p, rs.p, out.p, nullptr) == 0;
    };
    Case((tag + " gate+down").c_str(), n, out.p, slots * kHidden * 2, true, true,
         [&] { return gate(blood) && down(blood); }, [&] { return gate(plain) && down(plain); }, served);
  }
  blood_ffn_ctx_free(blood); blood_ffn_ctx_free(plain);
}

int main(int argc, char** argv) {
  g_rounds = argc > 1 ? std::atoi(argv[1]) : 0;
  if (argc > 3 || g_rounds < 6) { std::fprintf(stderr, "usage: route_bench ROUNDS(>=6) [NAME_SUBSTRING]\n"); return 2; }
  if (argc == 3) g_filter = argv[2];
  for (const char* v : {"VEIN_BLOOD_DENSE_DIR", "VEIN_BLOOD_FFN_DIR"})
    if (std::getenv(v) == nullptr) { std::fprintf(stderr, "route_bench: %s is not set\n", v); return 2; }
  for (u64 n : {u64{1}, u64{128}, u64{1024}, u64{4096}}) {
    SmallF16("router 257x2048", n, 257);
    SmallF16("ssm_ab 64x2048", n, 64);
  }
  for (u64 n : {u64{128}, u64{1024}, u64{4096}}) {
    Mixers(n);
    DenseQ8("dense_q8 512x2048", n, 512, 2048);
    DenseQ8("dense_q8 2048x4096", n, 2048, 4096);
    DenseQ8("dense_q8 256x8192", n, 256, 8192);
    DenseF16("dense_f16 2048x512", n, 2048, 512, false);
    DenseF16("dense_f16 8192x256", n, 8192, 256, false);
    DenseF16("dense_f16 9216x2048", n, 9216, 2048, false);
    DenseF16("dense_f16 12288x2048", n, 12288, 2048, false);
    DenseF16("dense_f16 2048x4096 pad", n, 2048, 4096, true);
  }
  Moe(12, 13, {128, 1024, 4096});
  Moe(12, 14, {128, 1024, 4096});
  Moe(13, 14, {128, 1024, 4096});
  std::printf("%d cases, %d bad, %d noisy\n", g_cases, g_bad, g_noisy);
  if (g_cases == 0) { std::fprintf(stderr, "route_bench: no case matches '%s'\n", g_filter); return 2; }
  return g_bad ? 1 : g_noisy ? 3 : 0;
}
