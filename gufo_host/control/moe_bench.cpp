// Bench of routed MoE candidates on real expert weights.
//   moe-bench SHARD TOKENS ROUNDS [LAYER GATE_TYPE GATE UP DOWN_TYPE DOWN]...
// Offsets come from `vein tensors`. Every variant's output is compared before
// its time counts: bit for bit with Gufo's slot-order route for the F16
// kernels, and against the CPU dequantiser for one candidate per arithmetic.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h"

namespace q = gufo::models::qwen4exp::rocm;
extern "C" int qwen4exp_mmq_q5_K_moe_raw(const void*, const float*, const int32_t*, float*, int, int,
                                         int, int, int, hipStream_t);
void MoeRefDequant(int type, const void* src, float* dst, std::size_t k);

using u8 = std::uint8_t; using u16 = std::uint16_t; using u32 = std::uint32_t; using u64 = std::uint64_t;
using i32 = std::int32_t;
constexpr u64 E = 256, U = 8, FF = 512, HID = 2048;

static void Ok(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "FAILED: %s\n", what); std::exit(1); }
}
static void Hip(hipError_t e, const char* what) { Ok(e == hipSuccess, what); }
static u64 Next(u64& s) {
  u64 z = (s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
static u16 Activation(u64 r) {
  return static_cast<u16>(((r & 1) << 15) | ((7 + ((r >> 1) % 8)) << 10) | ((r >> 4) & 1023));
}
static void* Dev(std::size_t n) { void* p; Hip(hipMalloc(&p, n), "hipMalloc"); Hip(hipMemset(p, 0, n), "memset"); return p; }
template <typename T> static void* DevFrom(const std::vector<T>& v) {
  void* p = Dev(v.size() * sizeof(T));
  Hip(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "upload"); return p;
}
template <typename T> static std::vector<T> Host(const void* p, std::size_t n) {
  std::vector<T> v(n); Hip(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost), "download"); return v;
}
static std::vector<u8> Load(const char* path, const char* off, std::size_t n) {
  char* end = nullptr;
  const unsigned long long offset = std::strtoull(off, &end, 10);
  Ok(end != off && *end == '\0', "offset");
  std::vector<u8> v(n); std::ifstream f(path, std::ios::binary);
  Ok(bool(f), "open weights");
  f.seekg(static_cast<std::streamoff>(offset));
  Ok(bool(f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n))), "read weights"); return v;
}
static void Sync() { Hip(hipDeviceSynchronize(), "sync"); Hip(hipGetLastError(), "last error"); }
static u64 RowBytes(int type, u64 k) { return k / 256 * (type == 12 ? 144 : type == 13 ? 176 : 210); }
static std::vector<u16> Rows(const void* p, u64 slots, u64 stride) {  // drop the padding between rows
  const auto a = Host<u16>(p, slots * stride);
  if (stride == HID) return a;
  std::vector<u16> v(slots * HID);
  for (u64 s = 0; s < slots; ++s) std::copy_n(a.begin() + s * stride, HID, v.begin() + s * HID);
  return v;
}

static void Layer(const char* path, u64 n, int rounds, bool skew, char** a) {
  const int gt = std::atoi(a[1]), dt = std::atoi(a[4]);
  void *g = DevFrom(Load(path, a[2], E * FF * RowBytes(gt, HID))),
       *u = DevFrom(Load(path, a[3], E * FF * RowBytes(gt, HID)));
  const auto down_w = Load(path, a[5], E * HID * RowBytes(dt, FF));
  void* d = DevFrom(down_w);
  u64 seed = 0x5EED;
  std::vector<u16> x(n * HID);
  for (auto& v : x) v = Activation(Next(seed));
  // routing: uniform, or expert e drawn with weight 1 / (e + 8)
  std::vector<double> cdf(E); double tot = 0;
  for (u64 e = 0; e < E; ++e) cdf[e] = (tot += skew ? 1.0 / double(e + 8) : 1.0);
  std::vector<i32> ids; std::vector<u32> counts(E);
  for (u64 t = 0; t < n; ++t)
    for (u64 have = 0; have < U;) {
      const double r = double(Next(seed) >> 11) / 9007199254740992.0 * tot;
      const i32 e = i32(std::min<u64>(E - 1, std::lower_bound(cdf.begin(), cdf.end(), r) - cdf.begin()));
      if (std::find(ids.end() - std::ptrdiff_t(have), ids.end(), e) != ids.end()) continue;
      ids.push_back(e); ++counts[e]; ++have;
    }
  std::vector<i32> tiles;
  for (u32 e = 0; e < E; ++e)
    for (u32 j = 0; j < (counts[e] + 127) / 128; ++j) tiles.push_back(i32(e | (j << 16)));
  const u32 nt = u32(tiles.size());
  const u64 slots = n * U, compact = q::RoutedCompactRows(slots, E), pad = HID + 128;
  void *dx = DevFrom(x), *di = DevFrom(ids), *dc = DevFrom(counts), *dt_ = DevFrom(tiles),
       *db = Dev((E + 1) * 4), *cur = Dev(E * 4), *rt = Dev(compact * 4), *rs = Dev(compact * 4),
       *up = Dev(compact * FF * 2), *upp = Dev(compact * FF * 2), *out = Dev(slots * pad * 2),
       *fout = Dev(slots * HID * 4);
  const auto I = [](void* p) { return static_cast<const i32*>(p); };
  const auto H = [](void* p) { return static_cast<__half*>(p); };
  q::RoutedCompact(I(di), static_cast<const u32*>(dc), static_cast<i32*>(db), static_cast<i32*>(cur),
                   static_cast<i32*>(rt), static_cast<i32*>(rs), u32(n), U, E, nullptr);
  const auto gwt = static_cast<q::WeightType>(gt), dwt = static_cast<q::WeightType>(dt);
  const auto pair = [&](bool in_place) {
    return q::RoutedGatedF16Gemm(g, u, gwt, H(dx), I(dt_), nt, I(db), I(rt), in_place ? nullptr : I(rs),
                                 H(in_place ? upp : up), FF, HID, nullptr, 0);
  };
  const auto gufo = [&](bool in_place, u64 stride) {
    return q::RoutedF16Gemm(d, dwt, H(in_place ? upp : up), I(dt_), nt, 128, I(db), in_place ? nullptr : I(rs),
                            I(rs), nullptr, nullptr, H(out), HID, FF, nullptr, 0, stride);
  };
  Ok(pair(false) && pair(true), "pair"); Sync();
  // llama.cpp's kernel takes F32 rows, one expert each
  const auto uph = Host<u16>(up, slots * FF); std::vector<float> upf(uph.size());
  for (std::size_t i = 0; i < uph.size(); ++i) { __half h; std::memcpy(&h, &uph[i], 2); upf[i] = __half2float(h); }
  void* fx = DevFrom(upf);
  qwen4exp_mmq_set_routed_max_expert_rows(int(*std::max_element(counts.begin(), counts.end())));
  qwen4exp_mmq_set_routed_tile_cols(qwen4exp_mmq_routed_tile_cols_for_counts(counts.data(), int(E)));
  const auto llama = [&] {
    return (dt == 13 ? qwen4exp_mmq_q5_K_moe_raw : qwen4exp_mmq_q6_K_moe_raw)(
               d, static_cast<const float*>(fx), I(di), static_cast<float*>(fout), HID, FF, int(slots), E, 1, nullptr) == 0;
  };
  struct V { std::string name; std::function<bool()> run; u64 stride; double flops; std::vector<double> ms; bool same; };
  const double fd = 2.0 * double(FF * HID) * double(slots);
  std::vector<V> v;
  const auto add = [&](std::string name, std::function<bool()> f, u64 stride, double fl) { v.push_back({name, f, stride, fl, {}, true}); };
  add("down gufo slots (vein today)", [&] { return gufo(false, HID); }, HID, fd);
  add("down gufo slots padded", [&] { return gufo(false, pad); }, pad, fd);
  add("down gufo in-place", [&] { return gufo(true, HID); }, HID, fd);
  add("down gufo in-place padded", [&] { return gufo(true, pad); }, pad, fd);
  add("down llama.cpp int8", llama, 0, fd);
  add("pair gufo slots (vein today)", [&] { return pair(false); }, 0, 2 * fd);
  add("pair gufo in-place", [&] { return pair(true); }, 0, 2 * fd);
  add("both slots (vein today)", [&] { return pair(false) && gufo(false, HID); }, HID, 3 * fd);
  add("both in-place padded (gufo)", [&] { return pair(true) && gufo(true, pad); }, pad, 3 * fd);
  // outputs first: nothing is timed until it is known to be right
  Ok(gufo(false, HID), "reference"); Sync();
  const auto want = Rows(out, slots, HID);
  bool all = true;
  for (auto& c : v) {
    if (c.stride == 0) continue;
    Hip(hipMemset(out, 0xFF, slots * pad * 2), "poison");
    Ok(c.run(), c.name.c_str()); Sync();
    c.same = Rows(out, slots, c.stride) == want; all &= c.same;
  }
  // CPU check of 256 (slot, row) samples: both arithmetics against F64 dots
  Ok(llama(), "llama"); Sync();
  const auto fo = Host<float>(fout, slots * HID);
  double peak = 0, eg = 0, el = 0; std::vector<float> w(FF);
  for (int s = 0; s < 256; ++s) {
    const u64 slot = Next(seed) % slots, r = Next(seed) % HID; double acc = 0;
    MoeRefDequant(dt, down_w.data() + (u64(ids[slot]) * HID + r) * RowBytes(dt, FF), w.data(), FF);
    for (u64 k = 0; k < FF; ++k) acc += double(w[k]) * upf[slot * FF + k];
    __half h; std::memcpy(&h, &want[slot * HID + r], 2);
    peak = std::max(peak, std::fabs(acc)); eg = std::max(eg, std::fabs(acc - __half2float(h)));
    el = std::max(el, std::fabs(acc - fo[slot * HID + r]));
  }
  std::printf("\nblk.%s down %s, %llu tokens, %s routing, %u tiles, worst error/peak: f16 %.1e llama int8 %.1e\n", a[0],
              dt == 13 ? "Q5_K" : "Q6_K", (unsigned long long)n, skew ? "skewed" : "uniform", nt, eg / peak, el / peak);
  constexpr int kBatch = 6;
  for (int r = -1; r < rounds; ++r)
    for (std::size_t i = 0; i < v.size(); ++i) {
      auto& c = v[(i + std::size_t(r + 1)) % v.size()];
      const auto t0 = std::chrono::steady_clock::now();
      for (int b = 0; b < kBatch; ++b) Ok(c.run(), c.name.c_str());
      Sync();
      if (r >= 0) c.ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kBatch);
    }
  for (auto& c : v) {
    std::sort(c.ms.begin(), c.ms.end()); const double m = c.ms[c.ms.size() / 2];
    std::printf("  %-30s %7.3f ms [%.3f-%.3f] %6.1f TF %s\n", c.name.c_str(), m, c.ms.front(), c.ms.back(),
                c.flops / m / 1e9, c.stride == 0 ? "" : c.same ? "bit-identical" : "MISMATCH");
  }
  for (void* p : {g, u, d, dx, di, dc, dt_, db, cur, rt, rs, up, upp, out, fout, fx}) Hip(hipFree(p), "free");
  Ok(all, "a variant's output differs from Gufo's");
}

int main(int argc, char** argv) {
  if (argc < 10 || (argc - 4) % 6 != 0) { std::fprintf(stderr, "usage: moe-bench SHARD TOKENS ROUNDS [LAYER GT GATE UP DT DOWN]...\n"); return 2; }
  Ok(qwen4exp_mmq_init(0) == 0, "mmq init");
  for (int i = 4; i + 5 < argc; i += 6)
    for (bool skew : {false, true}) Layer(argv[1], std::strtoull(argv[2], nullptr, 10), std::atoi(argv[3]), skew, argv + i);
}
