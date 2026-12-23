// C++ control for host.blood: same inputs, same library, same call order and
// timing. Output hashes must equal the Blood host's.
// cpp-host MOE_GATE_OFF MOE_UP_OFF QKV_OFF SSM_OFF SHARD1 SHARD2 [tokens] [reps]
// (tensor offsets come from `vein tensors`, so no GGUF parser is needed here).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

extern "C" {
std::uint64_t gk_q8_bytes(std::uint64_t, std::uint64_t);
void gk_quantize_q8(const void*, void*, std::uint64_t, std::uint64_t);
std::int32_t gk_dense_q8(const void*, const void*, void*, std::uint64_t, std::uint64_t, std::uint64_t);
std::uint64_t gk_compact_rows(std::uint64_t, std::uint64_t);
void gk_compact(const void*, const void*, void*, void*, void*, void*, std::uint32_t, std::uint32_t,
                std::uint32_t);
std::uint64_t gk_q8_1_bytes(std::uint64_t, std::uint64_t);
std::int32_t gk_quantize_q8_1(const void*, void*, std::uint64_t, std::uint64_t);
std::int32_t gk_gdn(const float*, const float*, const float*, const float*, const float*,
                    const float*, float*, float*, float*, float*, void*, std::uint32_t, float,
                    std::uint32_t);
std::int32_t gk_gdn_decode(const float*, const float*, const float*, const float*, const float*,
                           const float*, const float*, float*, float*, float*, float*, float*,
                           float*, float*, std::uint32_t, float, std::uint32_t, std::uint32_t);
std::int32_t gk_dense_q8_vec(const void*, const void*, const void*, void*, std::uint64_t,
                             std::uint64_t, std::uint64_t);
std::int32_t gk_moe_gated(const void*, const void*, std::uint32_t, const void*, const void*,
                          std::uint32_t, const void*, const void*, const void*, void*, std::uint64_t,
                          std::uint64_t);
}

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

static void Ok(int rc, const char* what) {
  if (rc != 0) {
    std::fprintf(stderr, "%s failed: %d\n", what, rc);
    std::exit(1);
  }
}
static u64 Next(u64& s) {
  s += 0x9E3779B97F4A7C15ull;
  u64 z = s;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
static u16 Activation(u64 r) {
  return static_cast<u16>(((r & 1) << 15) | ((7 + ((r >> 1) % 8)) << 10) | ((r >> 4) & 1023));
}
static void* Dev(std::size_t n) {
  void* p = nullptr;
  Ok(hipMalloc(&p, n), "hipMalloc");
  return p;
}
template <typename T>
static void* DevFrom(const std::vector<T>& v) {
  void* p = Dev(v.size() * sizeof(T));
  Ok(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
  return p;
}
static std::vector<u8> Load(const char* path, const char* off, std::size_t n) {
  std::vector<u8> v(n);
  std::ifstream f(path, std::ios::binary);
  f.seekg(static_cast<std::streamoff>(std::strtoull(off, nullptr, 10)));
  if (!f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n))) Ok(-1, "read");
  return v;
}
static void Sync() {
  Ok(hipDeviceSynchronize(), "sync");
  Ok(hipGetLastError(), "last error");
}
static u64 Now() {
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count());
}

template <typename F>
static void Measure(const char* name, double flops, u64 reps, void* y, std::size_t bytes, F launch) {
  std::vector<u64> one;
  for (u64 i = 0; i < reps + 3; ++i) {
    const u64 t0 = Now();
    Ok(launch(), name);
    Sync();
    if (i >= 3) one.push_back(Now() - t0);
  }
  const u64 t0 = Now();
  for (u64 i = 0; i < reps; ++i) Ok(launch(), name);
  const u64 t1 = Now();
  Sync();
  const u64 t2 = Now();
  std::vector<u32> h(bytes / 4);
  Ok(hipMemcpy(h.data(), y, bytes, hipMemcpyDeviceToHost), "download");
  u64 hash = 0xCBF29CE484222325ull;
  for (u32 w : h) hash = (hash ^ w) * 0x100000001B3ull;
  std::sort(one.begin(), one.end());
  const double m = static_cast<double>(one[one.size() / 2]);
  std::printf("%s one_ms=%.4f tflops=%.2f batched_tflops=%.2f enqueue_us=%.2f hash=%llu\n", name,
              m / 1e6, flops / m / 1e3, flops / (double(t2 - t0) / reps) / 1e3,
              double(t1 - t0) / reps / 1e3, static_cast<unsigned long long>(hash));
}

static void Dense(const char* path, const char* off, const char* name, u64 m, u64 k, u64 n, u64 reps) {
  const auto w = Load(path, off, m * k / 32 * 34);
  std::vector<u32> x(n * k);
  u64 s = 0x5EED;
  for (auto& v : x) {
    const u32 h = Activation(Next(s));
    v = ((h & 0x8000u) << 16) | ((((h >> 10) & 31u) + 112u) << 23) | ((h & 1023u) << 13);
  }
  void *dw = DevFrom(w), *dx = DevFrom(x), *dq = Dev(gk_q8_bytes(n, k)), *dy = Dev(n * m * 4);
  gk_quantize_q8(dx, dq, n, k);
  Sync();
  Measure(name, 2.0 * double(m) * double(k) * double(n), reps, dy, n * m * 4,
          [&] { return gk_dense_q8(dw, dq, dy, n, m, k); });
  for (void* p : {dw, dx, dq, dy}) Ok(hipFree(p), "free");
}

static void Moe(char** a, u64 n, u64 reps) {
  constexpr u64 m = 512, k = 2048, E = 256, U = 8;
  const auto wg = Load(a[5], a[1], E * m * (k / 256) * 144);
  const auto wu = Load(a[5], a[2], E * m * (k / 256) * 144);
  std::vector<u16> x(n * k);
  u64 s = 0x5EED;
  for (auto& v : x) v = Activation(Next(s));
  std::vector<u32> ids, counts(E), tiles;
  for (u64 t = 0; t < n; ++t)
    for (u64 have = 0; have < U;) {
      const u32 e = static_cast<u32>(Next(s) % E);
      const auto b = ids.end() - static_cast<std::ptrdiff_t>(have);
      if (std::find(b, ids.end(), e) != ids.end()) continue;
      ids.push_back(e);
      ++counts[e];
      ++have;
    }
  for (u32 e = 0; e < E; ++e)
    for (u32 j = 0; j < (counts[e] + 127) / 128; ++j) tiles.push_back(e | (j << 16));
  const u64 slots = n * U, compact = gk_compact_rows(slots, E);
  void *dg = DevFrom(wg), *du = DevFrom(wu), *dx = DevFrom(x), *di = DevFrom(ids),
       *dc = DevFrom(counts), *dt = DevFrom(tiles), *db = Dev((E + 1) * 4), *dcur = Dev(E * 4),
       *drt = Dev(compact * 4), *drs = Dev(compact * 4), *dy = Dev(slots * m * 2);
  gk_compact(di, dc, db, dcur, drt, drs, static_cast<u32>(n), U, E);
  Sync();
  Measure("blk.0.moe_gate_up_swiglu", 4.0 * double(m * k) * double(slots), reps, dy, slots * m * 2,
          [&] {
            return gk_moe_gated(dg, du, 12, dx, dt, static_cast<u32>(tiles.size()), db, drt, drs, dy,
                                m, k);
          });
  for (void* p : {dg, du, dx, di, dc, dt, db, dcur, drt, drs, dy}) Ok(hipFree(p), "free");
}

// The decode GEMV against the prefill GEMM on the same real weights and the same
// activation row: the decode path is a different kernel, so this is the check
// that it computes the same thing.
static void Gemv(const char* path, const char* off, const char* name, u64 m, u64 k) {
  const auto w = Load(path, off, m * k / 32 * 34);
  std::vector<u32> x(k);
  u64 s = 0x5EED;
  for (auto& v : x) {
    const u32 h = Activation(Next(s));
    v = ((h & 0x8000u) << 16) | ((((h >> 10) & 31u) + 112u) << 23) | ((h & 1023u) << 13);
  }
  // prefill path: 128 rows, row 0 is the token under test
  std::vector<u32> xt(128 * k, 0u);
  std::copy(x.begin(), x.end(), xt.begin());
  for (u64 r = 1; r < 128; ++r)
    for (u64 j = 0; j < k; ++j) xt[r * k + j] = 0x3F800000u + u32(r * 7 + j);  // nonzero junk
  void* dw = DevFrom(w);
  void* dxt = DevFrom(xt);
  void* dqt = Dev(gk_q8_bytes(128, k));
  void* dpt = Dev(128 * m * 4);
  gk_quantize_q8(dxt, dqt, 128, k);
  Ok(gk_dense_q8(dw, dqt, dpt, 128, m, k), "prefill gemm");
  // decode path: one row, q8_1 layout
  void* dx1 = DevFrom(x);
  void* dq1 = Dev(gk_q8_1_bytes(1, k));
  void* dv = Dev(m * 4);
  Ok(gk_quantize_q8_1(dx1, dq1, 1, k), "quantize q8_1");
  Ok(gk_dense_q8_vec(dw, nullptr, dq1, dv, m, 1, k), "decode gemv");
  Sync();
  std::vector<float> pv(m), vv(m);
  Ok(hipMemcpy(pv.data(), dpt, m * 4, hipMemcpyDeviceToHost), "copy");
  Ok(hipMemcpy(vv.data(), dv, m * 4, hipMemcpyDeviceToHost), "copy");
  double worst = 0.0, mag = 0.0;
  u64 bad = 0;
  for (u64 i = 0; i < m; ++i) {
    const double d = std::fabs(pv[i] - vv[i]), a = std::fabs(pv[i]);
    if (a > mag) mag = a;
    if (d > worst) worst = d;
    if (d > 1e-3 * (a > 1.0 ? a : 1.0)) ++bad;
  }
  std::printf("%-34s decode-vs-prefill worst %.3e of peak %.3f (%llu/%llu rows off)\n", name, worst,
              mag, static_cast<unsigned long long>(bad), static_cast<unsigned long long>(m));
  for (void* p : {dw, dxt, dqt, dpt, dx1, dq1, dv}) Ok(hipFree(p), "free");
}

// The recurrent step on both routes. The batch (decode) route caps its token
// count at kSsmConvTokensPerThread, so the two cannot be compared on one long
// call: instead prefill 1088 tokens, take one decode step from that state with
// the 1089th token, and compare against the last row (and state) of a 1089-token
// prefill. Same inputs, same arithmetic, two kernels.
static void GdnStep(const char* path, const char* off_conv, const char* off_a, const char* off_dt,
                    const char* off_norm, u64 n) {
  constexpr u64 kRows = 12288, kChannels = 8192, kV = 4096, kHd = 128;
  const auto conv = Load(path, off_conv, 4 * kChannels * 4);
  const auto a_w = Load(path, off_a, 32 * 4);
  const auto dt_w = Load(path, off_dt, 32 * 4);
  const auto norm = Load(path, off_norm, kHd * 4);
  u64 seed = 0x1234;
  std::vector<float> qkv((n + 1) * kRows), ab((n + 1) * 64);
  for (auto& v : qkv) v = Activation(Next(seed)) / 2147483648.0f - 1.0f;
  for (auto& v : ab) v = Activation(Next(seed)) / 2147483648.0f * 0.5f;
  const u64 conv_bytes = 3 * kChannels * 4, state_bytes = 32 * kHd * kHd * 4,
            scratch = (n + 5) * kChannels * 4;
  void *dqkv = DevFrom(qkv), *dab = DevFrom(ab), *dconv = DevFrom(conv), *da = DevFrom(a_w),
       *ddt = DevFrom(dt_w), *dnorm = DevFrom(norm);
  struct Side {
    void *conv_state, *conv_scratch, *raw, *state, *out;
  };
  auto make = [&](u64 rows) {
    Side x{Dev(conv_bytes), Dev(scratch), Dev(rows * kV * 4), Dev(state_bytes),
           Dev(rows * kV * 4)};
    Ok(hipMemset(x.conv_state, 0, conv_bytes), "memset");
    Ok(hipMemset(x.state, 0, state_bytes), "memset");
    return x;
  };
  const auto prefill = [&](Side& x, u64 rows) {
    return gk_gdn(static_cast<const float*>(dqkv), static_cast<const float*>(dab),
                  static_cast<const float*>(dconv), static_cast<const float*>(da),
                  static_cast<const float*>(ddt), static_cast<const float*>(dnorm),
                  static_cast<float*>(x.conv_state), static_cast<float*>(x.conv_scratch),
                  static_cast<float*>(x.raw), static_cast<float*>(x.state),
                  reinterpret_cast<__half*>(x.out), static_cast<std::uint32_t>(rows), 1e-06f, kV);
  };
  Side short_run = make(n), long_run = make(n + 1), step = make(1);
  Ok(prefill(short_run, n), "prefill 1088");
  Ok(hipMemcpy(step.conv_state, short_run.conv_state, conv_bytes, hipMemcpyDeviceToDevice), "state");
  Ok(hipMemcpy(step.state, short_run.state, state_bytes, hipMemcpyDeviceToDevice), "state");
  Ok(prefill(long_run, n + 1), "prefill 1089");
  // the decode route starts from the 1088-token state and sees the 1089th token
  // qn and kn are written by the batch route's prep kernel: passing nullptr
  // here hangs the GPU (observed 2026-12-23, amdgpu reset(9)), so they are
  // allocated even though this check never reads them.
  void* dqn = Dev(kRows * 4);
  void* dkn = Dev(kRows * 4);
  Ok(gk_gdn_decode(static_cast<const float*>(dqkv) + n * kRows,
                   static_cast<const float*>(dqkv) + n * kRows + kChannels,
                   static_cast<const float*>(dab), static_cast<const float*>(dconv),
                   static_cast<const float*>(da), static_cast<const float*>(ddt),
                   static_cast<const float*>(dnorm), static_cast<float*>(step.conv_state),
                   static_cast<float*>(step.conv_scratch), static_cast<float*>(dqn),
                   static_cast<float*>(dkn), static_cast<float*>(step.raw),
                   static_cast<float*>(step.state), static_cast<float*>(step.out), 1, 1e-06f, kRows,
                   kRows),
     "decode gdn");
  Ok(hipFree(dqn), "free");
  Ok(hipFree(dkn), "free");
  Sync();
  std::vector<__half> pet(kV);
  std::vector<float> step_out(kV);
  Ok(hipMemcpy(pet.data(), static_cast<const char*>(long_run.out) + n * kV * 2, kV * 2,
               hipMemcpyDeviceToHost),
     "copy");
  Ok(hipMemcpy(step_out.data(), step.out, kV * 4, hipMemcpyDeviceToHost), "copy");
  std::vector<float> pl(state_bytes / 4), sl(state_bytes / 4);
  Ok(hipMemcpy(pl.data(), long_run.state, state_bytes, hipMemcpyDeviceToHost), "copy");
  Ok(hipMemcpy(sl.data(), step.state, state_bytes, hipMemcpyDeviceToHost), "copy");
  double worst = 0.0, peak = 0.0, sworst = 0.0, speak = 0.0;
  u64 off = 0;
  for (u64 i = 0; i < kV; ++i) {
    const double e = __half2float(pet[i]), g = step_out[i];
    if (std::fabs(e) > peak) peak = std::fabs(e);
    if (std::fabs(e - g) > worst) worst = std::fabs(e - g);
    if (std::fabs(e - g) > 1e-3 * (std::fabs(e) > 1.0 ? std::fabs(e) : 1.0)) ++off;
  }
  for (std::size_t i = 0; i < pl.size(); ++i) {
    if (std::fabs(pl[i]) > speak) speak = std::fabs(pl[i]);
    if (std::fabs(pl[i] - sl[i]) > sworst) sworst = std::fabs(pl[i] - sl[i]);
  }
  std::printf("gdn step after %llu tokens: row worst %.3e of peak %.3f (%llu/%llu off), state "
              "worst %.3e of %.3f\n",
              static_cast<unsigned long long>(n), worst, peak,
              static_cast<unsigned long long>(off), static_cast<unsigned long long>(kV), sworst,
              speak);
  for (auto* q : {dqkv, dab, dconv, da, ddt, dnorm}) Ok(hipFree(q), "free");
  for (auto& x : {short_run, long_run, step})
    for (void* q : {x.conv_state, x.conv_scratch, x.raw, x.state, x.out}) Ok(hipFree(q), "free");
}

int main(int argc, char** argv) {
  if (argc < 7) return 2;
  const u64 n = argc > 7 ? std::strtoull(argv[7], nullptr, 10) : 2048;
  const u64 reps = argc > 8 ? std::strtoull(argv[8], nullptr, 10) : 50;
  Moe(argv, n, reps);
  Dense(argv[5], argv[3], "blk.0.attn_qkv_gate.weight", 12288, 2048, n, reps);
  Dense(argv[5], argv[4], "blk.0.ssm_out.weight", 2048, 4096, n, reps);
  if (argc > 9) GdnStep(argv[5], argv[9], argv[10], argv[11], argv[12], 1088);
  Gemv(argv[5], argv[3], "blk.0.attn_qkv_gate.weight", 12288, 2048);
  Gemv(argv[5], argv[4], "blk.0.ssm_out.weight", 2048, 4096);
}
