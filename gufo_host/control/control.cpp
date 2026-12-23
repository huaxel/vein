// C++ control for host.blood: same inputs, same library, same call order and
// timing. Output hashes must equal the Blood host's.
// cpp-host MOE_GATE_OFF MOE_UP_OFF QKV_OFF SSM_OFF SHARD1 SHARD2 [tokens] [reps]
// (tensor offsets come from `vein tensors`, so no GGUF parser is needed here).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <string>
#include <utility>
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
std::int32_t gk_attn_in(const void*, const __half*, const float*, const float*, float*, float*,
                        __half*, __half*, std::uint32_t, const std::uint32_t*, float);
std::int32_t gk_attend(const float*, const float*, const __half*, const __half*,
                       const std::uint32_t*, std::uint32_t, float*, std::uint32_t);
int qwen4exp_mmq_init(int);
std::int32_t gk_moe_decode(int, const void*, const void*, int, const void*, const float*,
                           const std::int32_t*, float*, float*, std::uint32_t);
std::int32_t gk_attn_prepare(const float*, const float*, const float*, float*, float*, __half*,
                             __half*, std::uint32_t, const std::uint32_t*, float);
std::int32_t gk_attn_decode(const float*, const __half*, const __half*, float*, float*,
                            std::uint32_t, std::uint32_t, const std::uint32_t*);
std::uint64_t gk_padded_stride(std::uint64_t, std::uint64_t, std::uint64_t);
std::int32_t gk_ssm_in(const void*, const __half*, const float*, const float*, float*, float*,
                       std::uint32_t);
std::int32_t gk_gdn(const float*, const float*, const float*, const float*, const float*,
                    const float*, float*, float*, float*, float*, __half*, std::uint32_t, float,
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

// The recurrent step on both routes, built the way the verified layer builds
// it: ssm_in (the real Q8_0 attn_qkv_gate weights) writes the raw projection
// and the convolved rows, and prefill GatedDeltaNet reads the convolved rows
// (`convolved = true`). The batch (decode) route convolves for itself and caps
// its token count at kSsmConvTokensPerThread, so the routes meet through state:
// prefill n tokens, one decode step with token n from that state, held against
// the last row and the state of an (n+1)-token prefill.
//
// History: the first version skipped ssm_in and handed GatedDeltaNet a never
// written conv buffer; both runs of it stalled the GPU long enough to time out
// the display's gfx ring and force two device resets (2026-12-23 18:48/18:49).
// stage 1 = the two prefills only (the layer's own call sequence); stage 2 adds
// the decode step.
static void GdnStep(const char* path, const char* off_w, const char* off_conv, const char* off_a,
                    const char* off_dt, const char* off_norm, u64 n, int stage) {
  constexpr u64 kRows = 12288, kChannels = 8192, kHid = 2048, kV = 4096, kHd = 128;
  const auto w = Load(path, off_w, kRows * kHid / 32 * 34);
  const auto conv = Load(path, off_conv, 4 * kChannels * 4);
  const auto a_w = Load(path, off_a, 32 * 4);
  const auto dt_w = Load(path, off_dt, 32 * 4);
  const auto norm = Load(path, off_norm, kHd * 4);
  u64 seed = 0x1234;
  std::vector<u16> x((n + 1) * kHid);
  for (auto& v : x) v = Activation(Next(seed));
  std::vector<float> ab((n + 1) * 64);
  for (auto& v : ab) v = static_cast<float>(Next(seed) % 1000) / 2000.0f;
  const u64 conv_bytes = 3 * kChannels * 4, state_bytes = 32 * kHd * kHd * 4;
  void *dw = DevFrom(w), *dx = DevFrom(x), *dab = DevFrom(ab), *dconv = DevFrom(conv),
       *da = DevFrom(a_w), *ddt = DevFrom(dt_w), *dnorm = DevFrom(norm);
  struct Side {
    u64 rows, stride;
    void *conv_state, *qkvz, *convolved, *raw, *state, *out;
  };
  auto make = [&](u64 rows) {
    Side z{rows, gk_padded_stride(rows, kHid, kV), Dev(conv_bytes), Dev(rows * kRows * 4),
           Dev((rows + 4) * kChannels * 4), Dev(rows * kV * 4), Dev(state_bytes), nullptr};
    z.out = Dev(rows * z.stride * 4);
    for (auto [p, bytes] : {std::pair{z.conv_state, conv_bytes}, {z.state, state_bytes},
                            {z.convolved, (rows + 4) * kChannels * 4},
                            {z.out, rows * z.stride * 4}})
      Ok(hipMemset(p, 0, bytes), "memset");
    return z;
  };
  const auto prefill = [&](Side& z) {
    Ok(gk_ssm_in(dw, static_cast<const __half*>(dx), static_cast<const float*>(dconv),
                 static_cast<const float*>(z.conv_state), static_cast<float*>(z.qkvz),
                 static_cast<float*>(z.convolved), static_cast<std::uint32_t>(z.rows)),
       "ssm_in");
    Ok(gk_gdn(static_cast<const float*>(z.qkvz), static_cast<const float*>(dab),
              static_cast<const float*>(dconv), static_cast<const float*>(da),
              static_cast<const float*>(ddt), static_cast<const float*>(dnorm),
              static_cast<float*>(z.conv_state), static_cast<float*>(z.convolved),
              static_cast<float*>(z.raw), static_cast<float*>(z.state),
              static_cast<__half*>(z.out), static_cast<std::uint32_t>(z.rows), 1e-06f,
              static_cast<std::uint32_t>(z.stride)),
       "prefill gdn");
    Sync();
  };
  Side short_run = make(n), long_run = make(n + 1);
  prefill(short_run);
  prefill(long_run);
  std::vector<__half> want(kV);
  Ok(hipMemcpy(want.data(), static_cast<const char*>(long_run.out) + n * long_run.stride * 2,
               kV * 2, hipMemcpyDeviceToHost),
     "copy");
  std::vector<float> want_state(state_bytes / 4), got_state(state_bytes / 4), got(kV);
  Ok(hipMemcpy(want_state.data(), long_run.state, state_bytes, hipMemcpyDeviceToHost), "copy");
  double peak = 0.0;
  for (auto h : want) peak = std::max(peak, std::fabs(static_cast<double>(__half2float(h))));
  std::printf("gdn stage 1: prefill %llu and %llu ok, last-row peak %.3f\n",
              static_cast<unsigned long long>(n), static_cast<unsigned long long>(n + 1), peak);
  if (stage >= 2) {
    // token n's raw projection, as the (n+1)-token ssm_in wrote it
    void* step_raw = Dev(kV * 4);
    void* step_out = Dev(kV * 4);
    void* step_scratch = Dev(5 * kChannels * 4);
    void* dqn = Dev(16 * kHd * 4);  // written by GdnPrepKernel: never nullptr
    void* dkn = Dev(16 * kHd * 4);
    const float* row = static_cast<const float*>(long_run.qkvz) + n * kRows;
    Ok(gk_gdn_decode(row, row + kChannels, static_cast<const float*>(dab) + n * 64,
                     static_cast<const float*>(dconv), static_cast<const float*>(da),
                     static_cast<const float*>(ddt), static_cast<const float*>(dnorm),
                     static_cast<float*>(short_run.conv_state), static_cast<float*>(step_scratch),
                     static_cast<float*>(dqn), static_cast<float*>(dkn),
                     static_cast<float*>(step_raw), static_cast<float*>(short_run.state),
                     static_cast<float*>(step_out), 1, 1e-06f, kRows, kRows),
       "decode gdn");
    Sync();
    Ok(hipMemcpy(got.data(), step_out, kV * 4, hipMemcpyDeviceToHost), "copy");
    Ok(hipMemcpy(got_state.data(), short_run.state, state_bytes, hipMemcpyDeviceToHost), "copy");
    double worst = 0.0, sworst = 0.0, speak = 0.0;
    u64 off = 0;
    for (u64 i = 0; i < kV; ++i) {
      const double e = __half2float(want[i]), g = got[i], d = std::fabs(e - g);
      worst = std::max(worst, d);
      if (d > 2e-3 * std::max(1.0, std::fabs(e))) ++off;  // f16 rounding of `want` is ~5e-4
    }
    for (std::size_t i = 0; i < want_state.size(); ++i) {
      speak = std::max(speak, static_cast<double>(std::fabs(want_state[i])));
      sworst = std::max(sworst, static_cast<double>(std::fabs(want_state[i] - got_state[i])));
    }
    std::printf("gdn stage 2: decode step after %llu: row worst %.3e of peak %.3f (%llu/%llu "
                "off), state worst %.3e of %.3f\n",
                static_cast<unsigned long long>(n), worst, peak,
                static_cast<unsigned long long>(off), static_cast<unsigned long long>(kV), sworst,
                speak);
    for (void* q : {step_raw, step_out, step_scratch, dqn, dkn}) Ok(hipFree(q), "free");
  }
  for (void* q : {dw, dx, dab, dconv, da, ddt, dnorm}) Ok(hipFree(q), "free");
  for (auto& z : {short_run, long_run})
    for (void* q : {z.conv_state, z.qkvz, z.convolved, z.raw, z.state, z.out})
      Ok(hipFree(q), "free");
}

// Decode attention against prefill, on real layer-3 weights. Stage 1 runs only
// the model's own prefill sequence (gk_attn_in then dense gk_attend) over n
// tokens, both verified in the full-model runs. Stage 2 feeds row n-1's query
// and the same K/V cache to the decode kernel at device position n-1, unsplit
// and with four splits, and holds sigmoid(gate) * out against prefill row n-1.
// n stays a multiple of 64, as every prefill size run so far.
static void AttnStep(const char* path, const char* off_q, const char* off_k, const char* off_v,
                     const char* off_qn, const char* off_kn, u64 n, int stage) {
  constexpr u64 kHid = 2048, kRow = 4096, kKv = 512;
  constexpr u64 q_bytes = 8192 * kHid / 32 * 34, kv_bytes = kKv * kHid / 32 * 34;
  auto w = Load(path, off_q, q_bytes);
  for (const char* off : {off_k, off_v}) {
    const auto part = Load(path, off, kv_bytes);
    w.insert(w.end(), part.begin(), part.end());
  }
  const auto qn = Load(path, off_qn, 256 * 4);
  const auto kn = Load(path, off_kn, 256 * 4);
  u64 seed = 0x5151;
  std::vector<u16> x(n * kHid);
  for (auto& v : x) v = Activation(Next(seed));
  const std::vector<std::uint32_t> zero{0}, last{static_cast<std::uint32_t>(n - 1)};
  void *dw = DevFrom(w), *dx = DevFrom(x), *dqn = DevFrom(qn), *dkn = DevFrom(kn),
       *dzero = DevFrom(zero), *dlast = DevFrom(last);
  void *query = Dev(n * kRow * 4), *gate = Dev(n * kRow * 4), *keys = Dev(n * kKv * 2),
       *values = Dev(n * kKv * 2), *ctx = Dev(n * kRow * 4);
  Ok(hipMemset(ctx, 0, n * kRow * 4), "memset");
  Ok(gk_attn_in(dw, static_cast<const __half*>(dx), static_cast<const float*>(dqn),
                static_cast<const float*>(dkn), static_cast<float*>(query),
                static_cast<float*>(gate), static_cast<__half*>(keys),
                static_cast<__half*>(values), static_cast<std::uint32_t>(n),
                static_cast<const std::uint32_t*>(dzero), 1e-06f),
     "attn_in");
  Ok(gk_attend(static_cast<const float*>(query), static_cast<const float*>(gate),
               static_cast<const __half*>(keys), static_cast<const __half*>(values), nullptr, 0,
               static_cast<float*>(ctx), static_cast<std::uint32_t>(n)),
     "attend");
  Sync();
  std::vector<float> want(kRow), g(kRow);
  Ok(hipMemcpy(want.data(), static_cast<const float*>(ctx) + (n - 1) * kRow, kRow * 4,
               hipMemcpyDeviceToHost),
     "copy");
  Ok(hipMemcpy(g.data(), static_cast<const float*>(gate) + (n - 1) * kRow, kRow * 4,
               hipMemcpyDeviceToHost),
     "copy");
  double peak = 0.0;
  for (float v : want) peak = std::max(peak, static_cast<double>(std::fabs(v)));
  std::printf("attn stage 1: prefill %llu ok, row %llu peak %.4f\n",
              static_cast<unsigned long long>(n), static_cast<unsigned long long>(n - 1), peak);
  if (stage >= 2) {
    for (std::uint32_t splits : {1u, 4u}) {
      void* out = Dev(kRow * 4);
      void* partials = Dev(16 * splits * 258 * 4);
      Ok(hipMemset(out, 0, kRow * 4), "memset");
      Ok(gk_attn_decode(static_cast<const float*>(query) + (n - 1) * kRow,
                        static_cast<const __half*>(keys), static_cast<const __half*>(values),
                        static_cast<float*>(out), splits > 1 ? static_cast<float*>(partials) : nullptr,
                        splits, 1, static_cast<const std::uint32_t*>(dlast)),
         "decode attention");
      Sync();
      std::vector<float> got(kRow);
      Ok(hipMemcpy(got.data(), out, kRow * 4, hipMemcpyDeviceToHost), "copy");
      double worst = 0.0;
      u64 off = 0;
      for (u64 i = 0; i < kRow; ++i) {
        const double gated = got[i] / (1.0 + std::exp(-static_cast<double>(g[i])));
        const double d = std::fabs(gated - want[i]);
        worst = std::max(worst, d);
        if (d > 2e-3 * std::max(peak, 1e-3)) ++off;
      }
      std::printf("attn stage 2: decode at pos %llu, splits %u: worst %.3e of peak %.4f (%llu/%llu "
                  "off)\n",
                  static_cast<unsigned long long>(n - 1), splits, worst, peak,
                  static_cast<unsigned long long>(off), static_cast<unsigned long long>(kRow));
      Ok(hipFree(out), "free");
      Ok(hipFree(partials), "free");
    }
  }
  if (stage >= 3) {
    // The whole decode input path for token n-1: x row -> q8_1 -> Q8_0 GEMV over
    // the stacked qkv weight -> PrepareAttention into a copy of the cache whose
    // row n-1 is cleared -> decode attention -> host gate. Held against
    // prefill's query, gate, cache row and gated context for that token.
    std::vector<float> xr(kHid);
    for (u64 i = 0; i < kHid; ++i) {
      __half h;
      std::memcpy(&h, &x[(n - 1) * kHid + i], 2);
      xr[i] = __half2float(h);
    }
    void* dxr = DevFrom(xr);
    void* xq = Dev(gk_q8_1_bytes(1, kHid));
    void* packed = Dev(9216 * 4);
    void *q2 = Dev(kRow * 4), *g2 = Dev(kRow * 4), *k2 = Dev(n * kKv * 2), *v2 = Dev(n * kKv * 2),
         *out = Dev(kRow * 4);
    Ok(hipMemcpy(k2, keys, n * kKv * 2, hipMemcpyDeviceToDevice), "copy");
    Ok(hipMemcpy(v2, values, n * kKv * 2, hipMemcpyDeviceToDevice), "copy");
    Ok(hipMemset(static_cast<char*>(k2) + (n - 1) * kKv * 2, 0, kKv * 2), "memset");
    Ok(hipMemset(static_cast<char*>(v2) + (n - 1) * kKv * 2, 0, kKv * 2), "memset");
    Ok(gk_quantize_q8_1(dxr, xq, 1, kHid), "quantize");
    Ok(gk_dense_q8_vec(dw, nullptr, xq, packed, 9216, 1, kHid), "qkv gemv");
    Ok(gk_attn_prepare(static_cast<const float*>(packed), static_cast<const float*>(dqn),
                       static_cast<const float*>(dkn), static_cast<float*>(q2),
                       static_cast<float*>(g2), static_cast<__half*>(k2),
                       static_cast<__half*>(v2), 1, static_cast<const std::uint32_t*>(dlast),
                       1e-06f),
       "prepare");
    Ok(gk_attn_decode(static_cast<const float*>(q2), static_cast<const __half*>(k2),
                      static_cast<const __half*>(v2), static_cast<float*>(out), nullptr, 1, 1,
                      static_cast<const std::uint32_t*>(dlast)),
       "decode attention");
    Sync();
    const auto cmp = [](const char* what, const std::vector<float>& want,
                        const std::vector<float>& got) {
      double worst = 0.0, pk = 0.0;
      for (std::size_t i = 0; i < want.size(); ++i) {
        pk = std::max(pk, static_cast<double>(std::fabs(want[i])));
        worst = std::max(worst, static_cast<double>(std::fabs(want[i] - got[i])));
      }
      std::printf("attn stage 3: %-7s worst %.3e of peak %.4f (rel %.2e)\n", what, worst, pk,
                  worst / std::max(pk, 1e-12));
    };
    const auto rows = [&](void* base, u64 at, u64 count) {
      std::vector<float> v(count);
      Ok(hipMemcpy(v.data(), static_cast<const float*>(base) + at, count * 4,
                   hipMemcpyDeviceToHost),
         "copy");
      return v;
    };
    const auto halves = [&](void* base, u64 at, u64 count) {
      std::vector<__half> h(count);
      Ok(hipMemcpy(h.data(), static_cast<const __half*>(base) + at, count * 2,
                   hipMemcpyDeviceToHost),
         "copy");
      std::vector<float> v(count);
      for (u64 i = 0; i < count; ++i) v[i] = __half2float(h[i]);
      return v;
    };
    // Discriminator: the same PrepareAttention fed an exact projection (CPU,
    // Q8_0 weights x the f16 activations in double). If PrepareAttention is
    // right, this matches prefill far more tightly than the int8 route does.
    {
      std::vector<float> exact(9216);
      for (u64 r = 0; r < 9216; ++r) {
        double acc = 0.0;
        const u8* row = w.data() + r * (kHid / 32 * 34);
        for (u64 b = 0; b < kHid / 32; ++b) {
          __half dh;
          std::memcpy(&dh, row + b * 34, 2);
          const double d = __half2float(dh);
          for (u64 j = 0; j < 32; ++j)
            acc += d * static_cast<std::int8_t>(row[b * 34 + 2 + j]) * xr[b * 32 + j];
        }
        exact[r] = static_cast<float>(acc);
      }
      void* dexact = DevFrom(exact);
      void *q3 = Dev(kRow * 4), *g3 = Dev(kRow * 4), *k3 = Dev(n * kKv * 2), *v3 = Dev(n * kKv * 2);
      Ok(hipMemset(k3, 0, n * kKv * 2), "memset");
      Ok(hipMemset(v3, 0, n * kKv * 2), "memset");
      Ok(gk_attn_prepare(static_cast<const float*>(dexact), static_cast<const float*>(dqn),
                         static_cast<const float*>(dkn), static_cast<float*>(q3),
                         static_cast<float*>(g3), static_cast<__half*>(k3),
                         static_cast<__half*>(v3), 1, static_cast<const std::uint32_t*>(dlast),
                         1e-06f),
         "prepare exact");
      Sync();
      std::printf("attn stage 3: -- exact projection into PrepareAttention --\n");
      cmp("query", rows(query, (n - 1) * kRow, kRow), rows(q3, 0, kRow));
      cmp("gate", g, rows(g3, 0, kRow));
      cmp("key", halves(keys, (n - 1) * kKv, kKv), halves(k3, (n - 1) * kKv, kKv));
      cmp("value", halves(values, (n - 1) * kKv, kKv), halves(v3, (n - 1) * kKv, kKv));
      std::printf("attn stage 3: -- int8 decode route (q8_1 x, Q8_0 GEMV) --\n");
      for (void* q : {dexact, q3, g3, k3, v3}) Ok(hipFree(q), "free");
    }
    cmp("query", rows(query, (n - 1) * kRow, kRow), rows(q2, 0, kRow));
    cmp("gate", g, rows(g2, 0, kRow));
    cmp("key", halves(keys, (n - 1) * kKv, kKv), halves(k2, (n - 1) * kKv, kKv));
    cmp("value", halves(values, (n - 1) * kKv, kKv), halves(v2, (n - 1) * kKv, kKv));
    auto got = rows(out, 0, kRow);
    const auto g2h = rows(g2, 0, kRow);
    for (u64 i = 0; i < kRow; ++i) got[i] /= 1.0f + std::exp(-g2h[i]);
    cmp("context", want, got);
    for (void* q : {dxr, xq, packed, q2, g2, k2, v2, out}) Ok(hipFree(q), "free");
  }
  for (void* q : {dw, dx, dqn, dkn, dzero, dlast, query, gate, keys, values, ctx})
    Ok(hipFree(q), "free");
}

// Gufo's CPU dequantisers (src/runtime/quant/ggml_dequant.cpp), the code its
// scalar reference uses, as the independent oracle.
void MoeRefDequant(int type, const void* src, float* dst, std::size_t k);

// q8_1 rounding of one row, as quantize_q8_1 does it: per 32 values
// d = amax / 127, q = round(x / d).
static std::vector<float> RoundQ8_1(const std::vector<float>& x) {
  std::vector<float> y(x.size());
  for (std::size_t b = 0; b < x.size(); b += 32) {
    float amax = 0.0f;
    for (std::size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b + j]));
    const float d = amax / 127.0f;
    for (std::size_t j = 0; j < 32; ++j)
      y[b + j] = amax == 0.0f ? 0.0f : d * static_cast<float>(std::roundf(x[b + j] / d));
  }
  return y;
}

// Decode MoE for one token on real expert weights against the CPU dequant:
// "exact" feeds f32 activations (the route's whole error), "q8_1" rounds the
// activations as the GPU does (what is left must be the kernels' own).
static void MoeStep(const char* path, const char* name, int gtype, const char* off_g,
                    const char* off_u, int dtype, const char* off_d) {
  constexpr u64 kHid = 2048, kFf = 512, kUsed = 8, kExp = 256;
  const auto block = [](int t) -> u64 { return t == 12 ? 144 : t == 13 ? 176 : 210; };
  const u64 gate_row = kHid / 256 * block(gtype), down_row = kFf / 256 * block(dtype);
  const auto g = Load(path, off_g, kExp * kFf * gate_row);
  const auto u = Load(path, off_u, kExp * kFf * gate_row);
  const auto d = Load(path, off_d, kExp * kHid * down_row);
  u64 seed = 0x77 + static_cast<u64>(gtype) * 131 + static_cast<u64>(dtype);
  std::vector<float> x(kHid);
  for (auto& v : x) {
    __half h;
    const u16 bits = Activation(Next(seed));
    std::memcpy(&h, &bits, 2);
    v = __half2float(h) * 4.0f;
  }
  std::vector<std::int32_t> ids;
  while (ids.size() < kUsed) {
    const auto e = static_cast<std::int32_t>(Next(seed) % kExp);
    if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
  }
  void *dg = DevFrom(g), *du = DevFrom(u), *dd = DevFrom(d), *dx = DevFrom(x),
       *dids = DevFrom(ids), *gated = Dev(kUsed * kFf * 4), *out = Dev(kUsed * kHid * 4);
  Ok(gk_moe_decode(gtype, dg, du, dtype, dd, static_cast<const float*>(dx),
                   static_cast<const std::int32_t*>(dids), static_cast<float*>(gated),
                   static_cast<float*>(out), kUsed),
     "moe decode");
  Sync();
  std::vector<float> got_h(kUsed * kFf), got_o(kUsed * kHid);
  Ok(hipMemcpy(got_h.data(), gated, got_h.size() * 4, hipMemcpyDeviceToHost), "copy");
  Ok(hipMemcpy(got_o.data(), out, got_o.size() * 4, hipMemcpyDeviceToHost), "copy");
  // CPU reference, both input roundings
  std::vector<float> wrow(kHid), drow(kFf);
  const auto run = [&](bool q8, std::vector<float>& h, std::vector<float>& o) {
    const auto xin = q8 ? RoundQ8_1(x) : x;
    h.assign(kUsed * kFf, 0.0f);
    o.assign(kUsed * kHid, 0.0f);
    for (u64 s = 0; s < kUsed; ++s) {
      const u64 e = static_cast<u64>(ids[s]);
      for (u64 r = 0; r < kFf; ++r) {
        double gv = 0.0, uv = 0.0;
        MoeRefDequant(gtype, g.data() + (e * kFf + r) * gate_row, wrow.data(), kHid);
        for (u64 c = 0; c < kHid; ++c) gv += static_cast<double>(wrow[c]) * xin[c];
        MoeRefDequant(gtype, u.data() + (e * kFf + r) * gate_row, wrow.data(), kHid);
        for (u64 c = 0; c < kHid; ++c) uv += static_cast<double>(wrow[c]) * xin[c];
        h[s * kFf + r] = static_cast<float>(gv / (1.0 + std::exp(-gv)) * uv);
      }
      std::vector<float> hs(h.begin() + s * kFf, h.begin() + (s + 1) * kFf);
      // the down input is the GPU's own gated row, rounded as the GPU rounds it,
      // so the down check does not inherit the gate check's error
      std::vector<float> hin(got_h.begin() + s * kFf, got_h.begin() + (s + 1) * kFf);
      if (q8) hin = RoundQ8_1(hin);
      for (u64 r = 0; r < kHid; ++r) {
        MoeRefDequant(dtype, d.data() + (e * kHid + r) * down_row, drow.data(), kFf);
        double acc = 0.0;
        for (u64 c = 0; c < kFf; ++c) acc += static_cast<double>(drow[c]) * hin[c];
        o[s * kHid + r] = static_cast<float>(acc);
      }
    }
  };
  const auto rel = [](const std::vector<float>& want, const std::vector<float>& got) {
    double worst = 0.0, pk = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      pk = std::max(pk, static_cast<double>(std::fabs(want[i])));
      worst = std::max(worst, static_cast<double>(std::fabs(want[i] - got[i])));
    }
    return std::pair{worst / std::max(pk, 1e-30), pk};
  };
  for (bool q8 : {false, true}) {
    std::vector<float> h, o;
    run(q8, h, o);
    const auto [rh, ph] = rel(h, got_h);
    const auto [ro, po] = rel(o, got_o);
    std::printf("moe %s gate/up type %d down type %d, ref %-5s: gated rel %.2e (peak %.3f), down "
                "rel %.2e (peak %.3f)\n",
                name, gtype, dtype, q8 ? "q8_1" : "exact", rh, ph, ro, po);
  }
  for (void* q : {dg, du, dd, dx, dids, gated, out}) Ok(hipFree(q), "free");
}

// The decode launch chain run_chain runs from Blood, launch for launch: 40
// layers of quantize -> qkv GEMV -> quantize -> ssm_out GEMV -> MoE, layer 0's
// weights throughout, same symbols, same arguments, same timing protocol.
static void Chain(const char* path, const char* off_qkv, const char* off_out, const char* off_g,
                  const char* off_u, const char* off_d, u64 tokens) {
  Ok(qwen4exp_mmq_init(0), "mmq init");
  void* qkv = DevFrom(Load(path, off_qkv, 12288ull * 2048 / 32 * 34));
  void* out_w = DevFrom(Load(path, off_out, 2048ull * 4096 / 32 * 34));
  void* gate = DevFrom(Load(path, off_g, 256ull * 512 * 2048 / 256 * 144));
  void* up = DevFrom(Load(path, off_u, 256ull * 512 * 2048 / 256 * 144));
  void* down = DevFrom(Load(path, off_d, 256ull * 2048 * 512 / 256 * 176));
  std::vector<float> xf(2048);
  u64 seed = 0x5EED;
  for (auto& v : xf) {
    const u16 bits = Activation(Next(seed));
    __half h;
    std::memcpy(&h, &bits, 2);
    v = __half2float(h);
  }
  const std::vector<std::int32_t> idv{3, 17, 40, 77, 101, 150, 199, 250};
  void *x = DevFrom(xf), *ids = DevFrom(idv), *xq = Dev(gk_q8_1_bytes(1, 4096)),
       *y = Dev(12288 * 4), *y2 = Dev(2048 * 4), *gated = Dev(8 * 512 * 4), *mo = Dev(8 * 2048 * 4);
  const auto token = [&] {
    for (int l = 0; l < 40; ++l) {
      Ok(gk_quantize_q8_1(x, xq, 1, 2048), "q");
      Ok(gk_dense_q8_vec(qkv, nullptr, xq, y, 12288, 1, 2048), "qkv");
      Ok(gk_quantize_q8_1(y, xq, 1, 4096), "q");
      Ok(gk_dense_q8_vec(out_w, nullptr, xq, y2, 2048, 1, 4096), "out");
      Ok(gk_moe_decode(12, gate, up, 13, down, static_cast<const float*>(x),
                       static_cast<const std::int32_t*>(ids), static_cast<float*>(gated),
                       static_cast<float*>(mo), 8),
         "moe");
    }
  };
  using clk = std::chrono::steady_clock;
  const auto ns = [](clk::duration d) {
    return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
  };
  for (int w = 0; w < 5; ++w) token();
  Sync();
  const auto t0 = clk::now();
  for (u64 k = 0; k < tokens; ++k) token();
  const auto t1 = clk::now();
  Sync();
  const auto t2 = clk::now();
  std::vector<double> synced;
  for (u64 k = 0; k < tokens; ++k) {
    const auto a = clk::now();
    token();
    Sync();
    synced.push_back(ns(clk::now() - a));
  }
  std::sort(synced.begin(), synced.end());
  std::printf("cpp   decode-chain: tokens %llu enqueue_us/token %.1f queued_ms/token %.3f "
              "synced_median_ms/token %.3f\n",
              static_cast<unsigned long long>(tokens), ns(t1 - t0) / tokens / 1e3,
              ns(t2 - t0) / tokens / 1e6, synced[synced.size() / 2] / 1e6);
  for (void* q : {qkv, out_w, gate, up, down, x, ids, xq, y, y2, gated, mo}) Ok(hipFree(q), "free");
}

int main(int argc, char** argv) {
  if (argc < 7) return 2;
  // argv 9 = "chain", 10 = tokens, 11..15 = qkv, ssm_out, gate, up, down offsets (shard 1)
  if (argc > 15 && std::string(argv[9]) == "chain") {
    Chain(argv[5], argv[11], argv[12], argv[13], argv[14], argv[15],
          std::strtoull(argv[10], nullptr, 10));
    return 0;
  }
  // argv 9 = "moe", then triples per layer: name gate_type off_gate off_up down_type off_down
  if (argc > 9 && std::string(argv[9]) == "moe") {
    for (int i = 10; i + 5 < argc; i += 6)
      MoeStep(argv[5], argv[i], std::atoi(argv[i + 1]), argv[i + 2], argv[i + 3],
              std::atoi(argv[i + 4]), argv[i + 5]);
    return 0;
  }
  // argv 9 = "attn", 10 = stage, 11..15 = attn_q, attn_k, attn_v, q_norm, k_norm offsets
  if (argc > 15 && std::string(argv[9]) == "attn") {
    AttnStep(argv[5], argv[11], argv[12], argv[13], argv[14], argv[15], 1088, std::atoi(argv[10]));
    return 0;
  }
  const u64 n = argc > 7 ? std::strtoull(argv[7], nullptr, 10) : 2048;
  const u64 reps = argc > 8 ? std::strtoull(argv[8], nullptr, 10) : 50;
  Moe(argv, n, reps);
  Dense(argv[5], argv[3], "blk.0.attn_qkv_gate.weight", 12288, 2048, n, reps);
  Dense(argv[5], argv[4], "blk.0.ssm_out.weight", 2048, 4096, n, reps);
  // argv 9..14: stage, ssm_in, conv1d, a, dt, norm offsets (all in shard 1)
  if (argc > 14)
    GdnStep(argv[5], argv[10], argv[11], argv[12], argv[13], argv[14], 1088,
            std::atoi(argv[9]));
  Gemv(argv[5], argv[3], "blk.0.attn_qkv_gate.weight", 12288, 2048);
  Gemv(argv[5], argv[4], "blk.0.ssm_out.weight", 2048, 4096);
}
