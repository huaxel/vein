// C names for the Gufo prefill kernels that the hosts call. Forwarding only:
// no memory, scheduling or timing happens here.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <unordered_map>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h"
#include "src/families/qwen/qwen4exp_kernels/hc_mix_fused.hip.hpp"
#include "src/families/qwen/qwen4exp_kernels/qwen4exp_ops.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"

#include "shim_abi.h"

namespace q = gufo::models::qwen4exp::rocm;

// Every wrapper below launches on this stream. Null by default (the legacy
// default stream, as before); decode sets it to an explicit stream so a
// whole token can be captured into a HIP graph and replayed.
thread_local hipStream_t g_stream = nullptr;


namespace {
std::int32_t FinishLaunch() { return hipGetLastError() == hipSuccess ? 0 : -1; }

struct Q4DenseEntry {
  void* q4 = nullptr;
  std::uint64_t rows = 0;
  std::uint64_t cols = 0;
};
std::unordered_map<const void*, Q4DenseEntry> g_q4_dense;
thread_local void* g_grouped_scratch = nullptr;
std::unordered_map<const void*, void*> g_q4_0_dense;
std::unordered_map<const void*, void*> g_q6_k_dense;
std::unordered_map<const void*, void*> g_gdn16;

extern "C" int gk_q4_0_convert(const void* q8, void* q4, std::uint64_t rows,
                               std::uint64_t cols, hipStream_t stream);
extern "C" int gk_q4_0_dense_vec(const void* w, const void* xq, float* out,
                                 int m, int n, int k, hipStream_t stream);
extern "C" int gk_q6_k_convert(const void* q8, void* q6k, std::uint64_t rows,
                               std::uint64_t cols, hipStream_t stream);
extern "C" int gk_gdn_f32_to_f16(const void* src, void* dst, std::uint64_t n,
                                 hipStream_t stream);
extern "C" int gk_gdn_f16(const float* qkv, const float* z,
                          const float* alpha_beta, const float* conv_w,
                          const float* a, const float* dt, const float* norm_w,
                          float* conv_state, float* conv_scratch, float* qn,
                          float* kn, float* raw, __half* state, float* out,
                          void* out_q8_1, const float* ab_x, float* ab_out,
                          std::uint32_t n, float eps, hipStream_t stream);

bool Q4DenseEnabled() {
  const char* v = std::getenv("VEIN_Q4_DENSE");
  return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

bool GdnF16Enabled() {
  const char* v = std::getenv("VEIN_GDN_F16");
  return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

void* EnsureGdn16(const void* state) {
  auto it = g_gdn16.find(state);
  if (it != g_gdn16.end()) return it->second;
  const std::size_t elems = std::size_t{32} * 128 * 128;
  void* s16 = nullptr;
  if (hipMalloc(&s16, elems * 2) != hipSuccess) return nullptr;
  if (gk_gdn_f32_to_f16(state, s16, elems, g_stream) != 0) {
    (void)hipFree(s16);
    return nullptr;
  }
  if (hipStreamSynchronize(g_stream) != hipSuccess) {
    (void)hipFree(s16);
    return nullptr;
  }
  g_gdn16.emplace(state, s16);
  return s16;
}

bool Q4ModeQ40() {
  const char* v = std::getenv("VEIN_Q4_MODE");
  return v != nullptr && std::strcmp(v, "q40") == 0;
}

bool Q4ModeQ6K() {
  const char* v = std::getenv("VEIN_Q4_MODE");
  return v != nullptr && std::strcmp(v, "q6k") == 0;
}

bool Q4GroupEnabled(unsigned group) {
  const char* v = std::getenv("VEIN_Q4_GROUPS");
  if (v == nullptr || v[0] == '\0') return group < 2;  // safer default: ssm_in + qkv
  char* end = nullptr;
  const unsigned long mask = std::strtoul(v, &end, 0);
  return end != v && (mask & (1u << group)) != 0;
}

// Blood kernels measured slower than Gufo's stay off unless asked for; timings
// are in README.md, "Blood or Gufo per call".
bool OptIn(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && v[0] == '1' && v[1] == '\0';
}
bool BloodHcMix() {
  static const bool on = OptIn("VEIN_BLOOD_HCMIX");
  return on;
}
bool BloodHcDown() {
  static const bool on = OptIn("VEIN_BLOOD_HCDOWN");
  return on;
}
bool BloodW8A8() {
  static const bool on = OptIn("VEIN_BLOOD_W8A8");
  return on;
}
bool BloodDenseF16() {
  static const bool on = OptIn("VEIN_BLOOD_DENSEF16");
  return on;
}
// Below this many tokens Gufo wins on the padded mix_out path; the outputs are
// identical either way.
constexpr std::uint64_t kBloodDenseF16MinTokens = 1024;
}  // namespace

extern "C" std::int32_t gk_set_send_timeout(std::int32_t fd, std::uint32_t ms) {
  timeval tv{};
  tv.tv_sec = static_cast<time_t>(ms / 1000u);
  tv.tv_usec = static_cast<suseconds_t>((ms % 1000u) * 1000u);
  return setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) == 0 ? 0 : -1;
}

extern "C" {
std::uint64_t gk_q8_bytes(std::uint64_t n, std::uint64_t k) { return q::Q8TiledBytes(n, k); }
std::int32_t gk_quantize_q8(const void* x, void* out, std::uint64_t n, std::uint64_t k) {
  q::QuantizeQ8Tiled(static_cast<const float*>(x), out, n, k, g_stream);
  return FinishLaunch();
}
std::int32_t gk_dense_q8(const void* w, const void* xq, void* y, std::uint64_t n, std::uint64_t m,
                         std::uint64_t k) {
  // Blood's w8a8 tile is 0.54-0.98 of Gufo's time wherever it accepts the call
  // (it declines 256x8192), so Gufo answers unless asked otherwise.
  const int bw = BloodW8A8() ? blood_w8a8_gemm(w, xq, y, n, m, k, g_stream) : 0;
  if (bw == 1) return 0;
  if (bw < 0) return -1;
  return q::W8A8Gemm(w, xq, static_cast<float*>(y), n, m, k, g_stream) ? 0 : -1;
}
// ---- decode (one to eight tokens): the vec kernels, not the prefill tiles ----
std::uint64_t gk_q8_1_bytes(std::uint64_t n, std::uint64_t k) {
  return qwen4exp_mmq_q8_1_bytes(static_cast<int>(n), static_cast<int>(k));
}
void gk_set_stream(void* s) { g_stream = static_cast<hipStream_t>(s); }
std::uint64_t gk_curr_stream() { return reinterpret_cast<std::uint64_t>(g_stream); }
std::int32_t gk_quantize_q8_1(const void* x, void* out, std::uint64_t n, std::uint64_t k) {
  return qwen4exp_mmq_quantize_q8_1(static_cast<const float*>(x), out, static_cast<int>(n),
                                    static_cast<int>(k), g_stream);
}
std::int32_t gk_dense_q8_vec(const void* w, const void* w_gate, const void* xq, void* y,
                             std::uint64_t m, std::uint64_t n, std::uint64_t k) {
  if (w_gate == nullptr && n <= 8) {
    const auto it6 = g_q6_k_dense.find(w);
    if (it6 != g_q6_k_dense.end()) {
      const int rc = qwen4exp_mmq_q6_K_dense_vec_preq(
          it6->second, xq, static_cast<float*>(y), static_cast<int>(m),
          static_cast<int>(n), static_cast<int>(k), g_stream);
      return rc == 0 ? 0 : -1;
    }
    const auto it0 = g_q4_0_dense.find(w);
    if (it0 != g_q4_0_dense.end()) {
      const int rc = gk_q4_0_dense_vec(it0->second, xq, static_cast<float*>(y),
                                       static_cast<int>(m), static_cast<int>(n),
                                       static_cast<int>(k), g_stream);
      return rc == 0 ? 0 : -1;
    }
  }
  if (w_gate == nullptr && n <= 8 && (k % 256u) == 0) {
    const auto it = g_q4_dense.find(w);
    if (it != g_q4_dense.end()) {
      const int rc = qwen4exp_mmq_q4_K_dense_vec_preq(
          it->second.q4, xq, static_cast<float*>(y), static_cast<int>(m),
          static_cast<int>(n), static_cast<int>(k), g_stream);
      return rc == 0 ? 0 : -1;
    }
  }
  return qwen4exp_mmq_q8_0_dense_vec_preq(w, w_gate, xq, static_cast<float*>(y),
                                          static_cast<int>(m), static_cast<int>(n),
                                          static_cast<int>(k), g_stream);
}

// Opt-in load-time Q8_0 -> Q4_K copy of one dense projection for decode.
// Returns 0 when disabled or converted; negative on error.
extern "C" std::int32_t gk_q4_dense_convert(const void* w, std::uint64_t rows,
                                            std::uint64_t cols, std::uint64_t group) {
  if (!Q4DenseEnabled() || group >= 32u || !Q4GroupEnabled(static_cast<unsigned>(group))) return 0;
  if (w == nullptr || rows == 0 || cols == 0 || (cols % 256u) != 0) return -1;
  if (g_q4_dense.find(w) != g_q4_dense.end()) return 0;
  if (Q4ModeQ6K()) {
    if ((cols % 256u) != 0) return -1;
    const std::size_t bytes = static_cast<std::size_t>(rows) * (cols / 256u) * 210u;
    void* q6 = nullptr;
    if (hipMalloc(&q6, bytes) != hipSuccess) return -1;
    if (gk_q6_k_convert(w, q6, rows, cols, g_stream) != 0) {
      (void)hipFree(q6);
      return -1;
    }
    if (hipStreamSynchronize(g_stream) != hipSuccess) {
      (void)hipFree(q6);
      return -1;
    }
    g_q6_k_dense.emplace(w, q6);
    return 0;
  }
  if (Q4ModeQ40()) {
    if ((cols % 32u) != 0) return -1;
    const std::size_t bytes = static_cast<std::size_t>(rows) * (cols / 32u) * 18u;
    void* q4 = nullptr;
    if (hipMalloc(&q4, bytes) != hipSuccess) return -1;
    if (gk_q4_0_convert(w, q4, rows, cols, g_stream) != 0) {
      (void)hipFree(q4);
      return -1;
    }
    if (hipStreamSynchronize(g_stream) != hipSuccess) {
      (void)hipFree(q4);
      return -1;
    }
    g_q4_0_dense.emplace(w, q4);
    return 0;
  }
  const std::size_t bytes = static_cast<std::size_t>(rows) * (cols / 256u) * 144u;
  void* q4 = nullptr;
  if (hipMalloc(&q4, bytes) != hipSuccess) return -1;
  q::QuantizeQ8_0ToQ4K(w, q4, rows, static_cast<std::uint32_t>(cols), g_stream);
  if (hipGetLastError() != hipSuccess) {
    (void)hipFree(q4);
    return -1;
  }
  if (hipStreamSynchronize(g_stream) != hipSuccess) {
    (void)hipFree(q4);
    return -1;
  }
  g_q4_dense.emplace(w, Q4DenseEntry{q4, rows, cols});
  return 0;
}

std::uint64_t gk_compact_rows(std::uint64_t slots, std::uint64_t experts) {
  return q::RoutedCompactRows(slots, experts);
}
std::int32_t gk_compact(const void* ids, const void* counts, void* bounds, void* cursors,
                        void* rows_token, void* rows_slot, std::uint32_t tokens,
                        std::uint32_t used, std::uint32_t experts) {
  using I = std::int32_t;
  q::RoutedCompact(static_cast<const I*>(ids), static_cast<const std::uint32_t*>(counts),
                   static_cast<I*>(bounds), static_cast<I*>(cursors), static_cast<I*>(rows_token),
                   static_cast<I*>(rows_slot), tokens, used, experts, g_stream);
  return FinishLaunch();
}
std::uint64_t gk_ffn_ctx_new() {
  return reinterpret_cast<std::uint64_t>(blood_ffn_ctx_new());
}
std::uint64_t gk_ffn_ctx_new_gufo() {
  return reinterpret_cast<std::uint64_t>(blood_ffn_ctx_new_gufo());
}
void gk_ffn_ctx_free(std::uint64_t ctx) {
  blood_ffn_ctx_free(reinterpret_cast<void*>(ctx));
}
std::int32_t gk_moe_gated(std::uint64_t ctx, const void* gate, const void* up,
                          std::uint32_t ggml_type, const void* x, const void* tiles,
                          std::uint32_t n_tiles, const void* bounds, const void* rows_token,
                          const void* rows_slot, void* out, std::uint64_t m, std::uint64_t k) {
  void* c = reinterpret_cast<void*>(ctx);
  if (blood_moe_gated(c, gate, up, ggml_type, x, tiles, n_tiles, bounds, rows_token, rows_slot,
                      out, m, k, g_stream) == 0) {
    return 0;
  }
  using I = std::int32_t;
  blood_prof_gufo_begin(c, g_stream);
  const bool ok = q::RoutedGatedF16Gemm(
      gate, up, static_cast<q::WeightType>(ggml_type), static_cast<const __half*>(x),
      static_cast<const I*>(tiles), n_tiles, static_cast<const I*>(bounds),
      static_cast<const I*>(rows_token), static_cast<const I*>(rows_slot),
      static_cast<__half*>(out), m, k, g_stream);
  blood_prof_gufo_end(c, 0, g_stream);
  return ok ? 0 : -1;
}

// ---- the rest of a recurrent (GDN) + MoE layer, Qwen4-35B-A3B geometry ----
using F = float;
using H = __half;
constexpr std::uint32_t kHidden = 2048, kStreams = 4, kHc = 8192, kRank = 256, kChannels = 8192,
                        kSsmRows = 12288, kExperts = 256, kUsed = 8;

std::int32_t gk_rms_norm(const F* x, const F* gamma, F* out, std::uint32_t n, F eps) {
  q::RmsNormRows(x, gamma, out, n, kHc, kStreams, eps, g_stream);
  return FinishLaunch();
}
std::int32_t gk_narrow(const F* x, void* out, std::uint64_t count) {
  q::NarrowActivations(x, out, false, count, g_stream);
  return FinishLaunch();
}
std::int32_t gk_silu_scale(F* x, F scale, std::uint64_t count) {
  q::SiluScale(x, scale, count, g_stream);
  return FinishLaunch();
}
std::uint64_t gk_padded_stride(std::uint64_t n, std::uint64_t m, std::uint64_t k) {
  return q::DenseF16PaddedStride(n, m, k);
}
// Blood's dense kernels lose to Gufo's on every shape vein runs except one
// (README.md, "Blood or Gufo per call"): the padded mix_out path wins from
// 1024 tokens (1.09x at 1024, 1.14x at 4096) and loses at 128. The unpadded
// shapes spend 0.80-0.99 of Gufo's time, so they use Gufo unless asked.
std::int32_t gk_dense_f16(const void* w, const H* x, F* out, std::uint64_t n, std::uint64_t m,
                          std::uint64_t k, std::uint64_t stride) {
  const bool use_blood =
      BloodDenseF16() || (stride != 0 && n >= kBloodDenseF16MinTokens);
  const int bd = use_blood ? blood_dense_f16(w, x, out, n, m, k, stride, g_stream) : 0;
  if (bd == 1) {
    return 0;
  }
  if (bd < 0) {
    return -1;
  }
  return q::DenseF16Gemm(w, x, out, n, m, k, g_stream, stride) ? 0 : -1;
}
// Below this many tokens Gufo's 64-token tile wins; the outputs are identical.
constexpr std::uint64_t kBloodSmallF16MinTokens = 1024;
std::int32_t gk_small_f16(const void* w, const H* x, F* out, std::uint64_t n, std::uint64_t m,
                          std::uint64_t k) {
  const int bs =
      n >= kBloodSmallF16MinTokens ? blood_small_f16(w, x, out, n, m, k, g_stream) : 0;
  if (bs == 1) return 0;
  if (bs < 0) return -1;
  return q::UnquantizedF16Gemm(w, x, out, n, m, k, g_stream) ? 0 : -1;
}
std::uint32_t gk_inject_parts() { return q::HcInjectPartsVec4(kHidden); }
std::int32_t gk_hc_epilogue(const F* xn, const F* gate, const F* inject_w, F* mixed, F* inject,
                            std::uint32_t n) {
  q::HcMixEpilogueVec4(xn, gate, inject_w, mixed, inject, n, kHidden, kStreams, g_stream);
  return FinishLaunch();
}
std::int32_t gk_ssm_in(const void* w, const H* x, const F* conv_w, const F* history, F* qkvz,
                       F* convolved, std::uint32_t n) {
  return q::DenseF16SsmGemm(w, x, conv_w, history, qkvz, convolved, n, kSsmRows, kHidden, kChannels,
                            4, g_stream)
             ? 0
             : -1;
}
std::int32_t gk_gdn(const F* qkvz, const F* alpha_beta, const F* conv_w, const F* a, const F* dt,
                    const F* norm_w, F* conv_state, F* conv_scratch, F* raw, F* state, H* out_half,
                    std::uint32_t n, F eps, std::uint32_t stride) {
  // qn and kn are unused on the prefill route; `out` is unused with out_half.
  return q::GatedDeltaNet(qkvz, kSsmRows, qkvz + kChannels, kSsmRows, alpha_beta, conv_w, a, dt,
                          norm_w, conv_state, conv_scratch, nullptr, nullptr, raw, state,
                          reinterpret_cast<F*>(out_half), nullptr, {}, {}, n, 16, 32, 128, 4, true,
                          true, eps, g_stream, out_half, {}, stride)
             ? 0
             : -1;
}
std::int32_t gk_gdn_unconv(const F* qkvz, const F* alpha_beta, const F* conv_w, const F* a,
                           const F* dt, const F* norm_w, F* conv_state, F* conv_scratch, F* raw,
                           F* state, H* out_half, std::uint32_t n, F eps, std::uint32_t stride) {
  return q::GatedDeltaNet(qkvz, kSsmRows, qkvz + kChannels, kSsmRows, alpha_beta, conv_w, a, dt,
                          norm_w, conv_state, conv_scratch, nullptr, nullptr, raw, state,
                          reinterpret_cast<F*>(out_half), nullptr, {}, {}, n, 16, 32, 128, 4, true,
                          false, eps, g_stream, out_half, {}, stride)
             ? 0
             : -1;
}
// The decode route of the same recurrent step: one request in a batch of one,
// no ring, no rollback. `n` is the token count of the request, so the same call
// at n = 1088 can be compared against the prefill kernel above.
std::int32_t gk_gdn_decode(const F* qkv, const F* z, const F* alpha_beta, const F* conv_w,
                           const F* a, const F* dt, const F* norm_w, F* conv_state,
                           F* conv_scratch, F* qn, F* kn, F* raw, F* state, F* out, std::uint32_t n,
                           F eps, std::uint32_t qkv_stride, std::uint32_t z_stride) {
  q::GdnBatchItem item{};
  item.qkv = qkv;
  item.z = z;
  item.alpha_beta = alpha_beta;
  item.conv_state = conv_state;
  item.conv_scratch = conv_scratch;
  item.qn = qn;
  item.kn = kn;
  item.raw = raw;
  item.state = state;
  item.out = out;
  item.n_tokens = n;
  // GatedDeltaNetBatch reads `items` ON THE DEVICE ("items is
  // device-accessible", kernels.hpp). Passing &item - a host stack address -
  // hung the GPU on 2026-12-23. Stage it in device memory and free it only
  // after the stream has drained.
  void* dev_item = nullptr;
  if (hipMalloc(&dev_item, sizeof(item)) != hipSuccess) return -1;
  bool ok = hipMemcpyAsync(dev_item, &item, sizeof(item), hipMemcpyHostToDevice, g_stream) == hipSuccess &&
            q::GatedDeltaNetBatch(static_cast<const q::GdnBatchItem*>(dev_item), 1, n, 1,
                                  qkv_stride, z_stride, conv_w, a, dt, norm_w, 16, 32, eps,
                                  g_stream) &&
            hipStreamSynchronize(g_stream) == hipSuccess;
  ok = hipFree(dev_item) == hipSuccess && ok;
  return ok ? 0 : -1;
}

// Reads res (or res16 when non-null) and the mixer output; writes the next
// norm (F16 and tiled Q8), the deferred stream weights and the next inject
// partials. 0 when deferred.
std::int32_t gk_combine_mixer(F* res, const F* block_out, F* inject, const F* gamma, H* xn,
                              void* xn_q8, std::uint32_t n, F eps, F* defer_w, const F* inject_w,
                              const std::uint16_t* res16) {
  return q::HcCombineF16(res, block_out, inject, q::HcInjectPartsVec4(kHidden), gamma, xn, xn_q8, n,
                         kHidden, kStreams, eps, g_stream, defer_w, inject, inject_w, res16)
             ? 0
             : -1;
}
std::int32_t gk_expand_res16(const std::uint16_t* src, F* dst, std::uint64_t count) {
  q::ExpandRes16(src, dst, count, g_stream);
  return FinishLaunch();
}
std::int32_t gk_hc_down(const void* w, const void* xn_q8, H* out, std::uint32_t n) {
  const int bw = BloodHcDown() ? blood_w8a8_hcdown(w, xn_q8, out, n, kRank, kHc, g_stream) : 0;
  if (bw == 1) return 0;
  if (bw < 0) return -1;
  return q::HcDownF16Gemm(w, xn_q8, out, n, kRank, kHc, g_stream) ? 0 : -1;
}
std::int32_t gk_hc_mix(const void* up, const H* lo, const H* xn, H* mixed, void* mixed_q8,
                       std::uint32_t n) {
  const int bh = BloodHcMix() ? blood_hcmix_f16(up, lo, xn, nullptr, mixed, mixed_q8, n, kHidden,
                                                kRank, 0u, 0u, g_stream)
                              : 0;
  if (bh == 1) return 0;
  if (bh < 0) return -1;
  return q::HcMixF16Gemm(up, lo, xn, nullptr, nullptr, mixed, mixed_q8, nullptr, n, kHidden, kRank,
                         g_stream)
             ? 0
             : -1;
}
std::int32_t gk_router_topk(const F* logits, std::int32_t* ids, F* weights,
                            std::uint32_t* counts, std::uint32_t n) {
  q::RouterTopK(logits, kExperts + 1, ids, weights, n, kExperts, kUsed, g_stream);
  if (hipGetLastError() != hipSuccess) return -1;
  q::ExpertCounts(ids, counts, n, kExperts, kUsed, g_stream);
  return FinishLaunch();
}
std::int32_t gk_swiglu_half(const F* gate, const F* up, H* out, std::uint64_t count) {
  q::SwigluHalf(gate, up, out, count, g_stream);
  return FinishLaunch();
}
std::int32_t gk_moe_down(std::uint64_t ctx, const void* w, std::uint32_t ggml_type, const H* x,
                         const std::int32_t* tiles, std::uint32_t n_tiles,
                         const std::int32_t* bounds, const std::int32_t* rows_slot, H* out) {
  void* c = reinterpret_cast<void*>(ctx);
  const std::int32_t brc =
      blood_moe_down(c, w, ggml_type, x, tiles, n_tiles, bounds, rows_slot, out, g_stream);
  if (brc == 0) {
    return 0;
  }
  if (brc == -2) {
    return -1;
  }
  blood_prof_gufo_begin(c, g_stream);
  const bool ok = q::RoutedF16Gemm(w, static_cast<q::WeightType>(ggml_type), x, tiles, n_tiles, 128,
                                   bounds, rows_slot, rows_slot, nullptr, nullptr, out, kHidden,
                                   512, g_stream);
  blood_prof_gufo_end(c, static_cast<int>(ggml_type), g_stream);
  return ok ? 0 : -1;
}
// Applies the deferred mixer update and the MoE output to res in one pass.
std::int32_t gk_combine_moe(F* res, const H* down, const F* weights, const F* shared,
                            const F* router, const F* inject, std::uint32_t n, F eps,
                            const F* block_out, const F* defer_w) {
  return q::HcCombineMoeF16(res, down, weights, shared, router + kExperts, kExperts + 1, kUsed,
                            inject, q::HcInjectPartsVec4(kHidden), nullptr, nullptr, nullptr, n,
                            kHidden, kStreams, eps, g_stream, block_out, defer_w)
             ? 0
             : -1;
}

// ---- the rest of the model: attention, n-gram layer, output head ----
constexpr F kTheta = 1.0e7F;  // qwen4exp.rope.freq_base (checked by the host)
constexpr std::uint32_t kRotary = 64, kRatio = 4, kBudget = 2048, kIdxHeads = 4, kIdxDim = 128;

std::int32_t gk_narrow_bf16(const F* x, void* out, std::uint64_t count) {
  q::NarrowActivations(x, out, true, count, g_stream);
  return FinishLaunch();
}
std::int32_t gk_dense_bf16(const void* w, const void* x, F* out, std::uint64_t n, std::uint64_t m,
                           std::uint64_t k) {
  return q::DenseBf16Gemm(w, x, out, n, m, k, g_stream) ? 0 : -1;
}
// mixed and mixed_q8 may be null; the inject partials come from the combine.
std::int32_t gk_hc_mix_to(const void* up, const H* lo, const H* xn, F* mixed, H* mixed_half,
                          void* mixed_q8, std::uint32_t n) {
  const int bh = BloodHcMix() ? blood_hcmix_f16(up, lo, xn, mixed, mixed_half, mixed_q8, n, kHidden,
                                                kRank, 0u, 0u, g_stream)
                              : 0;
  if (bh == 1) return 0;
  if (bh < 0) return -1;
  return q::HcMixF16Gemm(up, lo, xn, nullptr, mixed, mixed_half, mixed_q8, nullptr, n, kHidden,
                         kRank, g_stream)
             ? 0
             : -1;
}
// gk_combine_moe that also writes the next mixer's norm and inject partials.
// When res16 is non-null, writes the updated residual as BF16 (reading res16
// when res16_in != 0, else F32 res).
std::int32_t gk_combine_moe_next(F* res, const H* down, const F* weights, const F* shared,
                                 const F* router, F* inject, std::uint32_t n, F eps,
                                 const F* block_out, const F* defer_w, const F* gamma, H* xn,
                                 void* xn_q8, const F* inject_w, std::uint16_t* res16,
                                 std::int32_t res16_in) {
  return q::HcCombineMoeF16(res, down, weights, shared, router + kExperts, kExperts + 1, kUsed,
                            inject, q::HcInjectPartsVec4(kHidden), gamma, xn, xn_q8, n, kHidden,
                            kStreams, eps, g_stream, block_out, defer_w, inject, inject_w, res16,
                            res16_in != 0)
             ? 0
             : -1;
}
std::int32_t gk_attn_in(const void* w, const H* x, const F* q_norm, const F* k_norm, F* query,
                        F* gate, H* keys, H* values, std::uint32_t n, const std::uint32_t* pos,
                        F eps) {
  return q::AttentionF16Gemm(w, x, q_norm, k_norm, query, gate, keys, values, n, pos, kTheta, eps,
                             16, kHidden, g_stream)
             ? 0
             : -1;
}
// Decode MoE for one token, Gufo's generic vector route (Executor::GatedExperts
// then Executor::Experts at n = 1): SwiGLU(gate, up) for each of `used` slots,
// then the down projection with one expert per slot row. `ids` is a DEVICE
// int32 [used] array; x is one F32 row; gated is [used][m]; down is [used][k].
// Gufo's n = 1 routed-expert route (FusedDownInput): gate/up + SwiGLU from the
// mixed row's Q8_1 rows (ReadyQ8), quantizing the down input in the gated
// launch, then the down projection. `counters`: 4096 bytes zeroed, 128 words
// used (8 experts x 512 rows / 32), left zero.
std::uint64_t gk_moe_down_state_bytes() { return std::uint64_t{32} * (1024 / 32) * sizeof(std::uint32_t); }
std::int32_t gk_moe_gated_down(int gate_type, const void* gate, const void* up, const void* x_q8,
                               const std::int32_t* ids, F* gate_out, int down_type,
                               const void* down, F* down_out, std::uint32_t* counters) {
  return qwen4exp_mmq_moe_gated_down_vec(gate_type, gate, up, x_q8, ids, gate_out, down_type,
                                         down, down_out, 512, 2048, 256, 8, counters, g_stream);
}
std::int32_t gk_moe_decode(int gate_type, const void* gate, const void* up, int down_type,
                           const void* down, const F* x, const std::int32_t* ids, F* gated,
                           F* out, std::uint32_t used) {
  constexpr int kExpertFf = 512;
  if (qwen4exp_mmq_moe_gated_vec(gate_type, gate, up, x, ids, gated, kExpertFf, kHidden, 1,
                                 kExperts, static_cast<int>(used), g_stream) != 0)
    return -1;
  return qwen4exp_mmq_moe_vec(down_type, down, gated, ids, out, kHidden, kExpertFf,
                              static_cast<int>(used), kExperts, 1, g_stream) == 0
             ? 0
             : -2;
}
// Decode attention input: the packed [q|gate per head ; k ; v] projection rows
// (stride 9216) normalized, rotated and written - q and gate to their own rows,
// k and v into the F16 caches at *start_pos + t (start_pos: DEVICE pointer).
// No YaRN, no vision rope, no indexer keys: the model's plain rope, as
// gk_attn_in uses at prefill.
std::int32_t gk_attn_prepare(const F* packed, const F* q_norm, const F* k_norm, F* query, F* gate,
                             H* keys, H* values, std::uint32_t n_tokens,
                             const std::uint32_t* start_pos, F eps) {
  return q::PrepareAttention(packed, 9216, q_norm, k_norm, query, gate, keys, values, n_tokens, 16,
                             2, 256, kRotary, start_pos, kTheta, eps, g_stream)
             ? 0
             : -1;
}
std::int32_t gk_attn_prepare_prefill(const F* packed, const F* q_norm, const F* k_norm, F* query,
                                     F* gate, H* keys, H* values, std::uint32_t n_tokens,
                                     const std::uint32_t* start_pos, F eps) {
  return q::PrepareAttention(packed, 9216, q_norm, k_norm, query, gate, keys, values, n_tokens, 16,
                             2, 256, kRotary, start_pos, kTheta, eps, g_stream, nullptr, true)
             ? 0
             : -1;
}
// Decode attention: n_tokens query rows at positions *start_pos + t against
// the K/V cache (512 halves per position, as gk_attn_in writes it). Dense (no
// mask). `start_pos` is a DEVICE pointer. Unsplit, `out` is ungated (the
// executor gates in a separate launch); with splits > 1, `partials` holds
// n_tokens * 16 * splits * 258 floats and the merge writes `out`, still ungated.
std::int32_t gk_attn_decode(const F* query, const H* keys, const H* values, F* out, F* partials,
                            std::uint32_t splits, std::uint32_t n_tokens,
                            const std::uint32_t* start_pos) {
  q::Attention(query, keys, values, nullptr, 0, out, partials, splits, n_tokens, start_pos, 16, 2,
               256, kRatio, g_stream);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}
// Raw keys into the ring, then the pooled keys of the blocks the pass completes.
// `pos` (DEVICE): [first token's position, first incomplete block].
std::int32_t gk_index_keys(const F* ik, F* ring, const F* k_norm, H* blocks,
                           const std::uint32_t* pos, std::uint32_t n, std::uint32_t capacity,
                           F eps) {
  q::StoreRows(ik, ring, n, kIdxDim, pos, capacity, g_stream);
  if (hipGetLastError() != hipSuccess) return -1;
  q::PoolIndexerBlocks(ring, k_norm, blocks, pos + 1, pos, n, n / kRatio + 1, kRatio, kIdxDim,
                       kRotary, kTheta, eps, capacity, g_stream);
  return FinishLaunch();
}
// Block selection for every query of a pass that starts at `start` (= *pos).
std::int32_t gk_index_select(F* iq, const F* q_norm, const H* blocks, std::uint32_t* mask,
                             F* scores, const std::uint32_t* pos, std::uint32_t n,
                             std::uint32_t mask_words, F eps, std::uint32_t start) {
  q::RmsNormRows(iq, q_norm, iq, n * kIdxHeads, kIdxDim, 1, eps, g_stream);
  if (hipGetLastError() != hipSuccess) return -1;
  q::Rope(iq, n, kIdxHeads, kIdxDim, kRotary, pos, kTheta, g_stream);
  if (hipGetLastError() != hipSuccess) return -1;
  const std::uint32_t max_blocks = ((start + n + kRatio - 1) / kRatio + 31) / 32 * 32;
  for (std::uint32_t t = 0; t < n; t += 512) {
    const std::uint32_t rows = n - t < 512 ? n - t : 512;
    q::SelectBlocks(iq + std::size_t{t} * kIdxHeads * kIdxDim, blocks,
                    mask + std::size_t{t} * mask_words, scores, rows, pos, t, kIdxHeads, kIdxDim,
                    kRatio, kBudget / kRatio, mask_words, max_blocks, g_stream,
                    (start + t + rows) / kRatio);
    if (hipGetLastError() != hipSuccess) return -1;
  }
  return FinishLaunch();
}
std::uint64_t gk_score_extra() { return q::kSelectScoreExtraFloats; }
// Causal attention with the output gate. With a mask, rows from kBudget on
// read only their selected blocks, as in the executor's `attend`.
std::int32_t gk_attend(const F* query, const F* gate, const H* keys, const H* values,
                       const std::uint32_t* mask, std::uint32_t mask_words, F* out,
                       std::uint32_t n, std::uint32_t start) {
  const std::size_t row = 4096;
  const std::uint32_t dense = mask == nullptr || start >= kBudget ? 0
                              : (n < kBudget - start ? n : kBudget - start);
  const auto run = [&](std::uint32_t first, std::uint32_t rows, const std::uint32_t* m) {
    return q::WmmaCausalAttention(query + first * row, gate + first * row, keys, values, m,
                                  mask_words, out + first * row, rows, start + first, 16, 2, 256, kRatio,
                                  g_stream);
  };
  if (dense != n && !run(dense, n - dense, mask == nullptr ? nullptr : mask + std::size_t{dense} * mask_words))
    return -1;
  return dense == 0 || run(0, dense, nullptr) ? 0 : -1;
}
std::int32_t gk_ple(const F* key, const F* query, const F* value, F* gated, F* norm,
                    const F* conv_norm, const F* conv_w, F* history, F* history_scratch, F* conv,
                    F* res, std::uint32_t n, F eps) {
  q::PleGate(key, query, value, gated, n, kHidden, kStreams, g_stream);
  if (hipGetLastError() != hipSuccess) return -1;
  q::RmsNormRows(gated, conv_norm, norm, n, kHc, kStreams, eps, g_stream);
  if (hipGetLastError() != hipSuccess) return -1;
  q::PleConv(norm, conv_w, history, history_scratch, conv, {}, n, kHc, 4, 3, g_stream);
  if (hipGetLastError() != hipSuccess) return -1;
  q::PleInject(res, gated, conv, std::size_t{n} * kHc, g_stream);
  return FinishLaunch();
}

// ---- decode (n = 1) routes, as Executor takes them for small batches ----
// F32/BF16/F16 weights, 1-8 F32 rows (Executor::Dense, !MatrixRows).
std::int32_t gk_small(const void* w, std::uint32_t type, const F* x, F* out, std::uint32_t n,
                      std::uint32_t m, std::uint32_t k) {
  q::SmallGemm(w, static_cast<q::WeightType>(type), x, out, n, m, k, g_stream);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}
// out = sum_s weights[s] * expert_out[s] + sigmoid(router[256]) * shared.
std::int32_t gk_moe_epilogue(const F* expert_out, const F* weights, const F* shared,
                             const F* router, F* out, std::uint32_t n) {
  q::MoeEpilogueVec4(expert_out, weights, shared, router + kExperts, kExperts + 1, out, n, kUsed,
                     kHidden, g_stream);
  return FinishLaunch();
}
// GatedDeltaNetBatch's request record staged once in device memory (its
// addresses are fixed per layer), so a decode step launches without the
// malloc + copy + sync + free of gk_gdn_decode.
void* gk_gdn_item(const F* qkv, const F* z, const F* alpha_beta, F* conv_state, F* conv_scratch,
                  F* qn, F* kn, F* raw, F* state, F* out, std::uint32_t n) {
  q::GdnBatchItem item{};
  item.qkv = qkv;
  item.z = z;
  item.alpha_beta = alpha_beta;
  item.conv_state = conv_state;
  item.conv_scratch = conv_scratch;
  item.qn = qn;
  item.kn = kn;
  item.raw = raw;
  item.state = state;
  item.out = out;
  item.n_tokens = n;
  void* dev_item = nullptr;
  if (hipMalloc(&dev_item, sizeof(item)) != hipSuccess) return nullptr;
  if (hipMemcpy(dev_item, &item, sizeof(item), hipMemcpyHostToDevice) != hipSuccess) {
    (void)hipFree(dev_item);
    return nullptr;
  }
  return dev_item;
}
static q::RollbackRows state_rows(F* base);
static q::RollbackRows stride_rows(F* base, std::size_t stride);
std::uint64_t gk_gdn_item_bytes() { return sizeof(q::GdnBatchItem); }
std::int32_t gk_gdn_batch_set(void* dst, std::uint32_t idx, const F* qkv, const F* z,
                              const F* alpha_beta, F* conv_state, F* conv_scratch, F* qn, F* kn,
                              F* raw, F* state, F* out, F* snap_state, F* snap_conv,
                              std::uint32_t n) {
  q::GdnBatchItem item{};
  item.qkv = qkv;
  item.z = z;
  item.alpha_beta = alpha_beta;
  item.conv_state = conv_state;
  item.conv_scratch = conv_scratch;
  item.qn = qn;
  item.kn = kn;
  item.raw = raw;
  item.state = state;
  item.out = out;
  item.state_snapshots = state_rows(snap_state);
  item.conv_snapshots = stride_rows(snap_conv, 3 * kHc);
  item.n_tokens = n;
  return hipMemcpy(static_cast<q::GdnBatchItem*>(dst) + idx, &item, sizeof(item),
                   hipMemcpyHostToDevice) == hipSuccess
             ? 0
             : -1;
}
void gk_gdn_batch_set_host(void* dst, std::uint32_t idx, const F* qkv, const F* z,
                           const F* alpha_beta, F* conv_state, F* conv_scratch, F* qn, F* kn,
                           F* raw, F* state, F* out, F* snap_state, F* snap_conv,
                           std::uint32_t n) {
  q::GdnBatchItem item{};
  item.qkv = qkv;
  item.z = z;
  item.alpha_beta = alpha_beta;
  item.conv_state = conv_state;
  item.conv_scratch = conv_scratch;
  item.qn = qn;
  item.kn = kn;
  item.raw = raw;
  item.state = state;
  item.out = out;
  item.state_snapshots = state_rows(snap_state);
  item.conv_snapshots = stride_rows(snap_conv, 3 * kHc);
  item.n_tokens = n;
  static_cast<q::GdnBatchItem*>(dst)[idx] = item;
}
std::int32_t gk_gdn_batch_fused(const void* items, std::uint32_t count, std::uint32_t max_tokens,
                                const F* conv_w, const F* a, const F* dt, const F* norm_w, F eps,
                                const F* out_base, void* out_q8_1, void* fused_state) {
  if (count == 0 || count >= 32) return -1;
  const std::uint32_t active = (1U << count) - 1U;
  return q::GatedDeltaNetBatch(static_cast<const q::GdnBatchItem*>(items), count, max_tokens,
                               active, 12288, 12288, conv_w, a, dt, norm_w, 16, 32, eps, g_stream,
                               out_base, out_q8_1, fused_state)
             ? 0
             : -1;
}
std::uint64_t gk_attn_batch_row_bytes() { return sizeof(q::AttentionBatchRow); }
std::uint64_t gk_attn_batch_sess_bytes() { return sizeof(q::AttentionBatchSession); }
std::int32_t gk_attn_batch_set_row(void* dst, std::uint32_t idx, const std::uint32_t* start_pos,
                                   std::uint32_t local, std::uint32_t session) {
  q::AttentionBatchRow r{start_pos, local, session};
  return hipMemcpy(static_cast<q::AttentionBatchRow*>(dst) + idx, &r, sizeof(r),
                   hipMemcpyHostToDevice) == hipSuccess
             ? 0
             : -1;
}
void gk_attn_batch_set_row_host(void* dst, std::uint32_t idx, const std::uint32_t* start_pos,
                                std::uint32_t local, std::uint32_t session) {
  q::AttentionBatchRow r{start_pos, local, session};
  static_cast<q::AttentionBatchRow*>(dst)[idx] = r;
}
std::int32_t gk_attn_batch_set_sess(void* dst, std::uint32_t idx, H* keys, H* values, F* ring,
                                    H* blocks, const std::uint32_t* start_pos,
                                    const std::uint32_t* first_block, std::uint32_t n_tokens) {
  q::AttentionBatchSession s{keys, values, ring, blocks, start_pos, first_block, n_tokens, 0};
  return hipMemcpy(static_cast<q::AttentionBatchSession*>(dst) + idx, &s, sizeof(s),
                   hipMemcpyHostToDevice) == hipSuccess
             ? 0
             : -1;
}
void gk_attn_batch_set_sess_host(void* dst, std::uint32_t idx, H* keys, H* values, F* ring,
                                 H* blocks, const std::uint32_t* start_pos,
                                 const std::uint32_t* first_block, std::uint32_t n_tokens) {
  q::AttentionBatchSession s{keys, values, ring, blocks, start_pos, first_block, n_tokens, 0};
  static_cast<q::AttentionBatchSession*>(dst)[idx] = s;
}
std::int32_t gk_attn_batch_dense(const F* packed, const F* q_norm, const F* k_norm, F* query,
                                 F* qgate, F* ctx, void* out_q8, F* partials, std::uint32_t n_rows,
                                 const void* rows_table, const void* sess_table, F eps) {
  const q::AttentionBatchTable table{static_cast<const q::AttentionBatchRow*>(rows_table),
                                     static_cast<const q::AttentionBatchSession*>(sess_table)};
  if (!q::PrepareAttentionBatch(packed, 9216, q_norm, k_norm, query, qgate, n_rows, 16, 2, 256,
                                kRotary, kTheta, eps, table, g_stream))
    return -1;
  q::AttentionBatch(query, nullptr, 0, ctx, partials, 8, n_rows, 16, 2, 256, kRatio, nullptr,
                    nullptr, 0, kBudget, table, g_stream);
  q::SigmoidMul(ctx, qgate, static_cast<std::size_t>(n_rows) * 4096, g_stream);
  return qwen4exp_mmq_quantize_q8_1(ctx, out_q8, static_cast<int>(n_rows), 4096, g_stream);
}
// Gufo's decode prefetch (Executor::Prefetch / PrefetchStep): read weight
// ranges on a side stream so the following kernels hit the cache. Best
// effort: a fork event orders it after the work already queued on g_stream;
// nothing waits for it. Off during graph capture.
thread_local hipStream_t g_pf = nullptr;
thread_local hipEvent_t g_pf_fork = nullptr;
thread_local bool g_pf_on = true;
void gk_prefetch_enable(int on) { g_pf_on = on != 0; }
static bool pf_ready() {
  if (g_pf != nullptr) return true;
  return hipStreamCreateWithFlags(&g_pf, hipStreamNonBlocking) == hipSuccess &&
         hipEventCreateWithFlags(&g_pf_fork, hipEventDisableTiming) == hipSuccess;
}
static void pf_launch(const q::PrefetchRanges& r, std::uint32_t blocks) {
  if (r.count == 0 || !pf_ready()) return;
  if (hipEventRecord(g_pf_fork, g_stream) != hipSuccess) return;
  if (hipStreamWaitEvent(g_pf, g_pf_fork, 0) != hipSuccess) return;
  q::PrefetchRangesKernelLaunch(r, blocks, g_pf);
}
void gk_prefetch2(const void* a, std::uint64_t ba, const void* b, std::uint64_t bb) {
  if (!g_pf_on) return;
  q::PrefetchRanges r{};
  if (a != nullptr && ba != 0) {
    r.data[r.count] = a;
    r.bytes[r.count++] = static_cast<std::size_t>(ba);
  }
  if (b != nullptr && bb != 0 && r.count < q::PrefetchRanges::kMax) {
    r.data[r.count] = b;
    r.bytes[r.count++] = static_cast<std::size_t>(bb);
  }
  pf_launch(r, 16);
}
void gk_prefetch3(const void* a, std::uint64_t ba, const void* b, std::uint64_t bb, const void* c,
                  std::uint64_t bc) {
  if (!g_pf_on) return;
  q::PrefetchRanges r{};
  const void* ptrs[3] = {a, b, c};
  const std::uint64_t bytes[3] = {ba, bb, bc};
  for (int i = 0; i < 3; ++i)
    if (ptrs[i] != nullptr && bytes[i] != 0 && r.count < q::PrefetchRanges::kMax) {
      r.data[r.count] = ptrs[i];
      r.bytes[r.count++] = static_cast<std::size_t>(bytes[i]);
    }
  pf_launch(r, 80);
}
// Rollback rows, laid out as one allocation per layer: the state after the
// first token, then update rows (GdnRollbackRowFloats); histories are evenly
// spaced. A null base means no snapshots.
static q::RollbackRows state_rows(F* base) {
  q::RollbackRows r{};
  if (base == nullptr) return r;
  for (std::uint32_t i = 0; i < 7; ++i) {
    r.rows[i] = base;
    base += q::GdnRollbackRowFloats(i, 16, 32, 128);
  }
  return r;
}
static q::RollbackRows stride_rows(F* base, std::size_t stride) {
  q::RollbackRows r{};
  if (base == nullptr) return r;
  for (std::uint32_t i = 0; i < 7; ++i) r.rows[i] = base + i * stride;
  return r;
}
std::uint64_t gk_snap_state_floats() {
  std::uint64_t n = 0;
  for (std::uint32_t i = 0; i < 7; ++i) n += q::GdnRollbackRowFloats(i, 16, 32, 128);
  return n;
}
// Cut every recurrent layer back to the state after the first `keep` rows of
// the last pass: gk_restore_add per layer, then one gk_restore_run.
thread_local q::GdnRestoreLayers g_restore;
void gk_restore_reset() { g_restore = {}; }
std::int32_t gk_restore_add(F* state, F* snap_state, F* conv, F* snap_conv, std::uint32_t keep) {
  if (g_restore.count >= q::GdnRestoreLayers::kMax || keep == 0 || keep > 7) return -1;
  const int i = g_restore.count++;
  g_restore.state[i] = state;
  g_restore.rows[i] = state_rows(snap_state);
  g_restore.conv[i] = conv;
  g_restore.conv_src[i] = snap_conv + std::size_t{keep - 1} * 3 * kHc;
  return 0;
}
std::int32_t gk_restore_run(std::uint32_t keep) {
  return q::RestoreGdnLayers(g_restore, keep, 16, 32, 3 * kHc, g_stream) ? 0 : -1;
}
// Routed experts for 1-8 tokens: gated rows from the mixer's Q8_1 rows, then
// the down projection with one expert per slot row (Executor::Moe, n > 1).
std::int32_t gk_moe_rows(int gt, const void* gate, const void* up, const void* xq,
                         const std::int32_t* ids, F* gated, int dt, const void* down, F* out,
                         std::uint32_t n) {
  const int t = static_cast<int>(n);
  const int rc = qwen4exp_mmq_moe_gated_vec_preq(gt, gate, up, xq, ids, gated, 512, kHidden, t,
                                                 kExperts, kUsed, g_stream);
  if (rc != 0) return rc;
  return qwen4exp_mmq_moe_vec(dt, down, gated, ids, out, kHidden, 512, t * kUsed, kExperts, 1,
                              g_stream);
}
// Routed experts for verification rows of 4..8 tokens, using the grouped
// gate/up and down-mask kernels. `groups` is the device buffer RouterFused
// filled; its first slots*256 words are followed by down scratch (576 bytes
// per slot) and its masks start at slots * kRouterDownOffset words.
std::int32_t gk_moe_rows_grouped(int gt, const void* gate, const void* up, const F* x,
                                 const void* xq, const std::int32_t* ids, void* groups,
                                 F* gated, int dt, const void* down, F* out,
                                 std::uint32_t n) {
  const int t = static_cast<int>(n);
  const int slots = t * kUsed;
  int rc = qwen4exp_mmq_moe_gated_vec_routed(
      gt, gate, up, x, xq, ids, static_cast<std::int32_t*>(groups), gated, 512, kHidden, t,
      kExperts, kUsed, g_stream);
  if (rc != 0) return rc;
  // RouterFused wrote the slot masks at the start of `groups`; the down
  // kernel's Q8_1 scratch is separate (576 bytes per slot, 64 slots max).
  if (g_grouped_scratch == nullptr) {
    if (hipMalloc(&g_grouped_scratch, std::size_t{64} * 576 + 256) != hipSuccess)
      return -3;
  }
  void* scratch = g_grouped_scratch;
  const auto* masks = reinterpret_cast<const std::int32_t*>(
      static_cast<const std::int32_t*>(groups) + static_cast<std::size_t>(slots) * q::kRouterDownOffset);
  return qwen4exp_mmq_moe_down_vec_masks(dt, down, gated, scratch, masks, out, slots,
                                         g_stream);
}
// Routed experts for wide passes (9..64 tokens): grouped gate/up and sorted
// routed down over all rows in one pass, using RouterBatch's groups and order.
std::int32_t gk_moe_rows_routed(int gt, const void* gate, const void* up, const F* x,
                                const void* xq, const std::int32_t* ids, std::int32_t* groups,
                                std::int32_t* order, F* gated, int dt, const void* down,
                                F* out, std::uint32_t n) {
  const int t = static_cast<int>(n);
  const int rc = qwen4exp_mmq_moe_gated_vec_routed(gt, gate, up, x, xq, ids, groups, gated, 512,
                                                   kHidden, t, kExperts, kUsed, g_stream);
  if (rc != 0) return rc;
  return qwen4exp_mmq_moe_down_vec_routed(dt, down, gated, ids, order, out, kHidden, 512,
                                          t * kUsed, kExperts, g_stream);
}
// A decode pass's indexer (key and query projections, key ring, pooled block
// keys) in one launch. pos (DEVICE): [position, first incomplete block].
std::uint64_t gk_index_fused_bytes() { return q::IndexerFusedStateBytes(); }
std::int32_t gk_index_fused(void* state, const void* wk, const void* wq, const F* x, F* ik, F* iq,
                            F* ring, const F* q_norm, const F* k_norm, H* blocks,
                            const std::uint32_t* pos, std::uint32_t n, std::uint32_t capacity,
                            F eps) {
  return q::IndexerDecodeFused({.wk = wk, .wq = wq, .type = q::WeightType::kBF16, .x = x,
                                .k = kHidden, .ik = ik, .iq = iq, .ring = ring,
                                .q_gamma = q_norm, .k_gamma = k_norm, .blocks = blocks,
                                .first_block = pos + 1, .start_pos = pos, .n_tokens = n,
                                .heads = kIdxHeads, .dim = kIdxDim, .ratio = kRatio,
                                .rotary_dim = kRotary, .theta = kTheta, .eps = eps,
                                .capacity = capacity, .pool_blocks = n / kRatio + 1,
                                .rope = nullptr, .yarn = {}, .state = state},
                               g_stream)
             ? 0
             : -1;
}
// Decode attention as Executor::DefaultAttention runs it for 1-8 rows: past
// kBudget keys each row reads only its best 512 blocks (rows still inside the
// budget stay dense), key tiles split over 8 blocks, output gate and Q8_1
// rows in the merge. partials: n * 16 * 8 * 258 floats; lists: n * 512 words;
// scores: n * max_blocks + gk_score_extra() floats.
std::int32_t gk_attn_rows(const F* query, const F* gate, const H* keys, const H* values, F* out,
                          void* out_q8, F* partials, std::uint32_t n, const std::uint32_t* pos,
                          std::uint32_t start, const F* iq, const H* blocks, std::uint32_t* mask,
                          std::uint32_t mask_words, F* scores, std::uint32_t* lists,
                          std::uint32_t* counts) {
  const bool sparse = start + n > kBudget;
  if (sparse) {
    const std::uint32_t live = (start + n) / kRatio;
    const std::uint32_t max_blocks = ((start + n + kRatio - 1) / kRatio + 31) / 32 * 32;
    if (max_blocks > mask_words * 32) return -2;
    q::SelectBlocks(iq, blocks, mask, scores, n, pos, 0, kIdxHeads, kIdxDim, kRatio,
                    kBudget / kRatio, mask_words, max_blocks, g_stream, live, nullptr, nullptr,
                    lists, counts);
  }
  q::Attention(query, keys, values, sparse ? mask : nullptr, mask_words, out, partials, 8, n, pos,
               16, 2, 256, kRatio, g_stream, lists, counts, kBudget / kRatio, kBudget, sparse,
               gate, out_q8);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}
// Graph-replay variant for multi-session sparse attention at depths past
// kBudget: the launch grid covers the full mask capacity (mask_words * 32
// blocks) and SelectBlocks derives the live range from the device position
// pointer, so a captured graph can replay as positions advance. The host-side
// `start` argument is unused; callers only use this when every query is
// already beyond kBudget.
std::int32_t gk_attn_rows_graph(const F* query, const F* gate, const H* keys,
                               const H* values, F* out, void* out_q8, F* partials,
                               std::uint32_t n, const std::uint32_t* pos,
                               std::uint32_t start, const F* iq, const H* blocks,
                               std::uint32_t* mask, std::uint32_t mask_words, F* scores,
                               std::uint32_t* lists, std::uint32_t* counts) {
  (void)start;
  const std::uint32_t max_blocks = mask_words * 32;
  q::SelectBlocks(iq, blocks, mask, scores, n, pos, 0, kIdxHeads, kIdxDim, kRatio,
                  kBudget / kRatio, mask_words, max_blocks, g_stream, 0, nullptr, nullptr,
                  lists, counts);
  q::Attention(query, keys, values, mask, mask_words, out, partials, 8, n, pos,
               16, 2, 256, kRatio, g_stream, lists, counts, kBudget / kRatio, kBudget, true,
               gate, out_q8);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}
// Token embeddings on the device, as Gufo's DeviceModel keeps them: the
// model's IQ4_NL table re-encoded once as Q8_0 (exactly: both are 32-value
// blocks with one F16 scale, and the IQ4_NL code book is int8), then rows
// gathered by EmbedTokens.
// A `[u8]` argument passes as (pointer, length), so iq4_bytes is the slice's
// length and is checked against the table's size.
// Asynchronous host transfers for the prefill layer loop (Gufo overlaps its
// expert-count download with the shared expert). Host buffers must be pinned.
thread_local hipEvent_t g_copy_event = nullptr;
std::uint64_t gk_pinned(std::uint64_t bytes) {
  void* p = nullptr;
  if (hipHostMalloc(&p, bytes, hipHostMallocDefault) != hipSuccess) return 0;
  return reinterpret_cast<std::uint64_t>(p);
}
std::int32_t gk_unpinned(std::uint64_t p) {
  return p != 0 ? (hipHostFree(reinterpret_cast<void*>(p)) == hipSuccess ? 0 : -1) : 0;
}
std::int32_t gk_copy_async(std::uint64_t dst, std::uint64_t src, std::uint64_t bytes, std::int32_t kind) {
  return hipMemcpyAsync(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), bytes,
                        static_cast<hipMemcpyKind>(kind), g_stream) == hipSuccess
             ? 0
             : -1;
}
std::int32_t gk_write_device_segments(const char* path, std::uint64_t path_len,
                                      const std::uint8_t* header, std::uint64_t header_len,
                                      const std::uint64_t* ptrs, std::uint64_t nptrs,
                                      const std::uint64_t* sizes, std::uint64_t nsizes) {
  if (nptrs != nsizes) return -1;
  std::string path_str(path, static_cast<std::size_t>(path_len));
  FILE* f = std::fopen(path_str.c_str(), "wb");
  if (!f) return -1;
  bool ok = true;
  std::uint64_t hash = 14695981039346656037ULL;
  auto mix = [&](const std::uint8_t* bytes, std::size_t n) {
    for (std::size_t j = 0; j < n; ++j) {
      hash ^= bytes[j];
      hash *= 1099511628211ULL;
    }
  };
  if (header_len > 0U) {
    mix(header, static_cast<std::size_t>(header_len));
    if (std::fwrite(header, 1U, static_cast<std::size_t>(header_len), f) != header_len) {
      ok = false;
    }
  }
  const std::size_t chunk = 4U * 1024U * 1024U;
  std::uint8_t* host = ok ? static_cast<std::uint8_t*>(std::malloc(chunk)) : nullptr;
  if (ok && !host) ok = false;
  for (std::uint64_t i = 0; ok && i < nptrs; ++i) {
    std::uint64_t off = 0;
    while (ok && off < sizes[i]) {
      const std::uint64_t left = sizes[i] - off;
      const std::size_t n = left < chunk ? static_cast<std::size_t>(left) : chunk;
      if (hipMemcpy(host, reinterpret_cast<const void*>(ptrs[i] + off), n,
                    hipMemcpyDeviceToHost) != hipSuccess) {
        ok = false;
        break;
      }
      mix(host, n);
      if (std::fwrite(host, 1U, n, f) != n) {
        ok = false;
        break;
      }
      off += n;
    }
  }
  if (host) std::free(host);
  if (ok) {
    std::uint8_t tail[8];
    for (int j = 0; j < 8; ++j) tail[j] = static_cast<std::uint8_t>(hash >> (8 * j));
    if (std::fwrite(tail, 1U, 8U, f) != 8U) ok = false;
  }
  if (std::fclose(f) != 0) ok = false;
  return ok ? 0 : -1;
}
std::int32_t gk_event_record() {
  if (g_copy_event == nullptr &&
      hipEventCreateWithFlags(&g_copy_event, hipEventDisableTiming) != hipSuccess) {
    return -1;
  }
  return hipEventRecord(g_copy_event, g_stream) == hipSuccess ? 0 : -1;
}
std::int32_t gk_event_wait() {
  return (g_copy_event != nullptr && hipEventSynchronize(g_copy_event) == hipSuccess) ? 0 : -1;
}
std::uint64_t gk_toktab_upload(const std::uint8_t* iq4, std::uint64_t iq4_bytes,
                               std::uint64_t rows, std::uint64_t cols) {
  static const std::int8_t kBook[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                         1,    13,   25,   38,   53,   69,   89,   113};
  const std::uint64_t blocks = cols / 32;
  if (blocks == 0 || rows == 0) return 0;
  if (blocks > SIZE_MAX / 18 || blocks > SIZE_MAX / 34) return 0;
  const std::size_t src_row = blocks * 18, dst_row = blocks * 34;
  if (rows > SIZE_MAX / src_row) return 0;
  if (iq4_bytes != rows * src_row) return 0;
  if (rows > SIZE_MAX / dst_row) return 0;
  const std::size_t bytes = rows * dst_row;
  std::vector<std::uint8_t> out(bytes);
  for (std::uint64_t r = 0; r < rows; ++r) {
    const std::uint8_t* in = iq4 + r * src_row;
    std::uint8_t* o = out.data() + r * dst_row;
    for (std::uint64_t b = 0; b < blocks; ++b) {
      std::memcpy(o + b * 34, in + b * 18, 2);
      auto* qs = reinterpret_cast<std::int8_t*>(o + b * 34 + 2);
      const std::uint8_t* nib = in + b * 18 + 2;
      for (int j = 0; j < 16; ++j) {
        qs[j] = kBook[nib[j] & 15];
        qs[j + 16] = kBook[nib[j] >> 4];
      }
    }
  }
  void* dev = nullptr;
  if (hipMalloc(&dev, bytes) != hipSuccess) return 0;
  if (hipMemcpy(dev, out.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
    (void)hipFree(dev);
    return 0;
  }
  return reinterpret_cast<std::uint64_t>(dev);
}
std::int32_t gk_embed_tokens(std::uint64_t table, const std::uint32_t* ids, F* res,
                             std::uint32_t n, std::uint32_t streams) {
  q::EmbedTokens(reinterpret_cast<const void*>(table), q::WeightType::kQ8_0,
                 reinterpret_cast<const std::int32_t*>(ids), res, n, kHidden, streams, g_stream);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}
// The Q6_K output head: converted once in place to Gufo's planar layout
// (q6_Kp_*), which the screened head reads. All full-head calls keep the same
// logits bit for bit through qwen4exp_mmq_q6_Kp_head_preq; q6_Kp with an M
// prefix that is a multiple of 8 serves the draft head's 98,304 rows.
thread_local const void* g_head_w = nullptr;
thread_local void* g_head_sketch = nullptr;
thread_local bool g_head_planar = false;
static constexpr int kScreenRows = 8;
thread_local void* g_screen_scratch = nullptr;
thread_local float* g_screen_bounds = nullptr;
thread_local qwen4exp_mmq_screen_selection* g_screen_selections = nullptr;
thread_local unsigned* g_screen_masks = nullptr;
thread_local qwen4exp_mmq_screen_entry* g_screen_kept_host = nullptr;
thread_local qwen4exp_mmq_screen_entry* g_screen_kept_dev = nullptr;
static void ReleaseHeadAlloc() {
  if (g_head_sketch != nullptr) {
    (void)hipFree(g_head_sketch);
    g_head_sketch = nullptr;
  }
  g_head_planar = false;
  g_head_w = nullptr;
  if (g_screen_scratch != nullptr) {
    (void)hipFree(g_screen_scratch);
    g_screen_scratch = nullptr;
  }
  if (g_screen_bounds != nullptr) {
    (void)hipFree(g_screen_bounds);
    g_screen_bounds = nullptr;
  }
  if (g_screen_selections != nullptr) {
    (void)hipFree(g_screen_selections);
    g_screen_selections = nullptr;
  }
  if (g_screen_masks != nullptr) {
    (void)hipFree(g_screen_masks);
    g_screen_masks = nullptr;
  }
  if (g_screen_kept_host != nullptr) {
    (void)hipHostFree(g_screen_kept_host);
    g_screen_kept_host = nullptr;
  }
  g_screen_kept_dev = nullptr;
}
int gk_head_planarize(const void* w, int M, int K) {
  if (w == nullptr || qwen4exp_mmq_q6_Kp_convertible(w, M, K) != 1) return 0;
  ReleaseHeadAlloc();
  if (qwen4exp_mmq_q6_Kp_convert(const_cast<void*>(w), M, K, g_stream) != 0) return -1;
  const std::size_t bytes = qwen4exp_mmq_head_sketch_bytes(M, K);
  if (bytes == 0) return -1;
  void* sketch = nullptr;
  if (hipMalloc(&sketch, bytes) != hipSuccess) return -1;
  if (qwen4exp_mmq_q6_Kp_head_sketch(w, M, K, sketch, g_stream) != 0) {
    (void)hipFree(sketch);
    return -1;
  }
  g_head_w = w;
  g_head_sketch = sketch;
  g_head_planar = true;
  return 1;
}
int gk_head_screen_prep(int M, int K) {
  if (!g_head_planar) return -1;
  const std::size_t scratch = qwen4exp_mmq_q8_0p_screen_scratch_bytes();
  auto fail = [&]() {
    if (g_screen_scratch != nullptr) (void)hipFree(g_screen_scratch);
    if (g_screen_bounds != nullptr) (void)hipFree(g_screen_bounds);
    if (g_screen_selections != nullptr) (void)hipFree(g_screen_selections);
    if (g_screen_masks != nullptr) (void)hipFree(g_screen_masks);
    if (g_screen_kept_host != nullptr) (void)hipHostFree(g_screen_kept_host);
    g_screen_scratch = nullptr;
    g_screen_bounds = nullptr;
    g_screen_selections = nullptr;
    g_screen_masks = nullptr;
    g_screen_kept_host = nullptr;
    g_screen_kept_dev = nullptr;
    return -1;
  };
  const int mask_words = (M + 31) / 32;
  if (hipMalloc(&g_screen_scratch, scratch) != hipSuccess ||
      hipMemset(g_screen_scratch, 0, scratch) != hipSuccess ||
      hipMalloc(&g_screen_bounds, static_cast<std::size_t>(M) * kScreenRows * sizeof(float)) != hipSuccess ||
      hipMalloc(&g_screen_selections, kScreenRows * sizeof(*g_screen_selections)) != hipSuccess ||
      hipMalloc(&g_screen_masks, static_cast<std::size_t>(kScreenRows) * mask_words * sizeof(unsigned)) != hipSuccess ||
      hipMemset(g_screen_masks, 0, static_cast<std::size_t>(kScreenRows) * mask_words * sizeof(unsigned)) != hipSuccess)
    return fail();
  qwen4exp_mmq_screen_selection hs[kScreenRows] = {};
  for (int i = 0; i < kScreenRows; ++i) hs[i] = {1U, -1, -1, 0.0F, 0.0F};
  if (hipMemcpy(g_screen_selections, hs, sizeof(hs), hipMemcpyHostToDevice) != hipSuccess)
    return fail();
  void* host = nullptr;
  if (hipHostMalloc(&host, static_cast<std::size_t>(kScreenRows) * QWEN4EXP_MMQ_SCREEN_KEPT *
                                sizeof(qwen4exp_mmq_screen_entry),
                    hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess)
    return fail();
  g_screen_kept_host = static_cast<qwen4exp_mmq_screen_entry*>(host);
  void* dev = nullptr;
  if (hipHostGetDevicePointer(&dev, host, 0) != hipSuccess) return fail();
  g_screen_kept_dev = static_cast<qwen4exp_mmq_screen_entry*>(dev);
  return 0;
}
static int screen_launch(const void* xq, int M, int N, int K,
                         const unsigned* masks_host, int mask_words) {
  if (!g_head_planar || g_screen_kept_host == nullptr || N < 1 || N > kScreenRows) return -1;
  qwen4exp_mmq_screen_selection hs[kScreenRows];
  for (int i = 0; i < kScreenRows; ++i)
    hs[i] = {1U, -1, (masks_host != nullptr && i < N) ? i : -1, 0.0F, 0.0F};
  if (masks_host != nullptr) {
    const int words = (M + 31) / 32;
    if (mask_words != words || mask_words <= 0) return -1;
    if (hipMemcpy(g_screen_masks, masks_host,
                  static_cast<std::size_t>(N) * mask_words * sizeof(unsigned),
                  hipMemcpyHostToDevice) != hipSuccess)
      return -1;
  }
  if (hipMemcpy(g_screen_selections, hs, sizeof(hs), hipMemcpyHostToDevice) != hipSuccess)
    return -1;
  // Unused entries keep the sentinel row; the kernel writes row 0's header and
  // its kept entries from index 1 on.
  for (int t = 0; t < N; ++t)
    for (int i = 0; i < QWEN4EXP_MMQ_SCREEN_KEPT; ++i)
      g_screen_kept_host[static_cast<std::size_t>(t) * QWEN4EXP_MMQ_SCREEN_KEPT + i].row = 0xFFFFFFFFU;
  const int rc = qwen4exp_mmq_q6_Kp_screen_head_preq(
      g_head_w, g_head_sketch, xq, g_screen_bounds, g_screen_scratch, M, N, K,
      g_screen_selections, g_screen_masks, g_screen_kept_dev, g_stream);
  return rc == 0 ? 0 : -1;
}
int gk_head_screen(const void* xq, int M, int N, int K) {
  return screen_launch(xq, M, N, K, nullptr, 0);
}
int gk_head_screen_masks(const void* xq, int M, int N, int K,
                         const unsigned* masks_host, int mask_words) {
  if (masks_host == nullptr) return -1;
  return screen_launch(xq, M, N, K, masks_host, mask_words);
}
std::uint64_t gk_screen_kept_host() {
  return reinterpret_cast<std::uint64_t>(g_screen_kept_host);
}
// Release every GPU/host allocation cached across kernel calls so a server can
// unload its model without restarting the process. Safe to call repeatedly.
extern "C" void gk_shim_release() {
  for (auto& [k, e] : g_q4_dense) {
    if (e.q4 != nullptr) (void)hipFree(e.q4);
  }
  g_q4_dense.clear();
  if (g_pf != nullptr) {
    (void)hipStreamDestroy(g_pf);
    g_pf = nullptr;
  }
  if (g_pf_fork != nullptr) {
    (void)hipEventDestroy(g_pf_fork);
    g_pf_fork = nullptr;
  }
  if (g_copy_event != nullptr) {
    (void)hipEventDestroy(g_copy_event);
    g_copy_event = nullptr;
  }
  if (g_grouped_scratch != nullptr) {
    (void)hipFree(g_grouped_scratch);
    g_grouped_scratch = nullptr;
  }
  ReleaseHeadAlloc();
}
// Forward the head kernel's return code so launch/argument errors surface
// immediately instead of turning into silently corrupted logits.
int gk_head_q6k(const void* w, const void* x, void* out, int M, int N, int K,
                hipStream_t stream) {
  if (g_head_planar && w == g_head_w)
    return qwen4exp_mmq_q6_Kp_head_preq(w, x, static_cast<float*>(out), M, N, K, stream);
  return qwen4exp_mmq_q6_K_head_wmma_preq(w, x, static_cast<float*>(out), M, N, K, stream);
}
// Draft block (MTP) glue, as Executor::MtpBody.
std::int32_t gk_rms_norm_dim(const F* x, const F* gamma, F* out, std::uint32_t n,
                             std::uint32_t dim, F eps) {
  q::RmsNormRows(x, gamma, out, n, dim, 1, eps, g_stream);
  return FinishLaunch();
}
std::int32_t gk_mtp_add(const F* embedding, F* res, std::uint32_t n) {
  q::MtpAddEmbedding(embedding, res, n, kHidden, kStreams, g_stream);
  return FinishLaunch();
}
// Draft row's greedy token and the float bits of its softmax probability;
// out[0..1], as old Argmax + ArgmaxConfidence together gave.
std::int32_t gk_draft_token(const F* logits, void* scratch, std::int32_t* out,
                            std::uint32_t vocab) {
  const q::DraftIds ids{vocab, nullptr, 0};
  q::SelectDraftToken(logits, static_cast<q::ArgmaxCandidate*>(scratch), out, vocab, ids,
                      g_stream);
  return FinishLaunch();
}
// gk_ple with the rolling history kept at each proper prefix.
std::int32_t gk_ple_rows(const F* key, const F* query, const F* value, F* gated, F* norm,
                         const F* conv_norm, const F* conv_w, F* history, F* history_scratch,
                         F* conv, F* res, std::uint32_t n, F eps, F* snap) {
  q::PleGate(key, query, value, gated, n, kHidden, kStreams, g_stream);
  if (hipGetLastError() != hipSuccess) return -1;
  q::RmsNormRows(gated, conv_norm, norm, n, kHc, kStreams, eps, g_stream);
  if (hipGetLastError() != hipSuccess) return -1;
  q::PleConv(norm, conv_w, history, history_scratch, conv, stride_rows(snap, 9 * kHc), n, kHc, 4,
             3, g_stream);
  if (hipGetLastError() != hipSuccess) return -1;
  q::PleInject(res, gated, conv, std::size_t{n} * kHc, g_stream);
  return FinishLaunch();
}
// Gufo's single-token fused recurrent step (Executor::LinearAttention's
// GatedDeltaNet call): conv, recurrence, norm/gate epilogue and the
// alpha/beta projection in one launch; out_q8_1 also receives the output's
// Q8_1 rows for the next ssm_out projection.
extern "C" std::int32_t gk_gdn_f16_init(const void* state) {
  if (!GdnF16Enabled() || state == nullptr) return 0;
  return EnsureGdn16(state) != nullptr ? 0 : -1;
}
std::uint64_t gk_gdn_fused_state_bytes() { return q::GdnFusedStateBytes(); }
std::int32_t gk_gdn_fused(const F* qkv, const F* z, const F* alpha_beta, const F* conv_w, const F* a,
                          const F* dt, const F* norm_w, F* conv_state, F* conv_scratch, F* qn,
                          F* kn, F* raw, F* state, F* out, void* out_q8_1, void* fused_state,
                          const void* ab_w, std::uint32_t ab_type, const F* ab_x, F* ab_out,
                          std::uint32_t ab_k, std::uint32_t n, F eps, F* snap_state,
                          F* snap_conv) {
  if (GdnF16Enabled() && snap_state == nullptr && snap_conv == nullptr && ab_w != nullptr) {
    void* s16 = EnsureGdn16(state);
    if (s16 == nullptr) return -1;
    q::SmallGemm(ab_w, static_cast<q::WeightType>(ab_type), ab_x, ab_out, n, 2 * 32,
                 ab_k, g_stream);
    return gk_gdn_f16(qkv, z, ab_out, conv_w, a, dt, norm_w, conv_state,
                      conv_scratch, qn, kn, raw, static_cast<__half*>(s16), out,
                      out_q8_1, ab_x, ab_out, n, eps, g_stream);
  }
  q::GdnAlphaBeta proj{};
  if (ab_w != nullptr)
    proj = q::GdnAlphaBeta{ab_w, static_cast<q::WeightType>(ab_type), ab_x, ab_out, ab_k};
  return q::GatedDeltaNet(qkv, kSsmRows, z, kSsmRows, alpha_beta, conv_w, a, dt, norm_w,
                          conv_state, conv_scratch, qn, kn, raw, state, out, nullptr,
                          state_rows(snap_state), stride_rows(snap_conv, 3 * kHc), n,
                          16, 32, 128, 4, false, false, eps, g_stream, nullptr, {}, 0, out_q8_1,
                          nullptr, fused_state, proj, {}, {})
             ? 0
             : -1;
}
// ---- fused decode mixer (HcMixQ8Fused): combine + HC mixer in one launch ----
std::uint64_t gk_hc_fused_bytes() { return q::HcMixQ8FusedStateBytes(); }
std::int32_t gk_hc_epilogue8(const F* xn, const F* gate, const F* inject_w, F* mixed, F* inject,
                             void* mixed_q8, std::uint32_t n) {
  q::HcMixEpilogue(xn, gate, inject_w, mixed, inject, n, kHidden, kStreams, g_stream, mixed_q8);
  return FinishLaunch();
}
std::int32_t gk_hc_combine8(F* res, const F* block_out, const F* inject, std::uint32_t n) {
  q::HcCombine(res, block_out, inject, q::HcInjectParts(kHidden), nullptr, nullptr, n, kHidden,
               kStreams, 1.0e-6F, g_stream, true);
  return FinishLaunch();
}
// Gufo's Executor::Combine + HcMix fused: combines block_out into res, then
// runs the mixer (norm, down, SiLU, up, epilogue) writing mixed and mixed_q8.
// With moe_out, runs the deferred MoeEpilogue into block_out first. All
// pointers are device addresses; inject/inject_out have [streams][8] floats.
// Router projection + top-k (+ counts) in one launch, Gufo's decode route.
std::uint64_t gk_router_fused_bytes() { return q::RouterFusedStateBytes(); }
std::int32_t gk_router_fused(void* state, const void* w, std::uint32_t type, const F* x, F* logits,
                             std::int32_t* ids, F* weights, std::uint32_t* counts, std::uint32_t n,
                             std::uint32_t m, std::uint32_t k, std::uint32_t n_experts,
                             std::uint32_t top_k, void* groups) {
  return q::RouterFused(w, static_cast<q::WeightType>(type), x, logits, ids, weights, n, m, k,
                        n_experts, top_k, state, g_stream, counts,
                        static_cast<std::int32_t*>(groups))
             ? 0
             : -1;
}
std::uint64_t gk_router_batch_bytes() { return q::RouterBatchStateBytes(); }
std::int32_t gk_router_batch(void* state, const void* w, std::uint32_t type, const F* x, F* logits,
                             std::int32_t* ids, F* weights, std::uint32_t n, std::uint32_t m,
                             std::uint32_t k, std::uint32_t n_experts, std::uint32_t top_k,
                             std::int32_t* groups, std::int32_t* order) {
  return q::RouterBatch(w, static_cast<q::WeightType>(type), x, logits, ids, weights, n, m, k,
                        n_experts, top_k, state, groups, order, g_stream)
             ? 0
             : -1;
}
std::int32_t gk_hc_fused(void* state, const F* down, const F* up, F* res, F* block_out,
                         const F* inject, const F* gamma, F* xn, void* xn_q8, F* lo, void* lo_q8,
                         const F* inject_w, F* mixed, void* mixed_q8, F* inject_out, F eps,
                         const F* moe_out, const F* moe_weights, const F* moe_shared,
                         const F* moe_gate, std::uint32_t moe_k, const void* next,
                         std::uint64_t next_bytes, std::uint32_t n) {
  q::HcFusedMix mix{};
  mix.down = down;
  mix.up = up;
  mix.res = res;
  mix.block_out = block_out;
  mix.inject = inject;
  // After the unfused HcMixEpilogue (parts = Blocks(hidden) = 8) and before
  // the next fused launch, which reads this same layout.
  mix.inject_parts = q::HcInjectParts(kHidden);
  mix.gamma = gamma;
  mix.xn = xn;
  mix.xn_q8 = xn_q8;
  mix.lo = lo;
  mix.lo_q8 = lo_q8;
  mix.lo_q8_cols = static_cast<std::uint32_t>(qwen4exp_mmq_q8_1_bytes(1, kRank) / 36 * 32);
  mix.inject_w = inject_w;
  mix.mixed = mixed;
  mix.mixed_q8 = mixed_q8;
  mix.inject_out = inject_out;
  mix.hidden = kHidden;
  mix.streams = kStreams;
  mix.rank = kRank;
  mix.eps = eps;
  mix.scale = 1.0F / static_cast<F>(kStreams);
  mix.next = next;
  mix.next_bytes = next_bytes;
  if (moe_out != nullptr) {
    if (block_out == nullptr || moe_weights == nullptr || moe_shared == nullptr ||
        moe_gate == nullptr || moe_k > q::hc_fused_detail::kFusedMoeSlots)
      return -2;
    mix.moe_out = moe_out;
    mix.moe_block_out = block_out;
    mix.moe_weights = moe_weights;
    mix.moe_shared = moe_shared;
    mix.moe_gate = moe_gate;
    mix.moe_gate_stride = kExperts + 1;
    mix.moe_k = moe_k;
  }
  return q::HcMixQ8Fused<gufo::models::qwen4exp::kQwen4_35B_A3BGeometry>(state, mix, n, g_stream)
             ? 0
             : -1;
}
}  // extern "C"
