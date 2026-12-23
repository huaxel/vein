// C names for the Gufo prefill kernels that the hosts call. Forwarding only:
// no memory, scheduling or timing happens here.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace q = gufo::models::qwen4exp::rocm;

extern "C" {
std::uint64_t gk_q8_bytes(std::uint64_t n, std::uint64_t k) { return q::Q8TiledBytes(n, k); }
void gk_quantize_q8(const void* x, void* out, std::uint64_t n, std::uint64_t k) {
  q::QuantizeQ8Tiled(static_cast<const float*>(x), out, n, k, nullptr);
}
std::int32_t gk_dense_q8(const void* w, const void* xq, void* y, std::uint64_t n, std::uint64_t m,
                         std::uint64_t k) {
  return q::W8A8Gemm(w, xq, static_cast<float*>(y), n, m, k, nullptr) ? 0 : -1;
}
std::uint64_t gk_compact_rows(std::uint64_t slots, std::uint64_t experts) {
  return q::RoutedCompactRows(slots, experts);
}
void gk_compact(const void* ids, const void* counts, void* bounds, void* cursors, void* rows_token,
                void* rows_slot, std::uint32_t tokens, std::uint32_t used, std::uint32_t experts) {
  using I = std::int32_t;
  q::RoutedCompact(static_cast<const I*>(ids), static_cast<const std::uint32_t*>(counts),
                   static_cast<I*>(bounds), static_cast<I*>(cursors), static_cast<I*>(rows_token),
                   static_cast<I*>(rows_slot), tokens, used, experts, nullptr);
}
std::int32_t gk_moe_gated(const void* gate, const void* up, std::uint32_t ggml_type, const void* x,
                          const void* tiles, std::uint32_t n_tiles, const void* bounds,
                          const void* rows_token, const void* rows_slot, void* out, std::uint64_t m,
                          std::uint64_t k) {
  using I = std::int32_t;
  return q::RoutedGatedF16Gemm(gate, up, static_cast<q::WeightType>(ggml_type),
                               static_cast<const __half*>(x), static_cast<const I*>(tiles), n_tiles,
                               static_cast<const I*>(bounds), static_cast<const I*>(rows_token),
                               static_cast<const I*>(rows_slot), static_cast<__half*>(out), m, k,
                               nullptr)
             ? 0
             : -1;
}

// ---- the rest of a recurrent (GDN) + MoE layer, Qwen4-35B-A3B geometry ----
using F = float;
using H = __half;
constexpr std::uint32_t kHidden = 2048, kStreams = 4, kHc = 8192, kRank = 256, kChannels = 8192,
                        kSsmRows = 12288, kExperts = 256, kUsed = 8;

void gk_rms_norm(const F* x, const F* gamma, F* out, std::uint32_t n, F eps) {
  q::RmsNormRows(x, gamma, out, n, kHc, kStreams, eps, nullptr);
}
void gk_narrow(const F* x, void* out, std::uint64_t count) {
  q::NarrowActivations(x, out, false, count, nullptr);
}
void gk_silu_scale(F* x, F scale, std::uint64_t count) { q::SiluScale(x, scale, count, nullptr); }
std::uint64_t gk_padded_stride(std::uint64_t n, std::uint64_t m, std::uint64_t k) {
  return q::DenseF16PaddedStride(n, m, k);
}
std::int32_t gk_dense_f16(const void* w, const H* x, F* out, std::uint64_t n, std::uint64_t m,
                          std::uint64_t k, std::uint64_t stride) {
  return q::DenseF16Gemm(w, x, out, n, m, k, nullptr, stride) ? 0 : -1;
}
std::int32_t gk_small_f16(const void* w, const H* x, F* out, std::uint64_t n, std::uint64_t m,
                          std::uint64_t k) {
  return q::UnquantizedF16Gemm(w, x, out, n, m, k, nullptr) ? 0 : -1;
}
std::uint32_t gk_inject_parts() { return q::HcInjectPartsVec4(kHidden); }
void gk_hc_epilogue(const F* xn, const F* gate, const F* inject_w, F* mixed, F* inject,
                    std::uint32_t n) {
  q::HcMixEpilogueVec4(xn, gate, inject_w, mixed, inject, n, kHidden, kStreams, nullptr);
}
std::int32_t gk_ssm_in(const void* w, const H* x, const F* conv_w, const F* history, F* qkvz,
                       F* convolved, std::uint32_t n) {
  return q::DenseF16SsmGemm(w, x, conv_w, history, qkvz, convolved, n, kSsmRows, kHidden, kChannels,
                            4, nullptr)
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
                          true, eps, nullptr, out_half, {}, stride)
             ? 0
             : -1;
}
// Reads res and the mixer output; writes the next norm (F16 and tiled Q8), the
// deferred stream weights and the next inject partials. 0 when deferred.
std::int32_t gk_combine_mixer(F* res, const F* block_out, F* inject, const F* gamma, H* xn,
                              void* xn_q8, std::uint32_t n, F eps, F* defer_w, const F* inject_w) {
  return q::HcCombineF16(res, block_out, inject, q::HcInjectPartsVec4(kHidden), gamma, xn, xn_q8, n,
                         kHidden, kStreams, eps, nullptr, defer_w, inject, inject_w)
             ? 0
             : -1;
}
std::int32_t gk_hc_down(const void* w, const void* xn_q8, H* out, std::uint32_t n) {
  return q::HcDownF16Gemm(w, xn_q8, out, n, kRank, kHc, nullptr) ? 0 : -1;
}
std::int32_t gk_hc_mix(const void* up, const H* lo, const H* xn, H* mixed, void* mixed_q8,
                       std::uint32_t n) {
  return q::HcMixF16Gemm(up, lo, xn, nullptr, nullptr, mixed, mixed_q8, nullptr, n, kHidden, kRank,
                         nullptr)
             ? 0
             : -1;
}
void gk_router_topk(const F* logits, std::int32_t* ids, F* weights, std::uint32_t* counts,
                    std::uint32_t n) {
  q::RouterTopK(logits, kExperts + 1, ids, weights, n, kExperts, kUsed, nullptr);
  q::ExpertCounts(ids, counts, n, kExperts, kUsed, nullptr);
}
void gk_swiglu_half(const F* gate, const F* up, H* out, std::uint64_t count) {
  q::SwigluHalf(gate, up, out, count, nullptr);
}
std::int32_t gk_moe_down(const void* w, std::uint32_t ggml_type, const H* x,
                         const std::int32_t* tiles, std::uint32_t n_tiles,
                         const std::int32_t* bounds, const std::int32_t* rows_slot, H* out) {
  return q::RoutedF16Gemm(w, static_cast<q::WeightType>(ggml_type), x, tiles, n_tiles, 128, bounds,
                          rows_slot, rows_slot, nullptr, nullptr, out, kHidden, 512, nullptr)
             ? 0
             : -1;
}
// Applies the deferred mixer update and the MoE output to res in one pass.
std::int32_t gk_combine_moe(F* res, const H* down, const F* weights, const F* shared,
                            const F* router, const F* inject, std::uint32_t n, F eps,
                            const F* block_out, const F* defer_w) {
  return q::HcCombineMoeF16(res, down, weights, shared, router + kExperts, kExperts + 1, kUsed,
                            inject, q::HcInjectPartsVec4(kHidden), nullptr, nullptr, nullptr, n,
                            kHidden, kStreams, eps, nullptr, block_out, defer_w)
             ? 0
             : -1;
}
}
