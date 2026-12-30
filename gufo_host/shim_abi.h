// Shared C ABI declarations for the Gufo kernel shim functions used by the
// C++ control. Including this header from both shim.cpp and control.cpp makes
// the compiler check that the definitions and the test control agree.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

extern "C" {
void gk_set_stream(void* s);
std::uint64_t gk_curr_stream();
inline hipStream_t gk_curr_hip_stream() { return reinterpret_cast<hipStream_t>(gk_curr_stream()); }

// Optional Blood GPU MoE FFN path (blood_ffn.hip.cpp), called by shim.cpp.
void* blood_ffn_ctx_new();
void* blood_ffn_ctx_new_gufo();
void blood_ffn_ctx_free(void* ctx);
std::int32_t blood_moe_gated(void* ctx, const void* gate, const void* up, std::uint32_t ggml_type,
                             const void* x, const void* tiles, std::uint32_t n_tiles,
                             const void* bounds, const void* rows_token, const void* rows_slot,
                             void* out, std::uint64_t m, std::uint64_t k, hipStream_t stream);
std::int32_t blood_moe_down(void* ctx, const void* w, std::uint32_t ggml_type, const void* x,
                            const void* tiles, std::uint32_t n_tiles, const void* bounds,
                            const void* rows_slot, void* out, hipStream_t stream);
void blood_prof_gufo_begin(void* ctx, hipStream_t stream);
void blood_prof_gufo_end(void* ctx, int kind, hipStream_t stream);
// Optional Blood GPU dense prefill paths (blood_dense.hip.cpp), called by shim.cpp.
int blood_dense_f16(const void* w, const void* x, void* out, std::uint64_t n,
                    std::uint64_t m, std::uint64_t k, std::uint64_t stride,
                    hipStream_t stream);
int blood_w8a8_gemm(const void* w, const void* x_tiled, void* out, std::uint64_t batch,
                    std::uint64_t m, std::uint64_t k, hipStream_t stream);
int blood_w8a8_hcdown(const void* w, const void* x_tiled, void* out, std::uint64_t batch,
                      std::uint64_t m, std::uint64_t k, hipStream_t stream);
int blood_hcmix_f16(const void* up, const void* low_rank, const void* xn, void* mixed,
                    void* mixed_half, void* mixed_q8, std::uint64_t n, std::uint64_t hidden,
                    std::uint64_t rank, std::uint64_t half_stride, std::uint64_t xn_pad,
                    hipStream_t stream);
int blood_small_f16(const void* w, const void* x, void* out, std::uint64_t n,
                    std::uint64_t m, std::uint64_t k, hipStream_t stream);
std::uint64_t gk_q8_bytes(std::uint64_t, std::uint64_t);
std::int32_t gk_quantize_q8(const void*, void*, std::uint64_t, std::uint64_t);
std::int32_t gk_write_device_segments(const char*, std::uint64_t, const std::uint8_t*, std::uint64_t, const std::uint64_t*, std::uint64_t, const std::uint64_t*, std::uint64_t);
std::int32_t gk_dense_q8(const void*, const void*, void*, std::uint64_t, std::uint64_t, std::uint64_t);
std::uint64_t gk_compact_rows(std::uint64_t, std::uint64_t);
std::int32_t gk_compact(const void*, const void*, void*, void*, void*, void*, std::uint32_t,
                        std::uint32_t, std::uint32_t);
std::uint64_t gk_q8_1_bytes(std::uint64_t, std::uint64_t);
std::int32_t gk_quantize_q8_1(const void*, void*, std::uint64_t, std::uint64_t);
std::int32_t gk_attn_in(const void*, const __half*, const float*, const float*, float*, float*,
                        __half*, __half*, std::uint32_t, const std::uint32_t*, float);
std::int32_t gk_attend(const float*, const float*, const __half*, const __half*,
                       const std::uint32_t*, std::uint32_t, float*, std::uint32_t,
                       std::uint32_t start);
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
std::uint64_t gk_ffn_ctx_new();
std::uint64_t gk_ffn_ctx_new_gufo();
void gk_ffn_ctx_free(std::uint64_t ctx);
std::int32_t gk_moe_gated(std::uint64_t, const void*, const void*, std::uint32_t, const void*,
                          const void*, std::uint32_t, const void*, const void*, const void*, void*,
                          std::uint64_t, std::uint64_t);
std::int32_t gk_moe_down(std::uint64_t, const void*, std::uint32_t, const __half*,
                         const std::int32_t*, std::uint32_t, const std::int32_t*,
                         const std::int32_t*, __half*);
std::int32_t gk_head_screen_masks(const void*, int, int, int, const unsigned*, int);
void gk_shim_release();
}
