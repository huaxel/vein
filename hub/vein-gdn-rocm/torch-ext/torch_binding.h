#pragma once

#include <torch/torch.h>

#include <optional>
#include <vector>

bool supports_gated_delta_net(int64_t head_dim);
at::Tensor l2_norm(const at::Tensor& x, double eps);
std::vector<at::Tensor> delta_gates(const at::Tensor& b, const at::Tensor& a,
                                    const at::Tensor& a_log, const at::Tensor& dt_bias);
at::Tensor rms_norm_gate(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& gate,
                         double eps);
at::Tensor causal_conv_update(const at::Tensor& state, const at::Tensor& x,
                              const at::Tensor& weight, const std::optional<at::Tensor>& bias,
                              bool silu);
at::Tensor causal_conv_update_qk_l2_norm(
    const at::Tensor& state, const at::Tensor& x, const at::Tensor& weight,
    const std::optional<at::Tensor>& bias, int64_t n_key_heads, int64_t n_v_heads,
    double eps, bool silu);
at::Tensor gated_delta_net(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                           const at::Tensor& g, const at::Tensor& beta, const at::Tensor& state);
