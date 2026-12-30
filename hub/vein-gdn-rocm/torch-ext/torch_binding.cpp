#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def(
      "gated_delta_net(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor state) "
      "-> Tensor");
  ops.def("delta_gates(Tensor b, Tensor a, Tensor a_log, Tensor dt_bias) -> Tensor[]");
  ops.def("rms_norm_gate(Tensor x, Tensor weight, Tensor gate, float eps) -> Tensor");
  ops.def("causal_conv_update(Tensor state, Tensor x, Tensor weight, Tensor? bias, bool silu) -> Tensor");
  ops.def(
      "causal_conv_update_qk_l2_norm(Tensor state, Tensor x, Tensor weight, Tensor? bias, "
      "int n_key_heads, int n_v_heads, float eps, bool silu) -> Tensor");
  ops.def("l2_norm(Tensor x, float eps) -> Tensor");
  ops.def("supports_gated_delta_net(int head_dim) -> bool");
  ops.impl("supports_gated_delta_net", &supports_gated_delta_net);
#if defined(ROCM_KERNEL)
  ops.impl("gated_delta_net", torch::kCUDA, &gated_delta_net);
  ops.impl("l2_norm", torch::kCUDA, &l2_norm);
  ops.impl("delta_gates", torch::kCUDA, &delta_gates);
  ops.impl("rms_norm_gate", torch::kCUDA, &rms_norm_gate);
  ops.impl("causal_conv_update", torch::kCUDA, &causal_conv_update);
  ops.impl("causal_conv_update_qk_l2_norm", torch::kCUDA, &causal_conv_update_qk_l2_norm);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
