#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("gemv_q4_0(Tensor! out, Tensor x, Tensor weight) -> ()");
  ops.def("gemv_q4_0_repacked(Tensor! out, Tensor x, Tensor weight) -> ()");
#if defined(METAL_KERNEL)
  ops.impl("gemv_q4_0", torch::kMPS, &gemv_q4_0);
  ops.impl("gemv_q4_0_repacked", torch::kMPS, &gemv_q4_0_repacked);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
