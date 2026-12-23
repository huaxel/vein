// Host-only bridge from the control to Gufo's CPU dequantisers. Compiled with
// the host compiler: hipcc would treat this TU as device code.
#include <cstddef>

#include "src/runtime/quant/ggml_dequant.hpp"

void MoeRefDequant(int type, const void* src, float* dst, std::size_t k) {
  switch (type) {
    case 12: gufo::quant::DequantizeQ4_K(src, dst, k); break;
    case 13: gufo::quant::DequantizeQ5_K(src, dst, k); break;
    case 14: gufo::quant::DequantizeQ6_K(src, dst, k); break;
    default: for (std::size_t i = 0; i < k; ++i) dst[i] = 0.0f; break;
  }
}
