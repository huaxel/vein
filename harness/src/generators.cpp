#include "generators.h"

#include "oracle.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace vharness {

const char *gen_name(Gen g) {
  switch (g) {
    case Gen::Benign: return "benign";
    case Gen::Cancellation: return "catastrophic_cancellation";
    case Gen::DynamicRange: return "dynamic_range_subnormal";
    case Gen::NonFinite: return "ieee754_nonfinite";
    case Gen::Unaligned: return "unaligned_pointer";
    case Gen::EdgeShape: return "pathological_shape";
    case Gen::Saturation: return "softmax_saturation";
  }
  return "unknown";
}

std::vector<Gen> generators_for(const std::string &op) {
  if (op == "transpose") {
    return {Gen::Benign, Gen::NonFinite, Gen::Unaligned, Gen::EdgeShape};
  }
  if (op == "exp") {
    return {Gen::Benign, Gen::DynamicRange, Gen::NonFinite, Gen::Unaligned};
  }
  if (op == "rmsnorm") {
    return {Gen::Benign, Gen::Cancellation, Gen::DynamicRange, Gen::NonFinite,
            Gen::Unaligned, Gen::EdgeShape};
  }
  if (op == "gemm") {
    return {Gen::Benign, Gen::Cancellation, Gen::DynamicRange, Gen::Unaligned,
            Gen::EdgeShape};
  }
  return {Gen::Benign};
}

bool gen_fills(Gen g) {
  return g == Gen::Benign || g == Gen::Cancellation || g == Gen::DynamicRange ||
         g == Gen::NonFinite;
}

size_t pointer_offset(Gen g, vrand::Rng &rng) {
  if (g != Gen::Unaligned) return 0;
  return 1 + size_t(rng.below(3));  // 1..3 floats past a 16-byte boundary
}

namespace {

float as_float(double v) {
  if (v > 3.4e38) return std::numeric_limits<float>::infinity();
  if (v < -3.4e38) return -std::numeric_limits<float>::infinity();
  return float(v);
}

void fill_benign(size_t n, vrand::Rng &rng, std::vector<float> &v) {
  for (size_t i = 0; i < n; ++i) v[i] = as_float(0.5 * rng.normal());
}

void fill_cancellation(size_t n, vrand::Rng &rng, std::vector<float> &v) {
  // Alternating huge opposing magnitudes across the reduction axis, with a tiny
  // signal that vanishes if the accumulator drops below fp32.
  for (size_t i = 0; i < n; ++i) {
    switch (i % 4) {
      case 0: v[i] = 10000.0f; break;
      case 1: v[i] = -10000.0f; break;
      case 2: v[i] = 0.001f; break;
      default: v[i] = as_float(0.001 * rng.uniform(0.5, 1.5)); break;
    }
  }
  for (size_t i = n - 1; i > 0; --i) {
    size_t j = size_t(rng.below(int(i) + 1));
    float t = v[i];
    v[i] = v[j];
    v[j] = t;
  }
}

void fill_dynamic_range(size_t n, vrand::Rng &rng, std::vector<float> &v) {
  static const float cliffs[] = {
      65504.0f,        // fp16 max
      6.10351562e-05f, // fp16 min normal
      448.0f,          // fp8 e4m3 max
      57344.0f,        // fp8 e5m2 max
      1.17549435e-38f, // fp32 min normal
      std::numeric_limits<float>::denorm_min(),
  };
  for (size_t i = 0; i < n; ++i) {
    if (i % 3 == 0) {
      v[i] = cliffs[(i / 3) % (sizeof(cliffs) / sizeof(cliffs[0]))];
    } else if (i % 3 == 1) {
      // dense subnormals
      v[i] = std::numeric_limits<float>::denorm_min() * float(1 + rng.below(64));
    } else {
      v[i] = as_float(rng.uniform(-2.0, 2.0));
    }
  }
}

void fill_nonfinite(size_t n, vrand::Rng &rng, std::vector<float> &v) {
  for (size_t i = 0; i < n; ++i) v[i] = as_float(0.25 * rng.normal());
  if (n > 0) {
    uint32_t qnan = 0x7fc00001u, snan = 0x7f800001u, ninf = 0xff800000u,
             inf = 0x7f800000u, negzero = 0x80000000u;
    float f;
    std::memcpy(&f, &qnan, 4); v[0] = f;
    std::memcpy(&f, &ninf, 4); v[n - 1] = f;
    std::memcpy(&f, &snan, 4); v[n / 2] = f;
    std::memcpy(&f, &inf, 4); v[n / 2 + (n > 3 ? 1 : 0)] = f;
    std::memcpy(&f, &negzero, 4); v[size_t(rng.below(int(n)))] = f;
  }
}

}  // namespace

void fill_inputs(const Contract &c, Gen g, const std::vector<int> &dims,
                 vrand::Rng &rng, std::vector<float> &a, std::vector<float> &b) {
  (void)c;
  size_t a_elems = 0, b_elems = 0;
  std::string err;
  if (!op_input_elems(c.op, dims, a_elems, b_elems, err)) return;
  a.assign(a_elems, 0.0f);
  b.assign(b_elems, 0.0f);

  switch (g) {
    case Gen::Cancellation:
      fill_cancellation(a_elems, rng, a);
      if (b_elems) {
        for (size_t i = 0; i < b_elems; ++i) b[i] = as_float(rng.uniform(-0.05, 0.05));
        if (b_elems > 2) b[1] = 1.0f;
      }
      break;
    case Gen::DynamicRange:
      fill_dynamic_range(a_elems, rng, a);
      fill_dynamic_range(b_elems, rng, b);
      break;
    case Gen::NonFinite:
      if (c.op == "gemm") {
        fill_benign(a_elems, rng, a);
        fill_benign(b_elems, rng, b);
      } else {
        fill_nonfinite(a_elems, rng, a);
        fill_nonfinite(b_elems, rng, b);
      }
      break;
    case Gen::Benign:
    case Gen::Unaligned:
    case Gen::EdgeShape:
    case Gen::Saturation:
    default:
      fill_benign(a_elems, rng, a);
      fill_benign(b_elems, rng, b);
      break;
  }
}

}  // namespace vharness
