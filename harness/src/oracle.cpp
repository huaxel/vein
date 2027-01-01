#include "oracle.h"

#include <cmath>
#include <cstring>

namespace vharness {
namespace {

// Apple GPUs (and some ROCm configurations) flush denormals to zero. When the
// contract declares that policy the reference models it too, so the comparison
// stays strict instead of everyone agreeing to ignore tiny numbers.
inline double maybe_flush(double v, bool ftz) {
  if (!ftz) return v;
  const double smallest_normal = 1.17549435082228751e-38;  // FLT_MIN
  if (v != 0.0 && std::fabs(v) < smallest_normal) return 0.0;
  return v;
}

}  // namespace

bool op_input_elems(const std::string &op, const std::vector<int> &dims,
                    size_t &a_elems, size_t &b_elems, std::string &err) {
  if (op == "transpose" && dims.size() == 2) {
    a_elems = size_t(dims[0]) * size_t(dims[1]);
    b_elems = 0;
    return true;
  }
  if (op == "exp" && dims.size() == 1) {
    a_elems = size_t(dims[0]);
    b_elems = 0;
    return true;
  }
  if (op == "rmsnorm" && dims.size() == 1) {
    a_elems = size_t(dims[0]);
    b_elems = size_t(dims[0]);
    return true;
  }
  if (op == "gemm" && dims.size() == 3) {
    a_elems = size_t(dims[0]) * size_t(dims[2]);
    b_elems = size_t(dims[2]) * size_t(dims[1]);
    return true;
  }
  err = "shape/op mismatch for " + op + " " + shape_str(dims);
  return false;
}

bool compute_reference(const Contract &c, const std::vector<int> &dims,
                       const std::vector<float> &a, const std::vector<float> &b,
                       RefResult &out, std::string &err) {
  size_t a_elems = 0, b_elems = 0;
  if (!op_input_elems(c.op, dims, a_elems, b_elems, err)) return false;
  if (a.size() < a_elems || b.size() < b_elems) {
    err = "input buffers too small for " + shape_str(dims);
    return false;
  }

  out = RefResult{};
  const bool ftz = c.subnormal_policy == "flush_to_zero";
  if (c.op == "transpose") {
    const int m = dims[0], n = dims[1];
    out.out_elems = size_t(m) * size_t(n);
    out.y.assign(out.out_elems, 0.0);
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        out.y[size_t(j) * size_t(m) + size_t(i)] = double(a[size_t(i) * size_t(n) + size_t(j)]);
      }
    }
    return true;
  }
  if (c.op == "exp") {
    out.out_elems = size_t(dims[0]);
    out.y.assign(out.out_elems, 0.0);
    for (size_t i = 0; i < out.out_elems; ++i) {
      out.y[i] = maybe_flush(std::exp(maybe_flush(double(a[i]), ftz)), ftz);
    }
    return true;
  }
  if (c.op == "rmsnorm") {
    const int n = dims[0];
    out.out_elems = size_t(n);
    out.y.assign(out.out_elems, 0.0);
    out.err_bound.assign(out.out_elems, 0.0);
    const double u = unit_roundoff(c.accum_precision);
    const double k = double(n);
    const double gamma = (k * u) / (1.0 - k * u > 0.0 ? (1.0 - k * u) : 1e-30);
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
      double x = maybe_flush(double(a[i]), ftz);
      ss += x * x;
    }
    const double mean = ss / k;
    const double denom = mean + double(c.eps);
    const double scale = denom > 0.0 ? 1.0 / std::sqrt(denom) : 0.0;
    for (int i = 0; i < n; ++i) {
      double x = maybe_flush(double(a[i]), ftz);
      double w = maybe_flush(double(b[i]), ftz);
      double y = maybe_flush(x * scale * w, ftz);
      out.y[i] = y;
      // Perturbation of the shared mean plus the two output multiplies.
      double sensitivity = (denom > 0.0) ? (ss / (2.0 * k * denom)) : 0.0;
      out.err_bound[i] = std::fabs(y) * (gamma * sensitivity + 2.0 * u);
    }
    return true;
  }
  if (c.op == "gemm") {
    const int m = dims[0], n = dims[1], kdim = dims[2];
    out.out_elems = size_t(m) * size_t(n);
    out.y.assign(out.out_elems, 0.0);
    out.err_bound.assign(out.out_elems, 0.0);
    const double u = unit_roundoff(c.accum_precision);
    const double kk = double(kdim);
    const double gamma = (kk * u) / (1.0 - kk * u > 0.0 ? (1.0 - kk * u) : 1e-30);
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        double acc = 0.0;
        double abs_sum = 0.0;
        for (int t = 0; t < kdim; ++t) {
          double av = maybe_flush(double(a[size_t(i) * size_t(kdim) + size_t(t)]), ftz);
          double bv = maybe_flush(double(b[size_t(t) * size_t(n) + size_t(j)]), ftz);
          acc += av * bv;
          abs_sum += std::fabs(av * bv);
        }
        out.y[size_t(i) * size_t(n) + size_t(j)] = maybe_flush(acc, ftz);
        out.err_bound[size_t(i) * size_t(n) + size_t(j)] = gamma * abs_sum;
      }
    }
    return true;
  }
  err = "unsupported op '" + c.op + "'";
  return false;
}

}  // namespace vharness
