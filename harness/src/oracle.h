#pragma once
#include <string>
#include <vector>

#include "contract.h"

namespace vharness {

// FP64 CPU reference. This is the oracle: it lives only in the verifier and is
// never exposed to the candidate.
struct RefResult {
  std::vector<double> y;          // fp64 reference values, out_elems long
  std::vector<double> err_bound;  // per-element absolute error bound (reduction)
  size_t out_elems = 0;
};

// Input element counts for a shape.
bool op_input_elems(const std::string &op, const std::vector<int> &dims,
                    size_t &a_elems, size_t &b_elems, std::string &err);

bool compute_reference(const Contract &c, const std::vector<int> &dims,
                       const std::vector<float> &a, const std::vector<float> &b,
                       RefResult &out, std::string &err);

}  // namespace vharness
