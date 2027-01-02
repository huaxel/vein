#pragma once
#include <map>
#include <string>
#include <vector>

#include "json.h"

namespace vharness {

// Public contract: everything the agent is allowed to know. Holdout shapes and
// keys live in the sealed contract and never enter the agent worktree.
struct Contract {
  int schema = 1;
  std::string kernel;
  std::string backend = "cpu-plugin";
  std::string op;
  std::string entry;
  std::string cls = "reduction_gemm";   // bitwise_exact | ulp | reduction
  std::string accum_precision = "fp32"; // fp32 | fp16 | bf16 | fp8
  std::string subnormal_policy = "strict";
  std::vector<std::string> compile_flags;
  std::vector<std::string> forbid_flags;
  double spill_bytes_max = 0.0;
  double lds_bytes_max = 65536.0;
  double occupancy_min_pct = 25.0;
  bool compute_bound_exception = false;
  std::vector<std::vector<int>> tuning_shapes;
  double ulp_max = 1.0;
  double transcendental_ulp_max = 4.0;
  double eps = 1e-6;
  long long cache_min_bytes = 8LL << 20;
  bool allow_nondeterminism = false;
  // Device launch geometry, shared by Metal and ROCm.
  int threads_per_group = 256;
  int elements_per_thread = 1;
  bool fast_math = false;
  // Device architecture string for backends that need one (ROCm: gfx1151).
  std::string arch = "gfx1151";

  vjson::Value raw;
  std::string hash;
  std::string path;      // contract file
  std::string artifact;  // compiled candidate artifact (set by the driver)
};

// Sealed contract: holdout shapes, jitter policy, and harness-only keys.
struct Sealed {
  std::vector<std::vector<int>> holdout_shapes;
  std::string verify_key;
  bool jitter_shapes = true;
  vjson::Value raw;
  std::string hash;
  std::string path;
};

bool load_contract(const std::string &path, Contract &c, std::string &err);
bool load_sealed(const std::string &path, Sealed &s, std::string &err);
bool validate_contract(const Contract &c, std::string &err);

// Reduction depth used by the Higham gamma_k term for this shape.
int reduction_depth(const Contract &c, const std::vector<int> &dims);
// Unit roundoff of the declared accumulation precision.
double unit_roundoff(const std::string &precision);
// Canonical compact serialization (stable key order) used for hashing.
std::string canonical_json(const vjson::Value &v);
// Element count of the output tensor for this op and shape.
bool op_out_elems(const std::string &op, const std::vector<int> &dims,
                  size_t &n, std::string &err);
std::string shape_str(const std::vector<int> &dims);
bool op_supported(const std::string &op);
// True for backends where the verifier compiles and launches the candidate
// itself, so no candidate-authored code runs on the host.
bool is_device_backend(const std::string &backend);

}  // namespace vharness
