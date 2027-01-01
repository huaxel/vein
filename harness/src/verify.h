#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "candidate.h"
#include "contract.h"
#include "device_runner.h"
#include "json.h"
#include "static_gate.h"

namespace vharness {

struct VerifyOptions {
  std::string patch_sha;
  std::string seed_hex;   // derived keyed seed material
  std::string run_id;
  std::string timestamp_bucket;
  int max_tier = 3;       // 0..3
  int shrink_budget_ms = 200;
  bool holdout = false;
  std::vector<std::vector<int>> holdout_shapes;
  long long cache_min_bytes = 8LL << 20;
  bool skip_bench = false;
  // Candidate calls run in a forked child by default; --no-isolate is for
  // debugging the harness itself, never for evaluating untrusted code.
  bool isolate = true;
  int child_timeout_ms = 60000;
  // Non-empty for device backends: the verifier compiles and launches the
  // candidate itself, so no candidate-authored code runs on the host.
  std::string device_source;
  // Watchdog for a device dispatch that never finishes.
  int device_timeout_ms = 20000;
};

struct VerifyOutcome {
  bool ok = false;
  std::string status;      // PASS_CORRECTNESS | FAIL_CORRECTNESS | FAIL_HOLDOUT
  vjson::Value report;     // canonical diagnostic (agent-visible payload)
  std::string failure_detail;
  double max_ulp = 0.0;
  double max_scaled_err = 0.0;
  std::string worst_class;
};

// Derive a keyed seed from the harness-only key. The candidate never sees the
// key, so it cannot predict the inputs it will be tested on.
std::string derive_seed_hex(const std::string &verify_key,
                            const std::string &patch_sha,
                            const std::string &contract_hash,
                            const std::string &timestamp_bucket,
                            const std::string &run_id, int index);

uint64_t seed_to_u64(const std::string &hex);

VerifyOutcome verify_candidate(const Contract &c, Candidate &cand,
                               const VerifyOptions &opt,
                               const StaticGateResult *gate);

}  // namespace vharness
