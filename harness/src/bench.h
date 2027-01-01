#pragma once
#include <string>
#include <vector>

#include "candidate.h"
#include "contract.h"
#include "metal_backend.h"

namespace vharness {

struct BenchConfig {
  int warmup = 6;
  int reps = 48;
  long long ring_min_bytes = 8LL << 20;
  int max_slots = 16;
  int min_slots = 2;
};

struct BenchStats {
  double median_ns = 0;      // thread CPU time (see bench.cpp)
  double wall_median_ns = 0; // preemption-inclusive wall median, for reference
  double p95_ns = 0;
  double cov_pct = 0;
  double min_ns = 0;
  double max_ns = 0;
  int reps = 0;
  int slots = 1;
  long long ring_bytes = 0;
  bool ring_met_target = false;
  // True when every ring slot's timed output matched the oracle afterwards,
  // which is what makes output caching or a shape-hardcoded shortcut visible.
  bool slots_verified = false;
  int slots_checked = 0;
  std::string err;
};

bool benchmark_candidate(Candidate &cand, const Contract &c,
                         const std::vector<int> &dims, const BenchConfig &cfg,
                         BenchStats &out);

// Device path: the runner must already be prepared and configured with at least
// cfg.max_slots buffer sets. Timings are GPU-side, so host scheduling does not
// enter the sample.
bool benchmark_metal(MetalRunner &runner, const Contract &c,
                     const std::vector<int> &dims, const BenchConfig &cfg,
                     BenchStats &out);

// Number of ring slots this contract's operands need to reach the bust target.
int bench_slot_count(const Contract &c, const std::vector<int> &dims,
                     const BenchConfig &cfg, long long &payload_bytes);

}  // namespace vharness
