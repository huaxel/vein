#pragma once
#include <memory>
#include <string>
#include <vector>

#include "candidate.h"
#include "contract.h"
#include "device_runner.h"

namespace vharness {

constexpr double kMinWinPct = 0.5;  // smallest speedup that counts as a win

struct BenchConfig {
  int warmup = 6;
  int reps = 48;
  long long ring_min_bytes = 8LL << 20;
  int max_slots = 16;
  int min_slots = 2;
  int sessions = 5;             // independent repeats of a paired comparison
  double max_spread_pct = 2.0;  // noisier sessions are discarded and retried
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
  // The timed kernel computed a wrong result: a correctness failure, not noise.
  bool wrong_output = false;
  std::string err;
};

struct ShapeData;

// One kernel that can be timed: a CPU plugin or a GPU pipeline.
class BenchArm {
 public:
  virtual ~BenchArm() = default;
  virtual bool setup(const ShapeData &d, std::string &err) = 0;
  virtual bool run(int slot, double &ns, double &wall_ns, std::string &err) = 0;
  virtual bool output(int slot, std::vector<float> &out, std::string &err) = 0;
};

std::unique_ptr<BenchArm> cpu_arm(Candidate &cand, const Contract &c);
// A GPU backend (Metal or ROCm) timed through its device clock.
std::unique_ptr<BenchArm> device_arm(DeviceRunner &runner, const Contract &c);

// Absolute timing of one kernel on one shape.
bool benchmark_one(BenchArm &arm, const Contract &c, const std::vector<int> &dims,
                   const BenchConfig &cfg, BenchStats &out);

// One shape of a paired comparison. Each session gives one log speedup over the
// baseline and one log ratio between two copies of the baseline, taken in the
// same rounds, which shows how large a difference noise alone produces.
// A win must also reach kMinWinPct: on a quiet machine five self-comparisons can
// agree within a few hundredths of a percent and understate the noise.
struct ShapeTiming {
  std::vector<int> dims;
  BenchStats stats;  // candidate times; cov_pct is the quietest session's spread
  std::vector<double> speedup_log;
  std::vector<double> self_log;
  bool measured = false;
};

// `base` and `control` run the same baseline kernel. False means a kernel failed;
// a comparison that is only too noisy returns true with `measured` false.
bool benchmark_shape(BenchArm &cand, BenchArm &base, BenchArm &control,
                     const Contract &c, const std::vector<int> &dims,
                     const BenchConfig &cfg, ShapeTiming &out);

struct PairVerdict {
  double speedup = 0;      // geomean over shapes, median over sessions
  double speedup_low = 0;  // geomean over shapes in the worst session
  double noise_pct = 0;    // largest baseline-vs-itself difference in a session
  double worst_shape_speedup = 0;
  bool win = false;  // worst session beats the noise and no shape is slower
};

PairVerdict judge_pair(const std::vector<ShapeTiming> &shapes);

}  // namespace vharness
