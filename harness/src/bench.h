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
  int sessions = 5;  // independent repeats of a paired comparison
  // Sessions whose medians the rounds cannot pin down to this precision are
  // discarded and retried.
  //
  // This has to stay tight even though judge_pair also weighs a win against the
  // same error: the bootstrap assumes independent rounds, and a thin shape drifts
  // within a session, so its error is understated. At 5% one identical kernel in
  // 300 won on a thin shape; at 1% none did.
  double max_median_se_pct = 1.0;
  // Attempts allowed per session the comparison needs, and the most rounds one
  // attempt may use. A session that misses the precision gate is retried with
  // twice the rounds, because round-to-round error averages down as 1/sqrt(n):
  // that measures a hard shape by spending time on it, instead of loosening the
  // gate and letting a blurry median count.
  int session_attempts = 8;
  int max_rounds = 384;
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
  BenchStats stats;  // candidate times; cov_pct is the quietest session's error
  std::vector<double> speedup_log;
  std::vector<double> self_log;
  // Per session, the standard error of the two medians, in log units. The
  // verdict is judged against it, so a blurry session makes a claim harder to
  // support instead of being thrown away unexamined.
  std::vector<double> err_log;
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
  // Worst session's standard error of its medians, in percent: the same scale as
  // the max_median_se_pct gate, so the two can be compared directly.
  double median_se_pct = 0;
  double worst_shape_speedup = 0;
  bool win = false;  // worst session beats the noise and no shape is slower
};

PairVerdict judge_pair(const std::vector<ShapeTiming> &shapes);

}  // namespace vharness
