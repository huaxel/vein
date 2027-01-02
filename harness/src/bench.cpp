#include "bench.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

#include "check.h"
#include "oracle.h"
#include "prng.h"

namespace vharness {
namespace {

double now_ns_wall() {
  using clock = std::chrono::steady_clock;
  return double(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    clock::now().time_since_epoch())
                    .count());
}

// Thread CPU time excludes time this thread spent descheduled, so a busy shared
// host cannot fake a variance failure. Device backends use GPU timestamps
// instead; the verdict records which clock was used.
double now_ns_thread() {
  struct timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return double(ts.tv_sec) * 1e9 + double(ts.tv_nsec);
}

// Trimmed statistics shared by the host and device timing paths.
void finalize_stats(const std::vector<double> &samples,
                    const std::vector<double> &wall_samples, BenchStats &out) {
  std::vector<double> sorted = samples;
  std::sort(sorted.begin(), sorted.end());
  // Trim to the 10th-90th percentile: preemption and scheduler jitter live in
  // the tails, while a genuinely unstable kernel stays unstable in the body.
  const double q1 = sorted[sorted.size() / 10];
  const double q3 = sorted[(sorted.size() * 9) / 10];
  std::vector<double> kept;
  for (double v : sorted) {
    if (v >= q1 && v <= q3) kept.push_back(v);
  }
  if (kept.empty()) kept = sorted;
  out.median_ns = kept[kept.size() / 2];
  out.min_ns = sorted.front();
  out.max_ns = sorted.back();
  size_t p95_idx = size_t(std::ceil(0.95 * double(sorted.size())));
  if (p95_idx > 0) --p95_idx;
  out.p95_ns = sorted[std::min(p95_idx, sorted.size() - 1)];
  out.reps = int(samples.size());
  out.wall_median_ns = out.median_ns;
  if (!wall_samples.empty()) {
    std::vector<double> wall_sorted = wall_samples;
    std::sort(wall_sorted.begin(), wall_sorted.end());
    out.wall_median_ns = wall_sorted[wall_sorted.size() / 2];
  }
  double mean = 0.0;
  for (double v : kept) mean += v;
  mean /= double(kept.size());
  double var = 0.0;
  for (double v : kept) var += (v - mean) * (v - mean);
  var /= double(kept.size());
  out.cov_pct = mean > 0.0 ? 100.0 * std::sqrt(var) / mean : 0.0;
}


}  // namespace

// Inputs and references for one shape, shared by every arm so the oracle runs
// once. Each slot has its own values, so a cached output cannot match them all.
struct ShapeData {
  std::vector<int> dims;
  size_t a_elems = 0, b_elems = 0, out_elems = 0;
  int slots = 1;
  long long ring_bytes = 0;
  std::vector<std::vector<float>> a, b;
  std::vector<RefResult> ref;

  int dim(size_t i) const { return i < dims.size() ? dims[i] : 0; }
};

namespace {

bool make_shape_data(const Contract &c, const std::vector<int> &dims,
                     const BenchConfig &cfg, ShapeData &d, std::string &err) {
  d.dims = dims;
  if (!op_input_elems(c.op, dims, d.a_elems, d.b_elems, err) ||
      !op_out_elems(c.op, dims, d.out_elems, err)) {
    return false;
  }
  const long long payload =
      (long long)((d.a_elems + d.b_elems + d.out_elems) * sizeof(float));
  if (payload > 0 && cfg.ring_min_bytes > 0) {
    d.slots = int(std::min<long long>((cfg.ring_min_bytes + payload - 1) / payload,
                                      cfg.max_slots));
  }
  d.slots = std::max(cfg.min_slots, d.slots);
  d.ring_bytes = payload * d.slots;
  vrand::Rng rng(0x5EED5EEDu ^ (unsigned)c.hash.size());
  d.a.resize(size_t(d.slots));
  d.b.resize(size_t(d.slots));
  d.ref.resize(size_t(d.slots));
  for (size_t s = 0; s < size_t(d.slots); ++s) {
    d.a[s].resize(d.a_elems);
    d.b[s].resize(d.b_elems);
    for (float &v : d.a[s]) v = float(0.5 * rng.normal());
    for (float &v : d.b[s]) v = float(0.5 * rng.normal());
    if (!compute_reference(c, dims, d.a[s], d.b[s], d.ref[s], err)) return false;
  }
  return true;
}

class CpuArm : public BenchArm {
 public:
  CpuArm(Candidate &cand, const Contract &c) : cand_(cand), c_(c) {}
  ~CpuArm() override { std::free(arena_); }

  bool setup(const ShapeData &d, std::string &err) override {
    d_ = &d;
    // One 2 MiB-aligned arena holds every slot's a, b and guarded output at the
    // same offsets, so a fresh session (new addresses) lands on the same cache
    // sets. With one allocation per buffer the relative offsets differ from
    // session to session, and a kernel can be far slower on some placements:
    // the 1x8 pilot kernel ran 158 us or 190 us at [128,128,128] depending on
    // which session it got, which no number of retries could settle.
    const size_t kAlign = 2u << 20;
    auto round_up = [](size_t n, size_t a) { return (n + a - 1) / a * a; };
    const size_t a_bytes = round_up(d.a_elems * sizeof(float), 64);
    const size_t b_bytes = round_up(d.b_elems * sizeof(float), 64);
    const size_t out_bytes =
        round_up(2 * GuardedBuffer::kGuard + d.out_elems * sizeof(float), 64);
    const size_t stride = a_bytes + b_bytes + out_bytes;
    const size_t total = round_up(stride * size_t(d.slots), kAlign);
    std::free(arena_);
    arena_ = nullptr;
    if (posix_memalign(&arena_, kAlign, total) != 0 || !arena_) {
      arena_ = nullptr;
      err = "out of memory allocating " + std::to_string(total) + " bytes";
      return false;
    }
    ring_ = std::vector<Slot>(size_t(d.slots));
    for (size_t s = 0; s < ring_.size(); ++s) {
      unsigned char *base = static_cast<unsigned char *>(arena_) + s * stride;
      if (a_bytes) std::memcpy(base, d.a[s].data(), d.a_elems * sizeof(float));
      if (b_bytes)
        std::memcpy(base + a_bytes, d.b[s].data(), d.b_elems * sizeof(float));
      ring_[s].a = a_bytes ? reinterpret_cast<float *>(base) : nullptr;
      ring_[s].b = b_bytes ? reinterpret_cast<float *>(base + a_bytes) : nullptr;
      unsigned char *out = base + a_bytes + b_bytes;
      ring_[s].out.attach(out, out_bytes, d.out_elems, 0);
      ring_[s].out.arm(d.out_elems, 0);
    }
    return true;
  }

  bool run(int slot, double &ns, double &wall_ns, std::string &) override {
    Slot &s = ring_[size_t(slot)];
    s.out.poison();
    vein_call args;
    args.a = s.a;
    args.b = s.b;
    args.out = s.out.data;
    args.m = d_->dim(0);
    args.n = d_->dim(1);
    args.k = d_->dim(2);
    args.eps = float(c_.eps);
    const double w0 = now_ns_wall();
    const double t0 = now_ns_thread();
    cand_.entry(&args);
    ns = now_ns_thread() - t0;
    wall_ns = now_ns_wall() - w0;
    return true;
  }

  bool output(int slot, std::vector<float> &out, std::string &) override {
    const float *p = ring_[size_t(slot)].out.data;
    out.assign(p, p + d_->out_elems);
    return true;
  }

 private:
  struct Slot {
    float *a = nullptr, *b = nullptr;
    GuardedBuffer out;
  };
  Candidate &cand_;
  const Contract &c_;
  const ShapeData *d_ = nullptr;
  void *arena_ = nullptr;
  std::vector<Slot> ring_;
};

// The runner must already be prepared. Device timings are GPU-side, so host
// scheduling does not enter the sample; a backend that batches launches for
// timer resolution reports the mean per launch here.
class DeviceArm : public BenchArm {
 public:
  DeviceArm(DeviceRunner &runner, const Contract &c) : runner_(runner), c_(c) {}

  bool setup(const ShapeData &d, std::string &err) override {
    d_ = &d;
    const long long a_bytes = (long long)d.a_elems * 4;
    const long long b_bytes = (long long)d.b_elems * 4;
    if (!runner_.configure(d.slots, a_bytes, b_bytes, (long long)d.out_elems * 4, err)) {
      return false;
    }
    for (int s = 0; s < d.slots; ++s) {
      if (!runner_.upload(s, d.a[size_t(s)].data(), a_bytes,
                          d.b_elems ? d.b[size_t(s)].data() : nullptr, b_bytes, err)) {
        return false;
      }
    }
    return true;
  }

  bool run(int slot, double &ns, double &wall_ns, std::string &err) override {
    const double w0 = now_ns_wall();
    if (!runner_.dispatch(slot, d_->dim(0), d_->dim(1), d_->dim(2), float(c_.eps),
                          int(d_->out_elems), c_.elements_per_thread, err)) {
      return false;
    }
    wall_ns = now_ns_wall() - w0;
    ns = runner_.last_gpu_ms() * 1e6;
    return true;
  }

  bool output(int slot, std::vector<float> &out, std::string &err) override {
    out.assign(d_->out_elems, 0.0f);
    return runner_.download(slot, out.data(), (long long)d_->out_elems * 4, err);
  }

 private:
  DeviceRunner &runner_;
  const Contract &c_;
  const ShapeData *d_ = nullptr;
};

bool warm_up(BenchArm &arm, const ShapeData &d, const BenchConfig &cfg,
             std::string &err) {
  double ns = 0.0, wall = 0.0;
  // Touch every slot: a slot the timed loop never reaches would fail the check.
  for (int w = 0; w < std::max(cfg.warmup, d.slots); ++w) {
    if (!arm.run(w % d.slots, ns, wall, err)) return false;
  }
  return true;
}

bool check_slots(BenchArm &arm, const Contract &c, const ShapeData &d,
                 std::string &err, bool &wrong) {
  std::vector<float> actual;
  for (int s = 0; s < d.slots; ++s) {
    if (!arm.output(s, actual, err)) return false;
    NumericCheck nc = compare_outputs(c, actual, d.ref[size_t(s)], Gen::Benign);
    if (!nc.ok) {
      err = "ring slot " + std::to_string(s) + " output mismatch: " + nc.detail;
      wrong = true;
      return false;
    }
  }
  return true;
}

void describe_ring(const ShapeData &d, const BenchConfig &cfg, BenchStats &out) {
  out.slots = d.slots;
  out.ring_bytes = d.ring_bytes;
  out.ring_met_target = d.ring_bytes >= cfg.ring_min_bytes;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Standard error of the median, in log units, by a fixed-seed bootstrap.
//
// The median is what a session reports, so its own error is the yardstick for
// whether a shape can be measured. The spread of the individual rounds overstates
// that error by about sqrt(n): on a long thin GEMM the rounds spread 2.4-3.8%,
// which used to discard every session even against a 3.7x kernel. A bootstrap
// needs no assumption that the rounds are normal.
double median_se(const std::vector<double> &v) {
  const size_t n = v.size();
  if (n < 8) return 0.0;
  std::vector<double> buf(n), medians;
  medians.reserve(200);
  uint64_t s = 0x243F6A8885A308D3ull;  // fixed, so a verdict is reproducible
  for (int b = 0; b < 200; ++b) {
    for (size_t i = 0; i < n; ++i) {
      s ^= s << 13;
      s ^= s >> 7;
      s ^= s << 17;
      buf[i] = v[size_t(s % n)];
    }
    medians.push_back(median(buf));
  }
  double mean = 0.0, var = 0.0;
  for (double x : medians) mean += x;
  mean /= double(medians.size());
  for (double x : medians) var += (x - mean) * (x - mean);
  return std::sqrt(var / double(medians.size()));
}

}  // namespace

std::unique_ptr<BenchArm> cpu_arm(Candidate &cand, const Contract &c) {
  return std::unique_ptr<BenchArm>(new CpuArm(cand, c));
}

std::unique_ptr<BenchArm> device_arm(DeviceRunner &runner, const Contract &c) {
  return std::unique_ptr<BenchArm>(new DeviceArm(runner, c));
}

bool benchmark_one(BenchArm &arm, const Contract &c, const std::vector<int> &dims,
                   const BenchConfig &cfg, BenchStats &out) {
  out = BenchStats{};
  ShapeData d;
  if (!make_shape_data(c, dims, cfg, d, out.err)) return false;
  describe_ring(d, cfg, out);
  if (!arm.setup(d, out.err) || !warm_up(arm, d, cfg, out.err)) return false;
  std::vector<double> samples, wall_samples;
  for (int i = 0; i < cfg.reps; ++i) {
    double ns = 0.0, wall = 0.0;
    if (!arm.run(i % d.slots, ns, wall, out.err)) return false;
    samples.push_back(ns);
    wall_samples.push_back(wall);
  }
  if (samples.empty()) {
    out.err = "no benchmark samples";
    return false;
  }
  finalize_stats(samples, wall_samples, out);
  out.slots_verified = check_slots(arm, c, d, out.err, out.wrong_output);
  return out.slots_verified;
}

bool benchmark_shape(BenchArm &cand, BenchArm &base, BenchArm &control,
                     const Contract &c, const std::vector<int> &dims,
                     const BenchConfig &cfg, ShapeTiming &out) {
  out = ShapeTiming{};
  out.dims = dims;
  ShapeData d;
  if (!make_shape_data(c, dims, cfg, d, out.stats.err)) return false;
  describe_ring(d, cfg, out.stats);
  BenchArm *arms[3] = {&cand, &base, &control};
  // Every order of the three arms, so none always runs first or after another.
  static const int kOrders[6][3] = {{0, 1, 2}, {2, 1, 0}, {1, 2, 0},
                                    {0, 2, 1}, {2, 0, 1}, {1, 0, 2}};
  int rounds_wanted = cfg.reps;
  std::vector<double> samples, wall_samples;
  double quietest = -1.0;
  for (int attempt = 0; attempt < cfg.session_attempts * cfg.sessions &&
                        int(out.speedup_log.size()) < cfg.sessions; ++attempt) {
    // A multiple of six, so every rotation is used equally.
    const int rounds = std::max(1, std::max(rounds_wanted, 6) / 6) * 6;
    // Fresh buffers each session, so memory placement is part of the noise.
    for (BenchArm *arm : arms) {
      if (!arm->setup(d, out.stats.err) || !warm_up(*arm, d, cfg, out.stats.err)) {
        return false;
      }
    }
    std::vector<double> ratio, self_ratio, ns_body, wall_body;
    for (int r = 0; r < rounds; ++r) {
      double ns[3] = {0, 0, 0}, wall[3] = {0, 0, 0};
      for (int i : kOrders[r % 6]) {
        if (!arms[i]->run(r % d.slots, ns[i], wall[i], out.stats.err)) return false;
        if (!(ns[i] > 0.0)) {
          out.stats.err = "timer returned no elapsed time";
          return false;
        }
      }
      ratio.push_back(std::log(0.5 * (ns[1] + ns[2]) / ns[0]));
      self_ratio.push_back(std::log(ns[1] / ns[2]));
      ns_body.push_back(ns[0]);
      wall_body.push_back(wall[0]);
    }
    if (!check_slots(cand, c, d, out.stats.err, out.stats.wrong_output)) return false;
    for (BenchArm *arm : {&base, &control}) {
      bool wrong = false;
      if (!check_slots(*arm, c, d, out.stats.err, wrong)) {
        out.stats.err = "baseline: " + out.stats.err;
        return false;
      }
    }
    // How well this session pins the two medians it reports, in percent. A
    // session too blurry to say anything is retried; one that is measurable is
    // kept and its error is carried into the verdict.
    const double se = std::max(median_se(ratio), median_se(self_ratio));
    const double se_pct = 100.0 * se;
    if (quietest < 0.0 || se_pct < quietest) quietest = se_pct;
    if (se_pct > cfg.max_median_se_pct) {
      // Spend time rather than precision: twice the rounds halves the error of
      // the median, so the next attempt has a real chance at the gate.
      rounds_wanted = std::min(rounds_wanted * 2, cfg.max_rounds);
      continue;
    }
    out.speedup_log.push_back(median(ratio));
    out.self_log.push_back(median(self_ratio));
    out.err_log.push_back(se);
    samples.insert(samples.end(), ns_body.begin(), ns_body.end());
    wall_samples.insert(wall_samples.end(), wall_body.begin(), wall_body.end());
  }
  out.stats.slots_verified = true;
  out.measured = int(out.speedup_log.size()) == cfg.sessions;
  if (!samples.empty()) finalize_stats(samples, wall_samples, out.stats);
  out.stats.cov_pct = quietest;
  return true;
}

PairVerdict judge_pair(const std::vector<ShapeTiming> &shapes) {
  PairVerdict v;
  const size_t sessions = shapes.empty() ? 0 : shapes.front().speedup_log.size();
  if (sessions == 0) return v;
  std::vector<double> overall;
  double noise = 0.0, se_bar = 0.0;
  for (size_t i = 0; i < sessions; ++i) {
    double sum = 0.0, self = 0.0, se = 0.0;
    for (const ShapeTiming &s : shapes) {
      sum += s.speedup_log[i];
      self += s.self_log[i];
      if (i < s.err_log.size()) se += s.err_log[i];
    }
    overall.push_back(sum / double(shapes.size()));
    noise = std::max(noise, std::fabs(self / double(shapes.size())));
    se_bar = std::max(se_bar, se / double(shapes.size()));
  }
  const double low = *std::min_element(overall.begin(), overall.end());
  bool regressed = false;
  double worst = 0.0;
  for (size_t i = 0; i < shapes.size(); ++i) {
    double shape_noise = 0.0, shape_se = 0.0;
    for (double x : shapes[i].self_log) shape_noise = std::max(shape_noise, std::fabs(x));
    for (double x : shapes[i].err_log) shape_se = std::max(shape_se, x);
    const double m = median(shapes[i].speedup_log);
    worst = i == 0 ? m : std::min(worst, m);
    regressed = regressed || m < -std::max(shape_noise, shape_se);
  }
  v.speedup = std::exp(median(overall));
  v.speedup_low = std::exp(low);
  v.noise_pct = 100.0 * (std::exp(noise) - 1.0);
  // Straight percent, not the ratio form noise_pct uses: this is the number the
  // 1% session gate applies, so a reader can compare them directly.
  v.median_se_pct = 100.0 * se_bar;
  v.worst_shape_speedup = std::exp(worst);
  v.win = low > std::max(std::max(noise, se_bar), std::log1p(kMinWinPct / 100.0)) &&
          !regressed;
  return v;
}

}  // namespace vharness
