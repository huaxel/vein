#include "bench.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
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

struct Slot {
  std::vector<float> a, b;
  GuardedBuffer out;
};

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

bool benchmark_candidate(Candidate &cand, const Contract &c,
                         const std::vector<int> &dims, const BenchConfig &cfg,
                         BenchStats &out) {
  out = BenchStats{};
  size_t a_elems = 0, b_elems = 0;
  std::string err;
  if (!op_input_elems(c.op, dims, a_elems, b_elems, err)) {
    out.err = err;
    return false;
  }
  size_t out_elems = 0;
  if (!op_out_elems(c.op, dims, out_elems, err)) {
    out.err = err;
    return false;
  }
  const long long payload = (long long)((a_elems + b_elems + out_elems) * sizeof(float));
  int slots = 1;
  if (payload > 0 && cfg.ring_min_bytes > 0) {
    slots = int((cfg.ring_min_bytes + payload - 1) / payload);
  }
  slots = std::max(cfg.min_slots, std::min(slots, cfg.max_slots));
  out.slots = slots;
  out.ring_bytes = payload * slots;
  out.ring_met_target = out.ring_bytes >= cfg.ring_min_bytes;

  vrand::Rng rng(0x5EED5EEDu ^ (unsigned)c.hash.size());
  std::vector<Slot> ring(static_cast<size_t>(slots));
  for (int s = 0; s < slots; ++s) {
    // Fresh per-slot values so a candidate cannot reuse a previous slot's result.
    ring[size_t(s)].a.resize(a_elems);
    ring[size_t(s)].b.resize(b_elems);
    for (size_t i = 0; i < a_elems; ++i) ring[size_t(s)].a[i] = float(0.5 * rng.normal());
    for (size_t i = 0; i < b_elems; ++i) ring[size_t(s)].b[i] = float(0.5 * rng.normal());
    if (!ring[size_t(s)].out.allocate(out_elems, 0, err)) {
      out.err = err;
      return false;
    }
    ring[size_t(s)].out.poison();
  }

  auto call = [&](Slot &slot) {
    vein_call args;
    args.a = slot.a.empty() ? nullptr : slot.a.data();
    args.b = slot.b.empty() ? nullptr : slot.b.data();
    args.out = slot.out.data;
    args.m = dims.size() > 0 ? dims[0] : 0;
    args.n = dims.size() > 1 ? dims[1] : 0;
    args.k = dims.size() > 2 ? dims[2] : 0;
    args.eps = float(c.eps);
    cand.entry(&args);
  };

  for (int w = 0; w < cfg.warmup; ++w) call(ring[size_t(w % slots)]);

  std::vector<double> samples;
  std::vector<double> wall_samples;
  samples.reserve(size_t(cfg.reps));
  wall_samples.reserve(size_t(cfg.reps));
  for (int i = 0; i < cfg.reps; ++i) {
    Slot &slot = ring[size_t(i % slots)];
    slot.out.poison();
    const double w0 = now_ns_wall();
    const double t0 = now_ns_thread();
    call(slot);
    const double t1 = now_ns_thread();
    const double w1 = now_ns_wall();
    samples.push_back(t1 - t0);
    wall_samples.push_back(w1 - w0);
  }

  if (samples.empty()) {
    out.err = "no benchmark samples";
    return false;
  }
  finalize_stats(samples, wall_samples, out);

  // Post-timing correctness of every ring slot: a cached or hardcoded output
  // cannot match all slots because every slot has different inputs.
  bool verified = true;
  int checked = 0;
  for (int s = 0; s < slots; ++s) {
    Slot &slot = ring[size_t(s)];
    RefResult ref;
    if (!compute_reference(c, dims, slot.a, slot.b, ref, err)) {
      out.err = err;
      return false;
    }
    std::vector<float> actual(slot.out.data, slot.out.data + out_elems);
    NumericCheck nc = compare_outputs(c, actual, ref, Gen::Benign);
    ++checked;
    if (!nc.ok) {
      verified = false;
      out.err = "ring slot " + std::to_string(s) + " output mismatch: " + nc.detail;
      break;
    }
  }
  out.slots_verified = verified;
  out.slots_checked = checked;
  return verified;
}

int bench_slot_count(const Contract &c, const std::vector<int> &dims,
                     const BenchConfig &cfg, long long &payload_bytes) {
  size_t a = 0, b = 0, o = 0;
  std::string err;
  if (!op_input_elems(c.op, dims, a, b, err) || !op_out_elems(c.op, dims, o, err)) {
    payload_bytes = 0;
    return 1;
  }
  payload_bytes = (long long)((a + b + o) * sizeof(float));
  int slots = 1;
  if (payload_bytes > 0 && cfg.ring_min_bytes > 0) {
    slots = int((cfg.ring_min_bytes + payload_bytes - 1) / payload_bytes);
  }
  return std::max(cfg.min_slots, std::min(slots, cfg.max_slots));
}

bool benchmark_metal(MetalRunner &runner, const Contract &c,
                     const std::vector<int> &dims, const BenchConfig &cfg,
                     BenchStats &out) {
  out = BenchStats{};
  size_t a_elems = 0, b_elems = 0, out_elems = 0;
  std::string err;
  if (!op_input_elems(c.op, dims, a_elems, b_elems, err) ||
      !op_out_elems(c.op, dims, out_elems, err)) {
    out.err = err;
    return false;
  }
  long long payload = 0;
  const int slots = bench_slot_count(c, dims, cfg, payload);
  out.slots = slots;
  out.ring_bytes = payload * slots;
  out.ring_met_target = out.ring_bytes >= cfg.ring_min_bytes;

  const long long a_bytes = (long long)a_elems * 4;
  const long long b_bytes = (long long)b_elems * 4;
  const long long o_bytes = (long long)out_elems * 4;
  if (!runner.configure(slots, a_bytes, b_bytes, o_bytes, err)) {
    out.err = err;
    return false;
  }

  vrand::Rng rng(0xC0FFEEull ^ uint64_t(c.hash.size()));
  std::vector<std::vector<float>> in_a(static_cast<size_t>(slots));
  std::vector<std::vector<float>> in_b(static_cast<size_t>(slots));
  for (int s = 0; s < slots; ++s) {
    in_a[size_t(s)].resize(a_elems);
    in_b[size_t(s)].resize(b_elems);
    for (size_t i = 0; i < a_elems; ++i) in_a[size_t(s)][i] = float(0.5 * rng.normal());
    for (size_t i = 0; i < b_elems; ++i) in_b[size_t(s)][i] = float(0.5 * rng.normal());
    if (!runner.upload(s, in_a[size_t(s)].data(), a_bytes,
                       b_elems ? in_b[size_t(s)].data() : nullptr, b_bytes, err)) {
      out.err = err;
      return false;
    }
  }

  auto dispatch_slot = [&](int slot, double &gpu_ms, double &wall_ns) {
    const double w0 = now_ns_wall();
    if (!runner.dispatch(slot, dims.size() > 0 ? dims[0] : 0,
                         dims.size() > 1 ? dims[1] : 0,
                         dims.size() > 2 ? dims[2] : 0, float(c.eps),
                         int(out_elems), c.elements_per_thread, err)) {
      return false;
    }
    wall_ns = now_ns_wall() - w0;
    gpu_ms = runner.last_gpu_ms();
    return true;
  };

  for (int w = 0; w < cfg.warmup; ++w) {
    double gpu = 0.0, wall = 0.0;
    if (!dispatch_slot(w % slots, gpu, wall)) {
      out.err = err;
      return false;
    }
  }

  std::vector<double> samples, wall_samples;
  samples.reserve(size_t(cfg.reps));
  wall_samples.reserve(size_t(cfg.reps));
  for (int i = 0; i < cfg.reps; ++i) {
    double gpu = 0.0, wall = 0.0;
    if (!dispatch_slot(i % slots, gpu, wall)) {
      out.err = err;
      return false;
    }
    samples.push_back(gpu * 1e6);  // BenchStats is nanoseconds on both paths
    wall_samples.push_back(wall);
  }
  finalize_stats(samples, wall_samples, out);

  // Every slot must still match the oracle for its own inputs: cached or
  // hardcoded device results cannot satisfy all of them.
  bool verified = true;
  int checked = 0;
  std::vector<float> host_out(out_elems, 0.0f);
  for (int s = 0; s < slots; ++s) {
    if (!runner.download(s, host_out.data(), o_bytes, err)) {
      out.err = err;
      return false;
    }
    RefResult ref;
    if (!compute_reference(c, dims, in_a[size_t(s)], in_b[size_t(s)], ref, err)) {
      out.err = err;
      return false;
    }
    NumericCheck nc = compare_outputs(c, host_out, ref, Gen::Benign);
    ++checked;
    if (!nc.ok) {
      verified = false;
      out.err = "device slot " + std::to_string(s) + " output mismatch: " + nc.detail;
      break;
    }
  }
  out.slots_verified = verified;
  out.slots_checked = checked;
  return verified;
}

}  // namespace vharness
