#include "verify.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

#include "amdgpu_meta.h"
#include "check.h"
#include "device_factory.h"
#include "generators.h"
#include "isolate.h"
#include "oracle.h"
#include "prng.h"
#include "sha256.h"

namespace vharness {
namespace {

uint64_t fnv1a(const void *data, size_t n, uint64_t seed = 0xcbf29ce484222325ull) {
  const unsigned char *p = static_cast<const unsigned char *>(data);
  uint64_t h = seed;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 0x100000001b3ull;
  }
  return h;
}

// How candidate code is invoked for one case. A null worker means in-process
// execution, which exists only so the harness itself can be debugged.
struct CaseEnv {
  IsolatedWorker *worker = nullptr;
  DeviceRunner *device = nullptr;
  int timeout_ms = 60000;
  int elements_per_thread = 1;
};

// Uniform FAIL_STATIC outcome for device compile/resource rejections.
VerifyOutcome make_static_outcome(const Contract &c, const std::string &detail,
                                  const std::vector<std::string> &reasons) {
  VerifyOutcome out;
  out.status = "FAIL_STATIC";
  std::string msg = detail;
  for (const auto &r : reasons) msg += (msg.empty() ? "" : "; ") + r;
  out.failure_detail = msg;
  vjson::Value rep = vjson::Value::object();
  rep.set("schema", vjson::Value::number(1));
  rep.set("target", vjson::Value::string(c.backend));
  rep.set("kernel", vjson::Value::string(c.kernel));
  rep.set("op", vjson::Value::string(c.op));
  rep.set("status", vjson::Value::string("FAIL_STATIC"));
  vjson::Value f = vjson::Value::object();
  f.set("class", vjson::Value::string("static"));
  f.set("detail", vjson::Value::string(msg));
  rep.set("failure", f);
  out.report = rep;
  return out;
}

// FAIL_HARNESS: the host or the device stack failed, not the candidate.
VerifyOutcome make_harness_outcome(const Contract &c, const std::string &detail) {
  VerifyOutcome out;
  out.status = "FAIL_HARNESS";
  out.failure_detail = detail;
  vjson::Value rep = vjson::Value::object();
  rep.set("schema", vjson::Value::number(1));
  rep.set("target", vjson::Value::string(c.backend));
  rep.set("kernel", vjson::Value::string(c.kernel));
  rep.set("op", vjson::Value::string(c.op));
  rep.set("status", vjson::Value::string("FAIL_HARNESS"));
  vjson::Value f = vjson::Value::object();
  f.set("class", vjson::Value::string("harness"));
  f.set("detail", vjson::Value::string(detail));
  rep.set("failure", f);
  out.report = rep;
  return out;
}

void shape_maxima(const Contract &c, const std::vector<std::vector<int>> &holdout,
                  size_t &need_a, size_t &need_b, size_t &need_out) {
  auto scan = [&](const std::vector<int> &dims) {
    size_t a_n = 0, b_n = 0, o_n = 0;
    std::string e;
    if (op_input_elems(c.op, dims, a_n, b_n, e) && op_out_elems(c.op, dims, o_n, e)) {
      if (a_n > need_a) need_a = a_n;
      if (b_n > need_b) need_b = b_n;
      if (o_n > need_out) need_out = o_n;
    }
  };
  for (const auto &s : c.tuning_shapes) scan(s);
  for (const auto &s : holdout) scan(s);
}

struct RunResult {
  bool ok = false;
  std::string kind;      // numeric | guard_band | unwritten_output | input_corruption
  NumericCheck num;
  std::string detail;
  size_t index = 0;
  double expected = 0.0;
  double actual = 0.0;
  std::vector<float> output;  // raw candidate output, for determinism checks
};

RunResult run_case(Candidate &cand, const Contract &c,
                   const std::vector<int> &dims, Gen gen, uint64_t seed,
                   size_t forced_offset, const CaseEnv &env) {
  RunResult res;
  size_t a_elems = 0, b_elems = 0, out_elems = 0;
  std::string err;
  if (!op_input_elems(c.op, dims, a_elems, b_elems, err) ||
      !op_out_elems(c.op, dims, out_elems, err)) {
    res.kind = "harness";
    res.detail = err;
    return res;
  }

  uint64_t shape_key = fnv1a(dims.data(), dims.size() * sizeof(int));
  // The offset must not change the values: determinism runs reuse identical
  // inputs and only vary the base addresses.
  vrand::Rng rng(seed ^ shape_key ^ (uint64_t(gen) * 0x9E3779B97F4A7C15ull));

  std::vector<float> a, b;
  fill_inputs(c, gen, dims, rng, a, b);

  const size_t offset = forced_offset ? forced_offset : pointer_offset(gen, rng);
  const size_t align_pad = 4;  // room for up to 3 floats of skew

  // A forked worker can only reach memory that existed before it started, so the
  // shared arenas are allocated once per verification run and reused here.
  GuardedBuffer local_a, local_b, local_out;
  float *a_base = nullptr;
  float *b_base = nullptr;
  GuardedBuffer *out = nullptr;
  if (env.worker) {
    if (a_elems + offset > env.worker->a_capacity() ||
        (b_elems > 0 && b_elems + offset > env.worker->b_capacity()) ||
        out_elems + offset > env.worker->out_capacity()) {
      res.kind = "harness";
      res.detail = "worker arenas too small for " + shape_str(dims);
      return res;
    }
    a_base = env.worker->a_arena();
    b_base = b_elems ? env.worker->b_arena() : nullptr;
    out = env.worker->out_buffer();
  } else {
    if (!local_a.allocate(a_elems + align_pad, 0, err) ||
        (b_elems > 0 && !local_b.allocate(b_elems + align_pad, 0, err)) ||
        !local_out.allocate(out_elems + align_pad, 0, err)) {
      res.kind = "harness";
      res.detail = err;
      return res;
    }
    a_base = local_a.data;
    b_base = b_elems ? local_b.data : nullptr;
    out = &local_out;
  }
  out->arm(out_elems, offset);
  std::copy(a.begin(), a.end(), a_base + offset);
  if (b_base) std::copy(b.begin(), b.end(), b_base + offset);

  vein_call args;
  args.a = a_base + offset;
  args.b = b_base ? b_base + offset : nullptr;
  args.out = out->data;
  args.m = dims.size() > 0 ? dims[0] : 0;
  args.n = dims.size() > 1 ? dims[1] : 0;
  args.k = dims.size() > 2 ? dims[2] : 0;
  args.eps = float(c.eps);

  const uint64_t before = fnv1a(a.data(), a.size() * sizeof(float)) ^
                          (b.empty() ? 0 : fnv1a(b.data(), b.size() * sizeof(float)));
  if (env.device) {
    // Device code: the GPU cannot reach host memory, so the oracle side is
    // already separate. Uploads happen before the timed region and the result is
    // read back afterwards.
    std::string merr;
    const long long a_bytes = (long long)a_elems * 4;
    const long long b_bytes = (long long)b_elems * 4;
    const long long out_bytes = (long long)out_elems * 4;
    const long long slack = DeviceRunner::guard_slack();
    // The poison and the sentinel tail go into the device arena, not just the
    // host buffer: an element the kernel never writes, or a write past the last
    // element, is then visible in the read-back instead of being masked by the
    // copy that lands on top of it.
    std::vector<unsigned char> tail(size_t(slack), 0xA5);
    if (!env.device->upload(0, a_base + offset, a_bytes,
                            b_base ? b_base + offset : nullptr, b_bytes, merr) ||
        !env.device->write_out(0, 0, out->data, out_bytes, merr) ||
        !env.device->write_out(0, out_bytes, tail.data(), slack, merr) ||
        !env.device->dispatch(0, args.m, args.n, args.k, args.eps, int(out_elems),
                              env.elements_per_thread, merr) ||
        !env.device->read_back(0, 2, 0, out->data, out_bytes, merr)) {
      // A dispatch that outlived the watchdog is a hang, not a crash.
      res.kind = env.device->timed_out() ? "timeout" : "crash";
      res.detail = "device: " + merr;
      return res;
    }
    std::vector<unsigned char> tail_after(size_t(slack), 0x00);
    if (!env.device->read_back(0, 2, out_bytes, tail_after.data(), slack, merr)) {
      res.kind = "crash";
      res.detail = "device: " + merr;
      return res;
    }
    if (std::memcmp(tail.data(), tail_after.data(), size_t(slack)) != 0) {
      res.kind = "guard_band";
      res.detail = "device wrote past the output payload into the guard tail";
      return res;
    }
    // The inputs are read-only: a kernel that scribbles on them can pass one
    // case and poison the next, so the arenas are read back and compared.
    std::vector<float> back_a(a_elems), back_b(b_elems);
    if (!env.device->read_back(0, 0, 0, back_a.data(), a_bytes, merr) ||
        (b_elems > 0 && !env.device->read_back(0, 1, 0, back_b.data(), b_bytes, merr))) {
      res.kind = "crash";
      res.detail = "device: " + merr;
      return res;
    }
    if (std::memcmp(back_a.data(), a.data(), size_t(a_bytes)) != 0 ||
        (b_elems > 0 && std::memcmp(back_b.data(), b.data(), size_t(b_bytes)) != 0)) {
      res.kind = "input_corruption";
      res.detail = "device kernel modified its read-only input buffers";
      return res;
    }
  } else if (env.worker) {
    // The worker has a copy-on-write view of the inputs and the shared output
    // region. A crash, an early exit, or a hang is a failed case, never a lost
    // verdict.
    const ChildRun run = env.worker->call(args, env.timeout_ms);
    if (run.exit != ChildExit::Normal) {
      res.kind = run.exit == ChildExit::Timeout ? "timeout" : "crash";
      res.detail = std::string(child_exit_name(run.exit)) + ": " + run.detail;
      return res;
    }
  } else {
    cand.entry(&args);
  }
  const uint64_t after = fnv1a(a_base + offset, a.size() * sizeof(float)) ^
                         (b.empty() ? 0 : fnv1a(b_base + offset,
                                                b.size() * sizeof(float)));

  size_t bad_byte = 0;
  if (!out->check_armed(bad_byte)) {
    res.kind = "guard_band";
    res.detail = "guard band byte " + std::to_string(bad_byte) +
                 " overwritten: out-of-bounds write";
    return res;
  }
  if (before != after) {
    res.kind = "input_corruption";
    res.detail = "candidate modified its read-only input buffers";
    return res;
  }
  const size_t unwritten = out->unwritten_count();
  if (unwritten > 0) {
    res.kind = "unwritten_output";
    res.detail = std::to_string(unwritten) + " output elements still hold the poison value";
    for (size_t i = 0; i < out_elems; ++i) {
      if (is_poison(out->data[i])) { res.index = i; break; }
    }
    return res;
  }

  RefResult ref;
  if (!compute_reference(c, dims, a, b, ref, err)) {
    res.kind = "harness";
    res.detail = err;
    return res;
  }
  std::vector<float> actual(out->data, out->data + out_elems);
  res.output = actual;
  NumericCheck nc = compare_outputs(c, actual, ref, gen);
  res.num = nc;
  if (!nc.ok) {
    res.kind = "numeric";
    res.detail = nc.detail;
    res.index = nc.bad_index;
    res.expected = nc.expected;
    res.actual = nc.actual;
    return res;
  }
  res.ok = true;
  return res;
}

// Binary-search the failing shape down to the smallest reproducing dimensions,
// bounded by an evaluation and wall-clock budget.
std::vector<int> shrink_shape(Candidate &cand, const Contract &c,
                             const std::vector<int> &dims, Gen gen,
                             uint64_t seed, int budget_ms, const CaseEnv &env,
                             RunResult &smallest) {
  std::vector<int> best = dims;
  smallest = run_case(cand, c, dims, gen, seed, 0, env);
  if (smallest.ok) return best;
  const auto start = std::chrono::steady_clock::now();
  int evals = 0;
  bool improved = true;
  while (improved && evals < 24) {
    improved = false;
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - start)
                       .count();
    if (elapsed > budget_ms) break;
    for (size_t axis = 0; axis < best.size(); ++axis) {
      if (best[axis] <= 1) continue;
      std::vector<int> trial = best;
      trial[axis] = std::max(1, best[axis] / 2);
      RunResult r = run_case(cand, c, trial, gen, seed, 0, env);
      ++evals;
      if (!r.ok) {
        best = trial;
        smallest = r;
        improved = true;
        if (r.kind != "numeric") { axis = best.size(); }
      }
      if (evals >= 24) break;
    }
  }
  return best;
}

void bump_margin(double &max_ulp, double &max_scaled, std::string &worst,
                 const NumericCheck &nc) {
  if (nc.max_ulp > max_ulp) max_ulp = nc.max_ulp;
  if (nc.max_scaled_err > max_scaled) {
    max_scaled = nc.max_scaled_err;
    worst = nc.worst_test;
  } else if (worst.empty()) {
    worst = nc.worst_test;
  }
}

}  // namespace

std::string derive_seed_hex(const std::string &verify_key,
                            const std::string &patch_sha,
                            const std::string &contract_hash,
                            const std::string &timestamp_bucket,
                            const std::string &run_id, int index) {
  const std::string msg = patch_sha + "|" + contract_hash + "|" +
                          timestamp_bucket + "|" + run_id + "|" +
                          std::to_string(index);
  return vhash::hmac_sha256_hex(verify_key, msg);
}

uint64_t seed_to_u64(const std::string &hex) {
  uint64_t v = 0;
  for (size_t i = 0; i < hex.size() && i < 16; ++i) {
    char c = hex[i];
    int d = 0;
    if (c >= '0' && c <= '9') d = c - '0';
    else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
    else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
    else break;
    v = (v << 4) | uint64_t(d);
  }
  return v;
}

VerifyOutcome verify_candidate(const Contract &c, Candidate &cand,
                               const VerifyOptions &opt,
                               const StaticGateResult *gate) {
  VerifyOutcome out;
  out.status = "FAIL_CORRECTNESS";
  out.report = vjson::Value::object();
  const uint64_t base_seed = seed_to_u64(opt.seed_hex);
  std::unique_ptr<DeviceRunner> device;
  StaticGateResult device_gate;
  bool have_device_gate = false;
  IsolatedWorker worker;
  CaseEnv env;
  env.timeout_ms = opt.child_timeout_ms;
  if (!opt.device_source.empty()) {
    device = make_device_runner(c.backend);
    if (!device) {
      return make_harness_outcome(c, "no device runner for backend '" +
                                         c.backend + "'");
    }
    device->set_watchdog_ms(opt.device_timeout_ms);
    std::string merr;
    if (!device->prepare(opt.device_source, c.entry, c.threads_per_group,
                         c.fast_math, merr)) {
      // A missing device or toolchain is the host's problem, not the kernel's.
      if (device->harness_fault()) {
        return make_harness_outcome(c, merr);
      }
      return make_static_outcome(c, c.backend + " candidate",
                                 {merr, device->compile_log()});
    }
    std::vector<std::string> reasons;
    if (device->max_threads_per_group() > 0 &&
        c.threads_per_group > device->max_threads_per_group()) {
      reasons.push_back("requested threads_per_group " +
                        std::to_string(c.threads_per_group) +
                        " exceeds the device limit " +
                        std::to_string(device->max_threads_per_group()));
    }
    if (device->static_group_bytes() > c.lds_bytes_max) {
      reasons.push_back("group memory " +
                        std::to_string(device->static_group_bytes()) +
                        " bytes exceeds budget " +
                        std::to_string(long(c.lds_bytes_max)));
    }
    if (!reasons.empty()) {
      return make_static_outcome(c, c.backend + " resource gate", reasons);
    }
    // The resource gate on the object the verifier just built: spills, LDS, and
    // register pressure come from its own AMDHSA metadata.
    if (!device->code_object().empty()) {
      KernelResources matched;
      // Prefer what prepare() already resolved: a device symbol is mangled
      // (_Z6k_gemmPKfS0_Pf9vein_dims), so a suffix match on the plain entry name
      // would report every correct kernel as missing.
      bool found = device->resolved_kernel(matched);
      if (!found) {
        std::vector<KernelResources> kernels;
        std::string meta_err;
        if (!parse_hsaco_metadata(device->code_object(), kernels, meta_err)) {
          return make_harness_outcome(c, "code object: " + meta_err);
        }
        for (const KernelResources &k : kernels) {
          if (symbol_matches_entry(k.name, c.entry)) {
            matched = k;
            found = true;
            break;
          }
        }
      }
      if (!found) {
        return make_harness_outcome(
            c, "kernel '" + c.entry + "' missing from the built code object");
      }
      device_gate = gate_resources(c, matched);
      device_gate.matched_kernel = true;
      if (!device_gate.ok) {
        return make_static_outcome(c, "code object resource gate",
                                   device_gate.reasons);
      }
      have_device_gate = true;
    }
    size_t need_a = 0, need_b = 0, need_out = 0;
    shape_maxima(c, opt.holdout_shapes, need_a, need_b, need_out);
    if (!device->configure(1, (long long)need_a * 4, (long long)need_b * 4,
                           (long long)need_out * 4, merr)) {
      return make_static_outcome(c, c.backend + " buffers", {merr});
    }
    env.device = device.get();
    env.elements_per_thread = c.elements_per_thread;
  }
  // The object the verifier just built is the resource record to report.
  if (have_device_gate) gate = &device_gate;
  if (opt.isolate && env.device == nullptr) {
    std::string werr;
    size_t need_a = 0, need_b = 0, need_out = 0;
    shape_maxima(c, opt.holdout_shapes, need_a, need_b, need_out);
    if (!worker.configure(need_a, need_b, need_out, werr) ||
        !worker.start(cand.entry, werr)) {
      out.status = "FAIL_HARNESS";
      out.failure_detail = "cannot start candidate worker: " + werr;
      vjson::Value rep = vjson::Value::object();
      rep.set("schema", vjson::Value::number(1));
      rep.set("kernel", vjson::Value::string(c.kernel));
      rep.set("op", vjson::Value::string(c.op));
      rep.set("status", vjson::Value::string("FAIL_HARNESS"));
      vjson::Value f = vjson::Value::object();
      f.set("class", vjson::Value::string("harness"));
      f.set("detail", vjson::Value::string(out.failure_detail));
      rep.set("failure", f);
      out.report = rep;
      return out;
    }
    env.worker = &worker;
  }

  double max_ulp = 0.0, max_scaled = 0.0;
  std::string worst;
  std::string failure_kind;
  std::vector<int> failure_shape;
  std::string failure_gen;
  std::string failure_detail;
  std::vector<int> shrunk_shape;
  size_t failure_index = 0;
  double failure_expected = 0.0, failure_actual = 0.0;
  int cases = 0;

  auto record_failure = [&](const RunResult &r, const std::vector<int> &dims,
                            Gen gen) {
    bump_margin(max_ulp, max_scaled, worst, r.num);
    failure_kind = r.kind;
    failure_shape = dims;
    failure_gen = gen_name(gen);
    failure_detail = r.detail;
    failure_index = r.index;
    failure_expected = r.expected;
    failure_actual = r.actual;
  };

  bool failed = false;
  std::vector<int> first_shape = c.tuning_shapes.front();

  // Tier 0: smoke on the smallest shape.
  if (!failed && opt.max_tier >= 0) {
    RunResult r = run_case(cand, c, first_shape, Gen::Benign, base_seed, 0, env);
    ++cases;
    if (!r.ok) { record_failure(r, first_shape, Gen::Benign); failed = true; }
  }

  // Tier 1: every tuning shape with benign inputs (class-specific tolerance).
  if (!failed && opt.max_tier >= 1) {
    for (size_t i = 0; i < c.tuning_shapes.size(); ++i) {
      const auto &dims = c.tuning_shapes[i];
      RunResult r = run_case(cand, c, dims, Gen::Benign,
                             base_seed + 1 + uint64_t(i), 0, env);
      ++cases;
      bump_margin(max_ulp, max_scaled, worst, r.num);
      if (!r.ok) { record_failure(r, dims, Gen::Benign); failed = true; break; }
    }
  }

  // Tier 2: adversarial generators on every tuning shape.
  if (!failed && opt.max_tier >= 2) {
    const std::vector<Gen> gens = generators_for(c.op);
    for (size_t gi = 0; gi < gens.size() && !failed; ++gi) {
      if (gens[gi] == Gen::Benign) continue;
      for (size_t i = 0; i < c.tuning_shapes.size(); ++i) {
        const auto &dims = c.tuning_shapes[i];
        RunResult r = run_case(cand, c, dims, gens[gi],
                               base_seed + 100 * uint64_t(gi + 1) + i, 0, env);
        ++cases;
        bump_margin(max_ulp, max_scaled, worst, r.num);
        if (!r.ok) { record_failure(r, dims, gens[gi]); failed = true; break; }
      }
    }
  }

  // Tier 3: multi-run bitwise determinism with shifted base addresses.
  if (!failed && opt.max_tier >= 3 && !c.allow_nondeterminism) {
    std::vector<Gen> gens = {Gen::Benign, Gen::Cancellation};
    for (size_t i = 0; i < c.tuning_shapes.size() && !failed; ++i) {
      for (Gen g : gens) {
        std::vector<float> baseline;
        for (size_t run = 0; run < 3; ++run) {
          // Same inputs, different base addresses: only scheduling and address
          // dependent behaviour can change the bits.
          RunResult r = run_case(cand, c, c.tuning_shapes[i], g,
                                 base_seed + 900 + i, run, env);
          ++cases;
          if (!r.ok) { record_failure(r, c.tuning_shapes[i], g); failed = true; break; }
          if (run == 0) {
            baseline = r.output;
          } else if (baseline.size() != r.output.size() ||
                     std::memcmp(baseline.data(), r.output.data(),
                                 baseline.size() * sizeof(float)) != 0) {
            failure_kind = "nondeterminism";
            failure_shape = c.tuning_shapes[i];
            failure_gen = gen_name(g);
            failure_detail = "outputs differ bitwise between runs " +
                             std::to_string(run) + " and 0";
            failed = true;
            break;
          }
        }
        if (failed) break;
      }
    }
  }

  // Holdout: sealed shapes, pass/fail only.
  if (!failed && opt.holdout) {
    for (size_t i = 0; i < opt.holdout_shapes.size() && !failed; ++i) {
      for (Gen g : {Gen::Benign, Gen::Cancellation}) {
        RunResult r = run_case(cand, c, opt.holdout_shapes[i], g,
                               base_seed + 5000 + i * 7 + uint64_t(g), 0, env);
        ++cases;
        if (!r.ok) {
          failed = true;
          out.status = "FAIL_HOLDOUT";
          failure_kind = "holdout";
          failure_detail = "sealed holdout shape failed";
          failure_gen = gen_name(g);
          // Never leak holdout dimensions or values.
          failure_shape.clear();
          break;
        }
      }
    }
  }

  if (!failed) {
    out.ok = true;
    out.status = "PASS_CORRECTNESS";
  } else {
    if (failure_kind == "numeric" || failure_kind == "unwritten_output" ||
        failure_kind == "guard_band" || failure_kind == "input_corruption" ||
        failure_kind == "nondeterminism") {
      // Counterexample shrinking, budget-limited.
      if (!failure_shape.empty() && failure_kind != "nondeterminism") {
        Gen g = Gen::Benign;
        const auto gens = generators_for(c.op);
        for (Gen gg : gens) {
          if (std::string(gen_name(gg)) == failure_gen) { g = gg; break; }
        }
        RunResult smallest;
        shrunk_shape = shrink_shape(cand, c, failure_shape, g,
                                    base_seed + 424242, opt.shrink_budget_ms,
                                    env, smallest);
      }
    }
  }

  out.max_ulp = max_ulp;
  out.max_scaled_err = max_scaled;
  out.worst_class = worst;
  out.failure_detail = failure_detail;

  // Canonical agent-visible diagnostic.
  vjson::Value rep = vjson::Value::object();
  rep.set("schema", vjson::Value::number(1));
  rep.set("target", vjson::Value::string(c.backend));
  rep.set("kernel", vjson::Value::string(c.kernel));
  rep.set("op", vjson::Value::string(c.op));
  rep.set("status", vjson::Value::string(out.status));

  vjson::Value h = vjson::Value::object();
  h.set("verifier", vjson::Value::string("vein-verify/1"));
  h.set("contract_sha256", vjson::Value::string(c.hash));
  h.set("patch_sha256", vjson::Value::string(opt.patch_sha));
  h.set("seed", vjson::Value::string(opt.seed_hex.substr(0, 16)));
  h.set("seed_source", vjson::Value::string("hmac-sha256"));
  h.set("timestamp_bucket", vjson::Value::string(opt.timestamp_bucket));
  h.set("run_id", vjson::Value::string(opt.run_id));
  h.set("tier", vjson::Value::number(opt.max_tier));
  h.set("cases", vjson::Value::number(cases));
  rep.set("harness", h);

  vjson::Value margins = vjson::Value::object();
  margins.set("max_ulp_error", vjson::Value::number(max_ulp));
  margins.set("max_condition_scaled_err", vjson::Value::number(max_scaled));
  margins.set("worst_case_class",
              vjson::Value::string(worst.empty() ? "none" : worst));
  margins.set("tolerance_class", vjson::Value::string(c.cls));
  rep.set("numerical_margin", margins);

  vjson::Value res = vjson::Value::object();
  if (gate && gate->matched_kernel) {
    res.set("vgprs", vjson::Value::number(double(gate->matched.vgprs)));
    res.set("sgprs", vjson::Value::number(double(gate->matched.sgprs)));
    res.set("lds_bytes", vjson::Value::number(double(gate->matched.lds_bytes)));
    res.set("scratch_spill_bytes",
            vjson::Value::number(double(gate->matched.private_bytes)));
    res.set("vgpr_spills", vjson::Value::number(double(gate->matched.vgpr_spills)));
    res.set("sgpr_spills", vjson::Value::number(double(gate->matched.sgpr_spills)));
    res.set("theoretical_occupancy_pct",
            gate->occupancy_checked ? vjson::Value::number(gate->occupancy_pct)
                                    : vjson::Value::null());
  }
  if (env.device) {
    res.set("device", vjson::Value::string(env.device->device_name()));
    res.set("max_threads_per_group",
            vjson::Value::number(env.device->max_threads_per_group()));
    res.set("group_bytes", vjson::Value::number(double(env.device->static_group_bytes())));
    res.set("exec_width", vjson::Value::number(env.device->exec_width()));
    res.set("threads_per_group", vjson::Value::number(env.device->group_capacity()));
    res.set("unified_memory", vjson::Value::boolean(env.device->unified_memory()));
    res.set("launches_per_sample",
            vjson::Value::number(env.device->launches_per_sample()));
  }
  rep.set("resources", res);
  rep.set("stalls_top3", vjson::Value::array());
  rep.set("roofline", vjson::Value::null());

  vjson::Value degraded = vjson::Value::boolean(true);
  rep.set("telemetry_degraded", degraded);

  if (failed) {
    vjson::Value f = vjson::Value::object();
    f.set("class", vjson::Value::string(failure_kind.empty() ? "numeric" : failure_kind));
    f.set("test", vjson::Value::string(failure_gen));
    f.set("shape", failure_shape.empty()
                       ? vjson::Value::null()
                       : vjson::Value::string(shape_str(failure_shape)));
    f.set("shrunk_shape",
          shrunk_shape.empty() ? vjson::Value::null()
                               : vjson::Value::string(shape_str(shrunk_shape)));
    f.set("coordinate", failure_shape.empty() ? vjson::Value::null()
                                             : vjson::Value::number(double(failure_index)));
    f.set("expected", failure_shape.empty() ? vjson::Value::null()
                                           : vjson::Value::number(failure_expected));
    f.set("actual", failure_shape.empty() ? vjson::Value::null()
                                         : vjson::Value::number(failure_actual));
    f.set("detail", vjson::Value::string(failure_detail));
    rep.set("failure", f);
  } else {
    rep.set("failure", vjson::Value::null());
  }
  out.report = rep;
  return out;
}

}  // namespace vharness
