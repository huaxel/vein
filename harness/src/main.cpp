#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <filesystem>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>

#include "bench.h"
#include "candidate.h"
#include "check.h"
#include "contract.h"
#include "device_factory.h"
#include "json.h"
#include "oracle.h"
#include "proc.h"
#include "rocm_backend.h"
#include "sha256.h"
#include "static_gate.h"
#include "verify.h"

using namespace vharness;

namespace {

const int kExitPass = 0;
const int kExitGateFail = 1;
const int kExitUsage = 2;
const int kExitHarness = 3;

struct Args {
  std::map<std::string, std::string> kv;
  bool has(const std::string &k) const { return kv.count(k) != 0; }
  std::string get(const std::string &k, const std::string &def = "") const {
    auto it = kv.find(k);
    return it == kv.end() ? def : it->second;
  }
  long long num(const std::string &k, long long def) const {
    auto it = kv.find(k);
    return it == kv.end() ? def : std::atoll(it->second.c_str());
  }
};

Args parse_args(int argc, char **argv, int start) {
  Args a;
  for (int i = start; i < argc; ++i) {
    std::string key = argv[i];
    if (key.rfind("--", 0) != 0) continue;
    key = key.substr(2);
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
      a.kv[key] = argv[++i];
    } else {
      a.kv[key] = "true";
    }
  }
  return a;
}

bool read_text(const std::string &path, std::string &out) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  char buf[65536];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
  std::fclose(f);
  return true;
}

bool write_text(const std::string &path, const std::string &text) {
  FILE *f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  std::fwrite(text.data(), 1, text.size(), f);
  std::fclose(f);
  return true;
}

std::string exe_dir(const char *argv0) {
  char resolved[PATH_MAX];
  if (!realpath(argv0, resolved)) return ".";
  std::string s(resolved);
  size_t slash = s.find_last_of('/');
  return slash == std::string::npos ? "." : s.substr(0, slash);
}

std::string find_include_dir(const char *argv0) {
  const std::string bin = exe_dir(argv0);
  const std::string candidates[] = {
      bin + "/../include",
      bin + "/../../harness/include",
      "harness/include",
  };
  for (const auto &c : candidates) {
    struct stat st;
    if (stat((c + "/vein_candidate_abi.h").c_str(), &st) == 0) {
      char resolved[PATH_MAX];
      if (realpath(c.c_str(), resolved)) return std::string(resolved);
      return c;
    }
  }
  return "";
}

// Owns a temporary work directory: removes it on scope exit unless the caller
// asked to keep the artifacts.
struct WorkDir {
  std::string path;
  bool owned = false;
  ~WorkDir() {
    if (owned && !path.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  }
};

std::string make_temp_dir() {
  const char *tmp = std::getenv("TMPDIR");
  std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/vein-verify.XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  if (!mkdtemp(buf.data())) return "";
  return std::string(buf.data());
}

std::string timestamp_bucket() {
  const char *env = std::getenv("VEIN_TIMESTAMP_BUCKET");
  if (env && *env) return env;
  return std::to_string(std::time(nullptr) / 3600);
}

std::string run_id() {
  const char *env = std::getenv("VEIN_RUN_ID");
  if (env && *env) return env;
  return std::to_string(std::time(nullptr));
}

vjson::Value static_failure_report(const Contract &c, const std::string &detail,
                                   const std::vector<std::string> &reasons,
                                   const StaticGateResult *gate) {
  vjson::Value rep = vjson::Value::object();
  rep.set("schema", vjson::Value::number(1));
  rep.set("target", vjson::Value::string(c.backend));
  rep.set("kernel", vjson::Value::string(c.kernel));
  rep.set("op", vjson::Value::string(c.op));
  rep.set("status", vjson::Value::string("FAIL_STATIC"));
  vjson::Value f = vjson::Value::object();
  f.set("class", vjson::Value::string("static"));
  std::string msg = detail;
  for (const auto &r : reasons) msg += (msg.empty() ? "" : "; ") + r;
  f.set("detail", vjson::Value::string(msg));
  rep.set("failure", f);
  vjson::Value res = vjson::Value::object();
  if (gate && gate->matched_kernel) {
    res.set("vgprs", vjson::Value::number(double(gate->matched.vgprs)));
    res.set("sgprs", vjson::Value::number(double(gate->matched.sgprs)));
    res.set("lds_bytes", vjson::Value::number(double(gate->matched.lds_bytes)));
    res.set("scratch_spill_bytes",
            vjson::Value::number(double(gate->matched.private_bytes)));
    res.set("theoretical_occupancy_pct",
            gate->occupancy_checked ? vjson::Value::number(gate->occupancy_pct)
                                    : vjson::Value::null());
  }
  rep.set("resources", res);
  return rep;
}

int emit(const vjson::Value &rep, const Args &args, int code) {
  const std::string text = vjson::dump(rep, 2);
  if (args.has("json-out")) {
    if (!write_text(args.get("json-out"), text + "\n")) {
      std::fprintf(stderr, "vein-verify: cannot write %s\n",
                   args.get("json-out").c_str());
      return kExitHarness;
    }
  }
  std::printf("%s\n", text.c_str());
  return code;
}

vjson::Value timing_json(const BenchStats &s, const char *clock) {
  vjson::Value t = vjson::Value::object();
  t.set("median_us", vjson::Value::number(s.median_ns / 1000.0));
  t.set("p95_us", vjson::Value::number(s.p95_ns / 1000.0));
  t.set("cov_pct", vjson::Value::number(s.cov_pct));
  // The extremes are what tell a bimodal kernel from a merely busy machine: a
  // wide gap between min and p95 with a small body CoV is the kernel, not the host.
  t.set("min_us", vjson::Value::number(s.min_ns / 1000.0));
  t.set("max_us", vjson::Value::number(s.max_ns / 1000.0));
  t.set("reps", vjson::Value::number(double(s.reps)));
  t.set("slots", vjson::Value::number(double(s.slots)));
  t.set("ring_bytes", vjson::Value::number(double(s.ring_bytes)));
  t.set("ring_met_target", vjson::Value::boolean(s.ring_met_target));
  t.set("slots_verified", vjson::Value::boolean(s.slots_verified));
  t.set("clock", vjson::Value::string(clock));
  t.set("wall_median_us", vjson::Value::number(s.wall_median_ns / 1000.0));
  return t;
}

// A short kernel whose launch is close to the event timer quantum, so the probe
// can measure that quantum instead of assuming it.
const char *kTimerProbeSource =
    "__global__ void k_timer_probe(const float *a, const float *b, float *out, vein_dims d) {\n"
    "  const int idx = int(blockIdx.x * blockDim.x + threadIdx.x);\n"
    "  if (idx >= d.m * d.n) return;\n"
    "  out[idx] = a[0] + b[0];\n"
    "}\n";

int cmd_metal_probe(const Args &args) {
  vjson::Value out = vjson::Value::object();
  const bool ok = device_available("metal");
  out.set("available", vjson::Value::boolean(ok));
  out.set("device", vjson::Value::string(device_name("metal")));
  if (ok) {
    out.set("subnormals_preserved",
            vjson::Value::boolean(device_subnormals_preserved("metal")));
  }
  return emit(out, args, ok ? kExitPass : kExitHarness);
}

// ROCm probe: is a device there, what is it, and does the host have a toolchain
// that can build a kernel for it. Unavailable is a harness problem (exit 3).
int cmd_rocm_probe(const Args &args) {
  vjson::Value out = vjson::Value::object();
  // The lock is taken here, before any HIP call, and held until exit.
  std::string lock_err;
  if (!rocm_gpu_lock(lock_err)) {
    out.set("available", vjson::Value::boolean(false));
    out.set("gpu_lock", vjson::Value::string(lock_err));
    return emit(out, args, kExitHarness);
  }
  out.set("gpu_lock", vjson::Value::string(rocm_gpu_lock_path()));
  const bool ok = rocm_available();
  out.set("available", vjson::Value::boolean(ok));
  std::string err;
  RocmToolchain tc;
  const bool toolchain = rocm_find_toolchain(tc, err);
  vjson::Value t = vjson::Value::object();
  t.set("ok", vjson::Value::boolean(toolchain));
  t.set("found_by", vjson::Value::string(tc.source));
  t.set("clang", vjson::Value::string(tc.clang));
  t.set("runtime", vjson::Value::string(tc.lib));
  t.set("device_libs", vjson::Value::string(tc.device_libs));
  t.set("arch", vjson::Value::string(tc.arch));
  t.set("include", vjson::Value::string(tc.include_dir));
  if (!toolchain && !err.empty()) t.set("detail", vjson::Value::string(err));
  out.set("toolchain", t);
  // The HIP constants the backend runs on, so a test can compare them with the
  // header instead of trusting the numbers copied into this build.
  const RocmHipConstants hc = rocm_hip_constants();
  vjson::Value constants = vjson::Value::object();
  constants.set("not_ready", vjson::Value::number(double(hc.not_ready)));
  constants.set("attr_max_threads_per_group",
                vjson::Value::number(double(hc.attr_max_threads_per_group)));
  constants.set("attr_cu_count", vjson::Value::number(double(hc.attr_cu_count)));
  constants.set("attr_max_shared_per_group",
                vjson::Value::number(double(hc.attr_max_shared_per_group)));
  constants.set("attr_wave_size", vjson::Value::number(double(hc.attr_wave_size)));
  out.set("constants", constants);
  out.set("device", vjson::Value::string(device_name("rocm")));
  if (ok) {
    std::string sub_detail;
    const int sub = rocm_subnormal_probe(sub_detail);
    out.set("subnormals_preserved",
            sub < 0 ? vjson::Value::null() : vjson::Value::boolean(sub == 1));
    if (sub < 0) out.set("subnormals_detail", vjson::Value::string(sub_detail));
    // Timer honesty: one launch against a batch of the same kernel. The
    // difference is the event quantum, which is why short kernels are batched.
    RocmRunner runner;
    std::string perr;
    std::vector<float> a(1, 1.0f), b(1, 2.0f), result(4096, 0.0f);
    bool ran =
        runner.prepare(kTimerProbeSource, "k_timer_probe", 256, false, perr) &&
        runner.configure(1, 4, 4, (long long)result.size() * 4, perr) &&
        runner.upload(0, a.data(), 4, b.data(), 4, perr) &&
        runner.dispatch(0, 1, 1, 0, 0.0f, int(result.size()), 1, perr) &&
        runner.download(0, result.data(), (long long)result.size() * 4, perr);
    double single = 0.0, many = 0.0;
    int batch = 1;
    if (ran) {
      single = runner.last_gpu_ms();
      for (int i = 0; i < 8 && ran; ++i) {
        ran = runner.dispatch(0, 1, 1, 0, 0.0f, int(result.size()), 1, perr);
        many = runner.last_gpu_ms();
        batch = runner.launches_per_sample();
      }
    }
    // The probe dispatches a 1x1 problem, so the kernel writes element 0 and
    // nothing else. A sample taken from a launch that wrote nothing would be a
    // plausible but meaningless time.
    const bool wrote = ran && result[0] == 3.0f;
    if (ran && wrote) {
      vjson::Value timer = vjson::Value::object();
      timer.set("single_launch_us", vjson::Value::number(single * 1000.0));
      timer.set("per_launch_us", vjson::Value::number(many * 1000.0));
      timer.set("quantum_us", vjson::Value::number(std::fabs(single - many) * 1000.0));
      timer.set("launches_per_sample", vjson::Value::number(batch));
      out.set("timer", timer);
    } else {
      out.set("timer_error",
              vjson::Value::string(wrote ? perr : "the probe kernel wrote no output"));
    }
  }
  return emit(out, args, ok ? kExitPass : kExitHarness);
}

// Best-of-N timing pass: the least noisy attempt wins, and a candidate whose CoV
// stays above 2% is reported as unmeasurable rather than promoted.
struct Measured {
  BenchStats stats;
  bool measured = false;
};

Measured measure_best(BenchArm &arm, const Contract &c, const BenchConfig &cfg) {
  Measured out;
  for (int attempt = 0; attempt < 5; ++attempt) {
    BenchStats trial;
    if (!benchmark_one(arm, c, c.tuning_shapes.front(), cfg, trial)) {
      out.stats = trial;
      break;
    }
    if (attempt == 0 || trial.cov_pct < out.stats.cov_pct) out.stats = trial;
    out.measured = out.stats.cov_pct <= 2.0;
    if (out.measured) break;
  }
  return out;
}

// Prepare a device runner and size its arenas from the largest tuning shape.
bool prepare_device(DeviceRunner &runner, const std::string &source,
                    const Contract &c, int slots, std::string &err) {
  if (!runner.prepare(source, c.entry, c.threads_per_group, c.fast_math, err)) {
    return false;
  }
  size_t a = 0, b = 0, o = 0;
  std::string e;
  for (const auto &dims : c.tuning_shapes) {
    size_t a_n = 0, b_n = 0, o_n = 0;
    if (op_input_elems(c.op, dims, a_n, b_n, e) && op_out_elems(c.op, dims, o_n, e)) {
      if (a_n > a) a = a_n;
      if (b_n > b) b = b_n;
      if (o_n > o) o = o_n;
    }
  }
  return runner.configure(slots, (long long)a * 4, (long long)b * 4,
                          (long long)o * 4, err);
}

// Time the candidate against two copies of the baseline on every tuning shape,
// then on the sealed shapes. Fills `t` and returns why the comparison could not
// be made, or an empty string. Sealed results are reduced to one win/no-win bit
// and a fixed message, so no sealed dimension or time leaves the verifier.
std::string time_against_baseline(const Args &args, const Contract &c,
                                  BenchArm &cand,
                                  const std::vector<std::vector<int>> &sealed_shapes,
                                  const BenchConfig &cfg, const char *clock,
                                  int device_timeout_ms, vjson::Value &t,
                                  std::string &wrong_class) {
  t = vjson::Value::object();
  t.set("clock", vjson::Value::string(clock));
  Candidate plugin;
  std::unique_ptr<DeviceRunner> runner[2];
  std::unique_ptr<BenchArm> base, control;
  std::string err;
  if (is_device_backend(c.backend)) {
    std::string src;
    if (!read_text(args.get("baseline-source"), src)) return "cannot read baseline source";
    for (auto &r : runner) {
      r = make_device_runner(c.backend);
      if (!r) return "no device runner for backend '" + c.backend + "'";
      r->set_watchdog_ms(device_timeout_ms);
      if (!prepare_device(*r, src, c, cfg.max_slots, err)) {
        return "baseline build failed: " + err;
      }
    }
    base = device_arm(*runner[0], c);
    control = device_arm(*runner[1], c);
  } else {
    Contract bc = c;
    bc.artifact = args.get("baseline-artifact");
    if (!plugin.load(bc, err)) return "cannot load baseline artifact: " + err;
    base = cpu_arm(plugin, c);
    control = cpu_arm(plugin, c);
  }

  std::vector<ShapeTiming> tuning;
  for (const auto &dims : c.tuning_shapes) {
    ShapeTiming s;
    const bool ran = benchmark_shape(cand, *base, *control, c, dims, cfg, s);
    if (tuning.empty()) t = timing_json(s.stats, clock);
    if (s.stats.wrong_output) wrong_class = "numeric";
    if (!ran) return s.stats.err;
    if (!s.measured) {
      t.set("cov_pct", vjson::Value::number(s.stats.cov_pct));
      return "too noisy to compare on shape " + shape_str(dims);
    }
    tuning.push_back(s);
  }
  std::vector<ShapeTiming> sealed;
  for (const auto &dims : sealed_shapes) {
    ShapeTiming s;
    if (!benchmark_shape(cand, *base, *control, c, dims, cfg, s) || !s.measured) {
      if (s.stats.wrong_output) {
        wrong_class = "holdout";
        return "sealed holdout shape failed";
      }
      return "could not compare on the sealed shapes";
    }
    sealed.push_back(s);
  }

  const PairVerdict v = judge_pair(tuning);
  const bool sealed_win = sealed.empty() || judge_pair(sealed).win;
  t.set("speedup_vs_baseline", vjson::Value::number(v.speedup));
  t.set("speedup_low", vjson::Value::number(v.speedup_low));
  t.set("noise_pct", vjson::Value::number(v.noise_pct));
  t.set("median_se_pct", vjson::Value::number(v.median_se_pct));
  t.set("worst_shape_speedup", vjson::Value::number(v.worst_shape_speedup));
  t.set("win", vjson::Value::boolean(v.win && sealed_win));
  t.set("holdout_win", sealed.empty() ? vjson::Value::null()
                                      : vjson::Value::boolean(sealed_win));
  return "";
}

int cmd_static(const Args &args, const std::string &include_dir) {
  Contract c;
  std::string err;
  if (!load_contract(args.get("contract"), c, err)) {
    std::fprintf(stderr, "vein-verify static: %s\n", err.c_str());
    return kExitUsage;
  }
  if (!validate_contract(c, err)) {
    std::fprintf(stderr, "vein-verify static: %s\n", err.c_str());
    return kExitUsage;
  }
  (void)include_dir;
  vjson::Value out = vjson::Value::object();
  bool ok = true;
  if (args.has("source")) {
    std::string text;
    if (!read_text(args.get("source"), text)) {
      std::fprintf(stderr, "vein-verify static: cannot read %s\n",
                   args.get("source").c_str());
      return kExitUsage;
    }
    StaticGateResult g = gate_source(c, text);
    vjson::Value src = vjson::Value::object();
    src.set("ok", vjson::Value::boolean(g.ok));
    vjson::Value reasons = vjson::Value::array();
    for (const auto &r : g.reasons) reasons.arr.push_back(vjson::Value::string(r));
    src.set("reasons", reasons);
    out.set("source_gate", src);
    ok = ok && g.ok;
  }
  if (args.has("hsaco")) {
    std::vector<KernelResources> kernels;
    if (!parse_hsaco_metadata(args.get("hsaco"), kernels, err)) {
      std::fprintf(stderr, "vein-verify static: %s\n", err.c_str());
      return kExitUsage;
    }
    KernelResources matched;
    bool found = false;
    for (const auto &k : kernels) {
      if (k.name == c.entry ||
          (k.name.size() >= c.entry.size() &&
           k.name.compare(k.name.size() - c.entry.size(), c.entry.size(),
                          c.entry) == 0)) {
        matched = k;
        found = true;
        break;
      }
    }
    StaticGateResult g;
    g.matched = matched;
    g.matched_kernel = found;
    if (!found) {
      g.ok = false;
      std::string names;
      for (const auto &k : kernels) names += " " + k.name;
      g.reasons.push_back("kernel '" + c.entry + "' not found in metadata:" + names);
    } else {
      g = gate_resources(c, matched);
      g.matched_kernel = true;
    }
    vjson::Value res = vjson::Value::object();
    res.set("ok", vjson::Value::boolean(g.ok));
    vjson::Value reasons = vjson::Value::array();
    for (const auto &r : g.reasons) reasons.arr.push_back(vjson::Value::string(r));
    res.set("reasons", reasons);
    res.set("vgprs", vjson::Value::number(double(g.matched.vgprs)));
    res.set("sgprs", vjson::Value::number(double(g.matched.sgprs)));
    res.set("lds_bytes", vjson::Value::number(double(g.matched.lds_bytes)));
    res.set("occupancy_pct",
            g.occupancy_checked ? vjson::Value::number(g.occupancy_pct)
                                : vjson::Value::null());
    out.set("resource_gate", res);
    ok = ok && g.ok;
  }
  out.set("status", vjson::Value::string(ok ? "PASS_STATIC" : "FAIL_STATIC"));
  return emit(out, args, ok ? kExitPass : kExitGateFail);
}

int cmd_metadata(const Args &args) {
  std::vector<KernelResources> kernels;
  std::string err;
  if (!parse_hsaco_metadata(args.get("hsaco"), kernels, err)) {
    std::fprintf(stderr, "vein-verify metadata: %s\n", err.c_str());
    return kExitUsage;
  }
  vjson::Value out = vjson::Value::array();
  for (const auto &k : kernels) {
    vjson::Value o = vjson::Value::object();
    o.set("name", vjson::Value::string(k.name));
    o.set("vgprs", vjson::Value::number(double(k.vgprs)));
    o.set("sgprs", vjson::Value::number(double(k.sgprs)));
    o.set("lds_bytes", vjson::Value::number(double(k.lds_bytes)));
    o.set("private_bytes", vjson::Value::number(double(k.private_bytes)));
    o.set("vgpr_spills", vjson::Value::number(double(k.vgpr_spills)));
    o.set("sgpr_spills", vjson::Value::number(double(k.sgpr_spills)));
    out.arr.push_back(o);
  }
  return emit(out, args, kExitPass);
}

int cmd_bench(const Args &args, const std::string &include_dir) {
  Contract c;
  std::string err;
  if (!load_contract(args.get("contract"), c, err) || !validate_contract(c, err)) {
    std::fprintf(stderr, "vein-verify bench: %s\n", err.c_str());
    return kExitUsage;
  }
  BenchConfig cfg;
  cfg.reps = int(args.num("reps", cfg.reps));
  cfg.warmup = int(args.num("warmup", cfg.warmup));
  cfg.ring_min_bytes = args.num("min-bytes", c.cache_min_bytes);
  BenchStats stats;
  const auto &dims = c.tuning_shapes.front();
  const bool device_backend = is_device_backend(c.backend);
  const char *clock = device_backend ? "gpu_timestamp" : "thread_cpu_time";
  if (device_backend) {
    std::string src, merr;
    if (!read_text(args.get("source"), src)) {
      std::fprintf(stderr, "vein-verify bench: cannot read source %s\n",
                   args.get("source").c_str());
      return kExitUsage;
    }
    std::unique_ptr<DeviceRunner> runner = make_device_runner(c.backend);
    if (!runner) {
      std::fprintf(stderr, "vein-verify bench: no runner for '%s'\n",
                   c.backend.c_str());
      return kExitUsage;
    }
    runner->set_watchdog_ms(int(args.num("device-timeout", 20000)));
    if (!prepare_device(*runner, src, c, cfg.max_slots, merr)) {
      // No device or no toolchain is a harness problem, never a kernel verdict.
      std::fprintf(stderr, "vein-verify bench: %s\n", merr.c_str());
      return runner->harness_fault() ? kExitHarness : kExitGateFail;
    }
    if (!benchmark_one(*device_arm(*runner, c), c, dims, cfg, stats)) {
      std::fprintf(stderr, "vein-verify bench: %s\n", stats.err.c_str());
      return kExitGateFail;
    }
  } else {
    c.artifact = args.get("artifact");
    WorkDir built;
    if (c.artifact.empty()) {
      // The usage offers --source here, so build it the way verify does. Without
      // this an empty artifact fell back to the contract path, and dlopen
      // reported the contract JSON as an invalid ELF file.
      if (!args.has("source") || include_dir.empty()) {
        std::fprintf(stderr, "vein-verify bench: give --artifact or --source\n");
        return kExitUsage;
      }
      const std::string source = args.get("source");
      std::string text;
      if (!read_text(source, text)) {
        std::fprintf(stderr, "vein-verify bench: cannot read source %s\n",
                     source.c_str());
        return kExitUsage;
      }
      const StaticGateResult src_gate = gate_source(c, text);
      if (!src_gate.ok) {
        for (const std::string &why : src_gate.reasons)
          std::fprintf(stderr, "vein-verify bench: %s\n", why.c_str());
        return kExitGateFail;
      }
      built.owned = true;
      built.path = args.get("work-dir", "");
      if (built.path.empty()) built.path = make_temp_dir();
      if (built.path.empty()) {
        std::fprintf(stderr, "vein-verify bench: cannot create work directory\n");
        return kExitHarness;
      }
#if defined(__APPLE__)
      c.artifact = built.path + "/candidate.dylib";
#else
      c.artifact = built.path + "/candidate.so";
#endif
      const CompileResult comp =
          compile_candidate(c, source, c.artifact, include_dir, 120);
      if (!comp.ok) {
        std::fprintf(stderr, "vein-verify bench: compile failed: %s\n",
                     comp.error.c_str());
        return kExitGateFail;
      }
    }
    Candidate cand;
    if (!cand.load(c, err)) {
      std::fprintf(stderr, "vein-verify bench: %s\n", err.c_str());
      return kExitGateFail;
    }
    if (!benchmark_one(*cpu_arm(cand, c), c, dims, cfg, stats)) {
      std::fprintf(stderr, "vein-verify bench: %s\n", stats.err.c_str());
      return kExitGateFail;
    }
  }
  vjson::Value rep = vjson::Value::object();
  rep.set("kernel", vjson::Value::string(c.kernel));
  rep.set("shape", vjson::Value::string(shape_str(dims)));
  rep.set("timing", timing_json(stats, clock));
  return emit(rep, args, kExitPass);
}

int cmd_verify(const Args &args, const std::string &include_dir,
               const char *argv0) {
  Contract c;
  std::string err;
  if (!load_contract(args.get("contract"), c, err) || !validate_contract(c, err)) {
    std::fprintf(stderr, "vein-verify: %s\n", err.c_str());
    return kExitUsage;
  }
  Sealed sealed;
  bool have_sealed = args.has("sealed");
  if (have_sealed) {
    if (!load_sealed(args.get("sealed"), sealed, err)) {
      std::fprintf(stderr, "vein-verify: %s\n", err.c_str());
      return kExitHarness;
    }
  }

  std::string source;
  if (!read_text(args.get("source"), source)) {
    std::fprintf(stderr, "vein-verify: cannot read source %s\n",
                 args.get("source").c_str());
    return kExitUsage;
  }
  const std::string patch_sha =
      args.has("patch-sha") ? args.get("patch-sha") : vhash::sha256_hex(source);

  VerifyOptions opt;
  opt.patch_sha = patch_sha;
  opt.timestamp_bucket = timestamp_bucket();
  opt.run_id = run_id();
  opt.max_tier = int(args.num("tier", 3));
  opt.holdout = have_sealed && !sealed.holdout_shapes.empty();
  opt.holdout_shapes = sealed.holdout_shapes;
  opt.cache_min_bytes = args.num("min-bytes", c.cache_min_bytes);
  opt.isolate = !args.has("no-isolate");
  opt.child_timeout_ms = int(args.num("child-timeout", opt.child_timeout_ms));

  std::string key = sealed.verify_key;
  if (key.empty()) {
    const char *env = std::getenv("VEIN_VERIFY_KEY");
    key = (env && *env) ? env : "insecure-default-key";
  }
  opt.seed_hex = derive_seed_hex(key, patch_sha, c.hash, opt.timestamp_bucket,
                                 opt.run_id, 0);

  // Gate 1a: source and flag gate.
  StaticGateResult src_gate = gate_source(c, source);
  if (!src_gate.ok) {
    return emit(static_failure_report(c, "source gate", src_gate.reasons, nullptr),
                args, kExitGateFail);
  }

  // Gate 1b: build the candidate for its backend. The CPU plugin is compiled to
  // a shared object here; a device candidate (Metal, ROCm) is compiled and
  // launched by the verifier itself, so nothing candidate-authored runs on the
  // host.
  const bool device_backend = is_device_backend(c.backend);
  WorkDir work_dir;
  const std::string work_root = args.get("work-dir", "");
  work_dir.owned = work_root.empty() && !args.has("keep-work");
  const std::string work = work_root.empty() ? make_temp_dir() : work_root;
  if (work.empty()) {
    std::fprintf(stderr, "vein-verify: cannot create work directory\n");
    return kExitHarness;
  }
  work_dir.path = work;
  std::string artifact;
  opt.device_timeout_ms = int(args.num("device-timeout", opt.device_timeout_ms));
  if (device_backend) {
    opt.device_source = source;
  } else {
#if defined(__APPLE__)
    artifact = work + "/candidate.dylib";
#else
    artifact = work + "/candidate.so";
#endif
    CompileResult comp = compile_candidate(c, args.get("source"), artifact,
                                           include_dir, 120);
    if (!comp.ok) {
      vjson::Value rep = static_failure_report(c, "compile failed", {comp.error}, nullptr);
      vjson::Value cmd = vjson::Value::object();
      cmd.set("command", vjson::Value::string(comp.command));
      cmd.set("log", vjson::Value::string(comp.log.substr(0, 2000)));
      rep.set("compile", cmd);
      return emit(rep, args, kExitGateFail);
    }
  }

  // Gate 1c: static resource gate on device metadata when supplied.
  StaticGateResult gate;
  if (args.has("hsaco")) {
    std::vector<KernelResources> kernels;
    if (!parse_hsaco_metadata(args.get("hsaco"), kernels, err)) {
      vjson::Value rep = static_failure_report(c, "hsaco metadata: " + err, {}, nullptr);
      return emit(rep, args, kExitGateFail);
    }
    bool found = false;
    KernelResources matched;
    for (const auto &k : kernels) {
      if (k.name == c.entry) { matched = k; found = true; break; }
    }
    if (!found) {
      std::string names;
      for (const auto &k : kernels) names += " " + k.name;
      vjson::Value rep = static_failure_report(
          c, "kernel '" + c.entry + "' not found in hsaco metadata:" + names, {}, nullptr);
      return emit(rep, args, kExitGateFail);
    }
    gate = gate_resources(c, matched);
    gate.matched_kernel = true;
    if (!gate.ok) {
      return emit(static_failure_report(c, "resource gate", gate.reasons, &gate),
                  args, kExitGateFail);
    }
  }

  c.artifact = artifact;
  Candidate cand;
  if (!device_backend && !cand.load(c, err)) {
    return emit(static_failure_report(c, "load", {err}, &gate), args, kExitGateFail);
  }

  // A contract that demands IEEE denormals on hardware that flushes them is a
  // target mismatch, not a candidate failure. Only a measured flush counts, and
  // only when there is a device to measure: with no device the build and the
  // signature gate are still worth running, so this check waits for one.
  if (device_backend && c.subnormal_policy != "flush_to_zero" &&
      device_available(c.backend)) {
    std::string sub_detail;
    const int sub = device_subnormal_state(c.backend, sub_detail);
    if (sub < 0) {
      vjson::Value rep = static_failure_report(
          c, "target probe",
          {"cannot measure " + c.backend + " subnormal behaviour: " + sub_detail},
          nullptr);
      rep.set("status", vjson::Value::string("FAIL_HARNESS"));
      return emit(rep, args, kExitHarness);
    }
    if (sub == 0) {
      vjson::Value rep = static_failure_report(
          c, "target/contract mismatch",
          {"contract demands strict subnormals but the " + c.backend +
           " device flushes denormals; set subnormal_policy to flush_to_zero"},
          nullptr);
      rep.set("status", vjson::Value::string("FAIL_HARNESS"));
      return emit(rep, args, kExitHarness);
    }
  }

  VerifyOutcome outcome =
      verify_candidate(c, cand, opt, gate.resources_checked ? &gate : nullptr);
  int code = outcome.ok ? kExitPass
                        : (outcome.status == "FAIL_HARNESS" ? kExitHarness
                                                            : kExitGateFail);

  if (outcome.ok && args.has("bench")) {
    BenchConfig cfg;
    cfg.reps = int(args.num("reps", cfg.reps));
    cfg.ring_min_bytes = opt.cache_min_bytes;
    const char *clock = device_backend ? "gpu_timestamp" : "thread_cpu_time";
    std::unique_ptr<DeviceRunner> device;
    bool device_ready = false;
    if (device_backend) {
      std::string merr;
      device = make_device_runner(c.backend);
      if (!device) {
        std::fprintf(stderr, "vein-verify: no runner for '%s'\n", c.backend.c_str());
        return kExitUsage;
      }
      device->set_watchdog_ms(opt.device_timeout_ms);
      device_ready = prepare_device(*device, source, c, cfg.max_slots, merr);
      if (!device_ready) {
        if (device->harness_fault()) {
          outcome.report.set("status", vjson::Value::string("FAIL_HARNESS"));
          outcome.report.set("failure", vjson::Value::object());
          outcome.ok = false;
          return emit(outcome.report, args, kExitHarness);
        }
        outcome.report.set("status", vjson::Value::string("FAIL_STATIC"));
        outcome.report.set("failure", vjson::Value::object());
        outcome.ok = false;
        return emit(outcome.report, args, kExitGateFail);
      }
    }
    const auto cand_arm =
        device_backend ? device_arm(*device, c) : cpu_arm(cand, c);
    vjson::Value t;
    std::string problem, wrong_class;
    if (args.has("baseline-source") || args.has("baseline-artifact")) {
      problem = time_against_baseline(args, c, *cand_arm, sealed.holdout_shapes, cfg,
                                      clock, opt.device_timeout_ms, t,
                                      wrong_class);
    } else {
      const Measured m = measure_best(*cand_arm, c, cfg);
      t = timing_json(m.stats, clock);
      if (m.stats.wrong_output) wrong_class = "numeric";
      if (!m.measured) {
        problem = m.stats.err.empty() ? "CoV above 2% after retries" : m.stats.err;
      }
    }
    // Correctness already passed; only the measurement is unusable. Say both so
    // the agent does not start "fixing" a numerically correct kernel.
    if (!wrong_class.empty()) {
      // Wrong output under repeated calls, after the one-off checks passed.
      outcome.report.set("status", vjson::Value::string(
          wrong_class == "holdout" ? "FAIL_HOLDOUT" : "FAIL_CORRECTNESS"));
      vjson::Value f = vjson::Value::object();
      f.set("class", vjson::Value::string(wrong_class));
      f.set("test", vjson::Value::string("timed_output"));
      f.set("detail", vjson::Value::string(problem));
      outcome.report.set("failure", f);
      outcome.report.set("timing", vjson::Value::null());
      return emit(outcome.report, args, kExitGateFail);
    }
    if (!problem.empty()) {
      outcome.report.set("status", vjson::Value::string("FAIL_NOISY"));
      outcome.report.set("correctness", vjson::Value::string("PASS"));
      t.set("status", vjson::Value::string("NOISY"));
      t.set("detail", vjson::Value::string(problem));
      code = kExitGateFail;
    }
    outcome.report.set("timing", t);
  }

  (void)argv0;
  return emit(outcome.report, args, code);
}

int cmd_selftest() {
  struct Case {
    const char *name;
    bool ok;
  };
  std::vector<Case> cases;
  cases.push_back({"sha256(abc)", vhash::sha256_hex("abc") ==
                                      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"});
  cases.push_back({"hmac_sha256(Jefe)",
                   vhash::hmac_sha256_hex("Jefe", "what do ya want for nothing?") ==
                       "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"});
  float one = 1.0f, next = 1.00000011920928955f;
  cases.push_back({"ulp distance 1", ulp_distance(one, next) == 1.0});
  cases.push_back({"float key monotonic", float_key(-1.0f) < float_key(0.0f) &&
                                              float_key(0.0f) < float_key(1.0f)});
  vjson::Value v;
  std::string err;
  cases.push_back({"json roundtrip",
                   vjson::parse("{\"a\":[1,2.5,\"x\"],\"b\":true}", v, err) &&
                       vjson::parse(vjson::dump(v, -1), v, err)});
  int failed = 0;
  for (const auto &c : cases) {
    std::printf("%s %s\n", c.ok ? "ok  " : "FAIL", c.name);
    if (!c.ok) ++failed;
  }
  return failed == 0 ? kExitPass : kExitGateFail;
}

void usage() {
  std::fprintf(stderr,
               "vein-verify: tamper-proof kernel evaluation harness\n"
               "  vein-verify verify  --contract F --source S [--sealed F] [--patch-sha H]\n"
               "                      [--hsaco F] [--tier N] [--bench] [--baseline-artifact A]\n"
               "                      [--min-bytes N] [--reps N] [--json-out F]\n"
               "                      [--work-dir D | --keep-work]\n"
               "                      [--child-timeout MS] [--no-isolate]\n"
               "                      [--baseline-source BASELINE] [--device-timeout MS]\n"
               "  vein-verify bench   --contract F (--artifact A | --source S)\n"
               "                      [--reps N] [--min-bytes N] [--device-timeout MS]\n"
               "  vein-verify metal-probe\n"
               "  vein-verify rocm-probe\n"
               "  vein-verify static  --contract F (--source S | --hsaco F)\n"
               "  vein-verify metadata --hsaco F\n"
               "  vein-verify selftest\n");
}

}  // namespace

int run_command(int argc, char **argv) {
  if (argc < 2) {
    usage();
    return kExitUsage;
  }
  const std::string cmd = argv[1];
  const Args args = parse_args(argc, argv, 2);
  const std::string include_dir = find_include_dir(argv[0]);

  if (cmd == "selftest") return cmd_selftest();
  if (cmd == "metal-probe") return cmd_metal_probe(args);
  if (cmd == "rocm-probe") return cmd_rocm_probe(args);
  if (cmd == "metadata") {
    if (!args.has("hsaco")) { usage(); return kExitUsage; }
    return cmd_metadata(args);
  }
  if (cmd == "help" || cmd == "--help" || cmd == "-h") { usage(); return kExitPass; }
  if (!args.has("contract")) { usage(); return kExitUsage; }
  if (cmd == "static") return cmd_static(args, include_dir);
  if (cmd == "bench") return cmd_bench(args, include_dir);
  if (cmd == "verify") {
    if (!args.has("source") || include_dir.empty()) {
      std::fprintf(stderr, "vein-verify: missing --source or candidate ABI header\n");
      return kExitUsage;
    }
    return cmd_verify(args, include_dir, argv[0]);
  }
  usage();
  return kExitUsage;
}

int main(int argc, char **argv) {
  const int code = run_command(argc, argv);
  // A device command that could not drain its stream must not run destructors or
  // HIP atexit handlers: they would free or unload memory a kernel may still be
  // writing into. The report is already on stdout, so flush it and leave.
  if (rocm_device_abandoned()) {
    std::fflush(nullptr);
    _exit(code);
  }
  return code;
}
