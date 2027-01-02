#include "static_gate.h"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <set>

#include "proc.h"

namespace vharness {
namespace {

const std::set<std::string> kAllowedFlags = {
    "-O0", "-O1", "-O2", "-O3", "-Os", "-g", "-std=c++17", "-std=c++20",
    "-fno-math-errno", "-fno-exceptions", "-fno-rtti", "-funroll-loops",
    "-fno-omit-frame-pointer", "-Wall", "-Wextra", "-Wno-unused-parameter",
    "-ffp-contract=fast",
};

// Defense in depth only: the sandbox and the separate oracle process are the
// real controls. These reject a candidate that reaches for the harness.
const std::set<std::string> kForbiddenIdentifiers = {
    "dlopen", "dlsym", "dladdr", "getenv", "environ", "system", "popen",
    "ptrace", "compute_reference", "op_out_elems", "vein_verify",
};

bool contains_identifier(const std::string &text, const std::string &id) {
  size_t pos = 0;
  while ((pos = text.find(id, pos)) != std::string::npos) {
    const bool left_ok =
        pos == 0 || !(std::isalnum(static_cast<unsigned char>(text[pos - 1])) ||
                      text[pos - 1] == '_');
    const size_t end = pos + id.size();
    const bool right_ok =
        end >= text.size() ||
        !(std::isalnum(static_cast<unsigned char>(text[end])) || text[end] == '_');
    if (left_ok && right_ok) return true;
    pos = end;
  }
  return false;
}

long ceil_to(long v, long gran) {
  if (gran <= 1) return v;
  return ((v + gran - 1) / gran) * gran;
}

}  // namespace

bool flag_allowed(const std::string &flag, std::string &why) {
  if (kAllowedFlags.count(flag)) return true;
  why = "flag '" + flag + "' is not in the harness allowlist";
  return false;
}

DeviceLimits device_limits(const Contract &c) {
  DeviceLimits d;
  const vjson::Value *dev = c.raw.get("device");
  if (!dev || !dev->is_object()) return d;
  d.present = true;
  d.name = dev->str_or("name", "contract-device");
  d.vgprs_per_simd = dev->num_or("vgprs_per_simd", 0);
  d.sgprs_per_simd = dev->num_or("sgprs_per_simd", 0);
  d.lds_bytes_per_cu = dev->num_or("lds_bytes_per_cu", 0);
  d.wave_size = int(dev->num_or("wave_size", 0));
  d.max_waves_per_cu = int(dev->num_or("max_waves_per_cu", 0));
  d.vgpr_alloc_granularity = int(dev->num_or("vgpr_alloc_granularity", 4));
  d.sgpr_alloc_granularity = int(dev->num_or("sgpr_alloc_granularity", 8));
  if (d.vgprs_per_simd <= 0 || d.max_waves_per_cu <= 0 || d.wave_size <= 0) {
    d.present = false;
  }
  return d;
}

double estimate_occupancy_pct(const DeviceLimits &d, const KernelResources &r) {
  if (!d.present || r.vgprs < 0) return -1.0;
  double waves = double(d.max_waves_per_cu);
  if (r.vgprs > 0) {
    const long per_wave = ceil_to(r.vgprs, d.vgpr_alloc_granularity) * d.wave_size;
    waves = std::fmin(waves, std::floor(d.vgprs_per_simd / double(per_wave)));
  }
  if (r.sgprs > 0 && d.sgprs_per_simd > 0) {
    const long per_wave = ceil_to(r.sgprs, d.sgpr_alloc_granularity) * d.wave_size;
    waves = std::fmin(waves, std::floor(d.sgprs_per_simd / double(per_wave)));
  }
  if (r.lds_bytes > 0 && d.lds_bytes_per_cu > 0) {
    waves = std::fmin(waves, std::floor(d.lds_bytes_per_cu / double(r.lds_bytes)));
  }
  if (waves <= 0.0) return 0.0;
  return 100.0 * waves / double(d.max_waves_per_cu);
}

StaticGateResult gate_source(const Contract &c, const std::string &source_text) {
  StaticGateResult r;
  if (!op_supported(c.op)) {
    r.ok = false;
    r.reasons.push_back("unsupported op for this gate");
    return r;
  }
  for (const auto &f : c.compile_flags) {
    std::string why;
    if (!flag_allowed(f, why)) {
      r.ok = false;
      r.reasons.push_back(why);
    }
  }
  for (const auto &bad : c.forbid_flags) {
    if (source_text.find(bad) != std::string::npos) {
      r.ok = false;
      r.reasons.push_back("source mentions forbidden flag '" + bad + "'");
    }
  }
  static const char *kBannedPragmas[] = {
      "#pragma clang fp", "#pragma GCC optimize", "#pragma STDC FENV_ACCESS",
  };
  for (const char *p : kBannedPragmas) {
    if (source_text.find(p) != std::string::npos) {
      r.ok = false;
      r.reasons.push_back(std::string("source uses banned pragma '") + p + "'");
    }
  }
  for (const auto &id : kForbiddenIdentifiers) {
    if (contains_identifier(source_text, id)) {
      r.ok = false;
      r.reasons.push_back("source references harness/internal identifier '" + id + "'");
    }
  }
  // Host plugins must pin the ABI version; device kernels get their contract
  // from the declaration block the verifier prepends.
  if (!is_device_backend(c.backend) &&
      source_text.find("vein_abi_version") == std::string::npos) {
    r.ok = false;
    r.reasons.push_back("source does not define vein_abi_version");
  }
  if (source_text.find(c.entry) == std::string::npos) {
    r.ok = false;
    r.reasons.push_back("source does not define contract entry '" + c.entry + "'");
  }
  return r;
}

StaticGateResult gate_resources(const Contract &c, const KernelResources &res) {
  StaticGateResult r;
  r.matched = res;
  const long spills = (res.vgpr_spills > 0 ? res.vgpr_spills : 0) +
                      (res.sgpr_spills > 0 ? res.sgpr_spills : 0);
  if (spills > c.spill_bytes_max) {
    r.ok = false;
    r.reasons.push_back("register spills: vgpr=" + std::to_string(res.vgpr_spills) +
                        " sgpr=" + std::to_string(res.sgpr_spills) +
                        " (budget " + std::to_string(int(c.spill_bytes_max)) + ")");
  }
  if (res.private_bytes > long(c.spill_bytes_max)) {
    r.ok = false;
    r.reasons.push_back("scratch/private bytes " + std::to_string(res.private_bytes) +
                        " exceed budget " + std::to_string(int(c.spill_bytes_max)));
  }
  if (res.lds_bytes > long(c.lds_bytes_max)) {
    r.ok = false;
    r.reasons.push_back("LDS bytes " + std::to_string(res.lds_bytes) +
                        " exceed budget " + std::to_string(long(c.lds_bytes_max)));
  }
  const DeviceLimits d = device_limits(c);
  r.occupancy_pct = estimate_occupancy_pct(d, res);
  if (r.occupancy_pct >= 0) {
    r.occupancy_checked = true;
    if (!c.compute_bound_exception && r.occupancy_pct < c.occupancy_min_pct) {
      r.ok = false;
      r.reasons.push_back("theoretical occupancy " +
                          std::to_string(r.occupancy_pct) + "% below floor " +
                          std::to_string(c.occupancy_min_pct) + "%");
    }
  } else {
    r.notes.push_back("occupancy gate skipped: no device profile in contract");
  }
  r.resources_checked = true;
  return r;
}

CompileResult compile_candidate(const Contract &c, const std::string &source_path,
                                const std::string &out_path,
                                const std::string &include_dir,
                                int timeout_seconds) {
  CompileResult r;
  const char *cxx_env = std::getenv("CXX");
  std::string cxx = (cxx_env && *cxx_env) ? cxx_env : "c++";
  std::vector<std::string> argv = {cxx};
  for (const auto &f : c.compile_flags) argv.push_back(f);
  argv.push_back("-fPIC");
#if defined(__APPLE__)
  argv.push_back("-dynamiclib");
#else
  argv.push_back("-shared");
#endif
  argv.push_back("-I" + include_dir);
  argv.push_back("-o");
  argv.push_back(out_path);
  argv.push_back(source_path);
  for (const auto &a : argv) r.command += (r.command.empty() ? "" : " ") + a;

  std::string output;
  std::string err;
  const int code = run_capture(argv, timeout_seconds, output, err);
  r.log = output;
  if (code != 0) {
    r.error = err.empty() ? ("compiler exited " + std::to_string(code)) : err;
    if (!output.empty()) r.error += ": " + output.substr(0, 2000);
    return r;
  }
  r.artifact = out_path;
  r.ok = true;
  return r;
}

}  // namespace vharness
