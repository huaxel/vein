#pragma once
#include <string>
#include <vector>

#include "amdgpu_meta.h"
#include "contract.h"

namespace vharness {

// Device limits come only from a contract-provided device profile (calibrated
// per target). Without one, the occupancy gate is skipped and reported as such
// rather than guessed.
struct DeviceLimits {
  bool present = false;
  std::string name;
  double vgprs_per_simd = 0;
  double sgprs_per_simd = 0;
  double lds_bytes_per_cu = 0;
  int wave_size = 0;
  int max_waves_per_cu = 0;
  int vgpr_alloc_granularity = 4;
  int sgpr_alloc_granularity = 8;
};

DeviceLimits device_limits(const Contract &c);
// Wave-limited occupancy percentage; -1 when limits are insufficient.
double estimate_occupancy_pct(const DeviceLimits &d, const KernelResources &r);

struct StaticGateResult {
  bool ok = true;
  std::vector<std::string> reasons;
  std::vector<std::string> notes;
  bool resources_checked = false;
  bool occupancy_checked = false;
  double occupancy_pct = -1.0;
  KernelResources matched;
  bool matched_kernel = false;
};

StaticGateResult gate_source(const Contract &c, const std::string &source_text);
StaticGateResult gate_resources(const Contract &c, const KernelResources &r);
bool flag_allowed(const std::string &flag, std::string &why);

struct CompileResult {
  bool ok = false;
  std::string artifact;
  std::string command;
  std::string log;
  std::string error;
};

CompileResult compile_candidate(const Contract &c, const std::string &source_path,
                                const std::string &out_path,
                                const std::string &include_dir,
                                int timeout_seconds);

}  // namespace vharness
