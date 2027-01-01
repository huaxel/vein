#pragma once
#include <string>
#include <vector>

#include "device_runner.h"

namespace vharness {

// Resource facts Metal exposes for a compiled compute pipeline. Register pressure
// is not public API, so occupancy stays unknown rather than guessed, matching the
// AMDGPU path when no calibrated device profile is supplied.
struct MetalKernelInfo {
  bool ok = false;
  std::string device_name;
  std::string entry;
  std::string error;
  std::string compile_log;
  int max_total_threads_per_threadgroup = 0;
  int execution_width = 0;
  int static_threadgroup_bytes = 0;
  int requested_threads_per_group = 0;
  int threadgroup_capacity = 0;
  bool unified_memory = false;
  long recommended_working_set = 0;
};

// A compiled Metal pipeline plus a ring of shared buffer sets, driven through
// the shared DeviceRunner interface. Buffer lifetime, dispatch, and the GPU
// timestamp live here; the audits are backend-independent.
class MetalRunner : public DeviceRunner {
 public:
  bool prepare(const std::string &source, const std::string &entry,
               int threads_per_group, bool fast_math, std::string &err) override;
  bool configure(int slots, long long a_bytes, long long b_bytes,
                 long long out_bytes, std::string &err) override;
  bool upload(int slot, const float *a, long long a_bytes, const float *b,
              long long b_bytes, std::string &err) override;
  bool dispatch(int slot, int m, int n, int k, float eps, int out_elems,
                int elements_per_thread, std::string &err) override;
  bool write_out(int slot, long long offset, const void *src, long long bytes,
                 std::string &err) override;
  bool read_back(int slot, int which, long long offset, void *dst,
                 long long bytes, std::string &err) override;
  bool download(int slot, float *out, long long out_bytes,
                std::string &err) override;
  static long long guard_slack() { return 4096; }
  double last_gpu_ms() const override;

  // Metal has no device-side hang watchdog: waitUntilCompleted cannot be given a
  // deadline, so a kernel that never finishes blocks the verifier. ROCm does
  // support one (see rocm_backend.h).
  std::string device_name() const override { return info_.device_name; }
  std::string compile_log() const override { return info_.compile_log; }
  int max_threads_per_group() const override {
    return info_.max_total_threads_per_threadgroup;
  }
  long static_group_bytes() const override { return info_.static_threadgroup_bytes; }
  int group_capacity() const override { return info_.threadgroup_capacity; }
  int exec_width() const override { return info_.execution_width; }
  bool unified_memory() const override { return info_.unified_memory; }

  const MetalKernelInfo &info() const;
  ~MetalRunner();
  MetalRunner();
  MetalRunner(const MetalRunner &) = delete;
  MetalRunner &operator=(const MetalRunner &) = delete;

 private:
  struct Impl;
  Impl *impl_ = nullptr;
  MetalKernelInfo info_;
};

bool metal_available();
std::string metal_device_name();

// Empirical subnormal behaviour: Apple GPUs flush denormals, so a contract that
// demands IEEE denormals is a target/contract mismatch, not a candidate bug.
// Returns true when denormals survive a multiply.
bool metal_subnormals_preserved();

}  // namespace vharness
