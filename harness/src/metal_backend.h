#pragma once
#include <string>
#include <vector>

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

// A compiled Metal pipeline plus a ring of shared buffer sets. Uploads and
// downloads are separate from dispatch so a timed measurement covers GPU work
// only, and so the benchmark can rotate slots with distinct inputs.
class MetalRunner {
 public:
  bool prepare(const std::string &source, const std::string &entry,
               int threads_per_group, bool fast_math, std::string &err);
  bool configure(int slots, long long a_bytes, long long b_bytes,
                 long long out_bytes, std::string &err);
  bool upload(int slot, const float *a, long long a_bytes, const float *b,
              long long b_bytes, std::string &err);
  bool dispatch(int slot, int m, int n, int k, float eps, int out_elems,
                int elements_per_thread, std::string &err);
  // Copy host bytes into the output arena. The arena carries 4 KiB of slack past
  // the payload so the caller can fill a guard tail the kernel must not touch.
  bool write_out(int slot, long long offset, const void *src, long long bytes,
                 std::string &err);
  // Copy device bytes back to the host: which 0 = A, 1 = B, 2 = output arena.
  bool read_back(int slot, int which, long long offset, void *dst,
                 long long bytes, std::string &err);
  bool download(int slot, float *out, long long out_bytes, std::string &err);
  static long long guard_slack() { return 4096; }
  double last_gpu_ms() const;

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
