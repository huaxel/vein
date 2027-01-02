#pragma once
#include <string>

#include "amdgpu_meta.h"

namespace vharness {

// One compiled device kernel plus a ring of device buffer sets, shared by every
// GPU backend so the audit and benchmark code exists once. Uploads and
// downloads stay separate from dispatch so a timed measurement covers device
// work only, and so the benchmark can rotate slots with distinct inputs.
//
// Every backend that implements this launches a kernel the verifier compiled
// and resolved itself: no candidate-authored code runs on the host.
class DeviceRunner {
 public:
  virtual ~DeviceRunner() = default;

  // Compile the candidate source for the backend's device and resolve `entry`.
  virtual bool prepare(const std::string &source, const std::string &entry,
                       int threads_per_group, bool fast_math,
                       std::string &err) = 0;
  virtual bool configure(int slots, long long a_bytes, long long b_bytes,
                         long long out_bytes, std::string &err) = 0;
  virtual bool upload(int slot, const float *a, long long a_bytes, const float *b,
                      long long b_bytes, std::string &err) = 0;
  // One measurement. `last_gpu_ms()` afterwards reports the device time of the
  // sample; a backend whose timer is coarser than the kernel launches the
  // kernel several times and reports the mean per launch, which
  // `launches_per_sample()` states.
  virtual bool dispatch(int slot, int m, int n, int k, float eps, int out_elems,
                        int elements_per_thread, std::string &err) = 0;
  // Copy host bytes into the output arena. The arena carries 4 KiB of slack past
  // the payload so the caller can fill a guard tail the kernel must not touch.
  virtual bool write_out(int slot, long long offset, const void *src,
                         long long bytes, std::string &err) = 0;
  // Copy device bytes back to the host: which 0 = A, 1 = B, 2 = output arena.
  virtual bool read_back(int slot, int which, long long offset, void *dst,
                         long long bytes, std::string &err) = 0;
  virtual bool download(int slot, float *out, long long out_bytes,
                        std::string &err) = 0;
  virtual double last_gpu_ms() const = 0;
  virtual int launches_per_sample() const { return 1; }

  // Facts for the diagnostic the agent sees.
  virtual std::string device_name() const = 0;
  virtual std::string compile_log() const { return std::string(); }
  virtual int max_threads_per_group() const = 0;
  virtual long static_group_bytes() const = 0;
  virtual int group_capacity() const = 0;
  virtual int exec_width() const = 0;
  virtual bool unified_memory() const = 0;

  // True when prepare() failed for a reason that belongs to the harness or the
  // host (no device, no toolchain, unloadable module) rather than to the
  // candidate source. Such a failure is FAIL_HARNESS, never a kernel verdict.
  virtual bool harness_fault() const { return false; }
  // True when the last dispatch hit the hang watchdog, so the case is reported
  // as a timeout instead of a crash.
  virtual bool timed_out() const { return false; }
  virtual bool watchdog_supported() const { return false; }
  virtual void set_watchdog_ms(int ms) { (void)ms; }

  // Path of the code object the backend just built, empty when the backend has
  // no on-disk artifact. The verifier runs the resource gate on this object.
  virtual std::string code_object() const { return std::string(); }

  // The resources of the kernel the backend resolved while preparing it. A
  // mangled device symbol makes name matching the caller's problem otherwise.
  virtual bool resolved_kernel(KernelResources &out) const {
    (void)out;
    return false;
  }

  static long long guard_slack() { return 4096; }
};

}  // namespace vharness
