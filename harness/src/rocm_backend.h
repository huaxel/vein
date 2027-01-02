#pragma once
#include <string>

#include "amdgpu_meta.h"
#include "device_runner.h"

namespace vharness {

// How the host compiles a HIP kernel and where the HIP runtime lives. Found at
// run time, so the harness builds and runs with no ROCm installed.
struct RocmToolchain {
  std::string source;       // VEIN_ROCM_ROOT | hipcc on PATH | nix | /opt/rocm
  std::string root;         // ROCm prefix holding lib/libamdhip64.so
  std::string clang;        // clang++ with the amdgcn backend
  std::string bundler;      // clang-offload-bundler, for --genco style output
  std::string lib;          // libamdhip64.so
  std::string device_libs;  // HIP_DEVICE_LIB_PATH root (…/amdgcn/bitcode)
  std::string include_dir;  // HIP headers, for tests that read the real constants
  std::string arch = "gfx1151";
};

// Resolve a toolchain from VEIN_ROCM_ROOT, then hipcc on PATH, then Nix, then
// /opt/rocm. Never inspects the device; compiling needs no GPU.
bool rocm_find_toolchain(RocmToolchain &tc, std::string &err);

// Resource facts for the code object the verifier built. Register pressure,
// spills, and LDS come from the AMDHSA metadata note, so the existing resource
// gate applies to a freshly compiled object.
struct RocmKernelInfo {
  bool ok = false;
  std::string device_name;
  std::string entry;      // contract entry
  std::string symbol;     // symbol resolved in the code object, may be mangled
  std::string error;
  std::string compile_log;
  std::string toolchain;  // clang path used
  std::string code_object;
  std::string arch;
  int max_threads_per_group = 0;
  int wave_size = 0;
  int static_group_bytes = 0;
  int group_capacity = 0;
  int cu_count = 0;
  double timer_quantum_us = 0.0;
  KernelResources resources;
  bool resources_known = false;
  int watchdog_ms = 0;
  bool signature_ok = false;
};

// True when the HIP runtime loads and reports a device.
bool rocm_available();
std::string rocm_device_name();
// Empirical subnormal behaviour, measured with a real kernel rather than
// assumed. Returns 1 when denormals survive a multiply, 0 when the device flushes
// them, and -1 when the probe could not run (no device, no toolchain, busy GPU
// lock), which is not a claim about the hardware.
int rocm_subnormal_probe(std::string &detail);
bool rocm_subnormals_preserved();

// The declarations a HIP candidate may rely on. Prepended so agent source is
// just the kernel.
const char *rocm_prelude();

// The one launch signature every ROCm kernel must have. The verifier marshals
// exactly these four arguments, so an object built for a different argument list
// would receive a buffer in the wrong slot.
const char *rocm_launch_signature();

// Compare a kernel argument-list metadata against that signature: four
// arguments, (global_buffer, global_buffer, global_buffer, by_value 16 bytes) at
// offsets 0, 8, 16, 24. False fills why with the first difference.
bool rocm_check_launch_signature(const KernelResources &r, std::string &why);

// The HIP constants this backend relies on, so a test can compare them with the
// header instead of trusting copied numbers. hipErrorNotReady in particular: 1 is
// hipErrorInvalidValue, and confusing the two turns a busy stream into an error.
struct RocmHipConstants {
  int not_ready = 0;
  int attr_max_threads_per_group = 0;
  int attr_cu_count = 0;
  int attr_max_shared_per_group = 0;
  int attr_wave_size = 0;
};
RocmHipConstants rocm_hip_constants();

// The lock file every ROCm device command takes (VEIN_GPU_LOCK, else
// /tmp/vein-gpu.lock).
std::string rocm_gpu_lock_path();

// True once a stream could not be drained: work may still be in flight, so
// nothing may be freed and the process must leave through _exit after flushing
// its report.
bool rocm_device_abandoned();

// Take the machine-wide GPU lock for this process. Every ROCm device command takes it
// itself rather than trusting the caller, because overlapping processes froze
// this machine. Fails after VEIN_GPU_LOCK_TIMEOUT_MS (default 120000) without
// the lock, and is idempotent within one process.
bool rocm_gpu_lock(std::string &err);

// Compile the candidate source into a loadable code object. `work_dir` receives
// the intermediate bundle and the .hsaco. A failure here is the candidate's
// (bad source, unknown entry), not the harness's; an unusable toolchain is
// reported separately by rocm_find_toolchain.
bool rocm_compile(const RocmToolchain &tc, const std::string &source_text,
                  bool fast_math, const std::string &work_dir,
                  std::string &code_object, std::string &log, std::string &err);

// Launches a code object the verifier compiled itself. The HIP runtime is
// dlopen'd: no HIP link dependency, so harness/build.sh works everywhere.
class RocmRunner : public DeviceRunner {
 public:
  RocmRunner();
  ~RocmRunner() override;
  RocmRunner(const RocmRunner &) = delete;
  RocmRunner &operator=(const RocmRunner &) = delete;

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
  double last_gpu_ms() const override;
  int launches_per_sample() const override;
  std::string device_name() const override { return info_.device_name; }
  std::string compile_log() const override { return info_.compile_log; }
  int max_threads_per_group() const override { return info_.max_threads_per_group; }
  // What this kernel uses, from its own code-object metadata: the device's
  // maximum shared memory is not a property of the kernel and no kernel fits
  // inside a realistic budget if that is what gets compared.
  long static_group_bytes() const override {
    return info_.resources_known && info_.resources.lds_bytes > 0
               ? info_.resources.lds_bytes
               : 0;
  }
  int group_capacity() const override { return info_.group_capacity; }
  int exec_width() const override { return info_.wave_size; }
  bool unified_memory() const override { return true; }
  bool harness_fault() const override { return harness_fault_; }
  bool timed_out() const override { return timed_out_; }
  bool watchdog_supported() const override { return true; }
  void set_watchdog_ms(int ms) override;
  std::string code_object() const override { return info_.code_object; }
  // The resources of the kernel prepare() resolved, so the caller does not have
  // to match symbols itself (the symbol is mangled: _Z6k_gemmPKfS0_Pf9vein_dims).
  bool resolved_kernel(KernelResources &out) const override {
    if (!info_.resources_known) return false;
    out = info_.resources;
    return true;
  }

  const RocmKernelInfo &info() const { return info_; }

 private:
  struct Impl;
  Impl *impl_ = nullptr;
  RocmKernelInfo info_;
  bool harness_fault_ = false;
  bool timed_out_ = false;
};

}  // namespace vharness
