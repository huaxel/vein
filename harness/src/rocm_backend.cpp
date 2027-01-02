#include "rocm_backend.h"

#include <dlfcn.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

#include "proc.h"

namespace vharness {
namespace {

// The only declarations a HIP candidate may rely on. Prepended so agent source is
// just the kernel.
const char *kPrelude =
    "#include <hip/hip_runtime.h>\n"
    "struct vein_dims { int m; int n; int k; float eps; };\n"
    "// The harness launches exactly this argument list, in this order.\n"
    "//  __global__ void k(const float *a, const float *b, float *out, vein_dims d);\n"
    "// One launch covers ceil(m*n/elements_per_thread) threads, as\n"
    "// ceil(threads/blockDim.x) blocks: index with\n"
    "// blockIdx.x * blockDim.x + threadIdx.x and bounds-check. a and b are\n"
    "// read-only and always point at real device memory, never at null.\n";

const char *kLaunchSignature =
    "kernel void k(const float *a, const float *b, float *out, vein_dims d)";

// A HIP candidate's dims block. The verifier passes it by value, so this layout
// is the launch ABI.
struct Dims {
  int m;
  int n;
  int k;
  float eps;
};

// hipDeviceAttribute_t values copied from ROCm 7's hip_runtime_api.h: this file
// includes no HIP header, so the runtime is only a run-time dependency.
constexpr int kAttrMaxThreadsPerBlock = 56;
constexpr int kAttrMultiprocessorCount = 63;
constexpr int kAttrMaxSharedMemoryPerBlock = 74;
constexpr int kAttrWarpSize = 87;

constexpr int kMemcpyHostToDevice = 1;
constexpr int kMemcpyDeviceToHost = 2;

// Below this, the ~1 us event quantum dominates the sample, so a dispatch
// batches launches up to kBatchTargetMs and reports the mean.
constexpr double kTimerFloorMs = 0.02;
constexpr double kBatchTargetMs = 0.25;
constexpr int kMaxBatch = 2048;

// Every arena is a real allocation, even when its payload is empty: a kernel that
// dereferences a buffer the harness passed as null writes through address 0 and
// takes the GPU down. 4 KiB keeps the guard tail and any small stray access
// inside mapped memory.
constexpr long long kMinArenaBytes = 4096;

// hipErrorNotReady is 600 in ROCm 7's hip_runtime_api.h; 1 is
// hipErrorInvalidValue. Treating 1 as "still running" turns every launch that is
// busy at the first poll into a hard error and then frees buffers it is using.
constexpr int kNotReady = 600;

// How long an error path waits for work it is not allowed to free yet.
constexpr double kSettleMs = 2000.0;

// The machine-wide GPU lock. Every ROCm device command takes it itself instead
// of trusting the caller. VEIN_GPU_LOCK moves it, which is how a test run stays
// off the live device's lock.
constexpr const char *kGpuLockDefault = "/tmp/vein-gpu.lock";

std::string gpu_lock_path() {
  const char *env = std::getenv("VEIN_GPU_LOCK");
  return (env && *env) ? std::string(env) : std::string(kGpuLockDefault);
}

typedef int hipError_t;
typedef void *hipEvent_t;
typedef void *hipStream_t;
typedef void *hipModule_t;
typedef void *hipFunction_t;

// The HIP runtime, resolved at run time. Every entry point the harness uses is
// declared here; a missing symbol means a ROCm too old for this backend and is
// reported as a harness problem, never as a kernel failure.
struct HipApi {
  void *lib = nullptr;
  hipError_t (*init)(unsigned) = nullptr;
  hipError_t (*device_count)(int *) = nullptr;
  hipError_t (*device_name)(char *, int, int) = nullptr;
  hipError_t (*device_attr)(int *, int, int) = nullptr;
  hipError_t (*malloc_)(void **, size_t) = nullptr;
  hipError_t (*free_)(void *) = nullptr;
  hipError_t (*memcpy_)(void *, const void *, size_t, int) = nullptr;
  hipError_t (*stream_create)(hipStream_t *) = nullptr;
  hipError_t (*stream_destroy)(hipStream_t) = nullptr;
  hipError_t (*stream_query)(hipStream_t) = nullptr;
  hipError_t (*stream_sync)(hipStream_t) = nullptr;
  hipError_t (*event_create)(hipEvent_t *) = nullptr;
  hipError_t (*event_destroy)(hipEvent_t) = nullptr;
  hipError_t (*event_record)(hipEvent_t, hipStream_t) = nullptr;
  hipError_t (*event_sync)(hipEvent_t) = nullptr;
  hipError_t (*event_elapsed)(float *, hipEvent_t, hipEvent_t) = nullptr;
  hipError_t (*device_sync)() = nullptr;
  hipError_t (*module_load)(hipModule_t *, const void *) = nullptr;
  hipError_t (*module_unload)(hipModule_t) = nullptr;
  hipError_t (*module_function)(hipFunction_t *, hipModule_t, const char *) = nullptr;
  hipError_t (*launch)(hipFunction_t, unsigned, unsigned, unsigned, unsigned,
                       unsigned, unsigned, unsigned, hipStream_t, void **,
                       void **) = nullptr;
  const char *(*errstr)(hipError_t) = nullptr;
  std::string path;

  bool load(const std::string &lib_path, std::string &err);
  std::string why(hipError_t code) const;
};

bool HipApi::load(const std::string &lib_path, std::string &err) {
  if (lib) return true;
  std::vector<std::string> candidates;
  // VEIN_HIP_RUNTIME names the library outright. It is exclusive: if the caller
  // asked for a specific runtime, silently falling back to the system one would
  // run GPU code the caller did not ask for.
  if (const char *override_path = std::getenv("VEIN_HIP_RUNTIME")) {
    if (*override_path) candidates.push_back(override_path);
  } else {
    if (!lib_path.empty()) candidates.push_back(lib_path);
    candidates.push_back("libamdhip64.so.7");
    candidates.push_back("libamdhip64.so");
  }
  for (const std::string &c : candidates) {
    lib = dlopen(c.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (lib) {
      path = c;
      break;
    }
  }
  if (!lib) {
    err = "cannot load the HIP runtime (libamdhip64): " + lib_path;
    return false;
  }
  auto need = [&](const char *name) -> void * {
    void *p = dlsym(lib, name);
    if (!p) err = std::string("HIP runtime lacks symbol ") + name;
    return p;
  };
  bool ok = true;
  auto bind = [&](auto &slot, const char *name) {
    void *p = need(name);
    if (!p) ok = false;
    slot = reinterpret_cast<std::decay_t<decltype(slot)>>(p);
  };
  bind(init, "hipInit");
  bind(device_count, "hipGetDeviceCount");
  bind(device_name, "hipDeviceGetName");
  bind(device_attr, "hipDeviceGetAttribute");
  bind(malloc_, "hipMalloc");
  bind(free_, "hipFree");
  bind(memcpy_, "hipMemcpy");
  bind(stream_create, "hipStreamCreate");
  bind(stream_destroy, "hipStreamDestroy");
  bind(stream_query, "hipStreamQuery");
  bind(stream_sync, "hipStreamSynchronize");
  bind(event_create, "hipEventCreate");
  bind(event_destroy, "hipEventDestroy");
  bind(event_record, "hipEventRecord");
  bind(event_sync, "hipEventSynchronize");
  bind(event_elapsed, "hipEventElapsedTime");
  bind(device_sync, "hipDeviceSynchronize");
  bind(module_load, "hipModuleLoadData");
  bind(module_unload, "hipModuleUnload");
  bind(module_function, "hipModuleGetFunction");
  bind(launch, "hipModuleLaunchKernel");
  bind(errstr, "hipGetErrorString");
  if (!ok) {
    dlclose(lib);
    lib = nullptr;
    return false;
  }
  return true;
}

std::string HipApi::why(hipError_t code) const {
  const char *s = errstr ? errstr(code) : nullptr;
  return s ? std::string(s) : ("HIP error " + std::to_string(code));
}

bool file_exists(const std::string &p) {
  std::error_code ec;
  return std::filesystem::is_regular_file(p, ec);
}

bool read_bytes(const std::string &path, std::vector<unsigned char> &out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  return !out.empty();
}

bool write_text(const std::string &path, const std::string &text) {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  f << text;
  return bool(f);
}

std::string dir_of(const std::string &path) {
  const size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

// Probe a ROCm prefix for the pieces the backend needs.
void fill_from_root(const std::string &root, const std::string &source,
                    RocmToolchain &tc) {
  std::vector<std::string> clang_dirs = {root + "/llvm/bin", root + "/bin"};
  for (const std::string &d : clang_dirs) {
    if (tc.clang.empty() && file_exists(d + "/clang++")) tc.clang = d + "/clang++";
    if (tc.bundler.empty() && file_exists(d + "/clang-offload-bundler")) {
      tc.bundler = d + "/clang-offload-bundler";
    }
  }
  if (tc.lib.empty() && file_exists(root + "/lib/libamdhip64.so")) {
    tc.lib = root + "/lib/libamdhip64.so";
  }
  if (tc.include_dir.empty() && file_exists(root + "/include/hip/hip_runtime_api.h")) {
    tc.include_dir = root + "/include";
  }
  if (!tc.clang.empty()) {
    tc.root = root;
    tc.source = source;
  }
}

std::string which_hipcc() {
  const char *path = std::getenv("PATH");
  if (!path) return std::string();
  std::string paths(path);
  size_t start = 0;
  while (start <= paths.size()) {
    const size_t colon = paths.find(':', start);
    const std::string dir =
        paths.substr(start, colon == std::string::npos ? std::string::npos
                                                       : colon - start);
    if (!dir.empty() && file_exists(dir + "/hipcc")) return dir + "/hipcc";
    if (colon == std::string::npos) break;
    start = colon + 1;
  }
  return std::string();
}

// Nix is how this repository finds ROCm (blood_gpu/build.sh, tools/vein_tune.py).
bool nix_roots(std::string &clr, std::string &device_libs) {
  std::vector<std::string> argv = {
      "nix",          "build", "--no-link", "--print-out-paths",
      "nixpkgs#rocmPackages.clr^out",
      "nixpkgs#rocmPackages.rocm-device-libs^out"};
  std::string out, err;
  if (run_capture(argv, 900, out, err) != 0) return false;
  std::vector<std::string> lines;
  size_t start = 0;
  while (start < out.size()) {
    const size_t nl = out.find('\n', start);
    std::string line = out.substr(start, nl == std::string::npos ? std::string::npos
                                                                : nl - start);
    if (!line.empty() && line[0] == '/') lines.push_back(line);
    if (nl == std::string::npos) break;
    start = nl + 1;
  }
  if (lines.size() < 2) return false;
  clr = lines[0];
  device_libs = lines[1];
  return true;
}

// Set once a stream cannot be drained, and never cleared. It covers the whole
// process, because runners share one device: from then on no runner may launch,
// copy, free, unload or destroy anything, and main leaves through _exit after
// flushing the report.
bool g_abandoned = false;

double now_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch())
      .count();
}

void sleep_us(int us) {
  struct timespec ts;
  ts.tv_sec = us / 1000000;
  ts.tv_nsec = long(us % 1000000) * 1000L;
  nanosleep(&ts, nullptr);
}

// One lock per process: a second fd in the same process would deadlock against
// the first, so acquisition is counted instead.
class GpuLock {
 public:
  bool acquire(std::string &err) {
    if (depth_ > 0) {
      ++depth_;
      return true;
    }
    int timeout_ms = 120000;
    if (const char *env = std::getenv("VEIN_GPU_LOCK_TIMEOUT_MS")) {
      const int v = std::atoi(env);
      if (v > 0) timeout_ms = v;
    }
    path_ = gpu_lock_path();
    fd_ = ::open(path_.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
    if (fd_ < 0) {
      err = "cannot open the GPU lock " + path_ + ": " + std::strerror(errno);
      return false;
    }
    const double deadline = now_ms() + double(timeout_ms);
    for (;;) {
      if (flock(fd_, LOCK_EX | LOCK_NB) == 0) {
        depth_ = 1;
        return true;
      }
      if (errno != EWOULDBLOCK && errno != EINTR) {
        err = "cannot take the GPU lock " + path_ + ": " + std::strerror(errno);
        ::close(fd_);
        fd_ = -1;
        return false;
      }
      if (now_ms() >= deadline) {
        err = "the GPU lock " + path_ + " stayed busy for " +
              std::to_string(timeout_ms) + " ms; another process owns the device";
        ::close(fd_);
        fd_ = -1;
        return false;
      }
      sleep_us(5000);
    }
  }

  const std::string &path() const { return path_; }

 private:
  int fd_ = -1;
  int depth_ = 0;
  std::string path_;
};

GpuLock &gpu_lock() {
  static GpuLock lock;
  return lock;
}

}  // namespace

bool rocm_gpu_lock(std::string &err) { return gpu_lock().acquire(err); }

const char *rocm_prelude() { return kPrelude; }

const char *rocm_launch_signature() { return kLaunchSignature; }

bool rocm_check_launch_signature(const KernelResources &r, std::string &why) {
  // The metadata records exactly what the runtime will marshal, so comparing it
  // with the four arguments the verifier passes refuses a kernel whose argument
  // list would shift a buffer into the wrong slot before anything is loaded.
  // clang appends hidden_grid_dims-style arguments after the declared ones;
  // those are the runtime's, not the kernel's, so they are not counted.
  std::vector<const KernelArg *> visible;
  for (const KernelArg &arg : r.args) {
    if (arg.value_kind.rfind("hidden_", 0) != 0) visible.push_back(&arg);
  }
  if (visible.size() != 4) {
    why = "kernel '" + r.name + "' takes " + std::to_string(visible.size()) +
          " arguments, the harness launches " + kLaunchSignature;
    return false;
  }
  for (size_t i = 0; i < 3; ++i) {
    const KernelArg &arg = *visible[i];
    if (arg.value_kind != "global_buffer") {
      why = "argument " + std::to_string(i) + " ('" + arg.name +
            "') is not a global buffer but '" + arg.value_kind +
            "'; the harness passes a device pointer there";
      return false;
    }
    if (arg.address_space != "global") {
      why = "argument " + std::to_string(i) + " ('" + arg.name +
            "') is in address space '" + arg.address_space +
            "', not global";
      return false;
    }
    if (arg.size != 8) {
      why = "argument " + std::to_string(i) + " ('" + arg.name +
            "') is " + std::to_string(arg.size) +
            " bytes, a device pointer is 8";
      return false;
    }
  }
  const KernelArg &dims = *visible[3];
  if (dims.value_kind != "by_value" || dims.size != 16) {
    why = "argument 3 ('" + dims.name + "') is '" + dims.value_kind + "' of " +
          std::to_string(dims.size) +
          " bytes, the harness passes vein_dims by value (16 bytes)";
    return false;
  }
  static const long kOffsets[4] = {0, 8, 16, 24};
  for (size_t i = 0; i < 4; ++i) {
    if (visible[i]->offset != kOffsets[i]) {
      why = "argument " + std::to_string(i) + " ('" + visible[i]->name +
            "') is at offset " + std::to_string(visible[i]->offset) +
            ", the launch ABI puts it at " + std::to_string(kOffsets[i]);
      return false;
    }
  }
  return true;
}

bool rocm_find_toolchain(RocmToolchain &tc, std::string &err) {
  if (!tc.clang.empty() && !tc.lib.empty()) return true;
  tc = RocmToolchain{};
  if (const char *arch = std::getenv("VEIN_ROCM_ARCH")) {
    if (*arch) tc.arch = arch;
  }
  if (const char *root = std::getenv("VEIN_ROCM_ROOT")) {
    if (*root) fill_from_root(root, "VEIN_ROCM_ROOT", tc);
  }
  if (tc.clang.empty()) {
    const std::string hipcc = which_hipcc();
    if (!hipcc.empty()) fill_from_root(dir_of(dir_of(hipcc)), "hipcc on PATH", tc);
  }
  if (tc.clang.empty()) {
    std::string clr, device_libs;
    if (nix_roots(clr, device_libs)) {
      fill_from_root(clr, "nix", tc);
      if (const char *env = std::getenv("HIP_DEVICE_LIB_PATH")) {
        if (*env) tc.device_libs = env;
      }
      if (tc.device_libs.empty()) tc.device_libs = device_libs + "/amdgcn/bitcode";
    }
  }
  if (tc.clang.empty()) fill_from_root("/opt/rocm", "/opt/rocm", tc);
  if (tc.clang.empty()) {
    err =
        "no HIP compiler found: set VEIN_ROCM_ROOT, put hipcc on PATH, or make "
        "nix's rocmPackages available";
    return false;
  }
  if (tc.lib.empty()) {
    err = "found " + tc.clang + " but no libamdhip64.so next to it";
    return false;
  }
  if (const char *env = std::getenv("HIP_DEVICE_LIB_PATH")) {
    if (*env && tc.device_libs.empty()) tc.device_libs = env;
  }
  return true;
}

bool rocm_compile(const RocmToolchain &tc, const std::string &source_text,
                  bool fast_math, const std::string &work_dir,
                  std::string &code_object, std::string &log, std::string &err) {
  log.clear();
  if (tc.clang.empty()) {
    err = "no HIP compiler";
    return false;
  }
  const std::string source_path = work_dir + "/kernel.hip.cpp";
  const std::string bundle_path = work_dir + "/kernel.bundle";
  code_object = work_dir + "/kernel.hsaco";
  if (!write_text(source_path, source_text)) {
    err = "cannot write " + source_path;
    return false;
  }
  std::vector<std::string> env = {"ROCM_PATH=" + tc.root, "HIP_PATH=" + tc.root};
  if (!tc.device_libs.empty()) env.push_back("HIP_DEVICE_LIB_PATH=" + tc.device_libs);
  // Device-only: the verifier resolves the symbol itself, so no host half is
  // built and no candidate code can run on the CPU.
  std::vector<std::string> argv = {tc.clang, "-x", "hip", "--cuda-device-only",
                                   "--offload-arch=" + tc.arch, "-O3"};
  if (fast_math) argv.push_back("-ffast-math");
  argv.push_back("-c");
  argv.push_back(source_path);
  argv.push_back("-o");
  argv.push_back(bundle_path);
  std::string cerr_text;
  const int code = run_capture_env(argv, env, 300, log, cerr_text);
  if (code != 0) {
    err = "clang exited " + std::to_string(code);
    if (!log.empty()) err += ": " + log.substr(0, 1200);
    return false;
  }
  std::vector<unsigned char> head;
  if (!read_bytes(bundle_path, head)) {
    err = "compiler produced no output";
    return false;
  }
  // clang emits a clang-offload-bundle even for --cuda-device-only; the code
  // object is one member of it.
  if (head.size() >= 4 && std::memcmp(head.data(), "CCOB", 4) == 0) {
    if (tc.bundler.empty()) {
      err = "clang produced an offload bundle but clang-offload-bundler is missing";
      return false;
    }
    std::string listing, lerr;
    std::vector<std::string> list_argv = {tc.bundler, "--list", "--type=o",
                                          "--input=" + bundle_path};
    if (run_capture(list_argv, 120, listing, lerr) != 0) {
      err = "clang-offload-bundler --list failed: " + listing.substr(0, 400);
      return false;
    }
    std::string target;
    size_t start = 0;
    while (start < listing.size()) {
      const size_t nl = listing.find('\n', start);
      std::string line = listing.substr(start, nl == std::string::npos
                                                   ? std::string::npos
                                                   : nl - start);
      if (line.find("amdgcn") != std::string::npos) {
        target = line;
        break;
      }
      if (nl == std::string::npos) break;
      start = nl + 1;
    }
    if (target.empty()) {
      err = "offload bundle has no amdgcn member for " + tc.arch;
      return false;
    }
    std::vector<std::string> unbundle = {tc.bundler, "--unbundle", "--type=o",
                                         "--targets=" + target,
                                         "--input=" + bundle_path,
                                         "--output=" + code_object};
    std::string ulog, uerr;
    if (run_capture(unbundle, 120, ulog, uerr) != 0) {
      err = "clang-offload-bundler --unbundle failed: " + ulog.substr(0, 400);
      return false;
    }
    std::filesystem::remove(bundle_path);
  } else {
    std::error_code ec;
    std::filesystem::rename(bundle_path, code_object, ec);
    if (ec) {
      err = "cannot move the code object into place: " + ec.message();
      return false;
    }
  }
  if (!file_exists(code_object)) {
    err = "no code object at " + code_object;
    return false;
  }
  return true;
}

namespace {

// Resolve a contract entry against the symbols in a code object. clang mangles a
// plain __global__ definition, so the tail match is what makes an ordinary HIP
// kernel name work.
bool find_symbol(const std::vector<KernelResources> &kernels,
                 const std::string &entry, KernelResources &matched,
                 std::string &symbol) {
  for (const KernelResources &k : kernels) {
    if (k.name == entry) {
      matched = k;
      symbol = k.name;
      return true;
    }
  }
  for (const KernelResources &k : kernels) {
    if (symbol_matches_entry(k.name, entry)) {
      matched = k;
      symbol = k.name;
      return true;
    }
  }
  return false;
}

}  // namespace

struct RocmRunner::Impl {
  HipApi api;
  RocmToolchain tc;
  hipModule_t module = nullptr;
  hipFunction_t function = nullptr;
  hipStream_t stream = nullptr;
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  std::vector<void *> a;
  std::vector<void *> b;
  std::vector<void *> out;
  long long cap_a = 0;
  long long cap_b = 0;
  long long cap_out = 0;
  std::string work_dir;
  double last_ms = 0.0;
  double per_launch_ms = 0.0;  // running estimate, drives the batch size
  int batch = 0;
  int watchdog_ms = 20000;
  int settle_ms = int(kSettleMs);

  // Poll the stream until it is empty, or until the deadline. hipErrorNotReady
  // is the only answer that means "not yet"; every other code is a fault.
  bool wait_for_stream(int timeout_ms, std::string &err);
  bool settle_stream(double timeout_ms);
  // A launch or poll failed: drain within a deadline, and when that fails mark
  // the process to leave without destructors. Always returns false.
  bool fail_stream(std::string &err);

  void release_buffers() {
    if (!api.lib) return;
    for (void *p : a) if (p) api.free_(p);
    for (void *p : b) if (p) api.free_(p);
    for (void *p : out) if (p) api.free_(p);
    a.clear();
    b.clear();
    out.clear();
  }
  ~Impl() {
    // Never touch the device after work that may still be in flight: freeing,
    // unloading or destroying here would pull memory out from under a kernel.
    // main() leaves with _exit in that case, so this normally does not run.
    if (g_abandoned) return;
    release_buffers();
    if (api.lib) {
      if (start) api.event_destroy(start);
      if (stop) api.event_destroy(stop);
      if (stream) api.stream_destroy(stream);
      if (module) api.module_unload(module);
    }
    if (!work_dir.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(work_dir, ec);
    }
  }
};

bool RocmRunner::Impl::wait_for_stream(int timeout_ms, std::string &err) {
  const double deadline = now_ms() + double(timeout_ms);
  for (;;) {
    const hipError_t q = api.stream_query(stream);
    if (q == 0) return true;
    if (q != kNotReady) {
      err = "stream query: " + api.why(q);
      return false;
    }
    if (now_ms() >= deadline) {
      err = "watchdog: the kernel did not finish within " +
            std::to_string(timeout_ms) + " ms";
      return false;
    }
    sleep_us(50);
  }
}

bool RocmRunner::Impl::settle_stream(double timeout_ms) {
  std::string ignored;
  return wait_for_stream(int(timeout_ms), ignored);
}

bool RocmRunner::Impl::fail_stream(std::string &err) {
  if (settle_stream(double(settle_ms))) return false;
  g_abandoned = true;
  err += "; the device did not recover, so nothing is freed and the process "
         "leaves without running destructors";
  return false;
}

bool rocm_device_abandoned() { return g_abandoned; }

std::string rocm_gpu_lock_path() { return gpu_lock_path(); }

RocmHipConstants rocm_hip_constants() {
  RocmHipConstants c;
  c.not_ready = kNotReady;
  c.attr_max_threads_per_group = kAttrMaxThreadsPerBlock;
  c.attr_cu_count = kAttrMultiprocessorCount;
  c.attr_max_shared_per_group = kAttrMaxSharedMemoryPerBlock;
  c.attr_wave_size = kAttrWarpSize;
  return c;
}

RocmRunner::RocmRunner() : impl_(new Impl()) {}

RocmRunner::~RocmRunner() {
  delete impl_;
  impl_ = nullptr;
}

void RocmRunner::set_watchdog_ms(int ms) {
  impl_->watchdog_ms = ms > 0 ? ms : 0;
  info_.watchdog_ms = impl_->watchdog_ms;
}

// The runtime library is optional at this point: when no toolchain is found the
// loader still tries the system search path, so a plain ROCm install works with
// no configuration.
bool open_runtime(HipApi &api, std::string &lib, std::string &err) {
  // A named runtime is used as given: discovery can cost a Nix evaluation, and
  // nothing about loading a library needs the compiler that builds kernels.
  if (const char *named = std::getenv("VEIN_HIP_RUNTIME")) {
    if (*named) return api.load(named, err);
  }
  RocmToolchain tc;
  std::string find_err;
  if (rocm_find_toolchain(tc, find_err)) lib = tc.lib;
  return api.load(lib, err);
}

bool rocm_available() {
  // hipInit is a device command, so it is taken under the lock like every other
  // one: the lock must be held before the runtime is entered at all.
  std::string err;
  if (!rocm_gpu_lock(err)) return false;
  HipApi api;
  std::string lib;
  if (!open_runtime(api, lib, err)) return false;
  if (api.init(0) != 0) return false;
  int count = 0;
  if (api.device_count(&count) != 0 || count < 1) return false;
  return true;
}

std::string rocm_device_name() {
  std::string err;
  if (!rocm_gpu_lock(err)) return std::string();
  HipApi api;
  std::string lib;
  if (!open_runtime(api, lib, err)) return std::string();
  if (api.init(0) != 0) return std::string();
  char name[256] = {0};
  if (api.device_name(name, int(sizeof(name)), 0) != 0) return std::string();
  return std::string(name);
}

int rocm_subnormal_probe(std::string &detail) {
  // The fixed launch signature. b is unused here but must be present: the
  // harness always passes a device pointer in its slot.
  static const char *kProbe =
      "__global__ void k_denorm_probe(const float *a, const float *b, float *out,\n"
      "                             vein_dims d) {\n"
      "  (void)b;\n"
      "  const int idx = int(blockIdx.x * blockDim.x + threadIdx.x);\n"
      "  if (idx == 0) out[0] = a[0] * 2.0f;\n"
      "}\n";
  RocmRunner runner;
  std::string err;
  if (!runner.prepare(kProbe, "k_denorm_probe", 1, false, err) ||
      !runner.configure(1, 4, 4, 4, err)) {
    detail = err;
    return -1;
  }
  uint32_t bits = 1;  // smallest positive denormal
  float denormal = 0.0f;
  std::memcpy(&denormal, &bits, sizeof(bits));
  const float zero = 0.0f;
  if (!runner.upload(0, &denormal, 4, &zero, 4, err) ||
      !runner.dispatch(0, 1, 1, 0, 0.0f, 1, 1, err)) {
    detail = err;
    return -1;
  }
  float got = -1.0f;  // distinct from every possible result of the probe
  if (!runner.download(0, &got, 4, err)) {
    detail = err;
    return -1;
  }
  detail.clear();
  return got != 0.0f ? 1 : 0;
}

bool rocm_subnormals_preserved() {
  std::string detail;
  return rocm_subnormal_probe(detail) == 1;
}

bool RocmRunner::prepare(const std::string &source, const std::string &entry,
                         int threads_per_group, bool fast_math,
                         std::string &err) {
  if (g_abandoned) {
    err = "the device is unusable after a kernel that never finished";
    harness_fault_ = true;
    return false;
  }
  info_ = RocmKernelInfo{};
  info_.entry = entry;
  harness_fault_ = false;
  timed_out_ = false;
  impl_->batch = 0;
  impl_->per_launch_ms = 0.0;
  impl_->watchdog_ms = impl_->watchdog_ms ? impl_->watchdog_ms : 20000;
  if (!rocm_find_toolchain(impl_->tc, err)) {
    harness_fault_ = true;
    info_.error = err;
    return false;
  }
  info_.toolchain = impl_->tc.clang;
  info_.arch = impl_->tc.arch;
  const char *tmp = std::getenv("TMPDIR");
  std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/vein-rocm.XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  if (!mkdtemp(buf.data())) {
    err = "cannot create a work directory for the ROCm build";
    harness_fault_ = true;
    info_.error = err;
    return false;
  }
  if (!impl_->work_dir.empty()) {
    std::error_code ec;
    std::filesystem::remove_all(impl_->work_dir, ec);
  }
  impl_->work_dir = std::string(buf.data());

  std::string log;
  if (!rocm_compile(impl_->tc, std::string(rocm_prelude()) + source, fast_math,
                    impl_->work_dir, info_.code_object, log, err)) {
    info_.compile_log = log;
    info_.error = err;
    return false;
  }
  info_.compile_log = log;

  std::vector<KernelResources> kernels;
  std::string meta_err;
  if (!parse_hsaco_metadata(info_.code_object, kernels, meta_err)) {
    // The object came from our own compiler, so an unreadable note is ours.
    harness_fault_ = true;
    err = meta_err;
    info_.error = err;
    return false;
  }
  if (!find_symbol(kernels, entry, info_.resources, info_.symbol)) {
    std::string names;
    for (const KernelResources &k : kernels) names += " " + k.name;
    err = "no kernel '" + entry + "' in the code object:" + names;
    info_.error = err;
    return false;
  }
  info_.resources_known = true;

  // Refuse a kernel whose argument list does not match the launch ABI before
  // the module is loaded: the wrong list would put a null in a buffer slot.
  std::string sig_why;
  if (!rocm_check_launch_signature(info_.resources, sig_why)) {
    err = sig_why;
    info_.error = err;
    return false;
  }
  info_.signature_ok = true;

  // From here the runtime is touched, so hold the machine-wide GPU lock.
  if (!rocm_gpu_lock(err)) {
    harness_fault_ = true;
    info_.error = err;
    return false;
  }

  if (!impl_->api.load(impl_->tc.lib, err)) {
    harness_fault_ = true;
    info_.error = err;
    return false;
  }
  const hipError_t init_code = impl_->api.init(0);
  if (init_code != 0) {
    err = "hipInit: " + impl_->api.why(init_code);
    harness_fault_ = true;
    info_.error = err;
    return false;
  }
  int count = 0;
  if (impl_->api.device_count(&count) != 0 || count < 1) {
    err = "no ROCm device available";
    harness_fault_ = true;
    info_.error = err;
    return false;
  }
  char name[256] = {0};
  if (impl_->api.device_name(name, int(sizeof(name)), 0) == 0) {
    info_.device_name = std::string(name);
  }
  auto attr = [&](int which) {
    int v = 0;
    return impl_->api.device_attr(&v, which, 0) == 0 ? v : 0;
  };
  info_.max_threads_per_group = attr(kAttrMaxThreadsPerBlock);
  info_.wave_size = attr(kAttrWarpSize);
  info_.static_group_bytes = attr(kAttrMaxSharedMemoryPerBlock);
  info_.cu_count = attr(kAttrMultiprocessorCount);

  std::vector<unsigned char> object;
  if (!read_bytes(info_.code_object, object)) {
    err = "cannot read " + info_.code_object;
    harness_fault_ = true;
    info_.error = err;
    return false;
  }
  const hipError_t load_code = impl_->api.module_load(&impl_->module, object.data());
  if (load_code != 0) {
    err = "hipModuleLoadData: " + impl_->api.why(load_code);
    info_.error = err;
    return false;
  }
  const hipError_t fn_code =
      impl_->api.module_function(&impl_->function, impl_->module, info_.symbol.c_str());
  if (fn_code != 0) {
    err = "hipModuleGetFunction('" + info_.symbol + "'): " + impl_->api.why(fn_code);
    info_.error = err;
    return false;
  }
  if (impl_->api.stream_create(&impl_->stream) != 0) {
    err = "cannot create a HIP stream";
    harness_fault_ = true;
    info_.error = err;
    return false;
  }
  if (impl_->api.event_create(&impl_->start) != 0 ||
      impl_->api.event_create(&impl_->stop) != 0) {
    err = "cannot create HIP events for device timing";
    harness_fault_ = true;
    info_.error = err;
    return false;
  }
  int tpg = threads_per_group > 0 ? threads_per_group : 256;
  if (info_.max_threads_per_group > 0 && tpg > info_.max_threads_per_group) {
    tpg = info_.max_threads_per_group;
  }
  info_.group_capacity = tpg;
  info_.watchdog_ms = impl_->watchdog_ms;
  info_.ok = true;
  return true;
}

bool RocmRunner::configure(int slots, long long a_bytes, long long b_bytes,
                           long long out_bytes, std::string &err) {
  if (g_abandoned) {
    err = "the device is unusable after a kernel that never finished";
    return false;
  }
  if (!impl_->api.lib || !impl_->module) {
    err = "ROCm runner not prepared";
    return false;
  }
  if (slots < 1) slots = 1;
  impl_->release_buffers();
  impl_->a.assign(size_t(slots), nullptr);
  impl_->b.assign(size_t(slots), nullptr);
  impl_->out.assign(size_t(slots), nullptr);
  auto alloc = [&](void **dst, long long bytes) {
    // Never zero bytes and never null: an empty payload still gets real memory.
    const long long want = std::max<long long>(bytes, kMinArenaBytes);
    return impl_->api.malloc_(dst, size_t(want)) == 0;
  };
  // The output arena keeps guard slack so the verifier can plant a sentinel tail
  // past the payload and catch a write beyond it.
  const long long out_arena =
      std::max<long long>(out_bytes + 4096, kMinArenaBytes);
  for (int s = 0; s < slots; ++s) {
    if (!alloc(&impl_->a[size_t(s)], a_bytes) ||
        !alloc(&impl_->b[size_t(s)], b_bytes) ||
        !alloc(&impl_->out[size_t(s)], out_arena)) {
      err = "cannot allocate " + std::to_string(a_bytes + b_bytes + out_bytes) +
            " bytes of device memory";
      impl_->release_buffers();
      return false;
    }
  }
  impl_->cap_a = a_bytes;
  impl_->cap_b = b_bytes;
  impl_->cap_out = out_bytes;
  return true;
}

bool RocmRunner::upload(int slot, const float *a, long long a_bytes,
                        const float *b, long long b_bytes, std::string &err) {
  if (g_abandoned) {
    err = "the device is unusable after a kernel that never finished";
    return false;
  }
  const size_t idx = size_t(slot);
  if (idx >= impl_->out.size()) {
    err = "slot out of range";
    return false;
  }
  if (a && a_bytes > 0) {
    if (a_bytes > impl_->cap_a) {
      err = "input larger than the configured arena";
      return false;
    }
    const hipError_t code = impl_->api.memcpy_(impl_->a[idx], a, size_t(a_bytes),
                                              kMemcpyHostToDevice);
    if (code != 0) {
      err = "upload A: " + impl_->api.why(code);
      return false;
    }
  }
  if (b && b_bytes > 0) {
    if (b_bytes > impl_->cap_b) {
      err = "weights larger than the configured arena";
      return false;
    }
    const hipError_t code = impl_->api.memcpy_(impl_->b[idx], b, size_t(b_bytes),
                                              kMemcpyHostToDevice);
    if (code != 0) {
      err = "upload B: " + impl_->api.why(code);
      return false;
    }
  }
  return true;
}

bool RocmRunner::dispatch(int slot, int m, int n, int k, float eps, int out_elems,
                          int elements_per_thread, std::string &err) {
  timed_out_ = false;
  const size_t idx = size_t(slot);
  if (!impl_->function || idx >= impl_->out.size()) {
    err = "ROCm runner not configured";
    return false;
  }
  if (g_abandoned) {
    err = "the device is unusable after a kernel that never finished";
    timed_out_ = true;
    return false;
  }
  Dims dims = {m, n, k, eps};
  void *a = impl_->a[idx];
  void *b = impl_->b[idx];
  void *out = impl_->out[idx];
  // configure() guarantees one allocation per slot; a null here would hand the
  // kernel address 0, which is what froze this machine.
  if (!a || !b || !out) {
    err = "arena buffer missing: the runner would launch with a null pointer";
    harness_fault_ = true;
    return false;
  }
  void *args[] = {&a, &b, &out, &dims};
  const int ept = elements_per_thread > 0 ? elements_per_thread : 1;
  const long long threads_needed = (static_cast<long long>(out_elems) + ept - 1) / ept;
  const unsigned block = unsigned(info_.group_capacity);
  unsigned grid = 0;
  if (threads_needed > 0 && block > 0) {
    grid = unsigned((threads_needed + block - 1) / block);
  }
  if (grid == 0) grid = 1;

  auto enqueue = [&]() {
    return impl_->api.launch(impl_->function, grid, 1, 1, block, 1, 1, 0,
                              impl_->stream, args, nullptr);
  };

  // One warm-up launch, polled with the same deadline as a measured sample.
  // hipStreamSynchronize cannot be given a deadline, so a kernel that never
  // finishes must not be waited on there: that is exactly the hang the watchdog
  // exists to catch, and the first launch was the case it missed.
  if (impl_->per_launch_ms <= 0.0) {
    const hipError_t warm = enqueue();
    if (warm != 0) {
      // Nothing was accepted, so nothing is in flight and the caller may free.
      err = "launch: " + impl_->api.why(warm);
      return false;
    }
    std::string why;
    if (!impl_->wait_for_stream(impl_->watchdog_ms, why)) {
      timed_out_ = why.rfind("watchdog:", 0) == 0;
      err = why;
      return impl_->fail_stream(err);
    }
  }

  // Batch small kernels: one event pair around N launches divides the ~1 us
  // timer quantum by N. Larger kernels run once.
  int batch = 1;
  if (impl_->per_launch_ms > 0.0 && impl_->per_launch_ms < kTimerFloorMs) {
    const double want = kBatchTargetMs / impl_->per_launch_ms;
    batch = int(std::min<double>(kMaxBatch, std::max<double>(1.0, want)));
  }
  impl_->api.event_record(impl_->start, impl_->stream);
  for (int i = 0; i < batch; ++i) {
    const hipError_t code = enqueue();
    if (code != 0) {
      // Earlier launches of this batch may still be running.
      err = "launch: " + impl_->api.why(code);
      return impl_->fail_stream(err);
    }
  }
  impl_->api.event_record(impl_->stop, impl_->stream);

  // Watchdog: poll instead of blocking in event synchronisation, so a kernel
  // that never finishes is a timeout instead of a hung verifier.
  std::string why;
  if (!impl_->wait_for_stream(impl_->watchdog_ms, why)) {
    timed_out_ = why.rfind("watchdog:", 0) == 0;
    err = why;
    return impl_->fail_stream(err);
  }
  const hipError_t sync = impl_->api.event_sync(impl_->stop);
  if (sync != 0) {
    err = "hipEventSynchronize: " + impl_->api.why(sync);
    return impl_->fail_stream(err);
  }
  float total_ms = 0.0f;
  const hipError_t code =
      impl_->api.event_elapsed(&total_ms, impl_->start, impl_->stop);
  if (code != 0) {
    err = "hipEventElapsedTime: " + impl_->api.why(code);
    return impl_->fail_stream(err);
  }
  impl_->last_ms = double(total_ms) / double(batch);
  if (impl_->last_ms > 0.0) impl_->per_launch_ms = impl_->last_ms;
  impl_->batch = batch;
  return true;
}

bool RocmRunner::write_out(int slot, long long offset, const void *src,
                           long long bytes, std::string &err) {
  if (g_abandoned) {
    err = "the device is unusable after a kernel that never finished";
    return false;
  }
  const size_t idx = size_t(slot);
  if (idx >= impl_->out.size()) {
    err = "slot out of range";
    return false;
  }
  if (bytes <= 0) return true;
  if (offset < 0 || offset + bytes > impl_->cap_out + 4096) {
    err = "write outside the output arena";
    return false;
  }
  const hipError_t code = impl_->api.memcpy_(
      static_cast<unsigned char *>(impl_->out[idx]) + offset, src, size_t(bytes),
      kMemcpyHostToDevice);
  if (code != 0) {
    err = "write_out: " + impl_->api.why(code);
    return false;
  }
  return true;
}

bool RocmRunner::read_back(int slot, int which, long long offset, void *dst,
                           long long bytes, std::string &err) {
  if (g_abandoned) {
    err = "the device is unusable after a kernel that never finished";
    return false;
  }
  const size_t idx = size_t(slot);
  const std::vector<void *> *arena =
      which == 0 ? &impl_->a : (which == 1 ? &impl_->b : &impl_->out);
  const long long cap =
      which == 0 ? impl_->cap_a : (which == 1 ? impl_->cap_b : impl_->cap_out);
  if (idx >= arena->size()) {
    err = "slot out of range";
    return false;
  }
  if (bytes <= 0) return true;
  if (offset < 0 || offset + bytes > cap + (which == 2 ? 4096 : 0)) {
    err = "read outside the arena";
    return false;
  }
  if ((*arena)[idx] == nullptr) {
    err = "arena buffer is missing";
    return false;
  }
  const hipError_t code = impl_->api.memcpy_(
      dst, static_cast<const unsigned char *>((*arena)[idx]) + offset,
      size_t(bytes), kMemcpyDeviceToHost);
  if (code != 0) {
    err = "read_back: " + impl_->api.why(code);
    return false;
  }
  return true;
}

bool RocmRunner::download(int slot, float *out, long long out_bytes,
                          std::string &err) {
  return read_back(slot, 2, 0, out, out_bytes, err);
}

double RocmRunner::last_gpu_ms() const { return impl_ ? impl_->last_ms : 0.0; }

int RocmRunner::launches_per_sample() const { return impl_ ? impl_->batch : 1; }

}  // namespace vharness
