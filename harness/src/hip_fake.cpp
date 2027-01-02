// A test-only stand-in for libamdhip64.so.
//
// run_tests.py builds this into a temporary libamdhip64.so and points the
// verifier at it with VEIN_HIP_RUNTIME, so the ROCm runner can be tested end to
// end without a GPU: no code here talks to a device. It does four things:
//
//   * answers stream queries with hipErrorNotReady a scripted number of times,
//     or for ever, so completion and hangs are both reproducible;
//   * fails a named call on request, to exercise the error paths;
//   * computes a small f32 GEMM on the CPU for the entry points it knows, so a
//     correct kernel really passes verify and bench;
//   * aborts on a protocol violation: a null or unknown buffer, or any free,
//     unload or destroy while a launch is still in flight.
//
// Control is through the environment, all read on the first HIP call:
//   VEIN_FAKE_HIP_MODE=device|no-device|init-fail   (default device)
//   VEIN_FAKE_HIP_NOTREADY=N        queries answered not-ready (default 1)
//   VEIN_FAKE_HIP_NOTREADY_FOREVER=1  never finish
//   VEIN_FAKE_HIP_HANG_AFTER=N      the (N+1)-th launch never finishes
//   VEIN_FAKE_HIP_NOTREADY_CODE=C   the code used for not-ready (default 600)
//   VEIN_FAKE_HIP_FAIL=CALL         fail this call (launch, query, memcpy,
//                                   malloc, module_load, event_elapsed,
//                                   stream_create, init)
//   VEIN_FAKE_HIP_FAIL_AFTER=N      let N calls succeed first (default 0)
//   VEIN_FAKE_HIP_LOG=PATH          append one line per call
//   VEIN_GPU_LOCK=FILE              the lock hipInit must find already held
//                                   (default /tmp/vein-gpu.lock)

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

typedef int hipError_t;

namespace {

const char *kLockDefault = "/tmp/vein-gpu.lock";
const size_t kMaxBuffers = 4096;

struct Buffer {
  void *ptr = nullptr;
  size_t bytes = 0;
};

struct Script {
  bool loaded = false;
  int mode = 0;  // 0 device, 1 no-device, 2 init-fail
  long notready = 1;
  bool notready_forever = false;
  long hang_after = -1;
  // When set, the scripted behaviour only applies while the resolved entry name
  // contains this string, so a probe kernel can succeed while a candidate hangs.
  const char *scope = "";
  int notready_code = 600;
  const char *fail_call = "";
  long fail_after = 0;
  bool log_ready = false;
  FILE *log = nullptr;
  const char *lock_path = kLockDefault;
};

struct State {
  bool in_flight = false;
  bool stuck = false;
  long launches = 0;
  bool kernel_ran = false;
  Buffer buffers[kMaxBuffers];
  long notready_left = 0;
  double event_start = 0.0;
  double event_stop = 0.0;
  int event_a = 0;
  int event_b = 0;
  int module_token = 0;
  int function_token = 0;
  int stream_token = 0;
  char entry[256] = {0};
  const float *a = nullptr;
  const float *b = nullptr;
  float *out = nullptr;
  int m = 0, n = 0, k = 0;
  float eps = 0.0f;
  // per-call counters, keyed by name
  struct Counter { const char *name; long count; };
  Counter counters[24] = {};
  int counter_count = 0;
};

Script g_script;
State g_state;

double now_ms() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return double(ts.tv_sec) * 1000.0 + double(ts.tv_nsec) / 1e6;
}

void note(const char *fmt, ...) {
  if (!g_script.log) return;
  va_list ap;
  va_start(ap, fmt);
  std::vfprintf(g_script.log, fmt, ap);
  va_end(ap);
  std::fputc(10, g_script.log);
  std::fflush(g_script.log);
}

// A protocol violation by the verifier. Loud on purpose: the test that provoked
// it is meant to fail, with the reason in the log.
void violation(const char *what) {
  note("VIOLATION %s", what);
  std::fflush(stderr);
  std::fprintf(stderr, "fake-hip: VIOLATION %s\n", what);
  std::fflush(stderr);
  std::abort();
}

long bump(const char *name) {
  for (int i = 0; i < g_state.counter_count; ++i) {
    if (std::strcmp(g_state.counters[i].name, name) == 0) {
      return ++g_state.counters[i].count;
    }
  }
  if (g_state.counter_count < 24) {
    g_state.counters[g_state.counter_count].name = name;
    g_state.counters[g_state.counter_count].count = 1;
    ++g_state.counter_count;
  }
  return 1;
}

bool scoped();

// True when this call is the one the script wants to fail, counting from the
// first call of that name.
bool should_fail(const char *name) {
  // Counted per scoped entry only, so a threshold means the Nth call of that
  // kernel rather than of every kernel in the process.
  if (!scoped()) return false;
  if (std::strcmp(g_script.fail_call, name) != 0) return false;
  const long n = bump(name);
  return n > g_script.fail_after;
}

// True when the scripted behaviour applies to the kernel in hand.
bool scoped() {
  if (g_script.scope[0] == 0) return true;
  return std::strstr(g_state.entry, g_script.scope) != nullptr;
}

void load_script() {
  if (g_script.loaded) return;
  g_script.loaded = true;
  if (const char *mode = std::getenv("VEIN_FAKE_HIP_MODE")) {
    if (std::strcmp(mode, "no-device") == 0) g_script.mode = 1;
    else if (std::strcmp(mode, "init-fail") == 0) g_script.mode = 2;
  }
  if (const char *v = std::getenv("VEIN_FAKE_HIP_NOTREADY")) {
    g_script.notready = std::atol(v);
  }
  if (const char *v = std::getenv("VEIN_FAKE_HIP_NOTREADY_CODE")) {
    g_script.notready_code = int(std::atol(v));
  }
  if (const char *v = std::getenv("VEIN_FAKE_HIP_NOTREADY_FOREVER")) {
    g_script.notready_forever = std::atol(v) != 0;
  }
  if (const char *v = std::getenv("VEIN_FAKE_HIP_HANG_AFTER")) {
    g_script.hang_after = std::atol(v);
  }
  if (const char *v = std::getenv("VEIN_FAKE_HIP_FAIL")) g_script.fail_call = v;
  if (const char *v = std::getenv("VEIN_FAKE_HIP_SCOPE")) g_script.scope = v;
  if (const char *v = std::getenv("VEIN_FAKE_HIP_FAIL_AFTER")) {
    g_script.fail_after = std::atol(v);
  }
  if (const char *v = std::getenv("VEIN_GPU_LOCK")) {
    if (*v) g_script.lock_path = v;
  }
  if (const char *path = std::getenv("VEIN_FAKE_HIP_LOG")) {
    if (*path) {
      g_script.log = std::fopen(path, "a");
      g_script.log_ready = g_script.log != nullptr;
    }
  }
  g_state.notready_left = g_script.notready;
}

// The exact base pointer, which is what a free must name.
Buffer *find_exact(void *ptr) {
  if (ptr == nullptr) return nullptr;
  for (size_t i = 0; i < kMaxBuffers; ++i) {
    if (g_state.buffers[i].ptr == ptr) return &g_state.buffers[i];
  }
  return nullptr;
}

// Any address inside a live buffer. Copies and launches take interior pointers:
// the harness writes the guard tail at an offset, which the real runtime also
// accepts.
Buffer *find_containing(void *ptr) {
  if (ptr == nullptr) return nullptr;
  const char *p = static_cast<const char *>(ptr);
  for (size_t i = 0; i < kMaxBuffers; ++i) {
    Buffer &b = g_state.buffers[i];
    if (b.ptr == nullptr) continue;
    const char *base = static_cast<const char *>(b.ptr);
    if (p >= base && p < base + b.bytes) return &b;
  }
  return nullptr;
}

Buffer *take_slot() {
  for (size_t i = 0; i < kMaxBuffers; ++i) {
    if (g_state.buffers[i].ptr == nullptr) return &g_state.buffers[i];
  }
  violation("more buffers than the fake can track");
  return nullptr;
}

void require_device_buffer(void *ptr, const char *what) {
  if (ptr == nullptr) violation(what);
  if (find_containing(ptr) == nullptr) violation(what);
}

// An access of `bytes` starting at `ptr` must stay inside one live buffer.
void require_access(void *ptr, size_t bytes, const char *what) {
  Buffer *b = find_containing(ptr);
  if (!b) violation(what);
  const size_t offset = size_t(static_cast<char *>(ptr) - static_cast<char *>(b->ptr));
  if (offset + bytes > b->bytes) violation("access past the end of a device buffer");
}

// The CPU emulation of the kernels the harness launches. Anything else writes
// nothing, which the harness reports as unwritten output.
void run_kernel() {
  g_state.kernel_ran = true;
  note("compute entry=%s", g_state.entry);
  Buffer *out = find_containing(g_state.out);
  const size_t out_cap = out ? out->bytes / sizeof(float) : 0;
  const size_t elems = size_t(g_state.m) * size_t(g_state.n);
  if (std::strstr(g_state.entry, "k_gemm") != nullptr) {
    Buffer *a = find_containing((void *)g_state.a);
    Buffer *b = find_containing((void *)g_state.b);
    if (!a || !b) violation("gemm with an unregistered input");
    const size_t a_cap = a->bytes / sizeof(float);
    const size_t b_cap = b->bytes / sizeof(float);
    for (int i = 0; i < g_state.m; ++i) {
      for (int j = 0; j < g_state.n; ++j) {
        const size_t idx = size_t(i) * size_t(g_state.n) + size_t(j);
        if (idx >= out_cap) continue;
        float acc = 0.0f;
        for (int t = 0; t < g_state.k; ++t) {
          const size_t ai = size_t(i) * size_t(g_state.k) + size_t(t);
          const size_t bi = size_t(t) * size_t(g_state.n) + size_t(j);
          if (ai >= a_cap || bi >= b_cap) continue;
          acc += g_state.a[ai] * g_state.b[bi];
        }
        g_state.out[idx] = acc;
      }
    }
    return;
  }
  if (std::strstr(g_state.entry, "k_denorm_probe") != nullptr) {
    if (out_cap >= 1) g_state.out[0] = g_state.a[0] * 2.0f;
    return;
  }
  if (std::strstr(g_state.entry, "k_timer_probe") != nullptr) {
    const float v = g_state.a[0] + g_state.b[0];
    for (size_t i = 0; i < elems && i < out_cap; ++i) g_state.out[i] = v;
    return;
  }
}

void finish_work() {
  if (!g_state.in_flight) return;
  run_kernel();
  g_state.in_flight = false;
}

bool lock_is_held() {
  const int fd = ::open(g_script.lock_path, O_RDWR);
  if (fd < 0) return false;
  // The verifier holds an exclusive lock on another descriptor, so taking it
  // here can only succeed when nobody holds it.
  const bool held = ::flock(fd, LOCK_EX | LOCK_NB) != 0;
  ::close(fd);
  return held;
}

}  // namespace

extern "C" {

hipError_t hipInit(unsigned flags) {
  (void)flags;
  load_script();
  note("init");
  if (!lock_is_held()) {
    violation("hipInit without holding the GPU lock");
  }
  if (g_script.mode == 2 || should_fail("init")) return 2;
  return 0;
}

hipError_t hipGetDeviceCount(int *count) {
  load_script();
  note("device_count");
  if (!count) violation("hipGetDeviceCount with a null output");
  *count = g_script.mode == 1 ? 0 : 1;
  return 0;
}

hipError_t hipDeviceGetName(char *name, int len, int device) {
  load_script();
  note("device_name device=%d", device);
  if (!name || len <= 0) violation("hipDeviceGetName with a null buffer");
  std::snprintf(name, size_t(len), "Fake HIP device");
  return 0;
}

hipError_t hipDeviceGetAttribute(int *value, int attr, int device) {
  load_script();
  note("device_attribute attr=%d device=%d", attr, device);
  if (!value) violation("hipDeviceGetAttribute with a null output");
  switch (attr) {
    case 56: *value = 1024; break;   // max threads per block
    case 63: *value = 20; break;     // CUs
    case 74: *value = 65536; break;  // shared memory per block
    case 87: *value = 32; break;     // wavefront size
    default: *value = 0; break;
  }
  return 0;
}

hipError_t hipMalloc(void **ptr, size_t bytes) {
  load_script();
  note("malloc bytes=%zu", bytes);
  if (!ptr) violation("hipMalloc with a null handle");
  if (should_fail("malloc")) return 2;
  void *mem = std::aligned_alloc(256, ((bytes + 255) / 256) * 256);
  if (!mem) return 2;
  std::memset(mem, 0xCD, bytes);
  Buffer *slot = take_slot();
  slot->ptr = mem;
  slot->bytes = bytes;
  *ptr = mem;
  return 0;
}

hipError_t hipFree(void *ptr) {
  load_script();
  note("free %p", ptr);
  if (ptr == nullptr) violation("hipFree(nullptr)");
  Buffer *slot = find_exact(ptr);
  if (!slot) violation("hipFree of an unknown pointer");
  if (g_state.in_flight) violation("free while a launch is in flight");
  slot->ptr = nullptr;
  slot->bytes = 0;
  std::free(ptr);
  return 0;
}

hipError_t hipMemcpy(void *dst, const void *src, size_t bytes, int kind) {
  load_script();
  note("memcpy kind=%d bytes=%zu", kind, bytes);
  if (should_fail("memcpy")) return 2;
  if (kind == 1) {  // host to device
    if (!src) violation("hipMemcpy host-to-device from a null source");
    require_access(dst, bytes, "hipMemcpy into a null or unknown device buffer");
  } else if (kind == 2) {  // device to host
    if (!dst) violation("hipMemcpy device-to-host into a null destination");
    require_access((void *)src, bytes,
                   "hipMemcpy from a null or unknown device buffer");
  } else {
    violation("hipMemcpy with an unexpected kind");
  }
  // Reading or writing a buffer a launch may still be using is the bug this
  // check exists for.
  if (g_state.in_flight) violation("memcpy while a launch is in flight");
  std::memcpy(dst, src, bytes);
  return 0;
}

hipError_t hipStreamCreate(void **stream) {
  load_script();
  note("stream_create");
  if (!stream) violation("hipStreamCreate with a null handle");
  if (should_fail("stream_create")) return 2;
  *stream = &g_state.stream_token;
  return 0;
}

hipError_t hipStreamDestroy(void *stream) {
  load_script();
  note("stream_destroy %p", stream);
  if (stream == nullptr) violation("hipStreamDestroy(nullptr)");
  if (g_state.in_flight) violation("stream destroy while a launch is in flight");
  return 0;
}

hipError_t hipStreamQuery(void *stream) {
  load_script();
  note("query");
  (void)stream;
  if (should_fail("query")) return 2;
  if (!g_state.in_flight) return 0;
  if (g_state.stuck && scoped()) return g_script.notready_code;
  if (g_script.notready_forever && scoped()) return g_script.notready_code;
  if (g_state.notready_left > 0 && scoped()) {
    --g_state.notready_left;
    return g_script.notready_code;
  }
  finish_work();
  return 0;
}

hipError_t hipStreamSynchronize(void *stream) {
  load_script();
  note("stream_sync");
  (void)stream;
  finish_work();
  return 0;
}

hipError_t hipDeviceSynchronize(void) {
  load_script();
  note("device_sync");
  finish_work();
  return 0;
}

hipError_t hipEventCreate(void **event) {
  load_script();
  note("event_create");
  if (!event) violation("hipEventCreate with a null handle");
  *event = (g_state.event_a == 0) ? (void *)&g_state.event_a
                                  : (void *)&g_state.event_b;
  return 0;
}

hipError_t hipEventDestroy(void *event) {
  load_script();
  note("event_destroy %p", event);
  if (event == nullptr) violation("hipEventDestroy(nullptr)");
  if (g_state.in_flight) violation("event destroy while a launch is in flight");
  return 0;
}

hipError_t hipEventRecord(void *event, void *stream) {
  load_script();
  note("event_record %p", event);
  (void)stream;
  if (event == &g_state.event_a) g_state.event_start = now_ms();
  else g_state.event_stop = now_ms();
  return 0;
}

hipError_t hipEventSynchronize(void *event) {
  load_script();
  note("event_sync %p", event);
  return 0;
}

hipError_t hipEventElapsedTime(float *ms, void *start, void *stop) {
  load_script();
  note("event_elapsed");
  if (!ms) violation("hipEventElapsedTime with a null output");
  if (should_fail("event_elapsed")) return 2;
  (void)start;
  (void)stop;
  double elapsed = g_state.event_stop - g_state.event_start;
  if (!(elapsed > 0.0)) elapsed = 0.001;
  *ms = float(elapsed);
  return 0;
}

hipError_t hipModuleLoadData(void **module, const void *image) {
  load_script();
  note("module_load");
  if (!module) violation("hipModuleLoadData with a null handle");
  if (!image) violation("hipModuleLoadData with a null image");
  if (should_fail("module_load")) return 2;
  *module = &g_state.module_token;
  return 0;
}

hipError_t hipModuleUnload(void *module) {
  load_script();
  note("module_unload %p", module);
  if (module == nullptr) violation("hipModuleUnload(nullptr)");
  if (g_state.in_flight) violation("module unload while a launch is in flight");
  g_state.entry[0] = 0;
  return 0;
}

hipError_t hipModuleGetFunction(void **fn, void *module, const char *name) {
  load_script();
  note("get_function %s", name ? name : "(null)");
  if (!fn) violation("hipModuleGetFunction with a null handle");
  if (module == nullptr) violation("hipModuleGetFunction with a null module");
  if (!name) violation("hipModuleGetFunction with a null name");
  std::snprintf(g_state.entry, sizeof(g_state.entry), "%s", name);
  *fn = &g_state.function_token;
  return 0;
}

hipError_t hipModuleLaunchKernel(void *fn, unsigned gx, unsigned gy, unsigned gz,
                                 unsigned bx, unsigned by, unsigned bz,
                                 unsigned shared, void *stream, void **args,
                                 void **extra) {
  load_script();
  note("launch grid=%ux%ux%u block=%ux%ux%u shared=%u", gx, gy, gz, bx, by, bz,
       shared);
  (void)fn;
  (void)extra;
  if (stream == nullptr) violation("launch on a null stream");
  if (!args) violation("launch without an argument list");
  // The one launch ABI: (a, b, out, dims) with each entry pointing at the value.
  void *pa = args[0] ? *(void **)args[0] : nullptr;
  void *pb = args[1] ? *(void **)args[1] : nullptr;
  void *po = args[2] ? *(void **)args[2] : nullptr;
  if (!args[3]) violation("launch without the dims block");
  if (pa == nullptr) violation("launch with a null A buffer");
  if (pb == nullptr) violation("launch with a null B buffer");
  if (po == nullptr) violation("launch with a null output buffer");
  require_device_buffer(pa, "launch with an unknown A buffer");
  require_device_buffer(pb, "launch with an unknown B buffer");
  require_device_buffer(po, "launch with an unknown output buffer");
  const int *dims = (const int *)args[3];
  if (should_fail("launch")) return 2;
  g_state.a = (const float *)pa;
  g_state.b = (const float *)pb;
  g_state.out = (float *)po;
  g_state.m = dims[0];
  g_state.n = dims[1];
  g_state.k = dims[2];
  std::memcpy(&g_state.eps, ((const char *)args[3]) + 12, sizeof(float));
  g_state.in_flight = true;
  if (scoped()) {
    // Counted per scoped entry, so the Nth launch of this kernel is the Nth
    // launch, not the Nth launch in the process.
    ++g_state.launches;
    if (g_script.hang_after >= 0 && g_state.launches > g_script.hang_after) {
      g_state.stuck = true;
      note("hang from launch %ld", g_state.launches);
    }
  }
  return 0;
}

const char *hipGetErrorString(hipError_t code) {
  switch (code) {
    case 0: return "hipSuccess";
    case 1: return "hipErrorInvalidValue";
    case 2: return "hipErrorOutOfMemory";
    case 600: return "hipErrorNotReady";
    default: return "fake hip error";
  }
}

}  // extern "C"
