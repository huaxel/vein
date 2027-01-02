// Runs one generated Blood AMDGCN kernel on the local GPU through HIP's module
// API and dumps its output buffer so tools/blood_fuzz_gpu.py can compare it
// word for word with its Python model. Same ABI and argv as
// tools/spv_kernel_run.c:
//
//   hip_kernel_run MODULE.hsaco ENTRY GRID_X GRID_Y LOCAL_X WORDS IN.bin OUT.bin
//
//   @kernel("ENTRY") pub fn k(a: u64, out: u64, n: i32)
//
// The output payload starts as POISON and every device buffer carries a guard
// band past its payload, so a slot the kernel never writes and a write past the
// end of the output are both visible to the caller.
//
// Exit: 0 the kernel ran and every guard band is intact, 1 a guard band was
// clobbered, 2 usage or I/O or a HIP failure, 3 no usable device.
// Build: hipcc -O2 tools/hip_kernel_run.cpp -o hip_kernel_run
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr std::size_t kGuardWords = 64;
constexpr std::uint32_t kPoison = 0x7fc0deadu;

void Fail(const char* what, hipError_t e = hipSuccess) {
  if (e == hipSuccess) {
    std::fprintf(stderr, "%s\n", what);
  } else {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
  }
  std::exit(2);
}

unsigned long Number(const char* s, unsigned long lo, unsigned long hi, const char* what) {
  char* end = nullptr;
  const unsigned long x = std::strtoul(s, &end, 10);
  if (s[0] == '\0' || end == nullptr || *end != '\0' || x < lo || x > hi) {
    std::fprintf(stderr, "bad %s '%s' (want %lu..%lu)\n", what, s, lo, hi);
    std::exit(2);
  }
  return x;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 9) {
    std::fprintf(stderr,
                 "usage: %s MODULE.hsaco ENTRY GRID_X GRID_Y LOCAL_X WORDS IN.bin OUT.bin\n",
                 argv[0]);
    return 2;
  }
  const char* module = argv[1];
  const char* entry = argv[2];
  const unsigned gx = static_cast<unsigned>(Number(argv[3], 1, 65535, "grid_x"));
  const unsigned gy = static_cast<unsigned>(Number(argv[4], 1, 65535, "grid_y"));
  const unsigned lx = static_cast<unsigned>(Number(argv[5], 1, 1024, "local_x"));
  const std::size_t words = static_cast<std::size_t>(Number(argv[6], 1, 1u << 20, "words"));

  const std::size_t total = words + kGuardWords;
  // The input payload holds the words; the output payload stays poisoned so an
  // unwritten slot is recognisable.
  std::vector<std::uint32_t> in_host(total, kPoison);
  {
    std::FILE* f = std::fopen(argv[7], "rb");
    if (f == nullptr) Fail(argv[7]);
    const std::size_t got = std::fread(in_host.data(), 4, words, f);
    std::fclose(f);
    if (got != words) {
      std::fprintf(stderr, "%s: expected %zu words, read %zu\n", argv[7], words, got);
      return 2;
    }
  }
  std::vector<std::uint32_t> out_host(total, kPoison);

  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::fprintf(stderr, "no HIP device\n");
    return 3;
  }
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, 0) != hipSuccess) Fail("device properties");
  // arch may be spelled differently across HIP releases; either field is fine.
  const char* gcn = prop.gcnArchName[0] != '\0' ? prop.gcnArchName : "unknown";

  hipError_t e = hipInit(0);
  if (e != hipSuccess) Fail("hipInit", e);

  const auto clock_now = [] {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  };
  const double started_module = clock_now();
  hipModule_t mod = nullptr;
  hipFunction_t fn = nullptr;
  e = hipModuleLoad(&mod, module);
  if (e != hipSuccess) Fail(module, e);
  e = hipModuleGetFunction(&fn, mod, entry);
  if (e != hipSuccess) Fail(entry, e);
  const double module_ms = clock_now() - started_module;

  void* da = nullptr;
  void* dout = nullptr;
  e = hipMalloc(&da, total * 4);
  if (e != hipSuccess) Fail("hipMalloc input", e);
  e = hipMalloc(&dout, total * 4);
  if (e != hipSuccess) Fail("hipMalloc output", e);
  e = hipMemcpy(da, in_host.data(), words * 4, hipMemcpyHostToDevice);
  if (e != hipSuccess) Fail("copy input", e);
  e = hipMemcpy(dout, out_host.data(), total * 4, hipMemcpyHostToDevice);
  if (e != hipSuccess) Fail("poison output", e);

  std::uint32_t ab[6] = {0, 0, 0, 0, 0, 0};  // 2 pointers + i32, 8-byte aligned
  std::memcpy(ab + 0, &da, 8);
  std::memcpy(ab + 2, &dout, 8);
  const std::int32_t n = static_cast<std::int32_t>(words);
  std::memcpy(ab + 4, &n, 4);
  std::size_t arg_size = 20;
  void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, ab,
                 HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_size,
                 HIP_LAUNCH_PARAM_END};
  const double started_launch = clock_now();
  e = hipModuleLaunchKernel(fn, gx, gy, 1, lx, 1, 1, 0, nullptr, nullptr, cfg);
  if (e != hipSuccess) Fail("launch", e);
  e = hipDeviceSynchronize();
  if (e != hipSuccess) Fail("sync", e);
  const double dispatch_ms = clock_now() - started_launch;
  e = hipMemcpy(out_host.data(), dout, total * 4, hipMemcpyDeviceToHost);
  if (e != hipSuccess) Fail("copy output", e);

  std::size_t guard = 0;
  for (std::size_t g = words; g < total; g++)
    if (out_host[g] != kPoison) guard++;

  std::FILE* of = std::fopen(argv[8], "wb");
  if (of == nullptr) Fail(argv[8]);
  if (std::fwrite(out_host.data(), 4, words, of) != words) Fail(argv[8]);
  std::fclose(of);

  std::printf("device=\"%s\" arch=%s words=%zu guard=%zu pipeline_ms=%.1f "
              "dispatch_ms=%.1f\n",
              prop.name, gcn, words, guard, module_ms, dispatch_ms);
  (void)hipFree(da);
  (void)hipFree(dout);
  (void)hipModuleUnload(mod);
  return guard ? 1 : 0;
}
