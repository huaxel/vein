# ROCm backend for vein-verify

A `backend: "rocm"` contract is a single HIP kernel source file. The verifier
compiles it to an AMDGPU code object with the ROCm clang it finds at run time,
loads that object through `libamdhip64`, and launches it itself. No code written
by the candidate runs on the host: the only thing that crosses back is the bytes
the kernel wrote into its output buffer.

Machine: gfx1151 (AMD Radeon 8060S Graphics), 20 CUs, wave32, 64 KiB group memory.

## The one launch signature

Every ROCm kernel takes exactly these arguments:

    __global__ void k(const float *a, const float *b, float *out, vein_dims d);

`a` is `[m][k]`, `b` is `[k][n]`, `out` is `[m][n]`, all row-major. One launch
covers `ceil(m*n/elements_per_thread)` threads as `ceil(threads/blockDim.x)`
blocks; index with `blockIdx.x * blockDim.x + threadIdx.x` and bounds-check.
`a` and `b` are read-only, always point at real device memory, and are never
null.

The verifier prepends the HIP include and the `vein_dims` declaration
(`{int m; int n; int k; float eps}`), so a candidate is just the kernel.

Before the module is loaded, the verifier reads the code object's argument
metadata and compares it with that signature: four visible arguments (three
8-byte global buffers and one 16-byte by-value block) at offsets 0, 8, 16, 24.
Hidden `hidden_*` arguments clang appends for the runtime are ignored. A
mismatch is `FAIL_STATIC` and nothing is launched: a kernel built for
`(a, out, d)` would otherwise take the harness output pointer in its B slot.

## Gates

The ROCm path shares `DeviceRunner` with Metal, so the audits are the same code:

| Gate | How |
|---|---|
| Poisoned output | The output arena is filled with the NaN payload before the dispatch; an element the kernel never wrote is `unwritten_output`. |
| 4 KiB guard tail | 4 KiB of `0xA5` sits past the payload in the device arena and is read back; a write past the last element is `guard_band`. |
| Inputs read back | A and B are copied back after the dispatch and compared byte for byte; `input_corruption`. |
| Determinism | Tier 3 runs each shape three times with the same inputs at different host base addresses and compares the bits. |
| Hang watchdog | Every wait, including the very first launch, polls `hipStreamQuery` against a deadline (`--device-timeout`, default 20000 ms) instead of blocking. `hipErrorNotReady` is 600; any other code is a fault. A kernel that never finishes is a `timeout` case. |
| Resource budget | VGPRs, SGPRs, spills, scratch and LDS come from the `.amdgpu.metadata` note of the object the verifier just built. The LDS budget is compared with the kernel group segment; the device maximum shared memory is not a property of the kernel. Occupancy needs a calibrated `device` profile in the contract and is skipped, and reported as skipped, without one. |
| Numerics | The FP64 oracle, the tolerance classes and the adversarial generators are the same as for every other backend. |

## Work that may still be in flight

A failed launch, a failed query or a missed deadline can leave a kernel writing
into memory the harness owns. Freeing, unloading or destroying anything then
pulls the buffer out from under the device, so:

- the error path first tries to drain the stream, with a deadline;
- if the stream does empty, the failure is reported normally and the buffers are
  released;
- if it does not, the runner marks the device unusable, refuses all further
  work, and `main` leaves through `_exit` after writing and flushing the report,
  so no destructor and no HIP atexit handler runs. The diagnostic says so.

## Timing

`BenchArm` is the same interface as the CPU and Metal paths. The numbers come
from `hipEventElapsedTime` around the dispatch; `timing.clock` is
`gpu_timestamp`. The event quantum is about 1 us, so a kernel shorter than 20 us
is launched several times inside one event pair and the reported time is the mean
per launch; `resources.launches_per_sample` states the batch, and `rocm-probe`
measures the quantum against a single launch instead of assuming it.

Paired comparisons use the five-session scheme: five speedups plus one
baseline-vs-itself ratio, and a win must beat both that ratio and the standard
error of its own medians. A session whose medians cannot be pinned down to 1% is
retried.
`FAIL_NOISY` with `correctness: PASS` means the kernel is right but the device was
too noisy to score.

## The GPU lock

Every ROCm device command takes the machine-wide GPU lock itself, before any HIP
call, and holds it for the life of the process. If it is still held after
`VEIN_GPU_LOCK_TIMEOUT_MS` (default 120000) the command fails as a harness
problem. Overlapping workers are what froze this machine once.

Do not wrap a `vein-verify` call in `flock` on the same file: the outer lock and
the internal one are the same file, and the inner acquisition waits for the outer
one until the timeout. `VEIN_GPU_LOCK` moves the lock (the test suite uses a
private file).

## Toolchain and runtime discovery

`rocm_find_toolchain` tries, in order: `VEIN_ROCM_ROOT`, `hipcc` on `PATH`,
`nix build --no-link --print-out-paths` for `rocmPackages.clr` and
`rocmPackages.rocm-device-libs`, and `/opt/rocm`. The clang in the clr prefix
carries both the HIP headers and an amdgcn backend, so `ROCM_PATH` and
`HIP_DEVICE_LIB_PATH` stay consistent. `VEIN_ROCM_ARCH` overrides `gfx1151`.

The runtime library is loaded with `dlopen`, so `harness/build.sh` links no HIP
library and the verifier builds and runs on a host with no ROCm at all.
`VEIN_HIP_RUNTIME` names the library outright and is exclusive: with it set, no
other candidate is tried.

With no device, every ROCm command reports `FAIL_HARNESS` and exits 3 — never a
kernel failure and never a pass.

## Commands

    harness/build.sh
    harness/bin/vein-verify rocm-probe

    harness/bin/vein-verify verify \
      --contract harness/contracts/rocm_gemm_f32.public.json \
      --source   harness/tests/candidates/rocm_gemm_known_good.hip.cpp --bench

    harness/bin/vein-verify bench \
      --contract harness/contracts/rocm_gemm_f32.public.json \
      --source   harness/tests/candidates/rocm_gemm_known_good.hip.cpp --reps 16

## Tests

`python3 harness/tests/run_tests.py` runs every ROCm case against a fake
`libamdhip64` (`harness/src/hip_fake.cpp`, built into the test work directory and
selected with `VEIN_HIP_RUNTIME`). The fake executes no GPU code: it answers
stream queries with `hipErrorNotReady` a scripted number of times, fails a named
call on request, computes a small f32 GEMM on the CPU for the entry points it
knows, and aborts on a protocol violation — a null or unknown buffer, or any
free, unload or destroy while a launch is in flight. So `just check` exercises the
whole runner, including a PASS, without touching a device.

Covered without a device: a correct kernel passes every tier; its registers are
read from the mangled device symbol; a kernel that finishes late passes; a
query answer that is not 600 is a device error; a kernel that never finishes is a
timeout on its first launch and on a later one, promptly, and nothing is freed
while work may be in flight; a failed query or launch after work started is
reported without a protocol breach and frees nothing in flight; no device is a
harness failure; a kernel whose argument list is not the ABI is refused before
loading; the LDS budget is compared with the kernel, not the device; paired
timing reports no win against itself; and the HIP constants the backend runs on
match the HIP header.

The real device is behind `--rocm-device`, which runs the same shape of tests on
the GPU (mutants, timing against wall time, and a known slowdown):

    python3 harness/tests/run_tests.py --rocm-device

The evidence run is opt-in on top of that, because it compiles and verifies
dozens of kernels:

    python3 harness/tests/run_tests.py --rocm-device --rocm-evidence 50 --rocm-evidence-slow 20

It prints one JSON line per arm with the measured speedups, the number of wins
and how many rounds were too noisy to score.

## Test kernels

`harness/tests/candidates/rocm_*` carries the GEMM the path is exercised with: a
correct one, an fp16 accumulator, a skipped edge column, an out-of-bounds write
into the guard tail, a write to `a`, a correct copy that computes every element
twice (a known slowdown), one with three arguments that the signature gate
refuses, and one declaring 16 KiB of group memory for the LDS budget.

## Metal touch points

`metal_backend.mm` is unchanged. `MetalRunner` derives from `DeviceRunner` in
`metal_backend.h`, which adds `override` to the existing methods and supplies the
resource accessors inline; the three Metal-only fields
(`maxTotalThreadsPerThreadgroup`, `staticThreadgroupMemoryLength`,
`threadExecutionWidth`) still come from the compiled pipeline state, and Metal
reports no hang watchdog.

## Limits

- The signature gate bounds what a kernel *declares*. A kernel with the right four
  arguments can still write through a bad pointer it computes itself, and nothing
  in the harness can stop that before it happens: the watchdog notices a dispatch
  that never returns, it does not prevent one. Untrusted kernels belong on a
  machine that can be reset.
- Tier 3 varies the host base addresses. The device arenas are reused across runs,
  so on the GPU the determinism check compares identical device addresses as well
  as identical values: it catches a schedule-dependent reduction, not an
  address-dependent one. The Metal backend has the same gap.
- The fake runtime models the runner's contract, not the hardware. It cannot show
  that a real kernel is correct or that device time agrees with wall time; those
  are the `--rocm-device` cases.
