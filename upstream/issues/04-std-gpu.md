# [std] Add std.gpu device primitives and a kernel ABI

**Problem**

Blood has no device-side standard surface. In `vein/blood_gpu/kern/kern.blood`, every GPU primitive
is a hand-declared `extern service GpuDev` with symbol names the Python shim must implement:

- thread/block ids: `tid`, `ntid`, `bid_x`, `bid_y`
- synchronization: `sync` (workgroup barrier)
- launch directive: `launch_bounds(max_threads, min_blocks)`
- global/shared loads and stores: `ld_u32/st_u32/ld_i32/st_i32/ld_f32/st_f32/ld_half_f32`,
  `smem_ld_*/smem_st_*` (scalar and vector)
- math: `fdiv_f32`, `sqrt_f32`, `rsqrt_f32`
- wave ops: `wave_sum_u32`, `wave_readlane_u32`
- matrix: `wmma_step2`, `wmma_step2_i8`
- quantized tiles: `q8_tile`, `q8f16_tile`, `q8q8_tile`, `q4k_tile`, `q4kf16_tile`,
  `q4kf16_tile_h`, `q4kf16_pair_swiglu_h`, `q4kf16_pair_mapped_swiglu_h`, `q5kf16_*`,
  `q6k_*` (many are vein-specific kernels, not std candidates)

The kernel entry itself is also hand-written: `@export` wrappers carry host runtime (TLS arena,
trap-site pointers, `setjmp`), so only internal `blood$kern_kern.k_*` bodies are device-safe and
`retarget_llvm.cpp` appends a launch shim.

**Proposed behavior**

- A `@gpu_kernel` entry attribute (or equivalent) that emits a device entry point with no host
  runtime, plus a way to declare launch bounds and buffer bindings/kernel arguments.
- `std.gpu` (or `std.sys.gpu`) with the portable primitives: `tid`, `ntid`, `bid` (x/y/z),
  `sync`, shared-memory allocation/access, global load/store, wave/subgroup ops, and the
  documented trap/failure contract from issue 02.
- Target-specific intrinsics behind `std.gpu` where needed (AMDGCN `ds_bpermute`, SPIR-V
  `OpGroupNonUniform*`), not raw extern services in user code.
- Keep vein-specific quantized tile kernels out of std; they belong in vein or a package.

**Acceptance**

- A Blood kernel using `std.gpu` (e.g. saxpy + a shared-memory reduction) compiles for AMDGCN and
  SPIR-V without any hand-written shim or extern service.
- `@export` host wrappers remain unchanged for host builds; kernel entries never pull in host
  runtime symbols.
- Docs in `skills/blood/references/language.md` and `docs/guide/` describe the kernel surface.

**Alternatives**

- Keep hand-declared `extern service GpuDev` in user code — every project re-invents the ABI and symbol names.
- Put GPU primitives in `pkg/gpu` — that package is host-side (`Gpu` service, simulator); device primitives need compiler lowering and belong in `std`.

**Likely PR scope**

Syntax/check support for the entry attribute, `std/gpu.blood` (or `std/sys/gpu.blood`),
`compiler/llvm` intrinsic lowering, tests.
