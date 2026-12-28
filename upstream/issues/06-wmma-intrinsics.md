# [std/compiler] WMMA / cooperative-matrix and wave intrinsics

**Problem**

Vein's Q4_K/Q5_K/Q6_K MoE kernels use matrix cores (WMMA) and wave ops, currently through the
hand-written `GpuDev` extern service and shim:

- `wmma_step2`, `wmma_step2_i8` (f16/f32 and int8/int32 matrix steps);
- `wave_sum_u32`, `wave_readlane_u32` (and `any`/`all` ballots from issue 05);
- on Vulkan, LLVM 22's SPIR-V backend has no cooperative-matrix emission, so WMMA on Vulkan needs
  either SPIR-V `OpTypeCooperativeMatrix*` emission or a documented fallback; gfx1151 HSACO works
  today via AMDGCN intrinsics.

**Proposed behavior**

- Portable `std.gpu` wave/subgroup intrinsics (sum, readlane, ballot, shuffle) lowering to
  `llvm.amdgcn.*` on AMDGCN and `OpGroupNonUniform*` on SPIR-V.
- WMMA/cooperative-matrix intrinsics in `std.gpu` (or a `std.gpu.wmma` module) with target
  lowering: AMDGCN `llvm.amdgcn.mfma.*` / `wmma.*`; SPIR-V cooperative matrix where the backend
  supports it, otherwise a documented scalar fallback or fail-closed diagnostic.
- Document supported shapes/types per target (f16/f32, int8/int32).

**Acceptance**

- A small Blood GEMM kernel using `std.gpu` WMMA compiles for gfx1151 and matches a CPU reference
  within the documented tolerance; int8 path matches exactly.
- Wave sum/readlane/ballot compile for both AMDGCN and SPIR-V and match CPU semantics.
- Unsupported WMMA on a target fails with a clear diagnostic, not a crash.

**Alternatives**

- Keep WMMA in the vein shim — works on gfx1151 HSACO but is not reusable and blocks Vulkan.
- Rely on LLVM auto-vectorization to matrix ops — not realistic for quantized MoE tiles.

**Likely PR scope**

`std/gpu` intrinsics, `compiler/llvm` target intrinsic lowering, SPIR-V cooperative-matrix
emission (if feasible) or diagnostic, tests.
