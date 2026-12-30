# Proposed PR sequence and test plan

Nothing here is opened upstream. PR 1–9 are implemented on the fork branch
`huaxel/blood:feat/cli-cpu-flag` (rebased onto upstream `origin/dev` `e5765061b` at `27cb69e22`, tagged `v0.0.28-gpu.1`);
each PR should remain small, land in
order, and keep host builds unchanged. Upstream does not accept outside PRs; use the fork
branch for review or split it into maintainer-owned PRs.

## PR 1 — `--cpu` CLI flag (implemented locally)

- Branch/worktree: `feat/cli-cpu-flag`.
- Files: `compiler/drive/cli_parse.blood`, `compiler/drive_core/link_policy.blood`
  (`BuildKnobs.cpu`), `compiler/emit/cc/flags.blood`, `compiler/emit/cc/probe.blood`,
  `compiler/emit/cc_digest.blood`, `compiler/emit/build.blood`, `compiler/emit/dev/*`,
  `compiler/emit/layer1.blood`, `compiler/drive/build/image.blood`,
  `compiler/drive/cli/run.blood`, `compiler/drive/profile/*`, `compiler/drive/qv2/artifacts.blood`,
  `compiler/drive/std_sysroot/runtime.blood`, `compiler/drive/cli/resolve.blood`,
  `compiler/drive/session/checkout/workspace_paths.blood`, docs, CLI/emit tests.
- Tests: `blood test -k cpu compiler/drive/cli_tests.blood compiler/emit/sanitizer_tests.blood`
  (2/2), `blood test -k emit_cc_digest_with_knobs compiler/emit/sanitizer_tests.blood` (3/3).
- End-to-end: `--cpu generic` and `BLOOD_CPU=generic` produce identical binaries; `--cpu
  x86-64-v4` differs; `run`/`profile` honor it; `--emit-ir --cpu` and `profile --bin --cpu`
  rejected.
- Gate: `blood check compiler/`, `blood check compiler/own/`, `blood lint compiler/own/`,
  `blood-dev ci ratchet-diff --base dev --ratchet lint --scope std --scope compiler
  --include-advice` clean. `blood-dev kaizen --strict` fails only on pre-existing missing
  `docs/guide/examples.blood` and `compiler/drive/guide_data.blood` on `dev`.

## PR 2 — AMDGCN target row (implemented locally; stacked on PR 1)

- Branch/worktree: same `feat/cli-cpu-flag`.
- Files: `compiler/codegen/target_profile.blood` (`AmdgcnAmdhsa`, `TargetArch.Amdgcn`,
  `ParsedEnv.Amdhsa`, `target_default_env`), `compiler/codegen/target_contract.blood`,
  `compiler/drive_core/target.blood` (`AMDGCN_AMDHSA`, `is_amdgcn`),
  `compiler/drive_core/link_policy.blood` (libc-free link), `compiler/emit/cc/flags.blood`
  (`-mcpu=<gpu>`, `-nogpulib`), `compiler/emit/cc/probe.blood`, `compiler/emit/cc_digest.blood`,
  `compiler/llvm/ir.blood` (`amdgcn_lower_ir`), `compiler/llvm/llvm_unit_rt.blood`
  (trap-only device runtime), `compiler/llvm/llvm_unit_entry.blood`, target tests, `docs/targets.md`.
- Behavior: `--target amdgcn-amd-amdhsa --cpu gfx1151` emits a gfx1151 HSACO (ELF HSA DYN)
  without host libc symbols; `--emit ir` works; slices lower; allocas move to addrspace(5);
  traps lower to `llvm.trap` and TLS addresses become plain GEPs; `-fPIC` and `-lm` are omitted.
- Tests: target profile/spec/contract tests (19 profiles, 21 specs, 133 env pairs), crash layout
  test, cc flag tests, new `llvm_unit_rt_tests` AMDGCN runtime/lowering tests.
- End-to-end (ROCm Clang 22, gfx1151): simple and bounds-checked slice packages build in both
  `--release` and `--dev`; `--emit ir` shows `alloca ... addrspace(5)` and no host runtime.
- Gate so far: `blood check compiler/`, `blood check compiler/own/`, `blood lint compiler/own/`,
  `blood-dev ci ratchet-diff --base dev --ratchet lint --scope std --scope compiler
  --include-advice` clean; `blood build --dev blood.drive.main` self-builds.
  Clang-judge tests that require `ir_judge_cc` (LLVM 23) remain environment-skipped/unresolved.

## PR 3 — `@gpu_kernel` + `std.gpu` on AMDGCN (implemented locally; stacked on PR 2)

- Branch/worktree: same `feat/cli-cpu-flag`.
- Files: `compiler/def.blood` (`DefFn.gpu_kernel`), `compiler/resolve/items_more.blood`
  (`@gpu_kernel` with optional symbol name; bare-entry rules), `compiler/codec/function.blood`
  (trailer round-trip), `compiler/print/items/items.blood`, `compiler/llvm/unit/export.blood`
  (`emit_amdgpu_kernel_wrapper`), `compiler/llvm/llvm_unit.blood`, `compiler/llvm/llvm_unit_rt.blood`
  (device helpers + implicitarg `ntid`, LDS/shared memory), `compiler/llvm/ir.blood`
  (launch-bounds extraction, host printf name isolation, alwaysinline for GPU helpers),
  `compiler/drive_core/link_policy.blood` (AMDGCN Release ThinLTO), `std/gpu.blood`,
  `docs/guide/ffi.md`, `skills/blood/references/language.md`, tests.
- Behavior: `@gpu_kernel("k_saxpy")` / `@gpu_kernel` emits `amdgpu_kernel` entries whose leading
  `u64` parameters cross as `ptr addrspace(1)` buffer bindings and trailing scalars pass by value;
  `std.gpu` wraps AMDGCN tid/ntid/bid, sync, launch_bounds (sets
  `amdgpu-flat-work-group-size`), global ld/st, 4 KiB shared memory, fdiv/sqrt/rsqrt, and
  `wave_sum_u32`/`wave_readlane_u32`. Host builds are unchanged; kernel helpers inline under
  ThinLTO in Release so shared-memory instructions land in the kernel entry.
- End-to-end (ROCm Clang 22, gfx1151, new sealed std-store): saxpy + shared-memory reduction
  package builds an HSACO with `k_saxpy` / `k_blocksum`, direct `ds_read`/`ds_store` and
  `s_barrier` in the kernel body, `amdgpu-flat-work-group-size="1,256"`, and no host runtime
  calls. Implicit `@gpu_kernel` naming and packages without `ffi` work.
- Gate so far: `blood check compiler/`, `blood check compiler/own/`, `blood lint compiler/own/` and
  the lint ratchet (0 new findings) are clean; targeted resolver/codec/printer/lowering tests pass.
  Remaining caveat: `--dev` AMDGCN builds compile but do not run ThinLTO, so shared-memory helpers
  are not inlined and carry the backend `s_trap` guard; use the default Release build for GPU
  execution.

## PR 4 — SPIR-V target row + scalar/shared-memory kernel output (implemented locally; stacked on PR 3)

- Branch/worktree: same `feat/cli-cpu-flag`.
- Files: `compiler/codegen/target_profile.blood` (`Spirv64Vulkan`, `TargetArch.Spirv`,
  `ParsedEnv.Vulkan`, canonical triple `spirv-unknown-vulkan`, aliases `spirv64-unknown-vulkan`
  and `spirv1.6-unknown-vulkan1.3-compute`), `compiler/codegen/target_contract.blood`,
  `compiler/drive_core/target.blood`, `compiler/drive_core/link_policy.blood`,
  `compiler/llvm/ir.blood` (`spirv_lower_ir`), `compiler/llvm/llvm_unit_rt.blood`
  (`write_spirv_rt`, Vulkan descriptor bindings, Workgroup storage, subgroup/workgroup builtins),
  `compiler/llvm/unit/export.blood` (`emit_spirv_kernel_wrapper`), `compiler/llvm/llvm_unit.blood`,
  `compiler/drive/qv2/artifacts.blood` (link/prune with LLVM 22 `llvm-link`/`opt`/`llc`,
  `--emit ir` writes one pruned `spirv.ll`, barrier-semantics post-pass), target tests,
  `docs/targets.md`, `docs/guide/ffi.md`, `skills/blood/references/language.md`.
- Behavior: `--target spirv-vulkan` (or `spirv-unknown-vulkan`) emits a Vulkan compute `.spv`
  validated with `spirv-val --target-env vulkan1.3`. Logical SPIR-V triple avoids
  `OpPtrAccessChain`; shared-memory helpers use `zext` i64 indices so InstCombine does not split
  them into `getelementptr i8`; a post-pass rewrites LLVM 22's hardcoded
  `SequentiallyConsistent` barrier semantics to `AcquireRelease | WorkgroupMemory` (264).
  Descriptor set 0 bindings `0..nb-1` are buffers and binding `nb` is the scalar parameter buffer;
  `std.gpu.launch_bounds` sets `LocalSize` (default 64,1,1). Requires LLVM 22 `llc`,
  `llvm-link`, and `opt` on `PATH`.
- End-to-end: scalar `k_saxpy` and shared-memory `k_blocksum` packages build and pass
  `spirv-val --target-env vulkan1.3`; `--emit ir` writes a pruned `spirv.ll` with no host
  runtime symbols; `spirv64-unknown-vulkan` alias works.
- Gate so far: `blood check compiler/`, `blood check compiler/own/`, `blood check std/gpu.blood`,
  `blood lint std/gpu.blood`, and the lint ratchet (0 new findings) are clean; target tests and
  new SPIR-V runtime/lowering tests pass.
- Remaining: lavapipe runtime execution (bit-identical saxpy) is not yet wired in this environment;
  slices/checked arithmetic and exact IEEE remain PR 5/6.

## PR 5 — SPIR-V slice + checked-arith lowering (implemented locally; stacked on PR 4)

- Branch/worktree: same `feat/cli-cpu-flag` at `~/worktrees/blood/feat-cli-cpu-flag`.
- Files: `compiler/llvm/abi.blood` (wrapped-array StorageBuffer slice types and LLVM
  type mangling), `compiler/llvm/body/places.blood` / `simd/lane_ops.blood` (slice element
  GEPs), `compiler/llvm/unit/export.blood` / `llvm_unit.blood` (typed slice bindings),
  `compiler/llvm/ir.blood` (`spirv_lower_math`, `spirv_add_selection_merges`),
  `compiler/llvm/llvm_unit_rt.blood` (trap flag state/helpers, shared-memory GEP fix),
  `compiler/drive/qv2/artifacts.blood` (post-opt math/trap pass, mergereturn + selection
  merges, `OpCapability VariablePointers` post-pass), `std/gpu.blood`
  (`set_trap_flag`), docs.
- Behavior: Vulkan slice buffers use `[N x T]` wrapped array types with zero-leading access
  chains (N = 2^32-1) so `[T]` indexing validates; `llvm.*.with.overflow` (scalar and vector),
  `llvm.fptosi/ui.sat`, and `fcmp ord/uno` are lowered to plain ops; `llvm.trap` becomes
  `__blood_gpu_trap` writing 1 to the `set_trap_flag(base, idx)` buffer and returning;
  loop-free functions with 3+ selections get explicit SPIR-V selection merges at the unified
  return block; pointer phis use `OpCapability VariablePointers`.
- Tests: scalar `k_dot` slice loop and `k_arith` (checked add, `to_i32` saturation, NaN test,
  overflow trap) build and pass `spirv-val --target-env vulkan1.3`; `k_ifs` and a looped
  branch kernel validate; new unit tests for `spirv_lower_math` and
  `spirv_add_selection_merges`; AMDGCN `k_saxpy`/`k_blocksum` still produce HSACO.
- Remaining: lavapipe runtime execution (bit-identical slice/arith) is not wired in this
  environment; `k_q8` full SIMD-lane lowering remains PR 7; exact IEEE remains PR 6.

## PR 6 — SPIR-V IEEE exactness (implemented locally; stacked on PR 5)

- Branch/worktree: same `feat/cli-cpu-flag` at `~/worktrees/blood/feat-cli-cpu-flag`.
- Files: `compiler/llvm/ir.blood` (`gpu_exact_math_defs`, `spirv_lower_exact_math`),
  `compiler/llvm/llvm_unit_rt.blood` (exact f64 div/sqrt helpers for AMDGCN; declarations for
  SPIR-V), `compiler/drive/qv2/artifacts.blood` (`spirv_mark_no_contraction` binary post-pass,
  post-opt exact-math lowering, `VariablePointers` capability inserted after existing
  capabilities), docs, tests.
- Behavior: every float arithmetic result in the SPIR-V module is decorated `NoContraction`;
  scalar f32 `fdiv` and `llvm.sqrt.f32` in the final SPIR-V IR are rewritten to calls to
  correctly rounded f64 helpers (`__blood_gpu_fdiv_f32`, `__blood_gpu_sqrt_f32`, appended
  post-opt as internal functions so InstCombine cannot fold `fptrunc(fdiv double)` back to
  `fdiv float`); `Float64` capability is emitted. AMDGCN `std.gpu.fdiv_f32`/`sqrt_f32` use
  the same exact helpers.
- Verification: native compile of the emitted helper IR over 12,000,225 cases (edge cases,
  random finite pairs, close exponents, subnormals, random sqrt) -> 0 mismatches vs IEEE f32;
  lavapipe (Mesa 26.3.3, llvmpipe) `(x*x - y*y) + 1.5` kernel -> 0 mismatches with
  `NoContraction`, 93 mismatches when decorations are stripped (mutant caught); lavapipe
  `sqrt(a) + a/b` and combined kernel over 1,048,576 inputs -> 0 mismatches for normal/zero/
  inf/NaN inputs, all mismatches are subnormal inputs flushed to zero by lavapipe (driver
  FTZ/DAZ; documented subset). `spirv-val --target-env vulkan1.3` passes; AMDGCN HSACO builds.
- Remaining: subnormal inputs on drivers that flush denormals (e.g. lavapipe without denormal
  preservation) still differ; `simd<T,N>` GPU-lane lowering remains PR 7.

## PR 7 — `simd<T,N>` GPU-lane lowering (implemented locally; stacked on PR 6)

- Branch/worktree: same `feat/cli-cpu-flag` at `~/worktrees/blood/feat-cli-cpu-flag`.
- Files: `compiler/llvm/gpu_simd.blood` (new), `compiler/llvm/gpu_simd_tests.blood` (new),
  `compiler/llvm/ir.blood` (`spirv_fix_slice_pair_gep`, `spirv_fold_chained_gep`,
  `spirv_parse_single_gep`), `compiler/drive/qv2/artifacts.blood` (inline + SROA + SLP before
  SIMD lowering, chained-GEP folding, loop early-return selection merges), docs.
- Behavior: on SPIR-V targets, `simd<T, N>` vectors lower to one element per GPU lane (group
  width N, power of two <= 32): element-wise ops become scalar ops on the thread's own lane;
  `extractelement`/`shufflevector` become subgroup lane reads (`OpGroupNonUniformShuffle`);
  `insertelement` becomes a lane select; `bitcast <N x i1> to i8` and
  `llvm.vector.reduce.or/and` become a subgroup ballot; vector loads/stores become per-lane
  scalar accesses. Lane-local extract/insert chains (e.g. `std.simd` `to_array`/`from_array`
  helpers) use the thread's own lane without a subgroup read. Vector spill cells
  (`alloca [K x <M x T>]` for dynamic `extractelement`) are promoted, loop-carried slot values
  use the loop phi, and chained `ptr addrspace(11)` GEPs are folded after opt. Chained
  `addrspace(3)` shared-memory GEPs (including `i8` byte-offset GEPs on an `i32` base) are
  folded too, so shared-memory kernels with dynamic indices avoid the SPIR-V legalize-bitcast
  crash.
- Verification: `k_rms8`, `k_absmax8`, `k_q8`, `k_escape8` build with `--target spirv-vulkan`
  and match CPU output bit-for-bit on lavapipe (Mesa 26.3.3, llvmpipe) over 1024 elements;
  `spirv-val --target-env vulkan1.3` passes. Cross-lane counts: rms8 9 shuffles, absmax8 15,
  escape8 1 shuffle + 1 ballot, q8 16 shuffles + 8 ballots (prototype: q8 <= 16 reads + 8
  ballots). AMDGCN `gfx1151` kernels still build HSACO.
- Pure-Blood vein kernel check: vein's tiled INT8 GEMM (`k_i8gemm`) ported to
  `@gpu_kernel("k_i8gemm_kernel")` + `std.gpu` (shared memory, `sync`, `ld_byte`, `st_i32`)
  builds directly to gfx1151 HSACO and SPIR-V, passes `spirv-val`, and matches the CPU
  reference on gfx1151 and lavapipe (m/n/k 16/16/16, 64/64/64, 96/80/128; 0 bad).
- RADV runtime verification: `just test-lavapipe` passes with the Radeon ICD for all six
  cooperative SPIR-V kernels (`blocksum`, `blocksum_wave`, `i8gemm`, `rmsnorm`, `f32gemm`,
  `f32sum`), including partial/non-square shapes (`n=1000`, `96x80x128`, `rows=17`), 0 bad;
  lavapipe also passes.
- Remaining: AMDGCN SIMD lane lowering is not wired into the AMDGCN pipeline (PR 8/later).

## PR 8 — WMMA + wave intrinsics

Status: implemented and pushed on `huaxel/blood:feat/cli-cpu-flag` (stacked on PR 1–7;
tip `27cb69e22`).

- Files: `std/gpu`, `std/simd`, `compiler/llvm`, `compiler/ir/intrinsics.blood`,
  `compiler/check/sig/node/{ty,export}.blood`, `compiler/drive/qv2/artifacts.blood`,
  `compiler/drive_core/link_policy.blood`.
- Added `std.gpu.wave_ballot_u32`/`wave_any`/`wave_all` (SPIR-V `llvm.spv.wave.*`,
  AMDGCN `llvm.amdgcn.ballot`/`readfirstlane`), `std.gpu.wmma_f16_f32`,
  `std.gpu.wmma_bf16_f32`, and `std.gpu.wmma_i8_i32` (AMDGCN `llvm.amdgcn.wmma.*`),
  `std.simd.f16x16`, `std.simd.i32x8.bitcast_i16x16`/`i16x16.bitcast_i32x8`, and the
  `wmma_f16_f32`/`wmma_bf16_f32`/`wmma_i8_i32` intrinsics with shape validation.
- AMDGCN code objects now keep symbols and skip host `-z relro/-z now` flags so HIP can load
  them.
- SPIR-V builds that use WMMA fail with `gpu wmma: SPIR-V target has no cooperative-matrix
  lowering; build for amdgcn-amd-amdhsa`.
- Tests: WMMA fragment layout verified on gfx1151 (f16, bf16, and i8 GEMM vs CPU reference,
  0 bad); wave ops verified on lavapipe and gfx1151; WMMA emission and runtime unit tests;
  SPIR-V diagnostic verified end-to-end.
- Pure-Blood vein WMMA kernels: `k_i8gemm_wmma`, `k_bf16gemm_wmma`, and
  `k_q8gemm_wmma` ported to `@gpu_kernel` + `std.gpu`/`std.simd` (no Python shim) build
  directly to gfx1151 HSACO and match the CPU reference on gfx1151 (m/n/k 32/32/16, 32/32/64,
  64/64/64, 96/80/128, 128/128/256; 0 bad). `std.gpu.ld_u32_at(base, byte_idx)` adds an
  unaligned byte-addressed u32 load for ggml block layouts. With `@overflow(wrap)` on the
  device helpers, `k_q8gemm_wmma` compiles to 7.2 KB / 180 VGPRs (baseline shim: 5.5 KB /
  168 VGPRs) and runs at parity (0.03-0.07 ms vs 0.04-0.34 ms across 32x32x32..256x256x512).
- Pure-Blood `k_q4kgemm_wmma` (Q4_K x Q8_0, 6-bit scale/min decode, f16 scales, LDS scale
  staging, `sdot4` quant sums, WMMA) matches the CPU reference on gfx1151 (32/32/256,
  32/32/512, 64/64/512, 96/80/768, 128/128/1024; 0 bad). New `std.gpu` primitives:
  `ld_u32x4_at`/`ld_u32x4_at2`/`ld_u32x8_at` (vector global loads) and `sdot4` (signed
  4x8-bit dot product). SPIR-V builds fail with the expected WMMA diagnostic.
- Pure-Blood `k_q8q8gemm_wmma` (256x64 Q8_0 x Q8_0 workgroup tile, XOR-swizzled LDS,
  f16 scales, 1-stage prefetch, WMMA) matches the CPU reference on gfx1151 (64/64/64,
  64/64/128, 64/128/64, 128/128/128, 256/64/256, 256/128/512; 0 bad) and runs at
  0.021 ms vs 0.017 ms for the shim on 256x128x512 (reps=100). New `std.gpu` primitives:
  `smem32_*` 32 KiB shared-memory window (per-kernel LDS allocation: kernels that use only
  `smem_*` keep 4 KiB), `smem_ld_u64`/`smem_st_u64`, `smem_ld_half_f32`/`smem_st_half_f32`,
  and `smem_ld_u32x4`/`smem_st_u32x4` (plus `smem32_*` equivalents).
- Pure-Blood `k_q8f16gemm_wmma` (256x64 Q8_0 x F16 workgroup tile, XOR-swizzled LDS,
  half-wave A dequantization via `v_perm_b32`/`v_permlanex16`, f16 scales, 1-stage
  prefetch, WMMA) matches the CPU reference on gfx1151 (64/64/64, 64/64/128, 128/128/128,
  256/64/256, 256/128/512; 0 bad) and runs at 0.0175 ms vs 0.0126 ms for the shim on
  256x128x512 (reps=100). New `std.gpu` primitives: `smem16_*` 16 KiB shared-memory
  window (per-kernel LDS allocation: 4/16/32 KiB tiers), `wave_perm_u32`,
  `wave_permlanex16_u32`, `f16x2_from_bits_u32`/`f16x2_to_bits_u32`, and
  `std.simd.i32x8.bitcast_f16x16`/`f16x16.bitcast_i32x8`.
- Pure-Blood `k_q8f16reg_wmma` (256x128 register-weight Q8_0 x F16 tile, weights in
  registers, double-buffered 32 KiB LDS activations, half-wave swap via
  `permlanex16`, WMMA) matches the shim bit-for-bit on gfx1151 (128/128/64,
  271/77/512, 256/256/1024, 512/300/2048, 2048/512/512, 1024/512/4096; identical
  output to the baseline shim). Uses the existing `smem32_*`, `wave_perm_u32`,
  `wave_permlanex16_u32`, and `f16x2_*` primitives; no new primitives. The SPIR-V
  pipeline now checks for WMMA before `llvm-link` so WMMA kernels fail with the
  cooperative-matrix diagnostic instead of a link error.
- Pure-Blood `k_w8a8gemm_wmma` (128x128 BK=2 Q8_0 weights x Gufo tiled Q8 activations,
  token-major output, 2-stage pipeline, 18 KiB LDS) matches the CPU reference on gfx1151
  (128/128/32, 128/128/64, 128/128/128, 256/256/256, 512/300/512, 1024/512/1024; 0 bad)
  and runs at 22.6 TF vs 24.0 TF for the shim on 2048x4096x4096 (reps=100), with the same
  234 VGPRs and 0 private stack. New `std.gpu` primitives: `st_u64`, `st_f32x4`,
  `smem32_ld_f32x4`, `smem32_ld_f32x8`.
- Pure-Blood `k_q6kgemm_wmma` (32x32 2x2 tile block, Q6_K x Q8_0, 6-bit unpack to signed
  i8, per-group f16 d and i8 scale, 4 KiB LDS) matches the CPU reference on gfx1151
  (32/32/256, 64/64/512, 128/128/1024, 256/256/2048, 512/512/4096; 0 bad) and is faster
  than the shim in steady state (repeated launches, reps=100): 0.0307 vs 0.0388 ms
  (32x32x256), 0.0997 vs 0.1331 ms (128x128x1024), 0.2254 vs 0.3175 ms (256x256x2048),
  0.7229 vs 0.7594 ms (512x512x4096). Uses existing `ld_u32x4_at2`, `ld_u16_at`,
  `smem_*`, `wmma_i8_i32`, and `std.f16`; no new primitives.
- Pure-Blood `k_q6kf16gemm_wmma` (256-thread 128x128 tile, Q6_K x F16, 25.7 KiB LDS,
  1-stage prefetch, half-wave A dequant via `perm`/`permlanex16` with magic `-1056.0h`,
  f16 WMMA) matches the CPU reference on gfx1151 (128/128/256, 128/128/512, 256/128/1024,
  256/256/2048; 0 bad) and runs within ~10% of the shim (reps=100): 0.0113 vs 0.0099 ms
  (128x128x256), 0.0184 vs 0.0169 ms (128x128x512), 0.0335 vs 0.0893 ms (256x128x1024),
  0.0633 vs 0.0587 ms (256x256x2048), 0.1323 vs 0.1218 ms (512x512x4096). Uses existing
  `smem32_*`, `wave_perm_u32`, `wave_permlanex16_u32`, `wmma_f16_f32`, `f16x2`, and
  `ld_u32x4_at2`; no new primitives.
- Pure-Blood `k_q5kf16gemm_wmma` (256-thread 128x128 tile, Q5_K x F16, 25.7 KiB LDS,
  1-stage prefetch, 6-bit scale/min decode, half-wave A dequant via `perm`/`permlanex16`
  with magic `-1024.0h` and `f16x2.fma`, f16 WMMA) matches the CPU reference on gfx1151
  (128/128/256, 128/128/512, 256/128/1024, 256/256/2048; 0 bad) and runs within ~5-8% of
  the shim (reps=100): 0.0110 vs 0.0102 ms (128x128x256), 0.0184 vs 0.0172 ms
  (128x128x512), 0.0334 vs 0.0314 ms (256x128x1024), 0.0628 vs 0.0604 ms (256x256x2048).
  Compiler fix: `target_has_f16_fma` now returns true for AMDGCN, so `std.simd.f16x2.fma`
  lowers to `llvm.fma.v2f16` -> `v_pk_fma_f16` instead of the f64 emulation.
- Pure-Blood `k_q4kf16gemm_wmma` (256-thread 256x64 tile, Q4_K x F16, 18.6 KiB LDS,
  2 row-tiles x 4 token-tiles, 1-stage prefetch, 6-bit scale/min decode, half-wave A dequant
  via `perm`/`permlanex16` with magic `-1024.0h` and `f16x2.fma`, f16 WMMA) matches the
  CPU reference on gfx1151 (128/128/256, 128/128/512, 256/128/1024, 256/256/2048; 0 bad)
  and runs within ~4-26% of the shim (reps=100): 0.0219 vs 0.0199 ms (128x128x256),
  0.0320 vs 0.0277 ms (128x128x512), 0.0519 vs 0.0500 ms (256x128x1024), 0.1000 vs
  0.0793 ms (256x256x2048), 0.1830 vs 0.1866 ms (512x512x4096). Uses existing
  `smem32_*`, `wave_perm_u32`, `wave_permlanex16_u32`, `wmma_f16_f32`, `f16x2`, and
  `ld_u32x4_at2`; no new primitives.
- Pure-Blood `k_q4kf16_gate_up_swiglu_h` (64-row x 128-token paired gate+up Q4_K x F16
  tile, 8 waves, weights in registers, f16 SwiGLU epilogue with transposed F16 output)
  matches the CPU reference on gfx1151 (1/1/256, 1/1/0, 17/23/512, 128/64/256, 135/77/512,
  256/256/1024; 0 bad) and performs at parity with the current paired shim
  (1024x4096x2048 reps=50: 43.3 TF vs 42.1 TF best round, with GPU clock variance;
  128x128x256: 2.30 vs 2.31 TF). 177 VGPRs, 32 SGPRs, 0 spills. New `std.gpu` primitives:
  `st_half_f32`, `exp2_f32`, public `st_u64`, byte-offset `smem32_ld_u64_at`/`smem32_st_u64_at`.
  `smem32_ld_u32x4`/`smem32_st_u32x4` now cross a `@repr(transparent)` 128-bit wrapper so
  AMDGCN emits single `ds_load_b128`/`ds_store_b128` with immediate offsets, dropping the
  kernel from 232 to 177 VGPRs (4 resident workgroups/CU). Compiler fix: the SPIR-V GPU
  SIMD lowering strips ABI roundtrip bitcasts (`T -> U -> T`) left by SROA before its
  width scan, so `@repr(transparent)` vector wrappers lower and validate.
- **All remaining vein production kernels ported to pure Blood** (sources under
  `~/.blood/pr-gpu/kernels/<kernel>/`):
  - F16-output dense GEMMs: `k_q4kf16gemm_wmma_h`, `k_q5kf16gemm_wmma_h`,
    `k_q6kf16gemm_wmma_h` (bit-for-bit identical to shims on gfx1151; 0 spills).
  - `k_q5kf16_gate_up_swiglu_h` (bit-exact vs shim; passes `moe_gu verify`).
  - MoE direct wrappers: `k_q4kf16_moe_wmma`, `k_q4kf16_moe_wmma_h`,
    `k_q5kf16_moe_wmma`, `k_q5kf16_moe_wmma_h`, `k_q6kf16_moe_wmma`,
    `k_q6kf16_moe_wmma_h` (all pass `moe_gu verify`).
  - Mapped MoE gate+up SwiGLU: `k_q4kf16_moe_gate_up_swiglu_h`,
    `k_q5kf16_moe_gate_up_swiglu_h` (pass `moe_gu verify` including ffn chains).
  - Panel variants: `k_q4kf16_moe_gate_up_panel_h`, `k_q5kf16_moe_gate_up_panel_h`,
    `k_q5kf16_moe_panel_h`, `k_q6kf16_moe_panel_h` (verified bit-for-bit against the
    mapped chain by a synthetic panel-vs-mapped harness across all q4/q5 x q5/q6 combos,
    partial tiles, multi-tile buckets, skew, and HID/FF 256/512).
  - Utility kernels: `k_blocksum`, `k_blocksum_wave`, `k_f32sum`, `k_f32gemm`,
    `k_rmsnorm`, `k_moe_combine_slots_f32` (pass `run_native` on gfx1151 and SPIR-V
    validation).
  - Additional compiler fixes from these ports:
    - `spirv_fold_chained_gep` materializes constant `addrspace(3)` GEP expressions into
      `i32` GEP instructions (LLVM 22 `SPIRVLegalizePointerCast` crashes on constant
      shared-memory GEP expressions; fixes `rmsnorm` SPIR-V build).
    - SPIR-V `llc` adds `-disable-machine-cse` because LLVM 22 MachineCSE hoists shared
      expressions between `OpSelectionMerge` and the conditional branch, producing
      invalid SPIR-V for `rmsnorm`.
    - SPIR-V shared-memory runtime helpers for all three tiers (4/16/32 KiB) now use `i32`
      access chains on the `[N x i32]` Workgroup arrays with word bitcasts/combines for
      f32/u64/half/byte-offset helpers, keeping every emitted `OpAccessChain` valid.

## PR 9 — AMDGCN/SPIR-V host image embedding (implemented locally; stacked on PR 8)

- Files: `compiler/drive/build/gpu_embed.blood`, `compiler/drive/build/targets.blood`,
  `compiler/drive/cli_parse.blood`, `compiler/emit/nvptx.blood`,
  `compiler/drive/session/execute.blood`, docs.
- Behavior: host builds with `--gpu-arch`/`BLOOD_GPU_ARCH` accept `gfx*` (AMDGCN HSACO) and
  `spirv-vulkan` in addition to NVPTX `sm_*`. AMDGCN/SPIR-V kernel packages reachable from
  the build entry are compiled by re-invoking the compiler and packed into the `BLDGPU01`
  record; `std.gpu.embedded_images()`/`embedded_image(pkg, arch)` expose them. A package that
  uses WMMA is omitted from the `spirv-vulkan` entry with a warning instead of failing the
  whole multi-arch host build; direct SPIR-V builds still fail closed. Direct GPU builds also
  accept a package name as the target.
- Verification: `blood check compiler/`; `gpu-parse-arch` CLI test; helper test for the
  SPIR-V WMMA skip; `skill_drift_tests` 22/22; synthetic workspace and a workspace with all
  36 real vein kernel packages (36 `gfx1151` HSACO + 7 SPIR-V images, 29 WMMA skips, host
  magic/count check `run rc=0`).

## Verification commands (vein side)

```sh
# Blood repo gate
blood check compiler/own/ && blood lint compiler/own/
blood test compiler/codegen/target_profile_tests.blood compiler/drive_core/target_tests.blood
blood build --dev blood.drive.main -o /tmp/blood-new

# Vein prototype checks (existing, to be retired by PRs 4-7)
cd ../vein && ./vein blood-saxpy OUT/saxpy_blood.spv
./vein blood-q8 OUT/q8.spv
./vein blood-simd8 OUT/simd8.spv
./vein blood-escape8 OUT/escape8.spv
```

## Rebased onto Blood `dev` `2bbdfd235` (2026-12-29)

PR 1–8 were rebased onto current `origin/dev` (`2bbdfd235`); conflict fixes were committed as
`e98a6bcc3` (line breaks from `--cpu` resolution) and `70f30f9e0` (`LpInspect` return type for
SPIR-V link input inspection). The custom toolchain was rebuilt (`blood 0.0.26 #8d2368c2`) and
re-verified: all 36 pure-Blood kernels rebuild on gfx1151, `moe_gu verify` / `synth_panel` report
`fails=0`, SPIR-V utilities validate, and lavapipe SIMD kernels have 0 mismatches.

## Post-rebase fixes and vein pure-Blood kernel build (2026-12-29)

- `7065d0a38` — SPIR-V pipeline drops `slp-vectorizer` before `gpu_simd_lower` (SLP could
  create 2-wide vectors from scalar code that the SIMD lowering treated as lane vectors).
- `q4kgemm_wmma` port loops its 8 sub-blocks: 150 VGPRs, 0 spills, steady-state near the shim.
- `vein/blood_gpu/pure/` now holds all 36 pure-Blood kernels, built by
  `vein/blood_gpu/build_pure.sh OUT_DIR` / `just kernels`; `vkctx.blood` reads the
  SPIR-V entry point name so legacy (`main`) and pure-Blood (`k_*_kernel`) modules share
  launchers.
- Verified: `just check`, `just kernels` (spill gate clean), `moe_gu verify` fails=0,
  `synth_panel` fails=0, and the vein lavapipe kernel commands pass.

## q8f16reg epilogue unroll (2026-12-29)

- Unrolled the 8 `q8f16reg_epi_f` fragment calls (constant accumulator indices): private
  stack 528 B -> 16 B, 0 spills in the K loop, 11 epilogue VGPR spills, throughput
  ~13.8 -> ~24 TF on 2048x4096x4096 (within ~5% of the shim).
- After the std.gpu overflow-wrap fix below, q8f16reg compiles with 196 VGPRs, 24 SGPRs,
  0 spills and 0 private bytes; `check_spills/main.blood` is strict (0 spills/private) for all kernels.

## smem16 vector helpers (2026-12-29)

- `smem16_ld_u32x4`/`smem16_st_u32x4` now use direct `<4 x i32>` AMDGCN LDS helpers;
  `q8f16gemm_wmma` drops 154 -> 140 VGPRs and rises 19.2 -> 23.1 TF on 512x1024x2048
  (shim 27.6 TF), with `ds_load_b128` 14 -> 20.

## std.gpu index wrappers overflow-wrap (2026-12-29)

- `std.gpu.ld_u32x4_at`, `ld_u32x4_at2`, `ld_u32x8_at`, `st_f32x4`,
  `smem32_ld_f32x4`, and `smem32_ld_f32x8` are `@inline(always) @overflow(wrap)`.
  Their index arithmetic (`byte_idx + 8`, etc.) no longer emits checked-overflow traps.
- `q8f16gemm_wmma`: 6 trap calls removed, 70 -> 44 SGPRs, 140 -> 137 VGPRs, kernel
  2102 -> 1683 lines, ~23.9 -> ~25.7 TF on 512x1024x2048 (shim ~27.6 TF).
- `q8f16reg_wmma`: 256 -> 196 VGPRs, 72 -> 24 SGPRs, 16 B private / 11 spills -> 0.
- `just kernels` passes the strict zero-spill gate; `just kernels-verify` passes.

## q8f16reg early LDS store (2026-12-29)

- Storing the four prefetched activation vectors into the next LDS double buffer
  immediately after loading them (instead of at the loop tail) prevents LLVM from
  sinking all four `global_load_b128` prefetches to the end of the loop, where their
  latency is exposed before the barrier.
- `k_q8f16reg_wmma`: 193 VGPRs / 26 SGPRs / 0 spills (was 196/24/0); gfx1151
  `1024x4096x2048` ~20.9-23.1 TF -> ~26.4-31.0 TF (shim ~31.6-32.7 TF), `bad=0` on all
  verify shapes.
- Verified the host glue for both pure dense kernels with synthetic inputs:
  `blood_dense_f16` and `blood_w8a8_gemm` match CPU references (`bad=0`).

## blood_ffn host glue (2026-12-29)

- `blood_moe_gated` + `blood_moe_down` verified through `gufo_host/blood_ffn.hip.cpp`
  with synthetic Q4_K gate/up + Q6_K down weights: mapped path vs panel path outputs
  identical (`slots=40 bad=0 PASS`), covering ABI checks, `uppad` handoff, and
  mapped/panel dispatch.

**RADV verification (gfx1151)**: `just test-lavapipe` also passes with
`LAVAPIPE_ICD=<mesa>/share/vulkan/icd.d/radeon_icd.x86_64.json` for all six
cooperative SPIR-V kernels (`blocksum`, `blocksum_wave`, `i8gemm`, `rmsnorm`,
`f32gemm`, `f32sum`), including partial/non-square shapes (`n=1000`,
`96x80x128`, `rows=17`) with `bad=0`.

**Qwen4 dense shape tuning (2026-12-29)**: actual dense_f16 shapes are `2048x4096x4096`
(`ssm_out`), `2048x4096x512` (`sh_down`), and `8192x4096x256` (`attn_up`). Current pure
`k_q8f16reg_wmma` beats the shim on the dominant `2048x4096x4096` shape, is near parity on
`2048x4096x512`, and is ~8-12% slower on `8192x4096x256`. Grouped raster + row pairing
helps large-m shapes but regresses `2048x4096x4096` by ~20%; extra barrier/load-pinning
regresses long-K; `max-memory-clause` scheduling helps short-K ~3-7% but needs a hidden
LLVM flag. The row-fast grid remains the production choice.

**Padded dense rows (2026-12-29)**: `k_q8f16reg_wmma` now takes a trailing
`stride: i32` (40-byte kernarg ABI; 0 = contiguous). Vein's dense host glue
accepts 36-byte contiguous or 40-byte strided HSACOs, so padded `ssm_out`
(`2048x4096x4096`, stride 4128 at batch >= 1024) runs in pure Blood; gfx1151
benchmark matches/beats Gufo `SsmOutGemm` at 1024/2048 batch with `bad=0`.
