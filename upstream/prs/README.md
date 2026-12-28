# Proposed PR sequence and test plan

Nothing here is opened or committed. Each PR should be small, land in order, and keep host builds
unchanged.

## PR 1 — `--cpu` CLI flag (implemented locally, uncommitted)

- Branch/worktree: `feat/cli-cpu-flag` at `~/worktrees/blood/feat-cli-cpu-flag`.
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

## PR 2 — AMDGCN target row (implemented locally, uncommitted; stacked on PR 1)

- Branch/worktree: same `feat/cli-cpu-flag` at `~/worktrees/blood/feat-cli-cpu-flag`.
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

## PR 3 — `@gpu_kernel` + `std.gpu` on AMDGCN (implemented locally, uncommitted; stacked on PR 2)

- Branch/worktree: same `feat/cli-cpu-flag` at `~/worktrees/blood/feat-cli-cpu-flag`.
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

## PR 4 — SPIR-V target row + scalar/shared-memory kernel output (implemented locally, uncommitted; stacked on PR 3)

- Branch/worktree: same `feat/cli-cpu-flag` at `~/worktrees/blood/feat-cli-cpu-flag`.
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

## PR 5 — SPIR-V slice + checked-arith lowering

- Files: `compiler/llvm` lowering passes.
- Tests: `k_dot` slice loop, `k_q8` integer SIMD, overflow trap flag; lavapipe bit-exact.

## PR 6 — SPIR-V IEEE exactness

- Files: `compiler/llvm` SPIR-V emission, `std` math helpers.
- Tests: `(x*x - y*y) + cx` bit-exact; div/sqrt corpus 0 mismatches.

## PR 7 — `simd<T,N>` GPU-lane lowering

- Files: `compiler/codegen/simd_target.blood`, `compiler/llvm/simd/`, `std/simd.blood`.
- Tests: `k_rms8`, `k_absmax8`, `k_q8`, `k_escape8` bit-exact on lavapipe/RADV; cross-lane read
  counts bounded; CPU SIMD tests unchanged.

## PR 8 — WMMA + wave intrinsics

- Files: `std/gpu`, `compiler/llvm` target intrinsics.
- Tests: small GEMM on gfx1151 vs CPU reference; wave ops on both targets; unsupported target
  diagnostic.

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
