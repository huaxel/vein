# Upstream Blood work for vein (prepared 2026-12-27)

Research base: Blood `v0.0.25` release binary + `dev` at `fed349c15`.
Target machine: AMD Strix Halo (`gfx1151`), Vulkan/RADV and ROCm/HIP.
Nothing here has been filed or opened upstream. PR 1–8 are implemented and pushed to the
fork branch `huaxel/blood` `feat/cli-cpu-flag` (tip `b96874848`, rebased on `origin/dev`;
no PRs opened). Note: `.github/PULL_REQUEST_TEMPLATE.md` says the repo is **not taking
outside pull requests** ("please open an issue instead"), so the PR sequence below is an
implementation plan for maintainers or fork branches, not a set of PRs to open from outside.

## Existing upstream item

- **anomalyco/blood#267** — `[compiler] Support pure Blood GPU compilation targets (NVPTX / CUDA and AMDGCN / ROCm)`.
  OPEN, no comments, no linked PR. Covers AMDGCN/NVPTX targets, `@gpu_kernel` + launch bounds,
  device restrictions, thread/block IDs, barriers, shared memory, defined trap behavior, and lists
  shuffles/WMMA as follow-ups. It does **not** mention Vulkan/SPIR-V, SIMD lane mapping, exact IEEE
  SPIR-V lowering, the `std.gpu` surface, or `--cpu`. A prepared comment expanding it is in
  [issues/00-comment-267.md](issues/00-comment-267.md).

## New issue drafts (ordered by value to vein)

1. [issues/01-spirv-vulkan-target.md](issues/01-spirv-vulkan-target.md) — Vulkan SPIR-V compute target.
2. [issues/02-spirv-kernel-lowering.md](issues/02-spirv-kernel-lowering.md) — slices + checked arithmetic lowering for SPIR-V.
3. [issues/03-spirv-ieee.md](issues/03-spirv-ieee.md) — `NoContraction` and exact f32 div/sqrt on SPIR-V.
4. [issues/04-std-gpu.md](issues/04-std-gpu.md) — `std.gpu` device primitives and kernel ABI.
5. [issues/05-simd-gpu-lanes.md](issues/05-simd-gpu-lanes.md) — `simd<T, N>` lane → subgroup lowering.
6. [issues/06-wmma-intrinsics.md](issues/06-wmma-intrinsics.md) — WMMA / cooperative-matrix and wave ops.
7. [issues/07-cli-cpu.md](issues/07-cli-cpu.md) — `--cpu` on `build`/`run`/`profile`.

## Proposed PR sequence

| PR | Implements | Depends on | Likely owners |
| --- | --- | --- | --- |
| 1 | `--cpu` CLI flag (promote existing `BLOOD_CPU`) | none | `compiler/drive/cli_parse.blood`, `compiler/drive_core/target.blood`, `compiler/emit/cc*.blood`, docs |
| 2 | AMDGCN target row + object output (`gfx1151` via `--cpu`) | 1 | `compiler/codegen/target_profile.blood`, `compiler/drive_core/target.blood`, `compiler/emit/cc.blood`, `docs/targets.md` |
| 3 | `@gpu_kernel` + `std.gpu` device primitives on AMDGCN | 2 | syntax attrs, `compiler/check`, `compiler/ir`, `compiler/llvm`, `std/gpu.blood` |
| 4 | SPIR-V target row + SPIR-V scalar/shared-memory kernel output | 1/3 | target profiles, `compiler/llvm`, emit |
| 5 | SPIR-V slice + checked-arith lowering | 4 | `compiler/llvm` |
| 6 | SPIR-V IEEE exactness (`NoContraction`, exact div/sqrt) — implemented locally | 4 | `compiler/llvm` |
| 7 | `simd<T, N>` GPU-lane lowering — implemented locally | 2/4 | `compiler/llvm/gpu_simd.blood`, `compiler/llvm/ir.blood`, `compiler/drive/qv2/artifacts.blood` |
| 8 | WMMA + wave ops | 4/4 | `std.gpu`, `compiler/llvm` target intrinsics |

Each issue draft ends with the likely PR scope and acceptance test. See [prs/README.md](prs/README.md) for the per-PR test plan.


## Implementation status (2026-12-29)

- All 8 PRs are implemented on `huaxel/blood:feat/cli-cpu-flag` (`b96874848`), 12 commits
  ahead of `origin/dev`; no upstream PR or issue has been filed.
- Vein integration is on `huaxel/vein:feat/pure-blood-kernels` (`db5c818`): all 36
  production kernels ported to pure Blood, pure kernels are the default build/test path,
  dense/FFN host glue wired and verified, and `just test-server` passes 17/17 live
  protocol tests with the pure kernels.
