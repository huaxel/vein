# Upstream Blood work for vein (status 2026-12-30)

Target machine: AMD Strix Halo (`gfx1151`), Vulkan/RADV and ROCm/HIP.
A GPU-complete compiler implementation is on the public fork
`huaxel/blood:feat/cli-cpu-flag` (tip `27cb69e22`, tagged `v0.0.28-gpu.1`,
rebased onto upstream `origin/dev` `e5765061b`, 36 commits, cherry-picking `#11844` and adding
`--cpu`, AMDGCN/HSACO, Vulkan SPIR-V, and `@kernel` support). No PR was opened because
`.github/PULL_REQUEST_TEMPLATE.md` says the repo is **not taking outside pull
requests** ("please open an issue instead").

## Filed upstream items

- **anomalyco/blood#267** — `[compiler] Support pure Blood GPU compilation targets (NVPTX / CUDA and AMDGCN / ROCm)`.
  OPEN. Comment posted 2026-12-29T15:31Z covering AMDGCN `gfx1151` requirements,
  shared memory/vector LDS, wave/WMMA, `@overflow(wrap)`, and register/spill budgets.
- **anomalyco/blood#11844** — `feat(gpu): first-class NVPTX64 kernels, std.gpu, embedded cubins, bench, and profile`.
  OPEN. Establishes `@kernel`, `@device`, `@ptx`, `--gpu-arch`, `@budget`, and `std.gpu`.
- **anomalyco/blood#11938** — `[compiler] Add a Vulkan SPIR-V compute target alongside @kernel / std.gpu`.
  OPEN, filed 2026-12-29T15:35Z. Covers logical addressing/slices, checked arithmetic,
  `fptosi.sat`/`fcmp uno`, trap failure channel, `NoContraction`, and exact f32 div/sqrt.

## Prepared drafts (01 is posted as #11938; 00 is posted on #267; 02–07 are supplemental scope drafts)

1. [issues/01-spirv-vulkan-target.md](issues/01-spirv-vulkan-target.md) — Vulkan SPIR-V compute target.
2. [issues/02-spirv-kernel-lowering.md](issues/02-spirv-kernel-lowering.md) — slices + checked arithmetic lowering for SPIR-V.
3. [issues/03-spirv-ieee.md](issues/03-spirv-ieee.md) — `NoContraction` and exact f32 div/sqrt on SPIR-V.
4. [issues/04-std-gpu.md](issues/04-std-gpu.md) — `std.gpu` device primitives and kernel ABI.
5. [issues/05-simd-gpu-lanes.md](issues/05-simd-gpu-lanes.md) — `simd<T, N>` lane → subgroup lowering.
6. [issues/06-wmma-intrinsics.md](issues/06-wmma-intrinsics.md) — WMMA / cooperative-matrix and wave ops.
7. [issues/07-cli-cpu.md](issues/07-cli-cpu.md) — `--cpu` on `build`/`run`/`profile`.
8. [issues/08-ownership-false-refusals.md](issues/08-ownership-false-refusals.md) — eight valid programs refused by the ownership checker.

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


## Implementation status (2026-12-30)

- Fork `huaxel/blood:feat/cli-cpu-flag` (`27cb69e22`, 36 commits over `origin/dev`
  `e5765061b`): NVPTX64 (`#11844`) + AMDGCN (`amdgcn-amd-amdhsa`, `gfx1151` HSACO) +
  Vulkan SPIR-V + `--cpu`, plus the GPU test-declaration scan fix for upstream's
  deferred test declarations. The earlier `v0.0.28`-based branch
  `feat/cli-cpu-flag-0.0.28` (`2154713b4`) was retired on 2026-12-30; its tip is
  preserved locally as tag `archive/gpu-fork-v0.0.28` (not pushed).
- Vein `main`: all 36 production kernels ported to pure Blood
  (`@kernel`/`@device`, `std.gpu`), `package.lock` pins Blood `v0.0.28`.
- Verified with the rebuilt toolchain (`blood 0.0.26`, 392-file std-store): all 36
  kernels build for gfx1151 with strict 0-spill/0-private gate; `verify_pure.sh` 45 PASS
  / `fails=0`; 6 cooperative SPIR-V kernels 12/12 `bad=0` on Mesa lavapipe and RADV;
  `just test-server` 27/27 committed protocol tests pass (31/31 with current WIP tests).
- AMDGCN Dev/Test builds now keep ThinLTO at O3 so local-memory helpers inline into kernels;
  verified a `--dev` `k_blocksum_kernel` has direct LDS/barrier code (0 traps/calls) and passes
  on gfx1151 (`bad=0` at n=1000 and n=65537).

- Rechecked with `0cffc6192` toolchain (`blood 0.0.26 #77c6f74d`): lavapipe + RADV 12/12 `bad=0`, live server 31/31 tests OK.

- Refreshed to rebased fork `ad1b67cbd` over `origin/dev` `d756d1afc` and rebuilt toolchain (`blood 0.0.26 #f1333db8`): compiler check ok, AMDGCN LTO + GPU/SPIR-V tests pass, pure kernels 36 HSACO + 6 SPIR-V with `verify_pure.sh` 45 PASS / `fails=0`, dev `k_blocksum_kernel` `bad=0`, lavapipe + RADV 12/12 `bad=0`.
- Upstream Blood `v0.0.28` (`#43475fb3`): `workspace.blood` grants declare `source: .Blood` and `package.lock` pins `v0.0.28` (`c3b7430d145e`); GPU-free gate (`just check`, `just test`, `just test-native`, `just shaders`, `just check-metal`) passes. The earlier `v0.0.28` fork branch `feat/cli-cpu-flag-0.0.28` (`2154713b4`) is retired; preserved locally as `archive/gpu-fork-v0.0.28`.
- Verified on fram (Linux x86_64, gfx1151) with the rebased fork toolchain: `just check`, `just test` (191/191), `just test-native` (16/16), `just shaders`, `just check-cpp` pass; `blood_gpu/build_pure.sh` builds all 36 HSACO (strict 0-spill gate: `priv=0B spill=(v:0,s:0)`) and 6 cooperative SPIR-V (spirv-val ok); `blood_gpu/verify_pure.sh` reports 45 PASS / `fails=0`; `just test-lavapipe` 12/12 `bad=0`.
- Synced `feat/cli-cpu-flag` onto upstream `origin/dev` (`d4d73b35a`) on 2026-12-30: tip `44c4d8ae3` (34 commits; previous `v0.0.28` rebase tip `e816bc271` is in reflog). Rebuilt with the rebased compiler (392-file std-store): `blood check compiler/`, `blood check compiler/own/`, and `blood check std/gpu.blood` ok; targeted native compiler tests 34/34; native GPU tests 42/42; all 36 vein pure kernels build for gfx1151 with strict 0-spill/0-private spill gate and all 6 cooperative SPIR-V kernels pass `spirv-val --target-env vulkan1.3`.
- Synced `feat/cli-cpu-flag` again onto upstream `origin/dev` (`285ef7a16`) on 2026-12-30: tip `ca3d4db49` (34 commits). Rebuilt `blood 0.0.28` fork compiler and 392-file std-store (`store vintage #b6a0044a`); `blood check compiler/`, `blood check compiler/own/`, and `blood check std/gpu.blood` ok; targeted native compiler tests 38/38; native GPU tests 42/42; all 36 vein pure kernels build for gfx1151 with strict 0-spill/0-private spill gate and all 6 cooperative SPIR-V kernels pass `spirv-val --target-env vulkan1.3`. With this toolchain on `~/.blood/bin`, vein's GPU-free `just check` passes (incl. host VM 34/34, spill VM 4/4, 72 Python tests) and `just test` passes 214/214 VM tests.
- Synced `feat/cli-cpu-flag` onto upstream `origin/dev` (`e5765061b`) on 2026-12-30: tip `7018c5fa3` (34 commits, force-pushed with lease; previous tip `ca3d4db49` is local tag `archive/gpu-fork-285ef7a16`). Rebuilt the fork compiler and 392-file std-store at `~/.blood/toolchains/v0.0.28-gpu-7018c5fa3` and pointed `~/.blood/bin` at it; `blood check compiler/`, `compiler/own/`, and `std/gpu.blood` ok. Targeted compiler/GPU tests: 78/88 pass; the 10 failures are the known clang-23 judge tests whose `ir_judge_cc()` is empty without LLVM 23 here. All 36 vein pure kernels build for gfx1151 with the strict 0-spill/0-private gate, all 6 cooperative SPIR-V kernels validate, and `verify_pure.sh` reports `fails=0`. Vein's GPU-free `just check` passes (lint 0, host VM 34/34, spill VM 4/4, 72 Python tests) and `just test` passes 214/214 VM tests.
- Added AMDGCN/SPIR-V host embedding on 2026-12-30: fork tip `27cb69e22`. `blood build --gpu-arch gfx1151,spirv-vulkan` now embeds HSACO and SPIR-V images for reachable kernel packages (recursive per-package compiler build; `--gpu-arch` accepts `gfx*`/`spirv-vulkan`; WMMA packages are skipped for `spirv-vulkan` with a warning; `gpu_parse_arch_list`, helper test, and CLI parse tests pass; docs updated). Verified end to end with a synthetic workspace and with real vein kernel packages: `blocksum` + `q8f16reg_wmma` retrieve ELF-magic HSACO for `gfx1151` and SPIR-V magic for `spirv-vulkan` (`run rc=0`); a temp workspace containing all 36 real kernel packages (with unique entries) embedded 36 `gfx1151` HSACO and 7 SPIR-V images (`moe_combine_slots_f32` also builds SPIR-V), skipped 29 WMMA packages for `spirv-vulkan` with warnings, and the host verified magic/counts (`run rc=0`). Vein's host build now uses this path: `gufo_host/host` depends on all 36 kernel packages, `gufo_host/build.sh` builds `blood-host` with `--gpu-arch gfx1151`, and the C++ loaders read `BLDGPU01` from `/proc/self/exe`; `blood-host` passed all 36 `server_protocol_test.py` tests with no `kernels/` directory.

- **`v0.0.30` merge (2027-01-01):** branch `huaxel/blood:feat/gpu-0.0.30` (`7537327f5`, worktree
  `~/worktrees/blood/gpu-0.0.30`) merges tags `v0.0.29` and `v0.0.30` into the fork, including the
  unpushed `063687814`. Pushed, not tagged. On macOS arm64: `blood check compiler` and `std/gpu.blood` pass,
  and 1,720 tests pass in 57 files: GPU-related, some of the conflicted ones, and those `v0.0.30` changed. All 41 kernels in `kernels.manifest`
  build for gfx1151 and the 6 cooperative ones for SPIR-V. Of those 47 outputs, 45 are byte-identical
  to the `v0.0.28` fork's, one has identical code, and `w8a8_hcdown_wmma` differs in three constants.
  The spill reports are identical. Built with LLVM 22 Clang, not ROCm Clang, and not run on a GPU:
  `build_pure.sh`, `verify_pure.sh` and lavapipe still need `fram`.
- **Vein on that compiler:** `std.os.from_raw` now requires `std.os.Libc`, which reaches 88 lines in 11
  files through callers. The source fix is on `main` (`d217bc6`). `043cd51` on local branch
  `chore/blood-0.0.30` (worktree `~/worktrees/vein/blood-0.0.30`) moves `package.lock` to `v0.0.30`. There, `blood check`, lint,
  256/256 VM tests, 40/40 host VM tests and a release CLI build pass on macOS. `d217bc6` alone also passes
  `blood check` and 256/256 VM tests on the `v0.0.28` fork. Before landing `043cd51`: run the kernels on `fram`, tag the fork, and
  move the `BLOOD_GPU_TAG` default in `blood_gpu/toolchain.sh`.

## Remaining Blood work for vein

- **Upstream adoption:** the fork is required because upstream `v0.0.28` rejects `--cpu` and has no AMDGCN/SPIR-V `@kernel` target; upstream's PR template still says it is not taking outside pull requests.
- **SPIR-V cooperative matrices:** LLVM 22's SPIR-V backend has no cooperative-matrix lowering, so WMMA kernels fail closed on Vulkan (AMDGCN works).
- **AMDGCN SIMD-lane lowering:** `gpu_simd_lower` is wired into the SPIR-V pipeline only; wiring it into AMDGCN needs a design that preserves per-thread `simd` WMMA fragments.
