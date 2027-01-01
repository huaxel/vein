# Tuning spaces: the kernel / auto-tuner boundary

A GPU kernel has two kinds of degrees of freedom: the *structure* (pipelining,
swizzling, fused epilogues, which operands live in shared memory) and the
*tuning values* (tile extents, launch geometry, branch-pruning flags). Letting a
model edit both at once is how a fast kernel turns into a hardcoded one: a tile
size copied out of a remembered CUDA snippet, a shared-memory offset that no
longer matches the staging loop, a recompile per sample because every knob is a
compiler define.

`blood_gpu/tuning/<kernel>.space.json` is the contract that separates them. The
schema owns the tuning *values*; the kernel file owns the *structure* and refers
to values only by name. `tools/vein_tune.py` is the only writer of those values.

## The three pieces

| Piece | Where | What it fixes |
| --- | --- | --- |
| Space schema | `blood_gpu/tuning/<kernel>.space.json` | Knobs, tier, discrete domain, derived quantities, feasibility predicates, launch formulas, resource gate, shape invariants |
| Generated knobs | `blood_gpu/pure/<kernel>/knobs.blood` | The `const` values for exactly one configuration; regenerated per specialization |
| Kernel structure | `blood_gpu/pure/<kernel>/app.blood` | Dataflow and scheduling only; every tuning quantity is a knob name |

Blood has no `comptime` parameters, no refinement types and no user-defined
`@derive` macro: against the pinned `v0.0.28` toolchain an unknown derive name fails
as `unbound_name`, and `fn f<comptime n: u32>()` is a parse error. So specialization
is *source* specialization: rewrite the small generated knobs module, keep the
structure file untouched, and let the compiler fold. That is the
compile-once-specialize-many shape the design calls for, minus the compiler
project.

## Binding tiers

| Tier | Meaning | ROCm (HSACO) | Vulkan (SPIR-V) |
| --- | --- | --- | --- |
| 1 | Changes code shape, register pressure or shared-memory extents | Recompiled per value; constants folded before AMDGPU instruction selection, so VGPR counts are per-config | Re-emitted; shared-memory extents and unrolled tiles stay statically sized |
| 2 | Prunes branches without changing tile shapes | Folded per config (HSACO has no runtime spec-constant loader) | `OpSpecConstant` in principle; not wired in this toolchain yet |
| 3 | Dispatch-time only | Grid/local size chosen at launch; no recompile | Same |

Tier 3 is real and free: `launch_for` derives the geometry from the tier-1 tiles
(`grid = ceil_div(n, tile_n) x ceil_div(m, tile_m)`, `local = threads`), so a host that
hardcodes 16 is a host that disagrees with the manifest.

## Verbs

```
just space-manifest f32gemm     # JSON manifest for the tuner
just space-feasible f32gemm     # feasible configurations + launch geometry
just space-sweep f32gemm        # specialize, compile, resource-gate every config
just space-verify f32gemm       # run every feasible variant on a device, bit for bit
just space-lint f32gemm         # reject hardcoded tuning values
python3 tools/vein_tune.py validate f32gemm --config '{"tile_m":32,"tile_n":32,"assume_multiple":true}'
```

`validate` returns exit 0/1 and names the predicate that failed, so the tuner
rejects infeasible points before it invokes any compiler.

## What a sweep proves, and what it does not

1. It enumerates the feasible set from the schema predicates — the same
   predicates the manifest publishes, so the tuner's validator and the kernel's
   constraints cannot disagree.
2. It specializes each configuration, compiles it for the target, and runs
   `blood_gpu/check_spills` — the repo's existing resource gate — on the emitted
   code object. A configuration is accepted only if the gate and the schema's
   `resource_gate` both pass (no VGPR/SGPR spill, no private segment, VGPR under
   the cap, LDS under the hardware cap).
3. It reports measured static resources, which knob values the constraints
   actually block (`boundary_saturation`) and how each knob moves measured
   resources (`resource_sensitivity`).
4. It says `timing: null` and `numeric_gate: unverified`. Passing metadata does not
   make a kernel correct or fast.

## The numeric gate

`just space-verify f32gemm` builds the SPIR-V variant of every feasible
configuration, runs it through `tools/spv_f32gemm_gate.c` on a Vulkan device with
the grid derived from the `launch` block, and compares each output bit for bit
with the ascending-k CPU sum. Outputs are pre-filled with a NaN pattern and
followed by a guard band, so unwritten elements and writes past `y` fail too. It
also dispatches one grid a column short and requires that run to fail. On macOS
the device is Mesa's KosmicKrisp driver from Nix; elsewhere the Vulkan loader
chooses, or set `VK_DRIVER_FILES`. Exit 3 means no device, not a pass.

On a gfx1151 host, run the HSACO variants with:

```sh
just space-verify f32gemm --target rocm:gfx1151 --bench
```

That applies the same comparison through `blood_gpu/native/f32gemm_variants.cpp`.
`--bench` then times the variants interleaved, with the order rotated each round,
and prints each one's paired speedup over the default config. The `A/A` row times
the default against itself: a speedup inside its spread is noise. Variants are
only timed once every configuration has passed.

Limits: each target needs its own run;
neither runner can see an out-of-bounds *read* whose value is unused. On Linux,
`vein blood-f32gemm <variant>.spv M N K TILE_M TILE_N` makes the same comparison.

Compiled artifacts are cached under `~/.cache/vein-tuning/<sha256>` keyed by the
space file, the kernel sources, the configuration, the target triple/CPU and the
compiler version — not by mtime, so a reverted experiment returns instantly.

## Measured for f32gemm on gfx1151

`f32gemm` is the row-major f32 GEMM probe (`y[m,n] = sum_k a[m,k] * w[n,k]`). Its
knobs are `tile_m` and `tile_n` (tier 1) and `assume_multiple` (tier 2); `threads`,
`log2_tile_n`, `lds_bytes` and `wide_smem` are derived. 18 combinations, 8 feasible
on both targets:

```
tile_m=16 tile_n=16 assume_multiple=False   ok  vgpr=33 sgpr=17 lds=12288B priv=0B spill=(v:0,s:0)
tile_m=16 tile_n=16 assume_multiple=True    ok  vgpr=48 sgpr=14 lds=12288B priv=0B spill=(v:0,s:0)
tile_m=32 tile_n=16 assume_multiple=False   ok  vgpr=33 sgpr=17 lds=12288B priv=0B spill=(v:0,s:0)
tile_m=32 tile_n=16 assume_multiple=True    ok  vgpr=48 sgpr=14 lds=12288B priv=0B spill=(v:0,s:0)
tile_m=32 tile_n=32 assume_multiple=False   ok  vgpr=41 sgpr=17 lds=24576B priv=0B spill=(v:0,s:0)
tile_m=32 tile_n=32 assume_multiple=True    ok  vgpr=87 sgpr=14 lds=24576B priv=0B spill=(v:0,s:0)
tile_m=64 tile_n=16 assume_multiple=False   ok  vgpr=33 sgpr=17 lds=24576B priv=0B spill=(v:0,s:0)
tile_m=64 tile_n=16 assume_multiple=True    ok  vgpr=48 sgpr=15 lds=24576B priv=0B spill=(v:0,s:0)
saturated: tile_n=64
```

- **The staging window is the compiler's.** `smem_*` addresses a `[1024 x i32]`
  array (4096 B) and `smem16_*` a `[4096 x i32]` array (16384 B), on both targets
  (visible in `blood build --emit ir`). `WIDE_SMEM` picks `smem16` only for tiles
  that overflow `smem`, 32x32 and 64x16, so smaller tiles keep their code and
  footprint. HSACO metadata adds an 8192 B trap-slot table to the window, so
  group-segment size is not a staging budget: staging 32x32 through `smem`
  compiles, passes the resource gate, and returns wrong answers.
- **`tile_m >= tile_n` is a correctness condition.** Each thread stages one W
  element per k-step, so a 16x32 tile leaves half of its W rows unstaged. It also
  compiles and passes the resource gate.
- **`tile_m` costs no VGPRs; `tile_n` does** (33 -> 41 at 32x32), and
  **`assume_multiple` raises VGPR** 33 -> 48, or 41 -> 87 at 32x32. None of
  them is faster (below).

On an Apple M5 (SPIR-V) and a Radeon 8060S (gfx1151 HSACO) all 8 feasible
configurations pass every applicable shape in the schema's `verify` block. Tiles above 1024 elements hit the per-workgroup thread
cap, so going further needs more than one output element per thread.

### Timing on gfx1151

Speedup over the 16x16 default (above 1 is faster), median of 48 interleaved
rounds on a Radeon 8060S, 2027-01-01. A second run agreed within 0.01.

| tile, `assume_multiple` | 64x64x64 | 256x256x256 | 1024x256x512 |
|---|---|---|---|
| 16x16, true | 1.016 | 0.999 | 1.000 |
| 32x16, false | 0.717 | 0.922 | 0.976 |
| 32x16, true | 0.720 | 0.921 | 0.984 |
| 32x32, false | 0.161 | 0.269 | 0.263 |
| 32x32, true | 0.161 | 0.267 | 0.261 |
| 64x16, false | 0.457 | 0.888 | 0.904 |
| 64x16, true | 0.459 | 0.889 | 0.914 |
| 16x16, false again (noise) | 0.999 | 0.999 | 1.001 |

**Keep 16x16.** Every larger tile is slower at every shape, and 32x32 is about four
times slower or worse. `assume_multiple` gains 1.6% at the smallest shape and
nothing measurable at the other two with 16x16 tiles. VGPR count did not predict
this: 64x16 uses the same 33 VGPRs as the default. The cause of the 32x32 slowdown
has not been investigated.

These are f32 kernels without WMMA, timed back to back with the same inputs, so the
numbers rank these variants only and say nothing about a production GEMM.

## What the lint enforces

`space-lint` treats kernel structure as literal-hostile: only
`lint.allow_literals` (for `f32gemm`, zero and one — an index and a stride) may
be spelled out, and every other integer is a finding. A forbid-list of knob
values would miss the realistic failure, `TILE_N - 1` inlined as `15`, which is
not itself a knob value; the finding still names the likely source
("it is an offset of tile_m or an offset of tile_n"). It also fails when the
checked-in `knobs.blood` drifts from the schema default, and when a declared
knob is never referenced by the kernel. So a model can add a
structural axis (a pipelining mode, an XOR swizzle, a fused epilogue) plus the
knob for it, but it cannot pin the value: the next sweep owns it.

The `f32gemm` structure file passes, and its default configuration was verified
to compile to **identical machine code** to the pre-parameterization kernel
(same `llvm-objdump -d` text, same VGPR/SGPR/LDS metadata), so the boundary was
introduced without touching the baseline kernel's codegen.

## Adding a kernel

1. Write the structure file so every tuning quantity is a named `const`.
2. Add `blood_gpu/tuning/<kernel>.space.json`: knobs (tier, type, domain),
   derived quantities, predicates, launch formulas, `resource_gate`, shape
   invariants, and the literal set the lint should refuse.
3. `python3 tools/vein_tune.py specialize <kernel> --in-place` writes the default
   `knobs.blood`.
4. `just space-sweep <kernel>` and read `boundary_saturation`.
5. Add a `verify` block (runner, shapes) and run `just space-verify <kernel>`. A
   constraint missing from the schema shows up here, not in the sweep.

## Not done, deliberately

- **Timing in the sweep.** Static resources are a ceiling, not a ranking, so the
  sweep reports `timing: null`. Ranking needs `space-verify --bench` on a gfx1151 host.
- **Metal.** Blood has no Metal/AIR backend: Metal kernels in this repo are MSL
  compiled separately (`shaders/mac`, `just check-metal`). A Metal target row
  would need an MSL emitter or `[[function_constant]]` declarations generated
  outside Blood. ROCm and Vulkan are the targets this pipeline can gate today.
- **SPIR-V spec constants and a wasm validator.** The SPIR-V path re-specializes
  per config and validates with `spirv-val`; a portable validator module
  (wasm/FFI) is a later step. Today the validator is this Python module, and the
  manifest pins its hash so the tuner and the schema cannot drift.
