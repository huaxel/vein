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
python3 tools/vein_tune.py validate f32gemm --config '{"tile_m":32,"tile_n":32,"assume_multiple":true,"w_pad":1}'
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

Limits: each target needs its own run; neither runner can see an out-of-bounds
*read* whose value is unused. On Linux,
`vein blood-f32gemm <variant>.spv M N K TILE_M TILE_N` makes the same comparison.

All 16 feasible configurations pass every shape whose invariants hold, and the
control is rejected, on gfx1151 through ROCm, on the same GPU through RADV, and on
lavapipe. The control runs once per `space-verify`, not once per configuration. It
fails for the right reason: a 16x16 tile at `m=64 n=64 k=64` with one grid column
missing leaves 1024 of 4096 outputs unwritten.

Compiled artifacts are cached under `~/.cache/vein-tuning/<sha256>` keyed by the
space file, the kernel sources, the configuration, the target triple/CPU, the
compiler version and the resolved clang and linker — not by mtime, so a reverted
experiment returns instantly.

Compare resource numbers only within one toolchain: the linker affects AMDGPU code
generation. With clang 22.1.8 fixed, 16x16 with `assume_multiple` uses 49 VGPRs when
linked by LLD 22.1.8 and 33 when linked by LLD 23.1.7. Discovery takes `clang` from
PATH first and then `ld.lld` from PATH, so the two can come from different LLVM
versions. With no `clang` on PATH, both come from Nix `llvmPackages_22`.

## Measured for f32gemm on gfx1151

`f32gemm` is the row-major f32 GEMM probe (`y[m,n] = sum_k a[m,k] * w[n,k]`). Its
knobs are `tile_m`, `tile_n` and `w_pad` (tier 1) and `assume_multiple` (tier 2);
`threads`, `log2_tile_n`, `lds_bytes` and `wide_smem` are derived. 36 combinations,
16 feasible on both targets. With Blood 0.0.28 and clang and LLD 22.1.8 from Nix, no
configuration spills or uses private memory:

```
tile    assume_multiple  vgpr  sgpr  lds (w_pad=0)  lds (w_pad=1)
16x16   False            34    17    12288 B        12288 B
16x16   True             49    14    12288 B        12288 B
32x16   False            34    17    12288 B        24576 B
32x16   True             49    14    12288 B        24576 B
32x32   False            42    17    24576 B        24576 B
32x32   True             88    14    24576 B        24576 B
64x16   False            34    17    24576 B        24576 B
64x16   True             49    15    24576 B        24576 B
saturated: tile_n=64
```

- **The staging window is the compiler's.** `smem_*` addresses a `[1024 x i32]`
  array (4096 B) and `smem16_*` a `[4096 x i32]` array (16384 B), on both targets
  (visible in `blood build --emit ir`). `WIDE_SMEM` picks `smem16` only for tiles
  that overflow `smem`: 32x32, 64x16, and 32x16 with padding. HSACO metadata adds an 8192 B trap-slot table to the window, so
  group-segment size is not a staging budget: staging 32x32 through `smem`
  compiles, passes the resource gate, and returns wrong answers.
- **`tile_m >= tile_n` is a correctness condition.** Each thread stages one W
  element per k-step, so a 16x32 tile leaves half of its W rows unstaged. It also
  compiles and passes the resource gate.
- **`tile_m` and `w_pad` cost no VGPRs; `tile_n` does** (34 -> 42 at 32x32).
  `assume_multiple` raises VGPRs with LLD 22.1.8 and lowers them by one with LLD
  23.1.7, so that effect belongs to the toolchain, not to the knob.
- **The W store is unconditional.** Rows past `tile_n` are never read, but guarding
  the store produces SPIR-V that `spirv-val` rejects, so `lds_bytes` counts `tile_m`
  padded rows.

Tiles above 1024 elements hit the per-workgroup thread cap, so going further needs
more than one output element per thread.

## Timed on gfx1151, provisional

Median speedup over the default (16x16, `w_pad=1`, `assume_multiple` off), as the
range of three runs of 48 rounds. The `A/A` rows time the default against itself: its
medians, then the widest p25-p75 range. Anything inside that range is noise.

```
tile   assume_multiple  w_pad  64x64x64     256x256x256  1024x256x512
16x16  False            1      1.00         1.00         1.00
16x16  True             1      1.06         1.05-1.11    1.04-1.10
32x16  False            1      0.90         0.96-1.01    0.98-1.02
32x16  True             1      0.92         0.97-1.02    1.02-1.06
32x32  False            1      0.78         0.95-0.99    0.96-0.97
32x32  True             1      0.77         0.97-1.03    1.04-1.05
64x16  False            1      0.72-0.73    0.84-0.89    0.85-0.87
64x16  True             1      0.72-0.73    0.92-0.97    0.93-0.97
16x16  False            0      0.72-0.73    0.28-0.29    0.26-0.28
32x32  False            0      0.11-0.12    0.07-0.08    0.07
A/A median                     1.00         1.00-1.02    1.02-1.03
A/A p25-p75                    0.997-1.006  0.90-1.05    0.95-1.05
default, ms                    0.003-0.004  0.027-0.030  0.177-0.182
```

- **Padding is the knob that matters.** The default is 3.4-3.8x faster than the same
  tile without padding at the two larger shapes, and 1.4x at 64x64x64.
- **`assume_multiple` helps the 16x16 tile** by about 6% at 64x64x64 and 5-11% at
  256x256x256, outside the A/A range of every run. At 1024x256x512 it overlaps that
  range. It stays off by default because it is only valid for exact multiples.
- **No other tile beats 16x16** outside the A/A range in every run.
- **The machine was not quiet.** A `tts-server` held the GPU and load average was
  3-9. Repeat on a quiet host, with no `clang` on PATH:
  `flock -x /tmp/vein-gpu.lock timeout 260 just space-verify f32gemm --target rocm:gfx1151 --bench`

### Why the W rows are padded

Lanes read W at `THREADS + tc * (TILE_N + W_PAD) + kk`. Shared memory has 32 banks of
one dword, so a stride `s` reaches `32 / gcd(32, s)` of them. Without padding that is
two banks at `TILE_N = 16` and one at 32; an odd stride reaches every bank.

A sweep of larger paddings shows that speed follows the number of banks. Median
speedup over an unpadded 16x16 tile at `m=1024 n=256 k=512`, range of three runs:

```
w_pad    0          1          2          4          8          16         32
16x16    1.00       3.77-3.90  3.77-3.93  2.71-2.79  1.69-1.73  0.53-0.54  -
32x32    0.26-0.27  3.47-3.53  2.55-2.60  1.64-1.67  0.93-0.95  0.50-0.52  0.26-0.27
64x16    0.92       3.11-3.16  3.07-3.17  2.33-2.38  1.54-1.57  0.49       -
```

Padding 32x32 by 32 still reaches one bank and gains nothing, so the stride is the
cause, not the extra memory. No padding beat 1, so the schema offers only 0 and 1.
Check the stride of any new kernel that stages rows in shared memory.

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

The `f32gemm` structure file passes.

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

- **A quiet-host ranking.** The sweep reports `timing: null`, because static
  resources do not rank variants. The gfx1151 timings above come from a shared host.
- **Metal.** Blood has no Metal/AIR backend: Metal kernels in this repo are MSL
  compiled separately (`shaders/mac`, `just check-metal`). A Metal target row
  would need an MSL emitter or `[[function_constant]]` declarations generated
  outside Blood. ROCm and Vulkan are the targets this pipeline can gate today.
- **SPIR-V spec constants and a wasm validator.** The SPIR-V path re-specializes
  per config and validates with `spirv-val`; a portable validator module
  (wasm/FFI) is a later step. Today the validator is this Python module, and the
  manifest pins its hash so the tuner and the schema cannot drift.
