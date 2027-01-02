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

That applies the same comparison through `blood_gpu/native/gemm_variants.cpp`,
which reads the kernel symbol from the code object and serves both `f32gemm` and
`f16gemm_wmma`.
`--bench` then times the variants interleaved, with the order rotated each round,
and prints each one's paired speedup over the default config. The `A/A` row times
the default against itself: a speedup inside its spread is noise. Variants are
only timed once every configuration has passed.

Limits: each target needs its own run; neither runner can see an out-of-bounds
*read* whose value is unused. On Linux,
`vein blood-f32gemm <variant>.spv M N K TILE_M TILE_N` makes the same comparison.

All 16 feasible configurations pass every shape whose invariants hold, and the
control is rejected, on gfx1151 through ROCm, on the same GPU through RADV, on
lavapipe, and on an Apple M5 over Vulkan. The control runs once per `space-verify`, not once per configuration. It
fails for the right reason: a 16x16 tile at `m=64 n=64 k=64` with one grid column
missing leaves 1024 of 4096 outputs unwritten.

Compiled artifacts are cached under `~/.cache/vein-tuning/<sha256>` keyed by the
space file, the kernel sources, the configuration, the target triple/CPU, the
compiler version and the resolved clang and linker — not by mtime, so a reverted
experiment returns instantly.

Compare resource numbers only within one toolchain: the linker affects AMDGPU code
generation. With clang 22.1.8 fixed, 16x16 with `assume_multiple` uses 49 VGPRs when
linked by LLD 22.1.8 and 33 when linked by LLD 23.1.7 — same source, both verified on
gfx1151. Discovery takes `clang` from PATH first, and `ld.lld` is chosen from PATH
too, so the two used to mix silently. They no longer do: `resolve_lld_dir` keeps the
linker on the clang's own LLVM release, taking `VEIN_TUNE_LLD_DIR`, an `ld.lld` next
to the clang, `ld.lld` on PATH if it matches, or the Nix `lld` of that release, and it
refuses the pairing when no matching linker exists. `VEIN_TUNE_ALLOW_MIXED_LLVM=1`
accepts the mix, which is how the 33 above was measured.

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

## Timed on gfx1151

Median speedup over the default (16x16, `w_pad=1`, `assume_multiple` off), as the
range of three runs of 48 rounds. The `A/A` rows time the default against itself: its
medians, then the widest p25-p75 range. Anything inside that range is noise.

Measured twice: three runs on a shared host (`llama-server` and `tts-server` on the
GPU, GTT 26.5 GB, load average 4.3-6.7) and three on a quiet one (`llama-server` gone,
GTT 1.0 GB, load average 1.1-2.0). The table below is the quiet run. Across the 103
cells the two sets share, the medians differ by at most 0.045 ratio points, the
disagreement is concentrated in the noisiest shape (256x256x256), and every conclusion
holds in both sets: the padding win, the `assume_multiple` gain at 16x16, and no other
tile beating it.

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
- **Even the quiet run is a shared box.** `tts-server` and Xwayland still held the
  GPU, so this is a quiet `fram`, not an isolated machine; the 256x256x256 shape has the
  widest `A/A` spread (p25-p75 0.905-1.054) because its samples are only 55 launches.
  Repeat with:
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

## A second kernel: f16gemm_wmma

The probe proves the boundary; a production kernel has to survive it. `f16gemm_wmma`
is the F16 x F16 -> F32 GEMM that the host routes the Qwen4 `router` (m=257) and
`ssm_ab` (m=64) prefill projections to (`gufo_host/blood_dense.hip.cpp`,
`gk_small_f16`). Its knobs are `tile_m`, `tile_n` and `bk`; `waves_n`,
`log2_waves_n`, `log2_bk`, `threads`, `b_word` and `stage_bytes` are derived. One
wave holds 32 rows x 32 tokens of accumulators, so both tiles must be whole numbers
of waves. 36 combinations, 12 feasible: `bk=4` exceeds the thread budget or the
`smem32` window for every tile, and `tile_n * bk <= threads` bounds the token
staging.

The parameterized kernel compiles to the hand-written kernel's code at the default
64x128 BK=2: identical `llvm-objdump -d` text for `k_f16gemm_wmma_kernel`. The
boundary was introduced without touching the baseline codegen, as for `f32gemm`.

### WMMA is not IEEE, so the bit-for-bit gate does not carry over

The matrix unit's 16-term sum is not an IEEE sum, and no CPU order reproduces it:
with operands of +-1, a dot product that is exactly 3 comes back as 2.99999928,
and a dot product that is 0 comes back as up to 1.2e-7. Ascending, descending,
pairwise, grouped and tree orders were all tested against the device and every one
mismatches thousands of outputs. So `f32gemm`'s exact comparison would fail a
correct kernel, and the usual fix, a tolerance, is too weak to catch a tile bug.

`blood_gpu/native/gemm_variants.cpp` (one runner for both kernels, selected by the
symbol in the code object) gates it in two tiers instead:

- **Single variant, integer inputs.** Products are integers of |p| <= 64, so the
  exact sum is an integer and WMMA's rounding leaves it within 0.25; a wrong,
  missing, duplicated or misindexed product moves it by at least 1, far outside.
- **`--bench`, fractional inputs.** The first variant, the default, must lie within a
  rounding-error bound of the CPU sum; every other variant must then equal the
  default **bit for bit**. A reordering, a race or a stale stage cannot hide inside a
  tolerance, because it has to reproduce the default's exact rounding.

Mutants of the checked-in kernel show what each tier catches: a wrong chunk swizzle
and an off-by-one token base fail the integer tier; a reversed K order passes it
(exact integer sums are order-independent) and fails the bit-equality comparison;
dropping the `a_kbn < num_kb` guard changes nothing, because it only elides loads of
values that are never used.

### Measured on gfx1151

`just space-verify f16gemm_wmma --target rocm:gfx1151 --bench`: all 12 feasible
configurations pass, the short-grid control is rejected. Three runs on the shared host
(load 3.5-6.5) and three on the quiet one (load 1.1-2.0, `llama-server` gone); the table
is the quiet run; every ranking reproduced, with medians differing by at most 0.045
ratio points and the same three tiles ahead on every shape. Speedup is the
default's paired time over the variant's, per shape; `A/A` times the default against
itself:

```
tile_m tile_n bk   m n k: 257x4096x2048  64x4096x2048  257x512x2048  64x512x2048
default, ms               0.481-0.490    0.287-0.290   0.1337        0.0896-0.0910
32     32     1           0.74-0.75      1.30-1.32     1.064-1.065   1.55-1.67
32     64     1           0.97-0.99      0.90-0.91     1.088-1.096   1.25-1.37
32     128    1           0.67-0.68      0.32-0.33     0.888-0.892   0.80-0.91
32     256    1           0.41-0.43      0.48-0.50     0.583-0.586   0.55-0.57
64     32     1           1.10-1.12      1.15-1.17     1.245-1.265   1.40-1.42
64     64     1           0.95-0.97      0.40-0.40     0.89-0.90     1.15-1.17
64     64     2           1.33-1.35      0.95-0.96     1.06-1.09     1.33-1.37
64     128    1           0.70          0.59-0.61     0.885-0.917   0.846-0.866
128    32     1           0.82-0.84      0.98-0.99     0.762-0.768   1.36-1.37
128    64     1           0.629-0.632    0.461-0.467   1.033-1.043   1.108-1.136
128    64     2           1.239-1.248    0.989-1.000   1.393-1.410   1.279-1.316
A/A                       0.997-1.008    0.997-1.002   0.996-1.002   0.996-1.003
```

- **No single tile wins every shape.** 32x32 BK=1 is best where m=64 (1.30-1.67x),
  64x64 BK=2 where m=257 and n is large (1.33-1.35x), 128x64 BK=2 where m=257 and n
  is small (1.39-1.41x). The default is beaten by 25-65% at every production shape,
  but only by a shape-dependent choice, so adopting it needs dispatch, not a new
  default.
- **BK matters as much as the tile**: 128x64 BK=1 is slower than the default at
  257x4096 (0.63x) while 128x64 BK=2 is 1.24x faster.
- **These are cold measurements.** Each f16gemm_wmma launch in the bench reads a
  different buffer set from a 256 MiB ring, because in the model every call reads
  activations that were just written. Warm, the same kernel runs 2.1x faster at
  257x4096x2048 (0.227 vs 0.481 ms); a hot-cache number would flatter every tile.
- **The launcher now takes its geometry and its per-shape choice from the schema.**
  The space declares a `dispatch` table of ordered shape rules; `vein_tune.py
  dispatch f16gemm_wmma` writes `gufo_host/blood_f16_dispatch.h` (variant file,
  tile, thread count and bounds per rule), and `blood_small_f16` launches the first
  matching entry whose hsaco loaded, falling back to the default entry. The rules
  pick 32x32 BK=1 for `m <= 64` with `n >= 128` and `k >= 256`, 64x64 BK=2 for
  `m >= 65` and `n >= 1024`, 128x64 BK=2 for `m >= 65` and `n >= 128`, and the
  64x128 BK=2 default otherwise. `lint` checks the header against the schema and
  fails when the launcher stops using it, so changing a tile cannot silently
  desynchronize the host. `blood_gpu/build_pure.sh` builds the non-default
  variants beside the default kernel. Each variant is also a generated package
  under `blood_gpu/tuning/generated/` (its own namespace and kernel symbol, with
  `app.blood` and `knobs.blood` copied from the canonical package) and is a
  dependency of `gufo_host/host`, so `blood-host` embeds all four kernels and
  loads them without a kernels directory. `lint` checks those generated packages
  and the host dependency list for drift.
- Only `rocm:gfx1151` is declared: this kernel has no Vulkan runner, and the SPIR-V
  target needs one before the space can claim it.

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

A kernel whose tiles are knobs also has to agree with the C code that launches it, and
that half lives outside the package. A space may therefore name its launcher
(`host`: file and function), and `space-lint` reads the grid expressions and the
thread count back out of that function and requires them to equal the default
configuration. Changing `f16gemm_wmma`'s default tile without changing
`blood_small_f16` now fails `just check` instead of returning wrong answers on a
device; the finding names both numbers. When the space declares a dispatch table,
the check instead requires the launcher to include the generated header and use
the table, and checks the header itself against the schema.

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

- **An isolated-host ranking.** The sweep reports `timing: null`, because static
  resources do not rank variants. The gfx1151 timings above reproduced on a quiet host,
  but it was still shared with `tts-server`, so a fully isolated machine is unmeasured.
- **Metal.** Blood has no Metal/AIR backend: Metal kernels in this repo are MSL
  compiled separately (`shaders/mac`, `just check-metal`). A Metal target row
  would need an MSL emitter or `[[function_constant]]` declarations generated
  outside Blood. ROCm and Vulkan are the targets this pipeline can gate today.
- **SPIR-V spec constants and a wasm validator.** The SPIR-V path re-specializes
  per config and validates with `spirv-val`; a portable validator module
  (wasm/FFI) is a later step. Today the validator is this Python module, and the
  manifest pins its hash so the tuner and the schema cannot drift.
