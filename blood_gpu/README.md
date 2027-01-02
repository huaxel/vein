# Pure-Blood GPU kernels (`pure/`, `build_pure.sh`)

`blood_gpu/pure/<kernel>/` holds every production kernel from
`kernels.manifest` as a self-contained Blood package (`app.blood` +
`package.blood`, plus a generated `knobs.blood` where the kernel has a tuning
space) using `@kernel`, `std.gpu`, `std.simd` and WMMA/wave primitives. No
Python IR rewrites, hand-written shims or C++ tile bodies are involved; the
compiler emits gfx1151 HSACO and Vulkan SPIR-V directly.

Requires a Blood compiler with the GPU targets (`--target amdgcn-amd-amdhsa`,
`--target spirv-vulkan`), e.g. `~/.blood/bin/blood` (`blood-pr`), or set
`BLOOD_PURE` to another GPU-capable compiler. To build the pinned GPU toolchain
from the fork tag (`v0.0.28-gpu.1`; needs an existing Blood bootstrap compiler):

```sh
blood_gpu/toolchain.sh setup   # fetch tag, build compiler + std-store, link ~/.blood/bin
blood_gpu/toolchain.sh check   # verify --gpu-arch and std.gpu support
```

Then:

```sh
source ~/.blood/pr-gpu/env.sh
blood_gpu/build_pure.sh OUT_DIR
# or: just kernels
# verify on gfx1151: just kernels-verify (kernels, dense/FFN host glue, MoE)
# verify the SPIR-V kernels on lavapipe or RADV:
#   just test-lavapipe
#   LAVAPIPE_ICD=<mesa>/share/vulkan/icd.d/radeon_icd.x86_64.json just test-lavapipe
```

`build_pure.sh` builds every manifest kernel to `OUT_DIR/<name>.hsaco` (gfx1151)
and the `coop` kernels additionally to `OUT_DIR/<name>.spv` (validated with
`spirv-val --target-env vulkan1.3`), builds the non-default configurations of
any kernel whose tuning space declares a `dispatch` table beside the default
(see `f16gemm_wmma`), then runs the same spill gate as `build.sh`. The `.hsaco` filenames and kernel symbols match the legacy build,
so the host can load the output directory unchanged: `gufo_host/build.sh OUT`
embeds the HSACO bytes in `blood-host` via Blood's `--gpu-arch gfx1151` table
for automatic loading, while `VEIN_BLOOD_FFN_DIR` / `VEIN_BLOOD_DENSE_DIR` or
a `kernels/` directory beside the binary override it (`moe_gu`/`synth_panel`,
etc.).

`vkctx.blood` reads the entry-point name from each SPIR-V module (legacy shims
use `main`, pure-Blood kernels use `k_*_kernel`), so the same launchers run
both.

Both build scripts require exactly one output-directory argument and validate
their compiler/tool paths before doing work; `verify_pure.sh` preflights the
required `.hsaco` files so a partial build fails immediately instead of midway
through the HIP host tests.

The FFN chain gets every kernel `gufo_host/blood_ffn.hip.cpp` can load, and any
fallback fails the lane. Both halves matter: the host warns and falls back to
Gufo when a kernel is missing or has the wrong kernarg size, so a mapped
directory with a gap produces a *passing* line that graded the fallback. Three
kernels were absent from that directory, which is how the Q5_K gate layer went
unverified while the lane reported `fails=0`.

Speed needs its own lane: `verify_routes.sh KERNELS HOST` (`just routes-verify`,
remote variant `routes-verify-remote`) reads `native/route_bench.cpp` and times
every `gk_*` entry point `gufo_host/shim.cpp` routes, against the Gufo function
behind it, in 24 interleaved ABBA rounds. It fails when the default route is
slower than Gufo's (median and upper quartile both below 0.97), when the outputs
differ by more than 1% of the peak value, when a call the host should send to
Blood is declined, or when the A/A control is further than 3% from 1. Every
kernel kept off for being slower is switched back on with its `VEIN_BLOOD_*`
opt-in and has to be caught, so the lane cannot pass by quietly grading Gufo.
Bit-for-bit parity between the two paths does not make a route acceptable: that
is how Blood `hcmix_to`, `w8a8_hcdown_wmma`, `w8a8gemm_wmma` and
`q8f16reg_wmma` were all merged as defaults while slower than the kernels they
replaced.

## Tuning spaces (`knobs.blood`, `tools/vein_tune.py`)

A kernel package may carry a generated `knobs.blood` holding its tuning values as
`const`s, with the values owned by `blood_gpu/tuning/<kernel>.space.json`
(knob domains, derived geometry, feasibility predicates, resource gate, shape
invariants). `app.blood` then names every tuning quantity instead of
hardcoding it:

```sh
just space-manifest f32gemm      # manifest: tiers, domains, derived geometry, predicates
just space-feasible f32gemm      # feasible configs + derived launch geometry
just space-sweep f32gemm         # specialize, compile, resource-gate every config
just space-verify f32gemm        # run every feasible variant on a device, bit for bit
just space-lint f32gemm          # reject hardcoded tile/launch/smem values
```

`specialize` rewrites only `knobs.blood`, so the structure file is never
touched by the tuner. See [docs/tuning-space.md](../docs/tuning-space.md) for the
tier model, what a sweep proves (measured VGPR/LDS from `check_spills`) and what
it does not (correctness, which `space-verify` checks per target, and timing).

# Legacy shim pipeline (historical)

Before Blood had native GPU targets, kernels were retargeted from
`blood build --emit ir` LLVM IR (`retarget_llvm.cpp`, `build.sh`, `shims/`).
The current pure-Blood path is above (`pure/`, `build_pure.sh`); the legacy
shims remain for A/B comparison (`just kernels-legacy`, `just test-lavapipe-legacy`).

The legacy pipeline starts from `blood build --emit ir` plain LLVM IR and turns
it into GPU kernels without hand-editing the Blood code:

1. `kern/kern.blood`: the Blood source (`k_saxpy`: `a * x + y`; `k_dot`: a
   bounds-checked loop over two slices).
2. `blood build kern.main --release --emit ir`: host LLVM IR.
3. `retarget_llvm.cpp`: an LLVM 22 C++ tool that parses the emitted IR with
   `llvm::parseIRFile`, follows the kernel closure, strips x86-only attributes
   and site metadata, runs the inlining/cleanup pass pipeline in-process, and
   appends the launch shim (thread id and buffer bindings in, Blood function
   call).
   - amdgcn: Blood's `alloca`s move to addrspace(5); `__blood_trap_bounds`
     becomes `llvm.trap`; the trap's host site record becomes null.
   - vulkan: scalar functions only (see limits).
   - All hand-written GPU IR bodies are checked-in LLVM IR under `shims/`:
     the 23 gfx1151 WMMA/W8A8 tile shims (`<symbol>.ll`), `_base.ll`,
     `_globals.ll`, `_decls.ll`, `_vulkan_defs_{3,4}.ll`,
     `_legacy_{vulkan,amdgcn}.ll`, and `_vulkan_entry.ll`/`_amdgcn_entry.ll`;
     `retarget_llvm.cpp` loads only the shims a kernel closure calls.
4. `build.sh OUT`: LLVM 22 SPIR-V backend -> `saxpy_blood.spv` (validated
   with `spirv-val --target-env vulkan1.3`); ROCm LLVM 22 amdgcn ->
   `blood.hsaco` for gfx1151 plus its disassembly.

## Verified (GPU untouched)

- Vulkan: `vein blood-saxpy OUT/saxpy_blood.spv` on lavapipe: 1,048,576
  elements bit-identical to the same Blood function run on the CPU. With
  a = 1.1, a fused multiply-add would differ on 179,850 of them, so the
  check would see contraction; a mutant (`fadd` -> `fsub` in the Blood body)
  fails (`at: 40000`).
- gfx1151: `saxpy_kernel` 4 VGPRs, `dot_rows_kernel` 8 VGPRs, no private
  (stack) memory, no FMA (Blood builds with `-ffp-contract=off`); the dot
  loop is two `global_load_b32`, `v_mul_f32`, `v_add_f32` per element. Not
  run: needs the GPU and a HIP launcher.

## Limits found

- The exported C-ABI wrappers (`@export`) carry Blood's runtime (TLS state,
  `setjmp`); only the internal bodies are usable. Functions that allocate,
  `fail`, or use effects pull in runtime calls the GPU does not have.
- Vulkan's logical addressing forbids pointer arithmetic on generic
  pointers, so Blood slices (`[T]` = pointer + length) do not lower to
  Vulkan SPIR-V (LLVM 21/22 SPIR-V backend crashes in "legalize bitcast" on
  `k_dot`). On amdgcn, slices work as flat pointers.
- In the original scalar-function shim, thread ids, barriers, shared memory
  and matrix intrinsics were not reachable from Blood source; the `GpuDev`
  and WMMA sections below extend the shim so cooperative and matrix-unit
  kernels can be written in Blood.
- LLVM 21's `llvm.spv.resource.handlefrombinding` has 6 arguments; LLVM 22
  takes 5. `build.sh` uses LLVM 22 for SPIR-V.

## SIMD lanes as GPU lanes (`lanes.py`, `simd_shim.py`)

The VectorWare idea (a CPU SIMD lane runs on a GPU lane) applied to Blood:
ordinary `simd<f32, 8>` code in `kern/kern.blood` (`k_rms8`: RMSNorm over 8
lanes, `k_absmax8`: q8 block scale) runs with each of its 8 lanes on one GPU
lane. `build.sh` links Blood's IR, force-inlines `std.simd` (inlinehint ->
alwaysinline), and `lanes.py` rewrites the <8 x float> SSA: element-wise ops
become the scalar op on the lane's own element, `extractelement` becomes a
subgroup read from lane `base + i`, `insertelement` a lane select, and the
vector result this lane's element. Blood's own std writes reductions lane by
lane, so a reduction becomes 8 reads combined in Blood's order in every lane.
`lane_read` is `OpGroupNonUniformShuffle` on Vulkan (RADV turns it into DPP8)
and `ds_bpermute_b32` on gfx1151.

Loops and branches: `lanes.py` also lowers blocks, `<8 x float>` phis
and the group mask (`bitcast <8 x i1> to i8`, i.e. `boolx8.any`), which
becomes 8 subgroup reads ORed together, so the whole 8-lane group takes the
same branch. `k_escape8` is VectorWare's Mandelbrot loop in Blood: a
lane-varying body, `select` on a lane mask, and an exit when no lane of the
group is still inside. In a 64-wide RADV subgroup the 8 groups leave the
loop at different iterations (8,035 of 16,384 subgroups do).

Exact IEEE on Vulkan. Two things broke bit-exactness, both the driver's
legal freedom rather than the lowering:
- Mesa reassociates undecorated float ops: lavapipe computed
  `(x*x - y*y) + cx` as `(x*x + cx) - y*y` (found by emulating candidate
  rewrites in Python against the GPU's counts; that variant matched all
  six mismatching points). `exact_spv.py` marks every float op
  `NoContraction` (LLVM's SPIR-V backend never emits it).
- Vulkan allows 2.5 ulp for f32 divide and sqrt via inverse sqrt (RADV:
  `v_rcp_f32`, `v_rsq_f32`/`v_sqrt_f32`). `simd_shim.py` replaces Blood's
  `/` and `sqrt` with correctly rounded versions: f64 estimate, then an
  exact test against the neighbouring f32 midpoints (midpoint * f32 and
  midpoint^2 are exact in f64). Checked on the CPU against IEEE: 0
  mismatches over 20M random divide pairs (incl. subnormals and close
  exponents) and over every one of the 2,139,095,041 non-negative f32 for
  sqrt.

Integer SIMD and Blood's checks: `k_q8` is ggml's `quantize_row_q8_0` for
one 32-value block (4 x f32x8 -> 8 x i32 of packed int8 codes) in plain
Blood: `abs`/`max` reduction, `to_i32` (saturating), `to_f32`, an exact
`roundf` (truncate, step on |frac| >= 0.5), masks, shifts. Blood keeps its
integer overflow checks in vector code (`sadd.with.overflow` + `any` ->
trap), and `lanes.py` keeps them too:
- `with.overflow` is expanded to plain integer ops (the SPIR-V backend
  cannot select it; the sign rule was checked exhaustively on 8-bit
  analogues), saturating `fptosi.sat` to compares and selects (the backend
  marks it SaturatedConversion, a Kernel-only decoration), and the NaN test
  is done on the bits (`x != x` becomes OpUnordered, also Kernel-only).
  Blood 0.0.25's `std.simd.f32x8.to_i32` emits the x86 AVX
  `llvm.x86.avx.cvtt.ps2dq.256` intrinsic plus a saturation fixup and
  `fcmp ord`; `lanes.py` lowers the intrinsic to scalar truncation with
  `INT_MIN` for out-of-range/NaN (so the fixup still saturates) and lowers
  `fcmp ord`/`uno` to bit tests.
- `__blood_trap_*` + `unreachable` becomes `blood_trap()` + return: the shim
  sets a flag buffer, never a GPU trap (which would hang the queue).
- `any`/`all` masks are one subgroup ballot (`OpGroupNonUniformBallot` /
  `llvm.amdgcn.ballot`) shifted to the group's 8 bits, instead of 8 reads.
- `opt` runs `slp-vectorizer` before lowering: Blood's std writes `abs`,
  `to_i32`, `to_f32` lane by lane, and re-vectorising them avoids 8
  cross-lane reads per op. Cross-lane reads: q8 136 -> 16 (+ 8 ballots),
  rms8/absmax8 -> 16 total, escape8 -> 1 ballot.

`./vein blood-q8 OUT/q8.spv [blocks]` checks 65,536 blocks (zero blocks,
one 1000.0 outlier per block, blocks with amax 127 so x * id falls on exact
.5 ties, random) against the same Blood on the CPU and against an
independent scalar ggml formula (`roundf(x * (1 / (amax / 127)))` in f64).
lavapipe and RADV: 0 code-word, 0 scale, 0 formula mismatches, trap flag 0.
Mutants: `>= 0.5` -> `> 0.5` (round-half-even style) fails with 59,166
code-word mismatches; a flipped overflow test sets the trap flag; a group
mask shifted by 8 bits fails escape8 (1,048,576 / 904,694).

`./vein blood-simd8 OUT/simd8.spv [groups] [sum]` and
`./vein blood-escape8 OUT/escape8.spv [side]` check every output bit for bit
against the same Blood source run on the CPU (x86 AVX2):

| device (subgroup) | rms8 (1M) | absmax8 | escape8 (1M points, 260M iterations) |
|---|---|---|---|
| lavapipe (8) | exact | exact | exact |
| RADV gfx1151 (64) | exact | exact | exact |

Before the two fixes: rms8 on RADV had 256,423 values off by <= 4 ulp,
escape8 had 796 (lavapipe) and 3,296 (RADV) wrong counts.

Mutants: an off-by-one lane read fails (907,612 rms8 and 16,140 absmax8
mismatches on RADV), a reassociated sum fails, a lane id masked to 4 lanes
fails; `ogt` -> `oge` in absmax is equivalent (|x| ties are bit-equal);
a group mask reading lane 8 instead of 7 fails on lavapipe (3,664) and
RADV (954).

Limits: f32 and mask vectors only (no integer vectors yet), branches must
be group-uniform (true for Blood: vector code branches only on `any`/`all`
style masks), a group must be 8 aligned lanes of one subgroup, the exact
divide/sqrt need f64 on the device,
Blood's std scalarises some ops (`abs`), so absmax8 computes |x| 8x
redundantly per lane. This SIMD-lane path has no access to shared memory or
the matrix units; the `GpuDev` path below adds workgroup shared memory,
barriers and thread ids; the gfx1151 WMMA section below adds matrix units.

## Native gfx1151 runs (`native/run_native.cpp`)

`simd8.hsaco` and `escape8.hsaco` (lanes.py output through ROCm LLVM's
amdgcn backend: `ds_bpermute` lane reads, `llvm.amdgcn.ballot` masks, LLVM's
own correctly rounded f32 divide/sqrt) loaded with `hipModuleLoad` and run
on the GPU. Every output is checked bit for bit against an independent C
reference written from the Blood source (`-ffp-contract=off`):

| kernel | outputs | mismatches | kernel time |
|---|---:|---:|---:|
| rms8 + absmax8 | 1,048,576 + 131,072 | 0 | 0.134 ms |
| escape8 (1000-iteration cap) | 1,048,576 | 0 | 1.684 ms |

Build: `HIP_PATH=$clr ROCM_PATH=$clr HIP_DEVICE_LIB_PATH=<rocm-device-libs>/amdgcn/bitcode
$clr/bin/hipcc -O2 -ffp-contract=off native/run_native.cpp`; run
`run_native OUT/simd8.hsaco norm` / `run_native OUT/escape8.hsaco escape`.
q8 has no native shim yet.



## Cooperative kernels in Blood (`GpuDev` service)

`kern/kern.blood` declares a `pub extern service GpuDev` with the device
primitives a real kernel needs, following tusk's design: `tid`, `ntid`,
`bid_x`, `sync`, `launch_bounds(max_threads, min_blocks)`,
`bid_y`, `smem_ld_u32`/`smem_st_u32` (workgroup shared memory),
`ld_u32`/`st_u32`/`ld_i32`/`st_i32`/`ld_byte`,
`ld_f32`/`st_f32`/`smem_ld_f32`/`smem_st_f32`/`smem_ld_i32`/`smem_st_i32`
(storage/shared-buffer access), `fdiv_f32`/`sqrt_f32`/`rsqrt_f32` (exact IEEE
f32 division/sqrt), `wave_sum_u32`/`wave_readlane_u32` (subgroup reduction and
shuffle), `wmma_step2(a, aw0, aw1, b, bw0, bw1, oka0, oka1, okb0, okb1, lane, nblocks)`
(one gfx1151 BF16 WMMA K loop for a 2x2 tile block: loads four accumulators
from shared memory, vector-loads two A and two B fragments per K block and
runs four WMMA ops with accumulators kept in registers, then writes the
accumulators back once), `wmma_step2_i8(...)` (the same for signed INT8
fragments and i32 accumulators), and
`q8_tile(a, b, row0, col0, m, n, k, lane)` (one fused Q8_0×Q8_0 32x32 WMMA
tile: 2x2 block of 16x16 tiles, per-32-block f16 scales, two INT8 WMMA ops
per tile per K32 block, f32 scale accumulation in registers), and
`q4k_tile(a, b, row0, col0, m, n, k, lane)` (one fused Q4_K×Q8_0 32x32 WMMA
tile: 2x2 block of 16x16 tiles, unrolled 8 sub-blocks per Q4_K super-block,
8 INT8 WMMA dot ops per K32 sub-block, `sum(qa)` via `v_dot4` byte sums, and
scale vectors predecoded once per row into shared memory), and
`q6k_tile(a, b, row0, col0, m, n, k, lane)` (one fused Q6_K×Q8_0 32x32 WMMA
tile: 2x2 block of 16x16 tiles, nested runtime super-block/K32 loop, 32
output-row scale blocks and f16 d staged in LDS once per Q6_K block, 6-bit
codes unpacked to signed i8, and eight WMMA dots per K32 block with signed
int8 scales and f32 accumulation).
Six 256-thread kernels use them, plus five 32-lane WMMA GEMMs:

- `k_blocksum`: each workgroup sums its slice through shared memory with an
  8-level barrier tree.
- `k_blocksum_wave`: each wave reduces with `wave_sum_u32`; only the first
  lane of each wave (found by `wave_readlane_u32(tid, 0) == tid`, so no
  subgroup-size intrinsic is needed) writes `smem[tid]`; thread 0 sums the
  256 slots. Both compute `out[bid]` exactly.
- `k_i8gemm`: tiled scalar INT8 GEMM `y[m,n] = sum_k a[m,k]*w[n,k]` (i8 bytes
  sign-extended in Blood, i32 accumulation). Each 256-thread workgroup owns a
  16x16 output tile; every K step stages 16x16 A and W tiles as 128 packed
  u32 words in shared memory with two barriers, then each thread accumulates
  its element from shared memory. Not tensor cores, but a real GEMM in Blood.
- `k_f32sum`: deterministic f32 block reduction through shared memory in a
  fixed tree order (stride 128, 64, ..., 1); out-of-range lanes are 0.0.
  Slim float adds stay uncontracted, so results match the host reference bit
  for bit.
- `k_f32gemm`: tiled scalar f32 GEMM `y[m,n] = sum_k a[m,k]*w[n,k]`, 16x16
  output tile per 256-thread workgroup, 16x16 f32 A and W tiles staged in
  shared memory (W at offset 256, rows 17 slots apart to spread reads over the
  banks), two barriers per K step. Each product and add
  is exact and uncontracted (`NoContraction` in SPIR-V), accumulated in
  ascending k order: bit-for-bit identical to the host reference.
- `k_rmsnorm`: row-wise RMSNorm over 256-wide rows (`y[r,k] = x[r,k] * (1 / sqrt(mean(x^2) + eps)) * w[k]`).
  Stages `x` and `x^2` in shared memory, runs an 8-level deterministic tree
  reduction for `sum(x^2)`, then applies exact `fdiv_f32` and `rsqrt_f32`
  (correctly rounded via f64 midpoint refinement on Vulkan; IEEE f32 `sqrt` +
  `fdiv` on amdgcn): bit-for-bit identical to the host reference.
- `k_bf16gemm_wmma`: BF16 GEMM `y[m,n] = sum_k a[m,k]*b[n,k]` on gfx1151
  matrix units (`k` multiple of 16). One 32-lane wave owns a 32x32 output
  tile: a 2x2 block of 16x16 WMMA tiles, reusing two A fragments across two B
  tiles and two B fragments across two A tiles. Lane `l` holds four 8-float
  accumulators at `smem[lane*32 + t*8 .. +7]` (`t = 0..3`, mapping
  `t = row_half*2 + col_half`). One call to
  `wmma_step2(a, aw0, aw1, b, bw0, bw1, oka0, oka1, okb0, okb1, lane, nblocks)`
  loads the four accumulators from shared memory, keeps them in registers
  across all `nblocks = k/16` K blocks, vector-loads the four row fragments
  (`<8 x i32>` each; eight `global_load_b128` per block), runs four
  `llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16` ops (four
  `v_wmma_f32_16x16x16_bf16`) per block, and writes all accumulators back
  once. Output mapping per tile: lane `l` holds
  `y[row_tile*16 + 2*i + l/16, col_tile*16 + l%16]` for `i = 0..7`. Vector-typed
  service calls are avoided because Blood 0.0.19's effect lowering rejected
  them; the scalar `wmma_step2(...)` op keeps the vectors in the LLVM shim.
  The first version staged A/B fragments through shared memory for a single
  16x16 tile; global vector loads cut VGPRs from 51 to 32 on the 1x1 kernel,
  2x2 tiling cuts per-output global traffic roughly in half, and the K loop
  with register-resident accumulators removes per-block accumulator LDS
  traffic (83 VGPR, still no spills). Interleaved median of 10 native launches
  at 512x512x512 improved from 0.173 ms (LDS accumulator per K block) to
  0.047 ms, and 256x512x2048 from 0.170 ms to 0.123 ms. The original 1x1 vs
  2x2 comparison at 256x512x2048 was 0.240 ms vs 0.066 ms.
- `k_i8gemm_wmma`: INT8 GEMM `y[m,n] = sum_k a[m,k]*b[n,k]` with row-major i8
  operands and i32 accumulation (`k` multiple of 16; 2x2 tile block per
  32-lane wave, same output mapping as `k_bf16gemm_wmma`). One
  `wmma_step2_i8(..., nblocks)` call keeps the four i32 accumulator fragments
  in registers across all K/16 blocks, vector-loading four `<4 x i32>` i8
  fragments (16 bytes per row) and running four
  `llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32` ops (four
  `v_wmma_i32_16x16x16_iu8`) with signed×signed inputs per block, then writes
  the accumulators to `smem[lane*32..lane*32+31]` once. Tested with full-range
  signed int8 bytes: every i32 output is bit-identical to the CPU dot product.
  Median of 10 native launches at 512x512x512 was 0.1120 ms vs 0.5770 ms for
  the scalar `k_i8gemm` kernel.
- `k_q8gemm_wmma`: fused Q8_0×Q8_0 GEMM in standard ggml row-major 34-byte
  `block_q8_0` layout (f16 scale + 32 i8 codes per 32 values; `k` multiple of
  32), 32x32 output tile (2x2 block of 16x16 WMMA tiles) per 32-lane wave:
  `y[row,col] = sum_blk (d_a[row,blk] * d_b[col,blk]) * sum_j qa*qb`. Each
  K32 block runs two INT8 WMMA K16 ops per tile (exact i32 32-element dot),
  converts the eight accumulator lanes to f32, multiplies by the per-row and
  per-col f16 scales, and accumulates in ascending block order in registers.
  f16→f32 uses `fpext half`; output is one f32 tile. Verified bit-exact
  against the CPU reference with varied signed f16 scales and full-range i8
  codes. Interleaved median of 10 native launches: `256x512x2048` improved
  from 0.476 ms (1x1) to 0.246 ms (2x2); `512x512x512` was 0.093 ms (1x1) vs
  0.104 ms (2x2) because the 2x2 kernel uses 168 VGPR.
- `k_q4kgemm_wmma`: fused Q4_K×Q8_0 GEMM: `y[row,col] = sum_k
  dequant_q4k(a[row,k]) * dequant_q8_0(b[col,k])`. `a` is ggml row-major
  `block_q4_K` (144 bytes per 256 values; `k` multiple of 256), `b` is
  standard `block_q8_0` (34 bytes per 32 values), output f32; 32x32 output
  tile (2x2 block of 16x16 WMMA tiles) per 32-lane wave. Each 32-value Q4_K
  sub-block is split as `d*sc * sum(q*qa) - dmin*mn * sum(qa)`: eight signed
  INT8 WMMA K16 dot ops give the exact 4-bit-code dots for the 2x2 tiles
  (codes unpacked from the nibble pair). `sum(qa)` is computed from the two
  B-fragment halves with `v_dot4` (`llvm.amdgcn.sdot4`, one signed byte sum
  per 4 bytes). Each lane decodes its own row's eight `d*sc`/`dmin*mn` pairs
  once per super-block into a shared-memory layout of `<8 x float>` scale
  vectors, and each sub-block applies them with vector multiplies and
  accumulates in ascending block order. Verified against a double-precision
  dequant reference on varied shapes (max relative error ~1e-4, tolerance
  `1e-4*mag + 1e-5`); `k_q4kgemm_wmma` measures 21.0 TF at 512×1024×2048 and
  22.5 TF at 512×4096×2048 on gfx1151 (163 VGPR, 0 spills).
- `k_f16gemm_wmma`: shape-aware F16×F16 GEMM for the tiny Qwen4 projections
  (`router` [257x2048] and `ssm_ab` [64x2048]): `y[token][row] = sum_k
  f16(a[row,k]) * f16(b[token,k])`, F32 output, `k` multiple of 32. The tile is
  tuning values now: `tile_m`, `tile_n` and `bk` live in
  `blood_gpu/tuning/f16gemm_wmma.space.json` and are generated into
  `knobs.blood`, at the default **64-row × 128-token** workgroup (2 row tiles ×
  2 token tiles per 32-lane wave), 8 waves, BK=2 K32 blocks per stage, 40,960 B
  of LDS with the same chunk swizzle as Gufo's dense kernel, 1-stage register
  prefetch, and
  separate low/high K16 F32 WMMA chains added once at the end (matching Gufo
  `DenseF16GEMMKernel` `kHalfWeights`, so outputs are bit-identical to
  `UnquantizedF16Gemm`). The epilogue transposes 32 rows × 16 tokens per wave
  through LDS for coalesced F32 stores. Verified bit-exact against Gufo on
  `1x1x32`, `3x5x32`, `17x23x64`, `64x128x256`, `65x129x96`, `257x77x256`,
  `64x4096x2048`, and `257x4096x2048`; same-window paired A/B on gfx1151:
  router 0.236 vs 0.254 ms (1.07x), ssm_ab 0.067 vs 0.089 ms (1.32x).
  Resources: 170 VGPR, 19 SGPR, 40,960 B LDS, 0 spills/private (measured by
  `blood_gpu/check_spills` with Blood 0.0.28 and LLVM 22.1.8). The default
  configuration is codegen-identical to the pre-parameterization kernel. The
  host launcher (`gufo_host/blood_dense.hip.cpp`) reads its grid, thread count
  and per-shape tile choice from the generated `gufo_host/blood_f16_dispatch.h`;
  `blood_gpu/build_pure.sh` builds the three non-default dispatch variants beside
  the default kernel, and a missing variant falls back to the default.
- `k_q8f16gemm_wmma`: workgroup-level fused Q8_0×F16 GEMM: `y[row,col] = sum_k
  dequant_q8_0(a[row,k]) * f16(b[col,k])`. `a` is ggml row-major `block_q8_0`
  (34 bytes per 32 values; `k` multiple of 32), `b` is row-major F16
  activations (`n` rows × `k` halfs), output f32. Uses the same 256-thread
  (8-wave) 256×64 tile architecture (2 row-tiles × 4 token-tiles per wave),
  with 12,864 B LDS: XOR-biased +128 int8 codes (swizzled), f16 row scales,
  and padded 4×65×16 B activation chunks, plus 1-stage software prefetching.
  Half-wave A dequantization uses `v_perm_b32` + half magic (-1152.0h) +
  `v_pk_mul_f16`, exchanged across half-waves via `v_permlanex16_b32`.
  Verified against a double-precision dequant reference across aligned,
  unaligned, and `k=0` shapes (`bad=0`, tolerance `5e-4*mag + 1e-4`); 50/50
  stress at 128×128×512. Measured 27.9 TF at 512×1024×2048 and 25.7 TF at
  1024×4096×2048 on gfx1151 (140 VGPR, 18 SGPR, 12,864 B LDS, 0 spills).
- `k_w8a8gemm_wmma`: Gufo-compatible W8A8 prefill GEMM over row-major Q8_0
  weights and Gufo's 16-token tiled Q8 activation layout (576 bytes per tile
  per K32 block: 256 low-code bytes, 256 high-code bytes, 16 f32 scales).
  Output is token-major F32 `[n tokens][m rows]`. Uses a 256-thread (8-wave)
  128x128 tile, BK=2 K32 blocks per barrier with double-buffered LDS (18,432 B)
  and software prefetching, f32 scales staged once in LDS, the float-bias
  integer-sum trick (`0x4B400000` accumulator minus `12582912.0f`), FMA scale
  accumulation in ascending block order, and a token-major coalesced
  16x32-tile epilogue through per-wave LDS scratch. Bit-exact with Gufo's
  `W8A8BlockedWmmaGEMMKernel` (rounded order `(dx * dot) * da + acc`) on
  aligned, unaligned, and odd-K shapes (`bad=0` vs the in-repo reference,
  max_err 0). Resources: 234 VGPR, 20 SGPR, 18,432 B LDS, 0 spills. Paired
  same-window throughput vs Gufo: `2048x4096x4096` ~parity (28-30 TF),
  `2048x4096x512` ~3-6% faster; narrow `m <= 512` shapes are ~5-7% slower
  (Gufo's 64x128 BK=4 narrow route), so the host launcher falls back to Gufo
  there. Native check/bench:
  `run_native OUT/w8a8gemm_wmma.hsaco w8a8wmma 2048 4096 4096` and
  `run_native OUT/w8a8gemm_wmma.hsaco w8a8bench 2048 4096 4096 50`.
- `k_hcmix_to`: Gufo-compatible `DenseF16GEMM<kHcMix>` port. Q8_0 weights
  `[4*hidden, rank]` (interleaved four-stream rows) times F16 low-rank rows
  `[n, rank]`, with the fused four-stream gate/SiLU epilogue reading F16
  `xn [n, 4*hidden + xn_pad]` and writing optional F32 `mixed`, F16
  `mixed_half` (with `half_stride`), and Gufo's tiled-Q8 `mixed_q8` layout.
  Uses a 128x128 workgroup tile (32 hidden, 8 waves = 4 row groups x 2 token
  groups), one K32 stage per barrier, grouped raster token-tile order, and a
  single 16 KiB `smem16` window for weights, activations, and the epilogue
  gates (`gfx1151` 24,576 B LDS including the runtime trap table, 167 VGPR /
  34 SGPR, 0 spills). Supports Gufo's `n >= 96`, `hidden % 64 == 0`,
  `rank % 32 == 0` contract and the 68-byte kernarg ABI
  (`6 pointers + n, hidden, rank, half_stride, xn_pad`). Verified against
  pinned Gufo `HcMixF16Gemm` on Qwen4 shapes `hidden=2048, rank=256`
  (n=100/128/1024/4096): F32 `bad=0` (max abs <= 1.2e-7), F16 `bad=0`
  (<= 1 ULP, max abs 2.4e-4), tiled-Q8 scales/codes match (0/1 code ULP).
  Native CPU-reference checks cover `hidden=64/128`, `n=100/129/300`,
  `rank=64/96/320`, `xn_pad=0/32` and `half_stride=0`.
- `k_q8q8gemm_wmma`: workgroup-level fused Q8_0×Q8_0 GEMM:
  `y[row,col] = sum_k dequant_q8_0(a[row,k]) * dequant_q8_0(b[col,k])`.
  Both operands are standard ggml row-major `block_q8_0` (34 bytes per 32
  values; `k` multiple of 32), output f32. Uses the same 256-thread (8-wave)
  256×64 tile architecture (2 row-tiles × 4 token-tiles per wave) with
  10,880 B LDS (XOR-swizzled Q8_0 codes for 256 A rows and 64 B columns, plus
  f16 scales), 1-stage software prefetching, and exact INT8 WMMA K16 dots
  followed by f32 per-block scale application (`dx * db * dot`) in ascending
  block order. Verified bit-exact against the CPU ascending-block reference on
  aligned, unaligned, and `k=0` shapes, with 50/50 stress at 128×128×512.
  Measured 25.5 TF at 1024×4096×2048 vs ~10.0 TF for the 32×32 single-wave
  `k_q8gemm_wmma` (174 VGPR, 22 SGPR, 10,880 B LDS, 0 spills).
- `k_q4kf16gemm_wmma`: workgroup-level fused Q4_K×F16 GEMM: `y[row,col] = sum_k
  dequant_q4k(a[row,k]) * f16(b[col,k])`. `a` is ggml row-major `block_q4_K`
  (144 bytes per 256 values; `k` multiple of 256), `b` is row-major F16
  activations (`n` rows × `k` halfs), output f32. A 256-thread (8-wave)
  workgroup computes a 256×64 output tile (each wave owns 2 row-tiles × 4
  token-tiles = 8 `<8 x float>` accumulators) with 18,560 B LDS (`s_codes`,
  `s_scale`, padded `s_act`), 1-stage software global prefetching, and
  half-wave A dequantization (`v_perm_b32` + `v_pk_add_f16` + `v_pk_fma_f16`
  exchanged across half-waves via `v_permlanex16_b32`). Verified against a
  double-precision dequant reference across aligned, unaligned, and `k=0`
  shapes (`bad=0`, tolerance `5e-4*mag + 1e-4`); measures up to 28.5 TF at
  512×1024×2048, 31.2 TF at 512×4096×2048, and 33.3 TF at 1024×4096×2048 on
  gfx1151 (173 VGPR, 22 SGPR, 18,560 B LDS, 0 spills).
- `k_q5kf16gemm_wmma`: workgroup-level fused Q5_K×F16 GEMM: `y[row,col] = sum_k
  dequant_q5k(a[row,k]) * f16(b[col,k])`. `a` is ggml row-major `block_q5_K`
  (176 bytes per 256 values; `k` multiple of 256), `b` is row-major F16
  activations (`n` rows × `k` halfs), output f32. Uses the same 256-thread
  (8-wave) **128×128** tile architecture (1 row-tile × 8 token-tiles per wave),
  unpacking 5-bit codes (`low_nibble | (qh_bit << 4)`) and f16
  `<scale, bias>` pairs into 25,728 B LDS with 1-stage software global
  prefetching (reusing `qh`/`scales`/`d` across all 4 stages per super-block)
  and half-wave A dequantization (`v_perm_b32` + `v_pk_add_f16(-1024)` +
  `v_pk_fma_f16` exchanged via `v_permlanex16_b32`). Verified against a
  double-precision dequant reference across aligned, unaligned, and `k=0`
  shapes (`bad=0`, tolerance `5e-4*mag + 1e-4`); 50/50 stress at 128×128×512.
  On gfx1151: 154 VGPR, 31 SGPR, 25,728 B LDS, 0 spills.
- `k_q4kf16gemm_wmma_h`, `k_q5kf16gemm_wmma_h`: F16-output variants of the
  Q4_K/Q5_K×F16 kernels (`y` row-major half, 2 bytes per output), for direct
  consumption by the routed down projection. Generated from the same shims by
  an F16-output epilogue transform; same VGPR/LDS budget (0 spills). Paired
  idle-GPU run: Q4_K half output reached 31.55 TF at 512×4096×2048 (f32
  29.82, +5.8%) and 34.72 TF at 1024×4096×2048 (f32 33.52, +3.6%); Q5_K
  was within noise (25.91 vs 26.80 and 28.04 vs 28.49 TF). Verified against
  the double-precision reference (half-output tolerance `1.2e-3*mag+1e-4`)
  at 1×1×256, 17×23×512, 128×64×256, 256×64×256, 271×77×512 and
  256×256×1024.
- `k_q4kf16_moe_wmma`, `k_q4kf16_moe_wmma_h`, `k_q5kf16_moe_wmma`,
  `k_q5kf16_moe_wmma_h`, `k_q6kf16_moe_wmma`, `k_q6kf16_moe_wmma_h`: grouped multi-expert variants
  reusing the dense workgroup tiles (Q4_K 256×64 with 64-token tile maps;
  Q5_K/Q6_K 128×128 with 128-token tile maps; separate tile tables over the
  same 16-row-padded expert buckets). `a` holds `experts` matrices of `m`
  rows; `b` is a compact padded token matrix; `tiles[blockIdx.y] = expert |
  (tile_index << 16)` and `bounds[expert..expert+1]` gives the bucket start
  and end in `b`. The f32 MoE variants and `k_q4kf16_moe_wmma_h` write a
  bucket-layout `[m, n]` matrix. `k_q5kf16_moe_wmma_h` and
  `k_q6kf16_moe_wmma_h` take `rows_in` (padded-token row -> source activation
  row, negative skips padding) and `rows_out` (padded-token row -> output slot
  row, negative skips), writing token-major F16 slots
  `y[rows_out[col] * m + row]`, matching Gufo's `slots (vein today)` contract
  used between the down projection and the top-k weighted combine.
  `k_q4kf16_moe_gate_up_swiglu_h` takes both maps: its activation reads index
  a compact token buffer `[tokens, HID]` via `rows_in` (padding rows are not
  fetched; skipped chunks stage as zero) and its epilogue writes compact F16
  slots `y[rows_out[col] * m + row]` via `rows_out` (negative skips padding),
  matching Gufo's slots contract directly into the down projection without a
  padded `[n, FF]` intermediate. Each 16-token sub-tile is skipped when the
  expert bucket ends earlier, so routing at 1024 tokens only computes the live
  16-row blocks (no 64-row zero padding).
  The slot-scatter `_h` Q5_K/Q6_K MoE kernels use **register-resident
  weights** (adapted from Gufo's `RoutedDownF16Kernel`): each wave owns 16
  rows and all 128 tokens; every lane fetches its row chunks into registers,
  decodes one K16 half, swaps the partner half via `v_permlanex16_b32`, and
  reuses the decoded A fragment across the 8 token tiles. Only activations
  occupy LDS (17,408 B, reused as the slot-scatter epilogue scratch), so
  weights are never written to or read back from LDS. Header, `d`/scale word,
  `qh`, and the code chunks are cached across the four stages of a Q6_K
  superblock (and header/qh across Q5_K stages), cutting global weight loads
  per stage. The activation B quarter selection and lane weight chunk use the
  Gufo `RoutedDownF16Kernel` lane mapping: `f_c = half_id ^ (sub_lane & 1)` and
  fixed K32 B quarters (`sub_lane + {0, 258}`), so both row parities accumulate
  K in Gufo's order. Q6_K also keeps a zero bias operand in the packed FMA, as
  Gufo does (a `-0` zero code under a negative scale becomes `+0`). Q5_K/Q6_K
  outputs are now bit-identical to Gufo's `RoutedDownF16Kernel` on real weights
  and routing (67,108,864 outputs each at 4096 tokens, uniform+skew); the
  per-expert dense shim retains the older `f_c = half_id` mapping and differs
  by at most 4 F16 ULP (Q6_K) / 1 ULP (Q5_K) on the synthetic verify cases.
  Static (with `rows_in` map setup): 160 VGPR / 36 SGPR / 17,408 B LDS / 0
  spills (Q5_K MoE) and 166 VGPR / 33 SGPR / 17,408 B LDS / 0 spills (Q6_K
  MoE); panel variants are 160/34 and 166/31. Dense and f32 MoE variants remain
  on the LDS-staged 25,728 B path.
  Q5_K/Q6_K 128-token tile counts match Gufo's exactly (380 uniform / 392
  skew at 4096; 256 / 267 at 1024). Synthetic 3-expert verification
  (buckets 64/128/64, `m=512, k=256`, variable live rows) is exact for
  q4/q5/q6/q4_h and within 4/1 ULP for q6_h/q5_h dense comparison. Real Qwen4
  4096-token weight runs (UD-Q4_K_XL shard 1, layers 0/16/24/40 covering all
  gate Q4_K/Q5_K x down Q5_K/Q6_K combinations) pass against ggml-exact double
  dequant: max gate/up error ~5e-4 (Q4_K) / ~8e-4 (Q5_K), down ~1e-4, zero
  padding exact, with 16-row bucket
  padding only 1.06× live rows at 4096 tokens and 1.22× at 1024 tokens.
  Throughput comparisons against Gufo must be made in the same clock window:
  see the contemporaneous real-weight table and retraction note below.
- `k_moe_combine_slots_f32`: top-k MoE combine after slot-scatter down:
  one thread per `(token, hidden)` sums `weights[token,k] * half(down[token*topk+k,
  hidden])` over `k<topk` into f32 `out[tokens, hidden]`. Uses the AMDGPU
  `ld_half_f32` device shim (`load half` + `fpext`); grid
  `(ceil(hidden/256), tokens)`. Verified against a double-precision weighted
  slot reference over every output element at 1024 and 4096 tokens
  (`max_err <= 3.2e-8`, `bad=0`). On gfx1151: 6 VGPR / 16 SGPR / 0 LDS / 0
  spills; bandwidth-bound scalar gather (0.24 ms at 1024 uniform, ~0.93 ms at
  4096 uniform; ~190 GB/s effective slot-read plus f32-write traffic at 4096).
  This completes the routed FFN kernel chain: paired Q4_K gate/up+SwiGLU →
  slot-scatter Q5_K/Q6_K down → top-k weighted combine. Residual add and
  shared-expert fusion remain in the surrounding model graph, not this kernel.
- `k_q4kf16_gate_up_swiglu_h`, `k_q4kf16_moe_gate_up_swiglu_h`,
  `k_q5kf16_gate_up_swiglu_h`, `k_q5kf16_moe_gate_up_swiglu_h`: paired
  Q4_K/Q5_K×F16 gate + up + SwiGLU workgroup kernels (256 threads / 8 waves,
  **64 rows × 128 tokens** tile, 178 VGPR / 32 SGPR dense, 179 VGPR / 38 SGPR
  MoE / 18,432 B LDS, 0 spills; Q5_K adds per-lane qh high-bit gather from
  the 32-byte qh block, giving 184 VGPR / 32 SGPR dense and 185 VGPR / 38 SGPR
  MoE with 0 spills).
  Each wave owns 8 gate/up row pairs interleaved in one 16-row WMMA A tile
  (rows 0..7 gate, 8..15 matching up); a block computes `grid x = ceil(m/64)`
  row blocks and `grid y = 128-token tiles`. Weights stay in registers: each
  lane holds one 16-byte chunk per nibble group (header + four code chunks of
  the next super-block prefetched one stage ahead), while activations are the
  only LDS stage (`[8][129] uint4`, 16,512 B; epilogue reuses the 18,432 B
  array). The MoE wrapper reads `bounds[expert+1]`, skips dead 16-token
  subtiles both in compute and in activation loads, and maps bucket rows to
  compact token rows through `rows_in` (negative entries skip the fetch). The
  epilogue computes `half(silu(gate) * up)` in registers (`v_exp_f32` + `fdiv`), transposes
  through LDS (144 B/token stride), and writes coalesced 128-bit **`[n, m]`
  F16** rows (dense wrapper) or compact slots via `rows_out` (MoE wrapper),
  ready to feed `k_q5kf16`/`k_q6kf16` down. Verified against
  separate GPU `k_q4kf16gemm_wmma` + CPU SwiGLU and the L1-aware
  double-precision reference across `1×1×256`, `1×1×0`, `17×23×512`,
  `128×64×256`, `135×77×512`, `256×256×1024`: `bad=0` (max F16 difference
  vs the separate tiled oracle 4 ULP, because the paired interleaved WMMA
  accumulates the two K16 halves of a K32 sub-block in the opposite order for
  odd row parities; double-precision error bound unchanged). Grouped MoE is
  bit-identical to per-expert dense (`E=3`, buckets `64/128/64`, `pad_nz=0`),
  chained into the Q5_K slot-scatter down kernel within 1 F16 ULP (the down
  shim's Gufo K-order differs from the dense shim's older order; synthetic
  identity maps; real route shares `row_slot` for pair `rows_out` and down
  `rows_in`/`rows_out`), and passes real-weight verification at 4096 and 1024
  tokens (uniform and skew, layers 0/16/24/40 covering Q4_K/Q5_K gate/up x
  Q5_K/Q6_K down) with padded bucket rows mapped to -1 and the mid/down
  sentinel tails verified untouched. Q5_K pairs match the separate dense Q5_K
  route within 1 F16 ULP on synthetic shapes (`bad_ulp=0`) and pass the
  double-precision real-weight check.
  Historical shape benchmarks (`4.09 ms / 33.6 TF` uniform 4096) were taken
  under a different GPU clock state; the current same-clock comparison to
  Gufo is in the real-weight section below.
- `k_q6kf16gemm_wmma`, `k_q6kf16gemm_wmma_h`: workgroup-level fused Q6_K×F16
  GEMM: `y[row,col] = sum_k dequant_q6k(a[row,k]) * f16(b[col,k])`. `a` is ggml
  row-major `block_q6_K` (210 bytes per 256 values; `k` multiple of 256), `b`
  is row-major F16 activations (`n` rows × `k` halfs). The base variant writes
  f32; `_h` is generated by the same `_half_output_variant` transform as Q4/Q5
  and writes F16 outputs (the form the MoE down projection consumes, matching
  Gufo's `__half*` down output and halving output traffic). 256-thread /
  8-wave **128×128** workgroup tile (1 row-tile × 8 token-tiles per wave),
  unpacking 6-bit codes (`ql | (qh << 4)`) and f16 scales into 25,728 B LDS
  with 1-stage software global prefetching and half-wave A dequantization
  (`v_perm_b32` + `v_pk_add_f16(-1056)` + `v_pk_mul_f16` exchanged via
  `v_permlanex16_b32`). Verified against a double-precision dequant reference
  across aligned, unaligned, and `k=0` shapes (`bad=0`; tolerance
  `5e-4*mag + 1e-4` for f32, `1.2e-3*mag + 1e-4` for `_h`). On gfx1151:
  156 VGPR, 32 SGPR, 25,728 B LDS, 0 spills.
- `k_q6kgemm_wmma`: fused Q6_K×Q8_0 GEMM: `y[row,col] = sum_k
  dequant_q6k(a[row,k]) * dequant_q8_0(b[col,k])`. `a` is ggml row-major
  `block_q6_K` (210 bytes per 256 values: ql[128], qh[64], int8 scales[16],
  f16 d; `k` multiple of 256), `b` is standard `block_q8_0` (34 bytes per 32
  values), output f32; 32x32 output tile (2x2 block of 16x16 WMMA tiles) per
  32-lane wave. An outer runtime loop walks Q6_K super-blocks and, once per
  super-block, all 32 lanes cooperatively copy the 32 output-row scale blocks
  (16 bytes each) and f16 d into LDS (first 160 i32 words); f16 d is read from
  LDS into registers for the 16 output rows once per super-block. An inner
  runtime loop walks the eight K32 sub-blocks, each with two 16-value Q6_K
  groups with their own scale. For each group the ql nibble and qh 2-bit
  field are selected dynamically, combined into 6-bit offset codes, rendered
  as signed i8 (-32..31) with packed byte-safe bit ops, and multiplied
  against the Q8_0 K16 fragments of both column tiles by signed INT8 WMMA
  ops (8 WMMA ops per K32 block for the 2x2 tiles). Scale bytes come from LDS
  (one i32 load plus variable byte shift per output row), and per-output-row
  f16 d, signed int8 group scale, and activation f16 scale are multiplied in
  f32 and accumulated in ascending group order. Verified against a
  double-precision dequant reference with full-range ql/qh bits and signed
  scales (max relative error ~5e-8, tolerance 1e-4*mag + 1e-5).

`retarget_llvm.cpp` builds both targets from the linked `blood build --emit ir`
module (`vulkan-kernel` / `amdgcn-kernel`). `build.sh` compiles the helper
against the Nix LLVM 22 dev/lib outputs before the kernel jobs start:

1. Follow the kernel's call graph and drop everything else; fail the build if
   the kernel reaches any host symbol (allocator, runtime, another effect).
2. Strip host attributes and `inlinehint` -> `alwaysinline`, then run the
   `always-inline,function(sroa,instcombine<no-verify-fixpoint>,simplifycfg)`
   pass pipeline in-process through LLVM's `PassBuilder` (with the target
   machine registered for the module triple) so wrappers disappear and
   directive arguments become constants.
3. Remove `launch_bounds(a, b)` and take the workgroup size from its constant
   argument (non-constant or missing -> build error).
4. Lower the `__vein_gpu_*` symbols:
   - Vulkan: `llvm.spv.flattened.thread.id.in.group` (LocalInvocationIndex),
     `llvm.spv.group.id.i32` (x or y), `llvm.spv.group.memory.barrier.with.group.sync`,
     `llvm.spv.wave.reduce.sum.i32`, `llvm.spv.wave.readlane.i32`, an
     addrspace(3) shared array, and per-binding-tag `getpointer` loads/stores.
     Byte loads are a u32 load plus shift/mask. Buffer pointers stay inside
     their binding branch: Vulkan logical addressing forbids selecting a
     pointer across branches (the SPIR-V backend crashes on it).
   - amdgcn: `llvm.amdgcn.workitem.id.x`, `workgroup.id.x`/`.y`,
     `fence syncscope("workgroup") release` + `s.barrier` + `fence syncscope("workgroup") acquire`
     (ensuring `s_waitcnt lgkmcnt(0)` before every `s_barrier` so LDS stores are visible across waves;
     the WMMA shims use the same fence pair around their per-stage barriers),
     `wave.reduce.add.i32`, `readlane.i32`,
     `llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16` (from `wmma_step2`,
     vector-loading four `<8 x i32>` fragments from addrspace(1) global memory
     and bitcasting to `<16 x i16>`, with four accumulators loaded/stored to
     the addrspace(3) shared array), `llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32`
     (from `wmma_step2_i8`, four `<4 x i32>` fragments and four i32
     accumulators in the same shared slots), an addrspace(3) shared array, and
     `inttoptr`/addrspace(1) accesses. The entry kernel takes real pointers and
     passes them as `i64` to the Blood kernel.
   - Entry ABI is derived directly from each Blood kernel's LLVM IR signature:
     leading `i64` parameters are bindings 0..N-1; trailing `i32`/`float`
     parameters come from one params binding at index N (u32 array, bitcast for
     `f32`), and `launch_bounds` sets the workgroup size. amdgcn passes them as
     ordinary kernel arguments.
   - `retarget_llvm.cpp emit-launchers` generates typed Blood Vulkan launchers in
     `blood_kernels_gen.blood` (`launch_k_*`); `build.sh` verifies the repo copy
     stays in sync with `kern.blood` (refresh with `UPDATE_LAUNCHERS=1`).
5. `exact_spv.py` marks float ALU ops `NoContraction`, fixes LLVM's `OpControlBarrier`
   semantics from SequentiallyConsistent (16) to AcquireRelease|WorkgroupMemory (0x108),
   and moves any `OpSelectionMerge`/`OpLoopMerge` scheduled before non-terminators to sit
   directly before the block's branch (required by Vulkan validation).
6. `check_spills/main.blood` runs in `build.sh` and `build_pure.sh` across every compiled `gfx1151` `.hsaco`
   via `llvm-readobj --notes` and fails the build if any kernel reports
   `vgpr_spill_count > 0` or `sgpr_spill_count > 0`.

LLVM 22.1.8 SPIR-V backend limits worked around: WorkgroupSize must be a
constant in Vulkan (the shim uses the launch_bounds constant instead of
`llvm.spv.workgroup.size`); `llvm.spv.subgroup.size`, `.subgroup.id`,
`.subgroup.local.invocation.id` and `.wave.ballot` crash or emit invalid
imports, so the wave kernel derives the first lane via `wave.readlane` and
avoids needing the subgroup size. amdgcn needs `undef` (not `zeroinitializer`)
for a static addrspace(3) global and allocas moved to addrspace(5) before
`opt`.

```sh
bash blood_gpu/build.sh OUT   # emits the SPIR-V kernels and gfx1151 hsaco kernels,
                              # including bf16/i8/q8/q8f16/q4k/q4kf16/q5kf16/q6k/q6kf16 WMMA (+ existing outputs)
./vein blood-blocksum OUT/blocksum.spv [n]        # or blocksum_wave.spv
./vein blood-i8gemm OUT/i8gemm.spv [M] [N] [K]    # defaults 64 64 64
./vein blood-f32sum OUT/f32sum.spv [n]             # defaults 65537
./vein blood-f32gemm OUT/f32gemm.spv [M] [N] [K] [TILE_M] [TILE_N]   # defaults 64 64 64 16 16
./vein blood-rmsnorm OUT/rmsnorm.spv [rows]        # defaults 64 (256-wide rows)
```

Vulkan host ABI: binding 0 = x (`u32[n]`), binding 1 = out (`u32[ceil(n/256)]`),
binding 2 = params (`i32` n), 256 threads per workgroup. Every block sum is
checked exactly against the CPU sum (inputs < 2^24 so no u32 block sum wraps):

| device | k_blocksum | k_blocksum_wave | k_i8gemm (64x64x64, 17x23x50) | k_f32sum (65537, 1000, 255) | k_f32gemm (64x64x64, 17x23x50) | k_rmsnorm (64, 1) |
|---|---|---|---|---|---|---|
| lavapipe | 0 bad, PASS | 0 bad, PASS | 0 bad, PASS | 0 bad, PASS | 0 bad, PASS | 0 bad, PASS |
| RADV gfx1151 | 0 bad, PASS | 0 bad, PASS | 0 bad, PASS | 0 bad, PASS | 0 bad, PASS | 0 bad, PASS |
| native HIP gfx1151 (hsaco) | 0 bad, PASS | 0 bad, PASS | 0 bad, PASS | 0 bad, PASS | 0 bad, PASS | 0 bad, PASS (100/100 stress) |
| native gfx1151 WMMA `k_bf16gemm_wmma` | — | — | — | — | — | 0 bad, PASS (64x64x64, 17x23x48, 1x1x16, 33x17x96, 128x64x128, 64x128x256, 256x256x256, 256x256x1024; 50/50 stress) |
| native gfx1151 INT8 WMMA `k_i8gemm_wmma` | — | — | — | — | — | 0 bad, PASS (64x64x64, 17x23x48, 1x1x16, 33x17x96, 128x64x128, 64x128x256, 256x256x256, 256x256x1024, 512x512x512, 256x512x2048; full-range i8; 50/50 stress) |
| native gfx1151 Q8_0 WMMA `k_q8gemm_wmma` | — | — | — | — | — | 0 bad, PASS (64x64x64, 17x23x96, 1x1x32, 33x17x128, 128x64x256, 64x128x512, 256x256x256, 256x256x1024, 512x512x512, 256x512x2048; varied signed f16 scales; 50/50 stress) |
| native gfx1151 Q4_K×Q8_0 WMMA `k_q4kgemm_wmma` | — | — | — | — | — | 0 bad, PASS (32x32x256, 16x16x256, 17x23x512, 1x1x256, 1x1x0, 33x17x768, 64x64x1024, 128x64x2048, 256x256x1024, 256x512x2048; relative tolerance 1e-4; 50/50 stress) |
| native gfx1151 Q6_K×Q8_0 WMMA `k_q6kgemm_wmma` | — | — | — | — | — | 0 bad, PASS (16x16x256, 32x32x256, 17x23x512, 1x1x256, 1x1x0, 33x17x768, 64x64x1024, 128x64x2048, 256x256x1024, 256x512x2048; signed scales; relative tolerance 1e-4; 50/50 stress) |
| native gfx1151 Q8_0×F16 WMMA `k_q8f16gemm_wmma` | — | — | — | — | — | 0 bad, PASS (1x1x32, 1x1x0, 3x5x32, 16x16x64, 17x23x96, 64x64x1024, 128x128x512, 256x512x2048; tolerance 5e-4*mag+1e-4; 50/50 stress 128x128x512) |
| native gfx1151 Q8_0×Q8_0 WMMA `k_q8q8gemm_wmma` | — | — | — | — | — | 0 bad, PASS (1x1x32, 1x1x0, 3x5x32, 16x16x64, 17x23x96, 64x64x1024, 128x128x512, 256x512x2048, 512x512x512; bit-exact; 50/50 stress 128x128x512) |
| native gfx1151 Q4_K×F16 WMMA `k_q4kf16gemm_wmma` | — | — | — | — | — | 0 bad, PASS (1x1x256, 1x1x0, 3x5x256, 16x16x256, 128x128x512, 17x23x512, 33x17x768, 64x64x1024, 256x512x2048; tolerance 5e-4*mag+1e-4; 50/50 stress 128x128x512) |
| native gfx1151 Q4_K×F16 half-out `k_q4kf16gemm_wmma_h` | — | — | — | — | — | 0 bad, PASS (1x1x256, 17x23x512, 128x64x256, 256x64x256, 271x77x512, 256x256x1024; tolerance 1.2e-3*mag+1e-4) |
| native gfx1151 Q5_K×F16 WMMA `k_q5kf16gemm_wmma` | — | — | — | — | — | 0 bad, PASS (1x1x256, 1x1x0, 17x23x512, 256x64x256, 271x77x512, 256x256x1024; tolerance 5e-4*mag+1e-4; 50/50 stress 128x128x512) |
| native gfx1151 Q5_K×F16 half-out `k_q5kf16gemm_wmma_h` | — | — | — | — | — | 0 bad, PASS (1x1x256, 17x23x512, 128x64x256, 256x64x256, 271x77x512, 256x256x1024; tolerance 1.2e-3*mag+1e-4) |
| native gfx1151 grouped MoE `k_q4/q5/q6kf16_moe_wmma` (+`_h`) | — | — | — | — | — | 0 bad, PASS: q4/q5/q6/q4_h bit-identical vs per-expert dense on E=3 padded buckets 64/128/64, m=512, k=256; q6_h/q5_h within 4/1 F16 ULP (slot kernels bit-identical to Gufo RoutedDownF16Kernel) |
| native gfx1151 MoE slot combine `k_moe_combine_slots_f32` | — | — | — | — | — | 0 bad, PASS: every `(token, hidden)` matches double-weighted slot sum for real Qwen4 weights at 1024/4096 tokens, uniform+skew, layers 0/16 (max_err ≤ 3.2e-8) |
| native gfx1151 paired Q4_K gate+up+SwiGLU `k_q4kf16[_moe]_gate_up_swiglu_h` | — | — | — | — | — | 0 bad, PASS: <=4 ULP vs separate GPU gate/up + CPU SwiGLU (1x1x256, 1x1x0, 17x23x512, 128x64x256, 135x77x512, 256x256x1024; same double-ref error); bit-identical MoE + zero-pad + q5_h FFN chain within 1 ULP |
| native gfx1151 real Qwen4-35B-A3B weights (UD-Q4_K_XL shard 1, layers 0/16/24/40) | — | — | — | — | — | 0 bad, PASS: real Q4_K/Q5_K gate/up + Q5_K/Q6_K down (both F16 output), 1024/4096 tokens uniform+skew, ggml-exact double dequant reference (max ~5e-4 Q4_K / ~8e-4 Q5_K gate, ~1e-4 down); pad_nz=0; 16-row buckets 1.06x/1.22x live |
| native gfx1151 Q6_K×F16 WMMA `k_q6kf16gemm_wmma` | — | — | — | — | — | 0 bad, PASS (1x1x256, 1x1x0, 3x5x256, 16x16x256, 128x128x512, 17x23x512, 64x64x1024, 256x512x2048; tolerance 5e-4*mag+1e-4; 50/50 stress 128x128x512) |
| native gfx1151 Q6_K×F16 half-out `k_q6kf16gemm_wmma_h` | — | — | — | — | — | 0 bad, PASS (128x128x256, 256x64x1024; tolerance 1.2e-3*mag+1e-4; bit-identical MoE parity) |

Edge sizes n=1,255,256,257,4096,100000 pass for the tree kernel on both
Vulkan devices and n=65537 passes for both kernels everywhere above. GEMM
outputs are checked exactly against the CPU int32 dot product; byte operands
cover the full -128..127 range. The WMMA test uses nonnegative small-integer
BF16 operands (0..3) so every sum is exact in both the matrix unit and the CPU
reference; mixed-sign BF16 sums can differ from a serial CPU sum by ~1e-7 from
gfx1151 WMMA rounding.
Native runner (extend `native/run_native.cpp`):

```sh
CLR=/nix/store/5hxg4scxq7143gxyir24g8r2hp53c3dx-clr-7.2.4
DEVLIBS=/nix/store/19jjpyhf3s3g0gdgmz2r3svy66riwyf4-rocm-device-libs-22.0.0-rocm
HIP_PATH=$CLR ROCM_PATH=$CLR HIP_DEVICE_LIB_PATH=$DEVLIBS/amdgcn/bitcode \
  $CLR/bin/hipcc -O2 -ffp-contract=off blood_gpu/native/run_native.cpp -o run_native
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/blocksum.hsaco blocksum 65537
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/blocksum_wave.hsaco wave 65537
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/i8gemm.hsaco gemm 64 64 64
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/f32sum.hsaco f32sum 65537
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/f32gemm.hsaco f32gemm 64 64 64
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/rmsnorm.hsaco rmsnorm 64
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/bf16gemm_wmma.hsaco wmma 64 64 64
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/i8gemm_wmma.hsaco i8wmma 64 64 64
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q8gemm_wmma.hsaco q8wmma 64 64 64
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q8f16gemm_wmma.hsaco q8f16wmma 256 64 256
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q8f16gemm_wmma.hsaco q8f16bench 1024 4096 2048 100
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q8q8gemm_wmma.hsaco q8q8wmma 256 64 256
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q8q8gemm_wmma.hsaco q8q8bench 1024 4096 2048 100
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q4kgemm_wmma.hsaco q4kwmma 64 64 256
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q4kf16gemm_wmma.hsaco q4kf16wmma 256 64 256
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q4kf16gemm_wmma.hsaco q4kf16bench 1024 4096 2048 100
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q5kf16gemm_wmma.hsaco q5kf16wmma 256 64 256
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q5kf16gemm_wmma.hsaco q5kf16bench 1024 4096 2048 100
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q4kf16gemm_wmma_h.hsaco q4kf16hwmma 256 64 256
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q4kf16gemm_wmma_h.hsaco q4kf16hbench 1024 4096 2048 100
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q5kf16gemm_wmma_h.hsaco q5kf16hwmma 256 64 256
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q5kf16gemm_wmma_h.hsaco q5kf16hbench 1024 4096 2048 100
# grouped multi-expert kernels: verification vs per-expert dense, bench, and 2-stage FFN bench
LD_LIBRARY_PATH=$CLR/lib ./moe_group_bench OUT verify
LD_LIBRARY_PATH=$CLR/lib ./moe_group_bench OUT bench 256 128 512 2048 80
LD_LIBRARY_PATH=$CLR/lib ./moe_group_bench OUT bench 256 128 2048 512 80
LD_LIBRARY_PATH=$CLR/lib ./moe_group_bench OUT ffnbench 256 128 2048 512 80
# native Q6_K half output: ./run_native OUT/q6kf16gemm_wmma_h.hsaco q6kf16hwmma 128 128 256
# real Qwen4-35B-A3B weights: verify/bench all gate Q4_K/Q5_K x down Q5_K/Q6_K combos (layers 0/16/24/40, F16 output)
LD_LIBRARY_PATH=$CLR/lib ./moe_group_bench OUT realverify SHARD1 4096
LD_LIBRARY_PATH=$CLR/lib ./moe_group_bench OUT realverify SHARD1 1024
LD_LIBRARY_PATH=$CLR/lib ./moe_group_bench OUT realbench SHARD1 1024 80
LD_LIBRARY_PATH=$CLR/lib ./moe_group_bench OUT realbench SHARD1 4096 80
# interleaved A/B against another module directory (cancels clock drift)
VEIN_AB_DIR=OTHER_OUT LD_LIBRARY_PATH=$CLR/lib ./moe_group_bench OUT realbench SHARD1 4096 80
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q6kgemm_wmma.hsaco q6kwmma 64 64 256
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q6kf16gemm_wmma.hsaco q6kf16wmma 256 64 256
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q6kf16gemm_wmma.hsaco q6kf16bench 1024 4096 2048 100
```

Host-symbol rejection is exercised with a synthetic kernel that calls
`__blood_alloc`: the build stops with `kernel reaches host symbol __blood_alloc:
not allowed in device code`. A missing/non-constant `launch_bounds` fails too.

Static gfx1151 build facts: most kernels use the shared 4096 B static LDS
array (`group_segment_fixed_size`, 1024 i32; tree kernels only touch the first
256 slots); the F16 WMMA kernels have dedicated static LDS allocations
(`k_q8q8gemm_wmma`: 10880 B, `k_q8f16gemm_wmma`: 12864 B,
`k_q4kf16gemm_wmma`: 18560 B, `k_q4kf16[_moe]_gate_up_swiglu_h`: 18432 B,
`k_q5kf16gemm_wmma`: 25728 B, `k_q6kf16gemm_wmma`: 25728 B
(plus their `_h` variants).
All kernels use wavefront 32 with no spills; blocksum: 4 VGPR / 10 SGPR and 9 `s_barrier`;
blocksum_wave: 10 VGPR / 10 SGPR and 2 `s_barrier`; i8gemm: 32 VGPR / 22 SGPR
and 2 `s_barrier`; f32sum: 2 `s_barrier` and one NoContraction `OpFAdd`;
f32gemm: 34 VGPR / 17 SGPR, 2 `s_barrier`, 2 NoContraction float ops;
rmsnorm: 10 VGPR / 14 SGPR, 9 `s_barrier`, 18 NoContraction float ops;
bf16gemm_wmma (2x2 K-loop): 83 VGPR / 18 SGPR, 4
`v_wmma_f32_16x16x16_bf16`, 8 `global_load_b128` per K block, no spills; the
per-lane 128-byte accumulator block uses all 1024 words of the 4096 B LDS array
but is read/written only once per call. i8gemm_wmma (2x2 K-loop): 59 VGPR / 18
SGPR, 4 `v_wmma_i32_16x16x16_iu8`, 4 `global_load_b128` per K block, no
spills. q8gemm_wmma (2x2): 168 VGPR / 21 SGPR, 0 static LDS (the final
accumulator store/read is optimized into registers), 8 `v_wmma_i32_16x16x16_iu8`
per K32 block (two per 16x16 tile), no spills. q4kgemm_wmma (2x2): 243 VGPR /
30 SGPR, 4096 B static LDS, no spills; unrolled 8 sub-blocks per Q4_K
super-block, 96 static `v_wmma_i32_16x16x16_iu8` (12 per K32 sub-block: eight
for the 2x2 nibble dots and four for the column `sum(qa)`), 16 `ds_load_b128`
scale-row loads per Q4_K block (hoisted out of the sub-block unroll after the
cooperative scale staging), one `ds_store_b128`. Current `q4kgemm_wmma` emits
163 VGPR / 25 SGPR, 64 static `v_wmma_i32_16x16x16_iu8` and 128 `v_dot4`
instructions, 0 spills. `q8f16gemm_wmma` (256×64 workgroup, 8 waves): 140 VGPR / 18 SGPR, 12864 B LDS,
16 static `v_wmma_f32_16x16x16_f16`, 6 `global_load_b128` + 2 `global_load_d16_b16`,
no spills; latest post-fence run `512×1024×2048` 27.87 TF, `1024×4096×2048` 25.70 TF.
`q8q8gemm_wmma` (256×64 workgroup, 8 waves): 174 VGPR / 22 SGPR, 10880 B LDS,
16 static `v_wmma_i32_16x16x16_iu8`, 12 `ds_load_b128`, 0 spills; 25.5 TF at
1024×4096×2048.
`q4kf16gemm_wmma` / `_moe_wmma` (256×64 workgroup, 8 waves, live_j guards):
169 VGPR / 26–27 SGPR, 18560 B LDS, 32 static `v_wmma_f32_16x16x16_f16`, no
spills; latest post-fence run `512×1024×2048` 28.19 TF, `1024×4096×2048`
28.53 TF (earlier pre-fence runs up to 33.3 TF; measure-to-measure clocks vary).
`q4kf16_moe_gate_up_swiglu_h` / `q4kf16_gate_up_swiglu_h` (64×128 paired
gate+up+SwiGLU, 8 waves): 178 VGPR / 32 SGPR dense, 179 VGPR / 38 SGPR MoE,
18432 B LDS, 128 static
`v_wmma_f32_16x16x16_f16`, 32 `v_exp_f32`, 9 `s_barrier`, 0 spills; weights
decoded from register-resident code chunks, only activations staged in LDS.
`q5kf16gemm_wmma` / dense `_h` / f32 `_moe_wmma` (128×128 workgroup, 8 waves,
live_j guards): 154 VGPR / 31 SGPR, 25728 B LDS, 16 static
`v_wmma_f32_16x16x16_f16`, no spills; `q5kf16_moe_wmma_h` (register-weight
slot-scatter with `rows_in`): 162 VGPR / 36 SGPR, 17408 B LDS, 0 spills.
`f16gemm_wmma` (64×128, 8 waves, BK=2): 170 VGPR / 19 SGPR, 40960 B LDS,
0 spills; bit-identical to Gufo `UnquantizedF16Gemm` on the router/ssm_ab
shapes and small odd shapes. `q6kf16gemm_wmma` /
dense `_h` / f32 `_moe_wmma` (128×128, 8 waves, live_j guards): 156 VGPR /
32 SGPR, 25728 B LDS, 16 static `v_wmma_f32_16x16x16_f16`, no spills;
`q6kf16_moe_wmma_h` (register-weight slot-scatter with `rows_in`): 167 VGPR /
33 SGPR, 17408 B LDS, 0 spills. The slot-scatter epilogue reuses the LDS array in two 64-token
halves (`[token][136-row padded]` half scratch) and issues four 16-byte global
stores per thread per half instead of 64 scalar b16 stores, guarded by
`rows_out` and live-token bounds. Reducing from 2 row-tiles x 4 token-tiles to 1 row-tile x 8
token-tiles kept accumulators at 8x8 floats per lane, cut VGPRs, and halved
weight decode per output at wide buckets. q6kgemm_wmma (2x2, LDS
scale/d staging): 148 VGPR / 28 SGPR, 4096 B LDS, 8 static
`v_wmma_i32_16x16x16_iu8`, 13 static `global_load_b128`, no spills; two nested
runtime loops and LDS staging keep it below the 256 VGPR limit (the first 2x2
without LDS staging was 189 VGPR and slower). Interleaved native medians
(15x4 launches): `256x512x2048` 0.157 ms vs 0.221 ms for the 1x1 kernel;
`512x512x512` 0.064 vs 0.141 ms; `1024x1024x1024` 0.381 vs 0.735 ms. Small
grids still favor 1x1: `64x64x1024` 0.069 vs 0.033 ms, `256x256x1024` 0.068
vs 0.051 ms.

Real Qwen4-35B-A3B MoE layer benchmark (UD-Q4_K_XL shard 1, real weights, 256
experts/top-8, same uniform/skew routing stream as `gufo_host` `moe-bench`).
Clocks on this shared GPU swing short medians by 1.3–1.6×, so the earlier 4096
“Blood faster than Gufo” table is superseded; keep the GPU meter quiet and
re-measure before making absolute claims. `pair+down` excludes the separate
combine kernel (~0.21–0.25 ms at 1024, ~0.90–1.16 ms at 4096).

**Row-map input change (2026-12-27):** MoE pair and down kernels now take
`rows_in` and skip padded rows instead of reading the padded bucket buffer on
every row block. In a controlled same-module comparison at 1024 tokens (only
harness input mapping changed; pair output verified identical):

| pair kernel (1024) | padded read (2 runs) | compact `rows_in` (2 runs) |
|---|---:|---:|
| uniform | 1.80–1.90 ms | 1.68–1.72 ms |
| skew | 1.99–2.06 ms | 1.84–1.86 ms |

The Q5_K slot-scatter down kernel also dropped from 1.235→1.112 ms
(uniform) in the quiet window after skipping padded activation loads; under
load both old/new varied ~1.2–1.4 ms. At 4096 padding is only 1.06× live rows,
so row maps are performance-neutral within noise (~4.0–4.2 ms pair, ~2.9–3.0
ms down). The MoE pair wrapper now also scatters its F16 output directly into
compact slots via `rows_out`, removing the padded `[n, FF]` intermediate and
feeding the down kernel from the same slot buffer; verification covers
sentinel tails around both intermediate and output slot buffers.

In an alternating Blood/Gufo window on the shared GPU (load ~8, short
medians; ratios only indicative), Blood `realbench chain` vs Gufo `moe-bench`
`both slots`: 1024 uniform L0 3.21–3.27 vs 3.43–3.46 ms; 1024 skew L0
3.57–3.59 vs 3.56–3.82 ms; 4096 uniform L16 Q6_K 6.97 vs 7.11 ms; 4096 skew
L16 Q6_K 7.26 vs 7.57 ms. These are within roughly ±5–10%, consistent with
parity; tile geometry and tile counts match Gufo (128-token tiles; 380/392 at
4096, 256/267 at 1024; 16-row buckets pad 1.06×/1.22× live rows).

Within-Blood interleaved A/B (`VEIN_AB_DIR`, same process, 40 reps) of the new
register-weight scatter kernels against the previous LDS-staged kernels:
1024 q5 down 1.18 vs 1.21 ms, q6 1.27 vs 1.28 ms; 4096 q5 down 2.88 vs
3.08 ms (~6–8% faster), q6 3.23 vs 3.45 ms (~6% faster). An earlier rejected
register-weight attempt was slower because it lacked the vectorized
slot-scatter epilogue and reloaded header/qh/scales every stage; it also
swapped K16 halves on odd rows (20/131k outputs differed by ≤2 F16 ULP). The
new kernels map B quarters and weight chunks by `half_id` exactly as the dense
kernels do, verify bit-for-bit against them (`verify` bad=0), and pass
real-weight `realverify` at 1024/4096 tokens (uniform+skew, layers 0/16,
bad=0, sentinel padding untouched). `VEIN_AB_DIR=<module-dir-B>` on
`moe_group_bench realbench` runs interleaved A/B timings of two hsaco
directories in the same process; both directories must have the same kernel
ABI and output layout.

Q5_K high-bit gather in the paired gate/up and MoE down shims now uses a direct
masked shift — `((qh >> sb32) & 0x01010101) << 4` — instead of the earlier
multiply/shift/spread chain. It produces identical 5-bit codes (verified
bit-for-bit against the previous kernels and all reference checks), removing
160 static SASS instructions from the MoE pair kernel and 48 from the MoE down
kernel; interleaved real-weight down A/B is ~1-2% faster for Q5_K (4096
3.27-3.32 ms new vs 3.31-3.35 ms old) and the pair change is neutral.
Splitting the 16-byte weight header load across the two partner lanes was also
tried and rejected: both lanes' duplicate loads hit the same cache lines (no
bandwidth to recover), and the extra `v_permlanex16` exchange cost ~1-3% in a
controlled same-process A/B.

**MoE down lane mapping (2026-12-28):** Q5_K/Q6_K slot-scatter down now follows
Gufo's `RoutedDownF16Kernel` lane mapping, `f_c = half_id ^ (sub_lane & 1)` with
fixed K32 B quarters (`sub_lane + {0, 258}`), and Q6_K kept the zero bias FMA
operand. Real Qwen4-35B-A3B weights/routing at 4096 tokens matched Gufo
bit-for-bit over 67,108,864 outputs for both Q5_K and Q6_K (uniform and skew);
synthetic `verify` passes with exact q4/q5/q6/q4_h and dense-order q6_h/q5_h
within 4/1 F16 ULP. VGPR dropped to 160 (Q5_K) / 166 (Q6_K) with 0 spills. In
same-process real-weight A/B against the pre-change shim, interleaved medians
were q5 2.413 vs 2.871 ms (skew) and q6 2.742 vs 3.265 ms (uniform); direct
interleaved Gufo comparison on the shared GPU had vein equal or faster
(q5 2.679 vs 2.716, q6 3.029 vs 3.607 uniform; q5 2.939 vs 3.174, q6 3.274 vs
3.866 skew). A two-stage ping-pong loop rewrite was tried and reverted
(slower: 2.507 vs 2.285 ms Q5_K, 177 vs 160 VGPR).
Full-model checks on `long.i32` with the new kernels: top1 matched Gufo baseline
at both N=1024 (748, logit 23.0874 vs 23.0993) and N=4096 (321, logit 25.5255
vs 25.5368); `decode-gen N=1024 K=16` generated the same 16 token IDs as
baseline (Blood teacher-forced prefill agreement 16/16, baseline 15/16).
Current N=4096 last-sample hash is `17511036006614925126` (full logits
`15196733038750128831`); the earlier documented `12908493355752779822` /
`10411345115650449594` hashes predate the lane remap. Full-model hashes change
slightly at the ULP level as expected; top1 is unchanged.


Two further memory-path experiments on the paired gate/up kernel were rejected
by same-process A/B on the gfx1151 card:
- `!nontemporal` (`slc dlc`) on weight loads: ~1.4–1.5× slower because it
  bypassed the cache-line reuse across adjacent rows/chunks.
- Issuing the next-superblock weight prefetch at `g0` instead of `g3`: neutral
  for memory-bound 1024-token-like loads (+1%) and only ~+2.8% on Q5_K at
  full 128-token buckets, while adding 12–14 VGPR (179→191, 185→199), so the
  simpler single prefetch point was kept.

The routed FFN chain is now verified end to end at the kernel level:
Q4_K/Q5_K×F16 paired gate/up+SwiGLU reads compact token activations via `rows_in`
and writes compact F16 slots `[tokens*topk, FF]` via `rows_out`, Q5_K/Q6_K
slot-scatter down reads those slots via `rows_in` and writes compact F16
slots `[tokens*topk, HID]` via `rows_out`, and `k_moe_combine_slots_f32`
produces weighted `[tokens, HID]`; both the
sampled double-dequant down outputs (`bad=0`) and all combine outputs
(`bad=0`, max_err ≤ 3.2e-8) pass at 1024 and 4096 tokens for uniform/skewed
routing on layers 0/16/24/40.

Panel-layout FFN variants (2026-12-27): `k_q4kf16_moe_gate_up_panel_h` /
`k_q5kf16_moe_gate_up_panel_h` write SwiGLU output in Gufo's in-place
expert-order 64-column panel layout (`RoutedPanelAt`), and
`k_q5kf16_moe_panel_h` / `k_q6kf16_moe_panel_h` read that layout directly and
scatter F16 rows to slots with `rows_out`. Arithmetic matches the slot path
bit for bit (`panelab` `bad=0` over 67M outputs, all gate/down combos,
uniform+skew, 1024/4096 tokens); spill gate: gate 172/178 VGPR, down
161/166 VGPR, 0 spills. Same-process interleaved timing:
`./moe_group_bench OLD panelab SHARD 4096 20 NEW` (OLD has the slot kernels,
NEW the panel kernels); gate ~1-2% faster, down ~0.5-1% faster at uniform
routing.

The same chain is wired into the full 40-layer Qwen4 prefill in
`gufo_host/blood_ffn.hip.cpp` and exercised end to end with `model stream`
(1088 tokens, `tokens.i32`, scalar f32 reference at stride 64): all layers
and layers 0..39 complete with Blood FFN enabled, no kernel-load/launch
fallback errors, and logits vs the f32 reference report mean KL 0.1074
(worst 0.1074, top1 agreement 1/1) versus the Gufo-FFN baseline 0.0783
(top1 0/1) on the single reference sample; per-layer residual deviation
from the f32 reference averages 0.1095 (max 0.2383) with Blood versus 0.1146
(max 0.2390) baseline. Stream compute was 380.5 ms vs 378.5 ms baseline in
that shared-GPU window (timing indicative only).

The host integration is committed as `b1d4781` (`gufo_host/blood_ffn.hip.cpp`,
`shim.cpp`, `build.sh`) and its full-model checks report: `decode-gen N=1024
K=16` identical 16/16 tokens; `decode-check N=1024` top1 6507 with mean KL
0.0236 (Gufo baseline 0.0146; Gufo's own int8 budget 0.037); resident prefill
N=1024 at 317-323 ms vs Gufo 322-332 ms (~1-2% faster), N=4096 at 1094-1147
ms vs Gufo 1089-1135 ms (parity within noise). Stage profile at N=4096:
Blood gate 4.32 ms/call (Gufo 4.51), Q5_K down 3.17 (Gufo 2.62), Q6_K down
3.37 (Gufo 3.40). Remaining measured gap is Q5_K down.

Dense-kernel update (gfx1151, 2026-12-27): the register-weight
`k_q8f16reg_wmma` kernel (Gufo RegW-style 256x128 tile, grouped token raster,
weights in registers, double-buffered 32 KiB activation LDS, output token-major
`[n, m]`) now matches or beats Gufo's `DenseF16Gemm` on the Qwen4 prefill
shapes (same-window paired `native/dense_regw_bench.cpp` runs, 220 VGPR, 98
SGPR, 0 spills):
- `2048x4096x512` 27.4 TF vs 25.4 (+7.8%);
- `8192x4096x256` 21.2 vs 21.1 (parity);
- `12288x4096x2048` 34.1 vs 34.3 (parity);
- `4096x4096x4096` 30.1 vs 23.2 (+30%);
- `2048x1024x4096` 34.2 vs 30.6 (+12%);
- `12288x1024x2048` 36.8 vs 36.4 (+1.2%);
- `2048x4096x4096` 28.8 vs 31.4 (-8%, still below Gufo).
Accuracy against Gufo is `bad=0` on all bench shapes (max relative ~7.6e-5),
including odd shapes `128x128x64`, `271x77x512`, `512x300x2048`.
Added Gufo's `row_group` pairing (when `m % 512 == 0`, neighbouring row tiles
run back to back and reuse the token tile's activation reads): paired
same-process old-vs-new runs on gfx1151 gave **+3.6-5.2%** on
`2048x4096x4096` (bringing it to ~0.90-0.93x Gufo), **+8-10%** on
`12288x4096x2048`, **+1.6-2.5%** on `4096x4096x4096`, **+1%** on
`12288x1024x2048`, and neutral (±2%) elsewhere, with bit-identical outputs
(`bad=0`, `diff_old_new=0`).
The pure-Blood `k_q8f16reg_wmma` stores each prefetched activation vector into
the next LDS double buffer immediately after loading it, keeping the global
loads at the loop head instead of sinking them to the barrier (193 VGPRs,
26 SGPRs, 0 spills; ~26-31 TF on `1024x4096x2048`, `bad=0` on all verify
shapes). It also takes an activation row stride (`stride` i32; 0 means `k`),
so the padded `ssm_out` rows (`k + 32` for batch >= 1024) run in pure Blood
too: on gfx1151 the 40-byte ABI matches Gufo `SsmOutGemm` at
`2048x4096x4096` (~36.7 vs 36.5 TF) and is faster at `1024x4096x4096`
(~35.7 vs 33.3 TF), with `bad=0` against Gufo. The earlier 256x64
`k_q8f16gemm_wmma` remains as the transposed `[m,n]` variant;
`gufo_host/blood_dense.hip.cpp` routes both contiguous and padded Q8_0xF16
prefill calls to `k_q8f16reg_wmma` when `VEIN_BLOOD_DENSE_DIR` points at its
`.hsaco` (36-byte contiguous ABI is still accepted for legacy builds).

Limits: one fixed 1024-element workgroup array (4096 B, reused as u32/i32/f32);
scalar u32/i32/byte/f32 ops only (no f32 vector/wave/e4m3 ops, no atomics);
exact f32 divide/sqrt on Vulkan require f64 support on the device; Vulkan
buffer indices truncate to i32 in `getpointer`; i8gemm/f32gemm are scalar 16x16
tiled and untuned; WMMA is gfx1151-only (LLVM 22's SPIR-V backend exposes no
cooperative-matrix intrinsics), assumes row-major BF16/i8 inputs with `k` a
multiple of 16, keeps four accumulators per lane in registers across the K
loop (marshalled through shared memory once at entry/exit because Blood 0.0.19
rejected SIMD service args/returns), and is not tuned beyond 2x2 tiling.
Q4_K×Q8_0 WMMA is 2x2 tiled, supports only Q4_K weights × Q8_0 activations
with `k` multiple of 256, stages scale fields in LDS, and uses `v_dot4` for
activation sums; its 163 VGPR / wave limits occupancy on tiny grids.
Q8_0×Q8_0 WMMA has a 256×64 workgroup tile with `k` multiple of 32, applies
per-K32 f32 block scales after exact INT8 WMMA dots, and is bit-exact to the
ascending-block CPU reference (174 VGPR / wave; not tuned beyond the 8-wave
tile).
Q8_0×F16 and single-matrix Q4_K×F16 are prefill-oriented 256×64 workgroup
tiles (8 waves, each wave 2 row-tiles × 4 token-tiles); Q5_K×F16 and Q6_K×F16
are 128×128 workgroup tiles (8 waves, 1 row-tile × 8 token-tiles); the paired
Q4_K gate+up kernel is a 64×128 workgroup tile (8 waves, 8 gate/up row pairs
interleaved in one 16-row WMMA tile, weights in registers). They support only
quantized rows `m` × row-major f16 rows `n` with `k` a multiple of 32 for Q8_0
or 256 for Q4_K/Q5_K/Q6_K, use 12864 B / 18560 B / 25728 B / 25728 B / 18432 B
LDS, and are not yet tuned per output shape or compared against a pinned
engine baseline for single-matrix shapes (output is `[m,n]`, i.e. transposed
relative to a weights-by-tokens linear output, so the caller chooses operand
order). `k_q4kf16gemm_wmma_h`, `k_q5kf16gemm_wmma_h`, and the paired gate+up
kernel write row-major `[n,m]` F16 outputs instead. The paired kernel's
interleaved tile swaps the two K16 half-accumulations for odd row parities,
which can move an F16 result by up to 4 ULP relative to the separate tiled
route while preserving the same double-precision error bound. Their measured throughput
is a microbenchmark, not an end-to-end inference claim. Q6_K WMMA is 2x2 tiled with
LDS-stage scale/d, supports only Q6_K weights × Q8_0 activations with `k`
multiple of 256, and its 148 VGPR / wave still loses to the 1x1 kernel on
small output grids; activation f16 scales and B fragments are still loaded per
K32 block from global memory. INT8 WMMA accumulates in i32 with the intrinsic's
clamp bit set; test shapes stay well inside i32 range. LLVM's SPIR-V
subgroup-size builtins are unusable, so any kernel needing them must derive
them from shared memory or wave operations.

Single-prefill fused-SSM comparison (gfx1151): on Qwen4's `ssm_in` projection
shape (`m=12288, n=4096, k=2048`), `k_q8f16reg_wmma` measured 7.723 ms (26.7
TF), matching Gufo's fused `DenseF16SsmGemm` at 7.724 ms (26.7 TF); Gufo's
plain `DenseF16Gemm` was 7.452 ms (27.7 TF). Splitting fused `ssm_in` into
Blood dense + `gdn_unconv` therefore gives no single-prefill win; the packed
prefill server path keeps the split projection because it shares weights
across requests.

**RADV verification (gfx1151)**: `just test-lavapipe` also passes with
`LAVAPIPE_ICD=<mesa>/share/vulkan/icd.d/radeon_icd.x86_64.json` for all six
cooperative SPIR-V kernels (`blocksum`, `blocksum_wave`, `i8gemm`, `rmsnorm`,
`f32gemm`, `f32sum`), including partial/non-square shapes (`n=1000`,
`96x80x128`, `rows=17`) with `bad=0`.
