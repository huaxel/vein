# Blood functions as GPU kernels (prototype)

Blood has no GPU target (`blood build --target amdgcn-amd-amdhsa` or
`spirv64-unknown-unknown` fail with `cannot resolve native inputs`), but it
compiles through LLVM, and its internal function bodies come out of
`blood build --emit ir` as plain LLVM IR. This directory turns them into
GPU kernels without hand-editing the Blood code:

1. `kern/kern.blood`: the Blood source (`k_saxpy`: `a * x + y`; `k_dot`: a
   bounds-checked loop over two slices).
2. `blood build kern.main --release --emit ir`: host LLVM IR.
3. `retarget.py`: copies the `blood$kern_kern.k_*` bodies verbatim, strips
   x86-only function attributes, and appends the only hand-written code, a
   launch shim (thread id and buffer bindings in, Blood function call).
   - amdgcn: Blood's `alloca`s move to addrspace(5); `__blood_trap_bounds`
     becomes `llvm.trap`; the trap's host site record becomes null.
   - vulkan: scalar functions only (see limits).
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
  shared memory (skew = 256), two barriers per K step. Each product and add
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
  service calls are avoided because Blood 0.0.19's effect lowering rejects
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
  (8-wave) 256×64 tile architecture (2 row-tiles × 4 token-tiles per wave),
  unpacking 5-bit codes (`low_nibble | (qh_bit << 4)`) and f16 
  `<scale, bias>` pairs into 26,752 B LDS (16,384 B codes: 4 chunks/row for the
  two sub-blocks × two thread halves; 2,048 B scales; 8,320 B activations) with
  1-stage software global prefetching (reusing `qh`/`scales`/`d` across all 4
  stages per super-block) and half-wave A dequantization (`v_perm_b32` +
  `v_pk_add_f16(-1024)` + `v_pk_fma_f16` exchanged via `v_permlanex16_b32`).
  Verified against a double-precision dequant reference across aligned,
  unaligned, and `k=0` shapes (`bad=0`, tolerance `5e-4*mag + 1e-4`); 50/50
  stress at 128×128×512. On gfx1151: 181 VGPR, 22 SGPR, 26,752 B LDS, 0
  spills; measures 24.0 TF at 512×4096×2048 and 24.9 TF at 1024×4096×2048
  (idle GPU, 200 reps).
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
  `k_q5kf16_moe_wmma_h`, `k_q6kf16_moe_wmma`: grouped multi-expert variants
  reusing the dense 256×64 workgroup tiles. `a` holds `experts` matrices of
  `m` rows; `b` is a compact padded token matrix (each expert bucket padded to
  64 rows with zero rows); `tiles[blockIdx.y] = expert | (tile_index << 16)`
  and `bounds[expert]` gives the bucket start in `b`/`y`; output is `[m, n]`
  (or F16 for `_h`). Verified bit-for-bit against the per-expert dense
  kernels on 3 experts with padded buckets 64/128/64 (`m=512, k=256`,
  variable live rows) for all five kernels. Uniform 4096-token throughput
  (`E=256, rows=128`): Q4_K half gate/up **3.30 ms / 20.8 TF** per matrix
  (Gufo routed pair 4.78 ms); Q5_K half down `2048×512` 4.69 ms / 14.7 TF;
  Q6_K down 5.40 ms / 12.7 TF. Same-shape dense baselines (one shared weight
  matrix) are 2.44 ms / 28.1 TF for Q4_K half gate and 5.10 / 5.36 ms for
  Q5_K/Q6_K down, so per-expert weight reads dominate at small buckets.
- `k_q6kf16gemm_wmma`: workgroup-level fused Q6_K×F16 GEMM: `y[row,col] = sum_k
  dequant_q6k(a[row,k]) * f16(b[col,k])`. `a` is ggml row-major `block_q6_K`
  (210 bytes per 256 values; `k` multiple of 256), `b` is row-major F16
  activations (`n` rows × `k` halfs), output f32. Uses the same 256-thread
  (8-wave) 256×64 tile architecture (2 row-tiles × 4 token-tiles per wave),
  unpacking 6-bit codes (`ql | (qh << 4)`) and f16 scales into 26,752 B LDS
  with 1-stage software global prefetching (reusing `ql`/`qh` across both
  nibble halves and `scales`/`d` across all 4 stages of each super-block) and
  half-wave A dequantization (`v_perm_b32` + `v_pk_add_f16(-1056)` +
  `v_pk_mul_f16` exchanged via `v_permlanex16_b32`). Verified against a
  double-precision dequant reference across aligned, unaligned, and `k=0`
  shapes (`bad=0`, tolerance `5e-4*mag + 1e-4`); measures 21.8 TF at
  512×1024×2048, 22.2 TF at 512×4096×2048, and 24.3 TF at 1024×4096×2048 on
  gfx1151 (190 VGPR, 23 SGPR, 26,752 B LDS, 0 spills).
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

`retarget.py` builds both targets from the linked `blood build --emit ir`
module (`vulkan-kernel` / `amdgcn-kernel`):

1. Follow the kernel's call graph and drop everything else; fail the build if
   the kernel reaches any host symbol (allocator, runtime, another effect).
2. Strip host attributes and `inlinehint` -> `alwaysinline`, then run LLVM 22
   `opt -passes='always-inline,function(sroa,instcombine<no-verify-fixpoint>,simplifycfg)'`
   so wrappers disappear and directive arguments become constants.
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
   - `retarget.py emit-launchers` generates typed Blood Vulkan launchers in
     `blood_kernels_gen.blood` (`launch_k_*`); `build.sh` verifies the repo copy
     stays in sync with `kern.blood` (refresh with `UPDATE_LAUNCHERS=1`).
5. `exact_spv.py` marks float ALU ops `NoContraction`, fixes LLVM's `OpControlBarrier`
   semantics from SequentiallyConsistent (16) to AcquireRelease|WorkgroupMemory (0x108),
   and moves any `OpSelectionMerge`/`OpLoopMerge` scheduled before non-terminators to sit
   directly before the block's branch (required by Vulkan validation).
6. `check_spills.py` runs in `build.sh` across every compiled `gfx1151` `.hsaco`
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
./vein blood-f32gemm OUT/f32gemm.spv [M] [N] [K]   # defaults 64 64 64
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
| native gfx1151 grouped MoE `k_q4/q5/q6kf16_moe_wmma` (+`_h`) | — | — | — | — | — | 0 bad, PASS: bit-identical vs per-expert dense on E=3 padded buckets 64/128/64, m=512, k=256 (q4/q5/q6 + q4_h/q5_h) |
| native gfx1151 Q6_K×F16 WMMA `k_q6kf16gemm_wmma` | — | — | — | — | — | 0 bad, PASS (1x1x256, 1x1x0, 3x5x256, 16x16x256, 128x128x512, 17x23x512, 64x64x1024, 256x512x2048; tolerance 5e-4*mag+1e-4; 50/50 stress 128x128x512) |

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
# grouped multi-expert kernels: verification vs per-expert dense, then bench
LD_LIBRARY_PATH=$CLR/lib ./moe_group_bench OUT verify
LD_LIBRARY_PATH=$CLR/lib ./moe_group_bench OUT bench 256 128 512 2048 80
LD_LIBRARY_PATH=$CLR/lib ./moe_group_bench OUT bench 256 128 2048 512 80
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q6kgemm_wmma.hsaco q6kwmma 64 64 256
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q6kf16gemm_wmma.hsaco q6kf16wmma 256 64 256
LD_LIBRARY_PATH=$CLR/lib ./run_native OUT/q6kf16gemm_wmma.hsaco q6kf16bench 1024 4096 2048 100
```

Host-symbol rejection is exercised with a synthetic kernel that calls
`__blood_alloc`: the build stops with `kernel reaches host symbol __blood_alloc:
not allowed in device code`. A missing/non-constant `launch_bounds` fails too.

Static gfx1151 build facts: most kernels use the shared 4096 B static LDS
array (`group_segment_fixed_size`, 1024 i32; tree kernels only touch the first
256 slots); the 256×64 workgroup F16 WMMA kernels have dedicated static LDS
allocations (`k_q8q8gemm_wmma`: 10880 B, `k_q8f16gemm_wmma`: 12864 B, `k_q4kf16gemm_wmma`: 18560 B,
`k_q5kf16gemm_wmma`: 26752 B, `k_q6kf16gemm_wmma`: 26752 B).
All kernels use wavefront 32 with no spills; blocksum: 4 VGPR / 10 SGPR and 9 `s_barrier`;
blocksum_wave: 10 VGPR / 10 SGPR and 2 `s_barrier`; i8gemm: 32 VGPR / 22 SGPR
and 2 `s_barrier`; f32sum: 2 `s_barrier` and one NoContraction `OpFAdd`;
f32gemm: 33 VGPR / 17 SGPR, 2 `s_barrier`, 2 NoContraction float ops;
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
`q4kf16gemm_wmma` (256×64 workgroup, 8 waves): 173 VGPR / 22 SGPR, 18560 B LDS,
32 static `v_wmma_f32_16x16x16_f16`, no spills; latest post-fence run
`512×1024×2048` 28.19 TF, `1024×4096×2048` 28.53 TF (earlier pre-fence runs up
to 33.3 TF; measure-to-measure clocks vary).
`q5kf16gemm_wmma` (256×64 workgroup, 8 waves): 181 VGPR / 22 SGPR, 26752 B LDS,
32 static `v_wmma_f32_16x16x16_f16`, 16 `ds_load_b128` + 8 `ds_store_b128`,
no spills. `q6kf16gemm_wmma` (256×64 workgroup, 8 waves): 190 VGPR / 23 SGPR, 26752 B LDS,
32 static `v_wmma_f32_16x16x16_f16`, 20 `global_load_b128` + 4 `global_load_d16_b16`,
no spills; latest post-fence run `512×1024×2048` 27.57 TF,
`1024×4096×2048` 30.30 TF. q6kgemm_wmma (2x2, LDS
scale/d staging): 148 VGPR / 28 SGPR, 4096 B LDS, 8 static
`v_wmma_i32_16x16x16_iu8`, 13 static `global_load_b128`, no spills; two nested
runtime loops and LDS staging keep it below the 256 VGPR limit (the first 2x2
without LDS staging was 189 VGPR and slower). Interleaved native medians
(15x4 launches): `256x512x2048` 0.157 ms vs 0.221 ms for the 1x1 kernel;
`512x512x512` 0.064 vs 0.141 ms; `1024x1024x1024` 0.381 vs 0.735 ms. Small
grids still favor 1x1: `64x64x1024` 0.069 vs 0.033 ms, `256x256x1024` 0.068
vs 0.051 ms.

Limits: one fixed 1024-element workgroup array (4096 B, reused as u32/i32/f32);
scalar u32/i32/byte/f32 ops only (no f32 vector/wave/e4m3 ops, no atomics);
exact f32 divide/sqrt on Vulkan require f64 support on the device; Vulkan
buffer indices truncate to i32 in `getpointer`; i8gemm/f32gemm are scalar 16x16
tiled and untuned; WMMA is gfx1151-only (LLVM 22's SPIR-V backend exposes no
cooperative-matrix intrinsics), assumes row-major BF16/i8 inputs with `k` a
multiple of 16, keeps four accumulators per lane in registers across the K
loop (marshalled through shared memory once at entry/exit because Blood 0.0.19
rejects SIMD service args/returns), and is not tuned beyond 2x2 tiling.
Q4_K×Q8_0 WMMA is 2x2 tiled, supports only Q4_K weights × Q8_0 activations
with `k` multiple of 256, stages scale fields in LDS, and uses `v_dot4` for
activation sums; its 163 VGPR / wave limits occupancy on tiny grids.
Q8_0×Q8_0 WMMA has a 256×64 workgroup tile with `k` multiple of 32, applies
per-K32 f32 block scales after exact INT8 WMMA dots, and is bit-exact to the
ascending-block CPU reference (174 VGPR / wave; not tuned beyond the 8-wave
tile).
Q8_0×F16, Q4_K×F16, Q5_K×F16 and Q6_K×F16 WMMA are prefill-oriented 256×64
workgroup tiles (8 waves, each wave 2 row-tiles × 4 token-tiles), support only
quantized rows `m` × row-major f16 rows `n` with `k` a multiple of 32 for Q8_0
or 256 for Q4_K/Q5_K/Q6_K, use 12864 B / 18560 B / 26752 B / 26752 B LDS, and
are not yet tuned per output shape or compared against a pinned engine
baseline (output is `[m,n]`, i.e. transposed relative to a weights-by-tokens
linear output, so the caller chooses operand order). `k_q4kf16gemm_wmma_h`
and `k_q5kf16gemm_wmma_h` write row-major F16 outputs instead. Their measured throughput
is a microbenchmark, not an end-to-end inference claim. Q6_K WMMA is 2x2 tiled with
LDS-stage scale/d, supports only Q6_K weights × Q8_0 activations with `k`
multiple of 256, and its 148 VGPR / wave still loses to the 1x1 kernel on
small output grids; activation f16 scales and B fragments are still loaded per
K32 block from global memory. INT8 WMMA accumulates in i32 with the intrinsic's
clamp bit set; test shapes stay well inside i32 range. LLVM's SPIR-V
subgroup-size builtins are unusable, so any kernel needing them must derive
them from shared memory or wave operations.
