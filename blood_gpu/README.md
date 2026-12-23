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
- No thread ids, barriers, shared memory or matrix (WMMA/coopmat)
  intrinsics are reachable from Blood source, so a real GEMM kernel cannot
  yet be written in Blood: the shim supplies indices, and anything
  cooperative would need Blood-side intrinsics.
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
redundantly per lane, and there is still no Blood access to shared memory
or the matrix units, which a GEMM needs.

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
