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

`./vein blood-simd8 OUT/simd8.spv [groups] [sum]` checks every output bit
for bit against the same Blood source run on the CPU (x86 AVX2), 1,048,576
elements with zero groups, huge and tiny lanes:

| device (subgroup) | cross-lane sum | absmax8 | rms8 |
|---|---|---|---|
| lavapipe (8) | exact | exact | exact |
| RADV gfx1151 (64: 8 groups per subgroup, so `base` is exercised) | exact | exact | 256,423 / 1,048,576 differ, max 4 ulp |

The rms8 difference is not the lowering: RADV compiles `1 / sqrt(r)` to
`v_rsq_f32`, an approximation Vulkan permits (sqrt via inverse sqrt, divide
within 2.5 ulp); the cross-lane sum alone (`sum`) is exact on the same GPU.
Blood promises IEEE `/` and `sqrt`, so a Vulkan backend would need
correctly-rounded software div/sqrt to keep Blood's semantics. The native
gfx1151 build of the same lowering emits `v_div_scale/fmas/fixup` and
`v_sqrt_f32` with correction (compiled, not run).

Mutants: an off-by-one lane read fails (907,612 rms8 and 16,140 absmax8
mismatches on RADV), a reassociated sum fails, a lane id masked to 4 lanes
fails; `ogt` -> `oge` in absmax is equivalent (|x| ties are bit-equal).

Limits: straight-line functions over <8 x float> only (no loops, branches
or integer vectors yet), a group must be 8 aligned lanes of one subgroup,
Blood's std scalarises some ops (`abs`), so absmax8 computes |x| 8x
redundantly per lane, and there is still no Blood access to shared memory
or the matrix units, which a GEMM needs.
