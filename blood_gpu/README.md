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
