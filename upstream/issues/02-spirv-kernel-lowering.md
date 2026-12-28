# [compiler] Lower Blood slices and checked arithmetic for SPIR-V kernels

**Problem**

Blood's normal lowering emits constructs the LLVM SPIR-V backend cannot legalize or select, so
non-trivial Blood kernels cannot reach Vulkan SPIR-V without a Python IR rewrite stage
(`vein/blood_gpu/lanes.py`, `simd_shim.py`). Reproduced on `v0.0.25` IR from real kernels:

1. **Slices / generic pointers.** Blood slices are `(ptr, len)` with pointer arithmetic on generic
   pointers. Vulkan's logical addressing forbids that; LLVM 21/22's SPIR-V backend crashes in
   "legalize bitcast" on a bounds-checked loop over two slices (`k_dot`). On AMDGCN the same
   slices lower fine as flat pointers.
2. **Checked integer arithmetic.** Blood keeps overflow checks in scalar and vector code:
   `llvm.sadd.with.overflow.v8i32` / `ssub.with.overflow` + `llvm.vector.reduce.or.v8i1` -> trap.
   The SPIR-V backend cannot select `with.overflow`.
3. **Saturating casts and NaN tests.** `to_i32` emits `llvm.fptosi.sat`, which the backend marks
   `SaturatedConversion` (a Kernel-only capability decoration, invalid for Vulkan Shader).
   `x != x` becomes `fcmp uno` -> `OpUnordered`, also Kernel-only.
4. **Traps.** `__blood_trap_*` + `unreachable` cannot become a GPU trap (a device trap hangs the
   queue); kernels need a defined failure channel (e.g. an error buffer/flag the host reads).

**Proposed behavior**

For GPU targets, lower these in the compiler rather than post-processing IR:

- Slices: lower slice indexing to explicit base-pointer + offset arithmetic in the target's
  address space (or a kernel-safe bounds check), with no generic-pointer bitcasts; emit
  `alloca` in the private address space for AMDGCN (addrspace(5)).
- Checked arithmetic: either lower `with.overflow` to plain ops + explicit overflow test (the
  prototype's sign-rule expansion was checked exhaustively on 8-bit analogues), or provide a
  documented kernel arithmetic mode (e.g. `@overflow(wrap)` / a target default) so kernels can opt
  out of checks without changing host semantics.
- Saturating casts: lower `fptosi.sat` to compares + selects on GPU targets (no
  `SaturatedConversion` decoration).
- NaN tests: lower `fcmp uno` to bitwise/ordered comparisons that SPIR-V Shader supports.
- Traps: a kernel trap writes a failure flag (or calls a target hook) and returns; never an
  infinite/hanging device trap. Document the contract.

**Acceptance**

- A bounds-checked `k_dot`-style loop over two slices compiles to valid SPIR-V
  (`spirv-val --target-env vulkan1.3`) and runs on lavapipe bit-identical to CPU.
- `k_q8`-style integer SIMD kernel (saturating `to_i32`, overflow-checked add, `any` mask) compiles
  without the Python rewrite and matches CPU output; a flipped overflow test sets the failure flag.
- AMDGCN output keeps slices working and puts allocas in addrspace(5) with no private stack memory
  for the tested kernels.

**Alternatives**

- Keep the Python IR rewrite stage (`lanes.py`, `simd_shim.py`) — works today but locks vein to `blood$` symbol naming and LLVM 22 quirks.
- Disable all checks in kernels via a blanket flag — loses the trap-on-overflow contract vein's tests rely on.

**Likely PR scope**

`compiler/llvm` lowering passes gated on GPU targets, `compiler/ir`/check support for the kernel
arithmetic mode, tests in `compiler/llvm` + `compiler/emit`.
