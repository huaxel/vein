# [compiler] Emit NoContraction and exact f32 div/sqrt for SPIR-V kernels

**Problem**

Vulkan gives drivers legal freedom that breaks bit-exact parity with Blood on the CPU:

- **Reassociation/contraction.** Undecorated float ops may be contracted or reassociated. Mesa
  (lavapipe) computed `(x*x - y*y) + cx` as `(x*x + cx) - y*y`; the prototype found this by
  emulating candidate rewrites against GPU mismatch counts. LLVM's SPIR-V backend never emits
  `NoContraction`, so `vein/blood_gpu/exact_spv.py` post-processes every float op to add it.
- **Divide and sqrt precision.** Vulkan allows 2.5 ulp for f32 `/` and `sqrt` (RADV uses
  `v_rcp_f32`, `v_rsq_f32`/`v_sqrt_f32`). Blood's `/` and `sqrt` therefore differ from IEEE.
  The prototype replaces them with correctly rounded helpers: f64 estimate plus an exact test
  against neighbouring f32 midpoints (midpoint * f32 and midpoint^2 are exact in f64). Verified on
  CPU: 0 mismatches over 20M random divide pairs (incl. subnormals and close exponents) and over
  all 2,139,095,041 non-negative f32 for sqrt. `gfx1151` needs `f64` for this path.

**Proposed behavior**

- Emit `NoContraction` (fast-math flag / SPIR-V decoration) on every floating-point operation in
  SPIR-V kernels by default, matching Blood's host `-ffp-contract=off` semantics.
- Provide correctly rounded `f32` divide and sqrt for GPU targets (either compiler-lowered or a
  documented `std` helper kernels can call), using f64 where the target has it (AMDGCN gfx1151,
  SPIR-V with `Float64` capability) and a documented fallback otherwise.
- Keep the fast path opt-in (e.g. an explicit fast-math attribute) rather than default.

**Acceptance**

- A Blood kernel computing `(x*x - y*y) + cx` on lavapipe matches CPU bit-for-bit for a large
  random input set; a mutant body still fails.
- `a / b` and `sqrt(a)` match IEEE f32 on lavapipe/RADV over the prototype's test corpus (or a
  documented subset if the driver lacks f64).
- No Python post-processing is needed to get exact results.

**Alternatives**

- Accept driver-dependent rounding and relax vein's bit-exact tests — loses the parity guarantee that catches kernel bugs.
- Keep `exact_spv.py` + `simd_shim.py` post-processing — works but depends on private IR and LLVM 22.

**Likely PR scope**

`compiler/llvm` SPIR-V emission flags/decorations, `std` math helpers or compiler lowering for
exact div/sqrt, tests in `compiler/llvm` + `compiler/emit`.
