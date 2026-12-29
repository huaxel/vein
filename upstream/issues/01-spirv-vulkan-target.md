# [compiler] Add a Vulkan SPIR-V compute target

**Problem**

Blood targets only its 18 machine profiles; there is no way to compile a Blood function to a
Vulkan SPIR-V compute module. On `v0.0.25`, `blood build --target spirv64-unknown-unknown` fails
with `unrecognized target`; `dev` (`fed349c15`) still has only `LlvmTarget`'s 18 rows in
`compiler/codegen/target_profile.blood`.

For `vein` (Strix Halo `gfx1151`, Vulkan/RADV), Vulkan is the baseline backend. Today
`vein/blood_gpu` compiles Blood with `--emit ir` for the host, extracts internal bodies with
`retarget_llvm.cpp`, adds a hand-written LLVM SPIR-V entry shim (descriptor bindings via
`llvm.spv.resource.handlefrombinding`, thread id via `llvm.spv.thread.id`), then runs `llc` with
the LLVM 22 SPIR-V backend. It works on lavapipe and RADV for scalar kernels, but depends on
private IR naming and a Python post-processor.

**Proposed behavior**

A GPU compute target and a kernel entry contract that emits a validated SPIR-V module directly:

```sh
blood build kernels.main --target spirv64-unknown-vulkan -o kernels.spv
# or --emit spv; exact spelling accepted by LLVM's SPIR-V triple should be chosen by the design
```

Minimum for a first PR:

- Target profile row/list entry and canonical triple accepted by `Target.parse` / `--target`
  (`compiler/drive_core/target.blood`, `compiler/codegen/target_profile.blood`).
  Vulkan SPIR-V has no host executable link step; `--emit ir` and object/SPIR-V output must not
  try to produce a host executable or link libc.
- A kernel entry (see #267 `@gpu_kernel`) that emits a SPIR-V entry point, with a documented way to
  declare descriptor-set/binding numbers for global buffers and push constants (the prototype maps
  binding `N` to descriptor binding `N`; design should not hardcode set 0 accidentally).
- Emit target datalayout/triple for `spirv` and invoke the SPIR-V backend with the same Clang/LLVM
  already probed; validate the output with `spirv-val --target-env vulkan1.3`.
- Host-free kernel body: no host runtime/TLS/`setjmp` and no link to `@export` wrappers.

Out of scope for the first PR (separate issue drafts):
- slices / generic pointer arithmetic — issue 02
- `with.overflow` / `fptosi.sat` lowering — issue 02
- `NoContraction` and exact div/sqrt — issue 03
- `simd<T,N>` lane mapping — issue 05
- WMMA/cooperative matrix — issue 06

**Acceptance**

- A minimal scalar kernel (`a * x + y`) compiles to `.spv`, passes `spirv-val`, and runs on
  lavapipe (Mesa CPU Vulkan) bit-identical to the CPU result; a mutant body still fails.
- `blood build --emit ir --target spirv...` emits SPIR-V-targeted IR with no host runtime symbols.
- Compiling twice with the same inputs is deterministic, and a target-less build is unchanged.
- Documentation `docs/targets.md` lists the target and supported `--emit` values.

**Alternatives**

- Keep the out-of-tree `--emit ir` + Python retarget (works, but locks vein to `blood$` symbol
  naming and LLVM 22's SPIR-V quirks).
- Depend on LLVM 22's SPIR-V backend only and accept its current restrictions (blocks slices and
  exact IEEE; needs issue 02/03 work anyway).

**Likely PR scope**

`TargetArch.Spirv` + `ObjFormat`/`EmitKind` handling, `TARGET_PROFILES`/triple parser, emit path
for SPIR-V objects, kernel entry emission, `spirv-val` test in `compiler/llvm` + `compiler/emit`.
