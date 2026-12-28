Prepared comment for **#267** (not posted yet):

---

A second user, `vein` (a Blood-native Qwen4 inference lab for AMD Strix Halo `gfx1151` on Vulkan/RADV and ROCm/HIP), has confirmed the same gaps on `v0.0.25` and adds detail from real kernels:

- `blood build --target amdgcn-amd-amdhsa --cpu gfx1151 -o k.hsaco` fails at `--target` (`unrecognized target 'amdgcn-amd-amdhsa'`; `LlvmTarget` and `TARGET_PROFILES` in `compiler/codegen/target_profile.blood` have 18 rows) and at `--cpu` (`unknown flag '--cpu'`; CPU selection today is only ambient `BLOOD_CPU`).
- The prototype (`vein/blood_gpu`) has to use `blood build --emit ir`, copy internal `blood$kern_kern.k_*` bodies, strip host attributes, and append a shim. It runs on real hardware: scalar/slice kernels on `amdgcn`, SIMD-lane kernels (`simd<f32,8>`, integer q8), and WMMA Q4_K/Q5_K/Q6_K MoE kernels for `gfx1151`.
- Things we hit that are not explicit in the issue text:
  - `@export` wrappers carry host runtime (TLS arena, trap-site pointers, `setjmp`), so only the internal bodies are device-safe; device code needs a runtime-free entry point.
  - Blood emits checks that the SPIR-V backend cannot select directly (`llvm.sadd.with.overflow.v8i32`, `llvm.fptosi.sat`), and generic-pointer slices crash LLVM's SPIR-V legalization; AMDGCN lowers slices but needs `alloca` in addrspace(5).
  - Exact IEEE matters for parity: the prototype has to add `NoContraction` to every SPIR-V float op and replace `/` and `sqrt` with correctly rounded helpers; `gfx1151` needs `f64` for that.
  - Vein's kernel surface (`GpuDev`: tid/ntid/bid, sync, launch_bounds, scalar/vector shared and global load/store, fdiv/sqrt/rsqrt, wave sum/readlane, WMMA step, q8/q4k/q5k/q6k tiles) is a concrete candidate for the `std.gpu` API.

Suggested decomposition alongside this issue (drafts prepared locally; will open separately unless maintainers prefer keeping them here): Vulkan SPIR-V target, SPIR-V slice/checked-arith lowering, SPIR-V IEEE contraction/divide, `std.gpu` device primitives, `simd<T,N>` lane→subgroup lowering, WMMA/wave intrinsics, `--cpu` CLI flag.

Writing kernels in Blood is already proven out-of-tree on `gfx1151`; the remaining ask is native target/emission so the prototype scripts can be deleted.

---
