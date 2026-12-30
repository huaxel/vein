<!-- Posted as https://github.com/anomalyco/blood/issues/11938 ([compiler] Add a Vulkan SPIR-V compute target alongside @kernel / std.gpu) -->

<!-- Security issue? Do not file it here. See .github/SECURITY.md. -->

**Problem**
`issue #267` and `pr #11844` cover NVPTX64 and AMDGCN/ROCm (qualify `owner/repo` if `#11844` is external), but Blood has no Vulkan SPIR-V compute target. `blood build --target spirv-unknown-vulkan` (or `spirv64-unknown-vulkan`) fails as an unrecognized target, forcing Vulkan compute users (RADV, `lavapipe`, MoltenVK) into separate GLSL/WGSL/C++ shaders or manual `--emit ir` rewrites.

Lowering real kernels in [`vein`](https://github.com/huaxel/vein/tree/feat/pure-blood-kernels) (`gfx1151`, RADV, and Mesa `lavapipe`) hit three blockers:

1. **Logical addressing & slices:** `(ptr, len)` generic-pointer bitcasts fail LLVM SPIR-V legalization under logical addressing.
2. **Unsupported ops & traps:** `sadd`/`ssub.with.overflow.*` fail selection; `fptosi.sat` emits Kernel-only `SaturatedConversion`; `fcmp uno` hits SPIR-V lowering/validation errors (confirm exact diagnostic); host traps (`__blood_trap_*` + `unreachable`) cannot safely abort a Vulkan queue.
3. **IEEE parity:** Drivers can contract/reassociate float ops (`lavapipe` rewrote `(x*x - y*y) + cx` to `(x*x + cx) - y*y`) and allow ~2.5 ULP error on `/` and `sqrt` (RADV `v_rcp_f32` / `v_sqrt_f32`), breaking parity with CPU Blood (`-ffp-contract=off`).

**Proposed behavior**
Add a Vulkan SPIR-V compute backend aligned with `#11844`'s `@kernel` / `@device` / `std.gpu` surface:

1. **Target & emission:** Add a Vulkan SPIR-V target profile (e.g., `spirv-unknown-vulkan` / `--emit=spv`, reconciled with `#11844` flags) with no host linking/libc/TLS/arena/`setjmp`, explicit descriptor-set/binding + push-constant layout, and `spirv-val --target-env vulkan1.3` compliance.
2. **Kernel lowering:** Lower slice indexing without generic-pointer bitcasts; lower `with.overflow` to plain ops + checks (respecting `@overflow(wrap)`); lower `fptosi.sat` and `fcmp uno` to Shader-legal ops without `SaturatedConversion`; report traps via a host-visible status flag/buffer and clean return.
3. **IEEE parity by default:** Emit `NoContraction` unless `@kernel(..., fast_math)` is set; support correctly rounded `f32` `/` and `sqrt` using `Float64` where available, with a documented fallback.

**Acceptance criteria**
- `saxpy` (scalar) and `dot` (bounds-checked slice) compile to `.spv`, pass `spirv-val --target-env vulkan1.3`, and match CPU Blood bit-for-bit on `lavapipe`.
- Saturating casts, checked integer math, and queue-safe trap reporting pass Shader validation.
- `(x*x - y*y) + cx`, `a / b`, and `sqrt(a)` match CPU IEEE `f32` by default on `lavapipe` and RADV (fallback documented).
- Existing host builds are unchanged.

**Alternatives**
- **Out-of-tree `--emit ir` rewriter:** Brittle against symbol naming and LLVM SPIR-V backend changes.
- **Hand-written WGSL/GLSL shaders:** Duplicates math/quantization code and drops shared CPU/GPU tests.

**Reference prototype**
[`huaxel/blood:feat/cli-cpu-flag`](https://github.com/huaxel/blood/tree/feat/cli-cpu-flag) (`b5f940a7e`, pre-`#11844` naming): passes `spirv-val --target-env vulkan1.3`; 6 cooperative kernels (`blocksum`, `blocksum_wave`, `i8gemm`, `rmsnorm`, `f32gemm`, `f32sum`, incl. non-square/partial shapes) pass with `bad=0` on `lavapipe` and RADV (`gfx1151`). Follow-up issues: `simd<T, N>` lane lowering, cooperative matrix, and wave ops.