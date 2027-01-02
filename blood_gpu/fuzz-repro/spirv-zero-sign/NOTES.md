# Reproducer

The sign of a zero float result is not declared preserved in Blood SPIR-V.

    let f0: f32 = f32.from_bits(std.gpu.ld_u32(a, gid))
    std.gpu.st_i32(out, gid, (f0 * 0.0f32).to_bits())

Input word 0 is 0x80800000, that is -2^-126. IEEE-754 with round-to-nearest
gives -0.0 for a negative value times +0.0. Measured 2027-01-01 on fram:

| lane | slot 0 |
| --- | --- |
| Blood x86 build (--cpu) | 0x80000000 (-0.0) |
| SPIR-V on llvmpipe, Mesa 26.3.3 | 0x00000000 (+0.0) |
| SPIR-V on RADV, Mesa 26.3.3 | 0x00000000 (+0.0) |
| AMDGCN on gfx1151 through HIP | 0x80000000 (-0.0) |

The multiply is not folded away; spirv-dis shows
    %57 = OpBitcast %float %56
    %58 = OpFMul %float %57 %float_0
    %59 = OpBitcast %uint %58
Vulkan guarantees the sign of a zero only when the module declares
OpExecutionMode SignedZeroInfNanPreserve (VK_KHR_shader_float_controls),
which these modules do not declare. So this is a missing declaration, not a
miscompilation. The same class shows up for subnormals: a subnormal times two
returns zero on both Vulkan devices and is kept on gfx1151 and on x86.

The fuzzer therefore refuses zero and subnormal float results by default, and
--float-signed-zeros and --float-denormals bring them back into scope. This
reproducer is kept because a SPIR-V target that declared the execution mode,
or a driver that preserved the sign unconditionally, would make the case
comparable, and then it would be a real disagreement to chase.

Rebuild it with --float-signed-zeros in scope, or by running out.bin against
expected.txt as described above.

lane: spv
outcome: mismatch
detail: slot 0: expected 0x80000000 (-0.0) got 0x00000000 (+0.0)
entry: k_fuzz_0, words: 2, grid: 1 x 1, local: 64

## Rebuild and rerun from this directory

```sh
# SPIR-V: set VK_ICD_FILENAMES to lvp_icd.x86_64.json (lavapipe), or to
# radeon_icd.x86_64.json (RADV) and hold the GPU lock as below
blood build --target spirv-vulkan --release fuzz.main -o fuzz.spv
spv_kernel_run fuzz.spv k_fuzz_0 1 1 64 2 in.bin out.bin
# AMDGCN lane, inside the GPU lock
BLOOD_CC=<rocm>/bin/clang blood build --target amdgcn-amd-amdhsa \
  --cpu gfx1151 --release fuzz.main -o fuzz.hsaco
flock -x /tmp/vein-gpu.lock hip_kernel_run fuzz.hsaco k_fuzz_0 1 1 64 2 in.bin out.bin
```

Both runners are built from tools/spv_kernel_run.c and tools/hip_kernel_run.cpp; expected.txt holds the model's words.

