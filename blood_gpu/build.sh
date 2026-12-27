#!/usr/bin/env bash
# Compile Blood functions (kern/kern.blood) into GPU kernels, GPU-free:
#   OUT/saxpy_blood.spv   Vulkan compute SPIR-V (LLVM 22 SPIR-V backend)
#   OUT/blood.hsaco       gfx1151 code object (ROCm LLVM 22 amdgcn backend)
# usage: blood_gpu/build.sh OUT_DIR
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "$1"); mkdir -p "$out"
ROCM=/nix/store/zzs6pj130ixb53698pr6khgvhddm6kdv-rocm-toolchain/bin
LLVM22=$(nix build --no-link --print-out-paths nixpkgs#llvmPackages_22.llvm | head -1)/bin
export PATH="$HOME/.blood/bin:$PATH" BLOOD_CC=$ROCM/clang
work=$(mktemp -d -t blood-gpu.XXXXXX)
cp "$here/kern/package.blood" "$here/kern/kern.blood" "$work/"
(cd "$work" && blood check >/dev/null && blood build kern.main --release --emit ir -o ir >/dev/null)
shard=$(grep -l 'kern_kern\.k_saxpy\$' "$work"/ir/*.ll | head -1)
# Vulkan
python3 -I "$here/retarget.py" vulkan "$shard" "$out/saxpy_vk.ll"
"$LLVM22/llc" -O2 -filetype=obj "$out/saxpy_vk.ll" -o "$out/saxpy_blood.spv"
nix shell nixpkgs#spirv-tools -c spirv-val --target-env vulkan1.3 "$out/saxpy_blood.spv"
# Cooperative Blood kernels: thread ids, workgroup memory, barriers, wave reduce (GpuDev service).
# Linked all-shards module -> reachable-callee closure (rejects host runtime) -> opt always-inline
# -> __vein_gpu_* device ops lowered to LLVM SPIR-V intrinsics.
"$LLVM22/llvm-link" "$work"/ir/*.ll -S -o "$work/all.ll" 2>/dev/null
COOP_KERNELS=(k_blocksum:blocksum k_blocksum_wave:blocksum_wave k_i8gemm:i8gemm k_f32sum:f32sum k_f32gemm:f32gemm k_rmsnorm:rmsnorm)
# WMMA matrix-unit kernel is native gfx1151/decode only (LLVM 22 SPIR-V has no coop-matrix intrinsic)
WMMA_KERNELS=(k_bf16gemm_wmma:bf16gemm_wmma k_i8gemm_wmma:i8gemm_wmma k_q8gemm_wmma:q8gemm_wmma k_q8f16gemm_wmma:q8f16gemm_wmma k_q8f16reg_wmma:q8f16reg_wmma k_q8q8gemm_wmma:q8q8gemm_wmma k_w8a8gemm_wmma:w8a8gemm_wmma k_q4kgemm_wmma:q4kgemm_wmma k_q4kf16gemm_wmma:q4kf16gemm_wmma k_q4kf16gemm_wmma_h:q4kf16gemm_wmma_h k_q4kf16_gate_up_swiglu_h:q4kf16_gate_up_swiglu_h k_q4kf16_moe_wmma:q4kf16_moe_wmma k_q4kf16_moe_wmma_h:q4kf16_moe_wmma_h k_q4kf16_moe_gate_up_swiglu_h:q4kf16_moe_gate_up_swiglu_h k_q4kf16_moe_gate_up_panel_h:q4kf16_moe_gate_up_panel_h k_q5kf16_gate_up_swiglu_h:q5kf16_gate_up_swiglu_h k_q5kf16_moe_gate_up_swiglu_h:q5kf16_moe_gate_up_swiglu_h k_q5kf16_moe_gate_up_panel_h:q5kf16_moe_gate_up_panel_h k_q5kf16gemm_wmma:q5kf16gemm_wmma k_q5kf16gemm_wmma_h:q5kf16gemm_wmma_h k_q5kf16_moe_wmma:q5kf16_moe_wmma k_q5kf16_moe_wmma_h:q5kf16_moe_wmma_h k_q5kf16_moe_panel_h:q5kf16_moe_panel_h k_q6kgemm_wmma:q6kgemm_wmma k_q6kf16gemm_wmma:q6kf16gemm_wmma k_q6kf16gemm_wmma_h:q6kf16gemm_wmma_h k_q6kf16_moe_wmma:q6kf16_moe_wmma k_q6kf16_moe_wmma_h:q6kf16_moe_wmma_h k_q6kf16_moe_panel_h:q6kf16_moe_panel_h k_moe_combine_slots_f32:moe_combine_slots_f32)
COOP_NAMES=()
for k in "${COOP_KERNELS[@]}"; do
  kname=${k%%:*}; outname=${k##*:}
  COOP_NAMES+=("$kname")
  BLOOD_GPU_OPT="$LLVM22/opt" python3 -I "$here/retarget.py" vulkan-kernel "$work/all.ll" "$kname" "$out/${outname}_vk.ll"
  "$LLVM22/llc" -O2 -filetype=obj "$out/${outname}_vk.ll" -o "$out/${outname}.raw.spv"
  nix shell nixpkgs#spirv-tools -c sh -c "spirv-dis '$out/${outname}.raw.spv' -o '$out/${outname}.raw.spvasm' && python3 -I '$here/exact_spv.py' '$out/${outname}.raw.spvasm' '$out/${outname}.spvasm' && spirv-as --target-env vulkan1.3 '$out/${outname}.spvasm' -o '$out/${outname}.spv' && spirv-val --target-env vulkan1.3 '$out/${outname}.spv'"
done
# Generate typed Blood Vulkan launchers directly from kernel IR and verify repo copy stays in sync
BLOOD_GPU_OPT="$LLVM22/opt" python3 -I "$here/retarget.py" emit-launchers "$work/all.ll" "$out/blood_kernels_gen.blood" "${COOP_NAMES[@]}"
gen_repo="$here/../blood_kernels_gen.blood"
if [[ "${UPDATE_LAUNCHERS:-0}" == "1" || ! -f "$gen_repo" ]]; then
  cp "$out/blood_kernels_gen.blood" "$gen_repo"
elif ! diff -u "$gen_repo" "$out/blood_kernels_gen.blood"; then
  echo "error: blood_kernels_gen.blood is out of sync with kern.blood; re-run with UPDATE_LAUNCHERS=1" >&2
  exit 1
fi
# AMD gfx1151
echo 'void f(void){}' > "$work/e.c"
"$ROCM/clang" --target=amdgcn-amd-amdhsa -mcpu=gfx1151 -nogpulib -S -emit-llvm "$work/e.c" -o "$work/e.ll"
dl=$(sed -n 's/^target datalayout = "\(.*\)"/\1/p' "$work/e.ll")
python3 -I "$here/retarget.py" amdgcn "$shard" "$dl" "$out/blood_amdgcn.ll"
for k in "${COOP_KERNELS[@]}" "${WMMA_KERNELS[@]}"; do
  kname=${k%%:*}; outname=${k##*:}
  BLOOD_GPU_OPT="$LLVM22/opt" python3 -I "$here/retarget.py" amdgcn-kernel "$work/all.ll" "$kname" "$dl" "$out/${outname}_amd.ll"
  "$ROCM/opt" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 "$out/${outname}_amd.ll" -o "$out/${outname}_amd.bc"
  "$ROCM/llc" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj "$out/${outname}_amd.bc" -o "$out/${outname}.o"
  "$ROCM/ld.lld" -shared "$out/${outname}.o" -o "$out/${outname}.hsaco"
  "$ROCM/llvm-objdump" -d --mcpu=gfx1151 "$out/${outname}.hsaco" > "$out/${outname}.gfx1151.s"
done
"$ROCM/opt" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 "$out/blood_amdgcn.ll" -o "$out/blood_amdgcn.bc"
"$ROCM/llc" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj "$out/blood_amdgcn.bc" -o "$out/blood.o"
"$ROCM/ld.lld" -shared "$out/blood.o" -o "$out/blood.hsaco"
"$ROCM/llvm-objdump" -d --mcpu=gfx1151 "$out/blood.hsaco" > "$out/blood.gfx1151.s"
# Blood simd<f32, 8> code, one SIMD lane per GPU lane (lanes.py)
"$LLVM22/llvm-link" "$work"/ir/*.ll -S -o "$work/all.ll" 2>/dev/null
rms=$(grep -oE 'blood\$kern_kern\.k_rms8\$[0-9a-f]+' "$work/all.ll" | head -1)
amax=$(grep -oE 'blood\$kern_kern\.k_absmax8\$[0-9a-f]+' "$work/all.ll" | head -1)
esc=$(grep -oE 'blood\$kern_kern\.k_escape8\$[0-9a-f]+' "$work/all.ll" | head -1)
q8=$(grep -oE 'blood\$kern_kern\.k_q8\$[0-9a-f]+' "$work/all.ll" | head -1)
q8s=$(grep -oE 'blood\$kern_kern\.k_q8_scale\$[0-9a-f]+' "$work/all.ll" | head -1)
"$LLVM22/llvm-extract" --recursive --func="$rms" --func="$amax" --func="$esc" --func="$q8" --func="$q8s" "$work/all.ll" -S -o "$work/simd.ll"
# inline Blood's std.simd helpers (inlinehint -> alwaysinline), then SSA over <8 x float>
sed -i -E 's/^(attributes #[0-9]+ = \{ )inlinehint/\1alwaysinline/' "$work/simd.ll"
# slp-vectorizer re-vectorises std's lane-by-lane helpers (abs, to_i32,
# to_f32), which would otherwise each cost 8 cross-lane reads after lowering
"$LLVM22/opt" -passes='always-inline,function(sroa,early-cse,instcombine,slp-vectorizer,instcombine,simplifycfg,dce)' "$work/simd.ll" -S -o "$work/simd.ssa.ll"
{ python3 -I "$here/lanes.py" "$work/simd.ssa.ll" k_rms8 rms8_lane
  python3 -I "$here/lanes.py" "$work/simd.ssa.ll" k_absmax8 absmax8_lane; } > "$out/lanes.ll"
python3 -I "$here/simd_shim.py" vulkan "$out/lanes.ll" "$out/simd_vk.ll"
"$LLVM22/opt" -passes='always-inline,function(instcombine,early-cse,dce)' "$out/simd_vk.ll" -S -o "$out/simd_vk.opt.ll"
"$LLVM22/llc" -O2 -filetype=obj "$out/simd_vk.opt.ll" -o "$out/simd8.raw.spv"
# Blood float ops are exact IEEE ops: mark them NoContraction for the driver
nix shell nixpkgs#spirv-tools -c sh -c "spirv-dis '$out/simd8.raw.spv' -o '$out/simd8.raw.spvasm' && python3 -I '$here/exact_spv.py' '$out/simd8.raw.spvasm' '$out/simd8.spvasm' && spirv-as --target-env vulkan1.3 '$out/simd8.spvasm' -o '$out/simd8.spv' && spirv-val --target-env vulkan1.3 '$out/simd8.spv'"
python3 -I "$here/simd_shim.py" amdgcn "$out/lanes.ll" "$dl" "$out/simd_amd.ll"
"$ROCM/opt" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 "$out/simd_amd.ll" -o "$out/simd_amd.bc"
"$ROCM/llc" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj "$out/simd_amd.bc" -o "$out/simd8.o"
"$ROCM/ld.lld" -shared "$out/simd8.o" -o "$out/simd8.hsaco"
"$ROCM/llvm-objdump" -d --mcpu=gfx1151 "$out/simd8.hsaco" > "$out/simd8.gfx1151.s"
# a loop with a group-uniform exit: Mandelbrot escape counts
python3 -I "$here/lanes.py" "$work/simd.ssa.ll" k_escape8 escape8_lane > "$out/escape_lanes.ll"
python3 -I "$here/simd_shim.py" vulkan:escape "$out/escape_lanes.ll" "$out/escape_vk.ll"
"$LLVM22/opt" -passes='always-inline,function(instcombine,early-cse,dce)' "$out/escape_vk.ll" -S -o "$out/escape_vk.opt.ll"
"$LLVM22/llc" -O2 -filetype=obj "$out/escape_vk.opt.ll" -o "$out/escape8.raw.spv"
# Blood float ops are exact IEEE ops: mark them NoContraction for the driver
nix shell nixpkgs#spirv-tools -c sh -c "spirv-dis '$out/escape8.raw.spv' -o '$out/escape8.raw.spvasm' && python3 -I '$here/exact_spv.py' '$out/escape8.raw.spvasm' '$out/escape8.spvasm' && spirv-as --target-env vulkan1.3 '$out/escape8.spvasm' -o '$out/escape8.spv' && spirv-val --target-env vulkan1.3 '$out/escape8.spv'"
python3 -I "$here/simd_shim.py" amdgcn:escape "$out/escape_lanes.ll" "$dl" "$out/escape_amd.ll"
"$ROCM/opt" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 "$out/escape_amd.ll" -o "$out/escape_amd.bc"
"$ROCM/llc" -O3 -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj "$out/escape_amd.bc" -o "$out/escape8.o"
"$ROCM/ld.lld" -shared "$out/escape8.o" -o "$out/escape8.hsaco"
# integer SIMD with Blood's overflow checks: ggml q8_0 quantisation
{ python3 -I "$here/lanes.py" "$work/simd.ssa.ll" k_q8 q8_lane
  python3 -I "$here/lanes.py" "$work/simd.ssa.ll" k_q8_scale q8_scale_lane; } > "$out/q8_lanes.ll"
python3 -I "$here/simd_shim.py" vulkan:q8 "$out/q8_lanes.ll" "$out/q8_vk.ll"
"$LLVM22/opt" -passes='always-inline,function(instcombine,early-cse,dce)' "$out/q8_vk.ll" -S -o "$out/q8_vk.opt.ll"
"$LLVM22/llc" -O2 -filetype=obj "$out/q8_vk.opt.ll" -o "$out/q8.raw.spv"
nix shell nixpkgs#spirv-tools -c sh -c "spirv-dis '$out/q8.raw.spv' -o '$out/q8.raw.spvasm' && python3 -I '$here/exact_spv.py' '$out/q8.raw.spvasm' '$out/q8.spvasm' && spirv-as --target-env vulkan1.3 '$out/q8.spvasm' -o '$out/q8.spv' && spirv-val --target-env vulkan1.3 '$out/q8.spv'"
# Automated register-spill gate across all gfx1151 code objects
python3 -I "$here/check_spills.py" "$ROCM/llvm-readobj" \
  "$out/blocksum.hsaco" "$out/blocksum_wave.hsaco" "$out/i8gemm.hsaco" \
  "$out/f32sum.hsaco" "$out/f32gemm.hsaco" "$out/rmsnorm.hsaco" "$out/bf16gemm_wmma.hsaco" "$out/i8gemm_wmma.hsaco" "$out/q8gemm_wmma.hsaco" "$out/q8f16gemm_wmma.hsaco" "$out/q8f16reg_wmma.hsaco" "$out/q8q8gemm_wmma.hsaco" "$out/w8a8gemm_wmma.hsaco" "$out/q4kgemm_wmma.hsaco" "$out/q4kf16gemm_wmma.hsaco" "$out/q4kf16gemm_wmma_h.hsaco" "$out/q4kf16_gate_up_swiglu_h.hsaco" "$out/q4kf16_moe_wmma.hsaco" "$out/q4kf16_moe_wmma_h.hsaco" "$out/q4kf16_moe_gate_up_swiglu_h.hsaco" "$out/q4kf16_moe_gate_up_panel_h.hsaco" "$out/q5kf16_gate_up_swiglu_h.hsaco" "$out/q5kf16_moe_gate_up_swiglu_h.hsaco" "$out/q5kf16_moe_gate_up_panel_h.hsaco" "$out/q5kf16gemm_wmma.hsaco" "$out/q5kf16gemm_wmma_h.hsaco" "$out/q5kf16_moe_wmma.hsaco" "$out/q5kf16_moe_wmma_h.hsaco" "$out/q5kf16_moe_panel_h.hsaco" "$out/q6kgemm_wmma.hsaco" "$out/q6kf16gemm_wmma.hsaco" "$out/q6kf16gemm_wmma_h.hsaco" "$out/q6kf16_moe_wmma.hsaco" "$out/q6kf16_moe_wmma_h.hsaco" "$out/q6kf16_moe_panel_h.hsaco" "$out/moe_combine_slots_f32.hsaco" \
  "$out/blood.hsaco" "$out/simd8.hsaco" "$out/escape8.hsaco"
rm -rf "$work"
echo "built $out/saxpy_blood.spv $out/blocksum.spv $out/blocksum_wave.spv $out/i8gemm.spv $out/f32sum.spv $out/f32gemm.spv $out/rmsnorm.spv $out/blocksum.hsaco $out/blocksum_wave.hsaco $out/i8gemm.hsaco $out/f32sum.hsaco $out/f32gemm.hsaco $out/rmsnorm.hsaco $out/bf16gemm_wmma.hsaco $out/i8gemm_wmma.hsaco $out/q8gemm_wmma.hsaco $out/q8f16gemm_wmma.hsaco $out/q8f16reg_wmma.hsaco $out/q8q8gemm_wmma.hsaco $out/w8a8gemm_wmma.hsaco $out/q4kgemm_wmma.hsaco $out/q4kf16gemm_wmma.hsaco $out/q4kf16gemm_wmma_h.hsaco $out/q4kf16_gate_up_swiglu_h.hsaco $out/q4kf16_moe_wmma.hsaco $out/q4kf16_moe_wmma_h.hsaco $out/q4kf16_moe_gate_up_swiglu_h.hsaco $out/q4kf16_moe_gate_up_panel_h.hsaco $out/q5kf16_gate_up_swiglu_h.hsaco $out/q5kf16_moe_gate_up_swiglu_h.hsaco $out/q5kf16_moe_gate_up_panel_h.hsaco $out/q5kf16gemm_wmma.hsaco $out/q5kf16gemm_wmma_h.hsaco $out/q5kf16_moe_wmma.hsaco $out/q5kf16_moe_wmma_h.hsaco $out/q5kf16_moe_panel_h.hsaco $out/q6kgemm_wmma.hsaco $out/q6kf16gemm_wmma.hsaco $out/q6kf16gemm_wmma_h.hsaco $out/q6kf16_moe_wmma.hsaco $out/q6kf16_moe_wmma_h.hsaco $out/q6kf16_moe_panel_h.hsaco $out/moe_combine_slots_f32.hsaco $out/blood.hsaco $out/simd8.spv $out/simd8.hsaco"
