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
# AMD gfx1151
echo 'void f(void){}' > "$work/e.c"
"$ROCM/clang" --target=amdgcn-amd-amdhsa -mcpu=gfx1151 -nogpulib -S -emit-llvm "$work/e.c" -o "$work/e.ll"
dl=$(sed -n 's/^target datalayout = "\(.*\)"/\1/p' "$work/e.ll")
python3 -I "$here/retarget.py" amdgcn "$shard" "$dl" "$out/blood_amdgcn.ll"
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
rm -rf "$work"
echo "built $out/saxpy_blood.spv $out/blood.hsaco $out/simd8.spv $out/simd8.hsaco"
