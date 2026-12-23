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
rm -rf "$work"
echo "built $out/saxpy_blood.spv $out/blood.hsaco"
