#!/usr/bin/env bash
# Verify the cooperative (Vulkan SPIR-V) pure-Blood kernels on a real GPU.
#
# `just test-lavapipe` runs the same kernels on Mesa lavapipe, a CPU driver.
# This script runs them on the GPU that is actually present, through RADV, so
# the Vulkan lowering is checked on hardware rather than on a software driver.
# It builds the SPIR-V kernels and the host runner, then runs the same shapes.
#
# usage: blood_gpu/verify_radv.sh [OUT_DIR]
# env:   RADV_ICD      ICD json to use (default: radeon_icd from nixpkgs#mesa)
#        BLOOD         compiler for the host runner (default: blood on PATH)
#        BLOOD_CC      C compiler for the kernel build (default: nixpkgs clang)
#        LIBRARY_PATH  directory holding libvulkan (default: nixpkgs loader)
set -euo pipefail
if [ "$#" -gt 1 ]; then
  echo "usage: blood_gpu/verify_radv.sh [OUT_DIR]" >&2
  exit 2
fi

here=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$here")
if [ "$#" -eq 1 ]; then
  out=$(realpath -m "$1"); mkdir -p "$out"
else
  out=$(mktemp -d -t vein-radv.XXXXXX)
fi

if [ -z "${RADV_ICD:-}" ]; then
  RADV_ICD=$(nix build --no-link --print-out-paths "nixpkgs#mesa^out")/share/vulkan/icd.d/radeon_icd.x86_64.json
fi
if [ ! -f "$RADV_ICD" ]; then
  echo "error: RADV ICD not found: $RADV_ICD" >&2
  exit 2
fi

BLOOD="${BLOOD:-blood}"
if ! command -v "$BLOOD" >/dev/null 2>&1; then
  echo "error: no Blood compiler on PATH (set BLOOD)" >&2
  exit 2
fi

cc="${BLOOD_CC:-}"
if [ -z "$cc" ]; then
  cc=$(nix build --no-link --print-out-paths "nixpkgs#llvmPackages_22.clang^out")/bin/clang
fi
lib="${LIBRARY_PATH:-}"
if [ -z "$lib" ]; then
  lib=$(nix build --no-link --print-out-paths "nixpkgs#vulkan-loader^out")/lib
fi

"$here/build_pure.sh" "$out" >/dev/null
( cd "$repo" && BLOOD_CC="$cc" LIBRARY_PATH="$lib" "$BLOOD" build --release -o "$out/vein" >/dev/null )

# The ICD is printed so a recorded run says which driver produced it: the same
# output from lavapipe would be a software result, not a hardware one.
echo "icd $RADV_ICD"

run() {
  local cmd=$1 spv=$2; shift 2
  VK_ICD_FILENAMES="$RADV_ICD" "$out/vein" "$cmd" "$out/$spv" "$@"
}

run blood-blocksum blocksum.spv 1024
run blood-blocksum blocksum_wave.spv 1024
run blood-i8gemm i8gemm.spv 64 64 64
run blood-rmsnorm rmsnorm.spv 64
run blood-f32gemm f32gemm.spv 64 64 64
run blood-f32sum f32sum.spv 1024
run blood-blocksum blocksum.spv 1000
run blood-blocksum blocksum_wave.spv 1000
run blood-i8gemm i8gemm.spv 96 80 128
run blood-rmsnorm rmsnorm.spv 17
run blood-f32gemm f32gemm.spv 96 80 128
run blood-f32sum f32sum.spv 1000
echo "radv lane: 12 checks passed"
