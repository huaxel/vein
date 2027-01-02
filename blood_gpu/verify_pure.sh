#!/usr/bin/env bash
# Verify the pure-Blood kernels in OUT_DIR on a gfx1151 GPU.
#   OUT_DIR is the output of build_pure.sh (or a cached build directory).
# Builds the repo native runners with the Nix ROCm toolchain and runs their
# bit-exact verify modes over the dense, WMMA, and MoE kernels.
# usage: blood_gpu/verify_pure.sh OUT_DIR
set -euo pipefail
if [ "$#" -ne 1 ]; then
  echo "usage: blood_gpu/verify_pure.sh OUT_DIR" >&2; exit 2
fi
out=$(realpath -m "$1")
if [ ! -d "$out" ]; then
  echo "error: kernel output directory not found: $out" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
for k in blocksum blocksum_wave i8gemm f32sum f32gemm rmsnorm bf16gemm_wmma \
  i8gemm_wmma q8gemm_wmma q4kgemm_wmma q6kgemm_wmma q8f16gemm_wmma q8f16reg_wmma \
  q8q8gemm_wmma w8a8gemm_wmma w8a8_hcdown_wmma q4kf16gemm_wmma q5kf16gemm_wmma q6kf16gemm_wmma \
  hcmix_to \
  q4kf16gemm_wmma_h q5kf16gemm_wmma_h q6kf16gemm_wmma_h f16gemm_wmma; do
  if [ ! -f "$out/$k.hsaco" ]; then
    echo "error: missing kernel $out/$k.hsaco (run blood_gpu/build_pure.sh first)" >&2
    exit 2
  fi
done
CLR=$(nix build --no-link --print-out-paths "nixpkgs#rocmPackages.clr^out")
RUNTIME=$(nix build --no-link --print-out-paths "nixpkgs#rocmPackages.rocm-runtime^out")
DEVLIBS=$(nix build --no-link --print-out-paths "nixpkgs#rocmPackages.rocm-device-libs^out")
export HIP_PATH="$CLR" ROCM_PATH="$CLR" HIP_DEVICE_LIB_PATH="$DEVLIBS/amdgcn/bitcode"
export LD_LIBRARY_PATH="$CLR/lib:$RUNTIME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$CLR/bin/hipcc" -O2 -ffp-contract=off "$here/native/run_native.cpp" -o "$out/run_native"
"$CLR/bin/hipcc" -O2 -ffp-contract=off "$here/native/moe_group_bench.cpp" -o "$out/moe_group_bench"
"$CLR/bin/hipcc" -O2 -ffp-contract=off "$here/../gufo_host/blood_dense.hip.cpp" \
  "$here/../gufo_host/kernels_embedded_stub.cpp" \
  "$here/native/dense_host_test.cpp" -o "$out/dense_host_test"
"$CLR/bin/hipcc" -O2 -ffp-contract=off "$here/../gufo_host/blood_ffn.hip.cpp" \
  "$here/../gufo_host/kernels_embedded_stub.cpp" \
  "$here/native/ffn_host_test.cpp" -o "$out/ffn_host_test"

run() {
  local hsaco=$1; shift
  "$out/run_native" "$out/$hsaco" "$@"
}
run blocksum.hsaco blocksum 1024
run blocksum_wave.hsaco wave 1024
run i8gemm.hsaco gemm 64 64 64
run f32sum.hsaco f32sum 1024
run f32gemm.hsaco f32gemm 64 64 64
run rmsnorm.hsaco rmsnorm 64
run bf16gemm_wmma.hsaco wmma 64 64 64
run i8gemm_wmma.hsaco i8wmma 64 64 64
run q8gemm_wmma.hsaco q8wmma 64 64 64
run q4kgemm_wmma.hsaco q4kwmma 64 64 256
run q6kgemm_wmma.hsaco q6kwmma 64 64 512
run q8f16gemm_wmma.hsaco q8f16wmma 256 64 256
run q8f16reg_wmma.hsaco q8f16regwmma 256 128 256
run q8f16reg_wmma.hsaco q8f16regwmma 271 77 512
run f16gemm_wmma.hsaco f16wmma 1 1 32
run f16gemm_wmma.hsaco f16wmma 3 5 32
run f16gemm_wmma.hsaco f16wmma 17 23 64
run f16gemm_wmma.hsaco f16wmma 64 128 256
run f16gemm_wmma.hsaco f16wmma 65 129 96
run f16gemm_wmma.hsaco f16wmma 257 77 256
run q8q8gemm_wmma.hsaco q8q8wmma 256 64 256
run w8a8gemm_wmma.hsaco w8a8wmma 128 128 64
run w8a8_hcdown_wmma.hsaco w8a8hcdownwmma 256 96 512
run w8a8_hcdown_wmma.hsaco w8a8hcdownwmma 256 129 512
run w8a8_hcdown_wmma.hsaco w8a8hcdownwmma 320 128 256
run q4kf16gemm_wmma.hsaco q4kf16wmma 256 64 256
run q5kf16gemm_wmma.hsaco q5kf16wmma 256 64 256
run q6kf16gemm_wmma.hsaco q6kf16wmma 128 128 256
run q4kf16gemm_wmma_h.hsaco q4kf16hwmma 256 64 256
run q5kf16gemm_wmma_h.hsaco q5kf16hwmma 256 64 256
run q6kf16gemm_wmma_h.hsaco q6kf16hwmma 128 128 256
"$out/dense_host_test" "$out"
mapped=$(mktemp -d -t vein-ffn-mapped.XXXXXX)
fallback=$(mktemp -d -t vein-kernel-fallback.XXXXXX)
trap 'rm -rf "$mapped" "$fallback"' EXIT
# Every kernel gufo_host/blood_ffn.hip.cpp can load, not a subset: three of
# these used to be absent from the mapped directory, so the Q5_K gate layers
# silently fell back to Gufo and were never executed by this lane.
for k in q4kf16_moe_gate_up_swiglu_h q4kf16_moe_gate_up_panel_h \
  q5kf16_moe_wmma_h q5kf16_moe_panel_h \
  q5kf16_moe_gate_up_swiglu_h q5kf16_moe_gate_up_panel_h \
  q6kf16_moe_wmma_h q6kf16_moe_panel_h; do
  if [ ! -f "$out/$k.hsaco" ]; then
    echo "error: missing $out/$k.hsaco (the FFN chain loads every kernel listed here)" >&2
    exit 2
  fi
  ln -s "$out/$k.hsaco" "$mapped/$k.hsaco"
done
# The FFN host warns and falls back to Gufo when a kernel is missing or has the
# wrong kernarg size. That yields a passing line grading the fallback rather
# than the kernel this lane is supposed to verify, which is how the Q5_K gate
# layer went unverified here, so any fallback is a lane failure.
ffn_out=$("$out/ffn_host_test" "$mapped" "$out" 2>&1)
printf '%s\n' "$ffn_out"
if printf '%s' "$ffn_out" | grep -q 'fall back\|absent'; then
  echo "error: the FFN chain fell back instead of running a mapped kernel" >&2
  printf '%s\n' "$ffn_out" | grep 'fall back\|absent' >&2
  exit 1
fi
# Default lookup: no VEIN_BLOOD_*_DIR, kernels/ beside the executable.
ln -s "$out" "$fallback/kernels"
cp "$out/dense_host_test" "$out/ffn_host_test" "$fallback/"
"$fallback/dense_host_test" -
"$fallback/ffn_host_test" - -
"$out/moe_group_bench" "$out" verify
