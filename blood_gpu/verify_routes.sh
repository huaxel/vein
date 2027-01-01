#!/usr/bin/env bash
# Fail when the host routes a call to a Blood kernel slower than Gufo's.
#   KERNELS is the output of build_pure.sh, HOST the output of gufo_host/build.sh.
# Needs an idle gfx1151 GPU. env: GUFO (checkout at the pin), ROUNDS (default 24)
# usage: blood_gpu/verify_routes.sh KERNELS HOST
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo "usage: blood_gpu/verify_routes.sh KERNELS HOST" >&2; exit 2
fi
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/.." && pwd)
kernels=$(realpath "$1"); host=$(realpath "$2"); rounds=${ROUNDS:-24}
source "$root/gufo_host/pins.sh"
[ -e /dev/kfd ] || { echo "error: no AMD GPU on this host" >&2; exit 2; }
[ -f "$host/libgufokernels.so" ] || { echo "error: missing $host/libgufokernels.so" >&2; exit 2; }
gufo=$(realpath "${GUFO:-$root/../gufo}")
work=$(mktemp -d -t vein-routes.XXXXXX); trap 'rm -rf "$work"' EXIT
git -C "$gufo" archive "$GUFO_PIN" src include | tar x -C "$work"  # headers at the pin
clr=$(nix build --no-link --print-out-paths "nixpkgs#rocmPackages.clr^out")
runtime=$(nix build --no-link --print-out-paths "nixpkgs#rocmPackages.rocm-runtime^out")
devlibs=$(nix build --no-link --print-out-paths "nixpkgs#rocmPackages.rocm-device-libs^out")
export HIP_PATH="$clr" ROCM_PATH="$clr" HIP_DEVICE_LIB_PATH="$devlibs/amdgcn/bitcode"
export LD_LIBRARY_PATH="$host:$clr/lib:$runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$clr/bin/hipcc" --offload-arch=gfx1151 -std=c++20 -O2 -DENGINE_ENABLE_HIP=1 -I"$root" -I"$work" -I"$work/include" \
  "$here/native/route_bench.cpp" -o "$work/route_bench" -L"$host" -lgufokernels
export VEIN_BLOOD_DENSE_DIR="$kernels" VEIN_BLOOD_FFN_DIR="$kernels"
unset VEIN_BLOOD_HCMIX VEIN_BLOOD_HCDOWN VEIN_BLOOD_W8A8 VEIN_BLOOD_DENSEF16
rc=0; "$work/route_bench" "$rounds" || rc=$?
[ "$rc" -eq 0 ] || { echo "error: route check failed (exit $rc)" >&2; exit "$rc"; }
# Negative controls: each kernel kept off because it measured slower must be
# caught when the opt-in turns it back on, or this lane proves nothing.
caught=0
control() {  # ENV=1 SUBSTRING LABEL
  local rc=0 out
  out=$(env "$1=1" "$work/route_bench" "$rounds" "$2") || rc=$?
  if [ "$rc" -ne 1 ] || ! grep -q 'SLOWER THAN GUFO' <<<"$out"; then
    printf '%s\n' "$out"
    echo "error: the slow $3 route was not caught (exit $rc)" >&2
    exit 1
  fi
  echo "negative control ($3): caught"
  caught=$((caught + 1))
}
control VEIN_BLOOD_HCMIX hc_mix "Blood hc_mix"
control VEIN_BLOOD_W8A8 "dense_q8 512x2048" "Blood dense_q8 512x2048"
control VEIN_BLOOD_DENSEF16 "dense_f16 8192x256" "Blood dense_f16 8192x256"
[ "$caught" -eq 3 ] || { echo "error: only $caught controls ran" >&2; exit 1; }
