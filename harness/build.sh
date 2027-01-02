#!/usr/bin/env bash
# Build the trusted verifier. No GPU or vendor SDK is needed: the CPU-plugin
# backend is plain C++, Metal links system frameworks on Apple, and the ROCm
# adapter loads the HIP runtime with dlopen at run time.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/bin"}
mkdir -p "$out"
CXX=${CXX:-c++}
sources=(
  "$here/src/sha256.cpp"
  "$here/src/json.cpp"
  "$here/src/contract.cpp"
  "$here/src/oracle.cpp"
  "$here/src/generators.cpp"
  "$here/src/check.cpp"
  "$here/src/candidate.cpp"
  "$here/src/proc.cpp"
  "$here/src/amdgpu_meta.cpp"
  "$here/src/static_gate.cpp"
  "$here/src/bench.cpp"
  "$here/src/verify.cpp"
  "$here/src/isolate.cpp"
  "$here/src/device_factory.cpp"
  "$here/src/rocm_backend.cpp"
  "$here/src/main.cpp"
)
extra_flags=()
if [ "$(uname -s)" = "Darwin" ]; then
  # Device backend: Metal comes from the system frameworks, no extra SDK needed.
  sources+=("$here/src/metal_backend.mm")
  extra_flags+=(-fobjc-arc -framework Metal -framework Foundation)
else
  sources+=("$here/src/metal_backend_stub.cpp")
fi
"$CXX" -std=c++17 -O2 -g -Wall -Wextra -Wno-unused-parameter \
  -I"$here/src" -I"$here/include" \
  "${sources[@]}" "${extra_flags[@]}" -ldl -o "$out/vein-verify"
echo "built $out/vein-verify"
