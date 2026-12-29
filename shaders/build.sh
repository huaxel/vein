#!/usr/bin/env bash
# Compile every GLSL compute shader to SPIR-V and validate it.
# usage: shaders/build.sh [OUT_DIR]    (default: the shaders directory itself)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "${1:-$here}")
mkdir -p "$out"

if [[ -z "${GLSLC:-}" || -z "${SPIRV_VAL:-}" ]]; then
  # shaderc's binaries live in the `bin` output; spirv-tools' in `out`.
  mapfile -t nix_outs < <(nix build --no-link --print-out-paths \
    "nixpkgs#shaderc^bin" \
    "nixpkgs#spirv-tools^out")
  if [ "${#nix_outs[@]}" -ne 2 ]; then
    echo "expected 2 Nix outputs, got ${#nix_outs[@]}" >&2; exit 1
  fi
  GLSLC="${GLSLC:-${nix_outs[0]}/bin/glslc}"
  SPIRV_VAL="${SPIRV_VAL:-${nix_outs[1]}/bin/spirv-val}"
fi
for tool in "$GLSLC" "$SPIRV_VAL"; do
  if [ ! -x "$tool" ]; then
    echo "error: shader tool not executable: $tool" >&2; exit 1
  fi
done

cd "$here"
build() {
  local src=$1 dst=$2; shift 2
  "$GLSLC" --target-env=vulkan1.3 -O "$@" "$src" -o "$out/$dst"
  "$SPIRV_VAL" --target-env vulkan1.3 "$out/$dst"
  echo "built $dst"
}

build routed_q4k.comp routed_q4k.spv
for bm in 64 128 256; do
  build routed_q4k_v2.comp "routed_q4k_v2_bm${bm}.spv" -DBM="$bm"
done
for v in F16_F32 F16_F16 I8_I32; do
  lc=${v,,}
  build coopmat_peak.comp "coopmat_peak_${lc}.spv" -D"$v"
done
build dense_q8_0.comp dense_q8_0.spv
build read_bw.comp read_bw.spv
