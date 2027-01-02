#!/usr/bin/env bash
# Build the pure-Blood GPU kernels (blood_gpu/pure/<kernel>/) with a
# GPU-capable Blood compiler:
#   OUT/<name>.hsaco   gfx1151 code object (amdgcn-amd-amdhsa, --cpu gfx1151)
#   OUT/<name>.spv     Vulkan SPIR-V for the cooperative kernels (kernels.manifest kind coop)
# usage: blood_gpu/build_pure.sh OUT_DIR
# env: BLOOD_PURE (compiler path; default: blood-pr, ~/.blood/bin/blood-pr, ~/.blood/pr-gpu/bin/blood, or blood)
set -euo pipefail
if [ "$#" -ne 1 ]; then
  echo "usage: blood_gpu/build_pure.sh OUT_DIR" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "$1"); mkdir -p "$out"

BLOOD=${BLOOD_PURE:-}
if [[ -z "$BLOOD" ]]; then
  if command -v blood-pr >/dev/null 2>&1; then BLOOD=$(command -v blood-pr)
  elif [[ -x "$HOME/.blood/bin/blood-pr" ]]; then BLOOD="$HOME/.blood/bin/blood-pr"
  elif [[ -x "$HOME/.blood/pr-gpu/bin/blood" ]]; then BLOOD="$HOME/.blood/pr-gpu/bin/blood"
  elif command -v blood >/dev/null 2>&1; then BLOOD=$(command -v blood)
  else echo "error: no Blood compiler found (set BLOOD_PURE)" >&2; exit 1
  fi
fi
if [ ! -x "$BLOOD" ]; then
  echo "error: Blood compiler is not executable: $BLOOD" >&2; exit 1
fi
if ! "$BLOOD" --version >/dev/null 2>&1; then
  echo "error: cannot run Blood compiler: $BLOOD" >&2; exit 1
fi

mapfile -t nix_outs < <(nix build --no-link --print-out-paths \
  "nixpkgs#llvmPackages_22.llvm^out" \
  "nixpkgs#llvmPackages_22.clang^out" \
  "nixpkgs#spirv-tools^out" \
  "nixpkgs#rocmPackages.rocm-toolchain^out")
if [ "${#nix_outs[@]}" -ne 4 ]; then
  echo "expected 4 Nix outputs, got ${#nix_outs[@]}" >&2; exit 1
fi
LLVM22=${nix_outs[0]}/bin
LLVM22_CLANG=${nix_outs[1]}/bin
SPIRV_TOOLS=${nix_outs[2]}/bin
ROCM=${nix_outs[3]}/bin
if [ ! -x "$ROCM/clang" ]; then
  echo "error: ROCm clang not found under $ROCM" >&2; exit 1
fi
if [ ! -x "$SPIRV_TOOLS/spirv-val" ]; then
  echo "error: spirv-val not found under $SPIRV_TOOLS" >&2; exit 1
fi

COOP_NAMES=(); HSACO=(); BUILT=()
while read -r kind name; do
  [[ -z "${kind:-}" || "$kind" == \#* ]] && continue
  outname=${name#k_}
  src="$here/pure/$outname"
  if [[ ! -d "$src" ]]; then
    echo "error: missing pure-Blood kernel source: $src" >&2; exit 1
  fi
  ( cd "$src"
    BLOOD_CC="$ROCM/clang" "$BLOOD" build --target amdgcn-amd-amdhsa --cpu gfx1151 \
      --release "${outname}.main" -o "$out/${outname}.hsaco" >/dev/null )
  HSACO+=("$out/${outname}.hsaco")
  BUILT+=("$out/${outname}.hsaco")
  case "$kind" in
    coop)
      COOP_NAMES+=("$outname")
      ( cd "$src"
        env -u BLOOD_CC PATH="$LLVM22_CLANG:$LLVM22:$SPIRV_TOOLS:$PATH" "$BLOOD" build --target spirv-vulkan \
          --release "${outname}.main" -o "$out/${outname}.spv" >/dev/null )
      "$SPIRV_TOOLS/spirv-val" --target-env vulkan1.3 "$out/${outname}.spv"
      BUILT+=("$out/${outname}.spv")
      ;;
    wmma) ;;
    *) echo "unknown kernel kind '$kind' in kernels.manifest" >&2; exit 1 ;;
  esac
done < "$here/kernels.manifest"

# Shape-dispatched variants: each space that declares a dispatch table has its
# non-default rule configurations built beside the default, named as the table
# expects, so the host launcher can pick one per shape.
for space in "$here"/tuning/*.space.json; do
  [[ -f "$space" ]] || continue
  kernel=$(basename "$space" .space.json)
  variants=$(python3 "$here/../tools/vein_tune.py" dispatch-variants "$kernel" 2>/dev/null) || continue
  while read -r file cfg; do
    [[ -z "${file:-}" ]] && continue
    name=${file%.hsaco}
    src="$here/tuning/generated/$name"
    if [[ ! -d "$src" ]]; then
      echo "error: missing generated variant package $src (run vein_tune.py dispatch-variants $kernel --write)" >&2
      exit 1
    fi
    ( cd "$src"
      BLOOD_CC="$ROCM/clang" "$BLOOD" build --target amdgcn-amd-amdhsa --cpu gfx1151 \
        --release "${name}.main" -o "$out/$file" >/dev/null )
    HSACO+=("$out/$file"); BUILT+=("$out/$file")
  done <<< "$variants"
done

env -u BLOOD_CC PATH="$LLVM22_CLANG:$LLVM22:$SPIRV_TOOLS:$PATH" \
  "$BLOOD" run "$here/check_spills/main.blood" -- "$ROCM/llvm-readobj" "${HSACO[@]}"
echo "built ${BUILT[*]}"
