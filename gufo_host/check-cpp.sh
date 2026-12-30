#!/usr/bin/env bash
# GPU-free C++/HIP syntax check for standalone shims/kernels, plus the
# Gufo-dependent host shims against the pinned Gufo checkout when available.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
source "$here/pins.sh"
cd "$root"
clr=$(nix build --no-link --print-out-paths "nixpkgs#rocmPackages.clr^out")
if [ ! -x "$clr/bin/hipcc" ]; then
  echo "check-cpp: hipcc not found under $clr" >&2; exit 1
fi
repo=${GUFO:-$here/../../gufo}
tmp_root=""
cleanup() {
  if [ -n "$tmp_root" ]; then
    if [ -d "$tmp_root/wt" ]; then
      git -C "$repo" worktree remove --force "$tmp_root/wt" >/dev/null 2>&1 || true
    fi
    rm -rf "$tmp_root"
  fi
}
trap cleanup EXIT

files=(
  gufo_host/blood_dense.hip.cpp
  gufo_host/blood_ffn.hip.cpp
  gufo_host/control/capture_check.cpp
  blood_gpu/native/run_native.cpp
  blood_gpu/native/hcmix_parity.cpp
  blood_gpu/native/moe_group_bench.cpp
)
inc=()
if [ -d "$repo" ]; then
  g=$repo
  if [ "$(git -C "$repo" rev-parse --short=8 HEAD)" != "$GUFO_PIN" ] ||
     ! git -C "$repo" diff --quiet "$GUFO_PIN" -- src/families/qwen src/runtime/quant src/formats/gguf/include include; then
    if ! git -C "$repo" rev-parse --verify "${GUFO_PIN}^{commit}" >/dev/null 2>&1; then
      echo "check-cpp: Gufo pin $GUFO_PIN not found in $repo; skipping Gufo-dependent shims" >&2
      g=""
    else
      tmp_root=$(mktemp -d -t vein-gufo-check.XXXXXX)
      git -C "$repo" worktree add --detach "$tmp_root/wt" "$GUFO_PIN" >/dev/null
      g="$tmp_root/wt"
    fi
  fi
  if [ -n "$g" ]; then
    files+=(
      gufo_host/shim.cpp
      gufo_host/dflash2_shim.cpp
      gufo_host/control/control.cpp
      gufo_host/control/moe_bench.cpp
      blood_gpu/native/dense_regw_bench.cpp
    )
    inc=(-I"$g" -I"$g/include")
  fi
else
  echo "check-cpp: Gufo checkout not found at $repo; skipping Gufo-dependent shims" >&2
fi

pids=()
for f in "${files[@]}"; do
  "$clr/bin/hipcc" --offload-arch=gfx1151 -std=c++20 -nogpulib \
    -DENGINE_ENABLE_HIP=1 -Wno-unused-command-line-argument \
    "${inc[@]}" -fsyntax-only "$f" &
  pids+=("$!")
done
rc=0
for p in "${pids[@]}"; do
  wait "$p" || rc=1
done
exit "$rc"
