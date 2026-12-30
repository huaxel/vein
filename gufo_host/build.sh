#!/usr/bin/env bash
# Builds Gufo's prefill kernels out of tree (its checkout is only read), then
# the Blood host and the C++ control against the same shared library.
# Usage: gufo_host/build.sh OUT      env: GUFO (checkout), BLOOD_CC
set -euo pipefail
if [ "$#" -ne 1 ]; then
  echo "usage: gufo_host/build.sh OUT" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd); out=$(mkdir -p "$1" && cd "$1" && pwd)
root=$(cd "$here/.." && pwd)
source "$here/pins.sh"
export PATH="${BLOOD_BIN_DIR:-$HOME/.blood/bin}:$PATH"
repo="${GUFO:-$here/../../gufo}"; pin="$GUFO_PIN"
if [ ! -d "$repo" ]; then
  echo "error: Gufo checkout not found at $repo (set GUFO)" >&2
  exit 1
fi
if ! command -v blood >/dev/null 2>&1; then
  echo "error: blood compiler not found on PATH (set BLOOD_BIN_DIR or add ~/.blood/bin)" >&2
  exit 1
fi
# Build exactly the pinned Gufo qwen sources. If the checkout moved on (or has
# local edits in those paths), use a temporary detached worktree at the pin so
# the caller's checkout is never modified.
g="$repo"; tmp_root=""
cleanup_gufo() {
  if [ -n "$tmp_root" ]; then
    if [ -d "$tmp_root/wt" ]; then
      git -C "$repo" worktree remove --force "$tmp_root/wt" >/dev/null 2>&1 || true
    fi
    rm -rf "$tmp_root"
  fi
}
trap cleanup_gufo EXIT
if [ "$(git -C "$repo" rev-parse --short=8 HEAD)" != "$pin" ] ||
   ! git -C "$repo" diff --quiet "$pin" -- src/families/qwen src/runtime/quant src/formats/gguf/include include; then
  git -C "$repo" rev-parse --verify "${pin}^{commit}" >/dev/null 2>&1 ||
    { echo "gufo does not contain pin $pin" >&2; exit 1; }
  tmp_root=$(mktemp -d -t vein-gufo.XXXXXX)
  git -C "$repo" worktree add --detach "$tmp_root/wt" "$pin" >/dev/null
  g="$tmp_root/wt"
fi
# Resolve every Nix dependency in one call (outputs print in argument order).
mapfile -t nix_outs < <(nix build --no-link --print-out-paths \
  "nixpkgs#rocmPackages.clr^out" \
  "nixpkgs#rocmPackages.hipblas^out" \
  "nixpkgs#rocmPackages.hipblas-common^out" \
  "nixpkgs#rocmPackages.hipcub^out" \
  "nixpkgs#rocmPackages.rocprim^out" \
  "nixpkgs#rocmPackages.rocm-device-libs^out" \
  "nixpkgs#gcc^out")
if [ "${#nix_outs[@]}" -ne 7 ]; then
  echo "expected 7 Nix outputs, got ${#nix_outs[@]}" >&2; exit 1
fi
clr="${nix_outs[0]}"
inc=(-isystem "${nix_outs[1]}/include" -isystem "${nix_outs[2]}/include" -isystem "${nix_outs[3]}/include" -isystem "${nix_outs[4]}/include")
gxx="${nix_outs[6]}/bin/g++"
export HIP_PATH="$clr" ROCM_PATH="$clr" HIP_DEVICE_LIB_PATH="${nix_outs[5]}/amdgcn/bitcode"
# Gufo's own flags (qwen4exp_engine/CMakeLists.txt)
flags=(--offload-arch=gfx1151 -std=c++20 -fPIC -O3 -ffast-math -fno-finite-math-only -DENGINE_ENABLE_HIP=1
       -Wno-unused-command-line-argument -I"$g" -I"$g/include" "${inc[@]}")
# A changed pin, toolchain, or build script invalidates every cached object.
sig=$({ printf '%s\n' "$pin" "$clr" "$gxx" "${nix_outs[@]}"; sha256sum "$here/build.sh" "$here/pins.sh"; } | sha256sum | cut -d' ' -f1)
sig_file="$out/.build_sig"
if [[ ! -f "$sig_file" || "$(cat "$sig_file")" != "$sig" ]]; then
  rm -f "$out"/*.o "$out/libgufokernels.so" "$out/cpp-host" "$out/moe-bench" "$out/capture-check" "$out/blood-host"
  printf '%s\n' "$sig" > "$sig_file"
fi
r="$g/src/families/qwen/qwen4exp_engine/rocm"; objs=(); pids=(); rebuild=0
cc() {
  local o="$out/$1.o"; shift
  objs+=("$o")
  local src="${*: -1}"
  local need=0
  if [[ ! -f "$o" ]]; then
    need=1
  elif [[ "$src" == "$here"/* && ( "$src" -nt "$o" || "$here/shim_abi.h" -nt "$o" || "$here/blood_hsaco_util.h" -nt "$o" ) ]]; then
    need=1
  fi
  if [[ $need -eq 0 ]]; then
    return 0
  fi
  rebuild=1
  "$clr/bin/hipcc" -x hip "${flags[@]}" "$@" -c -o "$o" &
  pids+=($!)
}
for f in kernels kernels_gemm kernels_moe kernels_routed_gemm kernels_gdn kernels_small_gemm kernels_attention kernels_select kernels_regw_gemm; do cc "$f" "$r/$f.hip.cpp"; done
cc draft_head -fno-fast-math "$r/draft_head.hip.cpp"
cc w8a8_wave64 -mwavefrontsize64 "$r/w8a8_wave64.hip"
cc dflash2 -Xclang -target-feature -Xclang -real-true16 "$r/dflash2.hip"
# the Q6_K output head lives in Gufo's vendored llama.cpp tier (C interface)
m="$g/src/families/qwen/qwen4exp_mmq"
for f in qwen4exp_ggml_stubs qwen4exp_mmq mmid head_screen q6k_head_screen mmvq moe_wave32 quantize; do
  cc "mmq_$f" -std=c++17 -DGGML_HIP_NO_VMM -Wno-unused-value -isystem "$m" "$m/$f.hip.cpp"
done
cc shim "$here/shim.cpp"
cc blood_ffn "$here/blood_ffn.hip.cpp"
cc blood_dense "$here/blood_dense.hip.cpp"
cc blood_q4_0 "$here/blood_q4_0.hip.cpp"
cc dflash2_shim "$here/dflash2_shim.cpp"
cc kernels_embedded_stub "$here/kernels_embedded_stub.cpp"
if [ "${#pids[@]}" -gt 0 ]; then
  for x in "${pids[@]}"; do wait "$x"; done
fi
if [[ $rebuild -eq 1 || ! -f "$out/libgufokernels.so" ]]; then
  "$clr/bin/hipcc" -shared -Wl,-z,defs "${objs[@]}" -o "$out/libgufokernels.so"
fi
# the control's CPU oracle: Gufo's own dequantisers, built for the host only
control_rebuild=0
if [[ $rebuild -eq 1 || ! -f "$out/cpp-host" || ! -f "$out/moe-bench" || ! -f "$out/capture-check" || ! -f "$out/ref_dequant.o" || ! -f "$out/ref_moe.o" ]]; then
  control_rebuild=1
elif find "$here/control" "$here/reference" -type f \( -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \) -newer "$out/cpp-host" -print -quit | grep -q .; then
  control_rebuild=1
fi
if [[ $control_rebuild -eq 1 ]]; then
  gi=(-I"$g" -I"$g/include" -I"$g/src/formats/gguf/include")
  "$gxx" -std=c++20 -O2 -mavx2 -mfma -mf16c "${gi[@]}" -c "$g/src/runtime/quant/ggml_dequant.cpp" -o "$out/ref_dequant.o"
  "$gxx" -std=c++20 -O2 "${gi[@]}" -c "$here/control/moe_ref.cpp" -o "$out/ref_moe.o"
  "$clr/bin/hipcc" -std=c++20 -O3 "$here/control/control.cpp" -x none "$out/ref_moe.o" "$out/ref_dequant.o" -o "$out/cpp-host" -L"$out" -lgufokernels
  "$clr/bin/hipcc" "${flags[@]}" "$here/control/moe_bench.cpp" -x none "$out/ref_moe.o" "$out/ref_dequant.o" -o "$out/moe-bench" -L"$out" -lgufokernels
  "$clr/bin/hipcc" "${flags[@]}" "$here/control/capture_check.cpp" -x none -o "$out/capture-check" -L"$out" -lgufokernels
fi
host_sig=$({ sha256sum "$here"/host/*.blood "$here/host/package.blood" "$here/host/package.lock" "$root"/shared/*.blood "$root/shared/package.blood" "$root/shared/package.lock" "$root"/libs/grammar/*.blood "$root/libs/grammar/package.blood" "$root/workspace.blood"; } | sha256sum | cut -d' ' -f1)
host_sig_file="$out/.host_sig"
if [[ $rebuild -eq 1 || ! -f "$out/blood-host" || ! -f "$host_sig_file" || "$(cat "$host_sig_file")" != "$host_sig" ]]; then
  host_gpu=(--gpu-arch gfx1151)
  if [[ "${VEIN_SKIP_PURE_KERNELS:-0}" == "1" ]]; then
    host_gpu=()
  fi
  (cd "$here/host" && LIBRARY_PATH="$out:$clr/lib" blood build --release "${host_gpu[@]}" -o "$out/blood-host")
  printf '%s\n' "$host_sig" > "$host_sig_file"
fi
if [[ $rebuild -eq 0 && $control_rebuild -eq 0 && -f "$out/blood-host" ]]; then
  echo "incremental: all objects up to date"
fi
echo "run with LD_LIBRARY_PATH=$out:$clr/lib"
