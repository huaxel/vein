#!/usr/bin/env bash
# Builds Gufo's prefill kernels out of tree (its checkout is only read), then
# the Blood host and the C++ control against the same shared library.
# Usage: gufo_host/build.sh OUT      env: GUFO (checkout), BLOOD_CC
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); out=$(mkdir -p "$1" && cd "$1" && pwd)
export PATH="${BLOOD_BIN_DIR:-$HOME/.blood/bin}:$PATH"
gufo=${GUFO:-$here/../../gufo}; pin=b2825c1c
# The checkout may move on; the code built here may not differ from the pin.
git -C "$gufo" diff --quiet "$pin" -- src/families/qwen src/runtime/quant src/formats/gguf/include include ||
  { echo "gufo's Qwen kernels differ from $pin" >&2; exit 1; }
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
clr=${nix_outs[0]}
inc=(-isystem "${nix_outs[1]}/include" -isystem "${nix_outs[2]}/include" -isystem "${nix_outs[3]}/include" -isystem "${nix_outs[4]}/include")
gxx=${nix_outs[6]}/bin/g++
export HIP_PATH=$clr ROCM_PATH=$clr HIP_DEVICE_LIB_PATH="${nix_outs[5]}/amdgcn/bitcode"
# Gufo's own flags (qwen4exp_engine/CMakeLists.txt)
flags=(--offload-arch=gfx1151 -std=c++20 -fPIC -O3 -ffast-math -fno-finite-math-only -DENGINE_ENABLE_HIP=1
       -Wno-unused-command-line-argument -I"$gufo" -I"$gufo/include" "${inc[@]}")
r=$gufo/src/families/qwen/qwen4exp_engine/rocm; objs=(); pids=()
cc() { local o=$out/$1.o; shift; objs+=("$o"); "$clr/bin/hipcc" -x hip "${flags[@]}" "$@" -c -o "$o" & pids+=($!); }
for f in kernels kernels_gemm kernels_moe kernels_routed_gemm kernels_gdn kernels_small_gemm kernels_attention kernels_select kernels_regw_gemm; do cc $f "$r/$f.hip.cpp"; done
cc w8a8_wave64 -mwavefrontsize64 "$r/w8a8_wave64.hip"
cc dflash2 -Xclang -target-feature -Xclang -real-true16 "$r/dflash2.hip"
# the Q6_K output head lives in Gufo's vendored llama.cpp tier (C interface)
m=$gufo/src/families/qwen/qwen4exp_mmq
for f in qwen4exp_ggml_stubs qwen4exp_mmq mmid head_screen q6k_head_screen mmvq moe_wave32 quantize; do
  cc mmq_$f -std=c++17 -DGGML_HIP_NO_VMM -Wno-unused-value -isystem "$m" "$m/$f.hip.cpp"
done
cc shim "$here/shim.cpp"
cc blood_ffn "$here/blood_ffn.hip.cpp"
cc dflash2_shim "$here/dflash2_shim.cpp"
for x in "${pids[@]}"; do wait "$x"; done
"$clr/bin/hipcc" -shared -Wl,-z,defs "${objs[@]}" -o "$out/libgufokernels.so"
# the control's CPU oracle: Gufo's own dequantisers, built for the host only
gi=(-I"$gufo" -I"$gufo/include" -I"$gufo/src/formats/gguf/include")
"$gxx" -std=c++20 -O2 -mavx2 -mfma -mf16c "${gi[@]}" -c "$gufo/src/runtime/quant/ggml_dequant.cpp" -o "$out/ref_dequant.o"
"$gxx" -std=c++20 -O2 "${gi[@]}" -c "$here/control/moe_ref.cpp" -o "$out/ref_moe.o"
"$clr/bin/hipcc" -std=c++20 -O3 "$here/control/control.cpp" -x none "$out/ref_moe.o" "$out/ref_dequant.o" -o "$out/cpp-host" -L"$out" -lgufokernels
"$clr/bin/hipcc" "${flags[@]}" "$here/control/moe_bench.cpp" -x none "$out/ref_moe.o" "$out/ref_dequant.o" -o "$out/moe-bench" -L"$out" -lgufokernels
rm -rf "$out/pkg"; mkdir "$out/pkg"
cp "$here"/host/*.blood "$here/../args.blood" "$here/../gguf.blood" "$here/../q4k.blood" "$here/../lookup.blood" "$here/../passes.blood" "$here/../tokenizer.blood" "$here/../unicode_flags.blood" "$here/../tokenizer_gguf.blood" "$here/../chat_template.blood" "$here/../sampler_llama.blood" "$out/pkg/"
cp "$here/host/package.lock" "$out/pkg/"
(cd "$out/pkg" && LIBRARY_PATH="$out:$clr/lib" blood build --release -o "$out/blood-host")
echo "run with LD_LIBRARY_PATH=$out:$clr/lib"
