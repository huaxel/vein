#!/usr/bin/env bash
# Builds layer-ref (CPU only) from Gufo's scalar reference. Usage: build-reference.sh OUT
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); out=$(mkdir -p "$1/ref" && cd "$1" && pwd)
rm -f "$out"/ref/*.o; g=${GUFO:-$here/../../gufo}; m=$g/src/families/qwen/qwen4exp_model
[ "$(git -C "$g" rev-parse --short=8 HEAD)" = 072d5398 ] || { echo "gufo is not at 072d5398" >&2; exit 1; }
src=("$m"/{config,model_traits,ngram,rope_scaling,weights,cpu_ops,reference}.cpp "$g"/src/formats/gguf/cpp/{gguf_reader,gguf_identity}.cpp
     "$g"/src/platform/crypto/sha256.cpp "$g"/src/platform/os/{mapped_file,os_info,fs_posix,env,program_path,publish,storage_medium,storage_medium_linux}.cpp
     "$g"/src/runtime/quant/ggml_dequant.cpp "$here/reference/layer_ref.cpp")
CARGO_TARGET_DIR="$out/cargo" nix shell nixpkgs#gcc -c cargo build --release --manifest-path "$here/reference/bundle/Cargo.toml"
export g out; printf '%s\n' "${src[@]}" | nix shell nixpkgs#gcc -c bash -c '
  xargs -P 8 -I{} sh -c "g++ -std=c++20 -O2 -ffunction-sections -I$g -I$g/include -I$g/src/formats/gguf/include -I$g/src/platform/crypto/include -I$g/src/platform/ffi/include -c {} -o $out/ref/\$(basename {} .cpp).o" &&
  g++ "$out"/ref/*.o "$out/cargo/release/liblayer_ref_bundle.a" -o "$out/layer-ref" -Wl,--gc-sections -lpthread -ldl'
