#!/usr/bin/env bash
# Builds layer-ref and model-ref (CPU only) from Gufo's scalar reference. Usage: build-reference.sh OUT
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); out=$(mkdir -p "$1/ref" && cd "$1" && pwd)
rm -f "$out"/ref/*.o
repo=${GUFO:-$here/../../gufo}
g=$repo
pin=072d5398
tmp_root=""
cleanup_ref() {
  if [ -n "$tmp_root" ]; then
    if [ -d "$tmp_root/wt" ]; then
      git -C "$repo" worktree remove --force "$tmp_root/wt" >/dev/null 2>&1 || true
    fi
    rmdir "$tmp_root" 2>/dev/null || true
  fi
}
trap cleanup_ref EXIT
if [ "$(git -C "$repo" rev-parse --short=8 HEAD)" != "$pin" ]; then
  git -C "$repo" rev-parse --verify "${pin}^{commit}" >/dev/null 2>&1 || {
    echo "gufo does not contain reference pin $pin" >&2; exit 1
  }
  tmp_root=$(mktemp -d -t vein-ref.XXXXXX)
  git -C "$repo" worktree add --detach "$tmp_root/wt" "$pin" >/dev/null
  g=$tmp_root/wt
fi
nix_out() { local o; o=$(nix build --no-link --print-out-paths "$1"); printf '%s\n' "${o%%$'\n'*}"; }
gcc_bin=$(nix_out "nixpkgs#gcc^out")/bin
gxx=$gcc_bin/g++
export PATH="$gcc_bin:$PATH"
cargo_bin=$(command -v cargo || true)
if [[ -z "$cargo_bin" ]]; then
  cargo_bin=$(nix_out "nixpkgs#cargo^out")/bin/cargo
fi
m=$g/src/families/qwen/qwen4exp_model
src=("$m"/{config,model_traits,ngram,rope_scaling,weights,cpu_ops}.cpp "$out/ref/reference.cpp" "$g"/src/formats/gguf/cpp/{gguf_reader,gguf_identity}.cpp
     "$g"/src/platform/crypto/sha256.cpp "$g"/src/platform/os/{mapped_file,os_info,fs_posix,env,program_path,publish,storage_medium,storage_medium_linux}.cpp
     "$g"/src/runtime/quant/ggml_dequant.cpp "$here"/reference/{layer_ref,model_ref}.cpp)
CARGO_TARGET_DIR="$out/cargo" "$cargo_bin" build --release --manifest-path "$here/reference/bundle/Cargo.toml"
# The int8-rounding mode walks matrix rows in one thread. Rows are independent,
# so a patched copy shares them out; the results do not change.
python3 -I - "$m/reference.cpp" "$out/ref/reference.cpp" <<'PY'
import sys
s = open(sys.argv[1]).read()
a = "  std::vector<float> row(weight.cols);\n  for (std::size_t r = 0; r < weight.rows; ++r) {\n    cpu::DequantizeRow(weight, expert, r, row.data());\n"
assert s.count(a) == 1
s = s.replace(a, "#pragma omp parallel for schedule(static)\n  for (std::size_t r = 0; r < weight.rows; ++r) {\n    std::vector<float> row(weight.cols);\n    cpu::DequantizeRow(weight, expert, r, row.data());\n")
open(sys.argv[2], "w").write(s)
PY
export g gxx out
printf '%s\n' "${src[@]}" | xargs -P 8 -I{} sh -c '"$gxx" -std=c++20 -O2 -fopenmp -ffunction-sections -I"$g" -I"$g/include" -I"$g/src/formats/gguf/include" -I"$g/src/platform/crypto/include" -I"$g/src/platform/ffi/include" -c "$1" -o "$out/ref/$(basename "$1" .cpp).o"' _ {}
for t in layer model; do
  objs=$(ls "$out"/ref/*.o | grep -v "_ref\.o")
  "$gxx" -fopenmp $objs "$out/ref/${t}_ref.o" "$out/cargo/release/liblayer_ref_bundle.a" -o "$out/$t-ref" -Wl,--gc-sections -lpthread -ldl
done
