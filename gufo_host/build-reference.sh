#!/usr/bin/env bash
# Builds layer-ref and model-ref (CPU only) from Gufo's scalar reference. Usage: build-reference.sh OUT
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); out=$(mkdir -p "$1/ref" && cd "$1" && pwd)
rm -f "$out"/ref/*.o; g=${GUFO:-$here/../../gufo}; m=$g/src/families/qwen/qwen4exp_model
[ "$(git -C "$g" rev-parse --short=8 HEAD)" = 072d5398 ] || { echo "gufo is not at 072d5398" >&2; exit 1; }
src=("$m"/{config,model_traits,ngram,rope_scaling,weights,cpu_ops}.cpp "$out/ref/reference.cpp" "$g"/src/formats/gguf/cpp/{gguf_reader,gguf_identity}.cpp
     "$g"/src/platform/crypto/sha256.cpp "$g"/src/platform/os/{mapped_file,os_info,fs_posix,env,program_path,publish,storage_medium,storage_medium_linux}.cpp
     "$g"/src/runtime/quant/ggml_dequant.cpp "$here"/reference/{layer_ref,model_ref}.cpp)
CARGO_TARGET_DIR="$out/cargo" nix shell nixpkgs#gcc -c cargo build --release --manifest-path "$here/reference/bundle/Cargo.toml"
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
export g out; printf '%s\n' "${src[@]}" | nix shell nixpkgs#gcc -c bash -c '
  xargs -P 8 -I{} sh -c "g++ -std=c++20 -O2 -fopenmp -ffunction-sections -I$g -I$g/include -I$g/src/formats/gguf/include -I$g/src/platform/crypto/include -I$g/src/platform/ffi/include -c {} -o $out/ref/\$(basename {} .cpp).o" &&
  for t in layer model; do o=$(ls "$out"/ref/*.o | grep -v "_ref\.o"); g++ -fopenmp $o "$out/ref/${t}_ref.o" "$out/cargo/release/liblayer_ref_bundle.a" -o "$out/$t-ref" -Wl,--gc-sections -lpthread -ldl || exit 1; done'
