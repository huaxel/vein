set shell := ["bash", "-euo", "pipefail", "-c"]

# GPU-free gate: static check, host package check + VM tests, Python/shell syntax,
# and whitespace errors in tracked edits.
check:
    PATH="$HOME/.blood/bin:$PATH" blood check
    gufo_host/check.sh
    python3 -m py_compile tools/*.py blood_gpu/*.py
    python3 -m unittest discover -s tools -p 'test_*.py'
    bash -n gufo_host/build.sh gufo_host/build-reference.sh gufo_host/check.sh gufo_host/host_sources.sh blood_gpu/build.sh shaders/build.sh
    git diff --check

# Root unit tests in the VM (36 tests: parsers, JSON, prefix arithmetic, GGUF).
test:
    PATH="$HOME/.blood/bin:$PATH" blood test --engine vm --skip-tag native

# Native tokenizer edge cases need CAlloc and the host linker.
test-native:
    cc=${BLOOD_CC:-$(nix build --no-link --print-out-paths "nixpkgs#llvmPackages_22.clang^out")/bin/clang}; \
    lib=${LIBRARY_PATH:-$(nix build --no-link --print-out-paths "nixpkgs#vulkan-loader^out")/lib}; \
    BLOOD_CC="$cc" LIBRARY_PATH="$lib" PATH="$HOME/.blood/bin:$PATH" blood test --engine native --tag native

# Rebuild every GPU kernel GPU-free: SPIR-V validation, launcher sync, spill gate.
kernels:
    out=$(mktemp -d -t vein-kernels.XXXXXX) && trap 'rm -rf "$out"' EXIT && blood_gpu/build.sh "$out" >/dev/null

# Rebuild every checked-in GLSL compute shader and fail if any checked-in SPIR-V drifted.
shaders:
    out=$(mktemp -d -t vein-shaders.XXXXXX) && trap 'rm -rf "$out"' EXIT && shaders/build.sh "$out" >/dev/null && for f in shaders/*.spv; do cmp -s "$f" "$out/${f##*/}" || { echo "shader out of sync: $f (rebuild with shaders/build.sh)" >&2; exit 1; }; done

ci: check test test-native kernels shaders
