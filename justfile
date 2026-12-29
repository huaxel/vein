set shell := ["bash", "-euo", "pipefail", "-c"]

# GPU-free gate: static check, host package check + VM tests, Python/shell syntax,
# and whitespace errors in tracked edits.
check:
    PATH="$HOME/.blood/bin:$PATH" blood check
    PATH="$HOME/.blood/bin:$PATH" blood lint
    gufo_host/check.sh
    python3 -m py_compile tools/*.py blood_gpu/*.py
    python3 -m unittest discover -s tools -p 'test_*.py'
    bash -n gufo_host/build.sh gufo_host/build-reference.sh gufo_host/check.sh blood_gpu/build.sh shaders/build.sh
    git diff --check

# Workspace unit tests in the VM (root CLI plus host package).
test:
    PATH="$HOME/.blood/bin:$PATH" blood test --engine vm --skip-tag native

# Native tokenizer edge cases need CAlloc and the host linker.
test-native:
    cc=${BLOOD_CC:-$(nix build --no-link --print-out-paths "nixpkgs#llvmPackages_22.clang^out")/bin/clang}; \
    lib=${LIBRARY_PATH:-$(nix build --no-link --print-out-paths "nixpkgs#vulkan-loader^out")/lib}; \
    BLOOD_CC="$cc" LIBRARY_PATH="$lib" PATH="$HOME/.blood/bin:$PATH" blood test --engine native --tag native

# Optional: run Blood SPIR-V probes on Mesa lavapipe (software Vulkan).
test-lavapipe:
    out=$(mktemp -d -t vein-lavapipe.XXXXXX) && trap 'rm -rf "$out"' EXIT && \
    cc=${BLOOD_CC:-$(nix build --no-link --print-out-paths "nixpkgs#llvmPackages_22.clang^out")/bin/clang}; \
    lib=${LIBRARY_PATH:-$(nix build --no-link --print-out-paths "nixpkgs#vulkan-loader^out")/lib}; \
    icd=${LAVAPIPE_ICD:-$(nix build --no-link --print-out-paths "nixpkgs#mesa^out")/share/vulkan/icd.d/lvp_icd.x86_64.json}; \
    BLOOD_CC="$cc" blood_gpu/build.sh "$out" >/dev/null; \
    BLOOD_CC="$cc" LIBRARY_PATH="$lib" PATH="$HOME/.blood/bin:$PATH" blood build --release -o "$out/vein" >/dev/null; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-q8 "$out/q8.spv" 4096; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-simd8 "$out/simd8.spv" 4096; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-escape8 "$out/escape8.spv" 256

# Optional: live socket-level HTTP/SSE server tests (needs model files and GPU).
test-server:
    out=$(mktemp -d -t vein-server-test.XXXXXX) && trap 'rm -rf "$out"' EXIT && \
    cc=${BLOOD_CC:-$(nix build --no-link --print-out-paths "nixpkgs#llvmPackages_22.clang^out")/bin/clang}; \
    clr=$(nix build --no-link --print-out-paths "nixpkgs#rocmPackages.clr^out"); \
    BLOOD_CC="$cc" gufo_host/build.sh "$out" >/dev/null; \
    BLOOD_CC="$cc" blood_gpu/build.sh "$out/kernels" >/dev/null; \
    VEIN_TEST_HOST="$out/blood-host" VEIN_TEST_LD_LIBRARY_PATH="$out:$clr/lib" \
    VEIN_BLOOD_FFN_DIR="$out/kernels" python3 tools/server_protocol_test.py

# Rebuild every GPU kernel GPU-free: SPIR-V validation, launcher sync, spill gate.
kernels:
    out=$(mktemp -d -t vein-kernels.XXXXXX) && trap 'rm -rf "$out"' EXIT && blood_gpu/build.sh "$out" >/dev/null

# Rebuild every checked-in GLSL compute shader and fail if any checked-in SPIR-V drifted.
shaders:
    out=$(mktemp -d -t vein-shaders.XXXXXX) && trap 'rm -rf "$out"' EXIT && shaders/build.sh "$out" >/dev/null && for f in shaders/*.spv; do cmp -s "$f" "$out/${f##*/}" || { echo "shader out of sync: $f (rebuild with shaders/build.sh)" >&2; exit 1; }; done

# macOS: compile every Metal shader and check the grouped MoE kernels against a
# CPU Q4_0 reference on synthetic weights (no model file needed).
check-metal:
	@if [ "$(uname -s)" != "Darwin" ]; then echo "check-metal: macOS only, skipped"; exit 0; fi; \
	out=$(mktemp -d -t vein-metal.XXXXXX) && trap 'rm -rf "$out"' EXIT && \
	xcrun clang -fobjc-arc -O1 -Wno-gnu-folding-constant -framework Foundation -framework Metal tools/metal_check.m -o "$out/metal-check" && \
	"$out/metal-check" shaders/mac

ci: check test test-native kernels shaders check-metal
