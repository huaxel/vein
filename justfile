set shell := ["bash", "-euo", "pipefail", "-c"]

# GPU-free gate: static check, quant oracle VM tests, host package check + VM
# tests, Python/shell syntax, and whitespace errors in tracked edits.
check:
    PATH="$HOME/.blood/bin:$PATH" blood check
    PATH="$HOME/.blood/bin:$PATH" blood lint
    PATH="$HOME/.blood/bin:$PATH" blood lint shared
    PATH="$HOME/.blood/bin:$PATH" blood lint libs
    PATH="$HOME/.blood/bin:$PATH" blood lint gufo_host/host
    PATH="$HOME/.blood/bin:$PATH" blood test libs/gguf_quant --engine vm
    (cd blood_gpu/check_spills && PATH="$HOME/.blood/bin:$PATH" blood check)
    (cd blood_gpu/check_spills && PATH="$HOME/.blood/bin:$PATH" blood test --engine vm)
    gufo_host/check.sh
    python3 -m py_compile tools/*.py tools/hillclimb/*.py blood_gpu/*.py \
      harness/tests/*.py \
      hub/vein-q4-gemv/tests/*.py hub/vein-q4-gemv/benchmarks/*.py \
      hub/vein-q4-gemv/torch-ext/vein_q4_gemv/*.py \
      hub/vein-gdn-rocm/tests/*.py hub/vein-gdn-rocm/benchmarks/*.py \
      hub/vein-gdn-rocm/torch-ext/vein_gdn_rocm/*.py
    python3 -m unittest discover -s tools -p 'test_*.py'
    if command -v ${CC:-cc} >/dev/null 2>&1; then ${CC:-cc} -fsyntax-only tools/ggml_dequant.c; fi
    for space in blood_gpu/tuning/*.space.json; do python3 tools/vein_tune.py lint "$(basename "$space" .space.json)"; done
    harness/build.sh
    python3 harness/tests/run_tests.py
    bash -n gufo_host/build.sh gufo_host/build-reference.sh gufo_host/check.sh gufo_host/check-cpp.sh blood_gpu/build.sh blood_gpu/build_pure.sh blood_gpu/verify_pure.sh blood_gpu/verify_routes.sh blood_gpu/verify_routes_remote.sh blood_gpu/verify_radv.sh blood_gpu/toolchain.sh shaders/build.sh harness/build.sh
    git diff --check

# Build the trusted verification harness (native, GPU-free).
harness:
    harness/build.sh

# Harness gate self-tests: known-bad mutants must fail, known-good must pass.
# Adds the Metal device cases when this host has a GPU.
harness-test: harness
    python3 harness/tests/run_tests.py

# Report whether this host can run Metal candidates (device, denormals).
metal-probe: harness
    harness/bin/vein-verify metal-probe

# Generate a sealed holdout contract for a public one. Writes mode 0600 outside
# every git checkout; the driver refuses a contract in a checkout, readable by
# group or others, or carrying the example key. Prints no shapes and no key.
# Example: just hillclimb-seal --contract harness/contracts/gemm_f32.public.json \
#   --out ~/.vein-sealed/gemm_f32.sealed.json
hillclimb-seal *args:
    python3 tools/hillclimb/seal.py {{args}}

# Drive candidate proposals through the verifier and archive verified winners.
# Example: just hillclimb --contract harness/contracts/gemm_f32.public.json \
#   --proposals P --state S \
#   --bench --baseline harness/tests/candidates/known_good.cpp
# The search never uses the sealed contract; run.py refuses --sealed.
hillclimb *args:
    python3 tools/hillclimb/run.py {{args}}

# One-shot holdout check of the archived elites, run after the search stops.
# It uses the sealed contract up (records that beside it) and writes its report
# beside the contract, not in the search state directory.
# Example: just hillclimb-final --state S --contract harness/contracts/gemm_f32.public.json \
#   --sealed ~/.vein-sealed/gemm_f32.sealed.json \
#   --baseline harness/tests/candidates/known_good.cpp
hillclimb-final *args:
    python3 tools/hillclimb/final.py {{args}}

# Paired ABBA A/B benchmark runner; pass tools/bench_ab.py arguments after `--`.
bench-ab *args:
    python3 tools/bench_ab.py {{args}}

# List committed golden top-k logits snapshots (GPU-free).
golden-list:
    python3 tools/golden_logits.py list --dir tests/golden

# Record a golden JSON from an existing raw f32 logits dump (GPU-free).
# Example: just golden-record --engine gemma4 --model M.gguf --ids ids.u32 \
#   --logits out.f32 --out tests/golden/name.json --top-k 50
golden-record *args:
    python3 tools/golden_logits.py record {{args}}

# Check an existing raw f32 logits dump against a golden snapshot (GPU-free;
# produce the dump separately with `vein gemma4 prefill` or `vein qwen logits`).
# Example: just golden-check --golden tests/golden/name.json --logits out.f32
golden-check *args:
    python3 tools/golden_logits.py check {{args}}

# R03: machine-checked GGUF dequant equivalence. Proves the Q4_K/Q5_K/Q6_K/Q8_0
# decode math equals an independent layout spec (SMT, z3), then cross-checks the
# proved model against the shipped libs/gguf_quant code executed natively, and
# against upstream ggml when libggml-base is installed (anchors the spec itself).
# Needs z3 (nixpkgs#z3) and the Blood toolchain; set Z3_BIN to reuse one.
# See docs/quant-equivalence.md.
quant-equiv:
    z3=${Z3_BIN:-$(nix build --no-link --print-out-paths "nixpkgs#z3")/bin/z3}; \
    ggml=""; if ls ${GGML_BASE_LIB:-$HOME/.nix-profile/lib/libggml-base.dylib} >/dev/null 2>&1; then ggml="--ggml"; fi; \
    Z3_BIN="$z3" python3 tools/quant_equiv.py --z3 "$z3" --self-test && \
    Z3_BIN="$z3" python3 tools/quant_crosscheck.py --z3 "$z3" --self-test --sweep 8 $ggml && \
    Z3_BIN="$z3" python3 tools/quant_dot.py --z3 "$z3" --self-test && \
    Z3_BIN="$z3" python3 tools/quant_fuzz.py --z3 "$z3" --self-test $ggml && \
    Z3_BIN="$z3" python3 tools/quant_gpu_ref.py --z3 "$z3" --self-test --blocks 16 && \
    Z3_BIN="$z3" python3 tools/quant_metal_ref.py --z3 "$z3" --self-test

# GPU-free C++/HIP syntax check for standalone shims/kernels, plus the Gufo-
# dependent host shims when a Gufo checkout is available.
check-cpp:
    gufo_host/check-cpp.sh

# Workspace unit tests in the VM (root CLI plus host package).
test:
    PATH="$HOME/.blood/bin:$PATH" blood test --engine vm --skip-tag native

# Fast GPU-free subset: static checks plus VM tests (no native/kernels/shaders).
ci-fast: check test

# Native tokenizer edge cases need CAlloc and the host linker.
test-native:
    cc=${BLOOD_CC:-$(nix build --no-link --print-out-paths "nixpkgs#llvmPackages_22.clang^out")/bin/clang}; \
    lib=${LIBRARY_PATH:-$(nix build --no-link --print-out-paths "nixpkgs#vulkan-loader^out")/lib}; \
    BLOOD_CC="$cc" LIBRARY_PATH="$lib" PATH="$HOME/.blood/bin:$PATH" blood test --engine native --tag native

# R02 GPU lanes: differential-fuzz Blood compute kernels against a Python model.
# Opt-in and GPU-scheduled: lavapipe first (CPU software Vulkan, no GPU lock), then
# gfx1151 through HIP under the GPU lock. Add --lane radv for the same SPIR-V
# modules on Mesa's Radeon driver, which also holds the lock.
# See docs/research-experiments.md R02 for what these prove and what they do not.
fuzz-gpu *args:
    python3 tools/blood_fuzz_gpu.py --self-test {{args}}

# The same tool with an explicit mode; pass --ops, --campaign N, --lane spv|hip.
fuzz-gpu-run *args:
    python3 tools/blood_fuzz_gpu.py {{args}}

# Optional: run pure-Blood SPIR-V kernels on Mesa lavapipe (software Vulkan).
test-lavapipe:
    out=$(mktemp -d -t vein-lavapipe.XXXXXX) && trap 'rm -rf "$out"' EXIT && \
    cc=${BLOOD_CC:-$(nix build --no-link --print-out-paths "nixpkgs#llvmPackages_22.clang^out")/bin/clang}; \
    lib=${LIBRARY_PATH:-$(nix build --no-link --print-out-paths "nixpkgs#vulkan-loader^out")/lib}; \
    icd=${LAVAPIPE_ICD:-$(nix build --no-link --print-out-paths "nixpkgs#mesa^out")/share/vulkan/icd.d/lvp_icd.x86_64.json}; \
    blood_gpu/build_pure.sh "$out" >/dev/null; \
    BLOOD_CC="$cc" LIBRARY_PATH="$lib" PATH="$HOME/.blood/bin:$PATH" blood build --release -o "$out/vein" >/dev/null; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-blocksum "$out/blocksum.spv" 1024; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-blocksum "$out/blocksum_wave.spv" 1024; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-i8gemm "$out/i8gemm.spv" 64 64 64; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-rmsnorm "$out/rmsnorm.spv" 64; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-f32gemm "$out/f32gemm.spv" 64 64 64; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-f32sum "$out/f32sum.spv" 1024; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-blocksum "$out/blocksum.spv" 1000; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-blocksum "$out/blocksum_wave.spv" 1000; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-i8gemm "$out/i8gemm.spv" 96 80 128; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-rmsnorm "$out/rmsnorm.spv" 17; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-f32gemm "$out/f32gemm.spv" 96 80 128; \
    VK_ICD_FILENAMES="$icd" "$out/vein" blood-f32sum "$out/f32sum.spv" 1000

# Optional: legacy prototype probes on Mesa lavapipe (comparison only).
test-lavapipe-legacy:
    out=$(mktemp -d -t vein-lavapipe-legacy.XXXXXX) && trap 'rm -rf "$out"' EXIT && \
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
    VEIN_TEST_HOST="$out/blood-host" VEIN_TEST_LD_LIBRARY_PATH="$out:$clr/lib" \
    python3 tools/server_protocol_test.py

# Rebuild every production kernel (pure Blood): gfx1151 HSACO, coop SPIR-V, strict spill gate.
kernels:
    out=$(mktemp -d -t vein-kernels.XXXXXX) && trap 'rm -rf "$out"' EXIT && blood_gpu/build_pure.sh "$out" >/dev/null

# Rebuild the legacy shim kernels (comparison only).
kernels-legacy:
    out=$(mktemp -d -t vein-kernels-legacy.XXXXXX) && trap 'rm -rf "$out"' EXIT && blood_gpu/build.sh "$out" >/dev/null

# Build and verify the pure-Blood kernels on gfx1151 (needs ROCm/HIP GPU + Nix).
kernels-verify:
    out=$(mktemp -d -t vein-kernels-verify.XXXXXX) && trap 'rm -rf "$out"' EXIT && blood_gpu/build_pure.sh "$out" >/dev/null && blood_gpu/verify_pure.sh "$out"

# Verify the pure-Blood kernels on a remote gfx1151 host (default: fram).
# rsyncs the tree, builds the kernels there, then runs the HIP verify modes on
# the real GPU. The host needs a GPU-capable Blood (blood-pr) and Nix.
kernels-verify-remote host="fram":
    rsync -a --exclude=.git ./ "{{host}}:vein/"
    ssh "{{host}}" 'cd vein && export PATH="$HOME/.blood/bin:$PATH" && blood_gpu/build_pure.sh "$HOME/vein-kernels" >/dev/null && blood_gpu/verify_pure.sh "$HOME/vein-kernels"'

# Run every shipped variant of shaders/routed_q4k.comp on a remote GPU against
# synthetic expert tensors: realistic weights (all must pass) and the boundary
# corpus whose scales overflow the kernel's f16 staging (must report non-finite).
routed-probe-remote host="fram":
    out=$(mktemp -d -t vein-routed.XXXXXX) \
    && trap 'rm -rf "$out"' EXIT \
    && python3 tools/synth_routed_gguf.py --out "$out/m64.gguf" --m 64 --corpus realistic >/dev/null \
    && python3 tools/synth_routed_gguf.py --out "$out/m128.gguf" --m 128 --corpus realistic >/dev/null \
    && python3 tools/synth_routed_gguf.py --out "$out/m256.gguf" --m 256 --corpus realistic >/dev/null \
    && python3 tools/synth_routed_gguf.py --out "$out/fuzz.gguf" --m 64 --corpus fuzz >/dev/null \
    && rsync -a --exclude=.git ./ "{{host}}:vein/" \
    && scp -q "$out/m64.gguf" "{{host}}:/tmp/vein-m64.gguf" \
    && scp -q "$out/m128.gguf" "{{host}}:/tmp/vein-m128.gguf" \
    && scp -q "$out/m256.gguf" "{{host}}:/tmp/vein-m256.gguf" \
    && scp -q "$out/fuzz.gguf" "{{host}}:/tmp/vein-fuzz.gguf" \
    && ssh "{{host}}" 'cd vein && export PATH=$HOME/.blood/bin:$PATH; \
      cc=$(nix build --no-link --print-out-paths "nixpkgs#llvmPackages_22.clang^out")/bin/clang; \
      lib=$(nix build --no-link --print-out-paths "nixpkgs#vulkan-loader^out")/lib; \
      icd=$(nix build --no-link --print-out-paths "nixpkgs#mesa^out")/share/vulkan/icd.d/radeon_icd.x86_64.json; \
      BLOOD_CC=$cc LIBRARY_PATH=$lib blood build --release -o $HOME/vein-radv/vein >/dev/null; \
      probe() { VK_ICD_FILENAMES=$icd $HOME/vein-radv/vein routed-probe "$@" 2>/dev/null | grep check:; }; \
      echo "== v1 BM=64 realistic"; probe /tmp/vein-m64.gguf blk.0.ffn_gate_exps.weight 64 2 2 1 64; \
      echo "== v2 BM=64 realistic";  probe /tmp/vein-m64.gguf blk.0.ffn_gate_exps.weight 64 2 2 2 64; \
      echo "== v2 BM=128 realistic"; probe /tmp/vein-m128.gguf blk.0.ffn_gate_exps.weight 64 2 2 2 128; \
      echo "== v2 BM=256 realistic"; probe /tmp/vein-m256.gguf blk.0.ffn_gate_exps.weight 64 2 2 2 256; \
      echo "== v1 BM=64 boundary corpus (scales 1008x f16 max, expected to fail)"; \
      probe /tmp/vein-fuzz.gguf blk.0.ffn_gate_exps.weight 64 2 2 1 64 || true'

# Sweep the routed kernel across the widths vein runs (K = 256..8192) and
# require every one to pass the derived gate: the hardware version of the
# link-5 headroom claim.
routed-widths-remote host="fram":
    rsync -a --exclude=.git ./ "{{host}}:vein/"
    ssh "{{host}}" 'cd vein && export PATH=$HOME/.blood/bin:$PATH; \
      icd=$(nix build --no-link --print-out-paths "nixpkgs#mesa^out")/share/vulkan/icd.d/radeon_icd.x86_64.json; \
      test -x $HOME/vein-radv/vein || { echo "no runner: run just routed-probe-remote first" >&2; exit 2; }; \
      fail=0; \
      for k in 256 512 1024 2048 4096 5632 8192; do \
        python3 tools/synth_routed_gguf.py --out /tmp/vein-w$k.gguf --k $k --corpus realistic >/dev/null; \
        line=$(VK_ICD_FILENAMES=$icd $HOME/vein-radv/vein routed-probe /tmp/vein-w$k.gguf blk.0.ffn_gate_exps.weight 64 2 2 1 64 2>/dev/null | grep "check:"); \
        echo "k=$k $line"; \
        case "$line" in *PASS*) ;; *) fail=1;; esac; \
      done; \
      test $fail -eq 0 && echo "all widths pass the derived gate"'

# Run the cooperative (Vulkan SPIR-V) kernels on a remote GPU through RADV,
# i.e. the Vulkan lowering on hardware rather than on lavapipe.
kernels-verify-vulkan-remote host="fram":
    rsync -a --exclude=.git ./ "{{host}}:vein/"
    ssh "{{host}}" 'cd vein && export PATH="$HOME/.blood/bin:$PATH" && blood_gpu/verify_radv.sh "$HOME/vein-radv"'

# Rebuild every checked-in GLSL compute shader and fail if any checked-in SPIR-V drifted.
shaders:
    out=$(mktemp -d -t vein-shaders.XXXXXX) && trap 'rm -rf "$out"' EXIT && shaders/build.sh "$out" >/dev/null && for f in shaders/*.spv; do cmp -s "$f" "$out/${f##*/}" || { echo "shader out of sync: $f (rebuild with shaders/build.sh)" >&2; exit 1; }; done

# macOS: compile every Metal shader and run the model-free synthetic-tensor
# parity suite (grouped MoE, softcap, long-context attention, Qwen IQ4_XS/Q6_K
# GEMV, skinny verify QMM, Gemma-4 fused decode epilogue, online-softmax
# FlashAttention q_attn_flash/g4_attn_flash/g4_attn_flash512, and QK tiles).
# No model file needed.
check-metal:
	@if [ "$(uname -s)" != "Darwin" ]; then echo "check-metal: macOS only, skipped"; exit 0; fi; \
	out=$(mktemp -d -t vein-metal.XXXXXX) && trap 'rm -rf "$out"' EXIT && \
	xcrun clang -fobjc-arc -O1 -Wno-gnu-folding-constant -framework Foundation -framework Metal tools/metal_check.m -o "$out/metal-check" && \
	"$out/metal-check" shaders/mac && \
	xcrun -sdk macosx metal -fno-fast-math -c shaders/mac/muse.metal -o "$out/muse.air" && \
	xcrun -sdk macosx metal -fno-fast-math -c shaders/mac/muse_dflash.metal -o "$out/muse_dflash.air"

# macOS: prove the threadgroup reductions are invariant to simdgroup skew.
# Runs every two-phase reduction (the Gemma-4 and Qwen router top-k kernels) with
# the odd simdgroups delayed after each barrier, and requires the result not to
# move. --self-test also deletes a real barrier and requires the probe to catch
# it, which is what makes a pass meaningful: an ordinary parity run cannot see a
# missing barrier at all. No model file needed.
metal-race-probe:
	@if [ "$(uname -s)" != "Darwin" ]; then echo "metal-race-probe: macOS only, skipped"; exit 0; fi; \
	python3 tools/metal_race_probe.py --self-test

# Static companion to metal-race-probe: list every threadgroup slot whose access
# direction flips between two different thread sets with no barrier in between,
# which is where a two-phase reduction has to be checked by eye. Reads the
# shaders as text, so it runs on any host in milliseconds and needs no GPU.
# Reviewed-safe sites are named with their reason in the script's REVIEWED map.
shaders-reduction-audit:
    python3 tools/shaders_reduction_audit.py

# Manifest a classical auto-tuner consumes: tiers, domains, derived geometry, predicates.
space-manifest kernel target="rocm:gfx1151":
    python3 tools/vein_tune.py manifest {{kernel}} --target {{target}}

space-feasible kernel target="rocm:gfx1151":
    python3 tools/vein_tune.py feasible {{kernel}} --target {{target}}

# Specialize, compile and resource-gate every feasible config (cache: ~/.cache/vein-tuning).
space-sweep kernel *args:
    python3 tools/vein_tune.py sweep {{kernel}} {{args}}

# Fail when the host routes a call to a Blood kernel that is slower than the Gufo
# kernel it replaces, and prove each switched-off kernel would be caught.
# Needs an idle gfx1151 GPU, the pure-Blood kernels and gufo_host/build.sh output.
routes-verify kernels host:
    blood_gpu/verify_routes.sh {{kernels}} {{host}}

# Copy the tree to a temp directory on the host and build both sides in it, so the
# host's own checkouts and kernel directories are left alone.
# The same check on a remote gfx1151 host (default: fram):
routes-verify-remote host="fram":
    blood_gpu/verify_routes_remote.sh {{host}}

# Run every feasible SPIR-V variant on a Vulkan device and compare bit for bit with
# the CPU (macOS: Mesa KosmicKrisp from Nix; elsewhere set VK_DRIVER_FILES to choose).
# On a gfx1151 host: just space-verify f32gemm --target rocm:gfx1151 --bench
space-verify kernel="f32gemm" *args:
    python3 tools/vein_tune.py verify {{kernel}} {{args}}

# Reject hardcoded tuning values in kernel structure and a stale knobs file.
space-lint kernel="f32gemm":
    python3 tools/vein_tune.py lint {{kernel}}

ci: check test test-native kernels shaders check-metal metal-race-probe shaders-reduction-audit check-cpp
