# vein

Blood implementation of the Strix Halo (`gfx1151`, RADV) Vulkan inference
Phase 0 measurement harness. The recorded evidence, logs, conclusions, and
kill criteria live in the sibling experiment at
`../ai-inference-bench/experiments/20261223-strix-halo-vulkan-phase0/`.

## What is here

| File | Purpose |
|---|---|
| `gguf.blood` | Bounded pure-Blood GGUF header/tensor-table parser and active-weight roofline geometry |
| `logs.blood` | Parsers for llama-bench, Vulkan perf trace, memcpy/read probes, and test-backend-ops GEMV rows |
| `prefix.blood` | Recorded agentic-bench JSON scan and prefix-sharing arithmetic |
| `probe.blood` | Typed codec for the baseline prefix-concurrency probe JSON |
| `prefix_probe.blood` | Blood prefix-cache concurrency probe: spawns the pinned llama-server alone, drives concurrent loopback HTTP completions, emits timing JSON |
| `vulkan_probe.blood` | Blood FFI `vkCmdCopyBuffer` bandwidth probe reporting effective read+write GB/s |
| `jsonout.blood` | Deterministic JSON/float serialization helpers |
| `main.blood` | Subcommands: ledger/analysis build, `vk-probe`, `prefix-probe` |
| `phase0_tests.blood` | Unit tests for parsers, JSON helpers, and prefix arithmetic |

## Toolchain

Built and checked with Blood `0.0.19` (`#5e13f0cd`) and Clang 16+ (this box used
the ROCm clang 22 toolchain). The FFI probe links `libvulkan`; point the linker
and loader at the Vulkan loader when building/running:

```sh
export PATH="$HOME/.blood/bin:$PATH"
export BLOOD_CC=/nix/store/zzs6pj130ixb53698pr6khgvhddm6kdv-rocm-toolchain/bin/clang
export LIBRARY_PATH=/nix/store/s1vfc8y2v5h20ywgxhm7zhm6bavrah9m-vulkan-loader-1.4.363.0/lib
export LD_LIBRARY_PATH=/nix/store/s1vfc8y2v5h20ywgxhm7zhm6bavrah9m-vulkan-loader-1.4.363.0/lib
```

## Build the Phase 0 ledger

Reads the saved raw logs in the experiment `runs/` directory and recorded
`prefix_sha256` JSONs under the repository root, then writes `ledger.jsonl`
and `runs/analysis.json` (including the Gemma measurement and prefix probe):

```sh
cd /home/juan/projects/oss-repos/vein
blood run phase0.main -- \
  /home/juan/projects/ai-inference-bench/experiments/20261223-strix-halo-vulkan-phase0 \
  /home/juan/projects/ai-inference-bench
```

Pass any experiment directory and repository root as the two positional
arguments.

## Run the Blood probes

```sh
# Copy bandwidth ceiling (one transfer size per invocation; 128/256/512 MiB used)
blood run phase0.main -- vk-probe 512 12

# Prefix-cache concurrency probe against a standalone pinned llama-server.
# Load the release's own shared libraries into the child environment first:
REL=/opt/halo-box/releases/4a0c3570777b-slim-20261222-173049
LD_LIBRARY_PATH="$REL/bin:$LD_LIBRARY_PATH" \
  blood run phase0.main -- prefix-probe 8925

# Or point at another local GGUF, e.g. the Qwen3.8-27B target:
LD_LIBRARY_PATH="$REL/bin:$LD_LIBRARY_PATH" \
  blood run phase0.main -- prefix-probe 8926 \
  /mnt/ai_models/catalogs/halo-box/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_XL.gguf
```

`prefix-probe` only reads the local model file and serves on the requested
loopback port; it never touches the live `halo-box` service on `:8000`.

## Tests

```sh
blood test --engine vm     # pure logic tests
blood check                # types, ownership, effects
blood lint
```

External baselines (`llama-bench`, `test-backend-ops`) remain pinned binaries in
`../umallama-slim`; `vein` owns only the Blood measurement and analysis code.
