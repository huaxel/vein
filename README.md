# vein

Blood implementation of the Strix Halo (`gfx1151`, RADV) Vulkan inference
Phase 0 measurement harness, plus the macOS Metal engine
([docs/mac.md](docs/mac.md)). The recorded evidence, logs, conclusions, and
kill criteria for the phase-0 work live in the separate `ai-inference-bench`
repo, in the phase-0 experiment (`20261223-strix-halo-vulkan-phase0/`).

See [docs/research.md](docs/research.md) for the research goals and what to run next,
and [VISION.md](VISION.md) for the vision covering the Strix Halo
(Vulkan/RADV and ROCm/HIP) and macOS Metal paths. It is expected to shift with measurements; the dated evidence
and kill criteria stay in `ai-inference-bench`. Open work is tracked in
[BACKLOG.md](BACKLOG.md).

## What is here

| File | Purpose |
|---|---|
| `workspace.blood` | Blood workspace members: root CLI, `libs/*`, `shared/`, and `gufo_host/host/` |
| `libs/` | Pure `caps: []` libraries with colocated tests: `gguf_quant`, `bpe_gguf`, `unicode_flags`, `ledger`, `pack_policy`, `chat_template` |
| `libs/gguf_quant/` + `shared/gguf.blood` | Bounded pure-Blood GGUF header/tensor-table parser, active-weight roofline geometry, f16/Q4_K/Q5_K/Q6_K/Q8_0 decode and row dots, an independent ggml oracle, and expert-tile routing; `shared/gguf.blood` is the filesystem adapter |
| `libs/unicode_flags/` + `shared/tokenizer.blood` | Blood port of llama.cpp's Qwen4/Qwen35 byte-level BPE tokenizer (pre-tokenizer split, merges, special-token partition, byte map) |
| `libs/bpe_gguf/` + `shared/tokenizer_gguf.blood` | Pure GGUF tokenizer metadata reader (`tokenizer.ggml.*`) plus C-ABI tokenizer state adapters |
| `libs/chat_template/` | Pure renderer for Qwen4/Gemma4 Jinja chat templates and shared OpenAI/Anthropic request translation |
| `libs/api_core/` | Pure OpenAI/Anthropic SSE protocol, tool-call parsing, CORS/HTTP head, stop and cached-prefix helpers shared by Mac servers and the Linux host |
| `shared/sampler_llama.blood` | Blood port of llama.cpp's CPU samplers (greedy/top-k/top-p/min-p/temp/dist), MT19937 and uniform draws |
| `shared/libm.blood`, `shared/lookup.blood`, `shared/passes.blood`, `shared/args.blood` | Shared math, lookup, pass, and argument helpers for the root CLI and host |
| `libs/ledger/` + `logs.blood`, `prefix.blood` | Parsers for llama-bench, Vulkan perf trace, memcpy/read probes, and test-backend-ops GEMV rows, deterministic JSON/float helpers, and recorded agentic-bench prefix arithmetic (`logs.blood`/`prefix.blood` are filesystem adapters) |
| `probe.blood` | Probe JSON codec |
| `prefix_probe.blood`, `vulkan_probe.blood`, `coopmat_probe.blood` | Prefix-cache concurrency probe, Vulkan copy bandwidth probe, and cooperative-matrix ceiling probe |
| `vkctx.blood` | Shared Vulkan compute context: device features, mapped UMA buffers, N-binding pipelines with push constants, timed dispatch |
| `routed_probe.blood` + `shaders/routed_q4k.comp` | Routed MoE Q4_K GEMM (v1, correctness first) on real GGUF expert weights, timed and checked against the reference |
| `dense_probe.blood`, `read_bw.blood`, `blood_kernel_run.blood`, `logits.blood` | Dense/read/kernel probes and logits fixtures |
| `metal.blood`, `metal_probe.blood`, `mac/metal_ctx.m` | Metal C-ABI host shim and Blood bindings plus the GEMV bandwidth probe (macOS arm64) |
| `gemma4.blood`, `dflash.blood`, `shaders/mac/gemma4.metal`, `shaders/mac/dflash.metal` | gemma-4-26B-A4B Metal decode/prefill engine and DFlash speculative draft model |
| `qwen.blood` + `shaders/mac/qwen.metal` | Qwen3.6-35B-A3B hybrid Gated Delta Net + full-attention Metal decode/prefill/MTP engine |
| `serve_common.blood` | Shared Mac HTTP server helpers: request guards, CORS/preflight, Anthropic stream/tool helpers, `/props`, `/slots`, `/tokenize` |
| `shaders/` | GLSL compute kernels and checked-in SPIR-V; `shaders/build.sh` rebuilds and verifies them |
| `main.blood` | Root CLI: ledger/analysis build plus `tokenize`, `detokenize`, `chat-format`, `geom`, `tensors`, `q4k-check`, `prefill-geom`, `roofline`, `gen-logits`, `sampler-bench`, `topk-bench`, `vk-probe`, `coop-probe`, `routed-probe`, `dense-probe`, `read-bw`, `prefix-probe`, the Metal `metal-probe` / `gemma4` / `qwen` groups on macOS, and `blood-*` kernel probes |
| `gufo_host/host/` | Host binary (`hostentry.main`): `model`, `decode-gen`, `decode-nll`, `batch-gen`, `batch-spec-gen`, `batch-dflash-gen`, `spec-gen`, `dflash-gen`, `packed-prefill`, `serve`, and related checks |
| `gufo_host/build.sh` | Builds pinned Gufo kernels, C++ shim/controls, and the Blood host with cached native objects |
| `blood_gpu/build.sh` | Builds SPIR-V and gfx1151 kernels from `blood_gpu/kernels.manifest` with validation and spill gate |
| `blood_gpu/retarget_llvm.cpp` | LLVM 22 C++ IR/SPIR-V retargeting helper for the Blood GPU kernels |
| `phase0_tests.blood` | Root unit tests for parsers, JSON helpers, sampler, arguments, and prefix arithmetic |
| `improvement_tests.blood` | Additional root VM regression tests for argument helpers, prefill passes, and related edges |
| `plans/` | Implementation plans and status (`plans/README.md`, `plans/006-100-improvements.md`) |
| `hub/` | Draft Hugging Face Kernel Hub source repos (`vein-gdn-rocm/`, `vein-q4-gemv/`) with README/CARD files |
| `harness/` | Trusted verification harness (`vein-verify`): FP64 oracle, ULP/Higham gates, adversarial generators, poisoned buffers, cache-cold timing, AMDGPU metadata resource gate, sealed holdout; see [`harness/README.md`](harness/README.md) and [`docs/hillclimb-harness.md`](docs/hillclimb-harness.md) |
| `tools/` | Python helpers and unit tests (including the standalone `quant_oracle.py` ggml reference), llama.cpp reference/dump C++ tools, and `tools/hillclimb/` (worktree-isolated proposal driver, MAP-Elites archive, dual memory) |
| `controls/` | Gufo Rust sampler control bench (`gufo-sampler-bench`) |
| `docs/roofline.md`, `docs/mac.md`, `docs/server-api.md`, `docs/cli.md`, `docs/nanoattention-muse-glimmer.md`, `docs/backend-benchmark.md`, `BACKLOG.md`, `VISION.md`, `upstream/` | First-principles roofline analysis and task inventory across all workloads/models, macOS engine notes/measurements, server endpoint matrix and loopback/CORS policy, CLI reference, M5 comparison with nanoattention/Splash, compiler backend benchmark, open engineering items, vision, upstream Blood issue/PR drafts |

Server endpoint capabilities and the canonical loopback/CORS policy are in
[`docs/server-api.md`](docs/server-api.md#loopback-and-cors-policy). CLI
commands, defaults, and ranges are in [`docs/cli.md`](docs/cli.md).
First-principles workload rooflines and the prioritized task inventory are in
[`docs/roofline.md`](docs/roofline.md).

## License

This repository is MIT-licensed; see [`LICENSE`](LICENSE). Ideas and
architecture notes were compared against community peers tracked in the
external `blood-ecosystem` snapshot, whose licenses vary and include
no-license/`NOASSERTION` repositories. No peer code is copied into this
repository without a compatible license and attribution; review a peer's
license before borrowing code rather than only ideas.

## Toolchain

Built and checked with Blood `0.0.28` (`#43475fb3`) and Clang 16+ (this box used
the ROCm clang 22 toolchain). The FFI probe links `libvulkan`; resolve the
toolchain and Vulkan loader from Nix when building/running:

```sh
export PATH="$HOME/.blood/bin:$PATH"
export BLOOD_CC=$(nix build --no-link --print-out-paths "nixpkgs#rocmPackages.rocm-toolchain^out")/bin/clang
loader=$(nix build --no-link --print-out-paths "nixpkgs#vulkan-loader^out")/lib
export LIBRARY_PATH="$loader" LD_LIBRARY_PATH="$loader"
```

`gufo_host/build.sh` resolves its own ROCm CLR/HIP packages; `blood_gpu/build.sh`
resolves LLVM, SPIR-V tools, and the ROCm toolchain in one Nix call, with
`BLOOD_GPU_ROCM` available as a bin-directory override.

The root CLI, `libs/*`, `shared/`, and `gufo_host/host/` are Blood workspace
members (`workspace.blood`). `libs/` holds the pure `caps: []` libraries and
`shared/` holds the modules and host adapters both programs compile against;
the root package depends on `shared`, which depends on Blood's `gguf` package.
The workspace lock is `package.lock`, with member locks beside each package;
`blood pkg lock` refreshes them and `blood check` fetches missing packages
into the user cache.

## Build the Phase 0 ledger

Reads the saved raw logs in the experiment `runs/` directory and recorded
`prefix_sha256` JSONs under the repository root, then writes `ledger.jsonl`
and `runs/analysis.json` (including the Gemma measurement and prefix probe):

```sh
blood run phase0.main -- \
  <experiment-dir> \
  <ai-inference-bench-root>
```

Run from the repo root; pass any experiment directory and `ai-inference-bench`
repository root as the two positional arguments (for example the phase-0
experiment `20261223-strix-halo-vulkan-phase0/`).

## Run the Blood probes

```sh
# Copy bandwidth ceiling (one transfer size per invocation; 128/256/512 MiB used)
blood run phase0.main -- vk-probe 512 12

# Active geometry of any GGUF; pass every shard of a split model
# (beware `*00002*` also matching `-00001-of-00002`)
blood run phase0.main -- geom M-00001-of-00002.gguf M-00002-of-00002.gguf

# Coopmat ceiling: workgroups, local size, iterations, required subgroup
# (0 = driver default, 32, 64), reps. Measured ~54.5 TF on gfx1151.
blood run phase0.main -- coop-probe 2560 256 4096 0 5

# Tensor table and Q4_K block sanity (CPU only)
blood run phase0.main -- tensors MODEL.gguf _exps
blood run phase0.main -- q4k-check MODEL.gguf blk.0.ffn_gate_exps.weight

# Tokenize raw text with the model's tokenizer (llama.cpp-compatible; prints IDs)
blood run phase0.main -- tokenize MODEL.gguf PROMPT.txt
# flags: --add-special, --no-parse-special

# Render an OpenAI-style request JSON with the Qwen4 chat template
blood run phase0.main -- chat-format REQUEST.json

# Raw bytes of a u32 LE token-id list (detokenize; llama.cpp-compatible)
blood run phase0.main -- detokenize MODEL.gguf IDS.i32

# Routed Q4_K MoE GEMM on one layer's experts: GGUF [tensor] [tokens] [top_k] [reps]
# Prints useful TFLOPS (padding excluded) and fails unless all 512 sampled
# outputs match the CPU reference.
blood run phase0.main -- routed-probe MODEL-00001-of-00002.gguf blk.0.ffn_gate_exps.weight 4096 8 5
```

Correctness without the GPU: run the same SPIR-V on Mesa's CPU Vulkan driver
(llvmpipe/lavapipe, which also exposes `VK_KHR_cooperative_matrix`) by
restricting the loader to it. Timings there are meaningless; the check is not.

```sh
VK_DRIVER_FILES=/run/opengl-driver/share/vulkan/icd.d/lvp_icd.x86_64.json \
  ./vein routed-probe MODEL-00001-of-00002.gguf blk.23.ffn_up_exps.weight 4096 8 1
```

Verified 2026-12-23 on lavapipe: layer 0 gate (256 tokens) and layer 23 up
(4,096 tokens, 641 tiles) both 512/512 within tolerance, worst error
3.1e-5 of sum |w x|. Three injected shader bugs (swapped Q4_K nibbles,
row-major result store, wrong scale/min unpacking for sub-blocks 4..7) each
fail the check (12, 48 and 23 of 512 within tolerance), so the check catches
layout and dequant errors.

Static ISA analysis (no GPU): `RADV_FORCE_FAMILY=gfx1151` gives RADV a null
device that compiles for Strix Halo without hardware, and `RADV_DEBUG=shaders`
dumps ACO's code. `vein isa-stats` classifies the hottest loop:

```sh
VK_DRIVER_FILES=/run/opengl-driver/share/vulkan/icd.d/radeon_icd.x86_64.json \
RADV_FORCE_FAMILY=gfx1151 RADV_DEBUG=shaders,nocache \
  ./vein vk-compile shaders/routed_q4k_v2_bm256.spv 5 16 2> v2.isa
./vein isa-stats v2.isa
```

| kernel | WMMA | VALU | LDS | VMEM | WMMA issue share (upper) |
|---|---:|---:|---:|---:|---:|
| coopmat_peak (calibration) | 4 | 0 | 0 | 0 | 1.00 |
| routed v1 (64x64 tiles, byte loads) | 8 | 184 | 73 | 21 | 0.41..0.58 |
| routed v2 (16-row tiles, <=8 per group, word/uvec4 loads), full group | 16 | 83 | 75 | 4 | 0.76..0.86 |

Per extra token tile v2 adds 1 WMMA + ~1 VALU + 4 LDS loads; at the measured
pp4096 fill (5.66 tiles per group) the share is ~0.70..0.82, i.e. an
issue-bound ceiling of ~36..42 TF after 5.8% padding (v1: ~18..25 TF).
VALU at 1..2 cycles per wave64 op and 32 cycles per WMMA; latency, barriers
and memory are ignored, so these are upper bounds.

Memory is the bigger risk: `routed-probe` also prints a no-cache traffic
model. Every feature-block workgroup re-reads its group's activations, so at
pp4096 v2 moves 0.23 GB of weights and 1.14 GB of activations per GEMM;
38.7 TF needs ~770 GB/s, while DRAM gives 222.7 GB/s (~11 TF if nothing is
cached). The 16.8 MB activation matrix fits in the 32 MB Infinity Cache, so the
outcome hinges on its re-read bandwidth, which is not yet measured. A wider
feature tile cuts re-reads by BM/64 (BM=512 brings the no-cache need to
~207 GB/s), at the cost of accumulator registers.

v2 takes the feature-tile width BM as a compile-time define (Gufo's routed
kernel uses 128/256 and halo-box's fused MoE kernel 128 features per
workgroup). `routed-probe ... 2 BM` picks `shaders/routed_q4k_v2_bm{BM}.spv`;
the default is BM=256. Static gfx1151 results (RADV shaderstats, no GPU):

| kernel | VGPRs | spills | waves/SIMD | WMMA share, full group | issue-bound TF at 5.66 tiles/group | no-cache GB/s at 38.7 TF |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 60 | 0 | 24 | 0.41..0.58 | ~18..25 | 970 |
| v2 BM=64 | 72 | 0 | 16 | 0.75..0.86 | 35.6..42.0 | 770 |
| v2 BM=128 | 96 | 0 | 12 | 0.80..0.89 | 38.8..44.2 | 449 |
| v2 BM=256 | 168 | 0 | 8 | 0.82..0.90 | 39.6..44.7 | 288 |

All BM variants pass 512/512 on llvmpipe. llvmpipe runs 32 subgroups per
workgroup, which only exercises the "wide" tile-ownership branch; building
with `-DLOGICAL_NSG=4` makes it run the wave64 "narrow" branch used by BM=128
and BM=256 on RADV (all three pass; a mutated row mapping fails 325/512), and
a VM test checks that every tile is owned exactly once for 4, 8 and 32
subgroups.

Prefill work split (`vein prefill-geom SHARD...`): per prompt token, routed
experts are 1.03 B params and dense projections 1.85 B (35.8% / 64.2% of
5.76 GFLOP matmul work); the 0.51 B output head runs only for the last token.
So a routed-MoE kernel alone bounds the end-to-end prefill gain at about
1.56x even if infinitely fast (about 1.19x at 40 TF against Gufo's 21.8 TF
average); a 1.5x win also needs faster dense Q8_0 projections. Earlier TF
numbers that used 2 x 3.40 B per token overstate prefill work by 15%.

Dense path: Gufo runs the Q8_0 dense projections with its own
W8A8 int8 WMMA kernel (`W8A8BlockedWmmaGEMMKernel`, 128x128 tiles, 8 waves,
activations quantized to Q8, per-32 scales applied to int32 partials, grouped
raster so activation tiles stay cached; `kernels_gemm.hip.cpp`). On Vulkan
the per-element rescale needs `VK_NV_cooperative_matrix2` per-element
operations (RADV reports `cooperativeMatrixPerElementOperations`); the
alternatives are f16 dequant (as routed v2) or a load-time f16 weight copy
(2x the 1.85 GB/token-class weights' memory). The measured `dense_probe` below
reaches 12.7 TF and misses the ~30 TF gate; `q8_0_dequant`/`q8_0_row_dot_abs`
are the reference for follow-up kernels.

Blood vs Rust on the engines' CPU layer (no GPU): Gufo uses Rust for its CLI,
HTTP, protocols, and per-token sampler `gufo-logit-sampler`; Crucible uses it
for its server and tokenizers. The forward pass is C++/HIP. `sampler.blood`
ports Gufo's greedy sampler and `controls/gufo-sampler-bench` runs Gufo's own
crate on the same files:

```sh
D=$(mktemp -d); ./vein gen-logits $D 64      # 64 x 248,320 rows + penalties
<control>/gufo-sampler-bench $D 248320 15
./vein sampler-bench $D 248320 15
cmp $D/tokens.rust.u32 $D/tokens.blood.u32   # must be identical
```

Gufo's production Qwen4 path (top_k 20 + top_p + draw) is `topk-bench`
(`<control> $D 248320 15 topk`, `./vein topk-bench $D 248320 15 [tuned]`,
`cmp $D/topk.rust.bin $D/topk.blood.bin`): bit-identical distributions and
draws; Blood 1.02-1.03x of Rust with Rust's selection scheme, about 1.00x
with an insertion top-20. A Hoare quickselect first measured 1.45x, an
algorithm difference, not a language one.

Greedy result (5 interleaved rounds): Blood within 0.995x..1.022x of Rust after
removing a per-block horizontal reduction (ranges include 1.0); about 1.05x
for the faithful port. Tokens byte-identical. Details and raw runs in the
phase-1 experiment README.

Dense Q8_0 prefill GEMM (`dense_probe.blood`, `shaders/dense_q8_0.comp`):
the other 64% of Qwen4's prefill matrix work (attn_qkv_gate 2048x12288,
ssm_out 4096x2048, hc_* 8192x260). One workgroup computes 64 features x 64
tokens: each of four subgroups owns 16 features and all four 16-token tiles,
the block scale is read once per (row, block) into shared memory, and the
weights are dequantized to f16 for the matrix units.
`./vein dense-probe [M] [K] [N] [reps] [spv]` checks every output against
the CPU reference; synthetic full-range weights, K padded to whole 32-value
blocks and N to 64 tokens as a prefill batch is.

```sh
./vein dense-probe 12288 2048 256 2     # attn_qkv_gate at pp4096-sized batch
```

Checks: every token up to N=256, then an odd stride that still visits all 64
token positions of the tile. Lavapipe: (8192,260,64) 524,288,
(2048,4096,256) 524,288 and (12288,2048,256) 3,145,728 elements, all within
1e-4 of sum|wx|; a mutant that reuses one token tile and one without the
scale-cache barrier both fail. (An earlier version of the check stepped by
N/8 and never looked at two of the four token tiles.)

**Measured on the GPU (2026-12-23): both kernels miss the ~30 TF gate.**
Routed v2 peaks at 12.8 TF and this kernel at 12.7 TF, against a 49-55 TF
matrix ceiling in the same session. The static matrix-share figures here and
above are upper bounds, and were about 3x too optimistic. Details are in the
phase-1 Gufo-bar experiment (`20261223-strix-halo-phase1-gufo-bar/`) in the
`ai-inference-bench` repo.

Blood host on Gufo's HIP kernels (`gufo_host/`, own package): Blood drives
Gufo's real prefill kernels with outputs bit-identical to a C++ host. See
`gufo_host/README.md`.

The whole Qwen4-35B prefill in Blood (`gufo_host/host/model.blood`): 40 layers
(30 recurrent, 10 attention with the block indexer), the n-gram layer at depth
1 and the Q6_K head, from an empty state, with one layer's weights on the
device at a time so it needs under 2 GiB of GPU memory instead of 25. Every
64th position is checked against Gufo's scalar float reference after every
layer, and the logits of those positions against the same reference. At 1,088
tokens the residual after layer 39 is off by 0.106 median (Gufo's own
int8-rounding emulation: 0.129) and the logits by 0.0166 nats mean KL
(emulation: 0.0369), top-1 agreeing 16/17 (emulation 14/17); at 4,096 tokens,
where every row past 2,048 reads the indexer's block mask, 4/4 samples agree on
top-1 at 0.0196 mean KL. Run it as
`blood-host model stream SHARD1 SHARD2 TOKENS.i32 N F32_REF DECODE_REF [reps] [stride]`;
`resident` keeps every layer on the device (21.1 GB measured) and times the
pass end to end, producing the same logits hash as `stream` at 4,096 tokens.
Prefill speed against Gufo on the same kernels: 3,552 t/s (stream) and 3,540
t/s (resident) against Gufo's 3,777 in one quiet window.

Blood code on the GPU (`blood_gpu/`): Blood has no GPU target, but its
LLVM IR function bodies retarget to Vulkan SPIR-V (scalar functions) and to
gfx1151 (scalars and slices). `blood_gpu/build.sh OUT` builds both;
`./vein blood-saxpy OUT/saxpy_blood.spv` checks the Vulkan kernel bit for
bit (lavapipe: 1,048,576 elements identical). Limits in `blood_gpu/README.md`.

Cache re-read bandwidth (`read_bw.blood`, `shaders/read_bw.comp`):
`./vein read-bw [reps]` re-reads 4, 16, 64 and 1024 MiB buffers, timing two
pass counts and reporting the slope (fixed submit overhead removed). Each
invocation sums what it reads and the host checks sum(out) == passes *
sum(data) mod 2^32, so a kernel that skips data fails (a mutant reading every
other element fails with `at: 30000`). 16 MiB is the v2 activation matrix
size (fits the 32 MB Infinity Cache); 1024 MiB is DRAM. Lavapipe run: all
PASS. gfx1151 ISA (null device): one `buffer_load_dwordx4` per iteration, no
spills; with 8,192+ waves in flight that should saturate, but treat a low
number as a lower bound.

Placement: `routed-probe` reports the memory type/heap it used;
`VEIN_VK_MEM=host` puts every buffer in a host-visible, non-device-local type
(GTT), the realistic case for model weights (small test buffers can land in
the 512 MiB VRAM carveout and look faster than in-model).

Design note for v2: with 4,096 tokens and top-8 of 256 experts, 64-row tiles
pad 20% of rows (measured 0.201), which caps useful throughput at about
43.7 TF of the 54.5 TF coopmat ceiling; 32-row tiles pad 11% (48.4 TF) and
16-row tiles 5% (51.5 TF). A 1.5x-over-Gufo prefill needs about 38.7 TF
end to end, so v2 should use 16- or 32-token tiles with a wider feature tile
(weight streaming), not 64x64.

Rebuild and validate all SPIR-V after editing a shader:

```sh
shaders/build.sh            # writes validated .spv files next to the .comp sources
```

```sh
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

## Tokenizer and sampling

`shared/tokenizer.blood` / `libs/unicode_flags/` port llama.cpp's Qwen4/Qwen35 BPE
path (the `llama_vocab_regex_split` pre-tokenizer, byte encoding, merge heap,
text→id lookups) from the `blood-sampler` branch of umallama
(`e69f5f739`, MIT-derived). `shared/tokenizer_gguf.blood` builds it from the GGUF
metadata (`tokenizer.ggml.{model,pre,tokens,merges,token_type,eos_token_id,
add_bos_token,add_eos_token}`) using the pure `libs/bpe_gguf/` reader and the
string-array reader in `libs/gguf_quant/`.
Special tokens (token_type 2/3/4) are matched longest-first as llama.cpp's
special-token cache does, and `add_special` follows the model's BOS/EOS flags.

`shared/sampler_llama.blood` ports llama.cpp's CPU samplers (greedy, top-k, top-p,
min-p, temp, dist), MT19937 and its P0952 uniform draw from the same branch;
`lbs.sample(logits, temp, top_k, top_p, min_p, rng)` runs the default chain
order (top_k → top_p → min_p → temp → dist).

Detokenization inverts the GPT-2 byte map and keeps special tokens' literal
text (`lbt.detokenize` / `lbt.token_piece`, exposed as `vein detokenize`);
tokenize → detokenize round-trips the code/readme/docs/edit/s300 prompt files
and a rendered chat prompt (control tokens included) byte for byte.

Verified 2026-12-26 against `llama-tokenize` (`--ids --no-bos --no-escape`)
on the real Qwen4 vocabulary:

- prompt fixtures `code/readme/docs/edit/s300/needle/long/d6/d6p/s16`, with
  specials on and off: **20/20 equal over 128,544 tokens**;
- 47 adversarial texts mixing special tokens (`<|im_start|>`, `<|im_end|>`,
  `<|endoftext|>`, tools, partials, unicode/random byte patterns), specials
  on and off: **94/94 equal**;
- sampler chain vs llama.cpp's C++ sampler chain on 10 configs × 32 rows of
  distinct synthetic logits: **bit-identical chosen tokens** (ties in logits
  are the documented difference: C++ sorts equal logits arbitrarily, Blood
  keeps original order).

## Chat template

`libs/chat_template/` renders Qwen4 and Gemma4 prompts in Blood from the same rules as the
`tokenizer.chat_template` Jinja template stored in the model's GGUF metadata
(llama.cpp's minja renderer): `enable_thinking` / `reasoning_effort` /
`preserve_thinking` validation and effort resolution, the system header,
tool-call formatting, text-only tool-result reordering with explicit
`tool_call_id`s, multi-part content (text/image/video/audio), and `tojson`
spacing identical to Python `json.dumps` defaults. It uses Blood's `std.json`
parser/serializer and `vein chat-format REQUEST.json` exposes it from the CLI.

Verified 2026-12-26 against Python Jinja2 rendering of the model's template:
28/28 rendering cases and 13/13 error/unicode cases identical (including
tool schemas, out-of-order tool results, missing/invalid fields, and
conflicting thinking settings).

## Tests

```sh
just check                 # GPU-free gate: checks, quant oracle + host VM tests, Python/shell syntax, whitespace
just ci                    # full gate: checks, VM + native tests, syntax, whitespace, Metal shader check on macOS (needs Clang)
just ci-fast               # fast GPU-free subset: check + VM tests (no native/kernels/shaders)
just check-metal           # macOS: compile every Metal shader and check grouped MoE kernels vs CPU reference
just test-native           # native tokenizer and sampler tests (CAlloc + host linker)
just kernels               # build pure-Blood gfx1151 HSACO + coop SPIR-V
just kernels-verify        # verify pure-Blood kernels on gfx1151
just kernels-verify-remote # same, on a remote gfx1151 host (rsync + build + verify)
just kernels-verify-vulkan-remote # coop SPIR-V kernels on a remote GPU through RADV
just routed-probe-remote   # routed Q4_K shader on a remote GPU, synthetic expert tensor
just test-lavapipe         # optional pure-Blood SPIR-V kernels on Mesa lavapipe
# same kernels on RADV: LAVAPIPE_ICD=$(nix build --no-link --print-out-paths nixpkgs#mesa)/share/vulkan/icd.d/radeon_icd.x86_64.json just test-lavapipe
just test-server           # optional live HTTP/SSE server tests with Blood FFN + dense kernels
blood test --engine vm --skip-tag native   # pure logic tests
blood check                # types, ownership, effects
blood lint
```

`just ci` also checks the host workspace package and runs its VM tests
(`gufo_host/check.sh`).

External baselines (`llama-bench`, `test-backend-ops`) remain pinned binaries
kept outside this repo; `vein` owns only the Blood measurement and analysis
code.
