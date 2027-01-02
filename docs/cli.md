# CLI reference

Two binaries share one argument policy. Numeric arguments use `arg_u64` or
`arg_u16` from `shared/args.blood`: absent optional arguments use the listed
default, invalid text reports `invalid u64/u16 argument at position N`, and
out-of-range values report `u64/u16 argument out of range at position N`.
u64 accepts `0..18446744073709551615`; u16 accepts `0..65535`. Errors always go
to stderr with the binary prefix (`vein:` or `blood-host:`) and exit non-zero.

Both CLIs accept `--help` / `-h` (usage, exit 0) and `--version` / `-V`
(version, exit 0). The version constants are checked against `package.blood`
and `gufo_host/host/package.blood` by `tools/check_cli_docs.py`.

## `vein` (root package, version 0.1.0)

`vein` with no arguments prints `usage: vein SUBCOMMAND ...` and exits 0. `vein EXP_DIR [REPO_ROOT]`
rebuilds the ledger; `REPO_ROOT` defaults to
`/home/juan/projects/ai-inference-bench`. Unknown non-path commands print a
usage line and exit 2. Paths beginning with `/`, `.`, `..`, or containing `/`
are treated as ledger paths.

| Command | Arguments and defaults | Notes |
|---|---|---|
| `prefix-probe` | `[PORT=8925] [MODEL=.../Qwen3.5-2B-abliterated.Q6_K.gguf]` | PORT is u16. |
| `prefill-geom` | `SHARD...` | Requires at least one shard. |
| `roofline` | `SHARD... [--hw gfx1151|m5] [--mode all|prefill|decode|batch|spec] [--tokens N] [--batch B] [--width W] [--context S] [--max-width N] [--accept P] [--draft-ms X]` | Defaults: `gfx1151`, `all`, `4096` tokens, `B=8`, `W=1`, `S=4096`, `max-width=8`, `accept=0.5`, `draft-ms=0`. Prints ridge points, prefill/decode roofs, per-layer KV/GDN state with sparse-indexer and sliding-window caps, `S*`, batch/spec tick roof, optimal speculative width `W*`, and Amdahl cap. |
| `gen-logits` | `DIR [ROWS=64] [VOCAB=248320]` | Writes logits under DIR. |
| `topk-bench` | `DIR [VOCAB=248320] [REPS=15]` | |
| `sampler-bench` | `DIR [VOCAB=248320] [REPS=15]` | |
| `geom` | `SHARD...` | |
| `tensors` | `SHARD...` | |
| `detokenize` | `MODEL ID...` | IDs are raw u32 tokens read from the file. |
| `chat-format` | `REQUEST.json` | Renders the Qwen4 chat template. |
| `tokenize` | `MODEL TEXT...` | |
| `q4k-check` | `TENSOR...` | |
| `doctor` | `[--kernels DIR] [--model MODEL] [--gpu-free]` | Linux/gfx1151 hardware and self-test entry point. Reports `driver` (sysfs DRM/amdgpu + kernel release), `vulkan` (physical device, API, driver name/info, vendor/device IDs), `kernel build` (manifest `.hsaco`/coop `.spv` presence), `kernel spill` (`llvm-readobj --notes` spill/private-segment gate), `memory` (free GTT from sysfs and RAM from `/proc/meminfo`), and `smoke token` (tokenizer round-trip using `--model`, `VEIN_DOCTOR_MODEL`, or the default Qwen4 GGUF). Kernel dir defaults to `VEIN_KERNELS_DIR`, `VEIN_BLOOD_FFN_DIR`, or `./kernels`; manifest defaults to `VEIN_KERNELS_MANIFEST` or `blood_gpu/kernels.manifest`; `llvm-readobj` can be overridden with `VEIN_LLVM_READOBJ`. Missing hardware, kernels, manifest, tool, or model is reported as `SKIP`, never `PASS`. Exits nonzero if any check fails or is skipped, unless `--gpu-free` explicitly allows skips. |
| `gemma4` | `COMMAND ...` | macOS only; see table below. |
| `muse` | `COMMAND ...` | macOS only; see table below. |
| `qwen` | `COMMAND ...` | macOS only; see table below. |
| `metal-probe` | `COMMAND ...` | macOS only; see table below. |
| `blood-saxpy` | `SPV [N=1048576]` | Linux/Vulkan. |
| `blood-q8` | `SPV [BLOCKS=65536]` | Linux/Vulkan. |
| `blood-escape8` | `SPV [SIDE=1024]` | Linux/Vulkan. |
| `blood-simd8` | `SPV [GROUPS=131072] [sum]` | Optional trailing `sum` mode. |
| `blood-i8gemm` | `SPV [M=64] [N=64] [K=64]` | |
| `blood-rmsnorm` | `SPV [ROWS=64]` | Epsilon fixed at 1e-6. |
| `blood-f32gemm` | `SPV [M=64] [N=64] [K=64] [TILE_M=16] [TILE_N=16]` | Tiles must match the variant's `knobs.blood`. |
| `blood-f32sum` | `SPV [N=65537]` | |
| `blood-blocksum` | `SPV [N=65537]` | |
| `dense-probe` | `[M=256] [K=2048] [N=16] [REPS=5] [SPV=shaders/dense_q8_0.spv]` | Linux/Vulkan. |
| `read-bw` | `[REPS=5] [SPV=shaders/read_bw.spv]` | Linux/Vulkan. |
| `routed-probe` | `GGUF [TENSOR=blk.0.ffn_gate_exps.weight] [TOKENS=4096] [TOP_K=8] [REPS=5] [VERSION=2] [BM=256 if VERSION=2 else 64] [SPV]` | Linux/Vulkan. |
| `isa-stats` | `DUMP...` | |
| `vk-compile` | `SPV N_BINDINGS=5 PUSH_BYTES=16` | Linux/Vulkan. |
| `coop-probe` | `[WORKGROUPS=2560] [LOCAL_SIZE=256] [ITERS=2048] [SUBGROUP=0] [REPS=5] [SPV_DIR=shaders]` | Linux/Vulkan. |
| `vk-probe` | `[SIZE_MIB=512] [REPS=12]` | Linux/Vulkan. |

### `vein gemma4 COMMAND ...` (macOS)

| Command | Arguments and defaults |
|---|---|
| `logits` | `MODEL TOKENIZER TOKENS [SHADER=shaders/mac/gemma4.metal] [MAX_CTX=512]` |
| `gemm-tensor` | `MODEL TENSOR [N_TOKENS=32] [REPS=5] [SHADER=...]` |
| `gemm-test` | `MODEL [N_TOKENS=64] [REPS=20] [SHADER=...]` |
| `bench-kernels` | `MODEL [REPS=100] [SHADER=...]` |
| `profile` | `MODEL [SHADER=...]` |
| `bench` | `MODEL [REPS=32] [SHADER=...]` |
| `prefill` | `MODEL TOKENIZER TOKENS FILE [SHADER=...] [MAX_CTX=512] [MAX_LAYERS=0]` |
| `prefill-bench` | `MODEL TOKENIZER FILE [SHADER=...] [MAX_LAYERS=0] [REPS=10]` |
| `prefill-profile` | `MODEL TOKENIZER FILE [SHADER=...] [MAX_LAYERS=0]` |
| `batch-bench` | `MODEL TOKENIZER [SHADER=...] [REPS=32]` (aggregate decode t/s at B=1,2,4,8) |
| `batch-check` | `MODEL TOKENIZER [SHADER=...]` (B=1,2,4,8 logits and greedy against solo) |
| `batch-decode-profile` | `MODEL TOKENIZER [SHADER=...] [REPS=3]` (per-pipe device time for one batched decode step at B=1,2,4,8) |
| `prefill-debug` | `MODEL TOKENIZER TOKENS FILE [SHADER=...] [MAX_LAYERS=0]` |
| `gen` | `MODEL TOKENIZER N_GEN=16 [SHADER=...]` |
| `spec` | `MODEL TOKENIZER DRAFT N_GEN=16 [N_DRAFT=3] [SHADER=...] [DSHADER=shaders/mac/dflash.metal]` |
| `text` | `MODEL TOKENIZER N_GEN=128 [SHADER=...] [CTX=512]` |
| `chat` | `MODEL TOKENIZER N_GEN=128 [SHADER=...] [CTX=512]` |
| `spec-text` | `MODEL TOKENIZER DRAFT PROMPT_FILE N_GEN=128 [N_DRAFT=3] [SHADER=...] [DSHADER=...]` |
| `spec-chat` | `MODEL TOKENIZER PROMPT_FILE N_GEN=128 [N_DRAFT=3] [SHADER=...] [DSHADER=...]` |
| `format` | `MODEL REQUEST_FILE` |
| `serve` | `MODEL [PORT=8080] [CTX=1024] [SHADER=...] [DRAFT=""] [DSHADER=...] [N_DRAFT=3]` |

### `vein qwen COMMAND ...` (macOS)

| Command | Arguments and defaults |
|---|---|
| `logits` | `MODEL TOKENIZER TOKENS [SHADER=shaders/mac/qwen.metal] [CTX=512]` |
| `gen` | `MODEL TOKENIZER N_GEN=16 [SHADER=...] [CTX=512]` |
| `chat` | `MODEL TOKENIZER N_GEN=256 [SHADER=...] [CTX=512]` |
| `text` | `MODEL TOKENIZER N_GEN=256 [SHADER=...] [CTX=512]` |
| `serve` | `MODEL [PORT=8080] [CTX=1024] [SHADER=...]` |
| `bench` | `MODEL [REPS=32] [SHADER=...] [CTX=512]` |
| `prefill-bench` | `MODEL TOKENIZER FILE [REPS=4] [SHADER=...] [CTX=512]` |
| `prefill-profile` | `MODEL TOKENIZER FILE [SHADER=...] [CTX=512]` |
| `batch-bench` | `MODEL TOKENIZER [SHADER=...] [REPS=32]` (aggregate decode t/s at B=1,2,4,8) |
| `batch-check` | `MODEL TOKENIZER [SHADER=...]` (B=1,2,4,8 logits and greedy against solo) |
| `profile` | `MODEL [SHADER=...] [CTX=512]` |
| `debug` | `MODEL TOKENIZER TOKENS LAYER [SHADER=...] [CTX=512]` |

### `vein muse COMMAND ...` (macOS)

Muse Glimmer 1.5, all-Q4_K GGUF only. Token files are little-endian `u32` IDs.

| Command | Arguments and defaults |
|---|---|
| `logits` | `MODEL IDS OUT [SHADER=shaders/mac/muse.metal] [CTX=512]` |
| `gen` | `MODEL IDS N_GEN [SHADER=...] [CTX=512]` |
| `bench` | `MODEL [REPS=32] [SHADER=...] [CTX=512]` |
| `text` | `MODEL PROMPT_FILE N_GEN [SHADER=...] [CTX=512]` |
| `chat` | `MODEL REQUEST_FILE N_GEN [SHADER=...] [CTX=512]` |
| `prefill-bench` | `MODEL IDS [CTX=512] [SHADER=...] [REPS=4]` |
| `spec` | `MODEL DRAFT IDS N [N_DRAFT=15] [SHADER=...] [DSHADER=shaders/mac/muse_dflash.metal] [CTX=8192]` |
| `spec-text` | `MODEL DRAFT PROMPT_FILE N [N_DRAFT=15] [SHADER=...] [DSHADER=...] [CTX=8192]` |
| `spec-chat` | `MODEL DRAFT REQUEST_FILE N [N_DRAFT=15] [SHADER=...] [DSHADER=...] [CTX=8192]` |
| `format` | `REQUEST_FILE` (rendered Atem chat prompt) |
| `serve` | `MODEL DRAFT [PORT=8080] [CTX=8192] [SHADER=...] [DSHADER=...] [N_DRAFT=15]` |

### `vein metal-probe COMMAND ...` (macOS)

| Command | Arguments and defaults |
|---|---|
| `info` | no arguments |
| `gemv` | `MODEL TENSOR [REPS=50] [SHADER=shaders/mac/gemv.metal] [VARIANT=""]` |
| `gemv-repacked` | `MODEL TENSOR [REPS=1000] [SHADER=shaders/mac/gemv.metal]` |

## `blood-host` (host package, version 0.1.0)

`blood-host` with no arguments or one argument prints `usage: blood-host COMMAND ...`
to stderr and exits 2. Unknown non-path commands do the same. Model shard, token, and
dflash paths are checked before kernels load; missing paths and non-regular
files exit 1 with `blood-host: missing ...` or `blood-host: not a regular
file: ...`.

| Command | Arguments and defaults |
|---|---|
| `serve` | `SHARD1 SHARD2 [PORT=8000] [MODEL_ID=qwen4] [DFLASH=-] [WEBUI=-]`; PORT is u16. |
| `layer` | `SHARD TOKENS N REF REF2 [REPS=20]` |
| `decode-gen` | `SHARD1 SHARD2 TOKENS N K [GRAPH=0] [PREFETCH=1]` |
| `decode-check` | `SHARD1 SHARD2 TOKENS N` |
| `decode-nll` | `SHARD1 SHARD2 TOKENS N K [STRIDE=16] [PREFIX=decode-nll]`; teacher-forced decode-path NLL at K positions, a full-logits row every STRIDE for KL |
| `model` | `MODE SHARD1 SHARD2 TOKENS N F32_REF DEC_REF [REPS=3] [STRIDE=64]` |
| `spec-check` | `SHARD1 SHARD2 TOKENS N [REPS=5]` |
| `spec-gen` | `SHARD1 SHARD2 TOKENS N K DEPTH [CONF=0] [COPY=1]` |
| `dflash-gen` | `SHARD1 SHARD2 DFLASH TOKENS N K [DEPTH=7] [COPY=1] [TRIM=1] [PREFIX=98304] [FIXED=0] [POLICY=1]` |
| `batch-gen` | `SHARD1 SHARD2 TOKENS N B K [GRAPH=1]` |
| `batch-spec-gen` | `SHARD1 SHARD2 TOKENS N B K [DEPTH=2]` |
| `batch-dflash-gen` | `SHARD1 SHARD2 DFLASH TOKENS N B K [DEPTH=7] [PREFIX=98304] [FIXED=0] [COPY=1]` |
| `packed-prefill` | `SHARD1 SHARD2 TOKENS N B [REPS=3]` |
| `batch` | `SHARD [TOKENS=20]` |
| `chain` | `SHARD N [graph]` |
| `SHARD1 SHARD2 [N] [REPS]` | legacy fallback: `SHARD1 SHARD2 [N=2048] [REPS=50]` |
