# Mac Metal experiment queue

Goals and priorities: [`research.md`](research.md).

Launch-ready inventory of experiments for the Apple Silicon Metal engine.
Each item is scoped so it can run in its own worktree and Rex/Pi session, then
be measured and merged (or reverted) independently.

Host: MacBook Air M5 (Mac17,3), 10-core GPU, 32 GB unified memory, macOS 27.3,
Metal 4. Models:

- Gemma-4-26B-A4B Q4_0:
  `~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-Q4_0.gguf`
- Gemma-4 DFlash draft Q8_0:
  `.../dflash-gemma-4-26B-A4B-it-Q8_0.gguf`
- Qwen3.6-35B-A3B UD-IQ4_XS:
  `~/ai-models/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/snapshots/*/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`

Fixed prompts in `/tmp` (recreate if missing with a fixed seed):

- `/tmp/g_ids512.u32` (Gemma 512), `/tmp/g_ids32_now.u32` (Gemma 32),
  `/tmp/hc2_ids100.u32` (Gemma 100)
- `/tmp/qfuse_512.u32` (Qwen 512), `/tmp/qfuse_32.u32` (Qwen 32),
  `/tmp/qfuse_5.u32` (Qwen 5), `/tmp/qids600.u32` (Qwen 600, two chunks)
- `/tmp/count_ids.u32`, `/tmp/fr_ids.u32`, `/tmp/hc2_ids.u32` (DFlash spec),
  `/tmp/hc2_chat.json` (chat request)

## Shared rules for every experiment

- **GPU lock:** every command that loads a model or benchmarks must run under
  `flock -x /tmp/vein-gpu.lock -c '...'`. Only one model may be resident at a
  time (32 GB RAM).
- **Quiet host only:** check `uptime` and `ps -Ao pcpu,comm -r | head`.
  Loaded hosts have produced 3-5x slowdowns. Kernel profiles and paired A/B
  within one lock session are more reliable than absolute wall numbers.
- **Build:** `export PATH="$HOME/.blood/bin:$PATH"; blood build phase0.main -o /tmp/vein_<name>`.
  If `blood` fails only on `blood_gpu/pure/*` `@kernel/@device` attrs under
  Blood 0.0.28, build in a temp copy with `workspace.blood` members trimmed to
  `[".", "libs/*", "shared"]`.
- **Guardrails:** greedy output token-identical on fixed prompts, logits
  top-1/top-10 parity where applicable, `just check-metal`, `blood lint` on
  changed files, `just test`, `git diff --check`.
- **No commit/push** from a worker unless explicitly authorized; leave the
  verified diff uncommitted in its worktree and report numbers, noise, kept
  and reverted attempts.
- **Do not repeat reverted attempts** listed at the bottom.

## Reference engines and what to mine

- **llama.cpp** (`~/projects/inferrax/llama.cpp`): correctness reference,
  GGUF dequant/layout baseline, DFlash implementation.
- **MLX / oMLX** (`~/projects/oss-repos/mlx`, `~/projects/oss-repos/omlx`):
  Metal 4 NAX `matmul2d` tiles (`steel/gemm/nax.h`), skinny QMM
  (`nax_skinny_qmm.py`), fused Gemma-4 MoE decode patch, chunk-parallel GDN,
  ANE FFN offload.
- **Strata** (`~/projects/oss-repos/Strata`): direct-to-fragment dequant
  (`q4m_mm.metal`), M8 tail/indirect grids, speculative MTP skip/reuse/chain
  flags, 2048-token prompt chunks, F16 decode GEMVs, concurrent serving.
- **LiteRT-LM** (`~/projects/ai-inference-bench/experiments/20261219-litert-apple-coreai-vs-llamacpp`):
  prepacked GPU INT4 layout, whole-graph prefill/decode signatures, compile
  cache, ANE/Core AI backend.
- **inferrax** (`~/projects/inferrax/repo`, MIT, Rust + Metal 4.1):
  `native/quant.metal` `quant_nax_hybrid_128x64` (double-buffered 128x64x32
  NAX tile, 4 simdgroups, K-split), `quant_simt_q512` (4 rows/SIMD, 16
  elems/lane decode GEMV), fused NAX SwiGLU epilogue; `native/qwen35.metal`
  GDN/Hadamard/SwiGLU kernels; `src/dflash2.rs` Dinkelbach adaptive draft
  depth; `src/quant.rs` on-load MXFP4/NVFP4/int4-row requantization with KLD
  gate (`examples/quant_kld.rs`); `native/resident_moe.metal` bounded SLRU
  expert cache for >RAM models.
- **Splash** (`~/projects/oss-repos/splash`, Apache-2.0):
  `runtime/metal/kernels/prefill/gdn_blocks.metal` (NAX block GDN prefill),
  `prefill/gguf_prefill_int8.metal` + `shared/moe_int8.metal` + `decode/
  linear_gguf_matrix_int8.metal` (int8 prefill tiles on GGUF weights),
  `decode/linear_gguf_column.metal` (column GEMV with K-splits and fused
  gate_up), `shared/gguf_repack.metal` (bit-packed GGUF repack), `decode/
  lane_attention.metal` + `runtime/ops/KvSlotFormat.hpp` (INT8/Q4 KV cache),
  `runtime/ops/KernelCalibration.*` (per-device kernel selection rules),
  `prefill/draft_context.metal`, `shared/logit_finish.metal`,
  `shared/gguf_rotation.metal` (Walsh-Hadamard input rotation before quant),
  continuous batching / lanes / paged KV / prefix+SSD cache, ANE FFN.
  Reference code only; write our own Metal kernels and keep notices if adapting.
- **DwarfStar (`antirez/ds4`)**: `docs/QWEN4_AGENT_QA.md` (1,024-position
  fixed-text Q4 vs BF16 perplexity + same-top-token % gate and 32k–100k
  multi-turn coding-agent QA), `EVAL_DATA.md` (curated deterministic eval
  smoke/hard suites), `docs/SPECULATIVE_DECODING.md` (exact vs opportunistic
  speculation, `temp > 0` coding benchmarks, confidence pruning, automatic
  backoff), `docs/QWEN4_35B.md` (disk-backed on-demand BF16 n-gram rows with
  `--ngrams-in-ram` opt-in, end-to-end BF16 vision encoder), `docs/TESTING.md`
  and `docs/METAL.md` (model-free GPU kernel/state parity tests and single A/B
  tuning kill-switch), `README.md` (upfront AI disclosure and `llama.cpp`/GGML
  attribution).

## Current baseline (committed `main` at `6640487`)

Last known quiet-host numbers (re-measure when host is quiet):

| Workload | vein | Best competitor |
|---|---:|---:|
| Gemma-4 decode (Q4 head) | ~19.4 ms/tok (51.6 t/s) | oMLX 48.4, mlx-lm 47.1, llama.cpp 41.6 |
| Gemma-4 pp512 | ~456 ms (~1122 t/s) | oMLX 1167 warmed, mlx-lm 1040, llama.cpp 961 |
| Qwen3.6 decode (Q4 dense/head) | ~17.5 ms/tok (57.2 t/s) | oMLX 56.9, mlx-lm 54.1, llama.cpp 42 |
| Qwen3.6 pp512 | ~512-516 ms (~993-1000 t/s) | mlx-lm 1001, oMLX server ~686 |
| DFlash spec `fr` / `hc2` | ~46.2 t/s | llama.cpp DFlash ~50 on chat prompt |
| Qwen MTP chat | ~61 t/s | llama.cpp MTP ~62 |

Landed Mac commits (base for new work):

- `908815e` Gemma MoE repack + prefill kernel tuning
- `2e5a4cf` Qwen dense/head repack, decode/prefill kernels
- `774df0c` Qwen IQ4_XS repack + TensorOps prefill attention
- `ed0ba2c` Gemma fused prefill epilogue, half `xn2` gather, vectorized GELU
- `a2d08b5` DFlash earlier fallback + deferred injection + streaming fix
- `145fa7b` Qwen TensorOps attention limited to first chunk
- `6640487` Qwen TensorOps attention guarded by padded length vs `max_ctx`

## Measurement commands

Qwen (`prefill-bench` arg order is `MODEL IDS [reps] [shader] [max_ctx]`):

```sh
flock -x /tmp/vein-gpu.lock bash -c '
  vein qwen prefill-bench "$Q" /tmp/qfuse_512.u32 3 shaders/mac/qwen.metal
  vein qwen prefill-profile "$Q" /tmp/qfuse_512.u32 shaders/mac/qwen.metal
  vein qwen bench "$Q" 16 shaders/mac/qwen.metal
  vein qwen logits "$Q" /tmp/qfuse_32.u32 /tmp/out.f32 shaders/mac/qwen.metal 512
'
```

Gemma-4 (`prefill-bench` arg order is `MODEL IDS [shader] [max_layers] [reps]`):

```sh
flock -x /tmp/vein-gpu.lock bash -c '
  vein gemma4 prefill-bench "$G" /tmp/g_ids512.u32 shaders/mac/gemma4.metal 0 3
  vein gemma4 prefill-profile "$G" /tmp/g_ids512.u32 shaders/mac/gemma4.metal 512
  vein gemma4 bench "$G" 32 shaders/mac/gemma4.metal
  vein gemma4 prefill "$G" /tmp/g_ids32_now.u32 /tmp/out.f32 shaders/mac/gemma4.metal 512 0
'
```

DFlash:

```sh
flock -x /tmp/vein-gpu.lock bash -c '
  VEIN_SPEC_PROF=1 vein gemma4 spec "$G" "$D" /tmp/count_ids.u32 32 3 shaders/mac/gemma4.metal shaders/mac/dflash.metal
  vein gemma4 spec-chat "$G" "$D" /tmp/hc2_chat.json 32 3 shaders/mac/gemma4.metal shaders/mac/dflash.metal
'
```

## Paired A/B benchmark runner (`tools/bench_ab.py`)

For noisy Mac hillclimb comparisons, run baseline and candidate binaries
interleaved in ABBA order (`baseline, candidate, candidate, baseline`) per
pair instead of comparing separate runs. The stdlib-only runner records wall
time, `uptime` text, and load average before/after every run, parses the
engine's `key=value` fields (`n_tokens`, `prefill_ms`, `tps`, `ms_per_token`,
`gpu_ms_per_token`, `spec_ms`, `draft_ms`, ...), and reports per-pair and
aggregate medians, spread, win counts, and paired deltas.

Named workloads (`gemma4-prefill`, `gemma4-decode`, `qwen-prefill`,
`qwen-decode`, `gemma4-spec`) build the standard measurement commands from
`--baseline-bin`/`--candidate-bin`:

```sh
python3 tools/bench_ab.py --workload gemma4-prefill \
  --baseline-bin /tmp/vein_base --candidate-bin /tmp/vein_cand \
  --model "$G" --ids /tmp/g_ids512.u32 \
  --shader shaders/mac/gemma4.metal --reps 3 --pairs 3 \
  --lock /tmp/vein-gpu.lock

python3 tools/bench_ab.py --workload gemma4-spec \
  --baseline-bin /tmp/vein_base --candidate-bin /tmp/vein_cand \
  --model "$G" --draft-model "$D" --ids /tmp/count_ids.u32 \
  --n-gen 32 --n-draft 3 --reps 3 --pairs 3 --lock /tmp/vein-gpu.lock
```

`--reps` is the engine repetition count passed to preset commands (default
3); `--pairs` is the number of ABBA pairs (default 3). `--metric` selects the
primary parsed field (default `tps`; `*_ms` metrics automatically prefer lower
values, override with `--lower-is-better`). `--lock` defaults to
`/tmp/vein-gpu.lock` and wraps each command in `flock -x`; pass `--lock ''`
to disable. `--json` emits the full per-run host/wall records plus summary;
the text mode prints the same medians, spreads, wins, and paired deltas.

Generic commands work too, with `{reps}` substituted from `--reps`:

```sh
python3 tools/bench_ab.py \
  --baseline-cmd '/tmp/vein_base qwen bench "$Q" {reps} shaders/mac/qwen.metal' \
  --candidate-cmd '/tmp/vein_cand qwen bench "$Q" {reps} shaders/mac/qwen.metal' \
  --metric tps --pairs 3 --reps 32 --lock /tmp/vein-gpu.lock
```

The same runner is available as `just bench-ab <args>`.

## Experiment catalog

| ID | Experiment | Files in scope | Effort | Impact | Depends on |
|---|---|---|---:|---|---|
| E01 | Clean paired baseline and post-fix benchmark | none (measure only) | S | validation | quiet host | DONE kept (logged Climb 5 ABBA `60ed4eb` vs `6640487` in `docs/hillclimb-mac.md` + note in `docs/mac.md`; NLL gate PASS `-0.048±0.032`, 100% top-1, max KL `0.0039`, exact token/text parity; wall deltas within noise due to host load 3.3–14.9 — quiet-host rerun still needed for summary table) |
| E02 | Qwen TensorOps attention with `base_pos > 0` | `qwen.blood`, `shaders/mac/qwen.metal`, `phase0_tests.blood` | M | long prompt / cached prefix | — | DONE kept (`base_pos > 0` TensorOps attention up to 4096-key S/P scratch cap; exact parity vs sequential/baseline) |
| E03 | NAX skinny QMM for verify batches (`N <= 16`) | `qwen.blood`, `shaders/mac/qwen.metal` or new `shaders/mac/verify.metal` | M | MTP/DFlash chat | — | DONE kept (dense Q4 + router-half skinny; verify 71.5→55.9 ms at N=4) |
| E04 | Qwen MoE prepacked affine-INT4 layout (LiteRT-style) | `qwen.blood`, `shaders/mac/qwen.metal` | M-L | Qwen decode + pp512 | — | DONE kept: `q_gemv_q4` rewritten to 4 rows per simdgroup with vectorized `float4` activation loads reused across rows and shared `xsum` (fold `-8` zero-point once per block); qwen dispatch grids set to 16 rows/threadgroup. Paired ABBA GPU 23.885 -> 23.508 ms/token (-1.6%), wall -2.4% (noisy host); greedy 32-token output byte-identical, logits maxdiff 3.34e-6, top-10 10/10. Routed IQ3_S affine repack was infeasible on 32 GB (136 vs 110 B/block, +11.1 GB exceeds Metal working set); IQ4_XS approximation not kept. |
| E05 | Strata-style direct-to-fragment dequant for prefill MoE | `shaders/mac/gemma4.metal`, `shaders/mac/qwen.metal`, host dispatch | L | pp512 | — | DONE kept (Gemma-4 direct-to-fragment MoE with `TM=32` + `TN=32` down32 / `TN=16` down16; quiet-host ABBA `pp512` `990.5→1067.8 t/s` +7.8%, `moe_down_grouped_tensor` -11.9%, `moe_down_grouped_tensor16` -8.4%; dense direct-fragment regressed +22% and was not kept) |
| E06 | M8 tail specialization for grouped MoE | `shaders/mac/gemma4.metal`, `gemma4.blood` | M | pp512 small experts | — | DONE no keep (reverted in wave 4; neutral/slower on Gemma-4 grouped MoE) |
| E07 | Prompt chunk 1024/2048 | `gemma4.blood` | S-M | pp512/long prompt | E02 | DONE kept (Gemma-4 chunked prefill at `G4_PREFILL_CHUNK = 1024`, parity verified) |
| E08 | Qwen GDN chunk-parallel WY prefill | `shaders/mac/qwen.metal`, `qwen.blood` | L | Qwen pp512 | — | DONE no keep (reverted in wave 3; clean tree) |
| E09 | MTP/DFlash GDN state reuse | `qwen.blood` | S-M | MTP/DFlash | — | DONE kept (single pre-verify GDN/conv snapshot — 8× smaller snap buffers, zero snapshot writes during verify, replay accepted prefix only on rejection; exact parity vs `VEIN_MTP=0`) |
| E10 | DFlash draft row skip outside attention window | `dflash.blood`, `shaders/mac/dflash.metal` | S-M | long-context spec | — | DONE no keep (no rows outside window; timing noisy) |
| E11 | FP16 decode GEMVs for IQ4_XS / Q3_K-Q6_K | `shaders/mac/qwen.metal` | M | Qwen decode | quality gate | DONE no keep (reverted in wave 5 after paired bench + `tools/nll_gate.py` evaluation) |
| E12 | Gemma decode bandwidth audit / remaining fusion | `gemma4.blood`, `shaders/mac/gemma4.metal` | M | Gemma decode | — | DONE kept (vectorized `attention_decode` K dot + 4-way unrolled V accumulation with exact accumulation order; fused router norm into `rms_norm_epilogue3` + lean `router_gemv`; logits maxdiff 0.0 at N=1/32/512, greedy/chat identical, 254/254 VM tests, `just check-metal`; kernel microbench `attention_decode` 0.0455→0.0226 ms, `router_gemv` 0.756→0.642 ms; wall noisy under host load ~1% clean median) |
| E13 | Mac batched decode `B=2..8` + adaptive spec | `qwen.blood`, `gemma4.blood`, `dflash.blood`, shaders | XL | aggregate t/s | — | DONE kept (Gemma-4 only): `g4_decode_batch` B=1..8 with per-sequence KV caches (`bkv_b/k/v`), batch Q4_0 dense GEMV (`gemv_q4_0_f32x_batch2/4/8`), float-input grouped MoE GEMV, `attention_decode_seq`/`qkv_post_seq`, float batch router/epilogue, head batch rows; deterministic sequential MoE grouping. Same-token best case: B=1 50.4 t/s, B=2 66.5 (1.32x), B=4 73.8 (1.46x), B=8 74.1 (1.47x); B=1..8 logits maxdiff 0.0 vs B=1 decode, greedy identical. Also fixed a latent barrier race in `attention_decode_gqa2_256/512` (E64). `gemma4_batch_decode_bench`/`check` exported, no CLI wiring; Qwen batch decode not done. |
| E14 | ANE FFN offload for `B >= 4` | new Metal/CoreAI path | XL | batched decode | E13 | PARKED; tracked as `RF-17` |
| E15 | Metal pipeline/compile disk cache | `mac/metal_ctx.m` | S | cold start | — | DONE no change (macOS Metal cache already warm ~10–20 ms) |
| E16 | Concurrent requests in one Mac server | `qwen.blood`, `gemma4.blood`, `serve_common.blood` | L | aggregate serving | E13 | DONE kept (Gemma-4 only): nonblocking poll accept loop up to 16 conns / 8 active batch slots, per-sequence KV via `bkv_k/v`, prefill then copy into slot KV, one `g4_decode_batch` step per tick emitting one token per active slot; chat/completion streaming+non-streaming greedy+sampled; static endpoints served while busy; non-batched routes fall back sequentially when idle or return 503. Concurrent 2/4 outputs match sequential baselines, SSE matches non-stream. Throughput: B=1 38.8 t/s, B=2 63.0, B=4 67.8 aggregate (64 tokens, incl. HTTP/prefill). Fixed slot holes waste dummy tokens under staggered completion; 8 slot KV caches allocated at startup. Qwen server concurrency not done. CORRECTION: those throughput figures used identical prompts. With different prompts the gain mostly disappears and mean completion time rises about 15-70%; `/v1/messages` gets 503 during a batch. See docs/mac.md. Now opt-in with `VEIN_BATCH=1`; the default is one request at a time. At 8 requests batching cuts mean time to first token from 12.1 to 1.3 s but raises mean completion from 15.4 to 25.8 s. Requests that cannot join a batch now wait instead of getting 503. |
| E17 | Chunked/cached-prefix prefill regression tests | `phase0_tests.blood`, `qwen.blood` | S | correctness | — | DONE kept (2 pure host VM tests in `just test`, 253/253) |
| E18 | NAX tile-variant sweep (oMLX variants 0-5) | `shaders/mac/gemma4.metal`, `shaders/mac/qwen.metal` | M | small-M/skinny prefill | E03 | DONE kept (dense `gemm_tensor_q4_0_n64` 32-feature × 128-token tile, 2 simdgroups: dense kernel ~163.9→159.4 ms (-2.7%), logits maxdiff 0.0 at N=32/100/128/512; reverted 64/128-feature variants, BK=64, MoE 32-feature/8-simdgroup/2-simdgroup variants)
| E19 | oMLX fused Gemma-4 MoE decode comparison | `gemma4.blood`, `shaders/mac/gemma4.metal` | M | Gemma decode | — | DONE kept fused decode epilogue (0.68→0.52 ms) |
| E20 | Speculative draft chain command-buffer audit | `qwen.blood`, `dflash.blood` | S | MTP/DFlash latency | — | DONE already 1 CB/round |
| E21 | LiteRT whole-graph prefill/decode signature audit | `qwen.blood`, `gemma4.blood`, `mac/metal_ctx.m` | S | startup / request overhead | — | DONE overhead sub-ms; no change |
| E22 | inferrax-style 4-row/SIMD decode GEMV (`quant_simt_q512`) | `shaders/mac/qwen.metal`, `shaders/mac/gemma4.metal` | M | decode | — | DONE kept (`q_gemv_iq4xs_r4` + `q_gemv_q6k_r4`, ~3% paired decode gain; reverted `iq3s`/`q4`/`half` r4) |
| E23 | inferrax double-buffered 128x64x32 NAX tile | `shaders/mac/gemma4.metal`, `shaders/mac/qwen.metal` | M | pp512 | — | DONE no keep (reverted; double-buffered dense n64 did not beat baseline in paired standalone + full profiles) |
| E24 | Fused SwiGLU/GELU epilogue in NAX gate_up | `shaders/mac/gemma4.metal`, `shaders/mac/qwen.metal`, host dispatch | M | pp512 | — | DONE no keep (Gemma-4 NAX gate_up+GELU fusion reverted in wave 3; clean tree) |
| E25 | Splash-style int8 prefill tiles on GGUF weights | `shaders/mac/gemma4.metal`, `shaders/mac/qwen.metal`, host | L | pp512 | — | DONE prototype kept (`shaders/mac/int8_prefill_proto.metal`, `tools/int8_prefill_bench.m`): W8A8 Q4_0 unpack + per-row activation quant + int8 TensorOps `matmul2d`; parity rel_max 4.9e-3/6.4e-4. N=512 full path 1.05-1.35x faster than fp16 Q4_0 baseline, N=128 ~0.8x slower (unpack+scratch); GEMM-only 10.7-17.8 TFLOPS (1.6-2.6x fp16). Not integrated into engine yet; recommends single-pass unpack + fused activation quant for production. |
| E26 | Splash column GEMV with K-split (small-batch verify) | `shaders/mac/qwen.metal`, `qwen.blood` | M | MTP/DFlash verify | — |
| E27 | Adaptive speculative depth (inferrax DFlash2 / Splash) | `dflash.blood`, `qwen.blood` | M | MTP/DFlash chat | — | DONE no keep (reverted; fixed-depth sweep + paired runs showed no adaptive win above noise on short prompts) |
| E28 | INT8/Q4 KV cache with bf16 queries (Splash) | `shaders/mac/qwen.metal`, `shaders/mac/gemma4.metal` | M | long-context decode/prefill | quality gate | DONE prototype kept (`shaders/mac/kv_int8_proto.metal`, `tools/kv_int8_bench.m`): GQA-grouped INT8 KV (affine per token/KV-head/16-coord group, fp16 scale+min) with shared-tile unpack, matched FP16 baseline. Kernel parity <=1.5e-3; e2e max vs fp32 <=1.55e-2. Long-context speedup: Qwen hd256 16/2 ~1.12-1.23x at 8K-16K, Gemma hd512 16/2 ~1.3x at 8K-16K; small-T ~parity (0.93-1.06x); 1.6x KV memory reduction. Q4 optional slower (~0.55-0.83x) and coarse e2e (0.29-0.47). Promotion needs real model NLL/top-1/KL gate. |
| E29 | Per-device kernel calibration/selection (Splash) | `gemma4.blood`, `qwen.blood`, `shaders/mac/*.metal` | M | all shapes | — | DONE, kept as a constant: the 32-token dense tile now serves up to 96 tokens instead of 32. Logits bit-identical at N=48/64/80/96, median prefill about 4-9% faster at N=48-80 on a noisy host. Load-time calibration was dropped because its only other outcome was the old default. |
| E30 | On-load requantization + Hadamard rotation (inferrax/Splash) | `qwen.blood`, `shaders/mac/qwen.metal`, `gemma4.blood` | M-L | decode/quality | KLD gate | DONE no keep (reverted cleanly): blockwise 32-point normalized WHT H32/√32 on Q4 dense+head weights and activations. Offline weight relMSE improved ~8-26%, and vs Q8 proxy top-1 100%/KL 0.048, but golden qfuse_32 top-10 8/10 and E31 NLL gate failed (max KL 0.132, top-1 75%); decode +0.9% slower, pp512 +1.06% slower from activation rotation dispatches. Full-row rotation was worse (relMSE 0.014-0.024). |
| E31 | Multi-position PPL/NLL gate + 32k/sampled coding-agent QA (ds4) | `tools/nll_gate.py`, `tools/test_nll_gate.py` | M | quality / honest eval | — | DONE kept (`tools/nll_gate.py` + 19 unit tests in `just check`) |
| E32 | Sampled spec-decode benchmark, confidence pruning, auto-backoff (ds4) | `dflash.blood`, `qwen.blood`, `docs/mac.md` | M | MTP/DFlash quality & t/s | E27 | DONE kept (`d4_should_backoff` completed-rounds-only helper for exact sampled spec-decode + `qd <= 0` guard + VM unit test in `dflash.blood`; triggers cleanly on low-acceptance prompts at r3–4 while preserving high-acceptance sampled wins and greedy/top_k=1 parity) |
| E33 | Disk-backed Qwen4 BF16 n-gram table with page-cache row reads (ds4) | `qwen.blood`, GGUF loader | M | 32–64 GB Mac fit | — |
| E34 | Model-free Metal parity tests + single A/B tuning kill-switch (ds4) | `tools/metal_check.m`, `justfile` | S-M | test speed & clean A/B | — | DONE kept (model-free parity for `iq4xs_r4`/`q6k_r4`/skinny QMM/Gemma fused epilogue in `just check-metal`, ~0.4s warm) |
| E35 | End-to-end vision (`mmproj`) support + README disclosure (ds4) | `qwen.blood`, `gemma4.blood`, `serve_common.blood`, `README.md` | L | multimodal parity & transparency | — |
| E36 | Two-pass exact W4A8 INT8 `matmul2d` prefill (arXiv:2611.00486) | `shaders/mac/gemma4.metal`, `shaders/mac/qwen.metal`, host | L | pp512 / long prompt | E25 | DONE NO-GO (standalone M5 Metal 4 prototype beat in-loop unpack ~1.5–2× but regressed vs vein's FP16 NAX Q4_0 due to unpack scratch + conversion pass) |
| E37 | DFlash block-diffusion draft trees + pre-draft AMTP control (arXiv:2604.12989, 2610.28619) | `dflash.blood`, `qwen.blood`, `shaders/mac/dflash.metal` | M-L | DFlash / MTP chat | E27 | DONE no keep (wave 5 evaluation left clean tree; tree verify would require target-side tree attention mask in `gemma4.metal`) |
| E38 | Compressed-domain Metal KV: FOSCAR affine folding + deferred FWHT/IsoQuant (arXiv:2611.09722, 2608.08081) | `shaders/mac/qwen.metal`, `shaders/mac/gemma4.metal`, host | M-L | long-context decode/memory | E28 | DONE NO-GO (standalone M5 prototype: FP16 KV already near M5 BW ~105 GB/s; per-query-head INT8/Q4 5–10% slower at T=512..16384 due to unpack ALU; FOSCAR ~1%; revisit only with GQA-amortized unpack) |
| E39 | INT8 GDN recurrent state for multi-session memory (Hibana, arXiv:2611.10469) | `qwen.blood`, `shaders/mac/qwen.metal` | S-M | multi-session RAM | E31 | DONE no keep (reverted: per-row INT8 halved cached GDN state 44.8→16.7 MiB but failed NLL gate `+0.074 ± 0.022`, top-1 75%; block-16/8/4 also failed NLL or top-1; greedy 16/16 identical but quality gate blocks) |
| E40 | Weight-major MoE decode/verify kernel (MonoMoE, arXiv:2609.04244) | `shaders/mac/gemma4.metal`, `shaders/mac/qwen.metal`, host | L | small-batch verify / decode | E03 | DONE NO-GO (standalone M5 prototype, maxdiff `<2.4e-5` vs CPU f32: wins on collided routing 1.16× Gemma N=4 / 1.33× Qwen N=4 / 1.03–1.11× N=8,16, but neutral-to-slower on random sparse routing 0.95–0.98× Qwen / 0.97–1.05× Gemma; not promoted into production shaders) |
| E41 | Shared-memory LUT GEMV for 2–3 bit Qwen experts (FluxBin/ELUTQ, arXiv:2608.15602) | `shaders/mac/qwen.metal`, `qwen.blood` | M | Qwen IQ3_S decode | E22 |
| E42 | LastKV-Qwen4-Preview (`10L → 1L` shared donor KV + `sliding_1c` adapters) | `qwen.blood`, `shaders/mac/qwen.metal`, GGUF converter | L | 10× long-ctx KV / 32 GB Mac fit | E33 |
| E43 | Online-softmax `matmul2d` FlashAttention prefill (BaseRT, arXiv:2607.19438) | `shaders/mac/qwen.metal`, `shaders/mac/gemma4.metal`, host | L | long-prompt pp / zero `S/P` scratch | E02 | DONE kept: `q_attn_flash` online-softmax matmul2d attention for hd=256 (32 queries/group, 32-key tiles, in-shared-memory online softmax, fused sigmoid gate). S/P scratch 384 MiB -> 96 KiB; N=5120 attention 1194 -> 601 ms (profile total -9.6%) and >4096 keys stay on the fused path. N=32 logits exact; greedy gen identical; layer-3 attn diff within baseline run-to-run noise. |
| E44 | GQA-packed 2–3 bit SRFT+LUT KV decode (`inkling-1m-mlx`, arXiv:2611.29092) | `shaders/mac/qwen.metal`, `shaders/mac/gemma4.metal`, host | M-L | long-ctx decode (`T >= 32K`) | E38 | DONE prototype kept in `tools/kv_lut_bench.m` + `shaders/mac/kv_lut_proto.metal`: kernel parity max error 0.0007–0.0017; Gemma-4 hd=256 GQA 16/8 2-bit LUT 3.9–4.9× faster than FP16 at T=8K–16K (3-bit 3.4–3.9×); Qwen3.6 hd=128 GQA 16/2 0.87–0.99× at T>=8K (ALU-bound with R=8). Promote only for Gemma-4-style hd=256/R=2. Promotion NO-GO (wave 9): Gemma-4 long-context full-attention layers are hd=512 GQA 16/2 (R=8), where LUT is ~1.0-1.1x FP16 with poor 2/3-bit quality; the hd=256 R=2 layers are sliding-window capped at 1024. |
| E45 | CompactGDN factor-cached rollback + wide coding verify (TurboDecode, arXiv:2612.43779) | `qwen.blood`, `shaders/mac/qwen.metal` | M | Qwen MTP / wide edit verify | E09 | DONE kept: double-buffered GDN/conv state (batched kernels take `state_in`/`state_out`; candidate written to snap buffers, commit swaps handles, partial reject replays accepted prefix and swaps, no snapshot/restore copies); qfuse_32 MTP gen -5.8% global / -2.1% paired cycle, chat -4.5% / -2.25% (5/5 cycles faster), acceptance counts identical; greedy MTP == plain decode, qfuse_5/32 logits maxdiff 0.0. Reverted multi-token scalar Q4 GEMV and skinny double-K trials. |
| E46 | Metal Paged Attention + cyclic-reuse MoE slab cache (`DeepInfer-Mac`, arXiv:2610.36564) | `qwen.blood`, `gemma4.blood`, `shaders/mac/*.metal` | L | multi-session KV / >RAM MoE | E16 | DONE prototype kept (`shaders/mac/paged_attn_proto.metal`, `tools/paged_attn_bench.m`): fixed-size fp16 KV pages in shared pool + per-sequence page tables, GQA 16/2 hd=256/512 decode attention walking page tables (partial last page, base_pos, shared prefix pages), parity max abs err 3e-6, shared-page immutability checked. Shared-prefix 4-seq timing 2.3-3.8x less KV memory and -10% to -27% time at T=512..2048 vs contiguous; pure page-table indirection <=3.1% (MARGINAL verdict). Integration: pool + page tables map to shared allocator, add split-K/prefetch for production. |
| E47 | Qwen prefill chunk size 512 → 1024 | `qwen.blood`, `shaders/mac/qwen.metal` | S | long-prompt prefill | E02 | DONE kept (`q_prefill_chunk_max() = 1024`; N=1024 +8.2% median, N=1536 +8.6%; N=512 neutral; parity N=600/1024/1536 top-1 match/top-10 10/10; S/P scratch ~192→384 MiB at 4096-key cap) | Follow-up E47b (wave 10): chunk 2048 with `tmax = min(max_ctx, chunk)`; paired ABBA N=2048 +4.9% tps (-4.6% gpu_ms), N=4096 +3.5% (-3.3% gpu_ms), profile -6.0%; chunk 4096 reverted (5.6% slower, 1.71 GiB scratch). Greedy gen identical, N=32 bit-identical, long-prompt variance is known atomic-scatter.
| E48 | DFlash draft/verify overhead optimization | `dflash.blood`, `shaders/mac/dflash.metal` | M | DFlash chat | — | DONE kept (direct-fragment `d4_head_decode_frag16` for draft head `N > 4`; `n_draft=7` draft_ms −32.2% count / −27.7% fr, total spec −2.1%; `N <= 4` keeps batch4; greedy/spec-chat identical; 254/254 tests) |
| E49 | DFlash draft head/argmax row-0 skip + 8-token head | `dflash.blood`, `shaders/mac/dflash.metal` | M | DFlash chat | E48 | DONE kept: skip unused draft logits row 0; `d4_q4_batch3` for `Nd<=3`; `d4_head_q4_8` TensorOps tile for `Nd<=8`; 1024-thread draft argmax. Paired ABBA `n=48`: `draft_ms` -7.4% (count nd=3), -8.5% (fr nd=3), -1.7/-2.1% at nd=7; total spec -1.17% count nd=3; greedy/spec-chat identical; 254/254 tests. Reverted: direct-fragment head N<=4, Q8 batch1..8 injection, uint4 Q8 activation loads. |
| E50 | Reproducible paired A/B benchmark runner | `tools/bench_ab.py`, `tools/test_bench_ab.py`, `justfile`, `docs/mac-experiments.md` | S | noisy Mac A/B | E01 | DONE kept (stdlib-only ABBA runner with Gemma-4/Qwen prefill/decode and DFlash spec presets, uptime/load/wall recording, paired medians/spread/wins/deltas, `--json`; 18 unit tests in `just check`) |
| E51 | Gemma-4 online-softmax matmul2d FlashAttention prefill | `gemma4.blood`, `shaders/mac/gemma4.metal` | L | long-prompt prefill | E43 | DONE kept: `g4_attn_flash` (hd=256) and `g4_attn_flash512` (hd=512) with causal + sliding-window masks and `base_pos > 0`; bit-exact QK64/QK128 tiles for the first chunk. Flash replaces the scalar-tiled fallback for chunks >1024 (N=2048 attention ~6x faster, profile total 2706.8 -> 1780.0 ms -34%); first chunk keeps exact 3-kernel path because half-P rounding flips Gemma-4 MoE routes. Logits exact (0.0) at N=32..1024, top-1 match at N=2048; chat/spec-chat identical. |
| E55 | Native Q4_K Metal decode GEMV + prefill TensorOps prototype (Muse Glimmer 30B shapes) | `shaders/mac/muse_q4k_proto.metal`, `tools/muse_q4k_bench.m` | M | Muse dense engine | E53 | DONE prototype kept: exact ggml `block_q4_K` layout; decode GEMV max abs err 6.7e-06 (M=6656,K=6656), 64-71 GB/s hidden (~53-58% of DRAM roof), FFN shapes 38-49 GB/s; prefill TensorOps max err 5.8e-06, 4.3-5.4 TFLOPS (N=128/512). Q4_K unpack is ALU/load-issue bound; production needs metadata repacking. |
| E53b | Muse Glimmer 1.5 `inkling2` tokenizer + Atem chat template | `shared/tokenizer*.blood`, `libs/bpe_gguf/bpe_gguf.blood`, `libs/chat_template/chat_template.blood`, `phase0_tests.blood` | M | Muse dense engine | E53 | DONE kept: `tokenizer.ggml.pre = "inkling2"` accepted as GPT-2 BPE with `ignore_merges=true`/`byte_encode=true`; added GPT-4o/`inkling2` pre-tokenizer (contractions, `\p{N}{1,3}`, CRLF-aware whitespace), reused byte-encode/BPE/detok; `chat_muse_atem_root`/`_json` implementing official Atem template (system, reasoning_effort, tools/namespaces, to=self/commentary, `<|eom|>`/`<|eot|>`, content parts, response_format). Verified byte-for-byte against HF tokenizer over ~150 cases and Jinja2 renders; llama-tokenize parity on special-token quirk; VM/native tests added. |
| E53c | Muse Glimmer 1.5 30B dense Q4_K Metal engine | `muse.blood`, `shaders/mac/muse.metal`, `main.blood` | L | new model | E53b, E55 | DONE kept as a correct baseline: top-1 and top-10 10/10 vs llama.cpp at N=32..4100, across the 2048 sliding window. Decode 3.0 t/s vs llama.cpp 5.9 (alternating, loaded host). E57 fixed the speed. |
| E57 | Muse Q4_K decode speed | `muse.blood`, `shaders/mac/muse.metal` | M | Muse decode | E53c | DONE kept: 2 rows per simdgroup, shared activation loads, mins factored out. 3.0 to about 7.8 t/s. llama.cpp averages 8.0 in alternating quiet runs, so decode still trails by 2-3%. |
| E58 | Muse DFlash2 speculative decoding | `muse_dflash.blood`, `muse.blood`, `shaders/mac/muse*.metal` | L | Muse decode | E57 | DONE kept: `muse spec`, `spec-text`, `spec-chat`. Greedy output equals plain decode on 6 prompts of 128 tokens and past the sliding window. A verify kernel that splits weight blocks across simdgroups cut verify rounds by about 20-25%. Much faster on code and maths, a small gain or none on free prose and chat. Faster than llama.cpp DFlash2 on every prompt. Residency sets did not help. Adaptive fallback: times speculative rounds and pauses for 32-128 plain steps after two back-to-back checks show drafting at least a quarter slower; output matches plain decode token for token on six 256-token prompts and a 2,600-token prompt. |
| E66 | Muse Glimmer local OpenAI-compatible server | `muse_serve.blood`, `muse_dflash.blood`, `muse.blood`, `main.blood`, `libs/chat_template/chat_template.blood` | M | Muse serving | E58 | DONE kept: `vein muse serve MODEL DRAFT [port] [ctx] [shader] [dshader] [n_draft]` with `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, streaming and non-streaming. Greedy only; stop strings not applied. Chat requests default `add_generation_prompt` to true; streaming chat filters reasoning sections (`MuseFilter`, unit tested). Verified on one resident process: chat `Hello`, stream equals non-stream, repeated request identical, completion stream equals non-stream, 400 on bad JSON and over-long prompt, 404 on unknown path. |
| E16b | Batched concurrent requests in the Qwen server | `qwen.blood` | L | aggregate serving | E13b | DONE no keep: with different prompts, batching gave no throughput gain at 3 requests, about 5-10% at 4 and 20% at 8, while mean completion time rose 45-50% against one-at-a-time MTP. Some 96-token greedy outputs changed. `/v1/messages` got 503 while a batch ran. Time to first token was not measured. Diff kept on branch `exp/e16b-qwen-batched-server`. |
| E13b | Qwen3.6 batched decode `B=2..8` | `qwen.blood`, `shaders/mac/qwen.metal` | L | aggregate t/s | E13 | DONE kept: `q_decode_batch`, identical-token best case about 1.1x at B=2 and 1.6-1.8x at B=4 (noisy host). Greedy matches; logit drift up to 1.3 on one stream is stream sensitivity, reproduced with identical rows. Divergent routing unmeasured; not wired to the server. |
| E46b | Cyclic-reuse MoE expert slab cache prototype | `tools/moe_slab_bench.m`, `shaders/mac/moe_slab_proto.metal` | M | >RAM MoE | E46 | DONE prototype kept: on synthetic skewed traces at 256 MiB, hit rate 35% vs 0% for LRU, 35% fewer streamed bytes. Uniform routing gains only 4%. Needs real vein routing traces before integration. |
| E62 | Extend model-free Metal parity harness to online-softmax attention kernels | `tools/metal_check.m`, `justfile` | S | regression safety | E34 | DONE kept: synthetic CPU-reference suites for `q_attn_flash`, `g4_attn_flash`/`flash512`, `attn_qk_tensor`/64/128, `q_attn_qk_tensor` covering causal, sliding-window, GQA, `base_pos > 0`, padded tiles, plus a negative control. Max abs err <= 1.71e-04; injected mask/gate bugs caught; check-metal ~1.6 s. |
| E64 | Gemma-4 GQA-grouped decode attention for long context | `gemma4.blood`, `shaders/mac/gemma4.metal` | M | long-context decode | E12 | DONE kept: `attention_decode_gqa2_256` / `gqa2_512` (templated `attn_decode_gqa_impl<G,HD,TILE,NT>`) process 2 query heads sharing one KV head per threadgroup, loading each K/V tile once (halves KV traffic) with 512 threads and bitwise parity. Paired ABBA T~4096: 26.06 -> 24.20 ms/token (-7.48% paired, +8.08% tps); T<=512 -0.62% (no regression); logits maxdiff 0.0 (N=32/64/256/257/512), chat and spec-chat identical. Odd/non-2 GQA groups keep original kernel. |
| E65 | Fused gate/up + GELU for the small MoE tiles (Gemma-4 prefill) | `gemma4.blood`, `shaders/mac/gemma4.metal`, `tools/metal_check.m` | M | Gemma-4 prefill | E29 | DONE no keep (measured, never committed): `moe_gu_gelu_grouped_tensor16` fused an expert's gate and up halves for the 1..16-token tiles and wrote the half activation the down GEMM reads, and `moe_gelu_32tiles` applied GELU only to the wider tiles instead of every (token, slot) pair. Logits stayed bit-identical to the unfused chain at 128, 512 and 2048 tokens over the full 34 layers, but it is not a win: per-pipe Metal device time (`vein gemma4 prefill-profile`, 6 runs per arm, ABBA, host load 3-5, full 34 layers) puts the 1..16-token path at 65.3 ms unfused (gate/up 62.8 + `moe_gelu_mul_batch` 2.6) against 72.7 ms fused at 128 tokens, and at 68.6 ms (54.7 + 13.4) against 63.3 ms (54.5 + 8.9) at 512. Normalised by unchanged pipes in the same run, the deltas are +1.2..+1.7% at 128 tokens and -1.2..+1.4% at 512, so the sign flips and every delta sits inside the 3-4% run-to-run spread. The ceiling is small by construction: the whole GELU dispatch is 13.4 ms of a 744 ms profiled pass (1.8%) and the fused kernel realises about 4.5 ms of it (0.6%), and the same GELU work is 2.6 ms at 128 tokens. A wall-clock A/B of the same two binaries read -17% at 512 tokens; that was drift, since an unchanged kernel varied 148-257 ms between runs. Fusing also avoided materialising the f32 gate/up block and the f32 activation, which is what the ~4.5 ms above buys. The kernel and its model-free `check_moe_fused` parity check exist only in the experiment's working tree. |
| E66 | Register-block the batched dense GEMV over output rows (Gemma-4 decode, B >= 2) | `shaders/mac/gemma4.metal`, `gemma4.blood` | S | batched decode | E64 | DONE no keep (measured, never committed): `gemv_q4_f32_batch_impl<NB, R>` decoded R = 4 output rows per weight block and fed all four from one activation fetch, so the activation bytes read per block fell from 128*NB to 32*NB, with both dispatchers moved from a (m+3)/4 grid to (m+15)/16 (`g4_dense_mm_f32` and the batched output head). Per-pipe device time (`vein gemma4 batch-decode-profile`, 2 profiled steps per arm, ABBA, host load 2-4): the dense pipe goes 28.8..29.3 to 18.1..19.1 ms at B=4 (-37%) and 57.3..58.0 to 50.5..51.1 at B=8 (-12%), taking the step from 51.6..53.0 to 40.9..42.8 ms at B=4 (-20%) and 103.7..106.0 to 96.8..98.5 at B=8 (-7%). Non-profiled aggregate throughput at those batch sizes is not stable enough on this host to quote (one round ran while load climbed to 26 and reported 41 t/s for the unmodified binary). Rejected on parity, not on speed: this path is required to be bitwise equal to B=1 (`gemma4 batch-check` reports maxdiff 0.000000000 for B=1,2,4,8 on the committed kernel), and the restructured loop is not bitwise equal under the math mode the engine uses. A probe linking both kernels against one synthetic Q4_0 matrix, over 56 combinations of M in 1,5,17,64, NB in 2,4,8 and p.N <= NB, is exactly equal when compiled with `-fno-fast-math` and differs by up to 3.6e-7 per element with `-ffast-math`; `mac/metal_ctx.m` sets `MTLMathModeFast`, so the engine takes the second case. In the engine that reads as maxdiff 5.7e-6 at B=1 and 5.9607 at B >= 2 with greedy still agreeing, because a fast-math reassociation perturbs the reduction and 30 layers of expert routing amplify it. What would unblock it: compiling this one kernel under safe math (needs a per-shader math mode in the engine), or relaxing the contract to greedy-identical within fast-math noise, which would make a prompt's logits depend on how requests were batched. |

---

## Detailed briefs

### E01 — Clean paired baseline (measurement only)

**Goal:** re-measure the committed tree on a quiet host, including the two
Qwen attention fixes. Also record long-prompt and cached-prefix suffix checks.

**Do:** run paired ABBA against pre-landing binaries (or commit parents) for
Qwen pp512/decode/MTP chat, Gemma pp512/decode/DFlash, plus `N=600` prefill vs
sequential and a qwen `serve` cached-prefix suffix request. Record load average,
`vm_stat`, and battery/power state.

**Acceptance:** numbers within expected range and no regressions; update
`docs/mac.md` and `docs/hillclimb-mac.md`.

### E02 — Qwen TensorOps attention for `base_pos > 0`

**Goal:** long prompts (>512 tokens) and cached-prefix suffix prefill currently
use the scalar 4-query attention after the first chunk. Extend the TensorOps
QK/softmax/PV path to attend keys `0..base_pos+t-1` with causal mask
`k <= base_pos + q`.

**Sketch:** pass `base_pos` into QK/softmax/PV; size S/P for `t × (base_pos+t)`
or tile over the prefix; keep 32-row padding and `max_ctx` guards. Verify
`N=600`, `N=1024`, and a server cached-prefix suffix with `base_pos >= 64`.

**Acceptance:** attention kernel time and pp512/pp1024 improve; top-1 matches
sequential, top-10 parity, greedy output unchanged. **Kill:** no measurable
long-prompt gain or register/buffer pressure regression.

### E03 — NAX skinny QMM for verify batches (`N <= 16`)

**Source:** oMLX `custom_kernels/nax_skinny_qmm.py`.

**Goal:** Qwen MTP verify (`N=4`) and Gemma DFlash verify (`N=4..16`) use
scalar/grouped GEMVs today. Implement a small-M tensor-unit matmul where a
threadgroup owns 32 output columns and all rows, reads/dequantizes each weight
once, splits K across simdgroups, and reduces in threadgroup memory.

**Acceptance:** verify-round time drops, accepted-token throughput improves;
greedy/spec outputs unchanged. **Kill:** no gain over grouped GEMV or register
spill.

### E04 — Qwen MoE prepacked affine-INT4 layout (LiteRT-style)

**Source:** LiteRT GPU INT4 (local benchmark: 1.47x llama.cpp Q4_0 decode at
matched weight size on Gemma-4-E2B, quality 50/96 vs 46/96) and existing Qwen
IQ4_XS repack.

**Goal:** Qwen routed experts are IQ3_S (gate/up), IQ4_XS/Q6_K (down). Test a
prepacked affine-INT4 (or Q4_0/Q4_1) conversion for IQ3_S gate/up at load,
with per-group scales and vectorized `uint4`/`int4` unpack-dot kernels for
decode and TensorOps tiles for prefill. IQ4_XS repack is already in.

**Acceptance:** Qwen decode > 57.2 t/s and/or pp512 improves; top-1/top-10 and
greedy parity pass; quality check on a fixed prompt set. **Kill:** IQ3_S layout
loses block locality or quality degrades beyond gate (past IQ3_S SoA repack
regressed decode 3.05→3.18 ms and prefill 93→105 ms).

### E05 — Direct-to-fragment dequant for prefill MoE

**Source:** Strata `q4m_mm.metal` / `q4m_moe.metal`; MLX `nax.h` fragments.

**Goal:** bypass threadgroup staging and barriers by decoding Q4_0/IQ blocks
straight into `matmul2d` right-input cooperative tensor fragments.

**Sketch:** start with Gemma dense or MoE 32-token kernel; decode weights into
`get_right_input_cooperative_tensor()` and run `op.run`. Keep 64-feature ×
128-token dense tile as reference; test smaller MoE tile.

**Acceptance:** pp512 kernel profile improves >2%; logits maxdiff 0 at N=32/512;
no register spill cliff. **Kill:** slower than current 16/32 grouped MoE or
dense n64.

### E06 — M8 tail specialization for grouped MoE

**Source:** Strata `moe_mm.metal` (`MM_M8_TAIL`, bit-31 tail row) and
`mm_scan` indirect grids (grid dimensions written on GPU per layer).

**Goal:** experts with 1–8 tokens use an 8-row tail inside the existing grouped
kernel (no separate bucket dispatch), avoiding 16-row padding waste. Earlier
separate 8-token bucket regressed; test in-kernel tail flag.

**Acceptance:** pp512/MoE profile improves; logits maxdiff 0 at N=32/100/512.
**Kill:** no gain or extra dispatch/kernel cost.

### E07 — Prompt chunk 1024/2048

**Source:** Strata prompt chunk default 2048 (4096 gained 2–4% resident M5 Max).

**Goal:** raise prefill chunk size from 512 to 1024/2048; scale `pre_attn_s/p`
buffers and check chunk-boundary/attention guards. Combine with E02 so long
chunks keep TensorOps attention.

**Acceptance:** pp512/pp2048 improves, N=600/1024 parity passes, memory within
budget. **Kill:** buffer memory too large or no gain.

### E08 — Qwen GDN chunk-parallel WY prefill

**Source:** oMLX `custom_kernels/attention/gated_delta.py`, Splash
`runtime/metal/kernels/prefill/gdn_blocks.metal` (NAX block GDN prefill with
prepare/scan passes), inferrax `native/qwen35.metal`, plus *cuDNN Linear
Attention* (arXiv:2611.36424, Nov 2026) and *FlyWheel* (arXiv:2611.01426,
Nov 2026).

**Goal:** replace the per-head sequential chunk recurrence (~46 ms/512 tokens)
with chunk-parallel intra-chunk WY (`A`, `X=(I+A)^-1`, `Qeff`, `U0`) plus
state-recurrent pass independent along `Dv`. Apply the batch-1 kernel
optimizations from `2611.36424` / `2611.01426`: split along `d_v` (`split-d_v`)
so low `B×H` still saturates all 10 GPU cores, fuse Q/K L2-norm and
gate/write-strength transforms into the chunk kernel, load `K^T` once to build
both `A_kk` and `A_qk`, and reuse `V_new` for state update + intra-chunk output.

**Acceptance:** GDN profile drops; Qwen prefill vs sequential top-1/top-10 and
greedy parity pass. **Kill:** accuracy drift or slower than current GDN.

### E09 — MTP/DFlash GDN state reuse

**Source:** Strata `STRATA_METAL_GDN_REUSE`.

**Goal:** retain final GDN/conv state from verification so a fully accepted
speculative window needs no recurrence replay; only roll back when drafts are
rejected.

**Acceptance:** MTP/DFlash rounds get faster; outputs token-identical. **Kill:**
no measurable gain or state corruption.

### E10 — DFlash draft row skip outside attention window

**Source:** Strata `STRATA_METAL_MTP_SKIP`, Splash
`runtime/metal/kernels/prefill/draft_context.metal` (draft context KV prep).

**Goal:** for long contexts, skip draft prompt rows outside the draft attention
window while preserving mid-prompt checkpoints.

**Acceptance:** long-context `spec-text`/`spec-chat` faster; output unchanged.
**Kill:** no gain on the tested context lengths.

### E11 — FP16 decode GEMVs for IQ4_XS / Q3_K-Q6_K

**Source:** Strata `STRATA_METAL_F16` (+9–15% decode on M5 Max, top-1 96–97%,
KL 0.009–0.016, quality suite pass).

**Goal:** inspect exactly which cast to fp16 (activations vs weights) and apply
to Qwen IQ3_S/IQ4_XS/Q6_K decode if quality gate holds.

**Acceptance:** decode speedup, KL/quality and greedy parity; opt-in if quality
tradeoff is measurable. **Kill:** quality degradation beyond gate.

### E12 — Gemma decode bandwidth audit / remaining fusion

**Goal:** Gemma decode is near the 121.6 GB/s DRAM ceiling (~113 GB/s
effective); verify whether fusing `moe_gelu_mul` into gate_up/down or other
small dispatch/norm work still pays. Profile first; avoid duplicating reverted
MoE tile attempts.

**Acceptance:** >1% decode gain; logits parity. **Kill:** neutral or any
routing/rounding drift.

### E13 — Mac batched decode `B = 2..8` + adaptive DFlash/MTP (`RF-16`)

**Goal:** amortize dense and collided MoE weights across users; implement
`W*(B)` policy (`K=8` at `B=1`, `K=4` at `B=2`, `K<=2`/AR at `B=8`). Compare
aggregate t/s vs solo and Splash on the same M5. Splash's lane/paged-KV/
`CommandGraph` design is the closest reference; inferrax's bounded SLRU
expert cache is the reference for models larger than RAM.

**Acceptance:** aggregate t/s scales; solo `B=1` fast path regression-free;
output parity. **Kill:** no scaling or memory blowup on 32 GB.

### E14 — ANE FFN offload for `B >= 4` (`RF-17`)

**Source:** Splash experiments (+13–22% at `B=8`); LiteRT Core AI path (ANE
decode 2.2x slower at `B=1`, long compile).

**Goal:** prototype only after E13; paired warm-clock `B=8` A/B with exact
output parity. **Kill:** no gain or excessive compile/init cost.

### E15 — Metal pipeline/compile disk cache

**Source:** LiteRT on-disk compile cache (warm init 1.3 s vs 13 s cold).

**Goal:** cache compiled MSL libraries/pipelines keyed by shader hash + device,
avoid recompiling every process start.

**Acceptance:** second process load faster; no stale-cache correctness risk.
**Kill:** complexity outweighs startup gain.

### E16 — Concurrent requests in one Mac server

**Source:** Strata `--parallel N` (M5 Max aggregate 85→95–102→115→119–125 t/s
for 1–4 requests).

**Goal:** multiple slots sharing one engine and scheduler; start after E13 if
batched decode exists.

**Acceptance:** concurrent requests aggregate throughput; correctness and
memory within budget.

### E17 — Chunked/cached-prefix prefill regression tests

**Goal:** add automated checks for the two fixed Qwen attention constraints:
`base_pos > 0` (N=600/1024) and unaligned `max_ctx` (N=100/max_ctx=101). If GPU
tests are not available in `just test`, add a native/metal-check reference or a
documented smoke script.

### E18 — NAX tile-variant sweep (oMLX variants 0-5)

**Source:** oMLX `affine_qmm_nax` variant table: 0 = 64x64x64 wm2 wn2, 1 = bm32,
2 = bm128, 3 = bn128, 4 = bk32, 5 = wm4 wn1.

**Goal:** sweep the small-M/skinny tile shapes for dense and MoE TensorOps
kernels (especially verify-width `N<=16` and 16-token MoE). Current engine uses
64x128x32 dense and 16/32-token grouped MoE.

**Acceptance:** one variant beats current kernel times in paired profile runs
without register spill; logits parity. **Kill:** all variants neutral/slower
(record the sweep so it is not repeated).

### E19 — oMLX fused Gemma-4 MoE decode comparison

**Source:** oMLX `omlx/patches/gemma4_moe_decode.py`.

**Goal:** compare oMLX's fused Gemma-4 router/gather/combine decode path with
vein's current Gemma decode kernels. Profile both, identify any fusion or
layout difference, and test the promising one in `gemma4.blood` /
`shaders/mac/gemma4.metal`.

**Acceptance:** Gemma decode improves (>1%); logits/top-1 parity. **Kill:** no
difference or regression.

### E20 — Speculative draft chain command-buffer audit

**Source:** Strata `STRATA_METAL_MTP_CHAIN` (one GPU submission per draft step
vs one per round) and vein's existing Qwen MTP chain.

**Goal:** verify whether Gemma DFlash and Qwen MTP draft chains encode all
draft steps in one command buffer, and whether any remaining per-step commit
or wait can be removed. Check `dflash.blood` `d4_draft` chain and Qwen MTP
draft chain.

**Acceptance:** draft_ms drops, output identical. **Kill:** already batched or
no measurable wait overhead.

### E21 — LiteRT whole-graph prefill/decode signature audit

**Source:** LiteRT-LM `.litertlm` signatures (separate compiled prefill and
decode graphs with an on-disk compile cache) and local M5 measurements
(GPU INT4 1.47x llama.cpp Q4_0 decode at matched weight size on Gemma-4-E2B;
~0.48 s per-request fixed cost and ~2 s cold start).

**Goal:** audit whether vein can benefit from separating prefill/decode
pipeline state or caching compiled graph metadata beyond the E15 Metal compile
cache. Vein already encodes one command buffer per token and has prompt-prefix
caching, so the main question is whether per-request setup/encoding overhead
is measurable at all.

**Acceptance:** measurable reduction in request latency or startup; no
regression in memory or code complexity. **Kill:** overhead below noise (vein
already ~0.03 s request setup vs LiteRT ~0.48 s).

### E22 — inferrax-style 4-row/SIMD decode GEMV (`quant_simt_q512`)

**Source:** inferrax `native/quant.metal` `quant_simt_q512` (4 output rows per
SIMDgroup, 16 elements per lane, 512-element K step, `uint4` weight loads and
shared activation loads; supports affine/mxfp/nvfp/int4-row formats).

**Goal:** test whether 4 rows per simdgroup (reusing activation loads across
rows) beats vein's current Qwen IQ3_S/IQ4_XS/Q4 and Gemma Q4_0 decode GEMVs.
Qwen decode is ~57 t/s (~17.5 ms/token) and Gemma ~51.6 t/s; bandwidth is the
main limit, but row-per-lane layouts may reduce instruction and activation
traffic. Start with the biggest Qwen kernels (`gemv_q4`, `gemv_iq3s`,
`gemv_iq4xs`) and Gemma `gemv_q4_0_moe_f32x`.

**Acceptance:** decode ms/token drops >1% in paired runs, logits/greedy parity.
**Kill:** neutral or register pressure reduces occupancy.

### E23 — inferrax double-buffered 128x64x32 NAX tile

**Source:** inferrax `native/quant.metal` `quant_nax_hybrid_128x64_impl`
(BM=128 tokens, BN=64 features, BK=32, 4 simdgroups, `W_tg[2][64*32]`
double-buffered weight staging, optional K-split `p.splits`).

**Goal:** vein's dense n64 uses one shared tile with a barrier each K step;
test double-buffered staging on the dense 128x64 tile (overlap next dequant
with current `op.run`). Earlier MoE double-buffering hurt N=512 occupancy, so
test dense first and report register/occupancy effect. Also evaluate K-split
for skinny N and verify/shape variants.

**Acceptance:** dense profile improves >2%, logits maxdiff 0. **Kill:** no
gain or occupancy regression.

### E24 — Fused SwiGLU/GELU epilogue in NAX gate_up

**Source:** inferrax `native/quant.metal` fused NAX SwiGLU kernels
(`silu(A @ Wg^T) * (A @ Wu^T)` in-kernel, zero intermediate scratch); Splash
`shared/moe_gguf.metal`/`moe_int8.metal` with `softcapped_swiglu`.

**Goal:** fuse the gate/up GELU/SwiGLU multiply into the grouped/dense gate_up
TensorOps output store instead of writing gate/up scratch and running
`moe_gelu_mul_batch` / `gelu_mul_batch` (Qwen ~6-9 ms, Gemma ~2-7 ms at
pp512). Verify whether a fused epilogue can read both gate and up results in
the same threadgroup (or tile pair) without extra scratch.

**Acceptance:** prefill profile drops and logits maxdiff 0 / routing stable.
**Kill:** no measurable scratch/traffic win or rounding changes routing.

### E25 — Splash-style int8 prefill tiles on GGUF weights

**Source:** Splash `prefill/gguf_prefill_int8.metal`,
`shared/moe_int8.metal`, `decode/linear_gguf_matrix_int8.metal` (int8
activations with GGUF weights, rows quantized once per chunk, int8 down pass,
softcapped SwiGLU).

**Goal:** int8 `matmul2d` runs at higher throughput than fp16 on Metal 4.
Test an int8 prefill tile for GGUF Q4_0 (Gemma) and IQ3_S/IQ4_XS/Q6_K (Qwen):
quantize activation rows per chunk, dequant weights into int8 fragments, run
int8 TensorOps, apply scales per group. Earlier naive i8i8 standalone test
gave 5.46 TFLOPS; verify hardware int8 tile rates and scaling rules before
committing to the full path.

**Acceptance:** pp512 improves >3% with quality/top-1 parity. **Kill:** int8
tile throughput does not beat fp16 on this M5 or quality degrades.

### E26 — Splash column GEMV with K-split (small-batch verify)

**Source:** Splash `decode/linear_gguf_column.metal` (one lane per output
column, K split across simdgroups, split-reduce in simdgroup order, fused
gate_up epilogue).

**Goal:** alternative to E03 NAX skinny QMM for verify/small-batch shapes:
test a column GEMV with K-splits for Qwen dense/router/head and grouped MoE at
`N=4..16`; compare against grouped GEMV and TensorOps small tile.

**Acceptance:** verify-round time drops, MTP/DFlash throughput improves,
outputs identical. **Kill:** slower than existing grouped GEMV.

### E27 — Adaptive speculative depth (inferrax DFlash2 / Splash)

**Source:** inferrax `src/dflash2.rs` `DepthModel` + `choose_optimal_depth`
(renewal-reward estimator over draft confidence and empirical per-depth
latency; Dinkelbach ratio maximization; `observe_verify` updates); Splash
DFlash2 adaptive depth.

**Goal:** vein uses fixed draft depth (default 3) plus fallback thresholds.
Add an online depth selector that estimates acceptance probability per depth
from draft confidence and measures per-depth verify latency, choosing the
depth maximizing expected tokens per unit time. Apply to Gemma DFlash and
Qwen MTP; keep a safe min/max and fall back when uncertain.

**Acceptance:** chat throughput improves on both high- and low-acceptance
prompts, greedy output token-identical. **Kill:** no gain or instability.

### E28 — INT8/Q4 KV cache with bf16 queries (Splash)

**Source:** Splash `decode/lane_attention.metal` (`attention_q8_lanes`,
`attention_q4_lanes_kv2_g16_d128`), `--kv-format` docs (99.2% top-1 vs 99.45%
bf16 on M5 Pro).

**Goal:** vein uses f16 KV for Qwen/Gemma. Test int8 KV with bf16/f16 queries
in decode and prefill attention: halves KV traffic/memory for long contexts.
Quality gate: top-1/top-10 and greedy parity on long prompts, and a KL/quality
check on a fixed prompt set.

**Acceptance:** long-context decode/prefill faster with acceptable quality;
opt-in flag if quality tradeoff is measurable. **Kill:** quality beyond gate or
no speed gain.

### E29 — Per-device kernel calibration/selection (Splash)

**Source:** Splash `runtime/ops/KernelCalibration.hpp` / `KernelSelection.*`
(measured rules for K-splits, tile choice, int8 vs bf16, shared-stage
threshold, prefill-from-threadgroups; device class table).

**Goal:** vein hardcodes grids/tiles/splits per model. Add a small calibration
step (cached per device) that measures candidate variants for representative
shapes (dense, grouped MoE, head, attention) and selects the fastest safe
variant at load/start. Start with K-split count and tile selection; keep
defaults when calibration is skipped.

**Acceptance:** selects best variant on this M5 and does not regress quiet
baseline; calibration time bounded. **Kill:** complexity outweighs gains.

### E30 — On-load requantization + Hadamard rotation (inferrax/Splash)

**Source:** inferrax `src/quant.rs` + `examples/quant_kld.rs` (MXFP4/NVFP4/
int4-row/int8-row on-load quant with KLD/top-k gate); Splash
`shared/gguf_rotation.metal` (Walsh-Hadamard input rotation before quant).

**Goal:** vein converts Qwen dense/head to Q4_0 and Gemma head to Q4_0. Test
int4-row affine quant for Qwen dense/head and optionally IQ3_S routed experts,
plus Walsh-Hadamard rotation of activations/weights before quantization to
recover accuracy at 4-bit. Measure KLD/top-1/greedy on a fixed prompt set.

**Acceptance:** decode/prefill improves and quality gate passes (documented
KLD/top-1); keep opt-in if tradeoff. **Kill:** quality loss beyond gate or no
speed gain.

### E31 — Multi-position PPL/NLL gate + 32k/sampled coding-agent QA (ds4)

**Source:** DwarfStar `docs/QWEN4_AGENT_QA.md` (1,024 fixed-text predictions
across 128/512/768/4,096-token C/Python/README prefixes reporting perplexity
and same-top-token %), `EVAL_DATA.md` (curated deterministic smoke/hard eval
sets), and `QA_BEFORE_RELEASES.md`.

**Goal:** close our short-prompt/greedy blind spot and operationalize the
multi-position NLL + standard-error gate from `docs/roofline.md` (replacing
single-position `KL <= 0.01`, which sits at Qwen4's ~0.009 noise floor). Add a
reproducible fixed-text NLL/PPL + same-top-1 harness (enabling re-tests like
`RF-09`) plus a small deterministic eval and a multi-turn 32k `temp > 0`
coding-agent QA run with an independent grader.

**Acceptance:** harness runs reproducibly against a reference baseline with
NLL ± SE and top-1 agreement reported; `docs/mac.md` includes long-context and
`temp > 0` numbers alongside `pp512`/`tg64`. **Kill:** N/A (evaluation
infrastructure; keep scope small and fast enough to run before releases).

### E32 — Sampled spec-decode benchmark, confidence pruning, and auto-backoff (ds4)

**Source:** DwarfStar `docs/SPECULATIVE_DECODING.md` (explicit exact vs
opportunistic speculative sampling, `temp=1.0, top_p=0.95` high-reasoning
coding benchmarks, `--dspark-confidence` pruning threshold, automatic backoff
when drafting stops paying off).

**Goal:** complement E27 (adaptive depth) by benchmarking DFlash and Qwen MTP
under realistic sampled reasoning/coding workloads (`temp > 0`), separating
exact vs opportunistic verification clearly in reports, adding draft-confidence
pruning, and automatically backing off to plain decode when acceptance drops
below break-even.

**Acceptance:** sampled (`temp > 0`) coding/reasoning throughput improves on
high-acceptance prompts and stays within noise of plain decode on
low-acceptance prompts; exact mode preserves target distribution. **Kill:**
confidence pruning or backoff adds overhead without protecting low-acceptance
prompts.

### E33 — Disk-backed Qwen4 BF16 n-gram table with page-cache row reads (ds4)

**Source:** DwarfStar `docs/QWEN4_35B.md` (reads only requested rows of the
38.15 GiB BF16 n-gram table directly from GGUF via the OS page cache by
default, with `--ngrams-in-ram` as opt-in and one shared BF16 row decoder).

**Goal:** allow full Qwen4-35B-A3B (with its 38.15 GiB n-gram table) to run on
32–64 GB Macs without pinning the table in unified memory. Stream requested
rows from the GGUF file on demand, keep an opt-in resident mode for larger-RAM
hosts, and share one BF16 row decoder across paths.

**Acceptance:** full Qwen4-35B-A3B runs within 32 GB RAM with logits/greedy
parity against resident n-gram lookup and documented decode overhead. **Kill:**
disk/page-cache latency makes decode unusable even on warm working sets.

### E34 — Model-free Metal parity tests + single A/B tuning kill-switch (ds4)

**Source:** DwarfStar `docs/TESTING.md` (`test_session_state_gpu`,
`test_mxfp4_metal`, `test_mmq_parity.cu` verifying kernels/state without
loading a 15–60 GB GGUF) and `docs/METAL.md` (`DS4_METAL_DISABLE_MISTRAL5_TUNING=1`
single kill-switch for clean same-prompt A/B comparisons).

**Goal:** add fast standalone Metal parity tests for our quantized GEMV/NAX,
GDN, attention, and session-state kernels using synthetic tensors (no multi-GB
GGUF download/load), and expose a single env var (e.g.
`VEIN_METAL_DISABLE_TUNING=1`) to toggle tuned device-specific paths on/off
for paired A/B checks on the same prompt and chunk size.

**Acceptance:** standalone Metal parity suite runs in seconds under
`just check-metal` (or a dedicated GPU smoke target) and catches known-bad
kernel/state regressions; single kill-switch produces clean A/B comparisons.
**Kill:** maintenance cost of synthetic fixtures exceeds value (keep focused on
high-churn kernels and state layouts).

### E35 — End-to-end vision (`mmproj`) support + README disclosure (ds4)

**Source:** DwarfStar `docs/QWEN4_35B.md` (end-to-end BF16 vision encoder
instead of stripping vision) and `README.md` (upfront AI full disclosure and
`llama.cpp`/GGML attribution).

**Goal:** wire multimodal image input (`mmproj` / vision encoder + OpenAI and
Anthropic image content blocks in `serve`) for Gemma-4 and Qwen4 so `vein` is
not text-only, and add an explicit AI-assistance disclosure and
`llama.cpp`/GGML credit in `README.md`.

**Acceptance:** image prompts produce verified outputs matching reference
engines on both CLI and HTTP server; `README.md` clearly documents AI usage
and upstream credits. **Kill:** defer vision kernel optimization if memory
budget on 32 GB Air is tight, but keep correctness path functional.

### E36 — Two-pass exact W4A8 INT8 `matmul2d` prefill (arXiv:2611.00486)

**Source:** *Integer-Exact Microscaling* (arXiv:2611.00486, Oct 2026) and
*BaseRT on Apple M5 Neural Accelerators* (arXiv:2607.19438, Jul 2026, benchmark
reference for Gemma-4-26B-A4B and Qwen3.6-35B-A3B).

**Goal:** refine E25/E24 with the M5-specific finding from `2611.00486`:
unpacking 4-bit weights *inside* the GEMM K-loop ran `0.39–0.48×` FP16 on M5,
whereas unpacking once per layer into a recycled `N×K` INT8 scratch buffer +
plain INT8 `matmul2d` (fused RMSNorm→per-token INT8 activation quant,
interleaved gate/up pairs with in-register SwiGLU/GELU) beat MLX MXFP4 by
`1.43–1.72×` on dense prefill and `1.14–1.36×` on 35B-A3B MoE prefill
(switching to two-pass when average rows per expert ≥ 256). Test first on
dense prefill projections with an integer-multiplier / shift-scaled 4-bit
on-load layout (reusing E30's KLD/NLL gate) and compare against fp16 NAX.

**Acceptance:** dense/MoE pp512 improves >5% over current NAX fp16 with
E31 NLL/top-1 gate passing. **Kill:** scratch bandwidth or GGUF-to-int8
conversion erases INT8 `matmul2d` win on 32 GB M5 Air.

### E37 — DFlash block-diffusion draft trees + pre-draft AMTP control (arXiv:2604.12989, 2610.28619)

**Source:** *Accelerating Speculative Decoding with Block Diffusion Draft
Trees* (arXiv:2604.12989, Apr 2026) and *Adaptive Multi-Token Prediction
(AMTP)* (arXiv:2610.28619, Oct 2026).

**Goal:** extend E27/E32 on two drop-in axes (no draft retraining):
1. Build a small draft tree from DFlash's single-pass block logits and verify
   with a tree attention mask to raise acceptance length `τ` without extra
   draft forward passes.
2. For sampled exact verification (`temp > 0`), ensure adaptive horizon
   selection (`k_t`) is decided *before* drafting (AMTP OGD on per-position
   rejection hazards + ε-exploration) rather than post-draft pruning, which
   `2610.28619` shows breaks target-distribution exactness under sampling.

**Acceptance:** higher accepted tokens/round and net tok/s on both greedy and
sampled (`temp > 0`) chat prompts; exact mode provably preserves target law.
**Kill:** tree verify overhead on M5 Air outweighs acceptance gain.

### E38 — Compressed-domain Metal KV: FOSCAR affine folding + deferred FWHT/IsoQuant (arXiv:2611.09722, 2608.08081)

**Source:** *FOSCAR* (arXiv:2611.09722, Nov 2026), *RotaryQuant / IsoQuant*
(arXiv:2608.08081, Aug 2026, Metal 3-bit KV on Gemma-4-26B-A4B &
Qwen3.6-35B-A3B), *JustFit* (arXiv:2609.17475, Metal Q4 TurboQuant), and
*Double KV Cache Optimization / Metal PolarQuant* (arXiv:2610.33076, M5 Max).

**Goal:** extend E28 so low-bit KV (4-bit / 3-bit) is compute-efficient in
Metal decode attention rather than ALU-bound on per-element dequant:
1. Apply FOSCAR affine folding — fold KV scale/offset into the query/output
   operands in exact arithmetic instead of per-element `val * scale + offset`.
2. Keep prefill KV in FP16 and bulk-compress at the prefill→decode boundary
   (deferred prefill), optionally adding multiplier-free FWHT rotation
   (Fast-TurboQuant, arXiv:2606.21448) with a single inverse rotation on the
   aggregated attention output.

**Acceptance:** long-context (4k–32k) decode attention faster and lower memory
than FP16 KV while passing E31 NLL/retrieval quality gate. **Kill:** ALU or
rotation overhead cancels bandwidth savings at typical contexts on M5 Air.

### E39 — INT8 GDN recurrent state for multi-session memory (Hibana, arXiv:2611.10469)

**Source:** *Hibana: Fast Agentic Inference on Unified-Memory Devices*
(arXiv:2611.10469, Nov 2026).

**Goal:** test storing inactive/cached Qwen3.6 GDN recurrent state in INT8
(instead of FP32/FP16) for cached prefix / multi-session serving on 32 GB
unified memory, measuring quality drift under E31's multi-position NLL gate.

**Acceptance:** ≥2× session-state memory reduction with negligible NLL/greedy
drift on cached-prefix continuation. **Kill:** GDN state sensitivity causes
visible quality degradation even at INT8.

### E40 — Weight-major MoE decode/verify kernel (MonoMoE, arXiv:2609.04244)

**Source:** *MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE
Decoding* (arXiv:2609.04244, Aug 2026) and *Ada-MK* (arXiv:2605.11581, static
schedule hoisting).

**Goal:** for small-batch MoE verify (`N = 4..16` in DFlash/MTP) and batched
decode (E13), flip from token-major grouped GEMM (which sorts/gathers tokens
into padded expert buckets) to a **weight-major** layout: partition
threadgroups over expert weight tiles, keep the small token batch in registers
/ shared memory, and fuse gate/up + activation + down (or at least skip
expert-local token materialization and padding). Test on Gemma-4 / Qwen3.6
verify shapes first.

**Acceptance:** MoE verify profile drops >5% vs grouped GEMV/TensorOps at
`N = 4..16`, logits/greedy parity exact. **Kill:** sparse expert-hit rate on
256-expert Qwen3.6 causes wasted weight-tile scans or occupancy drops vs
existing token-major dispatch.

### E41 — Shared-memory LUT GEMV for 2–3 bit Qwen experts (FluxBin/ELUTQ, arXiv:2608.15602)

**Source:** *FluxBin* (arXiv:2608.15602, Aug 2026), *QTEA* (arXiv:2609.00224,
Sep 2026), and *ELUTQ* (arXiv:2510.19482, Feb 2026).

**Goal:** evaluate whether precomputing small activation dot-product LUTs in
Metal threadgroup memory (respecting the 32 KB tg_mem cap, e.g. `μ = 4` → 16
entries per group with scales fused in) beats direct nibble/codebook unpack
for Qwen3.6's 3-bit (`IQ3_S`) routed expert decode GEMV.

**Acceptance:** `gemv_iq3s` decode time drops >2% in paired runs with
logits/greedy parity. **Kill:** Metal shared-memory bank conflicts or DRAM
bandwidth ceiling make LUT lookup neutral/slower than direct register unpack.

### E42 — LastKV-Qwen4-Preview (`10L → 1L` shared donor KV + `sliding_1c` adapters)

**Source:** [Zefan-Cai/LastKV](https://github.com/Zefan-Cai/LastKV) and
[`ZefanCai/LastKV-Qwen4-Preview`](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview)
(Apache-2.0, 56.8B total BF16 / 113.6 GB safetensors + `lastkv_alphas.safetensors`,
retrofitted from `Qwen/Qwen4-35B-A3B`).

**Goal:** collapse Qwen4's 10 global QSA KV layers into 1 shared donor layer
(`L27`) using `sliding_1c` (`1C` local own-KV ring per consumer layer + far
donor KV, zero alpha blend) plus the checkpoint's Cross-Head Dual-Q and
`DynQ`/`DynO` (rank 128) adapters. Cuts BF16 global KV from `20.0 → 2.0 KiB/tok`
(-90%), making 256K–1M context and multi-session Qwen4 fit on 32 GB Macs once
paired with E33 (disk-backed BF16 n-gram table) and quantized MoE weights.

**Acceptance:** quantized `LastKV-Qwen4-Preview` runs on 32 GB Mac with exact
logits parity against the HF/vLLM reference on short & long (`>2C`) prompts
and ~10× global KV memory reduction. **Kill:** adapter projection overhead or
`DONOR_AFTER_CONSUMER` (`L31/L35/L39`) complexity outweighs the KV savings on
target single-stream/multi-session workloads.

### E43 — Online-softmax `matmul2d` FlashAttention prefill (BaseRT, arXiv:2607.19438)

**Source:** *BaseRT: Advancing Best-in-Class LLM Inference with Apple M5 Neural
Accelerators* (arXiv:2607.19438; bindings/profiles cloned at
`~/projects/oss-repos/baseRT`).

**Goal:** replace our two-pass `QKᵀ → global S/P scratch → softmax → PV`
TensorOps prefill attention with a single fused `matmul2d` FlashAttention
kernel that keeps an exact online softmax (running row max + LSE) in registers
between `QKᵀ` and `PV`. Eliminates the global `S/P` scratch buffer and removes
E02's 4096-key TensorOps attention cap on Qwen3.6 and Gemma-4.

**Acceptance:** attention prefill time drops and long-context (`N >= 1024`,
`base_pos >= 4096`) stays on the TensorOps path with exact logits/greedy parity
and lower peak scratch RAM. **Kill:** register pressure on M5 forces spills
that make fused `matmul2d` slower than the split QK/softmax/PV path at `N=512`.

### E44 — GQA-packed 2–3 bit SRFT+LUT KV decode (`inkling-1m-mlx`, arXiv:2611.29092)

**Source:** *One Million Tokens in 20GB* (arXiv:2611.29092; MIT Metal kernel
cloned at `~/projects/oss-repos/inkling-1m-mlx/src/kv_lm2_metal.py`).

**Goal:** revisit E38's NO-GO finding (per-query-head INT8/Q4 KV unpack ALU
hurt 5–10% on M5) using GQA-amortized unpack: pack all GQA query heads sharing
one KV head into a single decode workgroup, use a 256-entry `half4` LUT +
Block-8 lazy `exp2` rescaling with orthonormal SRFT rotation and 2–3 bit
Lloyd-Max on the far prefix `[0, N-1024)`, while keeping the local window +
sink in exact FP16/BF16 merged via online LSE.

**Acceptance:** beats FP16 KV decode bandwidth/latency at `T >= 32K` on M5 with
`tools/nll_gate.py` PASS (3-bit target ΔPPL ~0, 2-bit small/bounded) and ≥4×
far-prefix KV memory reduction. **Kill:** GQA-packed LUT still loses to FP16
decode below 32K or fails NLL gate on Qwen3.6/Gemma-4 RoPE keys.

### E45 — CompactGDN factor-cached rollback + wide coding verify (TurboDecode, arXiv:2612.43779)

**Source:** *TurboDecode: Ultra-Wide Speculative Decoding for Hybrid Recurrent
Language Models* (arXiv:2612.43779, Dec 2026).

**Goal:** build on E09 (single pre-verify GDN snapshot + accepted-prefix replay)
by caching the $O(rd)$ post-projection update factors computed during forward
verification so partial-rejection commit updates every matrix entry directly
without replaying full GDN steps. Also evaluate pairing with prompt-lookup /
n-gram drafting for wider coding-edit verification (`K = 8..32`) on Qwen3.6.

**Acceptance:** verify commit/rollback overhead drops measurably on partial
rejections, and wider coding-edit prompts show net wall speedup with exact
greedy parity vs `VEIN_MTP=0`. **Kill:** at `K = 3..4` on M5, E09's accepted-prefix
replay is already sub-millisecond so factor caching adds complexity without
end-to-end gain.

### E46 — Metal Paged Attention + cyclic-reuse MoE slab cache (`DeepInfer-Mac`, arXiv:2610.36564)

**Source:** *DeepInfer-Mac: Running a 750B-Class MoE on a 24 GB Laptop*
(arXiv:2610.36564v3, Dec 2026; cloned at `~/projects/oss-repos/DeepInfer-Mac`).

**Goal:** adopt two Mac-specific memory/serving techniques: (1) **Metal Paged
Attention** sharing immutable prompt KV pages in place across concurrent
sessions (for E16 multi-session serving without contiguous KV duplication), and
(2) **uncached Metal expert slabs with cyclic-reuse eviction** (evicting the
expert whose next layer-cycle hit is furthest away instead of OS page-cache
LRU) if we support >32 GB MoE checkpoints on 24–32 GB Macs.

**Acceptance:** concurrent shared-prefix continuations avoid KV duplication /
swap with exact parity, or >RAM MoE slab hit rate beats OS `mmap` page cache.
**Kill:** page-table indirection regresses single-stream decode >1%.

---

## Reverted / do not repeat without new evidence

- Batched dense GEMV register blocking (4 output rows per activation fetch):
  worth 7% of the step at B=8 and 20% at B=4 in per-pipe device time, but the
  result is only bitwise equal to B=1 under safe math, and the engine compiles
  shaders with MTLMathModeFast (E66). Needs a per-shader math mode or a relaxed
  parity contract first.

- Gemma 48/64-token MoE buckets; 128-feature/256-token TG tiles; 16/32/48/64
  buckets; paired 32-token sub-tiles; stride-72 padding; 64-token MoE descriptor.
- Gemma dense n64 dequant variants (half2 stores, one-block-per-thread, BK=128);
  fused gate_up+gelu; paired epilogue loads (routing drift); clamped hardware
  tanh (logits drift); MoE epilogue vectorization that changed reduction order.
- Qwen IQ3_S SoA repack (decode 3.05→3.18 ms, prefill 93→105 ms); two-K-block
  MoE barriers (neutral); explicit float4 dense Q4 decode rewrite (neutral);
  Qwen GDN shared-memory broadcast / float4 loads (neutral or accuracy drift);
  8-query/6-query attention tiles (register spill).
- DFlash fused draft kernels, pair-loaded Q4 head, hoisted float2 nibble
  conversion, half2 Q4 head, 8-simdgroup head, prompt-injection chunking
  (neutral/slower).
- Qwen MTP draft depth 2/5 slower than 3/4 on tested prompts; 4/8-token
  TensorOps tile neutral.
- DFlash adaptive speculative depth (E27) showed no win above noise over fixed
  depth in paired runs + fixed-depth sweep on short prompts (reverted; revisit
  only under longer / sampled `temp > 0` workloads in E32/E37).
- MoE weight double-buffering hurt N=512 occupancy earlier; dense n64
  double-buffering (E23) also did not beat baseline in paired standalone and
  full Gemma profiles (reverted). Int8 prefill tiles (E25 / E36) remain untested
  and listed above.
- Qwen INT8 GDN recurrent state (E39) failed the E31 NLL gate at per-row
  (delta +0.074 ± 0.022, top-1 75%) and block-16/8/4 (NLL or top-1 failures)
  despite 2.68× cached-state memory reduction and 16/16 greedy parity
  (reverted).
- Gemma decode MoE gate_up+gelu fusion (E12) microbenched slower than unfused
  gate_up + gelu (0.207 vs 0.154 ms/dispatch), so left unfused.
- Gemma dense/MoE tile sweep (E18): dense 64/128-feature tiles, BK=64 variants,
  and MoE 32-feature/8-simdgroup/2-simdgroup variants regressed or were neutral;
  only the 32-feature × 128-token 2-simdgroup dense tile was kept.
- Qwen GQA 16/2 LUT KV decode (E44) was 0.87–0.99× FP16 at T>=8K (ALU-bound
  with R=8); prototype stays in tools/kv_lut_bench.m for Gemma-4-style hd=256
  R=2 promotion.
- Gemma prefill MoE gate/up+GELU fusion (E65) is not a win: +1.2..+1.7% at 128
  tokens and -1.2..+1.4% at 512, normalised by unchanged pipes in the same run
  and inside the 3-4% spread. Its ceiling is structural, since the whole GELU
  dispatch is 1.8% of a 512-token pass, so do not re-add a fused variant
  without a larger ceiling. A wall-clock A/B of the same binaries read -17% and
  was drift.

## Launch template for a worktree session

```text
Worktree: ~/worktrees/vein/<branch> (branch <branch>, base main@<sha>)
Scope files: <files>
Goal: <experiment>
Measurement: <frozen command and paired A/B protocol>
Guardrails: <parity checks, just check-metal, lint, just test, diff check>
GPU safety: flock -x /tmp/vein-gpu.lock around every model/benchmark command;
one model resident.
Deliverable: kept/reverted summary, numbers + noise, guardrails, diff left
uncommitted (no commit/push).
```
