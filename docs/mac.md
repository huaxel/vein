# vein on Mac: fastest inference engine for Apple Silicon

Goal: make vein the fastest local LLM inference engine on Apple Silicon,
measured against llama.cpp (Metal) and MLX on the same machine, models, and
prompts. Dev box: MacBook Air M5 (Mac17,3), 10-core GPU, 32 GB unified memory,
macOS 27.3, Metal 4, ~153 GB/s memory bandwidth.

## Measured baseline (2026-12-28, this M5)

llama.cpp build 13368 (Metal, `-ngl 99`), `llama-bench -p 512 -n 64 -r 2`:

| model | file | pp512 t/s | tg64 t/s | active bytes/token | effective decode GB/s |
|---|---:|---:|---:|---:|---:|
| gemma-4-26B-A4B Q4_0 | 14.6 GB | 990 | 39.8 | 1.7745 GB | 70.6 |
| Qwen3.6-35B-A3B IQ4_XS | 18.2 GB | 824 | 38.1 | 2.5445 GB | 96.9 |

`active bytes/token` is vein's `geom` (active params x bytes/param, including
the output head). Effective decode bandwidth is `active_bytes * t/s`.

## Hardware limits measured on this M5

Metal microbenchmarks (scratch harnesses, not checked in, plus `metal-probe`):

| measurement | value |
|---|---:|
| peak read bandwidth, 8 MiB (cache-resident), grid 1024x256 | **150.7 GB/s** |
| peak read bandwidth, 64 MiB (DRAM), grid 1024x256 | **121.6 GB/s** |
| empty kernel dispatch, 1 threadgroup | 4.6 us |
| empty kernel dispatch, 1024 threadgroups x 256 threads | 15.2 us |
| command buffer commit + wait round trip | **~0.55 ms** |
| GPU clock ramp (fanless M5) | **~100 ms** of load before steady state |

Two consequences that shape every benchmark and design decision:

1. **Warm up before timing.** A 50-dispatch loop on a 6.5 MB tensor measured
   43 GB/s cold and 150 GB/s after ~100 ms of load. Short benchmarks on this
   fanless M5 measure the clock ramp, not the kernel. `metal-probe` now runs
   at least 200 warmup dispatches before timing.
2. **One command buffer per token, wait once.** A commit+wait costs ~0.55 ms;
   llama.cpp's ~2.5 ms fixed per-token cost is largely this plus per-op
   dispatch overhead. The engine must encode the whole token (all layers) into
   one command buffer and wait once for sampling.

## Kernel findings

Q4_0 GEMV on `blk.0.attn_q.weight` (M=4096, K=2816, 6.49 MB), steady state:

| layout / kernel | us/dispatch | GB/s | note |
|---|---:|---:|---|
| GGUF original, 1 lane per 18-byte block | 47.7 | 135.9 | 9 scalar loads per block |
| GGUF original, shared-memory staging | 160 | 40.6 | occupancy/bank cost, rejected |
| **repacked** (d[] then qs[], 2 lanes per block, uint2 loads) | **42.3** | **153.2** | at the 150.7 GB/s ceiling |

Repacking at load time (per row: `d[nb]` f16 padded to 16 B, then `qs[nb*16]`
16-byte blocks) is the layout the engine will use. It costs one pass over the
weights at load (~0.3 s for 14 GB at 120 GB/s) and can be cached on disk.

## Why llama.cpp leaves headroom

gemma-4-26B-A4B Q4_0 decode runs at 70.6 GB/s effective against a 121-150 GB/s
ceiling. The gap is structural:

- 30 layers x 8 routed experts = 240 small GEMVs per token (each expert is
  4 MB), each with its own dispatch and poor tail utilization.
- Per-token fixed cost (~2.5 ms of a 25 ms token) from command-buffer waits
  and per-op encoding.
- Dense projections and attention are separate dispatches reading/writing
  intermediate buffers.

## Architecture

- **Host: Blood** (`metal.blood`, `metal_probe.blood`, engine files). Blood
  already owns GGUF parsing, the Qwen4/Gemma4 tokenizers, chat templates, and
  samplers;
  it compiles natively on macOS arm64.
- **Metal host shim: `mac/metal_ctx.m`** (C ABI, ObjC/ARC). Device, queue,
  shared-storage buffers, zero-copy mmap of GGUF files, runtime MSL
  compilation (`newLibraryWithSource`, no offline Metal toolchain needed),
  compute pipelines, batched command encoding, threadgroup memory, load-time
  repacking.
- **Shaders: `shaders/mac/*.metal`** compiled at runtime (cached to disk later).
- **Weights**: mmap the GGUF, repack quantized tensors at load into aligned
  kernel layouts (per-row scale arrays + 16-byte quant blocks).
- **Token loop**: one command buffer per token, all layers encoded, one wait
  for logits; sampling on GPU or CPU from the shared buffer.
- **MoE**: fused expert dispatch (all top-k experts for a layer in one grid,
  grouped by expert) so a token pays one dispatch per layer, not 8.

## Prefill (M3)

The M5's `simdgroup_matrix<half,8,8>` runs at the FP32 rate: a microbenchmark
that stores every accumulator measures **~3.7 TFLOPS** (not the 112 TFLOPS a
dead-code-eliminated probe reports). Metal 4 TensorOps
(`mpp::tensor_ops::matmul2d`, the Neural Accelerator) reaches **~10 TFLOPS**
for the same fp16 Q4_0 GEMM, 3x faster, and is what llama.cpp's
`mul_mm_tensor.metal` uses. The prefill path is built on it:

- **Dense GEMM**: `gemm_tensor_q4_0` (32-token tile for N <= 32) and
  `gemm_tensor_q4_0_n64` (128-token x 64-feature x BK=64 tile with padded
  shared stride 72 for N > 32) dequantize Q4_0 tiles into threadgroup memory
  and run Metal 4 TensorOps matmuls. The 128-token tile doubles weight reuse
  per load vs the 64-token tile; activations are converted to half by
  producer kernels (norm epilogues, gelu, attention).
- **MoE**: router top-8 -> GPU counting sort (`moe_group`) -> split tile list
  (`moe_tiles`, 16-token tiles for experts with <=16 tokens and 32-token
  tiles for the rest) -> grouped TensorOps gate_up/down
  (`moe_gu_grouped_tensor16`/`moe_gu_grouped_tensor`,
  `moe_down_grouped_tensor16`/`moe_down_grouped_tensor`) reading each expert's
  weights once per tile. Each kernel batches two K blocks per threadgroup
  barrier with two threads per weight row dequantizing in parallel. The down
  output is stored in sorted order and the
  combine kernel reads it through an inverse map, avoiding a scatter pass.
  `moe_gelu_mul_batch` writes only the f16 activation consumed by the grouped
  down kernels and uses `float4`/`half4` vector loads when `n_ff_exp` is
  divisible by 4. `rms_norm_epilogue_moe_fused_batch` fuses the MoE combine,
  post-FFN norm, layer residual, and next-layer norm into one prefill dispatch,
  keeping the three-stage normalization order. `rms_norm_epilogue3_batch`
  writes `xn2` directly as half, so `moe_gather_x_half` copies half-to-half
  with 16-byte `uint4` loads. Quiet paired profile total falls about 1.15%
  normalized by the unchanged dense reference; logits stay bit-identical at
  N=32 and N=512.
- **Router**: `rms_norm_epilogue3_batch` also writes the normalized half
  router activation in the same pass as the FFN norms; router weights are
  converted once at load to f16 (`router_w_h`, reused by decode and prefill)
  and a TensorOps half GEMM (`gemm_tensor_half` / `gemm_tensor_half_n64` with
  `half4` loads and BK=64) produces all 128 expert logits.
- **QKV post**: one 1024-thread threadgroup per token with one simdgroup per
  head (no threadgroup barriers); norm + Q/K norm + weightless V norm + RoPE +
  KV/qh store. Head vectors are loaded with `float4`, KV/qh are written with
  `half4`, and RoPE cos/sin tables (`rope_table_batch`) are computed once per
  layer per token instead of recomputing `pow`/`cos`/`sin` per head.
- **Attention**: TensorOps 3-kernel attention (`attn_qk_tensor` 32x32 tiles,
  `attn_softmax` causal row softmax, `attn_pv_tensor` 32x64 tiles) with an
  f16 KV cache (like llama.cpp). Wider bit-exact QK tiles (`attn_qk_tensor64`
  / `attn_qk_tensor128`) speed up the first chunk. For later chunks
  (`base_pos > 0`, N > 1024) fused online-softmax kernels (`g4_attn_flash`
  for hd=256, `g4_attn_flash512` for hd=512) run QK^T and PV on matmul2d with
  in-threadgroup softmax and causal/sliding-window masks, replacing the
  scalar-tiled fallback: at N=2048 attention is ~6x faster and the prefill
  profile total drops 34%. The first chunk keeps the exact 3-kernel path
  because half-P rounding flips Gemma-4 MoE routes. Logits are exact at
  N=32..1024 and top-1 matches at N=2048.
- **Dequant**: one thread per weight row loads each Q4_0 block once (16-bit
  loads, no duplicate pair of threads) and stages low/high nibbles with
  `half2` stores. Dense n64 and grouped MoE dequant use this layout; exact
  against the previous float dequant on 32/100/128/512/1025-token logits.
- **MoE output**: the down projection writes half precision; the combine
  kernel reads it through the inverse map, halving that traffic.
- **Q4_0 output head**: the tied Q8_0 embedding/head is converted to Q4_0
  once at load with per-block adaptive scaling (`q8_to_q4`), cutting the head
  read from 785 MB to 415 MB per token. This is the same tradeoff as
  llama.cpp's `--output-tensor-type q4_0`; top-1 matches llama.cpp, top-10
  overlap is 9-10/10, mean logit diff ~0.55 (Q8 head ~0.54).

Steady-state prefill on gemma-4-26B-A4B Q4_0 (warm GPU clock,
`vein gemma4 prefill-bench MODEL IDS.u32 shader 0 2`):

| batch | vein ms | vein t/s | llama.cpp ms | llama.cpp t/s | ratio |
|---:|---:|---:|---:|---:|---:|
| 32 | 75.9 | 421.6 | 110.7 | 289.1 | **1.46x faster** |
| 128 | 154.2 | 830.3 | 175.2 | 730.6 | **1.14x faster** |
| 512 | 463.4 | 1105.0 | 488.7 | 1047.7 | **1.05x faster** |

Follow-up prefill climb: paired profile total 478.1 -> 460.9 ms (about
+3.7% kernel-sum tps) with logits bit-identical at N=32/100/128/512; quiet
wall ABBA median 1098.2 -> 1117.8 tps (+1.78%), with host-contended runs
ranging 975-1068 tps. Details and reverted trials are in
[`docs/hillclimb-mac.md`](hillclimb-mac.md). The launch-ready backlog of
remaining Mac experiments is in
[`docs/mac-experiments.md`](mac-experiments.md).

A later paired ABBA run (E01, 2026-12-31) compared `60ed4eb` against
`6640487` for Qwen and Gemma-4, but the host was contended (load average
3.3-14.9) so absolute numbers were degraded and deltas were within noise; the
summary table above is unchanged. Details, commands, and the NLL parity gate
(PASS) are in [`docs/hillclimb-mac.md`](hillclimb-mac.md) Climb 5.

Decode with the Q4_0 head (fanless M5 clock varies with heat; run in a cool
window): **20.5 ms/token (48.7 t/s, GPU 19.7 ms / 50.7 t/s)** vs llama.cpp
24.1 ms/token (41.5 t/s), ~1.17x faster. The decode epilogue fuses dense
`ffn_post_norm_1`, MoE combine + `ffn_post_norm_2`, and `rms_norm_epilogue2`
into one kernel (`rms_norm_epilogue_moe_fused`), removing 60 dispatches per
token with bit-identical logits at N=32/512; paired epilogue profile time
dropped from ~0.68 to ~0.52 ms.

**MLX / oMLX comparison (Gemma-4-26B-A4B, 4-bit)** — same M5 window:

| engine | quant / size | decode t/s | pp512 t/s |
|---|---|---:|---:|
| **vein** | GGUF Q4_0, 14.6 GB | **48.7** | 1105 |
| oMLX | MLX 4-bit g64, 15.3 GB | 48.4 | 1051 avg (1167 warmed) |
| mlx-lm | MLX 4-bit g64, 15.3 GB | 47.1 | 1040 |
| llama.cpp | GGUF Q4_0, 14.6 GB | 41.6 | 961 |

Correctness vs llama.cpp on the same 32-token prompt: top-1 matches, top-10
9/10, mean abs logit diff 0.55 (Q8 head: 10/10, 0.54). Per-layer outputs match
llama.cpp to ~1e-3 at layer 0. Top-1 matches for batch sizes 6, 32, 48, 64,
96, 100, 104, 128, 512. Greedy generation matches the Q8-head output.

Remaining prefill gap at large batch: dense GEMM runs at ~9.8 TFLOPS
(standalone 64x64x32 tile peaks at ~10.3) and MoE at ~9 TFLOPS (16/32
padded tiles). Tested 48/64-token MoE buckets: the larger tiles' higher
accumulator register pressure lowers DRAM bandwidth and the extra dispatches
add overhead, so the 16/32 split stays fastest. At batch 32 the MoE weight
read is the floor and vein is at it. Dequant now reads each Q4_0 block once
per row with `half2` stores (see above). Closing the remaining gap vs oMLX
warmed needs a repacked MoE layout with 16-byte vector loads (~127 GB/s vs
~92 GB/s on the GGUF layout) or a NAX-style register-fragment loader.

## DFlash speculative decode (M4)

`dflash.blood` + `shaders/mac/dflash.metal` implement the 430M Q8_0
block-diffusion draft model for gemma-4-26B-A4B and greedy speculative
decoding against the target engine:

- **Draft model**: 5 layers (n_embd 2816, n_ff 5632, 32/8 heads, hd 128, NEOX
  RoPE base 1e6), SiLU FFN, per-head Q/K RMSNorm, non-causal block attention
  over `[context, id_last, MASK * (n_draft)]`. Weights are Q8_0; draft
  layers use batched Q8_0 GEMV (`d4_q8_batch4/8/16`), the head reuses the
  target Q4_0 head through a batched Q4_0 GEMV (`d4_q4_batch*`), and the f16
  KV cache holds the injected context K/V.
- **Encoder/injection**: `fc` (16896 -> 2816) + `enc.output_norm` fuse the
  target's layer-input features from tap layers [2, 7, 12, 18, 23, 28];
  `d4_inject` computes each layer's K/V and writes them at the token
  positions. Target features come from `g4_batch` (`tap_copy` at the start of
  each tapped layer).
- **Verification**: `g4_batch` runs `[id_last, drafts...]` at `pos0` with
  context attention (`attention_batch_tiled`), stores all-row logits
  (`gemm_tensor_q4_0` / batched GEMV on the Q4_0 head) and GPU argmax
  (`argmax_rows`). Draft count is configurable (`n_draft`, default 3). Accepted drafts plus the target bonus token are
  committed; target features of the verified batch are injected into the
  draft KV for the next round.
- **Small-batch target path**: for N <= 16 the batched verify path replaces
  the 32-token TensorOps tiles with weight-reusing GEMV kernels
  (`gemv_q4_0_batch4/8/16`, `router_gemv_batch*`, `moe_gu_grouped_gemv`,
  `moe_down_grouped_gemv`). The grouped MoE GEMV packs up to 4 output rows per
  simdgroup to keep lanes busy when K is small (e.g. down K=704, 22 blocks).
- **Long-prompt prefill**: `g4_batch` uses the 64-token dense GEMM tile
  (`gemm_tensor_q4_0_n64`) for N > 32, matching `g4_prefill`. On a 511-token
  DFlash spec prompt this cut the profile total from 532 ms to 521 ms (~2%)
  with identical greedy output; the router half GEMM stayed on the 32-token
  tile because the 64-token half kernel was slightly slower at N=512.
- **Adaptive fallback**: the loop switches to plain `g4_forward` decode
  (reusing the same target KV cache) once observed acceptance shows
  speculation is not paying: after 3 rounds if fewer than one draft per round
  was accepted, or after 4 rounds below 1.5 per round. Target features for
  accepted drafts plus the bonus token are injected inside the next draft
  command buffer instead of a separate commit, and only `acc + 1` rows are
  injected. On low-acceptance prompts this cuts rounds from 8 to 3-5 and
  raises throughput from 40.7 to 46.3 t/s (fr) and 42.6 to 46.2 t/s (hc2),
  with identical greedy output; count stays neutral near 59 t/s.
- **Sampled DFlash**: for `temperature > 0` the draft logits rows are turned
  into normalized top-k/top-p/min-p/temperature distributions on the CPU and
  draft tokens are drawn from them; target verification applies speculative
  rejection sampling (`min(1, p/q)`, residual `max(0, p-q)` on rejection, or
  target row `a` after all drafts accepted). Streaming and non-streaming
  server requests share this loop. `VEIN_MTP_STATS=1` logs rounds/proposed/
  accepted on sampled and greedy server requests.
- **Attention tail fix**: the TensorOps QK/PV attention kernels now use a
  32-padded S/P layout (`N_pad`) and QK/PV strides, so prefill lengths that
  are not multiples of 32 are correct (previously N=20/31 produced NaNs).

- **Draft head/argmax trim**: the draft head and argmax skip row 0 (never
  consumed by the host), `d4_q4_batch3` handles `n_draft <= 3`, an 8-token
  direct-fragment TensorOps head handles `n_draft=4..8`, and draft argmax
  uses 1024 threads. Paired ABBA at `n=48` cut `draft_ms` by 7.4% (count
  `n_draft=3`) and 8.5% (fr `n_draft=3`), ~2% at `n_draft=7`; total spec
  -1.17% on count. Greedy/spec-chat output unchanged.

Sampled DFlash on the 21-token chat prompt "Count from one to twenty in
words." (temperature 0.8, seed 42, 41 generated tokens before stop, warmed
resident server): 0.82 s vs 0.98-1.01 s plain sampled decode (~16-18%
faster); 14 rounds, 42 proposed, 27 accepted (64%); same-seed outputs are
deterministic, streaming SSE deltas concatenate to the non-stream response
exactly, and a `top_k=1` sampled request matches greedy DFlash output
token-for-token. Greedy speculative generation matches the decode path
exactly across test prompts (including after the decode fallback). Measured
on the same M5 with the 21-token Gemma chat prompt for "The capital of France
is" (32 generated tokens):

| | ms/token | t/s | notes |
|---|---:|---:|---|
| decode | 22.1 | 45.2 | `g4_forward` |
| **spec (n_draft=3)** | **19.4** | **51.4** | 13 rounds, 21/39 drafts accepted |
| llama.cpp DFlash (n_max=3) | 20.1 | 49.8 | same prompt, greedy |

Breakdown per verification round (N=4): target verify ~39 ms (dense+head
13.6 ms, grouped MoE ~22.9 ms, attention/norm/router ~2.5 ms), draft ~7.9 ms,
injection ~0.9 ms. Verification reads each used expert once, so its bandwidth
scales with the number of drafted tokens; n_draft=3 is the sweet spot for
this model (longer blocks read many more experts). Sequential `g4_forward`
remains the fast path when draft acceptance is low (the adaptive fallback
hits it on rambling prompts).

## Qwen3.6-35B-A3B decode (M4)

`qwen.blood` + `shaders/mac/qwen.metal` implement the 40-layer hybrid
qwen35moe trunk for the local `Qwen3.6-35B-A3B-UD-IQ4_XS` GGUF:

- **Trunk**: 30 Gated Delta Net layers (conv1d state + 32-head delta-rule
  recurrence, L2-normalized q/k, sigmoid beta, softplus*ssm_a decay, gated
  RMSNorm output) and 10 full-attention layers (GQA 16/2, head_dim 256,
  Q+K RMSNorm, partial IMROPE on 64 dims, per-head sigmoid Q-gate). Inputs use
  RMSNorm and post-attention norm before the MoE FFN.
- **FFN**: 256-expert top-8 softmax router + shared expert with its own
  sigmoid gate; routed experts in IQ3_S (gate/up), IQ4_XS and Q6_K (down) at
  their original GGUF block layouts, shared expert and dense projections in
  Q8_0/Q4_0. Experts use the same `(rows, K, expert_id)` slot GEMV interface.
- **Kernels**: dedicated IQ3_S / IQ4_XS / Q6_K dequant-dot GEMVs specialized
  for K=2048/512 block counts (4/16 lanes per 256-weight block); the K=512
  IQ4_XS down projection loads qs with `uint2` and activations with `float4`;
  vectorized Q4 GEMV over the repacked dense/head rows; half4 router GEMV
  over the half router weights; dual alpha/beta projection; fused
  shared-expert gate + FFN residual kernel; parallel 256-thread router
  softmax/top-8; GDN recurrence kernel keeping the 128x128 state per head
  coalesced; full-attention decode with online softmax.
- **Weight conversion at load**: dense Q8_0 weights are converted once to
  Q4_0 (2-pass least-squares block scale) and the Q6_K output head to Q4_0
  (also 2-pass least squares), cutting token weight traffic from ~2.54 GB to
  ~1.61 GB; dense/head rows are stored with 16-byte q blocks followed by
  their half scales so decode loads `uint4` weight blocks contiguously. `VEIN_Q4` selects dense Q4 groups by bitmask (default 31 = all;
  `0` keeps dense Q8_0) and `VEIN_HEAD=q8` selects a Q8_0 head (default Q4_0
  head).
- **Batched prefill** (chunks of up to 2048 tokens, capped by `max_ctx`; triggered by `qwen logits` and
  `gen`, and `prefill-bench` / `prefill-profile`):
  - **Dense Q4 GEMM**: Metal 4 TensorOps tile 64 features x 128 tokens x K=32,
    dequantizing Q4_0 blocks into shared half with `uint4` loads and `half2`
    stores. Both 64-thread halves of the 128-thread group dequantize two K
    blocks per barrier into a doubled shared tile, and the TensorOps op runs
    twice before the next barrier (dense kernel 141-143 ms -> 137-138 ms per
    512-token prefill). Dense weights are read once per 128 tokens.
  - **GDN recurrence**: one 512-thread threadgroup per head; each thread owns
    32 elements of its value column of the 128x128 state (kept in registers
    across the whole chunk), with 4-lane simdgroup reductions for the delta
    and output dots. Conv1d runs across the chunk in one pass. State is
    stored in f16 (accumulated in f32), halving decode state traffic; MTP
    verification snapshots/restores f16 state via `q_copy_half`.
  - **Grouped MoE**: GPU counting sort (`hist` / `prefix scan` / `scatter`)
    builds up to 32-token expert tasks; experts with <=16 routed tokens are
    listed first and dispatched to the NT=16 TensorOps kernel, larger tasks to
    NT=32, so each expert's weights are still dequantized once per task while
    small expert tasks do not pay the 32-token tile cost. Task-tiled kernels
    dequantize IQ3_S / IQ4_XS / Q6_K blocks into shared half and compute
    gate/up/down on sorted slot rows. Gate/up input is gathered to sorted
    slot order once; an inverse `q_pos` map combines outputs without a scatter
    pass. SwiGLU and down output are consumed in sorted order. IQ3_S/IQ4_XS/Q6_K
    block headers and scales are hoisted out of the per-value loop, IQ3_S
    quant bytes are loaded as ushort pairs, and IQ3_S/IQ4_XS dequant writes
    use half2 math and stores (MoE kernels ~5 ms faster per 512-token
    prefill; N=32 top-1/top-10 unchanged, MAE ~0.001 vs float dequant).
    MoE down outputs are stored as half partials and combined in float, halving
    the combine kernel's read traffic (12 ms -> 6 ms). IQ4_XS quant bytes are
    loaded as four `uint` words per block instead of 16 byte loads (~1.4-1.7 ms
    per 512-token prefill). Routed IQ4_XS expert rows are repacked at load into
    aligned quant and scale blocks (exact quant values and scales preserved);
    decode GEMVs and grouped prefill kernels read the aligned layout with
    `uint4` loads (~1.7-2.5 ms less per 512-token prefill, decode neutral).
    IQ3_S expert repacking was tried and reverted because the loss of block
    locality slowed both decode and prefill.
  - **Router**: F32 router weights converted once to half at load and run with
    a device-weight TensorOps GEMM; router selection runs one threadgroup per
    token. Alpha/beta F32 projections use a batched F32 GEMM.
  - **Fused half outputs**: layer norms, the post-attention residual+norm,
    GDN norm/gate, batched attention, SwiGLU, and the shared-expert SwiGLU
    write their half-precision consumer buffers directly, removing separate
    f32-to-half passes and dispatches. `q_rmsnorm_add_batch_h` fuses the
    residual add into the post-attention RMSNorm; `q_rmsnorm_batch_h` writes
    both f32 and half attention-norm views in one pass.
  - **Full attention**: batched Q/K norm+RoPE, KV store and online-softmax
    attention over an f16 KV cache for all 512 tokens (same f16 KV for the
    MTP layer). KV memory halved vs f32; vectorized half4 loads. For prompts
    of 64 tokens or more a TensorOps path (`q_attn_qk_tensor` 32x32 tiles,
    `q_attn_softmax` causal row softmax, `q_attn_pv_tensor` 32x64 tiles,
    `q_attn_gate_half`) replaces the 4-query scalar kernel, cutting attention
    from about 15.6 to 6.6 ms per 512-token prefill. It is used only when
    `base_pos == 0`, `t >= 64`, and the 32-padded token count fits `max_ctx`;
    later prefill chunks, cached-prefix suffixes, and unaligned short contexts
    keep the base-position-aware 4-query path. The TensorOps attention uses half precision for P, so N=512
    top-1 is unchanged while top-10 order can differ slightly (maxdiff 0.38);
    N=32 logits stay bit-identical. 512-token prefill is estimated at
    ~502-504 ms (~1015-1020 t/s) from paired kernel deltas; a clean wall
    measurement was blocked by host contention. Random-512 prefill vs
    sequential agrees on top-1 with 10/10 top-10 overlap and MAE 0.060;
    17/32/100-token chunks also agree on top-1 with 10/10 top-10 overlap;
    greedy and MTP chat output unchanged.
  - **Online-softmax FlashAttention**: `q_attn_flash` replaces the 3-kernel
    path for `head_dim == 256` (`t >= 64`, `ceil32(base_pos+t) <= max_ctx`):
    one threadgroup per 32 queries runs `matmul2d` QK^T and PV with an
    in-shared-memory online softmax and fused sigmoid gate, so no global S/P
    scratch is materialized (384 MiB -> 96 KiB) and >4096-key chunks stay on
    the fused path. At N=5120 attention drops 1194 -> 601 ms (profile total
    -9.6%); N=32 logits are exact and layer-3 attention output matches the
    baseline within run-to-run atomic-scatter noise.
  - **Small-batch skinny QMM**: for `t <= 16` (MTP verify), dense Q4 and
    router-half projections use `q_gemm_q4_skinny` / `q_gemm_half_skinny`
    (32 output columns per threadgroup, 4 simdgroups splitting K and reducing
    partial tiles in threadgroup memory). N=4 verify profile median dropped
    from 71.5 to 55.9 ms (`gemm_q4_16` 26.6 -> 17.4 ms); MTP verify minimum
    691 -> 640 ms. MoE skinny tiles, a t8 task path, and a skinny head were
    tried and reverted (slower or occupancy regression).
  - **Fallback**: `VEIN_Q4 != 31` (or `VEIN_PREFILL=0`) takes the sequential
    decode loop for prefill, useful for debugging and exact dense-Q8 runs.
- **MTP speculative decode (greedy)**: the local GGUF's `blk.40` nextn block
  (full-attention layer + MoE + `nextn.eh_proj/enorm/hnorm/shared_head_norm`)
  is loaded alongside the 40-layer trunk. MTP dense weights stay Q8_0 for the
  draft layer, BF16 router and shared-gate weights are converted to F32 at
  load, routed experts use Q3_K (gate/up) and Q4_K (down) GEMVs, and the
  draft head uses the Q4_0 head. Draft KV is filled from `[enorm(embed),
  hnorm(h_prev)]` -> `eh_proj` -> K/V projections; drafts chain on the GPU
  (one command buffer for all `k` draft tokens, Q4 head argmax writes the next
  draft id). Target verification runs a 4-token batch through the prefill
  path (smallest TensorOps dense tile + scalar decode MoE GEMVs for small
  batches). GDN/conv state is double-buffered: verify writes candidate state to
  the snap buffers, full acceptance swaps buffer handles with zero copy, and
  partial rejection replays only the accepted prefix from the untouched
  pre-verify state then swaps (no snapshot/restore copy). E45 paired MTP wall
  time improved ~5.8% on qfuse_32 gen (64 tokens) and ~4.5% on chat, with
  identical acceptance counts. It also syncs accepted
  prefix MTP KV entries. For `temperature > 0` the same MTP layer proposes
  sampled drafts: each draft logits row is turned into a normalized
  top-k/top-p/min-p/temperature distribution on the CPU (`lbs.probs_raw_ws`),
  a draft is drawn from it, and target verification accepts each draft with
  min(1, p/q), sampling the replacement from residual max(0, p-q) on
  rejection (or from the target row after all drafts are accepted). The
  sampled loop is identical in streaming and non-streaming responses.
  `VEIN_MTP=0` disables speculation,
  `VEIN_MTP_DRAFT=N` sets drafts per round (default 3, max 6),
  `VEIN_MTP_STATS=1` appends per-round acceptance/timing stats. Requires
  `VEIN_Q4=31` (default).
- **End-to-end text/chat CLI**: `qwen text MODEL PROMPT_FILE N [shader]
  [max_ctx]` tokenizes a raw prompt with the existing Blood Qwen4 BPE
  tokenizer, runs the MTP/decode loop until EOS (`<|im_end|>`) or `N` tokens,
  and detokenizes the result. `qwen chat MODEL REQUEST.json N [shader]
  [max_ctx]` renders OpenAI-style `messages` with the existing Qwen4 chat
  template (`chat_qwen4_json`) before the same tokenize/generate/detokenize
  path; only generated tokens are printed, and EOS is not included.
- **Local OpenAI-compatible server**: `qwen serve MODEL [port=8080]
  [max_ctx=1024] [shader]` loads the tokenizer and engine once and serves
  loopback HTTP: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`
  (and `/chat/completions`), and `POST /completion` / `/v1/completions` /
  `/v1/completion`. Completion routes return JSON by default and, with
  `"stream": true`, SSE chunks with `choices[0].text` followed by a final
  `finish_reason: "stop"` chunk and `[DONE]`; stop sequences use the same
  holdback/trimming as chat streaming. Chat requests render the Qwen4 template (OpenAI `messages`
  with `add_generation_prompt` defaulting to true), use `n_predict`,
  `max_tokens`, or `max_completion_tokens` capped at 512, honor `stop`
  sequences, report `finish_reason` (`stop` or `length`), run greedy MTP/decode, and return JSON with usage
  token counts and the full llama.cpp `timings` object (seven fields, see
  [Server API matrix](server-api.md#usage-and-timings)) on both servers' chat and
  completion routes, JSON and the final streaming chunk.
  `stream: true` switches chat completions to SSE
  (`text/event-stream`, role delta, per-token content deltas, finish chunk,
  `[DONE]`); delta bytes are buffered until valid UTF-8, and concatenated
  deltas match the non-streaming content exactly. `stop` (string or list) trims
  output at the earliest match in both streaming and non-streaming routes.
  Requests with `tools` parse
  `<tool_call>` blocks into OpenAI `tool_calls` with
  `finish_reason: "tool_calls"`; streaming holds back `<tool_call>` markers
  and emits complete `tool_calls` deltas plus a usage-bearing final chunk.
  **Sampling**: requests with `temperature > 0` use the existing llama.cpp-
  compatible CPU sampler chain (top-k default 40, top-p default 0.95, min-p
  default 0, temperature, MT19937 dist; override with `top_k`, `top_p`,
  `min_p`, `seed` default `0xBEEF`) and probabilistic MTP speculation. Same
  seed is deterministic; temperature 0 / omitted keeps the GPU-argmax greedy
  + MTP fast path. Sampling applies to `/v1/chat/completions` (streaming and
  non-streaming) and completion routes. The Qwen server snapshots the last
  prompt's GDN/conv state, full-attention KV prefix rows, prompt hidden states,
  and logits (up to 4,096 prompt tokens). The normal Gemma4 server (without a
  DFlash draft) snapshots the last prompt's KV prefix rows and logits (also up
  to 4,096 prompt tokens). On either server, a request whose tokenized prompt
  starts with that cached prompt restores the snapshot and prefills only the
  suffix; an exact prompt match skips prefill. Other prompts reset GDN/conv
  state (Qwen) before prompt prefill and overwrite KV entries. Handles one
  connection at a time. Malformed HTTP/JSON, empty prompts, and prompts over
  `max_ctx` return HTTP 400 with `{"error": ...}`; engine/GPU failures return
  500 with the failing step logged; unknown paths return 404, and known paths
  called with the wrong method return 405 with an `Allow` header. Oversized or
  malformed requests are rejected by the bounded HTTP parser before reaching
  the model. Streaming requests are validated before SSE
  headers are sent, and a failure after headers emits an SSE error event
  followed by `[DONE]`. Gemma4 chat SSE also holds back stop-sequence bytes and
  trims at the earliest match on both the normal and DFlash servers. The Gemma4
  `serve` server (with or without a DFlash draft) follows the same error
  contract. Both servers enforce loopback
  `Host` (`127.0.0.1`/`localhost`/`[::1]`), reject non-loopback browser
  `Origin`s, require an exact `Content-Type: application/json` media type on
  POSTs, and answer loopback CORS/preflight requests. The exact rules are
  canonical in
  [`docs/server-api.md`](server-api.md#loopback-and-cors-policy); the matrix
  there also covers Linux ROCm and Gemma4.
  JSON and SSE API responses include `Cache-Control: no-store`, and a printable
  `X-Request-Id` request header up to 128 bytes is echoed as `X-Request-Id`
  on JSON and SSE headers (invalid/control values are omitted). `GET /health`, `GET /v1/models`, and
  `GET /props` also support `HEAD` with headers only and matching
  `Content-Length`. `/v1/models` entries include stable `created` and
  `owned_by` fields. Both Mac servers expose llama.cpp-compatible `GET /props`
  (runtime `n_ctx`, `total_slots: 1`, and the model chat template verbatim),
  `GET /slots` (`[]`), and `POST /tokenize`
  (`{"content":"...","add_special":true,"parse_special":true}` ->
  `{"tokens":[...]}`); the two booleans default to true, empty content returns
  `{"tokens":[]}`, and missing/non-string content or malformed JSON returns a
  structured 400 error.
- **Constrained decoding on `qwen serve` and `gemma4 serve`**: chat,
  completion, and Anthropic `/v1/messages` requests accept `response_format`
  (`json_object` or `json_schema`), request-level GBNF `grammar`, and
  Anthropic `output_config.format`. The shared pure-Blood grammar engine
  (`libs/grammar`) compiles against a tokenizer vocabulary CSR cached for the
  server lifetime, and the server masks shared-storage logits before each
  greedy or sampled step. Constrained requests take a plain autoregressive path
  (no Qwen MTP or Gemma4 DFlash speculation) so grammar state stays exact;
  unconstrained requests keep the existing fast paths. Qwen defers the
  constraint until `</think>` when thinking is open; Gemma4 defers until
  `<channel|>` when `enable_thinking` is set. Invalid/unsupported JSON Schema
  keywords or malformed GBNF return HTTP 400. The normal and DFlash Gemma4
  servers both route constrained requests through the same non-speculative
  path.
- **Anthropic Messages API on `qwen serve` and `gemma4 serve`**: `POST /v1/messages` translates
  Anthropic `system`, `messages`, text/thinking/tool_use/tool_result blocks,
  `tools` with `input_schema`, `thinking`/`output_config.effort`, sampling
  fields, and `stream` into the same Qwen4 request path, then returns
  Anthropic `message` content blocks (`thinking`, `text`, `tool_use`) with
  `stop_reason` (`end_turn`, `max_tokens`, `tool_use`, `stop_sequence` from
  `stop_sequences`). On `qwen serve`, `stream: true` emits the Anthropic SSE
  event sequence incrementally as tokens arrive, holding back `<tool_call>`
  blocks until they parse into `tool_use` blocks; `gemma4 serve` (normal and
  DFlash speculative) also streams incrementally, splits
  `<|channel>thought` reasoning into `thinking` blocks, and parses Gemma4
  `<|tool_call>call:name{...}<tool_call|>` blocks into `tool_use`. `POST /v1/messages/count_tokens` returns `{"input_tokens":N}` on
  both servers. Requests validate `tool_choice` shapes (`auto`, `any`, `tool`
  with a name, `none`) and required `tool_use`/`tool_result` fields. Errors on
  `/v1/messages*` use the Anthropic error envelope.
- **Anthropic `/v1/messages` examples** (both `qwen serve` and `gemma4 serve`):

```sh
# Text response
curl -s -X POST http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6-35b-a3b","max_tokens":32,"messages":[{"role":"user","content":"Say hello"}]}'

# Tool use
curl -s -X POST http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6-35b-a3b","max_tokens":64,"messages":[{"role":"user","content":"Weather in Paris?"}],"tools":[{"name":"weather","description":"Get weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]}'

# Streaming SSE (message_start, content_block_start/delta/stop,
# message_delta, message_stop)
curl -N -s -X POST http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6-35b-a3b","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"Count to three"}]}'

# Token counting
curl -s -X POST http://127.0.0.1:8080/v1/messages/count_tokens \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6-35b-a3b","messages":[{"role":"user","content":"Hello"}]}'
# {"input_tokens":...}
```

  Qwen and Gemma4 streaming are both incremental; Gemma4 splits its thought
  channel into `thinking` blocks and holds back tool-call blocks until finish.
  Non-streaming responses use content blocks
  (`thinking`, `text`, `tool_use`), `stop_reason` (`end_turn`, `max_tokens`,
  `tool_use`, `stop_sequence`), and the matched `stop_sequence` when stopped.
  Errors use `{"type":"error","error":{"type":"...","message":"..."}}`; Mac
  OpenAI/completion errors use `{"error":"..."}`. See
  [`docs/server-api.md`](server-api.md) for the full endpoint matrix and status
  codes.
- **CLI**: `vein qwen logits MODEL IDS OUT`, `gen MODEL IDS N`,
  `text MODEL PROMPT_FILE N`, `chat MODEL REQUEST.json N`, `bench MODEL
  [reps]`, `profile MODEL`, `debug MODEL IDS OUTDIR LAYER`,
  `prefill-bench MODEL IDS [reps] [shader] [max_ctx]`,
  `prefill-profile MODEL IDS [shader] [max_ctx]`. `max_ctx` defaults to 512;
  pass a larger value when generating after a 512-token prompt (e.g. `1024`).

Measured on the same M5, Qwen3.6-35B-A3B UD-IQ4_XS (llama.cpp build 13368
re-measured in the same window with `llama-bench -p 512 -n 64 -r 2`:
tg64 41.95 ± 0.03 t/s, pp512 877.74 ± 3.67 t/s):

| | ms | t/s | note |
|---|---:|---:|---|
| **vein decode (default)** | **17.5/token** | **57.2** | repacked Q4 dense/head + half router + f16 GDN + vectorized IQ4_XS; 1.36x llama.cpp |
| llama.cpp tg64 | 23.8/token | 42.0 | same window |
| vein decode (`VEIN_HEAD=q8`) | 19.5/token | 51.2 | Q4 dense + Q8 head |
| vein decode (`VEIN_Q4=0`) | 23.0/token | 43.4 | dense Q8_0 + Q8 head |
| **vein prefill 512 (random prompt)** | **512-543** | **940-1000** | quiet-host range after dense double-K + 4-query attention + half2 MoE dequant + half MoE down partials + IQ4_XS word loads (paired vectorized run 513.6 ms / 996.9 t/s vs 516.1 ms / 992.1 t/s; quiet run 511.9 ms / 1000.2 t/s; dense 137 ms vs 141 ms; attention 15.5 ms vs 19.5 ms; combine 6 ms vs 12 ms); host-loaded runs 915-950 t/s |
| vein prefill 512 (tiled prompt) | 513.5 | 997.0 | 3 reps; more skewed expert mix |
| llama.cpp pp512 | 583.3 | 877.7 | same window |

Prefill kernel breakdown for the random 512-token prompt (profile): dense Q4
137 ms, MoE IQ3_S 166 ms (94 ms NT32 + 73 ms NT16), MoE IQ4_XS 90 ms (51 + 39),
GDN step 47 ms, attention 15 ms, combine 6 ms, conv 9 ms, Q6_K 9 ms,
F32 alpha/beta 8 ms, SwiGLU half 7 ms, finish 6 ms, fused norm/add ~6 ms;
separate `to_half` dispatches are gone. Dense double-K is bit-identical at
N=32 (maxdiff 0.0). The 4-query attention changes summation scheduling
slightly: N=32 maxdiff 0.0027 vs baseline (top-1 and top-10 equal), N=512
mean diff 0.017, top-1 and top-10 equal. Prefill matches sequential decode
(N=32 mean abs logit diff 0.041, top-1 equal, top-10 10/10); N=512 logits show
the existing run-to-run variation from atomic slot scatter (mean ~0.04-0.08,
top-1 stable), and greedy output matches baseline token-for-token; half MoE down partials
add slight rounding (N=32 vs sequential MAE 0.013, N=512 top-1 equal and
top-10 9/10). Decode is unchanged (57.2 t/s default).

**MLX / oMLX comparison (Qwen3.6-35B-A3B, 4-bit)** — matching
`mlx-community/Qwen3.6-35B-A3B-4bit` (20.4 GB, MLX 4-bit g64) on the same
M5 Air; not the same quiet window, so prefill numbers are approximate:

| engine | quant / size | decode t/s | pp512 t/s |
|---|---|---:|---:|
| **vein** | GGUF UD-IQ4_XS, 18.2 GB | 57.2 (MTP chat ~61) | 936.6 (earlier quiet run; 473-700 with host/file-cache contention) |
| oMLX server | MLX 4-bit g64, 20.4 GB | 56.9 (54.7-59.0) | ~686 (507-token prompt, 655-760) |
| mlx-lm | MLX 4-bit g64, 20.4 GB | 54.1 | 1001 |

`mlx-lm.benchmark -p 512 -g 64 -n 3` (peak 20.18 GB); oMLX `serve --no-cache`
warmed completion requests (507 prompt tokens, 64 generated; server
`prompt_tokens_per_second` / `generation_tokens_per_second`). Qwen3.6 decode
is close to MLX/oMLX; MTP speculative decoding puts vein's chat throughput
ahead of their plain decode, while mlx-lm's prefill is faster. The 20.4 GB
MLX model also competes with the GGUF model for macOS page cache, so run
prefill benchmarks separately when comparing them.

MTP speculative decode (`VEIN_MTP_STATS=1`): on the 32-token prompt with 64
fixed generated tokens, MTP wall time is 1.84 s vs 2.14 s with `VEIN_MTP=0`
(both include model load; 20 rounds, 60 drafts, 43 accepted = 72 %, mean 3.15
tokens/round; accumulated fill 24.8 ms + draft 177.4 ms + verify 914.0 ms,
~57 t/s vs 52.7 t/s decode bench), output matches plain greedy decode
token-for-token. On the 15-token chat prompt the answer stops at EOS after 12
tokens in 0.86 s MTP vs 0.91 s plain, identical token-for-token; 3 rounds,
9/9 drafts accepted, accumulation 2.4 + 26.7 + 137.5 ms (~72 t/s). On the
same prompt llama.cpp MTP reports 62.3 t/s (CLI process ~2.2 s including
load). Sampled MTP (`temperature=0.8`, fixed seed) uses probabilistic
acceptance with residual resampling; same-seed non-stream responses match and
streaming SSE deltas concatenate to the non-stream response exactly, and a
`top_k=1` sampled request matches greedy MTP output token-for-token.

Default (Q4 head) accuracy: 5-token prompt top-5 exact, top-10 10/10, mean
abs logit diff 0.281; 32-token prompt top-5 exact, top-10 9/10, MAE 0.361.
With `VEIN_HEAD=q8` the corresponding MAE is 0.235 / 0.348 and greedy
generation matches llama.cpp for 8/8 tokens on both prompts. Batched prefill
matches sequential decode with the same head; on a random 512-token prompt
top-5 agrees, top-10 10/10, MAE 0.063. With `VEIN_Q4=0` the 5-token MAE drops
to 0.0091. f16 GDN state preserves top-1 and greedy/MTP outputs and changes
random-512 MAE by ~0.004. The default decode path reads roughly 1.58 GB/token
(dense Q4 790 MB, Q4 head 286 MB, active experts ~460 MB, router/f16 GDN
state ~43 MB).

## Milestones

- **M0 (done, 2026-12-28)**: Metal shim + Blood bindings + Q4_0 GEMV probe
  (`vein metal-probe info|gemv|gemv-repacked`), verified against CPU
  reference, 153 GB/s repacked. `vein` builds and runs on macOS (Vulkan
  subcommands gated to Linux).
- **M1 (done, 2026-12-28)**: gemma-4-26B-A4B Q4_0 forward pass in
  `gemma4.blood` + `shaders/mac/gemma4.metal`: embedding, per-layer RMSNorm,
  QKV, per-head Q/K norm + V norm, NEOX RoPE (full layers use `rope_freqs`
  proportional factors), sliding-window (1024) and full attention with GQA
  (16/8 and 16/2), KV cache, dense FFN (GELU tanh-approx), MoE router
  (rmsnorm + scale + f32 gemv + softmax top-8 + renormalize), grouped expert
  gate_up/down, layer output scale, tied Q8_0 head, logit softcap 30.
  Verified against llama.cpp (`tools/llama_ref.cpp`, `tools/llama_dump.cpp`):
  layer-0 intermediates match to 1e-5..1e-3, final logits top-10 10/10,
  correlation 0.9956, mean abs diff 0.355 (llama.cpp uses an f16 KV cache).
  Greedy generation matches llama.cpp for 4 tokens, then diverges at a
  near-tie (llama.cpp top-2 gap 0.011).
- **M2 (done, 2026-12-28)**: decode loop with GPU argmax, one command buffer
  per token, fused kernels (QKV, qkv_post = norm+RoPE+KV store, gate_up+gelu,
  router_gemv, norm epilogues, head+softcap). **41.4 t/s** on gemma-4-26B-A4B
  Q4_0 vs llama.cpp 41.5 t/s in the same window (was 25 t/s before fusion).
  Per-kernel bandwidth: head 131 GB/s (DRAM), QKV 126, MoE gate_up 119,
  MoE down 110, O gemv 140, dense gate_up 141.
- **Batched server mode (E16)**: `gemma4 serve` handles one request at a time
  by default. `VEIN_BATCH=1` runs up to 8 chat or completion requests together
  with `g4_decode_batch`. Batching makes streams start much sooner and finish
  later. Different prompts, 96-token streamed replies, mean seconds over two
  rounds on a loaded M5 Air:

  | Requests | First token, default | First token, batched | Finished, default | Finished, batched |
  |---:|---:|---:|---:|---:|
  | 1 | 0.06 | 0.21 | 3.1 | 3.8 |
  | 2 | 1.7 | 0.3 | 4.9 | 7.0 |
  | 4 | 5.2 | 0.6 | 8.4 | 12.9 |
  | 8 | 12.1 | 1.3 | 15.4 | 25.8 |

  Use it when several people watch replies stream. Keep the default for agents
  and scripts, which wait for whole replies. In batched mode `/v1/messages` and
  constrained requests wait for the running batch to finish, and requests start
  in arrival order. The mode is ignored when a draft model is loaded.
- **Qwen batched decode (E13b)**: `q_decode_batch` runs B=2..8 sequences with
  separate GDN, conv and KV state. It is not wired to the server yet. With the
  same token in every row, which is the best case for expert sharing, one noisy
  run gave 43.4 t/s at B=1, 49.2 at B=2, 78.0 at B=4 and 73.4 at B=8. Other
  runs put B=4 at 68.6 and B=8 between 75.1 and 107.8. Greedy tokens match
  plain decode. Logits differ by up to 0.006 on one test stream and 1.3 on
  another. The second stream drifts as much when every row is identical, so
  the drift does not come from mixing sequences.
- **Batched decode (E13)**: `gemma4_decode_batch` runs B=1..8 sequences with
  per-sequence KV caches; batch Q4_0 dense GEMV and float-input grouped MoE
  GEMV reuse each weight block across the batch, `attention_decode_seq` handles
  per-sequence KV, and the head computes all rows. Same-token best case: B=1
  50.4 t/s, B=2 66.5 (1.32x), B=4 73.8 (1.46x), B=8 74.1 (1.47x); logits
  maxdiff 0.0 vs B=1 decode. Exported as `gemma4_batch_decode_bench` / `_check`.
- **GQA decode attention (E64)**: `attention_decode_gqa2_256` /
  `attention_decode_gqa2_512` process two query heads sharing one KV head per
  threadgroup (512 threads), loading each K/V tile once and halving KV traffic
  with bitwise parity. Paired ABBA at T≈4096: 26.06 -> 24.20 ms/token (-7.5%,
  +8.1% tps); short context T<=512 -0.6% (no regression).
- **M3 (done, 2026-12-28)**: batched prefill with Metal 4 TensorOps
  (`mpp::tensor_ops::matmul2d`, the M5 Neural Accelerator), grouped MoE with
  a tile prepass, query-tiled attention, and an f16 KV cache. See the prefill
  section below.
- **M4 (in progress, 2026-12-28)**: Gemma4 tokenizer mode (SPM-style BPE:
  space -> U+2581, newline-run split, `<0xXX>` byte fallback, ▁/byte-token
  detokenization) and canonical Gemma4 chat template with tool declarations,
  tool calls and tool responses added; Gemma4
  `text`/`chat`/`format` and `gemma4 serve` (OpenAI-compatible `/health`,
  `/v1/models`, `/v1/chat/completions`, `/completion`) work end-to-end.
  Token IDs match `llama-tokenize` exactly on ASCII, Unicode, CRLF/newline,
  and special-token prompts; chat prompt tokens match the canonical Gemma4
  template; server responses match CLI output and repeat identically.
  Gemma4 tool rendering matches the canonical Jinja template byte-for-byte
  across simple/nested/multi-type schemas, tool calls, OpenAI role-tool
  responses, legacy `tool_responses`, and multi-call turns; rendered tool
  prompt token IDs match `llama-tokenize`; end-to-end server requests with
  tools emit canonical `<|tool_call>...</tool_call|>` text and answer from
  tool history.
  DFlash speculative decode done
  (`vein gemma4 spec MODEL DRAFT IDS.u32 N [n_draft] [shader] [dshader]`),
  greedy, with adaptive decode fallback; 51.4 t/s vs 45.2 decode and 49.8
  llama.cpp DFlash on the same prompt. Qwen3.6-35B-A3B decode engine done
  (hybrid GDN/full-attention trunk, IQ3_S/IQ4_XS/Q6_K experts, shared expert,
  Q4 dense + Q4 head conversion, 2-pass least-squares scales, f16 GDN state):
  18.8 ms/token (53.1 t/s) vs llama.cpp 42.0 t/s; batched prefill 512 tokens
  in 546.5 ms
  (936.6 t/s) vs llama.cpp
  pp512 877.7 t/s in the same window, with greedy generation verified on
  5/32-token prompts and prefill/sequential top-10 agreement on random
  512-token prompts. Qwen MTP speculative decode done (greedy, 4-token
  verification batches, GDN state rollback): 64-token chat generation 1.48 s
  end-to-end vs 1.79 s plain decode (~61 t/s), output identical to plain
  greedy decode. End-to-end Qwen text/chat generation added using the Blood
  tokenizer and Qwen4 template (`qwen text`, `qwen chat`): greedy output
  matches the ID-level `qwen gen` baseline/MTP token-for-token, with EOS
  stopping. Local OpenAI-compatible server added (`qwen serve`, endpoints
  `/health`, `/v1/models`, `/v1/chat/completions`, `/completion`) with
  per-request state reset; server chat and raw completion responses match the
  CLI baseline text exactly across consecutive requests, and `stream:true`
  SSE deltas concatenate to the non-streaming response for both models.
  Gemma4 DFlash integrated into `spec-text`/`spec-chat` and the `gemma4 serve`
  (pass the DFlash draft GGUF); greedy spec output matches plain decode on the
  test chat prompt and spec SSE streaming matches non-streaming; sampled
  requests on the spec server use probabilistic DFlash (warmed 0.82 s vs
  0.98-1.01 s plain sampled, same-seed deterministic, streaming parity,
  top_k=1 equals greedy).
  Probabilistic sampling added to both servers (temperature/top-k/top-p/min-p/
  seed via the llama.cpp-compatible CPU sampler chain; greedy/MTP fast path
  unchanged at temperature 0); same-seed determinism and sampled
  streaming/non-streaming parity verified on Qwen and Gemma4, and different
  seeds diverge at temperature 1.2. Qwen full-attention and MTP KV caches
  converted to f16 with vectorized half4 attention loads (half the KV memory;
  prefill ~937 t/s; greedy/MTP output unchanged). Qwen probabilistic MTP
  sampling added (temp/top-k/top-p/min-p; rejection sampling with residual
  resample; streaming and non-streaming identical; sampled server ~12% faster
  than plain sampled decode; top_k=1 equals greedy). Gemma4 canonical tool
  declarations/calls/responses implemented and verified against the Jinja
  template. Remaining work is tracked in
  [BACKLOG.md](../BACKLOG.md#13-macos-metal-engine-follow-ups).

## Notes

- Repacking Q4_0 weights into the aligned layout (d[] + 16-byte qs blocks)
  measured 153 GB/s in the probe but was slightly *slower* in the engine
  (25.9 vs 25.3 ms/token) because the engine's f32 activations and shapes
  favour the original-layout kernel; the repack cache (14 GB, ~2 min build)
  was removed. The probe keeps `gemv-repacked` for reference.
- The `gemma4` subcommands: `logits MODEL IDS.u32 OUT.f32`, `prefill MODEL
  IDS.u32 OUT.f32 [shader] [max_ctx] [max_layers]`, `prefill-bench MODEL
  IDS.u32 [shader] [max_layers] [reps]`, `prefill-profile MODEL IDS.u32
  [shader] [max_layers]`, `prefill-debug MODEL IDS.u32 OUTDIR [shader]
  [max_layers]`, `gen MODEL IDS.u32 N`, `bench MODEL [reps]`,
  `bench-kernels MODEL [reps]`, `profile MODEL`, `spec MODEL DRAFT IDS.u32 N
  [n_draft] [shader] [dshader]` (greedy speculative decode; `VEIN_SPEC_PROF=1`
  prints per-kernel GPU timings), `format REQUEST.json` (render the canonical
  Gemma4 chat prompt), `text MODEL PROMPT_FILE N [shader] [max_ctx]` (raw
  tokenize/generate/detokenize, stops at `<eos>`/`<turn|>`),
  `chat MODEL REQUEST.json N [shader] [max_ctx]` (Gemma4 chat template, greedy
  text), `spec-text MODEL DRAFT PROMPT_FILE N [n_draft] [shader] [dshader]`,
  `spec-chat MODEL DRAFT REQUEST.json N [n_draft] [shader] [dshader]`
  (DFlash speculative text/chat, stop-aware at `<eos>`/`<turn|>`, default
  3 drafts, greedy), `serve MODEL [port=8080] [max_ctx=1024] [shader]
  [draft_path] [dshader] [n_draft]` (OpenAI-compatible loopback server; with a
  draft path it uses DFlash for greedy and sampled chat/completion requests
  with adaptive decode fallback; engine and draft reused across requests; `stream:true` SSE chat deltas match
  non-streaming text), and the Qwen commands `qwen logits MODEL
  IDS.u32 OUT.f32 [shader] [max_ctx]`, `qwen gen MODEL IDS.u32 N [shader]
  [max_ctx]`, `qwen bench MODEL [reps] [shader] [max_ctx]`, `qwen profile
  MODEL [shader] [max_ctx]`, `qwen debug MODEL IDS.u32 OUTDIR LAYER [shader]
  [max_ctx]`, `qwen text MODEL PROMPT_FILE N [shader] [max_ctx]`, `qwen chat
  MODEL REQUEST.json N [shader] [max_ctx]`, `qwen serve MODEL [port] [max_ctx]
  [shader]`, `qwen prefill-bench MODEL IDS.u32 [reps] [shader] [max_ctx]`,
  `qwen prefill-profile MODEL IDS.u32 [shader] [max_ctx]` (`VEIN_SEQ=1` dumps
  the sequential path; `VEIN_PREFILL=0` forces sequential prefill).
  `tools/llama_ref.cpp` and
  `tools/llama_dump.cpp` build against a llama.cpp checkout for reference
  logits and intermediate tensors.

## Commands

```sh
export PATH="$HOME/.blood/bin:$PATH"
blood build phase0.main -o vein

./vein metal-probe info
./vein metal-probe gemv          MODEL.gguf blk.0.attn_q.weight 1000
./vein metal-probe gemv-repacked MODEL.gguf blk.0.attn_q.weight 1000
```

`blood test --engine vm`, `blood check`, `blood lint` are the project gate;
`just check-metal` (also run by `just ci` on macOS) compiles every Metal shader
and checks the grouped MoE kernels against a CPU reference on synthetic weights.
