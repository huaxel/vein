# Muse Glimmer 1.5 30B: architecture and implementation survey for vein

Scope: E53 survey for adding Meta's Muse Glimmer 1.5 30B (dense 30B + DFlash2
drafter + vision) to vein on Apple Silicon. No weights were downloaded; every
number below comes from the HF API, GGUF headers via HTTP Range requests,
transformers/llama.cpp source, or existing vein measurements. Items marked
**[unverified]** are estimates or were not measured on this machine.

Local host at survey time: MacBook Air M5 (10-core GPU, 32 GB, ~153 GB/s
nominal), `df -h /` shows **35 GiB free** (97% used). `~/ai-models/hub` has
only metadata stubs for the INT4 model/assistant (452/72 KB); no weights on disk.

## 1. What the model actually is

| Field | Value |
|---|---|
| Base HF repo | `meta-models/Muse-Glimmer-1.5-30B` (BF16, 59.6 GB, 12 shards) |
| GGUF repo | `meta-models/Muse-Glimmer-1.5-30B-GGUF` (Q4_K + mmproj + DFlash2) |
| Quant repos | `unsloth/Muse-Glimmer-1.5-30B-GGUF`, `meta-models/Muse-Glimmer-1.5-30B-INT4` (+ `-assistant`), `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (+ `-assistant`) |
| Vision / draft refs | `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`, `meta-models/Muse-Glimmer-1.5-30B` (`config.json`, `chat_template.jinja`) |
| License | Apache-2.0 + Meta Muse Glimmer Usage Policy (gated: no) |
| Release | Dec 2026, Meta Superintelligence Labs |
| Type | **Dense** causal transformer + ViT-G/14 perception encoder (no MoE, no GDN/SSM hybrid) |
| Params | ~29.6B total: text 27.85B (52 layers + untied embed/head) + vision ~1.8B |
| Context | 1,048,576 max positions; sliding window 2048 on 39/52 layers |
| Vocab | 202,048 = 200,000 BPE base + 2,048 specials |
| Tokenizer | Byte-level BPE (HF `tokenizer.json`, 28.1 MB, 439,802 merges); GGUF `tokenizer.ggml.model=gpt2`, `pre=inkling2` |
| Chat template | `chat_template.jinja` in base repo (17 KB), embedded in GGUF `tokenizer.chat_template` |
| Modalities | Text + image + video in, text out (`image_token_id=200092`, `video_token_id=200091`) |
| Sampling | temp 1.0, top_p 0.95, top_k 64; EOS `200001` (`<|end_of_text|>`) and `200008` (`<|eot|>`); BOS 200000; pad 200018 |

URLs: `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B` (and `-GGUF`,
`-INT4`, `-INT4-assistant`), `https://huggingface.co/collections/meta-models/muse-glimmer-15`.

## 2. GGUF availability

Official `meta-models/Muse-Glimmer-1.5-30B-GGUF` (INT4 QAD weights stored
losslessly as Q4_K):

| File | Bytes | Notes |
|---|---:|---|
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 15,686,273,440 (14.61 GiB) | 731 tensors: 418 Q4_K + 313 F32; `file_type=14` |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1,883,980,192 (1.75 GiB) | DFlash2 drafter, arch `dflash`, 81 tensors |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | 1,664,293,760 (1.55 GiB) | vision projector (ViT + adapter), mixed Q4_1/Q8_0 |

`unsloth/Muse-Glimmer-1.5-30B-GGUF` adds larger/smaller quants: BF16 55.7 GB,
Q8_0 29.6 GB, UD-Q6_K_XL 26.2 GB, UD-Q5_K_XL 21.8 GB, UD-Q5_K_M 19.2 GB,
UD-Q5_K_L 19.8 GB, UD-Q4_K_XL 15.69 GB, UD-IQ4_XS 15.68 GB, UD-Q3_K_XL
14.12 GB, UD-Q2_K_XL 12.44 GB, UD-IQ2_M 12.25 GB. Draft: Q8_0 2.96 GB,
BF16 5.56 GB, NVFP4 1.88 GB, Q4_K_M 1.88 GB; mmproj Q4_K_M 1.66 GB, Q8_0
2.06 GB, BF16 3.85 GB. No official Q5/Q8 model GGUFs; unsloth covers those.

`meta-models/Muse-Glimmer-1.5-30B-INT4` (safetensors, 16.0 GB) + `-assistant`
(1.8 GB) are for custom engines: asymmetric INT4 group 256, FP16 scales/zero
points, dynamic per-token INT8 activations, hybrid KV (global INT4 group 32,
SWA BF16), W4A16 INT4 drafter. Re-quantizing to smaller groups from dequantized
weights degrades perplexity ~3% (model card).

## 3. Config details relevant to vein

Text config (`text_config` in `config.json`; GGUF keys in parentheses):

- hidden_size 6656 (`embedding_length`), 52 layers (`block_count`),
  intermediate_size 19968, SwiGLU (`silu`).
- Attention: 32 Q heads, **2 KV heads** (GQA 16:1), head_dim 128, no bias.
  `layer_types`: 39 `sliding_attention` + 13 `full_attention`, pattern
  `[local, local, local, global]` repeating; global layers are indices
  3,7,...,51. Sliding window 2048.
- **RoPE only on local layers** (θ=500,000, `rope_type=default`, dim 128);
  global layers have `layer_rope_theta=0` = **NoPE**. GGUF stores Q/K in
  interleaved/NORM layout (HF rotate_half is unpermuted at conversion).
- **Gated attention**: extra `attn_gate` projection hidden→4096
  (`blk.N.attn_gate.weight`); `attn_out = o_proj(sigmoid(gate(x)) * sdpa)`.
- **QK norm**: weightless RMSNorm on Q and K (eps 1e-5), Q multiplied by
  `qk_scale_factor = 3.87`. GGUF conversion folds this into `attn_q_norm`
  (constant 3.87) and `attn_k_norm` (ones), both F32.
- **Centered RMSNorm** (`x * (1 + w)`) for 4 per-layer norms:
  `attn_norm`/`ffn_norm` use eps 1e-5; `post_attention_norm`/`post_ffw_norm`
  use eps **1e-8**. Conversion adds +1 to weights. Final `output_norm` is a
  standard RMSNorm (no +1, eps 1e-5).
- **Embedding norm**: weightless RMSNorm (eps 1e-5) after embedding lookup
  (`embed_tokens.embed_norm`, no tensor); DFlash2 uses the raw embedding
  **without** this norm. Output head is **untied** (`tie_word_embeddings=false`;
  GGUF has both `token_embd.weight` and `output.weight`, each 1.34B Q4_K).
- Logits: `lm_head` → scale by `output_multiplier = 0.196116135` (= 1/√26) →
  `20 * tanh(logits * mult / 20)` (`final_logit_softcapping=20`, GGUF `logit_scale`).
- GGUF tensors/layer: `attn_{q,k,v,gate,output}`, `ffn_{gate,up,down}`,
  `attn_norm`, `ffn_norm`, `post_attention_norm`, `post_ffw_norm`,
  `attn_q_norm`, `attn_k_norm`; all K dims divisible by 256 (6656/19968/4096).
- **Vision config**: ViT-G/14 ~1.8B, 50 layers, width 1536, 16 heads,
  intermediate 8960, GELU, patch 14, temporal patch 2, pos grid 32×32
  (bilinear resample), axial 2D RoPE θ=10000, 37 `window_attention` + 13
  `full_attention`, pixel-shuffle merge 2, max 4096 image tokens, video
  compression ratio 4, `use_ij_pos_encoding=true`. Adapter: fc1 6144→4096
  GELU, fc2 4096→4096 GELU, projection 4096→6656, weightless RMSNorm after.
- **Tokenizer**: HF regex is GPT-4o-style word/number/punct/whitespace split
  + ByteLevel; GGUF `pre=inkling2` maps in llama.cpp to
  `LLAMA_VOCAB_PRE_TYPE_GPT4O` with `ignore_merges=true`,
  `special_bos_id=null`, `clean_spaces=false`. Vein's tokenizer currently
  supports qwen4/qwen35/gemma4 only.
- **Chat template**: Atem/Harmony-style, not simple ChatML:
  `<|begin_of_text|>` then `<|start|>role<|message|>…<|eot|>` / `<|eom|>`;
  system prompt starts "You are an open source large language model trained by
  Meta Superintelligence Labs"; `reasoning_effort` defaults `xhigh`
  (low=8, medium=32, high=256, xhigh=512); reasoning rendered as
  `assistant to=self` + `<|eom|>`; tool calls use
  `<atem:function_calls><atem:invoke name="…"><atem:parameter name="…">`;
  generation prompt is `<|start|>assistant`; user text escaped so literal
  `<|`, `<image>`, `<video>` cannot inject structure.

### DFlash2 drafter

`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` (`architectures:
["DFlash2DraftModel"]`, `model_type: qwen3`) / GGUF arch `dflash`:

- 5 layers, hidden 6656, FFN 19968, 32 Q / 8 KV heads, head_dim 128, RoPE
  θ=500k (NEOX / rotate_half layout, unlike target's NORM layout), RMSNorm
  eps 1e-5, all 5 layers sliding_attention window 2048, `is_causal=false`.
- `block_size=16`, `mask_token_id=201818`, `target_layer_ids=[1,13,25,37,49]`
  (GGUF `target_layers=[2,14,26,38,50]` = **inputs** into those layers).
- DFlash2 extras: `conv_kernel_size=2`, `conv_group_size=16` (per-layer
  dynamic grouped conv on attn/FFN hidden), `selector_rank=256`,
  `selector_top_k=16` (selector_hidden 6656→256 BF16, selector_prev/next
  256×202048 BF16; unary top-16 logits + rank-256 pairwise transition scores
  packed into a lattice for CPU-side walk).
- Draft GGUF has **no token_embd/lm_head**: it shares the target's raw
  embedding and target `output` head, and feeds logits through target
  logit_scale + softcap (20) for selector scoring. Tensors: `fc` 33280→6656
  Q4_K (5 taps × 6656), `enc.output_norm`, 5× (q/k/v/o, ffn gate/up/down Q4_K;
  conv_proj BF16 + conv_base F32; norms F32), `output_norm`.
- llama.cpp master already has `src/models/muse-glimmer.cpp`,
  `src/models/dflash2.cpp`, `conversion/muse_glimmer.py`,
  `tools/mtmd/models/muse-glimmer.cpp`; model card references PRs
  [#35153](https://github.com/ggml-org/llama.cpp/pull/35153) and
  [#35154](https://github.com/ggml-org/llama.cpp/pull/35154).

## 4. Comparison with Gemma-4 / Qwen3.6 code paths

Reusable from existing vein Mac code (`gemma4.blood`, `qwen.blood`,
`dflash.blood`, `mac/metal_ctx.m`, `libs/`):

- Host/Metal plumbing, one-command-buffer decode, weight mmap + load-time
  repack, sampler, server/OpenAI/Anthropic request translation, `nll_gate.py`.
- Dense GEMV/prefill patterns: `gemma4.metal`/`qwen.metal` have repacked
  Q4_0 GEMV and Metal 4 TensorOps GEMM tiles; Muse is dense, so it needs no
  MoE/router/grouped kernels.
- SWA + full-attention hybrid pattern (Gemma-4 has `n_swa` + per-layer
  pattern) and logit softcap (Gemma-3/4 path).
- DFlash loop structure, target feature taps, verification/rollback, adaptive
  fallback, sampled speculative rejection (`dflash.blood`); gfx1151
  `gufo_host/host/dflash.blood` already implements the **DFlash2** variant
  (selector, conv, width policy) for Qwen4 and is the design reference.
- `libs/gguf_quant/q4k.blood` already has exact Q4_K reference math
  (144-byte block, 6-bit scale/min); `routed_q4k` shaders exist on Vulkan.

New work needed:

1. **Tokenizer**: add `inkling2`/GPT-4o pre-tokenizer regex + `ignore_merges`
   handling in `shared/tokenizer.blood` and `libs/bpe_gguf` (accept arch
   `muse-glimmer`, `pre=inkling2`).
2. **Chat template**: hand-coded Muse Glimmer renderer in
   `libs/chat_template` (system/instructions, tools/atem calls, reasoning
   effort, escaping, roles/recipients, stop tokens); no generic Jinja engine
   in vein.
3. **Architecture branch**: dense 52-layer trunk with gated attention,
   centered norms (two eps), embedding weightless norm, QK norm + qk_scale,
   NoPE global / RoPE local layers, hybrid SWA-2048/global KV, untied head,
   logit scale+softcap. Gemma-4 engine is MoE-specific; Qwen is GDN+MoE;
   neither can be configured into Muse, so a new `muse` engine/branch is
   cleaner than overloading `gemma4.blood`.
4. **Q4_K Metal kernels**: Mac shaders have Q4_0/Q8_0/IQ3_S/IQ4_XS/Q6_K, not
   Q4_K. Need repacked Q4_K GEMV (decode) and Q4_K TensorOps dequant-GEMM
   (prefill), plus norm/gate epilogues. Avoid requantizing official Q4_K to
   Q4_0 (model card warns re-rounding hurts quality); keep Q4_K native.
5. **DFlash2 draft**: new 5-layer draft engine (block-16 mask diffusion,
   grouped conv kernel 2, selector lattice, target embeddings/head sharing,
   NEOX RoPE, SWA-2048), not the Gemma-4 DFlash1 draft. Needs BF16 GEMM for
   selector/conv projections, top-k + rank-256 lattice + CPU walk.
6. **Vision**: mmproj loader, image/video preprocessing, 50-layer ViT
   (window/full, axial 2D RoPE, pos-grid resample), adapter, placeholder
   expansion. Separate large project; defer.

## 5. Feasibility on 32 GB M5 Air

Memory (Q4_K official file, f16 KV; estimates **[unverified]**):

| Component | Size |
|---|---:|
| LLM Q4_K weights | 14.61 GiB |
| KV @ 2k ctx (SWA 2048 + global) | 0.10 GiB |
| KV @ 32k ctx | 0.48 GiB |
| KV @ 128k ctx | 1.70 GiB |
| KV @ 1M ctx (f16 global) | 13.1 GiB → **does not fit**; needs 4-bit global KV |
| DFlash2 drafter Q4_K | 1.75 GiB |
| mmproj vision Q4 | 1.55 GiB |
| Runtime scratch/OS | ~2–4 GiB |

Text-only + draft at 32k context ≈ 14.6 + 1.75 + 0.48 + ~3 ≈ **20 GiB**:
fits 32 GB comfortably. Adding vision ≈ 21.5–23 GiB: fits, but tight under
macOS/other apps; long context (128k+) needs 4-bit global KV (QAD spec uses
INT4 group 32 for the 13 global layers, BF16/FP16 for the 39 SWA layers).

Performance class (dense 30B Q4_K = 15.7 GB read per decode/verify pass):

- AR decode is pure DRAM-bound: 120–150 GB/s → **7.7–9.6 tok/s** ceiling
  **[unverified estimate]**; nano's M5 AR B=8 measured 7.95 tok/s/lane
  (`docs/nanoattention-muse-glimmer.md`), consistent.
- Prefill is compute-bound: ~53 GFLOP/token → at 10–12 TFLOPS TensorOps
  **~190–225 tok/s** for long batches **[unverified estimate]**; nano's
  29-token prefill was 207–209 ms (~140 tok/s). This is ~5× slower than
  Gemma-4/Qwen3.6 MoE prefill (~1000 t/s) because all 30B are active.
- DFlash2 verification reads the same 15.7 GB per step; at ~5.8–8 accepted
  tokens/step the same M5 class gives **~40–50 tok/s** (nano 39.8–40.1,
  Splash 1.9.3 ~50.4 measured). Beating 50 t/s needs wider accepted blocks,
  4-bit/INT8 activation TensorOps (M5), or batched B>1 amortization.

Benchmark plan (quiet host, GPU lock, paired ABBA, warm clock):

- Reference: llama.cpp master (`muse-glimmer` + `dflash2`, or PRs
  #35153/#35154) with the same Q4_K + DFlash2 GGUFs; `llama-bench -p 512
  -n 64` and `llama-server --spec-type draft-dflash --spec-draft-n-max 15`;
  record pp512/pp2048, tg64, spec tok/s, acceptance.
- MLX/oMLX: `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit` (also `-oQ4e`,
  `-OptiQ-4bit`; performance **[unverified]**). Splash 1.9.3 and nano-glimmer
  numbers from `docs/nanoattention-muse-glimmer.md` (same M5 class).
- vein gates: tokenizer byte-for-byte parity vs llama.cpp/HF; logits
  top-1/top-10 + `tools/nll_gate.py`; greedy parity across decode/spec/
  fallback; AR ≥8 tok/s, pp512 ≥180 tok/s, DFlash2 ≥40 tok/s (stretch 50).

## 6. Implementation task list and recommendation

| # | Task | Files (scope) | Effort | Risk |
|---|---|---|---|---|
| 1 | Tokenizer `inkling2` / GPT-4o pre + arch metadata | `libs/bpe_gguf/bpe_gguf.blood`, `shared/tokenizer.blood`, tests | S–M | low–med (regex parity) |
| 2 | Muse Glimmer chat template renderer (tools, effort, escaping) | `libs/chat_template/chat_template.blood`, tests | M | med (complex Atem format) |
| 3 | Config/geometry/roofline metadata + CLI stub | `libs/gguf_quant/gguf.blood`, `main.blood` | S | low |
| 4 | Dense Muse engine: Q4_K GEMV + TensorOps GEMM, gated attn, centered norms, hybrid SWA/NoPE, logits; parity tests | new `muse.blood`, new `shaders/mac/muse.metal`, `phase0_tests.blood`, `tools/metal_check.m` | L | med–high (Q4_K unpack ALU, SWA/NoPE correctness) |
| 5 | DFlash2 draft engine: block-16 diffusion, conv2, selector lattice, target head/emb sharing, verify/rollback; parity + acceptance bench | new `dflash2.blood`, `shaders/mac/dflash2.metal`, `serve_common.blood` integration | XL | high (selector/conv, draft acceptance) |
| 6 | Vision mmproj + preprocessor (image/video, ViT, adapter) | new vision files, `serve_common.blood`, `main.blood` | XL | high |
| 7 | Benchmark + quality gate vs llama.cpp/MLX/Splash; document in `docs/mac.md` / `hillclimb-mac.md` | `tools/`, docs | S–M | low |

Recommendation: **conditional GO, phased**. Start with tasks 1–4 (text-only
AR, official Q4_K GGUF, no draft, no vision): smallest slice proving
tokenizer/template parity, Q4_K Metal kernels, and dense 30B decode/prefill
against llama.cpp on M5. Only if phase 1 lands clean parity and ≥8 tok/s AR
(and ≥180 tok/s prefill) does task 5 (DFlash2) pay off: the drafter is
1.75 GiB and adds selector/conv complexity for a bandwidth-saturated dense
model. Defer task 6 (vision) until text+spec is solid; 1M context needs
4-bit global KV and should be separate. Do not download the 15.7 GB model
until phase 1 is approved: 35 GiB free fits model+draft+mmproj (19.3 GB)
but leaves little headroom.


## Q4_K Metal prototype (E55)

`shaders/mac/muse_q4k_proto.metal` + `tools/muse_q4k_bench.m` implement and
benchmark the native Q4_K paths needed by Muse shapes:

- Exact ggml `block_q4_K` layout (144 bytes / 256 elements) with
  `get_scale_min_k4` 6-bit scale/min unpacking.
- Decode GEMV (`gemv_q4k_f32x`, one simdgroup per row, 4 rows per
  threadgroup): parity max abs err `6.7e-06` at M=6656, K=6656; reaches
  64-71 GB/s on hidden (53-58% of the 121.6 GB/s DRAM roof), 38-49 GB/s on
  FFN up/gate and down shapes.
- Prefill TensorOps (`gemm_tensor_q4k`, 64M x 128N, BK=128): parity max abs
  err `5.8e-06`; 4.3-5.4 TFLOPS at N=128/512.
- Q4_K decode is ALU/load-issue bound from scale/min unpacking and activation
  loads. Production integration should consider load-time repacking of
  scale/min metadata and multi-row-per-simdgroup kernels.


## Tokenizer and chat template (E53b)

- `tokenizer.ggml.pre = "inkling2"` is handled as GPT-2 BPE with
  `ignore_merges=true` and `byte_encode=true`. The tokenizer uses the official
  GPT-4o/`inkling2` pre-tokenizer regex (contractions, `\p{N}{1,3}` groups,
  CRLF-aware whitespace) and matches the real Muse tokenizer over ~150
  Unicode/ASCII/control/special cases and `llama-tokenize` for the
  `parse_special=false` special-token quirk.
- `chat_muse_atem_root` / `chat_muse_atem_json` in
  `libs/chat_template/chat_template.blood` implement the official Atem template
  (system prompt, reasoning effort, tools/namespaces, `to=self`/commentary,
  `<|eom|>`/`<|eot|>`, content parts, `response_format`). Outputs match Jinja2
  rendering of the official template byte-for-byte.

## Metal engine (E53c)

`muse.blood` and `shaders/mac/muse.metal` run the official all-Q4_K GGUF with
native Q4_K GEMV decode, TensorOps prefill and fused FlashAttention. Sliding
layers use a bounded f16 KV ring.

Prefill logits against llama.cpp on the same token IDs, `max_ctx=8192`:

| Tokens | Top-1 | Top-10 | Mean abs diff | Max abs diff |
|---:|---|---:|---:|---:|
| 32 | match | 10/10 | 0.0014 | 0.0085 |
| 512 | match | 10/10 | 0.0011 | 0.0114 |
| 1000 | match | 10/10 | 0.0055 | 0.0553 |
| 2600 | match | 10/10 | 0.0156 | 0.0842 |
| 4100 | match | 10/10 | 0.0138 | 0.0868 |

The last two cross the 2048-token sliding window. After decoding 8 tokens from
the 2600-token prompt, the next token also matches llama.cpp.

Speed against llama.cpp, alternating runs at load average about 2 on an M5
Air (E57):

| | vein | llama.cpp |
|---|---:|---:|
| Decode, 4 runs each | 7.69-7.89 t/s | 7.81-8.15 t/s |
| Prefill, 512 tokens, 2 runs each | 174-187 t/s | 167 t/s |

Decode trails by about 2-3%. Both engines are close to the memory bandwidth
limit, so a faster kernel has little left to gain. Speculative decoding is the
next lever. Under heavier load vein fell further behind (about 4.7 against 5.9
t/s in one window), and the cause is not known.

Not supported: mixed-quant GGUFs, vision and serving.

## Speculative decoding (E58)

`vein muse spec`, `spec-text` and `spec-chat` draft with the official DFlash2
model. Output is greedy and matched plain decode token for token on six prompts
of 128 tokens and on a 2,600-token prompt that crosses the sliding window.

Tokens per second against llama.cpp with the same files, 15 drafts and 128
tokens. Two alternating runs each on a busy M5 Air, so compare columns, not
absolute values:

| Prompt | vein | llama.cpp DFlash2 | Accepted per round (vein) |
|---|---:|---:|---:|
| Code | 20.5, 14.3 | 10.8, 14.4 | 7.8 |
| Maths | 14.3, 16.7 | 8.4, 12.1 | 6.9 |
| Prose | 6.7, 6.5 | 3.0, 4.3 | 2.3 |
| List | 6.3, 6.5 | 3.4, 4.1 | 2.2 |
| Non-English | 4.9, 5.1 | 3.5, 4.0 | 1.4 |
| Chat | 5.3, 5.5 | 4.5, 4.6 | 1.5 |

Plain llama.cpp decode measured 5.3 in the same window. On a quiet host plain
vein decode is about 7.8 and code reached 34. Whether drafting pays depends on
acceptance: it clearly helps code and maths, and gains little or nothing on
non-English text and chat.

### Adaptive fallback to plain decode

`muse spec`, `spec-text` and `spec-chat` time each speculative round (draft,
injection and verify) and switch to plain decode when drafting is not paying.
After six speculative rounds they decode eight plain steps and compare the two
rates measured back to back, so a slow stretch of host load slows both sides
instead of looking like drafting lost. Drafting pauses only after two checks
in a row show it at least a quarter slower than plain decode, and a prompt
clearly ahead (1.5x plain) stops checking. A pause lasts 32 plain steps,
doubling to 64 and 128 after repeated failures, then drafting is retried. The
draft model still sees the plainly decoded tokens, so it resumes without a
gap.

Output is greedy and the same either way; the fallback only changes speed. On
a busy M5 Air (plain decode 3.1-4.7 t/s against 7.8 on a quiet host) drafting
won on every prompt, so the fallback mostly stayed on drafting and landed
within about 13% of always drafting, far above plain decode. Two alternating
runs each, 256 tokens, 15 drafts:

| Prompt | Plain | Always draft | With fallback | Rounds / plain steps |
|---|---:|---:|---:|---|
| Code | 4.1, 4.5 | 14.3, 17.8 | 15.0, 16.3 | 32/8, 32/8 |
| Maths | 3.9, 4.5 | 15.6, 16.5 | 14.8, 17.7 | 28/8, 28/8 |
| Prose | 3.3, 4.0 | 8.2, 8.7 | 8.9, 9.9 | 35/40, 49/8 |
| List | 4.0, 4.4 | 8.4, 9.1 | 7.4, 7.7 | 51/16, 44/40 |
| Non-English | 3.1, 4.7 | 7.4, 7.0 | 6.9, 6.6 | 41/64, 40/72 |
| Chat | 4.1, 3.6 | 5.7, 6.2 | 6.8, 5.6 | 78/8, 78/8 |

Output matched plain decode token for token on all six prompts and on the
2,600-token prompt (17.1 t/s, 17 rounds, 8 plain steps). The pause rule is
unit tested for the quiet-host case: 2 tokens per 450 ms against 128 ms per
plain token pauses, while 8 tokens per 250 ms stays on without probing.

A verify round reads all the weights once. It takes about 190-220 ms of GPU
time against 127 ms for a plain token, and depends little on the draft count,
so fewer drafts do not help.

## Local server

`vein muse serve MODEL DRAFT [port=8080] [max_ctx=8192] [shader] [dshader] [n_draft=15]`
serves the model over HTTP with the same speculative loop and fallback.
Routes: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`
(and `/chat/completions`), `POST /v1/completions` (and `/completion`).
Requests are handled one at a time and generation is greedy: sampling
parameters are accepted and ignored, and stop strings are not applied
(generation ends at end-of-text or end-of-turn, capped by `max_tokens`,
default 128, max 512).

Chat requests render the Atem template with `add_generation_prompt` defaulting
to true when the client omits it, as the Qwen and Gemma templates do. Streaming
chat filters the Atem sections so only the user-facing answer is sent as
content deltas; reasoning and commentary sections are dropped. The filter is a
fixed-buffer state machine covered by a unit test.

Checked on one resident server: `health` and `models` answer; an unknown path
returns 404; malformed JSON and an over-long prompt return 400; a chat reply
was `Hello` with finish `stop`; streamed deltas concatenated to the same text;
a second request on the same process returned the same answer; completion and
streamed completion agreed.
