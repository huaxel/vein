# Blood decode loop on Gufo's kernels: plan and status

Goal: a Blood engine that generates tokens (prefill, then one token per step)
on Gufo's HIP kernels, as the base for a batching scheduler (batched decode
measured at ~3x aggregate tokens/s for 8 streams, `README.md`).

## End test (oracle, no CPU reference run needed)

Prefill N tokens, then decode token N with the carried state. Its logits must
match the last row of a prefill of N+1 tokens, within the int8-activation gap
already measured per kernel (decode quantises activations to q8_1 where
prefill keeps f16; Gufo's own decode does the same, executor_layers.cpp:14).
Then greedy-generate and compare the token stream with prefill-recompute.

## n = 1 call sequence per layer (from Gufo's executor_layers.cpp n=1 paths)

| step | prefill call (model.blood run_block) | decode (n = 1) | bound | verified |
|---|---|---|---|---|
| mixer norm | rms_norm | same (n-agnostic) | yes | prefill |
| mixer down | quantize_q8 + dense_q8 (W8A8) | quantize_q8_1 + dense_q8_vec | yes | GEMV vs GEMM |
| mixer up | dense_f16 (DenseF16GEMM) | SmallGemm (1-8 rows) = gk_small_f16 | yes | - |
| mixer epilogue | silu_scale, narrow, hc_epilogue | same | yes | prefill |
| GDN in | ssm_in (fused conv) | Q8_0 GEMV + gk_gdn_decode | yes | state handover 7e-9 |
| GDN ab | small_f16 | same | yes | prefill |
| GDN out | dense_f16 | SmallGemm | yes | - |
| attn in | attn_in | Q8 GEMV + gk_attn_prepare | yes | 2-4e-4 vs prefill |
| attend | attend | gk_attn_decode (dense, <= 2048) | yes | 4.4e-5 |
| attn gate | inside attend | sigmoid(gate) * ctx | NO (host in check) | - |
| combine | combine_mixer (HcCombineF16) | HcCombine(decode=true) | NO | - |
| router | small_f16 + router_topk | same | yes | prefill |
| shared expert | dense_q8 x2, swiglu, dense_f16 | Q8 GEMV x2, swiglu, SmallGemm | yes | - |
| experts | compact + moe_gated + moe_down | gk_moe_decode (gated vec + down vec) | yes | vs CPU dequant |
| MoE epilogue + combine | combine_moe(_next) | MoeEpilogueVec4 + HcCombine | NO | - |
| head | run_head (head_q6k) | same at 1 row | check | - |
| PLE (layer 1) | ple | n = 1 with carried history | check | - |

Out of scope for the first loop: sparse attention past 2,048 context
(indexer keys are not written during decode), MTP, LoRA, steering.

## Status (2026-12-23)
- [x] bindings: SmallGemm, HcCombine(decode), MoeEpilogueVec4, SigmoidMul,
      Swiglu, a staged GatedDeltaNetBatch record (decode.blood, shim.cpp)
- [x] decode_step in Blood (`decode_layer`, `decode_head`), prefill that
      keeps each layer's state (`prefill_keep`)
- [x] oracle `blood-host decode-check S1 S2 TOKENS 1024`: decoded token 1024
      vs row 1024 of a 1025-token prefill: same top-1, KL 0.0056 (for scale:
      Gufo's own int8 arithmetic vs the f32 reference scores 0.037). Residual
      gap 0.7% after layer 0, up to 14% mid-stack, 7% at the end (q8_1
      activations, as Gufo's decode; routing near-ties amplify it).
- [x] greedy generation `blood-host decode-gen S1 S2 TOKENS 1024 32`:
      a teacher-forced prefill of prompt + generated tokens picks 31/32 of
      them (the miss: 18 vs 17 in a digit run); 8/8 in the profiled run
- [x] fused decode mixer: HcMixQ8Fused bound (gk_hc_fused) and called the
      way Executor::Combine + HcMix / FfnOutput do: the attention mixer
      absorbs the previous layer's MoE epilogue and combine, the FFN mixer
      absorbs the attention combine; unfused mixers use HcMixEpilogue
      (parts 8, as Gufo's n=1 route does) and write mixed's Q8_1 rows so the
      next projections skip quantize. 22.0 -> 19.3 ms/token (51.8 t/s);
      generated tokens unchanged, 16/16 confirmed; decode-check KL 0.0022.
- [x] graph capture: all shim launches go through g_stream (gk_set_stream);
      decode-gen takes an extra arg `1` to capture one token's kernels on an
      explicit stream and replay them. Correctness: identical tokens (16/16
      confirmed by the teacher-forced prefill), no kernel events. Needs a
      warm-up dummy token on the stream first: Gufo's mmq scratch pool
      allocates blocks only in eager passes and refuses during capture.
      Speed A/B: direct vs graph differ by <1 ms in noisy rounds (a GRPO
      training job holds the GPU 40-100% of the time); needs a quiet window.
- [x] RouterFused bound (router projection + top-k + expert counts, 3
      launches -> 1 per layer). Tokens unchanged (16/16 confirmed), same in
      direct and graph mode.
- [x] qwen4exp_mmq_moe_gated_down_vec bound (Gufo's FusedDownInput route):
      reads mixed's Q8_1 rows (d.xq, written by the fused mixer) and
      quantizes the down input inside the gated launch; the routed MoE is
      two launches and no quantize launch. Tokens unchanged 16/16 in direct
      and graph modes.
- [x] HcMixQ8Fused `next` hint (idle blocks warm the cache with the next
      projection's first 1 MiB: ssm_in/qkv after the attention mixer, router
      after the FFN mixer), and the head reuses its epilogue's Q8_1 rows
      instead of a separate quantize.
- [x] fused single-token GDN: GatedDeltaNet with fused_state and the
      GdnAlphaBeta projection (ssm_ab) runs conv, recurrence, norm/gate
      epilogue and the alpha/beta GEMV in one launch; writes gout's Q8_1
      rows so ssm_out skips quantize. decode-check identical (KL 0.002245),
      tokens 16/16. 18.7-19.0 ms/token (52.7-53.5 t/s) with the training
      job at 50% GPU. Gufo 16.9 ms (59.2 t/s).
- [x] side-stream prefetch (Executor::Prefetch / PrefetchStep): after the
      ssm_in/qkv projection, a fork event orders a prefetch kernel on a side
      stream that reads hc_ffn.down (2.2 MB) and ssm_out/attn_out (8.9 MB)
      while GDN/attention runs; after each synced step, layer 0's mixer
      (hc_attn.down/up) and first projection (16 MB) are prefetched during
      the host sampling/prep gap. Off during graph capture. Tokens 16/16.
      18.30 ms/token graph (54.6 t/s), 18.66 direct, with the GPU 50% busy
      from the eval job; host prep 0.3-3.0 ms.
- [x] clean timing (2026-12-24; no other GPU client seen, monitored during
      the 64-token runs, spot-checked between the 512-token ones; CPU load
      2-29 from other sessions; runs interleaved, whole token = prep +
      step + argmax, prompt 1,024):
      64 tokens:  Gufo 56.5 t/s (6 runs); ours 47.2 direct (6), 49.3 graph (3)
      512 tokens: Gufo 51.9 t/s (3 runs); ours 47.5 (3, current build)
      So ~92% of Gufo at 512 tokens, 83-87% at 64, where a few 30-100 ms
      stalls weigh more. Graph replay and side-stream prefetch show no
      difference larger than the noise.
- [x] n-gram reads: the 11.5 GB table is not page-cached, so the 16 row reads
      went to the SSD one at a time (~2 ms). `ngram_hint` starts them together
      (posix_fadvise): phase median 2.04-2.11 -> 0.07 ms, same tokens.
- [x] SSD wake-up: after ~0.2 s idle a cold read costs 9.7 ms (0.2 ms awake).
      One extra hint per token: stalls 15 -> 1 per 512 tokens. Mean 21.56 ->
      21.37 ms over 6+6 balanced runs, within noise.
- [ ] occasional slow steps (30-100 ms inside the device step, 0-3 per run,
      plus token 0): cause unknown.
- [x] speed: 22.3-23.2 ms/token device time (43-45 t/s) vs Gufo 59.2
      (16.9 ms); 19.3 ms after the fused mixer. rocprofv3: ~19.5 ms of kernels per token (~85% busy),
      ~1,600 launches per token (unfused route: 405 quantize, 85 RMSNorm,
      ...); dense Q8_0 GEMVs 7.0 ms, Q6_K head 1.8 ms. Bytes per token from
      the tensor table: 2.47 GB non-expert (head, indexer, n-gram tables
      included) + 8/256 of 21.94 GB experts = ~3.15 GB -> 14.3 ms floor at
      the measured 220.4 GB/s copy rate: Gufo at ~85% of it (as measured
      independently in phase 1), this loop at ~64%.
- [x] Gufo's fused decode kernels bound: HcMixQ8Fused, RouterFused,
      moe_gated_down_vec, fused GatedDeltaNet, graph capture, prefetch.
- [x] host input prep: 31-37 ms -> 2.7 ms/token. `ngram_embeddings` for one
      token reread and reparsed a 64 MB GGUF header every step; `ngram_ctx`
      parses the PLE table layout once and `ngram_row` decodes only the 16
      rows the token needs. Same 16 generated tokens, 16/16 confirmed.
- [ ] then batching: the decode step at b = 1-8 rows, one KV/state per stream

## Speculative decoding (2026-12-24)

- [x] multi-row passes: decode.blood's layers take d.n = 1..8 rows; recurrent
      layers keep rollback rows (LState.snap_*). `blood-host spec-check SHARD1
      SHARD2 TOKENS N [reps]`: logits, recurrent state and all 28 rollbacks
      equal one-token decoding bit for bit. A pass of 2/4/8 rows costs
      1.12/1.39/1.82x one row. A wrong history offset fails the check.
- [x] draft block blk.40 (mtp.blood): Q5_K projections re-encoded as Q8_0 as
      Gufo does; draft head over the first 98,304 tokens. `blood-host spec-gen
      SHARD1 SHARD2 TOKENS N K DEPTH [CONF]`: up to DEPTH drafts, stopping
      when the chance that all are right falls under CONF percent. Output
      equals plain greedy decoding in every run (512 + 3 x 256 tokens).
- [x] speed, same texts as Gufo's /v1/completions, 3 interleaved rounds, CPU
      load 15-27 (256 tokens, `3 40`):
      code   ours 75.5 74.8 75.2   Gufo MTP 83.9 74.8 99.4
      readme ours 73.3 77.1 74.3   Gufo MTP 66.2 68.1 89.9
      docs   ours 88.9 93.9 93.4   Gufo MTP 197 151 308 (copies 235 of 242
      drafts from the prompt, which this loop cannot do)
      Accepted per round are alike (code: Gufo 1.36, ours 1.36).
- [ ] copy drafts: propose the continuation of an earlier match in the text
      (Gufo's lookup). Host-only; verified passes already exist.
- [ ] graph replay per pass width; grouped expert kernels for 4-8 rows
      (qwen4exp_mmq_moe_gated_vec_routed); adaptive depth from measured costs.
- [ ] context is still limited to 2,048 tokens (dense attention only).
