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
      plus token 0): cause unknown, but they track a competing GPU client.
      2026-12-25, decode-gen 64 tokens while another session's Vulkan
      llama-server held 22 GiB of GTT: 11 of 64 tokens were slow, 30-37 ms and
      0.49-1.05 s, and the stalls land in whichever call meets the other
      client -- one was the 10 KB residual upload (0.96 s), the rest the
      device step. On an idle GPU the same run has no outliers (18.7-19.3
      ms/token). So this is GPU arbitration between processes, not host code:
      only measure it with no foreign GPU client.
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
- [x] then batching: the decode step at b = 1-8 rows, one KV/state per stream
      (2026-12-25, `batch.blood`, `blood-host batch-gen SHARD1 SHARD2 TOKENS N B K [graph]`):
      `B` independent sessions (`1 <= B <= 8`) with distinct prompt lengths
      (`N - s * 16`), each with its own KV/GDN/PLE state and position, sharing
      all weight-heavy projections (mixers, ssm_in/qkv, mix_out, router, routed
      MoE, shared expert, screened head) with HIP graph capture of all 40
      layers. VERIFIED on idle GPU (`t1088.i32`, N=1024, K=128, `graph=1`):
      session 0 output hash `df0327a3` identical across B=1, 2, 4, 8 and equal
      to `decode-gen`; teacher-forced prefill agrees on 125/128 (B=1), 251/256
      (B=2), 504/512 (B=4), 1,004/1,024 (B=8); whole-step throughput:
        B=1: 17.66 ms/step -> 56.6 tok/s/session =  56.6 aggregate tok/s (1.00x)
        B=2: 21.00 ms/step -> 47.6 tok/s/session =  95.3 aggregate tok/s (1.68x)
        B=4: 29.26 ms/step -> 34.2 tok/s/session = 136.7 aggregate tok/s (2.41x)
        B=8: 42.60 ms/step -> 23.5 tok/s/session = 187.8 aggregate tok/s (3.32x)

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
- [x] copy drafts (lookup.blood, Gufo's greedy PromptLookup rules): 12
      generated tokens matching earlier text, or 5 near the last good copy,
      propose what followed, up to 7 tokens. Output still equals plain greedy.
      Tokens/s, 256 tokens, 3 rounds interleaved with Gufo MTP + lookup:
      code   78.6  73.0  88.2   Gufo  81.1  85.9  98.4   (nothing to copy)
      readme 75.8  77.2  82.5   Gufo  80.1  90.5  82.4   (nothing to copy)
      docs   142   195   202    Gufo  174   305   191
      edit   165   202   204    Gufo  266   354   330
- [x] wider copies: verification passes of up to 16 rows (Gufo's ForwardWide:
      16-row shared dense projections, 8-row segments for mixer/GDN/attention/
      experts), copies run up to 15 tokens. spec-check: widths 1..16 bit-
      identical logits and state, rollback at every kept length 0 mismatches.
      Outputs equal plain/preWide on edit, docs, code, needle, s300.
      A/B, 256 tokens, 1,230-token prompt (two rounds, preWide vs wide):
        edit  7.22 -> 12.76 tokens/pass, 134-186 -> 216-224 t/s
        docs  7.03 -> 12.18 tokens/pass, 150-198 -> 213-217 t/s
        code  2.26 ->  2.26 tokens/pass,  87-90  ->  84-87 t/s (nothing copied)
      Caveat: another session's llama-bench appeared during the A/B, and a
      sddm-greeter GPU reset aborted the first docs run (the GPU logged 8 such
      sddm-greeter resets that day); the reruns above completed.
- [x] graph replay per pass width: TRIED, not used (2026-12-25). The verify
      pass was split into `decode_layers` (no head, no host sync: exactly what
      a graph captures) and `decode_heads`, and `spec-gen` recorded one graph
      per pass width inside 2,048 keys, replaying it from the second
      occurrence of that width (Gufo's `warmed_` rule; the first pass runs
      eagerly to grow the mmq scratch pools, which capture forbids from
      allocating; prefetch is off during capture as in decode-gen). Outputs
      were identical to direct launches (token list hashes equal on s300 and
      code), but throughput was neutral on code (73.2/84.6/85.9 -> 75.4/86.6/
      83.3 t/s over three interleaved rounds) and consistently worse on the
      copy-heavy edit prompt (230.3/230.0/226.4 -> 223.0/211.7/215.2 t/s).
      Per-pass verify time barely moved (code 21.55 -> 21.63 ms, s300 22.60 ->
      23.39 ms), so host dispatch is not what bounds a wide verify pass: the
      kernels are long enough to hide it. Reverted; the `decode_layers` /
      `decode_heads` split stays because it names the capture boundary.
      Past 2,048 keys a pass cannot be replayed this way at all: the sparse
      route's live-block count is a host argument computed from the position.

- [x] `gk_head_q6k` returned void while the Blood extern declares `i32`, so
      `hip_ok` read whatever was left in the return register and could report
      a spurious failure. It now returns 0 (the head's errors surface through
      the following sync). Surfaced by the graph experiment above, but present
      in every build before it.

- [x] grouped expert kernels for 4-8 rows
      (`gk_moe_rows_grouped`, enabled after dedicated scratch fix: +2.5%
      `dflash-gen` `code`, +2.7% `batch-gen` `users4`);
      adaptive depth from measured costs.
- [x] context 1 to 32,768 tokens, prompt and answer (2026-12-24). Past 2,048
      a decode row reads its best 512 blocks of 4 keys, on Gufo's decode
      route (IndexerDecodeFused, SelectBlocks, 8-way split attention). Long
      prompts are read in passes of 2,048 to 4,096 rows into each layer's own
      caches; prompts under 1,024 by 8-row decode passes.
      - spec-check at 1,024, 2,044 (crossing) and 12,000: bit-identical.
      - decode-check at 1,500 to 29,000: same top token, KL <= 0.0008.
      - a code hidden ~14,000 tokens back is recalled; spec output equals
        plain greedy at 6,628 and 15,977 tokens.
      - decode costs the same at depth: 19-20 ms/token at 16k.
      - text splits from Gufo's at 5 of 5 prompts within 3-68 tokens. Gufo's
        own log-probability gap there: 0.0, 0.05, 0.12, 0.14 and 0.71 (d6,
        6,660 tokens). The last is not settled against the CPU reference.
      - prompt time, ours (with draft catch-up) / Gufo: 1.2k 0.76-0.82 / 0.39
        s; 6.6k 3.5-4.0 / 2.2-3.7 s; 16k 7.9-10.0 / 5.5-5.7 s; 385 tokens
        1.7-2.1 / 0.2 s.
- [x] prompt speed (2026-12-24), prompts of 96 rows and up now read by
      prefill (they took 8-row decode passes; under 96 still do):
      - n-gram rows and embeddings decoded once on the host (nibbles decoded
        twice before); one pass over the tokens instead of runs of
        ngram_embeddings; the next pass's table reads start while the
        current one runs.
      - the draft block's prompt catch-up writes only keys and values, on the
        wide kernels (was: 8-row passes through the whole layer).
      - 4,096-row passes instead of 2,048 (a pass reads every weight once).
        A last pass under 1,024 borrows rows from the one before, at a
        multiple of 4.
      times, prompt only (passes in brackets), Gufo on the same texts:
        19   0.30-0.39 s (-)          [Gufo refused: prompt under a pass]
        385  0.32-0.54 s (0.27)       Gufo 0.19 s
        1,230 0.54-0.66 s (0.53-0.58) Gufo 0.39 s
        1,552 0.88-0.98 s             Gufo 0.49-0.51 s
        6,628 3.5-4.0 s (3.3)         Gufo 2.2-3.7 s
        15,977 6.5-7.1 s (6.0-6.5)    Gufo 5.5-5.7 s
      CPU load 10-14 from other sessions throughout; runs of one prompt swing
      30%. Was 1.7-2.1 s at 385 tokens and 7.9-10 s at 16k.
      Checks: all 29 tests pass; decode-check at 12,000 and 29,000 tokens
      keeps its KL (0.000454, 0.000781) exactly, so the split change leaves
      the arithmetic alone; s300's text now matches Gufo's for 91 characters
      after 21.
- [x] host prompt time (2026-12-24, quiet: load 1-9): n-gram rows decoded
      once (duplicates copied from the same decoded row), embedding rows
      hinted together and decoded once: host part of prompt, 385 tokens
      169 -> 36-74 ms; 1,230 tokens ~170 ms; 16k 129 ms. Prompt now 297-335
      ms at 385, 688-725 ms at 1,230, 6.4-6.8 s at 16k; outputs identical,
      decode-check KL unchanged.
- [x] profile of a 1,230-token prefill (rocprofv3, runs/long-context/
      profile-1230.txt): 1,217 kernels in 465.6 ms wall, 419.1 ms busy.
      Routed experts 34% (pair Q5_K 8.2, pair Q4_K 12.4, down Q5_K 4.7,
      down Q6_K 9.0), dense F16 GEMMs 26%, GDN 7.1%, combines 13.4%,
      W8A8 6.2%, attention 2.3%. Same recipes as Gufo's; routed share is
      higher than at 4,096 tokens because 128-row tiles pad small buckets.
      passes measured 562 ms, so ~97 ms of the "pass" is host work inside
      prefill_pass (embedding rows, n-gram rows, uploads) before the GPU
      starts; Gufo reads n-gram rows during the prompt.
- [x] token embeddings on the device, as Gufo keeps them: token_embd
      (IQ4_NL) re-encoded once per run as Q8_0 (exact) and uploaded, rows
      gathered by EmbedTokens into the residual (4 streams) or the draft
      block's input (1 stream). Host embedding was 67 ms at 1,230 tokens
      and ~660 ms over a 16k prompt. Outputs identical; decode-check KL
      unchanged (0.002245 / 0.000454). Prompt times (load 4-7):
      385 tokens 356-424 ms (passes 244-330), 1,230 833-957 (passes
      481-496), 16k 5.75-6.14 s (passes 5.61-5.75); Gufo 0.19-0.20 s,
      0.39-0.44 s, 5.5-5.7 s.
- [x] prompt host work overlapped with the GPU:
      - n-gram rows (and next-pass fadvise hints) are read after layer 0 is
        launched, before layer 1 which is the only reader of ple_emb.
      - expert-count download is async into pinned memory right after the
        router, and the tile map is uploaded async from pinned memory, so
        the host waits only for the counts, not for the shared expert
        (Gufo's RouteHints protocol).
      A/B in a quiet window (no foreign GPU clients, load 3-4; two
      interleaved rounds per prompt; passes is prefill_pass+sync inside
      spec-gen, the stable number):
        s300 (385 tok) passes ms: ngram-only 236.9/345.8, +async counts/tiles
          232.7/232.2; whole prompt 322-445 ms (passes 232, head etc. rest).
        code (1,230 tok) passes ms: ngram-only 511.4/556.7, +async
          464.4/458.5 (about 13% faster); whole prompt 566-677 ms.
        needle (15,977 tok) final: passes 5,680 ms, prompt 5,802 ms.
      Tried and reverted: running the shared expert on a non-blocking side
      stream beside the routed experts (Gufo SideLaunch / SharedExpert)
      was slower here: code passes 587/700 ms vs 464/458 ms serial, s300
      passes 244/250 vs 233/232. Both read weights heavily; serial wins on
      this machine, so the side-stream code is removed.
      Verified final: decode-check KL unchanged at 1024 (0.002245) and
      12,000 (0.000454); spec-gen outputs identical on 385, 1,230 and
      15,977 tokens (different 0); no kernel-log events; 29/29 tests.
      Gufo quiet reference: 385 0.19-0.20 s, 1,230 0.39-0.44 s, 15,977
      5.5-5.7 s. Prompt whole time still noisy (load 3-8); passes is the
      reliable comparison.
- [x] prompt speed: prefill buffers and kernel warm-up moved out of the
      timed prompt into model setup in spec-gen:
      - `alloc_bufs` was inside the timed region (about 85-120 ms of
        hipMalloc for activation scratch per spec-gen run); now allocated
        before c0, as an engine does at load.
      - a 96-token prefix is prefilled once before c0, loading the lazy
        HIP kernel modules that the first prompt otherwise paid (~51 ms in
        the trace: kernels_gemm 32.7, mmq quantize/head 9.9, kernels_gdn
        4.1, kernels_select 2.0, kernels_routed_gemm 1.6). The real pass
        starts at 0 and rewrites every state the warm-up touched: outputs
        identical on 385, 1,230 and 15,977 tokens.
      Measured (load 9-11, GPU quiet): s300 prompt 211.8 ms (passes 198.4),
      code prompt 464.3 ms (passes 459.0), needle prompt 5,787 ms (passes
      5,782). Before: s300 325, code 602, needle 5,802. Whole prompt is
      now within 3-13 ms of `passes`.
- [x] n-gram host path fused and deduplicated (model.blood ngram_range):
      one pass stores each slot's row and builds the dedup hash table,
      then hints/reads/decodes only distinct rows and copies the rest.
      The old path warmed every slot (16 rows/token) and then recomputed
      and hashed the same rows: distinct rows are 88.8% at 385 tokens,
      50.7% at 1,230, 65.1% at 15,977 (49% duplicates on code). Paired at
      1,230 under load 16-17: passes 505.7/488.9 ms before vs
      467.0/467.2 ms after (~30 ms saved); outputs identical on 385/1,230/
      15,977; decode-check KL 0.002245 unchanged; no kernel events.
- [ ] prompt speed remaining: trace of the pre-warm build showed 396.5 ms
      GPU busy at 1,230 tokens. A CPU-only ngram_range benchmark (scratch
      build, reps=5 warm) now takes 4.9 ms at 385 tokens, 12.5 ms at
      1,230 and 228.7 ms for 15,977 rows (vs layer0 ~53 ms at 1,230), so
      the n-gram host path should no longer be exposed past layer 0.
      Replacing read_exact_at with a reused row buffer via CMem.pread was
      bit-identical but slower (18.1 ms at 1,230), rejected.
      Clean final measurement (watcher, GPU idle, CPU load 4-7, 38 GB
      available): s300 prompt 199.9 ms (passes 195.0), code (1,230) 429.1
      ms (passes 425.1), needle (15,977) 5,470.2 ms (passes 5,457.6);
      outputs identical on all three. Against the earlier Gufo quiet
      references (190-200 / 390-440 / 5,500-5,700 ms): level at 385,
      at/near the low end at 1,230, and faster at 16k. A Gufo trace for
      a like-for-like kernel diff is blocked (rocprofv3 preload breaks
      the container).

- [x] Re-pin Gufo from 072d5398 to 7490bb1e (Dec 23 bit-exact prefill
      kernels, screened-head draft API): build.sh adds kernels_regw_gemm and
      q6k_head_screen; shim.cpp adapts Argmax/ArgmaxConfidence to
      SelectDraftToken (draft row token+confidence) plus PenalizedArgmax
      (verification rows split at Gufo's 7-row cap, 2D gather of ids) and
      drops GatedDeltaNet's removed next_output_weights argument; mtp.blood
      scratch enlarged. Tiny synthetic GPU test: 8-row argmax ties and draft
      token/probability PASS. Full-model verification (quiet window, load
      6.8): outputs identical on 385/1,230/15,977; decode-check KL 0.002245;
      prompt 198.0 / 431.3 / 5,407.6 ms (passes 192.6/418.2/5,403.6); no
      kernel events. Gain over the old pin is 1-2% (our padded row stride
      already avoided Gufo's 4 KiB pitch issue); still retained.

- [x] rebuilds: the Gufo checkout moved on to 87d79697, but nothing under the
      paths we compile changed since 7490bb1e. `build.sh` now compares those
      paths with the pin instead of HEAD.
- [x] MoE candidates benched (`moe-bench`, README): Gufo's current route
      stays. Short prompts are bandwidth-bound in the expert steps, so a
      faster kernel cannot help there; reading fewer bytes can.

- [x] Screened Q6_K head for greedy verification (Gufo planar head):
      load_head converts output.weight in place with q6_Kp_convert (bit-
      identical full logits kept for prompt/decode-check/draft via
      qk_head_q6k wrapper) and allocates the sketch; spec-gen verification
      rows use q6_Kp_screen_head_preq (top=1, span=0) and read the mapped
      kept entries from Blood; incomplete screens fall back to full head.
      Synthetic GPU test: planar full logits bit-diff 0 for 2 rows, screen
      top-1 matches argmax both rows. Full model: outputs identical on
      385/1,230/15,977, decode-check KL 0.002245, no events. Paired code
      prompt (spec-gen 128 tokens): r1 old full head 70.45 t/s vs screen
      80.13 t/s (+13.7%), r2 81.22 vs 83.18 t/s (+2.4%, load drifting);
      outputs identical. More A/B rounds desirable but screen retained.

- [x] Grouped-expert verification (RouterFused groups for 4..8 rows,
      qwen4exp_mmq_moe_gated_vec_routed + moe_down_vec_masks) bound as
      gk_moe_rows_grouped: outputs identical on 385/1,230/15,977, but a
      3-round A/B (256 tokens, code/readme) was neutral to slower (code
      88.3/88.5/87.4 per-slot vs 86.9/87.2/76.7 grouped t/s), so it is
      not called. RouterFused refuses groups outside 4..8 rows.

- [x] Wide verification (ROWS 16, SEG 8; Gufo's ForwardWide): dense
      projections over all rows, mixers/GDN/attention/experts per 8-row
      segment, second segment with its own snapshots and saved start state.
      Copies run up to 15 tokens. VERIFIED on GPU 2026-12-24: spec-check
      widths 1..16 PASS (bit-identical, every rollback), outputs match plain,
      copy-heavy prompts +9-67%, code unchanged. See "wider copies" above.

- [x] BF16 prefill residual between combines (`res16`, Gufo's
      `bf16_prefill_residual`): `gk_combine_mixer` and `gk_combine_moe_next`
      read/write BF16 `s.res16` from layer 1 output through layer 39 input,
      with `gk_expand_res16` before layer 39's final MoE combine and when
      saving `keep` rows in `prefill_pass`. VERIFIED on GPU 2026-12-25:
      `blood test` 29/29 PASS; `spec-check` N=1024 widths 1..16 PASS
      (bit-identical, every rollback); `decode-check` N=1024 top1=1/1
      (6507, KL 0.002245 -> 0.014607); `model resident` A/B (median of 7
      reps, idle GPU): N=2048 603.4 -> 593.6 ms (3,394 -> 3,450 t/s, +1.65%),
      N=4096 r1 1,127.7 -> 1,107.5 ms (3,632 -> 3,698 t/s, +1.82%), r2
      1,156.8 -> 1,148.2 ms (3,541 -> 3,567 t/s, +0.73%), same top-1 at both
      lengths and identical 8-token continuations on N=2048 and N=15977
      (`needle.i32`). The KL rise is the point of the change, not a defect:
      the residual is rounded to BF16 between combines, so prefill and the
      F32-residual decode path differ by 0.0146 nats while both keep the same
      top-1 and identical generated text on every prompt tested. For scale,
      Gufo's own int8 activations score 0.037 against Gufo's f32 CPU
      reference, so the residual sits inside the engine's existing rounding
      budget. Gufo ships this path by default (`bf16_prefill_residual`), so
      turning it on also makes the two engines' arithmetic match.

- [x] Screened Q6_K head in plain decode (`decode-gen`, 2026-12-25): the
      captured HIP graph now covers only the 40 layers (`decode_layers`), and
      `decode_heads` runs eagerly after the graph with its host sync and
      kept-list scan (eliminating both the full Q6_K head GEMV and the 1 MB
      D2H logit copy + CPU argmax). VERIFIED on idle GPU (2 interleaved rounds
      vs `bf16res`, N=1024 K=128): bit-identical generated tokens across all 8
      runs (`0f3d8b88`, 125/128 teacher-forced prefill agreement); `graph=1`
      whole-token mean 53.05/51.30 -> 58.38/57.56 t/s (median 18.81/18.52 ->
      17.12/17.11 ms, device step 18.33/17.98 -> 16.84/16.83 ms, argmax 0.23
      -> 0.00 ms); `graph=0` median 18.60/18.97 -> 17.48/17.41 ms. Matches
      Gufo 0.45.0's plain decode (58.9/57.5 t/s on N=1024 K=128).

- [x] Prefill side-stream shared-expert overlap (Gufo's `DefaultMoeFfn`
      `side_stream_` fork/join): TRIED, not used (2026-12-25). Overlapped
      `sh_gate`/`sh_up`/`swiglu_half`/`sh_down` on a non-blocking side stream
      with `route_tiles`/`compact`/`moe_gated`/`moe_down` on the main stream.
      `model resident` N=1024 (2 interleaved rounds, 5 reps): bit-identical
      logits (`logits_hash=8366448455846534915`), but neutral/slightly slower
      (320.5/334.9 -> 322.3/353.3 ms) due to unified DRAM contention. Reverted.

- [x] Solo-greedy per-proposal draft gate in `spec-gen` (Gufo's
      `kMtpAloneGateProbability = 0.75F`, 2026-12-25): keep each draft already
      computed by `mtp_draft` instead of discarding it on low chain confidence,
      then stop extending the chain once a proposal's probability falls below
      `conf` percent (`depth=5, conf=75`). VERIFIED on GPU (2 interleaved
      rounds vs `depth=3, conf=40`): bit-identical outputs across all 4 prompts
      (`code`, `readme`, `t1088`, `edit`); `readme` 131 -> 118 passes (1.95 ->
      2.17 tok/pass, 80.5/79.3 -> 85.3/84.1 t/s, +6%), `code` 117 -> 111 passes
      (2.18 -> 2.30 tok/pass, avg 84.8 -> 86.3 t/s, +1.8%), `t1088` 67 -> 64
      passes (1.90 -> 1.98 tok/pass, avg 76.6 -> 77.4 t/s, draft 2.86 -> 2.15
      ms/pass), `edit` 21 passes (12.76 -> 12.81 tok/pass, 234.8 t/s).

GPU SAFETY: a deliberate-bug run (2026-12-24 11:40) wrote 12,000 tokens' block
keys into prefill's 4,096-row scratch and reset the whole GPU. Planted bugs
that touch a kernel pointer must stay inside the buffer it replaces.

## DFlash2 (single user, `dflash-gen`)

- [x] Gufo's DFlash2 block drafter bound through `dflash2_shim.cpp` (Gufo's
      `dflash2.hip` built with `-target-feature -real-true16`: ROCm 7.2.4's
      true16 lowering emits illegal `_lo16` operands on gfx1151). Target
      features: FP16 `hc_mixed` at layers 20/24/28/32/36 in prefill and in
      the graphed verify pass. The drafter is opened on the raw Q6_K head
      before `head_planarize` (opened after, every draft was rejected).
- [x] Two-round A/B on code/readme/s300 (2026-12-25, GPU to ourselves, CPU
      load 1-8 from other sessions; outputs identical in all 24 runs):

      | config | code | readme | s300 |
      |---|---:|---:|---:|
      | baseline (verify 7, full vocab) | 122.1 | 94.8 | 125.5 |
      | trim verify width | 134.4 | 98.0 | 131.5 |
      | draft vocab 98,304 | 114.9 | 93.3 | 140.8 |
      | both (default) | 129.4 | 100.8 | 143.1 |

      Trimming picks the verify width that maximizes expected tokens per ms
      from the draft confidences (cost model 19 + 1.9 ms per row); it cuts
      verify by 3-5 ms/pass at almost no acceptance cost. The 98,304-row
      draft vocab (Gufo MTP's prefix) cuts draft time 20-35% and accepted
      the same drafts. Single rounds swing up to 15% (code 121 vs 137), so
      the code ordering between "trim" and "both" is inside the noise.
- [x] Same-window scoreboard vs Gufo 0.45.0 DFlash2 (3 rounds, 36 runs:
      `tools/scoreboard.py $TMPDIR/gh/board2 $TMPDIR/gh/wide64 3
      'gufo dflash2,vein dflash'`, 1 run flagged foreign; medians in tok/s):

      | prompt | gufo dflash2 | vein dflash | ratio |
      |---|---:|---:|---:|
      | code   | 154.8 | 124.6 | 0.80 |
      | readme | 108.0 |  96.0 | 0.89 |
      | docs   | 335.5 | 359.0 | 1.07 |
      | edit   | 358.5 | 378.0 | 1.05 |
      | s300   |  99.3 | 137.4 | 1.38 |

      `code` and `readme` are the real remaining deficits. Note `code`
      round-0 Vein used the pre-trim/prefix binary (124.3); the new binary
      gave 124.6 and 129.9, so the defaults help code only ~4%.
- [x] Verify cost per fixed width (shape `code`, 128 tokens, pre-warmed
      graphs, `fixed_w` = drafts, `depth+1` = one row; ms per pass):
      rows 1..8 = 17.8, 20.9, 22.2, 24.4, 27.4, 27.1, 29.7, 32.7 (row 8 under
      load 11; single runs, ±0.5). Slope ≈ 2.0 ms/row, fixed ≈ 17.8 ms.
      Gufo's model table (`Dflash2PolicyTable`, Qwen4 traits.cpp) is
      15.4..28.1 (slope 1.81, fixed 15.4): ours is ~2.3 ms fixed + ~0.2
      ms/row slower, but that table may predate Gufo's newer kernels and its
      exact inclusion (head screen) is not documented.
- [x] Pre-warm graph capture before the timer (`dflash-gen`): captures
      verify graphs for rows 64/32/16/8..2 at position 0 right after load
      (eager pass first at the largest width so mmq scratch pools settle,
      capture in descending width order so recorded pointers stay valid),
      then zeroes conv/state/ple/ring/blocks and lets the prompt pass
      overwrite the rest. Removes per-width HIP graph instantiation from the
      timed loop; all widths 1..8 now produce identical token hashes
      (`ids=35c4dc0e` at K=128). Lazy-vs-prewarm timing A/B is queued
      (`$TMPDIR/gh/diag/run.sh`, blocked on other sessions' CPU/GPU jobs).
- [x] Port of Gufo's calibrated long-run-rate width rule
      (`d2_width_at_rate`, priors + per-bin acceptance + rate EMA) behind
      `pol=1`, with `fixed_w` diagnostic override. A/B (pol 0 vs 1) queued.
- [x] Pre-warmed graphs A/B (2 interleaved rounds, clean; `lazy` = wide64
      before pre-warm, `prew` = diag with pre-warm; same hashes
      `1a132810`/`826e3a2c`/`5701d067`, zero kernel events):

      | prompt | lazy tok/s | prew tok/s | lazy verify ms | prew verify ms |
      |---|---:|---:|---:|---:|
      | code   | 113.3 / 132.0 | 145.1 / 145.1 | 35.4 / 28.7 | 26.9 / 27.1 |
      | readme | 101.6 / 103.1 | 109.8 / 110.1 | 26.4 / 25.6 | 24.4 / 24.3 |
      | s300   | 139.3 / 140.2 | 155.1 / 147.4 | 32.4 / 32.3 | 29.0 / 30.6 |

      Closing ~10-30% of `code`/`s300`: width-varying graph instantiation had
      been inside the timed loop every run (Gufo's server keeps its graphs
      across requests).
- [x] Calibrated width policy A/B (`pol=0` raw rate rule vs `pol=1` Gufo's
      long-run-rate + priors; 2 rounds, same hashes): `code`
      149.5/143.7 vs 145.2/147.8 (tie, drafts 266 vs 303, verify 25.5 vs
      26.9), `readme` 110.6/110.1 vs 111.4/111.8 (+1.1%), `s300`
      147.9/150.2 vs 150.9/153.1 (+2.0%). Default now `pol=1`.
      Drafter graph pre-warm (one `D2.propose` at the decode position before
      the timer) added on top: `code` 144.9, `readme` 111.3, `s300` 158.2
      (one run each, hashes unchanged).
- [x] Gufo 0.45.0 DFlash2 draft stats (`/v1/completions` timings, one clean
      round on `board3`): `code` rounds 61, draft_n 251, accepted 193
      (4.11 drafts/round, 76.9%), no lookup; `readme` 91 rounds, 262, 153;
      `docs` lookup 233/233; `edit` lookup 232/232; `s300` lookup 22/36.
      Vein `pol=1` on code: 63 rounds, 266 drafts, 197 accepted (74.1%):
      same tokens/pass (4.13 vs 4.20); remaining gap is ~1 ms verify +
      ~0.5 ms draft per pass (Gufo per-pass 27.0 ms, Vein 28.2 ms after the
      grouped-MoE change below).
- [x] Grouped 4..8-row MoE route enabled (2026-12-25): `gk_moe_rows_grouped`
      had an out-of-bounds scratch base (`groups + slots*256 floats`, ~102 KB
      for n=8 against a 73 KB `d.rgroups`) — that made the 2026-12-24 A/B
      read neutral/slower. Now a dedicated 64x576-byte scratch and the masks
      at `groups + slots*kRouterDownOffset`; `RouterFused(..., d.rgroups)` +
      grouped gate/up + down masks for gate types Q4_K/Q5_K and down
      Q5_K/Q6_K, `n` 4..8. Clean 3-round A/B on `code` (load 2.5-3, same
      hash `1a132810`, zero kernel events): 145.6/140.3/142.7 ->
      **148.8/144.1/146.3 tok/s** (+2.2/+2.7/+2.6%); verify 25.8/26.7/25.5
      -> 24.8/26.0/25.5 ms/pass.
- [x] Kernel trace of a fixed-width `code` verify run (`rocprofv3
      --kernel-trace`, `$TMPDIR/gh/diag/prof`): per-pass kernel time is
      dominated by dense Q8 GEMV (~7.6 ms), MoE gate/up (~8.4), MoE down
      (~5.0), fused mixers (~5.0), GDN (~1.5), attention (~0.9), head screen
      (~0.9), i.e. the same bandwidth-bound kernels Gufo runs; no single
      host-side inefficiency remains.
- [x] Pre-warmed verify graphs for `spec-gen` (MTP) in `mtp.blood`, matching
      `dflash.blood` (pre-capture widths 64, 32, 16, 8..2 before prompt,
      zeroing state afterward). 2-round interleaved A/B (`specnopre` vs
      `specpre`, identical token hashes `0b1db13a`/`322cfa8b`/`f424ac4e`,
      `rc=0`):
      - `code`: 89.5/88.5 -> **94.7/89.5 tok/s** (earlier r0: 89.7 -> **95.1**;
        verify 22.6/23.2 -> 21.6/22.9 ms/pass)
      - `readme`: 86.0/88.7 -> **90.3/90.8 tok/s** (+5.0/+2.4%; verify
        22.1/21.5 -> 21.0/20.9 ms/pass)
      - `s300`: 100.1/103.4 -> **106.4/102.6 tok/s** (r1 +6.3%, r2 noise;
        prompt catch-up drops 8.7-32.6 -> 2.7-2.8 ms)
- [x] Multi-user batch decode & batched MTP (`gufo_host/host/batch.blood`):
      - Grouped 4..8-row MoE + pass-0 graph instantiation in `batch-gen`
        (`users4` & `users8`, `N=1024 K=128`, identical hash `40b93ff0`):
        `users4` 148.3 -> **152.3 tok/s** (+2.7%, vs Gufo off 149.4);
        `users8` 214.8 -> **216.6 tok/s** (vs Gufo off 215.7).
      - Batched MTP catch-up and drafting (`mtp_pass_batch`) in
        `batch-spec-gen`: replaces `b` per-session MTP passes for catch-up
        (padding to `w` rows on static `AttentionBatch` tables and compacting
        each session's last kept row before the FFN) and `b` per-session MTP
        passes per draft step with 1 batched pass each (with grouped MoE for
        `b` in 4..8). Clean paired A/B (`specpre` vs `batchmtp`, identical
        acceptance & teacher-forced agreement):
        - `users4 depth=2`: `draft+catchup` 8.38 -> **4.27 ms** (2.0x),
          aggregate 180.9 -> **190.6 tok/s** (+5.4%, 94.8% of Gufo mtp 201.1)
        - `users8 depth=2`: `draft+catchup` 12.40 -> **6.10 ms** (2.0x),
          aggregate 240.9 -> **260.8 tok/s** (+8.2%, 96.5% of Gufo mtp 270.1)
        - `users8 depth=3`: `draft+catchup` 20.37 -> **10.45 ms** (2.0x),
          aggregate 178.5 -> **217.6 tok/s** (+21.9%)
      - Wired `batch-spec-gen` (`depth=2`) into `tools/scoreboard.py` for
        `vein spec` `users4` and `users8`.
- [x] Multi-user DFlash2 speculative decode (`batch-dflash-gen`,
      `gk_d2_clone_session` in `dflash2_shim.cpp` + `run_batch_dflash_gen` in
      `batch.blood` + `d2_capture_feat` in `decode_layer_batch_spec`):
      per-session DFlash2 KV rings sharing weights/scratch, verifying `b * w`
      rows in one HIP graph. Teacher-forced prefill agreement `508/512`
      (`users4`) and `1016/1024` (`users8`), `rc=0`:
      - `users4 depth=3` (`r=16`, clean load 2.8): **215.5 tok/s**
        (`3.25 tok/sess/pass`, verify 51.8 ms, draft+inject 7.9 ms)
      - `users8 depth=2/3` (heavy host CPU load 26-42): **235.4 / 233.5 tok/s**
        (`2.60 / 3.25 tok/sess/pass`, draft+inject 15.2 / 15.8 ms; sequential
        per-session `D2.propose` is the main remaining gap vs Gufo 251 / 313).
      - Batched HIP-graphed `gk_d2_propose_batch` (all `b` sessions through
        the 5 DFlash2 layers, `AttnBatch`, Q2_K/Q6_K head, and `SelectBatch`
        in one graph): paired A/B (`batchd2` vs `batchd2p`, `rc=0`, exact
        `508/512` and `1016/1024` teacher-forced agreement):
        - `users4 depth=3` (`r=16`): `draft+inject` 8.41 -> **3.65 ms** (2.3x),
          aggregate 196.2 -> **207.5 tok/s** (load 7.2)
        - `users8 depth=2` (`r=24`): `draft+inject` 16.90 -> **4.91 ms** (3.4x),
          aggregate 208.2 -> **270.7 tok/s** (+30.0%)
        - `users8 depth=3` (`r=32`): `draft+inject` 19.52 -> **5.60 ms** (3.5x),
          aggregate 246.8 -> **270.1 tok/s** (+9.4%)
      - Wired `batch-dflash-gen` (`depth=3`) into `tools/scoreboard.py` for
        `vein dflash` `users4` and `users8` (all scoreboard cells now populated).
- [x] Adaptive per-session DFlash2 widths in `batch-dflash-gen` (2026-12-26):
      ported Gufo's `ChooseDflash2BatchWidths` / `Dflash2Costs` / per-session
      `Dflash2Calibration` (`choose_dflash_widths`, `d2_batch_verify_ms`,
      `d2_batch_draft_ms`) to `batch.blood`, proposing all `depth=7` drafts via
      one `D2.propose_batch` and verifying variable per-session widths `w_s =
      1 + k_s` packed into `r = sum w_s` rows (eager launches, per-pass host
      tables `gk_gdn_batch_set_host`/`gk_attn_batch_set_*_host` copied to
      device tables, `decode_layer_batch_spec_var` with per-session `offs`/
      `ws_s`). Calibration observes accepted drafts plus the first rejected
      one (matching Gufo's `stats.drafted`/`seen` rule); kept `fixed=1` CLI
      flag for fixed-width A/B. Verified `508/512` (`users4`) and `1016/1024`
      (`users8`) teacher-forced agreement (`rc=0`, 0 kernel events; clean GPU,
      load 2.6-3.0):
      - `users4 depth=7`: **249.7-259.9 tok/s** (board median Gufo 250.5,
        clean run 225.7), `3.90 tok/sess/pass`, `drafts accepted 476/543
        (87.7%)`, verify 56.0-58.3 ms, draft 3.1-3.3 ms.
      - `users8 depth=7`: **313.3 tok/s** (board median Gufo 313.6, clean run
        300.2), `3.66 tok/sess/pass`, `drafts accepted 937/1020 (91.9%)`,
        verify 85.6 ms, draft 5.35 ms.
      - `batch-spec-gen` fixed-width wrapper regression-checked (`32/32`
        agrees, rc=0).
      - Scoreboard now passes `depth=7 prefix=98304 fixed=0` for `users4`/`users8`.
- [x] Same-window DFlash2 scoreboard (`board5`, 1 round, 0 shared-GPU runs,
      2026-12-26 12:50-13:01): `vein dflash` beat `gufo dflash2` on all 7
      cases (`code` 141.9 vs 117.4, `readme` 108.9 vs 69.7, `docs` 355.0 vs
      188.2, `edit` 353.8 vs 239.5, `s300` 145.0 vs 74.6, `users4` 254.6 vs
      174.9, `users8` 317.1 vs 236.9). Caveat: Gufo's absolute numbers in this
      window ran ~25-30% below its earlier `board`/clean medians despite
      identical draft counts (e.g. `code` 61 rounds / 251 drafts / 193
      accepted), so use `vein` 141.9 / 254.6 / 317.1 against Gufo's baseline
      medians (144.8 / 250.5 / 313.6) for a conservative comparison.
- [x] Refreshed end-to-end scoreboard on merged `main` (2026-12-28, 1 clean
      round, 28 runs, 0 shared-GPU runs, Blood FFN+dense+W8A8 enabled):
      `tools/scoreboard.py OUT HOST 1 "gufo mtp,vein spec,gufo dflash2,vein dflash"`
      with `VEIN_BLOOD_FFN_DIR`/`VEIN_BLOOD_DENSE_DIR` set to the host build.
      Single-user 256-token decode (tok/s): `code` Gufo MTP 109.0 / vein spec
      92.2 / Gufo DFlash2 160.5 / vein dflash 140.1; `readme` 98.7 / 87.4 /
      102.6 / 109.0; `docs` 323.2 / 336.0 / 312.8 / 206.5; `edit` 358.7 / 370.3
      / 361.5 / 372.7; `s300` 101.4 / 80.0 / 93.9 / 85.8. Multi-user 128-token
      streams (aggregate tok/s): `users4` 202.5 / 194.7 / 250.6 / 229.9;
      `users8` 270.1 / 226.6 / 315.8 / 297.6. Teacher-forced agreement:
      vein spec `511/512` and `1018/1024`, vein dflash `511/512` and
      `1018/1024`. This is a single-round snapshot; earlier `board5` DFlash2
      numbers came from a different clock window. A quiet-window recheck of
      solo `vein dflash` on `docs` measured 303.9 / 352.4 / 346.6 tok/s over
      three runs, so the 206.5 scoreboard figure was clock-limited.
- [x] Per-session prompt lookup copies in multi-user `batch-dflash-gen`
      (2026-12-26): added `find_copy_min` / `COPY_LONG_MIN = 24` in
      `lookup.blood` and per-session `resumes` + `copy_trust` EMA (0.7/0.3,
      gating `resume` behind `copy_trust >= 0.5`) in `batch.blood`, matching
      Gufo's long-match rule for strong DFlash2 drafters (12-token matches
      false-triggered on `code.i32` at 12% acceptance and cost 22 tok/s; 24-
      token gating eliminates false triggers). Skips `D2.propose_batch` when
      all sessions copy, excludes copy sessions from DFlash2 calibration, and
      commits copy widths inside `choose_dflash_widths`. Added optional CLI
      `[copy 1]` flag. Clean GPU A/B (`copy=0` vs `copy=1`, exact teacher-
      forced agreement on every case):
      - `docs` (`N=1370 B=4 K=128`): 222.8 -> **245.2 tok/s (+10.0%)**,
        `3.27 -> 3.59 tok/sess/pass`, `copied 406/413 (98.3%)`, `507/512` agrees.
      - `edit` (`N=1073 B=4 K=128`): 272.0 -> **290.8 tok/s (+6.9%)**,
        `4.89 -> 5.52 tok/sess/pass`, `copied 588/588 (100.0%)`, `508/512` agrees.
      - `code` (`N=1024 B=4 K=128`): 253.3 -> **253.8 tok/s**, `copied 0/0`,
        `508/512` agrees; `B=8`: 317.5 -> **318.6 tok/s**, `copied 0/0`,
        `1016/1024` agrees.
      - Follow-up input overlap: dropped per-pass `seqs` cloning (`look_id`)
        and overlapped `ngram_row` reads + `d.ple_emb` upload behind layer 0's
        GPU execution (before layer 1's PLE): unhidden host prep fell from
        ~1.5-1.6 ms/pass to ~0.48-0.51 ms/pass (`users4` 251.9, `users8`
        319.6-333.0 tok/s, exact agreement `508/512` / `1016/1024`).
- [x] Screened Q6_K draft head in `batch-spec-gen` (`b2ce5a4`) and clean
      re-measurement of `vein off` and `vein spec` (2026-12-26, 0 foreign GPU
      clients except `batch-gen` where a concurrent Vulkan bench did not
      prevent full parity):
      - `batch-gen` (`vein off`): `users4` **150.2 tok/s** (Gufo 149.4),
        `users8` **215.7 tok/s** (Gufo 215.7) — exact parity after grouped MoE.
      - `spec-gen` (`vein spec`): `code` **95.95**, `readme` **87.44**, `docs`
        **374.87**, `edit` **330.13**, `s300` **103.56** tok/s.
      - `batch-spec-gen` (`vein spec`, `depth=2`, screened head): `users4`
        **192.75-193.2 tok/s** (Gufo 201.1; `depth=3` 184.7, `depth=4` 158.3),
        `users8` **260.9-262.7 tok/s** (Gufo 270.1; `depth=3` 223.3, `depth=4`
        176.6). Also tested adaptive per-session confidence-gated MTP depths
        (`depth=3..4`, `conf=75/80`, eager variable-width verify): exact
        teacher-forced agreement (`508/512`, `1016/1024`), but slower than
        fixed HIP-graphed `depth=2` (`users4` 184.2 / 175.1, `users8` 244.7 /
        234.4) because each extra autoregressive MTP draft step costs +2.5-3.0
        ms for only +0.07 tok/sess/pass; rejected and reverted.

- [x] Long-context multi-user speculative decode (2026-12-26): removed the
      `n + k + w <= 2048` limit from `batch-spec-gen` and `batch-dflash-gen`.
      `decode_layer_batch_spec` and `mtp_pass_batch` now detect sessions whose
      current position passes 2,048 and fall back per session to
      `attn_prepare` + `index_fused` + `attn_rows` (same sparse path as
      single-stream wide decode), keeping shared batched projections, MoE and
      MTP/DFlash proposal; `batch-spec-gen` runs eager (no graph capture) when
      long. Verified on `n=2200` (tokens from `long.i32`, `b=2`, `k=16`,
      `depth=2`, `rc=0`, 0 kernel events): `batch-spec-gen` 31/32 and
      `batch-dflash-gen` (adaptive widths) 31/32 teacher-forced agreement,
      105.7 / 131.6 aggregate tok/s; short-context `N=1024 B=4 K=16` regression
      unchanged (63/64 agrees each, 185.6 / 187.1 tok/s).
      - [x] Sparse graph replay for `batch-spec-gen` (2026-12-28): added
        `gk_attn_rows_graph`, which calls Gufo's `SelectBlocks` with a fixed
        `max_blocks = mask_words * 32` grid and `live_blocks = 0` so the live
        range comes from the device position pointer and a captured graph can
        replay as positions advance. `batch-spec-gen` now captures graphs when
        every session is sparse (`min_pos + w > 2048`) as well as when all are
        dense (`n + k + w <= 2048`), keeping the boundary band eager. Verified
        on `N=2200 B=2 K=16 depth=2`: same generated IDs and 31/32
        teacher-forced agreement as eager, verify 29.65 -> 29.33 ms/pass
        (109.8 -> 110.6 tok/s aggregate, within run noise); short
        `N=1024 B=4` regression unchanged (63/64 agrees, 185.3 -> 186.6
        tok/s); no kernel events.
- [x] HTTP server speculation and screened-head greedy: optional DFlash2
      drafter argument to `blood-host serve`, confidence-trimmed 7-draft
      speculative greedy with screened head, prefilled-buffer reuse,
      screened-head greedy decode even without a drafter, CPU-embedding
      fallback (no 540 MB token table) and 16,384-token context cap.
      Verified greedy token-for-token against `dflash-gen` at short (385) and
      >2048 (3,053) token prompts and basic chat/completions/SSE endpoints.

- [x] Re-pin Gufo kernels to `b2825c1c` (2026-12-26, from `7490bb1e`):
      includes decode prefetch placement (`91065e32`) and prompt/MTP/sparse
      prefill tuning (`6a61fb5b`), plus `engine_draft_vocabulary.cpp` (engine
      only, not built here). `gufo_host/build.sh` now rebuilds cleanly against
      the current Gufo checkout. Verified same logits hash
      (`15180568559663681135` at 1024 tokens), same server greedy texts
      (` Paris. The capital of France is not`, `qling-2-mini.md) |`), no kernel
      events; prefill 1024 tokens neutral within noise (old 330.9/328.7 ms vs
      new 326.6/329.1 ms over 5 reps, interleaved).

- [x] HTTP server DFlash2 policy (2026-12-26): ported the calibrated
      per-request width policy (priors + per-bin acceptance + rate EMA) from
      `dflash-gen` into `serve.blood`; the server had still used the old naive
      `19 + 1.9*w` cost heuristic. Added per-width HIP graph replay for dense
      contexts (`n + max_tokens + 64 <= 2048`) on an explicit stream with
      prefetch disabled during capture. Verified identical greedy outputs for
      short and 1,230-token prompts across sequential requests; 128-token
      greedy request on `code` went from 86.5 to ~95 tok/s total including
      prefill (~115 -> ~128 decode-only tok/s). No kernel events; `blood
      check` and 31/31 VM tests pass.

- [x] HTTP server prompt-lookup copy verification (2026-12-26): ported
      `find_copy` + adaptive copy widths (16 -> 32 -> 64) and copy-trust
      resume into `serve.blood`'s DFlash2 loop; calibration updates skip copy
      passes, matching `dflash-gen`. Verified greedy output parity with the
      plain HTTP server on `docs` and `edit` (128 tokens; identical hashes
      `adc97cc053` / `f4192b4396`). No kernel events; `blood check` and 31/31
      VM tests pass.

- [x] HTTP server width-1 graph replay for plain decode (2026-12-26):
      `serve.blood` now always creates an explicit HIP stream and captures a
      width-1 graph for the plain greedy and non-greedy loops (for dense
      contexts `n + max_tokens + 64 <= 2048`), sharing the same per-width
      `execs`/`warmed` table as DFlash verification. Verified identical greedy
      and seeded-sample (`temperature=0.7, seed=42`) outputs before/after on
      both drafter and no-drafter servers (`8085988e76` / `3a166ea92e` hashes),
      no kernel events; `blood check` and 31/31 VM tests pass.

- [x] HTTP server GPU token embeddings in plain mode (2026-12-26): the
      no-drafter server now uploads the 540 MB Q8_0 token table via
      `spec_src` instead of using the CPU embedding fallback. Repeated
      1,230-token prompt-only requests (median of 3 warm runs): 0.486 s ->
      0.453 s (~33 ms / 7% faster); greedy outputs unchanged (`36a9e7f1c9` at
      1 token, `81e3f7d94a` at 128 tokens). Adds ~540 MB GTT to the plain
      server. `blood check` and 31/31 VM tests pass.

- [x] Server prefill scratch growth leak fixed (2026-12-26): growing `pbuf`
      when a longer prompt arrives now calls `free_bufs` (all device buffers,
      pinned route-hint buffers, and `d2_feats` via new `gk_unpinned`) before
      `alloc_bufs`; previously each growth leaked the entire previous scratch
      set. Verified increasing prompt sizes (5, 385, 1230, 1370, 1542 tokens)
      on one server process: correct outputs, no crash, no kernel events;
      `blood check` and 31/31 VM tests pass.

- [x] HTTP server context raised to 32,768 (2026-12-26): server KV/state
      allocation and all loop/prompt guards now match the engine's 32,768 cap
      (16,384 -> 32,768; ~+330 MB GTT). Verified on Qwen4: a 17,530-token
      prompt was accepted and answered in 5.97 s (~2,936 tok/s prefill),
      short greedy output unchanged (`8085988e76`), no kernel events;
      `blood check` and 31/31 VM tests pass.

- [x] HTTP server DFlash2 graph pre-warm + persistent feature buffer
      (2026-12-26): `d.feats` was allocated and freed per request while
      captured verification graphs kept its pointer; moved to a persistent
      allocation, and startup now pre-warms/captures the verify graphs
      (64/32/16 then 8..2, matching `dflash-gen`). Verified sequential short
      and 1,230-token requests: hashes unchanged (`81e3f7d94a`, short greedy
      `8085988e76`), no kernel events. `code` 128-token server request total
      1.337 s (prompt 407 ms, decode ~138 tok/s) vs previous 1.53 s (~114
      tok/s). Same-window one-round server A/B on `code` (128 greedy tokens,
      warm prompt): Gufo DFlash2 total 1.357/1.403 s, prompt 361/357 ms,
      decode 129/123 tok/s; vein server total 1.337-1.53 s (before/after
      prewarm), prompt 408-422 ms, decode 138 tok/s after prewarm.

- [x] HTTP server startup pre-warm for plain mode + width-1 capture
      (2026-12-26): plain (no-drafter) servers now also pre-warm layer kernel
      modules and capture the width-1 decode graph before listening; DFlash
      pre-warm now includes width 1 in its captured set. Verified plain and
      DFlash outputs unchanged (short greedy `8085988e76`, code-128
      `81e3f7d94a`), no kernel events; `blood check` and 31/31 VM tests pass.
      First-request wall timing could not be compared cleanly because another
      session's GPU job was active; the pre-warm strictly moves module loads
      and capture ahead of the first request.

- [x] HTTP server non-streaming `timings` (2026-12-26): added `timings` to
      `/v1/completions` and `/v1/chat/completions` responses (`prompt_n`,
      `prompt_ms`, `predicted_n`, `predicted_ms`, `predicted_per_second`),
      compatible with Gufo/llama.cpp timing fields. Verified on the short
      prompt: output unchanged (`8085988e76`), chat response includes the same
      timing keys, no kernel events; `blood check` passes.

- [x] HTTP server prompt-state reuse (2026-12-26): `sr_cache_prefix` tracks
      the previous token sequence, and when the next prompt extends it, prefill
      resumes from the cached state (recurrent/KV/PLE/DFlash ring) instead of
      resetting. DFlash stop now rolls back/injects the kept rows so the cached
      state is aligned. Exactness gate: for prompts >=96 tokens the cache is
      used only when the remaining suffix is also >=96 tokens (prefill path);
      shorter suffixes fall back to fresh prefill so cached and fresh outputs
      are bit-identical. Verified: 1431-token extended prompt prompt_ms
      553 -> 130 ms (4.26x) plain and 533 -> 134 ms (3.96x) DFlash, hashes
      identical to fresh (`fb6b5817d3`); short-extension cached hash matches
      fresh (`cfba25502c`); multi-turn chat n=75 matched fresh (`5ac4fc4adb`).
      No kernel events; `blood check` and 31/31 VM tests pass.

- [x] llama.cpp Web UI served by Blood server (2026-12-26): copied
      llama.cpp's built `tools/server` chat UI dist (8.4 MB, MIT, attribution
      in `gufo_host/webui/README.md`) and added `WEBUI_DIR` as the optional
      7th `serve` argument. New endpoints `/props` (llama.cpp-compatible
      props), `/slots` (`[]`), `/tokenize` (`content` -> token ids), and static
      GET route mapping `/` to `index.html` with MIME types and bounded file
      reads. Verified live on Qwen4: `/` returns the UI index (13,698 bytes),
      JS asset 200, `/props` valid JSON (`role=model`, `n_ctx=32768`,
      chat_template 11,373 chars), `/tokenize` returns ids, `/slots` `[]`; the
      llama.cpp chat UI loaded in the terminal browser as "Llama Chat", saw
      model `qwen4`, and sent a prompt through `/v1/chat/completions` with
      streaming reply. `blood check` and 31/31 VM tests pass.

- [x] Streaming `usage` and `timings` in final SSE chunk (2026-12-26): the
      final SSE chunk now carries `usage` and `timings` (matching the
      non-streaming response and llama.cpp/Gufo shape), so the served Web UI
      statistics display has token counts and rates. Verified: 4-token
      streaming completion produced 6 SSE events; final JSON parsed with keys
      `choices, created, id, model, object, timings, usage`, timings
      `prompt_n=5, prompt_ms=36.0, predicted_n=4, predicted_ms=51.1,
      predicted_per_second=78.1`. `blood check` and 31/31 VM tests pass.

- [x] Chat reasoning split, `max_tokens=-1`, `cache_n`, disconnect abort
      (2026-12-26): fixed `/v1/chat/completions` to default
      `add_generation_prompt` to `true` (with `chat_template_kwargs` fallback
      and `medium`/`none` `reasoning_effort` aliases, `/props` levels updated
      to `low/high/xhigh`), preserved the special `</think>` token boundary so
      streaming and non-streaming chat split `reasoning_content` vs `content`,
      treated negative `max_tokens`/`n_predict` as context-bounded unlimited,
      reported `cache_n` and uncached `prompt_n` in `timings`, aborted active
      SSE streams on client disconnect (clearing prompt cache on abort), and
      rejected `..` in static Web UI paths. Verified live on Qwen4+DFlash2:
      non-streaming and streaming chat matched identically (`reasoning_content`
      `'The user asks a simple question and wants just the number.'`, `content`
      `'4'`, 138.6 tok/s); `max_tokens=-1` + `enable_thinking=false` finished
      cleanly (`'Greetings'`); extending prompt reported `cache_n=8,
      prompt_n=4` (`usage.prompt_tokens=12`); closing a 1024-token SSE stream
      aborted and answered `/health` in 31 ms; `GET /../README.md` returned
      404. `blood check` and 31/31 VM tests pass.

- [x] Multi-slot concurrent HTTP server (2026-12-27): added
      `host/serve_multi.blood` and switched `serve` to it. Up to 4 slots share
      one `decode_layers_batch` tick (projections, MoE, head once per tick),
      each with independent KV/GDN/PLE state, sampler, streaming buffer and
      prefix cache; prefill is synchronous at accept (pauses active slots until
      the new prompt's pass finishes). Solo greedy requests with a drafter use
      the DFlash2 path (calibrated width policy, lookup copies, pre-warmed
      per-slot graphs); a second slot switches all active slots to batched
      plain decode with exact state handoff. Verified: sequential vs 4-way
      concurrent outputs identical on code/s300/readme/docs (`602fdb9b91`,
      `19ce7abb69`, `a57175adb8`, `f8781bf5ea`); concurrent SSE equals
      non-stream; cache reuse on extended prompt identical to fresh;
      DFlash-solo -> batch switch identical to sequential baselines
      (`ad225d0c61`, `26b61058eb`); 4 concurrent short-prompt streams gave
      3.2x aggregate throughput under a busy GPU. No kernel events.

- [x] Sampling penalties in the HTTP server (2026-12-27): `/v1/completions`
      and `/v1/chat/completions` now honor `repeat_penalty`,
      `presence_penalty`, `frequency_penalty`, and
      `repeat_last_n`/`penalty_last_n` (default 64; 0 disables) using
      llama.cpp's exact order (positive logits /= repeat, non-positive *=
      repeat, then - count*freq - presence over unique tokens in the window).
      Penalized greedy requests bypass DFlash2 verification and use full-head
      logits so the argmax includes penalties. Verified: repeat_penalty=5
      changed output (`ebc9dfb69d` -> `8a10189f89`), presence/frequency=1.5/1.0
      changed (`98e9ad8ca2`), defaults and repeat_last_n=0 matched baseline;
      no kernel errors. `blood check` and 31/31 VM tests pass.

- [x] Batched DFlash2 for concurrent server slots (2026-12-27): per-slot D2
      session clones and `d2_avail` tracking; when 2-4 active slots are greedy
      with DFlash features, a shared fixed-depth-3 batch pass uses
      `D2.propose_batch` + `decode_layers_batch_spec_var` with per-pass GDN/
      attention tables, per-slot rollback and `D2.inject`. Mixed/penalized
      traffic falls back to plain batched decode. Verified: 2 concurrent
      `code`/`s300` (16 tok) identical to sequential (`ad225d0c61` /
      `26b61058eb`); 4 concurrent short 128-token streams identical
      (`6cf661e8ff`), 163 tok/s aggregate vs 84.5 single (1.93x); survivor
      transition, concurrent SSE, mixed greedy/sampled fallback, and repeated
      cached DFlash prompts all matched baselines; no kernel events. Fixed
      depth 3 is deliberately simpler than `batch-dflash-gen`'s adaptive width
      policy; adaptive depth remains a possible follow-up.

- [x] Adaptive batched DFlash2 widths in HTTP server (2026-12-27): batch path
      now proposes depth 7 via `D2.propose_batch`, reads confidences, and calls
      `choose_dflash_widths` using per-slot `d2_seen`/`d2_hit` calibration
      (initialized from priors on prompt, updated with accepted drafts + first
      rejection, 1024 half-life). Each slot verifies 1+k_s rows; variable
      widths are handled by `decode_layers_batch_spec_var` with per-pass
      GDN/attention tables and per-slot rollback/inject. Same-window A/B on 4
      concurrent 128-token streams: fixed depth 3 2.58 s / 198.5 tok/s vs
      adaptive 2.22 s / 231.0 tok/s (+16.4%), identical hash `6cf661e8ff`;
      concurrent `code`/`s300` matched `ad225d0c61` / `26b61058eb`; no kernel
      events. `blood check` and 31/31 tests pass.

- [x] Per-slot prompt lookup copies in batched server DFlash2 (2026-12-27):
      each active slot calls `find_copy_min` (`COPY_LONG_MIN=24`, resume gated by
      a `0.5` trust EMA) before batching; copy slots take their drafts from the
      copied sequence and their widths from `choose_dflash_widths`, bypass DFlash
      confidence calibration, and update trust/resume; `D2.propose_batch` is
      skipped when no slot needs DFlash (every slot still gets `D2.inject` so the
      drafter ring stays aligned). Verified with 2 concurrent 128-token requests
      (`docs` / `edit`) on a 2-slot build: output hashes `adc97cc053` /
      `f4192b4396` matched the verified single-slot copy path; short greedy
      output unchanged (` Paris. The capital of France is not`); no kernel
      events; `blood check` and 31/31 tests pass.

- [x] 8-slot HTTP server with shared wide snapshot pool (2026-12-27): `MSLOTS`
      raised from 4 to 8. Per-slot states use `new_state_srv_dflash` (single
      8-row segment snapshots, ~0.89 GiB/slot); multi-segment snapshots for
      solo DFlash copy widths up to 64 rows are allocated once per layer in a
      shared `WideSnap` pool (~1.2 GiB) and borrowed through a temporary
      `wide_states` LState view in prewarm, solo `decode_layers` and
      `rollback`; batched variable-width decode keeps each slot's own
      single-segment snapshots. Server GTT footprint ~33.5 GiB at 8 slots.
      Verified on Qwen4-35B-A3B + DFlash2: `users4` 230.3-251.8 tok/s
      aggregate; `users8` 325.8 tok/s in a clean window (295.3 tok/s under
      CPU load 17.6), vs Gufo baseline median 313.6; 8x`docs` 476.6 tok/s;
      8x`edit` 485.5 tok/s. Single-slot `docs`/`edit` hashes `adc97cc053` /
      `f4192b4396` matched the verified copy path; all 8 concurrent
      non-stream outputs matched their single-stream baselines exactly; no
      kernel errors or resets. `blood check` and 31/31 tests pass.

- [x] Cache-aware free-slot selection in multi-slot HTTP server (2026-12-27):
      when several slots are free, the server now chooses the free slot with
      the longest matching cached sequence (`sr_cache_prefix`) instead of the
      first free slot. This preserves multi-turn prompt-cache reuse after
      concurrent requests rotate which slot holds a conversation. Verified with
      two concurrent chat conversations on a 2-slot build: follow-up turn of
      conversation A selected A's cached slot (`cache_n=31`, `prompt_n=19`)
      and produced hash `81748c389a`, identical to a fresh uncached run
      (`cache_n=0`, `prompt_n=50`, same hash). `blood check` and 31/31 tests
      pass; no kernel events.

- [x] Blood GPU MoE FFN prefill path in `gufo_host` (2026-12-27):
      `gufo_host/blood_ffn.hip.cpp` (env `VEIN_BLOOD_FFN_DIR`) replaces
      `RoutedGatedF16Gemm` / `RoutedF16Gemm` with Blood WMMA `.hsaco` kernels
      (Q4_K/Q5_K paired gate+up+SwiGLU with inline `rows_token` gather and
      `rows_slot` scatter; Q5_K/Q6_K down with `rows_slot` read/write scatter).
      `shim.cpp` routes `gk_moe_gated` / `gk_moe_down` to the Blood path and
      falls back to Gufo cleanly (including when Q5_K gate module is absent);
      `VEIN_BLOOD_FFN_PROFILE=1` adds optional HIP-event stage timing.
      Verified with the q5pair kernel build on Qwen4-35B-A3B: all 40 layers on
      Blood; `decode-gen N=1024 K=16` identical 16/16 tokens; `decode-check
      N=1024` KL 0.0236 (top1 same); `dflash-gen` 32-token prompts
      `code`/`readme`/`docs`/`edit` identical tokens to baseline; resident
      prefill N=1024 ~317-323 ms vs Gufo ~322-332 ms (~1-2% faster), N=4096
      ~1094-1147 ms vs ~1089-1135 ms (parity within noise). Stage profile at
      N=4096: Blood gate 4.32 ms/call (Gufo 4.51), Q5_K down 3.17 (Gufo 2.62),
      Q6_K down 3.37 (Gufo 3.40).

- [x] OpenAI tool-call output and short-tail prompt-cache reuse (2026-12-27):
      server detokenization keeps the `<tool_call>` / `</tool_call>` special
      tokens (`tokenizer.blood::token_piece_chat`) instead of dropping them;
      `serve_multi.blood` parses Qwen4 template tool-call blocks into OpenAI
      `tool_calls` with `finish_reason: "tool_calls"` for JSON and SSE
      responses (tool-enabled requests buffer instead of streaming deltas;
      malformed blocks stay as content; parameter values that are valid JSON
      are emitted as that JSON value, otherwise as strings). The `<96`-token
      suffix gate on cache resume was removed, so short chat follow-ups run
      through `decode_all` from the cached state instead of re-prefilling.
      Verified live on Qwen4-35B-A3B + DFlash2: `weather` tool call returned
      `call_0` with `{"city":"Paris"}` and `finish_reason: "tool_calls"` in
      both JSON and SSE; a chat follow-up (`Say hello` → `Hi!`, then
      `Now say goodbye.`) resumed with `cache_n: 32`, `prompt_n: 16`, returned
      `Bye!` in 64.5 ms. `just ci` passes (root and host VM tests); full
      `gufo_host/build.sh` builds from a detached worktree at pin `b2825c1c`.
- [x] Sampled solo DFlash2 verification (2026-12-27): `use_d2_prompt` now
      allows sampled requests (only greedy keeps the no-penalties guard) and
      the solo `df_mode` loop verifies sampled requests from full-head logits
      (`decode_head_logits` / `decode_head`, rows limited to <= 8 so they fit
      the per-slot host logits buffer): each row applies penalties and samples
      from the target distribution with the slot RNG, emits that token, and
      continues to the next draft row only while the sample equals the draft
      (exact target distribution, one RNG draw per emitted token). Copy-draft
      width is capped at 8 for sampled, greedy retains up to 64. Verified on
      Qwen4-35B-A3B + DFlash2, seeded vs no-drafter server: `rivers` 64 tokens
      65.4 vs 51.5 tok/s (1.27x), `capital` 16 tokens 117.1 vs 53.8 (2.18x),
      `code` 64 tokens 135.3 vs 53.0 (2.55x), all contents/finish/usage
      byte-identical; SSE stream content deltas identical (timings differ);
      `temperature=0.8` with repeat/presence/frequency penalties and
      `temperature=1.0` default sampling matched plain outputs exactly.
      `blood check` and host VM tests pass; no kernel errors or resets.
- [x] Sampled multi-slot batch DFlash2 verification (2026-12-27): `all_df`
      now accepts all-greedy or all-sampled active batches (mixed falls back
      plain). All-sampled batches call `decode_head_logits`, then per slot copy
      their `w <= 8` logits rows into the shared host buffer, apply penalties
      and sample per verify row, and accept continuation only while the sample
      equals the draft. Verified with two concurrent seeded requests
      (`temperature=0.7, top_k=40, top_p=0.95`, 60+ tokens): both outputs and
      finish reasons matched a concurrent plain-decode server byte-for-byte;
      wall 1.57 s vs 2.01 s. Latest host package builds; `blood check` and VM
      tests pass.
- [x] Client disconnect detection in the multi-slot server (2026-12-27):
      each decode tick checks active client sockets with a non-blocking EOF peek
      (`m_peer_closed`) and clears `alive` on disconnect, so abandoned
      non-streaming/buffered-streaming requests stop and release their slot.
      Verified live with 8 active `max_tokens=32767` non-streaming requests:
      closing one socket freed a slot and a ninth request returned 200 OK in
      0.08 s.
- [x] Greedy penalty speculation and unified full-logits verification
      (2026-12-27): slot field `full_logits = temp != 0 || penalties_on`;
      solo and batched DFlash2 use full-head logits (penalties + sample/argmax
      per row) whenever any active slot has penalties, while unpenalized greedy
      keeps screened-head tokens. Verified: solo penalized greedy 32 tokens
      matched plain content/finish and ran 60.5 vs 52.8 tok/s in one run; two
      concurrent penalized greedy 48-token slots both matched plain content and
      finish byte-for-byte (batch timings were noisy: 1.69 s vs 1.31 s in one
      run, 1.45/2.05 s on repeat with a concurrent GPU job starting).
- [x] Interleaved chunked prefill (2026-12-27): accepted completions
      queue per-slot prefill state and return from the handler; each loop tick
      runs one prefilling slot chunk before decode (round-robin, long one
      4096-token pass/tick, short suffix finished in one tick), so active slots
      decode between passes. Verified on 2-slot Qwen4-35B-A3B: 15,001-token
      prompt 5.72 s with active-decoder worst gap 1.80 s (matches baseline);
      queued short behind fresh 5.52 s prefill got first token in 2.69 s and
      matched baseline byte-for-byte. 503 allocation paths still respond and
      clean up.
- [x] Prompt-boundary recurrent snapshots (2026-12-27): each slot stores a
      copy of its linear-layer recurrent state (conv/state/PLE) and raw
      prompt-end logits after prefill (~66 MB + 1 MB per slot). Cache selection
      compares the full generated-sequence cache and the prompt snapshot;
      matching prompts restore state (and truncate DFlash2 position), exact
      prompts reuse logits with `prompt_n=0`, and longer prompts prefill only
      the suffix from the prompt boundary. Verified live with DFlash2 enabled
      on Qwen4-35B-A3B: 1,501-token prompt + 2-token suffix took 25.7 ms vs
      727.2 ms fresh (`cache_n=1501, prompt_n=2`); exact regeneration took
      2.2 ms vs 553.0 ms (`cache_n=1503, prompt_n=0`); both outputs matched
      fresh byte-for-byte, and D2 session truncation kept regeneration exact.
- [x] In-place expert-order panel FFN layout (2026-12-27): added Blood kernel
      variants `k_q4/q5kf16_moe_gate_up_panel_h` (write 64-column panels into
      compact bucket rows) and `k_q5/q6kf16_moe_panel_h` (read panels directly
      without a `rows_in` map, scatter F16 output to slots), selected
      automatically by `gufo_host/blood_ffn.hip.cpp` when present. Bit-identical
      to the slot path (pre-lane-remap): full-model N=4096 logits hash
      `12908493355752779822`;
      `moe_group_bench OLD panelab SHARD 4096 REPS NEW` reports `bad=0` over
      67,108,864 outputs for all four gate/down weight combos, uniform and skew,
      at 1024/4096 tokens. Interleaved kernel A/B (`panelab`) at 4096 uniform:
      gate ~1-2% faster, down ~0.5-1% faster; VGPR gate 172/178 vs 179/185,
      down 161/166 vs 162/167, 0 spills. Rejected after measurement:
      removing the per-j `sched.barrier` (bit-identical, timing neutral),
      scalar uniform base + opaque 32-bit weight offsets (v_add_co 74->64,
      outputs identical, timing neutral), and LLVM loop-unroll metadata
      (metadata not preserved by the shim extractor). The remaining down gap was
      closed on 2026-12-28 by porting Gufo's lane mapping
      (`f_c = half_id ^ (sub_lane & 1)`), fixed K32 B quarters and Q6_K
      zero-bias FMA: Q5_K/Q6_K down are bit-identical to Gufo's
      `RoutedDownF16Kernel` on real weights/routing (67,108,864 outputs each at
      4096 tokens) and equal/faster in interleaved timing; VGPR 160/166, 0
      spills. A ping-pong loop rewrite was slower (2.507 vs 2.285 ms Q5_K; 177
      VGPR) and was reverted. Full-model checks: baseline and Blood top1 match
      at N=1024 (748) and N=4096 (321); `decode-gen N=1024 K=16` gives identical
      16 tokens (Blood 16/16 teacher-forced, baseline 15/16). New N=4096
      last-sample hash `17511036006614925126` (full logits
      `15196733038750128831`); prior hashes predate the lane remap.
- [x] Packed concurrent prompt prefill in the multi-slot HTTP server
      (2026-12-27): completion connections now parse into pending slots; when
      idle, `run_serve_multi` collects a burst for up to 10 ms and `m_admit_pending`
      runs `prefill_packed` over fresh prompts (96..4096 tokens, grouped up to
      4096 total per pass) instead of one prefill call per request. Cached,
      short (<96), and >4096 prompts keep the individual path. Packed prefill
      gained DFlash2 feature capture (`d2_feats` argument on `prefill_packed` /
      `run_block_packed`, injected per slot), and SSE headers are emitted at
      admission. Verified bit-identical outputs to the previous server and
      Gufo where deterministic (`code` `ad225d0c61d4`, `edit` `6683e3cdb10c`,
      8x`s300` `26b61058ebea`, mixed burst, concurrent SSE, plain + DFlash,
      cached multi-turn `cache_n=44/prompt_n=17`, long cached resume matching
      baseline `f87d2166c14f`, 15,977-token prompt, packed group with >2048
      sparse prompt `0c5bec73694f`). Same-window wall for 8 concurrent 16-token
      requests: 8x385 tokens 1.64 s packed vs 1.97 s previous vs 2.66 s Gufo;
      mixed `readme/code/edit`+5x`s300` 2.57 s vs 3.29 s previous vs 3.24 s
      Gufo. Costs ~10 ms idle single-request latency for the collection window;
      no GPU kernel errors.

- Served concurrent burst comparison against Gufo 0.45 DFlash2 (2026-12-27):
  eight simultaneous 385-token `s300` prompts, 128 greedy tokens each, raw
  `/v1/completions`, same GGUF/DFlash2 drafter, no prompt reuse. Vein's 8-slot
  server (packed prefill + batched DFlash2) finished in 3.88 s and 4.70 s in
  two runs (prompt ~1.16-1.22 s, decode ~2.48-2.59 s per request; per-slot
  decode ~50-52 tok/s, aggregate wall 218-264 tok/s). Gufo 0.45 DFlash2
  server finished the same burst in 7.09 s and 8.76 s (aggregate 117-145
  tok/s; per-request prompt 0.23-0.62 s sequential, decode ~24-29 tok/s per
  slot). That is 1.5-1.9x end-to-end faster wall time on identical inputs;
  output text differs between engines in near-ties as on earlier prompts
  (Vein hash `852dd0f382b9`, Gufo `2441b6a889ab`). No GPU kernel events.

- Kernel follow-ups after the panel layout (2026-12-27), all measured and not
  kept: (1) LLVM `llvm.loop.unroll.count` metadata on Q5_K/Q6_K down panel
  shims compiled and stayed bit-identical (`bad=0`) at 2x/4x, but after
  normalizing against the interleaved old slot kernel the panel/old ratio
  was unchanged (e.g. 3.045/3.090 baseline vs 3.018/3.073 unrolled), so it was
  rejected; (2) double-buffered LDS for `k_q8f16gemm_wmma` was bit-accurate
  (142 VGPR, 0 spills, 1 barrier) but slower (1024x4096x2048 31.4 -> 25.5-27.6
  TF), rejected; (3) a 256x128-token Q8_0xF16 dense tile (211 VGPR, 0 spills)
  was correct and much faster on the large `12288x4096x2048` shape with
  token-fast grid order (~10 -> ~17-30 TF; swapped launch order alone gives
  ~25-28 TF on the 256x64 tile) but loses on `2048x4096x4096` and `1024x4096x2048`
  where weights fit L2, and Gufo's dense GEMM still reaches ~32 TF on the large
  shape. This is recorded as a shape-dependent launch-order/occupancy clue,
  not an integrated win.

- Blood register-weight dense GEMM integrated (2026-12-27): added
  `k_q8f16reg_wmma` (Gufo RegW-style 256x128 Q8_0xF16 tile, grouped token
  raster, weights in registers, double-buffered 32 KiB activation LDS,
  token-major output `[n,m]`; 220 VGPR, 98 SGPR, 0 spills) in `blood_gpu/`,
  plus `gufo_host/blood_dense.hip.cpp` behind `VEIN_BLOOD_DENSE_DIR` for
  `gk_dense_f16` when `stride == 0` and `k % 64 == 0` (kernarg ABI guard 36 B;
  otherwise Gufo fallback). Paired `native/dense_regw_bench.cpp` vs Gufo
  `DenseF16Gemm`: `2048x4096x512` 27.4 vs 25.4 TF (+7.8%),
  `8192x4096x256` 21.2 vs 21.1, `12288x4096x2048` 34.1 vs 34.3,
  `4096x4096x4096` 30.1 vs 23.2 (+30%), `2048x1024x4096` 34.2 vs 30.6
  (+12%), `12288x1024x2048` 36.8 vs 36.4 (+1.2%), `2048x4096x4096` 28.8 vs
  31.4 (-8%). Accuracy `bad=0` vs Gufo on all bench shapes including odd
  shapes. Full model: `decode-check` identical top1/KL 0.001842,
  `decode-gen` identical tokens, `model resident N=1024` identical logits hash
  `15180568559663681135` and ~1-2% faster; `packed-prefill N=1024 B=4`
  1205/1213 -> 1187/1183 ms (~1.6-2.5% faster); served 8x385 prompt phase
  ~3.5% faster with identical output hash `852dd0f382b9`. No kernel events.
- Stable DFlash2 copy-gate measurement (2026-12-28): two order-reversed live
  8-slot server rounds on a warmed, quiet GPU, 128 greedy tokens. DFlash2 copy
  predicted 224.9-229.3 vs 57.1-57.4 tok/s on `docs` (1370-token prompt) and
  365.5-367.1 vs 58.6 tok/s on `edit` (1073-token prompt); total wall was
  1.26-1.38 vs 2.76-3.40 s on `docs` and 0.74-0.75 vs 2.56 s on `edit`.
  The earlier heavy-load numbers (65.2/43.6 and 105.0/48.8 tok/s) were
  clock-limited; no kernel errors or resets occurred.
- Single-user DFlash2 copy gate aligned with Gufo's backend (2026-12-28):
  `dflash.blood` now tracks Gufo's `DFlashLengthController` mean (start
  min(3, depth), updated only on neural drafts: +0.25*accepted on full
  acceptance else 0.75*mean + 0.25*accepted) and uses `find_copy_min` with
  24 tokens normally, relaxing to 12 only when `mean < min(3, depth)` (Gufo's
  `weak_neural` rule in `QwenDFlashGpuDraftBackend::TryLookup`). Offline
  replay of stored generated sequences: `code` max previous match 10 (no
  copy either way); `readme` has a 12-token false trigger (old `copied 0/15`);
  `s300` matches up to 20, accepted 11/30 at 12 tokens. Unit test added in
  `phase0_tests.blood`. GPU check on full Qwen4 with Blood FFN+dense:
  `code`/`readme`/`s300` copied 0/0 (no false triggers); `docs` copied 109/109
  (9 passes) and `edit` 109/109 (6 passes). Copy-on vs copy-off generated token
  IDs were identical on both `docs` and `edit`; zero kernel events.
- Dense RegW `row_group` pairing added (2026-12-28): `k_q8f16reg_wmma` now
  applies Gufo's neighbouring-row-tile pairing when `m % 512 == 0`. Paired
  same-process old-vs-new: `2048x4096x4096` +3.6-5.2% (28.8->29.4-29.7 TF,
  ~0.90-0.93x Gufo 32.1-32.2), `12288x4096x2048` +8.0-10.0% (to 35.9-36.0 TF),
  `4096x4096x4096` +1.6-2.5%, `12288x1024x2048` +1.0%, neutral (±2%) on the
  rest; all outputs bit-identical (`diff_old_new=0`). 220 VGPR, 98 SGPR,
  32768 B LDS, 0 spills.

- Single-prefill `ssm_in` split tested and rejected (2026-12-27): replacing
  `Layer.ssm_in` (Gufo fused RegWGemm `kSsm` + boundary conv) with
  `Layer.dense_f16(w.ssm_in,...)` + `Layer.gdn_unconv` was benchmarked via a
  standalone microbench on the exact Qwen4 shape (`m=12288, n=4096, k=2048`):
  Blood `k_q8f16reg_wmma` 7.723 ms (26.7 TF) vs Gufo fused `DenseF16SsmGemm`
  7.724 ms (26.7 TF), while Gufo's plain `DenseF16Gemm` is 7.452 ms (27.7 TF).
  With no dense-kernel advantage on this shape and extra unconv work, the split
  path is not a win; single-prefill keeps Gufo's fused SSM route. (Packed
  prefill continues to use the split dense + `gdn_unconv` path because packed
  batching needs the shared dense projection.)
- Combined Blood FFN panel + Blood dense kernel smoke on Qwen4-35B-A3B
  (2026-12-27): `model resident N=1024` ran cleanly with logits hash
  `14117746463059429240` and top1 `35427`, identical to Blood FFN-only (Blood
  FFN rounding differs from Gufo baseline hash `15180568559663681135`, as
  documented above); no GPU kernel events.


- W8A8 prefill kernel (2026-12-27): ported Gufo's `W8A8BlockedWmmaGEMMKernel`
  schedule into Blood (`k_w8a8gemm_wmma`): 128x128 tile, BK=2 K32 blocks per
  barrier with double-buffered LDS, f32 scale staging, float-bias integer-sum
  trick, FMA accumulation, coalesced token-major epilogue; consumes Gufo's
  tiled Q8 activation layout directly. Verified bit-exact against Gufo
  (`bad=0, max_abs=0` on `2048x4096x4096`, `256x4096x8192`,
  `2048x4096x512`), and against the in-repo reference on odd/edge shapes.
  Paired microbench: ~parity at `2048x4096x4096` (28-30 TF vs 29-30 TF),
  ~3-6% faster at `2048x4096x512`. At the shared-expert shape
  `m=512, n=4096, k=2048` it matches Gufo's narrow 64x128 BK=4 route
  (0.343-0.346 ms / 25.0 TF vs 0.341-0.349 ms / 24.6-25.2 TF, bit-exact), and
  beats it on tail token counts (`n=1038`: 0.100 vs 0.126-0.135 ms), so the
  host integration (`blood_dense.hip.cpp` / `gk_dense_q8`) routes
  `m >= 512, batch >= 96, k >= 64, k%32==0`; `m=256` (`attn_down`) remains
  ~4-6% slower on that route (0.712-0.714 vs 0.668-0.689 ms) and falls back
  to Gufo. Verified through the real host dispatch (`gk_dense_q8` with
  `VEIN_BLOOD_DENSE_DIR`): `m=512` routed to Blood, output bit-identical and
  faster than Gufo at both `n=1038` (0.092 vs 0.123 ms) and `n=4096`
  (0.288 vs 0.293 ms); `m=256` fell back to Gufo. Native reference check
  also passes (`bad=0`) on `512x1038x2048`, `512x1025x2048`, `512x4096x2048`
  and `256x4096x8192`. Clean host build (`gufo_host/build.sh`)
  passes with the new launcher; synthetic launcher test verifies handled and
  fallback paths bit-exact. Tested Gufo's grouped-raster token-tile order in
  the Blood W8A8 kernel (same output bit-for-bit): timing matched the retained
  rows-fastest order within noise on `2048x4096x4096`/`2048x4096x512` and gave
  the same ~5% narrow-shape deficit (Gufo's 64x128 BK=4 path), so the wrapper
  stays simple rows-fastest and narrow shapes stay on fallback. Full-model
  prefill verification is recorded below.

- Dense-shape audit after row-group pairing (2026-12-28): paired same-process
  Blood `k_q8f16reg_wmma` vs Gufo `DenseF16Gemm` on the remaining Qwen4 dense
  shapes:
  - `m=8192 n=4096 k=256` (`HcMixF16Gemm` dense part): parity (0.818-0.838 ms
    vs 0.836-0.847 ms); Gufo's fused HC mixer epilogue is still separate, so
    this stays on Gufo's `HcMixF16Gemm`.
  - `m=2048 n=4096 k=512` (`sh_down`): Blood 0.310-0.315 ms vs Gufo
    0.324-0.330 ms (3-6% faster, already routed to Blood).
  - `m=2048 n=4096 k=4096` (`ssm_out` plain): Blood 2.307-2.308 ms vs Gufo
    specialized `SsmOutGemm` 2.145-2.174 ms (6-8% slower); prefill keeps the
    strided Gufo `SsmOutGemm` route.
  - `m=12288 n=4096 k=2048` (`ssm_in` dense): Blood 6.06-6.13 ms vs Gufo
    `DenseF16SsmGemm` 6.19-6.26 ms (1-3% faster), but splitting off the
    convolution is slower overall: full fused GDN projection+conv+recurrence
    measured 8.20-8.39 ms vs Gufo dense+unconvolved GDN 9.48-9.52 ms and
    Blood dense+unconvolved GDN 9.14-9.21 ms (9-12% slower than Gufo's fused
    route). Keeping `gk_ssm_in` fused is correct; a win there needs conv fused
    into the Blood dense epilogue.
  - Small F16 projections (`UnquantizedF16Gemm`: router `257x4096x2048` and
    `ssm_ab` `64x4096x2048`): clean paired benchmark has Gufo at 0.28 ms and
    0.125 ms per call; a prototype Blood 32x32-tile F16 WMMA kernel was
    bit-accurate but slower (1.33 ms and 0.265 ms), so it was removed. Beating
    Gufo there needs a 128x128-tile Blood F16 kernel; the total is ~1.3% of a
    4096-token pass, so it is lower priority than the MoE/combine kernels.

- Real-weight single-layer integration check (2026-12-28): generated Gufo CPU
  `layer-ref` fixtures for layer 0 at
  1,024 tokens and ran `blood-host layer` with no Blood kernels, Blood FFN,
  Blood dense+W8A8, and all enabled (5 timed reps, 3 rounds each). All runs
  PASS against the scalar reference (median error 0.00076, worst 0.03553,
  identical to baseline); FFN runs change only the expected rounding hash
  (`8636200247935298651` -> `7171701726518045398`). Median layer time:
  baseline 8.80-8.91 ms, FFN 8.71-8.77 ms, dense+W8A8 8.45-8.77 ms, all
  8.38-8.44 ms (~4-5% faster on this layer). This exercises the real
  W8A8 `m=512` routing, Blood dense, panel FFN gate/up/down, and MoE path on
  real Qwen4 weights without loading the 35 GB model.

- Full-model integration verified (2026-12-28) after stopping the idle
  `llama-server` (router PID 2721013 / model worker PID 2366548) to free GTT:
  - `model resident code.i32 N=1024` (reps=10, boosted clocks): baseline
    319.5-320.3 ms, logits hash `15180568559663681135`, top1 35427; Blood
    FFN+dense+W8A8 315.3-318.6 ms, hash `14117746463059429240`, top1 35427
    (~1% faster; rounding hash differs as expected).
  - `model resident long.i32 N=4096` (reps=3): baseline 1100-1132 ms vs
    Blood 1094-1178 ms (parity within clock noise), top1 321 in both.
    Re-measured 2026-12-28 with a warmed GPU and 6 interleaved rounds
    (reps=5): baseline median 1164.1 ms (1128.4-1374.9 ms) vs Blood median
    1105.4 ms (1081.3-1182.7 ms), about 5.3% faster; top1 321 in both.
    Pre-lane-remap last-sample hashes: baseline `1048292927492939066`, Blood
    `12908493355752779822`; resident hashes: `11820386551618938433` and
    `10411345115650449594`. After the 2026-12-28 lane remap, Blood's N=4096
    last-sample hash is `17511036006614925126` (full logits
    `15196733038750128831`); top1 remains 321.
  - `decode-gen code.i32 N=1024 K=16`: generated token IDs identical between
    baseline and Blood (15/16 teacher-forced agreement), no GPU errors/resets.
  - Note: idle GPU clock is 600 MHz; short `reps=2` runs can stay below boost
    (observed 2-4x swings). Use reps>=10 at N=1024 for timing.

- [x] Route all shim launches through the active stream (2026-12-28):
  prefill wrappers in `shim.cpp` (dense/quantize/compact/Routed* prefill,
  GDN, Hc combine/mix, attention/indexer, PLE) still passed `nullptr`, i.e.
  the legacy default stream, while decode wrappers used `g_stream`. Under an
  explicit server stream those launches relied on blocking-stream implicit
  ordering (and would miss capture); all now use `g_stream`. This closes a
  latent ordering/profiling gap and is the likely source of the one transient
  `route_tiles at:15` under mixed load. Verified by `capture-check`
  (`gufo_host/control/capture_check.cpp`, built by `gufo_host/build.sh`):
  captures quantize, q8_1, narrow_bf16, dense_bf16, swiglu_half, expand_res16,
  router_topk, compact, combine_mixer, combine_moe and causal attention on an
  explicit stream, poisons outputs, replays the graph and compares byte-for-byte
  against eager runs — all 15 checks pass, 0 kernel events. Host builds,
  32/32 VM tests pass and the full-model GPU runs above completed without
  kernel events.

- Blood dense padded-stride ABI (2026-12-29): `k_q8f16reg_wmma` now takes a
  trailing `stride: i32` (40-byte kernarg ABI; 0 means `k`), and
  `blood_dense.hip.cpp` accepts both 36-byte contiguous and 40-byte strided
  modules. `ssm_out` (`2048x4096x4096`, padded stride 4128 at batch >= 1024)
  now runs in pure Blood instead of falling back to Gufo `SsmOutGemm`.
  Same-window gfx1151 benchmark: `1024x4096x4096` 35.7 vs 33.3 TF,
  `2048x4096x4096` 36.7 vs 36.5 TF, `4096x4096x4096` 30.4 vs 31.4 TF;
  `bad=0` vs Gufo. Host glue verified with synthetic padded inputs at
  `256x4096` and full `2048x4096x4096` (`bad=0`).
