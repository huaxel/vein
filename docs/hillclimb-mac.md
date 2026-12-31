# Mac prefill hillclimb log

Host: Apple M5 Air, 32 GB, arm64, macOS 27.3 (26C62).
Repo HEAD: b1b6412 (uncommitted Mac prefill changes included in baseline).
Model: gemma-4-26B-A4B-it-Q4_0 GGUF (`1ca99aae…`, 14.6 GB).
Runtime: Blood-built `phase0.main` binary + runtime-compiled `shaders/mac/gemma4.metal`.

## Climb

- **Primary metric**: Gemma-4-26B-A4B pp512 tokens/s (higher is better),
  steady-state warm-clock prefill on this M5.
- **Target**: beat baseline median by >3% in paired same-session A/B
  (above measured host noise); absolute working target >=1000 t/s in this
  window, stretch >=1170 t/s (oMLX warmed reference).
- **Guardrails**: prefill logits maxdiff 0 vs baseline at N=32 and N=512;
  greedy `gemma4 chat` output unchanged; decode no regression beyond noise;
  `just check`, `just test` (56/56), `just test-native` (7/7), `just check-metal`.
- **Budget**: max 5 rounds, ~30 min.
- **Frozen measurement**:
  `vein gemma4 prefill-bench MODEL /tmp/ids512.u32 SHADER 0 3`
  (command warms GPU 4 reps in-process; `prefill_ms`/`tps` from 3 timed reps).
  Runs are interleaved baseline/new in one session.

## Baseline (current working tree, b1b6412 + uncommitted prefill dequant changes)

Five separate invocations, reps=3, warm GPU in-process:

| Run | prefill_ms | pp512 t/s |
|---:|---:|---:|
| 1 | 531.394 | 963.5 |
| 2 | 557.209 | 918.9 |
| 3 | 572.261 | 894.7 |
| 4 | 565.001 | 906.2 |
| 5 | 560.819 | 913.0 |

Median **913.0 t/s** (913.1 ms approx), range 894.7–963.5 t/s, spread 68.8 t/s (~7.5%) — high noise from concurrent host load (other agents/tests); paired interleaved A/B will be used for each round.

Baseline references:
- `prefill` N=512 top4 id=109 logit=19.691023; `/tmp/hc_ref512.f32`
- `gemma4 chat /tmp/chat_fr.json 32` -> `The capital of France is **Paris**.`
- decode (3 runs): 48.64, 48.66, 49.45 t/s (median 48.66)
- Baseline guardrails: `just check` ok; VM 56/56; native 7/7; check-metal ok.

## Rounds

| Round | Hypothesis and change | Before -> after | Noise | Guardrails | Verdict |
|---|---|---|---|---|---|
| 1 | Aligned 32-bit Q4 block loads + shift extraction in dense n64 instead of 8 ushort loads | paired 4 pairs tps median 967.6 -> 932.6 (-3.6%); logs slow | host spread ~7.5% | logits N=512 maxdiff 0 | REVERT (slower) |
| 2 | Dense TensorOps tile 64 -> 128 tokens (descriptor (128,64,32)) halves weight reads per token | ABBA 6 pairs tps median 908.7 -> 921.1 (+1.36%); profile dense 167.9 -> 160.0 ms, total 469.7 -> 461.7 ms | host spread ~7.5%; profile consistent 3/3 | logits N=32/100/128/512/1025 maxdiff 0; chat match; decode tests same path; check 0, VM 56/56, native 7/7, check-metal ok | KEEP |
| 3 | Dense TensorOps tile 128 -> 256 tokens (descriptor (256,64,32), 4 simdgroups) | profile dense 160 -> ~548 ms; 3/3 pairs much slower (register spill) | profile variance small vs effect | logits N=512 maxdiff 0 | REVERT (slower) |
| 4 | Grouped MoE 32-token tile feature M=64 -> 128 (all 128 threads stage rows; halves X reads/barriers) | profile MoE 234.2 -> 245.7 ms, total 471.9 -> 487.0 ms (3/3 slower) | profile consistent | logits N=512 maxdiff 0 | REVERT (slower) |
| 5 | Dense tile 128 features x 128 tokens, execution_simdgroups<8> | profile dense 164.0 -> 177.8 ms, total 481.5 -> 493.4 ms (3/3 slower) | profile consistent | logits N=512/N=100 maxdiff 0 | REVERT (slower) |

## Result

Best kept: **Round 2** (dense TensorOps tile 128 tokens x 64 features, descriptor `(128,64,32)`, kernel `gemm_tensor_q4_0_n64` retained name).

- Initial baseline median (5 runs): 913.0 tps (range 894.7–963.5, spread 7.5%).
- Final vs baseline ABBA (6 runs each, reps=5): baseline median **908.7 tps** (564.1 ms), final median **921.1 tps** (556.0 ms), **+1.36%** tps.
- Profile (3 paired runs): dense 167.9 -> 160.0 ms (-4.7%), total 469.7 -> 461.7 ms (-1.7%).
- Target >=3% over baseline: **not met** (budget of 5 rounds exhausted); absolute >=1000 in this run window not achieved (noisy host; clean window earlier ~1105 tps).
- Final guardrails: logits N=32/100/128/512/1025 maxdiff 0 vs baseline; `gemma4 chat` and DFlash `spec-chat` outputs match baseline; `blood check` ok; VM 56/56; native 7/7; check-metal ok. Final `just check` fails only in `blood lint` on concurrent uncommitted `shared/chat_template.blood` needless_clone advice (not touched by this climb). Decode paired GPU ms similar (23.2 vs 22.9, host load noisy).
- Note: concurrent commit b88552a landed mid-climb and already contains the blood-side grid change; the final working diff from HEAD only corrects the dense n128 descriptor orientation `(64,128,32)` -> `(128,64,32)`, comment, docs, and this log. Keep only this climb's diff; leave other concurrent work untouched.

## Continuation after concurrent commit b88552a

- Found the TensorOps attention guard `max_ctx % 32 == 0` forced the slow
  tiled fallback in `prefill-bench`/`prefill-profile` (auto context was
  `N + 1 = 513`). Aligned the auto context to 32 in the three prefill
  harness functions and changed the guard to `ceil32(N) <= max_ctx` so any
  context covering the padded KV length uses TensorOps attention. Verified
  N=512 max_ctx=513 logits maxdiff 0.0 vs reference; N=100 max_ctx=128
  maxdiff 0.0 (tensor); N=100 max_ctx=101 falls back safely.
- Trial: BK=64 for the 16-token grouped MoE kernels (half the barriers).
  Logits N=512/N=100 maxdiff 0.0; profile-neutral (g16 ~58 ms, d16 ~27 ms
  unchanged, 3 pairs). Reverted (no gain above noise).
- Host remained contended by concurrent agents (nano-glimmer, m5_pair),
  causing large absolute swings; correctness checks above are unaffected.
- Trials on quiet GPU after convergence check:
  - 128-feature tile for 16-token MoE (all 128 threads stage): logits
    N=512 maxdiff 0.0; g16/d16 neutral within noise (4 paired profiles,
    median total ~481.6 -> ~470.9 ms but g16 median 41.4 -> 42.2 ms);
    reverted.
  - 16-token MoE staging split across 128 threads by lowering-nibble /
    ushort halves: logits maxdiff 0.0; neutral/slightly slower
    (g16 48.1 -> 47.9, d16 23.3 -> 23.6 median); reverted.
  - Dense tile screen (standalone, quiet M5): current 64-feature x 128-token
    4-simdgroup kernel remains fastest (~10.5-11.2 TFLOPS across Q/O/FFN
    shapes) vs 128x64, 128x128-8sg, 192/256-feature shapes.


## Climb 2: Gemma-4 pp512 after dense/MoE tuning (2026-12-30)

- **Metric:** Gemma-4-26B-A4B Q4_0 pp512 t/s, M5 Air 32 GB, macOS 27.3.
- **Frozen command:** `vein gemma4 prefill-bench MODEL /tmp/g_ids512.u32 SHADER 0 3`
  with `/tmp/g_ids512.u32` = seeded random prompt (seed 1234, 512 tokens).
- **Target:** >= +3% tps over baseline (profile total as mechanism check),
  stretch oMLX warmed ~1167 t/s.
- **Guardrails:** prefill logits maxdiff 0.0 vs baseline at N=32/100/128/512;
  `gemma4 chat` and `spec-chat` output match baseline; `just check`,
  `just test` (58/58), `just check-metal`; `git diff --check`.
- **Noise:** concurrent agents (`blood test`, TinyASR smoke, node benches)
  and M5 Air thermal variation made absolute wall timings swing 400-1300 tps;
  paired interleaved profile runs plus kernel times were used for verdicts.
  Clean baseline profile total 478.1/480.6 ms; a second pair hit 611 ms
  during host load.

| Round | Hypothesis and change | Before -> after | Noise | Guardrails | Verdict |
|---|---|---|---|---|---|
| 1 | Batch 4 K blocks per dense n64 barrier (2 blocks/thread, 64x136 shared) | dense 162.0 -> 164.8 ms (3/3 slower), total 469 -> 471 ms | paired profile, thermometer drift | logits N=512 maxdiff 0.0 | REVERT |
| 2 | Batch 2 K blocks per barrier in 32-token grouped MoE (all 128 threads dequant, 64x64 shared) | gu 127.7 -> 121.7 ms (-4.7%), down 60.3 -> 59.6, total 488.6 -> 480.5 (pair 2; late pair 513 -> 500) | profile noise ~3% | logits N=512/100 maxdiff 0.0 | KEEP |
| 3 | Batch 2 K blocks per barrier in 16-token grouped MoE | gu16 40.3 -> 38.0 ms (-5.5%), down16 18.7 -> 17.95 (-2.5%), total lower 3/3 | profile noise ~3% | logits N=100 maxdiff 0.0 | KEEP |
| 4 | Fuse router norm+scale into `rms_norm_epilogue3_batch` (remove `router_prep_batch`); separate reduction to match original rounding | epi3+router 8.92 -> 6.87 ms; clean paired total 478.1 -> 460.9 (with r2/r3/r5) | rounding initially flipped routes; fixed by separate reduction | logits N=32/100/128/512 maxdiff 0.0; exact inv_sqrt bits passed from host | KEEP |
| 5 | Vectorize `qkv_post_batch` Q/K/V/weight vectors (float4 loads, half4 stores; scalar weight loop to preserve multiply order) | qkv 10.26 -> 6.77 ms (-34%) | profile | logits N=32/100/128/512 maxdiff 0.0 | KEEP |

**Result (clean paired profile):** baseline total 478.1 ms (spread 470.7-480.6
in quiet windows) -> final 460.9 ms, **3.6% less time (~+3.7% tps)** on the
profiled kernel sum. Final kernel changes: qkv_post 10.26 -> 6.77 ms;
MoE 32 gu 120.0 -> 115.5, down 58.2 -> 56.6; MoE 16 gu 40.3 -> 37.4, down
18.9 -> 18.2; epi3+router 8.92 -> 6.87 ms.

**Quiet wall ABBA (A B B A, reps=3):** baseline 1103.0 / 1093.3 tps
(median 1098.2); final 1117.0 / 1118.6 tps (median 1117.8) -> **+1.78% tps**
(final 458.0 ms vs baseline 466.2 ms median, -1.8% time). Host was quiet;
within-run spread ~0.5%. **Wall target >=+3% is not met** (profile target met;
wall gain +1.78%). Earlier contended wall runs ranged 975-1068 tps and were
not used for the verdict.


## Climb 3: parallel Mac kernel tracks (2026-12-30)

Three workers ran in isolated worktrees with a shared `/tmp/vein-gpu.lock`
so only one model was resident at a time. Host contention (unrelated cargo,
pytest, and llama-server jobs) made wall timings unreliable, so verdicts use
paired kernel-level profiles and exact parity checks.

| Track | Kept changes | Measured mechanism delta | Reverted |
|---|---|---|---|
| Qwen3.6 MoE/attention | IQ4_XS expert row repack into aligned quant/scale blocks; TensorOps prefill attention for prompts >= 64 tokens | `moe_t_iq4xs` ~44.5->44.0 ms, `moe_t16_iq4xs` ~35.7->34.5 ms; attention ~15.6->6.6 ms per 512 tokens; decode neutral | IQ3_S repack (decode and prefill slower), two-K-block MoE barriers (neutral), explicit float4 dense decode rewrite (neutral) |
| Gemma-4 prefill/decode | Fused MoE prefill epilogue, half `xn2` with vectorized `moe_gather_x_half`, vectorized GELU kernels | Quiet paired profile total/dense 2.856->2.823 (~-1.15%); gather 7.64->5.32 ms, epilogue pair 13.82->11.87 ms, epi3 7.13->6.29 ms, gelu 2.16->1.99 ms | Paired MoE sub-tiles, 64-token MoE descriptor, three-bucket MoE, stride-72 padding, fused gate_up+gelu (all neutral or slower) |
| Gemma-4 DFlash | Earlier adaptive fallback, deferred/reduced injection inside next draft command buffer, streaming double-free fix | Quiet window: `fr` 40.7->46.3 t/s (+13.6%), `hc2` 42.6->46.2 t/s (+8.6%), `count` neutral ~59 t/s; greedy output token-identical | Fused draft kernels, pair-loaded Q4 head, hoisted float2 nibble conversion, half2 Q4 head, 8-simdgroup head, prompt-injection chunking (neutral/slower) |

Guardrails: prefill logits maxdiff 0.0 for Gemma-4 at N=32/512; Qwen greedy
output token-identical and N=32 logits exact; DFlash greedy/sampled/streaming
parity preserved; build ok, `blood lint` 0 findings on changed files,
`just check-metal` passes, VM tests 251/251. Clean wall numbers remain
pending a quiet host window.


## Climb 4: parallel Mac experiment batch (2026-12-30 late)

Four workers ran in isolated worktrees (`exp/e03-qwen-verify`,
`exp/e19-gemma4-decode`, `exp/e10-dflash-skip`, `exp/e15-metal-cache`) with the
shared `/tmp/vein-gpu.lock`. Host load ranged ~7-115 from unrelated jobs, so
verdicts use paired kernel profiles and exact parity rather than noisy wall
times.

| Experiment | Result | Kept / reverted |
|---|---|---|
| E03 Qwen skinny QMM (`N<=16`) | N=4 verify profile median 71.5 -> 55.9 ms (`gemm_q4_16` 26.6 -> 17.4 ms, `gemm_half_16` 1.7 -> 1.0 ms); MTP verify min 691 -> 640 ms (~7.5% faster) | **Kept**: dense Q4 skinny (`q_gemm_q4_skinny`) and router-half skinny (`q_gemm_half_skinny`) for `t<=16`. Reverted: MoE skinny t16 (IQ4XS regressed), MoE t8 skinny (slower than scalar grouped GEMV), head Q4 skinny (occupancy/reduction regression). |
| E19 Gemma fused decode epilogue | Paired epilogue block median 0.68 -> 0.52 ms (3 kernels -> 1, 60 fewer dispatches/token); logits maxdiff 0.0 at N=32/512 | **Kept**: `rms_norm_epilogue_moe_fused` combines dense `post_norm_1` + MoE combine + `post_norm_2` + `epilogue2` in one kernel. Reverted: fused router GEMV+select via atomic counter (relaxed atomics only; cross-threadgroup visibility unsafe; logits diverged) and an array-indexed register variant that miscompiled. |
| E20 DFlash draft-chain audit | Already one command buffer per draft round (all 5 layers, head, argmax, deferred injection). Streaming parity verified. | No code change. |
| E10 DFlash draft row skip | Draft SWA=2048 but layer 4 is full attention; CLI `spec` hardcodes max_ctx=2048 so tested prompts had zero skippable rows. SWA-only skip on a 3002-token server prompt was output-identical but timing was load-dominated and injection is a small fraction of prefill. | **Reverted**. |
| E15 / E21 Metal compile cache and setup audit | macOS persistent per-user Metal cache already gives warm second-process compilation (~10-20 ms); a disk archive added ~180 ms first-run serialize for ~1.4 ms warm savings. Per-token non-GPU overhead measured ~0.38 ms (1 token) / ~0.73 ms/token (16 tokens), no ~0.48 s per-request cost. | **No change**. |

Guardrails: combined build ok, `just check` passed, VM tests 251/251,
`just check-metal` passed, Qwen logits top-1/top-10 parity on `qfuse_32`
(maxdiff 0) and `qfuse_5` (maxdiff 0.003, top-1/top-10 identical), Gemma
logits maxdiff 0.0 at N=32/512, greedy chat `The capital of France is
**Paris**.`, Qwen greedy MTP vs plain token-identical, `git diff --check`
clean.


## Climb 5: E01 clean paired ABBA baseline (2026-12-31)

- **Worktree:** `/Users/juanbenjumea/worktrees/vein/exp-e01-clean-baseline-ab`
  (branch `exp/e01-clean-baseline-ab`).
- **Comparison:** current `main@60ed4eb` (includes E03, E19, E17, E22, E31,
  E34, E02, E07, E09 kept wins) vs pre-climb baseline `6640487`.
- **Builds (both succeeded with Blood 0.0.28, no workspace trimming needed):**
  - new: `blood build phase0.main -o /tmp/vein_e01_new` from `60ed4eb`
  - old: `git archive 6640487 | tar -x -C /tmp/vein_e01_old_src` then
    `blood build phase0.main -o /tmp/vein_e01_old` in that export, using
    `/tmp/vein_e01_old_src/shaders/mac/*.metal`.
- **Host/power:** MacBook Air M5, 32 GB, macOS 27.3; `pmset -g batt` showed
  `AC Power`, `100%; charged` for every run. Host was **not quiet**: `uptime`
  load average ranged ~3.3-14.9 across the runs due to concurrent `tinyperf`,
  clang/rustc, and other vein experiment workers (E05/E32/etc.) holding CPU,
  memory bandwidth, and sometimes the GPU lock. Absolute numbers are therefore
  well below the quiet-host baselines (e.g. Gemma decode ~27-30 t/s vs ~49 t/s,
  Qwen decode ~30-37 t/s vs ~57 t/s, Qwen pp512 ~483-676 t/s vs ~1000 t/s).
- **Protocol:** one `flock -x /tmp/vein-gpu.lock -c '...'` session ran each
  workload as paired **ABBA** (`old, new, new, old`), recording `uptime` and
  battery before every invocation. GPU/process load is included in each
  process; `prefill-bench` warms in-process (4 reps) and reports 3 timed reps;
  decode benches use `reps=16` (Qwen) / `reps=32` (Gemma).
- **Commands (paths abbreviated: `$Q`, `$G`, `$D` are the resolved GGUF blob
  paths; `$SH` is the old or new `shaders/mac` directory):**

```sh
Q=/Users/juanbenjumea/ai-models/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/blobs/df27a780435b7b45c2597536112ea3cb091f8544c3d0c3318d9f4258b31f7adf
G=/Users/juanbenjumea/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/blobs/d208665ab1cd3a69f7a9a4bc59430e8448c8093d9b06334f566ac59d6d504a03
D=/Users/juanbenjumea/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/blobs/b353b64a95f4a498ce036969df21a15191cc85800722a3e1f62f6110b91f01b2

# Qwen
vein qwen prefill-bench "$Q" /tmp/qfuse_512.u32 3 "$SH/qwen.metal" 512
vein qwen prefill-bench "$Q" /tmp/qids600.u32 3 "$SH/qwen.metal" 1024
vein qwen prefill-bench "$Q" /tmp/qids1024.u32 3 "$SH/qwen.metal" 2048
vein qwen bench "$Q" 16 "$SH/qwen.metal" 512
VEIN_MTP_STATS=1 vein qwen gen "$Q" /tmp/qfuse_32.u32 64 "$SH/qwen.metal" 1024
VEIN_MTP_STATS=1 vein qwen chat "$Q" /tmp/e03_qwen_chat.json 64 "$SH/qwen.metal" 1024

# Gemma-4
vein gemma4 prefill-bench "$G" /tmp/g_ids512.u32 "$SH/gemma4.metal" 0 3
vein gemma4 prefill-bench "$G" /tmp/e07_g_ids1024.u32 "$SH/gemma4.metal" 0 3
vein gemma4 bench "$G" 32 "$SH/gemma4.metal"
VEIN_SPEC_PROF=1 vein gemma4 spec "$G" "$D" /tmp/count_ids.u32 32 3 "$SH/gemma4.metal" "$SH/dflash.metal"
vein gemma4 spec-chat "$G" "$D" /tmp/hc2_chat.json 32 3 "$SH/gemma4.metal" "$SH/dflash.metal"
vein gemma4 spec "$G" "$D" /tmp/hc2_ids.u32 32 3 "$SH/gemma4.metal" "$SH/dflash.metal"
```

### Paired ABBA results (old=`6640487`, new=`60ed4eb`; order old, new, new, old)

| Workload | old 1 | new 1 | new 2 | old 2 | old mean | new mean | paired delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen pp512 t/s | 525.8 | 675.5 | 482.6 | 497.9 | 511.9 | 579.1 | **+13.1%** (noisy: new spread 40%) |
| Qwen pp600 (N=600) t/s | 424.8 | 405.4 | 413.3 | 404.1 | 414.5 | 409.4 | **-1.2%** |
| Qwen pp1024 t/s | 471.0 | 487.2 | 487.0 | 594.3 | 532.7 | 487.1 | **-8.6%** (old2 outlier) |
| Qwen decode t/s | 35.97 | 36.64 | 35.73 | 29.87 | 32.92 | 36.19 | **+9.9%** (ms/tok 30.64 -> 27.64, -9.8%) |
| Qwen MTP gen total ms | 1568.8 | 1734.5 | 1641.7 | 1740.4 | 1654.6 | 1688.1 | **+2.0% time** (slightly slower; tokens identical, 46 accepted) |
| Qwen MTP chat total ms | 1994.6 | 1783.8 | 1818.4 | 1807.8 | 1901.2 | 1801.1 | **-5.3% time** (faster; 43/44 accepted) |
| Gemma-4 pp512 t/s | 485.4 | 502.0 | 495.1 | 499.7 | 492.6 | 498.6 | **+1.2%** |
| Gemma-4 pp1024 t/s | 532.7 | 522.7 | 516.1 | 531.2 | 532.0 | 519.4 | **-2.4%** |
| Gemma-4 decode t/s | 26.82 | 30.09 | 27.29 | 29.81 | 28.32 | 28.69 | **+1.4%** (ms/tok 35.42 -> 34.94, -1.4%) |
| Gemma-4 DFlash `spec` count t/s | 14.68 | 13.37 | 14.37 | 13.86 | 14.27 | 13.87 | **-2.8%** (11 rounds, 23/33 accepted, tokens identical) |
| Gemma-4 DFlash `spec` hc2 t/s | 33.17 | 32.28 | 33.12 | 31.90 | 32.54 | 32.70 | **+0.5%** (5 rounds, 6/15 accepted, tokens identical) |
| Gemma-4 `spec-chat` | identical text | identical | identical | identical | — | — | text `The capital of France is **Paris**.`; CLI prints no `spec_ms` |

MTP timings are `fill_ns + draft_ns + verify_ns` from `VEIN_MTP_STATS=1`
(Qwen gen: old 1568.75/1740.44 ms, new 1734.48/1641.70 ms; chat: old
1994.58/1807.77 ms, new 1783.82/1818.37 ms). Qwen MTP gen tokens were
identical across all four runs; Gemma `spec` count and hc2 token lists and
`spec-chat` text were identical across all four runs. Qwen chat output was not
separately diffed (the later parity run timed out waiting on the shared GPU
lock while another worker held it).

### Parity gate

`tools/nll_gate.py` on `/tmp/qfuse_512.u32` at positions `32,128,255,511`
(vocab 248320), old binary+shaders vs new binary+shaders:

- **NLL gate: PASS**
- NLL delta (new - old): **-0.048258 +/- 0.032352** (paired SE)
- top-1 agreement **100% (4/4)**; top-10 overlap **95%** (exact 3/4)
- max KL(old||new) **0.003943**, mean KL **0.002562**

### Verdict / noise notes

- Host load was high and variable throughout (load average 3.3-14.9, with
  `tinyperf`/clang/other experiment workers at ~100% CPU), so **no wall delta
  is above noise**; the +/-10-40% within-workload spreads exceed every paired
  delta except the noisy Qwen pp512/decode swings. All absolute numbers are
  degraded relative to the quiet-host baselines and are **not** used to update
  the `docs/mac.md` summary table.
- Correctness/parity checks passed (NLL gate PASS; token/text parity on MTP
  gen, DFlash count/hc2 and `spec-chat`). A clean quiet-host rerun of these
  same ABBA commands is still needed for publishable wall deltas.
