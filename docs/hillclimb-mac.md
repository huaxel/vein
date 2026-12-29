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

No rounds yet.
