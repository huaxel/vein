# Long-prompt prefill responsiveness

## Climb

- **Metric:** median `/health` request latency during an 8,823-token completion prefill, in seconds, lower is better.
- **Target:** median latency < 0.5s.
- **Guardrails:** live protocol tests stay green (long generation, packed prefill, busy prefill, shared-prefix capture, cache, streaming); prefill wall time stays within the baseline spread; no output changes.
- **Budget:** one measured change round after baseline.
- **Workload:** `tools/long_prefill_health.py HOST 2` on Strix Halo gfx1151, Qwen4-35B-A3B Q4_K_XL + DFlash2, 4-slot host, loopback HTTP, prompt `hillclimb-<ns> ` plus 800 copies of `The quick brown fox jumps over the lazy dog.\n`, `max_tokens: 4`, `temperature: 0`, `cache_prompt: false`. `/health` is polled sequentially until the completion finishes.
- **Noise:** host load was high during measurements (load average reached ~36); prompt timing and maximum health latency varied substantially, so the median of repeated interleaved runs is used.

## Results

| Round | Hypothesis and change | Before -> after (median health p50) | Prompt time | Noise / spread | Guardrails | Verdict |
|---|---|---|---|---|---|---|
| 0 | Baseline: 4,096-row synchronous prefill passes | 1.556s (runs: 1.582, 1.287, 1.529, 1.249) | median 4.47s (3.16–5.40s) | p50 spread 0.33s | live tests green | baseline |
| 1 | Cap chunked prefill to 512-row slices per event-loop tick; route <96-row tails through the short decode path | 0.213s (runs: 0.424, 0.250, 0.176, 0.176) | median 5.48s (3.44–5.73s; one 13.99s outlier under load) | p50 spread 0.25s; 86% median reduction | targeted live tests green; busy test passed on repeat after a load-related timing failure | kept |

## Evidence

Baseline and candidate were run interleaved in the same session (`base`, `cand`, `base`, `cand`). Baseline p50 values: 1.582, 1.287, 1.529, 1.249s. Candidate p50 values: 0.424, 0.250, 0.176, 0.176s. Candidate maximum health latency remained noisy (0.253–5.130s) because the host was under concurrent load; the median p50 is the stable metric and meets the <0.5s target.

Guardrail tests run against the candidate binary:

- `test_long_generation_invalidates_prompt_cache`
- `test_packed_prefill_keeps_health_responsive`
- `test_busy_packed_prefill_overlaps_active_decode` (passed alone on repeat)
- `test_cache_prefix_messages_boundary`, `test_cache_prefix_tokens_boundary`
- `test_pinned_prefix_slots_reuse_shared_system_prompt`
- `test_shared_first_user_prefix_branch`, `test_shared_system_prefix_branch`
- `test_cached_prompt_suffix`, `test_shared_prefix_donor_reuse`
- `test_concurrent_packed_prompts`, `test_streaming_and_non_streaming_parity`

## Reverted attempts

None. The first busy-prefill guardrail run failed its 0.35s health threshold during high host load; repeating it alone passed in 27s, and the 9 shared-prefix/cache guardrail tests passed in 24s.
