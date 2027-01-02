# Sustained-load serving benchmark

`tools/serving_load_bench.py` keeps C requests in flight against a running
Linux multi-slot server and issues a new one whenever one finishes, so arrivals
never stop. It answers the question RF-11 left open: what steady throughput,
tail inter-token latency and drain time look like while short and long prompts
keep arriving and prefills keep interleaving with active decode.

It is a client. It starts no server, changes no scheduler code, and reads only
what the HTTP stream exposes.

## What it measures

| Field | Definition |
|---|---|
| `steady_tps` | completion tokens whose delta arrived in the full-occupancy window, divided by that window length. The window opens only once every one of the first C requests has produced its first delta (or settled without one), so the initial burst where all C requests are still prefilling is excluded, and closes at the last send; the drain after it is excluded too. The excluded burst is `windows.burst_s`, the window `windows.steady_s`. |
| `agg_tps` | all completion tokens of the run divided by wall time from the first send to the last request end, so the drain tail is included. |
| `tail_s` | time from the last send to the last request end: how long the server keeps working after arrivals stop. |
| `ttft_ms` | per request, send to first non-empty delta; n, p50, p95, max. |
| `step_ms` | per request, time between decode passes: deltas within `--step-merge-ms` (default 5) of a pass's first delta count as that pass. Read this for stalls. |
| `steady_step_ms` | `step_ms` restricted to gaps inside the steady window. This is the p95 to quote for latency under continuous arrivals. |
| `tpot_ms` | per request, (last delta - first delta) / (usage tokens - 1): mean time per output token. |
| `itl_ms` | raw spacing between consecutive deltas. With speculation it is mostly near zero; see below. |
| `gaps_ms.overlap_prefill` | `step_ms` gaps whose interval overlaps another request's client-side prefill window (its send to its first delta). |
| `gaps_ms.other` | every other `step_ms` gap. |
| `prefill_windows_covered_s` | time during which at least one request was waiting for its first delta. |
| `stalls_ms.*` | the same two buckets restricted to gaps of at least `--stall-ms` (default 50 ms). |
| `prefill_cache_hits` | requests whose final frame reported `timings.cache_n` > 0, i.e. a reused prefix instead of a prefill. |
| `prefill_short_requests` | requests whose `timings.prompt_n` was below their `usage.prompt_tokens`. |

Token counts come from the final streaming frame's `usage.completion_tokens`
when the server reports it; deltas and tokens do not map one to one. Without usage the tool counts non-empty deltas, marks the request
`tokens_source: chunks`, and reports the split in
`requests_with_usage`/`requests_chunk_fallback`. Requests whose usage count
differs from their delta count are counted in `token_count_mismatch_requests`.

The server sends one frame per accepted token, all at the end of a speculative
pass. Eight tokens from one 40 ms pass therefore give seven gaps near zero and
one of 40 ms, which drags `itl_ms` percentiles down without anything getting
faster. `step_ms` counts that pass once.

Every request is in the totals: HTTP errors, mid-stream truncation (a stream
that ends without [DONE] is `incomplete`), error frames sent after the headers
(`stream_error`, even though [DONE] follows), socket timeouts and disconnects
keep their partial deltas and are counted by status in `statuses` and in
`tokens.from_incomplete_requests`.

Every request sends `cache_prompt: false`, so the server must report
`timings.cache_n` 0 and `timings.prompt_n` equal to `usage.prompt_tokens`.
A reused prefix or an evaluated-prefix count below the prompts tokens would
mean the run skipped the prefill interference it is meant to measure, so
both are counted in `prefill_cache_hits` / `prefill_short_requests` and
treated as non-comparable too (`--cache-prompt` opts out of that check).

A dead or refusing server answers in well under a millisecond, so a closed loop
would issue thousands of doomed requests and bury the totals. The run stops
issuing after `--max-consecutive-failures` in a row (default 10) and reports
`stopped_early`; requests already issued still finish or fail normally.

Any request that did not finish cleanly makes the figures non-comparable:
the tool prints `N of M requests did not complete cleanly (...)`, says the
throughput and latency figures cannot be read, and exits 1. The JSON is
still written so the failed run can be inspected. A clean run exits 0.

The summary carries a `limits` field with the same caveats listed below.

## What the client view cannot establish

- Client-side prefill windows are upper bounds. A request's [send, first delta]
  window also contains admission queueing, tokenization and network time, so a
  gap bucketed as `overlap_prefill` may not have overlapped a real prefill pass,
  and a prefill that delayed a slot before that request's own send is invisible.
- A gap is not attributable to a cause. The client cannot separate an
  overlapping prefill from a scheduler stall, a recompile, a page-cache miss or
  its own slow read.
- `timings.prompt_ms` does not tighten that window: its clock starts when the
  request is admitted, so it also includes waiting for a prefill turn.
- Long gaps are more likely to overlap any window by chance. When
  `prefill_windows_covered_s` is close to `wall_s`, nearly every gap lands in
  `overlap_prefill` and the split says little; compare with the
  `--long-share 0` run instead.
- `step_ms` assumes frames of one pass arrive within `--step-merge-ms` and
  passes are further apart. In the gfx1151 runs below, at most 0.01% of gaps
  fell between 1 and 10 ms, and any threshold in that range gave the same
  percentiles.
- Steady-window tokens are prorated per request (usage tokens divided by that
  request's delta count) because deltas are not tokens; `steady_tokens` and
  `windows.steady_s` are reported so the rate can be recomputed.
- The window is short when the run is short, and `steady_tps` is `null` when
  fewer than C requests were ever in flight together; `windows.steady_s` says
  how much time the rate covers, so a 2 s window is not read like a 120 s one.

This shows how often a decode stream stalled while another request was waiting
for its first token, and how long those stalls were. It does not show which
server work caused a given stall. That needs an opt-in server-side trace of
prefill and decode ticks, which does not exist yet.

## Tests

The unit tests run against a fake SSE server on an ephemeral 127.0.0.1 port and
need no GPU or model: they cover a multi-token chunk counted from usage, an
injected 260 ms prefill stall that must land in `overlap_prefill`, a slowdown
with no concurrent prefill that must not, HTTP errors, truncated streams and
timeouts staying in the totals, a 300 ms initial prefill burst that the steady
window must exclude, speculative passes that must not dilute `step_ms`, error
frames inside a stream, the non-ok warning and exit code, the steady-window boundary and tail
arithmetic, and an HTTP/1.1 close-delimited stream read incrementally (a
buffered body would collapse the inter-token spacing and fail the test).

    python3 -m unittest discover -s tools -p 'test_serving_load_bench.py' -v

## Real run (GPU, after the GPU is free)

Run from the repository root in bash. The build needs the pinned Gufo checkout
(`GUFO`) and `BLOOD_CC`, and no GPU:

    export GUFO=/home/juan/projects/oss-repos/gufo
    export BLOOD_CC=$(nix build --no-link --print-out-paths "nixpkgs#llvmPackages_22.clang^out")/bin/clang
    CLR=$(nix build --no-link --print-out-paths "nixpkgs#rocmPackages.clr^out")
    OUT=$(mktemp -d -t vein-serving.XXXXXX)
    gufo_host/build.sh "$OUT"

Start the server and leave it running. It holds the GPU lock for the whole
session, so stop it (ctrl+c) when the benchmarks are done:

    M=/mnt/ai_models/models
    Q=$M/gufo-qwen4-q4kxl/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL
    flock -x /tmp/vein-gpu.lock timeout 1800 \
      env LD_LIBRARY_PATH="$OUT:$CLR/lib" \
      "$OUT/blood-host" serve "$Q-00001-of-00002.gguf" "$Q-00002-of-00002.gguf" \
      18480 qwen4 "$M/gufo-qwen4-dflash2/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf" -

In a second shell, from the repository root, without the lock (the server
already holds it):

    bench() { python3 tools/serving_load_bench.py --port 18480 --warmup 4 \
      --duration 120 --seed 7 --json "$1.json" --records "$1-records.json" "${@:2}"; }
    bench c4 --concurrency 4
    bench c8 --concurrency 8                          # all 8 slots
    bench c4-no-long --concurrency 4 --long-share 0   # baseline for stalls
    bench c4-long-only --concurrency 4 --long-share 1 --long-out 16 32
    bench c4-chunked --concurrency 4 --long-share 1 --long-words 3300 3400

The last run sends only prompts above 4,096 tokens (about 5,400 here), which
take the chunked prefill path; the others stay on the packed path. Keep it
long-only: the same lengths mixed with short prompts kill the server, see the
measured notes below. Check `prompt_tokens` in the records
file to confirm the lengths. Pass `-` in place of the DFlash2 path to measure
without speculation. Prompts are random words, so speculative acceptance, and
with it throughput, may differ from real text.

A nonzero exit means the figures are not comparable; the message says why. HTTP
503 usually means something else was using a slot or `--concurrency` is above 8.

The same `--seed` gives the same sequence of prompts and lengths. Each prompt
also starts with a per-run salt; pass the recorded `salt` as `--salt` to repeat
the prompts exactly. How many requests fit in `--duration` still varies.

## Measured on gfx1151 (2027-01-01)

Qwen4-35B-A3B Q4_K_XL with DFlash2, `--warmup 2 --duration 120 --seed 7`,
`halo-box` stopped, no failed requests. Short prompts average about 140 tokens
and long ones about 1,750.

| Run | `steady_tps` | TTFT p50 / p95 | `itl_ms` p50 / p95 | `step_ms` p50 / p95 | `tail_s` |
|---|---:|---:|---:|---:|---:|
| C=4, mixed | 156.7 | 1.49 / 2.70 s | 0.03 / 45 ms | 34 / 50 ms | 4.9 s |
| C=4, mixed, repeat | 155.4 | 1.51 / 2.61 s | 0.04 / 43 ms | 33 / 50 ms | 4.2 s |
| C=4, short prompts only | 158.4 | 1.00 / 1.36 s | 0.03 / 34 ms | 28 / 40 ms | 1.4 s |
| C=8, mixed | 193.4 | 2.55 / 4.10 s | 0.04 / 64 ms | 51 / 73 ms | 6.5 s |

`step_ms` was computed afterwards from the saved per-request delta times over
the whole run, not only the steady window. Between 61% and 64% of raw gaps were
under 1 ms, which is why `itl_ms` understates latency here.

About half of all request time passes before the first token, even for short
prompts. These runs used one packed-prefill layer per tick
(`VEIN_PACK_LAYERS=1`) out of 40, and the median gap between decode bursts is 28 ms (short, C=4),
33 ms (mixed, C=4) and 51 ms (C=8). Forty ticks predict 1.1, 1.3 and 2.0 s,
close to the measured medians. Raising the setting confirmed it: the wait falls as
layers per tick rise, and the default is now 4 (see
[`server-api.md`](server-api.md#prefill-and-decode-interleaving-linux-rocm)). One
short request in the short-only run waited 16.2 s and one at C=8 waited 8.9 s. Each
had 93 tokens and was the only prompt under 96 tokens in its run; 31 and 9
later requests got their first token before it. In these runs the server started
another packed pass whenever a packable prompt was pending, and prompts outside
96..4,096 tokens cannot join one, so they waited until none was left. The chunked
run above may show long waits for the same reason.

Admission now takes the longest-waiting prompt first (`vein.pack_policy.admit`).
VM tests cover the rule, and the A/B below measures it at C=8 and C=4; the older
runs above are unmeasured on that side.
The host ran with Blood `w8a8_hcdown` disabled by a kernel ABI
mismatch.

## Mixed long-prompt load crashes the server (2027-01-01)

Runs on `2e41301` (the commit before the admission-order fix), Qwen4-35B-A3B
Q4_K_XL with DFlash2, `--warmup 2 --seed 7`, prompt cache off:

| Load | Result |
|---|---|
| `--long-share 1 --long-words 3300 3400`, C=4, 120 s | 36/36 clean, prompts 5,417-5,624 tokens, `steady_tps` 85.2 |
| the same shape, C=1 / 2 / 4, 30 s each | 13 / 14 / 16 clean requests, server alive (too short to read a rate) |
| mixed, every prompt at most 3,986 tokens, C=4, 60 s | 64/64 clean |
| mixed, `--long-words 2700 3600`, C=4, 90 s | exits about 25 s in with `blood-host: malformed input (code 27901)`; 27 requests finish (largest 5,954 tokens), then disconnects |
| mixed, `--long-words 2700 3600`, C=2, 60 s | exits about 39 s in, same 27 then disconnects |
| mixed, C=2, DFlash2 disabled (`-` in its place) | exits about 39 s in, same |
| one solo request, 18,690 prompt tokens | finished in 8.0 s |
| one solo request, 20,400 prompt tokens | same `malformed input` exit |

The trigger is a prompt above 4,096 tokens, which takes the chunked per-slot
prefill path, together with shorter prompts that use the packed path. Prompts
above 4,096 tokens on their own are fine even for 36 requests over 120 s, since
no pass can pack them, and speculation is not involved. A prompt near 20k
tokens also triggers it alone. `--seed 7` reproduces the crash
at the same request every time. It reproduced on both sides of the admission
change, so it is older than that change.

### Cause and fix (2027-01-02)

The exit was never a HIP error. `27901` is `hip_ok`'s encoding of a kernel
failure, `site * 1000 + 900 + |rc| % 100`, so it reads as site 27, rc -1:
`Layer.hc_down`, the mixer-down projection. Instrumenting `gk_hc_down` printed
`hc_down refused, n=48 rank=256 hc=8192 hip=no error`: the kernel was asked for
a 48-token batch. `HcDownF16Gemm` works in whole 64-row tiles and returns false
for `n_tokens < 96` by design, the shim maps that refusal to -1, and the host
treats any -1 as fatal.

The 48 rows came from the slice clamp in `m_prefill_step`: a pass is emitted in
`PREFILL_SLICE` (512) token slices, so the last slice of a pass can be any
remainder, including one under the 96-row floor. Nothing enforced it, so a
single short final slice killed every slot. The same 96-row floor is why prompts
under 96 tokens cannot join a packed pass.

The fix takes the rest of the pass instead of a final slice under 96 rows
(`gufo_host/host/serve_multi.blood`, `m_prefill_step`); the buffers already cover
it, because they are sized for the longest pass of the prompt. Measured on
`36ecfba` + the fix, same box and model:

| Load | Before | After |
|---|---|---|
| mixed `--long-words 2700 3600`, C=4, 90 s | exits after 25-27 requests | **80/80 clean**, 115.6 t/s |
| solo 20,401-token request | `malformed input (code 27901)` | **7.3 s**, completes |
| solo 17,201 / 18,801-token requests | completed | 6.2 / 6.7 s, completes |
| `--long-share 1 --long-words 3300 3400`, C=4, 120 s | 36/36 clean, 85.2 t/s | 37/37 clean, 89.7 t/s |
| default mix, C=4, 120 s | (unaffected) | 166/166 clean, 171.7 t/s |
| mixed `--long-words 2700 3600`, **C=8** (every slot), 90 s | exits after 22 requests, same code | **89/89 clean**, 130.6 t/s |

**A second trigger of the same exit was the system-prefix capture**
(`TODO-8ca0ed34`): with `cache_prompt` on, a chat request arms a capture boundary
at its system prefix, and a short system prompt split the first pass there —
under the floor again. Verified on `2291224`: `/v1/chat/completions` with system
`Be terse.` and a ~2.8k-token user message exited the server before answering.
Every run in this document sends plain completions with `cache_prompt: false`, so
none of them reaches that path; `serving_load_bench.py --chat --system 'Be
terse.' --cache-prompt` now sends it, which is how the regression is driven
rather than by hand. Both sources now live in one place: `prefill_step_len`
(`shared/passes.blood`) chooses the next step, honours a capture boundary only
when it clears the floor and fits inside a slice, and folds a short tail into the
step instead of emitting it. Its VM test pins the invariant over 11 pass lengths
and 10 boundary positions, including the cases the old clamp got wrong, so the
class is covered without a GPU. With both capture boundaries at 0 it reduces to
the old slice rule, which is the path every benchmark here takes.

**Why every caller is now above the floor.** `HcDownF16Gemm` has three call
sites, all of them prefill: `run_block` for a single slot (`model.blood`),
`run_block_packed` for a packed pass (`batch.blood`), and a probe in
`layer.blood`. The decode and short-suffix paths do not use it at all — they run
the mixer through `Gufo.dense_q8_vec` (`decode.blood`, `mixer`), which is why
prompts under 96 tokens were always fine. For the three that do use it: a step is
`prefill_step_len` (never under `PREFILL_MIN` while the pass has that much left,
pinned by the VM test), the short-suffix path covers a remaining tail under 96,
and a packed pass always starts with a prompt of at least `MIN_PROMPT = 96`
(`vein.pack_policy.pack_eligible`), so its `total` clears the floor too.

The C=8 row is a control pair run for this purpose: the unfixed build (`36ecfba`)
dies with `malformed input (code 27901)` after 22 completed requests, so the C=8
shape does exercise the bug and the clean 89/89 is not a load that never reached
the short slice. Every 512-token pass now ends with either no leftover or at
least 96 rows, which is the invariant the fix rests on.

## Admission order, A/B (2027-01-01)

`2e41301` before against `32b0feb` after (waiting prompts admitted longest wait
first), C=8, default mix, 120 s each. Three identical solo prompts answered
byte-identically on both.

| Version | `steady_tps` | TTFT p95, prompts under 96 tokens | TTFT max | most later requests served ahead of one |
|---|---:|---:|---:|---:|
| before | 196.70 | 5,761 ms | 6,908 ms | 11 |
| after | 196.80 | 1,676 ms | 1,947 ms | 1 |

Throughput is unchanged and the worst first-token wait for short prompts falls
3.5x. One run per version, so only a difference this large means anything.

### At C=4 (2027-01-02)

`b33f8da` before against `e75e71f` after, same model and DFlash2 spec, `halo-box`
stopped, `--warmup 3-4 --duration 120 --seed 7`, one server per side and two runs
where noted. The default mix exposes nothing: it produced **no prompt under 96
tokens**, and a prompt outside 96..4,096 cannot join a packed pass, so the
starvation this change fixes has no cause there. The criterion needs prompts
outside that band, hence `--short-words 20 200 --long-share 0` (prompts 53-357
tokens, 32-33 of them under 96):

| C=4 run | version | `steady_tps` | TTFT p50 / p95 / max | p95, under 96 tokens | worst wait, under 96 | later requests served first |
|---|---|---:|---:|---:|---:|---:|
| default mix, two runs | before | 166.09 / 167.62 | 640/1263/1514 · 593/1370/2368 | – | – | – |
| default mix, two runs | after | 169.28 / 172.13 | 585/1626/2976 · 568/1337/1950 | – | – | – |
| short only | before | 169.53 | 553 / 812 / 1047 | 352 (n=1) | 352 ms | 0 |
| short only | after | 176.57 | 513 / 794 / 962 | 443 (n=1) | 443 ms | 0 |
| sub-96 mix, two runs | before | 162.63 / 158.11 | 555/849/1750 · 574/847/1763 | 1,045 / 825 ms | 1,750 / 1,763 ms | 2 / 3 |
| sub-96 mix, three runs | after | 165.31 / 156.32 / 158.07 | 548/821/951 · 575/870/1218 · 556/849/1120 | 739 / 666 / 577 ms | 786 / 750 / 636 ms | 0 / 0 / 0 |

- **The worst wait for a prompt under 96 tokens falls 2.3-2.8x**: 1.75-1.76 s before,
636-786 ms after, and the 95th percentile of that class 825-1,045 ms to 577-739 ms.
No later request is served ahead of an older short one on any after run (2-3 were
before).
- **No throughput cost is measurable.** The after side's three runs spread 156.3-165.3
t/s and the before side's two 158.1-162.6, so the ranges overlap; the earlier single
after run at 165.3 t/s was the top of that spread, not a speedup.
- **Where nothing falls outside the packable band the change is neutral**, as
intended: on the default mix the two sides' TTFT ranges overlap
(p95 1,263-1,370 against 1,337-1,626; max 1,514-2,368 against 1,950-2,976) and
throughput is 166.1-167.6 against 169.3-172.1.
- Three identical greedy prompts answered byte-identically on both sides and
within each side.
- Limits: the last two after runs were taken with `halo-box` running but no model
loaded (GTT 0.9 GiB), so a loaded model on the same box is unmeasured; the box also
carried other sessions' builds throughout.
