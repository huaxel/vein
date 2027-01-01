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
| `itl_ms` | per request, spacing between consecutive non-empty deltas; n, p50, p95, max. |
| `gaps_ms.overlap_prefill` | inter-delta gaps whose interval overlaps another request's client-side prefill window (its send to its first delta). |
| `gaps_ms.other` | every other inter-delta gap. |
| `stalls_ms.*` | the same two buckets restricted to gaps of at least `--stall-ms` (default 50 ms). |
| `prefill_cache_hits` | requests whose final frame reported `timings.cache_n` > 0, i.e. a reused prefix instead of a prefill. |
| `prefill_short_requests` | requests whose `timings.prompt_n` was below their `usage.prompt_tokens`. |

Token counts come from the final streaming frame's `usage.completion_tokens`
when the server reports it; one SSE delta is not one token, especially under
speculation. Without usage the tool counts non-empty deltas, marks the request
`tokens_source: chunks`, and reports the split in
`requests_with_usage`/`requests_chunk_fallback`. Requests whose usage count
differs from their delta count are counted in `token_count_mismatch_requests`.

Every request is in the totals: HTTP errors, mid-stream truncation (a stream
that ends without [DONE] is `incomplete`), socket timeouts and disconnects
keep their partial deltas and are counted by status in `statuses` and in
`tokens.from_incomplete_requests`.

Every request sends `cache_prompt: false`, so the server must report
`timings.cache_n` 0 and `timings.prompt_n` equal to `usage.prompt_tokens`.
A reused prefix or an evaluated-prefix count below the prompts tokens would
mean the run skipped the prefill interference it is meant to measure, so
both are counted in `prefill_cache_hits` / `prefill_short_requests` and
treated as non-comparable too (`--cache-prompt` opts out of that check).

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
- Inter-token latency is delta spacing. Under speculation a delta can carry
  several tokens, so per-token spacing is not observable.
- Steady-window tokens are prorated per request (usage tokens divided by that
  request's delta count) because deltas are not tokens; `steady_tokens` and
  `windows.steady_s` are reported so the rate can be recomputed.
- The window is short when the run is short, and `steady_tps` is `null` when
  fewer than C requests were ever in flight together; `windows.steady_s` says
  how much time the rate covers, so a 2 s window is not read like a 120 s one.

This is enough to say how often a decode stream stalled while another request
was waiting for its first token, and how large that share of the tail is. It is
not enough to prove which server work caused a given stall. A server-side trace
would be needed for that; it is deliberately not in this tool, because a
client-side bound was sufficient for the backlog question and a trace would
have touched the scheduler.

## Tests

The unit tests run against a fake SSE server on an ephemeral 127.0.0.1 port and
need no GPU or model: they cover a multi-token chunk counted from usage, an
injected 260 ms prefill stall that must land in `overlap_prefill`, a slowdown
with no concurrent prefill that must not, HTTP errors, truncated streams and
timeouts staying in the totals, a 300 ms initial prefill burst that the steady
window must exclude (the old window definition measures 3.3x lower on that
run), the non-ok warning and exit code, the steady-window boundary and tail
arithmetic, and an HTTP/1.1 close-delimited stream read incrementally (a
buffered body would collapse the inter-token spacing and fail the test).

    python3 -m unittest discover -s tools -p 'test_serving_load_bench.py' -v

## Real run (GPU, after the GPU is free)

Build the host binary outside any GPU lock, then start the 8-slot server on a
free port and leave it running in its own shell:

    cd gufo_host && ./build.sh
    export SHARD1=/mnt/ai_models/models/gufo-qwen4-q4kxl/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
    export SHARD2=/mnt/ai_models/models/gufo-qwen4-q4kxl/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
    export DFLASH=/mnt/ai_models/models/gufo-qwen4-dflash2/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf
    export VEIN_CLR=$(nix build --no-link --print-out-paths "nixpkgs#rocmPackages.clr^out")/lib
    flock -x /tmp/vein-gpu.lock timeout 1800 \
      env LD_LIBRARY_PATH="$PWD:$VEIN_CLR" \
      ./blood-host serve "$SHARD1" "$SHARD2" 18480 qwen4 "$DFLASH" -

The benchmark drives that server over loopback only, so it needs no GPU lock
of its own. From the repository root, with the server listening on 18480:

    # 120 s of mixed load at half the slot count, after warm kernels
    python3 tools/serving_load_bench.py --port 18480 --concurrency 4 \
      --warmup 4 --duration 120 --seed 7 \
      --json serving-c4.json --records serving-c4-records.json

    # same mix at the slot limit (8 slots; a ninth concurrent request is 503)
    python3 tools/serving_load_bench.py --port 18480 --concurrency 8 \
      --warmup 4 --duration 120 --seed 7 \
      --json serving-c8.json --records serving-c8-records.json

    # decode-heavy control: no long prompts
    python3 tools/serving_load_bench.py --port 18480 --concurrency 4 \
      --warmup 4 --duration 120 --seed 7 --long-share 0 \
      --json serving-c4-decode-heavy.json

    # prefill-heavy control: long prompts, short answers
    python3 tools/serving_load_bench.py --port 18480 --concurrency 4 \
      --warmup 4 --duration 120 --seed 7 --long-share 1 --long-out 16 32 \
      --json serving-c4-prefill-heavy.json

The JSON files are run artifacts, not tracked outputs.

Read `steady_tps` for full occupancy, `agg_tps` for the whole run including
the drain, `tail_s` for how long the last requests take, and compare
`gaps_ms.overlap_prefill` with `gaps_ms.other` for what share of the
inter-token tail other requests prefills explain. If `statuses` shows
`http_error`, `--concurrency` exceeded the 8 slots: the tool exits 1 and says
the figures are not comparable, so lower the concurrency and re-run.

Repeat a run with the same `--seed` for the same prompt and answer sequence.
Each prompt starts with a per-run salt (`--salt`) and requests set
`cache_prompt: false`, so no run is warmed by a previous run prefix cache;
pass the recorded `salt` to reproduce a sequence exactly.

## Measured on gfx1151 (2027-01-01)

Qwen4-35B-A3B Q4_K_XL with DFlash2, `--warmup 2 --duration 120 --seed 7`,
`halo-box` stopped, no failed requests. Short prompts average about 140 tokens
and long ones about 1,750.

| Run | `steady_tps` | TTFT p50 / p95 | p95 gap between deltas | `tail_s` |
|---|---:|---:|---:|---:|
| C=4, mixed | 156.7 | 1.49 / 2.70 s | 45 ms | 4.9 s |
| C=4, mixed, repeat | 155.4 | 1.51 / 2.61 s | 43 ms | 4.2 s |
| C=4, short prompts only | 158.4 | 1.00 / 1.36 s | 34 ms | 1.4 s |
| C=8, mixed | 193.4 | 2.55 / 4.10 s | 64 ms | 6.5 s |

About half of all request time passes before the first token, even for short
prompts. These runs used one packed-prefill layer per tick
(`VEIN_PACK_LAYERS=1`) out of 40, and the median gap between decode bursts is 28 ms (short, C=4),
33 ms (mixed, C=4) and 51 ms (C=8). Forty ticks predict 1.1, 1.3 and 2.0 s,
close to the measured medians. Raising the setting
confirmed it: the wait falls as layers per tick rise, and the default is now 4
(see [`server-api.md`](server-api.md#prefill-and-decode-interleaving-linux-rocm)). One short
request in the short-only run waited 16.2 s and one at C=8 waited 8.9 s; the
cause is unknown. The host ran with Blood `w8a8_hcdown` disabled by a kernel ABI
mismatch.
