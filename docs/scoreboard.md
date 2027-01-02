# Canonical performance scoreboard

Goal: make vein the fastest local inference engine on the two machines we own
and can test — MacBook Air M5 (Metal) and Strix Halo (`gfx1151`, ROCm/HIP
first-class; Vulkan is kernel lab) — without trading away quality.

This file fixes the measurement contract. Per-experiment details and
kept/reverted outcomes stay in [`mac-experiments.md`](mac-experiments.md),
[`hillclimb-mac.md`](hillclimb-mac.md), and [`BACKLOG.md`](../BACKLOG.md).

## Rules

1. **One model resident at a time.** Every model load or benchmark runs under
   `flock -x /tmp/vein-gpu.lock` on both machines.
2. **Quiet, warm host.** Record load average and uptime before/after. Reject a
   run when another GPU client or heavy CPU job is active; re-run in a quiet
   window rather than reporting a loaded number as a result.
3. **Same model, quant, prompt, and interface.** Compare engines on the same
   file and request path. Do not mix GGUF Q4_0 with MLX 4-bit g64, or CLI
   kernel time with HTTP end-to-end time, and call it a head-to-head.
4. **Paired interleaving.** Use A/B/B/A order (`tools/bench_ab.py` for vein
   binaries, `tools/scoreboard_http.py` for HTTP servers). Report medians and
   ranges, not a single run.
5. **Quality gates before promotion.** Any optimization that changes
   arithmetic, quantization, KV format, or speculation must pass:
   - real-model greedy/token parity on fixed prompts,
   - top-1/top-10 logit agreement where logits are exposed,
   - `tools/nll_gate.py` (default: NLL delta <= 0.01, KL <= 0.01,
     top-1/top-10 >= 0.90) for multi-position quality,
   - `tests/golden/` checks where a snapshot exists,
   - `just check-metal`, `just test`, `just check`, and `just ci` as
     applicable.
   A prototype that has not passed these gates is not a scoreboard win.
6. **Record the negative result.** Every reverted experiment stays in the
   experiment ledger with its measurement and kill reason.

### Reproducibility gate (fixed 2027-01-01)

A quality claim needs the same input to give the same output. Qwen prefill did
not: identical `qwen logits` runs on the same prompt differed at every one of
the 248,320 logits above ~64 prompt tokens (N=512: max 0.263, mean 0.042),
while N=32/64, decode-only `qwen gen`, and the per-token path
(`VEIN_PREFILL=0`) were bit-identical.

**Root cause** (`shaders/mac/qwen.metal`, `q_router_select_batch` and
`q_router_select`): the max phase and the exp-sum phase share the same
threadgroup slot `red[0]`, and no barrier separated a thread's read of the
max from the first thread that wrote a sum partial into that slot. A fast
simdgroup could overwrite `red[0]` under a slower one, which then normalised
its routing weights by a partial sum: measured routing weights moved between
0.127 and 0.171 for one row, and a slot could collapse to ~1e-6. Candidates
were also retired through a per-thread register mutated inside a divergent
branch. Fixed by adding the missing barriers, moving the candidates to a
threadgroup array, retiring the winner through it, and taking the winner's
weight from the logits array.

**Evidence after the fix** (two runs each, same binary and prompt): N=128,
N=512 and N=600 are bit-identical; N=512 top-1 unchanged and top-10 10/10
versus the pre-fix build (logit MAE 0.034, the size of the old run-to-run
spread); greedy `qwen gen` output identical 16/16 tokens.

**Gates added** (`tools/metal_check.m`, run by `just check-metal`, no model
file): every batch kernel the prefill path uses is dispatched twice on
synthetic inputs and must return bit-identical output — `q_gemm_q4_tensor` at
three shapes, `q_conv_silu_batch` (output and ring state),
`q_gdn_step_batch` (output and state), `q_l2_heads_batch`,
`q_rmsnorm_batch_h`, `q_finish_ffn_batch`, `q_gemm_f32_batch`,
`q_gemm_half_tensor` and `q_router_select_batch`. The router case also
asserts the weights are a normalized descending top-k with no repeated expert.
That assertion alone cannot see the partial-sum bug, because the kernels
renormalize the selected weights at the end; the check that does is
`check_router_topk`, which compares the selected ids and weights against a CPU
softmax top-k over 24 dispatches of `router_select`, `q_router_select` and
`q_router_select_batch`. It is probabilistic: the old race is timing-dependent,
so it catches the pre-fix kernels in most runs rather than every one. The
harness restores in-place inputs (`q_finish_ffn_batch`,
`q_rmsnorm_add_batch_h`) between passes.

Server level: two server processes, the same 1239-token prompt and 32
greedy tokens, two interleaved runs each, now give one text hash across
all four runs (pre-fix: two distinct texts). Note that a second
request also reported cache_n=1239 with cache_prompt false, so a cold
run has to come from a fresh server process.

The check is a tool, not a one-off: `python3 tools/repro_check.py file`
runs any command twice and compares the output bytes, and `... http --port N`
sends one greedy request twice and compares the decoded text. Both exit 1 on a
mismatch, and `tools/test_repro_check.py` covers the pass and mismatch paths.

The numbers below come from the server's own `timings` object, so that object
is checked directly: `python3 tools/wire_timings.py --port N` sends real
requests and requires all seven llama.cpp fields, a positive time and rate for a
phase that did work, and a rate of 0 for a prompt that evaluated nothing. When
the response also reports `usage`, the counts must agree with it: `prompt_n`
equals `prompt_tokens - cache_n` and `predicted_n` equals the completion
count. The cross-check is conditional because llama.cpp 1.2.0 leaves `usage`
out of a streamed chat final chunk (it includes it on text completions), and the
tool is meant to run against either engine. `--concurrent N` sends N requests at
once so a batched server has to spread them across slots. It exits 2 when a rule
fails and names the request. `tools/test_wire_timings.py` covers the rules
without a server.

`tools/shaders_reduction_audit.py` looks for the same hazard statically. For
each `threadgroup` array it reports a read/write direction change with no
`threadgroup_barrier` between, when the two accesses sit under different
outermost `if` guards (different thread sets). Loops are transparent and their
bodies are walked twice, so the end of one iteration is checked against the
start of the next; helper functions taking `threadgroup` pointers are covered
too. It is a text scan, so a clean result is not a proof. Sites reviewed as safe
are listed with the reason in `REVIEWED`. `tools/test_shaders_reduction_audit.py`
pins known-bad and known-good shapes and requires the shipped shaders to be clean.

Besides the two Qwen router kernels, it found three kernels with a missing
barrier, all now fixed:

| Kernel | Used by | Hazard |
|---|---|---|
| `router_select` (`gemma4.metal`) | Gemma-4 single-token decode | max read vs sum write; sum read vs top-k write; `redi[0]` read vs next iteration's write |
| `attention_decode` (`gemma4.metal`) | Gemma-4 single-token decode | max read vs sum write |
| `d4_attn` (`dflash.metal`) | Gemma-4 DFlash draft | max read vs sum write |

None of these was seen to misbehave: they are ordering bugs found by reading,
not measured failures. Evidence that the fixes change nothing else, pre-fix vs
post-fix shaders with the same binary (ABBA order):

- `gemma4 logits` (the per-token decode path) at 32 and 512 tokens:
  bit-identical. A control that gives one simdgroup a partial max in
  `router_select` changes the 32-token logits, so the check can see that fault.
  The same control in `attention_decode` is invisible at 32 tokens (keys do not
  reach the second simdgroup) and has not been run at 512.
- `gemma4 spec`, 48 tokens: identical text, but the draft had 0 of 9 tokens
  accepted, so this says little about `d4_attn`.
- `gemma4 bench`, 4 runs each: 42.0-42.8 ms/token post vs 41.8-43.3 pre. No
  visible cost at this noise level (host load ~20-27).

Gemma-4 *prefill* uses `router_select_batch`, which already has these barriers.
`gemma4 prefill` at N=32 and N=512 is bit-identical across two runs.

### Server-side timings

Client wall time is not a kernel measurement: it mixes HTTP, tokenization,
prefill and decode. Both Mac engines therefore report the llama.cpp `timings`
fields, so a scoreboard row can separate the phases instead of guessing:

| field | meaning |
|---|---|
| `cache_n` | prompt tokens served from the prefix cache |
| `prompt_n` | prompt tokens actually evaluated |
| `prompt_ms` / `prompt_per_second` | time and rate for that prefill |
| `predicted_n` / `predicted_ms` / `predicted_per_second` | decode tokens, time and rate |

`prompt_ms` is measured around the prompt-evaluation call and `predicted_ms`
runs from the end of prefill to the last token, so
`client_wall - (prompt_ms + predicted_ms)` is the request overhead (HTTP,
tokenization, sampling) that client-side SSE timing hides. A gap there is a
serving bug, not a kernel result.

Coverage: both Mac servers emit all seven fields on JSON responses and on the
streaming final chunk, for greedy and sampled requests alike. On Gemma-4 that
covers the plain streaming path, the constrained path, the DFlash runs and the
batched slot path, where a slot is charged the shared decode step it waited on.
The Linux host server emits the same seven. The Anthropic `/v1/messages` routes
carry their schema's usage block and no timings.

The field contract itself is in
[server-api.md](server-api.md#usage-and-timings). It is checked three ways, none
of which needs a model: the payload builders have unit tests in
`serve_common.blood`, two native tests write a Gemma4 sink through a socket pair
and read the frames back, and `tools/wire_timings.py` runs the same rules against
a server that is already up. `tools/server_protocol_test.py` asserts the fields
on the host server, which needs a Linux host to run.

Two different owners emit the terminator, and getting this wrong sends two
`[DONE]`s: the chat stream is terminated by the serve handler
(`sse_finish_timed` after `qwen_stream_generate` returns), while the
text-completion stream is terminated inside `q_stream_finish`
(`q_stream_completion_finish_frames`). The completion path therefore carries
its phases on the stream sink rather than through the function's return value.

### Where the time actually goes (measured 2027-01-01)

First use of the fields, on the shared Qwen3.6-35B-A3B UD-IQ4_XS, greedy, one
request per row, reader thread idle, `max_ctx` 4096:

| prompt | `prompt_n` | `prompt_ms` | prefill t/s | `predicted_ms` | client wall | unaccounted |
|---|---:|---:|---:|---:|---:|---:|
| 5 tokens, cold | 5 | 161.3 | 30.9 | 0.5 | 188 ms | 26.1 ms |
| 219 tokens, cold | 219 | 337.4 | 649 | 209.9 | 549 ms | 2.0 ms |
| 1239 tokens, cold | 1239 | 2091 | 592 | 310.4 | 2404 ms | 2.7 ms |
| 219 tokens, cache hit | 0 | 4.1 | — | 215.3 | 222 ms | 2.7 ms |
| 1239 tokens, cache hit | 0 | 13.5 | — | 275.6 | 291 ms | 2.0 ms |

Streaming: client TTFT 510 ms against `prompt_ms` 435.5 for 219 tokens, and
2012 ms against 1904 ms for 1239 tokens.

What this establishes: **request overhead is 2–3 ms, not the 200 ms** the
earlier version of this document guessed, and the first request after a model
load pays ~160 ms of one-time warm-up (5 tokens "cost" 161 ms). The TTFT gap
versus Splash is therefore prefill throughput; the split between the two
engines is what a scoreboard run has to report.

What it does not establish: those prefill rates. They were taken while another
agent's sweep held the GPU (load 9–30), which is worse than the
"host-loaded 915–950 t/s" conditions recorded in `docs/mac.md`, where the CLI
`qwen prefill-bench` reaches 940–1000 t/s at 512 tokens. Do not quote them as
vein's prefill rate.

Also note `prompt_ms` includes writing the prefix cache (a host `memcpy` of the
prompt's KV and hidden states, ~110 MB at 1239 tokens); that is single-digit
milliseconds, not the cause of anything above.

Still required before quoting cross-run equality: the same two-process check
on the Gemma-4 server, and a cold-versus-cached-prefix comparison on it. On
Qwen both already hold — four fresh server processes produced one text hash,
and a repeated request that reported `cache_n=1239` (a full prefix hit) returned
the same text as the cold one.

## MacBook Air M5

Host: Mac17,3, 10-core GPU, 32 GB unified memory, macOS 27.3, Metal 4,
~153 GB/s nominal bandwidth.

Models (fixed files):

- `G` = `~/ai-models/models--ggml-org--gemma-4-26B-A4B-it-GGUF/snapshots/*/gemma-4-26B-A4B-it-Q4_0.gguf`
- `D` = same snapshot `dflash-gemma-4-26B-A4B-it-Q8_0.gguf`
- `Q` = `~/ai-models/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/snapshots/*/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`
- Muse-Glimmer: `~/ai-models/muse/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` plus
  the cached `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` draft. Vein's
  Muse engine is still in progress; Splash 1.9.3 and nano-glimmer numbers for
  this model are in [`nanoattention-muse-glimmer.md`](nanoattention-muse-glimmer.md).

Fixed token-id prompts for vein CLI (recreate from a fixed seed if absent):
`/tmp/g_ids512.u32`, `/tmp/g_ids32_now.u32`, `/tmp/qfuse_512.u32`,
`/tmp/qfuse_32.u32`, `/tmp/count_ids.u32`, `/tmp/fr_ids.u32`,
`/tmp/hc2_ids.u32`.

HTTP text prompt: [`tests/prompts/scoreboard_docs.txt`](../tests/prompts/scoreboard_docs.txt)
(sha256 `4df758cb13c617fe299af0700e15624d3460ab8047bcf5b6ad68bdb9f0e88fa5`).
Use the same text for every HTTP engine; record `prompt_n` from the response.

**Path note:** vein's loader requires a regular file, while Splash requires a
path ending in `.gguf` (the Hub blob is extensionless). Create one regular
`.gguf` hardlink for both engines:

```sh
BLOB=$(readlink -f ~/ai-models/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/snapshots/*/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf)
ln -f "$BLOB" /tmp/qwen36-ud-iq4xs.gguf
Q=/tmp/qwen36-ud-iq4xs.gguf
```

### Workloads

| ID | Workload | vein command (CLI) | Notes |
|---|---|---|---|
| M-G-P512 | Gemma-4 prefill 512 | `vein gemma4 prefill-bench "$G" /tmp/g_ids512.u32 shaders/mac/gemma4.metal 0 3` | t/s, warm clock |
| M-G-D64 | Gemma-4 decode | `vein gemma4 bench "$G" 32 shaders/mac/gemma4.metal` | t/s, ms/token |
| M-G-SPEC | Gemma-4 DFlash | `VEIN_SPEC_PROF=1 vein gemma4 spec "$G" "$D" /tmp/count_ids.u32 32 3 shaders/mac/gemma4.metal shaders/mac/dflash.metal` | acceptance + t/s |
| M-Q-P512 | Qwen3.6 prefill 512 | `vein qwen prefill-bench "$Q" /tmp/qfuse_512.u32 3 shaders/mac/qwen.metal` | t/s |
| M-Q-D64 | Qwen3.6 decode | `vein qwen bench "$Q" 16 shaders/mac/qwen.metal` | t/s, ms/token |
| M-Q-MTP | Qwen3.6 MTP chat | `VEIN_MTP_STATS=1 vein qwen gen "$Q" /tmp/qfuse_32.u32 64 shaders/mac/qwen.metal 1024` | greedy, accepted/round |
| M-HTTP | HTTP head-to-head | `tools/scoreboard_http.py` with `/v1/completions` | prompt/prefill + decode + wall |

Competitor commands (same model file where supported):

- **llama.cpp:** `llama-bench -m "$MODEL" -p 512 -n 64 -r 2 -ngl 99`; server:
  `llama-server -m "$MODEL" -c 4096 -ngl 99 --port {port}`.
- **mlx-lm / oMLX:** use the matching MLX 4-bit model
  (`mlx-community/gemma-4-26b-a4b-it-4bit`, `mlx-community/Qwen3.6-35B-A3B-4bit`);
  record the exact quant, since it is not the same file as GGUF.
- **Splash 1.9.3** (`~/projects/oss-repos/splash`):
  `./splash serve --model local/qwen36 --model-dir "$Q" --language-only --offline --no-webui --max-context 4096 --max-cache-disk 0 --port {port}`.
  The Qwen3.6 DFlash2 draft is `incoai/Qwen3.6-35B-A3B-DFlash2` in the HF cache.
  Record whether `--disable-ane` and `--kv-format` differ from defaults.
- **Strata / nanoattention / inferrax:** no direct same-model head-to-head is
  recorded yet; add an engine adapter before claiming a comparison.

### Current Mac baseline snapshot (2026-12-31)

| Workload | vein | Best recorded competitor |
|---|---:|---:|
| Gemma-4 decode | ~48.7–51.6 t/s | oMLX 48.4, mlx-lm 47.1, llama.cpp 41.6 |
| Gemma-4 pp512 | ~1105–1118 t/s | oMLX 1167 warmed / 1051 avg, mlx-lm 1040, llama.cpp 961 |
| Gemma-4 DFlash | ~51.4 t/s on one prompt; ~46 t/s on `fr`/`hc2` | llama.cpp DFlash ~49.8–50 |
| Qwen3.6 decode | 57.2 t/s (MTP chat ~61) | oMLX 56.9, mlx-lm 54.1, llama.cpp 42.0 |
| Qwen3.6 pp512 | ~940–1000 t/s | mlx-lm 1001, llama.cpp 878, oMLX ~686 |

Known gaps: no direct Splash/Strata head-to-head on a shared model yet; Muse
engine not built; ANE FFN offload and batched Qwen decode absent; INT8
prefill/KV and paged attention remain prototypes pending integration and the
NLL gate; several historical numbers come from different quiet windows.

## Strix Halo (`gfx1151`)

Host: Strix Halo, ROCm/HIP first-class. Vulkan/RADV is kernel lab; do not
promote Vulkan prefill without clearing the measured baseline.

Model: Qwen4-35B-A3B Q4_K_XL split GGUF (`S1`/`S2` from `tools/common.py`);
Qwen3.6-35B-A3B and Gemma-4 Q4_K_M for roofline/model checks.

Commands:

- Linux scoreboard vs Gufo: `python3 tools/scoreboard.py OUTDIR HOSTDIR [rounds]`
  and `--report OUTDIR`; uses the same five prompts and `users4`/`users8`
  concurrent cases as the Linux decode plan.
- Roofline intake gate: `vein roofline SHARD... --hw gfx1151` before writing
  model-specific kernels.
- Kernel checks: `just kernels-verify`, `just test-lavapipe`, `just check`.

Current snapshot: pure-Blood host with Gufo kernels is at parity/slightly
ahead on some dense paths, but behind Gufo on prefill and copy-heavy
speculative workloads; Vulkan prefill measured 12.8–14.2 TF vs a ~21.4 TF
llama.cpp Vulkan baseline, so it is not promoted. Details are in
[`gufo_host/DECODE_PLAN.md`](../gufo_host/DECODE_PLAN.md) and
[`BACKLOG.md`](../BACKLOG.md) RF items.

## Running the HTTP head-to-head

Every measured request carries `cache_prompt: false`, so a repeated prompt is
prefilled again instead of hitting a prefix. That only became true on
2027-01-02, when both Mac engines started honouring the flag; before that the
harness asked for a cold run and got a warm one. `tools/wire_timings.py --cold`
re-checks the behaviour on a running server.

`tools/scoreboard_http.py` starts each server in its own process group, waits
for `/v1/models`, warms with a 4-token request, sends the fixed prompt with
`temperature=0`, records the server's `timings`, output hash, wall time, and
host load, then stops the server before the next slot. It holds the GPU lock
for the whole ABBA sequence.

```sh
python3 tools/scoreboard_http.py --stream \
  --a-name vein --a-cmd '/tmp/vein_sb qwen serve "$Q" {port} 4096 shaders/mac/qwen.metal' \
  --b-name splash --b-cmd 'cd ~/projects/oss-repos/splash && ./splash serve --model local/qwen36 --model-dir "$Q" --language-only --offline --no-webui --max-context 4096 --max-cache-disk 0 --port {port}' \
  --prompt tests/prompts/scoreboard_docs.txt --max-tokens 64 \
  --pairs 1 --out /tmp/vein-scoreboard-qwen
```

`--stream` is what makes a vein/Splash comparison like for like: both engines
report server `timings`, but only streaming lets the client measure TTFT and
decode rate the same way for each. Vein's non-streaming JSON responses carry all
seven timing fields too, so `--stream` is a choice about what is comparable, not
a workaround for missing server numbers.

Report: `python3 tools/scoreboard_http.py --report /tmp/vein-scoreboard-qwen`.

A run is only a scoreboard result when the host was quiet and the output
hashes/quality gate are recorded; otherwise keep it as a smoke test.

### First head-to-head smoke (2027-01-01, noisy host)

Host load was ~16–18 (other workers active), so these are **smoke-test
numbers, not a scoreboard claim**. Same `/tmp/qwen36-ud-iq4xs.gguf`, 1239-token
prompt, 64 generated tokens, greedy, streaming, one ABBA pair:

| Metric | vein | Splash 1.9.3 |
|---|---:|---:|
| client TTFT | 2.19–2.22 s | 0.757–0.767 s |
| client decode t/s | 28.9–48.5 | 41.6–56.0 |
| end-to-end t/s | 14.6–18.2 | 28.0–34.0 |
| server prompt t/s | — (that build reported no `timings`) | ~1646 |
| output determinism | 2 different hashes | 2 different hashes |

A second run used Splash `--kv-format bf16 --disable-ane`, both streaming, both
speculative (vein MTP, Splash DFlash2), 219-token prompt, 64 greedy tokens, 2
ABBA pairs, host load 13-15. It is **not precision-matched**: those flags leave
`--activations auto`, and Splash's log states "int8 in prefill chunks of more
than 64 rows". Matching vein's fp16 prefill also needs `--activations bf16`
(and `--cached-states exact`).

| Metric (median of 4) | vein | Splash 1.9.3 |
|---|---:|---:|
| client TTFT | 0.389 s | 0.179 s |
| client decode | 52.6 t/s | 61.1 t/s |
| end-to-end | 40.5 t/s | 53.0 t/s |

Vein's TTFT on a ~200-token prompt is 2.2x Splash's. Server-side timings
settle what that gap is. On the same 219-token prompt vein reports
`prompt_ms` 337.4 and `prompt_per_second` 649, and a non-streaming request
accounts for all but 2.0–2.7 ms of client wall time
(`client_wall − prompt_ms − predicted_ms`), so HTTP, tokenization and sampling
are not the cause. Streaming TTFT 510 ms against `prompt_ms` 435.5 leaves
~75 ms for the first token and connection setup; at 1239 tokens it is 2012 ms
against 1904 ms. The gap is **prefill throughput** — ~590–650 t/s against
Splash's ~1650 t/s server prompt rate — not request overhead, which the earlier
guess in this doc had backwards.

Those rates were taken while another agent held the GPU (load 9–30), so treat
them as indicative; no quiet-host run exists yet. A repeat
with the pipeline warm-up fixed (unrelated filler prompt of the same length,
load ~7.7) gave vein 0.35 s / 37 t/s and Splash 0.13 s / 58.8 t/s, so the TTFT
gap reproduces while decode moves 37–53 t/s with the host. Both servers must be
warmed with a prompt of the measured length: a 4-token warm-up leaves the
long-prompt path cold and a warm-up that is a *prefix* of the measured prompt
leaks into prefix caches.

#### Three pairs with server-side timings (2027-01-01, loaded host)

Same GGUF, non-streaming, 64 greedy tokens, 3 ABBA pairs, fresh process per run,
Splash with int8 prefill activations as above. Median [range]:

| Prompt | Metric | vein | Splash 1.9.3 |
|---|---|---:|---:|
| 219 tok | `prompt_ms` | 755 [628-964] | 211 [206-232] |
| 219 tok | decode t/s | 26.3 [18.1-31.8] | 35.6 [25.0-39.3] |
| 1239 tok | `prompt_ms` | 2688 [2409-2941] | 1615 [1523-1684] |
| 1239 tok | decode t/s | 23.0 [21.0-24.2] | 37.0 [35.4-38.3] |

Load was 10-57 and both engines are well below their quiet-host rates, so the
ratios are not scoreboard results. Splash prefill was faster in every run at
both lengths. Each engine gave one text hash across all six runs per prompt; the
two engines' texts differ from each other.

Int8 activations explain only part of the short-prompt gap. One Splash-only pair
at 219 tokens (load 18-39) gave `prompt_ms` 195-196 with int8 and 249-328 with
`--activations bf16`, with the same output text.