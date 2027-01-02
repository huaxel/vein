# Engineering backlog

Remaining items from the 2026-12-27/28 codebase audit after the cleanup
batches. Ordered by expected value. This is a working list, not a commitment;
measure before claiming a win and keep the GPU-free `just ci` gate green.

## Open items

### 2. Refactor the monolithic benchmark loops in `gufo_host/host/batch.blood`

`run_batch_gen`, `run_packed_prefill`, `run_batch_spec_gen`, and
`run_batch_dflash_gen` still repeat setup, staging, timing, and reporting.
Shared helpers already exist (`alloc_head_scratch`, `verify_sessions`,
`copy_tokens`, `stage_gdn_batch`, `stage_attn_batch`, `alloc_states*`), but the
four loops remain large and similar.

- Extract a shared batched-step engine used by the CLI benchmarks and the
  server where the semantics match.
- Factor repeated timing/report formatting and active-set bookkeeping.
  `batch_rates` and `batch_report` compute rates and emit the verified report.
  `stage_lookahead_hints` and `stage_lookahead_rows` share lookahead staging
  across the batch-gen and spec loops; dflash shares hints and keeps inline
  row staging to overlap with layer 0. `alloc_gdn_batch` and
  `alloc_attn_batch` share GDN/attention scratch allocation and staging for
  fixed-width batch-gen and spec.
- Share setup through `load_model_blocks` and `load_batch_model`.
  `load_model_blocks` loads the catalog and model blocks for
  `decode-check`/`decode-gen` and `load_batch_model`. `load_batch_model` adds
  the n-gram source for packed-prefill, the HTTP server, single-user
  `spec-gen`/`dflash-gen`, and `load_batch_base`. `load_batch_base` adds
  prompt, decoder, position/token buffers, and head scratch for batch-gen,
  batch-spec-gen, and batch-dflash-gen. `load_dflash_head` shares the
  raw-head/DFlash2 setup between single and batch DFlash.
  `capture_verify_graphs` shares fixed verify graph capture between single-user
  `spec-gen` and `dflash-gen`. Remaining setup tails and the full shared step
  engine remain.
- Keep the existing benchmark output format stable so recorded numbers remain
  comparable.

### 3. Generate repetitive C shim wrappers if wrapper count grows

`gufo_host/shim_abi.h` gives the C++ shims and Blood externs one shared
declaration source, and kernel-launching `gk_*` wrappers return an error code
checked by the Blood host. `g_stream` is thread-local, and the Blood FFN
module, event, handoff, and profiling state now lives in an explicit context
owned by `Catalog`/`Blk` and passed to every `gk_moe_gated`/`gk_moe_down`
call. Remaining shim scratch, prefetch, restore, copy-event, and head/screen
state in `shim.cpp` is thread-local. Remaining follow-up: generate the
repetitive forwarding wrappers from the Gufo headers with libclang if the
wrapper count keeps growing.

### 9. Smaller follow-ups

- `serve_multi.blood` slot-state counting and the speculative benchmark
  timing/report helpers are shared; remaining duplication is the batch setup
  and staging tails tracked in item 2.
- Track the remaining upstream Blood work in [`upstream/README.md`](upstream/README.md)
  (fork adoption, embedded AMDGCN/SPIR-V images, SPIR-V cooperative matrices,
  AMDGCN SIMD-lane lowering). The pure-Blood kernels are now the default host
  path (`gufo_host/build.sh` builds `OUT/kernels`; loaders fall back to
  `kernels/` beside the binary), and `retarget_llvm.cpp` is the legacy A/B
  pipeline.

### 11. Close the remaining prefill kernel gaps

- **Q5_K MoE down stage loop (resolved 2026-12-28):** Gufo's
  `f_c = half_id ^ (sub_lane & 1)` lane mapping, fixed K32 B quarters and Q6_K
  zero-bias FMA are ported into `_down_f16_reg_shim_prefix`; Q5_K/Q6_K down
  now match Gufo's `RoutedDownF16Kernel` bit-for-bit on real weights/routing
  (67,108,864 outputs each at 4096 tokens) and beat the pre-change shim in
  same-process real-weight A/B (~13-17%). A two-stage ping-pong loop rewrite
  was tried and reverted (slower: 2.507 vs 2.285 ms Q5_K; 177 vs 160 VGPR).
- **Small F16 projections:** `router` and `ssm_ab` still run Gufo's
  `UnquantizedF16Gemm` (~1.3% of an N=4096 pass). A 32×32-tile Blood F16
  prototype was bit-accurate but much slower; this needs a 128×128-tile F16
  kernel before it is worth wiring.
- **Dense shape coverage:** `ssm_out` (`2048×4096×4096`) stays on Gufo's
  specialized `SsmOutGemm` (Blood is 6-8% slower); `HcMix` dense stays on
  Gufo because its fused epilogue is still separate; narrow W8A8 `m=256`
  stays on Gufo's 64×128 BK=4 route (Blood is ~5-7% slower). Only pursue
  these if the full-model profile shows >1% end-to-end payoff.
- **Beyond parity:** Blood FFN+dense is now at ~1% faster at N=1024 and
  parity at N=4096, with serving bursts ahead of Gufo. Reaching the 1.5×
  vision needs cross-boundary fusion or scheduling wins (for example fused
  MoE gate/up/down or better draft+batch scheduling), not more per-kernel
  parity work.

### 12. Long-context and serving gaps

- **Sparse multi-user graph replay:** `batch-spec-gen` captures sparse verify
  graphs through fixed-max-blocks `gk_attn_rows_graph` when every session is
  past 2,048 tokens. `batch-dflash-gen` was prototyped with per-width HIP
  graphs keyed by the adaptive width vector; outputs and teacher-forced hashes
  were preserved, but it was not a win: adaptive widths changed almost every
  pass (`B=4`: 1 hit / 6 captures; `B=8`: 0 hits / 7 captures), the graph-safe
  sparse kernel launches the wider full-mask grid, and the final sparse-only
  long `B=2` run measured graph 32.1/37.7 ms vs eager 28.0/28.7/27.8 ms. The
  prototype was reverted. Revisit only with a cheaper graph-safe sparse grid
  or fixed-width capture where the cache can hit.
- **Overlap prefill with active decode:** busy-server fresh prompts now use
  the layer-incremental packed path too when no chunked slot prefill is running
  (`allow_pack = prefilling == 0`, minimum group 1 while `active > 0`), so `VEIN_PACK_LAYERS` packed
  layers (default 4) advance per loop tick and active decode runs every tick; idle
  servers still require a group of two. Added the live regression
  `test_busy_packed_prefill_overlaps_active_decode` (prefilled buffers warmed so
  the assertion measures overlap rather than `alloc_bufs`). Admission policy
  is now `m_pack_policy` / `m_pack_eligible` with VM tests (`m_pack_policy
  requires a pair when idle and allows one busy prompt`, `m_pack_eligible
  enforces fresh, length, and pass-budget bounds`). The busy path ran and returned correct
  output before the warm-up was added; the final live run was blocked by a
  persistent external `llama-server` holding ~26 GB of GTT memory, leaving too
  little RAM for the 35 GB Qwen4 server. Full `just ci` passes. Cached/`<96`-token busy prompts and prompts above
  4,096 tokens still take the chunked per-slot path.
- **Serving parity landed (2026-12-29):** Anthropic `/v1/messages` and
  `/v1/messages/count_tokens` (thinking/tool translation, real-time SSE on
  Linux, Mac Qwen, and Mac Gemma4, Anthropic error envelopes),
  loopback `Host`/`Origin`/`Content-Type` hardening and CORS/preflight on Linux
  and Mac, OpenAI tool streaming, stop-sequence trimming, and
  llama.cpp-compatible `/props`, `/slots`, `/tokenize` on Linux and Mac. The
  canonical policy and matrix are in
  [`docs/server-api.md`](docs/server-api.md). Cross-slot donor prompt reuse
  landed (2026-12-29): a new prompt extending another slot's cached prompt
  copies the donor's recurrent/KV/ring/logit snapshot and prefills only the
  suffix, even while the donor is active (live `test_shared_prefix_donor_reuse`).
  `VEIN_PROMPT_CACHE_DIR` persists pinned-prefix snapshots (recurrent state,
  prefix KV/ring/block rows, and prompt logits) under a per-model subdirectory
  and reloads the longest matching prefix after a restart; corrupt files fall
  back to normal prefill.
  Saves use temp-file rename, an FNV-1a payload checksum trailer, remove corrupt
  snapshots on load failure, touch loaded snapshots, remove stale `.tmp` files,
  and prune oldest snapshots above `VEIN_PROMPT_CACHE_MAX_MB` (default 512; `0`
  disables disk saves).
  Shorter shared-prefix branching landed (2026-12-30): cache-enabled chat
  requests capture the leading system-prompt boundary and the prefix through
  the first user message (aligned down to four-token groups) into host memory,
  and later prompts sharing either prefix copy its KV rows and host state and
  prefill only their suffix. Verified live on a 1-slot Qwen4-35B-A3B server
  without DFlash: a 465-token system+first-user request reported `cache_n=0`,
  a second-user-turn extension reported `cache_n=460`, `prompt_n=14`, the exact
  system+first-user prompt reported `cache_n=460`, `prompt_n=1`, and a
  different first user sharing the 220-token system prefix reported
  `cache_n=220`, `prompt_n=15`. Requests can also pass
  `"cache_prefix_messages": N` to capture after another leading message
  boundary (for example a shared multi-turn history); verified live on a
  365-token four-message conversation with `N=3` (extension `cache_n=348`,
  `prompt_n=26`). `"cache_prefix_tokens": N` captures a rendered-prompt prefix
  at an explicit token boundary (rounded down to four tokens) for chat or
  completion requests; each request captures one selected boundary, and
  uncaptured boundaries still need a normal prefill. Verified live on a
  246-token completion with a 243-token shared prefix (extension `cache_n=240`,
  `prompt_n=6`).
### 12a. Server dies on mixed long-prompt load

`serve` exits with `blood-host: malformed input (code 27901)` under mixed load
when some prompts are above 4,096 tokens. Reproduced 2027-01-01 on
`gfx1151` with Qwen4-35B-A3B Q4_K_XL + DFlash2, on both `2e41301` and `32b0feb`:

    python3 tools/serving_load_bench.py --port 18480 --concurrency 4 \
      --warmup 2 --duration 90 --seed 7 --long-words 2700 3600

27 requests finish (largest prompt 5,954 tokens), then the process exits. The
condition is a prompt above 4,096 tokens, which takes the chunked per-slot
prefill path, together with shorter prompts that use the packed path. Each
control below ran on `2e41301`; only the named variable differs:

| Load | Result |
|---|---|
| mixed, every prompt at most 3,986 tokens (all packable), C=4, 60 s | 64/64 clean |
| mixed, up to 5,953 tokens, C=4, 90 s | exits about 25 s in, 27 ok then disconnects |
| mixed, up to 5,953 tokens, C=2, 60 s | exits about 39 s in, same 27 ok |
| mixed, up to 5,953 tokens, C=2, **no DFlash2**, 60 s | exits about 39 s in, same |
| only prompts above 4,096 tokens (5,417-5,624), C=4, 120 s | 36/36 clean, 85.2 tok/s; nothing can pack here |
| the same, C=1/2/4 for 30 s each | 13/14/16 clean, too short to read a rate |
| one solo prompt of 18,690 tokens | 8.0 s, clean |
| one solo prompt of 20,400 tokens | same `malformed input` exit |

So speculation is not involved, concurrency 2 is enough, and a very long prompt
alone can also trigger it. `--seed 7` reproduces the crash at the same request
each time. Cause unknown; the benchmark work changed no scheduler code. See
`docs/serving-bench.md`.

### 13. macOS Metal engine follow-ups

Open items from the Mac engine work; measurements and architecture are in
[`docs/mac.md`](docs/mac.md), and the launch-ready experiment queue (sources,
scope, measurement, guardrails) is in
[`docs/mac-experiments.md`](docs/mac-experiments.md). Keep the GPU-free
`just ci` gate green.

- **Qwen prefill reproducibility (FIXED 2027-01-01):** the router select
  kernels (q_router_select_batch and q_router_select in
  shaders/mac/qwen.metal) read the max out of threadgroup slot red[0]
  with no barrier before the exp-sum phase reused that slot, so a fast
  simdgroup could overwrite it and a slower thread normalised its routing
  weights by a partial sum (measured 0.127-0.171 swings on one row, one
  slot collapsing to ~1e-6); candidates were also retired through a
  per-thread register mutated in a divergent branch. That made prefill
  logits differ on every element at N>=128 (N=512: max 0.263, mean
  0.042) while N=32/64, decode-only qwen gen and VEIN_PREFILL=0 were
  reproducible. Fixed with the missing barriers, a threadgroup candidate
  array, retiring the winner through it, and taking the winner weight
  from the logits array. After the fix N=128/512/600 are bit-identical
  across runs; N=512 top-1 unchanged, top-10 10/10 vs the pre-fix build
  (logit MAE 0.034, the old run-to-run spread), greedy output identical
  16/16. Regression gates: the model-free determinism cases in
  tools/metal_check.m (just check-metal), including a normalized
  descending top-k assertion that fails on the partial-sum bug. Still to
  do: the same two-run check for Gemma-4 and on the servers (cold vs
  cached-prefix).

- **Mac servers ignore `cache_prompt: false` (FIXED 2027-01-02):** a second
  identical request reported `cache_n=1239` with `cache_prompt` false, so a
  client that asks for a cold run got a prefix hit. Both Mac engines now carry
  the flag on the engine and the prefill skips the cache restore when it is
  false, so the prompt is evaluated in full. The cache is still populated by a
  cold request, which matches llama.cpp: the flag controls whether a matching
  prefix is used, not whether one is saved.

  Verified on both servers with `python3 tools/wire_timings.py --port N --cold`:
  two `cache_prompt: false` requests report `cache_n` 0 with the same
  `prompt_n`, two default requests reuse the prefix, and all four return the
  same text. The same tool against the pre-fix binary fails on the second cold
  run ("reused 6 cached prompt tokens"), so the check can see the bug.

  One difference from llama.cpp is worth knowing when reading a cached-run row:
  llama.cpp reuses all but the last prompt token (`cache_n` 1 of 6, `prompt_n`
  5) because it does not cache the final logits, while vein reuses the whole
  prompt and reuses cached logits (`cache_n` 6, `prompt_n` 0). A vein
  cached-prefix number is therefore cheaper than a llama.cpp one by one token
  of prefill.

- **Muse adaptive pacing (open, risk):** `MdPace` in `muse_dflash.blood`
  switches between speculative rounds and plain decode from measured time per
  token. `muse_verify` runs half-precision GEMMs and plain decode runs f32
  GEMVs, so a near-tie between the two estimates can pick a different token for
  the same prompt. Not seen in practice, and nothing forces the mode for a
  comparison. Check greedy parity (forced-plain, forced-speculative, adaptive)
  before quoting Muse determinism, and consider pinning the mode for
  reproducibility runs.

- **Mac server `timings` (done, checked on both engines):** both Mac
  servers report the llama.cpp fields `cache_n`, `prompt_n`, `prompt_ms`,
  `prompt_per_second`, `predicted_n`, `predicted_ms` and
  `predicted_per_second` on their JSON responses and on the streaming final
  chunk, which previously carried no timings at all. `prompt_ns` is measured
  around the prefill call and `decode_ns` from the end of prefill to the last
  token, so client wall time minus `prompt_ms + predicted_ms` is the request
  overhead that client-side SSE timing used to hide.

  Qwen fills them on chat and completions, streaming and not. Gemma4 fills them
  on its single-request chat and completion JSON, its plain streaming path, its
  constrained path, its DFlash/MTP path (`gemma4_spec_run` and
  `gemma4_spec_run_sampled`) and the batched slot path. A batched slot is
  charged the whole decode step it waited on, so its `predicted_ms` is the sum
  of the steps it took part in and excludes polling between steps. The Anthropic
  `/v1/messages` shapes report token usage only, because that schema has no
  timings object.

  Verified by unit tests in `serve_common.blood` for the payload builders and
  the rate writer, and by two native tests that write a Gemma4 sink through a
  socket pair and read the frames back. `tools/server_protocol_test.py` now
  requires all seven fields on the host server's JSON and streaming final
  frames. The host's `prompt_per_second` was added at the same time so the two
  engines list the same fields.

  Read back from a running Gemma4 server on 2027-01-02 (26B-A4B Q4_0, port
  18471-18473, load 4-8): chat and completion, streaming and JSON, greedy and
  sampled, on the plain server, on the DFlash server (`gemma4_spec_run` and
  `gemma4_spec_run_sampled`) and on the batched server with three overlapping
  requests. Every case carried all seven fields, `prompt_n` matched
  `prompt_tokens - cache_n` and `predicted_n` matched the completion count.
  A repeated prompt correctly reported `prompt_n` 0 and a rate of 0.0. The
  check is repeatable: `python3 tools/wire_timings.py --port N` sends the same
  requests to any running server and `--concurrent N` does it with N in flight.

  The same tool runs clean against llama.cpp 1.2.0 (build 13368) on the same
  GGUF, so the field list and its arithmetic match the reference engine rather
  than only our own idea of it. That comparison found one real shape difference:
  llama.cpp puts `usage` and `timings` in the text-completion final chunk but
  leaves `usage` out of the streamed chat chunk, so the tool cross-checks the
  counts only when `usage` is present. vein sends both on every final chunk,
  which is a superset a llama.cpp client can read.

  Still unmeasured: no request has been timed against llama.cpp in an
  interleaved comparison on a quiet host, so the fields are known to be present,
  consistent and positive, not known to be accurate to the millisecond.

- **Gemma-4 pp512 gap vs oMLX:** vein paired profile improved from 478.1 to
  460.9 ms (~3.7% tps, ~1105-1110 t/s in quiet windows) vs oMLX 1051 avg
  (1167 warmed); dense/MoE kernels are near the fp16 TensorOps limit with the
  repacked MoE layout in place. Closing the warmed gap needs a NAX-style
  register-fragment loader or further MoE TensorOps tuning (do not re-try
  48/64-token MoE tiles; measured slower).
- **Qwen3.6 comparison with MLX/oMLX:** benchmarked the matching
  `mlx-community/Qwen3.6-35B-A3B-4bit` (20.4 GB) on the same M5: mlx-lm
  pp512 1001 t/s / decode 54.1 t/s; oMLX server (507-token prompt) ~686 t/s /
  ~57 t/s; vein prefill ~940-955 t/s on a quiet host (473-700 with host/page
  cache contention; fused half outputs and dense double-K added 2026-12-30) /
  decode 57.2 t/s after Q4 dense/head repacking, half router GEMV, and
  vectorized IQ4_XS down decode (MTP chat ~61 t/s). Plain
  decode is now at parity with oMLX.
- **Serving completeness:** Mac servers remain loopback-only and
  single-connection. OpenAI chat and Anthropic streaming are implemented, while
  `/completion` remains non-streaming; add streaming completions or concurrency  only if needed for a concrete workload.
- **Server hardening landed (2026-12-29):** prompt-`max_ctx` guards, JSON HTTP
  error responses, loopback `Host`/`Origin`/`Content-Type` checks, CORS and
  preflight, Anthropic Messages API, and llama.cpp-compatible `/props`,
  `/slots`, and `/tokenize` are in the tree. See
  [`docs/server-api.md`](docs/server-api.md).

### 14. Peer-borrow candidates (2026-12-30 scan)

Ideas from the refreshed `../blood-ecosystem` peer clones. No peer code was
copied; read-only peers (`systole`, `dsengine-blood`, `blood-mlx`, `0xZKnw/*`)
are references only unless a compatible license is confirmed. Each item below
is a proposal, not a measured claim; pick them by expected value and keep
`just ci` green.

- **Constrained decoding + grammar-guided sparse head (partially landed
  2026-12-30):** Linux `serve_multi.blood` now accepts `response_format`
  `json_object`/`json_schema` and Anthropic `output_config.format`, compiles a
  pure-Blood JSON-Schema PDA (`libs/grammar`, adapted from
  `elberacasa/llama.blood` MIT), masks full-head logits per token, and defers
  constraints until after `</think>` when thinking is open; DFlash2 is disabled
  for constrained slots. `grammar` GBNF and unsupported schema keywords are
  rejected with 400. Live GPU smoke tests and
  `tools/server_protocol_test.py::test_constrained_decoding` pass for
  `json_object`, `json_schema`, streaming, thinking-enabled output, Anthropic
  `output_config.format`, and invalid requests. Constrained greedy now uses
  Gufo's grammar-masked screened head (only allowed rows nominate) and skips
  the head when every active slot has one forced token; constrained sampled
  or penalized requests still use full-head masking. The tokenizer vocabulary
  CSR is cached for the server lifetime instead of being rebuilt per request.
  Request-level GBNF `grammar` is now supported via a pure-Blood parser and
  follower adapted from `blama` (MIT); JSON Schema and GBNF share the same
  masking, forced-token, and screened-head paths. Mac parity is implemented
  in `serve_common.blood` plus the Qwen and Gemma4 normal/DFlash handlers:
  constrained Mac requests parse `response_format`/`grammar`/Anthropic
  `output_config.format`, cache the tokenizer vocabulary CSR per server, mask
  shared-storage logits, defer Qwen until `</think>` and Gemma4 until
  `<channel|>` when thinking is enabled, and take a plain AR path (no MTP or
  DFlash speculation). GPU-free VM tests cover the shared parser and
  wait/advance transitions; live macOS hardware verification remains.
- **Quantized KV for long context:** Linux KV is f16 only; peers run Q8 KV
  (`qwen4-blood-ring`) and int8/int16 windowed KV with per-head scales
  (`systole`, read-only) behind default-off flags. Acceptance: opt-in Q8 or
  int16 KV path leaves default logits byte-identical, passes pinned long-prompt
  parity vs f16 (argmax/token agreement reported, like the existing restore
  gates), and reduces long-context KV bytes plus disk snapshot size by ~2×.
- **Prompt-cache-friendly late tools and model unload:** `p4cs-974/puli-blood`
  (MIT) lists tools where they were added instead of rewriting the system
  block (verified cached prefixes with real weights) and exposes
  `POST /models/unload`, idle unload, and loaded/busy state. vein has prefix
  boundaries and `VEIN_PROMPT_CACHE_DIR`; mid-chat tool changes still invalidate
  the system prefix, while model unload/teardown has landed on Linux
  (`POST /models/unload`, `GET /models/status`, lazy reload with normal
  prefill, and explicit GPU/host cleanup shared with graceful shutdown; live
  verification of unload/reload pending). Remaining acceptance: a request
  gaining a tool mid-conversation still reports the prior `cache_n` and only
  prefills the new tool span. Verified: vein's leading prefix renders `tools`
  inside the system block (`chat_qwen4_leading_prefix`), so that half still
  needs host changes.
- **Host hot-reload while weights stay pinned:** `gakonst/dsengine-blood`
  (no license, read-only) rebuilds host logic as a dylib and hot-reloads it
  with weights resident. vein already hot-swaps kernel directories, but every
  host change pays a full 35 GB model load. Acceptance (only if load time
  dominates iteration): keep model state resident across a host-logic rebuild,
  with a frozen `@repr(C)` host↔shim plan ABI and a clean fallback to normal
  startup.
- **Graceful shutdown and client docs (landed 2026-12-30, live verification
  pending):** Linux `serve_multi.blood` now watches `SIGINT`/`SIGTERM` with
  `std.sys.Signals`, stops accepting, rejects queued requests with 503/SSE
  error, drains active streams for up to 5 s then aborts them with clean final
  frames, frees model/slot/graph/scratch GPU and host resources, removes stale
  prompt-cache `.tmp` files, and exits 0; `/models/status` reports loaded/busy
  state and `POST /models/unload` frees GPU state when idle and reloads on the
  next inference request. `docs/server-api.md` documents the lifecycle and
  includes only verified curl client snippets (OpenCode/Hermes snippets remain
  omitted until verified). GPU-free checks cover the helpers; live signal/unload
  runs on the shared GPU remain.
- **`vein doctor` and distribution script:** peers ship `run.sh
  start/check/status/logs/restart/stop`, model-free GPU self-tests, and
  SHA256-pinned archives (`qwen4-blood-spark`, `blama`, `blood-inference-engine`).
  vein has probes and `just kernels-verify` but no single hardware/self-test
  entry point, and no GitHub releases yet (README still lists distribution as
  open). Acceptance: one GPU-free-checkable (or clearly gated on gfx1151)
  command reports driver, Vulkan device, kernel build/spill status, free GTT/RAM,
  and a smoke token, with a nonzero exit on failure; release artifacts remain
  blocked on explicit publishing approval.
- **Independent quant oracle in CI (done 2026-12-30):** added Q5_K/Q6_K
  decode and row dots to `libs/gguf_quant` plus an independent checked-in ggml
  oracle (`libs/gguf_quant/quant_oracle.blood`, mirrored by the standalone
  stdlib Python `tools/quant_oracle.py` with pinned cross-language fixtures).
  `quant_oracle_tests.blood` differentially checks Q4_K/Q5_K/Q6_K/Q8_0 decode
  and dot products over deterministic blocks, scale boundaries, and NaN/Inf
  scale inputs. `just check` now runs `blood test libs/gguf_quant --engine vm`
  (GPU-free) and the Python oracle tests; a deliberately broken scale decode
  fails the gate. No peer code copied or network dependency added.
- **Differential fuzzing and scheduler determinism:** `dsengine-blood` pairs an
  FP64 oracle with a fused-vs-unfused differential fuzzer; `blood-inference-engine`
  (MIT) asserts concurrent requests return their solo results. Acceptance:
  randomized kernel shape/scale fuzz agrees with the reference within stated
  tolerances, and a multi-slot test admits slots in different orders and shows
  identical token outputs per request.
- **Tokenizer hardening (landed 2026-12-30):** `shared/tokenizer.blood` now
  indexes special tokens with a trie (qwen35's 290 `[PAD...]` entries no longer
  scan linearly on repeated `[` input), packs BPE heap keys into `u64` with
  per-symbol rank invalidation and a direct 2-byte merge-rank table, reuses one
  Gemma `<0xXX>` hex scratch buffer instead of allocating per fallback byte,
  and shares reusable input/scratch buffers with zero-copy output growth. Added
  `lbt.tokenize_into` (raw caller-owned output buffer) with a warmed
  `@budget(max_heap_allocs: 0)` proof in `phase0_tests.blood`, megabyte
  adversarial regressions (single-letter merge chain, whitespace, 290 overlapping
  specials, Gemma byte fallback, invalid UTF-8), and minimal checked-in
  qwen4/qwen35/gemma4 GGUF fixtures (`tools/fixtures/tokenizer/`) matched
  token-for-token against `llama-tokenize` (including `add_special` /
  `parse_special` combinations and detokenization round-trips). The reusable
  path preserves existing tokenizer output and all prior tokenizer tests.
- **Sustained-load serving bench and trace:** `qwen4-blood-ring` reports
  `--replenish` steady/aggregate rates and tail drain time and has an opt-in
  wave trace. vein's `shared_prefix_bench.py` covers cold/seq/conc, not queue
  replenishment. Acceptance: a replenishing bench mode reports steady_tps,
  agg_tps, and tail_s on the Linux server, and the opt-in trace distinguishes
  prefill stalls from decode waves without changing output.
  Client landed and run on gfx1151 (results in `docs/serving-bench.md`): `tools/serving_load_bench.py` keeps C
  requests in flight and reports `steady_tps` (full-occupancy window only,
  opening once every one of the first C requests has a first token so the
  initial prefill burst is excluded), `agg_tps`, `tail_s`, TTFT and
  decode-pass gap p50/p95/max, counting completion tokens from the streamed
  `usage.completion_tokens` with a named delta-count fallback so failures
  and truncated streams stay in the totals; such a request makes the tool
  call the figures non-comparable, and it stops after 10 consecutive failures
  so a dead server cannot bury the totals in thousands of requests. A run with
  figures that are not comparable exits 1. It also splits decode gaps
  that overlap another request client-side prefill window from all other
  gaps. The opt-in server trace is still open: the client shows that a stall
  coincided with a waiting prompt, not which work caused it. Fake-server
  tests (multi-token chunk, injected 260 ms prefill stall, excluded initial
  prefill burst, error and truncation accounting) run in `just check`;
  definitions, limits and the real-run commands are in
  [`docs/serving-bench.md`](docs/serving-bench.md). The first-token
  wait it exposed led to `VEIN_PACK_LAYERS` (default 4). Prompts
  outside 96..4,096 tokens used to starve under load (a 93-token prompt waited
  16.2 s while 31 later requests overtook it); admission now takes the longest
  wait first. Open: measure it on `gfx1151`, including the throughput cost when
  long or snapshotting prompts reach the front and pause packing.
- **Smaller/format-specific:** `qwen3.blood` (MIT) removes redundant MLX 4-bit
  scale+bias metadata losslessly (5.6% fewer bytes read/token); useful only if
  vein adds its own packed formats where metadata is derivable, not for
  GGUF-fixed layouts. `blood-mlx` (NOASSERTION) enforces GPU handle/KV/SSE
  lifetimes with Blood `linear struct` plus leak property tests; applicable to
  vein's `std.Unsafe` FFI/shim handles as a design idea. Mac-specific peer
  moves (`qwen3.blood` Neural Engine prompt read and GPU+CPU prompt split;
  ring's `Quest-RoPE`/cascade QSA and mixed KV; `malm` NVMe Engram paging and
  S3-FIFO prefix eviction) go under item 13 when picked up, not the Linux path.

Gap audit (2026-12-30): rechecked the bullets above against the tree — signal
handling and model unload/teardown now exist on Linux (live verification
pending), while quantized KV mode, replenish benchmark, `doctor` command, and a
tokenizer adversarial suite remain absent. Property/fuzz tests exist only in
the vendored `gguf` package, not in `libs/gguf_quant` or the tokenizer.

Primary-source check (2026-12-30): the two peer mechanisms behind the top items
are real in their trees — `elberacasa/llama.blood` has a ~2.3k-line pure-Blood
JSON-Schema PDA/regex NFA with greedy and stochastic sparse-head parity tests,
and `s-smits/qwen4-blood-ring` has explicit BF16/Q4/Q8/TQ4/Q84 KV modes keeping
the last layer unquantized. On vein's side, Linux attention KV is written and
read by Gufo HIP kernels (`gk_attn_in` / `AttentionF16Gemm` and
`PrepareAttention`, 512 f16 halves per position), so quantized KV is a kernel
change plus quality gates, not a serving-only flag; budget it accordingly.

### 15. Roofline tooling and workload-driven task inventory

The full first-principles roofline model covering Strix Halo (`gfx1151`)
prefill, single-user/speculative decode, multi-user serving, Apple M5 Metal
(Gemma-4 and Qwen3.6), and future model onboarding — along with the complete
`RF-01`–`RF-18` task inventory, acceptance gates, and kill criteria — lives
in [`docs/roofline.md`](docs/roofline.md). Items overlapping with 11, 12,
13, and 14 are cross-referenced there; new roofline-driven tasks not tracked
above:

- **`RF-01` (`vein roofline` CLI — DONE 2026-12-30):** landed in
  `libs/gguf_quant/gguf.blood` (`PrefillBytes`, `RooflineHw`, `RooflineResult`,
  `compute_roofline`, `ModelMeta`/`parse_meta` with per-layer KV heads,
  sliding-window pattern/key_length_swa and indexer top_k, `StateEstimate`/
  `estimate_state` with sparse-indexer and sliding-window caps,
  `BatchRoofline`/`compute_batch_roofline`, `SpecWidthResult`/
  `compute_spec_width`) and `main.blood` (`vein roofline SHARD... [--hw
  gfx1151|m5] [--mode all|prefill|decode|batch|spec] [--tokens N] [--batch B]
  [--width W] [--context S] [--max-width N] [--accept P] [--draft-ms X]`),
  with VM tests including automated Qwen4/Gemma4 metadata fixtures in
  `gguf_quant_tests.blood` and `docs/cli.md` entry. Prints per-class
  params/bytes, `I*`, ridge points, prefill/decode roofs, per-layer KV/GDN
  state estimate, `S*`, batch/spec tick roof, `W*`, and Amdahl cap.
  Real-model CLI validation done 2026-12-30 on Qwen4-35B-A3B Q4_K_XL,
  Qwen3.6-35B-A3B Q4_K_XL, and Gemma-4-26B-A4B Q4_K_M (see
  `docs/roofline.md` §1–§4).
- **`RF-02` (Strix Halo `B_LLC` calibration — DONE 2026-12-30):** measured
  `./vein read-bw 10` on quiet `gfx1151` (`VEIN_VK_MEM=host` and device-local):
  16 MiB LLC is **1,064.5-1,088.4 GB/s slope** (1,005.4-1,024.7 GB/s long),
  1024 MiB DRAM is **238.8-242.1 GB/s slope** (234.6-237.0 GB/s long), checksum
  PASS. LLC is ~4.5-4.8x DRAM, so `BM=256` traffic (~288 GB/s at 38.7 TF:
  ~159 GB/s LLC + ~129 GB/s DRAM) uses ~15% of LLC and ~58% of DRAM, and
  `BM=64` (~640 GB/s LLC + ~130 GB/s DRAM) uses ~60% of LLC and ~58% of DRAM;
  LLC bandwidth is not the prefill blocker.
- **`RF-03` (pure-Blood host `rocprofv3` profile — DONE 2026-12-30):** profiled
  `vein-host-check` embedded pure kernels on Qwen4 Q4_K_XL. `pp1024`: host
  `compute_ms=359.6` (2,847 t/s), kernel-busy 369.2 ms/pass, pure-Blood 43.4%
  / Gufo 55.6%. `pp4096`: host `compute_ms=1,073.8` (3,814 t/s, ~21.96 TF),
  kernel-busy 1,081.7 ms/pass, pure-Blood 34.6% / Gufo 65.0%, dense 45.5%,
  routed MoE 24.4%, mixers/combine 13.4%, GDN 6.9%, attention 5.5%.
  `decode-gen`: 18.74 ms/step (53.36 t/s device; kernel-busy 16.59 ms/step:
  dense Q8 GEMV 36.3%, HcMixQ8Fused 16.6%, MoE GEMV 22.0%, GDN 4.7%).
  `batch-gen B=4`: 27.68 ms/step (141.8 t/s; MoE grouped+down 42.7%, dense
  batch Q8 GEMV 23.6%). `batch-gen B=8`: 34.96 ms/step (226.2 t/s;
  kernel-busy 33.94 ms/step: dense Q8 GEMV 20.4%, MoE grouped+down 37.0%,
  GDN 14.2%, HcMixQ8Fused 11.2%). `dflash-gen depth=3`: 25.3 ms/pass =
  59.1 t/s (verify 20.68 ms 82%, draft 2.98 ms 12%, input 1.51 ms 6%,
  rollback 0.13 ms). All RF-03 traces complete.
- **`RF-06` (dense per-shape audit — DONE 2026-12-30, no promotion
  clears gate):** pp4096 dense is 493.6 ms/pass: `ssm_in` 172.0 ms (35.9 TF),
  `hc_mix_to` 64.3 (20.8), pure-Blood `ssm_out` 50.3 (41.0), `HcDown` 47.7
  (28.1), pure W8A8 46.8 (29.4), `attn_in` 44.8 (34.5), `small_f16` 38.6
  (5.3), pure `sh_down`/`attn_up` 13.3, PLE 7.4, indexer 7.1. A/B disabling
  pure-Blood small-K dense: 1,077.5 vs 1,081.4 ms (noise), bit-identical
  sampled logits hash `2827740460930782018`. No existing shape promotion
  clears >=1%; keep Gufo specialized kernels and current pure-Blood routes;
  further gains need structural work on `hc_mix_to`/`small_f16` or native
  W8A8 where quality holds. Full table in `docs/roofline.md` §1.
- **`RF-04` (MoE combine + residual + norm/quantize fusion — DONE 2026-12-30,
  already fused):** `combine_moe_next` calls Gufo `HcCombineMoeF16` with
  gamma/xn/xn_q8/inject_w and `combine_mixer` calls `HcCombineVec4` with the
  same fused epilogue, so residual + next norm + tiled Q8 + inject partials are
  already in the combine kernel. Trace: `HcCombineMoeF16` 93.6 ms/pass (37
  calls), `HcCombineVec4` 40.5 ms/pass (38 calls); remaining standalone glue
  ~25 ms (`RmsNorm` 7.7, `QuantizeQ8Tiled` 5.4, `RouterTopK` 4.5, `Narrow`
  4.0, `PleInject` 2.4, `Swiglu` 1.3). Do not re-implement; target only
  concrete producer/consumer fusion of the remaining glue.
- **`RF-07` (Vulkan/RADV prefill diagnosis — DONE 2026-12-30, kill criterion
  applied):** reproduced `dense-probe` 12.83 TF and routed v2 13.4-14.2 TF
  across BM=64/128/256 (throughput flat despite 4x traffic change -> not
  LLC/DRAM bandwidth). ACO ISA: dense `wmma=8 valu=200 lds=58 wait=67`
  (issue 0.39-0.56, ~21-30 TF), routed `wmma=64 valu=233 lds=294 wait=139`
  (issue 0.82-0.90, ~40-45 TF); measured ~13-14 TF -> barrier/latency stalls
  dominate, and dense needs `VK_NV_cooperative_matrix2` W8A8 rescale to clear
  30 TF. No Vulkan prefill win claim without clearing 30 TF; ROCm/HIP stays
  first-class for prefill per `VISION.md`; Vulkan/RADV remains kernel lab.
- **`RF-10` (grammar-guided sparse head skipping — DONE 2026-12-30, already
  implemented):** current `serve_multi.blood` builds per-token constraint masks
  (`m_refresh_constraint`), feeds them to the screened head
  (`decode_heads_mask` -> `gk_head_screen_masks`), bypasses the head entirely
  when all active slots are forced (`all_forced`), and masks full logits on the
  `full_logits` fallback. VM test `m_refresh_constraint tracks forced tokens
  and advances` passes; `blood check` passes; rebuilt-host live
  `tools/server_protocol_test.py::test_constrained_decoding` passes (25.9 s).
- **`RF-11` (continuous prefill/decode chunk mixing — DONE 2026-12-30,
  already implemented):** `m_prefill_step` advances one chunk
  (`PREFILL_SLICE`) or short suffix (`<96`) per tick while active slots
  decode; packed prefill advances `VEIN_PACK_LAYERS` layers (default 4) per tick; cached suffix bases and
  `>4,096` prompts use the chunked path. Rebuilt current host, live
  `test_busy_packed_prefill_overlaps_active_decode` PASS (33.6 s; health max
  latency <0.35 s during 9.5k-token prefill). Mixed-load replenishing bench
  not run.
- **`RF-05` (MoE gate/up/SwiGLU -> down fusion — DONE 2026-12-30, audit;
  ceiling below gate):** pp4096 pure-Blood MoE 263.8 ms/pass = gate/up+SwiGLU
  163.5 ms (~33.6 TF) + down 100.3 ms (~27.4 TF). The 512-wide F16 intermediate
  is 33.5 MB -> eliminating write+read saves at most 0.30 ms/pass (0.03% of
  pp4096); down-vs-gate/up TF gap is ~18.5 ms/pass (1.7%), below the 5% gate,
  and fusion risks the 177-VGPR cliff. Not pursued; improve down TF directly.
- **`RF-18` (roofline intake gate — DONE 2026-12-30, worked on Qwen3.8-27B
  Q4_K_XL on gfx1151):** `vein roofline`: dense 24.72 B params, 4,501-token
  prefill roof 4,083.6 ms/1,102 t/s, decode-with-state roof 79.9 ms/12.5 t/s.
  Pinned llama.cpp Vulkan baseline: prefill 432.6 t/s (10,403.5 ms, 39.2% of
  roof -> 2.55x headroom), decode 11.79 t/s (84.8 ms/tok, 93.4% of roof ->
  1.06x headroom, do not build). Prefill work is justified on ROCm/HIP
  (Vulkan dense probe 12.8 TF is below baseline 21.4 TF). Worked table in
  `docs/roofline.md` §5.
- **`RF-12` (joint `(B, W)` sweep — DONE 2026-12-30):** pure-Blood host,
  Qwen4 Q4_K_XL, `N=1024 K=16`, synthetic deterministic tokens. Plain
  `batch-gen` 57.7/95.5/141.8/229-230 t/s vs adaptive `batch-dflash-gen`
  70.6/173.6/212.3/212.6-219.9 t/s for `B=1/2/4/8`; verify pass 20.6/26.7/
  34.1/61.6-63.9 ms. At `B=8`, paired plain AR beats spec (229-230 vs
  213-220 t/s); at `B=4` adaptive spec is 1.50x plain. Validates `W*(B)`
  shrinking to 1 at high `B`. Table in `docs/roofline.md` §3.
- **`RF-14` (Mac MoE repack — PARTIAL 2026-12-30):** Gemma-4 MoE repack
  already landed in commit `b811605` (`q4_moe_pack`, 16-byte `uint4` loads).
  Verified on M5 `2b12a09`: `just check-metal` PASS; `gemma4 bench` 20.03
  ms/token (49.9 t/s; target >=55); `prefill-bench N=512` 472.5 ms
  (1083.5 t/s; target >=1,170). `N=32/128` not measured. Qwen3.6 MoE experts remain original layouts;
  target gap requires further kernel work.
- **KL gate correction (2026-12-30):** near-lossless 12-bit K/V rounding
  already gives mean KL ~0.009, so KL <= 0.01 cannot gate quality. Simulated
  Q8 K/V matches that floor at 16k and 28k; int8 storage is not written.
  `RF-09`'s quality rejection needs a many-position re-test. See
  `docs/roofline.md`, "KV quantization and the KL noise floor".
- **`RF-13` (KV quant + late-tool prefix — PARTIAL 2026-12-30):** late-tool
  prefix preservation is already implemented (system prefix includes
  reasoning/tools/developer messages; `cache_prefix_messages`/
  `cache_prefix_tokens` capture custom boundaries; documented in
  `docs/server-api.md`). Remaining Q8/int16 KV requires Gufo attention-kernel
  dtype/quant changes or a new pure-Blood attention kernel; current
  `kernels_attention.hip.cpp` is f16-only.
- **`RF-08` (Linux f16/bf16 GDN recurrent state — REJECTED 2026-12-30):**
  implemented opt-in `VEIN_GDN_F16=1` own f16-state GDN kernels
  (`gufo_host/blood_q4_0.hip.cpp`: conv/prep/recur/epilogue + f32->f16 state
  init) wired through `gufo_host/shim.cpp` and `host/decode.blood`.
  `decode-check N=1024`: top1 matched, decode-vs-prefill KL 0.0188 vs baseline
  0.01265 (relative L2 0.159 vs 0.132); `decode-gen graph=1`: 17.18 ms/step
  (58.2 t/s) vs baseline 17.07 ms (58.6 t/s), no speed gain; greedy diverges.
  Kill criterion (KL >0.01) triggered; default remains f32.
- **`RF-09` (Strix Halo Q4/IQ4 dense decode study — REJECTED 2026-12-30):**
  opt-in `VEIN_Q4_DENSE=1` load-time Q8_0->Q4_K conversion
  (`QuantizeQ8_0ToQ4K`) + Q4_K dense vec dispatch in `gufo_host/shim.cpp` and
  `host/model.blood`, with `VEIN_Q4_GROUPS` bitmask. Default subset mask=3
  (ssm_in+qkv): decode-gen N=1024 K=16 16.99 -> 15.07 ms/step
  (58.9 -> 66.3 t/s, +12.7%); greedy tokens match baseline on 2/3 synthetic
  streams; decode-vs-prefill KL 0.01388 vs baseline 0.01265; direct Q4-vs-Q8
  logit MAE 0.163, top1 matched, top5/top10 overlap 2/5 and 3/10; natural-prompt
  greedy matched 1/3 prompts (factual answers intact). Narrow subsets: qkv-only
  mask=2 +2.2% (60.2 t/s, greedy 2/3 natural prompts), ssm_in-only mask=1 +9.2%
  (64.3 t/s, greedy 0/3). Full mask=63: 14.22-14.43 ms/step (69.3-70.3 t/s,
  +17-19%) but diverges on greedy parity and KL 0.0193. Also implemented own
  Q4_0 2-pass least-squares quantizer + Q8_1 dense GEMV
  (`gufo_host/blood_q4_0.hip.cpp`, `VEIN_Q4_MODE=q40`): runs at similar speed
  (mask3 65.9 t/s, mask63 69.7 t/s) but worse quality than Q4_K (mask3 logit
  MAE 0.196, decode-vs-prefill KL 0.0549; mask63 MAE 0.225, KL 0.0444).
  Own Q6_K quantizer (`VEIN_Q4_MODE=q6k`) is also slower and not better
  (mask3 60.9 t/s, MAE 0.215, KL 0.0159; mask63 60.7 t/s, MAE 0.179, KL
  0.0426). Default stays Q8; no subset closes greedy parity; Q4_0/Q6_K
  experiments do not beat Q4_K mask3; batch B=8 Q4_K mask3 gives only +1.3%
  (36.22 vs 36.51 ms/step, 219.7 vs 216.8 agg t/s, identical first-session
  greedy tokens). Kill criterion triggered: no subset closes natural-prompt
  greedy parity (mask3 1/3, mask2 2/3, mask1 0/3); default stays Q8.
- **`RF-16` / `RF-17` (Mac batched decode + ANE FFN offload), parked:** batched
  decode for `B=2..8` exists for Gemma-4 (E13) and Qwen3.6 (E13b). Batching
  different prompts in the Qwen server was not kept (E16b: no gain at 3 requests,
  20% at 8, 45-50% longer completion times). Not done: batch-adaptive DFlash/MTP
  width, the Splash comparison, and ANE FFN offload for `B>=4` (also listed as
  E14).
- **`RF-18` (New-model roofline intake gate):** run hardware probes +
  `vein roofline` + pinned baseline comparison before writing model-specific
  kernels for any future architecture or accelerator.

### 16. Research experiment queue

Goals and priorities are in [`docs/research.md`](docs/research.md).
Longer-horizon, cross-platform, and compiler research bets (an automated kernel
search campaign on `gfx1151`, and autonomous adversarial fuzzing +
delta-shrinking for Blood's ownership/effect checker and VM/LLVM/GPU backends)
are tracked in [`docs/research-experiments.md`](docs/research-experiments.md).

### 17. Verification harness and autonomous hill-climb

Design in [`docs/hillclimb-harness.md`](docs/hillclimb-harness.md); operator
notes and current limitations in [`harness/README.md`](harness/README.md).

- **Landed 2026-01-01:** native `vein-verify` (contract loader, FP64 oracle with
  Higham bounds, six adversarial input classes, poisoned payloads plus 4 KiB
  guard bands, tiered verification with counterexample shrinking, cache-cold
  ring benchmark with post-timing slot checks, compile-flag/source gate, AMDGPU
  `.amdgpu.metadata` parser and register/LDS/occupancy gate, sealed holdout,
  compressed diagnostic) and `tools/hillclimb/` (worktree isolation,
  allowlist enforcement, MAP-Elites archive with dispatch table, session plus
  per-target lesson memory, repeat-proposal dedupe; wins-only dispatch
  table). Gated by
  `just harness-test` (known-good kernels pass, each mutant fails the
  gate meant for it) and the orchestrator unit tests.
- **Landed 2027-01-01 — Metal device backend:** `backend: "metal"` candidates are
  GPU kernels the verifier compiles (`newLibraryWithSource`) and launches itself,
  so no candidate-authored host code runs; the static gate reads the compiled
  `MTLComputePipelineState` (threads limit, threadgroup memory), timing uses
  `GPUStartTime/GPUEndTime`, and every dispatch is audited by poisoning the
  output plus a 4 KiB sentinel tail on the device and reading back the output
  and both input arenas (`unwritten_output`, `guard_band`,
  `input_corruption`). Two hardware facts are now contract-visible: the M5
  flushes denormals, so `subnormal_policy: flush_to_zero` is required (a strict
  contract is a `FAIL_HARNESS` mismatch, not a kernel bug), and `fast_math`
  changes a naive 512^3 GEMM from 3375 us to 1979 us, so it stays pinned.
  Device mutants in the matrix: fp16 accumulator, skipped edge tile,
  out-of-bounds write, input corruption, and the same loop end to end through
  `tools/hillclimb/run.py` (promoted kernel, rejected device mutants). Also fixed here: device samples were
  reported in the wrong unit (1000x too fast); the matrix now checks the GPU
  clock against the wall clock and against 8x more flops.
- **Open — ROCm backend adapter:** `rocprofv3 --kernel-trace` timing and the
  ELF metadata gate already parsed, but ROCm candidates still go through the
  CPU-plugin path and no device timing is claimed for them.
- **Open — profiler pass:** `ProfileReport` normalization, roofline
  classification, and the gfx1151 `--pmc`/`--att` guardrails (graph capture
  off, watchdog, control-counter sanity, degraded-field semantics instead of
  0.0). Today both backends report `telemetry_degraded: true` with null
  counters.
- **Open — inner tuner wiring:** `tools/vein_tune.py` already owns knob values
  and static resource gating; the inner loop is `vein_tune.py specialize` ->
  `vein-verify verify` -> archive. Needs a contract field naming the tuning
  space plus an end-to-end run on gfx1151.
- **Landed — hostile-code isolation for the CPU plugin (2026-01-01):**
  candidate code now runs in a supervised worker process (one fork per
  verification run) over shared arenas allocated before the fork; the oracle,
  comparison, and verdict stay in the parent. Segfault, infinite loop, and early
  exit arrive as `crash`/`timeout` failures with the child status instead of
  killing the run. The worker is persistent across cases on purpose —
  fork-per-call erased static state and made a shape-keyed result cache and a
  call-count-dependent reduction order pass. Still open: timed passes run
  in-process (a hostile candidate can distort its own timing, not correctness),
  and the worker shares the parent's permissions rather than being an OS
  sandbox.
- **Open — dispatch consumption:** archive entries emit a hash-pinned
  shape-regime table; `vein` does not yet route calls through it.

### 18. Tuning-space contract (kernel / auto-tuner boundary)

Design, measured results and limits in
[docs/tuning-space.md](docs/tuning-space.md).

- **Landed 2027-01-01:** `blood_gpu/tuning/<kernel>.space.json` declares knobs with
  tiers, domains, derived quantities, feasibility predicates, launch formulas,
  a resource gate and shape invariants; `tools/vein_tune.py` emits the manifest,
  validates configurations, regenerates `knobs.blood` per specialization, sweeps
  every feasible config through `blood_gpu/check_spills` and the schema gate,
  caches artifacts by content hash, and lints kernel structure for pinned
  tuning values. `f32gemm` is parameterized end to end; 16 of 36 configurations are
  feasible, bounded by `tile_m >=
  tile_n` and the 1024-thread workgroup cap. `just space-verify` runs each
  feasible SPIR-V variant on a Vulkan device and compares bit for bit (passes on
  RADV and lavapipe). `just check` runs the lint and the unit tests
  but not `space-verify`, which needs a device. `vein blood-f32gemm` takes the
  variant's tiles as arguments.
- **HSACO numeric gate: passes on gfx1151** for all 16 feasible configurations.
  Padding the staged W rows by one slot (`w_pad`, on by default) avoids a
  shared-memory bank conflict and makes the default 3.4-3.8x faster at the two larger
  bench shapes. `f32gemm` is a probe, so this does not change model speed.
- **Measured — keep 16x16:** all 8 configurations are bit-exact on gfx1151, and
  every larger tile is slower at all three bench shapes. The earlier 4x reading for
  32x32 was the unpadded kernel; with `w_pad=1` it is 0.78 at 64x64x64 and 0.95-0.99
  at the two larger shapes, still behind the padded 16x16 default. More tile sizes
  for this kernel are not worth pursuing without a structural change.
- **Repeated 2027-01-01 on a quiet host** (`llama-server` gone, GTT 1.0 GB, load
  1.1-2.0): every `f32gemm` and `f16gemm_wmma` ratio reproduced within its `A/A` spread,
  no disagreement over 0.03. The box still ran `tts-server`, so an isolated machine is
  unmeasured; the command is in the doc.
- **Landed 2027-01-01 — `f32gemm` gate passes on the Apple M5.** The padded
  kernel (`w_pad=1`) and the rest of the table pass on the M5 over Vulkan: all 16
  feasible configurations, 80 shape cases, the short-grid control caught (run from
  a copy of this worktree with `python3 tools/vein_tune.py verify f32gemm`).
- **Open — promotion gate:** have `vein-verify` refuse a tuned variant that has not
  passed `just space-verify <kernel> --target rocm:gfx1151`.
- **Fixed 2027-01-01 — toolchain mix.** `vein_tune.py` paired a PATH `clang` with
  whatever `ld.lld` was on PATH, and the linker decides the emitted kernel (49 VGPRs
  with LLD 22.1.8, 33 with 23.1.7 for one configuration). Discovery now keeps the linker
  on the clang's LLVM release, preferring `VEIN_TUNE_LLD_DIR`, a sibling `ld.lld`,
  a matching PATH `ld.lld`, then the Nix `lld` of that release, and refuses the pairing
  when none matches. `VEIN_TUNE_ALLOW_MIXED_LLVM=1` accepts it deliberately.
- **Landed 2027-01-01 — `f16gemm_wmma` is parameterized end to end.** `tile_m`,
  `tile_n` and `bk` are knobs (12 of 36 combinations feasible), the default
  64x128 BK=2 compiles to the hand-written kernel's instructions, and all 12
  configurations pass the device gate on gfx1151. Measured against the default:
  32x32 BK=1 is 1.30-1.67x faster where m=64, 64x64 BK=2 is 1.33-1.35x at
  257x4096, 128x64 BK=2 is 1.39-1.41x at 257x512. Provisional (shared host); the
  bench reads a 256 MiB ring so operands are uncached, which halves the numbers
  against a warm run.
- **WMMA arithmetic is not IEEE, so a bit-for-bit gate is wrong for these kernels.**
  The 16-term matrix-unit sum returns 2.99999928 for a dot of +-1 integers that is
  exactly 3, and 1.2e-7 for 0, under every CPU order tried. `gemm_variants.cpp`
  therefore checks WMMA kernels in two tiers: integer inputs with a 0.25 bound
  (a wrong product moves the sum by at least 1), and a bit-equality comparison
  against the default variant whenever timing runs. Any other WMMA kernel that
  adopts a space needs the same shape; a tolerance alone cannot separate a tile bug
  from a rounding difference.
- **Landed 2027-01-01 — `space-lint` checks the C launcher too.** A space may name
  its launcher (`host`: file and function); lint reads that function's grid
  expressions and thread count back and fails when they disagree with the default
  configuration. Changing `f16gemm_wmma`'s tile without changing `blood_small_f16`
  used to compile on both sides and return wrong answers; it now fails `just check`.
- **Landed 2027-01-01 — shape dispatch for `f16gemm_wmma`.** The space declares a
  `dispatch` table of ordered shape rules; `vein_tune.py dispatch` writes
  `gufo_host/blood_f16_dispatch.h` (variant file, tile, threads, bounds) and
  `blood_small_f16` launches the first matching variant that loaded, falling back
  to the default. Rules: 32x32 BK=1 for `m<=64, n>=128, k>=256`; 64x64 BK=2 for
  `m>=65, n>=1024`; 128x64 BK=2 for `m>=65, n>=128`; default otherwise. Lint checks
  the header against the schema and that the launcher uses it. `build_pure.sh`
  builds the three variants beside the default, and each variant is a generated
  package under `blood_gpu/tuning/generated/` depended on by
  `gufo_host/host`, so `blood-host` embeds all four kernels (verified by building
  it and finding the variant packages and symbols in the embedded table).
  `dense_host_test` verifies each regime and the fallback on gfx1151. Open: the
  model-level speedup has not been measured here because the 34 GB Qwen4 weights
  do not fit in GTT. The SPIR-V target also needs a runner before the space
  claims it.
- **Open — production adoption:** start with `hcmix_to`. `bf16gemm_wmma` is not
  launched by the host. Blood's `hcmix_to` takes 1.4-1.8x Gufo's time, so the host
  defaults to Gufo (table in `gufo_host/README.md`). A 64-hidden tile with Gufo's
  prefetch and launch order was bit-identical and 11-18% faster, still 1.3-1.6x
  Gufo's time. Cheaper division, LDS bank-free strides, two K blocks per barrier
  and larger token groups did not help; LDS-only fences gave 1-3%.
  The tier-1 knobs for `bf16gemm_wmma` and `w8a8gemm_wmma` are still missing.
- **Measured — dense routing reverted:** Blood `w8a8gemm_wmma`
  (`gk_dense_q8`) and Blood `q8f16reg_wmma` (`gk_dense_f16`) had been on by default
  since the 2026-12-30 merges. Timed through `gk_*` on Qwen4 shapes, they spend
  0.54-1.07 of Gufo's time depending on batch and shape, worst at 128-1,024
  tokens. Both now use Gufo by default (`VEIN_BLOOD_W8A8`,
  `VEIN_BLOOD_DENSEF16` opt in); only the padded `mix_out` dense_f16 path from
  1,024 tokens stays on Blood, where it is 1.09-1.14x. Table in
  `gufo_host/README.md`, "Blood or Gufo per call".
- **Landed 2027-01-01 — route speed check:** `just routes-verify`
  (`blood_gpu/verify_routes.sh`, `blood_gpu/native/route_bench.cpp`) times every
  `gk_*` call the host can route twice, against the Gufo function behind it, in
  interleaved ABBA rounds, and fails when the default is slower (median and
  upper quartile under 0.97), when the outputs differ by more than 1% of the peak
  value, when a call that should use Blood has it declined, or when the A/A
  control is more than 3% from 1, which means the run cannot judge anything. Each kernel kept off for being slower is turned
  back on with its opt-in and must be caught, so the lane cannot pass by grading
  Gufo. 50 cases pass on gfx1151 with three controls caught.
- **Measured — the shorter batches too:** one 512-row slice (the server's
  `PREFILL_SLICE`) takes 188.9 ms with Gufo answering against 189.3 ms with Blood
  everywhere, a 1,024-row pass 332.9 against 327.0 ms, and a 4,096-token prefill
  1,150.4 against 1,156.7 ms (medians of three alternating runs each; single-run
  spread 3% at 4,096 tokens). Only the 512-row pass separates, and by 0.2%. The
  logits hash was identical either way. So this is a guard against a slower
  default, not a speedup: the affected calls are 10-20% slower on Blood at short
  batches, but at these sizes they are a minority of the pass and both kernels
  are bound by reading the weights.
- **Open — Metal and SPIR-V tiers:** Blood has no Metal/AIR backend, so Metal
  needs generated MSL with `[[function_constant]]` declarations; the SPIR-V path
  re-specializes per config today and has no `OpSpecConstant` plumbing. The
  validator is Python-only; a wasm/FFI predicate module is a later step.

## Already addressed in the cleanup batches

- Strix multi-slot server request reads: accepted sockets are nonblocking and
  held in the poller (bounded head/body, 5 s deadline, 64 pending) so an
  incomplete request cannot block active decode slots; host VM tests cover
  the incremental request parser and framing rejection.
- Mac server hardening and HTTP correctness: the Mac servers use the stdlib
  `http` parser (bounded head/body, exact header names, oversized
  `Content-Length` returns 400 instead of trapping), GPU failures raise
  `EngineFail` and return 500 while bad input stays 400, `finish_reason`
  reports `stop`/`length`, `max_completion_tokens` and `stop` are honored,
  Qwen stops cleanly at `max_ctx`, DFlash speculative rounds are capped at the
  requested token limit, DFlash request buffers are deferred across errors, the Mac CLI prints usage and failing paths, and unused Gemma4/Qwen
  pipelines and Metal kernels are removed. `just check-metal` compiles every
  shader and checks the grouped MoE kernels against a CPU reference.

- gfx1151 WMMA shims stay as checked-in LLVM IR (2026-12-29): evaluated
  moving the 23 `blood_gpu/shims/__vein_gpu_*.ll` WMMA/W8A8 tile shims
  (61,717 lines, 3.4 MB) to `.hip` sources compiled by `hipcc`. Not pursued
  now: the shims are static checked-in IR with no regex/generation maintenance
  cost after the C++ retargetter move, the host loaders depend on their exact
  `.hsaco` symbols/ABI, and a HIP port would require reimplementing and
  re-validating every quant-layout/WMMA output path on gfx1151. Revisit when
  the pinned Blood toolchain lands native WMMA intrinsics (local upstream PR 8
  work exists in `~/worktrees/blood/feat-cli-cpu-flag`).

- LLVM C++ GPU IR retargetter (2026-12-29): replaced the regex/text backend in
  `blood_gpu/retarget.py` with `blood_gpu/retarget_llvm.cpp`, which parses with
  `llvm::parseIRFile`, computes the call closure, strips host attributes/site
  metadata, moves AMDGPU allocas to addrspace(5), runs the inlining/cleanup
  pipeline in-process with the target machine registered, and composes the
  final modules from checked-in shim/entry templates. `build.sh` compiles the
  helper against the Nix LLVM 22 dev/lib outputs; `emit-launchers` output and
  all 19 SPIR-V and 39 gfx1151 `.o`/`.hsaco` artifacts match the previous
  build byte-for-byte. Remaining `.hip` migration is tracked as open item 1.

- Blood stdlib evaluation (2026-12-29): checked the remaining stdlib ideas
  against the pinned Blood 0.0.25 toolchain. `std.cli` does not exist
  (`blood show std.cli` reports not found), and both CLIs already parse numeric
  arguments through `shared/args.blood` -> `std.num.parse_u64/u16` with
  structured error sites. `shared/chat_template.blood::j_tojson` must keep
  minja/Python `json.dumps` separators (`", "`, `": "`); `std.json.Value.encode`
  is compact RFC 8259. The tokenizer's arena/open-addressing tables remain
  custom for raw-byte keys, llama.cpp mark/category flags, and the hot BPE path
  (`std.Map` copies keys), so no swap is justified without a tokenizer benchmark
  showing a win.
- Prompt-cache invalidation (2026-12-29): a slot now clears `pcache_valid`
  as soon as a new request starts mutating its attention/indexer/state buffers
  (`serve_multi.blood`), and `m_finish_slot` invalidates the prompt snapshot
  when generated tokens push the slot past the 8,192-token indexer ring. Added
  two live regressions (`test_aborted_prefill_invalidates_prompt_cache`,
  `test_long_generation_invalidates_prompt_cache`); live suite 16/16, and the
  aborted-prefill test fails on the pre-fix binary (`cache_n=243 != 0`).

- Standalone MoE gate check with Blood FFN configured (2026-12-29): added a
  Gufo-only FFN context (`gk_ffn_ctx_new_gufo`) for `run_moe`, whose single-call
  gate+up+SwiGLU check reads the gated output rather than the Blood panel
  handoff. Verified with `blood-host SHARD SHARD 128 2` both with and without
  `VEIN_BLOOD_FFN_DIR`: all three legacy checks pass and their hashes match;
  `just ci` stays green.

- Per-kernel AMDGPU shim filtering and parallel kernel build (2026-12-29):
  `blood_gpu/retarget_llvm.cpp` emits only the `@__vein_gpu_*` definitions
  transitively called by each kernel closure (`amdgcn_defs_for`), and
  `blood_gpu/build.sh` runs the independent Vulkan/AMDGPU kernel and SIMD
  probe pipelines in parallel (bounded by `BLOOD_GPU_JOBS`, default `nproc`).
  Generated `*_amd.ll` size dropped from ~120 MB to 4.1 MB; `just kernels`
  dropped from 14.3 s to 2.0 s on 32 cores (about 5 s including the LLVM C++
  helper compile); all 248 final `.spv`/`.hsaco`/`.o`/
  `blood_kernels_gen.blood` outputs are byte-identical to the baseline and the
  spill gate stays clean.
- CI awareness for C++/HIP and workspace lint (2026-12-29): `just check` now
  runs `blood lint shared` and `blood lint gufo_host/host` (0 findings each),
  and `just ci` includes a `check-cpp` recipe (`gufo_host/check-cpp.sh`) that
  runs `hipcc -fsyntax-only` (`-nogpulib`, `-DENGINE_ENABLE_HIP=1`) in parallel
  over the standalone `blood_dense.hip.cpp`, `blood_ffn.hip.cpp`,
  `capture_check.cpp`, `run_native.cpp`, and `moe_group_bench.cpp`, plus the
  Gufo-dependent shims against the pinned `GUFO_PIN` worktree when a Gufo
  checkout is available.
- Shared `.hsaco` kernarg scanner (2026-12-29): extracted
  `gufo_host/blood_hsaco_util.h::ReadKernargSize` from the duplicated copies in
  `blood_dense.hip.cpp` and `blood_ffn.hip.cpp`, reading the whole `.hsaco`
  instead of truncating at 64 KiB, and included the new header in the
  `gufo_host/build.sh` incremental rebuild check. Verified with a synthetic file
  placing the metadata past 64 KiB, real `.hsaco` values (36/68/76), a native
  host rebuild/link, and `just ci`.

- Tokenizer allocation cleanup (`defer` in `tokenize_text`, `destroy`,
  partial-state cleanup on create failure).
- Reusable sampler `Work` workspace and greedy argmax fast path.
- Shared `gufo_host/shim_abi.h` and fixed ABI drift; removed dead `gk_argmax`
  and leak fixes in shim helpers.
- Shared HTTP/SSE helpers and real `400` responses for malformed requests.
- `just ci` gate, `gufo_host/check.sh`, `shaders/build.sh`, and single-call
  Nix dependency resolution in the build scripts.
- `tools/common.py` and importable `tools/gpuclients.py`.
- Deduplication in `decode.blood`, `model.blood`, `batch.blood`,
  `serve_multi.blood`, `dflash.blood`, `spec.blood`, and `layer.blood`.
- Integrated the `panel-layout` engine/kernel branch into `main` at `1788a08`.
  Idle servers pack concurrent fresh prompts through `prefill_packed`, while
  cached, short, long, or busy-server pending requests promote to the chunked
  per-slot prefill path. Both documentation histories were kept.
- GPU verification after integration: `capture-check` passed all 15 wrapper
  checks on the explicit stream, and `model resident N=1024` matched the
  documented hashes (baseline `15180568559663681135`, Blood FFN+dense+W8A8
  `14117746463059429240`, top1 `35427` in both).
- Malformed GGUF header/metadata tests and Python unit tests for
  `tools/common.py` and `tools/gpuclients.py` run in the check gate.
- Live GPU verification on 2026-12-28: 8-slot server with DFlash2 passed
  `/health`, `/props`, `/slots`, `/tokenize`, stop-sequence trimming, short
  cached chat suffix (`cache_n=32`, `prompt_n=17`), streaming/non-streaming
  parity, tool calls in JSON and SSE (`weather` with `{"city":"Paris"}`),
  penalties with `repeat_last_n=128`, a 4-request fresh prompt burst, and
  aborted-stream cleanup (`/health` answered in 0.032 s); no kernel errors in
  the server log. Forced RADV gfx1151 `blood-q8`, `blood-simd8`, and
  `blood-escape8` all passed with 0 mismatches.
- Root lint `unwired_export` warnings for `find_copy`, `find_copy_min`, and
  `prefill_passes` are gone after making those host-only helpers
  package-private.
- Shim cleanup: `gk_embed_tokens` now reports launch errors, `g_stream` is
  thread-local, and the Blood FFN/dense module loaders unload partial loads and
  all panel modules on failure or exit. Verified with `capture-check` and
  full-model resident runs using both valid Blood kernels and an invalid
  directory fallback.
- Explicit Blood FFN context: `blood_ffn.hip.cpp` no longer uses a global
  module/event/handoff/profiling object. Each `Catalog` owns a context passed
  through `Blk` to `gk_moe_gated`/`gk_moe_down`; profiling cleanup is registered
  per context and prints on exit. The shim scratch, prefetch, restore,
  copy-event, and head/screen state are thread-local. Verified with
  `capture-check`, full-model
  `model resident N=1024` with Blood kernels (`logits_hash` matches the
  documented `14117746463059429240` when built from HEAD kernels), profiling
  output, and the 10-test live server suite.
- C shim error codes: all kernel-launching and async-capture `gk_*` wrappers
  now return `i32` and check `hipGetLastError()` at the C boundary. The Blood
  host and C++ controls propagate those failures through `hip_ok`/`Ok`.
  Verified with `capture-check`, host VM tests, and full-model resident hashes
  (`15180568559663681135` baseline, `14117746463059429240` Blood kernels).
- End-to-end scoreboard refreshed on merged `main` (2026-12-28, one clean
  round, 28 runs, 0 shared-GPU runs): single-user and `users4`/`users8` results
  for Gufo 0.45 MTP/DFlash2 and vein spec/dflash are recorded in
  `gufo_host/DECODE_PLAN.md`; the earlier `board5` DFlash2 snapshot is noted as
  a different clock window.
- Live socket-level server protocol tests: `tools/server_protocol_test.py` and
  `just test-server` start the built server with the built Blood FFN kernels
  and check static endpoints,
  400/404 paths, malformed request lines/header limits/Content-Length,
  streaming/non-streaming parity, cached long-prompt suffix reuse, a 4-way
  concurrent fresh-prompt burst, stop trimming, JSON/SSE tool calls, penalties
  with a long repeat window, and aborted client cleanup.
- Optional lavapipe probe run: `just test-lavapipe` builds the kernels and CLI
  in a temp directory and runs `blood-q8`, `blood-simd8`, and `blood-escape8`
  on Mesa lavapipe. All three passed with 0 mismatches and `trap_flag=0`.
- CLI error messages: `main.blood` and `gufo_host/host/host.blood` wrap their
  command bodies in a top-level catch and print clear stderr messages for
  malformed/overflowing numeric arguments (with argument position) and I/O
  failures instead of a bare `blood failure: std.Malformed`; VM tests cover the
  position and message encoding.
- Tools quiet-window fix: `tools/common.py` ignores foreign processes reported
  at `busy 0%` (idle GTT holders) so `quiet()` can proceed while `MemAvailable`
  and `Watch` still guard active GPU use.
- Tools tokenizer cleanup: `tools/common.py` now calls the Blood CLI
  (`vein detokenize`) through a temp token file instead of parsing GGUF
  tokenizer metadata in Python. `tools/test_tools.py` mocks the CLI boundary
  and verifies the arguments and little-endian token IDs.
- Single-user graph capture (2026-12-28): `capture_verify_graphs` in
  `gufo_host/host/graphs.blood` shares verify stream creation, pre-warm,
  graph capture, and state reset between `spec-gen` and `dflash-gen`.
  Verified with N=1024 K=8 runs producing the same generated tokens.
- Verify graph teardown (2026-12-28): `destroy_verify_graphs` shares graph
  executable and stream teardown between `spec-gen` and `dflash-gen`, and
  `spec-gen` releases its host `hids` scratch buffer. Verified N=1024 K=8 runs
  producing the same generated tokens.
- Tokenizer lookup cleanup (2026-12-28): removed a dead keybuf probe
  variable and hoisted repeated state pointer loads out of token/merge hash
  probes. Native tokenizer tests passed.
- Tokenizer special-token index (2026-12-28): `create` builds a 256-bit
  first-byte mask, and `special_at` skips its special-token scan when the byte
  at the current position starts no special token. Synthetic 100 KB text with
  ten special tokens measured 2.95-3.01 ms/call before and 1.82-1.85 ms/call
  after (~1.6x), with identical token counts; native tokenizer tests passed.
- Prefill error cleanup (2026-12-28): `m_prefill_error` centralizes HTTP
  error reporting, socket close, feature cleanup, and slot reset for failed
  prefill buffer/feature allocations and pass mismatches. Live server suite
  passed 10/10.
- DFlash head setup (2026-12-28): `load_dflash_head` shares the raw Q6_K
  output-weight upload, DFlash2 open, head planarization/screen setup between
  `dflash-gen` and `batch-dflash-gen`. Verified with small GPU runs: single
  dflash-gen matched the expected greedy output; batch-dflash-gen 16/16
  teacher-forced agreement.
- Decode model-block loader (2026-12-28): `decode-check` and `decode-gen` now
  use `load_model_blocks` and `alloc_states` instead of repeating the catalog,
  mmq init, block load, and state setup loop. Verified with `decode-check
  N=96` (same top1/KL output) and `decode-gen N=1024 K=8 graph=0` (58 tok/s).
- Spec-check width bound (2026-12-28): `spec-check` looped over the full
  64-row wide budget instead of the documented 1..16 verification widths,
  causing excessive state allocation and no output. Added
  `SPEC_CHECK_ROWS = 16`, reused `load_batch_model`, and verified
  `spec-check N=96 reps=1` passes bit-identical for all 16 widths and
  rollbacks.
- Batch setup extraction (2026-12-28): `load_batch_model` shares catalog,
  blocks, and n-gram source across packed-prefill and `load_batch_base`;
  `load_batch_base` shares prompt, decoder, position/token, and head-scratch
  setup across batch-gen, batch-spec-gen, and batch-dflash-gen. Verified with
  small GPU runs: packed-prefill argmax 2/2, batch-gen 16/16, batch-spec-gen
  16/16, and batch-dflash-gen 16/16 teacher-forced agreement. The HTTP server
  now uses the same loader; live protocol suite passed 10/10. Single-user
  `spec-gen` and `dflash-gen` also reuse the loader and matched the same
  greedy outputs on N=1024/K=8 runs.
- N-gram row lookup allocation (2026-12-28): `ngram_rows` returns a fixed
  `[u64; 16]` instead of allocating a `Vec` per token; hint, row, warm, and
  range callers reuse the value. Verified by the 10-test live server suite and
  full CI.
- Measurement helper cleanup (2026-12-28): `tools/common.py` caches the
  imported `gpuclients` module by path instead of re-reading and executing it
  on every quiet-window/watch sample, drops the unused `CLR` constant, and
  caches the resolved CLR library path across measurement invocations. Added
  regression coverage; Python tool tests 10/10.
- README workspace refresh (2026-12-28): updated the file map to the
  `shared/` and `gufo_host/` layout, listed the current root and host commands,
  replaced hardcoded Nix store paths with Nix resolution commands, and removed
  the stale temporary-copy note for host checks.
- Kernel build toolchain resolution (2026-12-28): `blood_gpu/build.sh` now
  resolves `nixpkgs#rocmPackages.rocm-toolchain` in the same Nix call as LLVM
  and SPIR-V tools; `BLOOD_GPU_ROCM` still overrides the bin directory. `just
  kernels` passed with the hardcoded path removed.
- N-gram table fd reuse (2026-12-28): `Ngram` now keeps one read-only table
  fd for hint, row, range and warm calls instead of opening and closing the
  11.5 GB shard on every row; contexts close it at cleanup. Removed the unused
  stored path field. Verified by the 10-test live server suite and full CI.
- Blood lint gate (2026-12-28): `just check` now runs `blood lint`; removed
  server-loop `clone_in_loop` copies of model/template/path strings and added
  `blood-lint.json` allowances for the existing advice-only rules. Lint now
  exits clean with only warning rules active.
- Unified chat request parsing (2026-12-28): `shared/chat_template.blood`
  now owns `chat_qwen4_request`, including `chat_template_kwargs` fallback,
  `reasoning_effort` aliases, default `add_generation_prompt`, and the
  `thinking_open` result. The duplicate `sr_chat_prompt` in
  `gufo_host/host/serve.blood` was removed and the server calls the shared
  path; VM tests cover kwargs, aliases and the default generation prompt.
- Default server sampling fast path (2026-12-28): `sample_raw_ws` now
  handles `top_k <= 0`, `top_p >= 1`, `min_p <= 0` directly over the raw logits
  row with an f32 probability scratch buffer instead of staging a 12-byte
  `(id, logit, p)` table and traversing it multiple times. A temporary
  release benchmark over 248,320 logits measured 1.58 ms/token before and
  0.76-0.82 ms/token after (~2x), with identical seeded tokens on synthetic
  cases; a native regression test covers the default and filtered paths.
- Stable timing measurements (2026-12-28): the N=4096 prefill comparison
  (6 interleaved warmed rounds, reps=5) measured baseline median 1164.1 ms vs
  Blood 1105.4 ms (~5.3% faster). Two order-reversed live server rounds with
  128 greedy tokens measured DFlash2 copy vs plain at 224.9-229.3 vs
  57.1-57.4 tok/s on `docs` and 365.5-367.1 vs 58.6 tok/s on `edit`.
- Vulkan optimization level tested (2026-12-28): `llc -O3` produced
  byte-identical SPIR-V to `-O2` for all coop kernels. `opt -O3` before `llc`
  crashed LLVM 22's SPIR-V backend on a coop kernel; applying `opt -O3` only to
  the simd/escape probes changed code size/timing without a clear win, and
  `blood-simd8`/`blood-escape8` stayed exact. The default remains `llc -O2`.
- Native tokenizer edge tests: tagged `native` tests in `phase0_tests.blood`
  cover BPE merges/whole-word matches, BOS/EOS, special-token partitioning,
  longest-special matching, chat tool-call preservation, and plain
  detokenization. `just test-native` runs them with the resolved Clang and
  Vulkan loader; `just ci` includes the target.
- Build manifest: `blood_gpu/kernels.manifest` is the single list of coop and
  WMMA kernels consumed by `blood_gpu/build.sh`. The symlink package layout
  was tested and rejected because Blood requires regular package files.
- Hermetic workspace layout (2026-12-28): root CLI, `shared/`, and
  `gufo_host/host/` are Blood workspace members in `workspace.blood`. The ten
  root modules shared with the host moved to `shared/` once instead of being
  copied into `$out/pkg`; `shared/libm.blood` holds the single `phase0.LibM`,
  the host entry is `hostentry.main` with `phase0.host_cli`, host grants live
  in `workspace.blood`, and `package.lock` is regenerated for the workspace.
  `gufo_host/build.sh` now builds directly from `gufo_host/host`; warm rebuild
  remains 0 s with no package copy, and `gufo_host/check.sh` checks and tests
  the host package in place. Verified with `just ci`, full native host build,
  `capture-check`, full-model resident hashes (baseline
  `15180568559663681135`, Blood kernels `14117746463059429240`), and the
  10-test live server suite.
- Build cleanup: `gufo_host/build.sh` caches Gufo objects, control binaries,
  and the Blood host across runs (warm no-op rebuild 1 s vs 78 s cold, shim
  change 20 s). Shared pins live in `gufo_host/pins.sh`, and
  `build-reference.sh` applies the checked-in
  `gufo_host/reference/reference_omp.patch` instead of an inline Python patch.
- Server cleanup: HTTP/SSE heads and SSE delta/final frames are pure builders
  with VM tests, unused `sr_lower` and `m_send_final` clones are gone, and the
  8-slot server shares one full-vocab penalty scratch buffer instead of eight
  (~8 MB saved). Evaluated `pkg/http`: `ResponseHead` has no wire serializer and
  `format_sse_event` copies payloads per event, so the hand-rolled builders
  stay and are tested directly.

## Pending from the 2026-12-28 Blood 0.0.25 and server pass

- `blood_gpu/retarget_llvm.cpp` tile shim dedup is done (shared prologue, activation
  fetch, Q4_K scale decode, and epilogue helpers; generated kernels are
  byte-identical). The remaining rewrite is item 1 above.

### 13. Publish Metal/Hub kernels and compare Qwen3.5 GDN

- **HF Kernel Hub:** draft source repo for the Metal Q4_0 GEMV at
  `hub/vein-q4-gemv/`; plan, format requirements, existing community kernels
  and open blockers (license, macOS/Xcode build, Hub auth) in
  `docs/hf-kernel-hub.md`. Build on the Mac, keep the root MIT LICENSE, then upload
  with explicit approval; a `cpp-rocm` GDN package is now drafted at
  `hub/vein-gdn-rocm/`.
- **Qwen3.5 GDN/Metal gap:** the Dec 2026 Holiday Kernels thread's Metal GDN
  kernels moved M1 Qwen3.5-0.8B decode 21.6 -> 27.2 tok/s and TTFT 1.28 ->
  0.73 s. Our gfx1151 GDN is Gufo's fused HIP path (~1.5 ms of ~23 ms verify
  pass) with no Metal/Vulkan port; M4 on Mac lists Qwen3.6 GDN. Reference
  sources and a comparison/plan are in `docs/qwen35-gdn.md`; inspect
  `marcsun13/ggml-gated-delta-net` and add a Metal GDN probe before M4.
- **ROCm GDN draft:** `hub/vein-gdn-rocm/` implements the transformers
  `Qwen3_5GatedDeltaNet` ops for gfx1151 (also covers `Qwen3_5MoeGatedDeltaNet`
  via the shared layer name), `has_backward = False`. Built with `kernel-builder`
  for `torch214-rocm72-x86_64-linux` and `torch212-rocm72-x86_64-linux` (24/24
  op tests pass on both rebuilt artifacts; 5 layer tests skip in the test shells);
  direct build passes all 29 tests including `DynamicCache` layer parity, GQA
  `num_key_heads=16,num_value_heads=32` layer parity, and bf16 cached decode /
  prefill speedups. Adaptive lanes-per-row (32 lanes for T=1, 16 for 2<=T<=32, 8
  for prefill T>32) made `gated_delta_net` 1.26-1.53x faster than the initial
  4-lane kernel, with a second interleaved sweep adding ~6-14% at T=1/8/16/32
  (4.4 us T=1, 8.3 us T=8, 12.3 us T=16, 20.3 us T=32, 34.5 us T=64, 125.5 us
  T=256, 749 us T=1024). Fused decode `causal_conv_update_qk_l2_norm` (conv+SiLU+
  q/k L2 norm per head, `Hv=Hk` and `Hv=2*Hk`, with/without bias) measured
  3.5-4.0 us vs 13.4-14.9 us for conv+2x l2_norm in interleaved A/B; full-layer
  bf16 cached decode 244.9 us fused vs 258.6 us unfused (5.3%; native 488.8 us
  same run), prefill 424.9 vs 790.8 us (1.86x). Both kernel-builder variants were
  rebuilt and re-passed 24/24 op tests after the fused op. End-to-end Qwen3.5-0.8B
  via official transformers 5.27.1 `kernelize` (`benchmarks/qwen35_e2e.py`,
  medians): 81 tok prefill 38.0 -> 27.3 ms (1.39x), decode 39.3 -> 48.9 tok/s
  (1.24x), greedy 64/64 match; 241 tok 62.2 -> 43.5 ms (1.43x), decode 39.9 ->
  48.5 tok/s (1.22x); 1001 tok 181.2 -> 134.9 ms (1.34x), decode 47.4 tok/s.
  **Atlas-Inference/gdn is the public existing kernel on this slot**
  (AGPL-3.0-only, branch `v1` rev `296e5199...`, mapped by transformers 5.27.1
  for ROCm capability 115): same-run Atlas 30.7/51.9/138.2 ms at 81/241/1001 tok,
  decode 48.2/47.9/46.7 tok/s; ours is slightly faster across all three lengths
  (adaptive lanes closed the earlier long-prompt prefill gap); the rebuilt
  torch214 variant re-verified official `kernelize` greedy matches 64/64, 32/32,
  16/16 after the lane retune (the e2e table predates the later fused decode op,
  which improves only the decode layer stage and was not re-run end-to-end).
  Learnings: fuse decode conv+SiLU+Q/K L2 norm (adopted: 3.5-4.0 us vs
  13.4-14.9 us separate; layer 244.9 vs 258.6 us), chunked prefill for contexts
  beyond 1024, `has_backward=False` (adopted). Because the default mapping points
  at Atlas, select ours with a ROCm capability-115 `use_kernel_mapping` override
  (snippet in README) or an upstream mapping change. Root MIT `LICENSE` added and
  committed; all 14 required ROCm torch variants built with `kernel-builder` from
  one clean source revision (torch 2.10 `c10::hip` vs 2.11+ `c10::cuda` guard/
  stream compat added). Nix test shells pass 24/24 op tests on 9 variants; the 5
  older builds (`torch210-rocm70` plus the four `rocm71` variants) compile but their
  Nix ROCm 7.0/7.1 runtime segfaults in PyTorch GPU kernels (`torch.ones` /
  `torch.randn` on cuda) on this gfx1151 host before any kernel op. All 14 artifacts have consistent
  metadata and verified digests. `kernel-builder upload --repo-id huaxel/vein-gdn-rocm`
  is rejected: HF Kernel Hub requires publishing approval via a discussion on
  `kernels-community/README` (draft text in `docs/hf-kernel-hub.md`); source commits
  are local only (branch ahead of origin) so push before posting the request. Nothing uploaded
  yet.
