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
  (`allow_pack = prefilling == 0`, minimum group 1 while `active > 0`), so one
  packed layer advances per loop tick and active decode runs every tick; idle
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
### 13. macOS Metal engine follow-ups

Open items from the Mac engine work; measurements and architecture are in
[`docs/mac.md`](docs/mac.md). Keep the GPU-free `just ci` gate green.

- **Gemma-4 pp512 gap vs oMLX:** vein is at ~1027 t/s vs oMLX 1051 avg
  (1167 warmed); dense/MoE kernels are near the fp16 TensorOps limit. Closing
  the gap needs a repacked MoE layout with 16-byte vector loads or a NAX-style
  register-fragment loader (do not re-try 48/64-token MoE tiles; measured
  slower).
- **Qwen3.6 comparison with MLX/oMLX:** the matching
  `mlx-community/Qwen3.6-35B-A3B-4bit` download previously stalled; benchmark
  it against `vein qwen` once available.
- **Serving completeness:** Mac servers remain loopback-only and
  single-connection. OpenAI chat and Anthropic streaming are implemented, while
  `/completion` remains non-streaming; add streaming completions or concurrency
  only if needed for a concrete workload.
- **Server hardening landed (2026-12-29):** prompt-`max_ctx` guards, JSON HTTP
  error responses, loopback `Host`/`Origin`/`Content-Type` checks, CORS and
  preflight, Anthropic Messages API, and llama.cpp-compatible `/props`,
  `/slots`, and `/tokenize` are in the tree. See
  [`docs/server-api.md`](docs/server-api.md).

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
