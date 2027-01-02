# Blood host on Gufo's HIP prefill kernels

Tests Blood as an engine host with the GPU code held constant: a Blood host and
a C++ control make the same calls into the same shared library.

The complete CLI command table, defaults, numeric ranges, and error rules are
in [`docs/cli.md`](../docs/cli.md). `blood-host --help` prints a summary.

- `build.sh OUT` compiles Gufo's qwen kernel sources (pinned at `b2825c1c`,
  using a temporary detached worktree at that commit when the local checkout
  has moved on), plus `shim.cpp`, `blood_ffn.hip.cpp` and `dflash2_shim.cpp`,
  with Gufo's flags, and embeds the pure-Blood HSACO kernels in `blood-host`
  via Blood's `--gpu-arch gfx1151` table (`VEIN_SKIP_PURE_KERNELS=1` skips
  embedding), so the loaders work without a `kernels/` directory (env vars or
  a `kernels/` directory still override).
  Gufo's checkout is only read. The kernels need nothing from the rest of its
  engine.
- `shim.cpp` gives C names to the C++ functions. HIP's own API is already C
  and is called from Blood directly.
- `host/host.blood` reads the GGUF, owns device memory, builds the routing and
  tile maps, launches, times and checks.
- `gufo_host/host/` is a Blood workspace member beside the root package and
  the shared modules in `shared/` (`workspace.blood`). It depends on `shared`,
  Blood's `gguf` package, and `http`, pinned in `host/package.lock`; `blood
  pkg lock` refreshes the workspace locks and `blood check` fetches missing
  packages into the user cache. The host entry is `hostentry.main` so both the
  root CLI and host can be workspace members. `build.sh` builds directly from
  `gufo_host/host` with no copied package tree.

```sh
gufo_host/build.sh /tmp/gh        # BLOOD_CC must be set
LD_LIBRARY_PATH=... /tmp/gh/blood-host MOE_SHARD DENSE_SHARD 2048 300
```

Checks (4,096 samples per kernel, on real Qwen4 weights): MoE gate+up+SwiGLU
against the Q4_K reference (this standalone check uses a Gufo-only FFN context;
when `VEIN_BLOOD_FFN_DIR` and `VEIN_BLOOD_DENSE_DIR` are set (or `kernels/`
sits beside the binary), the Blood FFN panel and dense paths are verified by
`blood_gpu/native/moe_group_bench.cpp` and the model/server suites); dense Q8_0
against the exact int8 codes Gufo wrote,
within 1e-5 of sum|wx|, with each code at most half a step from its input. A
wrong-row reference must be rejected. Output hashes must match the control.

## One whole layer

`host/layer.blood` runs layer 0 (hyper-connection mixers, gated delta net,
router, shared expert, routed experts) from token ids to the updated residual.

```sh
gufo_host/build-reference.sh /tmp/gh     # CPU only; needs cargo
/tmp/gh/layer-ref SHARD 1 tokens.i32 /tmp/gh/ref f32
/tmp/gh/blood-host layer SHARD tokens.i32 N /tmp/gh/ref /tmp/gh/ref
```

The reference is Gufo's scalar CPU model, written apart from its GPU kernels.
The error is measured per token against what the layer changed. It fails above
0.0199 (median) or 0.167 (worst token). At least 1,024 tokens. The residual
stays F32; Gufo's own prefill uses BF16 between layers.

Limits: one layer, from an empty state; no attention or n-gram (PLE) layer. Built with nixpkgs' ROCm 7.2.4,
not the ROCm 10 that Gufo ships with. Results are in the phase-1 experiment.

## The whole model: `host/model.blood`

`model.blood` runs the complete Qwen4-35B-A3B prefill on Gufo's kernels: 40
layers (30 recurrent, 10 attention with the Qwen sparse indexer), the n-gram
(PLE) layer at depth 1, and the Q6_K output head, starting from an empty
state. Two modes:

- `stream SHARD1 SHARD2 TOKENS.i32 N REF DEC REF_DEC REPS` keeps one layer's
  weights on the device, so it runs in under 2 GiB of GPU memory. It reports
  compute time per layer and the time to upload the next layer's weights
  separately, and the whole-pass wall time including uploads.
- `resident` loads all 40 layers (about 25 GB) and times the pass end to end.

Both check every 64th position against Gufo's scalar float reference after
every layer (`build-reference.sh` builds it; it needs cargo and gcc), and the
logits of those positions against the same reference.

The residual stays F32 in Blood while Gufo's prefill keeps it in BF16. At
1,088 tokens the residual after layer 39 is off from the float reference by
0.106 median, against 0.129 for Gufo's own int8-rounding emulation, and the
logits by 0.0166 nats mean KL against that emulation's 0.0369: the F32
arithmetic moves the answer less than the kernels' own quantisation does.

`build-reference.sh` also patches Gufo's `reference.cpp` with one OpenMP
`parallel for` over matrix rows for its int8-rounding mode, which is otherwise
single-threaded. Rows are independent, and the patched build was checked
bit-identical against the original on a 64-token run.

## Decode (one token at a time)

Prefill kernels reject n = 1 and n = 2 (`blood failure: { at: 13 }`), so decode
goes through Gufo's separate vec kernels in the `qwen4exp_mmq` C ABI. The shim
now binds the Q8_0 dense GEMV and its activation quantiser:

| shim | Gufo |
|---|---|
| `gk_q8_1_bytes` | `qwen4exp_mmq_q8_1_bytes` |
| `gk_quantize_q8_1` | `qwen4exp_mmq_quantize_q8_1` |
| `gk_dense_q8_vec` | `qwen4exp_mmq_q8_0_dense_vec_preq` |

Checked by `cpp-host` on real weights: one activation row through the decode
GEMV against the same row through the prefill GEMM (row 0 of a 128-row batch,
padding rows nonzero so the two cannot agree by accident).

| tensor | shape | worst difference | peak | rows off |
|---|---|---:|---:|---:|
| `blk.0.attn_qkv_gate.weight` | 12288 x 2048 | 4.93e-04 | 2.246 | 0 / 12288 |
| `blk.0.ssm_out.weight` | 2048 x 4096 | 3.78e-04 | 1.996 | 0 / 2048 |

That is the q8_1-versus-q8-tiled activation quantisation, about 2e-4 relative,
not a disagreement about the arithmetic. Still to bind for a decode step: the
MoE vec kernel, the recurrent (GDN) vec kernel, the attention vec kernel, and
persistent KV/recurrent state across steps.

## Where a 4,096-token prefill pass goes

`rocprofv3 --kernel-trace` on the resident runner, four timed passes, one
`resident` invocation (steady state, no reference samples):

| kernel | ms/pass | share | dispatches/pass |
|---|---:|---:|---:|
| DenseF16GEMMKernel | 416.3 | 34.3% | 283.2 |
| RoutedPairF16Kernel (gate+up) | 173.1 | 14.2% | 40.0 |
| HcCombineMoeF16Kernel | 124.9 | 10.3% | 40.0 |
| RoutedDownF16Kernel | 120.1 | 9.9% | 40.0 |
| GdnPrefillKernel | 105.2 | 8.7% | 30.0 |
| W8A8BlockedWmmaGEMMKernel | 104.2 | 8.6% | 171.2 |
| WmmaCausalAttentionKernel | 66.5 | 5.5% | 20.0 |
| HcCombineVec4Kernel | 53.5 | 4.4% | 40.0 |
| (compact/quantise group) | 29.5 | 2.4% | 247.8 |
| RouterTopKKernel | 4.6 | 0.4% | 40.0 |
| NarrowKernel, SelectMarkKernel | 7.2 | 0.6% | 113.8 |
| **total** | **1,215** | | |

Two things this settles:

1. **The host is not the gap.** 1,215 ms of kernel busy inside a 1,242 ms timed
   pass is about 98% occupancy, so Blood's own work between launches costs
   roughly 2%. Against Gufo's 1,084 ms the remaining ~4% is inside the kernels'
   configuration, not the language.
2. **The routed down projection is the weakest large kernel.** Pair reaches
   about 32 TF (4 x 512 x 2048 over 32,768 routed slots in 4.3 ms per layer);
   down does about 23 TF (2 x 2048 x 512 in 3.0 ms per layer; this file first said
   26 and 18.5). Same slots, same
   library - the shape, not the host, decides that.

Tried and reverted: binding `qwen4exp_mmq_set_routed_tile_cols` and
`set_routed_max_expert_rows` to Gufo's own rule
(`routed_tile_cols_for_counts` on the host counts, as `Executor::RoutedHints`
does). Logits were unchanged, and an interleaved A/B over four rounds measured
no gain (best pass 1,164 ms without, 1,170 ms with; medians 1,188 against
1,251 but the box was drifting under load 13). Not worth an extra host call per
layer without evidence, so it is not in the tree.

Tracing Gufo's own binary with the same profiler would give the direct
per-kernel diff this is missing, but `rocprofv3`'s preload library breaks the
container's shell (`libotf2.so.10`), so that comparison is still open.

## Decode GDN: bound, and the way it hung the GPU

`gk_gdn_decode` fills one `GdnBatchItem` (one request, no ring, no rollback)
and calls `GatedDeltaNetBatch`. Its token count is capped at
`kSsmConvTokensPerThread`, so the decode route cannot be compared with the
prefill route on one long call; the check in `cpp-host` instead prefills 1,088
tokens, takes one decode step from that state with the 1,089th token, and
compares against the last row and state of a 1,089-token prefill.

**Three GPU hangs while binding this (2026-12-23), and their real causes.**
The kernel log (`journalctl -k`) attributes all of them to `cpp-host`:

| time | event | cause |
|---|---|---|
| 18:48:51 | full device reset(7) | check skipped `ssm_in`, so prefill `GatedDeltaNet` (`convolved = true`) read a never-written conv buffer. The decode kernel never launched in this run. |
| 18:49:05 | full device reset(9) | same prefill misuse, again |
| 18:55:04-14 | gfx ring timeout, queue resets, then full device reset(11) | decode route: `GatedDeltaNetBatch` reads `items` **on the device**; the shim passed `&item`, a host stack address |

An earlier note blamed null `qn`/`kn`. That was wrong (they must be real
buffers too, but the log shows a reset before the decode kernel ever ran).
A device reset costs every other GPU user its in-flight work, so the rule is:
read the full contract of an entry point (`kernels.hpp` comments: which
pointers are device-accessible, which buffers are read as inputs) before the
first launch, and stage a new check so the already-verified part runs alone
first. The check is now staged: `cpp-host ... 2048 3 STAGE OFF_SSM_IN OFF_CONV
OFF_A OFF_DT OFF_NORM`, stage 1 = the layer's own `ssm_in` + prefill `gdn`
sequence (passes, no reset), stage 2 adds the decode step (shim now stages
the item in device memory).

**Stage 2 passes (2026-12-23 18:57, no kernel-log events):** one decode step
from the 1,088-token state, fed token 1,088, against the last row and the
final state of a 1,089-token prefill, on real layer-0 weights:

| | worst difference | scale | off |
|---|---:|---:|---:|
| output row | 4.66e-04 | peak 2.549 | 0 / 4096 (tolerance 2e-3 relative) |
| recurrent state | 7.45e-09 | peak 0.213 | |

The row gap is the f16 rounding of the prefill output; the state matches to
float rounding, so prefill state hands over to the decode route intact.

## Decode attention: verified against prefill

`gk_attn_decode` binds Gufo's per-token `Attention` (dense, no mask): query
rows at device position `*start_pos + t` against the same K/V cache layout
`gk_attn_in` writes (512 halves per position, KV head at `kvh * 256`). Unsplit,
its output is **ungated**; Gufo's executor gates in a separate launch, so the
host must apply `sigmoid(gate)`.

Check (`cpp-host 0 0 0 0 SHARD1 SHARD2 2048 3 attn STAGE` + layer-3
`attn_q/k/v`, `q_norm`, `k_norm` offsets): stage 1 runs the model's own
`gk_attn_in` + dense `gk_attend` over 1,088 tokens; stage 2 feeds row 1,087's
query and the same cache to the decode kernel at device position 1,087 and
holds `sigmoid(gate) * out` against prefill row 1,087. Both stages ran with
no kernel-log events (2026-12-23 ~19:15):

| splits | worst difference | peak | off |
|---:|---:|---:|---:|
| 1 | 4.43e-05 | 0.8244 | 0 / 4096 |
| 4 | 4.43e-05 | 0.8244 | 0 / 4096 |

**Decode attention input (stage 3).** Gufo's decode route projects the token
into a packed `[q|gate ; k ; v]` row (9,216 wide) and calls `PrepareAttention`,
which normalises and rotates q/k and writes the F16 cache at `*start_pos`
(`gk_attn_prepare`). Stage 3 runs that whole path for token 1,087 into a copy
of the cache with row 1,087 cleared, then decode attention and the host gate,
against prefill. A discriminator feeds `PrepareAttention` an exact projection
(CPU, Q8_0 weights x the f16 activations in double) to separate its error from
the projection's:

| into `PrepareAttention` | query | gate | key | value | context |
|---|---:|---:|---:|---:|---:|
| exact projection | 2.6e-4 | 2.0e-4 | 3.4e-4 | 4.0e-4 | |
| decode route (q8_1 x, Q8_0 GEMV) | 5.9e-3 | 6.4e-3 | 4.7e-3 | 6.8e-3 | 7.4e-3 |

(worst |difference| / peak). `PrepareAttention` is right to f16 cache rounding;
the decode route's ~6e-3 is the 8-bit quantisation of the activation row,
which Gufo's own decode does too (prefill's `AttentionF16Gemm` keeps f16
activations). Whether that is acceptable is decided end to end, on logits.

Not covered yet: the sparse (masked) decode route past the 2,048-token budget.

## Decode MoE: verified against Gufo's CPU dequantisers

`gk_moe_decode` is Gufo's generic one-token route (`Executor::GatedExperts`
then `Executor::Experts`): `qwen4exp_mmq_moe_gated_vec` (SwiGLU = silu(gate) *
up, per routed slot) and `qwen4exp_mmq_moe_vec` for down with one expert per
slot row. `moe_vector_projection` accepts Q6_K even though the header comment
lists only Q4_K/Q5_K/Q5_1/Q8_0 (checked in qwen4exp_mmq.hip.cpp).

Oracle: Gufo's own CPU `DequantizeQ4_K/Q5_K/Q6_K` (linked into `cpp-host` via
the host-compiled `control/moe_ref.cpp`), in double. Two references: exact f32
activations (the route's whole error) and the activations rounded as
`quantize_q8_1` rounds them (what remains is the kernels' own). The down
reference reads the GPU's own gated rows, so it does not inherit the gate's
error. Eight distinct random experts, one token, real weights, no GPU events
(`cpp-host 0 0 0 0 SHARD1 SHARD2 2048 3 moe NAME GTYPE OFF_GATE OFF_UP DTYPE
OFF_DOWN ...`):

| layer | gate/up | down | gated exact | gated q8_1 | down exact | down q8_1 |
|---|---|---|---:|---:|---:|---:|
| 0 | Q4_K | Q5_K | 6.0e-3 | 1.9e-4 | 8.8e-3 | 3.1e-4 |
| 16 | Q4_K | Q6_K | 6.8e-3 | 6.8e-4 | 8.7e-3 | 2.5e-4 |
| 24 | Q5_K | Q6_K | 5.5e-3 | 7.4e-4 | 7.0e-3 | 3.5e-4 |

(worst |difference| / peak). Modelling the 8-bit activation rounding removes
90-97% of the gap; the residual is the size of `block_q8_1` keeping its scale
in f16 (2^-11 relative), which the CPU rounding keeps in f32.

Every kernel type a decode step needs is now bound and checked: dense GEMV,
GDN step with prefill state handover, attention input (`PrepareAttention`),
attention over the cache, MoE. Not yet: the router/shared expert/combine at
n = 1, the sparse attention route past 2,048 tokens, and the Blood loop.

## Decode: does the host language matter? (2026-12-23)

**Source facts that set the question.** Gufo replays decode as a captured HIP
graph (`hipStreamBeginCapture` / `hipGraphLaunch`, executor_passes.cpp:64,107;
switch `kNoDecodeGraphs`), so its steady-state decode host cost is near zero
whatever its language. And a full Blood decode loop is not mostly reuse:
the prefill HC mixer kernels refuse fewer than 96 rows (`HcDownF16Gemm`,
`HcMixF16Gemm`), so it means porting Gufo's decode executor - about 20 more
bindings. The language-relevant question is narrower: without graphs, can a
host enqueue decode-sized kernels faster than the GPU consumes them?

**Measurement.** `blood-host chain SHARD1 N` and `cpp-host ... chain N ...`
run the same per-token stream from Blood and from C++: 40 layers of q8_1
quantise -> qkv GEMV (12288 x 2048) -> quantise -> ssm_out GEMV (2048 x 4096)
-> MoE (gated, down), 200 host calls (~280 kernel launches) per token, every
kernel individually verified earlier, layer 0's weights throughout (part of
it cache-hot, so GPU work is if anything lighter than real decode and host
cost easier to see). Same shim symbols, same `hipDeviceSynchronize`. Rounds
interleaved; rounds where the GPU looked busy before starting were skipped.

| round | C++ ms/token | Blood ms/token | Blood / C++ |
|---|---:|---:|---:|
| 1 | 10.557 | 10.163 | 0.963 |
| 3 | 10.307 | 10.242 | 0.994 |
| 5 | 10.416 | 10.399 | 0.998 |

(median of 50 tokens, enqueue then sync per token). Host enqueue for a whole
token, measured without queue backpressure (20-token smoke runs): 0.369 ms
C++, 0.349 ms Blood, i.e. ~1.8 us per host call, about 3% of the token, and
it overlaps GPU work. Longer back-to-back runs report 1.2-2.3 ms "enqueue"
for both: that is HIP blocking on a full queue, not host work.

**Answer.** Decode on this hardware is GPU-bound with either host language;
Blood's per-call cost matches C++'s, as it did for prefill (98% GPU-busy).
With graph capture, as Gufo does, host cost leaves the token entirely. Not
done: a full 40-layer Blood decode with a logits check - whose speed would
again be Gufo's kernels'.

**Graph replay from Blood (verified).** `blood-host chain SHARD1 N graph`
replays the same chain the way Gufo replays decode: Gufo's `qwen4exp_mmq_*`
C functions called directly from Blood on a Blood-created stream (the gk_*
wrappers use the null stream, which cannot be captured), warm-up on that
stream so Gufo's per-stream arena is grown before capture,
`hipStreamBeginCapture(ThreadLocal)` as Gufo does, a capture that always ends
even if a launch fails (Gufo's `CaptureScope`), instantiate, replay.

| run | outputs (4 buffers, hashed) | direct ms/token | graph ms/token | host submit per token |
|---|---|---:|---:|---|
| 1 | identical | 9.757 | 9.748 | 337 us -> 14.0 us |
| 2 | identical | 10.043 | 10.058 | -> 11.6 us |
| 3 | identical | 10.025 | 10.052 | -> 9.0 us |

Replay cuts Blood's host work per token ~30x (one `hipGraphLaunch`), with
outputs bit-identical to direct launches; wall time is unchanged because the
token was already GPU-bound. So Blood has the same decode mechanism Gufo
relies on, not just the same per-call cost.

## Batched decode from Blood: how much do extra streams cost? (2026-12-23)

`blood-host batch SHARD1 [tokens]` runs the decode chain (per layer: q8_1
quantise, qkv GEMV 12288 x 2048, quantise, ssm_out GEMV 2048 x 4096, gated
MoE, MoE down) for 1, 2, 4 and 8 streams at once on Gufo's vector kernels,
which take 1-8 rows per launch. 10 distinct real layers (~5 GB, so weights
stream from DRAM, unlike the cache-assisted layer-0 chain) cycled to 40
layer steps; every stream has its own activations and its own 8 random
experts.

Correctness: each row of a batch of 8 equals that row decoded alone, bit
for bit, in all four outputs (32/32).

| streams | ms/step | tokens/s (all streams) | step cost vs 1 | bytes-moved model |
|---:|---:|---:|---:|---:|
| 1 | 10.77 / 10.86 | 93 / 92 | 1.00 | 1.00 |
| 2 | 13.52 / 13.38 | 148 / 149 | 1.26 / 1.23 | 1.29 |
| 4 | 19.52 / 19.31 | 205 / 207 | 1.81 / 1.77 | 1.84 |
| 8 | 28.40 / 28.79 | 282 / 278 | 2.64 / 2.65 | 2.85 |

(two runs; CPU load 12-14 from other sessions, GPU idle at start.) The
model: per layer the dense projections are read once (35.6 MB) and the
experts once per distinct expert in the batch (0.94 MB each; with 8 random
picks of 256 per stream, 8 streams touch ~57 distinct experts). Step cost
tracks it within ~7%, so batched decode is bandwidth-bound and its gain is
set by expert overlap: 8 streams give ~3x the aggregate tokens/s, not 8x.
Real routing correlates across tokens more than random picks, so this is
a lower bound on the gain. The chain omits attention/GDN, router, shared
expert and head (it runs 92 t/s single-stream against Gufo's 59), so the
absolute numbers are the chain's, not the model's; the shape is the point.

## Decode loop

`./blood-host decode-check SHARD1 SHARD2 TOKENS.i32 N` decodes token N after
a prefill of N and compares residual rows and logits against row N of a
prefill of N+1. `./blood-host decode-gen SHARD1 SHARD2 TOKENS.i32 N K [graph]`
prefills N tokens, then decodes K greedy tokens, and checks them with one
teacher-forced prefill of N+K tokens (`graph` = 1 captures one token's
kernels on an explicit stream and replays the graph).

The loop follows Executor's n = 1 decode routes on Gufo's kernels:
HcMixQ8Fused (combine + HC mixer + deferred MoE epilogue), RouterFused,
qwen4exp_mmq_moe_gated_down_vec, GatedDeltaNet fused (conv, recurrence,
epilogue, alpha/beta projection), PrepareAttention + Attention, and the
Q6_K head; Q8_1 rows written by the mixers and GDN are reused by the next
projections. Side-stream prefetch mirrors Executor::Prefetch / PrefetchStep.

Checks on real Qwen4-35B-A3B weights, 1,024-token prompt: decode-check top-1
matches the prefill (KL 0.00225); decode-gen's 16 greedy tokens agree 16/16
with the teacher-forced prefill, identical in direct and graph modes.
Interleaved with Gufo on 2026-12-24, whole token including host work: 47.5
t/s against Gufo's 51.9 over 512 tokens (~92%), 47-49 against 56.5 over 64.
The CPU was loaded by other sessions, so compare the two, not either alone.
Details and open items: [DECODE_PLAN.md](DECODE_PLAN.md).

## Speculative decoding

`blood-host spec-gen SHARD1 SHARD2 TOKENS N K 5 75` generates K tokens with the
model file's own draft block. The text is exactly that of plain greedy
decoding (`decode-gen`); it runs at 73-88 tokens/s on new text and
142-204 when repeating earlier text, against about 57-58 without drafts (after
switching `decode-gen` to the screened Q6_K head, matching Gufo 0.45.0). `spec-check` proves the building block: passes of
1-16 rows and every rollback match one-token decoding bit for bit. Copies use
16-row verification passes (up to 15 tokens per pass): on copy-heavy prompts
that raised tokens/s by 9-67% (edit 134-186 to 216-224, docs 150-198 to
213-217), with code unchanged. Prompt and
answer together can hold 1 to 32,768 tokens. Comparison
with Gufo and open items: [DECODE_PLAN.md](DECODE_PLAN.md).

## Multi-stream batching

`blood-host batch-gen SHARD1 SHARD2 TOKENS N B K [graph]` decodes `B`
independent sessions (`1 <= B <= 8`, distinct prompt lengths `N - s * 16`)
together, each with its own KV/GDN/PLE state while sharing every weight-heavy
projection and the screened head (with HIP graph capture of the 40 layers).
At N=1024, K=128 (`graph=1`), session 0 matches single-stream decoding bit for
bit across B=1..8, and aggregate throughput scales from 56.6 t/s (B=1) to
95.3 t/s (B=2), 136.7 t/s (B=4), and 187.8 t/s (B=8, 23.5 t/s/session).

## Prompt speed

`spec-gen` reports `prompt` separately from draft catch-up. A trace of a
1,230-token prefill pass showed 396.5 ms of GPU busy time and ~82 ms of
gaps; nearly all gaps were the lazy HIP module loads on the first prompt
(~51 ms: kernels_gemm 32.7, mmq head/quantize 9.9, kernels_gdn 4.1,
kernels_select 2.0, kernels_routed_gemm 1.6) and 27.3 ms of n-gram host
reads exposed past layer 0. `alloc_bufs` was also inside the timed region
(~85-120 ms of scratch hipMalloc).

Changes:
- token embeddings stay on the GPU, as Gufo keeps them: the IQ4_NL table
  is re-encoded once as Q8_0 and rows are gathered by EmbedTokens;
- n-gram host reads start after layer 0 is launched (layer 1 is their only
  reader), and one deduplicated pass warms/reads/decodes only distinct rows;
- expert-count download is async into pinned memory and the tile map is
  uploaded async from pinned memory (Gufo's RouteHints protocol);
- prefill scratch is allocated and a 96-token warm-up pass runs before the
  timer, loading kernel modules at model setup as a serving engine does;
- moving the shared expert to a side stream (Gufo SideLaunch) was measured
  slower here and reverted.

Final prompt times (GPU idle, CPU load 4-7): 385 tokens **199.9 ms**,
1,230 tokens **429.1 ms**, 15,977 tokens **5,470.2 ms** (Gufo quiet
references: 190-200 / 390-440 / 5,500-5,700 ms). Outputs are identical
to baseline on 19, 385, 1,230 and 15,977 tokens; decode-check KL
0.002245; 29/29 tests. Re-pinning Gufo from `072d5398` to `7490bb1e`
(bit-exact prefill kernels, new argmax/SelectDraftToken API) verified
identical outputs and small gains (198.0 / 431.3 / 5,407.6 ms). Details:
[DECODE_PLAN.md](DECODE_PLAN.md).

## MoE kernel bench

`moe-bench SHARD TOKENS ROUNDS [LAYER GATE_TYPE GATE UP DOWN_TYPE DOWN]...`
(`control/moe_bench.cpp`, built by `build.sh`; offsets from `vein tensors`)
compares routed-expert kernels on real weights. Outputs are checked before
anything is timed. 2026-12-25, exclusive GPU, layers 0 (Q5_K down) and 16
(Q6_K down), uniform and skewed synthetic routing:

| candidate | against the route the engine uses |
|---|---|
| Gufo in-place gate/up rows + padded output rows | bit-identical; 1,024 tokens 1-2% slower, 4,096 tokens 0-3% faster |
| llama.cpp int8 kernel (`mmq`) | down 1.4-1.8x the time at 1,024 tokens, 2.3-2.9x at 4,096 |
| Gufo's down kernel storing from registers instead of LDS | bit-identical, no gain (up to 4% slower); removed |

Why: at 256 and 1,024 uniformly routed tokens the down step takes 0.99 and
1.12 ms for 4x the work. Every expert is read once whatever the prompt length
(185 MB down, 302 MB gate/up), and that read alone is 68-86% of the time at
the 222.7 GB/s copy ceiling. Short prompts are bandwidth-bound here; at 4,096
tokens the same read is 28%, and compute matters.

## HTTP server (`serve`)

`blood-host serve SHARD1 SHARD2 [PORT=8000] [MODEL_ID=qwen4] [DFLASH_GGUF|-] [WEBUI_DIR|-]`
(`host/serve_multi.blood`; `host/serve.blood` holds its shared HTTP, cache and streaming helpers) loads the model once and serves an OpenAI-compatible API
on `127.0.0.1:PORT` with up to 8 concurrent completion slots sharing one
batched decode tick (projections, MoE and head run once per tick across the
active slots; each slot keeps its own KV/GDN/PLE state, sampler, streaming
buffer and prompt cache). Prompt prefill runs in 512-row slices between event-loop ticks, so long prompts keep `/health` and `/slots` responsive. With `DFLASH_GGUF`, solo decode uses
DFlash2 speculative passes (up to 7 drafts, calibrated per-request width
policy ported from `dflash-gen`, prompt-lookup copy verification with adaptive
width up to 64 rows for greedy and 8 for sampled requests, and per-width HIP
graph replay for dense contexts `n + max_tokens + 64 <= 2048`): greedy passes without penalties verify with the screened head; sampled passes
and greedy passes with penalties (`full_logits`) compute full-head target
logits, apply per-row penalties, sample each row from the target distribution
(or argmax for greedy), and continue to the next draft only while the emitted
token equals the draft, which keeps the target distribution exact without
requiring draft probabilities. Multi-slot batches use DFlash2 when all active slots agree on verification
mode: screened-head tokens for greedy without penalties, or full-head logits
with per-row penalties and sampling/argmax for sampled and penalized greedy
slots; mixed batches fall back to plain full-head decode. The server always runs on
an explicit HIP stream with prefetch disabled during capture:

- `GET /health` → `{"status":"ok"}`
- `GET /v1/models`
- `GET /props` (llama.cpp-compatible Web UI props: context size, default
  sampling params, chat template, modalities, role/model)
- `GET /slots` (active/queued slots and pinned-prefix slots; `[]` when idle),
  `GET /models/status` (`loaded`, `busy`, active/prefilling/pending/pinned
  counts, slot count), `POST /models/unload` (frees loaded GPU state when idle;
  `503` while busy; the next inference request reloads on demand with a cold
  slot state and normal prefill),
  `POST /tokenize` (`{"content":...,"add_special":true,"parse_special":true}`
  → `{"tokens":[...]}`; missing/non-string content and malformed JSON return 400)
- static llama.cpp Web UI when `WEBUI_DIR` is passed (e.g. `gufo_host/webui`,
  a copied llama.cpp UI build, MIT): `/` serves its `index.html` and assets
- `POST /v1/completions` (raw `prompt` text; `/completion` and
  `/v1/completion` are aliases)
- `POST /v1/chat/completions` (alias `/chat/completions`; Qwen4 chat template rendered in Blood by
  `chat_template.blood`, then tokenized with `tokenizer.blood`; supports
  `enable_thinking`, `reasoning_effort`, `preserve_thinking`, `tools`, and
  `response_format` (`{"type":"json_object"}` or
  `{"type":"json_schema","json_schema":{"schema":...}}`) and request-level
  `grammar` GBNF (rules with `::=`, literals, character classes, repetition,
  alternation, rule references, and `#` comments; a `root` rule is required).
  Constrained requests
  apply a grammar bitmask to the screened Q6_K head for greedy requests and
  mask disallowed tokens in full-head logits for sampled or penalized
  requests; forced single-token states skip the head, forced `json_schema`
  output is applied after `</think>` when thinking is open, and DFlash2
  speculation is disabled for constrained slots; the tokenizer vocabulary CSR is
  built once and reused across requests. Supported schema keywords are `type`,
  `properties`, `required`, `additionalProperties`, `items`, `minItems`,
  `maxItems`, and `enum` (plus harmless annotations); unsupported constraint
  keywords such as `anyOf` return `400` rather than being silently ignored. The
  GBNF parser/follower is pure Blood, adapted from `blama` (MIT). With
  `tools` (`tool_choice: "none"` hides the tools; `auto`/`required` and named
  function objects are accepted), generated `<tool_call>` blocks become OpenAI
  `tool_calls` with `finish_reason: "tool_calls"`, in JSON responses and as SSE deltas with
  `stream: true`. Streaming tool requests stay real-time: reasoning/content
  deltas stream as produced while a `<tool_call>` marker is held back and
  parsed into a complete `tool_calls` delta at finish)
- `POST /v1/messages` (Anthropic Messages API compatibility: translates
  `system`, `messages`, text/tool_use/tool_result/thinking blocks, `tools`
  with `input_schema`, `thinking`/`output_config.effort`,
  `output_config.format` JSON schema/json object, and
  `stop_sequences` into the same Qwen4 request path; responds with Anthropic
  `message` content blocks (`thinking` with an empty `signature`, `text`,
  `tool_use`) and `stop_reason` (`end_turn`, `max_tokens`, `tool_use`, or
  `stop_sequence` with the matched `stop_sequence`). `stream: true` emits the
  Anthropic SSE event sequence `message_start`, `content_block_start/delta/stop`,
  `message_delta`, `message_stop` as tokens are produced (thinking and text
  deltas stream incrementally with stop-sequence/UTF-8 holdback; `<tool_call>`
  markers are held back and parsed into `tool_use` blocks at finish, so tool
  calls stream as complete blocks like the OpenAI tool path).
  Errors on `/v1/messages*` use the Anthropic envelope
  `{"type":"error","error":{"type":"invalid_request_error|permission_error|overloaded_error|api_error|not_found_error","message":...}}`)
- `POST /v1/messages/count_tokens` (`{"messages":...}` →
  `{"input_tokens":N}`, using the same rendered prompt and tokenizer)
- access and CORS checks (before every endpoint): loopback `Host`, loopback
  `Origin`, exact `Content-Type: application/json` on POSTs, loopback CORS
  reflection, and `OPTIONS` preflight. The exact rules are canonical in
  [`docs/server-api.md`](../docs/server-api.md#loopback-and-cors-policy)
- graceful shutdown: `SIGINT`/`SIGTERM` stops accepting, rejects queued
  requests with 503/SSE error, drains active streams for up to 5 s then aborts
  them with a clean final response, frees GPU/host resources, removes stale
  prompt-cache `.tmp` files, and exits 0; see
  [`docs/server-api.md`](../docs/server-api.md#graceful-shutdown-and-model-unload-linux-rocm)
- request fields: `max_tokens`/`n_predict`, `temperature`, `top_k`, `top_p`,
  `min_p`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`,
  `repeat_last_n`/`penalty_last_n`, `seed`, `stop` (string or list), `ignore_eos`, `cache_prompt` (default `true`; `false` bypasses prompt-cache reuse and skips snapshot capture for the request), `stream` (SSE:
  chunks are sent as tokens are produced, with a small holdback so stop
  sequences and split UTF-8 codepoints are never streamed ahead of the
  final decision)
- generation: full-head logits + llama.cpp-compatible sampler
  (`sampler_llama.blood`) for non-greedy requests; unconstrained greedy
  requests use the screened Q6_K head (and DFlash2 speculative passes when a
  drafter GGUF is given); constrained greedy requests also use the screened
  head with a grammar bitmask, and constrained sampled/penalized requests use
  the full head with grammar masking; context up to 32,768 tokens; prompt embeddings use the GPU Q8_0
  token table in both drafter and no-drafter modes; generated bytes are
  detokenized in Blood (`tokenizer.blood`). Prefill scratch buffers are reused
  across requests. The GPU state left by a request (recurrent state, KV cache,
  PLE history, DFlash ring) is reused when the next prompt starts with the
  previous token sequence: prefill resumes after the cached prefix (multi-turn
  chat or continued prompt), saving the repeated prompt pass. Non-streaming
  responses and the streaming final SSE chunk include `usage` and `timings`
  (`cache_n`, `prompt_n`, `prompt_ms`, `predicted_n`, `predicted_ms`,
  `predicted_per_second`) matching the Gufo/llama.cpp completion timing
  fields. `/v1/chat/completions` defaults `add_generation_prompt` to `true`,
  honors `chat_template_kwargs` and `reasoning_effort` aliases
  (`medium` -> `high`, `none` -> `off`), splits `<think>...</think>` into
  `reasoning_content` and `content` (streaming and non-streaming), treats
  negative `max_tokens`/`n_predict` as context-bounded unlimited generation,
  and aborts active SSE streams on client disconnect.

### `/props`, `/slots`, and `/tokenize` examples

```sh
curl -s http://127.0.0.1:8000/props
# {"default_generation_settings":{"n_ctx":32768,...},"total_slots":8,
#  "model_path":"qwen4","role":"model","modalities":{"vision":false,...},
#  "chat_template":"...","chat_template_caps":{"reasoning_effort_levels":["low","high","xhigh"]},...}

curl -s http://127.0.0.1:8000/slots
# [] when idle; active slots report id, state (processing/queued),
# is_processing, n_ctx, n_past, n_prompt_tokens, n_decoded, cache_n, stream,
# anthropic, and request_id when supplied

curl -s -X POST http://127.0.0.1:8000/tokenize \
  -H 'Content-Type: application/json' \
  -d '{"content":"Hello world"}'
# {"tokens":[...]}
```

Linux `/tokenize` accepts `{"content":...}` and returns `{"tokens":[...]}`.
Missing, non-string, or malformed content is treated as empty text and returns
`{"tokens":[]}`; a tokenizer failure returns `400` with the standard error
envelope. Mac `/tokenize` additionally accepts `add_special` and
`parse_special` booleans (both default `true`) and returns structured `400`
errors for malformed JSON, missing content, or non-string content.

### Error shapes

OpenAI/completion errors use
`{"error":{"message":"...","type":"invalid_request_error"}}`:

```json
{"error":{"message":"Content-Type must be application/json","type":"invalid_request_error"}}
```

Common statuses are `400` (malformed JSON/request or tokenization), `403`
(non-loopback `Host` or `Origin`), `404` (unknown path), `405` (wrong method with `Allow`), `415` (wrong media type), `500` (prefill
mismatch), and `503` (all slots busy or out of memory). Errors on `/v1/messages*` use the Anthropic envelope:

```json
{"type":"error","error":{"type":"invalid_request_error","message":"invalid Anthropic request"}}
```

### Anthropic `/v1/messages` examples

```sh
# Text response
curl -s -X POST http://127.0.0.1:8000/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","max_tokens":32,"messages":[{"role":"user","content":"Say hello"}]}'
# {"id":"msg_1","type":"message","role":"assistant","model":"qwen4",
#  "content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn",
#  "stop_sequence":null,"usage":{"input_tokens":...,"output_tokens":...}}

# Tool use
curl -s -X POST http://127.0.0.1:8000/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","max_tokens":64,"messages":[{"role":"user","content":"Weather in Paris?"}],"tools":[{"name":"weather","description":"Get weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]}'
# content includes {"type":"tool_use","id":"toolu_0","name":"weather","input":{"city":"Paris"}}
# stop_reason is "tool_use"

# Streaming (SSE events: message_start, content_block_start/delta/stop,
# message_delta, message_stop)
curl -N -s -X POST http://127.0.0.1:8000/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"Count to three"}]}'

# Token counting
curl -s -X POST http://127.0.0.1:8000/v1/messages/count_tokens \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Hello"}]}'
# {"input_tokens":...}
```

Verified 2026-12-26 on Qwen4-35B-A3B UD-Q4_K_XL: `GET /health`,
`GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`
(plain and `stream: true` SSE), and invalid-JSON rejection all worked.
For prompt `The capital of France is` with `max_tokens=8, temperature=0`, the
server returned ` Paris. The capital of France is not`, and its greedy token
IDs (`11751 13 561 6511 314 9338 369 524`) are identical to `dflash-gen` on
the same prompt. With a 385-token prompt (`s300`), both plain and DFlash2
servers returned `qling-2-mini.md) |`, identical to `dflash-gen` on the same
tokens; repeated long requests reused the prefill buffer cleanly. A
`temperature=0.7, seed=42` request exercised the plain sampler path.
Streaming SSE was checked over a raw socket: ten `data:` events arrived
incrementally (~17 ms apart), and the joined deltas equalled the non-stream
text byte for byte (` Paris. The capital of France is not`). With `stop: "."`
on the same stream, the holdback delivered the trimmed ` Paris` and stopped
without emitting the stop byte. The server's DFlash2 width policy was
ported from `dflash-gen` on 2026-12-26 (previously it used the old naive
`19 + 1.9*w` cost heuristic): on the 1,230-token `code` prompt, 128 greedy
tokens improved from 86.5 to ~95 tok/s total including prompt prefill
(~115 -> ~128 decode-only tok/s), with identical output text across
sequential short and long requests and across graph capture/replay. The
server's DFlash2 loop also ports `dflash-gen`'s prompt-lookup copy
verification (adaptive width 16 -> 32 -> 64 rows, copy trust resume). Verified
greedy output parity against the plain HTTP server on `docs` and `edit`
(128 tokens each: identical SHA-256 prefixes `adc97cc053` / `f4192b4396`) and
no kernel errors. On a warmed, quiet GPU (two order-reversed server rounds,
128 greedy tokens), DFlash2 copy predicted 224.9-229.3 vs 57.1-57.4 tok/s on
`docs` and 365.5-367.1 vs 58.6 tok/s on `edit`; total wall was 1.26-1.38 vs
2.76-3.40 s on `docs` and 0.74-0.75 vs 2.56 s on `edit`. Earlier heavy-load
figures (65.2 vs 43.6 and 105.0 vs 48.8 tok/s) were clock-limited. No GPU
kernel errors or resets occurred. Note: the loaded weights use ~22.4 GiB GTT,
and with DFlash2 the token table plus snapshots push it higher, so running
alongside another large GPU model under `gpu-mem-guard.py --min-gib 8` needs
the other model unloaded first.

Multi-user long context: `batch-spec-gen` and `batch-dflash-gen` now run
prompts beyond 2,048 tokens (up to the 32,768 cache) by falling back per
session to the sparse `attn_prepare`/`index_fused`/`attn_rows` attention path
once a session crosses 2,048, while keeping shared batched projections/MoE.
Verified 2026-12-26 on `long.i32` prefix `n=2200, b=2, k=16, depth=2`:
`batch-spec-gen` 31/32 and `batch-dflash-gen` (adaptive widths) 31/32
teacher-forced agreement, 105.7 / 131.6 aggregate tok/s, 0 kernel events.

Multi-slot HTTP server (2026-12-27): `serve` now runs `host/serve_multi.blood`,
holding up to 4 independent request slots, each with its own KV/GDN/PLE
state, token sequence, sampler RNG, streaming buffer and prompt cache. One
decode tick runs `decode_layers_batch` over all active slots, so the
weight-heavy projections, routed/shared MoE and head run once for up to four
streams; a fifth concurrent completion gets HTTP 503. A request that starts
alone with `temperature=0` and a drafter uses DFlash2 solo (with the calibrated
width policy, prompt-lookup copies and pre-warmed per-slot HIP graphs). When
2-4 active slots are all greedy with DFlash2 available, one shared batched
DFlash2 pass runs per tick: `D2.propose_batch` drafts up to 7 tokens per slot,
`choose_dflash_widths` selects each slot's verify width from its confidences
and per-slot acceptance calibration (Gufo's `ChooseDflash2BatchWidths` policy),
and `decode_layers_batch_spec_var` verifies all slots together with per-slot
rollback and feature injection. Mixed greedy/sampled traffic (or penalized
greedy) falls back to batched plain decode. Prompt prefills are still
synchronous at accept time (they pause active slots during the new prompt's
pass), and each slot keeps its own prefix cache and DFlash2 ring. Verified on
Qwen4-35B-A3B: baseline and 4-concurrent runs (`code`, `s300`, `readme`,
`docs`, greedy 4 tokens) produced byte-identical text per prompt (hashes
`602fdb9b91`, `19ce7abb69`, `a57175adb8`, `f8781bf5ea`); concurrent streaming,
a short request finishing while a longer batch-DFlash slot survives, mixed
greedy/sampled fallback, and repeated cached DFlash prompts all matched their
sequential baselines; 2 concurrent greedy prompts (`code`/`s300`, 16 tokens)
matched hashes `ad225d0c61` / `26b61058eb`; and 4 concurrent short 128-token
streams matched single-stream hash `6cf661e8ff` with 163 tok/s aggregate vs
84.5 tok/s single-stream (1.93x). Prompt cache reuse on an extended prompt
still matched fresh output (`cache_n=10, prompt_n=3` vs fresh `prompt_n=13`).

Sampling penalties (2026-12-27): `/v1/completions` and
`/v1/chat/completions` now apply llama.cpp-style penalties to the host logits
over the last `repeat_last_n` (`penalty_last_n` fallback, default 64) tokens:
repeat penalty divides positive logits / multiplies non-positive ones, then
subtracts `count * frequency_penalty + presence_penalty` per unique token.
`repeat_last_n=0` disables them; defaults (`1.0, 0, 0`) are unchanged. Greedy
requests with active penalties use the full-head batched path (DFlash2
verification is bypassed) so the penalized argmax is exact. Verified live on
`The capital of France is` (16 greedy tokens): default hash `ebc9dfb69d`;
`repeat_penalty=5` changed to `8a10189f89`, `presence_penalty=1.5` and
`frequency_penalty=1.0` to `98e9ad8ca2`; `repeat_penalty=5, repeat_last_n=0`
and explicit defaults matched the baseline. No kernel events.

Adaptive batched DFlash2 (2026-12-27): the concurrent batch path now uses
depth 7 proposals with per-slot calibration and Gufo's
`choose_dflash_widths` policy instead of fixed depth 3. Same-window A/B on
4 concurrent 128-token streams: fixed depth 3 2.58 s / 198.5 tok/s aggregate
vs adaptive 2.22 s / 231.0 tok/s (+16.4%), identical output hash
`6cf661e8ff`; 16-token concurrent `code`/`s300` matched `ad225d0c61` /
`26b61058eb`, and no kernel events occurred.

Batched prompt lookup in the multi-slot server (2026-12-27): concurrent greedy
DFlash2 slots also use llama.cpp-style prompt lookup (`COPY_LONG_MIN = 24`,
per-slot trust EMA `0.7/0.3` gating resume). Copy slots reuse copied drafts
and widths, skip DFlash confidence calibration, and skip `D2.propose_batch`
when all slots copy. Verified with concurrent `docs`/`edit` 128-token requests
(hashes `adc97cc053`/`f4192b4396`, matching the single-slot copy server) and a
short greedy check; no kernel events.

8-slot server with shared wide snapshots (2026-12-27): raised `MSLOTS` from 4
to 8 and cut per-slot state memory. Each slot allocates only single-segment
rollback snapshots (~0.89 GiB/slot); the multi-segment snapshots used by solo
DFlash 64-row copy passes live in one shared per-layer pool (~1.2 GiB total)
that a solo `df_mode` slot borrows via a temporary `LState` view, while batched
slots use their own single-segment snapshots. The server starts in ~33.5 GiB
GTT with 8 slots. Verified on Qwen4-35B-A3B + DFlash2: `users4` streaming
128-token prompts reached 230.3-251.8 tok/s aggregate; `users8` (prompt
lengths 1024-16s) reached **325.8 tok/s** in a clean window (295.3 tok/s under
CPU load 17.6), against Gufo's baseline median 313.6; 8 concurrent `docs` and
`edit` streams reached 476.6 and 485.5 tok/s. Single-slot copy hashes
`adc97cc053` / `f4192b4396` and all 8 concurrent outputs matched their
single-stream baselines byte-for-byte; no kernel errors or resets.

Greedy penalty speculation (2026-12-27): `full_logits` now covers any request
with penalties even at `temperature=0` (previously penalized greedy fell back
to plain decode). Solo penalized greedy (`repeat_penalty=1.3,
presence_penalty=0.2, frequency_penalty=0.1`, 32 tokens) matched plain output
exactly and ran 60.5 vs 52.8 tok/s in one comparison; a concurrent two-slot
penalized greedy batch also matched plain output byte-for-byte on both slots
(timings were load-sensitive; no speed claim).

Nonblocking request reads (2026-12-29): accepted sockets stay nonblocking and
register in the server poller until a whole request arrives, with
`SR_MAX_HEAD`/`SR_MAX_BODY` limits, the 5 s read deadline, and at most 64
pending connections; complete requests switch to blocking mode and are queued
on slots as before. A silent or trickling client therefore cannot stall
decoding slots while its request is incomplete. The incremental parser and
oversized/missing-Host rejection helpers are covered by host VM tests; the
live Strix socket run still needs verification on the Linux box.

Client disconnect cleanup (2026-12-27): the main loop checks active client
sockets non-blockingly (`m_peer_closed`) before each decode tick and marks a
slot dead on EOF, so abandoned non-streaming or buffered-streaming requests
stop decoding and release their slot instead of running to `max_tokens` (or
context limit). Verified live on the 8-slot server: with 8 non-streaming
`max_tokens=32767` requests active, closing one socket freed its slot within a
tick; a ninth request then returned `200 OK` in 0.08 s instead of `503 busy`.

Batched sampled DFlash2 verification (2026-12-27): an all-sampled active batch
now runs the same exact sampled verification over the batched verify pass:
full-head logits for the batch are copied per slot (w <= 8 rows) into the
shared host logits buffer, penalties are applied per verify row, and each
draft row is compared to the target sample. Verified with two concurrent
seeded requests (`temperature=0.7, top_k=40, top_p=0.95`, 64 tokens each):
both contents and finish reasons matched a concurrent plain-decode server
byte-for-byte; wall time 1.57 s vs 2.01 s (1.28x).

Sampled DFlash2 verification (2026-12-27): solo sampled requests now use
speculation too. On three seeded prompts (`temperature=0.7, top_k=40,
top_p=0.95`) the drafter server produced byte-identical content, finish reasons
and usage to a no-drafter server for all three: `rivers` 65.4 vs 51.5 tok/s
(1.27x), `capital` 117.1 vs 53.8 (2.18x, stopped at 16 tokens), `code` 135.3
vs 53.0 (2.55x); a seeded SSE stream matched every content delta (only timings
differ), a `repeat_penalty/presence/frequency` prompt and a default
`temperature=1.0` prompt also matched plain outputs exactly. Verification uses
one RNG draw per emitted token, so seeded sequences equal plain decode.

Tool-call responses and short follow-up cache reuse (2026-12-27): the server
detokenizer keeps the `<tool_call>` / `</tool_call>` special tokens instead of
skipping them, and parses template tool-call blocks into OpenAI `tool_calls`
(`arguments` as a JSON object string, numeric/object/boolean parameter values
encoded as JSON, malformed blocks left as content) in both non-streaming and
`stream: true` responses. A cached chat conversation followed by a 16-token
suffix now resumes from the cached state (`cache_n` 32, `prompt_n` 16) instead
of re-prefilling the whole conversation. Verified live on Qwen4-35B-A3B +
DFlash2: `weather` tool call returned `call_0` with
`{"city":"Paris"}` and `finish_reason: "tool_calls"` (JSON and SSE); second
follow-up prompt `Say hello`/`Now say goodbye` returned `Bye!` after 64.5 ms
with `cache_n: 32`.

Cache-aware slot selection (2026-12-27): when multiple slots are free, the
multi-slot server picks the free slot whose cached sequence has the longest
matching prefix (`sr_cache_prefix`), rather than the first free slot. This keeps
multi-turn prompt-cache hits after concurrent requests move conversations
between slots. Verified with two concurrent chat conversations: follow-up turn
reused 31 cached tokens (`prompt_n=19`) and matched the fresh uncached output
hash `81748c389a` (`cache_n=0`, `prompt_n=50`).

Cross-slot donor prompt reuse (2026-12-29): when a new prompt extends the
cached prompt of another slot (the donor may still be decoding), the server
copies the donor's prompt snapshot — recurrent state, full-attention
KV/ring/block buffers, and the saved prompt logits for exact matches — into
the free slot and prefills only the suffix. Only the cached prefix rows and
complete indexer blocks are copied (`m_prefix_copy_bytes`), not the full 32K
KV/ring buffers. This avoids re-prefilling a shared prompt when a second
request arrives while the first slot is active. Verified live on
Qwen4-35B-A3B (`test_shared_prefix_donor_reuse`): the extending prompt
reported `cache_n > 100` with `prompt_n < prompt_tokens`, an exact prompt
match reported `prompt_n: 0` with `cache_n == prompt_tokens`, and the server
remained healthy afterward. A same-prompt cold-vs-warm check on a 290-token
prompt matched greedy text for 8 generated tokens (`cache_prompt: false`
cold: `cache_n=0`, `prompt_n=290`; donor warm: `cache_n=289`, `prompt_n=1`).
Longer generations can differ in token count because the suffix decode path
and full-prefill path differ by kernel rounding, so reuse is not guaranteed
bitwise identical for near-tie greedy choices.

To persist pinned prefixes across restarts, set
`VEIN_PROMPT_CACHE_DIR=<dir>` when starting the Linux server. Snapshots live
under a per-model subdirectory (`<dir>/m<hash>` keyed by model id, shard paths,
and shard sizes) so one cache directory can serve several models safely. A
successful `pin_prefix` warmup writes the prompt snapshot, KV/ring prefix rows,
and logits to a file keyed by the prompt-token hash; later requests scan that directory and
load the longest matching prefix instead of re-prefilling it. Saves write a
`.tmp` file and rename it into place, then prune oldest `.bin` snapshots so the
directory stays under `VEIN_PROMPT_CACHE_MAX_MB` (default 512; `0` disables disk
saves); successful loads touch the file so pruning keeps recently used
snapshots, and stale `.tmp` files older than an hour are removed. Each file ends
with an FNV-1a checksum trailer; corrupt or mismatched
files are removed and the request falls back to normal prefill. Verified live on
Qwen4-35B-A3B Q4_K_XL + DFlash2 (4-slot build): a 286-token pinned prompt wrote
a 74.7 MB cache file, a fresh server loaded it for a 287-token extension
(`cache_n=286`, `prompt_n=1`, 30.7 ms prefill vs 250.6 ms cold), and exact-prompt
reuse skipped prefill (`prompt_n=0`, 12.1 ms). Overwriting the file with garbage
fell back to cold prefill without failing the request.

To keep a shared prefix available across many requests, warm it with
`"pin_prefix": true` and `max_tokens: 1`. The serving slot keeps its prompt
snapshot and is excluded from request assignment; prompts that extend it copy
the pinned state and prefill only their suffix. For a chat system prompt, send
a system-only warmup with `add_generation_prompt: false`; agent requests with
the same system message and thinking settings then share it. Unpin with
`POST /slots/unpin` (`{}` or `{"id": N}`). See `docs/server-api.md` for the
ring-size and busy-slot limits. Cache-enabled chat requests also capture two
host-memory boundaries (aligned down to four tokens): the leading system
prefix and the prefix through the first user message. Later requests with the
same system prompt or the same first user turn reuse that prefix without an
explicit pinned warmup; the suffix runs through prefill when long enough or the
decode path when short. Verified live on a 1-slot Qwen4-35B-A3B server without
DFlash: a 465-token system+first-user request reported `cache_n=0`,
`prompt_n=465`; a request adding a second user turn reported `cache_n=460`,
`prompt_n=14`; the exact system+first-user prompt with
`add_generation_prompt: false` reported `cache_n=460`, `prompt_n=1`; and a
different first user message sharing the system prompt reported `cache_n=220`,
`prompt_n=15`. Set `"cache_prefix_messages": N` to capture a snapshot after
another leading message boundary (for example a shared multi-turn history)
instead of the automatic first-user boundary; `N` must be positive and no
larger than the message count, and requires `cache_prompt`. Verified live on
a 1-slot Qwen4-35B-A3B server: a 365-token four-message conversation with
`cache_prefix_messages: 3` captured a boundary used by an extension request
(`cache_n=348`, `prompt_n=26`); invalid values returned `400`. For prefixes that end inside a message or for
completion prompts, `"cache_prefix_tokens": N` captures the rendered prompt
prefix at token `N` (rounded down to four tokens, leaving at least one uncached
token); `/tokenize` can count a completion prefix. It requires `cache_prompt`,
cannot be combined with `cache_prefix_messages`, and invalid values return
`400`. Each request captures one selected boundary. Verified live on a
1-slot Qwen4-35B-A3B server: a 246-token completion with a 243-token shared
prefix captured a boundary used by an extension (`cache_n=240`, `prompt_n=6`).

Shared-prefix benchmark (2026-12-29): `tools/shared_prefix_bench.py` has a
`cold` baseline mode using the same prompts with `cache_prompt: false` and no
warmup, plus `seq` and `conc` modes that warm a pinned system prompt. It
rejects a run unless `cold` requests report `cache_n=0` and
`prompt_n == prompt_tokens`, and `seq`/`conc` requests report
`cache_n == prefix_n` with a strictly smaller `prompt_n`. Warm modes unpin the
slot they created before exiting, so repeated benchmark runs leave the server
clean. On Qwen4-35B-A3B
Q4_K_XL + DFlash2 (Strix Halo gfx1151, 4-slot build, guard paused) with a
583-token pinned prefix and three agents, `cold` evaluated 603-605 prompt
tokens while `seq` and `conc` evaluated 20-22 suffix tokens with `cache_n=583`
every time. In one same-marker run aggregate decode was 35 tok/s cold
(the first cold request includes warm-up), 84 tok/s sequential, and 105 tok/s
concurrent; wall time was 2.41 s cold vs 1.09 s sequential and 0.86 s
concurrent. Run-to-run variance is still significant, so use the JSON fields
as measurements, not a fixed claim.

Sustained-load serving benchmark (client only):
`tools/serving_load_bench.py` keeps C requests in flight against a running
`serve` instance and issues a new one as each finishes, from a seeded mix of
short and long prompts and answer lengths. It reports steady-window
throughput (full occupancy only, opening once every one of the first C
requests has a first token so the initial prefill burst is excluded),
aggregate throughput including the drain, the drain tail, TTFT and
decode-pass gap percentiles, and it splits decode gaps that overlap another
request client-side prefill window from all other gaps. Tokens come from
the streamed `usage.completion_tokens` because deltas and tokens differ,
with a delta-count fallback that is named in the output. Errors, truncated
streams and timeouts stay in the totals, and any such request makes the
tool say the figures are not comparable and exit 1, as does a run whose
`timings` report a reused prompt prefix (`cache_n > 0`) or fewer evaluated
prompt tokens than sent. It needs no GPU and no model: the fake-server
tests in `tools/test_serving_load_bench.py` run in `just check`.
Definitions, the client-view limits, and the exact commands for the real
GPU run are in
[`docs/serving-bench.md`](../docs/serving-bench.md). Measured gfx1151 results are in the same file.

Blood GPU MoE FFN prefill (2026-12-27): setting `VEIN_BLOOD_FFN_DIR=<dir>`
(or placing the kernels in `kernels/` beside the binary) routes the MoE expert FFN (`gk_moe_gated` / `gk_moe_down`) through Blood-written
gfx1151 WMMA `.hsaco` kernels instead of Gufo's `RoutedGatedF16Gemm` /
`RoutedF16Gemm` (built by `blood_gpu/build_pure.sh`):
- `q4kf16_moe_gate_up_swiglu_h.hsaco` — Q4_K gate+up+SwiGLU, inline
  `rows_token` gather and `rows_slot` scatter;
- `q5kf16_moe_gate_up_swiglu_h.hsaco` — Q5_K gate+up+SwiGLU (optional; Q5_K
  gate layers fall back to Gufo when absent);
- `q5kf16_moe_wmma_h.hsaco` / `q6kf16_moe_wmma_h.hsaco` — Q5_K / Q6_K down
  with `rows_slot` read/write scatter.
With all four present, all 40 Qwen4 layers run on Blood (24 Q4_K + 16 Q5_K
gate layers; 16 Q5_K + 24 Q6_K down). The launcher validates each `.hsaco`
kernarg ABI before loading and falls back to Gufo with a warning if the
directory holds an incompatible older build. `VEIN_BLOOD_FFN_PROFILE=1` prints
optional per-stage HIP-event times on stderr.

In-place expert-order panel variant (2026-12-27): when `q4kf16_moe_gate_up_panel_h.hsaco`,
`q5kf16_moe_gate_up_panel_h.hsaco`, `q5kf16_moe_panel_h.hsaco` and
`q6kf16_moe_panel_h.hsaco` are also present, the launcher uses the same
arithmetic in Gufo's in-place panel layout: paired gate + up + SwiGLU writes
64-column panels into compact bucket rows, and Q5_K/Q6_K down reads those
panels directly (no `rows_in` map) before scattering F16 output to slots.
Outputs are bit-identical to the slot-mapped path (pre-lane-remap `model
resident N=4096` logits hash `12908493355752779822`, now
`15196733038750128831`; `moe_group_bench OLD panelab SHARD 4096 20 NEW`
reports `bad=0` over 67M outputs for every gate/down weight combination,
uniform and skewed routing). Interleaved kernel A/B (`panelab`) shows the
panel gate ~1-2% faster and panel down ~0.5-1% faster at uniform 4096-token
routing (larger apparent gains under skew were within contention noise), with
lower VGPR (gate 172/178 vs 179/185; down 161/166 vs 162/167) and no spills.
Per-j `sched.barrier` removal and scalar-base 32-bit weight offsets were also
tried; both were bit-identical but timing-neutral, so only the panel path is
kept.

Verified (UD-Q4_K_XL, `tokens4k.i32`): `decode-gen N=1024 K=16` produced
identical 16/16 tokens; `decode-check N=1024` top1 6507 with mean KL 0.0236
(Gufo baseline 0.0146; Gufo's own int8 budget 0.037); `dflash-gen` 32-token
runs on `code`/`readme`/`docs`/`edit` produced identical tokens to the Gufo
baseline (only `s300` differs at a near-tie where Gufo's own prefill and decode
already disagree: baseline `decode-gen` 14/16 vs Blood 15/16 prefill
agreement). Resident prefill: N=1024 317-323 ms vs Gufo 322-332 ms (~1-2%
faster); N=4096 1094-1147 ms vs Gufo 1089-1135 ms (parity within noise).
A warmed 6-round interleaved N=4096 re-measurement (reps=5) had baseline
median 1164.1 ms vs Blood median 1105.4 ms (~5.3% faster), top1 321 in both;
last-sample hashes were `1048292927492939066` and
`12908493355752779822` (pre-lane-remap). Per-stage profile at N=4096
(2026-12-27, pre-lane-remap): gate 4.32 ms/call vs Gufo 4.51 (faster), Q5_K
down 3.17 vs 2.62 (slower), Q6_K down 3.37 vs 3.40 (parity).

MoE down lane remap (2026-12-28): Q5_K/Q6_K down now uses Gufo's
`f_c = half_id ^ (sub_lane & 1)` mapping and Q6_K zero-bias FMA, matching Gufo
`RoutedDownF16Kernel` bit-for-bit on real weights/routing at 4096 tokens
(67,108,864 outputs each, uniform+skew). Full-model checks on `long.i32`:
top1 matched Gufo baseline at N=1024 (748) and N=4096 (321);
`decode-gen N=1024 K=16` produced identical 16 token IDs (Blood 16/16
teacher-forced agreement, baseline 15/16). Current N=4096 last-sample hash is
`17511036006614925126` (full logits `15196733038750128831`).

Interleaved chunked prefill (2026-12-27): `/v1/chat/completions` requests are
now queued into a per-slot prefill state instead of holding the accept loop
until prefill finishes. Each main-loop tick advances one prefilling slot before
the decode tick (round-robin across prefilling slots): a long prompt advances
one 4096-token prefill pass per tick, while a short cached suffix (`<= 96`
tokens) runs its decode segments in one tick. Active slots therefore continue
decoding between prefill passes. Allocation failures during prefill still
return 503, and a disconnected prefilling client releases its slot. Verified
live on Qwen4-35B-A3B (built with 2 slots to fit concurrent GPU memory): a
15,001-token prompt took 5.72 s while an active streaming short request's worst
token gap was 1.80 s (instead of one ~5 s prefill stall), output matched the
baseline byte-for-byte; with a fresh long prompt (5.52 s) a short request
queued behind it got its first token in 2.69 s and matched the baseline.

Prompt-boundary recurrent snapshots (2026-12-27): each slot saves its GatedDeltaNet
`state`/`conv` and PLE history, plus raw prompt-end logits, when prefill
finishes (about 66 MB of state plus 1 MB logits per slot). A request whose
prompt starts with a saved prompt restores the snapshot: an identical prompt
skips prefill entirely and samples from the saved logits; a prompt with a new
suffix prefills only that suffix from the prompt boundary. Full-sequence cache
matching still takes precedence for normal conversation follow-ups, and DFlash2
session positions truncate with the snapshot. Verified live on Qwen4-35B-A3B +
DFlash2 (2 slots): a 1,501-token prompt plus 2-token suffix reused `cache_n:
1501, prompt_n: 2` (25.7 ms prefill vs 727.2 ms fresh, output identical);
exact regeneration reused `cache_n: 1503, prompt_n: 0` (2.2 ms vs 553.0 ms
fresh, output identical).

Packed concurrent prompt prefill (2026-12-27): `/v1/completions` and
`/v1/chat/completions` requests are parsed into pending slots instead of
prefilling inline in the connection handler. When completion requests arrive together
on an idle server, `run_serve_multi` waits up to 10 ms to collect the burst,
then packs fresh prompts of 96..4096 tokens into shared `prefill_packed`
passes (up to 4096 total tokens per pass) so weight-heavy projections run
once across requests; cached-prefix, short (<96), and >4096 prompts keep the
per-request prefill/decode path. Packed prefill captures DFlash2 features per
prompt through a new `d2_feats` argument on `prefill_packed` / `run_block_packed`,
and injects them into each slot's drafter session; streaming headers are sent
at admission time. Verified same outputs as the previous 8-slot server on
8x385-token (`s300`) and mixed `readme/code/edit` bursts (all output hashes
identical), plain and DFlash modes, concurrent SSE, cached multi-turn reuse
(`cache_n=44`), long cached resume, 15,977-token prompt, and a packed group
containing a >2048-token sparse-attention prompt (hash `0c5bec73694f` matches
solo prefill). Same-window wall times for 8 concurrent 16-token greedy
requests: 8x385 tokens **1.64 s** packed vs 1.97 s previous server vs 2.66 s
Gufo server; mixed burst **2.57 s** vs 3.29 s previous vs 3.24 s Gufo.

Served burst against Gufo 0.45 DFlash2 (2026-12-27): eight concurrent 385-token
`s300` completions requesting 128 greedy tokens each finished in 3.88-4.70 s
on Vein's 8-slot server (packed prefill + batched DFlash2; prompt ~1.2 s,
decode ~2.5 s per request) versus 7.09-8.76 s on Gufo's DFlash2 server for the
same raw `/v1/completions` requests (1.5-1.9x wall-time speedup). Hash diffs
between engines are the existing near-tie splits; see DECODE_PLAN.md for
details and the dense/loop-unroll kernel experiments that were measured and
not kept.

Blood dense prefill path (`VEIN_BLOOD_DENSE_DIR`, or `kernels/` beside the
binary): optional `gufo_host/blood_dense.hip.cpp` launcher loads `q8f16reg_wmma.hsaco`
(`k_q8f16reg_wmma_kernel`, kernarg ABI 36 B contiguous or 40 B with row
stride) from the directory and can route `gk_dense_f16` calls with `k % 64 == 0`
and either contiguous or padded F16 rows through it, falling back to Gufo's
`DenseF16Gemm` otherwise (and validating the kernarg size before launch).
`shim.cpp` only asks for it on the padded `mix_out` path from 1,024 tokens, or
with `VEIN_BLOOD_DENSEF16=1`; on the unpadded Qwen4 shapes it spends 0.80-0.99
of Gufo's time (table in "Blood or Gufo per call"). The
40-byte ABI supports the padded `ssm_out` stride (`k + 32` for batch >= 1024)
so the dominant Qwen4 dense projection also runs in pure Blood. Full-model checks with Qwen4-35B-A3B UD-Q4_K_XL: `decode-check N=1024`
identical top1 43771 and mean KL 0.001842; `decode-gen N=1024 K=16` identical
generated tokens; `model resident N=1024` identical logits hash
`15180568559663681135` and 322.2/327.5 -> 319.1/321.5 ms (~1-2% faster);
`packed-prefill N=1024 B=4` 1205.1/1213.2 -> 1186.6/1183.1 ms (~1.6-2.5%
faster); served 8x385-token burst prompt phase 1010-1024 -> 977-987 ms
(~3.5% faster, wall within run noise), identical output hash
`852dd0f382b9`. No GPU kernel errors or resets. The Blood kernel itself
(220 VGPR, 98 SGPR, 32 KiB LDS, 0 spills) matches/beats Gufo's dense GEMM on
most Qwen4 shapes; see `blood_gpu/README.md` and `native/dense_regw_bench.cpp`.


### Blood or Gufo per call

`shim.cpp` uses a Blood kernel only where it is at least as fast as Gufo's. Blood
time relative to Gufo through the same `gk_*` entry points, on a Radeon 8060S
with synthetic Qwen4-shaped inputs (2027-01-01, medians of 16 interleaved
rounds, A/A control within 0.3%; above 1 means Blood is faster):

| Call | 128 tokens | 1,024 | 4,096 | Default |
|---|---:|---:|---:|---|
| `gk_hc_mix_to`, F16 output | 0.72 | 0.67 | 0.64 | Gufo (`VEIN_BLOOD_HCMIX=1` for Blood) |
| `gk_hc_mix_to`, F16 + Q8 output | 0.66 | 0.56 | 0.57 | Gufo (same switch) |
| `gk_hc_down` | 0.49 | 1.03 | 0.86 | Gufo (`VEIN_BLOOD_HCDOWN=1` for Blood) |
| `gk_small_f16`, router 257x2048 | 0.76 | 1.11 | 1.05 | Blood from 1,024 tokens |
| `gk_small_f16`, `ssm_ab` 64x2048 | 0.73 | 1.24 | 1.28 | Blood from 1,024 tokens |
| `gk_dense_q8`, 512x2048 (`sh_gate`, `sh_up`) | 0.54 | 0.85 | 0.98 | Gufo (`VEIN_BLOOD_W8A8=1` for Blood) |
| `gk_dense_q8`, 2048x4096 (`mix_out`) | 1.04 | 1.01 | 0.99 | Gufo (same switch) |
| `gk_dense_q8`, 256x8192 (`attn_down`) | - | - | - | Gufo: the Blood kernel declines this shape |
| `gk_dense_f16`, 2048x512 (`sh_down`) | 0.92 | 0.94 | 0.92 | Gufo (`VEIN_BLOOD_DENSEF16=1` for Blood) |
| `gk_dense_f16`, 8192x256 (`attn_up`) | 0.99 | 0.80 | 0.93 | Gufo (same switch) |
| `gk_dense_f16`, 9216x2048 (`qkv`) | 0.97 | 0.85 | 1.01 | Gufo (same switch) |
| `gk_dense_f16`, 12288x2048 (`ssm_in`) | 0.97 | 0.88 | 0.99 | Gufo (same switch) |
| `gk_dense_f16`, 2048x4096 padded (`mix_out`) | 0.97 | 1.09 | 1.14 | Blood from 1,024 tokens |

`gk_small_f16` outputs are bit-identical either way. The others differ from
Gufo by F16 rounding in a few values per 10,000 or fewer.

`just routes-verify` (`blood_gpu/verify_routes.sh`) enforces the column above.
It times the production `gk_*` entry point against the Gufo function behind it,
24 interleaved rounds per case, and fails when the default route is slower
(median and upper quartile both under 0.97), when the two disagree by more than
1% of the peak value, when a call that should use Blood has it declined, or when
the run is too noisy to judge (A/A further than 3% from 1). It also proves it can
fail: every kernel kept off for being slower is switched back on with its opt-in
controls are caught. `just routes-verify-remote HOST` (default `fram`) copies the
tree to a fresh temp directory on that host, builds the kernels and the host
library there, and runs the same check, so the host's own checkouts and kernel
directories are never written to.

Measured on Qwen4-35B-A3B Q4_K_XL, these defaults against the Blood dense
kernels on (medians of three alternating runs each, GPU idle):

| pass | Gufo where slower | Blood everywhere |
|---|---:|---:|
| one 512-row slice (server `PREFILL_SLICE`) | 188.9 ms | 189.3 ms |
| one 1,024-row pass | 332.9 ms | 327.0 ms |
| 4,096-token prefill, whole | 1,150.4 ms | 1,156.7 ms |

The single-run spread at 4,096 tokens is 3% (1,132-1,207 ms), so only the 512-row
pass separates: every run of it with Gufo landed at 186.8-188.9 ms and every run
with Blood at 189.3-189.4 ms, a 0.2% win. The 1,024-row difference is 1.8% the
other way and the 4,096-token one is 0.5% this way, both inside the noise. The
whole model's logits hash was identical either way (`6871595141416134458`).

So the row above is a guard against a slower default, not a speedup: the calls
the switch affects are 10-20% slower on Blood at short batches, but at these
batch sizes they are a small share of the pass and both kernels are limited by
reading the weights, so the per-call gaps do not add up to a measurable whole-model
difference.

### HcMix prefill kernel (`hcmix_to`)

`VEIN_BLOOD_DENSE_DIR` can also contain `hcmix_to.hsaco` (built by
`blood_gpu/build_pure.sh`). The launcher validates the 68-byte kernarg ABI and
with `VEIN_BLOOD_HCMIX=1` routes `gk_hc_mix_to` / `gk_hc_mix` to the pure-Blood
fused four-stream gate/SiLU + F32/F16/tiled-Q8 epilogue kernel when the Gufo shape contract holds
(`n >= 96`, `hidden % 64 == 0`, `rank % 32 == 0`, non-null `up`/`low_rank`/`xn`
and at least one output). It otherwise falls back to Gufo's `HcMixF16Gemm`.
Parity against pinned Gufo on Qwen4 shapes (`hidden=2048`, `rank=256`) is
`bad=0` for F32 and F16 outputs and scale/code parity for the tiled-Q8 output.

### Small F16 projections (`f16gemm_wmma`)

`VEIN_BLOOD_DENSE_DIR` can also contain `f16gemm_wmma.hsaco` (built by
`blood_gpu/build_pure.sh`). The launcher validates the 36-byte kernarg ABI and
routes `gk_small_f16` (router [257x2048] and ssm_ab [64x2048]) to the pure-Blood F16 kernel when `k % 32 == 0` and
the batch has at least 1,024 tokens;
unsupported shapes or a missing kernel fall back to Gufo's
`UnquantizedF16Gemm`. The launch geometry and per-shape tile come from the
generated `blood_f16_dispatch.h`: 32x32 BK=1 for `m <= 64` with `n >= 128` and
`k >= 256`, 64x64 BK=2 for `m >= 65` and `n >= 1024`, 128x64 BK=2 for `m >= 65`
and `n >= 128`, and the 64x128 BK=2 default otherwise. The non-default variants
are generated packages under `blood_gpu/tuning/generated/` embedded in
`blood-host` alongside the default (`blood_gpu/build_pure.sh` also builds them
into the kernel directory); when one is absent that rule falls through to the
default. The kernel is bit-identical to Gufo on all tested shapes
(including `64x4096x2048` and `257x4096x2048`) and faster at 4,096 tokens in same-window
paired runs (router 0.236 vs 0.254 ms, ssm_ab 0.067 vs 0.089 ms on gfx1151).
paired runs (router 0.236 vs 0.254 ms, ssm_ab 0.067 vs 0.089 ms on gfx1151).

### W8A8 prefill kernel (`w8a8gemm_wmma`)

`VEIN_BLOOD_DENSE_DIR` can also contain `w8a8gemm_wmma.hsaco` (built by
`blood_gpu/build_pure.sh`). The launcher validates the 36-byte kernarg ABI and
tries the Blood W8A8 kernel for `gk_dense_q8` when:
`m >= 512`, `batch >= 96`, `k >= 64`, and `k % 32 == 0`, and keeps the
result only with `VEIN_BLOOD_W8A8=1`. The narrower `m=256` mixer-down shape
declines in the launcher and keeps Gufo's 64x128 BK=4 / tail kernels.
Timed through `gk_dense_q8`, the Blood tile is 0.54-0.98 of Gufo's time at
every size it accepts (table above), so Gufo answers by default.

The kernel consumes Gufo's tiled Q8 activation layout directly, needs no
extra quantization pass, and is bit-exact with Gufo's W8A8 GEMM
(`bad=0, max_abs=0` over 8.4M outputs on `2048x4096x4096`, 1M on
`256x4096x8192`, and 8.4M on `2048x4096x512`). Microbench with the pinned
Gufo library shows ~parity at `2048x4096x4096` and ~3-6% faster at
`2048x4096x512`. Full-model verification with Blood FFN + dense + W8A8 on
Qwen4-35B-A3B gave ~1% faster prefill at N=1024 (`315-319 ms` vs `319-320 ms`),
parity at N=4096 within clock noise, identical decode token IDs, and no kernel
errors. In-repo reference/bench:
`blood_gpu/native/run_native OUT/w8a8gemm_wmma.hsaco w8a8wmma 271 77 512`.
