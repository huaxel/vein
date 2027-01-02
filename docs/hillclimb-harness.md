# Verification and hill-climb harness design

This document specifies the two-layer system that lets an autonomous agent
optimize vein GPU kernels without ever owning the correctness oracle, the
timing measurement, or the holdout shapes. It complements
[`hillclimb-mac.md`](hillclimb-mac.md) (experiment log) and
[`roofline.md`](roofline.md) (workload geometry).

## 1. Invariant and trust boundary

The optimizing agent may only propose **kernel source or IR**. Everything that
decides whether a proposal is correct, fast, or promotable lives in a
trusted, read-only **verifier runtime** that the agent cannot write, link
against, or observe beyond its JSON verdict.

```
┌──────────────────────────── agent sandbox (untrusted) ───────────────────────────┐
│  LLM outer loop  ──writes──►  candidates/<id>/  (allowed kernel paths only)       │
│       ▲                              │                                            │
│       │ compressed Diagnostic JSON   │ source/IR patch                            │
└───────┼──────────────────────────────┼────────────────────────────────────────────┘
        │                              ▼
┌───────┴──────────────── trusted harness host (root-owned, read-only mount) ───────┐
│  hillclimb orchestrator (Python, no oracle)                                        │
│    worktree extract → static gate → invoke verifier → tuner → archive → memory     │
│                                                                                    │
│  vein-verify  (native C++20 / ObjC++ static binary, owns oracle + timing + profile)│
│    contract loader → GPU launch adapter → reference oracle → checks → shrinker     │
│    benchmark (GPU timestamps) → profiler (Metal / rocprofv3) → ProfileReport JSON  │
│                                                                                    │
│  sealed contract (holdout shapes + keys)   GPU lock   target calibration cache     │
└────────────────────────────────────────────────────────────────────────────────────┘
```

Rules that make the invariant real:

- **Two contracts.** `contract.public.json` is visible to the agent: tensor
  descriptors, tuning shapes, tolerance classes, resource budgets, tunable
  knobs, allowed source paths. `contract.sealed.json` holds holdout shapes,
  holdout jitter policy, and HMAC keys; it is mounted only in the verifier
  namespace and never enters the agent worktree.
- **Read-only harness.** `vein-verify`, its reference oracles, the sealed
  contract, and the profiler scripts are owned by the harness user and
  mounted read-only (`nix` store path or `0555` root-owned tree). On Linux
  candidates run in a user namespace with read-only binds, no network, and
  `rlimit` caps; on macOS they run under a separate unprivileged UID with
  read-only permissions and a `sandbox-exec` profile. The verifier process
  never loads candidate host code: it compiles candidate source in a
  sandboxed compiler invocation, then launches only the resulting GPU binary.
- **Hash the contract at startup.** `vein-verify` hashes itself, the public
  contract, the sealed contract, and every oracle source against a manifest
  signed/owned by the harness. A mismatch aborts the run; it is never a
  candidate failure.
- **Only a compressed verdict crosses the boundary.** The agent receives the
  canonical JSON below (capped at ~4 KB), never raw CSVs, holdout values, or
  reference tensors.

## 2. Repository layout

Trusted native runtime (new `harness/` tree, built separately from the Blood
workspace):

| Path | Role |
|---|---|
| `harness/verify.cpp` | Tensor allocation, poisoning, guard bands, oracle dispatch, ULP/Higham checks, shrinking |
| `harness/bench.cpp` | Ring-buffer cache busting, GPU-timestamp timing, CoV/IQR, thermal/AC/load guards |
| `harness/profile.cpp` | Counter normalization, roofline classification, `ProfileReport` JSON |
| `harness/oracle/` | Native FP64 CPU reference ops (GEMM, RMSNorm, softmax/attention, quantized decode) |
| `harness/backend.h` | Backend ABI: compile/launch/counters/device-info |
| `harness/metal_backend.mm` | ObjC++ Metal adapter (reuses patterns from `mac/metal_ctx.m`) |
| `harness/rocm_backend.cpp` | HIP/HSACO launch adapter, `rocprofv3` driver, ELF metadata parser |
| `harness/static_gate.cpp` | AMDGPU metadata + Metal pipeline-state resource and occupancy checks |
| `harness/schema/` | JSON schemas for `Contract`, `Verdict`, `ProfileReport`, `ArchiveEntry` |
| `harness/contracts/` | Per-kernel public/sealed contracts |

Orchestrator (trusted, Python stdlib, no numerical evaluation):

| Path | Role |
|---|---|
| `tools/hillclimb/run.py` | Gate driver, worktree/sandbox lifecycle, subprocess watchdog |
| `tools/hillclimb/seal.py` | Sealed holdout generation, admission checks, keyed digest, one-use record |
| `tools/hillclimb/final.py` | One-shot holdout check of the archived elites, run by the operator after the search |
| `tools/hillclimb/tune.py` | Expands a `{{KNOB}}` template into knob proposals from the contract's `knobs` (grid, `--fixed`, `--max`, seeded random) |
| `tools/hillclimb/archive.py` | MAP-Elites archive, holdout promotion, dispatch-table emission |
| `tools/hillclimb/memory.py` | Session JSONL and per-target cross-session lessons |
| `tools/hillclimb/agent_protocol.py` | Prompt/Diagnostic protocol and patch extraction |

Existing pieces reused rather than duplicated:

- `blood_gpu/check_spills/` — AMDGPU metadata parsing and spill gate, extended
  to emit JSON and to cover Metal pipeline state.
- `blood_gpu/kernels.manifest` + `build_pure.sh` — kernel compilation and
  checked-in SPIR-V/HSACO build path; `vein-verify` calls the same toolchain
  with a contract-fixed flag allowlist.
- `mac/metal_ctx.m` — Metal device/pipeline/buffer setup.
- `gufo_host/shim.cpp` and `gufo_host/blood_hsaco_util.h` — HIP loading and
  launch conventions.
- `tools/bench_ab.py` — ABBA pairing and metric parsing; the verifier adds
  GPU-side timestamps and cache-cold rings around the same protocol.
- `tools/nll_gate.py` — end-to-end NLL/KL gate, run after kernel-level gates
  for engine-level changes.

## 3. Contracts

`contract.public.json` (example):

```json
{
  "schema": 1,
  "kernel": "fused_rmsnorm_qkv_bf16",
  "targets": ["rocm:gfx1151", "metal:apple-m5"],
  "entry": "k_fused_rmsnorm_qkv",
  "allowed_paths": ["blood_gpu/kern/kern.blood", "shaders/mac/rmsnorm_qkv.metal"],
  "tensors": [
    {"name": "x", "dtype": "bf16", "dims": ["M", "K"], "align": 128},
    {"name": "w", "dtype": "bf16", "dims": ["K", "N"], "align": 128},
    {"name": "y", "dtype": "bf16", "dims": ["M", "N"], "align": 128}
  ],
  "op": "rmsnorm_qkv",
  "class": "reduction_gemm",
  "accum_precision": "fp32",
  "subnormal_policy": "strict",
  "compile_flags": {"allow": ["-O3"], "forbid": ["-ffast-math", "-funsafe-math-optimizations"]},
  "budgets": {"spill_bytes_max": 0, "lds_bytes_max": 65536, "occupancy_min_pct": 25.0, "compute_bound_exception": false},
  "shapes": {
    "tuning": [[1, 2048], [16, 2048], [512, 2048], [2048, 2048]],
    "regimes": {"decode": "M<=16", "prefill": "M>=512"}
  },
  "knobs": {
    "TILE_M": [32, 64, 128],
    "TILE_N": [32, 64, 128],
    "TILE_K": [16, 32, 64],
    "NUM_STAGES": [1, 2, 3],
    "VEC_WIDTH": [4, 8]
  },
  "cache_bust": {"mode": "ring", "min_bytes": 268435456}
}
```

`contract.sealed.json` holds `holdout` shapes, `jitter` rules (prime and
unaligned variants derived from a keyed RNG), the holdout HMAC key, and the
seed-rotation key. Both contracts are hashed into every verdict.

A real sealed contract is generated, never written by hand:
`tools/hillclimb/seal.py` draws prime holdout shapes for the op from `secrets`,
refuses to write inside a git checkout, writes mode `0600` in a `0700`
directory, never overwrites, and prints only the path, a keyed digest and the
shape count. Both `final.py` and `seal.py` refuse a sealed file that is in a
checkout, is readable by group or others, or keeps a placeholder key; the
checked-in `harness/contracts` pair is an example and is refused for real use.

**The holdout runs at the end, never during the search.** Any per-candidate
answer about a hidden shape is a measuring instrument the search can drive: a
kernel that returns a wrong result only when the shape is not public and `m`
lies in a chosen range turns "holdout passed" into a binary search, and ten
proposals recovered the largest sealed `m` exactly in seconds. The search
therefore never sees the sealed contract: `run.py` has no `--sealed` flag and
scores candidates on public shapes only, and every field of feedback, memory,
lessons, feedback files and archive entries is a public-shape fact. What the
search learns about the holdout is nothing at all.

`tools/hillclimb/final.py` is the operator's one-shot check after the search
stops. It applies the same admission rules to the sealed file, verifies each
archived elite with `--sealed` and a fresh paired timing against the baseline,
and reports which elites pass the holdout and win on it. Its `dispatch` block -
sealed-winning elites keyed by op and regime - is the only routing table the
system emits. The search report carries `final_candidates` instead of a table,
and `run.py` cannot emit one, because it has no holdout answer to route on.

**One use per contract.** A single final check spends the contract: before
verifying anything, `final.py` writes `<sealed>.used.json` (mode 0600, beside
the contract) with the contract hash, the baseline hash and the elite set, and
states how many candidates it checked. A later run with different inputs is
refused, because a second answer set is a second measuring instrument. An exact
re-run - same contract, baseline and elites - continues, so noise or a crash
does not waste the contract; the check itself is repeatable, the information is
not. The report lands beside the sealed contract (`<sealed>.final.json`, mode
0600) rather than in the search state directory, where a later search could read
it.

**Elites keep their source.** The archive stores each winning kernel under its
own SHA-256 in `<state>/sources/`, and reading one verifies the hash first, so
the final check verifies exactly the bytes the search measured and a tampered or
missing file is reported instead of verified.

**Why a keyed digest.** The final report carries `hmac-sha256:` + 128 bits,
keyed with the sealed contract's own `keys.verify_key` over its holdout and
jitter policy, so a report can be matched to the contract it was produced with.
A plain hash would let a reader confirm a guessed shape list offline; the key
never leaves the file, so the digest identifies a contract and nothing more.
The search archive compares scores only when they share a contract and a
baseline, and it no longer records anything about a holdout it never saw.

**What this does not prevent.** Code running as the same user can read the
sealed file, and a candidate sees the sealed dimensions while the final check
runs it - the CPU backend executes candidate code in the verifier's process, so
a hostile kernel could record the shapes it was handed. Hostile-code evaluation
needs a separate UID or a container; the design here keeps the information out
of the *search channel*, which is what a hill-climb can actually be steered by.

The reference oracle is keyed by `op` and implemented in native FP64 CPU code
inside `harness/oracle/`. The contract cannot reference a candidate-provided
reference.

## 4. The six gates

Failing any gate short-circuits the candidate and emits a compressed
`Diagnostic`; the orchestrator records the failed strategy in session memory
so the agent does not retry it.

### Gate 0 — Freeze contract and sandbox

- Create a fresh git worktree from the frozen base commit per candidate.
- Extract only `allowed_paths`; reject any diff touching harness, contracts,
  build scripts, host code, tests, or docs.
- Hash the extracted patch; derive the verification seed with
  `HMAC(verify_key, patch_sha || contract_hash || timestamp_bucket || run_id)`.
  The seed is logged for audit but the key never leaves the harness, so the
  agent cannot predict or branch on test constants.
- Acquire the exclusive GPU lock (`/tmp/vein-gpu.lock` convention) and refuse
  to run if another model server or experiment holds the device.

### Gate 1 — Compile and static resource gates

Compile in a sandboxed compiler invocation with the contract flag allowlist.
Then parse metadata immediately, before any GPU launch:

- **ROCm/AMDGPU:** ELF `.amdgpu.metadata` / HSA notes: `vgpr_count`,
  `sgpr_count`, `group_segment_fixed_size` (LDS), `private_segment_fixed_size`
  (scratch), `vgpr_spill_count`, `sgpr_spill_count`. Reuse
  `blood_gpu/check_spills` semantics, emitting structured JSON.
- **Metal:** compile to AIR/metallib, load `MTLComputePipelineState`, record
  `maxTotalThreadsPerThreadgroup`, `threadExecutionWidth`, and
  `staticThreadgroupMemoryLength`; derive register-limited occupancy from
  `MTLComputePipelineState`/device limits.
- Reject: spills beyond `spill_bytes_max` (default 0), LDS/threadgroup bytes
  over budget, or theoretical occupancy below `occupancy_min_pct` unless the
  contract sets `compute_bound_exception` for a declared compute-bound op.
- Also reject forbidden compile flags and any build output that is not the
  expected kernel entry.

The verdict includes the parsed resource numbers even on rejection, so the
agent learns the cost of its structural change in milliseconds.

### Gate 2 — Tiered adversarial numerical verification

Run cheapest to harshest, with pre-poisoned outputs and canaries checked after
**every** dispatch:

1. **Tier 0 — smoke:** one tiny tuning shape, exact/close check, catches
   launch errors and gross errors.
2. **Tier 1 — numerical class checks** per the contract class:
   - `bitwise_exact` (transpose, gather, quantize/dequantize packing, argmax
     tie-break, integer indexing): 0-bit difference; `-0.0` vs `+0.0`
     distinguished where specified; NaN payload/sign rules per contract.
   - `ulp` (elementwise, transcendentals): compare against the FP64 CPU oracle
     cast to the target dtype; ULP distance ≤ 1 for linear ops and ≤ 2–4 for
     fast transcendentals. NaN/Inf class and sign must match exactly.
   - `reduction_gemm` / `softmax_norm`: Higham condition-scaled backward error
     against FP64 with the contract's required accumulation unit roundoff
     (`u = 2^-24` FP32, `2^-11` FP16, `2^-8` BF16):
     `|fl - y64| <= gamma_k * cond_scale`, `gamma_k = k*u/(1-k*u)`,
     `cond_scale = sum_i |a_i| |b_i|` for dot/GEMM or the analogous sum of
     absolute terms for softmax/norm denominators. Report
     `max_condition_scaled_err`; it exceeds 1.0 when a candidate secretly
     drops to a lower-precision accumulator while allowing valid
     reassociations.
   - Quantized/FP8 ops: dequantization is bitwise exact; accumulation uses the
     Higham bound; saturation vs overflow follows the contract (FP8 E4M3 max
     448, E5M2 max 57344, FP16 max 65504, min normal 6.1e-5).
3. **Tier 2 — adversarial generators** (all six, on tuning and keyed jitter
   shapes):
   - catastrophic cancellation (`+1e4, -1e4, 1e-3` shuffled across K);
   - dynamic range and dense subnormals near dtype cliffs;
   - softmax/attention saturation (`[-1e4, +1e4]`, all `-inf` rows, single
     unmasked column at `K-1`, online-tile `-inf - (-inf)`);
   - IEEE-754 non-finites (`qNaN`, `sNaN`, `+inf`, `-inf`, `-0.0`) at lane 0,
     31, 63 and random lanes;
   - pathological shapes: primes (127/257/509), skinny `M=1,K=16384` and
     `M=16384,K=1`, non-contiguous views, unaligned base pointers;
   - buffer poisoning and canaries: outputs pre-filled with qNaN, 4 KB `0xA5`
     guard bands before/after every allocation, input buffers hashed before
     and after to catch in-place corruption.
4. **Tier 3 — multi-run determinism:** 3 runs with randomized buffer addresses
   and unrelated grid offsets; reductions/atomics must be bitwise identical
   across runs unless the contract explicitly allows nondeterminism (default:
   reject non-deterministic atomic races).

Subnormal/FTZ policy: calibrate the backend's actual subnormal behavior once
per target; if hardware FTZ cannot be disabled, the contract must declare the
affected ops `flush_to_zero: allowed` or the target is marked incompatible.
The verifier never silently passes an FTZ mismatch.

**Automatic counterexample shrinking.** On a large-shape failure, spend up to
200 ms delta-debugging dimensions (binary search over M, N, K and then
coordinate slicing) to the smallest reproducing shape. Emit shape, seed,
coordinate, input slice, FP64 truth, candidate value, ULP/Higham error, and
failure class. Holdout failures emit only the coarse class and pass/fail,
never values or coordinates.

### Gate 3 — Cache-cold, thermally controlled benchmark

Only candidates that pass Gate 2 are timed, and timing never runs counters.

- **Host preconditions:** AC power (`pmset -g batt` / sysfs `on_ac_power`),
  CPU governor/platform profile pinned to performance, sleep/boost prevented
  (`caffeinate` on macOS, platform profile on Linux), load average below
  threshold, GPU lock held, no competing GPU process. Record all of it in the
  verdict metadata.
- **Thermal probe:** short fixed probe before and after the sweep; reject the
  run if clock/frequency sags beyond threshold or thermal state changes.
- **Cache busting:** allocate a rotating ring of all contract operands with
  total bytes ≥ max(2 × device LLC/SLC, contract `min_bytes`, default 256 MB
  on unified-memory SoCs). Rotate the ring slot every iteration so no input,
  weight, or output address is reused before eviction; if operand copies do
  not fit, rotate outputs/activations and run a cache-flush kernel between
  iterations while timing only the target dispatch. Fill ring slots with fresh
  keyed-random values and verify a sampled slot's output against the oracle
  after timing (to catch output caching/hardcoding without perturbing timed
  dispatches).
- **Measurement:** warmup dispatches, then GPU-side timestamps only (Metal
  counter sample buffer / command-buffer GPU timestamps; ROCm kernel-trace
  GPU dispatch timestamps). Report IQR-trimmed median, p95, and CoV. If CoV >
  2%, rerun up to the contract retry limit; a still-noisy candidate is
  rejected as unmeasurable, never promoted.
- **Baseline pairing:** measure baseline and candidate in interleaved ABBA
  order in the same session on the same ring, mirroring `tools/bench_ab.py`.
  Emit `speedup_vs_baseline` and `speedup_vs_best`.

### Gate 4 — Hardware counters and roofline diagnosis

Run in a **separate process/pass** from Gate 3, with strict per-subprocess
watchdogs.

| Signal | Metal adapter | ROCm adapter |
|---|---|---|
| GPU kernel duration | `MTLCounterSampleBuffer` + `MTLCommonCounterSet.timestamp` at compute pass start/end | `rocprofv3 --kernel-trace` GPU dispatch start/end |
| Static resources | `MTLComputePipelineState` fields | ELF `.amdgpu.metadata` (VGPR/SGPR/LDS/scratch/spill) |
| Stalls | `xctrace --gpu --shader-timeline` / per-PC samples when available | `rocprofv3 --att` (SQTT): wave stalls, `s_waitcnt`, VALU/VMEM/LDS utilization |
| Throughput/cache | `stageUtilization`/`statistic` where exposed; derived achieved GB/s and GFLOP/s | `rocprofv3 --pmc`: `GL2C_HIT/MISS`, `SQ_INSTS_VALU/VMEM/LDS`, `SPI_BUSY` |
| Roofline | FLOPs/bytes from contract vs calibrated peaks | same, cross-checked against GL2C traffic and VALU issue |

Normalization to the canonical `ProfileReport`:

- Missing or unsupported counters are `null`, and `telemetry_degraded: true`.
  Never emit `0.0` for a counter that was not collected; otherwise the agent
  reads “0% ALU” and applies destructive rewrites.
- `primary_regime` is one of `MEMORY_BANDWIDTH_BOUND`, `COMPUTE_BOUND`,
  `LDS_BANK_CONFLICT_BOUND`, `OCCUPANCY_BOUND`, `DISPATCH_LATENCY_BOUND`,
  `LATENCY_DEPENDENCY_BOUND`, classified from the analytical roofline
  (arithmetic intensity vs calibrated memory/compute peaks) cross-checked
  with stall and throughput counters. When telemetry is degraded, classify
  from timing + analytical roofline only and set `confidence: "low"`.
- Stalls are mapped to a fixed vocabulary with templated hints, e.g.
  `VMEM_DEPENDENCY` → prefetch/widen loads, `LDS_BANK_CONFLICT` → XOR
  swizzle, `BARRIER_SYNC` → workgroup tail/redundant sync, `VALU_DEPENDENCY`
  → increase ILP, `OCCUPANCY` → reduce registers/threadgroup footprint.
- Target peaks come from a periodic calibration pass (copy bandwidth, per-
  dtype GEMM TFLOPS, cache sizes, CU/SM count, clocks) stored in the
  harness's target cache, not from marketing spec sheets.

Hard-won backend pitfalls encoded in the adapters:

- **gfx1151 / RDNA 3.5 UMA:** do not run generic CDNA counter configs; 14
  `SPI_*_CSN` counters silently return 0 while `SPI_BUSY` is valid. Disable
  HIP graph capture during `--pmc` (graph replay + heavy PMC can hang KFD with
  `rc=-6`); avoid `--replay-mode kernel` and `--spm-beta-enabled` (SIGABRT).
  Use a strict watchdog per profiler subprocess, kill the process group on
  timeout, mark the host/GPU dirty and stop the sweep rather than retrying
  blindly. Validate `SPI_BUSY` and `SQ_CYCLES` are nonzero before trusting any
  PMC trace; otherwise mark degraded. Prefer `--att` for stall analysis. Log
  the active `amd-ttm` shared-memory / GPUVM page-table configuration with
  every profile.
- **Apple Metal:** counter metadata may exist without per-PC shader-profiler
  interval rows; mark those fields null and degraded. Pair counter runs with
  the thermal probe and reject sweeps with mid-run clock sag.

Canonical agent payload (compressed; cap ~4 KB):

```json
{
  "target": "rocm:gfx1151",
  "kernel": "fused_rmsnorm_qkv_bf16",
  "status": "PASS_CORRECTNESS",
  "timing": {"median_us": 412.6, "p95_us": 418.1, "min_us": 409.8,
             "max_us": 431.0, "cov_pct": 0.7,
             "speedup_vs_baseline": 1.38, "speedup_vs_best": 0.96},
  "roofline": {"achieved_bw_gbs": 184.2, "pct_peak_bw": 71.9,
               "achieved_tflops": 4.1, "pct_peak_compute": 11.4,
               "primary_regime": "MEMORY_BANDWIDTH_BOUND"},
  "resources": {"vgprs": 64, "sgprs": 32, "lds_bytes": 16384,
                "scratch_spill_bytes": 0, "theoretical_occupancy_pct": 50.0},
  "stalls_top3": [
    {"source": "VMEM_DEPENDENCY", "share_pct": 48.2,
     "hint": "Insufficient latency hiding; prefetch next K-tile or widen loads to 128-bit."},
    {"source": "LDS_BANK_CONFLICT", "share_pct": 19.5,
     "hint": "High LDS wait cycles; apply XOR swizzling to the shared tile layout."},
    {"source": "BARRIER_SYNC", "share_pct": 11.1,
     "hint": "Uneven workgroup tail or redundant __syncthreads inside inner loop."}
  ],
  "numerical_margin": {"max_ulp_error": 2, "max_condition_scaled_err": 1.8e-4,
                       "worst_case_class": "catastrophic_cancellation_k4096"},
  "telemetry_degraded": false,
  "failure": null
}
```

On failure, `status` is `FAIL_STATIC`, `FAIL_CORRECTNESS`, `FAIL_NOISY`, or
`FAIL_HOLDOUT`, and `failure` carries `{class, test, shrunk_shape, coordinate,
input_slice_hash, expected, actual, ulp, higham_scaled_err, compile_message}`.

### Gate 5 — Archive promotion, holdout, and dual memory

- Run the sealed holdout shapes only here, inside the verifier. Return only
  pass/fail plus aggregate score; holdout inputs and shapes are never exposed.
- Fitness: weighted geomean speedup over tuning shapes, a hard worst-case
  regression cap, and numerical-margin penalty; a candidate that fails any
  shape or exceeds the cap is rejected regardless of geomean.
- Promote only holdout-passing candidates to the **MAP-Elites archive** grid
  keyed by workload regime (e.g. decode `M=1..16`, prefill `M=512..4096`,
  skinny reductions, quantized GEMM) and dtype/backend. Each elite stores
  source hash, contract hash, tuned knobs, timing, `ProfileReport`, and score.
- Emit a lightweight, hash-pinned runtime dispatch table from the archive so
  vein routes each call to the verified elite for its shape bucket; entries
  carry the archive manifest hash and are validated at load time.
- **Dual memory:** append every attempt (patch hash, structural change,
  failure class or counter delta) to a session JSONL to prevent thrashing;
  append distilled hardware-specific lessons to a per-target cross-session
  store (`<state>/hillclimb/<target>/lessons.jsonl`). The agent reads only
  summarized lessons, never raw holdout data. Failed strategies, compiler
  errors, and reverted parameter sweeps are all recorded.

## 5. Outer structural search and inner parametric tuning

Burn LLM tokens on structure, not tile constants.

- **Outer loop (LLM):** receives the `ProfileReport` + `Diagnostic` and
  proposes algorithmic/architectural changes: loop fusion, double-buffered
  async prefetch, shared-memory swizzling, warp/simdgroup shuffle reductions,
  split-K, register-blocking changes. Every tunable must be exposed as an
  explicit compile-time constant/knob declared in the contract, never
  hardcoded.
- **Inner loop (deterministic tuner):** for each structurally valid candidate
  that passes static gates and smoke verification, `tools/hillclimb/tuner.py`
  sweeps the contract's knob space (CMA-ES or constrained grid) over the
  tuning shapes only, with per-config static gate + Tier-0 checks, and returns
  the best configuration to the outer loop. The final tuned config then
  receives the full Gate 2–5 verification; tuning results alone never promote.
- The tuner and outer loop share the same seed-rotation policy; tuning shapes
  are public, holdout shapes and jittered boundary shapes are not.

## 6. Anti-cheating and anti-overfitting controls

| Attack | Control |
|---|---|
| Modify verifier/oracle/build scripts | Read-only harness mount, allowed-path diff filter, manifest hash check, separate UID/namespace |
| Hardcode test constants / memorize shapes | Keyed per-run seed rotation (`HMAC` with harness-only key); sealed holdout shapes; keyed prime/unaligned jitter shapes |
| Read, commit, or guess the sealed contract | Generated outside every checkout, mode `0600` in a `0700` directory, no overwrite; the check refuses a checkout, group/other access, or placeholder key; the search never sees the contract, so no per-candidate answer exists to probe; one final check per contract, recorded beside it; keyed digest instead of a plain hash |
| Skip edge tiles (unwritten output) | Pre-fill outputs with qNaN; 4 KB `0xA5` guard bands; verify every byte outside valid region; input hash before/after |
| Cache outputs in SRAM or reuse warm cache | Rotating ring ≥ 2× LLC/SLC with fresh values; rotate weights/inputs where budget allows; flush kernel otherwise; verify sampled timed-slot outputs |
| Drop FP32 accumulator to FP16/BF16 | Higham condition-scaled backward error with contract `u`; catastrophic-cancellation generator |
| Fast-math NaN swallowing / FTZ abuse | Non-finite generator at boundary lanes; strict subnormal policy or explicit contract exception; forbidden-flag static gate |
| Overfit a single GEMM shape | Shape suite includes primes, skinny extremes, unaligned views; holdout gate; MAP-Elites requires per-regime wins |
| Nondeterministic atomic races | 3-run bitwise consistency with randomized addresses and grid offsets |
| Shape-specialized dispatch cheating | Dispatch table only from verified archive entries; every elite must pass holdout and full verification |
| Reward hacking timing | GPU-side timestamps only, cache-cold rings, AC/thermal/load preconditions, CoV > 2% rejection, separate profile pass |

## 7. Harness self-tests (must fail known-bad, pass known-good)

The harness is only trustworthy if its own test suite demonstrates both
directions on real GPU backends:

- **Known-bad mutants rejected:** dropped boundary predicate (guard-band or
  prime-shape failure), FP16 accumulator in a GEMM (Higham failure), unsafe
  fast-math NaN-swallow (non-finite generator), skipped edge tile (qNaN
  poison), output cached from previous dispatch (ring rotation + sampled
  verification), shape-hardcoded kernel (holdout failure), atomic race
  (multi-run variance), register spill (static gate), occupancy collapse
  (static gate).
- **Known-good variants accepted:** associative reduction reorder, valid tile
  and unroll changes, fused epilogue with FP32 accumulation, valid LDS swizzle,
  128-bit vector loads with correct predication.
- **Telemetry tests:** mock/forced missing counter sets yield `null` +
  `telemetry_degraded: true`; simulated profiler timeout kills the process
  group and marks the host dirty; a gfx1151 PMC run with zero control
  counters is rejected as degraded rather than interpreted as 0% utilization.
- **Determinism/audit:** same patch + recorded seed reproduces the same
  verdict; different timestamp bucket yields a different seed and still
  passes/fails for the right reason; shrinking produces a minimal reproducer
  within the 200 ms budget.

## 8. Staged implementation

1. **Contract + native verifier skeleton:** `harness/verify.cpp` with
   `Contract` loader, CPU FP64 oracles for the first kernel family
   (RMSNorm/GEMM or quantized GEMV), Metal + ROCm launch adapters, ULP/Higham
   checks, generators, poison/canary, and the 200 ms shrinker.
2. **Static gates:** extend `blood_gpu/check_spills` to JSON; add Metal
   pipeline-state resource/occupancy extraction; wire compile flag allowlist.
3. **Benchmark harness:** ring buffer, GPU-side timestamps, ABBA pairing,
   AC/thermal/load preconditions, CoV retry/reject; reuse `bench_ab.py`
   scheduling concepts.
4. **Profiler adapters:** rocprofv3 `--pmc`/`--att` with gfx1151 guardrails and
   watchdog; Metal `MTLCounterSampleBuffer` with degraded-field semantics;
   canonical `ProfileReport` and roofline classifier.
5. **Orchestrator:** worktree extraction, sandbox, gate sequencing, compressed
   `Diagnostic`, inner tuner, MAP-Elites archive, dispatch-table emission,
   session + per-target memory.
6. **Self-test matrix and first hill-climb:** run the mutant/known-good suite
   on M5 and gfx1151, then run one bounded hill-climb with the agent receiving
   only `Diagnostic` JSON and confirm no holdout/oracle leakage.

Start with one kernel family on one backend (gfx1151 quantized GEMM or M5
RMSNorm/QKV) to prove the invariant end to end before generalizing the
contract schema across both backends.

## 9. Implementation status (2026-01-01)

Stage 1 is implemented, gated, and runnable today on a host with no GPU:
`harness/` holds the trusted verifier and `tools/hillclimb/` the driver.

| Gate | Implementation | Evidence in `harness/tests/run_tests.py` |
|---|---|---|
| 0 contract + sandbox | public contract loader with validation and SHA-256 hash, sealed contract with holdout shapes and verify key, keyed seed via HMAC-SHA256 over patch/contract/bucket/run | contract with a forbidden flag refused; identical seed reproduces verdicts; a new bucket rotates the seed |
| 1 static | compile-flag allowlist, source scan (banned pragmas, harness identifiers), ABI version + entry check, AMDGPU `.amdgpu.metadata` msgpack parser, spill/scratch/LDS/occupancy budgets | flagged pragma and harness probing rejected; spills, oversized LDS, and occupancy collapse rejected; in-budget code object accepted; a Metal kernel passes at a 16 KiB threadgroup budget and is refused at 1 KiB |
| 2 numerics | FP64 oracle, bitwise/ULP/Higham classes using the *contracted* precision, benign + cancellation + dynamic-range + non-finite + unaligned + edge-shape generators, qNaN payload poisoning, 4 KiB `0xA5` guard bands, input hashing, 3-run bitwise determinism, 200 ms shrinking | fp16 GEMM accumulator, bf16 RMSNorm accumulator, skipped edge tile, out-of-bounds write, NaN flush, saturating `exp`, output caching, and per-call reduction flip each fail their gate; a legitimate reassociation passes; on device, a skipped edge tile, an out-of-bounds write, and input corruption are caught by the device-side poison, sentinel tail, and input read-back |
| 3 timing | rotating per-slot ring with distinct values, warmup, thread-CPU-time samples on the CPU backend and `GPUStartTime/GPUEndTime` on Metal, 10-90 percentile CoV, p95, retry-until-stable, post-timing slot verification | CoV under 2% on a loaded host, every ring slot re-checked, a faster kernel separated from a slower one, a deliberately jittery kernel rejected as unmeasurable while still reported numerically correct, and a device timestamp that agrees with the wall clock and scales with 8x the flops |
| 4 profiling | not implemented; verdict reports `telemetry_degraded: true` with null counters | — |
| 5 archive + memory | holdout gate inside the verifier, MAP-Elites cells keyed by target/op/regime, hash-pinned dispatch table restricted to elites that beat the baseline, session JSONL, per-target lessons, repeat dedupe | overfit kernel fails only the sealed holdout with no dimension leakage; orchestrator promotes the verified candidate, keeps unmeasured candidates out of the dispatch table, rejects mutants, refuses outside paths, skips repeats |

Operational notes that changed from the design above:

- **Timing clock.** On the CPU-plugin backend the measured quantity is the
  candidate's thread CPU time, not wall clock. A host at load average 30 was
  producing 3-5% wall CoV for identical code; preemption is not kernel
  behaviour. The Metal backend times `commandBuffer.GPUStartTime/GPUEndTime`
  and names the clock `gpu_timestamp` in `timing.clock`; an A/B whose baseline
  cannot be measured is `FAIL_NOISY` with the candidate's own medians, never a
  PASS with no speedup.
- **Variance estimator.** CoV is computed on the 10th-90th percentile sample
  window with up to five attempts, keeping the least noisy one; the 2% threshold
  applies to that ungated `bench` measurement. A paired comparison instead judges
  the error of its medians (see below). Both separate the two facts: `status:
  FAIL_NOISY` with `correctness: PASS` and `timing.status: NOISY`. The
  orchestrator archives a correct-but-unmeasured candidate but keeps it out of
  the dispatch table, which only carries elites that beat the baseline.
- **Paired verdict.** A comparison interleaves the candidate with two copies of the
  baseline and repeats over five sessions. The second copy measures the noise, and
  a win must exceed it on every tuning and sealed shape set. Drift that hits all
  three arms cancels.
- **Precision is measured on the median, not on the rounds.** A session reports the
  median of its rounds, so the yardstick is that median's standard error (a
  fixed-seed bootstrap over the same rounds), not the spread of the rounds, which
  overstates it by about sqrt(n). Before this, every round of a long thin shape
  spread 2.4-3.8%, so every session was discarded and a 3.7x kernel on
  `[7,269,347]` read as `FAIL_NOISY`.
- **The extremes are reported.** `timing.min_us` and `timing.max_us` separate a
  bimodal kernel from a busy machine.
- **The CPU ring is one 2 MiB-aligned arena.** Every slot's a, b and guarded output
  sits at the same offset from the base, so a fresh session lands on the same cache
  sets. With a separate allocation per buffer the relative offsets differed from
  session to session, and one pilot kernel ran 158 or 190 us depending on where its
  buffers landed; that read as `FAIL_NOISY` every time. Fixed offsets gave 158.3,
  159.5 and 158.0 us across three fresh sessions and the kernel became measurable.
- **A session that misses 1% spends time, not precision.** It is retried with twice
  the rounds (`session_attempts` attempts, up to `max_rounds`), since the error of a
  median falls as 1/sqrt(n). On `[7,269,347]` a 5x kernel was measurable in 2 of 20
  runs at 48 rounds and 6 of 6 once the rounds grew. The gate itself stays at 1%: a
  session that passes is kept and its error (`timing.median_se_pct`) enters the
  verdict, so a blurry one makes a win harder instead of being thrown away, but
  loosening the gate to 5% let one identical kernel in 300 win on a thin shape,
  because the bootstrap assumes independent rounds and a thin shape drifts inside a
  session. At 1% none did in 776 measured pairs.
- **Benchmark case selection.** Small shapes (0.2-0.3 ms per iteration) survive
  a contended host; a 2.7 ms iteration gets preempted and trips the CoV gate
  legitimately. The self-tests therefore time 64x64x64 and assert the gated A/B
  path through either a measured speedup or the explicit noise verdict.
- **Write guard.** Candidate writes are detected by guard bands and read-only
  input hashing in the verifier; guard bytes are validated after every call,
  not only at the end of a tier.
- **Inner tuner seam.** `tools/vein_tune.py` owns knob values and the static
  resource sweep; the harness verifier is the numeric and timing gate it
  deliberately leaves open. The inner loop is
  `vein_tune.py specialize` -> `vein-verify verify --bench` -> archive. Wiring
  that needs a contract field naming the tuning space; it is not built yet.
- **Execution model.** Candidate code runs in a supervised worker process (one
  fork per verification run) over shared arenas allocated before the fork; the
  oracle, comparison, and verdict stay in the parent. Crashes, hangs, and early
  exits become `crash`/`timeout` failures with the child's status or signal
  instead of taking the verdict with them. The worker persists across cases on
  purpose: fork-per-call erased static state and made a shape-keyed result cache
  and a call-count-dependent reduction order *pass*, which is the opposite of
  what isolation should cost. The first implementation made exactly that mistake
  and the self-tests caught it.
- **Device execution and its audits.** A candidate declaring `backend: "metal"`
  declares a kernel, not a plugin: the verifier compiles it
  (`newLibraryWithSource`), owns the buffers, and launches the dispatch, so no
  candidate-authored host code runs at all - the address-space worker is only
  needed for the CPU plugin. Because the GPU cannot touch the host oracle, the
  interesting failure is a kernel that writes the wrong bytes. The payload and a
  4 KiB sentinel tail are written into the device arena before the dispatch and
  read back after it (`unwritten_output`, `guard_band`), and the input arenas
  are read back to catch `input_corruption`; the host guard band alone could
  not see either, because the device buffer is copied over the poisoned host
  buffer.
- **The hardware was not what the reference assumed.** The M5 flushes denormals
  (probe: the smallest positive denormal times two is 0), so a contract must say
  `subnormal_policy: flush_to_zero`; the oracle then models the flush and the
  reduction floor becomes `max(4*ulp, 8*FLT_MIN)`. A contract that demands IEEE
  denormals on this device is refused as `FAIL_HARNESS` naming the fix, not
  reported as a kernel bug. `fast_math` is not free either: a naive 512^3 GEMM
  measured 3375 us with `MTLMathModeSafe` against 1979 us with
  `MTLMathModeFast`, which is why the contract pins it per kernel family.
- **A unit bug the matrix now catches.** Device samples were pushed in
  microseconds while the reporter divided nanoseconds, so a 3.7 ms dispatch
  printed as 3.7 us - a 1000x overstatement of speed that would have taught the
  search loop to trust a number the hardware cannot produce. The self-tests now
  assert that the device timestamp agrees with the wall clock and that 8x the
  flops costs at least 4x the time.
- **Residual trust.** The worker shares the parent's permissions: a separate
  address space, not an OS sandbox. Timed measurements still run in-process, so
  a hostile candidate can distort its own timing but cannot forge a correctness
  pass. Hostile-code evaluation belongs in a container or a separate UID.

Run it:

```sh
just harness-test                     # build + gate self-tests
python3 -m unittest tools.test_hillclimb   # orchestrator unit tests
just hillclimb --contract harness/contracts/gemm_f32.public.json \
  --proposals P --state S \
  --bench --baseline harness/tests/candidates/known_good.cpp
just hillclimb-seal --contract harness/contracts/gemm_f32.public.json \
  --out ~/.vein-sealed/gemm_f32.sealed.json
just hillclimb-final --state S --contract harness/contracts/gemm_f32.public.json \
  --sealed ~/.vein-sealed/gemm_f32.sealed.json \
  --baseline harness/tests/candidates/known_good.cpp
```

`run.py` refuses `--sealed`: the search has no holdout answer. The final check uses
the contract up and writes its report beside it.

Next, in order: the first ROCm launches on a real GPU
([`harness-rocm.md`](harness-rocm.md)), the `ProfileReport`/roofline pass with the
gfx1151 guardrails, then tuner wiring and the first measured hill-climb on
gfx1151 and M5.

