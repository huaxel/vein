# vein verification harness

A trusted verifier plus an untrusted search driver. The optimizing agent may only
submit kernel source; every decision about correctness, timing, and promotion is
made by `vein-verify`, a native binary that owns the FP64 oracle, the tolerance
math, the adversarial generators, the cache-cold benchmark, and the sealed
holdout shapes. The design rationale and the full gate specification are in
[`docs/hillclimb-harness.md`](../docs/hillclimb-harness.md).

## Layout

| Path | Role |
|---|---|
| `include/vein_candidate_abi.h` | The only header a candidate sees: one POD call struct, one ABI version, four op entries |
| `src/oracle.cpp` | FP64 CPU reference plus per-element Higham error bounds |
| `src/generators.cpp` | Benign, cancellation, dynamic-range/subnormal, non-finite, unaligned, edge-shape inputs |
| `src/check.cpp` | Bitwise / ULP / condition-scaled comparisons, poisoned payloads, 4 KiB guard bands |
| `src/verify.cpp` | Tier 0-3 pipeline, counterexample shrinking, compressed diagnostic |
| `src/static_gate.cpp` | Compile-flag allowlist, source scan, register/LDS/occupancy budgets |
| `src/amdgpu_meta.cpp` | ELF64 `NT_AMDGPU_METADATA` + msgpack parser for real `.hsaco` files |
| `src/bench.cpp` | Cache-cold ring buffer, GPU-free timing, IQR median/p95/CoV, post-timing slot checks |
| `src/rocm_backend.cpp` | ROCm compile, argument check, GPU lock, launch and watchdog |
| `src/hip_fake.cpp` | Test-only HIP runtime that runs no GPU code |
| `src/main.cpp` | CLI: `verify`, `bench`, `static`, `metadata`, `rocm-probe`, `selftest` |
| `contracts/` | Example public/sealed contract pair (placeholder key; not for scoring) |
| `../tools/hillclimb/seal.py` | Generates a sealed contract and audits a `--sealed` file |
| `../tools/hillclimb/tune.py` | Expands a `{{KNOB}}` template into knob proposals from the contract's `knobs` |
| `tests/candidates/` | Known-good kernels and one mutant per gate |
| `tests/run_tests.py` | The self-test matrix: every mutant must fail its gate |
| `tests/make_hsaco.py` | Synthetic code objects for testing the resource gate without ROCm |

## Build and run

```sh
harness/build.sh                       # -> harness/bin/vein-verify
harness/bin/vein-verify selftest       # SHA-256/HMAC vectors, ULP math, JSON
python3 harness/tests/run_tests.py     # gate self-tests (device cases skip without Metal)
```

```sh
# Adversarial verification of one candidate source (compiles, verifies, returns JSON).
# The checked-in pair is an example: its sealed key is public.
harness/bin/vein-verify verify \
  --contract harness/contracts/gemm_f32.public.json \
  --sealed   harness/contracts/gemm_f32.sealed.json \
  --source   harness/tests/candidates/known_good.cpp \
  --bench
```

```sh
# A Metal candidate: the verifier compiles and launches it, so no
# candidate-authored code executes in the verifier process.
harness/bin/vein-verify metal-probe   # device present? denormals preserved?
harness/bin/vein-verify verify \
  --contract harness/contracts/metal_gemm_f32.public.json \
  --source   harness/tests/candidates/metal_gemm_known_good.metal \
  --bench
```

Exit codes: `0` pass, `1` gate failure, `2` usage/contract error, `3` harness
integrity error. The JSON diagnostic on stdout is the complete agent-visible
feedback (self-tests assert it stays under 4 KiB).

## What the gates do

1. **Contract + sandbox.** The public contract fixes the op, shape suite,
   tolerance class, resource budgets, and compile flags. The sealed contract
   holds holdout shapes and the verification key; it never reaches the agent.
2. **Static gates.** Compile flags must be allowlisted; source may not use
   `#pragma clang fp`, mention forbidden flags, or reference harness internals
   (`dlopen`, `getenv`, oracle symbols). On ROCm artifacts, the parsed
   `.amdgpu.metadata` must show zero spills, scratch and LDS within budget, and
   occupancy above the floor when a calibrated device profile is supplied. A
   Metal candidate is gated on the compiled `MTLComputePipelineState`
   (`maxTotalThreadsPerThreadgroup`, `staticThreadgroupMemoryLength`): a
   `threads_per_group` above the pipeline limit or threadgroup memory above
   `lds_bytes_max` is refused before any dispatch. Register pressure is not
   public API on Metal, so the occupancy floor is skipped and reported as
   skipped rather than guessed.
3. **Isolated execution.** Candidate code runs in a supervised worker process
   with shared arenas allocated *before* it starts. The parent keeps the oracle,
   the comparison, and the verdict, so a candidate can only produce wrong output,
   crash, hang, or quit early - each of which is a failed case with class
   `crash`/`timeout`, never a lost or forged verdict. The worker deliberately
   persists across cases: a per-call fork would erase static state and hide real
   bugs such as a result cache keyed by shape or a call-count-dependent reduction
   order. `--child-timeout MS` sets the watchdog (default 60 s); `--no-isolate`
   exists only for debugging the harness itself. A Metal candidate never enters
   a worker at all: the verifier compiles and launches it, so the only channel
   back is the bytes it writes to its output buffer. Those bytes are audited the
   same way: the poison payload and a 4 KiB sentinel tail are written into the
   device arena before the dispatch and read back after it
   (`unwritten_output`, `guard_band`), and the input arenas are read back to
   catch a kernel that scribbles on read-only data (`input_corruption`).
4. **Tiered numerics.** Tier 0 smoke, tier 1 class tolerance on every tuning
   shape, tier 2 all adversarial generators, tier 3 bitwise multi-run
   determinism with shifted base addresses. Outputs are pre-poisoned with a NaN
   payload and wrapped in `0xA5` guard bands, and read-only inputs are hashed
   before and after the call.
5. **Cache-cold, paired timing.** Each kernel runs over a rotating ring of slots
   with different inputs, laid out in one 2 MiB-aligned arena so fresh sessions get
   the same cache-set offsets. With a baseline, every round times the candidate and two
   copies of the baseline in rotating order, on each tuning shape and then each
   sealed shape. Five sessions with fresh buffers each give one speedup, plus one
   baseline-vs-itself ratio that shows what noise alone produces. `timing.win` is
   true only when the worst session beats the largest such ratio, the error of its
   own medians, a fixed 0.5%, and is slower on no shape, on the tuning shapes and
   again on the sealed ones. Precision is measured on the medians, not on the
   individual rounds: a long thin shape whose rounds spread 3% still reports a 3.7x
   speedup, and a blurry session makes a claim harder to support instead of
   vanishing. A session whose medians cannot be pinned down to 1% is retried with
   twice the rounds, up to eight attempts for each session still needed, because
   round-to-round error averages down; if too few remain, the verdict is
   `FAIL_NOISY` with `correctness: PASS` and no speedup, so the agent learns the
   kernel is right but unmeasurable. Without a baseline, only the first tuning
   shape is timed and no speedup is reported.
   After timing, every slot is re-checked against the oracle, and wrong output is
   a correctness failure. The CPU-plugin backend times thread CPU time (preemption
   is not kernel behaviour); the Metal backend times
   `commandBuffer.GPUStartTime/GPUEndTime`. `timing.clock` names the clock, and
   `timing.ring_met_target` says whether the ring reached the requested bust size,
   which a small operand set cannot.
6. **Holdout promotion.** Holdout shapes run only inside the verifier and report
   pass/fail without dimensions or values.

## Scoring in the search driver

`tools/hillclimb/run.py --bench` requires `--baseline SOURCE`. The driver verifies
the baseline like any candidate and proposes it against itself; the run stops if
it is wrong or beats itself. Each correct candidate is then scored by its speedup.

- A candidate without a measured speedup gets no score, can't replace an elite and
  is timed again on the next run.
- A measured candidate replaces an elite only if its worst session beats the
  elite's score. Only elites with a `win` enter the dispatch table.
- Scores only compare within one contract, one baseline and one sealed contract:
  a different holdout asks a different question. Use a new `--state` directory
  when any of the three changes, and see the next section.

## Sealed contracts

The holdout is checked once, after the search stops. Until then nothing about it
reaches the search loop: `run.py` has no `--sealed` flag, and its scores,
feedback, lessons and archive entries are public-shape facts.

```sh
# after the search, once per sealed contract
python3 tools/hillclimb/seal.py --contract harness/contracts/gemm_f32.public.json \
  --out ~/.vein-sealed/gemm_f32.sealed.json \
  --baseline harness/tests/candidates/known_good.cpp
python3 tools/hillclimb/final.py --state S --contract harness/contracts/gemm_f32.public.json \
  --sealed ~/.vein-sealed/gemm_f32.sealed.json \
  --baseline harness/tests/candidates/known_good.cpp
```

- **Generation.** `seal.py` draws prime shapes for the op, writes outside every
  git checkout (mode `0600` in a `0700` directory, never overwriting) and prints
  only the path, a digest and the shape count. With `--baseline` it redraws any
  shape too noisy to time; without it, a final check may end as unmeasured.
- **Admission.** Both tools refuse a sealed file inside a git checkout, reachable
  by group or others, or carrying a placeholder key.
- **Final check.** `final.py` verifies each archived elite with `--sealed` and a
  fresh timing against the baseline, and reports which pass and win. Its
  `dispatch` block is the only routing table this design produces; the search
  report lists `final_candidates` and no table.
- **One use.** The first final check records that beside the contract
  (`<sealed>.used.json`, mode `0600`) with the contract, baseline and elite set,
  and a later run with different inputs is refused. An exact re-run continues.
  A renamed copy of the contract is not detected, so don't copy it.
  The report lands at `<sealed>.final.json`, not in the search state.
- **Elites keep their source.** The archive stores each winner under its SHA-256
  and verifies the hash on read, so a tampered source is reported, not verified.

What this does **not** prevent: code running as the same user can read the
sealed file, and a candidate sees the sealed dimensions while the final check
runs (the CPU backend runs it in the verifier's process). Use a separate UID or
a container against hostile code. Design reasoning is in
[`docs/hillclimb-harness.md`](../docs/hillclimb-harness.md) section 3.

## Tolerance model

| Class | Check |
|---|---|
| `bitwise_exact` | `memcmp` equality with the FP64 reference cast to the target dtype |
| `ulp` | ULP distance <= `ulp_max` (1) or `transcendental_ulp_max` (4) |
| `reduction` | `|candidate - oracle| <= gamma_k * sum|terms|` with `gamma_k = k*u/(1-k*u)`, where `u` is the **contracted** accumulation precision |

Using the contracted `u` is what catches a kernel that silently narrows its
accumulator: the bound stays tight while the candidate's error grows. Legitimate
reassociation stays inside the bound, which the `known_good_blocked` kernel
demonstrates.

## Evidence

`python3 harness/tests/run_tests.py` passes on a host without Metal or a GPU
(it also passes with the host at load average 25-90, which is why the timing
cases use short iterations and an explicit noise outcome):

- known-good kernels pass for all four ops, and a cache-blocked GEMM with a
  different reduction order is accepted;
- an fp16 GEMM accumulator, a bf16 RMSNorm accumulator, a skipped edge tile, an
  out-of-bounds write, a fast-math NaN flush, output caching, a saturating
  `exp`, and a per-call reduction-order flip each fail the intended gate with a
  shrunk counterexample;
- a kernel specialized to power-of-two `K` passes the public shapes and fails
  the sealed holdout, with no holdout dimensions in the diagnostic;
- flagged source, harness probing, and a contract with a forbidden flag are
  refused before any numeric work;
- the AMDGPU metadata parser and register/LDS/occupancy gates accept in-budget
  code objects and reject spills, oversized LDS, and occupancy collapse;
- a kernel that segfaults, one that loops forever, and one that exits the
  process before writing are each reported as failed cases (`crash`,
  `timeout`, `crash`) while the verifier stays alive, and isolated and
  in-process runs agree on the same failing case;
- the benchmark verifies every ring slot, rotates a cache-cold ring, separates
  a faster kernel from a slower one, reports a paired speedup when the host is
  measurable, and rejects a deliberately jittery kernel as `FAIL_NOISY` while
  still reporting it as numerically correct;
- a 5% speedup is a win; an identical kernel, a 5% slowdown and a kernel that is
  only fast on the public shape are not; a kernel that starts returning stale
  output after 200 calls fails correctness;
- outside the test suite, on a 32-thread x86 host with small f32 GEMMs, an
  identical kernel won 0 of 400 comparisons (100 of them with 48 busy loops
  running) and a speedup of about 2% won 30 of 30 under that load;
- on a Metal host a device kernel passes every tier and every dispatch is
  audited from the GPU's own buffers: a device fp16 accumulator, a skipped edge
  tile, an out-of-bounds write, and input corruption fail with `numeric`,
  `unwritten_output`, `guard_band`, and `input_corruption`; one kernel using
  16 KiB of threadgroup memory passes at a 16 KiB budget and is refused at
  1 KiB; a contract that demands IEEE denormals is refused as a target mismatch
  rather than blamed on the kernel; device timestamps stay within an order of
  the wall clock and grow with 8x the flops; and the orchestrator itself runs a
  device contract end to end, promoting the verified kernel and rejecting the
  device mutants;
- identical patch and seed reproduce identical margins, and a different
  timestamp bucket rotates the seed;
- the orchestrator isolates proposals in git worktrees, refuses targets outside
  `allowed_paths`, archives the verified candidate, emits a dispatch table that
  contains only elites that beat the baseline, keeps diagnostics under 4 KiB, and skips
  repeated proposals from session memory;
- the search driver refuses `--sealed` outright, and the search promotes a
  kernel that only fits the public shapes; the one-shot final check then rejects
  that elite, passes a verified kernel, reports a sealed win for a faster one,
  writes its report and a `0600` use record beside the sealed contract, refuses
  a second check with different inputs and continues an exact re-run.

## Known limitations

- **Paired timing has not run on Metal yet.** The Metal path shares the pairing
  code, but the numbers above are for the CPU backend only.
- **Speedups depend on machine load.** One kernel measured 2.76x on an idle host
  and 2.40x on a loaded one. Each win is judged against a baseline timed in the
  same rounds, but ranking two elites from different runs assumes similar load.
- **Many proposals raise the odds of a lucky win.** Re-run a winner before relying
  on it.
- **Timing is measured with the candidate in this process.** Correctness is
  isolated (see gate 3) and cannot be forged, but the CPU-plugin benchmark and
  its post-timing slot checks run in the verifier's own process, so a candidate
  that deliberately corrupts memory could distort its own timing or the baseline's. That
  cannot produce a verified-but-wrong kernel; it can only mis-rank a candidate
  that already passed. Device backends avoid this by timing GPU work through
  device timestamps.
- **Sealed privacy stops at the account boundary.** A process running as the
  same user can read the sealed file, and the timed pass runs candidate code in
  the verifier's own process, so a hostile candidate can read its own arguments.
  The driver's checks stop commits, loose permissions and plumbing mistakes; they
  are not an OS sandbox.
- **The worker inherits the parent's permissions.** It is a separate address
  space, not an OS sandbox: no syscall filtering, no UID change. Running
  deliberately hostile code still belongs in a container or a separate user.
- **Computed step is not free.** One fork per verification run plus one socket
  round trip per case costs tens of microseconds per case on this host, which is
  fine for verification and the reason the timed pass stays in-process.
- **ROCm has not run on a real GPU yet.** Its tests use a fake HIP runtime, which
  checks the launch protocol, not GPU results. A kernel with the right arguments can
  still write to a bad address and hang the machine, so review each kernel first. See
  [`docs/harness-rocm.md`](../docs/harness-rocm.md).
- **Device timing still needs a quiet device.** The same 512^3 GEMM dispatch
  showed 2.5-7.7% CoV at load average 37-91 (0.7-1.0% at 256^3), so a long
  kernel turns the gates into a host-load detector. Gated device runs use
  short dispatches and the ungated `bench` subcommand is used to inspect timing.
- **The parametric tuner is a template expander.** `tools/hillclimb/tune.py`
  substitutes the contract's `knobs` values into a kernel template and writes
  ordinary proposals for `run.py` (grid, `--fixed`, `--max`, or seeded random).
  The shipped op set still has no knob-consuming kernel, so its own gain is only
  exercised on test templates; the tuner varies parameters, never structure.
- **Occupancy needs a calibrated device profile.** Without one, the occupancy
  gate is skipped and reported as skipped instead of guessed from marketing
  numbers.
