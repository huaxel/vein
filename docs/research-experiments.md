# Research experiment queue

Longer-horizon, cross-platform, and compiler research bets for `vein` that sit
outside the Mac-only Metal kernel queue ([`docs/mac-experiments.md`](mac-experiments.md)).
Each item has a bounded first slice, a fixed correctness oracle, and explicit
kill criteria so it can be run in its own worktree and promoted or dropped on
measured evidence.

## Shared rules

1. **Protected measurement and parity oracle.** The benchmark driver, timing
   harness, and correctness gate are immutable during any automated search or
   hill-climb campaign; only candidate kernels or fuzzing inputs change.
2. **Real-world oracles over synthetic buzzwords.** Quantized inference uses
   real-weight parity, greedy equivalence where claimed, and multi-position
   NLL/KL (`tools/nll_gate.py`) — not worst-case ULP across reordered
   reductions. Pathological float inputs are reserved for NaN/Inf/subnormal
   and saturation safety (`NoContraction`, `fptosi.sat`).
3. **Record every negative result.** Reverted or killed directions stay in the
   bottom section with the exact reason so they are not re-proposed without
   new evidence.

## Experiment catalog

| ID | Experiment | Scope | Effort | Impact | Depends on | Status |
|---|---|---|---:|---|---|---|
| R01 | Protected-driver fused multi-op subgraph hill-climbing (`gfx1151` first, Metal second) | `blood_gpu/`, `gufo_host/`, `tools/bench_ab.py`, `shaders/mac/` | L | 1.5× north-star prefill / UMA fusion | `fram` online (`gfx1151`), `tools/nll_gate.py` | QUEUED |
| R02 | Differential fuzzer + delta-shrinker for Blood (`compiler/own/` and VM/LLVM/GPU) | `tools/blood_fuzz.py`, `tools/test_blood_fuzz.py`, `huaxel/blood` (`upstream/README.md`) | M | compiler soundness | local Blood `0.0.28`; GPU lanes need `fram` | IN PROGRESS (typed generator with reference model; four false refusals found, no unsoundness or miscompilation; next: services, maps, `break`/`continue`) |

---

## Detailed briefs

### R01 — Protected-driver fused multi-op subgraph hill-climbing (`gfx1151` first, Metal second)

**Source:** AMD ROCm Hyperloom / KernelForge (MIT: long-horizon agent loop
with immutable measurement drivers and `rocprof-compute` counter feedback),
paired with `vein`'s own finding in [`BACKLOG.md`](../BACKLOG.md) (#11) that
per-kernel parity is tapped out and the 1.5× north-star requires
cross-boundary fusion or scheduling wins.

**Goal:** build a minimal KernelForge-style search loop over **fused multi-op
subgraphs** rather than single GEMM kernels, keeping the **subgraph spec and
parity oracle shared** while running **backend-specific hill-climbers**
(do not build one cross-backend superoptimizer IR spanning AMDGCN and Metal).
Start on `gfx1151` with:
1. Fused MoE `gate/up/SwiGLU → down` (or remaining `HcMix` fused epilogue) on
   real Qwen/Gemma shapes.
2. Immutable verifier + benchmark driver that checks real-weight parity,
   `blood_gpu/build_pure.sh`'s strict 0-spill/0-private gate, and `rocprofv3`
   VGPR/LDS/stall counters on every candidate.
3. Once the `gfx1151` loop validates end-to-end, reuse the same driver pattern
   for Metal multi-op subgraphs backed by `tools/bench_ab.py` (ABBA paired
   runs) and `tools/nll_gate.py`.

**Acceptance:** the automated loop produces at least one fused multi-op
subgraph that passes the strict 0-spill gate, real-weight parity, and
end-to-end NLL/greedy checks while beating the current unfused `vein` path by
>5% on the target subgraph and showing a measurable full-pass win.
**Kill:** register pressure / LDS caps force spills or neutral end-to-end
latency across the candidate search space, or search/verification cost
outweighs manual targeted fusion.

### R02 — Autonomous adversarial fuzzer + delta-shrinker for Blood (`compiler/own/` & VM/LLVM/GPU)

**Source:** Automated adversarial compiler and safety-checker fuzzing,
leveraging `vein`'s heavy production use of Blood `0.0.28`, `compiler/own/`,
and the `huaxel/blood` AMDGCN/SPIR-V lowering (`upstream/README.md`).

**Goal:** build a lightweight, low-compute autonomous red-team loop that
generates and mutates Blood programs to find:
1. **Ownership / borrow / effect-checker soundness escapes** — programs that
   typecheck and pass `compiler/own/` but trigger memory-safety errors under
   ASan/UBSan on emitted native code.
2. **Differential miscompilations** — semantic divergences across Blood's
   free multi-oracle matrix: **Blood VM vs. native LLVM (`-O0` vs. `-O3`) vs.
   GPU backends (`AMDGCN` / `SPIR-V` on Mesa lavapipe)**.
3. **Automatic delta-shrinking** — reduce every confirmed failure to a minimal
   standalone `.blood` reproducer with exact compiler version, flags, and
   oracle diff.

Because `anomalyco/blood` does not accept outside PRs (`upstream/README.md`),
the loop outputs crisp upstream issue+reproducer reports and optionally tests
candidate fixes on `huaxel/blood`.

**Acceptance:** fuzzer + shrinker runs unattended on CPU (no GPU cluster
required) and produces reproducible, minimized, previously unknown soundness
or differential bugs (or quantitatively bounds coverage across ownership,
effects, and LLVM/GPU lowering).
**Kill:** generator only produces trivial parser/frontend crashes or
duplicates of already-known limitations after narrowing the grammar and
deduplication signature.

**Status (2027-01-01, release `v0.0.30 #76630ce8`, macOS arm64):** four kinds of valid program refused by the ownership checker, no invalid
program accepted, no miscompilation.

- **Typed generator** (`tools/blood_fuzz_typed.py`, `--families typed`): invents
  structs, enums and linear types, then functions and nested control flow over
  them, tracking moves, live views and pending defers so each program is valid.
  Functions and closures can fail, with `?`, `??`, `catch`, `try`, `defer` and
  `errdefer`; closures can change what they capture. Generic structs, enums and
  functions are used at random types, and arena slices hold elements that own
  memory, are cut into sub-slices, and are read during cleanup.
  A Python model computes the expected result without Blood. About 40% of
  programs get one deliberate violation, which must be refused with the
  diagnostic of the rule it breaks. There are twelve kinds: use after move, move
  on one branch only, write under a live view, view outliving its block, move
  out of an element, move out of a read parameter, aliased `mut` call, a `mut`
  parameter left empty on return or on failure, a linear value lost on failure,
  an arena slice leaving its block, and a write through a sub-slice.
- **Template families:** the other 18, fixed shapes with random parameters.
- **Oracle:** native `-O0`, the VM, `-O3`, ASan and `-O3` + ASan must agree with
  each other and with the model. The VM refuses atomics, so programs that use
  them skip that lane. There is no UBSan lane because `--ubsan` leaves Blood IR
  unchanged (`compiler/codegen/sanitizer.blood`).
- **Controls:** `--self-test` feeds each lane a wrong value and both ASan lanes a
  use-after-free read by Blood code. Run it after every toolchain change.
- **Typed campaign:** 1,500 programs from seed 800000. 839 valid programs
  agreed on every lane (449 of them without the VM) and 661 of 661 violations
  were refused for the right rule. On `v0.0.29`, 1,500 programs from seed 700000
  were also clean, and 150 of each violation kind were refused for the right rule.
- **False refusals:** found in earlier runs; reproducers and upstream links are in
  `upstream/issues/08-ownership-false-refusals.md`. The generator avoids the
  first three so they cannot hide other findings; `known_bugs=True` brings back
  the first two. The fourth (seed 5066) is rare and can still appear.
- **Cleanup sensitivity:** a unit test checks that results change if `defer`
  runs in the wrong order or is skipped on failure, or if `errdefer` never or
  always runs.
- **Rediscovery:** on `v0.0.27` and `v0.0.28`, 200 programs are enough to hit the
  consuming-match refusals fixed by #13383. Compilers built from the commit
  before it (`219e71606`) and from it (`b7012210b`) confirm this: 74 findings
  before, none after, on the same 200 programs.
- **Template campaign:** 360 programs from seed 20000; 348 agreed and 12 of 12
  violations were refused.
- **Disk:** each run uses its own compiler cache, emptied every 60 batches and
  deleted at the end. It peaked at 3.5 GB with ten programs per batch.
- **View-holder gap:** no generated struct or enum has a slice or `view` field, so
  the generator cannot reach holes like the one `v0.0.30` closed in `fd5c117b8`
  (rebinding a local while a view points into its inline storage).
- **Arena blind spot:** ASan does not report a read of arena memory after its
  `provide` block ends; a C helper that kept the pointer read it unnoticed in
  both ASan lanes. For arena slices only a wrong value or a wrong verdict can
  reveal a bug. Memory owned by the elements was not probed separately.
- **Limits:** the typed family has no services, maps, trait-bound generics beyond
  `std.Clone`, or `break`/`continue`, and one error type. Twelve violation kinds do not
  cover the ownership rules, so this is not evidence that the checker is sound.
- **Next:** add `view` and slice fields first, then services, maps and `break`/`continue`, to the typed generator, then AMDGCN/SPIR-V lanes on `fram`.

```sh
# v0.0.28 is upstream's pinned seed compiler; run from the blood checkout.
~/.blood/toolchains/v0.0.28/blood build --release blood.drive.main -o DIR/blood
DIR/blood build --std-store DIR/std-store
# Then, from vein:
python3 tools/blood_fuzz.py --blood-bin DIR/blood --self-test
python3 tools/blood_fuzz.py --blood-bin DIR/blood --families typed --count 1500 \
  --batch-size 10 --seed 800000 --timeout 300 --out-dir OUT
```

## Deferred / skipped (do not queue without a concrete target)

- **Clean-room verified re-implementation of legacy C libraries (2026-12-31):**
  skipped. Crowded landscape (DARPA TRACTOR, C2Rust+LLM lifting), SMT/bounded
  model checking rarely scales to real codecs/parsers/FP math without falling
  back to differential fuzzing, and low synergy with `vein`/Blood (core
  GGUF/BPE/quant primitives already live in `vein/libs/`). Revisit only if a
  specific C dependency in `vein` needs a clean-room Blood port.
