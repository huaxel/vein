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
| R02 | Differential fuzzer + delta-shrinker for Blood (`compiler/own/` and VM/LLVM/GPU) | `tools/blood_fuzz.py`, `tools/test_blood_fuzz.py`, `huaxel/blood` (`upstream/README.md`) | M | compiler soundness | local Blood `0.0.28`; GPU lanes need `fram` | IN PROGRESS (typed generator with reference model; nine false refusals found, no unsoundness or miscompilation; next: services, maps, `break`/`continue`) |
| R03 | Machine-checked equivalence for GGUF quant math: dequant (Q4_K/Q5_K/Q6_K/Q8_0), the row-dot reference budget, and the gfx1151 lowering | `tools/quant_equiv.py`, `tools/quant_crosscheck.py`, `tools/quant_dot.py`, `tools/quant_fuzz.py`, `tools/quant_gpu_ref.py`, `tools/ggml_dequant.c`, `docs/quant-equivalence.md`, `libs/gguf_quant/` | M | bit-exact quant parity | z3 binary (`nixpkgs#z3`); `libggml-base` for the anchor; `fram` (gfx1151) for the lowering lane | DONE (69/69 SMT lemmas, 7/7 proof controls, model ≡ Blood at -O0 and -O3 ≡ upstream ggml over 231,264 values, 7/7 cross-check controls, 6/6 row-dot budget cases in both lanes, derived gate with ≥2x headroom over 8 widths and 3/3 controls, boundary-dense corpus over 153,600 values with 4/4 reach controls, gfx1151 lowering 74/74 checks with 49,152 oracle weights equal to the model; `just quant-equiv`, `just kernels-verify-remote`; one encoder bug found and fixed) |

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

**Status (2027-01-01, release `v0.0.30 #76630ce8`, macOS arm64):** nine kinds of valid program refused by the ownership checker, no invalid
program accepted, no miscompilation.

- **Typed generator** (`tools/blood_fuzz_typed.py`, `--families typed`): invents
  structs, enums and linear types, then functions and nested control flow over
  them, tracking moves, live views and pending defers so each program is valid.
  Functions and closures can fail, with `?`, `??`, `catch`, `try`, `defer` and
  `errdefer`; closures can change what they capture. Generic structs, enums and
  functions are used at random types, and arena slices hold elements that own
  memory, are cut into sub-slices, and are read during cleanup. Structs and enums
  hold `view` and slice fields, which are replaced, rewritten directly or through
  a `mut` call, copied out, and read during cleanup. Structs also hold fixed-size
  arrays, whose elements and ranges are viewed, and `mut` calls store a view of one
  struct in another.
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
- **Typed campaign:** 1,500 programs from seed 900000. 916 valid programs agreed on
  every lane (456 of them without the VM), 583 of 583 violations were refused for
  the right rule, and one valid program was refused (false refusal 8). Separately,
  150 each of the three view violations were refused for the right rule.
- **False refusals:** found in earlier runs; reproducers and upstream links are in
  `upstream/issues/08-ownership-false-refusals.md`. The generator avoids 1 to 3,
  5 to 7 and 9 so they cannot hide other findings; `known_bugs=True` brings back all of
  those but 3. 4 (seed 5066) and 8 (seed 900666) are rare and can still appear.
- **Shared messages:** findings with the same message are counted as duplicates, but
  7 and 8 share one and differ in cause. `duplicate_summaries` lists their seeds.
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
- **Sensitivity to `fd5c117b8`** (the ownership hole closed in `v0.0.30`): the
  compiler built from the commit before it accepts and runs 72 of 100 programs that
  replace a struct after a `mut` call stored a view of it elsewhere, while that view
  is still read. The compiler built from the fix refuses all 100 for the right rule.
  The accepted programs compute the expected value, and ASan reports nothing on the
  one checked, so this shows a broken ownership rule, not memory corruption.
- **Arena blind spot:** ASan does not report a read of arena memory after its
  `provide` block ends; a C helper that kept the pointer read it unnoticed in
  both ASan lanes. For arena slices only a wrong value or a wrong verdict can
  reveal a bug. Memory owned by the elements was not probed separately.
- **Limits:** the typed family has no services, maps, trait-bound generics beyond
  `std.Clone`, or `break`/`continue`, and one error type. Twelve violation kinds do not
  cover the ownership rules, so this is not evidence that the checker is sound.
- **Next:** add services, maps and `break`/`continue` to the typed generator, then AMDGCN/SPIR-V lanes on `fram`.

```sh
# v0.0.28 is upstream's pinned seed compiler; run from the blood checkout.
~/.blood/toolchains/v0.0.28/blood build --release blood.drive.main -o DIR/blood
DIR/blood build --std-store DIR/std-store
# Then, from vein:
python3 tools/blood_fuzz.py --blood-bin DIR/blood --self-test
python3 tools/blood_fuzz.py --blood-bin DIR/blood --families typed --count 1500 \
  --batch-size 10 --seed 900000 --timeout 300 --out-dir OUT
```

### R03 — Machine-checked equivalence for GGUF block-dequant math

**Source:** the reframed version of the skipped clean-room proposal: prove the
quantized-inference kernels `vein` already ships instead of rewriting legacy C.

**Goal:** machine-check, for all block bytes and element indices, that the
Q4_K/Q5_K/Q6_K/Q8_0 dequant formulas in `libs/gguf_quant` equal an independent
ggml layout spec, including identical rejection of non-finite scales, and that
the f64 expression tree never rounds (all scaled intermediates below `2**53`).

**Method:** `tools/quant_equiv.py` emits quantifier-free bit-vector queries
(55-bit values scaled by `2**24`) to the external z3 binary. The proof is
compositional: 32 f16 exponent lemmas, 8 packed-scale unpack lemmas, 8+8+8+1
code-extraction lemmas, 4 exactness-bound lemmas, and an exhaustive
800-position index-table check. `--self-test` mutates one production rule per
control and requires a sat counterexample.

**Result:** 69/69 lemmas unsat, 7/7 controls sat, in ~13 s wall (z3 5.5.0).

**Second stage (model fidelity):** a proof about a hand-written encoder shows
nothing if the encoder drifted from the code. `tools/quant_crosscheck.py` runs
the shipped `libs/gguf_quant` functions natively, in **both build modes** — the
-O0 lane prints and is compared per value, the -O3 lane asserts the same
expected values because Blood strips `dbg` from release builds — and compares
them with the model on the same input, in the scaled-integer domain: all 63,488
finite binary16 patterns plus 9 blocks x 256 elements per K-quant format and
9 x 32 for Q8_0, 77,088 values per lane. Its first run failed: normal binary16
scales decoded to half the correct value because the IEEE hidden bit was added
inside 10-bit arithmetic, so the
`f16` lemma had been vacuously true for every normal exponent. The encoder was
fixed, the old form became a mutation control, and `f16_hidden` is now caught.
An independent unit-test leg also compares the model with `tools/quant_oracle.py`.

**Third stage (spec anchor):** links 1 and 2 both compare against a layout spec
read out of the ggml definitions; if that reading were wrong the proof would
still pass. `tools/ggml_dequant.c` links `libggml-base` from the installed
llama.cpp and calls `dequantize_row_q4_K/Q5_K/Q6_K/Q8_0` and
`ggml_fp16_to_fp32` on the same corpus. f16 matches bit-exactly; the dequant
lanes assert a derived float32 bound (`4 * 2**-24 * (|T2| + |T3|)`) rather than
a flat tolerance, with the worst observed error at 0.24 of the bound.

**Fourth stage (row-dot budget):** the value production gates GPU kernels with
is the row dot, which rounds in binary64. `tools/quant_dot.py` shows every
product is exact (R03's `2**53` bound), so only the n-1 additions round, and
compares the shipped reference against exact `Fraction` arithmetic:
`|fl(sum) - sum| <= gamma_(n-1) * sum|p|`. All six cases (32 to 4096 terms)
are inside budget at 5.6e-04 to 4.3e-03 of it, and the budget is at most
2.3e-10 of the `routed_ok` gate — so that gate measures the kernel, not the
reference. A perturbation control of four budgets is caught in every case, and
the release lane re-asserts the same budget in the optimized build.

**Fifth stage (is the constant itself right?):** bounding the reference says
nothing about whether `4*mag/2048` suits the kernel. `tools/quant_dot.py` now
also derives it from the gated kernel's precision model — f16 weight rounding
(2**-11) plus f32 accumulation (gamma_(n-1), 2**-24) plus the f32 store — so the
constant is exactly four times the f16 rounding floor. Across the eight widths
vein runs at (256 to 8192) the kernel needs 5.0e-04 to 9.8e-04 of `mag` against
the 2**-9 gate, i.e. 3.88x to 2.00x headroom, and the gate stays valid up to
24,540 terms. The same derivation marks the boundary: the Metal down kernels
take a `half` destination cooperative tensor, so they accumulate in f16 and the
bound is already vacuous at K=5632 — those are graded by real-weight Metal
parity, not by `routed_ok`. The premise is read out of
`shaders/routed_q4k.comp` (f32 output, f16 staging, f32 accumulator), so the
check fails if the kernel's precision model changes.
Details and limits in [`quant-equivalence.md`](quant-equivalence.md).

**Sixth stage (does the corpus reach the boundaries?):** every earlier link is
a statement about the values it ran on, so `tools/quant_fuzz.py` builds a corpus
dense at the branch boundaries the model has — a scale vocabulary from both
zeros through the smallest normal to the largest finite value, a packed
scale/min vocabulary, and quant-byte patterns — combined with five strategies
(full vocabulary, sparse single element, alternating nibble phase, uniform
random with finite scales, mutation of an earlier block), with the scale field
swept by block index so each boundary appears under every strategy. Four
controls plant a deviation in a block class the fixed corpus provably does not
contain: the tool asserts the fixed corpus has zero such blocks *and* that the
comparison reports the planted mismatch, so if the fixed corpus ever reaches one
the control fails instead of proving nothing. Result: 153,600 values agree
(76,800 through the shipped code, 76,800 through upstream ggml), worst model
difference 0, worst ggml difference 0.250 of the derived float32 bound, 4/4
controls caught. No new disagreement found, so this stage buys coverage; what
stays proved is still the SMT side.

**Seventh stage (the lowering, on gfx1151):** with `fram` back, the AMDGPU code
objects were run on the hardware vein targets. `just kernels-verify-remote`
rsyncs the tree, builds the pure-Blood kernels there, and
`blood_gpu/verify_pure.sh` compares each code object's output with a
double-precision dequant reference inside `blood_gpu/native/run_native.cpp`:
74 checks pass, 0 fail (and the lane now fails on a Gufo fallback, after the Q5_K
gate layer was found to have been graded as a fallback all along — the chain
passes with the same `ulp_diffs=8` once the real kernel is mapped), including q4kgemm (max_err 5.44e-05 against mag
2.04e+03), q6kgemm (2.11e-04 of 7.09e+03) and the f16 variants. Because the
reference is the oracle, `tools/quant_gpu_ref.py` transcribes it and its
xorshift corpus, reproduces the `max_mag` fingerprint the hardware printed on
both shapes (2.04e+03 and 7.09e+03), and shows all 49,152 reference weights
equal the proved model exactly, with one caught model mutation per format. So
the chain is closed on hardware: code object output ≡ harness reference ≡
proved model ≡ ggml. The Vulkan lowering has its own hardware run:
`just kernels-verify-vulkan-remote` puts the cooperative SPIR-V kernels through
RADV on the same gfx1151 (12/12 pass), so the SPIR-V path is checked on a GPU
instead of only on lavapipe. Two boundaries: the quant kernels are `wmma`
kernels that exist only in the AMDGCN lowering, so the dequant itself has no
SPIR-V form to compare, and the check is a tolerance comparison over the shapes
that script lists.

**Eighth stage (the derived gate, on a real kernel):** link 5 derived
`routed_ok`'s constant from a precision model but never ran the kernel it grades
here. `tools/synth_routed_gguf.py` writes a GGUF with one synthetic 3-D Q4_K
expert tensor, so `just routed-probe-remote` can run `shaders/routed_q4k.comp`
on gfx1151 without a model download. At K=2048 the kernel spends 2.2% of the
derived budget (worst |err|/Σ|wx| = 4.25e-5 against 1.95e-3), 512/512 samples.
The domain edge showed up in the same run: with the largest finite binary16 in
the scale field, dequantised weights reach 6.6e7, 1008x the f16 maximum, the
`shared float16_t` staging overflows and 458 of 512 outputs are NaN. That is
outside the derivation's premise (f16 rounding, not f16 range) and real scales
sit near 1e-3, so it is a boundary rather than a regression. It also exposed a
reporting bug, now fixed: NaN never exceeds a running maximum, so the failing run
printed a reassuring 7.55e-5 beside FAIL. `routed_probe.blood` now counts
non-finite sampled outputs. The sweep was then run at every width vein uses
(`just routed-widths-remote`): K = 256, 512, 1024, 2048, 4096, 5632, 8192 all
pass (and all four shipped variants — v1 BM=64, v2 BM=64/128/256 — pass at
3.31e-5 to 4.25e-5, while the boundary corpus fails both versions, so the f16
limit is the staging rather than a variant), at 9.52e-5 down to 1.76e-5 of `mag`, i.e. 20x to 111x inside the gate. The
measured error falls as 1/sqrt(K) (5.4x over the range against 5.66x predicted)
while the derived bound rises, so the worst-case margin (3.88x down to 2.00x) and
the real margin (20x up to 111x) move in opposite directions.

**Ninth stage (the Metal oracle):** Metal parity numbers come from
`just check-metal`, which grades the shipped `q_gemv_*` kernels against
references inside `tools/metal_check.m`. `tools/quant_metal_ref.py` transcribes
`ref_q6k_row` (half/quarter/lane addressing, a third formulation) and shows all
7,424 weights over 29 blocks equal the proved model, with directed extremes and a
caught mutation. So the Metal parity suite's oracle is the same arithmetic as the
proof. Two limits: the transcription is anchored by agreement with the model
rather than by reproducing a printed number, so a change to `ref_q6k_row` would
drift instead of failing, and `ref_iq4xs_row` has no proved counterpart because
link 1 covers Q4_K/Q5_K/Q6_K/Q8_0 only.

**Kill (if revisited):** a format whose scale/accumulation path cannot be
expressed exactly in the scaled integer domain (e.g. row-dot accumulation,
which is tolerance-gated instead).

**Status (2027-01-01):** DONE. Chain: shipped code ≡ model (executed), model ≡
layout spec (proved), spec ≡ upstream ggml (anchored), row dot inside a derived
budget (exact arithmetic), kernel gate derived from the shader's accuracy model,
a boundary-dense corpus that states what it reaches beyond the fixed one, and the
gfx1151 lowering checked on hardware against an oracle anchored to the proof.
`just check` runs the plumbing tests only; `just quant-equiv` runs every stage
with controls and needs z3, plus `libggml-base` for the anchor (skipped
automatically when absent).

---

## Deferred / skipped (do not queue without a concrete target)

- **Clean-room verified re-implementation of legacy C libraries (2026-12-31):**
  skipped. Crowded landscape (DARPA TRACTOR, C2Rust+LLM lifting), SMT/bounded
  model checking rarely scales to real codecs/parsers/FP math without falling
  back to differential fuzzing, and low synergy with `vein`/Blood (core
  GGUF/BPE/quant primitives already live in `vein/libs/`). Revisit only if a
  specific C dependency in `vein` needs a clean-room Blood port. The narrow
  quant-math reframe is R03 above.
