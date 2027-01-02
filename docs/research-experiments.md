# Research experiment queue

Longer-horizon, cross-platform, and compiler research bets for `vein` that sit
outside the Mac-only Metal kernel queue ([`docs/mac-experiments.md`](mac-experiments.md)).
Each item has a bounded first slice, a fixed correctness oracle, and explicit
kill criteria so it can be run in its own worktree and promoted or dropped on
measured evidence. [`research.md`](research.md) says which goal each item serves
and what to run next.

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
| R01 | Automated kernel search campaign (`gfx1151`) | `tools/hillclimb/`, `harness/`, `blood_gpu/` | L | G3: does search beat hand-tuning? | An oracle for the target op in `vein-verify` (`hc_mix_to` vs `ssm_in`) | IN PROGRESS (ROCm backend proven on real `gfx1151`: 117/117 `--rocm-device` tests and `rocm_gemm_f32` pilot with `bk16_pad1_unroll4` 1.121x sealed win; next: pick target and add op oracle) |
| R02 | Differential fuzzer + delta-shrinker for Blood (`compiler/own/` and VM/LLVM/GPU) | `tools/blood_fuzz.py`, `tools/test_blood_fuzz.py`, `huaxel/blood` (`upstream/README.md`) | M | compiler soundness | local Blood `0.0.28`; GPU lanes need `fram` | IN PROGRESS (typed generator with reference model; nine false refusals found, no unsoundness or miscompilation; first GPU slice: model-verified integer kernels 284/284 ops on lavapipe, RADV and gfx1151, 200/200 kernels on lavapipe and RADV, 50/50 on gfx1151, no compiler bug; floats since: 90/90 kernels on three lanes, ~1 in 4 carries one; next: services, maps and `break`/`continue`) |
| R03 | Machine-checked equivalence for GGUF quant math: dequant (Q4_K/Q5_K/Q6_K/Q8_0), the row-dot reference budget, and the gfx1151 lowering | `tools/quant_equiv.py`, `tools/quant_crosscheck.py`, `tools/quant_dot.py`, `tools/quant_fuzz.py`, `tools/quant_gpu_ref.py`, `tools/ggml_dequant.c`, `docs/quant-equivalence.md`, `libs/gguf_quant/` | M | bit-exact quant parity | z3 binary (`nixpkgs#z3`); `libggml-base` for the anchor; `fram` (gfx1151) for the lowering lane | DONE (69/69 SMT lemmas, 7/7 proof controls, model ≡ Blood at -O0 and -O3 ≡ upstream ggml over 231,264 values, 7/7 cross-check controls, 6/6 row-dot budget cases in both lanes, derived gate with ≥2x headroom over 8 widths and 3/3 controls, boundary-dense corpus over 153,600 values with 4/4 reach controls, gfx1151 lowering 74/74 checks with 49,152 oracle weights equal to the model; `just quant-equiv`, `just kernels-verify-remote`; one encoder bug found and fixed) |

---

## Detailed briefs

### R01 — Automated kernel search campaign (`gfx1151`)

**Source:** AMD ROCm Hyperloom / KernelForge (MIT: long-horizon agent loop with
immutable measurement drivers and `rocprof-compute` counter feedback).

```
Goal:        G3
Hypothesis:  model-proposed structural changes plus a parameter tuner beat the
             tuner alone, because the remaining losses are structural
Ceiling:     about 3% of pp4096 for the first target (below); the campaign is
             judged on the kernel, not on the full pass
Test:        same target, budget and verifier for three arms: tuner only, random
             structural edits plus tuner, model proposals plus tuner; the
             hand-tuned kernel is the baseline
Kill if:     the budget runs out with no sealed-shape win larger than the spread
             of the baseline timed against itself
```

**First target:** undecided between `hc_mix_to` ([8192,256], 78 calls, 64.3 ms) and
`ssm_in` ([12288,2048], 30 calls, 172.0 ms). Memory traffic limits the saving on
`hc_mix_to` to about 30 ms of the 1,082 ms pass. At 41.0 TF, the best dense rate so
far, `ssm_in` would save about 21 ms, and a GDN layout change may take most of that.
The baseline for `hc_mix_to` is Gufo's kernel: the Blood port that is now the default
measured 1.33-1.53x slower in one contended run. Repeat that run on a quiet GPU
before choosing. See [`hcmix-profile.md`](hcmix-profile.md).

**Not a target:** fusing MoE gate/up into down. RF-05 in
[`roofline.md`](roofline.md) bounds its traffic saving at 0.03% of `pp4096`.

**Needs first:** ROCm launch in `vein-verify`, an oracle for this op, and a place to run
where a bad kernel can do no harm. Order
and reasons are in [`research.md`](research.md#g3-automated-kernel-search). Fix
the budget and win margin before the first proposal.

**Acceptance:** a kernel that passes the 0-spill gate, real-weight parity and the
NLL/greedy checks and beats the hand-tuned kernel on sealed shapes. Report all
three arms, including failures.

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
- **Next:** add services, maps and `break`/`continue` to the typed generator, then
  other kernel shapes to the GPU generator.
**GPU lanes (`tools/blood_fuzz_gpu.py`, 2027-01-01, `blood 0.0.28 #27e34842`,
GPU fork `v0.0.28-gpu.1` of `huaxel/blood:feat/cli-cpu-flag` — the pinned fork,
not upstream `dev` — on `fram`/`gfx1151`):** the first GPU slice of the oracle
matrix. It fuzzes small compute kernels against a Python model on three lanes:
SPIR-V on Mesa lavapipe (CPU software Vulkan, no GPU lock), the same SPIR-V
modules on RADV, Mesa's Radeon driver (opt-in via `--lane radv`), and AMDGCN on
`gfx1151` through HIP. Both hardware lanes run inside
`flock /tmp/vein-gpu.lock`.

- **Subset:** `i32`/`u32`/`i64`/`u64` add, subtract and multiply under
  `@overflow(wrap)`, bitwise and/or/xor/not, shifts whose amount the source
  masks with `& (width-1)`, signed comparisons on `i32`/`i64` and unsigned on
  `u32`/`u64`, widening/truncating/bitcast casts, `while` loops of 1 to 8
  trips and `if`/`else` branches, nested up to two deep, and `std.gpu.ld_i32` reads at an
  index the source masks with `& (words-1)`. Each work item writes only
  `out[gid]`. Half of the programs also carry a **float section**: `f32` add,
  subtract, multiply, divide, negate and absolute value, ordered comparisons, and
  `from_bits`/`to_bits` round trips. Floats are admitted only under a rule that
  makes the answer unique: inputs are finite patterns (so no NaN arrives), a
  result that would be NaN - `inf - inf`, `inf * 0`, `0 / 0` - is refused and the
  case redrawn, and every multiply passes through a `to_bits`/`from_bits` barrier
  so a fused multiply-add cannot change the rounding. A float section always ends
  with a division and a multiply whose bits go straight into the digest, because
  a last-bit difference in an intermediate is otherwise rounded away and the
  section would test nothing. No integer division or remainder (`%` on negative
  operands is the kind of result Blood may leave undefined), no shift amount at
  or past the width (poison in LLVM), and no integer <-> float conversion:
  `fptosi` on an out-of-range value is exactly what the SPIR-V issue leaves open.
- **Model:** a Python expression tree that both emits the Blood text and
  evaluates itself, so the expected output never comes from Blood. Its semantics
  are the ones Blood shows on the CPU with `@overflow(wrap)`: wrapping
  add/sub/mul/neg, widening casts that extend by the source's signedness
  (`i32(-1).to_u64()` is all ones), truncating `i64->i32`/`u64->u32`, bitcast
  same-width casts, arithmetic `>>` on signed types, and signed `<` on `i32`.
  Float values are their bit patterns, and `f32` arithmetic is done exactly in
  rationals and rounded once to binary32, ties to even, so no double rounding
  can hide: it reproduces every value Blood printed on the CPU, including
  `3/7` = `0x3EDB6DB7`, overflow to `+inf`, subnormal preservation and the sign
  of a zero result.
- **ABI:** fixed and shared by both runners (`tools/spv_kernel_run.c`,
  `tools/hip_kernel_run.cpp`): `@kernel("name") pub fn f(a: u64, out: u64, n: i32)`
  with `a` at binding 0 (SPIR-V) or a device pointer (HIP), `out` next, and `n`
  as one `i32`. Every buffer carries a 64-word guard band and the output payload
  starts as `0x7fc0dead`, so an unwritten slot and a write past the end are both
  visible. Kernels are batched eight per Blood package and dispatched one entry
  point at a time, so a batch costs one compile per lane.
- **Oracle checked against Blood itself (`--cpu`):** every lane compares a
  device against the Python model, so a wrong model would turn a correct compiler
  into a finding or hide a real one. `--cpu N` rewrites the same statements into
  a host program - `std.gpu.ld_i32(a, i)` becomes `xs[i]`, the store becomes
  `outv[gid] = …` - runs it natively with `@overflow(wrap)`, and requires the
  model to agree word for word. 100/100 programs from seed 900000 agree, and
  `--self-test` runs one such program as a control. Blood traps on integer
  overflow without that attribute, which is why the host copy carries it.
- **Live code:** loop bounds, conditions and most operands depend on loaded data,
  and every top-level local is folded into the stored word. This matters: an
  earlier generator passed 200/200 while the optimizer removed the loop from all
  128 kernels that had one. A campaign now counts loops and branches in the
  compiled SPIR-V or ISA, and one of 20 or more kernels fails if none survive.
- **Controls (`--self-test`), every lane:** a correct case passes; a perturbed
  expected word, a skipped store and a store at `gid + n` are each caught. Seven
  seeded miscompiles (seven integer, one `f32`), applied to the compiled source
  but not to the model, must each give a mismatch. The shrinker must then reduce one of them; it goes from
  size 407 to a single store of one shifted load. One native program must also
  agree with the model, so a broken oracle fails the controls.
- **Sensitivity (model only, 200 kernels from seed 900000):** how many kernels
  containing the construct change output under each seeded miscompile. The
  earlier generator scored 29/84, 11/73, 3/67, 0/114, 0/114 and 17/128 on the
  first six.

  | Seeded miscompile | Detected |
  | --- | --- |
  | signed `>>` lowered as logical | 76/129 |
  | signed compare lowered as unsigned | 44/65 |
  | `<=`/`>=` lowered as `<`/`>` | 33/74 |
  | sign extension lowered as zero extension | 193/200 |
  | 64-bit multiply done in 32 bits | 141/180 |
  | loop runs one trip short | 156/168 |
  | branch arms swapped | 148/155 |
  | `a / b` lowered as `a * (1/b)` | 54/90 |
- **Semantics probe (`--ops`):** 284 single-operation kernels (every operator,
  cast, comparison and unary op at every type against 0, 1, the signed minimum
  and maximum, all ones and an alternating pattern) over a dense edge-case input.
  284/284 agree with the model on lavapipe, on RADV and on `gfx1151`.
  64-bit results are folded to 32 bits, so their high halves are checked too.
  A Vulkan lane also fails if the device it reaches is not the one it asked for
  (llvmpipe for `spv`, a `RADV` device name for `radv`), so a missing ICD
  cannot quietly turn one lane into the other.
- **Campaign:** no mismatch on any lane. Lavapipe: 200 kernels from seed 900000
  and 200 from seed 1700000. RADV: 200 from seed 900000 (11.0 s, slowest dispatch 3.8 ms to compile and
  1.4 ms on the device) and 50 from seed
  900000 alongside lavapipe and `gfx1151`. `gfx1151`: 50 from seed 900000.
  Loops survive compilation in 149 of 200 SPIR-V kernels and 33 of 50 AMDGCN
  ones. Every lane agreed with the model on every kernel it ran; no compiler bug
  found on any of the three backends.
- **Float campaign:** 90/90 kernels agree on lavapipe, RADV and `gfx1151`
  (20.2 s), 21 of them carrying a float section, and `--cpu` confirms the model
  equals Blood's x86 build on every program it was asked about. Only about one
  seed in four keeps its float section: a result whose bits a device may differ
  on sends the case back to an integer program, which is why the count is 21 and
  not 45. Getting there required two deliberate
  exclusions, each measured rather than assumed:
  - **Subnormals.** A subnormal times two returns zero on llvmpipe and RADV and
    keeps `0x00000002` on `gfx1151` and x86; Vulkan does not require denormal
    preservation. Before excluding them the same corpus failed 26 of 60 on
    lavapipe.
  - **The sign of a zero.** `(-2^-126) * 0.0` gives `-0.0` on x86 and on AMDGCN
    but `+0.0` on both Vulkan devices. The module is not the problem:
    `spirv-dis` shows the `OpFMul` intact, and Vulkan only fixes the sign of a
    zero when the module declares `OpExecutionMode SignedZeroInfNanPreserve`,
    which these modules do not. Both cases are saved as
    `blood_gpu/fuzz-repro/spirv-zero-sign/` with the per-lane table, and are
    refusable defaults (`--float-denormals`, `--float-signed-zeros` bring them
    back) because a device is entitled to differ, so no compiler bug is claimed.
- **One stall, not reproduced:** a three-lane run of 50 kernels had one RADV
  dispatch exceed 60 s (seed 900041, reported as an error, so the run failed).
  The shrunk kernel, rebuilt from its reproducer, then took 1.1 ms to compile and
  0.2 ms to dispatch, and 50 RADV kernels from the same seed ran in 3.2 s. The
  host was carrying a load average above 6 from unrelated work, so contention is
  the likely cause, but that is unproven. Both runners now report
  `pipeline_ms`/`dispatch_ms` and a phase marker before each blocking call, and
  a campaign prints the slowest dispatch per lane, so the next stall says whether
  the driver's compiler or the device was responsible.
- **Skips:** a run passes only if each lane that could be set up compared every
  kernel. A dispatch that finds no device is a skip and fails the run; a lane
  that could not be set up is named in the result as having proved nothing.
- **Generator bug found and fixed:** the first lavapipe campaign had 16 mismatches
  in 200. The generator wrote the signed minimum as `-2147483647i32`, so the
  source and the model disagreed; the one traced in full (seed 900000) also gave
  the device's answer on the CPU. All 16 seeds passed once it was fixed.
- **GPU-free tests:** `tools/test_blood_fuzz_gpu.py` (60 tests), part of
  `just check`, covers the model, generator validity, a minimum detection rate
  per seeded miscompile, the shrinker, the skip rules, the lane list and per-lane
  ICD, and the host program the `--cpu` check runs (nothing device-specific
  survives, every input word is bound exactly, nested calls rewrite whole).
- **Limits:** one kernel shape (a single input buffer, a single output slot per
  work item, one scalar), no atomics, no shared memory, no wave or WMMA ops, and
  no `break`/`continue`. Floats are `f32` only, with no integer <-> float
  conversion, and the two exclusions above keep subnormal and zero results out of
  the corpus, so it says nothing about them. Eight seeded miscompiles do not
  represent every backend bug, and the weakest two are boundary compares and
  signed shifts. `--cpu` runs the same statements natively, but
  it compares the model with Blood rather than with an independent
  specification, so a mistake Blood and the model share stays invisible; the two
  are separated only by the hand probes and `--ops`. Runs used `~/.blood/bin/blood` = `v0.0.28-gpu.1`; the pinned fork differs from
  upstream `dev`, so a clean result here is not evidence about upstream's
  AMDGCN/SPIR-V lowering. RADV is Mesa's Radeon driver: it is the compiler a
  Vulkan app meets on this GPU, but it is not AMD's own AMDVLK or the HIP path
  the `hip` lane covers. RADV is opt-in, so the default run still costs no GPU
  time.
- **Not run:** UBSan/ASan on GPU (Blood instruments only linked C), AMDVLK or
  the vendor Vulkan driver, and any campaign beyond those above.

```sh
# v0.0.28 is upstream's pinned seed compiler; run from the blood checkout.
~/.blood/toolchains/v0.0.28/blood build --release blood.drive.main -o DIR/blood
DIR/blood build --std-store DIR/std-store
# Then, from vein:
python3 tools/blood_fuzz.py --blood-bin DIR/blood --self-test
python3 tools/blood_fuzz.py --blood-bin DIR/blood --families typed --count 1500 \
  --batch-size 10 --seed 900000 --timeout 300 --out-dir OUT
# GPU lanes (opt-in; needs a GPU-capable compiler, Nix and, for HIP, the GPU lock):
python3 tools/blood_fuzz_gpu.py --self-test            # device controls, both lanes
python3 tools/blood_fuzz_gpu.py --ops                 # model semantics vs each device
python3 tools/blood_fuzz_gpu.py --cpu 100             # model vs Blood on the host (no GPU)
python3 tools/blood_fuzz_gpu.py --campaign 200 --lane spv
python3 tools/blood_fuzz_gpu.py --campaign 50  --lane hip --seed 900000
python3 tools/blood_fuzz_gpu.py --campaign 200 --lane radv   # opt-in, needs the GPU lock
# or: just fuzz-gpu, and just fuzz-gpu-run --campaign 200 --lane spv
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
