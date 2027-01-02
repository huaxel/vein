# Research goals

What `vein` is trying to find out, where each question stands, and what to run
next. Direction and principles are in [`VISION.md`](../VISION.md). Experiment
details stay in the queues linked below; raw evidence stays in
`ai-inference-bench`.

## Goals

| | Question | Settled when |
|---|---|---|
| **G3 (lead)** | Can an automated search find GPU kernels that hand-tuning missed, without gaming the checks? | It beats a hand-tuned kernel on sealed shapes, or a fixed budget runs out |
| **G1 (test case)** | Can Strix Halo hybrid MoE prefill reach 1.5x the bar at equal quality? | It does, or the remaining gains provably can't add up to it |
| **G2** | How much of the M5 decode gap to the hardware limit is recoverable? | Each lost millisecond has a cause and is fixed or ruled out |
| **Support** | Are the results trustworthy? | Ongoing; only work that protects G1-G3 |

G3 leads because it can give a useful answer either way. G1 supplies real
kernels with a known end-to-end value.

## The bar

The bar is the fastest pinned engine running the **same model file** on the same
machine. Engines that need another weight format are shown for reference, never
as the bar. Quality gates apply before any speed claim.

| Workload | vein | Bar | Ratio | Reference |
|---|---:|---:|---:|---|
| Strix Halo, Qwen4-35B-A3B Q4_K_XL, `pp4096` | 3,814 t/s | Gufo 0.44.0: 3,788 t/s | 1.01x | llama.cpp Vulkan fork: 2,318 t/s |
| M5, Qwen3.6-35B-A3B decode | 57.2 t/s | llama.cpp: 42 t/s | 1.36x | oMLX (MLX 4-bit): 56.9 t/s |
| M5, Gemma-4-26B-A4B decode | 51.6 t/s | llama.cpp: 41.6 t/s | 1.24x | oMLX (MLX 4-bit): 48.4 t/s |

**The Gufo bar is out of date.** Gufo 0.45.0 measured 3,510 t/s at `pp1024` on
2026-12-25; `vein` measured 2,847 t/s there on 2026-12-30, 19% lower. No `pp4096`
figure for 0.45.0 is recorded, so the 1.01x above holds only against 0.44.0.

The two sides of each row come from different sessions, so small differences mean
nothing. On M5, `vein` also converts some weights to Q4 on load. Sources:
[`roofline.md`](roofline.md), [`mac-experiments.md`](mac-experiments.md), and
`20261223-strix-halo-phase1-gufo-bar` in `ai-inference-bench`.

## G3: automated kernel search

**State:** the verifier can tell a real speedup from noise, on public and sealed
shapes, and the driver ranks candidates by it. On CPU test kernels it found a 2%
gain every time. An identical kernel once won by 0.03%, so a win now also needs at
least 0.5%; 300 repeats since then gave no false win. The search can't answer the
question yet:

- The search never sees sealed shapes. `seal.py` generates them outside the repo and
  `final.py` checks the winners once, afterwards. Code running as the same user can
  still read the file, so a real campaign needs a separate account or machine.
- Long, thin matrices took a 3.7x kernel to `FAIL_NOISY` until the verdict judged
  the medians' error instead of the spread of single rounds; `[7,269,347]` is now
  measured and an identical kernel still wins nothing there.
- The verifier covers `gemm` (f32), `rmsnorm`, `exp` and `transpose` across CPU,
  Metal (Apple M5), and ROCm (`gfx1151`, 117/117 `--rocm-device` tests passing;
  [`harness-rocm.md`](harness-rocm.md)). It has no quantized ops or `hc_mix_to`
  oracle yet.

**Pilot on the CPU backend (2027-01-02, this machine):** the whole loop ran
end to end on `gemm_f32` at `[128,128,128]`, `[127,33,65]` and `[256,256,256]`
against a hand-written 4x4 kernel as the baseline. Fourteen proposals in two arms,
the tuner arm being one template at nine `i`/`j` block settings and the structural
arm five rewrites (i-j-t, i-t-j, a 16-block k loop, and two k-unrolled 4x4/4x8
kernels). Every kernel sums k in the same order, so all of them are bit-identical
and only the structure differs. Results: `4x8` 1.384x, `4x8` k-unrolled 1.209x,
`8x4` 1.149x, `4x4` k-unrolled 1.100x as the four public wins; the proposal equal
to the baseline scored 0.997 and was correctly refused a win; the slowest, `1x1`,
scored 0.143. `seal.py` then drew holdouts `[109,61,47]` and `[41,61,23]`, and the
one-shot `final.py` check passed the elite on both, at 1.386x. A rerun of the
same campaign reproduced the whole order (1.381, 1.205, 1.152, 1.101, 0.995,
0.962, 0.785, 0.759, 0.752, 0.512, 0.147, 0.144) and the same four wins, so the
ranking is not a single-run artefact. Two sweep points (`1x8`, `2x8`) came back
`FAIL_NOISY` there: their timing was bimodal (148 against 390 us at
`[128,128,128]`, while a neighbouring kernel held 107.2-111.1), and measuring
per slot showed why: the ring's buffers were separate allocations, so their
relative cache-set offsets differed from session to session (the same buffer ran
158 or 190 us depending on where it landed). With the ring in one 2 MiB-aligned
arena at fixed offsets the same kernel ran 158.3, 159.5 and 158.0 us across three
fresh sessions, all fourteen proposals were measured, and there were five wins:
`4x8` 1.355x, `2x8` 1.246x, `4x8` k-unrolled 1.203x, `8x4` 1.125x, `4x4` k-unrolled
1.094x, with `4x8` passing both holdouts at 1.355x. The tuner arm now runs from
`tools/hillclimb/tune.py` rather than by hand: a `{{IB}}`/`{{JB}}` template plus
the contract's `knobs` block produced 12 proposals, three of them wins (`4x8`
1.334x, `2x8` 1.234x, `8x4` 1.139x), the baseline-equal configuration 0.997 with
no win, and the `4x8` elite passed a fresh sealed check at 1.354x.

**Pilot on the Metal backend (2027-01-02, Apple M5):** the same two-arm loop ran
end to end on `metal_gemm_f32` at `[128,128,128]`, `[127,33,65]` and
`[256,256,256]` (`threads_per_group=256`, GPU-timestamp paired timing) against a
16x16 threadgroup-tiled baseline (`BK=16`, `PAD=0`, `UNROLL=1`). All 17 proposals
passed Tiers 0–3 and were measured (`unmeasured=0`):

- **Tuner arm (`tools/hillclimb/tune.py`, 12 proposals over `BK ∈ {8,16,32}`,
  `PAD ∈ {0,1}`, `UNROLL ∈ {1,4}`):** 6 wins (every `UNROLL=4` point; `PAD=1`
  slightly hurt on Apple Silicon), baseline-equal `bk16_pad0_unroll1` scored
  1.008x with `win=false`; elite `bk16_pad0_unroll4` reached **1.640x** public
  and passed a fresh sealed check (`[127,31,83]`, `[103,79,107]`) at **1.632x**
  (`holdout_win=true`, noise 1.94%).
- **Structural arm (5 rewrites):** `s04_simdgroup_8x8` (32x32 tile, 8 simdgroups
  using hardware `simdgroup_float8x8` MMA) reached **2.548x** public (`win=true`)
  and passed a fresh sealed check (`[17,331,239]`, `[5,733,467]`) at **2.593x**
  (`holdout_win=true`, noise 1.76%); `s02_reg_tile_2x2` (32x32, 2x2 register
  blocking) won at 1.691x; 64x64 4x4 register-blocked kernels (`1.686x` vec4,
  `1.360x` scalar) were refused a win because they regressed on `[127,33,65]`;
  naive 1D scored 1.043x (`win=false`).

The GPU scoring path, `tune.py`, per-shape regression guard, and one-shot sealed
discipline all worked end to end on real M5 hardware, and the structural rewrite
(`simdgroup_float8x8`, 2.593x) beat the tuner-only elite (`1.632x`) on sealed
shapes.

**Pilot on the ROCm backend (2027-01-02, `gfx1151` / AMD Radeon 8060S):**
`harness/tests/run_tests.py --rocm-device` passed **117/117** on the real GPU
(all mutants rejected, 0-spill ELF metadata read from `.hsaco`, calibrated event
timer). Running the same `rocm_gemm_f32` pilot (`threads_per_group=256`,
`subnormal_policy=strict`, `spill_bytes_max=0`, 16x16 LDS-tiled baseline) at
`[128,128,128]`, `[191,97,131]` and `[256,256,256]`:

- **Tuner arm (`tools/hillclimb/tune.py`, 12 proposals over `BK ∈ {8,16,32}`,
  `PAD ∈ {0,1}`, `UNROLL ∈ {1,4}`):** baseline self-check 0.9995 (noise 0.17%),
  baseline-equal `bk16_pad0_unroll1` scored 1.002x with `win=false`; 10/12
  measured, 3 wins — and the opposite LDS hardware signature from Apple M5, with
  `PAD=1` winning every pair (`bk16_pad1_unroll4` **1.122x** > `bk16_pad0_unroll4`
  1.101x; `bk32_pad1_unroll4` 1.071x > `bk32_pad0_unroll4` 0.873x, removing
  32-bank LDS conflicts). The `bk16_pad1_unroll4` elite passed a fresh sealed
  check (`[67,67,47]`, `[47,67,29]`) at **1.121x** (`holdout_win=true`, CoV
  0.066%, noise 0.28%).
- **Structural arm (5 rewrites, tested at `[128,128,128]`, `[127,33,65]`,
  `[256,256,256]`):** all 5 passed with 0 VGPR/SGPR spills; larger tiles
  (32x32, 32x64, 64x64) under-occupied the 20 CUs at 128³ and `[127,33,65]`
  (best `s02_reg_tile_2x2` 1.048x, `win=false`; naive 1D 0.449x). Note also that
  `[127,33,65]` (17 blocks on 20 CUs) was noisy on `gfx1151`, whereas
  `[191,97,131]` (73 blocks) timed at 0.06% CoV.

**Hypothesis:** with a fixed budget, model-proposed structural changes plus a
parameter tuner beat the tuner alone on sealed shapes.

**Next, in order:**

1. Pick the first real R01 target (`hc_mix_to` vs `ssm_in` on `gfx1151`,
   `TODO-62f77e66`), add its oracle to `vein-verify`, and run the three-arm
   campaign ([R01](research-experiments.md)).

**Kill:** the budget fixed before the campaign runs out with no sealed-shape win
that the verifier accepts and a repeat run confirms.

## G1: Strix Halo prefill

**State:** unlikely. Faster dense and MoE kernels alone can't get there.

1.5x Gufo 0.44.0 means a 721 ms pass at `pp4096`. A faster current Gufo would make
the target harder. The traced pass takes 1,082 ms: 756 ms
in dense and MoE kernels (23.58 TFLOP, about 31 TF) and 326 ms in everything else.

| Dense + MoE rate | Full pass, rest unchanged | vs Gufo | Cut needed in the rest for 1.5x |
|---|---:|---:|---:|
| 31 TF (today) | 1,082 ms | 1.00x | impossible |
| 41 TF (best dense kernel today) | 901 ms | 1.20x | 55% |
| 54.5 TF (measured hardware limit) | 758 ms | 1.43x | 11% |

Removing everything except the dense and MoE kernels gives 1.43x over today, so
neither half is enough alone. This assumes the same amount of matrix work and
covers `pp4096` only.

**Already ruled out:** fusing MoE gate/up into down (RF-05, at most 0.03% of the
pass from traffic) and switching dense shapes to existing Blood kernels (RF-06).

**Best case:** with today's kernel layout the 326 ms can't go below about 221 ms, so
1.5x needs dense and MoE to average 47.2 TF. Two untested layout changes could lower
that to 43.5-45.0 TF. A realistic estimate is 1.27x. These figures are modelled, not
measured; see [`prefill-floor.md`](prefill-floor.md).

**Next, in order:**

1. Measure `vein` against a pinned current Gufo in one session, interleaved, at 1,024
   and 4,096 tokens.
2. Try GDN doing its own convolution (`gk_gdn_unconv`), worth up to 36 ms per pass.

**Kill:** the best-case total is above 721 ms at the fastest average rate that dense
and MoE kernels can be shown to reach. At 41 TF it is 796 ms today, or about 755 ms
with both layout changes.

## G2: M5 decode gap

**State:** open. Qwen3.6 decode takes 17.5-18.8 ms per token against a limit of
10.5-13.0 ms; Gemma-4 takes 19.4-20.5 ms against 9.3-11.5 ms.

**Next:** on a quiet host, split one token's time into weight reads, unpacking,
attention, GDN and gaps between dispatches. Then pick from the open items below.

**Kill:** stop on a model when no remaining cause is worth 3% of a token.

## Open items by goal

| Goal | Items |
|---|---|
| G3 | R01 |
| G1 | Fresh Gufo comparison; GDN convolution change |
| G2 | RF-14 (Qwen3.6 part), E41 |
| Support | R02; R03 is done |
| Parked | RF-13, RF-15, RF-16, RF-17 (same as E14), E26, E33, E35, E42 |

Parked items may be useful but don't answer a current goal. Starting one means
first saying which goal it serves, or changing the goals.

Queues: `R` in [`research-experiments.md`](research-experiments.md), `E` in
[`mac-experiments.md`](mac-experiments.md), `RF` in
[`roofline.md`](roofline.md#6-task-inventory).

## Starting an experiment

Write these five lines in its brief before any code:

```
Goal:        G1, G2, G3 or support
Hypothesis:  <change> improves <metric> because <mechanism>
Ceiling:     best possible end-to-end gain; stop if it is below the gate
Test:        command, baseline, quality gate
Kill if:     <number>
```

When it ends, record the verdict in its queue and update the goal's state here.
Todos hold only work that is ready to start.
