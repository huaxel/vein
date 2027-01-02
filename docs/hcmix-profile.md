# hc_mix_to on gfx1151: what the 64.3 ms is

The pp4096 pass spends 64.3 ms in the fused four-stream gate/SiLU projection
hc_mix_to, [8192,256] by [n,256] for 78 calls, at 20.8 TF. This note asks how
much of that a better kernel could recover. It is an argument over the trace in
[roofline.md](roofline.md), two code objects, and one provisional microbenchmark;
nothing here was re-measured after the GPU stalled (see the next section).

## The status of every number here

The 2027-01-01 pre-stall numbers below are preserved for reference; **quiet-GPU
re-measurements on 2027-01-02 (section 4b)** now confirm the Blood-vs-Gufo
ratio in two independent runs (`1.410x` and `1.470x`, production-weighted
`0.87–0.88 ms/call` for Gufo vs `1.24–1.28 ms/call` for Blood), the full
`pp4096` pass delta (`+23.4 ms/pass` mean ABAB), and the rank-512/1024 split.
The host already routes to Gufo by default (`26cb6d4`, `VEIN_BLOOD_HCMIX=1`
opt-in). Only the `rocprofv3` hardware counters for the LDS question (section 5)
remain uncollected.

Pre-stall log from 2027-01-01 (contended device; GPU stalled at 19:20:35,
reset at 19:24:59):

| local time | what ran | use |
|---|---|---|
| 19:15:40 | `--n 128 --reps 3` smoke run | launch-bound, no conclusion rests on it |
| 19:15:55 | `--reps 11` at n=4096, all variants interleaved | **the only pp4096 timing used below** |
| 19:20:16 | three repeats of the same run | dropped: the first straddles the stall onset, the other two follow it |
| 19:22:39 | rank 256 and rank 512 sweep | dropped: rank 256 produced nothing, rank 512 ran after the stall |
| 19:27:41 | background rank sweep | dropped: hung on the wedged device, no output |

The 19:15:55 run itself overlapped a model-run A/B pair (two `blood-host model
run` processes) that was holding the device, so its absolute times sit about
1.2x above the trace: assembling the production mix from its single-output
variants (40 calls at F16+Q8 = 0.852 + 0.270, 10 at F32+F16 = 0.852 + 0.155, 28
at F16 = 0.852) gives 1.01 ms/call against the trace's 0.824. That assembly is
an estimate; the profiler now times the two combinations directly, and those
variants have not been run. **Only the ratios, the same-kernel-twice noise and
the marginal bandwidth of that run are used.** The floors below come from byte
counts and the measured hardware table, not from it.

Two other limits: the sandbox this note was finished in has no GPU, so nothing
was re-run; and the counters that would settle the LDS question in section 5
were never collected.

## What the traced 64.3 ms is - and what it is not

The 64.3 ms in the RF-06 table is Gufo's `DenseF16GEMMKernel<256,128,1,4,2,32,
kHcMix=true>`, not the Blood kernel. The Blood port in
`blood_gpu/pure/hcmix_to` is a separate question with a separate answer, and
the two must not be mixed:

- **What is left in Gufo's kernel** is bounded by the floors in section 2.
- **How to speed up the Blood port** starts from the fact that it is currently
  *slower*: in the 19:15:55 run it took 1.49/1.42 ms per call (two interleaved
  copies) against Gufo's 1.11/1.04 ms at the same shape, a ratio of 1.34x
  (provisional; the noise of each against itself is 4.9% and 6.6%). No model call
  writes all three outputs; with one output the ratio is 1.33x (F32), 1.43x (F16)
  and 1.53x (Q8). Scaled by
  the contention factor that is roughly 78 ms/pass against 64.3, i.e. the port
  costs about 22 ms/pass more than the kernel the trace timed. The host routes
  to it by default since `1d66039` (2026-12-30 20:40), which landed after the trace
  (15:53 the same day) and recorded parity but no timing. So the 1,082 ms pass does
  not include it. Confirm the ratio on a quiet GPU before calling it a regression.
  Either way the search baseline is Gufo's 64.3 ms, not the port.

The 78 calls come from two mixers (`gufo_host/host/model.blood`, lines ~541 and
~578): the FFN up projection, 40 calls, writes F16 + tiled-Q8; the attention
mixer, 38 calls, always F16, plus F32 on the 10 attention layers. No call writes
all three outputs.

## 1. What the kernel computes

Q8_0 weights [4*hidden, rank] = [8192, 256] times F16 low-rank rows [n, 256],
then for each (token, h), h < hidden = 2048:

    out[token, h] = 0.25 * sum over s = 0..3 of
                    xn[token, s*2048 + h] * sigmoid(G[token, s*2048 + h])

where G is the matrix product and xn is F16 [n, 8192]; the four streams are the
four interleaved row groups of the weight tensor. Outputs, each optional (a null
pointer skips it): F32 `mixed` [n,2048]; F16 `mixed_half` [n,2048] with
`half_stride`; and tiled-Q8 `mixed_q8` - per 16-token by 32-column tile 512
codes plus 16 token scales (576 B), scale = per-token per-32-column abs-max / 127,
which needs a cross-thread (Blood) or cross-lane (Gufo) max reduction.

Per call at n = 4096, in MB (10^6 B):

| item | bytes | note |
|---|---:|---|
| Q8_0 weights | 2.23 | 8192 rows x 8 blocks x 34 B |
| F16 low-rank rows | 2.10 | re-read once per row tile (64 for Blood, 32 for Gufo), so LLC-resident |
| F16 xn | 67.11 | 4 streams x 2048 x 4096 tokens x 2 B - the largest single buffer |
| F32 mixed | 33.55 | attention mixers only (10 calls) |
| F16 mixed_half | 16.78 | every call |
| tiled Q8 mixed_q8 | 9.44 | FFN calls only (40 calls) |

FLOPs per call: 2 x 8192 x 256 x 4096 = 17.18 GFLOP. The 78 calls are 1.343
TFLOP per pass, which is what 64.3 ms and 20.8 TF mean.

Traffic per call is 88.2 MB (F16 only), 97.7 (F16+Q8) or 121.8 (F32+F16);
weighted over the call mix it is **97.4 MB**, 7.59 GB per pass.

Non-matrix work per output element: 4 sigmoids (each an exp2 and a reciprocal),
4 FMA, one multiply by 0.25; on Q8 calls another 3 abs/max, 4 roundings, one
reciprocal and 8 bytes of stores. Per pass that is 2.6e9 sigmoids and divides
over 6.5e8 output elements.

## 2. Floors, and what is recoverable

Measured roofs from [roofline.md](roofline.md): 54.5 TF F16 WMMA, 222.7 GB/s DRAM
copy ceiling, 1,065 GB/s at 16 MiB inside the LLC.

| bound | per call | per pass (78 calls) |
|---|---:|---:|
| matrix at 41.0 TF (best dense kernel here) | 0.419 ms | 32.7 ms |
| matrix at 54.5 TF (WMMA peak) | 0.315 ms | 24.6 ms |
| DRAM traffic, production-weighted 97.4 MB | 0.437 ms | **34.1 ms** |

The op is traffic bound: 1.343 TFLOP against 7.59 GB is 140-195 FLOP/byte over
the call mix, below the 245 FLOP/byte DRAM ridge point. Because 34.1 ms of
traffic exceeds 32.7 ms of matrix at 41 TF, **a kernel that matched the best
dense rate would still be limited by its own traffic**, and reaching 41 TF
apparent is the same thing as running at 100% of the DRAM copy ceiling with the
matrix work fully hidden underneath.

So the ceiling on any kernel work is 64.3 - 34.1 = **30.2 ms/pass, 2.8% of the
1,082 ms pass**. If the traffic ran at the marginal 156-186 GB/s the store
variants actually measure (section 4) rather than the copy ceiling, the floor is
41 ms and the ceiling 23 ms. Quote it as **23-30 ms/pass**.

## 3. Instruction mix (static counts from the code objects)

Blood kernel (`blood_gpu/pure/hcmix_to`, pinned `blood-pr` toolchain, target
amdgcn-amd-amdhsa--gfx1151) and Gufo's kHcMix kernel built from pin `b2825c1c`:

| | Blood | Gufo |
|---|---:|---:|
| VGPR / SGPR / LDS / spills | 167 / 34 / 24,576 B / 0 | 225 / 32 / 24,576 B / 0 |
| tile | 128 rows x 128 tokens | 256 rows x 128 tokens |
| static instructions, total | 4,695 | 3,343 |
| setup | 208, 0 WMMA | 369, 0 WMMA |
| K loop, one 32-element stage | 192: 16 WMMA, 68 VALU, 73 memory, 20 wait, 15 SALU | 196: 32 WMMA, 71 VALU, 49 memory, 22 wait, 22 SALU |
| epilogue | 4,295: 2,347 VALU, 248 memory, 807 wait, 893 SALU | 2,778: 1,808 VALU, 289 memory, 502 wait, 179 SALU |
| instructions per WMMA in the K loop | 12.0 | 6.1 |
| exponentials / reciprocals / IEEE divides | 32 / 48 / 48, plus 96 v_div_scale | 128 / 136 / 0 |

1. 91% of Blood's static instructions are epilogue, and it dominates dynamically
   too: the K loop body runs 8 times (rank 256 is 8 stages, 1,536 instructions
   per workgroup) against 4,295 epilogue instructions executed once.
2. Gufo's tile is twice as wide, so each staged activation fragment feeds twice
   the rows: 6.1 instructions per WMMA against Blood's 12.0, and 49 LDS or global
   memory instructions in the loop against 73. That is where the measured 1.34x
   between the two ports most plausibly comes from; the run does not isolate it.
3. Blood divides where Gufo reciprocates. `hcmix_sigmoid` writes
   `1.0f32 / (1.0f32 + exp2(x))`, which compiles to an IEEE divide (v_rcp_f32,
   two v_div_scale, v_div_fmas, v_div_fixup), and the Q8 scale does the same for
   1/d. Gufo's `SigmoidF` under -ffast-math is one v_exp_f32 and one
   v_rcp_f32. `std.gpu.rcp_f32` exists in Blood and
   `blood_gpu/pure/w8a8_hcdown_wmma/app.blood`:109 already uses it.
4. The Q8 reduction costs two barriers and eight LDS reads per thread per tile
   in Blood (SCRATCH + tid, then eight reads) against Gufo's five XorLane
   shuffles; Blood also stores F16 as four 2-byte `st_half_f32` calls instead of
   two packed half2 stores.

## 4. Measured (one pre-stall run, provisional)

`blood_gpu/native/hcmix_profile.cpp` loads the pure kernel with
`hipModuleLoad`, calls `gk_hc_mix_to` (Gufo) through the same library, and
times each variant with one event pair per launch, round-robin, 11 reps, three
warmup rounds. hidden = 2048, rank = 256, n = 4096. Outputs are checked against
the full-output run: bad_f = 0 (max 1.2e-7), bad_h = 0 (2 ULP), Q8 scale and code
parity, and every dropped output verified untouched.

| variant | MB/call | min ms | med ms | GB/s |
|---|---:|---:|---:|---:|
| Blood, all three outputs | 131.2 | 1.343 | 1.493 | 88 |
| Blood, F32 only | 105.0 | 1.147 | 1.265 | 83 |
| Blood, F16 only | 88.2 | 1.076 | 1.214 | 73 |
| Blood, Q8 only | 80.9 | 1.193 | 1.285 | 63 |
| Blood, no outputs at all | 71.4 | 0.963 | 1.110 | 64 |
| Blood, all three (second copy) | 131.2 | 1.283 | 1.419 | 92 |
| Gufo, all three outputs | 131.2 | 1.054 | 1.109 | 118 |
| Gufo, F32 only | 105.0 | 0.929 | 0.954 | 110 |
| Gufo, F16 only | 88.2 | 0.831 | 0.852 | 104 |
| Gufo, Q8 only | 80.9 | 0.811 | 0.839 | 96 |
| Gufo, all three (second copy) | 131.2 | 0.986 | 1.036 | 127 |

Same-kernel-twice noise on the median: Blood 4.9%, Gufo 6.6%. Blood's single
output variants are not monotonic in bytes (Q8-only is slower than F16-only
although it writes 7.3 MB less), so its per-output deltas carry about 0.07 ms of
noise; Gufo's do not.

Dropping one output, full minus that run (medians): Blood f32 0.228, f16 0.279,
q8 0.208; and full minus all-stores 0.383 ms. Gufo f32 0.155, f16 0.258, q8 0.270
(it cannot drop all three - it returns without launching when every output
pointer is null, so its own epilogue cannot be priced as a whole).

The profiler also times the two output combinations the model actually asks for
(`half+q8`, `f32+half`) and prints the production-weighted per-call time and the
pass-equivalent from them; that is the number to compare against 0.824 ms/call.
Those variants were added after this run and are unmeasured.

Marginal bandwidth from those deltas: Gufo 43.0 MB for 0.258 ms is 167 GB/s,
50.3 MB for 0.270 ms is 186; Blood 59.8 MB for 0.383 ms is 156. That is 70-84% of
the 222.7 GB/s copy ceiling, so the store half of the op cannot be made much
cheaper by kernel work.

### 4b. Quiet-GPU measurements (2027-01-02, `gfx1151`)

Two independent `hcmix_profile --reps 15` windows under `flock -x /tmp/vein-gpu.lock`
at `rows=8192, rank=256, n=4096` (all outputs verified against full-output and
Blood-vs-Gufo parity `bad_f=0, bad_h=0, bad_q=0`):

| metric | Run 1 | Run 2 |
|---|---:|---:|
| Gufo `half+q8` / `f32+half` / `half` (med ms) | 0.870 / 0.979 / 0.855 | 0.859 / 0.974 / 0.844 |
| Blood `half+q8` / `f32+half` / `half` (med ms) | 1.262 / 1.286 / 1.190 | 1.329 / 1.273 / 1.204 |
| Production-weighted per call: Gufo vs Blood | 0.8787 vs 1.2391 ms (**1.410x**) | 0.8685 vs 1.2770 ms (**1.470x**) |
| Pass-equivalent (78 calls): Gufo vs Blood | 68.5 vs 96.7 ms (**+28.1 ms**) | 67.7 vs 99.6 ms (**+31.9 ms**) |
| Same-kernel-twice noise (Gufo / Blood) | 1.4% / 6.6% | 1.5% / 4.5% |

**Rank sweep (Blood only, `--reps 15`, `no-store` median):**
- `rank=256`: `1.176 ms` (mean of 1.1733, 1.1789)
- `rank=512`: `1.7788 ms` (`+0.603 ms` for +17.18 GFLOP → **28.5 TF** marginal
  K-loop rate; rank-0 intercept **~0.573 ms** for `xn` read + epilogue without
  stores)
- `rank=1024`: `4.1885 ms` (`+2.410 ms` for +34.36 GFLOP → 14.3 TF; weights
  8.5 MiB + low-rank rows 8.0 MiB = 16.5 MiB exceed the 16 MiB LLC)

**Full `pp4096` pass (ABAB, `blood-host model run`, 5 reps each, `gpu_busy=0` at start):**
- `A1` Gufo (default): `1114.3 ms` (`3,676 t/s`) vs `B1` Blood (`VEIN_BLOOD_HCMIX=1`): `1141.9 ms` (`3,587 t/s`) → **+27.6 ms**
- `A2` Gufo (default): `1149.5 ms` (`3,563 t/s`) vs `B2` Blood (`VEIN_BLOOD_HCMIX=1`): `1168.7 ms` (`3,505 t/s`) → **+19.2 ms**
- Mean paired delta: **+23.4 ms/pass** slower with Blood. Host routing already
  defaults to Gufo (`26cb6d4`, `gufo_host/shim.cpp`).

## 5. Does this layout have the f32gemm LDS bank conflict?

The f32gemm port found that staging W rows at a stride that is a multiple of a
power of two collapses an LDS access onto few banks, and that one unused slot
per row fixed it (1.4-3.8x; `docs/tuning-space.md` in the f32gemm worktree).

**hc_mix_to does not have that conflict - it is 2-way where the unpadded layout
is 8-way - and the row padding that fixed f32gemm does not fit here.** The
staging rows are 16 words (64 B), the same stride that cost f32gemm 3.4-3.8x, but
the four 4-word chunks of each row are rotated by
`c ^ ((row >> 1) & 3)` on both the store and the load, which spreads a phase
over four chunk positions. Modelled against the hardware rule (32 banks of 4 B,
one 128-byte line per cycle, so the wave splits into phases of 32//dwords
consecutive lanes), with the compiler's actual access width - the code object
uses `ds_load_2addr_b32`/`ds_store_2addr_b32`, i.e. 8 B per lane in two
phases of 16 lanes, not 16 B per lane:

| staging access | cycles per instruction |
|---|---:|
| as built, 16-word row + XOR chunk swizzle | 2 |
| 16-word row, swizzle removed | 8 |
| 17-word row (one pad word like f32gemm) | 2 |
| 18-word row (two pad words) | 1 |

The swizzle is what keeps it at 2 instead of 8. The residual 2-way conflict
cannot be removed by padding here: a 64-byte row offers only four chunk
positions, so a 16-lane phase can reach 8 distinct bank pairs out of the 16 it
needs, and two rows must share one. The layout that would reach 1 is an
18-word row, but 128 rows x 18 words x 2 operands = 4,608 words against the
kernel's 4,096-word (16 KiB) `smem16` window, which already holds both operands
back to back. So the two-lever choice is: keep 128 rows and accept 2-way, or
shrink the tile to afford padding.

The epilogue gate plane is the one place the f32gemm lesson still applies, and it
is currently taken with an even pad. `K_STRIDE = 36` (32 + 4) gives
gcd(32,36) = 4:

| K_STRIDE | gate read (8 B/lane) | gate store (scalar) |
|---|---:|---:|
| 32 (no pad) | 2 | 32 |
| 33 | 2 | 1 |
| 34 | 1 | 2 |
| 36 (as built) | 2 | 4 |
| 40 | 2 | 8 |

`K_STRIDE = 33` turns the gate transpose store from 4 cycles into 1 and leaves
the read where it is; 34 would trade the other way. Either fits: the highest gate
offset is 2,094 words at 33 against 2,283 at 36, both below word 2,304 where the
epilogue's scratch table starts. Upper bound on the win, from counting the
epilogue's 128 scalar gate stores and 64 gate reads per call per wave: about
0.04 ms per call, 3 ms/pass, and probably well under 1 because the epilogue is
VALU-bound rather than LDS-bound. This is a hypothesis with a model behind it,
not a measurement; `SQ_LDS_BANK_CONFLICT` on the microbenchmark settles it.

## 6. Ranked causes of the 64.3 ms

| # | cause | ms/pass | evidence |
|---|---|---:|---|
| 1 | DRAM traffic, 7.59 GB weighted | 34.1 at the ceiling | inferred: byte counts x the measured 222.7 GB/s |
| 2 | the traffic running at 70-84% of the ceiling | +7 (34 -> 41) | measured marginal rate 156-186 GB/s, provisional |
| 3 | matrix at 20.8 TF, 1.343 TFLOP | 32.7 at 41 TF, 24.6 at peak | inferred from the rate |
| 4 | gate + Q8 arithmetic: 2.6e9 sigmoids/divides, 1.3e9 roundings | 2-6 | inferred from instruction throughputs and the ISA count |
| 5 | LDS conflicts: 2-way staging, 4-cycle gate stores | <3 | inferred from the model in section 5 |
| 6 | output stores, 2.02 GB/pass | 9.1 at the ceiling, ~11.5 at the measured marginal rate | measured, provisional: 0.155-0.270 ms per call per output, which fits 167-186 GB/s |
| 7 | Blood port only: 128-row tile, 12.0 vs 6.1 instructions per WMMA | ~22 | measured ratio 1.34x, provisional |

Causes 1, 2 and 6 are one budget: the outputs are 2.02 GB of the 7.59 GB per pass
and already stream at 70-84% of the ceiling. Cause 3 nearly fills the traffic
floor by itself, which is why the two floors are within 5% of each other. Cause 7
is the only row that is about a kernel being wrong-shaped rather than about the
op, and it is the largest single one.

## 7. Is ssm_in a better target?

`ssm_in` [12288,2048] x 4096 is 30 calls x 206.2 GFLOP = 6.185 TFLOP/pass, so
172.0 ms is 35.96 TF. Its headroom depends entirely on the rate assumed:

| kernel | measured | headroom at 41 TF | headroom at 54.5 TF |
|---|---:|---:|---:|
| `hc_mix_to` | 64.3 ms (20.8 TF) | 30.2 (traffic floor binds) | 30.2 (same floor) |
| `ssm_in` | 172.0 ms (35.9 TF) | 21.2 | 58.5 |

At the same realistic rate hc_mix_to has **more** headroom, 30.2 against 21.2. At
the peak ssm_in leads by 1.9x. A larger gap between the two only follows from
putting hc_mix_to's traffic floor next to ssm_in's ideal-peak time, which is not
one assumption but two.

`ssm_in`'s 172.0 ms may also fall without any kernel work: `docs/prefill-floor.md`
on `main` (2e41301, not on this branch) reports that the other GDN route,
`gk_gdn_unconv` (convolve inside GDN, already used by `host/batch.blood`:761
but never at prefill width), removes the conv rows from both sides: 8.06 GB and
36.2 ms of traffic per pass, of which it attributes 18.1 ms to the conv write
inside ssm_in and warns that half may save less because
ssm_in may be arithmetic-limited rather than write-limited. If that write is on
ssm_in's critical path, a call-site change takes most of its 21 ms headroom and
leaves the kernel about 3; if it is not, the 18 ms stays as kernel headroom. The
ranking between the two kernels therefore rests on an unmeasured decision, and
both ceilings are 20-30 ms.

## 8. Verdict

**A poor target for a rate-matching search, and a fair one for absolute time.**

- The premise of "match the 41.0 TF dense rate" fails for this op. 1.343 TFLOP at
  41 TF is 32.7 ms, and the op's own traffic at the copy ceiling is 34.1 ms, so
  matching that rate means running at 100% of DRAM bandwidth with the matrix
  work entirely hidden. Kernel throughput is not the binding constraint; the
  bytes are.
- The whole available win is 23-30 ms/pass, 2.1-2.8% of the 1,082 ms pass. The
  32 ms in the R01 brief is the 41 TF rate applied to 64.3 ms, which assumes a
  traffic floor below the matrix time; the floor is above it. Charging the F32
  call's traffic to all 78 calls gives a 43 ms floor and a 21 ms ceiling; the
  weighted floor is 34.1 ms.
- The largest single number in the op is not in Gufo's kernel: the Blood port is
  1.34x slower than the kernel the trace timed (provisional), about 22 ms/pass
  if the host routes to it. That is a port problem, not a search problem.

If the campaign still takes it - and for absolute time it is as good a target as
any dense kernel here - the structural ideas, in order of expected value:

1. **256-row tile (Gufo's geometry)**: 6.1 instead of 12.0 instructions per WMMA,
   half the memory instructions per WMMA, 1,024 blocks instead of 2,048, low-rank
   rows re-read 32 instead of 64 times. Measured: Blood is 1.34x behind today.
2. **Reciprocal instead of IEEE divide** for the sigmoid and the Q8 scale
   (`std.gpu.rcp_f32`), packed half2 stores, and a warp-shuffle Q8 max in place
   of the two-barrier SCRATCH round trip.
3. **`K_STRIDE` 36 -> 33** for the gate plane (section 5): 4 cycles to 1 on every
   gate store, up to ~3 ms/pass, and it frees LDS rather than costing any.
4. **At the call site, not in the kernel**: `mixed_half` is 16.78 MB per call,
   1.31 GB/pass, 5.9 ms of the traffic floor. Only a consumer change removes it.

Do not spend the budget on the LDS row padding that fixed f32gemm; section 5
shows why it does not transfer.

## 9. Measurements to run on a quiet GPU

Exact commands, in this order; all of them need the device to itself, and the
second and fourth are what the conclusions above are actually waiting on.

1. Build once (no GPU needed) and then time the pp4096 shape:

       blood_gpu/build_pure.sh OUT                      # OUT/hcmix_to.hsaco
       gufo_host/build.sh OUT/gufo                      # OUT/gufo/libgufokernels.so
       flock -x /tmp/vein-gpu.lock timeout 300 ./hcmix_profile OUT/hcmix_to.hsaco --reps 15

   What it settles: the Blood-vs-Gufo ratio at the production shape (1.34x
   provisional), the store deltas, the noise floor, and - from the
   `production-weighted per call` line - the number that compares with the
   trace's 0.824 ms/call. Repeat it in a second window and require the ratio to
   hold, since the ratio decides whether the shipped port is a regression.
2. Split the fixed term into matrix and epilogue arithmetic - **never
   completed**:

       flock -x /tmp/vein-gpu.lock timeout 300 ./hcmix_profile OUT/hcmix_to.hsaco --rank 512 --no-gufo
       flock -x /tmp/vein-gpu.lock timeout 300 ./hcmix_profile OUT/hcmix_to.hsaco --rank 1024 --no-gufo

   The slope in rank is the matrix; the intercept is the epilogue at fixed
   traffic. This is the one measurement that separates causes 3 and 4.
3. Real pass, to confirm 64.3 ms and 20.8 TF on a quiet device (a pp1024 pass is
   short enough to repeat), with `rocprofv3 --kernel-trace` for the per-kernel
   split.
4. Counters on the same binary, for the LDS question:
   `rocprofv3 --pmc` with `SQ_LDS_BANK_CONFLICT` or the LDS-cycle counters
   (validate `SPI_BUSY` and `SQ_CYCLES` are nonzero first, per the gfx1151
   guardrails in [hillclimb-harness.md](hillclimb-harness.md)). Prediction: a
   2-way conflict on the staging accesses, 4 cycles on the gate stores, and
   `K_STRIDE = 33` removing the latter.
5. An A/B of `K_STRIDE` 33 against 36 as a variant copy, timed the same way. It
   is a change to a shipping kernel, so it belongs to the campaign, not to this
   note.
