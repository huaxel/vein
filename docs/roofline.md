# First-Principles Roofline Analysis and Task Inventory

This document establishes the measured hardware roofs, first-principles
workload rooflines, and backward-derived necessary conditions for `vein`'s
four active workload regimes, plus the general framework for onboarding any
future model or hardware target. Section 6 inventories the concrete tasks to
run, with acceptance gates and kill criteria.

All hardware and workload baselines below are measured on real devices in
this repository; see [`../README.md`](../README.md),
[`../gufo_host/README.md`](../gufo_host/README.md),
[`../gufo_host/DECODE_PLAN.md`](../gufo_host/DECODE_PLAN.md),
[`mac.md`](mac.md), [`hillclimb-mac.md`](hillclimb-mac.md),
[`nanoattention-muse-glimmer.md`](nanoattention-muse-glimmer.md), and
[`qwen35-gdn.md`](qwen35-gdn.md).

---

## 0. Measured Hardware Roofs

Never start from datasheet peaks. Establish steady-state ceilings with
verified on-device microprobes that store every output (preventing dead-code
elimination) and warm clocks before timing:

| Hardware roof | AMD Strix Halo (`gfx1151`, UMA) | Apple M5 Air (10-core GPU, Metal 4, fanless) |
|---|---:|---:|
| **Compute (`P_max`)** | **54.5 TFLOPS** FP16 WMMA (`vein coop-probe`, 49-55 TF range) | **10.5-11.2 TFLOPS** FP16 TensorOps (`matmul2d`); *3.7 TF on `simdgroup_matrix`* |
| **DRAM read BW (`B_DRAM`)** | **222.7 GB/s** copy ceiling (`vk-probe`); `read-bw` slope **238.8-242.1 GB/s**, long **234.6-237.0 GB/s** (1024 MiB) | **121.6 GB/s** (64 MiB DRAM) / **150.7-153.2 GB/s** (8 MiB cache-hot / repacked) |
| **Ridge point (`I* = P_max / B_DRAM`)** | **~245 FLOP/byte** (copy) / **~225-228 FLOP/byte** (read-bw slope) | **~86-92 FLOP/byte** (DRAM) / **~69-73 FLOP/byte** (cache-hot) |
| **On-chip cache (`C_LLC`)** | 32 MB Infinity Cache; measured `B_LLC` **1,064.5-1,088.4 GB/s slope** / **1,005.4-1,024.7 GB/s long** at 16 MiB (`I*_LLC ~ 50-51 FLOP/byte`) | SLC / GPU cache (~8-16 MB hot working set) |
| **Launch / sync floor (`L_min`)** | ~1.8 us/launch eager; **9-14 us/token** HIP graph replay | 4.6-15.2 us/dispatch; **~0.55 ms** command-buffer commit+wait |
| **Clock / thermal rule** | Measure on quiet GPU (`VEIN_VK_MEM=host` for realistic GTT placement) | **~100 ms** warmup ramp; 20-50% fanless thermal drift; paired A/B required |

**Structural consequence:** Strix Halo's DRAM ridge point (~245 FLOP/byte) is
**~3x higher** than M5's (~69-86 FLOP/byte). Strix Halo requires ~3x more
token reuse per weight byte before transitioning from memory-bound to
compute-bound. Its LLC ridge point (~50-51 FLOP/byte) is close to M5's DRAM
ridge point.

**Measured `read-bw` session (2026-12-30, quiet `gfx1151`, `LD_LIBRARY_PATH=/run/opengl-driver/lib`, checksum PASS on all sizes):**

| buffer | default (device-local) slope / long | `VEIN_VK_MEM=host` slope / long |
|---:|---:|---:|
| 4 MiB (L1/L2-dominated) | 7,003.5 / 5,886.5 GB/s | 6,074.3 / 5,079.5 GB/s |
| 16 MiB (v2 activation working set) | **1,064.5 / 1,024.7 GB/s** | **1,088.4 / 1,005.4 GB/s** |
| 64 MiB | 1,069.4 / 838.5 GB/s | 1,024.4 / 781.0 GB/s |
| 1024 MiB (DRAM) | **238.8 / 234.6 GB/s** | **242.1 / 237.0 GB/s** |

Reproduce with `./vein read-bw 10` and `VEIN_VK_MEM=host ./vein read-bw 10`.

---

## 1. Workload 1: Strix Halo (`gfx1151`) — Hybrid MoE Prefill

Target model: **Qwen4-35B-A3B / Qwen3.6-35B-A3B** (40 layers: 30 GDN
recurrent + 10 sparse/full attention, 256 experts top-8 + shared expert, PLE
n-gram at depth 1; ~21.1 GB resident weights).

### Roofline geometry

From `vein roofline` on the real `Qwen4-35B-A3B-UD-Q4_K_XL` shards (`libs/gguf_quant/gguf.blood`):
- **Dense projections:** 1.8471 B params -> **3.694 GFLOP/token** (64.2% of matmul work); **2.0443 GB** dense weights.
- **Routed MoE experts:** 1.0318 B active params -> **2.064 GFLOP/token** (35.8%); **21.9446 GB** total expert weights, **0.6858 GB** active at top-8.
- **Total matmul work:** **5.758 GFLOP/token**; output head 0.4172 GB runs once for the last token only; lookup/PLE embeddings 11.8063 GB are lookup-only and excluded.
- **Ridge transitions (`N_ridge` where arithmetic intensity crosses `I* = 245`):**
  - Idealized pure quant (`Q8_0` dense 1.0625 B/param, `Q4_K` routed 0.5625 B/param, `E = 256`, `k = 8`) gives dense **`N >= 130`** and routed `T_e >= 69` (**`N >= 2,208`**).
  - Actual mixed-quant GGUF (`vein roofline`): dense **1.107 B/param** -> **`N = 135.4`**; routed **0.665 B/param** -> **`T_e = 81.3`**, **`N = 2,602.4`**. Mixed Q5_K/Q6_K blocks push the routed ridge ~18% higher than the pure-Q4_K estimate.
- **Ceilings at `N = 4,096` (`F_min,matmul = 23.5842` TFLOP):**
  - DRAM weight-read floor: non-lookup tensor bytes = 2.0443 + 21.9446 + 0.4172 + 0.0072 + 0.0087 = **24.422 GB** -> `24.422 / 222.7 =` **109.6 ms** (the 21.1 GB resident allocation figure undercounts full tensor bytes; `vein roofline` reads the shard tensor table directly). At `N = 385`, measured 198-200 ms is ~55% of the 109.6 ms floor (1.8x).
  - Pure WMMA compute roof (matmul only): `23.5842 / 54.5 =` **432.7 ms** (**9,465 t/s**).
  - **Measured current pure-Blood default host `pp4096` (`rocprofv3 --kernel-trace`, 2026-12-30, `vein-host-check` embedded pure kernels; 3 passes averaged): host `compute_ms=1,073.8` (`3,814 t/s`, ~21.96 TF effective; kernel-busy 1,081.7 ms/pass):**
    - Pure-Blood `k_*` kernels: **374.2 ms/pass (34.6%)** — MoE gate/up/down `k_q4kf16` 97.3 + `k_q5kf16` 66.2 + `k_q6kf16` 59.6 + `k_q5kf16` 40.7 = **263.8 ms (24.4%)**; dense `k_q8f16reg_wmma` 63.6 + `k_w8a8gemm_wmma` 46.8 = **110.4 ms (10.2%)**.
    - Gufo kernels still active: **702.9 ms/pass (65.0%)** — `RegWGemmKernel` 172.0 ms (15.9%), `DenseF16GEMM` variants 162.3 ms (15.0%), `W8A8BlockedWmma` 47.7 ms (4.4%), `HcCombineMoeF16` 101.4 ms (9.4%), `GdnPrefill` 74.5 ms (6.9%), `HcCombineVec4` 43.1 ms (4.0%), `WmmaCausalAttention` 59.3 ms (5.5%), glue ~42 ms (3.9%).
    - Grouped by work class: dense **492.3 ms (45.5%)**, routed MoE **263.8 ms (24.4%)**, mixers/combine **144.5 ms (13.4%)**, GDN **74.5 ms (6.9%)**, attention **59.3 ms (5.5%)**, glue/other **47.3 ms (4.4%)**.
    - Previous Gufo-only profile (2026-12-23) was 1,215 ms GPU busy / 1,242 ms wall (~3,300-3,780 t/s); pure-Blood FFN+dense lowered it to 1,073.8 ms (~12% faster), but dense is now the dominant class (45.5%), so `RF-06` (dense audit) is the highest-value kernel target.
  - **RF-06 dense audit (2026-12-30, same 3-pass trace, 493.6 ms/pass dense):**

    | Dense shape / call | Implementation | ms/pass | TF | Notes |
    |---|---|---:|---:|---|
    | `ssm_in` [12288,2048] (30x) | Gufo `RegWGemm<0,kSsm>` | 172.0 | 35.9 | Fused conv boundary; 65.9% of 54.5 TF |
    | `hc_mix_to` [8192,256] (78x) | Gufo `DenseF16GEMM` `kHcMix` | 64.3 | 20.8 | Fused 4-stream gate+SiLU+half/Q8 epilogue |
    | `ssm_out`/`mix_out` [2048,4096] (30x) | Pure-Blood `q8f16reg` (strided) | 50.3 | 41.0 | Already promoted |
    | `HcDown` [256,8192] (78x) | Gufo `W8A8BlockedWmma<64,128,...,true>` | 47.7 | 28.1 | Narrow m=256, writes F16; pure W8A8 gate is m>=512 |
    | `sh_gate`/`sh_up` [512,2048] + `attn mix_out` [2048,4096] (90x) | Pure-Blood `w8a8gemm` | 46.8 | 29.4 | Already promoted (m>=512) |
    | `attn_in` QKV [9216,2048] (10x) | Gufo `DenseF16GEMM` `kAttention` | 44.8 | 34.5 | Fused QKV norm/RoPE epilogue |
    | `router` [257,2048] + `ssm_ab` [64,2048] (70x) | Gufo `UnquantizedF16Gemm` | 38.6 | 5.3 | Tiny F16 GEMMs; launch/tile-utilization bound |
    | `sh_down` [2048,512] + few `attn_up` (43x) | Pure-Blood `q8f16reg` | 13.3 | ~29.6 | Already promoted |
    | PLE key/value BF16 (2x) | Gufo `DenseBf16Gemm` | 7.4 | 37.4 | |
    | indexer `ix_k`/`ix_q` BF16 (20x) | Gufo `DenseBf16Gemm` | 7.1 | 15.1 | |
    | other W8A8 (non-normed first layers) | Gufo `W8A8BlockedWmma` | 1.3 | — | |

    **A/B result:** disabling pure-Blood `q8f16reg` for `k <= 512` (forcing Gufo
    `RegWGemm<0,kPlain>` on `sh_down`/`attn_up`) measured 1,077.5 ms vs 1,081.4
    ms baseline (0.36%, within noise) with bit-identical sampled logits hash
    `2827740460930782018`; per-kernel time was 13.8 vs 13.3 ms/pass, i.e. the
    pure-Blood small-K route is slightly faster. No existing shape promotion
    clears the >=1% end-to-end gate: the remaining dense time is Gufo's fused
    specialized kernels (`HcMix`/`HcDown`/`attn_in`/`small_f16`) or
    already-promoted pure-Blood routes (`ssm_out`, `sh_*`, `m>=512` W8A8).
    Shrinking it further requires structural work (HcMix tile/epilogue tuning or
    fusing `router`+`ssm_ab`), not a dispatch flip.

### Working backward: what must be true to approach roofline

1. **Audit mixers/combine + ~25 ms remaining glue (RF-04 already fused):**
   `combine_moe_next` already calls Gufo `HcCombineMoeF16` with
   gamma/xn/xn_q8/inject_w, and `combine_mixer` calls `HcCombineVec4` with
   gamma/xn/xn_q8/inject_w, so residual + next-layer norm/quantize + inject
   partials are already fused into the combine epilogue (pp4096 trace:
   `HcCombineMoeF16` 93.6 ms/pass, 37 calls; `HcCombineVec4` 40.5 ms/pass,
   38 calls). Their cost is the memory-bound read of `expert_out`/`shared_out`
   + `inject` and write of `res`/`xn`/`xn_q8`, not an unfused glue kernel.
   The standalone glue left in the trace is ~25 ms/pass: `RmsNorm` 7.7,
   `QuantizeQ8Tiled` 5.4, `RouterTopK` 4.5, `Narrow` 4.0, `PleInject` 2.4,
   `Swiglu` 1.3, etc. Further gains here need fusing those standalone kernels
   into producers/consumers, not re-fusing the combine.
2. **Close the 492.3 ms (45.5%) dense gap:** Pure-Blood dense is 110.4 ms, but
   Gufo dense is still 381.9 ms (`RegWGemmKernel` 172.0 + `DenseF16GEMM` 162.3
   + `W8A8BlockedWmma` 47.7). Dense is 64.2% of prefill FLOPs and now 45.5% of
   time; a routed-MoE kernel alone is Amdahl-capped at 1.56x on FLOPs (1.32x on
   current time share). The RF-06 audit (above) shows existing shape promotions
   are already applied or lose to Gufo; further dense gains require structural
   work on `hc_mix_to` (64.3 ms, 20.8 TF), narrow `HcDown` (47.7 ms, 28.1 TF),
   or the 70 tiny `router`/`ssm_ab` F16 GEMMs (38.6 ms, 5.3 TF), plus native
   W8A8 int8 WMMA where quality holds.
3. **MoE gate/up/SwiGLU -> down fusion (RF-05 audit: bounded upside):**
   Pure-Blood MoE is 263.8 ms/pass (24.4%): gate/up+SwiGLU **163.5 ms**
   (q4k 97.3 + q5k 66.2; ~33.6 TF) and down **100.3 ms** (q6k 59.6 + q5k
   40.7; ~27.4 TF). The 512-wide F16 intermediate is 32,768 rows x 512 x 2 B
   = **33.5 MB**, so eliminating its write+read saves at most **0.30 ms/pass**
   at 222.7 GB/s DRAM (0.03% of pp4096) — the intermediate round-trip is not
   the cost. The remaining down-vs-gate/up TF gap is ~18.5 ms/pass (1.7% of
   pp4096), below RF-05's 5% acceptance gate, and a fused kernel risks the
   VGPR cliff already seen at 177 VGPR. Cross-boundary fusion is therefore
   not pursued; improve down TF directly or gate/up efficiency first.
4. **Keep tile padding low and VGPR spills at zero:** 16-32 token expert tiles
   (~5-11% padding vs 20% at 64 rows), wide feature tiles (`BM = 256` cuts
   no-cache activation traffic from 770 to 288 GB/s so the 16.8 MB activations
   fit in the 32 MB LLC), and **0 VGPR spills** (8+ waves/SIMD). The measured
   16 MiB `B_LLC` (~1.06-1.09 TB/s slope) is ~4.5-4.8x DRAM. Using the README
   traffic model (0.23 GB weights + 1.14 GB activations per GEMM at `BM=64`),
   `BM=256` total traffic is ~288 GB/s at 38.7 TF (~159 GB/s activation LLC +
   ~129 GB/s weight DRAM: ~15% of LLC and ~58% of DRAM); `BM=64` is ~770 GB/s
   (~640 GB/s activation LLC + ~130 GB/s weight DRAM: ~60% of LLC and ~58% of
   DRAM). LLC re-read bandwidth is therefore not the primary prefill ceiling;
   issue share, unfused glue, and weight DRAM remain the binding constraints.
5. **Vulkan/RADV condition (diagnosed; keep as kernel lab, ROCm for prefill claims):**
   Reproduced `dense-probe` **12.83 TF** (M=12288,K=2048,N=256) and routed v2
   **13.4-14.2 TF** across BM=64/128/256 (traffic need at 38.7 TF: 770/449/288
   GB/s, yet throughput is flat despite a 4x traffic change -> not LLC/DRAM
   bandwidth). ACO ISA loop stats (`./vein isa-stats`): dense `wmma=8 valu=200
   lds=58 vmem=11 wait=67` (issue upper 0.39-0.56, ~21-30 TF); routed v2
   BM=256 `wmma=64 valu=233 lds=294 vmem=10 wait=139` (issue upper 0.82-0.90,
   ~40-45 TF). Measured ~13-14 TF is ~50% of dense's issue bound and ~30% of
   routed's, so wait/barrier/latency stalls dominate; dense additionally needs
   `VK_NV_cooperative_matrix2` per-element W8A8 rescale to lift its f16-dequant
   issue ceiling above 30 TF. Hardware counters were not available; ACO ISA +
   BM sweep is the reproducible evidence. **Kill criterion applied:** no
   Vulkan prefill win claim without clearing 30 TF; ROCm/HIP remains the
   first-class path for prefill per `VISION.md`.

---

## 2. Workload 2: Strix Halo (`gfx1151`) — Single-User Decode and Speculative Decode (`B = 1`)

### Roofline geometry

- **Plain `B = 1` decode** has arithmetic intensity `1.88` FLOP/byte (dense
  Q8_0) and `3.56` FLOP/byte (routed Q4_K) — **70-130x below** the 245
  FLOP/byte ridge point. It is strictly **DRAM-bandwidth + launch-floor bound**.
- **Irreducible active bytes per token (`D_min`, Qwen4-35B-A3B Q4_K_XL, `vein roofline`):**
  - Weights-only active bytes: **3.1632 GB** (dense 2.0443 + routed active 0.6858 + head 0.4172 + vector 0.0072 + mtp 0.0087) -> **14.20 ms (70.4 t/s)** at 222.7 GB/s. Screened-head greedy removes most of the 0.4172 GB head -> ~2.746 GB -> ~12.3 ms (~81 t/s).
  - Attention/GDN state at context 2,048 (`vein roofline --context 2048`): **0.1678 GB** = GDN f32 state 0.1258 GB (30 trunk layers x 32 heads x 128 x 128 x 4 B x R+W, 120 MiB) + sparse KV 0.0419 GB (10 layers x 2 KV heads x 256 x 2 B x 2,048 keys, 40 MiB). Qwen4's sparse indexer caps effective keys at 2,048 past that point, explaining flat 19-20 ms/token at 16k context.
  - **Total with state (context 2,048): 3.3310 GB -> 14.96 ms (66.9 t/s)**. At context 4,096 the sparse indexer keeps state at 0.1678 GB -> 14.92 ms (67.0 t/s); without the cap (`kv_full_bytes_per_slot` 0.0839 GB) state would be 0.2097 GB -> 15.11 ms (66.2 t/s).
  - **Measured:** Gufo 56.5-59.2 t/s (16.9-17.7 ms) is **~84-88% of the 66.9 t/s roof**. Current pure-Blood default host `decode-gen N=1024 K=16 graph=1`: **18.74 ms/step (53.36 t/s device), 19.52 ms whole (51.2 t/s)**; under `rocprofv3`, per-step kernel busy 16.59 ms (host step 17.43 ms): dense Q8 GEMV `mul_mat_vec_q8_ahead` 6.02 ms (36.3%), `HcMixQ8Fused` 2.76 ms (16.6%), MoE GEMV 3.65 ms (22.0%), `GdnDecodeFused` 0.78 ms (4.7%), head screen 0.55 ms (3.3%), indexer/attention/router/etc ~2.8 ms; pure-Blood `k_*` 0 ms/step (decode still uses Gufo/MMQ vec kernels). That is ~80-86% of the 66.9 t/s roof; dense GEMV + mixers are the largest decode time classes.
- **Speculative decode (`dflash-gen`, verify width `W = d + 1`):**
  Dense weights amortize across `W`, **but MoE expert bytes expand by distinct experts hit**:

```text
E_hit(W) = E * (1 - (1 - k / E)^W) * alpha_skew

D_verify(W) = D_dense + D_state + (E_hit(W) / k) * D_MoE,1 + D_head(W)

TPS_spec(W) <= (1 + E[accepted(W)]) / (T_draft(W) + D_verify(W) / B_DRAM + T_overhead)
```

  For `E = 256, k = 8` (uniform routing, `alpha_skew = 1`): `W = 1 -> 8.0`,
  `W = 4 -> 30.6` (**3.8x** MoE traffic), `W = 8 -> 57.5` (**7.2x** MoE
  traffic). Measured `vein` scaling reflects this directly: ~57 t/s plain ->
  **~128 t/s** DFlash2 decode-only -> **225-229 t/s** on prompt-lookup copy
  (`T_draft ~ 0`, acceptance -> 1). Current pure-Blood host `dflash-gen N=1024
  K=16 depth=3 policy=1`: **15 tokens in 10 passes (1.5/pass), 5/12 drafts
  accepted, 25.3 ms/pass = 59.1 t/s** (vs plain decode 53.36 t/s, ~11%
  faster); per pass: verify **20.68 ms (82%)**, draft 2.98 ms (12%), input
  1.51 ms (6%), rollback+inject 0.13 ms. Verify dominates and runs target
  batch decode at widths 2-8 (dense batch GEMV, MoE batch/grouped, HcMix);
  this matches `E_hit(W)`: at W~4 MoE traffic is ~3.8x, capping the speedup at
  ~1.1x when 1.5 tokens/pass are accepted.

### Working backward: what must be true to attain roofline

1. **To move plain `B = 1` past ~70 t/s, reduce `D_min` itself:**
   - Quantize dense projections Q8_0 -> Q4/IQ4 (cuts ~1.0 GB/token, lifting the DRAM roof from ~70 to ~95-105 t/s; must pass KL/needle/greedy quality gates).
   - Store GDN state in f16/bf16 instead of f32 (cuts ~120 MiB -> ~60 MiB, ~126 -> 63 MB per token; already validated on Mac `qwen.blood` with MAE delta ~0.004).
   - Keep screened/sparse head for greedy; grammar-guided sparse head masking/skipping for constrained decoding is already wired in `serve_multi.blood` (`m_refresh_constraint` mask, `decode_heads_mask`, `all_forced` head bypass) and covered by the `m_refresh_constraint` VM test.
2. **Eliminate dispatch gaps and unfused activations:** Keep fused decode
   mixers, router, GDN (`HcMixQ8Fused`, `RouterFused`, `GdnDecodeFused`),
   HIP graph replay (337 us -> 9-14 us host submit), and side-stream weight
   prefetch during GDN/attention/sampling.
3. **Hit the speculative MoE roof:**
   - Always use grouped expert verify (`gk_moe_rows_grouped`) so collided experts are read once from DRAM.
   - Adapt verify width `W` online to marginal acceptance vs marginal expert bytes (`ChooseDflash2BatchWidths`), falling back to plain decode below break-even.
   - Keep the zero-draft-cost prompt-lookup fast path active for copy-heavy/edit workloads.

---

## 3. Workload 3: Strix Halo (`gfx1151`) — Multi-User Batched Decode and Serving (`B = 2..8`)

### Roofline geometry

For `B` active slots and per-slot verify width `W`, let total tokens per
tick be `M = B * W`:

```text
D_tick(B, W) = D_dense
             + D_MoE,total * (1 - (1 - k / E)^M) * alpha_skew
             + B * (D_GDN + D_KV(S_eff))
```

- **Verified against measured scaling (`batch-gen`, `N = 1024, K = 128, graph = 1`):**
  - `B = 1`: **56.6 t/s** (17.7 ms/step)
  - `B = 2`: **95.3 t/s** (21.0 ms/step, 1.19x step cost -> 1.68x aggregate)
  - `B = 4`: **136.7 t/s** (29.3 ms/step, 1.66x step cost -> 2.42x aggregate)
  - `B = 8`: **187.8 t/s** (42.6 ms/step, 2.41x step cost -> 3.32x aggregate; 23.5 t/s/slot)
  - `chain` byte-model step ratios (1.00 / 1.29 / 1.84 / 2.85) match measured step times (1.00 / 1.25 / 1.79 / 2.65) within ~7%.
  - Current pure-Blood default host (`batch-gen N=1024 K=16 graph=1`, 2026-12-30): `B=4` **27.68 ms/step, 141.8 t/s aggregate (35.45 t/s/slot)**; `B=8` **34.96 ms/step, 226.2 t/s aggregate (28.27 t/s/slot)**. `rocprofv3` kernel busy: `B=4` ~31.8 ms/step (dense batch Q8 GEMV 23.6%, MoE grouped+down 42.7%, GDN 8.6%, `HcMixQ8Fused` 10.5%); `B=8` 33.94 ms/step (dense batch Q8 GEMV 20.4%, MoE grouped+down 37.0%, GDN 14.2%, `HcMixQ8Fused` 11.2%, attention+indexer 5.7%, screen/rescore 4.2%, router/small/other ~3.4 ms).
  - **Real-model roof check (`vein roofline` Qwen4 Q4_K_XL, `--mode batch --batch 8 --width 1 --context 2048`):** tick weight bytes **7.3909 GB** (dense + 22.43% of routed total + head + vector) + tick state **1.3422 GB** (8 x 0.1678 GB) = **8.7331 GB** -> **39.21 ms**, **204.0 t/s** aggregate roof; at context 1,024 the roof is 208 t/s (38.46 ms). Measured `batch-gen B=8` **226.2 t/s** exceeds the uniform-routing model by ~9-11% because real prompt routing is skewed (more expert collisions) and batch uses the screened head, so treat uniform `E_hit` as a conservative byte upper bound; the earlier 187.8 t/s measurement was a previous build (42.6 ms, 92% of the 204 t/s roof).
  - Batched DFlash2 (`serve_multi`): `users4` **230-252 t/s** aggregate; `users8` (`docs`/`edit` with prompt lookup) **477-486 t/s** aggregate.
  - **RF-12 joint `(B, W)` sweep (2026-12-30, pure-Blood host, Qwen4 Q4_K_XL, `N=1024 K=16`, synthetic deterministic tokens `i % 248320`, `copy=0`):**

    | `B` | plain `batch-gen` | `batch-dflash-gen` adaptive depth=3 | best fixed depth observed | verify ms/pass (adaptive) | accepted tok/session/pass |
    |---:|---:|---:|---|---:|---:|
    | 1 | 57.7 t/s | **70.6 t/s** | depth=1 (`W=2`) 74.0 t/s | 20.6 | 1.55 |
    | 2 | 95.5 t/s | **173.6 t/s** | depth=3 (`W=4`) 156.5 t/s | 26.7 | 2.36 |
    | 4 | 141.8 t/s | **212.3 t/s** | depth=1 (`W=2`) 185.5 t/s | 34.1 | 1.88 |
    | 8 | **229.1-230.2 t/s** (paired) | 212.6-219.9 t/s | depth=1 (`W=2`) 209.3 t/s | 61.6-63.9 | 1.75 |

    The verify pass grows superlinearly with `M = B * W` (20.6 -> 61.6-63.9 ms/pass from `B=1` to `B=8`) while accepted tokens/session/pass peak at `B=2` and fall by `B=8`. At `B=8`, plain AR decode beats every speculative configuration (paired 229-230 vs 213-220 t/s), validating the `W*(B)` rule: shrink speculative width as `B` rises and fall back to AR once verify fanout dominates. At `B=4`, adaptive spec is 1.50x plain (212.3 vs 141.8 t/s). Absolute acceptance is sequence-dependent; the crossover and width trend use the same deterministic token stream for all rows.
- **Three distinct regimes:**
  1. **`M << E / k = 32` (`B = 1..8` plain decode):** Dense weights amortize linearly; MoE distinct experts grow nearly linearly (8 -> 57.5).
  2. **`M ~ 32..64` (`B = 4..8` + DFlash2):** 64-87% of all 256 experts (~12-16 GB) are read every tick, so **MoE weights begin amortizing across colliding tokens too**. Step time is 30-60 ms, so eager host dispatch (<0.4 ms) is <1% of tick time.
  3. **High `B` + long context:** Per-slot state traffic reaches ~168 MB (126 MB GDN + 42 MB KV), so `B * 168 MB =` **1.34 GB/tick** at `B = 8` (~68% of dense weights). On models without sparse attention, unquantized KV becomes the primary roof at high `B`.

### Working backward: what must be true to attain roofline

1. **Smooth kernel transition across `T_e`:** Never read a collided expert
   twice. Use single-row GEMV (`T_e = 1`) -> grouped multi-row GEMV
   (`2 <= T_e <= 8`, `gk_moe_rows_grouped`) -> WMMA grouped GEMM
   (`T_e >= 16`).
2. **Joint `(B, W)` scheduling:** `B` and `W` compete for the same MoE
   expert-fanout budget. Shrink `W*(B)` as `B` rises, allocating wide `W`
   only to high-confidence or prompt-lookup slots.
3. **Skip adaptive-width HIP graphs:** Already measured and reverted
   ([`../BACKLOG.md`](../BACKLOG.md) item 12: 0-1 hits / 7 captures and
   over-launched sparse grids, slower than eager). Keep graphs only for
   fixed-width low-`B` passes.
4. **Piggyback chunked prefill onto active decode ticks:** already implemented
   in `serve_multi.blood`: `m_prefill_step` advances one chunk (`PREFILL_SLICE`)
   or an 8-row short suffix (`<96`) per tick while active slots decode, and
   layer-incremental packed prefill advances `VEIN_PACK_LAYERS` layers (default 4) per tick; cached suffix
   bases (`pf_base`) and `>4,096` busy prompts use the chunked path. Live
   `test_busy_packed_prefill_overlaps_active_decode` passes (max health latency
   <0.35 s while a 9.5k-token prompt prefills). Remaining work is only a
   replenishing mixed-load benchmark, not new scheduler code.
5. **Eliminate repeated prefix work and compress per-slot state:** Keep
   donor-slot reuse, prefix-boundary capture, and `VEIN_PROMPT_CACHE_DIR`;
   add f16 GDN state (and opt-in Q8/int16 KV for non-sparse/long-context
   models) plus late-tool prefix preservation ([`../BACKLOG.md`](../BACKLOG.md) item 14).

---

## 4. Workload 4: Apple Silicon (M5 Metal) — Gemma-4-26B-A4B and Qwen3.6-35B-A3B

### Roofline geometry

On M5 (`B_DRAM = 121.6 GB/s`, cache-hot/repacked `150.7-153.2 GB/s`,
`P_max = 10.5-11.2 TF` Metal 4 TensorOps, `I* ~ 69-92 FLOP/byte`):

| Workload | Active bytes / geometry | Hardware roof | `vein` measured | Binding limit |
|---|---:|---:|---:|---|
| **Gemma-4-26B-A4B Q4_0 decode (`B=1`, Q4 head)** | ~1.40 GB/tok (down from 1.77 GB with Q8 head) | **9.3-11.5 ms** (87-108 t/s) | **19.7 ms GPU / 20.5 ms wall** (48.7-50.7 t/s); DFlash `n=3` **51.4 t/s** | DRAM BW (~71 GB/s eff., ~58% of 121.6 GB/s), un-repacked MoE, norm/attn overhead, thermal clock |
| **Gemma-4-26B-A4B Q4_0 `pp512`** | Dense + MoE (128E top-8 -> `T_e = 32`); 3.084 B matmul params (`vein roofline` Q4_K_M: routed 1.427 B, dense 1.656 B) | **~301 ms** (~1,703 t/s at 10.5 TF; 3.158 TFLOP; DRAM floor ~132 ms) | **463.4 ms** (1,105 t/s; 65% of roof; dense ~9.8-11.2 TF, MoE ~9 TF) | Dense at TensorOps roof; MoE straddles ridge (`T_e,ridge ~ 27` actual mixed quant) on un-repacked GGUF (~92 GB/s) + glue |
| **Qwen3.6-35B-A3B IQ4_XS decode (`B=1`, Q4 dense+head, f16 GDN)** | ~1.58 GB/tok (down from 2.54 GB) | **10.5-13.0 ms** (77-95 t/s) | **18.8 ms** (53.1 t/s; MTP **57-72 t/s**) | DRAM BW (~84 GB/s eff., ~69% of 121.6 GB/s) + IQ3_S/IQ4_XS unpack |
| **Qwen3.6-35B-A3B IQ4_XS `pp512`** | Dense Q4 + MoE (256E top-8 -> `T_e = 16`) + GDN; 2.493 B matmul params (`vein roofline` Q4_K_XL: routed 1.032 B, dense 1.461 B) | **~243 ms** (~2,106 t/s at 10.5 TF; 2.553 TFLOP; DRAM floor ~183 ms) | **546.5 ms** (937 t/s; 44% of roof; MoE 46% (249 ms), Dense 26% (141 ms), GDN 8% (46 ms), other/glue 14% (78 ms); listed rows sum to 514 of 546.5 ms) | MoE **below** M5 ridge (`T_e = 16 < 26.3` actual mixed quant) + IQ3_S/IQ4_XS dequant + ~78 ms (14%) glue |

**Real-model `vein roofline` runs (2026-12-30):** Qwen3.6 `pp512` is at 44% of its 243 ms compute roof and Gemma `pp512` at 65% of its 301 ms roof; the gap is kernel/dequant/glue efficiency, not the hardware roof. Raw GGUF decode roofs differ from the Mac engine's converted path: Qwen3.6 Q4_K_XL raw is 2.800 GB weights-only (43.4 t/s) / 2.968 GB with state (41.0 t/s at context 2,048) / 3.010 GB (40.4 t/s at context 4,096) before Mac converts dense/head to Q4; Gemma Q4_K_M raw is 2.686 GB (45.3 t/s) / 2.938 GB with SWA-capped state at context 2,048 (41.4 t/s; state 0.2517 GB = 25 SWA layers with window 1,024 and 8 KV heads x 256 dim + 5 full layers with 2 KV heads x 512 dim, vs 0.461 GB uncapped) before repacking/Q4 conversion. The converted-path roofs in the table above (1.40 / 1.58 GB/tok) are the right targets for the Mac engine.

### Working backward: what must be true to attain roofline on M5

1. **One command buffer per token, wait once** (done; avoids 0.55 ms x `L` commit stalls).
2. **Repack MoE weights to 16-byte vector-aligned layouts (not only dense Q4_0):**
   Repacked Q4_0 GEMV reaches **153.2 GB/s** vs ~92 GB/s on raw GGUF layout.
   Repacking MoE attacks both the `B = 1` decode gap and the `pp512` small-tile
   MoE floor (`T_e <= 16-32`).
3. **Respect the M5 register-spill cliff; cut TG staging instead of widening tiles:**
   `hillclimb-mac.md` established that `64 features x 128 tokens x BK = 32`
   (4 simdgroups) hits **10.5-11.2 TF** (~95-100% of TensorOps roof), while
   widening to 256 tokens, 128 features, or 48/64-token MoE buckets spills
   registers and regresses. Remaining prefill gains must come from
   **NAX-style register-fragment loading** (bypassing threadgroup staging)
   and **fusing the ~14% Qwen3.6 glue** (`attention`, `combine`, `to_half`,
   `conv`, `SwiGLU`, `alpha/beta`, `finish`).
4. **Unlock `B > 1` with batched decode + batch-adaptive DFlash/MTP + ANE FFN offload:**
   `B = 1` decode is hard-capped by 153 GB/s. The M5 `nanoattention` vs Splash
   head-to-head ([`nanoattention-muse-glimmer.md`](nanoattention-muse-glimmer.md))
   showed that `B = 8` + adaptive speculation (`K = 8` at `B = 1`, `K = 4` at
   `B = 2`, `K <= 2` or AR at `B = 8`) + ANE FFN offload (+13-22% at `B = 8`)
   is the path to >150 t/s aggregate on M5.
5. **Warm-clock paired benchmarking:** Always warm >=100 ms (~200 dispatches)
   and run interleaved ABBA pairs recording host load.

---

## 5. Generalizing to Other Models Down the Line

Every future LLM — dense 7B-70B, ultra-sparse MoE (`E = 256..512`),
DeepSeek-style MLA, hybrid GDN/Mamba/RWKV, sliding-window attention, or new
quants (FP8, MXFP4, IQ2-IQ4) on any future accelerator (M5 Pro/Max/Ultra,
RDNA4, Strix Halo successor, CUDA SM121) — reduces to the **same 5 work classes**.

### Step 1: Measure the hardware vector `H` once
Probe the target device for:
`H = (P_max, B_DRAM, B_LLC, C_LLC, L_dispatch, L_sync)`
and compute `I*_DRAM = P_max / B_DRAM`, `I*_LLC = P_max / B_LLC`, and
Little's Law bytes-in-flight `M_min = B_DRAM * t_DRAM`.

### Step 2: Extract the 5-class workload vector `W` from the GGUF / config
For operating point `(B users, W verify width, N prefill tokens, S context)`,
let `M = B * W` (decode/verify) or `M = N` (prefill):

| Work class | Minimum bytes moved `D_c` | Minimum useful FLOPs `F_c` | Compute-bound ridge condition |
|---|---|---|---|
| **1. Dense matmuls** (`P_d, b_d`) | `P_d * b_d + act` | `2 * M * P_d` | `M >= (I* * b_d) / 2` |
| **2. Routed MoE** (`P_MoE, E, k, b_m`) | `P_MoE * b_m * (E_hit(M) / E)` | `2 * M * P_MoE * (k / E)` | `M >= (I* * b_m * E) / (2 * k)` *(scales linearly with sparsity `E/k`)* |
| **3. Sequence state / KV** | **Recurrent (GDN/Mamba):** `2 * B * L_r * H_v * d_k * d_v * b_s`<br>**GQA/SWA/Sparse:** `B * L_a * (2 * H_kv * d_h * b_kv * S_eff)`<br>**MLA:** `B * L_a * (d_c * b_kv * S_eff)` | **Recurrent:** `~6 * M * L_r * H_v * d_k * d_v`<br>**Attention:** `4 * M * L_a * H_q * d_h * S_eff`<br>**MLA:** `4 * M * L_a * H_q * d_c * S_eff` | **Attention:** `(H_q / H_kv) * W >= (I* * b_kv) / 2`<br>**MLA:** `4 * H_q * W >= I* * b_kv`<br>**Recurrent (fused across `W`):** `~3 * W / b_s >= I*` |
| **4. Output head** (`P_h, b_h`) | `P_h * b_h` *(decode/verify)*; amortized *(prefill, 1 row)* | `2 * M_out * P_h` | BW-bound unless `M_out >= (I* * b_h) / 2` |
| **5. Glue / elementwise** | `0` ideally (fused); `2 * M * d_model * b_act` per unfused barrier | `~0` | Never compute-bound — must fuse to 0 DRAM bytes |

*(where `E_hit(M) = E * (1 - (1 - k/E)^M) * alpha_skew`, `alpha_skew in (0.7, 1.0]`.)*

For MLA, `d_c` cancels because both QK and PV scale with `d_c`; with `W = 1`,
`4 * H_q` must exceed `I* * b_kv` (e.g., on `gfx1151` with `I* = 245` and
`b_kv = 2`, `H_q * W >= 123`, so 128 query heads are barely compute-bound at
`W = 1` while 64 heads need `W >= 2`).

### Step 3: Compound roof and multiplicative gap decomposition

```text
T_roof = sum_{c=1..5} max(F_c / P_max, D_{c,DRAM} / B_DRAM, D_{c,LLC} / B_LLC, K_c * L_min)
```
*(Replace `sum` with `max` for stages genuinely overlapped across independent engines/streams.)*

Decompose any observed gap `T_actual / T_roof` into four falsifiable factors:

```text
T_actual / T_roof = (1 / eta_algo) * (1 / eta_traffic) * (1 / eta_issue) * (1 / eta_sched)
```

- **`eta_algo`:** tile padding on MoE routing, wasted draft rejections, uncached prefix re-prefill.
- **`eta_traffic`:** unfused epilogue/combine DRAM round-trips, un-repacked quant layouts, uncoalesced loads, expert re-reads across colliding tokens, LLC misses.
- **`eta_issue`:** dequant VALU instructions competing with WMMA/TensorOps, barrier stalls, VGPR/register spills.
- **`eta_sched`:** host submit/commit-wait stalls, tail CU imbalance on skewed experts, cold/throttled clocks.

### Step 4: Pre-build decision rules for any new model
Before writing any model-specific kernel:
1. **Sparsity scaling (`E / k`):** Doubling `E / k` doubles `N_ridge,MoE` and shrinks optimal speculative draft width `W*` for a fixed dense/MoE split.
2. **Active-head share (`D_head / D_active`):** Whenever `vocab * d_model * b_head > 15%` of active decode bytes, head quantization or screening is a first-order lever.
3. **State-vs-weight crossover (`S*`):** Solve `D_KV(S*) = D_weights`. Past `S*`, weight tuning stops moving the needle — only KV quantization, MLA/GQA, sparse indexing, or recurrent state compression moves the roof.
4. **Amdahl gate (`>=15%` share):** Do not build a custom kernel for a class representing `<15%` of `T_roof` while larger classes sit below 80% of their roof.

### Worked RF-18 intake gate: Qwen3.8-27B Q4_K_XL on `gfx1151` (2026-12-30)

1. **Hardware probes (gfx1151):** `P_max = 54.5 TF`, `B_DRAM = 222.7 GB/s`, `B_LLC = 1064.5 GB/s`, `I*_DRAM = 244.7 FLOP/B`, `I*_LLC = 51.2 FLOP/B` (RF-02/RF-03).
2. **Roofline (`vein roofline --hw gfx1151 --tokens 4501 --context 4501`):** dense 24.7228 B matmul params (no routed MoE), 16.1006 GB dense + 1.0429 GB head; dense ridge `N = 79.7`; at 4,501 prompt tokens `F = 222.55 TFLOP`, compute roof **4,083.6 ms / 1,102 t/s**, DRAM floor 77.0 ms; decode weights 17.197 GB -> 77.22 ms (12.9 t/s), with 0.597 GB state at context 4,501 -> 79.90 ms (12.5 t/s).
3. **Pinned baseline (`llama-server` release `4a0c3570...`, Vulkan RADV, `-ngl 99 -c 8192 -b 2048 -ub 512`):** prompt 4,501 tokens in 10,403.5 ms = **432.6 t/s** (~21.4 TF); decode 64 tokens in 5,342.0 ms = **11.79 t/s** (84.8 ms/tok).
4. **Gate:** prefill is **39.2% of the 4,083.6 ms roof (2.55x headroom)** -> prefill kernel work is justified; decode is **93.4% of the 79.9 ms roof (1.06x headroom)** -> record **do not build** a decode path for this model. Because Vulkan dense probe is only 12.8 TF (below the 21.4 TF baseline; RF-07), prefill work must start on ROCm/HIP per `VISION.md`, targeting dense W8A8/grouped-raster kernels.

---

## 6. Task Inventory

Every task below targets either a **roof shift** (reducing `D_min` / `F_min`
or unlocking a higher hardware engine) or a specific **efficiency factor**
(`eta_*`), with an explicit measurement, acceptance gate, and kill criterion.
Cross-references point to [`../BACKLOG.md`](../BACKLOG.md) so tracking stays
in one place.

### Group A — Roofline Tooling and Hardware Calibration (Cross-Platform)

| ID | Task | Platform | Lever | Concrete command / acceptance gate | Kill / stop criterion | Backlog ref |
|---|---|---|---|---|---|---|
| **RF-01** | **Extend `libs/gguf_quant` and add `vein roofline` CLI** — **DONE 2026-12-30** | CPU (all) | Automation for all future models | Landed: `PrefillBytes`/`RooflineHw`/`RooflineResult`/`compute_roofline`, `ModelMeta`/`parse_meta` (per-layer KV heads, sliding-window pattern/key_length_swa, indexer top_k), `StateEstimate`/`estimate_state` (sparse-indexer and sliding-window caps), `BatchRoofline`/`compute_batch_roofline`, `SpecWidthResult`/`compute_spec_width` (`W*`) in `libs/gguf_quant/gguf.blood`; `vein roofline SHARD... [--hw gfx1151\|m5] [--mode all\|prefill\|decode\|batch\|spec] [--tokens N] [--batch B] [--width W] [--context S] [--max-width N] [--accept P] [--draft-ms X]` in `main.blood`; VM tests including automated Qwen4 and Gemma4 metadata fixtures in `libs/gguf_quant/gguf_quant_tests.blood`; `docs/cli.md` entry. Prints per-class params/bytes, `I*`, ridge points, prefill/decode roofs, per-layer KV/GDN state estimate, `S*`, batch/spec tick roof, `W*`, and Amdahl cap. Real-model CLI validation done 2026-12-30 on Qwen4-35B-A3B Q4_K_XL, Qwen3.6-35B-A3B Q4_K_XL, and Gemma-4-26B-A4B Q4_K_M (see §1–§4). | Keep pure `caps: []` in `libs/gguf_quant`; no model-specific hardcoding | Item 15 |
| **RF-02** | **Measure Strix Halo LLC re-read BW (`B_LLC`) on real `gfx1151`** — **DONE 2026-12-30** | Strix Halo | Calibrate `B_LLC` roof | Measured with `./vein read-bw 10` and `VEIN_VK_MEM=host ./vein read-bw 10` (checksum PASS): 16 MiB **1,064.5-1,088.4 GB/s slope** / **1,005.4-1,024.7 GB/s long**; 1024 MiB **238.8-242.1 GB/s slope** / **234.6-237.0 GB/s long**. LLC is ~4.5-4.8x DRAM; `BM=256` traffic (~288 GB/s at 38.7 TF: ~159 GB/s LLC + ~129 GB/s DRAM) uses ~15% of LLC and ~58% of DRAM; `BM=64` (~640 GB/s LLC + ~130 GB/s DRAM) uses ~60% of LLC and ~58% of DRAM. Recorded in §0. | Kill criterion not triggered (16 MiB BW >> 300 GB/s); LLC BW is not the prefill blocker | Item 15 |
| **RF-03** | **Capture `rocprofv3` kernel breakdown on current pure-Blood default host** — **DONE 2026-12-30** | Strix Halo | Ground `eta_*` baselines | Captured with `rocprofv3 --kernel-trace` on `vein-host-check` embedded pure kernels (Qwen4 Q4_K_XL): `pp1024` host 359.6 ms (2,847 t/s; kernel-busy 369.2 ms/pass, pure-Blood 43.4% / Gufo 55.6%); `pp4096` host 1,073.8 ms (3,814 t/s; kernel-busy 1,081.7 ms/pass, pure-Blood 34.6% / Gufo 65.0%, dense 45.5%, routed MoE 24.4%); `decode-gen` 18.74 ms/step (53.36 t/s device; kernel-busy 16.59 ms/step: dense Q8 GEMV 36.3%, HcMixQ8Fused 16.6%, MoE GEMV 22.0%, GDN 4.7%); `batch-gen B=4` 27.68 ms/step (141.8 t/s; MoE grouped+down 42.7%, dense batch Q8 GEMV 23.6%); `batch-gen B=8` 34.96 ms/step (226.2 t/s; dense Q8 GEMV 20.4%, MoE grouped+down 37.0%, GDN 14.2%, HcMixQ8Fused 11.2%); `dflash-gen depth=3` 25.3 ms/pass = 59.1 t/s (verify 20.68 ms 82%, draft 2.98 ms 12%, input 1.51 ms 6%, rollback 0.13 ms). Recorded in §1–§3. | None — RF-03 complete | Item 11 |

### Group B — Workload 1: Strix Halo Prefill (`pp1024` / `pp4096`)

| ID | Task | Platform | Lever | Concrete command / acceptance gate | Kill / stop criterion | Backlog ref |
|---|---|---|---|---|---|---|
| **RF-04** | **Fuse MoE `HcCombineMoe` + residual + next-layer norm/quantize epilogue** — **DONE 2026-12-30 (already fused in Gufo)** | Strix Halo (ROCm) | `eta_traffic` (attacks 125+54 ms = 14.7% of `pp4096`) | Audit of `gufo_host/host/model.blood` + Gufo `HcCombineMoeF16`/`HcCombineVec4`: `combine_moe_next` and `combine_mixer` already fuse residual, next-layer norm, tiled Q8 quantize, and inject partials. Trace: `HcCombineMoeF16` 93.6 ms/pass (37 calls), `HcCombineVec4` 40.5 ms/pass (38 calls); remaining standalone glue ~25 ms (`RmsNorm` 7.7, `QuantizeQ8Tiled` 5.4, `RouterTopK` 4.5, `Narrow` 4.0, `PleInject` 2.4, `Swiglu` 1.3). | No separate fusion remains; do not re-implement. Target standalone glue only if a concrete producer/consumer fusion is identified | Item 11 |
| **RF-05** | **Fuse routed MoE gate/up/SwiGLU -> down** (register/LDS 512-wide handoff) — **DONE 2026-12-30 (audit; fusion ceiling below gate)** | Strix Halo (ROCm) | `eta_traffic` + `eta_issue` (`RoutedDown` 23 TF -> 35+ TF) | Audit pp4096: gate/up+SwiGLU 163.5 ms (~33.6 TF), down 100.3 ms (~27.4 TF); 512-wide F16 intermediate is 33.5 MB -> max 0.30 ms/pass traffic saving (0.03% pp4096). Down-vs-gate/up TF gap is ~18.5 ms/pass (1.7% pp4096), below the 5% gate; fused kernel risks 177-VGPR cliff. | Do not pursue cross-boundary fusion; improve down TF directly or gate/up first | Item 11 |
| **RF-06** | **Audit and shrink the 416 ms `DenseF16GEMM` share** — **DONE 2026-12-30 (audit; no promotion clears gate)** | Strix Halo (ROCm) | `eta_issue` + `eta_traffic` (dense is 64.2% of FLOPs) | Audited 493.6 ms/pass dense on pp4096: `ssm_in` 172.0 ms (35.9 TF), `hc_mix_to` 64.3 (20.8), `ssm_out` pure 50.3 (41.0), `HcDown` 47.7 (28.1), pure W8A8 46.8 (29.4), `attn_in` 44.8 (34.5), `small_f16` 38.6 (5.3), `sh_down`/`attn_up` pure 13.3, PLE 7.4, indexer 7.1. A/B disabling pure small-K dense: 1,077.5 vs 1,081.4 ms (noise), bit-identical logits hash; no existing shape promotion clears >=1%. See §1 table. | Kill criterion applied: keep Gufo specialized kernels (`HcMix`, narrow `HcDown`, `attn_in`, `small_f16`) and current pure-Blood promotions (`ssm_out`, `sh_*`, `m>=512` W8A8) | Item 11 |
| **RF-07** | **Vulkan/RADV prefill diagnosis (`routed_q4k` / `dense_q8_0` 12.8 TF gap)** — **DONE 2026-12-30 (diagnosed; kill criterion applied)** | Strix Halo (Vulkan) | `eta_issue` + `eta_traffic` | Reproduced dense 12.83 TF and routed v2 13.4-14.2 TF across BM=64/128/256 (flat despite 4x traffic change -> not bandwidth). ACO ISA: dense `wmma=8/valu=200/lds=58/wait=67` (issue 0.39-0.56, ~21-30 TF), routed `wmma=64/valu=233/lds=294/wait=139` (issue 0.82-0.90, ~40-45 TF); measured ~13-14 TF -> barrier/latency stalls dominate; dense f16-dequant ceiling <30 TF without `VK_NV_cooperative_matrix2` W8A8 rescale. | No Vulkan prefill win claim without clearing 30 TF; ROCm/HIP is first-class for prefill per `VISION.md`; keep Vulkan/RADV as kernel lab | Item 11 |

### Group C — Workload 2: Strix Halo Decode and Speculative Decode (`B = 1`)

| ID | Task | Platform | Lever | Concrete command / acceptance gate | Kill / stop criterion | Backlog ref |
|---|---|---|---|---|---|---|
| **RF-08** | **FP16/BF16 GDN recurrent state on Linux host** (halving ~120 MiB -> ~60 MiB per token/slot) — **REJECTED 2026-12-30 (prototype; KL drift >0.01, no speed gain)** | Strix Halo (ROCm) | Roof shift (`-63 MB/tok` per slot, `-504 MB/tick` at `B=8`) | Opt-in `VEIN_GDN_F16=1` own f16-state GDN kernels (`gufo_host/blood_q4_0.hip.cpp`: conv/prep/recur/epilogue + f32->f16 state init) wired through `gufo_host/shim.cpp` and `host/decode.blood`; `decode-check N=1024`: top1 matched, KL vs prefill **0.0188** vs baseline 0.01265, relative L2 0.159 vs 0.132; `decode-gen graph=1`: 17.18 ms/step (58.2 t/s) vs baseline 17.07 ms (58.6 t/s), no speed gain; greedy diverges. | Kill criterion triggered: KL >0.01 and no gain; keep default f32, code remains opt-in for reference | New (item 15) |
| **RF-09** | **Evaluate Q4/IQ4 dense projection decode path** (halving ~1.96 GB dense decode traffic) — **REJECTED 2026-12-30 (quality gate fails: no subset closes greedy parity)** | Strix Halo (ROCm) | Roof shift (`~70 -> ~95-105 t/s` plain `B=1` roof) | Opt-in `VEIN_Q4_DENSE=1` load-time Q8_0->Q4_K conversion (`QuantizeQ8_0ToQ4K`) + Q4_K dense vec dispatch; group mask `VEIN_Q4_GROUPS` (bits: ssm_in, qkv, mix_out, sh_*, attn/ffn down/up, head). Default subset mask=3 (ssm_in+qkv): decode-gen N=1024 K=16 **16.99 -> 15.07 ms/step (58.9 -> 66.3 t/s, +12.7%)**; greedy tokens match baseline on 2/3 synthetic streams (third degenerate stream differs by 1 token); decode-vs-prefill KL 0.01388 vs baseline 0.01265; direct Q4-vs-Q8 logit MAE 0.163, top1 matched, top5/top10 overlap 2/5 and 3/10; natural-prompt greedy matched 1/3 prompts (factual answers intact). Narrower subsets: qkv-only mask=2 **+2.2%** (60.2 t/s, greedy 2/3 natural prompts), ssm_in-only mask=1 **+9.2%** (64.3 t/s, greedy 0/3 natural prompts). Own Q4_0 path (`VEIN_Q4_MODE=q40`, `gufo_host/blood_q4_0.hip.cpp`: 2-pass LS quantizer + Q8_1-input GEMV) runs at similar speed (mask3 65.9 t/s, mask63 69.7 t/s) but worse quality than Q4_K (mask3 MAE 0.196, KL 0.0549; mask63 MAE 0.225, KL 0.0444). Own Q6_K quantizer (`VEIN_Q4_MODE=q6k`, Gufo Q6_K dense vec kernel) is also implemented but slower and not better quality (mask3 60.9 t/s, MAE 0.215, KL 0.0159; mask63 60.7 t/s, MAE 0.179, KL 0.0426). Q4_K mask3 remains best. Batch `B=8` (`batch-gen N=1024 K=16 graph=1`) shows the expected smaller gain: **36.22 ms/step (219.7 agg t/s) vs baseline 36.51 ms (216.8 agg t/s, +1.3%)**, with identical first-session greedy tokens and same 122/128 teacher-forced agreement. All groups mask=63 Q4_K: **14.22-14.43 ms/step (69.3-70.3 t/s, +17-19%)** but diverges on greedy parity and KL 0.0193. | Kill criterion triggered: mask3 natural-prompt greedy parity 1/3 (mask2 2/3, mask1 0/3); Q4_K mask3 direct logit MAE 0.163; Q4_0/Q6_K experiments worse; keep default Q8 | New (item 15) |
| **RF-10** | **Grammar-guided sparse head skipping for constrained decoding** — **DONE 2026-12-30 (already implemented; live test PASS)** | Strix Halo (ROCm) | Roof shift (recovers full-head cost on constrained greedy) | Audit: `serve_multi.blood` `m_refresh_constraint` builds per-token allowed bitmasks when `!full_logits`; `decode_heads_mask` feeds them to `decode_head_screen_mask`/`gk_head_screen_masks`; `all_forced` skips the head entirely when every active slot has exactly one allowed token; `m_apply_constraint` masks full logits on the `full_logits` fallback path. VM test `m_refresh_constraint tracks forced tokens and advances` passes (1/1); rebuilt host `blood check` PASS; live `tools/server_protocol_test.py::test_constrained_decoding` PASS (25.9 s). | Implementation already in shared tree; no duplicate work | Item 14 |

### Group D — Workload 3: Strix Halo Multi-User Serving (`B = 2..8`, Long Context)

| ID | Task | Platform | Lever | Concrete command / acceptance gate | Kill / stop criterion | Backlog ref |
|---|---|---|---|---|---|---|
| **RF-11** | **Unify continuous prefill/decode chunk mixing** (cover cached suffixes, `<96`, and `>4,096` busy prompts without stalling decode slots) — **DONE 2026-12-30 (already implemented; live test PASS)** | Strix Halo (ROCm) | `eta_sched` + `eta_traffic` (weight reuse across decode+prefill) | Audit: `m_prefill_step` runs chunked prefill (`PREFILL_SLICE`) or short suffix (`<96`) per tick while active slots decode; packed prefill advances `VEIN_PACK_LAYERS` layers (default 4) per tick; cached suffix bases (`pf_base`) and `>4,096` prompts use chunked path. Rebuilt current host, live `test_busy_packed_prefill_overlaps_active_decode` **PASS** (33.6 s; health max latency <0.35 s while 9.5k-token prompt prefills). | Mixed-load replenishing bench (`steady_tps`, `agg_tps`, p95 ITL, `tail_s`) not run in this step; no scheduler code changes needed | Items 12, 14 |
| **RF-12** | **Sweep and verify joint `(B, W)` MoE kernel crossover & width table** — **DONE 2026-12-30** | Strix Halo (ROCm) | `eta_algo` + `eta_traffic` (avoid MoE re-reads and over-drafting) | Measured `batch-gen` and `batch-dflash-gen` (adaptive depth=3 + fixed depth 1-3) across `B=1,2,4,8`: plain 57.7/95.5/141.8/229-230 t/s; adaptive spec 70.6/173.6/212.3/212.6-219.9 t/s; verify pass 20.6/26.7/34.1/61.6-63.9 ms. At `B=8` plain AR beats spec (paired 229-230 vs 213-220 t/s); at `B=4` spec is 1.50x plain. Table in §3. | Adaptive-width HIP graphs stay disabled (item 12); `W*(8)=1` (AR) | Items 2, 12 |
| **RF-13** | **Opt-in Q8 / int16 KV cache + late-tool prefix preservation** — **PARTIAL 2026-12-30 (prefix preservation implemented; Q8 KV passes a simulated quality test; int8 storage kernels not written)** | Strix Halo (ROCm) | Roof shift (long-context multi-user KV & prefix reuse) | Late-tool prefix preservation is already implemented: system prefix includes reasoning/tools/developer messages, `cache_prefix_messages`/`cache_prefix_tokens` capture custom boundaries, and `docs/server-api.md` documents reuse; VM tests cover prefix copy. Q8 KV quality was simulated by rounding K/V in the f16 cache (see "KV quantization and the KL noise floor" below). The cache is still f16: int8 storage needs new load paths in the prefill, decode and batch attention kernels, plus snapshot and prefix-copy sizes. | Keep KV quant default-off until 16k-32k quality gate; prefix-preservation portion done | Item 14 |

### Group E — Workload 4: Apple Silicon (M5 Metal)

| ID | Task | Platform | Lever | Concrete command / acceptance gate | Kill / stop criterion | Backlog ref |
|---|---|---|---|---|---|---|
| **RF-14** | **Repack MoE weights to 16-byte vector-aligned layout (Gemma-4 Q4_0 first, then Qwen3.6)** — **PARTIAL 2026-12-30 (Gemma-4 MoE repack already in commit b811605; verified on M5; target not met; Qwen3.6 MoE repack remains)** | macOS M5 | `eta_traffic` (~92 -> ~127-153 GB/s on MoE) | Mac verification of HEAD `2b12a09`: `just check-metal` PASS (grouped MoE matches CPU reference); `gemma4 bench` 20.03 ms/token (49.9 t/s GPU 19.7 ms / 50.7 t/s) vs target >=55 t/s; `prefill-bench N=512` 472.5 ms (1083.5 t/s, reps vary 1081-1090) vs target >=1,170 t/s; `N=32` and `N=128` not measured; commit b811605 already implements `q4_moe_pack` + 16-byte `uint4` MoE loads. Qwen3.6 MoE experts: only IQ4_XS (type 23) is repacked, by `q_repack_tensor` and commit 774df0c; IQ3_S and Q6_K keep the GGUF layout. **Measured 2027-01-02** on Qwen3.6-35B-A3B-UD-IQ4_XS, where all 78 gate/up expert tensors are IQ3_S, 512-token `qwen prefill-profile`: the IQ3_S expert GEMMs are 163.5 ms of a 508.4 ms pass (32.2%) reading 9.46 GB at **57.8 GB/s**, against 74.5 GB/s for the repacked IQ4_XS down path (5.85 GB, 78.5 ms). Both sit below a ~120 GB/s roof, and IQ3_S spends more work per weight (8 grid lookups plus 16 sign bits per 32 weights, versus no lookup for IQ4_XS), so the remaining half is not evidently an addressing problem: another repack cannot be assumed to pay, and the lever to test is decode arithmetic, including re-quantising the experts to a format the TensorOps path already loads. A timing probe that replaced the grid lookups with arithmetic was inconclusive (total 544 ms against 508 ms baseline, host load 5), so this remains an inference from throughput and layout, not an A/B. | Target gap remains: Gemma decode/prefill need further kernel work (structural 240 small GEMVs); Qwen3.6 MoE repack not started | Item 13 |
| **RF-15** | **Fuse Qwen3.6 `pp512` memory-bound glue (~78 ms = 14% of pass)** and investigate NAX register-fragment MoE loader | macOS M5 | `eta_traffic` + `eta_issue` | Paired warm-clock `qwen prefill-profile` on 512 tokens; top-1 and top-10 10/10 parity vs baseline; benchmark against `mlx-community/Qwen3.6-35B-A3B-4bit` once downloaded | Revert any fusion that raises register pressure and regresses dense/MoE TensorOps throughput | Item 13 |
| **RF-16** | **Implement Mac batched decode (`B = 2..8`) with batch-adaptive DFlash/MTP** | macOS M5 | Roof shift (amortize weights across `B`) | Verify `B = 1..8` output parity vs solo; implement `W*(B)` policy (`K=8` at `B=1`, `K=4` at `B=2`, `K<=2`/AR at `B=8`); compare aggregate t/s against Splash 1.9.3 on same M5. **Measured 2027-01-02** after wiring the existing engine entry points to `vein gemma4 batch-check` and `vein qwen batch-check`, plus the matching `batch-bench` verbs (they were unreachable from the CLI, so neither had ever run end to end). Gemma-4 parity is exact: B=1/2/4/8 maxdiff 0.000000000, greedy ok. **Qwen is not parity-clean**: `q_decode_batch` differs from the solo `q_forward` by maxdiff 0.767756224 at B=1 and 0.854793549 at B=2/4/8 over 4 steps, with greedy still agreeing. **Throughput, re-measured on a quiet host** (qwen 4 runs at load 1.9-3.8, gemma 2 runs at load 5-18, reps 16 and 32): qwen aggregate t/s at B=1/2/4/8 is 51-53 / 70-73 / 106 / 122, a speedup of 1.00 / 1.33 / 2.00 / 2.31, and one sequence through the batched path costs 1.14-1.20x the solo path, so the batch entry point is not the problem. Gemma-4 aggregate is 46 / 67 / 75 / 71 t/s at B=1/2/4/8 (1.00 / 1.46 / 1.62 / 1.53), so **its aggregate is flat from B=4**: the 4-to-8 change is 2-6% across bench runs and 1.7% in profiled runs, so "regresses at B=8" is not established, while "B=8 buys nothing over B=4" is. **Where the time goes** (`vein gemma4 batch-decode-profile`, per-pipe device time, one step at B=8): dense `gemv_q4_0_f32x_batch8` 57.8 ms of 104.5, `moe_gu_grouped_gemv_f32` 27.1 ms, `moe_down_grouped_gemv_f32` 15.4 ms, and every other pipe under 1 ms. Per token the dense term is 7.16 ms at B=8 against 8.16 at B=1, and MoE gate/up 3.38 against 4.34, so tripling B costs almost nothing per token. **Why the implied 8x is not available:** the weight block is already shared across tokens in both kernels (`gemv_q4_f32_batch_impl` loads one 18-byte block then accumulates NB rows, and `moe_tiles` groups the tokens per expert so `moe_gemv_row_f32` sweeps each expert once), so the weight sweep is already amortised. What does not amortise is the activation side: 32 floats, 128 bytes, per token per weight block against 18 bytes of weights, plus four int-to-float conversions per two bytes of weights. Timing-only shader variants on the same binary at B=8 isolate both: removing the conversions takes the dense pipe 57.8 to 42.0 ms (-27%), and reading one activation instead of four takes it to 44.3 ms (-23%). The per-token cost is therefore split roughly evenly between unpack arithmetic and activation fetches, and fitting it across B gives 7.02 + 1.14/B ms per token, so a perfect weight amortisation is worth at most about 14% of the dense term. The levers are a cheaper unpack (an integer dot over the nibbles instead of per-nibble int-to-float) and fewer activation bytes per weight (half-precision activations, or register-blocking more output rows per activation fetch): a tenth to a quarter each, not multiples. The first of those was built and measured: register-blocking four output rows per activation fetch took the dense pipe from 28.8..29.3 to 18.1..19.1 ms at B=4 and from 57.3..58.0 to 50.5..51.1 at B=8, and was then rejected because the restructured loop is only bitwise equal to B=1 under safe math while the engine compiles shaders with `MTLMathModeFast` (E66 in `docs/mac-experiments.md`). **Correction:** the first run of both benches, taken at load ~5 while other agents were mid-build, reported gemma-4 B=1 at 60.6 ms and qwen B=2 at 76.8 ms; neither reproduces (21.7 ms and 28.2 ms), so an earlier note here claiming "B=2 is slower than B=1" was contention and is withdrawn. The commands are `vein gemma4 batch-bench` and `vein qwen batch-bench`. | Keep solo `B = 1` fast path regression-free | Item 13 (`nanoattention-muse-glimmer.md`) |
| **RF-17** | **Prototype ANE FFN offload for Mac `B >= 4` decode** | macOS M5 | Roof shift (overlap ANE + GPU, +13-22% seen on Splash 1.9.3) | Prototype only after `RF-14` and `RF-16`; paired warm-clock `B = 8` A/B with exact output parity | Skip for `B = 1` (Splash 1.9.3 showed negligible `B = 1` gain) | Item 13 (`nanoattention-muse-glimmer.md`) |

### Group F — Future Models Onboarding Protocol ("Other Models Down the Line")

| ID | Task | Platform | Lever | Concrete command / acceptance gate | Kill / stop criterion | Backlog ref |
|---|---|---|---|---|---|---|
| **RF-18** | **Run the 4-step roofline intake gate before writing any code for a new model or hardware target** — **DONE 2026-12-30 (worked on Qwen3.8-27B/gfx1151)** | All | Prevents wasted kernel work | 1. Hardware probes: `P_max=54.5 TF`, `B_DRAM=222.7 GB/s`, `B_LLC=1064.5 GB/s` (gfx1151).<br>2. `vein roofline` Qwen3.8-27B Q4_K_XL: dense 24.72 B params; 4,501-token prefill roof 4,083.6 ms/1,102 t/s; decode with state roof 79.9 ms/12.5 t/s.<br>3. Pinned llama.cpp Vulkan baseline: prefill 432.6 t/s (10,403.5 ms), decode 11.79 t/s (84.8 ms/tok).<br>4. Prefill 39.2% of roof (2.55x headroom) -> proceed on ROCm dense kernels; decode 93.4% of roof (1.06x) -> record do not build. Worked table in §5. | Stop if baseline >=75% of roof on target workload and no roof-shifting lever; decode path rejected | New (item 15) |

### KV quantization and the KL noise floor

Method: Qwen4-35B-A3B Q4_K_XL on `gfx1151`, resident prefill in 4,096-token
passes, with K and V rounded in place to a symmetric grid (f16 scale) after
every cache write and before attention reads them. Storage stays f16, so this
measures quality only, not speed or memory. Logits are compared with the
unmodified run at every 64th position; the unmodified run repeats exactly.
Text is this repo's and its docs' Markdown. `se` is the standard error of the
NLL change.

| K/V grid | 16k text A (256 pos) | 16k text B (256 pos) | 28k text (448 pos) | 28k NLL change |
|---|---:|---:|---:|---:|
| 12-bit, groups of 32 (noise floor) | KL 0.0095 | 0.0089 | 0.0089 | +0.0205 (se 0.0088) |
| 8-bit, groups of 32 | 0.0093 | 0.0099 | 0.0094 | +0.0126 (se 0.0083) |
| 8-bit, one scale per head row (256) | 0.0113 | 0.0102 | 0.0101 | +0.0027 (se 0.0089) |
| 4-bit, groups of 32 | 0.0218 | 0.0290 | 0.0239 | +0.0260 (se 0.0126) |
| 2-bit, groups of 32 (known bad) | 0.3948 | 0.4008 | 0.4210 | +0.3775 (se 0.0605) |

On a repeated document (recall over 8k and 16k tokens) every 8-bit run kept
the baseline top-1 at all 126 and 190 scored positions; 2-bit lost 11 and 16.

- 8-bit K/V is indistinguishable from the 12-bit noise floor here. 28k text
  reuses text A, so the columns are not independent. Decode steps, batching,
  other languages and needle questions were not tested.
- Expected gain is capacity, not speed: a full 32k slot's K/V drops from
  671 MB to about 337 MB, while reads fall by at most 21 MB per token
  (under 1% of `B = 1` decode traffic).
- **Mean KL <= 0.01 is not a usable gate for this model**: near-lossless
  rounding already gives about 0.009 and changes top-1 at 3-5% of positions.
  Gate on NLL change with its standard error, against a noise-floor control.
- `RF-08` and `RF-09` were judged with single-position KL and short greedy
  parity, which this noise floor makes inconclusive. `RF-08` still fails on
  speed (no gain). The quality rejection of `RF-09` Q4_K `ssm_in+qkv`
  (+12.7% at `B = 1`) needs re-testing with many positions through the decode
  path.
- `blood-host decode-nll SHARD1 SHARD2 TOKENS N K [STRIDE] [PREFIX]` is that
  re-test: prefill `N`, teacher-force `K` known tokens one at a time through
  the decode path, and write per-position NLL and top-1 for every position plus
  a full-logits row every `STRIDE` (a row is ~1 MB, so only the KL positions
  are dumped, each ending in the 8-byte FNV-1a checksum the dump writer
  appends). Two runs pair offline with `tools/decode_nll.py pair`, which
  reports the paired NLL change with a block-based standard error, a one-sided
  upper bound against a **required** `--max-nll-delta`, and KL/top-1
  agreement. That ceiling is a chosen tolerance, not a measured floor: the rows
  above put 4-bit K/V at +0.026 NLL, so a loose ceiling such as 0.05 would pass
  clear degradation, and the run script presets 0.01 as a judgement. Controls
  and the speed A/B (run first, off/on/on/off) live in
  `tools/rf09_decode_nll.sh`. No switch in this build is near-lossless
  (`VEIN_Q4_*` is 4/6-bit weights, `VEIN_GDN_F16` moves the recurrent state
  to f16, the 12-bit K/V grid above is not a runtime switch), so until one
  exists the floor is the identical-run control.
- Group bits, and what actually reaches Q4. `load_block` in
  `gufo_host/host/model.blood` files them as 0 `ssm_in`, 1 `qkv`, 2
  `mix_out`, 3 `sh_gate`/`sh_up`/`sh_down`, 4 `attn_down`/`attn_up`/
  `ffn_down`/`ffn_up`, 5 the head's down/up; with `VEIN_Q4_GROUPS` unset,
  `Q4GroupEnabled` in `shim.cpp` enables `group < 2`, so the default mask 3
  is `ssm_in` + `qkv` only (`mix_out` is bit 2, mask 4). A converted weight
  is used only by `gk_dense_q8_vec`, and only when
  `w_gate == nullptr && n <= 8 && k % 256 == 0`, so:
  - bits 0-2 are reached by every single-stream decode and verify pass —
    `decode_layer`, `decode_layer_batch` and `decode_layer_batch_spec` all
    project through `vec_pre` → `gk_dense_q8_vec`, which keeps the Q4_K path
    only while a pass is at most 8 rows: true for decode (`n = 1`),
    `dflash-gen` verify (`n = drafts + 1`), and uniform batching up to
    `B = 8` (which is why `B = 8` still moved +1.3%), but not for a batched
    speculative pass whose `b * w` rows exceed 8;
  - bit 3 only through `sh_down`: the grouped `sh_gate`/`sh_up` call passes
    `w_gate`, and the Q4 branch requires it null;
  - bit 4 only on the layers that call `mixer` instead of `fused_mix` (layer
    0 and the PLE layers), because `fused_mix`'s mixer down/up run inside
    `HcMixQ8Fused` on Q8 weights;
  - bit 5 in every head path, since `decode_head_rows` and both screened paths
    share `head_prep`;
  - never in the prefill or weight-heavy batch passes, which use
    `gk_dense_f16`, `gk_dense_bf16` or the tiled `gk_dense_q8`; none of them
    reads the Q4 map.

### RF-09 re-test through the decode path (2027-01-01)

`tools/rf09_decode_nll.sh`, Qwen4-35B-A3B Q4_K_XL on `gfx1151`, `N=1024`,
8,000 teacher-forced positions of this repo's Markdown, Blood and Python (one
document), `halo-box` stopped. NLL change is against Q8 with a standard error
over blocks of 128 positions; the tolerance of 0.01 was chosen beforehand.

| Variant | NLL change | Upper 95% bound | Top-1 unchanged | Mean KL (125 rows) |
|---|---:|---:|---:|---:|
| repeat run; switch on with no group converted | 0 (identical) | 0 | 100% | 0 |
| mask 3 (`ssm_in` + `qkv`) | -0.0006 (se 0.0024) | +0.0034, pass | 95.9% | 0.020 |
| mask 63 (all groups) | +0.0157 (se 0.0035) | +0.0215, fail | 94.0% | 0.042 |

Speed over 512 tokens, off/on/on/off: plain decode median step 16.19 -> 14.33 ms
(61.7 -> 69.8 t/s, +13%). DFlash 92.6, 84.5, 92.3, 87.1 t/s: no gain resolved,
and emitted tokens per pass fell from 2.17 to 2.07 on this one prompt. That
DFlash line is the weakest number here: each side repeated identical passes
(235 and 247 passes, same tokens), yet per-pass time ran 23.5 and 25.0 ms off
against 24.5 and 22.4 ms on, so the repeats moved further than the setting did,
and nothing recorded machine load during that run. The A/B now requires every
switch-on run to be faster than every switch-off run (`tools/speed_ab.py`, exact
one-sided rank test, `SPEED_ROUNDS` rounds of off/on/on/off), decides DFlash on
its **per-pass median** (a mean over passes carries every slow pass, and falls
back to the mean when the host does not print the median), prints tokens and
accepted drafts per pass beside it, and exits `6`
(inconclusive, not "no gain") when a run overlapped other CPU or GPU work. Two
runs per side cannot reach p <= 0.05 (best case 0.167), which the verdict says
out loud.

Mask 3 is therefore a candidate for plain `B = 1` decode only. The default is
still Q8. Other languages, needle questions, chat prompts and contexts past 9k
tokens were not tested. The host
ran with Blood `w8a8_hcdown` disabled by a kernel ABI mismatch.
