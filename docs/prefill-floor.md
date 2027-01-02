# Best-case time for the non-matmul part of a Strix prefill pass

**1.5x is unlikely, and it depends most on how fast the dense and MoE kernels can
run.** A `pp4096` pass takes 1,082 ms: 756 ms in dense and MoE kernels, which
average 31 TF, and 326 ms in everything else. With today's kernel layout the 326 ms
can't go below about **221 ms**. Reaching the 721 ms target then needs dense and MoE
to average **47.2 TF**. The best dense kernel in the RF-06 audit reaches 41.

Two untested layout changes could lower that to about **43.5-45.0 TF**: let the GDN
kernel do its own convolution (up to 36 ms) and fuse the PLE launches (up to 5 ms).

| Case | Pass | vs Gufo 0.44.0 |
|---|---:|---:|
| Everything at its limit: 54.5 TF, 221 ms | 654 ms | 1.65x |
| 41 TF, 221 ms | 796 ms | 1.36x |
| Realistic: 41 TF, half the other headroom recovered | 849 ms | 1.27x |

The rest of this note gives each group its kernels, traffic, floor and fusion
verdict, then the combination. The arithmetic is in `tools/prefill_floor.py`
(`python3 tools/prefill_floor.py`); the tests are `tools/test_prefill_floor.py`.

## What the numbers rest on

Nothing here is a new measurement. The pass and its split are the 2026-12-30
`rocprofv3` trace summarised in [`roofline.md`](roofline.md), 3 passes averaged.
Every shape comes from the prefill source and every roof from the measured
hardware table there:

| quantity | value | source |
|---|---:|---|
| `B_DRAM` | 222.7 GB/s | `vk-probe` copy ceiling |
| `B_LLC` | 1,064.5 GB/s | `read-bw`, 16 MiB slope |
| `C_LLC` | 32 MB | Infinity Cache |
| `P_wmma` | 54.5 TF | `vein coop-probe`, FP16 WMMA |
| `P_shader` | 27.25 TF | **derived**: half the WMMA rate, i.e. RDNA3.5 issues twice the vector F32 FMA rate on the matrix cores |

The dimension that decides every byte count is the residual width: `HC` = 8,192
(4 streams x 2,048), over a 2,048-wide hidden row (`HID`) with a 256-wide mixer
rank (`gufo_host/host/layer.blood`:31-34). A pass is 30 GDN layers and 10
attention layers (`(il + 1) % 4 != 0`, `model.blood`:169), with the n-gram (PLE)
block inside layer 1 (`model.blood`:255), at N = 4,096 tokens.

The Q8 activation layout recurs in every count: `(N/16) x (K/32) x 576` bytes
(`kernels.hip.cpp`:2032-2039), 1.125 bytes per element.

## Mixers/combine: 145 ms measured, 123 ms floor

Two kernels, 40 calls each: `combine_mixer` (`HcCombineF16`, `model.blood`:576)
and `combine_moe` (`HcCombineMoeF16`, `model.blood`:595-599). Both are already
fused epilogues (RF-04 below), so their cost is the traffic they move.

| call | calls/pass | read | write |
|---|---:|---:|---:|
| `combine_moe_next` | 38 | 256.3 MiB | 164.1 MiB |
| `combine_moe`, layer 0, F32 residual | 1 | 320.3 MiB | 128.1 MiB |
| `combine_moe`, layer 39, BF16 residual | 1 | 256.3 MiB | 128.1 MiB |
| `combine_mixer`, BF16 residual | 38 | 96.1 MiB | 132.1 MiB |
| `combine_mixer`, F32 residual (layers 0-1) | 2 | 160.1 MiB | 132.1 MiB |

The largest call reads the eight expert rows the MoE down projection wrote,
`s.down` = 4,096 x 8 x 2,048 halves = 128 MiB (`model.blood`:446), plus the
shared expert row 32 MiB, one router logit per row (the shared expert's gate,
16 KB) and the residual 64 MiB; it writes the residual 64 MiB, the next layer's
F16 norm 64 MiB and its Q8 tiles 36 MiB. That is 27.3 GB of traffic per pass,
122.7 ms at DRAM.

- **Cache:** no. The smallest call still moves 228 MiB; if the whole group were
  cache-resident its floor would be 25.8 ms, which nothing in this path allows.
  Only the 32 KB gamma and the 128 KB inject partials fit.
- **Fusion (RF-04, checked first):** already done. `HcCombineF16` defers the
  residual update and writes the next layer's norm, its Q8 tiles and its inject
  partials; `HcCombineMoeF16` settles that deferred update and forms the MoE
  epilogue in registers, never writing it (`kernels.hpp`:196-233). No unfused
  neighbour is left to absorb, and the headroom is only 1.18x.
- Folding `moe_down` into `combine_moe` would remove the 128 MiB round trip only
  by reducing the eight slots of a token inside a kernel whose tiles are
  expert-major; atomics into the residual move that traffic rather than remove
  it.

## GDN: 75 ms measured, 51 ms floor

One kernel per GDN layer, 30 calls: `gk_gdn` (`model.blood`:559) launching
`GatedDeltaNet` on the prefill `row_split` route with `convolved` set
(`shim.cpp`:320). Per call it reads the [qkv|z] projection 192 MiB, the
convolution rows 128 MiB, alpha/beta 1 MiB, the rolling conv state and the
recurrent state 2 MiB; it writes the F16 output rows 32 MiB and the state 2 MiB.
11.2 GB per pass, 50.5 ms at DRAM.

The delta rule's arithmetic (3 x d^2 per token and value head, d = 128, 32 heads)
is 0.39 TFLOP per pass: 7.1 ms at the matrix rate, 14.2 ms at the derived shader
rate, both far below the traffic floor, so GDN is memory bound.

- **Cache:** only the 2 MiB recurrent state and the 96 KB conv history stay hot;
  the 192 MiB projection rows and 128 MiB conv rows cannot.
- **Fusion:** the causal conv is already fused into `ssm_in` (`model.blood`:557,
  the "fused conv boundary" of the RF-06 audit), and that is the problem: the
  conv rows are written by `ssm_in` and read back here. The other route exists —
  `gk_gdn_unconv` (`shim.cpp`:331) convolves inside GDN, as
  `host/batch.blood`:761 already uses — and taking it drops 256 MiB per layer,
  **8.06 GB and 36.2 ms per pass**, half of it from the GDN read and half from
  the `ssm_in` write. That is the largest single cut available in the
  326 ms. It has not been run.

## Attention: 59 ms measured, 19 ms floor

`gk_attend` (`model.blood`:571) per attention layer, 10 calls,
each split into a dense launch for the first 2,048 rows and a masked one
above them (`shim.cpp`:588, `kBudget` = 2,048 at `shim.cpp`:450).
Per layer it reads the 16-head query and gate rows 64 MiB each, both F16 KV
caches 4 MiB each and the 4 MiB block mask, and writes the 64 MiB context
row: 204 MiB, 2.14 GB per pass.

The arithmetic is what binds. Below the budget a row sees its own prefix; above
it, the indexer's 512 selected blocks = 2,048 keys plus the tail of its own block
(4 keys, `kernels.hpp`:1021). That is 6.3M query-key pairs per layer, x 16 heads
x (2d for QK + 2d for PV) = 103.2 GFLOP per layer, 1.03 TFLOP per pass.

- **Floor:** 18.9 ms is compute at 54.5 TF; traffic alone would be 9.6 ms. If the
  softmax ran on the shader cores alone the bound would be 37.9 ms, so the real
  floor sits between 18.9 and 37.9 ms. This is the one group where the lower
  figure should not be quoted without a measurement.
- **Cache:** the 4 MiB KV caches, the 4 MiB mask and the 8 MiB index blocks fit;
  the 67 MiB query and output rows do not, so 2.0 ms is not reachable.
- **Fusion:** the output gate and the softmax are already inside the same launch.
  The remaining candidate is the indexer's `SelectBlocks`, 2.5 ms of a 19 ms
  group — not worth the risk.

## Other: 47 ms measured, 29 ms floor

Everything else in the layer path. `roofline.md` names only 25.3 ms of the
recorded 47.3 ms (`RmsNorm` 7.7, `QuantizeQ8Tiled` 5.4, `RouterTopK` 4.5,
`Narrow` 4.0, `PleInject` 2.4, `Swiglu` 1.3), so the per-kernel split below is
this note's reading of the call list, not a measurement. 6.41 GB per pass,
28.8 ms at DRAM.

| kernel | calls | traffic |
|---|---:|---:|
| `ple`: PleGate + norm + conv + inject | 1 | 1,184 MiB |
| `rms_norm`: ple gate, ple query, layers 0-1 | 4 | 1,024 MiB |
| `quantize_q8` of the attention output | 10 | 820 MiB |
| `swiglu_half` | 40 | 800 MiB |
| `narrow` / `narrow_bf16`: mixed and ple rows | 13 | 696 MiB |
| `hc_epilogue`, layers 0-1 | 2 | 328 MiB |
| `quantize_q8` of the mixer input, layers 0-1 | 2 | 328 MiB |
| `index_keys` + `index_select` | 20 | 353 MiB |
| `expand_res16`, layer 39 | 1 | 192 MiB |
| `router_topk` + expert counts | 40 | 172 MiB |
| `compact`, `silu_scale`, narrow low-rank rows | 84 | 112 MiB |

- The PLE block alone is 1.18 GB for one layer: four launches (`shim.cpp`:603)
  each reading and writing the 8,192-wide rows. One fused pass over gate,
  query, value and the residual would cut it to 544 MiB, **5.4 ms**.
- **Cache:** the 4 MiB router logits and the 262 KB index blocks fit; every other
  kernel here moves 32-640 MiB. The group's whole traffic in cache would be
  6.0 ms.
- **Fusion:** nothing here is fused yet, and the PLE pass is the only candidate
  worth a change. `expand_res16` (0.9 ms) exists because layer 39 has to leave
  BF16 before the last combine.

## Putting it together

| dense + MoE rate | matmul | rest at floor (221 ms) | rest, half the headroom (273 ms) | rest unchanged (326 ms) |
|---|---:|---:|---:|---:|
| 31 TF (today) | 760.8 | 982 | 1,034 | 1,086 |
| 41 TF (best dense kernel here) | 575.2 | 796 | 849 | 901 |
| 54.5 TF (ceiling) | 432.7 | **654** | 706 | 758 |

Best case 654 ms = 1.65x over the recorded 1,081.7 ms. The realistic case,
849 ms = 1.27x, takes the matrix work at 41 TF — the 41.0 TF
`q8f16reg` reaches on `ssm_out` and `mix_out` in the RF-06 audit, the best any
kernel of these shapes has measured here — and lets each non-matrix group keep
half its headroom, since the combines already run at 1.18x of their floor and
the GDN fusion is unmeasured.

The rate needed for 721 ms:

| rest of the pass | matrix rate needed | verdict |
|---|---:|---|
| at the floor (221 ms) | 47.2 TF | 1.52x today's rate |
| half the headroom (273 ms) | 52.7 TF | 97% of the ceiling |
| unchanged (326 ms) | 59.6 TF | above the 54.5 TF ceiling: ruled out |

**Unlikely.** Even with everything else at its floor, the matrix kernels must run
1.5x faster than today, above the best dense kernel measured here. The dependency order is the dense/MoE rate (decisive),
then the GDN conv round trip, then PLE. The mixers/combine group cannot move
more than 22 ms with its current traffic.

The two fusions are not in the 221 ms floor. They are worth 41.6 ms of the
pass in total, but only 23.5 ms of it inside the 326 ms: the GDN read is 18.1 ms
of this group, and the other 18.1 ms is the conv write inside `ssm_in`, part of
the 492 ms dense group. That half may save less, because `ssm_in` may be limited by
arithmetic rather than by writes. PLE is 5.4 ms. Claiming
both would put the non-matrix floor at 197 ms, so the target needs 45.0 TF, or
43.5 TF if the `ssm_in` write also saves its full 18.1 ms.

## Where the sources disagree

`roofline.md` section 1 carries two splits of the same trace:

- mixers/combine: the group table says 144.5 ms (HcCombineMoeF16 101.4 +
  HcCombineVec4 43.1); the per-kernel paragraph in the same section says 134.1 ms
  (93.6 x 37 calls + 40.5 x 38 calls). This note uses 144.5.
- other: the group table says 47.3 ms; the named glue kernels add to 25.3 ms.

The call counts disagree too: the code calls `combine_mixer` and `combine_moe`
40 times each (`model.blood`:576 and 597-599, driven by `model.blood`:1119),
while the recording shows 37 and 38. This note counts from the code.

## What is not confirmed

- The raw `pp4096` `rocprofv3` trace is not in `ai-inference-bench`; only the
  summary in `roofline.md` survived. Per-kernel measured times at 4,096 tokens
  therefore exist for the dense shapes (RF-06 table) and the 25 ms glue subset
  only, and the rest of the "other" group is modelled, not measured.
- The masked rows' local window is assumed to be the 4-query tile union
  (`kernels.hpp`:1021). If the kernel sweeps more, attention's floor moves by up
  to 2x: 19 to 38 ms of a 654 ms best case, which does not change the verdict.
- The inject partial count is 2, from `HcInjectPartsVec4(2048) = Blocks(512)` at
  256 threads. The inject buffers are 128 KB, worth under 0.1 ms per pass.
- GDN's 0.39 TFLOP is a reading of the delta rule, not a measurement. It is 7 ms
  against a 51 ms traffic floor, so it does not bind.
- The GDN conv fusion (36 ms) and the PLE fusion (5 ms) are call-site changes
  that have not been run. `gk_gdn_unconv` is exercised by `host/batch.blood` but
  never at prefill width.
- The size of the MoE expert rows and of the recurrent state is read from the
  allocations in `alloc_bufs`, not from the kernels' own indexing.
