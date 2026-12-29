# Qwen3.5 gated delta net: what to learn from the Metal kernels, and where vein stands

Reference: the Dec 2026 Holiday Kernels thread (@0xSoumyadeep, @srishtiii28,
@ariG23498) and the current `llama.cpp` / HF kernel work it points at.

## What the thread reported

- @0xSoumyadeep ran `torch.profiler` on Qwen3.5 with transformers on an RTX 3050
  4 GB laptop: the new GGUF + Qwen3.5 kernels only run on Apple Metal, so NVIDIA fell
  back to slow PyTorch loops (Qwen3.5-0.8B at 6.7 tok/s, and memory trouble on 2B).
- @srishtiii28 on an M1 8 GB with Qwen3.5-0.8B: gated delta-net layers ran in plain
  torch on MPS; two hand-written Metal kernels took decode from **21.6 to 27.2 tok/s**
  and first token from **1.28 s to 0.73 s**, with matching outputs.
- @ariG23498 asked for the kernels to be shared and published on the Hub.

The same gap is now covered in the open:

- `marcsun13/ggml-gated-delta-net` (MIT) and `marcsun13/ggml-norm`: llama.cpp Metal
  kernels packaged for the `kernels` library. The repo includes `causal_conv.metal`,
  `delta_gates.metal`, `rms_norm_gate.metal`, a vendored `gated_delta_net.metal`
  (from `llama.cpp/ggml/src/ggml-metal/kernels/gated_delta_net.metal`), a
  `Qwen3_5GatedDeltaNet` layer mapping, and tests. Its comments quantify the eager
  overhead: `delta_gates` alone is six torch launches (~59 us/layer) over 32 floats,
  while the recurrence kernel is ~18 us; causal conv is five dispatches (~32.5 us) for
  one token vs 32k multiply-adds.
- `rick00767/qwen35-gdn-triton` (Apache-2.0): universal Triton CUDA package for the
  same Qwen3.5 layers, fusing decode conv state update + Q/K L2 norm + decay/beta +
  recurrent update + gated RMSNorm in one kernel, with a CUDA-graph decoder. It cites
  the eager fallback at ~1,907 CUDA launches per decode token.
- `Atlas-Inference/gdn` (AGPL-3.0-only): public **kernel** repo (query it with
  `repo_type="kernel"` or `/api/kernels/Atlas-Inference/gdn`; `/api/models/` gives
  401 only because it is a kernel repo). Branch `v1` (revision
  `296e5199b15ea4f61458223ab3c38d85c5e68241`) has CUDA SM121 `.abi3.so` builds and a
  `torch214-cxx11-rocm72-x86_64-linux` gfx1151 build. transformers 5.27.1 already
  maps `Qwen3_5GatedDeltaNet` to this revision for ROCm capability 115 (gfx1151) and
  CUDA capability 121, so `model.set_use_kernels(True)` /
  `from_pretrained(..., use_kernels=True)` selects Atlas automatically on Strix Halo
  (along with `kernels-community/fla` `FusedRMSNormGated` and
  `kernels-community/activation` `Silu`). Its sequences chain
  `causal_conv1d_update_prefill` -> `l2_norm` -> `gdn_prefill_fla` (FLA chunked) for
  prefill and `causal_conv1d_update_l2norm_f32` -> `gdn_decode_f32` for decode; it
  also maps `Qwen3NextGatedDeltaNet` and guards backward with `has_backward = False`.
  We did not copy its AGPL code; our MIT kernel implements the same contract independently.

## Qwen3.5-0.8B geometry (from the public HF config)

- 24 layers, full attention every 4th layer -> **18 linear-attention (GDN) layers**,
  6 full-attention layers.
- `hidden_size` 1024; `linear_conv_kernel_dim` 4; `linear_key_head_dim` /
  `linear_value_head_dim` 128; 16 key heads, 16 value heads; recurrent state in f32.
- Per GDN layer the state is `16 * 128 * 128 * 4 B = 1 MiB`; 18 layers = **18 MiB**
  of recurrent state, plus ~72 KiB/layer of 4-tap convolution history.
- A decode token reads and updates all 18 MiB (~36 MiB of state traffic), so on a
  bandwidth-limited GPU this is a small fraction of the weights for a 4-bit 0.8B
  model, but eager torch spreads it across many tiny launches. The M1 gain is
  therefore mostly **dispatch/latency reduction**, not arithmetic or DRAM bandwidth.

## What vein has today

### gfx1151 (Strix Halo, ROCm/HIP)

GDN is not a vein-authored Blood/Vulkan kernel: it comes from Gufo's HIP
`src/families/qwen/qwen4exp_engine/rocm/kernels_gdn.hip.cpp` (MIT), exposed through
`gufo_host/shim.cpp` (`gk_gdn`, `gk_gdn_unconv`, `gk_gdn_decode`,
`gk_gdn_batch_fused`). The Qwen4-35B-A3B engine calls it from `gufo_host/host/*.blood`.

Relevant parts of Gufo's design:

- `kGdnDim = 128`, 4-tap convolution, state indexed per value head as row-major
  `[128][128]` f32; lanes hold state slices in registers.
- **Decode**: `GdnDecodeFusedKernel` folds conv4, q/k L2 prep, the recurrence and the
  epilogue (plus optional ab projection/rollback rows) into one launch; 1-8 rows per
  request and a batch mode (grid row per request) avoid four dependent launches per
  layer.
- **Prefill**: `GdnPrefillKernel` is one value head per block with 8 waves, state rows
  in registers, windowed conv/load staging in LDS, and q/k norm + gate + recurrence +
  epilogue in one kernel.
- **Batch/speculative**: a batched variant of the fused decode kernel plus
  `GdnConvPrepKernel` for chained/rollback state, used by packed prefill and
  spec/dflash paths.

Measured on Qwen4-35B-A3B on gfx1151: a fixed-width `code` verify pass (~23 ms kernel
time) has **GDN at ~1.5 ms (~6-7%)**, behind dense Q8 GEMV (~7.6 ms), MoE gate/up
(~8.4 ms), MoE down (~5.0 ms) and fused mixers (~5.0 ms). Prefill already uses Gufo's
fused `ssm_in` projection+conv; splitting it into Blood dense + `gdn_unconv` was
benchmarked and rejected (9.14-9.21 ms vs 8.20-8.39 ms for the fused route, and dense
alone already matched Gufo's fused projection).

**New draft prototype (`hub/vein-gdn-rocm/`):** an independent implementation of the
transformers `Qwen3_5GatedDeltaNet` op contract for gfx1151, compiled with
`kernel-builder 0.20.0-dev0` (pinned in `flake.lock`) for
`torch214-rocm72-x86_64-linux` and `torch212-rocm72-x86_64-linux` (24/24 op tests pass
on both rebuilt artifacts in their Nix test shells; 5 layer tests skip there) and
verified on this GPU with a direct torch 2.14.1+rocm7.2 build (all 29 tests including
`DynamicCache` layer parity and GQA-ratio layer checks pass):

- `gated_delta_net` at Qwen3.5-0.8B geometry (`B=1,H=16,D=128`, `float4` loads, zero LDS,
  adaptive lanes-per-row: 32 lanes at `T=1`, 16 lanes for `2<=T<=32`, 8 lanes for
  prefill `T>32`): **4.4 us** at `T=1`, `T=4` 6.2 us, `T=8` 8.3 us, `T=16` 12.3 us,
  `T=32` 20.3 us, `T=64` 34.5 us, `T=256` 125.5 us, `T=512` 235.4 us, `T=1024`
  757.4 us — **6.7–62x faster** than transformers' PyTorch fallback across `T=1..512`
  and 1.26–1.53x faster than our earlier 4-lane kernel (an LDS-windowed variant was
  tested and rejected at ~2x slower vs RDNA3.5 L0/L1 broadcast). A second interleaved
  sweep added the 32-lane `T=1` path (4.4 vs 4.7 us) and 16-lane `2<=T<=32` path
  (T=8 8.5 vs 9.9 us, T=16 13.2 vs 14.5 us, T=32 21.8 vs 22.8 us; max diff <=1.2e-7).
- Separate ops: `l2_norm` x2 5.5–9.5 us, `delta_gates` (generalized to any `(B,T,H)`) 3.8–6.9 us,
  `causal_conv_update` (6144 ch, k=4, in-place 2D/3D fp32/bf16/fp16) 5.9 us bf16 / 3.3 us f32,
  `rms_norm_gate` 2.9–5.0 us. Fused decode `causal_conv_update_qk_l2_norm` (conv+SiLU+q/k
  L2 norm per head, supports `Hv=Hk` and `Hv=2*Hk`, output matches unfused path):
  interleaved medians **3.47–3.96 us vs 13.42–14.88 us** for conv + 2x l2_norm (~3.8x
  on that stage).
- Full `Qwen3_5GatedDeltaNet` layer (`bf16`, `B=1, H=16, D=128`, including projections and `DynamicCache`):
  cached decode `T=1` **244.9 us fused vs 258.6 us unfused (5.3% faster)** in interleaved A/B
  (native 488.8 us in that run; pre-fusion native 461.4 / vein 265.6 us were 1.74x);
  prefill `T=64` **790.8 -> 424.9 us (1.86x)**; repeated runs measured ~421–474 us prefill
  (native ~810–846 us). All 29 tests in `tests/test_gdn.py` pass across `fp32` (`B=1,2`),
  `bf16` (`B=1`), `Hv=Hk` and `Hv=2*Hk` layer configs, and with/without conv bias.
- All ops match torch reference to <=1.5e-5 max abs; full `Qwen3_5GatedDeltaNet` layer
  forward matches transformers' native layer to ~2e-7 max abs at `T=1` and `T=8`.
- **End-to-end Qwen3.5-0.8B on gfx1151** through official transformers 5.27.1
  `kernelize` (`benchmarks/qwen35_e2e.py`, bf16, medians warmed at prompt length;
  these results predate the fused decode op, which improves only the decode layer
  stage and was not re-run end-to-end):
  - 81-token prompt: native 38.0 ms / 39.3 tok/s; Atlas 30.7 ms / 48.2 tok/s;
    **vein 27.3 ms / 48.9 tok/s** (vein 1.39x prefill, 1.24x decode vs native).
  - 241-token prompt: native 62.2 ms / 39.9 tok/s; Atlas 51.9 ms / 47.9 tok/s;
    **vein 43.5 ms / 48.5 tok/s** (vein 1.43x / 1.22x vs native).
  - 1001-token prompt: native 181.2 ms / 37.9 tok/s; Atlas 138.2 ms / 46.7 tok/s;
    **vein 134.9 ms / 47.4 tok/s** (vein 1.34x / 1.25x vs native; adaptive lanes
    closed the earlier ~6% Atlas prefill lead at this length).
  - Greedy tokens vs native: vein matched 64/64 at T=81 and 32/32 and 16/16 at
    T=241/1001; Atlas matched 32/32 and 16/16 there but diverged at token 10/64 in
    the T=81 run (likely bf16/fp32 rounding). After the lane retune, the rebuilt
    `torch214` variant re-verified the same greedy matches through official
    `kernelize`; an 81-token rerun under concurrent host load kept vein ahead of
    Atlas (28.7 vs 31.9 ms prefill, 46.8 vs 45.5 tok/s decode), with absolute
    timings varying on the shared-memory GPU.
- The recurrence uses the same register-resident row-group design as Gufo (MIT), with
  the op/layer packaging pattern of `marcsun13/ggml-gated-delta-net` (MIT) and
  transformers 5.27's host contract (Apache-2.0).

### Metal (Apple Silicon)

- No GDN kernel yet. The Mac engine (`docs/mac.md`) is at M3 (Gemma-4 prefill);
  `docs/mac.md` lists **M4**: Qwen3.6-35B-A3B IQ4_XS dequant + GDN/attention hybrid.
- The existing `shaders/mac/gemma4.metal` covers dense/MoE Gemma-4 ops; the Mac
  GEMV/repack work is documented in `docs/mac.md` and `docs/hf-kernel-hub.md`.

### Vulkan/RADV

`blood_gpu/` and `shaders/` cover dense/MoE WMMA and probes, not GDN; Vulkan paths
call the same Gufo HIP GDN kernels on `gfx1151`.

## Comparison and gaps

| | srishti Metal (Qwen3.5-0.8B, M1) | vein/Gufo on gfx1151 (Qwen4-35B-A3B) | vein on Mac |
|---|---|---|---|
| GDN path | 2 Metal kernels replacing torch/MPS | fused HIP decode/prefill/batch from Gufo; draft `hub/vein-gdn-rocm/` with adaptive 32/16/8-lane decode/prefill op (4.4 us T=1) + full layer mapping | none yet |
| Reported benefit | decode 21.6 -> 27.2 tok/s (+26%), TTFT 1.28 -> 0.73 s (-43%), outputs match | GDN ~1.5 ms of ~23 ms verify pass; draft Qwen3.5-0.8B gfx1151 via kernelize: prefill 38.0 -> 27.3 ms (1.39x), 241 tok 62.2 -> 43.5 ms (1.43x), 1001 tok 181.2 -> 134.9 ms (1.34x), decode 39.3 -> 48.9 tok/s (1.24x), greedy 64/64 match (Atlas default 30.7/51.9/138.2 ms at 81/241/1001 tok) | planned M4 |
| Bottleneck addressed | eager MPS launch/dispatch overhead + small per-head ops | launch count and state traffic (already fused, ~7% share) | single command buffer per token |
| Parity gate | outputs match | greedy/logit checks, KL harness in `gufo_host` | M1/M2 logits vs llama.cpp |

Takeaways:

1. The Qwen3.5 numbers are a **small-model effect**: 18 GDN layers with 16 heads of
   128x128 state, where eager torch launches dominate; on 35B MoE the weight GEMMs
   dominate and GDN is only ~6-7%. Do not expect the same +26% end-to-end on the larger
   hybrid model, but do expect a large win over unfused torch loops on small Qwen3.5
   models.
2. The winning shape is already what Gufo does on gfx1151: **one fused launch per
   layer for decode** (conv state shift + SiLU, q/k L2 norm, decay/beta gates, state
   update, gated norm epilogue), state sliced across lanes in registers; and a
   head-per-block tiled prefill. The Metal repos add the missing pieces for eager
   transformers: fused `delta_gates` (softplus/exp/sigmoid for 32 heads in one
   dispatch) and fused `causal_conv_update` (one thread per channel, in-place state).
3. For the Mac engine, the M4 path should build on `llama.cpp`'s
   `gated_delta_net.metal` / `marcsun13/ggml-gated-delta-net` design (MIT, inspectable
   today) or its own equivalent: head-per-threadgroup recurrence with state in
   registers, conv+prep folded in, encoded into the same per-token command buffer
   (avoiding llama.cpp's ~0.55 ms per-wait cost measured in `docs/mac.md`). The two
   kernels in the thread are likely this split; we should get the actual source when
   Aritra/srishti publish it and diff the split and dispatch geometry.
4. For gfx1151, GDN is already fused and only ~7% of the pass on Qwen4-35B-A3B, so a
   Blood/Vulkan rewrite is lower value than prefill/WMMA work. For the small Qwen3.5
   geometry, `hub/vein-gdn-rocm/` has official-`kernelize` Qwen3.5-0.8B numbers
   (prefill 1.34-1.43x, decode 1.22-1.25x vs native at 81-1001 tokens, greedy tokens
   match); adaptive lanes-per-row (32 for T=1, 16 for 2<=T<=32, 8 for prefill) made
   the op 1.26-1.53x faster than the earlier 4-lane kernel and added another 6-14%
   at T=1/8/16/32, which closed the long-prompt prefill gap with
   the default `Atlas-Inference/gdn` (AGPL-3.0-only): at T=1001 vein 134.9 ms vs Atlas
   138.2 ms; decode vein 47.4 vs Atlas 46.7 tok/s. Lessons from Atlas: fuse
   conv+SiLU+Q/K L2 norm in decode (adopted: fused op 3.5–4.0 us vs 13.4–14.9 us
   separate; full-layer decode 244.9 vs 258.6 us unfused); chunked prefill for very
   long prompts; `has_backward = False` (adopted); support Qwen3Next and `record_past`
   states. All 14 required `kernel-builder` ROCm variants are now built (9 pass
   24/24 op tests in their Nix test shells; 5 older builds — `torch210-rocm70` plus
   four `rocm71` — compile but their Nix ROCm 7.0/7.1 runtime segfaults inside
   PyTorch GPU kernels (`torch.randn` / `torch.ones`) before calling any vein kernel), and the
   source supports torch 2.10 `c10::hip` through 2.16 `c10::cuda` APIs. Upload is
   blocked on Hugging Face Kernel Hub publishing approval for `huaxel`; an upstream
   mapping override remains.
5. Packaging note: the Strix Halo (`gfx1151`) GDN slot is **not open** —
   `Atlas-Inference/gdn` (AGPL-3.0-only) is public and already mapped by transformers
   5.27.1 for ROCm capability 115. Our `hub/vein-gdn-rocm/` is an independent MIT
   alternative that is slightly faster than Atlas across 81/241/1001 tokens and
   matches native greedy tokens. Select ours with a
   `Device(type="rocm", properties=ROCMProperties(115,115))` mapping override
   (`use_kernel_mapping` + `kernelize`, or `KernelConfig(..., inherit_mapping=False)`);
   making it the default would require an upstream mapping change. All 14 required
   ROCm variants build with `kernel-builder`; 9 pass op tests on gfx1151 and the 5
   older variants (`torch210-rocm70` plus four `rocm71`) hit a Nix ROCm 7.0/7.1
   runtime segfault in PyTorch GPU kernels before our kernel is called. The repo carries a
   root MIT `LICENSE`; keep MIT attribution to Gufo and `ggml-gated-delta-net`; see
   `docs/hf-kernel-hub.md` and `hub/vein-gdn-rocm/README.md`. Upload awaits Kernel
   Hub publishing approval.

## Immediate next steps

1. Fetch/read `marcsun13/ggml-gated-delta-net` sources (already available) and, when
   shared, srishti's two kernels; diff against Gufo's fused decode design and against
   `llama.cpp/ggml/src/ggml-metal/kernels/gated_delta_net.metal`.
2. Add a Metal GDN benchmark/probe alongside M3 prefill work: Qwen3.5-0.8B geometry
   (18 layers, 16 heads, d=128, conv 4) under the existing `gemma4`-style harness, so
   M4 starts from a measured baseline instead of a guess.
3. `hub/vein-gdn-rocm/` now builds across all 14 required ROCm torch variants,
   passes 29/29 direct tests, and passes 24/24 op tests in 9 Nix test shells (the
   5 older ROCm 7.0/7.1 shells segfault inside PyTorch GPU kernels, including
   `torch.randn` / `torch.ones`, on this gfx1151 host before our kernel runs; all
   14 compiled). Upload is blocked on
   Kernel Hub publishing access approval for `huaxel`; the source branch still needs
   to be pushed so the request's source URI resolves. Optionally implement chunked
   prefill for contexts beyond 1024 tokens, or upstream the transformers mapping
   override.
