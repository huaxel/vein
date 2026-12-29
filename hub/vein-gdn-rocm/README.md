# vein-gdn-rocm

Kernel-builder source repo for Qwen3.5 gated delta-net ops on AMD
Strix Halo (`gfx1151`) / ROCm. Related: [root vein README](../../README.md),
[root MIT LICENSE](../../LICENSE), [Kernel Hub notes](../../docs/hf-kernel-hub.md),
and sibling draft [vein-q4-gemv](../vein-q4-gemv/README.md). Built on gfx1151 with `kernel-builder` for all 14
required ROCm torch variants (9 pass 24/24 op tests in their Nix test shells; the
5 older ROCm 7.0/7.1 shells segfault inside PyTorch GPU kernels on this host; direct
build passes all 29 tests). Hub upload is waiting on Hugging Face Kernel Hub publishing
approval for the `huaxel` account.

The Strix Halo `Qwen3_5GatedDeltaNet` slot is **not open**: transformers 5.27.1
already maps ROCm capability 115 (gfx1151) to the public `Atlas-Inference/gdn`
kernel repo (branch `v1`, revision `296e5199b15ea4f61458223ab3c38d85c5e68241`,
**AGPL-3.0-only**). That repo is readable via the `/api/kernels/` endpoints (the
`/api/models/` 401 is just because it is a kernel repo), and
`model.set_use_kernels(True)` / `from_pretrained(..., use_kernels=True)` picks it
automatically on gfx1151. This package is an independent, **MIT-licensed**
alternative for the same `Qwen3_5GatedDeltaNet` layer contract (and the Qwen3.5
MoE host class, which shares the same `kernel_layer_name`); see the comparison
below.

## Source layout

- `vein_gdn_rocm/vein_gdn.hip`: HIP kernels and torch C++ wrappers
  - `gated_delta_net` recurrence: one threadgroup covers 32 value rows of one
    head; lanes split the 128-key row (adaptive: 32 lanes for T=1, 16 lanes for
    2<=T<=32, 8 lanes for prefill T>32) with the 128x128 f32 state held in
    registers per lane (inspired by Gufo's MIT `kernels_gdn.hip.cpp`).
  - `l2_norm`, `delta_gates`, `causal_conv_update`, `rms_norm_gate`.
  - `causal_conv_update_qk_l2_norm`: fused decode path (causal conv update +
    SiLU + q/k L2 norm per head in one launch, supports `Hv == Hk` and
    `Hv = 2*Hk`; output matches the unfused path).
- `torch-ext/torch_binding.cpp`: `TORCH_LIBRARY_EXPAND` registration
  (`ROCM_KERNEL` guard), `supports_gated_delta_net` catch-all.
- `torch-ext/vein_gdn_rocm/`: Python API, fake registrations, and the
  transformers 5.27 `Qwen3_5GatedDeltaNet` layer mapping (adapted from
  `marcsun13/ggml-gated-delta-net`, MIT, and transformers, Apache-2.0).
- `tests/test_gdn.py`: op reference tests on ROCm.
- `benchmarks/benchmark.py`: Qwen3.5-0.8B geometry op and layer timings.
- `benchmarks/qwen35_e2e.py`: full Qwen3.5-0.8B prefill/decode benchmark across
  `native`, `atlas` (transformers default mapping), and `vein` via official
  `kernels` kernelize.

## Measured on gfx1151 (AMD Radeon 8060S, ROCm 7.2, torch 2.14.1+rocm7.2)

Qwen3.5-0.8B geometry (`B=1, H=16, D=128`, vectorized `float4` state/q/k loads, zero LDS,
adaptive lanes-per-row):

| benchmark | vein-gdn-rocm | transformers native fallback | speedup |
|---|---:|---:|---:|
| `gated_delta_net` `T=1` | 4.4 us | 52.9 us (`torch_rec`) / 274.5 us (`torch_chunk`) | ~12–62x |
| `gated_delta_net` `T=4` | 6.2 us | 295.9 us (`torch_chunk`) | ~48x |
| `gated_delta_net` `T=64` | 34.5 us | 269.9 us (`torch_chunk`) | ~7.8x |
| `gated_delta_net` `T=256` | 125.5 us | 840.0 us (`torch_chunk`) | ~6.7x |
| `gated_delta_net` `T=512` | 235.4 us | 1820.5 us (`torch_chunk`) | ~7.7x |
| full `Qwen3_5GatedDeltaNet` layer, bf16 cached decode `T=1` (fused decode) | 244.9 us | 488.8 us | 2.00x |
| full `Qwen3_5GatedDeltaNet` layer, bf16 prefill `T=64` | 424.9 us | 790.8 us | 1.86x |

Adaptive lanes-per-row improved `gated_delta_net` over the initial 4-lane kernel by
1.26–1.53x (T=1 6.5->4.8 us, T=64 43.6->34.5 us, T=512 320.1->235.4 us, T=1024
1161.4->757.4 us; max diff 1.5e-7). A second interleaved tuning pass selected 32
lanes at `T=1` (4.4 vs 4.7 us at 16 lanes) and 16 lanes for `2<=T<=32` (T=8 8.5 vs
9.9 us, T=16 13.2 vs 14.5 us, T=32 21.8 vs 22.8 us; max diff <=1.2e-7), with 8
lanes still best for prefill `T>32` (T=256 132.7 vs 140.1 us, T=512 277.8 vs
290.5 us at 16 lanes) and 32 lanes regressing for `T>=2`.

Helper ops at decode (`B=1, T=1, H=16, D=128`): `l2_norm` ×2 5.5–9.5 us, `delta_gates` 3.8–6.9 us,
`causal_conv_update` (6144 ch, k=4, bf16 in-place state, zero-cast fast path) 5.9 us (3.3 us f32),
`rms_norm_gate` 2.9–5.0 us. The fused `causal_conv_update_qk_l2_norm` replaced
conv + 2× l2_norm in decode: interleaved medians were **3.47–3.96 us vs 13.42–14.88 us**
(~3.8x on that stage); an interleaved full-layer A/B (bf16, `T=1`) measured
**244.9 us fused vs 258.6 us unfused (5.3% faster)** and native 488.8 us in that run.

All 29 test cases in `tests/test_gdn.py` pass on gfx1151, including the new `T=8/16/32`
short-prefill lane cases, fused `causal_conv_update_qk_l2_norm` parity against the unfused
path (`fp32`/`bf16`, `B=1/2`, `Hv=Hk` and `Hv=2*Hk`, with/without bias),
generalized `(B, T, H)` `delta_gates`, 2D/3D `fp32`/`bf16` in-place `causal_conv_update`,
split-sequence recurrence continuity, and full `Qwen3_5GatedDeltaNet` prefill + multi-step
`DynamicCache` decode in `fp32` (`B=1`, `B=2`) and `bf16` (`B=1`), including a
`num_key_heads=16, num_value_heads=32` GQA-ratio layer check. Repeated full-layer
runs before the fused-decode change measured vein at ~262–272 us cached decode
(native ~448–526 us) and ~421–474 us prefill T=64 (native ~810–846 us).

### End-to-end Qwen3.5-0.8B on gfx1151

`benchmarks/qwen35_e2e.py` loads `Qwen/Qwen3.5-0.8B` in bf16 with transformers
5.27.1, kernelizes through the official `kernels`/`transformers` path, warms up
at the measured prompt length, and reports medians over 3-5 repeats (decode up
to 64 greedy tokens). The table below was measured after adaptive lanes and
before the fused decode op; the fused op changes only the decode layer stage
(~5% on that layer in isolated A/B, ~1% end-to-end), not prefill.

| prompt tokens | backend | prefill median | decode median | greedy match vs native |
|---:|---|---:|---:|---:|
| 81 | native fallback | 38.0 ms | 39.3 tok/s | — |
| 81 | Atlas-Inference/gdn (default) | 30.7 ms | 48.2 tok/s | 10/64 |
| 81 | **vein-gdn-rocm** | **27.3 ms** | **48.9 tok/s** | **64/64** |
| 241 | native fallback | 62.2 ms | 39.9 tok/s | — |
| 241 | Atlas-Inference/gdn (default) | 51.9 ms | 47.9 tok/s | 32/32 |
| 241 | **vein-gdn-rocm** | **43.5 ms** | **48.5 tok/s** | **32/32** |
| 1001 | native fallback | 181.2 ms | 37.9 tok/s | — |
| 1001 | Atlas-Inference/gdn (default) | 138.2 ms | 46.7 tok/s | 16/16 |
| 1001 | **vein-gdn-rocm** | **134.9 ms** | **47.4 tok/s** | **16/16** |

At T=81 our kernel is 1.39x faster on prefill and 1.24x on decode than native
(Atlas 1.24x / 1.23x). At T=241 vein is 1.43x / 1.22x vs native (Atlas 1.20x /
1.20x). At T=1001 vein's adaptive-lanes kernel is now 134.9 ms vs Atlas's 138.2 ms
(1.34x / 1.25x vs native; matched/slightly ahead within run variance, after being
~6% behind before the lanes change). The 64-step greedy prefix at T=81 matched
native exactly with vein; Atlas's kernelized path diverged at token 10 in that run
(it matched on the shorter 32- and 16-token checks), likely from bf16/fp32
rounding differences. Earlier standalone runs of
only native vs vein (`38 -> 27 ms`, `34-40 -> 40-49 tok/s`) are consistent with
the table.

After the lane retune, the rebuilt `torch214-rocm72` variant was re-verified through
official `kernelize`: greedy tokens still matched native 64/64, 32/32, 16/16 at
81/241/1001 tokens. A later 81-token rerun under concurrent host load kept the same
ordering (vein 28.7 ms prefill / 46.8 tok/s vs Atlas 31.9 ms / 45.5 tok/s), with
absolute timings shifting run-to-run on the shared-memory GPU.

#### Using vein-gdn-rocm through official `kernelize`

Because the default mapping on gfx1151 points at `Atlas-Inference/gdn`, select
this kernel with a ROCm-capability-specific mapping override (this is the exact
path exercised by `qwen35_e2e.py`):

```python
from kernels import Device, LayerRepository, Mode, ROCMProperties, use_kernel_mapping
from transformers.integrations.hub_kernels import (
    kernelize, register_kernel_mapping_transformers,
)

register_kernel_mapping_transformers()  # first: installs the default mappings
repo = LayerRepository(
    repo_id="huaxel/vein-gdn-rocm",
    layer_name="Qwen3_5GatedDeltaNet",
    version=1,
    trust_remote_code=True,
)
device = Device(type="rocm", properties=ROCMProperties(min_capability=115, max_capability=115))
with use_kernel_mapping({"Qwen3_5GatedDeltaNet": {device: repo}}):
    kernelize(model, mode=Mode.INFERENCE)  # mutates model in place
```

For a local kernel-builder variant directory, use
`LocalLayerRepository(repo_path=Path("/path/to/variant_dir"), layer_name="Qwen3_5GatedDeltaNet")`
(its directory must contain `metadata.json`). Note: `model.set_use_kernels(True)`
re-registers the default mappings internally, so call it *before* an override
mapping or call `kernelize(...)` inside the context as above. A plain
`Device(type="rocm")` key loses to Atlas's narrower capability interval [115, 115];
match the capability as shown.

### Compared with Atlas-Inference/gdn

What we learned from inspecting the already-published Atlas ROCm kernel
(revision `296e5199...`, `torch214-cxx11-rocm72-x86_64-linux`, kernel-builder
0.18.0-dev0):

- Atlas is **AGPL-3.0-only**; our implementation is independent MIT code (HIP
  recurrence inspired by Gufo's MIT `kernels_gdn.hip.cpp`; op/layer packaging
  follows `marcsun13/ggml-gated-delta-net`, MIT, and transformers, Apache-2.0).
  We did not copy Atlas code.
- Atlas fuses decode conv + SiLU + Q/K L2 norm into one kernel
  (`causal_conv1d_update_l2norm_f32`), runs decode fp32 end-to-end
  (`gdn_decode_f32`), uses FLA-style 64-token chunked prefill (`gdn_prefill_fla`),
  and leaves the gated norm to the host's `kernels-community/fla`
  `FusedRMSNormGated` kernel. It also maps `Qwen3NextGatedDeltaNet` and guards
  backward with `has_backward = False`.
- Our layer now fuses decode conv + SiLU + q/k L2 norm
  (`causal_conv_update_qk_l2_norm`), runs `delta_gates`, `gated_delta_net`, and
  `rms_norm_gate` as separate launches, and uses the serial recurrence for
  prefill with adaptive lanes-per-row (32 for T=1, 16 for 2<=T<=32, 8 for T>32).
  The fused decode stage cuts that stage from ~13.4–14.9 us to ~3.5–4.0 us and
  full-layer cached decode by ~5%; delta-gate fusion + in-place state +
  adaptive lanes + fused decode keep both prefill and decode slightly ahead of
  Atlas at 81/241/1001 tokens in our Qwen3.5-0.8B benchmark.
- Adopted from Atlas: `has_backward = False` on our layer class so `kernelize`
  falls back for training modes, and fused decode conv+q/k norm.
- Remaining optimization opportunity from this comparison: consider a true chunked
  prefill if longer contexts (>1024 tokens) show Atlas pulling ahead.

## Build

Verified with `kernel-builder` 0.20.0-dev0 (pinned in `flake.lock`) for two
ROCm 7.2 torches matching the local GPU
(`torch214-rocm72-x86_64-linux` and `torch212-rocm72-x86_64-linux`):

```sh
# allow the Hugging Face binary cache to provide the ROCm/torch toolchain
export NIX_CONFIG="extra-substituters = https://huggingface.cachix.org
extra-trusted-public-keys = huggingface.cachix.org-1:ynTPbLS0W8ofXd9fDjk1KvoFky9K2jhxe6r4nXAkc/o="

# Nix only sees tracked files, so build from a committed copy (or `git add -N`)
kernel-builder build . --variant torch214-rocm72-x86_64-linux

# run the op tests and benchmark against the built variant
nix develop .#testShells.torch214-rocm72-x86_64-linux --command \
  bash -c 'stage=$(mktemp -d); ln -s "$PYTHONPATH" "$stage/vein_gdn_rocm"; \
           VEIN_GDN_ROCM_LOCAL=$stage python3 -m pytest tests/test_gdn.py -v'
```

That produced `result/<variant>/` with the compiled
`_vein_gdn_rocm_rocm_*.abi3.so`, `_ops.py`, `layers.py`, `metadata.json`, and
`symbols.json`. All 14 required ROCm x86_64-linux variants build cleanly from the
same source (`torch210-rocm70`, `torch210-rocm71`, `torch211-rocm71`,
`torch211-rocm72`, `torch212-rocm71`, `torch212-rocm72`, `torch213-rocm71`,
`torch213-rocm72`, `torch214-rocm714`, `torch214-rocm72`, `torch215-rocm100`,
`torch215-rocm714`, `torch216-rocm101`, `torch216-rocm102`). In their Nix test
shells, 9 variants pass **24/24 op tests** (5 layer tests skip because
transformers is absent). The other 5 variants (`torch210-rocm70` plus the four
`rocm71` variants) compile successfully, but their Nix ROCm 7.0/7.1 runtime
segfaults inside PyTorch GPU kernels on this gfx1151 host (reproduced with
`torch.randn(..., device='cuda')` and `torch.ones(4, device='cuda')`) before any
vein kernel is called. This is an environment/runtime incompatibility (ROCm
7.0/7.1 on gfx1151), not an op mismatch.
All 29 tests (including full-layer `DynamicCache` prefill/cached-decode parity and
GQA-ratio layer checks in fp32/bf16) were verified with the direct build against
transformers 5.27.1 in `.venv-train-rocm` (torch 2.14.1+rocm7.2, Python 3.13).
`kernel-builder check-config` passes. All 14 packaged artifacts have consistent
metadata (`name`, `version`, `id`, `license`, `backend`) and verified SHA-256
digests.

Torch 2.10 uses `c10::hip::HIPGuard`/`c10::hip::getCurrentHIPStream`, while
2.11+ uses `c10::cuda::CUDAGuard`/`c10::cuda::getCurrentCUDAStream`; the source
selects the right pair via `TORCH_VERSION_MINOR` so all 14 variants compile.

Local direct build used for quick iteration: `hipcc -x hip
--offload-arch=gfx1151 -DUSE_ROCM -DROCM_KERNEL=1` with torch's ROCm headers
(`c10/hip/HIPStream.h`, `c10/hip/HIPGuard.h`, not the CUDA `ATen/cuda` ones,
which fail on a wheel without CUDA headers), rocthrust/rocprim/hipcub includes,
and links `-ltorch -ltorch_cpu -ltorch_python -lc10 -lc10_hip -ltorch_hip`.
`torch.ops.load_library(so)` registers `torch.ops.vein_gdn_rocm.*`;
alternatively set `VEIN_GDN_ROCM_LOCAL=/path/to/staged-dir` to load a staged
`vein_gdn_rocm/` package in op tests, or
`VEIN_GDN_ROCM_LOCAL_REPO=/path/to/variant_dir` (with `metadata.json`) for
`benchmarks/qwen35_e2e.py` and `LocalLayerRepository`.

## Known draft gaps

- Prefill uses the serial register-resident recurrence with adaptive lanes
  (4-8x faster than transformers' PyTorch fallback up to `T=1024`; an LDS-windowed
  variant was benchmarked and rejected at ~2x slower due to occupancy/barrier
  overhead vs RDNA3.5 L0/L1 cache). Adaptive lanes now match/edge Atlas's FLA
  chunked prefill at T=1001; a true chunked/WMMA prefill could still matter for
  longer contexts (>1024, unmeasured).
- Decode fuses conv+SiLU+q/k L2 norm; `delta_gates`, `gated_delta_net`, and
  `rms_norm_gate` remain separate launches (Atlas also fuses gated norm via
  `kernels-community/fla` and runs decode fp32 end-to-end).
- The layer does not handle speculative `record_past` or multiple conv states
  natively (falls back to transformers for those paths); Atlas handles them.
- All 14 required ROCm variants are built and packaged under the root MIT
`LICENSE`, but **not published** (no upload has succeeded or been retried):
  `kernel-builder upload --repo-id huaxel/vein-gdn-rocm` was rejected with
  "You do not have permission to publish the kernel `huaxel/vein-gdn-rocm`. ...
  open a discussion on the `kernels-community` organization". Hugging Face requires
  kernel-publishing approval for the account before creating the kernel repo; the
  repo root has the MIT `LICENSE` and the source is committed.
- Because transformers 5.27.1 already maps gfx1151 to Atlas, using this kernel
  by default would need an upstream mapping change; otherwise users select it
  with the mapping override above.
