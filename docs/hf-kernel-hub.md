# Sharing vein kernels on the Hugging Face Kernel Hub

Context: the Dec 2026 Holiday Kernels thread. Contributors wrote CUDA/Metal kernels
for slow model ops (Qwen3.5 gated delta net, Mamba RE-USE, ...); Aritra asked them to
publish to the Hub as kernel repos so `transformers` users can load them with
`kernels.get_kernel` / layer mapping.

This note records what vein has worth sharing, what the Hub layout requires, and the
prepared Hub source repos. The kernel work is committed locally on
`feat/pure-blood-kernels` (ahead of `origin`), all 14 ROCm variants are
built and packaged, and the first upload attempt was rejected pending Hugging Face
Kernel Hub publishing approval for `huaxel`; nothing has been pushed or uploaded
yet, and this Linux box cannot build Metal kernels (needs macOS 26+, Xcode 26, Metal
Toolchain).

## What vein has to share

Measured evidence lives in `docs/mac.md` and `blood_gpu/README.md`.

| Candidate | Where | Measured result | Packaging fit |
|---|---|---|---|
| Q4_0 GEMV (original + repacked), Metal | `shaders/mac/gemv.metal`, `mac/metal_ctx.m` | M5: 135.9 GB/s original layout; **153.2 GB/s repacked** (42.3 us/dispatch on `4096x2816`) vs 150.7 GB/s measured cache-resident read ceiling | Small, model-independent, self-contained Metal shader. Draft scaffold in `hub/vein-q4-gemv/`. |
| Qwen3.5 Gated DeltaNet ops, ROCm/gfx1151 | `hub/vein-gdn-rocm/` (built with `kernel-builder` for all 14 required ROCm variants) | End-to-end Qwen3.5-0.8B via official transformers 5.27.1 `kernelize` on gfx1151 (bf16 medians, greedy match vs native; measured before fused decode op): 81 tok prefill 38.0 -> **27.3 ms (1.39x)**, decode 39.3 -> **48.9 tok/s (1.24x)**, 64/64 tokens; 241 tok 62.2 -> **43.5 ms (1.43x)**, 39.9 -> **48.5 tok/s (1.22x)**; 1001 tok 181.2 -> **134.9 ms (1.34x)**, decode 47.4 tok/s. Atlas default prefill 30.7/51.9/138.2 ms at 81/241/1001 tok. Op level: `gated_delta_net` 4.4 us T=1 / 8.3 us T=8 / 12.3 us T=16 / 20.3 us T=32 / 34.5 us T=64 / 125.5 us T=256 (adaptive 32/16/8 lanes, 1.26-1.53x over 4 lanes plus ~6-14% short-T retune gain); fused decode conv+SiLU+q/k norm 3.5-4.0 us vs 13.4-14.9 us separate; full layer bf16 cached decode 244.9 us fused vs 258.6 us unfused (5.3%; native 488.8 in same A/B), prefill 791 -> 425 us (1.86x); 9 variants pass 24/24 op tests in Nix test shells (5 older ROCm 7.0/7.1 shells segfault in PyTorch GPU kernels before our kernel); all 29 tests incl. `DynamicCache` layer and GQA-ratio parity on direct build. | **Not an open slot**: transformers 5.27.1 already maps gfx1151 to the public `Atlas-Inference/gdn` kernel (AGPL-3.0-only, branch `v1` rev `296e5199...`). Ours is an independent MIT alternative, slightly faster than Atlas at 81/241/1001 tokens in our run, needs a capability-115 mapping override (or upstream mapping change); all 14 ROCm variants built and packaged (9 pass 24/24 op tests in their Nix test shells; 5 older shells segfault in PyTorch GPU kernels before our kernel); upload awaiting kernel-publishing approval (root MIT `LICENSE` is in the repo).
| Q8_0xQ8_0 / Q8_0xF16 / Q4_K/Q5_K/Q6_K x F16 WMMA prefill, gfx1151 | `blood_gpu/kern/shims`, `blood_gpu/README.md` | `k_q8f16reg_wmma` beats Gufo `DenseF16Gemm` on 4 of 8 Qwen4 prefill shapes (+7.8% on `2048x4096x512`, +30% on `4096^3`, +12% on `2048x1024x4096`), parity elsewhere; W8A8 matches Gufo bit-exactly | Strong kernels, but packaged as HSACO/LLVM-IR with a C ABI. Needs a HIP/torch binding and compliance builds across all ROCm torch variants before it is Hub-loadable. |
| GDN kernels (Qwen3.5/Qwen4 family), Qwen4 path | Gufo's `kernels_gdn.hip.cpp` called through `gufo_host/shim.cpp` | Fused HIP decode/prefill/batch path; ~1.5 ms of ~23 ms verify pass on Qwen4-35B-A3B | Upstream Gufo is MIT; keep attribution. The new draft in `hub/vein-gdn-rocm/` is an independent Qwen3.5-contract implementation inspired by it. |

The Mac Metal GEMV is the cleanest share: it is generic over any GGUF Q4_0 matrix, has a
measured roofline claim, and is one shader plus a dispatch wrapper. The gfx1151 WMMA
kernels are more valuable numerically but much heavier to package (torch ABI, ROCm
variant matrix, gfx1151 wheel support). The Qwen3.5 GDN gap is covered in
`docs/qwen35-gdn.md`.

## What the HF Kernel Hub expects (as of 2026-12-29)

Verified against `huggingface/kernels` docs (`kernel-requirements.md`,
`builder/writing-kernels.md`, `builder/metal.md`, `builder/build-variants.md`) and the
`relu-metal-cpp` example:

- First-class repo type is `kernel` (older `model`-type kernel repos still load;
  `kernel-builder upload` defaults to `--repo-type kernel`).
- A built kernel repo has `build/<variant>/` with `__init__.py`, `metadata.json`
  (`name`, `id`, `version`, `license`, `backend`, `digest`, optional `source`/`upstream`),
  `symbols.json`, and for legacy compatibility `build/<variant>/<name>/__init__.py`.
- Sources use `build.toml` (`edition = 6`, `backends`, `[torch]`, `[kernel.<name>]`
  with `language = "cpp-metal"` and `depends = ["torch", "metal-cpp"]`), `flake.nix`,
  `CARD.md`, `torch-ext/`, `tests/`, `benchmarks/`.
- Required Metal variants are the seven `torch2{10..16}-metal-aarch64-darwin` builds.
  Required ROCm variants are fourteen `torch2{10..16}-rocm*-x86_64-linux` builds
  (`rocm70`..`rocm102` depending on torch version).
- Metal builds require macOS 26+, Xcode 26, installed Metal Toolchain, and Nix
  `sandbox = relaxed`. They cannot be produced on this Linux box.
- `kernels` only loads from trusted publishers by default; other publishers need
  `trust_remote_code=True` or an allowlist. `kernels-community` push access needs an org
  invitation/permissions (Aritra's offer) or publishing under one's own namespace.
- A license is required. The repo now carries a root MIT `LICENSE` (matching
  Blood and Gufo); the Hub draft manifests already declare MIT.

Existing community work worth reading before duplicating effort:

- `marcsun13/ggml-gated-delta-net` (MIT) and `marcsun13/ggml-norm`: llama.cpp Metal
  kernels packaged for the `kernels` library with `torch-ext/` ops and transformers
  `Qwen3_5GatedDeltaNet` layer mapping. Source files are in the repo (`build.toml`,
  `ggml_gdn_metal/*.metal`, `vendor.py`, `flake.nix`, tests). The `ggml-org/...` URLs
  referenced in community READMEs return 401 from here without auth.
- `rick00767/qwen35-gdn-triton`: universal Triton CUDA kernel for the same Qwen3.5
  layers, with `torch-universal` build output and CUDA-graph decode. Its README notes
  the eager fallback is ~1,907 CUDA launches per decode token.
- `kernels-community/activation`, `aiter-rope`, `liger-kernels`: examples of built
  kernel repos already in the local Hub cache.
- `Atlas-Inference/gdn` (AGPL-3.0-only): public **kernel** repo (use
  `/api/kernels/Atlas-Inference/gdn` or `repo_type="kernel"`; `/api/models/` returns
  401 because it is not a model repo). Branch `v1`
  (`296e5199b15ea4f61458223ab3c38d85c5e68241`) has `torch214-cxx11-rocm72-x86_64-linux`
  (gfx1151) and SM121 CUDA builds. transformers 5.27.1 already maps
  `Qwen3_5GatedDeltaNet` to it for ROCm capability 115 and CUDA capability 121, so
  `model.set_use_kernels(True)` / `from_pretrained(..., use_kernels=True)` picks Atlas
  automatically on Strix Halo (plus `kernels-community/fla` `FusedRMSNormGated` and
  `kernels-community/activation` `Silu`). Its design: fused
  `causal_conv1d_update_l2norm_f32` decode conv+SiLU+Q/K L2 norm,
  `gdn_decode_f32` fp32 recurrence, `gdn_prefill_fla` 64-token chunked prefill,
  `Qwen3NextGatedDeltaNet` support, and `has_backward = False`. Inspect it for
  technique (chunked prefill, fused conv+norm) but do not copy AGPL code.

## Draft source repo: `hub/vein-q4-gemv/`

See [`hub/vein-q4-gemv/README.md`](../hub/vein-q4-gemv/README.md) and
[`CARD.md`](../hub/vein-q4-gemv/CARD.md).

A draft kernel-builder source repo for the Metal Q4_0 GEMV is checked in at
`hub/vein-q4-gemv/`:

```text
hub/vein-q4-gemv/
  build.toml                 # edition 6, metal backend, cpp-metal
  flake.nix                  # kernel-builder outputs
  CARD.md                    # Hub card template
  README.md                  # API, measured results, build/upload steps
  vein_q4_gemv/
    vein_q4_gemv.metal       # q4_0 gemv (original + repacked layouts)
    vein_q4_gemv.cpp         # Metal dispatch + torch op impl
    metallib_loader.mm       # embedded metallib loader
  torch-ext/
    torch_binding.h / .cpp   # TORCH_LIBRARY_EXPAND registration
    vein_q4_gemv/__init__.py # Python API + CPU-side repack
  tests/test_gemv.py
  benchmarks/benchmark.py
```

Status: **draft, not yet compiled or uploaded**; `kernel-builder check-config` passes.
The shader body is copied from `shaders/mac/gemv.metal`; the wrapper follows the
`relu-metal-cpp` example and needs a first build on the Mac to fix ABI/compile issues.
The repacked layout is identical to `mac/metal_ctx.m::vm_repack_q4_0`.

A second draft source repo is in `hub/vein-gdn-rocm/` for the Qwen3.5 gated delta-net
ops on ROCm/gfx1151; see [`hub/vein-gdn-rocm/README.md`](../hub/vein-gdn-rocm/README.md)
and [`CARD.md`](../hub/vein-gdn-rocm/CARD.md). It has been compiled with `kernel-builder 0.20.0-dev0` (pinned in
`hub/vein-gdn-rocm/flake.lock`) for all 14 required ROCm variants; 9 pass 24/24
op tests in their Nix test shells on gfx1151 (5 layer tests skip for lack of
transformers there). The other 5 variants (`torch210-rocm70` plus the four
`rocm71` builds) compile, but their Nix ROCm 7.0/7.1 runtime segfaults inside
PyTorch GPU kernels on this gfx1151 host (reproduced with `torch.randn(...,
device='cuda')` and `torch.ones(4, device='cuda')`) before any vein kernel is called. The same source also passes all 29
tests (including transformers 5.27 `DynamicCache` prefill/cached-decode layer parity
and GQA-ratio layer checks in fp32/bf16) on the direct build in `.venv-train-rocm`. It has
also been verified through official transformers 5.27.1 `kernelize` with a local
`LocalLayerRepository`, including a Qwen3.5-0.8B end-to-end comparison against native
fallbacks and the default `Atlas-Inference/gdn` mapping (ours faster across 81/241/1001
tokens, matches native greedy tokens; adaptive lanes-per-row (32/16/8 for T=1 / 2<=T<=32 /
T>32) closed the earlier long-prompt prefill gap, and a post-retune official-`kernelize`
rerun kept greedy matches 64/64, 32/32, 16/16 at 81/241/1001 tokens; the e2e table
predates the later fused decode op). Fused decode `causal_conv_update_qk_l2_norm` cuts
conv+SiLU+q/k L2 norm from ~13.4–14.9 us to ~3.5–4.0 us and full-layer cached decode
from 258.6 to 244.9 us in isolated A/B (native 488.8 us there). See
`docs/qwen35-gdn.md` and `hub/vein-gdn-rocm/README.md` for measurements and the
mapping-override snippet. All 14 required ROCm variants are built and packaged
(metadata/digests checked across all 14 artifacts), but nothing has been uploaded
pending kernel-publishing approval. The prepared bundle was built from a clean
standalone copy of `hub/vein-gdn-rocm/` at commit `b52bbd0` (source identical to
the repo); before uploading, rebuild from the pushed monorepo commit if provenance
must resolve to the public source URI.

API sketch:

```python
from kernels import get_kernel
k = get_kernel("<owner>/vein-q4-gemv", version=1)
w_packed = k.repack_q4_0(w)              # uint8 [M, rowbytes], CPU/MPS
y = k.gemv_q4_0_repacked(x, w_packed)    # x: f16 [K], y: f32 [M]
```

Upload flow once built and authorized:

```sh
# on the Mac, with the kernel-builder toolchain and an authenticated hf CLI
kernel-builder build hub/vein-q4-gemv
kernel-builder build-and-upload --repo-id <owner>/vein-q4-gemv hub/vein-q4-gemv
# optional: ask for kernels-community / trusted publisher access
```

The root MIT license is now in `LICENSE`, and all 14 required ROCm variants for
`hub/vein-gdn-rocm/` were built and assembled for upload. The first upload
attempt (`kernel-builder upload --repo-id huaxel/vein-gdn-rocm`) was rejected:

> You do not have permission to publish the kernel `huaxel/vein-gdn-rocm`.
> Publishing kernels to the Hugging Face Hub requires approval. To request access,
> open a discussion on the `kernels-community` organization:
> https://huggingface.co/spaces/kernels-community/README/discussions/new

Nothing has been published yet. Before posting the kernels-community
publishing-access request (draft below), push the local commits to
`origin/feat/pure-blood-kernels` so the source URI resolves on GitHub; currently
`hub/vein-gdn-rocm/` on that branch returns 404. Posting the discussion was not
attempted automatically because it posts publicly from the user's account.

## Short write-up / post draft

> We hit the Metal memory ceiling with a packing-free-lunch: repacking GGUF Q4_0 rows
> into `d[]` + 16-byte `qs[]` blocks lets a 2-lane-per-block GEMV reach 153.2 GB/s on
> an M5 (measured cache-resident ceiling 150.7 GB/s, 135.9 GB/s on the original
> 18-byte layout). The shader, dispatch, repack layout, and a draft HF Kernel Hub
> repo are in vein.
>
> On Strix Halo (gfx1151) we wrote independent MIT HIP kernels for Qwen3.5's gated
> delta-net layers; with transformers 5.27.1 on ROCm 7.2 they move Qwen3.5-0.8B
> decode from 39.3 to 48.9 tok/s and 81-token prefill from 38.0 to 27.3 ms while
> matching native greedy tokens (64/64), slightly ahead of the existing AGPL
> `Atlas-Inference/gdn` kernel that transformers maps by default (Atlas 48.2 tok/s,
> 30.7 ms prefill; at 1001 tokens 47.4 vs 46.7 tok/s and 134.9 vs 138.2 ms). Adaptive
> 32/16/8 lanes-per-row made the recurrence 1.26-1.53x faster than our initial 4-lane
> version, with the short-T retune adding 6-14% at T=1/8/16/32; fused decode
> conv+SiLU+q/k norm cuts that stage from ~13.4 to ~3.5 us. Still curious how the Qwen3.5 Metal kernels split conv/recurrence and what
> the M1 numbers look like after the layer mapping; our Metal/Vulkan path is next.

## Kernel publishing access request (draft)

> Title: Kernel publishing access for huaxel — vein-gdn-rocm (ROCm/gfx1151 Qwen3.5 GDN)
>
> Hi HF Kernel Hub team, I would like to publish the independent MIT `vein-gdn-rocm`
> kernel for Qwen3.5 gated delta-net layers on AMD Strix Halo (`gfx1151`). All 14
> required ROCm x86_64-linux torch variants are built with `kernel-builder 0.20.0-dev0`;
> 9 variants pass 24/24 op tests in the Nix test shells. The other 5 (`torch210-rocm70`
> plus the four `rocm71` builds) compile, but their Nix ROCm 7.0/7.1 runtime segfaults
> inside PyTorch GPU kernels on this gfx1151 host (including `torch.randn` and
> `torch.ones`) before any vein kernel runs. Source: https://github.com/huaxel/vein (`hub/vein-gdn-rocm/`,
> branch `feat/pure-blood-kernels`), target repo `huaxel/vein-gdn-rocm`. On Qwen3.5-0.8B
> with transformers 5.27.1, prefill 38.0 -> 27.3 ms (81 tok) / 62.2 -> 43.5 ms (241 tok)
> / 181.2 -> 134.9 ms (1001 tok), decode 39.3 -> 48.9 tok/s, matching native greedy
> tokens (64/64); fused decode conv+SiLU+q/k L2 norm cuts that stage 13.4-14.9 us ->
> 3.5-4.0 us; direct build passes all 29 tests including layer/GQA parity. It is a
> faster MIT alternative to the AGPL `Atlas-Inference/gdn` already mapped for ROCm
> capability 115. Could you grant kernel-publishing access to `huaxel`?

## Next steps

1. Keep the root MIT `LICENSE` and the Hub draft `build.toml`/`CARD.md` license
   fields in sync (both already declare MIT).
2. Build `hub/vein-q4-gemv/` on the Mac with Xcode 26 + kernel-builder; run tests and
   `kernels benchmark`; fix wrapper/ABI issues and record numbers in `docs/mac.md`.
3. Push the local commits to `origin/feat/pure-blood-kernels` (or otherwise make the
   source URI public), then request Kernel Hub publishing access for `huaxel` via a
   discussion on `kernels-community/README` (the upload API requires this approval),
   then re-run `kernel-builder upload --repo-id huaxel/vein-gdn-rocm` from the prepared
   14-variant `build/` directory (ideally after rebuilding from the pushed commit so
   provenance resolves). Draft request content is under "Kernel publishing access
   request" above.
4. All 14 required ROCm torch variants for `hub/vein-gdn-rocm/` are built from the
   same source and packaged; 9 pass 24/24 op tests in their Nix test shells and the 5
   older variants (`torch210-rocm70` plus four `rocm71`) compile but their Nix ROCm
   7.0/7.1 shells segfault in PyTorch GPU kernels (`torch.ones`, `torch.randn`) before
   any kernel op. Official `kernelize` e2e benchmark, adaptive-lanes prefill, fused decode
   conv+q/k L2 norm, and Atlas comparison are verified. Because transformers 5.27.1
   already maps gfx1151 to `Atlas-Inference/gdn`, either document the capability-115
   mapping override (README) and/or propose an upstream mapping change once published.
5. Optional next kernel work from the Atlas comparison: consider chunked prefill
   for contexts beyond 1024 tokens (fused decode conv + SiLU + Q/K L2 norm is done).
6. If desired, open a third draft for gfx1151 `cpp-rocm` WMMA prefill kernels after
   confirming the remaining torch ROCm variant support.
