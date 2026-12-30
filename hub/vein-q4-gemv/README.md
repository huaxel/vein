# vein-q4-gemv (draft Hub kernel source)

WIP kernel-builder source repo for vein's Metal Q4_0 GEMV kernels. **Draft:
not yet built or uploaded.** Related: [root vein README](../../README.md),
[root MIT LICENSE](../../LICENSE), [Kernel Hub notes](../../docs/hf-kernel-hub.md),
and sibling draft [vein-gdn-rocm](../vein-gdn-rocm/README.md). The shader is copied from `../../shaders/mac/gemv.metal`
and the dispatch wrapper follows the `relu-metal-cpp` example from
`huggingface/kernels`.

## What it exposes

- `gemv_q4_0(x, weight, out=None)` — raw ggml Q4_0 (`18` bytes per 32 values),
  `weight` is `uint8 [M, K/32*18]`, `x` is `float16 [K]`, returns `float32 [M]`.
- `gemv_q4_0_repacked(x, weight, out=None)` — repacked layout (`d[nb]` padded to a
  16-byte multiple, then `qs[nb*16]`), same types.
- `repack_q4_0(weight)` — pack raw Q4_0 rows into the repacked layout (pure
  torch/Python, so the compiled extension stays Metal-only).

## Measured (vein, M5 MacBook Air, 10-core GPU, 32 GB)

`M=4096, K=2816` (`blk.0.attn_q.weight` geometry, 6.49 MB), steady state after
warmup:

| layout | us/dispatch | GB/s |
|---|---:|---:|
| raw GGUF Q4_0 | 47.7 | 135.9 |
| repacked Q4_0 | 42.3 | 153.2 |

Measured cache-resident read ceiling: 150.7 GB/s (64 MiB DRAM: 121.6 GB/s).
See `../../docs/mac.md` for the full probe notes.

## Build and test (needs macOS 26+, Xcode 26, Metal Toolchain, Nix)

```sh
# from this directory, with kernel-builder installed
kernel-builder build .
# tests import the published kernel; for local iteration use VEIN_Q4_GEMV_REPO
# with a local/published build, or run the benchmark after upload:
python benchmarks/benchmark.py
```

Upload (after authenticating `hf`; explicit approval required):

```sh
kernel-builder build-and-upload --repo-id <owner>/vein-q4-gemv .
```

The repo id in `build.toml` is set to `huaxel/vein-q4-gemv`; change it if the
Hub account differs. `license = "MIT"` matches Blood/Gufo and the root vein
[`LICENSE`](../../LICENSE). No upload has been attempted for this draft.

## Known draft issues to fix on first build

- `dispatch_sync_f` / embedded metallib macros (`EMBEDDED_METALLIB_HEADER`,
  `EMBEDDED_METALLIB_NAMESPACE`) follow the current `relu-metal-cpp` example and
  have not been compiled here (Linux box, no Xcode).
- Library/pipeline creation currently per call (matching the example); cache
  them per device if benchmark overhead matters.
- `repack_q4_0` uses torch slicing on uint8 on the weight's device; if MPS
  indexing is slow or unsupported for uint8, do the pack on CPU at load time.
- `flake.lock` is pinned to the verified `kernel-builder` rev (same lock as
  `hub/vein-gdn-rocm`); commit the source to a git repo so kernel-builder
  provenance is clean (Nix ignores untracked files).
