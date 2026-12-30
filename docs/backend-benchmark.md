# Blood compiler backend benchmark (vein)

`tools/backend_bench.py` measures the host Blood compiler on `vein` in isolated
temporary copies. Use it to compare LLVM with a direct backend and to rerun the
comparison when a new Blood backend becomes usable for release builds.

## Run

```sh
python3 tools/backend_bench.py --backends llvm,x64 --out backend-bench.json
```

The script copies the checkout (without `.git` or store caches), seeds each
run's object cache from the Blood package cache, creates a stub
`libgufokernels.so` for link-only builds, and measures:

- `blood check` (cold then warm on the same store)
- `blood build --dev` per backend (`BLOOD_DEV_BACKEND`)
- `blood build --release` (LLVM today)
- `blood test --engine native --tag native` per backend
- one-file incremental rebuild after appending a harmless comment to
  `serve_common.blood`

It needs `blood` on `PATH` and a Blood package cache (`blood pkg fetch` once).
It does not load models or touch the GPU. `--keep` keeps the temp workspace;
`--no-incremental` skips the post-edit rebuilds. Runs default to
`--backends llvm,x64`; pass `arm64` on macOS.

## Baseline (2026-12-29)

- Compiler: Blood `0.0.26`, host x86_64 Linux, 32 cores, 62 GiB RAM.
- Checkout: `vein` at ~45.8k Blood lines (root 16.9k, `gufo_host/host` 11.7k,
  `shared` 6.1k, `blood_gpu` 11.1k).
- Direct backend: in-tree `BLOOD_DEV_BACKEND=x64` (`compiler/asm` +
  `compiler/dev_x64`), **not** the newer backend described in the 2026-12-29
  tweet; that backend was not in this compiler and the tweet's 13.8x / 2.6x
  numbers could not be reproduced here.

| Run | Wall | Peak RSS |
|---|---:|---:|
| Cold `blood check` (fresh store) | 12.95 s | ~2.23 GB |
| Warm `blood check` | 0.22-0.36 s | ~62-92 MB |
| Cold `blood build --dev` (x64 direct) | 21.62 s (46.7 s CPU) | ~0.96 GB* |
| Cold `blood build --dev` (LLVM) | 24.80 s (47.2 s CPU) | ~0.81 GB* |
| Cold `blood build --release` (LLVM) | 22.33 s (153.9 s CPU) | ~0.96 GB* |
| 1-file edit `serve_common.blood` (x64) | 3.47 s | 1.42 GB tree / 470 MB single |
| 1-file edit `serve_common.blood` (LLVM) | 1.72 s | 160 MB tree / 158 MB single |
| 1-file edit `main.blood` (x64) | 1.94 s | 356 MB tree / 207 MB single |
| 1-file edit `main.blood` (LLVM) | 1.37 s | 179 MB tree / 158 MB single |
| No-op rebuild (both) | 1.03 s | ~138 MB |
| `blood test --engine native --tag native` (x64) | 9.80 s | 1.30 GB tree / 779 MB single; 9/9 pass |
| same (LLVM) | 9.72 s | 1.36 GB tree / 680 MB single; 9/9 pass |

\*Cold-build RSS from `getrusage`; approximate. Incremental/test RSS sampled
from `/proc` process tree.

## Reading

- The current in-tree `x64` direct backend is viable (`vein` builds and its
  native tests pass) but did not win on this snapshot: incremental rebuilds
  were slower and higher-RSS than LLVM; cold dev wall time was a wash.
- Cold `blood check` (~2.2 GB) is frontend/check work; a codegen backend
  replacement will not reduce it. Builds are parallelized on this host, so
  fewer compiler instructions may show up more strongly on a laptop/Mac dev
  loop than as Linux wall-time.
- Release builds and the GPU kernel pipeline still use LLVM (`amdgcn` /
  `spirv-vulkan` targets, C/ObjC shims). Replacing the CPU backend does not
  remove LLVM/Clang from `vein`'s toolchain or change GPU decode throughput.

**Trigger to rerun:** when the new Blood backend can build `--release` host
binaries and passes `blood test --engine native --tag native`, rerun this
benchmark on Linux x86_64 and macOS arm64 and compare cold/incremental wall
time, CPU time, and peak RSS before adopting it for `vein`.
