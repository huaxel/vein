---
library_name: kernels
{% if license %}license: {{ license }}
{% endif %}---

# vein-q4-gemv (draft)

Q4_0 GGUF matrix-vector kernels for Apple Silicon, from the
[vein](https://github.com/huaxel/vein) inference project (root
[MIT license](../../LICENSE); see [Kernel Hub notes](../../docs/hf-kernel-hub.md)
and sibling draft [vein-gdn-rocm](../vein-gdn-rocm/CARD.md)).

- `gemv_q4_0(x, weight, out=None)`: raw ggml Q4_0 layout (`18` bytes per 32 values).
- `gemv_q4_0_repacked(x, weight, out=None)`: repacked layout (`d[nb]` padded to 16
  bytes, then `qs[nb*16]` 16-byte blocks). Create the packed weight with `repack_q4_0`.
- `repack_q4_0(weight)`: pack raw Q4_0 rows into the repacked layout.

Measured on an M5 (10-core GPU, 32 GB) with `M=4096, K=2816`:

| layout | us/dispatch | GB/s |
|---|---:|---:|
| raw Q4_0 | 47.7 | 135.9 |
| repacked Q4_0 | 42.3 | 153.2 |

Measured cache-resident read ceiling on the same machine: 150.7 GB/s.

## Usage

```python
import torch
from kernels import get_kernel

k = get_kernel("{{ repo_id }}", version={{ version }}, trust_remote_code=True)
weight = ...  # uint8 [M, K//32*18]
packed = k.repack_q4_0(weight)
x = torch.randn(K, dtype=torch.float16, device="mps")
y = k.gemv_q4_0_repacked(x, packed.to("mps"))  # float32 [M]
```

## Status

Draft scaffold extracted from vein's `shaders/mac/gemv.metal`, licensed MIT
under the root [`LICENSE`](../../LICENSE). Not yet built or uploaded; no upload
has been attempted. See [`README.md`](README.md) for build and publishing notes.
