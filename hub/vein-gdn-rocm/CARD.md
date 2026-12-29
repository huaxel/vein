---
library_name: kernels
{% if license %}license: {{ license }}
{% endif %}---

# vein-gdn-rocm

ROCm/gfx1151 kernels for Qwen3.5's gated delta-net layers (linear attention),
from the [vein](https://github.com/huaxel/vein) inference project (root
[MIT license](../../LICENSE); see [Kernel Hub notes](../../docs/hf-kernel-hub.md)
and sibling draft [vein-q4-gemv](../vein-q4-gemv/CARD.md)). The op
contract and transformers layer mapping follow
[`marcsun13/ggml-gated-delta-net`](https://huggingface.co/marcsun13/ggml-gated-delta-net)
(MIT) and transformers' `Qwen3_5GatedDeltaNet` (Apache-2.0). Independent MIT
alternative to the AGPL-3.0 `Atlas-Inference/gdn` kernel that transformers
5.27.1 maps by default on gfx1151 (select this repo with a ROCm capability-115
mapping override; see README).

## Ops

- `gated_delta_net(q, k, v, g, beta, state) -> (out, final_state)` for
  `head_dim=128`, state indexed `[value][key]`, f16/bf16/f32 inputs cast to f32
  internally.
- `l2_norm(x, eps)` — last-dim L2 norm with ggml/F.normalize epsilon placement.
- `delta_gates(b, a, a_log, dt_bias) -> (beta, g)`.
- `causal_conv_update(state, x, weight, bias, silu)` — one-token depthwise conv
  update, state updated in place.
- `causal_conv_update_qk_l2_norm(state, x, weight, bias, n_key_heads, n_v_heads, eps, silu)`
  — fused decode conv update + SiLU + per-head q/k L2 norm (`head_dim=128`,
  supports `Hv == Hk` and `Hv = 2*Hk`), state in place, returns float32 with the
  same rounding behavior as the unfused path.
- `rms_norm_gate(x, weight, gate, eps)` — gated RMS norm.
- `Qwen3_5GatedDeltaNet` — stateless inference-only (`has_backward = False`)
  layer forward for `kernels`' transformers layer mapping (`transformers` 5.27
  API; also covers `Qwen3_5MoeGatedDeltaNet`, which shares the layer name).

## Measured on gfx1151 (AMD Radeon 8060S, ROCm 7.2)

Qwen3.5-0.8B decode geometry (`B=1, T=1, H=16, D=128`):

| op / layer | us |
|---|---:|
| `gated_delta_net` (`T=1`, 32 lanes) | 4.4 |
| `gated_delta_net` (`T=4`, 16 lanes) | 6.2 |
| `gated_delta_net` (`T=8`, 16 lanes) | 8.3 |
| `gated_delta_net` (`T=16`, 16 lanes) | 12.3 |
| `gated_delta_net` (`T=32`, 16 lanes) | 20.3 |
| `gated_delta_net` (`T=64`, 8 lanes) | 34.5 |
| `gated_delta_net` (`T=256`, 8 lanes) | 125.5 |
| `gated_delta_net` (`T=512`, 8 lanes) | 235.4 |
| `l2_norm` ×2 | 5.5–9.5 |
| `delta_gates` | 3.8–6.9 |
| `causal_conv_update` (6144 ch, k=4, bf16 / fp32) | 5.9 / 3.3 |
| `causal_conv_update_qk_l2_norm` fused (bf16, vs 13.4–14.9 separate) | 3.5–4.0 |
| `rms_norm_gate` | 2.9–5.0 |
| full bf16 `Qwen3_5GatedDeltaNet` cached decode `T=1` | 244.9 (unfused 258.6, native 488.8; **2.00x**) |
| full bf16 `Qwen3_5GatedDeltaNet` prefill `T=64` | 425 (native 791, **1.86x**) |

`gated_delta_net` is 6.7–62x faster than transformers' PyTorch fallback across `T=1..512`
(adaptive 32/16/8 lanes per row; 1.26–1.53x faster than our earlier 4-lane kernel,
and the 32/16-lane short-T retune gains ~6–14% at T=1/8/16/32);
fused decode cuts the conv+q/k-norm stage ~3.8x and full-layer cached decode
244.9 vs 258.6 us unfused (interleaved A/B);
full layer forward matches native `Qwen3_5GatedDeltaNet` across prefill and multi-step
`DynamicCache` decode in fp32/bf16, including GQA `num_key_heads=16, num_value_heads=32`.

End-to-end **Qwen3.5-0.8B** via official `kernelize` (bf16, transformers 5.27.1,
18 linear-attention layers, medians, greedy match vs native):

| prompt | native prefill / decode | Atlas default prefill / decode | vein prefill / decode |
|---:|---|---|---|
| 81 tok | 38.0 ms / 39.3 tok/s | 30.7 ms / 48.2 tok/s (10/64 greedy) | **27.3 ms / 48.9 tok/s (64/64)** |
| 241 tok | 62.2 ms / 39.9 tok/s | 51.9 ms / 47.9 tok/s (32/32) | **43.5 ms / 48.5 tok/s (32/32)** |
| 1001 tok | 181.2 ms / 37.9 tok/s | 138.2 ms / 46.7 tok/s (16/16) | **134.9 ms / 47.4 tok/s (16/16)** |

This end-to-end table predates the fused decode op (it reflects adaptive lanes);
the fused op improves the decode layer ~5% in isolated A/B and was not re-run
end-to-end here. After the lane retune, the rebuilt variant was re-verified through official
`kernelize` (greedy matched native 64/64, 32/32, 16/16 at 81/241/1001 tokens; an
81-token rerun under host load kept vein ahead of Atlas at 28.7 vs 31.9 ms prefill
and 46.8 vs 45.5 tok/s decode).

## Usage

```python
import torch
from kernels import get_kernel

gdn = get_kernel("{{ repo_id }}", version={{ version }}, trust_remote_code=True)
q = k = v = torch.randn(1, 1, 16, 128, dtype=torch.bfloat16, device="cuda")
g = -torch.rand(1, 1, 16, device="cuda")
beta = torch.rand(1, 1, 16, device="cuda")
state = torch.zeros(1, 16, 128, 128, dtype=torch.float32, device="cuda")
out, final_state = gdn.gated_delta_net(q, k, v, g, beta, state)
```

## Status

License: MIT (root [`LICENSE`](../../LICENSE)). Status: all 14 required ROCm
x86_64-linux variants are built and packaged, but **not published**; the Hub
upload requires kernel-publishing approval for `huaxel` and nothing has been
uploaded.

Verified with `kernel-builder build` for all 14 required ROCm x86_64-linux
torch variants (9 variants pass 24/24 op tests in their Nix test shells with 5
layer tests skipped for lack of transformers; the other 5 — `torch210-rocm70` plus
the four `rocm71` builds — compile, but their Nix ROCm 7.0/7.1 runtime segfaults
inside PyTorch GPU kernels (`torch.randn` / `torch.ones`) on this gfx1151 host
before calling any vein kernel). Direct build passes all 29 tests, and official
transformers 5.27.1 `kernelize` on gfx1151 matches native greedy tokens. Upload is
pending Hugging Face Kernel Hub publishing approval. See `README.md`.
