"""Timing benchmark for the ROCm/gfx1151 gated delta-net ops (Qwen3.5-0.8B geometry).

Usage:
  VEIN_GDN_ROCM_LOCAL=/path/to/pkg python benchmarks/benchmark.py
  VEIN_GDN_ROCM_REPO=huaxel/vein-gdn-rocm python benchmarks/benchmark.py
"""

import importlib
import os
import sys

import torch

DEV = "cuda"


def _kernel():
    local = os.environ.get("VEIN_GDN_ROCM_LOCAL")
    if local:
        if local not in sys.path:
            sys.path.insert(0, local)
        return importlib.import_module("vein_gdn_rocm")
    from kernels import get_kernel

    repo = os.environ.get("VEIN_GDN_ROCM_REPO", "huaxel/vein-gdn-rocm")
    return get_kernel(repo, version=1, trust_remote_code=True)


def bench(fn, warmup=30, reps=100):
    if warmup < 0 or reps <= 0:
        raise ValueError("warmup must be >= 0 and reps must be > 0")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps  # ms


def main():
    if not torch.cuda.is_available() or torch.version.hip is None:
        raise SystemExit("benchmark needs a ROCm PyTorch build with a GPU")
    k = _kernel()
    torch.manual_seed(0)

    print("=== gated_delta_net op ===")
    for B, T, H in [
        (1, 1, 16),
        (1, 4, 16),
        (1, 8, 16),
        (1, 16, 16),
        (1, 32, 16),
        (1, 64, 16),
        (1, 256, 16),
        (1, 512, 16),
        (1, 1024, 16),
        (2, 1, 16),
        (1, 1, 32),
    ]:
        D = 128
        q = torch.randn(B, T, H, D, device=DEV) * 0.1
        kk = torch.randn_like(q) * 0.1
        v = torch.randn_like(q) * 0.1
        g = -torch.rand(B, T, H, device=DEV) * 0.1
        beta = torch.rand(B, T, H, device=DEV)
        state = torch.zeros(B, H, D, D, device=DEV)
        ms = bench(lambda: k.gated_delta_net(q, kk, v, g, beta, state))
        print(f"gated_delta_net B={B} T={T:3d} H={H} D={D}: {ms * 1000:8.2f} us")

    print("\n=== decode helper ops (B=1, T=1, H=16, D=128) ===")
    H, D = 16, 128
    q = torch.randn(1, 1, H, D, device=DEV) * 0.1
    kk = torch.randn_like(q) * 0.1
    print(f"l2_norm 2x:         {bench(lambda: (k.l2_norm(q, 1e-6), k.l2_norm(kk, 1e-6))) * 1000:8.2f} us")
    b = torch.randn(1, 1, H, device=DEV)
    a = torch.randn(1, 1, H, device=DEV)
    a_log = torch.randn(H, device=DEV)
    dt = torch.randn(H, device=DEV)
    print(f"delta_gates:        {bench(lambda: k.delta_gates(b, a, a_log, dt)) * 1000:8.2f} us")
    C = 6144
    conv_state = torch.randn(1, C, 3, device=DEV, dtype=torch.bfloat16)
    x = torch.randn(1, C, 1, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(C, 4, device=DEV, dtype=torch.bfloat16)
    bias = torch.randn(C, device=DEV, dtype=torch.bfloat16)
    print(f"causal_conv_update: {bench(lambda: k.causal_conv_update(conv_state, x, w, bias, True)) * 1000:8.2f} us")
    print(
        f"conv + 2x l2_norm:  "
        f"{bench(lambda: (k.causal_conv_update(conv_state, x, w, bias, True), k.l2_norm(x[:, :2048].view(1, 16, 128), 1e-6), k.l2_norm(x[:, 2048:4096].view(1, 16, 128), 1e-6))) * 1000:8.2f} us"
    )
    fused_state = torch.randn_like(conv_state)
    print(
        f"fused conv+qk norm: {bench(lambda: k.causal_conv_update_qk_l2_norm(fused_state, x, w, bias, 16, 16, 1e-6, True)) * 1000:8.2f} us"
    )
    X = torch.randn(H, D, device=DEV)
    W = torch.ones(D, device=DEV)
    G = torch.randn(H, D, device=DEV)
    print(f"rms_norm_gate:      {bench(lambda: k.rms_norm_gate(X, W, G, 1e-6)) * 1000:8.2f} us")

    try:
        from transformers.cache_utils import DynamicCache
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    except ImportError:
        return

    print("\n=== full Qwen3_5GatedDeltaNet layer (bf16, B=1, H=16, D=128) ===")
    config = Qwen3_5TextConfig(
        hidden_size=1024,
        linear_num_value_heads=16,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        layer_types=["linear_attention"],
        num_hidden_layers=1,
    )
    layer = m.Qwen3_5GatedDeltaNet(config, 0).to(device=DEV, dtype=torch.bfloat16).eval()
    ref_cache = DynamicCache(config=config)
    map_cache = DynamicCache(config=config)
    x_pre = torch.randn(1, 64, 1024, device=DEV, dtype=torch.bfloat16) * 0.1
    x_dec = torch.randn(1, 1, 1024, device=DEV, dtype=torch.bfloat16) * 0.1
    with torch.no_grad():
        layer(x_pre, cache=ref_cache)
        k.Qwen3_5GatedDeltaNet.forward(layer, x_pre, cache=map_cache)
        ref_dec = bench(lambda: layer(x_dec, cache=ref_cache)) * 1000
        map_dec = bench(lambda: k.Qwen3_5GatedDeltaNet.forward(layer, x_dec, cache=map_cache)) * 1000
        ref_pre = bench(lambda: layer(x_pre, cache=None), warmup=10, reps=40) * 1000
        map_pre = bench(lambda: k.Qwen3_5GatedDeltaNet.forward(layer, x_pre, cache=None), warmup=10, reps=40) * 1000
    print(f"cached decode T=1:  native={ref_dec:8.1f} us  vein={map_dec:8.1f} us  ({ref_dec/map_dec:.2f}x)")
    print(f"prefill       T=64: native={ref_pre:8.1f} us  vein={map_pre:8.1f} us  ({ref_pre/map_pre:.2f}x)")


if __name__ == "__main__":
    main()
