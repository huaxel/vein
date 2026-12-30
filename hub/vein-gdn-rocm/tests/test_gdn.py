import importlib
import os
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="ROCm/HIP tests need a ROCm PyTorch build with a GPU",
)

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


def _reference_gdn(q, k, v, g, beta, state):
    n_seqs, n_tokens, n_heads, head_dim = v.shape
    out = torch.empty_like(v, dtype=torch.float32)
    final = state.float().clone()
    for b in range(n_seqs):
        s = state[b].float().clone()  # [H, value, key]
        for t in range(n_tokens):
            decay = g[b, t].float().exp().view(n_heads, 1, 1)
            s = s * decay
            kb = k[b, t].float()
            qb = q[b, t].float()
            vb = v[b, t].float()
            u = (s * kb[:, None, :]).sum(-1)
            err = (vb - u) * beta[b, t].float().view(n_heads, 1)
            s = s + err[:, :, None] * kb[:, None, :]
            out[b, t] = (s * qb[:, None, :]).sum(-1) / (head_dim ** 0.5)
            final[b] = s
    return out, final


def test_supports_head_dim():
    k = _kernel()
    assert k.supports_gated_delta_net(128)
    assert not k.supports_gated_delta_net(64)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "B,n_k_heads,n_v_heads",
    [(1, 16, 16), (1, 16, 32), (2, 16, 16)],
)
def test_causal_conv_update_qk_l2_norm_matches_unfused(dtype, B, n_k_heads, n_v_heads):
    k = _kernel()
    torch.manual_seed(5)
    D, sw, K = 128, 3, 4
    C = (2 * n_k_heads + n_v_heads) * D
    q_dim = n_k_heads * D
    for use_bias in (True, False):
        state = torch.randn(B, C, sw, device=DEV, dtype=dtype)
        x = torch.randn(B, C, 1, device=DEV, dtype=dtype)
        w = torch.randn(C, K, device=DEV, dtype=dtype)
        bias = torch.randn(C, device=DEV, dtype=dtype) if use_bias else None

        ref_state = state.clone()
        ref_out = k.causal_conv_update(ref_state, x, w, bias, True).to(dtype).float()
        ref_q = k.l2_norm(ref_out[:, :q_dim].reshape(B, n_k_heads, D), 1e-6)
        ref_kn = k.l2_norm(ref_out[:, q_dim : 2 * q_dim].reshape(B, n_k_heads, D), 1e-6)
        ref = torch.cat(
            [ref_q.reshape(B, q_dim, 1), ref_kn.reshape(B, q_dim, 1), ref_out[:, 2 * q_dim :]],
            dim=1,
        )

        out = k.causal_conv_update_qk_l2_norm(
            state, x, w, bias, n_k_heads, n_v_heads, 1e-6, True
        )
        assert out.shape == x.shape
        assert out.dtype == torch.float32
        torch.testing.assert_close(state, ref_state, rtol=0.0, atol=0.0)
        tol = 2e-5 if dtype == torch.float32 else 2e-4
        torch.testing.assert_close(out, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "B,T,H",
    [(1, 1, 16), (2, 1, 16), (2, 4, 16), (1, 2, 32), (1, 8, 16), (1, 16, 16),
     (1, 32, 16), (1, 37, 16), (1, 64, 16)],
)
def test_gated_delta_net_matches_reference(B, T, H):
    k = _kernel()
    torch.manual_seed(0)
    D = 128
    q = torch.randn(B, T, H, D, device=DEV) * 0.2
    kk = torch.randn_like(q) * 0.2
    v = torch.randn_like(q) * 0.2
    g = -torch.rand(B, T, H, device=DEV) * 0.1
    beta = torch.rand(B, T, H, device=DEV)
    state = torch.randn(B, H, D, D, device=DEV) * 0.05
    ref_out, ref_state = _reference_gdn(q, kk, v, g, beta, state)
    out, final = k.gated_delta_net(q, kk, v, g, beta, state)
    torch.testing.assert_close(out.float(), ref_out, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(final.float(), ref_state, rtol=2e-3, atol=2e-3)


def test_gated_delta_net_split_equals_single():
    k = _kernel()
    torch.manual_seed(1)
    B, T, H, D = 1, 21, 16, 128
    q = torch.randn(B, T, H, D, device=DEV) * 0.2
    kk = torch.randn_like(q) * 0.2
    v = torch.randn_like(q) * 0.2
    g = -torch.rand(B, T, H, device=DEV) * 0.1
    beta = torch.rand(B, T, H, device=DEV)
    state = torch.randn(B, H, D, D, device=DEV) * 0.05
    full_out, full_state = k.gated_delta_net(q, kk, v, g, beta, state)
    out1, st1 = k.gated_delta_net(q[:, :7], kk[:, :7], v[:, :7], g[:, :7], beta[:, :7], state)
    out2, st2 = k.gated_delta_net(q[:, 7:8], kk[:, 7:8], v[:, 7:8], g[:, 7:8], beta[:, 7:8], st1)
    out3, st3 = k.gated_delta_net(q[:, 8:], kk[:, 8:], v[:, 8:], g[:, 8:], beta[:, 8:], st2)
    torch.testing.assert_close(torch.cat([out1, out2, out3], dim=1), full_out, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(st3, full_state, rtol=2e-3, atol=2e-3)


def test_l2_norm():
    k = _kernel()
    x = torch.randn(17, 128, device=DEV)
    y = k.l2_norm(x, 1e-6)
    ref = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)
    z = torch.zeros(1, 128, device=DEV)
    torch.testing.assert_close(k.l2_norm(z, 1e-6), z)


@pytest.mark.parametrize("shape", [(16,), (2, 1, 16), (2, 5, 16)])
def test_delta_gates(shape):
    k = _kernel()
    torch.manual_seed(2)
    n = shape[-1]
    b = torch.randn(shape, device=DEV)
    a = torch.randn(shape, device=DEV)
    a_log = torch.randn(n, device=DEV)
    dt_bias = torch.randn(n, device=DEV)
    beta, g = k.delta_gates(b, a, a_log, dt_bias)
    ref_beta = b.sigmoid()
    ref_g = -a_log.exp() * torch.nn.functional.softplus(a + dt_bias)
    torch.testing.assert_close(beta, ref_beta, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g, ref_g, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_causal_conv_update_2d_and_3d(dtype):
    k = _kernel()
    torch.manual_seed(3)
    C, sw, K = 64, 3, 4
    state = torch.randn(C, sw, device=DEV, dtype=dtype)
    x = torch.randn(C, device=DEV, dtype=dtype)
    w = torch.randn(C, K, device=DEV, dtype=dtype)
    bias = torch.randn(C, device=DEV, dtype=dtype)
    ref_state = torch.cat([state.clone()[:, 1:], x[:, None]], dim=1)
    win = torch.cat([state.float(), x.float()[:, None]], dim=1)[:, -K:]
    ref_out = (win * w.float()).sum(-1) + bias.float()
    ref_out = ref_out / (1 + (-ref_out).exp())
    out = k.causal_conv_update(state, x, w, bias, True)
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out, ref_out, rtol=tol, atol=tol)
    torch.testing.assert_close(state, ref_state, rtol=0.0, atol=0.0)

    B = 2
    state3 = torch.randn(B, C, sw, device=DEV, dtype=dtype)
    x3 = torch.randn(B, C, 1, device=DEV, dtype=dtype)
    ref_state3 = torch.cat([state3.clone()[:, :, 1:], x3], dim=-1)
    win3 = torch.cat([state3.float(), x3.float()], dim=-1)[:, :, -K:]
    ref_out3 = ((win3 * w.float()[None, :, :]).sum(-1) + bias.float()[None, :]).unsqueeze(-1)
    ref_out3 = ref_out3 / (1 + (-ref_out3).exp())
    out3 = k.causal_conv_update(state3, x3, w, bias, True)
    assert out3.shape == x3.shape
    torch.testing.assert_close(out3, ref_out3, rtol=tol, atol=tol)
    torch.testing.assert_close(state3, ref_state3, rtol=0.0, atol=0.0)


def test_rms_norm_gate():
    k = _kernel()
    torch.manual_seed(4)
    x = torch.randn(32, 128, device=DEV)
    w = torch.randn(128, device=DEV)
    gate = torch.randn(32, 128, device=DEV)
    ref = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)) * w * torch.nn.functional.silu(gate)
    out = k.rms_norm_gate(x, w, gate, 1e-6)
    torch.testing.assert_close(out, ref, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("dtype,B", [(torch.float32, 1), (torch.bfloat16, 1), (torch.float32, 2)])
def test_layer_prefill_and_cached_decode_matches_transformers(dtype, B):
    pytest.importorskip("transformers")
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    k = _kernel()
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
    torch.manual_seed(0)
    layer = m.Qwen3_5GatedDeltaNet(config, 0).to(device=DEV, dtype=dtype).eval()
    ref_cache = DynamicCache(config=config)
    map_cache = DynamicCache(config=config)

    tol = 2e-3 if dtype == torch.float32 else 2e-2
    x_prefill = torch.randn(B, 8, 1024, device=DEV, dtype=dtype) * 0.2
    with torch.no_grad():
        ref_p = layer(x_prefill, cache=ref_cache)
        map_p = k.Qwen3_5GatedDeltaNet.forward(layer, x_prefill, cache=map_cache)
    torch.testing.assert_close(map_p, ref_p, rtol=tol, atol=tol)

    for step in range(4):
        x_dec = torch.randn(B, 1, 1024, device=DEV, dtype=dtype) * 0.2
        with torch.no_grad():
            ref_d = layer(x_dec, cache=ref_cache)
            map_d = k.Qwen3_5GatedDeltaNet.forward(layer, x_dec, cache=map_cache)
        torch.testing.assert_close(map_d, ref_d, rtol=tol, atol=tol)


@pytest.mark.parametrize("n_k_heads,n_v_heads", [(16, 16), (16, 32)])
def test_layer_gqa_matches_transformers(n_k_heads, n_v_heads):
    pytest.importorskip("transformers")
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    k = _kernel()
    config = Qwen3_5TextConfig(
        hidden_size=1024,
        linear_num_value_heads=n_v_heads,
        linear_num_key_heads=n_k_heads,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        layer_types=["linear_attention"],
        num_hidden_layers=1,
    )
    torch.manual_seed(6)
    dtype = torch.bfloat16
    layer = m.Qwen3_5GatedDeltaNet(config, 0).to(device=DEV, dtype=dtype).eval()
    ref_cache = DynamicCache(config=config)
    map_cache = DynamicCache(config=config)
    x_pre = torch.randn(1, 4, 1024, device=DEV, dtype=dtype) * 0.2
    with torch.no_grad():
        ref_p = layer(x_pre, cache=ref_cache)
        map_p = k.Qwen3_5GatedDeltaNet.forward(layer, x_pre, cache=map_cache)
    torch.testing.assert_close(map_p, ref_p, rtol=2e-2, atol=2e-2)
    for _ in range(3):
        x_dec = torch.randn(1, 1, 1024, device=DEV, dtype=dtype) * 0.2
        with torch.no_grad():
            ref_d = layer(x_dec, cache=ref_cache)
            map_d = k.Qwen3_5GatedDeltaNet.forward(layer, x_dec, cache=map_cache)
        torch.testing.assert_close(map_d, ref_d, rtol=2e-2, atol=2e-2)
