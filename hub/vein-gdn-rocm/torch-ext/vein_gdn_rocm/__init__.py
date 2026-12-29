"""ROCm/gfx1151 kernels for Qwen3.5's gated delta-net layers (draft).

The op contract and the transformers layer mapping follow
`marcsun13/ggml-gated-delta-net` (MIT), reimplemented here for ROCm/gfx1151.
"""

from typing import Optional

import torch

from ._ops import add_op_namespace_prefix, ops
from .layers import Qwen3_5GatedDeltaNet  # noqa: F401

GATE_WIDTHS = frozenset({1})


def gated_delta_net(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One kernel for a run of gated-delta-rule steps.

    q, k, v: (n_seqs, n_tokens, n_heads, head_dim); q/k must already carry one
    head per value head. g: (n_seqs, n_tokens, n_heads), log-domain gate; the
    kernel exponentiates it. beta: (n_seqs, n_tokens, n_heads). state:
    (n_seqs, n_heads, head_dim, head_dim), indexed [value][key].

    Returns (out, final_state); out carries the 1/sqrt(head_dim) scale.
    """
    n_seqs, n_tokens, n_heads, head_dim = v.shape
    dst = ops.gated_delta_net(q, k, v, g, beta, state)
    n_out = n_seqs * n_tokens * n_heads * head_dim
    out = dst[:n_out].view(n_seqs, n_tokens, n_heads, head_dim)
    final_state = dst[n_out:].view(n_seqs, n_heads, head_dim, head_dim)
    return out, final_state


def l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return ops.l2_norm(x, eps)


def delta_gates(
    b: torch.Tensor,
    a: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    beta, g = ops.delta_gates(b, a, a_log, dt_bias)
    return beta, g


def rms_norm_gate(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return ops.rms_norm_gate(x, weight, gate, eps)


def causal_conv_update(
    state: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    silu: bool = True,
) -> torch.Tensor:
    return ops.causal_conv_update(state, x, weight, bias, silu)


def causal_conv_update_qk_l2_norm(
    state: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    n_key_heads: int,
    n_v_heads: int,
    eps: float = 1e-6,
    silu: bool = True,
) -> torch.Tensor:
    """Fused decode conv update + SiLU + q/k L2 norm (head_dim=128).

    state: (B, C, swidth) or (C, swidth), updated in place; x: (B, C, 1) or
    (C, 1) channels ordered [q(all key heads) | k(all key heads) |
    v(all value heads)]. Returns float32 (same shape as x): q/k normalized
    per head, v activated, with the conv output rounded through the state
    dtype before activation/norm to match the unfused path.
    """
    return ops.causal_conv_update_qk_l2_norm(
        state, x, weight, bias, n_key_heads, n_v_heads, eps, silu
    )


def supports_gated_delta_net(head_dim: int) -> bool:
    return ops.supports_gated_delta_net(head_dim)


@torch.library.register_fake(add_op_namespace_prefix("l2_norm"))
def _(x, eps):
    return torch.empty_like(x, dtype=torch.float32)


@torch.library.register_fake(add_op_namespace_prefix("delta_gates"))
def _(b, a, a_log, dt_bias):
    return [torch.empty_like(b, dtype=torch.float32), torch.empty_like(a, dtype=torch.float32)]


@torch.library.register_fake(add_op_namespace_prefix("rms_norm_gate"))
def _(x, weight, gate, eps):
    return torch.empty_like(x, dtype=torch.float32)


@torch.library.register_fake(add_op_namespace_prefix("causal_conv_update"))
def _(state, x, weight, bias, silu):
    return torch.empty_like(x, dtype=torch.float32)


@torch.library.register_fake(add_op_namespace_prefix("causal_conv_update_qk_l2_norm"))
def _(state, x, weight, bias, n_key_heads, n_v_heads, eps, silu):
    return torch.empty_like(x, dtype=torch.float32)


@torch.library.register_fake(add_op_namespace_prefix("gated_delta_net"))
def _(q, k, v, g, beta, state):
    n_seqs, n_tokens, n_heads, head_dim = v.shape
    n_out = n_seqs * n_tokens * n_heads * head_dim
    n_state = n_seqs * n_heads * head_dim * head_dim
    return v.new_empty((n_out + n_state,), dtype=torch.float32)


__all__ = [
    "GATE_WIDTHS",
    "Qwen3_5GatedDeltaNet",
    "causal_conv_update",
    "causal_conv_update_qk_l2_norm",
    "delta_gates",
    "gated_delta_net",
    "l2_norm",
    "rms_norm_gate",
    "supports_gated_delta_net",
]
