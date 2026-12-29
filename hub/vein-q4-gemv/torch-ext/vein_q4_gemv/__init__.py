"""Q4_0 GEMV kernels for Apple Silicon (draft HF Kernel Hub package)."""

from typing import Optional

import torch

from ._ops import ops

__all__ = ["gemv_q4_0", "gemv_q4_0_repacked", "repack_q4_0"]


def _check_inputs(x: torch.Tensor, out: Optional[torch.Tensor], M: int, K: int):
    if x.dim() != 1 or x.numel() != K:
        raise ValueError(f"x must be [K={K}] float16, got {tuple(x.shape)} {x.dtype}")
    if x.dtype != torch.float16:
        raise ValueError(f"x must be float16, got {x.dtype}")
    if out is None:
        out = torch.empty(M, dtype=torch.float32, device=x.device)
    else:
        if out.shape != (M,) or out.dtype != torch.float32 or out.device != x.device:
            raise ValueError(f"out must be [{M}] float32 on {x.device}")
    return out


def gemv_q4_0(x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """y[M] = weight[M, K/32*18] (raw ggml Q4_0) @ x[K] (float16)."""
    if weight.dim() != 2 or weight.dtype != torch.uint8:
        raise ValueError("weight must be 2-D uint8 [M, K/32*18]")
    M = weight.shape[0]
    if M == 0:
        raise ValueError("weight must have at least one row")
    K = x.numel()
    if K == 0 or K % 32 != 0 or weight.shape[1] != (K // 32) * 18:
        raise ValueError("K must be a positive multiple of 32 and weight row bytes K/32*18")
    out = _check_inputs(x, out, M, K)
    ops.gemv_q4_0(out, x, weight)
    return out


def gemv_q4_0_repacked(
    x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """y[M] = repacked Q4_0 weight @ x[K] (float16). Use repack_q4_0 first."""
    if weight.dim() != 2 or weight.dtype != torch.uint8:
        raise ValueError("weight must be 2-D uint8 repacked")
    M = weight.shape[0]
    if M == 0:
        raise ValueError("weight must have at least one row")
    K = x.numel()
    if K == 0 or K % 32 != 0:
        raise ValueError("K must be a positive multiple of 32")
    nb = K // 32
    dstride = ((nb * 2 + 15) // 16) * 16
    if weight.shape[1] != dstride + nb * 16:
        raise ValueError("repacked weight row bytes must be dstride + nb*16")
    out = _check_inputs(x, out, M, K)
    ops.gemv_q4_0_repacked(out, x, weight)
    return out


def repack_q4_0(weight: torch.Tensor) -> torch.Tensor:
    """Repack raw ggml Q4_0 rows [M, nb*18] into d[] + qs[] blocks.

    Per row: d[nb] (f16, padded to a 16-byte multiple) followed by qs[nb*16].
    Keeping this in Python/torch keeps the compiled extension Metal-only.
    """
    if weight.dim() != 2 or weight.dtype != torch.uint8:
        raise ValueError("weight must be 2-D uint8 [M, K/32*18]")
    M, row_bytes = weight.shape
    if row_bytes % 18 != 0:
        raise ValueError("weight row bytes must be a multiple of 18")
    nb = row_bytes // 18
    dstride = ((nb * 2 + 15) // 16) * 16
    w = weight.contiguous().view(M, nb, 18)
    out = torch.zeros((M, dstride + nb * 16), dtype=torch.uint8, device=weight.device)
    out[:, : nb * 2] = w[:, :, :2].reshape(M, nb * 2)
    out[:, dstride:] = w[:, :, 2:].reshape(M, nb * 16)
    return out
