import os
import platform

import pytest
import torch

pytestmark = pytest.mark.skipif(
    platform.system() != "Darwin" or not torch.backends.mps.is_available(),
    reason="Metal kernel tests need macOS with an MPS device",
)


def _kernel():
    from kernels import get_kernel

    repo = os.environ.get("VEIN_Q4_GEMV_REPO", "huaxel/vein-q4-gemv")
    return get_kernel(repo, version=1, trust_remote_code=True)


def _make_q4_0(M: int, K: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    nb = K // 32
    d = (torch.rand((M, nb), generator=g) * 0.02 + 0.005).to(torch.float16)
    db = d.view(torch.uint8).reshape(M, nb, 2)
    qs = torch.randint(0, 256, (M, nb, 16), dtype=torch.uint8, generator=g)
    weight = torch.cat([db, qs], dim=-1).reshape(M, nb * 18)
    x = (torch.randn(K, generator=g) * 0.5).to(torch.float16)
    return weight, d, qs, x


def _reference(d, qs, x):
    nb = qs.shape[1]
    low = qs & 0x0F
    high = qs >> 4
    vals = torch.cat([low, high], dim=-1).float()
    f = (vals - 8.0) * d.float().unsqueeze(-1)
    xb = x.float().reshape(nb, 32)
    return (f * xb.unsqueeze(0)).sum(dim=(-1, -2))


@pytest.mark.parametrize("M,K", [(16, 64), (128, 256), (1024, 2816)])
def test_gemv_q4_0_matches_reference(M, K):
    k = _kernel()
    weight, d, qs, x = _make_q4_0(M, K)
    ref = _reference(d, qs, x)
    y = k.gemv_q4_0(x.to("mps"), weight.to("mps"))
    torch.testing.assert_close(y.cpu(), ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("M,K", [(16, 64), (128, 256), (1024, 2816)])
def test_gemv_q4_0_repacked_matches_original(M, K):
    k = _kernel()
    weight, d, qs, x = _make_q4_0(M, K, seed=7)
    ref = _reference(d, qs, x)
    packed = k.repack_q4_0(weight)
    nb = K // 32
    dstride = ((nb * 2 + 15) // 16) * 16
    assert packed.shape == (M, dstride + nb * 16)
    y = k.gemv_q4_0_repacked(x.to("mps"), packed.to("mps"))
    torch.testing.assert_close(y.cpu(), ref, rtol=1e-2, atol=1e-2)
    # The two layouts must agree with each other as well.
    y_orig = k.gemv_q4_0(x.to("mps"), weight.to("mps"))
    torch.testing.assert_close(y.cpu(), y_orig.cpu(), rtol=1e-2, atol=1e-2)
