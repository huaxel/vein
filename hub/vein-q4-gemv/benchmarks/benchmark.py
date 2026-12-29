"""Bandwidth benchmark for the vein Q4_0 GEMV Metal kernels.

Usage: python benchmarks/benchmark.py [M K reps]
Requires the kernel to be published (or set VEIN_Q4_GEMV_REPO).
"""

import os
import platform
import sys
import time

import torch


def main():
    if platform.system() != "Darwin" or not torch.backends.mps.is_available():
        raise SystemExit("benchmark needs macOS with MPS")
    from kernels import get_kernel

    M, K, reps = 4096, 2816, 200
    if len(sys.argv) > 1:
        if len(sys.argv) != 4:
            raise SystemExit("usage: benchmark.py [M K reps]")
        try:
            M, K, reps = [int(v) for v in sys.argv[1:4]]
        except ValueError:
            raise SystemExit("M, K and reps must be integers") from None
    if M <= 0 or K <= 0 or K % 32 != 0 or reps <= 0:
        raise SystemExit("M and reps must be positive and K a positive multiple of 32")
    repo = os.environ.get("VEIN_Q4_GEMV_REPO", "huaxel/vein-q4-gemv")
    k = get_kernel(repo, version=1, trust_remote_code=True)

    g = torch.Generator().manual_seed(0)
    nb = K // 32
    weight = torch.randint(0, 256, (M, nb * 18), dtype=torch.uint8, generator=g)
    x = torch.randn(K, generator=g).to(torch.float16)

    packed = k.repack_q4_0(weight)
    w_mps = weight.to("mps")
    p_mps = packed.to("mps")
    x_mps = x.to("mps")
    out = torch.empty(M, dtype=torch.float32, device="mps")

    for name, fn, wbytes in [
        ("q4_0 original", lambda: k.gemv_q4_0(x_mps, w_mps, out), M * nb * 18),
        ("q4_0 repacked", lambda: k.gemv_q4_0_repacked(x_mps, p_mps, out), M * packed.shape[1]),
    ]:
        for _ in range(200):
            fn()
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.mps.synchronize()
        secs = (time.perf_counter() - t0) / reps
        print(f"{name}: {secs * 1e6:.1f} us/dispatch, {wbytes / secs / 1e9:.1f} GB/s")


if __name__ == "__main__":
    main()
