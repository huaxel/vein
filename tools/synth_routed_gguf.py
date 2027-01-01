#!/usr/bin/env python3
"""Write a minimal GGUF holding one synthetic 3-D Q4_K expert tensor.

'just routed-probe' needs a GGUF with an 'ffn_{gate,up}_exps' Q4_K tensor of
dims [k, m, experts] to run shaders/routed_q4k.comp. Real models supply one, but
that means a multi-gigabyte download before the shader can be exercised on a new
GPU. This writes a small file with the same layout, so the kernel run is
available anywhere the compiler and a Vulkan driver are.

The block contents come from tools/quant_fuzz.py, the boundary-dense corpus R03
already uses, so the weights the kernel sees are the weights the equivalence
check covers rather than an arbitrary pattern.

usage::

    python3 tools/synth_routed_gguf.py --out /tmp/routed.gguf
    python3 tools/synth_routed_gguf.py --out /tmp/r.gguf --k 2048 --m 128 --experts 4
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quant_fuzz as qf  # noqa: E402

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGN = 32
GGML_Q4_K = 12
Q4K_BLOCK_BYTES = 144
Q4K_ELEMS = 256

# Metadata value types used here.
T_UINT32 = 4
T_STRING = 8


def _string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _kv_uint32(key: str, value: int) -> bytes:
    return _string(key) + struct.pack("<I", T_UINT32) + struct.pack("<I", value)


def _kv_string(key: str, value: str) -> bytes:
    return _string(key) + struct.pack("<I", T_STRING) + _string(value)


def _f16_bits(v: float) -> int:
    return struct.unpack("<H", struct.pack("<e", v))[0]


def realistic_blocks(count: int, seed: int) -> list[bytes]:
    """Blocks shaped like real GGUF weights: small finite scales, no zero rows.

    The fuzz corpus is deliberately brutal (it includes d = 0 and the largest
    finite f16 scale), which is the right thing for an equivalence check and the
    wrong thing for asking "does the kernel work on a real model". This is the
    second question.
    """
    rng = qf.Rng(seed)
    out = []
    for _ in range(count):
        b = bytearray(144)
        d = 2.0 ** -(10 + rng.below(3)) * (1.0 + rng.below(64) / 64.0)
        dm = 2.0 ** -(11 + rng.below(3)) * (1.0 + rng.below(64) / 64.0)
        b[0:2] = struct.pack("<H", _f16_bits(d))
        b[2:4] = struct.pack("<H", _f16_bits(dm))
        for i in range(4, 144):
            b[i] = rng.byte()
        # Keep every 6-bit scale and min non-zero, as quantisers produce.
        for i in range(4, 16):
            lo, hi = b[i] & 63, (b[i] >> 6) & 3
            b[i] = (hi << 6) | (lo or 37)
            if i < 12 and (i - 4) % 4 == 0:
                b[i] = (b[i] & 0x3F) | (((b[i] >> 6) & 3) or 2) << 6
        out.append(bytes(b))
    return out


def build(k: int, m: int, experts: int, seed: int, name: str, corpus: str) -> bytes:
    if k % Q4K_ELEMS != 0:
        raise SystemExit(f"k must be a multiple of {Q4K_ELEMS}, got {k}")
    blocks_per_row = k // Q4K_ELEMS
    total_blocks = blocks_per_row * m * experts
    if corpus == "fuzz":
        data = b"".join(qf.corpus("q4k", total_blocks, seed))
    elif corpus == "realistic":
        data = b"".join(realistic_blocks(total_blocks, seed))
    elif corpus == "fuzz_safe":
        # The boundary-dense corpus with its f16 scales replaced by f16-safe
        # ones: keeps every packed-scale and quant-byte extreme, drops only the
        # magnitudes that overflow the kernel's f16 weight staging.
        rng = qf.Rng(seed ^ 0x5AFE)
        out = []
        for b in qf.corpus("q4k", total_blocks, seed):
            b = bytearray(b)
            d = 2.0 ** -(10 + rng.below(3)) * (1.0 + rng.below(64) / 64.0)
            dm = 2.0 ** -(11 + rng.below(3)) * (1.0 + rng.below(64) / 64.0)
            b[0:2] = struct.pack("<H", _f16_bits(d))
            b[2:4] = struct.pack("<H", _f16_bits(dm))
            out.append(bytes(b))
        data = b"".join(out)
    else:
        raise SystemExit(f"unknown corpus {corpus}")

    meta = (
        _kv_uint32("general.alignment", ALIGN)
        + _kv_string("general.architecture", "gemma4")
    )
    tensor_info = (
        _string(name)
        + struct.pack("<I", 3)
        + struct.pack("<QQQ", k, m, experts)
        + struct.pack("<I", GGML_Q4_K)
        + struct.pack("<Q", 0)  # offset from the start of the data section
    )
    head = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, 1, 2) + meta + tensor_info
    pad = (-len(head)) % ALIGN
    return head + b"\x00" * pad + data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="synthetic Q4_K expert GGUF for routed-probe")
    ap.add_argument("--out", required=True, help="file to write")
    ap.add_argument("--k", type=int, default=2048, help="row length (multiple of 256)")
    ap.add_argument("--m", type=int, default=64, help="rows per expert")
    ap.add_argument("--experts", type=int, default=4, help="expert count")
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=0x51D, help="corpus seed")
    ap.add_argument("--name", default="blk.0.ffn_gate_exps.weight", help="tensor name")
    ap.add_argument(
        "--corpus",
        choices=("fuzz", "fuzz_safe", "realistic"),
        default="realistic",
        help="fuzz: the boundary-dense R03 corpus; realistic: small finite scales like a real model",
    )
    args = ap.parse_args(argv)

    blob = build(args.k, args.m, args.experts, args.seed, args.name, args.corpus)
    path = Path(args.out)
    path.write_bytes(blob)
    blocks = args.k // Q4K_ELEMS * args.m * args.experts
    print(
        f"wrote {path} ({len(blob)} bytes): {args.name} "
        f"[k={args.k} m={args.m} experts={args.experts}] Q4_K, {blocks} blocks, "
        f"{args.corpus} corpus"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
