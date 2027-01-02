#!/usr/bin/env python3
"""Unit tests for tools/synth_routed_gguf.py."""

from __future__ import annotations

import struct
import unittest

import quant_fuzz as qf
import synth_routed_gguf as g


def parse_header(blob: bytes) -> tuple[int, int, int, int]:
    magic, version, ntensors, nkv = struct.unpack("<4sIQQ", blob[:24])
    assert magic == b"GGUF"
    return version, ntensors, nkv, 0


class HeaderTests(unittest.TestCase):
    def test_header_and_tensor_table(self):
        blob = g.build(512, 64, 2, 0x51D, "t.weight", "realistic")
        version, ntensors, nkv, _ = parse_header(blob)
        self.assertEqual(version, 3)
        self.assertEqual(ntensors, 1)
        self.assertEqual(nkv, 2)
        self.assertEqual(len(blob) % 32, 0)

    def test_data_section_is_aligned_and_sized(self):
        k, m, experts = 512, 64, 2
        blob = g.build(k, m, experts, 0x51D, "t.weight", "realistic")
        blocks = k // 256 * m * experts
        data = blocks * g.Q4K_BLOCK_BYTES
        head = len(blob) - data
        self.assertGreater(head, 24)          # magic, counts, metadata, tensor info
        self.assertEqual(head % g.ALIGN, 0)   # data starts on the alignment boundary
        self.assertEqual(blob[head - 1], 0)   # padding is zeroed

    def test_rejects_k_not_multiple_of_256(self):
        with self.assertRaises(SystemExit):
            g.build(300, 64, 2, 1, "t", "realistic")

    def test_deterministic(self):
        self.assertEqual(
            g.build(256, 64, 1, 7, "t", "realistic"),
            g.build(256, 64, 1, 7, "t", "realistic"),
        )


class CorpusTests(unittest.TestCase):
    def test_realistic_corpus_stays_inside_f16(self):
        # The whole point: real GGUF weights never come near f16 overflow.
        for b in g.realistic_blocks(256, 0x51D):
            d = struct.unpack("<e", b[0:2])[0]
            self.assertLess(abs(d) * 63 * 15, 65504.0)

    def test_fuzz_corpus_exceeds_f16(self):
        # And the boundary corpus deliberately does, which is why the kernel
        # cannot be graded on it: its f16 weight staging overflows.
        worst = 0.0
        for b in qf.corpus("q4k", 256, 0x51D):
            d = struct.unpack("<e", b[0:2])[0]
            dm = struct.unpack("<e", b[2:4])[0]
            worst = max(worst, abs(d) * 63 * 15 + abs(dm) * 63)
        self.assertGreater(worst, 100 * 65504.0)

    def test_fuzz_safe_keeps_quant_bytes_and_fixes_scales(self):
        # The isolating corpus must change only the two f16 scale fields,
        # otherwise it would not isolate overflow from a dequant disagreement.
        k, m, experts = 2048, 64, 1
        blocks = k // 256 * m * experts
        fuzz = qf.corpus("q4k", blocks, 0x51D)
        blob = g.build(k, m, experts, 0x51D, "t", "fuzz_safe")
        data = blob[len(blob) - blocks * g.Q4K_BLOCK_BYTES :]
        for i, block in enumerate(fuzz):
            written = data[i * g.Q4K_BLOCK_BYTES : (i + 1) * g.Q4K_BLOCK_BYTES]
            self.assertEqual(written[4:], block[4:], f"block {i} body changed")
            d = struct.unpack("<e", written[0:2])[0]
            self.assertLess(abs(d) * 63 * 15, 65504.0)


if __name__ == "__main__":
    unittest.main()
