#!/usr/bin/env python3
"""Unit tests for tools/quant_metal_ref.py."""

from __future__ import annotations

import unittest
from fractions import Fraction

import quant_crosscheck as qc
import quant_metal_ref as mr


def block(scale: float = 1.0, body: int = 0) -> bytearray:
    b = bytearray(mr.BLOCK_BYTES)
    for i in range(mr.BLOCK_BYTES):
        b[i] = body
    b[208:210] = (0x3C00 if scale == 1.0 else 0x0000).to_bytes(2, "little")
    return b


class TranscriptionTests(unittest.TestCase):
    def test_every_element_is_covered_once(self):
        w = mr.metal_q6k_weights(bytes(block()))
        self.assertEqual(len(w), mr.ELEMS)

    def test_zero_scale_gives_zero_weights(self):
        self.assertTrue(all(v == 0 for v in mr.metal_q6k_weights(bytes(block(scale=0.5, body=0xFF))[:208] + b"\x00\x00")))

    def test_element_index_mapping(self):
        # ref_q6k_row writes element hp*128 + q*32 + l. Pin one element: hp=1,
        # q=2, l=5 has its scale at block[192 + 8 + 0 + 4] and its quant split
        # between block[64+5+0] (low nibble for q&1==0) and block[128+32+5].
        b = block()
        b[192 + 8 + 0 + 4] = 1                      # sc = 1 for (hp=1, q=2, l<16)
        # q=2 means q>>1, so the reference takes the *high* nibble of block[69].
        b[64 + 5] = 0x70
        b[128 + 32 + 5] = 0x02 << 4                 # high bits: q=2 -> bits 4..5
        b[208:210] = (0x3C00).to_bytes(2, "little")  # d = 1.0
        w = mr.metal_q6k_weights(bytes(b))
        self.assertEqual(w[128 + 2 * 32 + 5], Fraction((7 | (2 << 4)) - 32))
        # That scale byte covers the 16 elements with l < 16 of its (hp, q)
        # group, and a zero nibble pair means qv = -32 rather than zero, so the
        # other 15 are -32 and every other group's scale is 0.
        base = 128 + 2 * 32
        self.assertEqual(sum(1 for v in w if v != 0), 16)
        self.assertEqual(w[base], Fraction(-32))
        self.assertEqual(w[base + 16], Fraction(0))

    def test_weights_are_dyadic(self):
        for blk in qc.corpus("q6k", 4):
            for v in mr.metal_q6k_weights(blk):
                self.assertEqual(v.denominator & (v.denominator - 1), 0)

    def test_comparison_is_sensitive(self):
        blk = qc.corpus("q6k", 1)[0]
        scaled = [int(v * qc.VALUE_SCALE) for v in mr.metal_q6k_weights(blk)]
        self.assertEqual(mr.compare([blk], scaled), [])
        scaled[7] += 1
        problems = mr.compare([blk], scaled)
        self.assertTrue(problems)
        self.assertIn("differ from the model", problems[0])

    def test_corpus_stays_finite(self):
        for blk in mr.corpus(2, sweep=True):
            h = blk[208] | (blk[209] << 8)
            self.assertNotEqual((h >> 10) & 31, 31, "corpus must not carry a NaN/Inf scale")


if __name__ == "__main__":
    unittest.main()
