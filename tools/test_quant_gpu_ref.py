#!/usr/bin/env python3
"""Unit tests for tools/quant_gpu_ref.py (R03d gfx1151 oracle anchoring)."""

from __future__ import annotations

import unittest

import quant_crosscheck as qc
import quant_gpu_ref as gr


class TranscriptionTests(unittest.TestCase):
    def test_corpus_has_the_declared_shape(self):
        a, b = gr.corpus("q4k", 3, 5, 256)
        self.assertEqual(len(a), 3)
        self.assertEqual(len(b), 5 * 8)          # 256 / 32 q8_0 blocks per row
        self.assertTrue(all(len(x) == 144 for x in a))
        self.assertTrue(all(len(x) == 34 for x in b))

    def test_corpus_is_deterministic(self):
        self.assertEqual(gr.corpus("q6k", 2, 3, 512), gr.corpus("q6k", 2, 3, 512))

    def test_fingerprint_is_pinned(self):
        # max_mag for a tiny prefix of the q4k corpus. Pinned so a change in the
        # generator transcription cannot pass unnoticed; the full-shape value is
        # checked against the number gfx1151 printed by --fingerprint.
        self.assertAlmostEqual(gr.fingerprint("q4k", 2, 2, 256), 844.2405, places=3)

    def test_xorshift_matches_the_c_sequence(self):
        # First outputs of the generator in run_native.cpp; the fingerprint test
        # above then checks the draw *order* on top of the arithmetic.
        g = gr.XorShift(0x41C64E6D)
        self.assertEqual(
            [g.next() for _ in range(3)],
            [0x1051FA1F0A79F9B1, 0x5181152C19214602, 0xCD8A9C21A99EC40E],
        )

    def test_q4k_scale_min_agrees_with_the_packed_layout(self):
        # j < 4 reads two 6-bit fields directly, j >= 4 assembles from nibbles
        # and the two spare high bits, exactly as ggml packs them.
        # j runs 0..7 in the reference: j+4 reaches sc[11] at most.
        sc = bytes([0b00101011, 0, 0, 0, 0b00110011, 0, 0, 0, 0b01000000, 0b00000000, 0x3C, 0b11000011])
        self.assertEqual(gr.q4k_scale_min(sc, 0), (0b101011, 0b110011))
        s, m = gr.q4k_scale_min(sc, 7)
        self.assertEqual(s, (sc[11] & 15) | ((sc[3] >> 6) << 4))
        self.assertEqual(m, (sc[11] >> 4) | ((sc[7] >> 6) << 4))

    def test_reference_weights_are_exact_dyadics(self):
        a, _b = gr.corpus("q4k", 1, 1, 256)
        w = gr.q4k_ref_weights(a[0])
        self.assertEqual(len(w), qc.BLOCK_ELEMS["q4k"])
        for v in w:
            self.assertEqual(v.denominator & (v.denominator - 1), 0)  # power of two


if __name__ == "__main__":
    unittest.main()
