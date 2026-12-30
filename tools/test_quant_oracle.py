import unittest

import quant_oracle as qo


class QuantOracleTests(unittest.TestCase):
    def test_scale_min_unpack_extremes_and_packing(self):
        zeros = bytes(12)
        ones = bytes([255] * 12)
        for j in range(8):
            self.assertEqual(qo.q4k_scale_min(zeros, j), (0, 0))
            self.assertEqual(qo.q4k_scale_min(ones, j), (63, 63))
        s = bytes([0xC5, 2, 3, 4, 0x47, 6, 7, 8, 0xA9, 0x10, 0x11, 0x12])
        self.assertEqual(qo.q4k_scale_min(s, 0), (5, 7))
        self.assertEqual(qo.q4k_scale_min(s, 4), (57, 26))

    def test_hand_computed_block_values(self):
        # Q4_K: d=0.5, dmin=0.25; sub-block 0 scale 3/min 2, sub-block 1
        # scale 4/min 1; qs[0]=0x7A -> low nibble 0xA, high nibble 0x7.
        q4 = bytearray(144)
        qo.put_half(q4, 0, 0x3800)
        qo.put_half(q4, 2, 0x3400)
        q4[4], q4[8] = 3, 2
        q4[5], q4[9] = 4, 1
        q4[16] = 0x7A
        self.assertEqual(qo.q4k_dequant(q4, 0), 0.5 * 3 * 10 - 0.25 * 2)
        self.assertEqual(qo.q4k_dequant(q4, 32), 0.5 * 4 * 7 - 0.25 * 1)
        self.assertEqual(qo.q4k_dequant(q4, 1), -0.25 * 2)

        # Q5_K: qs starts at 48; qh[0] bit 0 sets the 5th bit of sub-block 0.
        q5 = bytearray(176)
        qo.put_half(q5, 0, 0x3800)
        qo.put_half(q5, 2, 0x3400)
        q5[4], q5[8] = 3, 2
        q5[5], q5[9] = 4, 1
        q5[16] = 1
        q5[48] = 0x7A
        self.assertEqual(qo.q5k_dequant(q5, 0), 0.5 * 3 * (10 | 16) - 0.25 * 2)
        self.assertEqual(qo.q5k_dequant(q5, 32), 0.5 * 4 * 7 - 0.25 * 1)

        # Q6_K: all ql/qh zero gives code 0 - 32; d=1, signed scales.
        q6 = bytearray(210)
        qo.put_half(q6, 208, 0x3C00)
        q6[192] = 2
        q6[193] = 0xFD  # -3
        q6[200] = 5
        self.assertEqual(qo.q6k_dequant(q6, 0), 2 * -32)
        self.assertEqual(qo.q6k_dequant(q6, 16), -3 * -32)
        self.assertEqual(qo.q6k_dequant(q6, 128), 5 * -32)

        # Q8_0: d=0.5, signed int8 code.
        q8 = bytearray(34)
        qo.put_half(q8, 0, 0x3800)
        q8[2], q8[3] = 0xF0, 0x10  # -16, +16
        self.assertEqual(qo.q8_0_dequant(q8, 0), 0.5 * -16)
        self.assertEqual(qo.q8_0_dequant(q8, 1), 0.5 * 16)

    def test_adversarial_nonfinite_scales_rejected(self):
        bad = [0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7D00, 0xFFFF, 0x7FFF]
        for h in bad:
            q4 = bytearray(144)
            qo.put_half(q4, 0, h)
            with self.assertRaises(ValueError):
                qo.q4k_dequant(q4, 0)
            q4m = bytearray(144)
            qo.put_half(q4m, 2, h)
            with self.assertRaises(ValueError):
                qo.q4k_dequant(q4m, 0)
            q5 = bytearray(176)
            qo.put_half(q5, 2, h)
            with self.assertRaises(ValueError):
                qo.q5k_dequant(q5, 0)
            q6 = bytearray(210)
            qo.put_half(q6, 208, h)
            with self.assertRaises(ValueError):
                qo.q6k_dequant(q6, 0)
            q8 = bytearray(34)
            qo.put_half(q8, 0, h)
            with self.assertRaises(ValueError):
                qo.q8_0_dequant(q8, 0)

    def test_scale_extremes_stay_finite(self):
        q6 = bytearray([255] * 210)
        qo.put_half(q6, 208, 0x7BFF)
        for k in range(256):
            value = qo.q6k_dequant(q6, k)
            self.assertFalse(value != value or abs(value) == float('inf'))
        q5 = bytearray([255] * 176)
        qo.put_half(q5, 0, 0x7BFF)
        qo.put_half(q5, 2, 0xFBFF)
        for k in range(256):
            value = qo.q5k_dequant(q5, k)
            self.assertFalse(value != value or abs(value) == float('inf'))

    def test_pinned_fixture_vectors(self):
        vec = qo.fixture_vectors()
        q4 = dict(vec['q4k']['samples'])
        q5 = dict(vec['q5k']['samples'])
        q6 = dict(vec['q6k']['samples'])
        q8 = dict(vec['q8_0']['samples'])
        self.assertEqual(q4[0], 62.5)
        self.assertEqual(q4[255], 67.75)
        self.assertEqual(q5[0], 49.5)
        self.assertEqual(q5[255], 711.5)
        self.assertEqual(q6[0], -2808.0)
        self.assertEqual(q6[255], -104.0)
        self.assertEqual(q8[0], -38.0)
        self.assertEqual(q8[31], 19.0)
        self.assertAlmostEqual(vec['q4k']['dot_abs'][0], 4122.508164644241, places=9)
        self.assertAlmostEqual(vec['q5k']['dot_abs'][0], 11335.447605669498, places=9)
        self.assertAlmostEqual(vec['q6k']['dot_abs'][0], 27163.124758183956, places=9)
        self.assertAlmostEqual(vec['q8_0']['dot_abs'][0], 14.67312777042389, places=9)


if __name__ == '__main__':
    unittest.main()
