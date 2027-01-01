import unittest

import quant_equiv as qe


class QuantEquivTests(unittest.TestCase):
    def test_index_mapping_is_clean(self):
        self.assertEqual(qe.check_indices(), [])

    def test_smt_queries_are_deterministic_and_nonempty(self):
        s1, g1 = qe.lemma_unpack(4, None)
        s2, g2 = qe.lemma_unpack(4, None)
        self.assertEqual(s1.render(g1), s2.render(g2))
        self.assertIn("(check-sat)", s1.render(g1))
        self.assertIn("bvshl", s1.render(g1))

    def test_bounds_assumptions_are_nonempty_range(self):
        s, good = qe.lemma_bounds_q6k(None)
        self.assertTrue(any("bvsle d" in a for a in s.assumes))
        self.assertTrue(good.startswith("bd"))
        self.assertIn("ex", s.render(good))

    def test_full_proof_with_z3_when_available(self):
        z3_bin = qe.find_z3(None)
        if not z3_bin:
            self.skipTest("z3 not found; set Z3_BIN or put z3 on PATH")
        self.assertEqual(qe.main(["--z3", z3_bin, "--self-test", "--timeout", "30"]), 0)


if __name__ == "__main__":
    unittest.main()
