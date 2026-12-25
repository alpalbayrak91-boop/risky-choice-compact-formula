import unittest
from short_pareto.evaluate_short_pareto import run_verification


class TestShortPareto(unittest.TestCase):
    def test_cpc18_bootstrap_and_symmetry(self):
        res = run_verification(quiet=True)
        self.assertEqual(len(res["models"]), 8)
        self.assertLess(res["models"]["sym_maxmode_36d_2p"]["swap_max_cpc18"], 1e-12)
        self.assertAlmostEqual(res["models"]["modeA_cdl_33d_2p"]["test48_mse_fb"], 0.017567, places=6)
        self.assertAlmostEqual(res["models"]["modeA_dl10_37d_0p"]["test48_mse_fb"], 0.018459, places=6)
        self.assertAlmostEqual(res["models"]["sym_maxmode_36d_2p"]["test48_mse_fb"], 0.018821, places=6)
        self.assertEqual(res["bootstrap_test48"]["modeA_cdl_33d_2p"]["cand_wins"], 22)
        self.assertEqual(res["bootstrap_test48"]["sym_maxmode_36d_2p"]["cand_wins"], 33)


if __name__ == "__main__":
    unittest.main()
