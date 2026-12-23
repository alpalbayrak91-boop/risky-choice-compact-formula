import json
import os
import subprocess
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestCPC18TransferRepro(unittest.TestCase):
    def test_evaluator_matches_archived_results(self):
        script = os.path.join(REPO_ROOT, "cpc18_transfer", "evaluate_cpc18_transfer.py")
        archived_path = os.path.join(REPO_ROOT, "results", "cpc18_transfer_20261222_results.json")
        stresstest_path = os.path.join(REPO_ROOT, "results", "cpc18_transfer_20261222_stresstest.json")

        self.assertTrue(os.path.exists(script))
        self.assertTrue(os.path.exists(archived_path))
        self.assertTrue(os.path.exists(stresstest_path))

        proc = subprocess.run(
            [sys.executable, "-O", script],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        live = json.loads(proc.stdout)
        with open(archived_path, encoding="utf-8") as fh:
            archived = json.load(fh)

        self.assertEqual(live["status"], archived["status"])
        self.assertEqual(live["n_models"], 10)
        self.assertEqual(live["cpc18_menus_csv_sha256"], archived["cpc18_menus_csv_sha256"])

        for section in ("cpc18_calibration_180_risk_menus", "cpc18_heldout_test_48_risk_games"):
            for name, m_arch in archived[section]["models"].items():
                m_live = live[section]["models"][name]
                self.assertAlmostEqual(
                    m_live["zero_shot_fb_blocks2to5_mse"],
                    m_arch["zero_shot_fb_blocks2to5_mse"],
                    places=8,
                )
                self.assertAlmostEqual(
                    m_live["few_shot_2param_5cv_fb_mse"],
                    m_arch["few_shot_2param_5cv_fb_mse"],
                    places=8,
                )


if __name__ == "__main__":
    unittest.main()
