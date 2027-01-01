import os
import unittest
import json
from cpc18_transfer.evaluate_cpc18_transfer import ExprEval, load_cpc18_menus
from short_pareto.evaluate_short_pareto import (
    REPO_ROOT,
    SECTION15_ABLATIONS,
    _cpc18_lotshape_a_map,
    build_arg_parser,
    menu_to_prob,
    nelder_mead_stdlib,
    run_verification,
    swap_problem,
)


EXPECTED_CPC18_TABLE_15_4 = {
    "prior_artik_beast_l1_tavan_36d_2p": (0.015911, 0.014377, 0.018353, 0.016339, 0.015979, 0.013809),
    "modeA_ddl_33d_3p":                  (0.016468, 0.015286, 0.018304, 0.017153, 0.015923, 0.013728),
    "modeA_cdl_33d_2p":                  (0.016188, 0.014741, 0.017567, 0.016042, 0.015255, 0.013339),
    "modeA_dl10_35d_1p":                 (0.016610, 0.015292, 0.018300, 0.016823, 0.015886, 0.013562),
    "modeA_dl10_37d_0p":                 (0.016645, 0.015367, 0.018459, 0.016970, 0.016036, 0.013674),
    "sym_maxmode_36d_2p":                (0.016079, 0.014430, 0.018821, 0.016688, 0.016394, 0.014014),
    "l1b_exact_38d_1p":                  (0.016328, 0.014919, 0.018966, 0.017091, 0.016495, 0.013942),
    "l1b_exact_40d_0p":                  (0.016421, 0.015126, 0.019452, 0.017539, 0.016952, 0.014278),
}

METRIC_KEYS = (
    "cal180_mse_fb",
    "cal180_cv2p_fb",
    "test48_mse_fb",
    "test48_cv2p_fb",
    "test48_mse_all",
    "test48_mse_b1",
)


class TestShortPareto(unittest.TestCase):
    def test_cpc18_48_cells_bootstrap_and_symmetry(self):
        res = run_verification(quiet=True)
        self.assertEqual(len(res["models"]), 8)
        self.assertLess(res["models"]["sym_maxmode_36d_2p"]["swap_max_cpc18"], 1e-12)
        for model_name, expected_vals in EXPECTED_CPC18_TABLE_15_4.items():
            row = res["models"][model_name]
            for key, exp in zip(METRIC_KEYS, expected_vals):
                self.assertAlmostEqual(row[key], exp, delta=5e-7, msg=f"{model_name}.{key}")
        self.assertEqual(res["bootstrap_test48"]["modeA_cdl_33d_2p"]["cand_wins"], 22)
        self.assertEqual(res["bootstrap_test48"]["sym_maxmode_36d_2p"]["cand_wins"], 33)

    def test_swap_problem_involution_and_lotshape_lotnum_swap(self):
        csv_path = os.path.join(REPO_ROOT, "cpc18_transfer", "cpc18_menus_20261218.csv")
        shape_a_map = _cpc18_lotshape_a_map(csv_path)
        menus = load_cpc18_menus(csv_path, "cal_845873", amb=0) + load_cpc18_menus(csv_path, "test_2571510", amb=0)
        multi_a_count = 0
        for m in menus:
            p0 = menu_to_prob(m, shape_a_map.get(int(m["GameID"]), 0.0))
            if p0["feat"]["LotNumA"] != 1.0 or p0["feat"]["LotShapeA"] != 0.0:
                multi_a_count += 1
            p1 = swap_problem(p0)
            p2 = swap_problem(p1)
            self.assertEqual(p1["feat"]["LotShapeB"], p0["feat"]["LotShapeA"])
            self.assertEqual(p1["feat"]["LotNumB"], p0["feat"]["LotNumA"])
            self.assertEqual(p2["feat"], p0["feat"])
            self.assertEqual(p2["A"], p0["A"])
            self.assertEqual(p2["B"], p0["B"])
        self.assertEqual(multi_a_count, 28)
        # Verify generator-feature model rdu_prelec_olcek_kazanma_v1 changes prediction when LotShapeB swaps
        with open(os.path.join(REPO_ROOT, "cpc18_transfer", "frozen_10_models.json"), encoding="utf-8") as fh:
            rdu = next(m for m in json.load(fh) if m["ad"] == "rdu_prelec_olcek_kazanma_v1")
        ev = ExprEval(rdu)
        sample = next(menu_to_prob(m, shape_a_map[int(m["GameID"])]) for m in menus if m["base_feat"]["LotShapeB"] != shape_a_map[int(m["GameID"])])
        sw = swap_problem(sample)
        stale = dict(sw, feat={**sw["feat"], "LotShapeB": sample["feat"]["LotShapeB"]})
        self.assertNotAlmostEqual(ev.eval_item(sw), ev.eval_item(stale), places=6)

    def test_cli_accepts_refit_ablation_and_stdlib_nelder_mead(self):
        ap = build_arg_parser()
        parsed = ap.parse_args(["--train-csv", "dummy.csv", "--refit-ablation", "--quiet"])
        self.assertTrue(parsed.refit_ablation)
        self.assertEqual(parsed.train_csv, "dummy.csv")
        self.assertEqual(len(SECTION15_ABLATIONS), 7)
        best_x, best_f = nelder_mead_stdlib(
            lambda v: (v[0] - 0.09) ** 2 + (v[1] - 0.68) ** 2,
            [0.05, 0.50],
            maxiter=400,
            xatol=1e-7,
            fatol=1e-12,
        )
        self.assertAlmostEqual(best_x[0], 0.09, places=5)
        self.assertAlmostEqual(best_x[1], 0.68, places=5)
        self.assertLess(best_f, 1e-10)


if __name__ == "__main__":
    unittest.main()
