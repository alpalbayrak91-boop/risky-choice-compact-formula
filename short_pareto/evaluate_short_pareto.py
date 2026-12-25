#!/usr/bin/env python3
"""Pure-Python verifier for README Section 15 (short-formula Pareto & A/B symmetry).

Reproduces:
  1) Zero-shot and 2-parameter 5-fold CV CPC18 benchmarks (Calib 180, Test 48, Amb=0)
     for the 7 compact Pareto models and the 36d/2p reference.
  2) Exact 2,000-resample paired percentile bootstrap CIs (seed=20261218) on Test 48.
  3) Exact A<->B label-swap symmetry check for sym_maxmode_36d_2p
     (max |P(B|A,B) + P(B|B,A) - 1| < 1e-12).
  4) Optional choices13k training-split (N=6,882) MSE and swap-symmetry checks when
     --train-csv is provided.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from cpc18_transfer.evaluate_cpc18_transfer import (
    ExprEval,
    check,
    few_shot_2param_5cv,
    load_cpc18_menus,
    load_egitim_problems,
    paired_bootstrap_ci,
)


def menu_to_prob(m: dict[str, Any]) -> dict[str, Any]:
    feat = dict(m["base_feat"])
    feat.setdefault("Feedback", 1.0)
    feat.setdefault("Block", 1.0)
    return {"A": m["A"], "B": m["B"], "feat": feat}


def swap_problem(prob: dict[str, Any]) -> dict[str, Any]:
    out = dict(prob)
    out["A"], out["B"] = prob["B"], prob["A"]
    if "feat" in prob:
        ft = dict(prob["feat"])
        if "Ha" in ft and "Hb" in ft:
            ft["Ha"], ft["Hb"] = ft["Hb"], ft["Ha"]
        if "pHa" in ft and "pHb" in ft:
            ft["pHa"], ft["pHb"] = ft["pHb"], ft["pHa"]
        if "La" in ft and "Lb" in ft:
            ft["La"], ft["Lb"] = ft["Lb"], ft["La"]
        out["feat"] = ft
    return out


def eval_cpc18_split(ev: ExprEval, menus: list[dict[str, Any]]) -> dict[str, Any]:
    preds = [ev.eval_item(menu_to_prob(m)) for m in menus]
    y_fb = [m["y_fb"] for m in menus]
    y_all = [m["y_all"] for m in menus]
    y_b1 = [m["y_b1"] for m in menus]
    err_fb = [(p - y) ** 2 for p, y in zip(preds, y_fb)]
    return {
        "mse_fb": sum(err_fb) / len(err_fb),
        "mse_all": sum((p - y) ** 2 for p, y in zip(preds, y_all)) / len(y_all),
        "mse_b1": sum((p - y) ** 2 for p, y in zip(preds, y_b1)) / len(y_b1),
        "cv2p_fb": few_shot_2param_5cv(preds, y_fb, seed=20261218),
        "err_fb": err_fb,
    }


def max_swap_asymmetry(ev: ExprEval, problems: list[dict[str, Any]]) -> float:
    worst = 0.0
    for p in problems:
        p1 = ev.eval_item(p)
        p2 = ev.eval_item(swap_problem(p))
        d = abs(p1 + p2 - 1.0)
        if d > worst:
            worst = d
    return worst


def load_section15_models(root: str = REPO_ROOT) -> list[dict[str, Any]]:
    with open(os.path.join(root, "short_pareto", "reference_prior_36d_2p.json"), encoding="utf-8") as f:
        prior = json.load(f)
    with open(os.path.join(root, "short_pareto", "compact_pareto_20261225_models.json"), encoding="utf-8") as f:
        pareto = json.load(f)
    return prior + pareto


def run_verification(root: str = REPO_ROOT, train_csv: str | None = None, quiet: bool = False) -> dict[str, Any]:
    models = load_section15_models(root)
    csv_path = os.path.join(root, "cpc18_transfer", "cpc18_menus_20261218.csv")
    cal_menus = load_cpc18_menus(csv_path, "cal_845873", amb=0)
    tst_menus = load_cpc18_menus(csv_path, "test_2571510", amb=0)
    check(len(cal_menus) == 180, f"Expected 180 CPC18 Calib menus, got {len(cal_menus)}")
    check(len(tst_menus) == 48, f"Expected 48 CPC18 Test menus, got {len(tst_menus)}")

    all_cpc_probs = [menu_to_prob(m) for m in cal_menus] + [menu_to_prob(m) for m in tst_menus]
    train_probs: list[dict[str, Any]] | None = None
    train_ys: list[float] | None = None
    if train_csv:
        train_probs, train_ys = load_egitim_problems(train_csv)

    results: dict[str, Any] = {"models": {}, "bootstrap_test48": {}}
    if not quiet:
        print(f"{'Model':36s} | {'Cal180_2to5':>11s} | {'Cal_2pCV':>8s} | {'Tst48_2to5':>10s} | {'Tst_2pCV':>8s} | {'SwapMax':>9s}")
        print("-" * 98)

    for m in models:
        name = m["ad"]
        ev = ExprEval(m)
        rc = eval_cpc18_split(ev, cal_menus)
        rt = eval_cpc18_split(ev, tst_menus)
        swap_cpc = max_swap_asymmetry(ev, all_cpc_probs)
        entry: dict[str, Any] = {
            "cal180_mse_fb": rc["mse_fb"],
            "cal180_cv2p_fb": rc["cv2p_fb"],
            "test48_mse_fb": rt["mse_fb"],
            "test48_cv2p_fb": rt["cv2p_fb"],
            "test48_mse_all": rt["mse_all"],
            "test48_mse_b1": rt["mse_b1"],
            "swap_max_cpc18": swap_cpc,
            "_err_tst": rt["err_fb"],
        }
        if train_probs is not None and train_ys is not None:
            tpreds = [ev.eval_item(p) for p in train_probs]
            entry["train_mse"] = sum((p - y) ** 2 for p, y in zip(tpreds, train_ys)) / len(train_ys)
            entry["swap_max_train"] = max_swap_asymmetry(ev, train_probs)
        results["models"][name] = entry
        if not quiet:
            print(
                f"{name:36s} | {rc['mse_fb']:11.6f} | {rc['cv2p_fb']:8.6f} | "
                f"{rt['mse_fb']:10.6f} | {rt['cv2p_fb']:8.6f} | {swap_cpc:9.2e}"
            )

    ref_err = results["models"]["prior_artik_beast_l1_tavan_36d_2p"]["_err_tst"]
    for m in models[1:]:
        name = m["ad"]
        b = paired_bootstrap_ci(ref_err, results["models"][name]["_err_tst"], seed=20261218, n_boot=2000, diff_key="mean_diff")
        results["bootstrap_test48"][name] = {
            "mean_diff": b["mean_diff"],
            "ci95_lo": b["ci95"][0],
            "ci95_hi": b["ci95"][1],
            "cand_wins": b["cand_wins"],
        }

    check(results["models"]["sym_maxmode_36d_2p"]["swap_max_cpc18"] < 1e-12, "sym_maxmode_36d_2p failed CPC18 A/B symmetry")
    check(abs(results["models"]["modeA_cdl_33d_2p"]["test48_mse_fb"] - 0.017567) < 1e-6, "modeA_cdl_33d_2p Test48 mismatch")
    check(abs(results["models"]["modeA_dl10_37d_0p"]["test48_mse_fb"] - 0.018459) < 1e-6, "modeA_dl10_37d_0p Test48 mismatch")
    check(abs(results["models"]["sym_maxmode_36d_2p"]["test48_mse_fb"] - 0.018821) < 1e-6, "sym_maxmode_36d_2p Test48 mismatch")

    b_cdl = results["bootstrap_test48"]["modeA_cdl_33d_2p"]
    b_sym = results["bootstrap_test48"]["sym_maxmode_36d_2p"]
    check(abs(b_cdl["mean_diff"] - 0.000786) < 1e-6, f"modeA_cdl mean_diff mismatch: {b_cdl}")
    check(abs(b_cdl["ci95_lo"] - (-0.000497)) < 1e-6, f"modeA_cdl ci95_lo mismatch: {b_cdl}")
    check(abs(b_cdl["ci95_hi"] - 0.002574) < 1e-6, f"modeA_cdl ci95_hi mismatch: {b_cdl}")
    check(b_cdl["cand_wins"] == 22, f"modeA_cdl wins mismatch: {b_cdl}")
    check(abs(b_sym["mean_diff"] - (-0.000468)) < 1e-6, f"sym_maxmode mean_diff mismatch: {b_sym}")
    check(abs(b_sym["ci95_lo"] - (-0.001722)) < 1e-6, f"sym_maxmode ci95_lo mismatch: {b_sym}")
    check(abs(b_sym["ci95_hi"] - 0.000291) < 1e-6, f"sym_maxmode ci95_hi mismatch: {b_sym}")
    check(b_sym["cand_wins"] == 33, f"sym_maxmode wins mismatch: {b_sym}")

    if train_probs is not None:
        check(results["models"]["sym_maxmode_36d_2p"]["swap_max_train"] < 1e-12, "sym_maxmode_36d_2p failed train A/B symmetry")
        check(abs(results["models"]["modeA_cdl_33d_2p"]["train_mse"] - 0.010572) < 1e-6, "modeA_cdl train MSE mismatch")
        check(abs(results["models"]["modeA_dl10_37d_0p"]["train_mse"] - 0.010598) < 1e-6, "modeA_dl10_37d_0p train MSE mismatch")
        check(abs(results["models"]["sym_maxmode_36d_2p"]["train_mse"] - 0.010446) < 1e-6, "sym_maxmode train MSE mismatch")

    for v in results["models"].values():
        v.pop("_err_tst", None)

    if not quiet:
        print("SECTION 15 CHECK PASSED: CPC18 zero-shot/2p-5CV, 2000-resample paired bootstrap, and A/B symmetry verified.")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify README Section 15 short-formula Pareto & A/B symmetry models.")
    ap.add_argument("--train-csv", default=None, help="Optional path to choices13k training split CSV (N=6882).")
    ap.add_argument("--json-out", default=None, help="Optional path to write verification summary JSON.")
    ap.add_argument("--quiet", action="store_true", help="Suppress table output.")
    args = ap.parse_args(argv)
    res = run_verification(REPO_ROOT, train_csv=args.train_csv, quiet=args.quiet)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
