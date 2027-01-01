#!/usr/bin/env python3
"""Pure-Python verifier for README Section 15 (short-formula Pareto & A/B symmetry).

Reproduces:
  1) Zero-shot and 2-parameter 5-fold CV CPC18 benchmarks (Calib 180, Test 48, Amb=0)
     for the 7 compact Pareto models and the 36d/2p reference.
  2) Exact 2,000-resample paired percentile bootstrap CIs (seed=20261218) on Test 48.
  3) Exact A<->B label-swap symmetry check for sym_maxmode_36d_2p
     (max |P(B|A,B) + P(B|B,A) - 1| < 1e-12).
  4) Optional choices13k training-split (N=6,882) MSE, N=6,882 swap-symmetry, and
     6-step ablation table checks when --train-csv is provided (plus live Nelder-Mead
     re-fitting without SciPy when --refit-ablation is passed).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
from typing import Any, Callable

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

EXPECTED_TRAIN_MSE_6882: dict[str, float] = {
    "prior_artik_beast_l1_tavan_36d_2p": 0.010357,
    "modeA_ddl_33d_3p": 0.010519,
    "modeA_cdl_33d_2p": 0.010572,
    "modeA_dl10_35d_1p": 0.010596,
    "modeA_dl10_37d_0p": 0.010598,
    "sym_maxmode_36d_2p": 0.010446,
    "l1b_exact_38d_1p": 0.010376,
    "l1b_exact_40d_0p": 0.010387,
}

S_MODEA_TREE: list[Any] = ["wsum", "pB", ["abs", ["sub", "xB", ["argmax_al", "pA", "xA"]]]]

SECTION15_ABLATIONS: list[tuple[str, dict[str, Any], dict[str, float], float, float]] = [
    (
        "none (full modeA_ddl_33d_3p)",
        {
            "ad": "abl_full",
            "deger": [
                "wsum",
                ["add", "p", ["div", "c", "n"]],
                [
                    "add",
                    ["pow", ["div", "x", ["add", S_MODEA_TREE, ["mul", "d", ["sub", "Ha", "La"]]]], "a"],
                    ["mul", "c", ["sign", ["sub", "x", ["omax", "xo"]]]],
                ],
            ],
            "secim": {"sicaklik": 0.5},
            "parametreler": {"c": 0.092607, "a": 0.680086, "d": 0.052364},
        },
        {"c": 0.092607, "a": 0.680086, "d": 0.052364},
        0.010519,
        0.000000,
    ),
    (
        "- d * (H_A - L_A) spread floor",
        {
            "ad": "abl_no_ddl",
            "deger": [
                "wsum",
                ["add", "p", ["div", "c", "n"]],
                [
                    "add",
                    ["pow", ["div", "x", S_MODEA_TREE], "a"],
                    ["mul", "c", ["sign", ["sub", "x", ["omax", "xo"]]]],
                ],
            ],
            "secim": {"sicaklik": 0.5},
            "parametreler": {"c": 0.089899, "a": 0.676367},
        },
        {"c": 0.095, "a": 0.675},
        0.011011,
        0.000492,
    ),
    (
        "- c * sign(x - max(x_rival)) rival ceiling",
        {
            "ad": "abl_no_omax",
            "deger": [
                "wsum",
                ["add", "p", ["div", "c", "n"]],
                ["pow", ["div", "x", ["add", S_MODEA_TREE, ["mul", "d", ["sub", "Ha", "La"]]]], "a"],
            ],
            "secim": {"sicaklik": 0.5},
            "parametreler": {"c": 0.088137, "a": 0.749185, "d": 0.056917},
        },
        {"c": 0.08, "a": 0.74, "d": 0.05},
        0.011764,
        0.001244,
    ),
    (
        "- c / n BEAST equal-weight term",
        {
            "ad": "abl_no_beast",
            "deger": [
                "wsum",
                "p",
                [
                    "add",
                    ["pow", ["div", "x", ["add", S_MODEA_TREE, ["mul", "d", ["sub", "Ha", "La"]]]], "a"],
                    ["mul", "c", ["sign", ["sub", "x", ["omax", "xo"]]]],
                ],
            ],
            "secim": {"sicaklik": 0.5},
            "parametreler": {"c": 0.105695, "a": 0.716948, "d": 0.035535},
        },
        {"c": 0.09, "a": 0.72, "d": 0.05},
        0.012784,
        0.002265,
    ),
    (
        "- tau = 0.5 fixed temperature (tau = 1)",
        {
            "ad": "abl_no_tau05",
            "deger": [
                "wsum",
                ["add", "p", ["div", "c", "n"]],
                [
                    "add",
                    ["pow", ["div", "x", ["add", S_MODEA_TREE, ["mul", "d", ["sub", "Ha", "La"]]]], "a"],
                    ["mul", "c", ["sign", ["sub", "x", ["omax", "xo"]]]],
                ],
            ],
            "secim": {},
            "parametreler": {"c": 0.204576, "a": 0.608036, "d": 0.007483},
        },
        {"c": 0.09, "a": 0.68, "d": 0.05},
        0.015006,
        0.004487,
    ),
    (
        "- power concavity a (a = 1 linear)",
        {
            "ad": "abl_no_pow",
            "deger": [
                "wsum",
                ["add", "p", ["div", "c", "n"]],
                [
                    "add",
                    ["div", "x", ["add", S_MODEA_TREE, ["mul", "d", ["sub", "Ha", "La"]]]],
                    ["mul", "c", ["sign", ["sub", "x", ["omax", "xo"]]]],
                ],
            ],
            "secim": {"sicaklik": 0.5},
            "parametreler": {"c": 0.015372, "d": 0.143504},
        },
        {"c": 0.03, "d": 0.05},
        0.018072,
        0.007553,
    ),
    (
        "- full scale denominator S (unscaled, free tau)",
        {
            "ad": "abl_no_scale",
            "deger": [
                "wsum",
                ["add", "p", ["div", "c", "n"]],
                [
                    "add",
                    ["pow", "x", "a"],
                    ["mul", "c", ["sign", ["sub", "x", ["omax", "xo"]]]],
                ],
            ],
            "secim": {"sicaklik": "tau"},
            "parametreler": {"c": 0.149663, "a": 0.757245, "tau": 3.738525},
        },
        {"c": 0.1, "a": 0.75, "tau": 4.0},
        0.018680,
        0.008161,
    ),
]


def nelder_mead_stdlib(
    fn: Callable[[list[float]], float],
    x0: list[float],
    maxiter: int = 1500,
    xatol: float = 1e-5,
    fatol: float = 1e-7,
) -> tuple[list[float], float]:
    """Pure-stdlib Nelder-Mead simplex minimizer matching SciPy non-adaptive defaults."""
    n = len(x0)
    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5
    simplex: list[list[float]] = [list(x0)]
    for i in range(n):
        pt = list(x0)
        pt[i] = pt[i] * 1.05 if pt[i] != 0.0 else 0.00025
        simplex.append(pt)
    fvals = [fn(pt) for pt in simplex]
    for _ in range(maxiter):
        order = sorted(range(n + 1), key=lambda idx: fvals[idx])
        simplex = [simplex[i] for i in order]
        fvals = [fvals[i] for i in order]
        max_dx = max(max(abs(simplex[i][j] - simplex[0][j]) for j in range(n)) for i in range(1, n + 1))
        max_df = max(abs(fvals[i] - fvals[0]) for i in range(1, n + 1))
        if max_dx <= xatol and max_df <= fatol:
            break
        centroid = [sum(simplex[i][j] for i in range(n)) / n for j in range(n)]
        xr = [centroid[j] + alpha * (centroid[j] - simplex[n][j]) for j in range(n)]
        fr = fn(xr)
        if fvals[0] <= fr < fvals[n - 1]:
            simplex[n], fvals[n] = xr, fr
            continue
        if fr < fvals[0]:
            xe = [centroid[j] + gamma * (xr[j] - centroid[j]) for j in range(n)]
            fe = fn(xe)
            if fe < fr:
                simplex[n], fvals[n] = xe, fe
            else:
                simplex[n], fvals[n] = xr, fr
            continue
        if fr < fvals[n]:
            xc = [centroid[j] + rho * (xr[j] - centroid[j]) for j in range(n)]
            fc = fn(xc)
            if fc <= fr:
                simplex[n], fvals[n] = xc, fc
                continue
        else:
            xcc = [centroid[j] - rho * (centroid[j] - simplex[n][j]) for j in range(n)]
            fcc = fn(xcc)
            if fcc < fvals[n]:
                simplex[n], fvals[n] = xcc, fcc
                continue
        for i in range(1, n + 1):
            simplex[i] = [simplex[0][j] + sigma * (simplex[i][j] - simplex[0][j]) for j in range(n)]
            fvals[i] = fn(simplex[i])
    best = min(range(n + 1), key=lambda idx: fvals[idx])
    return simplex[best], fvals[best]


def _build_fast_ablation_loss(
    abl_name: str,
    keys: list[str],
    train_probs: list[dict[str, Any]],
    train_ys: list[float],
) -> Callable[[list[float]], float]:
    """Pre-extracts per-problem sufficient arrays in stdlib/NumPy so refits run in <2s."""
    n_prob = len(train_probs)
    # Precompute problem constants shared across all 7 modeA_ddl_33d_3p ablations:
    # modeA = xA[argmax(pA)], spreadA = Ha - La, S_modeA = sum_j pB_j * |xB_j - modeA|,
    # omaxA = max(xA), omaxB = max(xB).
    s_mode_a: list[float] = []
    spread_a: list[float] = []
    x_a_list: list[list[float]] = []
    p_a_list: list[list[float]] = []
    sgn_a_list: list[list[float]] = []
    x_b_list: list[list[float]] = []
    p_b_list: list[list[float]] = []
    sgn_b_list: list[list[float]] = []
    for pr in train_probs:
        xa, pa = pr["A"]["x"], pr["A"]["p"]
        xb, pb = pr["B"]["x"], pr["B"]["p"]
        best_a = max(range(len(pa)), key=lambda idx: pa[idx])
        mode_a = xa[best_a]
        s_ma = sum(pb_j * abs(xb_j - mode_a) for pb_j, xb_j in zip(pb, xb))
        sp_a = pr["feat"]["Ha"] - pr["feat"]["La"]
        omax_a, omax_b = max(xa), max(xb)
        s_mode_a.append(s_ma)
        spread_a.append(sp_a)
        x_a_list.append(xa)
        p_a_list.append(pa)
        sgn_a_list.append([1.0 if v > omax_b else (-1.0 if v < omax_b else 0.0) for v in xa])
        x_b_list.append(xb)
        p_b_list.append(pb)
        sgn_b_list.append([1.0 if v > omax_a else (-1.0 if v < omax_a else 0.0) for v in xb])

    try:
        import numpy as np  # optional fast path (already in CI tests job)

        max_k = max(max(len(x) for x in x_a_list), max(len(x) for x in x_b_list))
        xa_arr = np.zeros((n_prob, max_k))
        pa_arr = np.zeros((n_prob, max_k))
        ma_arr = np.zeros((n_prob, max_k), dtype=bool)
        sa_arr = np.zeros((n_prob, max_k))
        na_arr = np.zeros((n_prob, 1))
        xb_arr = np.zeros((n_prob, max_k))
        pb_arr = np.zeros((n_prob, max_k))
        mb_arr = np.zeros((n_prob, max_k), dtype=bool)
        sb_arr = np.zeros((n_prob, max_k))
        nb_arr = np.zeros((n_prob, 1))
        for i in range(n_prob):
            ka, kb = len(x_a_list[i]), len(x_b_list[i])
            xa_arr[i, :ka], pa_arr[i, :ka], sa_arr[i, :ka], ma_arr[i, :ka], na_arr[i, 0] = (
                x_a_list[i], p_a_list[i], sgn_a_list[i], True, float(ka)
            )
            xb_arr[i, :kb], pb_arr[i, :kb], sb_arr[i, :kb], mb_arr[i, :kb], nb_arr[i, 0] = (
                x_b_list[i], p_b_list[i], sgn_b_list[i], True, float(kb)
            )
        sma_arr = np.array(s_mode_a)[:, None]
        spa_arr = np.array(spread_a)[:, None]
        y_arr = np.array(train_ys)

        def spow_np(arr: Any, a_val: float) -> Any:
            if a_val == 1.0:
                return np.clip(arr, -1e12, 1e12)
            ab = np.abs(arr)
            out = np.zeros_like(arr)
            nz = ab > 0.0
            if a_val == 0.0:
                out[~nz] = 1.0
                out[nz] = np.sign(arr[nz])
            elif a_val > 0.0:
                with np.errstate(over="ignore", invalid="ignore"):
                    pw = np.power(ab[nz], a_val)
                pw = np.where(np.isfinite(pw), pw, 1e12)
                out[nz] = np.sign(arr[nz]) * pw
            else:
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    pw = np.power(ab[nz], a_val)
                pw = np.where(np.isfinite(pw), pw, 1e12)
                out[nz] = np.sign(arr[nz]) * pw
            return np.clip(out, -1e12, 1e12)

        def loss_np(vec: list[float]) -> float:
            if any((not math.isfinite(v)) or abs(v) > 1e4 for v in vec):
                return 1.0
            pm = dict(zip(keys, vec))
            c_v = pm.get("c", 0.0)
            a_v = pm.get("a", 1.0)
            d_v = pm.get("d", 0.0)
            tau_v = pm.get("tau", 1.0 if abl_name == "abl_no_tau05" else 0.5)
            if abs(tau_v) < 1e-9:
                return 1.0
            if abl_name == "abl_no_scale":
                ua = spow_np(xa_arr, a_v)
                ub = spow_np(xb_arr, a_v)
            else:
                den = sma_arr if abl_name == "abl_no_ddl" else (sma_arr + d_v * spa_arr)
                valid_d = np.abs(den) >= 1e-9
                ra = np.where(valid_d, xa_arr / np.where(valid_d, den, 1.0), 0.0)
                rb = np.where(valid_d, xb_arr / np.where(valid_d, den, 1.0), 0.0)
                ua = spow_np(ra, 1.0 if abl_name == "abl_no_pow" else a_v)
                ub = spow_np(rb, 1.0 if abl_name == "abl_no_pow" else a_v)
            if abl_name != "abl_no_omax":
                ua = ua + c_v * sa_arr
                ub = ub + c_v * sb_arr
            wa = pa_arr if abl_name == "abl_no_beast" else (pa_arr + c_v / na_arr)
            wb = pb_arr if abl_name == "abl_no_beast" else (pb_arr + c_v / nb_arr)
            va = np.sum(np.where(ma_arr, wa * ua, 0.0), axis=1)
            vb = np.sum(np.where(mb_arr, wb * ub, 0.0), axis=1)
            z = np.clip((vb - va) / tau_v, -50.0, 50.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            return float(np.mean((pred - y_arr) ** 2))

        return loss_np
    except ImportError:
        pass

    def loss_py(vec: list[float]) -> float:
        if any((not math.isfinite(v)) or abs(v) > 1e4 for v in vec):
            return 1.0
        m = next(item[1] for item in SECTION15_ABLATIONS if item[1]["ad"] == abl_name)
        m_try = copy.deepcopy(m)
        m_try["parametreler"] = dict(zip(keys, vec))
        ev = ExprEval(m_try)
        return sum((ev.eval_item(pr) - y) ** 2 for pr, y in zip(train_probs, train_ys)) / n_prob

    return loss_py


def refit_ablation_model(
    template: dict[str, Any],
    init_params: dict[str, float],
    train_probs: list[dict[str, Any]],
    train_ys: list[float],
    restarts: int = 3,
    seed: int = 42,
) -> dict[str, float]:
    keys = list(init_params.keys())
    x0 = [float(init_params[k]) for k in keys]
    loss_fn = _build_fast_ablation_loss(template["ad"], keys, train_probs, train_ys)
    rng = random.Random(seed)
    starts = [x0] + [[v * rng.uniform(0.7, 1.3) for v in x0] for _ in range(restarts)]
    best_x, best_f = list(x0), loss_fn(x0)
    for st in starts:
        rx, rf = nelder_mead_stdlib(loss_fn, st, maxiter=1500, xatol=1e-5, fatol=1e-7)
        if rf < best_f:
            best_x, best_f = rx, rf
    return {k: round(float(v), 6) for k, v in zip(keys, best_x)}


def _cpc18_lotshape_a_map(csv_path: str) -> dict[int, float]:
    import csv as _csv
    from cpc18_transfer.evaluate_cpc18_transfer import SHAPES

    out: dict[int, float] = {}
    if not os.path.exists(csv_path):
        return out
    with open(csv_path, encoding="utf-8", newline="") as fh:
        for r in _csv.DictReader(fh):
            out[int(r["GameID"])] = float(SHAPES[str(r["LotShapeA"]).strip()])
    return out


def menu_to_prob(m: dict[str, Any], lot_shape_a: float = 0.0) -> dict[str, Any]:
    feat = dict(m["base_feat"])
    feat.setdefault("LotShapeA", float(lot_shape_a))
    feat.setdefault("LotNumA", float(m.get("LotNumA", 1.0)))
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
        lot_shape_a = float(ft.get("LotShapeA", 0.0))
        lot_num_a = float(ft.get("LotNumA", 1.0))
        lot_shape_b = float(ft.get("LotShapeB", 0.0))
        lot_num_b = float(ft.get("LotNumB", 1.0))
        ft["LotShapeA"], ft["LotShapeB"] = lot_shape_b, lot_shape_a
        ft["LotNumA"], ft["LotNumB"] = lot_num_b, lot_num_a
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


def run_ablation_verification(
    train_probs: list[dict[str, Any]],
    train_ys: list[float],
    refit: bool = False,
    quiet: bool = False,
) -> list[dict[str, Any]]:
    mode_label = "LIVE NELDER-MEAD REFIT (3 restarts, seed=42)" if refit else "FROZEN REFITTED PARAMS"
    if not quiet:
        print(f"\n=== SECTION 15.3 6-STEP ABLATION (N={len(train_ys)}) [{mode_label}] ===")
        print(f"{'Removed Component':48s} | {'Train MSE':>9s} | {'Delta MSE':>10s} | Params")
        print("-" * 106)
    rows: list[dict[str, Any]] = []
    base_mse: float | None = None
    for label, tmpl, init_p, exp_mse, exp_delta in SECTION15_ABLATIONS:
        m_eval = copy.deepcopy(tmpl)
        if refit:
            m_eval["parametreler"] = refit_ablation_model(tmpl, init_p, train_probs, train_ys, restarts=3, seed=42)
        loss_fn = _build_fast_ablation_loss(m_eval["ad"], list(m_eval["parametreler"].keys()), train_probs, train_ys)
        mse_val = loss_fn([float(m_eval["parametreler"][k]) for k in m_eval["parametreler"]])
        if base_mse is None:
            base_mse = mse_val
        delta_val = mse_val - base_mse
        tol = 5e-6 if refit else 1e-6
        check(abs(mse_val - exp_mse) < tol, f"Ablation MSE mismatch for {label}: {mse_val:.6f} vs {exp_mse:.6f}")
        check(abs(delta_val - exp_delta) < tol, f"Ablation Delta mismatch for {label}: {delta_val:.6f} vs {exp_delta:.6f}")
        if not quiet:
            print(f"{label:48s} | {mse_val:9.6f} | {delta_val:+10.6f} | {m_eval['parametreler']}")
        rows.append(
            {
                "removed_component": label,
                "train_mse": mse_val,
                "delta_mse": delta_val,
                "parametreler": dict(m_eval["parametreler"]),
            }
        )
    return rows


def run_verification(
    root: str = REPO_ROOT,
    train_csv: str | None = None,
    refit_ablation: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    check(not (refit_ablation and not train_csv), "--refit-ablation requires --train-csv <path>")
    models = load_section15_models(root)
    csv_path = os.path.join(root, "cpc18_transfer", "cpc18_menus_20261218.csv")
    cal_menus = load_cpc18_menus(csv_path, "cal_845873", amb=0)
    tst_menus = load_cpc18_menus(csv_path, "test_2571510", amb=0)
    check(len(cal_menus) == 180, f"Expected 180 CPC18 Calib menus, got {len(cal_menus)}")
    check(len(tst_menus) == 48, f"Expected 48 CPC18 Test menus, got {len(tst_menus)}")

    shape_a_by_gid = _cpc18_lotshape_a_map(csv_path)
    all_cpc_probs = [menu_to_prob(m, shape_a_by_gid.get(int(m["GameID"]), 0.0)) for m in cal_menus] + [
        menu_to_prob(m, shape_a_by_gid.get(int(m["GameID"]), 0.0)) for m in tst_menus
    ]
    train_probs: list[dict[str, Any]] | None = None
    train_ys: list[float] | None = None
    if train_csv:
        train_probs, train_ys = load_egitim_problems(train_csv)
        check(len(train_ys) == 6882, f"Expected N=6882 training problems, got {len(train_ys)}")

    results: dict[str, Any] = {"models": {}, "bootstrap_test48": {}}
    if not quiet:
        if train_probs is not None:
            print(
                f"{'Model':36s} | {'Train_6882':>10s} | {'Cal180_2to5':>11s} | {'Cal_2pCV':>8s} | "
                f"{'Tst48_2to5':>10s} | {'Tst_2pCV':>8s} | {'Swap_Tr':>7s} | {'Swap_CPC':>9s}"
            )
            print("-" * 121)
        else:
            print(f"{'Model':36s} | {'Cal180_2to5':>11s} | {'Cal_2pCV':>8s} | {'Tst48_2to5':>10s} | {'Tst_2pCV':>8s} | {'Swap_CPC':>9s}")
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
            if train_probs is not None:
                print(
                    f"{name:36s} | {entry['train_mse']:10.6f} | {rc['mse_fb']:11.6f} | {rc['cv2p_fb']:8.6f} | "
                    f"{rt['mse_fb']:10.6f} | {rt['cv2p_fb']:8.6f} | {entry['swap_max_train']:7.4f} | {swap_cpc:9.2e}"
                )
            else:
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

    if train_probs is not None and train_ys is not None:
        check(results["models"]["sym_maxmode_36d_2p"]["swap_max_train"] < 1e-12, "sym_maxmode_36d_2p failed train A/B symmetry")
        for name, exp_tr in EXPECTED_TRAIN_MSE_6882.items():
            check(
                abs(results["models"][name]["train_mse"] - exp_tr) < 1e-6,
                f"{name} train MSE mismatch: {results['models'][name]['train_mse']:.6f} vs {exp_tr:.6f}",
            )
        results["ablation_6882"] = run_ablation_verification(train_probs, train_ys, refit=refit_ablation, quiet=quiet)

    for v in results["models"].values():
        v.pop("_err_tst", None)

    if not quiet:
        print("SECTION 15 CHECK PASSED: CPC18 zero-shot/2p-5CV, 2000-resample paired bootstrap, and A/B symmetry verified.")
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Verify README Section 15 short-formula Pareto & A/B symmetry models.")
    ap.add_argument("--train-csv", default=None, help="Optional path to choices13k training split CSV (N=6882).")
    ap.add_argument(
        "--refit-ablation",
        action="store_true",
        help="Re-run live Nelder-Mead refit (3 restarts, seed=42) for the 6-step ablation table (requires --train-csv).",
    )
    ap.add_argument("--json-out", default=None, help="Optional path to write verification summary JSON.")
    ap.add_argument("--quiet", action="store_true", help="Suppress table output.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.refit_ablation and not args.train_csv:
        ap.error("--refit-ablation requires --train-csv <path>")
    res = run_verification(REPO_ROOT, train_csv=args.train_csv, refit_ablation=args.refit_ablation, quiet=args.quiet)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
