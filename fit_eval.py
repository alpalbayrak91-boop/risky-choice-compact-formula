"""Re-fit and evaluate the model.

Downloads the data at run time (nothing is stored in this repository):
  - choices13k (Peterson et al., 2021): github.com/jcpeterson/choices13k, file c13k_selections.csv
  - CPC18 calibration raw data (Plonsky, Erev & Ert, 2017; CC-BY-4.0): zenodo.org/record/845873 (only with --cpc18)

Usage:
  python fit_eval.py --splits 50              # 50 random 90/10 splits of the 9,831 problems, re-fit on each
  python fit_eval.py --splits 0 --cpc18       # fit on all 9,831 problems, freeze, evaluate on CPC18 risk menus
Requires numpy, scipy (and pandas for --cpc18).
"""
import argparse, csv, io, json, os, sys, urllib.request
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402

C13K_URL = "https://raw.githubusercontent.com/jcpeterson/choices13k/main/c13k_selections.csv"
CPC18_URL = "https://zenodo.org/api/records/845873/files/All%20estimation%20raw%20data.csv/content"
PUBLISHED = {"g": 0.6584864446218511, "d": 0.7921010366410883, "a": 0.7684843845294657, "bsc": 0.9054999379896341,
             "w_rdu": 2.5255804668176625, "w_win": 0.5559475217081705, "tau_s": 4.334568235872028,
             "w_lot": 0.12963839740711164}


def fetch(url, cache):
    if cache and os.path.exists(cache):
        return open(cache, "rb").read()
    data = urllib.request.urlopen(url, timeout=120).read()
    if cache:
        open(cache, "wb").write(data)
    return data


def load_c13k(cache_dir):
    raw = fetch(C13K_URL, cache_dir and os.path.join(cache_dir, "c13k_selections.csv")).decode()
    rows = [r for r in csv.DictReader(io.StringIO(raw)) if r["Feedback"] == "True" and r["Amb"] == "False"]
    probs = [{"Ha": float(r["Ha"]), "pHa": float(r["pHa"]), "La": float(r["La"]), "LotShapeA": "-", "LotNumA": 1,
              "Hb": float(r["Hb"]), "pHb": float(r["pHb"]), "Lb": float(r["Lb"]), "LotShapeB": int(r["LotShapeB"]),
              "LotNumB": int(r["LotNumB"])} for r in rows]
    return M.build_arrays(probs), np.array([float(r["bRate"]) for r in rows])


def fit(v, y, idx, starts, ablation=None, maxfun=3000):
    drop = {"a": ["bsc"], "b": ["w_win"], "c": ["tau_s"], "d": ["w_lot"], "e": ["g", "d"]}.get(ablation, [])
    names = [k for k in M.PARAM_NAMES if k not in drop]
    best = None
    for th0 in starts:
        def loss(vec, th0=th0):
            th = dict(th0); th.update(zip(names, vec))
            with np.errstate(all="ignore"):
                p = M.predict(v, th, ablation)[idx]
            return float(np.mean((p - y[idx]) ** 2)) if np.all(np.isfinite(p)) else 1.0
        r = minimize(loss, [th0[k] for k in names], method="L-BFGS-B",
                     options={"maxfun": maxfun, "maxiter": 10 ** 6, "ftol": 1e-15, "gtol": 1e-10})
        if best is None or r.fun < best[0]:
            best = (r.fun, r.x, th0, loss)
    r2 = minimize(best[3], best[1], method="Nelder-Mead", options={"maxfev": 2000, "xatol": 1e-8, "fatol": 1e-14})
    x = r2.x if r2.fun < best[0] else best[1]
    th = dict(best[2]); th.update(zip(names, map(float, x)))
    return th


def perturbed(seed, scale=0.3):
    r = np.random.default_rng(seed)
    return {k: v * float(np.exp(scale * r.standard_normal())) for k, v in PUBLISHED.items()}


def cpc18_menus(cache_dir):
    import pandas as pd
    raw = fetch(CPC18_URL, cache_dir and os.path.join(cache_dir, "cpc18_raw.csv"))
    d = pd.read_csv(io.BytesIO(raw), low_memory=False)
    d = d[d.Amb == 0]  # risk problems only (no ambiguity)
    keys = ["Ha", "pHa", "La", "LotShapeA", "LotNumA", "Hb", "pHb", "Lb", "LotShapeB", "LotNumB", "Corr"]
    d = d.assign(menu=d[keys].astype(str).agg("|".join, axis=1))
    menus = d.drop_duplicates("menu")[keys + ["menu"]].reset_index(drop=True)
    targets = {name: d[sel].groupby("menu").B.mean().loc[menus.menu].to_numpy()
               for name, sel in (("blocks2to5_feedback", d.block >= 2), ("blocks1to5_all", d.block >= 1))}
    return menus.to_dict("records"), targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=50)
    ap.add_argument("--ablation", default=None, choices=[None, "a", "b", "c", "d", "e"])
    ap.add_argument("--cpc18", action="store_true")
    ap.add_argument("--cache", default="", help="optional directory for downloaded files")
    a = ap.parse_args()
    v, y = load_c13k(a.cache)
    assert len(y) == 9831, len(y)
    out = {"n_problems": len(y)}
    if a.splits:
        nt = 983
        test_mse = []
        for seed in range(a.splits):
            perm = np.random.default_rng(seed).permutation(len(y))
            te, tr = perm[:nt], perm[nt:]
            starts = [dict(PUBLISHED), perturbed(1000 + seed), perturbed(2000 + seed)]
            if a.ablation == "a":
                starts = [dict(PUBLISHED), dict(starts[1], w_rdu=0.1), dict(starts[2], w_rdu=0.01)]
            th = fit(v, y, tr, starts, a.ablation)
            test_mse.append(float(np.mean((M.predict(v, th, a.ablation)[te] - y[te]) ** 2)))
            print(seed, test_mse[-1], flush=True)
        s = np.array(test_mse)
        out["splits"] = {"ablation": a.ablation, "mean_test_mse": float(s.mean()),
                         "se": float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else None, "per_split": test_mse}
    if a.cpc18:
        allidx = np.arange(len(y))
        starts = [dict(PUBLISHED)] + [perturbed(3000 + j) for j in range(4)]
        th = fit(v, y, allidx, starts)
        menus, targets = cpc18_menus(a.cache)
        p = M.predict(M.build_arrays(menus), th)
        out["cpc18"] = {"n_menus": len(menus), "params_fit_on_9831": th,
                        "menu_mse": {k: float(np.mean((p - t) ** 2)) for k, t in targets.items()}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
