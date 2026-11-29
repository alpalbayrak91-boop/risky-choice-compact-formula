"""One-command reproduction of the second-formula (12 parameters) measurements.

    python reproduce_12p.py                       # 50 splits x 2 models + CPC18 transfer; writes results_12p_rerun.json
    python reproduce_12p.py --splits 3            # quick check (first 3 splits)
    python reproduce_12p.py --splits 0            # CPC18 transfer only
    python reproduce_12p.py --from-log results/choices13k_50splits_8p_vs_12p.jsonl   # summarise the stored per-split log only

Downloads choices13k and the CPC18 calibration data at run time (nothing is stored in this repository); use
--cache DIR to keep the downloads (the files are git-ignored: *.csv).

Protocol (the one used for the stored log): the same 50 random 90/10 splits as `fit_eval.py` (numpy default_rng(seed)
permutation of the 9,831 problems in public-file order, first 983 indices = test). On each split every parameter of a
model is fitted on the 90 % part by least squares on `bRate`, from ONE start (the model's search values): up to
`ROUNDS` rounds of L-BFGS-B (finite-difference gradients, `MAXFUN` function evaluations per round); a further round is
run only if the previous one lowered the training MSE by more than 1e-13. There is no multi-start and no
Nelder-Mead polish here (unlike `fit_eval.py`), and fits that hit the evaluation cap are not flagged as converged.
Both models use the same procedure, so the paired difference compares like with like.
"""
import argparse, json, os, sys, time
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_eval as FE  # noqa: E402  (data loading, CPC18 menus, 8-parameter search values)
import model as M8  # noqa: E402
import model12 as M12  # noqa: E402

ROUNDS, MAXFUN = 2, 1200          # per split
ROUNDS_ALL, MAXFUN_ALL = 3, 1500  # fit on all 9,831 problems (CPC18 transfer)
MODELS = {
    "p8": (M8.predict, M8.PARAM_NAMES, FE.PUBLISHED),
    "p12": (M12.predict, M12.PARAM_NAMES, M12.SEARCH_VALUES),
}


def fit(name, v, y, idx, rounds, maxfun):
    predict, names, start = MODELS[name]
    th0 = dict(start)

    def loss(vec):
        with np.errstate(all="ignore"):
            p = predict(v, dict(zip(names, vec)))[idx]
        return float(np.mean((p - y[idx]) ** 2)) if np.all(np.isfinite(p)) else 1.0

    x = np.array([th0[k] for k in names], float)
    f = loss(x)
    for _ in range(rounds):
        r = minimize(loss, x, method="L-BFGS-B",
                     options={"maxfun": maxfun, "maxiter": 10 ** 6, "ftol": 1e-12, "gtol": 1e-9})
        if r.fun < f - 1e-13:
            x, f = r.x, r.fun
        else:
            break
    return dict(zip(names, map(float, x))), f


def summarise(recs):
    """recs: list of {'model','seed','test_mse','train_mse'}. Returns per-model means and the paired difference."""
    by = {}
    for r in recs:
        by.setdefault(r["model"], {})[r["seed"]] = r
    out = {}
    for k, d in by.items():
        t = np.array([d[s]["test_mse"] for s in sorted(d)])
        tr = np.array([d[s]["train_mse"] for s in sorted(d)])
        out[k] = {"n_splits": len(t), "mean_test_mse": float(t.mean()), "se": float(t.std(ddof=1) / np.sqrt(len(t))),
                  "mean_train_mse": float(tr.mean()), "min": float(t.min()), "max": float(t.max())}
    if "p8" in by and "p12" in by:
        s = sorted(set(by["p8"]) & set(by["p12"]))
        d = np.array([by["p8"][i]["test_mse"] - by["p12"][i]["test_mse"] for i in s])
        out["paired_p8_minus_p12"] = {"n_splits": len(s), "mean": float(d.mean()),
                                      "se": float(d.std(ddof=1) / np.sqrt(len(d))),
                                      "p12_better_in": int((d > 0).sum()), "median": float(np.median(d))}
    return out


def cpc18(v, y, cache):
    menus, targets = FE.cpc18_menus(cache)
    vc = M8.build_arrays(menus)
    lot_a = np.array([int(m["LotNumA"]) > 1 for m in menus])
    t1, t2 = targets["blocks2to5_feedback"], targets["blocks1to5_all"]
    allidx = np.arange(len(y))
    res = {"n_menus": len(menus), "n_menus_A_lottery": int(lot_a.sum())}
    preds = {}
    for name in MODELS:
        th, f = fit(name, v, y, allidx, ROUNDS_ALL, MAXFUN_ALL)
        p = MODELS[name][0](vc, th)
        preds[name] = p
        mse = lambda sel, t: float(np.mean((p[sel] - t[sel]) ** 2))  # noqa: E731
        every, plain = np.ones(len(menus), bool), ~lot_a
        res[name] = {"train_mse_9831": f, "params_fit_on_9831": th,
                     "menu_mse_blocks2to5_all180": mse(every, t1), "menu_mse_blocks1to5_all180": mse(every, t2),
                     "menu_mse_blocks2to5_165_A_not_lottery": mse(plain, t1),
                     "menu_mse_blocks1to5_165_A_not_lottery": mse(plain, t2),
                     "menu_mse_blocks2to5_15_A_lottery": mse(lot_a, t1)}
    # Paired bootstrap over menus (new computation, seed 0, 4,000 resamples): mean of [8-parameter squared error
    # minus 12-parameter squared error] per menu, blocks 2-5 target. Positive = 12-parameter formula is closer.
    d = (preds["p8"] - t1) ** 2 - (preds["p12"] - t1) ** 2
    rng = np.random.default_rng(0)
    for label, sel in (("all180", np.ones(len(menus), bool)), ("165_A_not_lottery", ~lot_a)):
        dd = d[sel]
        bs = np.array([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(4000)])
        res["paired_bootstrap_p8_minus_p12_blocks2to5_" + label] = {
            "mean": float(dd.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "menus_p12_closer": int((dd > 0).sum()), "n_menus": int(len(dd))}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=50)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--skip-cpc18", action="store_true")
    ap.add_argument("--from-log", default="", help="only summarise a stored per-split jsonl log")
    ap.add_argument("--out", default="results_12p_rerun.json")
    a = ap.parse_args()
    if a.from_log:
        recs = [json.loads(l) for l in open(a.from_log) if l.strip()]
        print(json.dumps(summarise(recs), indent=1))
        return
    os.makedirs(a.cache, exist_ok=True)
    v, y = FE.load_c13k(a.cache)
    assert len(y) == 9831, len(y)
    recs, out = [], {}
    for seed in range(a.splits):
        perm = np.random.default_rng(seed).permutation(len(y))
        te, tr = perm[:983], perm[983:]
        for name in MODELS:
            t0 = time.time()
            th, f = fit(name, v, y, tr, ROUNDS, MAXFUN)
            p = MODELS[name][0](v, th)
            rec = {"model": name, "seed": seed, "train_mse": float(f),
                   "test_mse": float(np.mean((p[te] - y[te]) ** 2)), "params": th}
            recs.append(rec)
            print(name, seed, rec["train_mse"], rec["test_mse"], round(time.time() - t0, 1), "s", flush=True)
    if recs:
        out["splits"] = summarise(recs)
        out["per_split"] = recs
    if not a.skip_cpc18:
        out["cpc18"] = cpc18(v, y, a.cache)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in out if k != "per_split"}, indent=1))


if __name__ == "__main__":
    main()
