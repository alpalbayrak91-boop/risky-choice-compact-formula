"""Robustness checks for the 8- and 12-parameter formulas (multi-start fits, other formulas, component removal).

Sub-commands
  run        run a shard of the work list (used by .github/workflows/robustness.yml; one JSON line per fit)
  aggregate  combine shard files into results_robustness.json
  check      compare the numpy versions of the candidate formulas with the training MSE reported with each submission
  smoke      one split, one start, a few formulas (quick local test)

Protocol: the same 50 random 90/10 splits as `fit_eval.py` / `reproduce_12p.py` (numpy default_rng(seed) permutation of
the 9,831 problems in public-file order; first 983 indices = test). Every fit uses the procedure of `reproduce_12p.py`:
up to two rounds of L-BFGS-B (finite-difference gradients, 1,200 function evaluations per round) from the given start,
a second round only if the first lowered the training MSE by more than 1e-13.
"""
import argparse, csv, glob, json, os, sys, time, zlib
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_eval as FE  # noqa: E402
import model as M8  # noqa: E402
import model12 as M12  # noqa: E402
import candidates as C  # noqa: E402

ROUNDS, MAXFUN = 2, 1200
N_SPLITS, N_TEST = 50, 983
N_RANDOM_STARTS = 10          # random starts per (model, split) in the multi-start task; start 0 = search values
SCALES = [0.3] * 5 + [0.6] * 5  # sd of log-multiplicative perturbation for random starts 1..10

# name -> (predict, parameter names, start values)
MODELS = {
    "p8": (M8.predict, M8.PARAM_NAMES, FE.PUBLISHED),
    "p12": (M12.predict, M12.PARAM_NAMES, M12.SEARCH_VALUES),
    "c1": (C.predict_c1, C.C1_NAMES, C.C1_START),
    "c2": (C.predict_c2, C.C2_NAMES, C.C2_START),
    "c3": (C.predict_c3, C.C3_NAMES, C.C3_START),
    "c4": (C.predict_c4, C.C4_NAMES, C.C4_START),
    "c5": (C.predict_c5, C.C5_NAMES, C.C5_START),
    "c6": (C.predict_c6, C.C6_NAMES, C.C6_START),
    "fsp12": (C.predict_fsp12, C.FSP12_NAMES, C.FSP12_START),
    "fsp11": (C.predict_fsp11, C.FSP11_NAMES, C.FSP11_START),
    "fsp9": (C.predict_fsp9, C.FSP9_NAMES, C.FSP9_START),
}
# Component removal for the 12-parameter formula: parameters fixed at a value ("fix") or tied to another one ("tie").
VARIANTS = {
    "v_weq0": {"fix": {"weq": 0.0}},                                   # no equal-weight term epsilon / n_X
    "v_kn0": {"fix": {"kn": 0.0}},                                     # no precision term kappa / n_X
    "v_weq0_kn0": {"fix": {"weq": 0.0, "kn": 0.0}},                    # neither 1 / n_X term
    "v_gl0": {"fix": {"gl": 0.0}},                                     # no N_B^gamma temperature
    "v_lotnum_free": {"fix": {"weq": 0.0, "kn": 0.0, "gl": 0.0}},      # no dependence on n_X or LotNum_B at all
    "v_bsc0": {"fix": {"bsc": 0.0}},                                   # no scale normalisation (S^0 = 1)
    "v_wwin0": {"fix": {"w_win": 0.0}},                                # no win term E
    "v_lam_eq_su": {"tie": {"lam": "su"}},                             # no loss/gain asymmetry of the utility scale
    "v_d2_eq_d": {"tie": {"d2": "d"}},                                 # same exponent on P(X >= x) and P(X > x)
    "v_c1_0": {"fix": {"c1": 0.0}},                                    # mixing weight q independent of p_A
    "v_ap1": {"fix": {"ap": 1.0}},                                     # linear utility
}
LOT_KEYS = ["xA", "pA", "xB", "pB", "mA", "mB", "PgeA", "PgtA", "PgeB", "PgtB", "xA_entries", "absdiff"]
ONE_KEYS = ["Ha", "pHa", "La", "LotNumA", "LotNumB", "shapeB", "lotA", "W", "G"]


def subset(v, idx):
    return {k: v[k][idx] for k in LOT_KEYS + ONE_KEYS}


def load_data(cache):
    os.makedirs(cache, exist_ok=True)
    v, y = FE.load_c13k(cache)
    assert len(y) == 9831, len(y)
    return v, y


def split(seed, n):
    perm = np.random.default_rng(seed).permutation(n)
    return perm[N_TEST:], perm[:N_TEST]  # train, test


def spec(name):
    """-> predict(v, th_free), free parameter names, start dict (full), full-parameter builder."""
    base = VARIANTS[name]["fix"] if name in VARIANTS and "fix" in VARIANTS[name] else {}
    tie = VARIANTS[name].get("tie", {}) if name in VARIANTS else {}
    mname = "p12" if name in VARIANTS else name
    predict, names, start = MODELS[mname]
    free = [k for k in names if k not in base and k not in tie]
    start = dict(start); start.update(base)

    def full(th):
        t = dict(th); t.update(base)
        for a, b in tie.items():
            t[a] = t[b]
        return t
    return predict, free, start, full


def random_start(model, free, start, seed, k):
    """k = 0: the start itself; k >= 1: multiplicative log-normal perturbation, sd SCALES[k-1]."""
    th = dict(start)
    if k:
        r = np.random.default_rng([seed, zlib.crc32(model.encode()) & 0x7FFFFFFF, k])
        for key in free:
            th[key] = start[key] * float(np.exp(SCALES[k - 1] * r.standard_normal()))
    return th


def fit_one(model, seed, k, v, y):
    predict, free, start, full = spec(model)
    tr, te = split(seed, len(y))
    vtr, vte = subset(v, tr), subset(v, te)
    th0 = random_start(model, free, start, seed, k)

    def loss(vec):
        with np.errstate(all="ignore"):
            p = predict(vtr, full(dict(zip(free, vec))))
        return float(np.mean((p - y[tr]) ** 2)) if np.all(np.isfinite(p)) else 1.0

    t0 = time.time()
    x = np.array([th0[a] for a in free], float)
    f, nfev, rounds = loss(x), 1, 0
    for _ in range(ROUNDS):
        r = minimize(loss, x, method="L-BFGS-B", options={"maxfun": MAXFUN, "maxiter": 10 ** 6, "ftol": 1e-12, "gtol": 1e-9})
        nfev += int(r.nfev); rounds += 1
        if r.fun < f - 1e-13:
            x, f = r.x, float(r.fun)
        else:
            break
    th = full(dict(zip(free, map(float, x))))
    with np.errstate(all="ignore"):
        pte = predict(vte, th)
    e = (pte - y[te]) ** 2
    lot = vte["LotNumB"] > 1
    return {"model": model, "seed": seed, "start": k, "n_free": len(free), "train_mse": f, "test_mse": float(e.mean()),
            "test_mse_lot": float(e[lot].mean()), "test_mse_nolot": float(e[~lot].mean()), "n_test_lot": int(lot.sum()),
            "params": {a: float(th[a]) for a in free}, "nfev": nfev, "rounds": rounds, "secs": round(time.time() - t0, 1)}


def work_list(tasks):
    """Deterministic list of (model, seed, start); ordered by seed so partial runs give complete splits."""
    out = []
    for seed in range(N_SPLITS):
        if "T1" in tasks:
            out += [(m, seed, k) for m in ("p12", "p8") for k in range(N_RANDOM_STARTS + 1)]
        if "T2" in tasks:
            out += [(m, seed, 0) for m in ("c1", "c2", "c3")]
        if "T4" in tasks:
            out += [(m, seed, 0) for m in ("c4", "c5", "c6")]
        if "T3" in tasks:
            out += [(m, seed, k) for m in VARIANTS for k in (0, 1)]
        if "T5" in tasks:
            out += [(m, seed, 0) for m in ("fsp12", "fsp11", "fsp9")]
    return out


_G = {}


def _init(cache):
    _G["v"], _G["y"] = load_data(cache)


def _job(args):
    unit, deadline = args
    if time.time() > deadline:
        return None
    return fit_one(*unit, _G["v"], _G["y"])


def cmd_run(a):
    import multiprocessing as mp
    units = [u for i, u in enumerate(work_list(a.tasks.split(","))) if i % a.nshards == a.shard]
    deadline = time.time() + 60 * a.budget_min
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = 0
    with mp.Pool(a.procs, initializer=_init, initargs=(a.cache,)) as pool, open(a.out, "w") as fh:
        for rec in pool.imap_unordered(_job, [(u, deadline) for u in units]):
            if rec is None:
                continue
            fh.write(json.dumps(rec) + "\n"); fh.flush(); done += 1
    print(f"shard {a.shard}/{a.nshards}: {done} of {len(units)} fits done", flush=True)


def cmd_smoke(a):
    v, y = load_data(a.cache)
    for m in a.models.split(","):
        r = fit_one(m, 0, 0, v, y)
        print(m, r["train_mse"], r["test_mse"], r["nfev"], r["secs"], "s", flush=True)


def ids_and_hidden(cache):
    """Raw row ids (0-based data-row index in c13k_selections.csv) of the 9,831 problems, and the leaderboard's
    train/hidden split (seed 20261128, 70 % / 30 %; same recipe as the search's `bol`)."""
    raw = open(os.path.join(cache, "c13k_selections.csv"), encoding="utf-8", newline="")
    ids = [i for i, r in enumerate(csv.DictReader(raw)) if r["Feedback"] == "True" and r["Amb"] == "False"]
    perm = np.random.default_rng(20261128).permutation(len(ids))
    k = int(round(0.70 * len(ids)))
    return np.array(ids), np.sort(perm[:k]), np.sort(perm[k:])


def cmd_check(a):
    v, y = load_data(a.cache)
    ids, tr, hid = ids_and_hidden(a.cache)
    reported = {"c1": 0.0090866, "c2": 0.009212, "c3": 0.009341, "c4": 0.009853, "c5": 0.010279, "c6": 0.010228,
                "fsp12": 0.009063, "fsp11": 0.009084, "fsp9": 0.009120,
                "p8": None, "p12": None}
    out = {"n_train_leaderboard": len(tr), "n_hidden_leaderboard": len(hid), "models": {}}
    for m, (predict, names, start) in MODELS.items():
        p = predict(v, dict(start))
        out["models"][m] = {"train_mse_recomputed": float(np.mean((p[tr] - y[tr]) ** 2)),
                            "train_mse_reported_with_submission": reported[m],
                            "hidden_mse_recomputed": float(np.mean((p[hid] - y[hid]) ** 2)),
                            "all_9831_mse": float(np.mean((p - y) ** 2))}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--tasks", default="T1,T2,T3,T4"); r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1); r.add_argument("--budget-min", type=float, default=26)
    r.add_argument("--procs", type=int, default=2); r.add_argument("--cache", default="cache"); r.add_argument("--out", required=True)
    s = sp.add_parser("smoke"); s.add_argument("--models", default="p12"); s.add_argument("--cache", default="cache")
    c = sp.add_parser("check"); c.add_argument("--cache", default="cache"); c.add_argument("--out", default="")
    ag = sp.add_parser("aggregate"); ag.add_argument("--in-dir", required=True); ag.add_argument("--out", default="results_robustness.json")
    ag.add_argument("--log", default="results/choices13k_50splits_8p_vs_12p.jsonl"); ag.add_argument("--check", default="results/check_candidates.json")
    a = ap.parse_args()
    if a.cmd == "aggregate":
        import aggregate_robustness as AG
        AG.main(a)
    else:
        {"run": cmd_run, "smoke": cmd_smoke, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
