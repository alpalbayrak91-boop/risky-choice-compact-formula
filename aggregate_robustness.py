"""Combine the per-fit JSON lines written by `robustness.py run` into results_robustness.json (and a figure)."""
import glob, json, os
import numpy as np

N_PARAMS = {"p8": 8, "p12": 12, "c1": 10, "c2": 11, "c3": 10, "c4": 3, "c5": 2, "c6": 5}
LABELS = {"p8": "8-parameter formula (Section 2)", "p12": "12-parameter formula (Section 11)",
          "c1": "leaderboard #1: 10 parameters", "c2": "leaderboard: 11 parameters (u2exp lineage)",
          "c3": "leaderboard: 10 parameters (win term on option A side)", "c4": "leaderboard: 3 parameters",
          "c5": "leaderboard: 2 parameters", "c6": "leaderboard: 5 parameters"}


def ms(x):
    x = np.asarray(x, float)
    return {"n": int(len(x)), "mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None}


def paired(a, b):
    """a, b: dict seed -> value. Difference a - b over common seeds."""
    s = sorted(set(a) & set(b))
    if not s:
        return None
    d = np.array([a[i] - b[i] for i in s])
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None
    # Nadeau-Bengio corrected resampled t-test: variance factor (1/k + n_test/n_train) instead of 1/k
    se_nb = float(d.std(ddof=1) * np.sqrt(1.0 / len(d) + 983.0 / 8848.0)) if len(d) > 1 else None
    return {"n_splits": len(s), "mean_diff": float(d.mean()), "se": se,
            "t": float(d.mean() / se) if se else None,
            "se_nadeau_bengio": se_nb, "t_nadeau_bengio": float(d.mean() / se_nb) if se_nb else None, "a_lower_in": int((d < 0).sum()), "median_diff": float(np.median(d))}


def load(in_dir):
    recs = []
    for f in sorted(glob.glob(os.path.join(in_dir, "**", "*.jsonl"), recursive=True)):
        recs += [json.loads(l) for l in open(f) if l.strip()]
    return recs


def best_by_train(rs):
    return min(rs, key=lambda r: r["train_mse"])


def main(a):
    recs = load(a.in_dir)
    log = [json.loads(l) for l in open(a.log) if l.strip()]
    by = {}  # (model, seed) -> {start: rec}
    for r in recs:
        by.setdefault((r["model"], r["seed"]), {})[r["start"]] = r
    models = sorted({k[0] for k in by})
    out = {"n_fit_records": len(recs), "coverage": {}}
    for m in models:
        seeds = [s for (mm, s) in by if mm == m]
        out["coverage"][m] = {"n_splits_with_any_start": len(seeds),
                              "starts_per_split_min": min(len(by[(m, s)]) for s in seeds),
                              "starts_per_split_max": max(len(by[(m, s)]) for s in seeds)}

    def series(m, pick, field="test_mse", seeds=None):
        d = {}
        for (mm, s), st in by.items():
            if mm == m and (seeds is None or s in seeds):
                r = pick(st)
                if r is not None:
                    d[s] = r[field]
        return d

    start0 = lambda st: st.get(0)  # noqa: E731
    best_all = lambda st: best_by_train(list(st.values()))  # noqa: E731
    best_rand = lambda st: best_by_train([r for k, r in st.items() if k > 0]) if any(k > 0 for k in st) else None  # noqa: E731
    logged = {m: {r["seed"]: r["test_mse"] for r in log if r["model"] == m} for m in ("p8", "p12")}

    # ---- T1 ----
    t1 = {}
    for m in ("p8", "p12"):
        if (m, 0) not in by:
            continue
        full = {s for (mm, s), st in by.items() if mm == m and len(st) >= 11}
        res = {"n_splits_all_11_starts": len(full), "logged_single_start_in_repo": ms(list(logged[m].values())),
               "start0_search_values": ms(list(series(m, start0).values())),
               "paired_start0_minus_logged": paired(series(m, start0), logged[m]),
               "best_of_all_starts_by_train_mse": ms(list(series(m, best_all).values())),
               "paired_best_of_all_minus_logged": paired(series(m, best_all), logged[m]),
               "paired_best_of_all_minus_start0": paired(series(m, best_all), series(m, start0)),
               "best_of_random_starts_only": ms(list(series(m, best_rand).values()))}
        single = [r["test_mse"] for (mm, s), st in by.items() if mm == m for k, r in st.items() if k > 0]
        res["single_random_start_test_mse"] = ms(single)
        res["single_random_start_test_mse"]["max"] = float(np.max(single)) if single else None
        # reaching the best training loss
        for tol in (1e-9, 1e-7, 1e-5):
            frac, all_agree = [], 0
            for s in full:
                tr = np.array([r["train_mse"] for r in by[(m, s)].values()])
                ok = tr <= tr.min() + tol
                frac.append(ok.mean()); all_agree += int(ok.all())
            res[f"starts_within_{tol:g}_of_best_train"] = {"mean_fraction": float(np.mean(frac)) if frac else None,
                                                           "splits_where_all_starts_agree": all_agree, "n_splits": len(full)}
        tr_gap = [max(r["train_mse"] for r in by[(m, s)].values()) - min(r["train_mse"] for r in by[(m, s)].values()) for s in full]
        res["train_mse_spread_max_minus_min_per_split"] = {"median": float(np.median(tr_gap)) if tr_gap else None,
                                                           "max": float(np.max(tr_gap)) if tr_gap else None}
        # how single fits relate to the best of the 11 starts: start 0 versus best, and what the non-optimal starts look like
        ex0, nonopt_ex, nonopt_cap, nonopt_n, opt_cap, opt_n = [], [], 0, 0, 0, 0
        for s in full:
            st = by[(m, s)]
            best = min(r["train_mse"] for r in st.values())
            ex0.append(st[0]["train_mse"] - best)
            for r in st.values():
                capped = r["nfev"] >= 2300
                if r["train_mse"] <= best + 1e-9:
                    opt_n += 1; opt_cap += int(capped)
                else:
                    nonopt_n += 1; nonopt_cap += int(capped); nonopt_ex.append(r["train_mse"] - best)
        res["start0_train_mse_excess_over_best_of_11"] = {"quantiles_0_25_50_75_100": [float(q) for q in np.quantile(ex0, [0, .25, .5, .75, 1])] if ex0 else None,
                                                          "splits_where_start0_is_within_1e-9_of_best": int(sum(e <= 1e-9 for e in ex0))}
        res["non_optimal_starts"] = {"count": nonopt_n, "share_that_used_at_least_2300_evaluations": (nonopt_cap / nonopt_n) if nonopt_n else None,
                                     "train_mse_excess_quantiles_10_50_90_100": [float(q) for q in np.quantile(nonopt_ex, [.1, .5, .9, 1])] if nonopt_ex else None}
        res["optimal_starts"] = {"count": opt_n, "share_that_used_at_least_2300_evaluations": (opt_cap / opt_n) if opt_n else None}
        # parameter spread among the starts that reach the best training MSE (tolerance 1e-8)
        names = list(best_all(by[(m, next(iter(full)))]) ["params"]) if full else []
        spread = {}
        for p in names:
            rel, rng_, allrel = [], [], []
            for s in full:
                st = list(by[(m, s)].values())
                best = min(r["train_mse"] for r in st)
                vals = np.array([r["params"][p] for r in st if r["train_mse"] <= best + 1e-8])
                allv = np.array([r["params"][p] for r in st])
                if len(vals) > 1:
                    rng_.append(vals.max() - vals.min()); rel.append((vals.max() - vals.min()) / max(abs(vals.mean()), 1e-12))
                allrel.append((allv.max() - allv.min()) / max(abs(allv.mean()), 1e-12))
            bestp = np.array([best_all(by[(m, s)])["params"][p] for s in full])
            spread[p] = {"across_splits_mean": float(bestp.mean()), "across_splits_sd": float(bestp.std(ddof=1)) if len(bestp) > 1 else None,
                         "within_split_range_among_optimal_starts_median": float(np.median(rng_)) if rng_ else None,
                         "within_split_relative_range_among_optimal_starts_median": float(np.median(rel)) if rel else None,
                         "within_split_relative_range_among_optimal_starts_max": float(np.max(rel)) if rel else None,
                         "within_split_relative_range_all_starts_median": float(np.median(allrel)) if allrel else None}
        res["parameter_spread"] = spread
        t1[m] = res
    if "p8" in t1 and "p12" in t1:
        t1["paired_p8_minus_p12_best_of_all"] = paired(series("p8", best_all), series("p12", best_all))
        t1["paired_p8_minus_p12_start0"] = paired(series("p8", start0), series("p12", start0))
    out["T1_multistart"] = t1

    # ---- T2 ----
    chk = json.load(open(a.check)) if os.path.exists(a.check) else {"models": {}}
    base12 = series("p12", best_all) if ("p12", 0) in by else {}
    base12_0 = series("p12", start0) if ("p12", 0) in by else {}
    t2 = {}
    for m in ("c1", "c2", "c3"):
        if (m, 0) not in by:
            continue
        s0 = series(m, start0)
        e = {"n_params_free": N_PARAMS[m], "test_mse_50_splits": ms(list(s0.values())),
             "paired_minus_p12_start0": paired(s0, base12_0), "paired_minus_p12_best_of_all": paired(s0, base12),
             "paired_minus_p12_logged": paired(s0, logged["p12"]),
             "mean_train_mse": float(np.mean([r["train_mse"] for (mm, s), st in by.items() if mm == m for r in st.values()]))}
        c = chk["models"].get(m)
        if c:
            e["hidden_mse_published_params"] = c["hidden_mse_recomputed"]
            e["train70_mse_published_params"] = c["train_mse_recomputed"]
            e["selection_gap_mean50_minus_hidden"] = e["test_mse_50_splits"]["mean"] - c["hidden_mse_recomputed"]
        t2[m] = e
    c12 = chk["models"].get("p12")
    if c12 and base12_0:
        t2["p12_reference"] = {"test_mse_50_splits_start0": ms(list(base12_0.values())), "hidden_mse_search_values": c12["hidden_mse_recomputed"],
                               "selection_gap_mean50_minus_hidden": float(np.mean(list(base12_0.values()))) - c12["hidden_mse_recomputed"]}
    c8 = chk["models"].get("p8")
    if c8 and ("p8", 0) in by:
        t2["p8_reference"] = {"test_mse_50_splits_start0": ms(list(series("p8", start0).values())), "hidden_mse_search_values": c8["hidden_mse_recomputed"],
                              "selection_gap_mean50_minus_hidden": float(np.mean(list(series("p8", start0).values()))) - c8["hidden_mse_recomputed"]}
    out["T2_other_formulas"] = t2

    # ---- T3 ----
    t3 = {}
    for name in sorted({k[0] for k in by if k[0].startswith("v_")}):
        b = series(name, best_all)
        e = {"test_mse_50_splits": ms(list(b.values())), "start0_only": ms(list(series(name, start0).values())),
             "paired_minus_full_start0": paired(b, base12_0), "paired_minus_full_best_of_all": paired(b, base12),
             "paired_minus_full_logged": paired(b, logged["p12"]),
             "start1_better_train_in": sum(1 for (mm, s), st in by.items() if mm == name and 1 in st and 0 in st and st[1]["train_mse"] < st[0]["train_mse"] - 1e-10),
             "n_free_params": next(iter(by[(name, s)].values()))["n_free"] if any(k[0] == name for k in by) else None}
        sel = [best_all(st) for (mm, sd_), st in by.items() if mm == name]
        allf = [r for (mm, sd_), st in by.items() if mm == name for r in st.values()]
        e["evaluation_limit_reached"] = {"selected_fits": int(sum(r["nfev"] >= 2300 for r in sel)), "of": len(sel),
                                         "share_of_all_fits": float(np.mean([r["nfev"] >= 2300 for r in allf]))}
        for grp in ("test_mse_lot", "test_mse_nolot"):
            g = series(name, best_all, grp); g0 = series("p12", best_all, grp) if base12 else {}
            e["paired_" + grp + "_minus_full_best_of_all"] = paired(g, g0)
        t3[name] = e
    if base12:
        t3["full_p12_reference"] = {"best_of_all": ms(list(base12.values())),
                                    "test_mse_lot": ms(list(series("p12", best_all, "test_mse_lot").values())),
                                    "test_mse_nolot": ms(list(series("p12", best_all, "test_mse_nolot").values())),
                                    "n_test_lot_median": float(np.median(list(series("p12", best_all, "n_test_lot").values())))}
    out["T3_component_removal_12p"] = t3

    # ---- T4 ----
    rows = []
    for m in ("c5", "c4", "c6", "p8", "c1", "c3", "c2", "p12"):
        if (m, 0) in by:
            s = series(m, best_all if m in ("p8", "p12") else start0)
            rows.append({"model": m, "label": LABELS[m], "n_params": N_PARAMS[m], **ms(list(s.values())),
                         "note": "best of 11 starts by training MSE" if m in ("p8", "p12") else "single start at the submitted parameter values"})
    out["T4_complexity_accuracy"] = {"rows": rows, "baselines_from_README_section_4_not_rerun": [
        {"label": "CPT, Tversky-Kahneman weighting", "n_params": 6, "mean": 0.020937, "se": 0.000122},
        {"label": "4-parameter mixture inspired by BEAST", "n_params": 4, "mean": 0.020964, "se": 0.000121}]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n_fit_records", "coverage")}, indent=1))
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for r in rows:
            ax.errorbar(r["n_params"], r["mean"], yerr=r["se"], fmt="o", capsize=3, color="#1f4e79")
            ax.annotate(r["model"], (r["n_params"], r["mean"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.axhline(0.0068, ls=":", color="#999999"); ax.text(2.1, 0.0070, "noise floor 0.0068", fontsize=8, color="#666666")
        ax.set_ylim(0.0060, 0.0115); ax.set_xlabel("free parameters"); ax.set_ylabel("mean test MSE, 50 splits")
        ax.set_title("choices13k: free parameters versus mean test MSE over 50 splits (bars: SE)", fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(os.path.dirname(os.path.abspath(a.out)), "complexity_accuracy.png"), dpi=150)
    except Exception as ex:  # figure is optional
        print("figure skipped:", ex)
