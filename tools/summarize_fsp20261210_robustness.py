"""Summarize 50-split robustness benchmark for the 2026-12-10 CPT-NeoAdd-BEAST models.

Compares fsp12 (12p), fsp11 (11p), and fsp9 (9p) against existing 50-split baselines
(c1, p12, c2, c3, p8) from results/robustness_all_fits.jsonl using the exact same
summary and Nadeau-Bengio corrected paired resampled t-test convention as
aggregate_robustness.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from typing import Any

import numpy as np
from scipy import stats


FSP_MODELS = ("fsp12", "fsp11", "fsp9")
BASELINES = ("c1", "p12", "c2", "c3", "p8")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ms(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    n = int(len(arr))
    return {
        "n": n,
        "mean": float(arr.mean()) if n else None,
        "sd": float(arr.std(ddof=1)) if n > 1 else None,
        "se": float(arr.std(ddof=1) / math.sqrt(n)) if n > 1 else None,
        "median": float(np.median(arr)) if n else None,
        "min": float(arr.min()) if n else None,
        "max": float(arr.max()) if n else None,
    }


def paired(a: dict[int, float], b: dict[int, float]) -> dict[str, Any] | None:
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    d = np.array([a[s] - b[s] for s in seeds], dtype=float)
    n = len(d)
    df = n - 1
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = float(sd / math.sqrt(n)) if n > 1 else None
    se_nb = float(sd * math.sqrt(1.0 / n + 983.0 / 8848.0)) if n > 1 else None
    t_std = float(d.mean() / se) if se and se > 0.0 else None
    t_nb = float(d.mean() / se_nb) if se_nb and se_nb > 0.0 else None
    p_std = float(2.0 * stats.t.sf(abs(t_std), df)) if t_std is not None else None
    p_nb = float(2.0 * stats.t.sf(abs(t_nb), df)) if t_nb is not None else None
    return {
        "n_splits": n,
        "mean_diff": float(d.mean()),
        "median_diff": float(np.median(d)),
        "sd_diff": sd,
        "se": se,
        "t": t_std,
        "p_two_sided": p_std,
        "se_nadeau_bengio": se_nb,
        "t_nadeau_bengio": t_nb,
        "p_nadeau_bengio_two_sided": p_nb,
        "a_lower_in": int((d < 0.0).sum()),
        "a_higher_in": int((d > 0.0).sum()),
    }


def load_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def summarize(
    fsp_jsonl: str,
    baseline_jsonl: str,
    check_json: str,
    out_json: str,
) -> dict[str, Any]:
    fsp_recs = load_jsonl(fsp_jsonl)
    base_recs = load_jsonl(baseline_jsonl)
    with open(check_json, "r", encoding="utf-8") as fh:
        check_data = json.load(fh)

    by_fsp: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in FSP_MODELS}
    for r in fsp_recs:
        m = r["model"]
        if m in by_fsp:
            by_fsp[m][int(r["seed"])] = r

    # Verify completeness and finiteness
    coverage: dict[str, Any] = {}
    for m in FSP_MODELS:
        seeds = sorted(by_fsp[m].keys())
        missing = [s for s in range(50) if s not in by_fsp[m]]
        non_finite = [
            s
            for s, r in by_fsp[m].items()
            if not (math.isfinite(r["train_mse"]) and math.isfinite(r["test_mse"]))
        ]
        coverage[m] = {
            "n_splits": len(seeds),
            "expected_splits": 50,
            "complete": len(seeds) == 50 and not missing and not non_finite,
            "missing_seeds": missing,
            "non_finite_seeds": non_finite,
        }

    # Build baseline seed -> rec maps (start0 and best-by-train)
    base_by: dict[tuple[str, int], dict[int, dict[str, Any]]] = {}
    for r in base_recs:
        base_by.setdefault((r["model"], int(r["seed"])), {})[int(r["start"])] = r

    def base_series(model: str, mode: str = "start0", field: str = "test_mse") -> dict[int, float]:
        out: dict[int, float] = {}
        for (m, s), starts in base_by.items():
            if m != model:
                continue
            if mode == "start0":
                rec = starts.get(0)
            else:
                rec = min(starts.values(), key=lambda x: x["train_mse"])
            if rec is not None and field in rec:
                out[s] = float(rec[field])
        return out

    models_summary: dict[str, Any] = {}
    for m in FSP_MODELS:
        recs = [by_fsp[m][s] for s in sorted(by_fsp[m])]
        param_names = sorted(recs[0]["params"].keys()) if recs else []
        param_stats = {}
        for k in param_names:
            vals = [float(r["params"][k]) for r in recs]
            param_stats[k] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
        chk = check_data.get("models", {}).get(m, {})
        models_summary[m] = {
            "n_free": int(recs[0]["n_free"]) if recs else None,
            "train_mse": ms([r["train_mse"] for r in recs]),
            "test_mse": ms([r["test_mse"] for r in recs]),
            "test_mse_lot": ms([r["test_mse_lot"] for r in recs]),
            "test_mse_nolot": ms([r["test_mse_nolot"] for r in recs]),
            "nfev": ms([r["nfev"] for r in recs]),
            "secs": ms([r["secs"] for r in recs]),
            "total_cpu_secs": float(sum(r["secs"] for r in recs)),
            "leaderboard_check": chk,
            "param_stability_50splits": param_stats,
        }

    baseline_summary: dict[str, Any] = {}
    for b in BASELINES:
        s0 = base_series(b, "start0", "test_mse")
        ba = base_series(b, "best_all", "test_mse")
        tr0 = base_series(b, "start0", "train_mse")
        chk = check_data.get("models", {}).get(b, {})
        baseline_summary[b] = {
            "start0_test_mse": ms(list(s0.values())),
            "start0_train_mse": ms(list(tr0.values())),
            "best_of_all_test_mse": ms(list(ba.values())),
            "leaderboard_check": chk,
        }

    paired_vs_baselines: dict[str, Any] = {}
    for m in FSP_MODELS:
        m_test = {s: float(r["test_mse"]) for s, r in by_fsp[m].items()}
        m_train = {s: float(r["train_mse"]) for s, r in by_fsp[m].items()}
        paired_vs_baselines[m] = {
            "minus_c1_start0_test": paired(m_test, base_series("c1", "start0", "test_mse")),
            "minus_c1_start0_train": paired(m_train, base_series("c1", "start0", "train_mse")),
            "minus_p12_start0_test": paired(m_test, base_series("p12", "start0", "test_mse")),
            "minus_p12_best11_test": paired(m_test, base_series("p12", "best_all", "test_mse")),
            "minus_p12_start0_train": paired(m_train, base_series("p12", "start0", "train_mse")),
            "minus_c2_start0_test": paired(m_test, base_series("c2", "start0", "test_mse")),
            "minus_c3_start0_test": paired(m_test, base_series("c3", "start0", "test_mse")),
            "minus_p8_start0_test": paired(m_test, base_series("p8", "start0", "test_mse")),
        }

    pairwise_fsp: dict[str, Any] = {}
    for a, b in (("fsp12", "fsp11"), ("fsp12", "fsp9"), ("fsp11", "fsp9")):
        a_test = {s: float(r["test_mse"]) for s, r in by_fsp[a].items()}
        b_test = {s: float(r["test_mse"]) for s, r in by_fsp[b].items()}
        pairwise_fsp[f"{a}_minus_{b}_test"] = paired(a_test, b_test)

    ranking_50split = sorted(
        [
            {"model": m, "n_free": models_summary[m]["n_free"], "mean_test_mse": models_summary[m]["test_mse"]["mean"], "se": models_summary[m]["test_mse"]["se"]}
            for m in FSP_MODELS
        ]
        + [
            {"model": f"{b}_start0", "n_free": None, "mean_test_mse": baseline_summary[b]["start0_test_mse"]["mean"], "se": baseline_summary[b]["start0_test_mse"]["se"]}
            for b in BASELINES
            if baseline_summary[b]["start0_test_mse"]["mean"] is not None
        ],
        key=lambda x: x["mean_test_mse"],
    )

    result = {
        "benchmark": "choices13k_50splits_90_10_N9831_NTEST983",
        "protocol": {
            "n_problems": 9831,
            "n_splits": 50,
            "n_test": 983,
            "n_train": 8848,
            "optimizer": "Powell_2rounds_maxfun1200_start0",
            "nadeau_bengio_ratio": 983.0 / 8848.0,
        },
        "inputs": {
            "fsp_jsonl": fsp_jsonl,
            "fsp_jsonl_sha256": sha256_file(fsp_jsonl),
            "baseline_jsonl": baseline_jsonl,
            "baseline_jsonl_sha256": sha256_file(baseline_jsonl),
            "check_json": check_json,
        },
        "coverage": coverage,
        "fsp_models": models_summary,
        "baselines": baseline_summary,
        "paired_vs_baselines": paired_vs_baselines,
        "pairwise_fsp": pairwise_fsp,
        "ranking_by_50split_mean_test_mse": ranking_50split,
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fsp-jsonl", default="results/robustness_fsp20261210_50splits.jsonl")
    ap.add_argument("--baseline-jsonl", default="results/robustness_all_fits.jsonl")
    ap.add_argument("--check-json", default="results/check_candidates_20261210.json")
    ap.add_argument("--out", default="results/robustness_fsp20261210_summary.json")
    args = ap.parse_args()
    res = summarize(args.fsp_jsonl, args.baseline_jsonl, args.check_json, args.out)
    print(json.dumps({
        "coverage": res["coverage"],
        "ranking_by_50split_mean_test_mse": res["ranking_by_50split_mean_test_mse"],
        "paired_vs_c1_p12": {
            m: {
                "minus_c1_start0_test": res["paired_vs_baselines"][m]["minus_c1_start0_test"],
                "minus_p12_start0_test": res["paired_vs_baselines"][m]["minus_p12_start0_test"],
                "minus_p12_best11_test": res["paired_vs_baselines"][m]["minus_p12_best11_test"],
            }
            for m in FSP_MODELS
        },
        "pairwise_fsp": res["pairwise_fsp"],
    }, indent=2))


if __name__ == "__main__":
    main()
