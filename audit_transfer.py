"""Audit the frozen CPC18 calibration-set result using the published parameters."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import fit_eval
import model


def menu_signatures(arrays):
    """Ordered marginal payoff distributions, independent of the generator encoding."""
    def signatures(side):
        payoffs = arrays["x" + side]
        probs = np.round(arrays["p" + side], 12)
        for xs, ps, valid in zip(payoffs, probs, arrays["m" + side]):
            yield tuple(zip(xs[valid], ps[valid]))

    return zip(signatures("A"), signatures("B"))


def overlap_status(menu, training_menus):
    if menu in training_menus:
        return "same_order"
    if menu[::-1] in training_menus:
        return "reversed"
    return "unmatched"


def menu_bootstrap(losses):
    """Percentile interval resampling equally weighted menus with fixed choice shares."""
    rng = np.random.default_rng(20261128)
    # Sorting makes the Monte Carlo result independent of input file order.
    draws = rng.choice(np.sort(losses), size=(20_000, len(losses)), replace=True)
    return np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="optional directory for the two source files")
    parser.add_argument("--predictions", type=Path, help="write one CSV row per CPC18 menu")
    args = parser.parse_args()
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)

    with Path(__file__).with_name("results.json").open() as handle:
        params = json.load(handle)["parameters_fit_on_9831"]
    training, _ = fit_eval.load_c13k(args.cache)
    training_menus = set(menu_signatures(training))
    menus, targets = fit_eval.cpc18_menus(args.cache)
    arrays = model.build_arrays(menus)
    predictions = model.predict(arrays, params)
    observed = targets["blocks2to5_feedback"]
    losses = (predictions - observed) ** 2
    overlap = np.array([overlap_status(key, training_menus) for key in menu_signatures(arrays)])
    summary = {
        "n_menus": len(menus),
        "feedback_menu_mse": float(losses.mean()),
        "feedback_menu_bootstrap_95pct": menu_bootstrap(losses),
        "by_choices13k_marginal_overlap": {},
    }
    for status in ("same_order", "reversed", "unmatched"):
        group = losses[overlap == status]
        summary["by_choices13k_marginal_overlap"][status] = {
            "n_menus": len(group), "mse": float(group.mean()) if len(group) else None,
        }

    if args.predictions:
        with args.predictions.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                *menus[0], "choices13k_overlap", "predicted_b", "observed_b_feedback", "squared_error",
            ])
            writer.writeheader()
            for row, status, pred, target, loss in zip(menus, overlap, predictions, observed, losses):
                writer.writerow(dict(row, choices13k_overlap=status, predicted_b=pred,
                                     observed_b_feedback=target, squared_error=loss))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
