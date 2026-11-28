"""Rank-dependent, scale-normalised choice model for binary risky choice (plain numpy, self-contained).

P(choose B) = sigmoid( kappa * (RDU_B - RDU_A) / S**beta  +  w_win * W  +  G / tau  +  w_lot * 1[B is a multi-outcome lottery] )

See README.md for the definition of every term. Option A is described by the CPC15/CPC18 generator
(H_A, p_A, L_A, shape_A, num_A); option B by (H_B, p_B, L_B, shape_B, num_B). The explicit outcome
distributions are built from the generator rule of Erev et al. (2017, Psychological Review, appendix).
"""
from math import comb
import numpy as np

PARAM_NAMES = ["g", "d", "a", "bsc", "w_rdu", "w_win", "tau_s", "w_lot"]
SHAPES = {"-": 0, "Symm": 1, "R-skew": 2, "L-skew": 3, 0: 0, 1: 1, 2: 2, 3: 3}
WIDTH = 11  # max number of distinct outcomes per option (lottery of up to 10 outcomes plus the low payoff)


def canonical(pairs):
    """Drop zero-probability outcomes, merge equal outcomes, rescale probabilities to sum to 1, sort by outcome."""
    acc = {}
    for x, p in pairs:
        if p is None or x is None or p == 0.0:
            continue
        acc[float(x)] = acc.get(float(x), 0.0) + float(p)
    tot = sum(acc.values())
    return [(x, acc[x] / tot) for x in sorted(acc)]


def generator_distribution(H, pH, L, shape, num):
    """CPC15/CPC18 problem generator. With probability pH the option pays a draw from a lottery whose
    expected value is H; otherwise it pays L. shape '-' means the lottery is the single outcome H."""
    shape = {v: k for k, v in SHAPES.items() if isinstance(k, str)}[SHAPES[shape]]
    num = int(num)
    if shape == "-":
        lot = [(H, 1.0)]
    elif shape == "Symm":
        k = num - 1
        lot = [(H - k / 2 + i, comb(k, i) / 2 ** k) for i in range(num)]
    elif shape == "R-skew":
        c = -num - 1
        lot = [(H + c + 2 ** i, 1 / 2 ** i) for i in range(1, num)] + [(H + c + 2 ** num, 1 / 2 ** (num - 1))]
    else:  # L-skew
        c = num + 1
        lot = [(H + c - 2 ** i, 1 / 2 ** i) for i in range(1, num)] + [(H + c - 2 ** num, 1 / 2 ** (num - 1))]
    return canonical([(x, pH * p) for x, p in lot] + [(L, 1.0 - pH)])


def build_arrays(problems):
    """problems: list of dicts with keys Ha, pHa, La, LotShapeA, LotNumA, Hb, pHb, Lb, LotShapeB, LotNumB.
    Returns padded arrays used by predict()."""
    n = len(problems)
    v = {k: np.zeros((n, WIDTH)) for k in ("xA", "pA", "xB", "pB")}
    v["mA"] = np.zeros((n, WIDTH), bool)
    v["mB"] = np.zeros((n, WIDTH), bool)
    for k in ("Ha", "pHa", "La", "LotNumA", "LotNumB"):
        v[k] = np.array([float(r[k]) for r in problems])
    v["shapeB"] = np.array([SHAPES[r["LotShapeB"]] for r in problems], float)
    for i, r in enumerate(problems):
        for s, (H, pH, L, sh, nm) in (("A", (r["Ha"], r["pHa"], r["La"], r["LotShapeA"], r["LotNumA"])),
                                      ("B", (r["Hb"], r["pHb"], r["Lb"], r["LotShapeB"], r["LotNumB"]))):
            for j, (x, p) in enumerate(generator_distribution(float(H), float(pH), float(L), sh, nm)):
                v["x" + s][i, j] = x
                v["p" + s][i, j] = p
                v["m" + s][i, j] = True
    for s in "AB":
        x, m = v["x" + s], v["m" + s]
        p = v["p" + s] * m
        v["Pge" + s] = np.einsum("nij,nj->ni", (x[:, None, :] >= x[:, :, None]) & m[:, None, :], p) * m
        v["Pgt" + s] = np.einsum("nij,nj->ni", (x[:, None, :] > x[:, :, None]) & m[:, None, :], p) * m
    # Parameter-free parts, computed once. Option A enters the formula through two generator entries
    # (H_A with probability p_A, L_A with 1 - p_A) when A is not a lottery; through its full distribution
    # otherwise (occurs only in CPC18, never in choices13k).
    lot = v["LotNumA"] > 1
    xa = np.zeros((n, WIDTH)); pa = np.zeros((n, WIDTH))
    xa[:, 0], xa[:, 1] = v["Ha"], v["La"]
    pa[:, 0], pa[:, 1] = v["pHa"], 1 - v["pHa"]
    xa[lot] = v["xA"][lot]
    pa[lot] = v["pA"][lot] * v["mA"][lot]
    diff = v["xB"][:, :, None] - xa[:, None, :]
    v["lotA"], v["xA_entries"], v["absdiff"] = lot, xa, np.abs(diff)
    v["W"] = ((v["pB"] * v["mB"])[:, :, None] * pa[:, None, :] * np.sign(diff)).sum((1, 2))  # P(B>A) - P(B<A)
    v["G"] = (v["pB"] * np.sign(v["xB"]) * v["mB"]).sum(1) - (v["pA"] * np.sign(v["xA"]) * v["mA"]).sum(1)
    return v


def _logs(a):
    return np.log(np.maximum(np.abs(a), 1e-12))


def _spow(a, b):
    return np.sign(a) * np.abs(a) ** b


def _pdiv(a, b):
    small = np.abs(b) < 1e-9
    return np.where(small, 0.0, a / np.where(small, 1.0, b))


def predict(v, th, ablation=None):
    """Predicted share of B choices. th: dict with PARAM_NAMES.
    ablation: None, 'a' (no scale normalisation), 'b' (no win term), 'c' (no sign term),
    'd' (no lottery-shape bias), 'e' (no probability weighting)."""
    g, d, a, bsc = th["g"], th["d"], th["a"], th["bsc"]
    if ablation == "e":
        w = lambda P: P
    else:  # two-parameter Prelec weighting, w(P) = exp(-d * (-ln P)^g)
        w = lambda P: np.exp(np.clip(d * _spow(_logs(P), g), -50, 50))
    u = lambda x: _spow(x, a)
    xB, mB = v["xB"], v["mB"]
    n = len(xB)
    piB = (w(v["PgeB"]) - w(v["PgtB"])) * mB  # rank-dependent decision weights of B
    xA, lot = v["xA_entries"], v["lotA"]
    omA = np.zeros((n, WIDTH))  # decision weights of A's entries
    wp = w(v["pHa"])
    omA[:, 0], omA[:, 1] = wp, 1 - wp
    if lot.any():
        omA[lot] = (w(v["PgeA"][lot]) - w(v["PgtA"][lot])) * v["mA"][lot]
    rdu_diff = (piB * u(xB)).sum(1) - (omA * u(xA)).sum(1)
    if ablation == "a":
        scale = np.ones(n)
    else:
        S = (piB[:, :, None] * omA[:, None, :] * v["absdiff"]).sum((1, 2))  # decision-weighted mean absolute payoff gap
        scale = _spow(S, bsc)
    z = th["w_rdu"] * _pdiv(rdu_diff, scale)
    if ablation != "b":
        z = z + th["w_win"] * v["W"]
    if ablation != "c":
        z = z + _pdiv(v["G"], th["tau_s"])
    if ablation != "d":
        z = z + th["w_lot"] * np.sign(v["shapeB"])
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
