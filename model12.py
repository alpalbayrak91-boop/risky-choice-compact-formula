"""Second formula (12 parameters): asymmetric rank-dependent power weighting with equal-weight and precision terms.

Plain numpy, self-contained apart from the CPC15/CPC18 distribution generator in `model.py` (unchanged).
See README.md, section "Second formula (12 parameters)", for the definition of every term.

Per option X in {A, B}, with distinct outcomes x_j, n_X outcomes and P(X >= x_j), P(X > x_j):
    pi_j  = P(X >= x_j)^d - P(X > x_j)^d2 + weq / n_X          (signed power, no Prelec form)
    u(v)  = (su if v >= 0 else lam) * sign(v) * |v|**ap
    V_X   = sum_j pi_j u(x_j) / S**bsc  +  kn / n_X
    S     = sum_j pi_j(B) * [ b_j + (c1 * p_A + c2) * (a_j - b_j) ],   a_j = |u(x_j) - u(H_A)|, b_j = |u(x_j) - u(L_A)|
    E     = w_win * sum_j p_j**d2 * [ s_L + (c1 * p_A + c2) * (s_H - s_L) ],  s_H = sign(x_j - H_A), s_L = sign(x_j - L_A)
    P(B)  = sigmoid( (V_B - V_A) / LotNum_B**gl  +  E )
S and E are computed from option B's distribution and the generator entries (H_A, p_A, L_A), also in the
15 CPC18 menus where A is a lottery (where those entries are the generator parameters, not A's own outcomes).
A division by a denominator below 1e-9 gives 0, z is clipped to [-50, 50] (as in the searched expression).
"""
import numpy as np

import model as M

PARAM_NAMES = ["d", "d2", "ap", "lam", "su", "weq", "c1", "c2", "bsc", "gl", "w_win", "kn"]
# Values returned by the search (the starting point of every fit below). Rounded as submitted.
SEARCH_VALUES = {"d": 0.8140451, "d2": 0.8045896, "ap": 0.6025299, "lam": 6.6038902, "su": 5.644662,
                 "weq": 0.1856903, "c1": 0.8455196, "c2": 0.107755, "bsc": 0.8367681, "gl": 0.1164891,
                 "w_win": 0.4555746, "kn": -0.1475962}


def _spow(a, b):
    """sign(a) * |a|**b, with 0 for a == 0."""
    t = np.abs(a)
    with np.errstate(all="ignore"):
        r = np.sign(a) * np.power(np.where(t == 0, 0.0, t), b)
    return np.nan_to_num(r, nan=0.0, posinf=1e12, neginf=-1e12)


def _pdiv(a, b):
    small = np.abs(b) < 1e-9
    return np.where(small, 0.0, a / np.where(small, 1.0, b))


def _utility(x, th):
    return np.where(x >= 0, th["su"], th["lam"]) * _spow(x, th["ap"])


def _weights(v, th, s):
    """Decision weights pi_j of option s ('A' or 'B') and its outcome count."""
    mask = v["m" + s]
    n = mask.sum(1).astype(float)
    pi = (_spow(v["Pge" + s], th["d"]) - _spow(v["Pgt" + s], th["d2"]) + th["weq"] / n[:, None]) * mask
    return pi, n


def predict(v, th):
    """Predicted share of B choices. v: output of model.build_arrays; th: dict with PARAM_NAMES."""
    xB, pB, mB = v["xB"], v["pB"], v["mB"]
    uB, uA = _utility(xB, th), _utility(v["xA"], th)
    piB, nB = _weights(v, th, "B")
    piA, nA = _weights(v, th, "A")
    q = (th["c1"] * v["pHa"] + th["c2"])[:, None]
    a1 = np.abs(uB - _utility(v["Ha"], th)[:, None])
    b1 = np.abs(uB - _utility(v["La"], th)[:, None])
    S = (piB * (b1 + q * (a1 - b1))).sum(1)
    scale = _spow(S, th["bsc"])
    VB = _pdiv((piB * uB).sum(1), scale) + th["kn"] / nB
    VA = _pdiv((piA * uA).sum(1), scale) + th["kn"] / nA
    sH, sL = np.sign(xB - v["Ha"][:, None]), np.sign(xB - v["La"][:, None])
    E = th["w_win"] * ((_spow(pB, th["d2"]) * mB) * (sL + q * (sH - sL))).sum(1)
    z = _pdiv(VB - VA, _spow(v["LotNumB"], th["gl"])) + E
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
