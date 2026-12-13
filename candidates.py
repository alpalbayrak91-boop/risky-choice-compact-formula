"""Hand-written numpy versions of leaderboard formulas from the same search, for comparison with the 8- and
12-parameter formulas of this repository.

Each function has the signature ``predict(v, th)`` of ``model12.predict`` (v: output of ``model.build_arrays``).
The JSON files in ``candidates/`` are the submissions as scored by the search's verifier (expression language,
parameters as submitted); ``tests/test_candidates.py`` and ``robustness.py check`` check these numpy versions
against the training MSE reported with each submission.

Conventions (as in the search's interpreter): ``spow(a, b) = sign(a) |a|^b``; protected division (denominator
below 1e-9 in absolute value gives 0); z is clipped to [-50, 50]; probability = logistic(z).
"""
import numpy as np

from model12 import _spow, _pdiv


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def _parts(v):
    nA, nB = v["mA"].sum(1).astype(float), v["mB"].sum(1).astype(float)
    return nA, nB


def _u_asym(x, ap, an):
    return _spow(x, np.where(x >= 0, ap, an))


def _mix(w, a1, b1):
    return b1 + w * (a1 - b1)


# ---- C1: 10 parameters (rdu_d1d2_beast_asympow_uL1_phapowap_pbd2_expinvlot_invn_79d_10p) ----
C1_NAMES = ["an", "ap", "bsc", "c1", "d", "d2", "kn", "ts", "w_win", "weq"]
C1_START = {"an": 0.6401589, "ap": 0.5840071, "bsc": 0.8178426, "c1": 0.9378532, "d": 0.8106908, "d2": 0.7995591,
            "kn": -0.1479498, "ts": -0.2719934, "w_win": 0.4681965, "weq": 0.1903517}


def predict_c1(v, th):
    nA, nB = _parts(v)
    wb = lambda Pge, Pgt, n, m: (_spow(Pge, th["d"]) - _spow(Pgt, th["d2"]) + th["weq"] / n[:, None]) * m  # noqa: E731
    u = lambda x: _u_asym(x, th["ap"], th["an"])  # noqa: E731
    xB, mB, pHa = v["xB"], v["mB"], v["pHa"][:, None]
    wB, wA = wb(v["PgeB"], v["PgtB"], nB, mB), wb(v["PgeA"], v["PgtA"], nA, v["mA"])
    w = th["c1"] * _spow(pHa, th["ap"])
    uB = u(xB)
    a1 = np.abs(uB - u(v["Ha"])[:, None])
    b1 = np.abs(uB - u(v["La"])[:, None])
    S = (wB * _mix(w, a1, b1)).sum(1)
    scale = _spow(S, th["bsc"])
    VB = _pdiv((wB * uB).sum(1), scale) + th["kn"] / nB
    VA = _pdiv((wA * u(v["xA"])).sum(1), scale) + th["kn"] / nA
    sH, sL = np.sign(xB - v["Ha"][:, None]), np.sign(xB - v["La"][:, None])
    E = th["w_win"] * ((_spow(v["pB"], th["d2"]) * mB) * _mix(w, sH, sL)).sum(1)
    return _sig(_pdiv(VB - VA, np.exp(np.clip(th["ts"] / v["LotNumB"], -50, 50))) + E)


# ---- C2: 11 parameters (aile_birlestirme_rdu_beast_u2exp_utill1_invn_v1) ----
C2_NAMES = ["d", "ap", "an", "weq", "c1", "c2", "bsc", "t0", "w_win", "kn", "b0"]
C2_START = {"d": 0.813672, "ap": 0.582825, "an": 0.623628, "weq": 0.180927, "c1": 0.870766, "c2": 0.086755,
            "bsc": 0.832963, "t0": 0.80869378, "w_win": 0.450111, "kn": -0.11578392, "b0": -0.067948}


def predict_c2(v, th):
    nA, nB = _parts(v)
    wb = lambda Pge, Pgt, n, m: (_spow(Pge, th["d"]) - _spow(Pgt, th["d"]) + th["weq"] / n[:, None]) * m  # noqa: E731
    u = lambda x: _u_asym(x, th["ap"], th["an"])  # noqa: E731
    xB, mB = v["xB"], v["mB"]
    wB, wA = wb(v["PgeB"], v["PgtB"], nB, mB), wb(v["PgeA"], v["PgtA"], nA, v["mA"])
    q = (th["c1"] * v["pHa"] + th["c2"])[:, None]
    uB = u(xB)
    a1 = np.abs(uB - u(v["Ha"])[:, None])
    b1 = np.abs(uB - u(v["La"])[:, None])
    S = (wB * _mix(q, a1, b1)).sum(1)
    scale = _spow(S, th["bsc"])
    VB = _pdiv((wB * uB).sum(1), scale) + th["kn"] / nB
    VA = _pdiv((wA * u(v["xA"])).sum(1), scale) + th["kn"] / nA
    sH, sL = np.sign(xB - v["Ha"][:, None]), np.sign(xB - v["La"][:, None])
    E = th["w_win"] * (wB * _mix(q, sH, sL)).sum(1)
    return _sig(_pdiv(VB - VA, th["t0"]) + th["b0"] + E)


# ---- C3: 10 parameters (rdu_beast_asym_oznorm_pbgw_v3), different lineage: win term on option A's side ----
C3_NAMES = ["d", "d2", "weq", "w1", "p0", "a", "bsc", "tau", "k_win", "gw"]
C3_START = {"d": 0.7985477311445208, "d2": 0.7959303005597637, "weq": 0.20444020985429412, "w1": 1.1586620380684196,
            "p0": 0.007271473230174231, "a": 0.5930543886303418, "bsc": 0.8461939279607681,
            "tau": 0.7738247841267742, "k_win": -0.3571337459447993, "gw": 0.8591029772652126}


def predict_c3(v, th):
    nA, nB = _parts(v)
    wt = lambda Pge, Pgt, n, m: ((_spow(Pge, th["d"]) - _spow(Pgt, th["d2"])) + th["weq"] / n[:, None]) * m / th["w1"]  # noqa: E731
    u = lambda x: _spow(x, th["a"])  # noqa: E731
    xB, mB = v["xB"], v["mB"]
    wB, wA = wt(v["PgeB"], v["PgtB"], nB, mB), wt(v["PgeA"], v["PgtA"], nA, v["mA"])
    wsc = ((_spow(v["pHa"], th["d"]) - _spow(th["p0"], th["d2"])) + th["weq"] / nA) / th["w1"]
    uB = u(xB)
    a1 = np.abs(uB - u(v["Ha"])[:, None])
    b1 = np.abs(uB - u(v["La"])[:, None])
    S = (wB * _mix(wsc[:, None], a1, b1)).sum(1)
    dB = _pdiv((wB * uB).sum(1) - (wA * u(v["xA"])).sum(1), _spow(S, th["bsc"]))
    sH, sL = np.sign(xB - v["Ha"][:, None]), np.sign(xB - v["La"][:, None])
    dA = th["k_win"] * ((_spow(v["pB"], th["gw"]) * mB) * _mix(v["pHa"][:, None], sH, sL)).sum(1)
    return _sig(_pdiv(dB - dA, th["tau"]))


# ---- C4: 3 parameters (rdu_beast_single_wsum_54d_3p); C5: 2 parameters (beast_single_wsum_45d_2p) ----
C4_NAMES, C4_START = ["d", "weq", "a"], {"d": 0.8940895, "weq": 0.2090555, "a": 0.6720893}
C5_NAMES, C5_START = ["weq", "a"], {"weq": 0.1989593, "a": 0.717073}


def _single(v, th, weights):
    """Shared body of C4 and C5: V_X = sum_j pi_j [ (x_j / S)^a + weq * (pHa sign(x_j - Ha) + (1-pHa) sign(x_j - La)) ],
    S = sum_j pi^B_j [ pHa |x_j - Ha| + (1 - pHa) |x_j - La| ] (spow handles the sign of x_j / S), z = (V_B - V_A) / 0.5."""
    xB, mB, pHa = v["xB"], v["mB"], v["pHa"][:, None]
    wB, wA = weights("B"), weights("A")
    S = (wB * _mix(pHa, np.abs(xB - v["Ha"][:, None]), np.abs(xB - v["La"][:, None]))).sum(1)[:, None]

    def val(x, w):
        win = _mix(pHa, np.sign(x - v["Ha"][:, None]), np.sign(x - v["La"][:, None]))
        return (w * (_spow(_pdiv(x, S), th["a"]) + th["weq"] * win)).sum(1)
    return _sig((val(xB, wB) - val(v["xA"], wA)) / 0.5)


def predict_c4(v, th):
    n = dict(zip("AB", _parts(v)))
    wts = lambda s: (_spow(v["Pge" + s], th["d"]) - _spow(v["Pgt" + s], th["d"]) + th["weq"] / n[s][:, None]) * v["m" + s]  # noqa: E731
    return _single(v, th, wts)


def predict_c5(v, th):
    n = dict(zip("AB", _parts(v)))
    wts = lambda s: (v["p" + s] + th["weq"] / n[s][:, None]) * v["m" + s]  # noqa: E731
    return _single(v, th, wts)


# ---- C6: 5 parameters (beast_wL1_wPwin_51d_5p) ----
C6_NAMES = ["weq", "a", "b", "ww", "tau"]
C6_START = {"weq": 0.221418, "a": 0.704729, "b": 0.747016, "ww": 0.408466, "tau": 0.461164}


def predict_c6(v, th):
    nA, nB = _parts(v)
    wb = lambda p, n, m: (p + th["weq"] / n[:, None]) * m  # noqa: E731
    xB, mB, pHa = v["xB"], v["mB"], v["pHa"][:, None]
    wB, wA = wb(v["pB"], nB, mB), wb(v["pA"], nA, v["mA"])
    S = (wB * _mix(pHa, np.abs(xB - v["Ha"][:, None]), np.abs(xB - v["La"][:, None]))).sum(1)
    scale = _spow(S, th["b"])
    VB = _pdiv((wB * _spow(xB, th["a"])).sum(1), scale)
    VA = _pdiv((wA * _spow(v["xA"], th["a"])).sum(1), scale)
    E = th["ww"] * (wB * _mix(pHa, np.sign(xB - v["Ha"][:, None]), np.sign(xB - v["La"][:, None]))).sum(1)
    return _sig(_pdiv(VB - VA, th["tau"]) + E)


# ---- 2026-12-10 CPT-NeoAdd-BEAST family (models/karar_fsporkulubu9_20261210.json) ----
FSP12_NAMES = ["ap", "bsc", "c1", "c2", "d", "d2", "kn", "ts", "ww", "weq", "ws", "b0"]
FSP12_START = {
    "ap": 0.5879841056, "bsc": 0.8265167866, "c1": 0.9565452683, "c2": 0.6823851098,
    "d": 0.8407713341, "d2": 0.8244861935, "kn": -0.2334684344, "ts": -0.2576093171,
    "ww": 0.4399477064, "weq": 0.153479244, "ws": 0.1625335723, "b0": -0.0336062297,
}

FSP11_NAMES = ["ap", "bsc", "c1", "c2", "c0", "d", "d2", "kn", "ts", "ww", "weq"]
FSP11_START = {
    "ap": 0.6005256065, "bsc": 0.8200197237, "c1": 0.9579147823, "c2": 0.6522814464,
    "c0": 0.1955353611, "d": 0.8532329634, "d2": 0.8353727778, "kn": -0.169569858,
    "ts": -0.2516539557, "ww": 0.3953213671, "weq": 0.1354106116,
}

FSP9_NAMES = ["ap", "bsc", "c1", "d", "d2", "kn", "ts", "ww", "weq"]
FSP9_START = {
    "ap": 0.6055660539, "bsc": 0.819423812, "c1": 0.951281858, "d": 0.8686698888,
    "d2": 0.8503756354, "kn": -0.1778425562, "ts": -0.2611473032, "ww": 0.3973599454,
    "weq": 0.1415317873,
}

_FSP_PACK_CACHE = []


def _safe_plog(arr):
    s = np.sign(arr)
    nz = arr != 0.0
    l = np.zeros_like(arr, dtype=np.float64)
    l[nz] = np.log(np.abs(arr[nz]))
    return s, l


def _get_fsp_packed(v):
    xA_obj, xB_obj = v["xA"], v["xB"]
    for entry in _FSP_PACK_CACHE:
        if entry["xA_ref"] is xA_obj and entry["xB_ref"] is xB_obj:
            return entry

    def pack_side(s):
        m = v["m" + s]
        cnt = m.sum(1).astype(np.int32)
        off = np.zeros(len(cnt), dtype=np.int32)
        if len(cnt) > 1:
            off[1:] = np.cumsum(cnt)[:-1]
        rows = np.repeat(np.arange(len(cnt), dtype=np.int32), cnt)
        x = v["x" + s][m].astype(np.float64)
        p = v["p" + s][m].astype(np.float64)
        Pge = v["Pge" + s][m].astype(np.float64)
        Pgt = v["Pgt" + s][m].astype(np.float64)
        Ple = np.clip(1.0 - Pgt, 0.0, 1.0)
        Plt = np.clip(1.0 - Pge, 0.0, 1.0)
        C1 = np.where(x >= 0.0, Pge, Ple)
        C2 = np.where(x >= 0.0, Pgt, Plt)
        return rows, off, cnt.astype(np.float64), x, p, C1, C2

    rA, offA, nA, xA, pA, C1A, C2A = pack_side("A")
    rB, offB, nB, xB, pB, C1B, C2B = pack_side("B")
    Ha = v["Ha"].astype(np.float64)
    pHa = v["pHa"].astype(np.float64)
    La = v["La"].astype(np.float64)
    sxA, lxA = _safe_plog(xA)
    sxB, lxB = _safe_plog(xB)
    sHa, lHa = _safe_plog(Ha)
    sLa, lLa = _safe_plog(La)
    sC1A, lC1A = _safe_plog(C1A)
    sC2A, lC2A = _safe_plog(C2A)
    sC1B, lC1B = _safe_plog(C1B)
    sC2B, lC2B = _safe_plog(C2B)
    spHa, lpHa = _safe_plog(pHa)
    spB, lpB = _safe_plog(pB)
    inv_nA = 1.0 / nA
    inv_nB = 1.0 / nB
    sdLB = np.sign(xB - La[rB])
    sdHLB = np.sign(xB - Ha[rB]) - sdLB

    entry = {
        "xA_ref": xA_obj, "xB_ref": xB_obj,
        "rA": rA, "offA": offA, "rB": rB, "offB": offB,
        "xA": xA, "xB": xB, "pB": pB, "spB": spB, "lpB": lpB,
        "sxA": sxA, "lxA": lxA, "sxB": sxB, "lxB": lxB,
        "sHa": sHa, "lHa": lHa, "sLa": sLa, "lLa": lLa,
        "sC1A": sC1A, "lC1A": lC1A, "sC2A": sC2A, "lC2A": lC2A,
        "sC1B": sC1B, "lC1B": lC1B, "sC2B": sC2B, "lC2B": lC2B,
        "spHa": spHa, "lpHa": lpHa,
        "inv_nA_r": inv_nA[rA], "inv_nB_r": inv_nB[rB], "diff_inv_n": inv_nB - inv_nA,
        "sdLB": sdLB, "sdHLB": sdHLB, "inv_LotB": 1.0 / v["LotNumB"].astype(np.float64),
    }
    if len(_FSP_PACK_CACHE) >= 2:
        _FSP_PACK_CACHE.pop(0)
    _FSP_PACK_CACHE.append(entry)
    return entry


def _predict_fsp_cpt(v, th, use_c0=False, dec_ws=False, use_b0=False, tie_c2_ap=False, q_is_c2=False):
    D = _get_fsp_packed(v)
    ap = th["ap"]
    c2 = ap if tie_c2_ap else th["c2"]
    q = c2 if q_is_c2 else ap
    ws = th["ws"] if dec_ws else th["weq"]
    c0 = th["c0"] if use_c0 else 0.0
    b0 = th["b0"] if use_b0 else 0.0
    d1, d2 = th["d"], th["d2"]
    weq, bsc, c1, kn, ts, ww = th["weq"], th["bsc"], th["c1"], th["kn"], th["ts"], th["ww"]
    rB = D["rB"]

    with np.errstate(all="ignore"):
        if use_c0:
            uA_num = _spow(D["xA"] - c0, ap)
            uB_num = _spow(D["xB"] - c0, ap)
        else:
            uA_num = D["sxA"] * np.exp(D["lxA"] * ap)
            uB_num = D["sxB"] * np.exp(D["lxB"] * ap)

        uB = D["sxB"] * np.exp(D["lxB"] * ap)
        uHa = D["sHa"] * np.exp(D["lHa"] * ap)
        uLa = D["sLa"] * np.exp(D["lLa"] * ap)

        wA = D["sC1A"] * np.exp(D["lC1A"] * d1) - D["sC2A"] * np.exp(D["lC2A"] * d2) + weq * D["inv_nA_r"]
        wB = D["sC1B"] * np.exp(D["lC1B"] * d1) - D["sC2B"] * np.exp(D["lC2B"] * d2) + weq * D["inv_nB_r"]
        dew = np.add.reduceat(wB * uB_num, D["offB"]) - np.add.reduceat(wA * uA_num, D["offA"])

        pw = (c1 * D["spHa"] * np.exp(D["lpHa"] * c2))[rB]
        dH = np.abs(uB - uHa[rB])
        dL = np.abs(uB - uLa[rB])
        dw = D["pB"] + ws * D["inv_nB_r"]
        S = np.add.reduceat(dw * (dL + pw * (dH - dL)), D["offB"])
        scale = _spow(S, bsc)
        dv = _pdiv(dew, scale) + kn * D["diff_inv_n"]

        eq = D["spB"] * np.exp(D["lpB"] * q)
        pwin = np.add.reduceat(eq * (D["sdLB"] + pw * D["sdHLB"]), D["offB"])
        tau = np.exp(np.clip(ts * D["inv_LotB"], -50.0, 50.0))
        z = _pdiv(dv, tau) + b0 + ww * pwin
        return _sig(z)


def predict_fsp12(v, th):
    return _predict_fsp_cpt(v, th, use_c0=False, dec_ws=True, use_b0=True, tie_c2_ap=False, q_is_c2=True)


def predict_fsp11(v, th):
    return _predict_fsp_cpt(v, th, use_c0=True, dec_ws=False, use_b0=False, tie_c2_ap=False, q_is_c2=False)


def predict_fsp9(v, th):
    return _predict_fsp_cpt(v, th, use_c0=False, dec_ws=False, use_b0=False, tie_c2_ap=True, q_is_c2=False)
