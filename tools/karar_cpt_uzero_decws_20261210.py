#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""IS-KARAR-MODEL-01 reproducible optimization, ablation, and verification suite
(fsporkulubu9, paket=SAAT-fsporkulubu9-202612100020, 2026-12-10; API/test sync
2026-12-12, paket=FLEX-202612101112-98E708).

Fits and cross-validates (leak-free 5-fold OOF CV on karar/egitim.csv, N=6882,
never accessing gizli_sinama.csv) three brand-new Pareto-frontier interpretable
decision-theory expression trees strictly obeying <= 80 AST nodes and <= 12
parameters, verified bit-for-bit via karar/yerel_puanla.py:

1. fsp_cpt_neoadd_decws_qc2_b0_80d_12p (80 nodes, 12 parameters, depth 9):
   Decouples BEAST equal-weight sampling between valuation (weq/n in CPT pi_j)
   and cross-outcome dispersion (ws/nB in S), while tying ordinal winning
   probability curvature to Chateauneuf-Eichberger-Grant neo-additive reference
   probability curvature (q = c2).
2. fsp_cpt_neoadd_uzero_upb_80d_11p (80 nodes, 11 parameters, depth 9):
   Introduces a positive aspiration / zero-outcome aversion shift c0 in USD
   inside numerator utility u(x - c0) = sign(x - c0)*|x - c0|^ap (so x = 0 USD
   yields negative utility -c0^ap < 0), enabled within 80 nodes via [@u, pB]
   functional curvature reuse in ordinal winning advantage.
3. fsp_cpt_neoadd_upb_tied9p_78d_9p (78 nodes, 9 parameters, depth 9):
   Unifies payoff utility, reference mixing, and ordinal win-probability
   curvatures under a single exponent ap (c2 = ap, q = ap via [@u, pB]),
   compressing the 7-pillar CPT-NeoAdd-BEAST architecture to 78 nodes and 9
   parameters (1 node shorter than the 79-node 9-parameter leaderboard #1).

Currency rule: uses USD exclusively; contains zero ASCII-36 bytes. Cost: 0.0000 USD.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import check_grad as _scipy_check_grad, differential_evolution, minimize

HERE = os.path.abspath(__file__)
ROOT_DIR = os.path.dirname(os.path.dirname(HERE))
KARAR_DIR = os.path.join(ROOT_DIR, "karar")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if KARAR_DIR not in sys.path:
    sys.path.insert(0, KARAR_DIR)

import model as _repo_model  # noqa: E402

try:
    import yerel_puanla as yp
except ImportError:
    class _FallbackYP:
        @staticmethod
        def kumar_dagilimi(h, ph, l, shape, num):
            return _repo_model.generator_distribution(float(h), float(ph), float(l), str(shape), int(round(float(num))))
    yp = _FallbackYP()


def _safe_plog(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    s = np.sign(arr)
    nz = arr != 0
    l = np.zeros_like(arr, dtype=np.float64)
    l[nz] = np.log(np.abs(arr[nz]))
    return s, l


def _tree_nodes(node: Any) -> int:
    if isinstance(node, list):
        return 1 + sum(_tree_nodes(a) for a in node[1:])
    return 1


def _tree_depth(node: Any, depth: int = 1) -> int:
    if isinstance(node, list):
        return max([depth] + [_tree_depth(a, depth + 1) for a in node[1:]])
    return depth


def model_nodes(model: Dict[str, Any]) -> int:
    """Count AST nodes identically to karar/yerel_puanla.py::dogrula."""
    total = 0
    for fn in (model.get("fonksiyonlar") or {}).values():
        total += _tree_nodes(fn["govde"])
    secim = model.get("secim") or {}
    for key in ("sicaklik", "sapma"):
        if key in secim:
            total += _tree_nodes(secim[key])
    for key in ("deger", "deger_A", "deger_B", "ek"):
        if key in model:
            total += _tree_nodes(model[key])
    return total


def model_depth(model: Dict[str, Any]) -> int:
    """Compute maximum AST depth identically to karar/yerel_puanla.py::dogrula."""
    best = 0
    for fn in (model.get("fonksiyonlar") or {}).values():
        best = max(best, _tree_depth(fn["govde"], 1))
    secim = model.get("secim") or {}
    for key in ("sicaklik", "sapma"):
        if key in secim:
            best = max(best, _tree_depth(secim[key], 1))
    for key in ("deger", "deger_A", "deger_B", "ek"):
        if key in model:
            best = max(best, _tree_depth(model[key], 1))
    return best


def _pack_dist_rows(dists: List[List[Tuple[float, float]]]) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    n_obs = len(dists)
    cnt = np.array([len(d) for d in dists], dtype=np.int32)
    off = np.zeros(n_obs, dtype=np.int32)
    if n_obs > 1:
        off[1:] = np.cumsum(cnt)[:-1]
    rows = np.repeat(np.arange(n_obs, dtype=np.int32), cnt)
    total = int(cnt.sum())
    x_arr = np.zeros(total, dtype=np.float64)
    p_arr = np.zeros(total, dtype=np.float64)
    Pge = np.zeros(total, dtype=np.float64)
    Pgt = np.zeros(total, dtype=np.float64)
    Ple = np.zeros(total, dtype=np.float64)
    Plt = np.zeros(total, dtype=np.float64)
    idx = 0
    for dist in dists:
        xs = np.array([t[0] for t in dist], dtype=np.float64)
        ps = np.array([t[1] for t in dist], dtype=np.float64)
        m_len = len(xs)
        xi = xs[:, None]
        xj = xs[None, :]
        pj = ps[None, :]
        x_arr[idx:idx + m_len] = xs
        p_arr[idx:idx + m_len] = ps
        Pge[idx:idx + m_len] = np.clip(np.sum(pj * (xj >= xi), axis=1), 0.0, 1.0)
        Pgt[idx:idx + m_len] = np.clip(np.sum(pj * (xj > xi), axis=1), 0.0, 1.0)
        Ple[idx:idx + m_len] = np.clip(np.sum(pj * (xj <= xi), axis=1), 0.0, 1.0)
        Plt[idx:idx + m_len] = np.clip(np.sum(pj * (xj < xi), axis=1), 0.0, 1.0)
        idx += m_len
    return rows, off, cnt.astype(np.float64), x_arr, p_arr, Pge, Pgt, Ple, Plt


def _build_cache_from_packed(
    n_obs: int,
    y: np.ndarray,
    Ha: np.ndarray,
    pHa: np.ndarray,
    La: np.ndarray,
    LotNumB: np.ndarray,
    packA: Tuple[np.ndarray, ...],
    packB: Tuple[np.ndarray, ...],
) -> Dict[str, Any]:
    rA, offA, nA, xA, pA, PgeA, PgtA, PleA, PltA = packA
    rB, offB, nB, xB, pB, PgeB, PgtB, PleB, PltB = packB
    sxA, lxA = _safe_plog(xA)
    sxB, lxB = _safe_plog(xB)
    sHa, lHa = _safe_plog(Ha)
    sLa, lLa = _safe_plog(La)
    sC1A, lC1A = _safe_plog(np.where(xA >= 0.0, PgeA, PleA))
    sC2A, lC2A = _safe_plog(np.where(xA >= 0.0, PgtA, PltA))
    sC1B, lC1B = _safe_plog(np.where(xB >= 0.0, PgeB, PleB))
    sC2B, lC2B = _safe_plog(np.where(xB >= 0.0, PgtB, PltB))
    spHa, lpHa = _safe_plog(pHa)
    inv_nA = 1.0 / nA
    inv_nB = 1.0 / nB
    sdLB = np.sign(xB - La[rB])
    sdHLB = np.sign(xB - Ha[rB]) - sdLB

    return {
        "N": n_obs,
        "y": y.astype(np.float64),
        "rA": rA,
        "offA": offA,
        "rB": rB,
        "offB": offB,
        "xA": xA,
        "xB": xB,
        "pB": pB,
        "lpB": np.log(pB),
        "sxA": sxA,
        "lxA": lxA,
        "sxB": sxB,
        "lxB": lxB,
        "sHa": sHa,
        "lHa": lHa,
        "sLa": sLa,
        "lLa": lLa,
        "sC1A": sC1A,
        "lC1A": lC1A,
        "sC2A": sC2A,
        "lC2A": lC2A,
        "sC1B": sC1B,
        "lC1B": lC1B,
        "sC2B": sC2B,
        "lC2B": lC2B,
        "spHa": spHa,
        "lpHa": lpHa,
        "lpHa_r": lpHa[rB],
        "inv_nA_r": inv_nA[rA],
        "inv_nB_r": inv_nB[rB],
        "diff_inv_n": inv_nB - inv_nA,
        "sdLB": sdLB,
        "sdHLB": sdHLB,
        "inv_LotB": 1.0 / LotNumB,
    }


def load_dataset(csv_path: str) -> Dict[str, Any]:
    """Standalone CSV loader returning the vectorized training cache dict.

    Supports both pre-expanded karar/egitim.csv (xA1,pA1,...,xB9,pB9) and
    generator-parameter CSVs (Ha,pHa,La,LotShapeA,LotNumA,Hb,pHb,Lb,LotShapeB,LotNumB)
    without requiring karar/yerel_puanla.py.
    """
    with open(csv_path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        rows = list(reader)

    has_expanded = "xA1" in fields and "pA1" in fields and "xB1" in fields and "pB1" in fields
    dists_A: List[List[Tuple[float, float]]] = []
    dists_B: List[List[Tuple[float, float]]] = []
    y_list: List[float] = []
    Ha_list: List[float] = []
    pHa_list: List[float] = []
    La_list: List[float] = []
    LotNumB_list: List[float] = []

    for r in rows:
        Ha = float(r["Ha"])
        pHa = float(r["pHa"])
        La = float(r["La"])
        LotNumB = float(r["LotNumB"])
        Ha_list.append(Ha)
        pHa_list.append(pHa)
        La_list.append(La)
        LotNumB_list.append(LotNumB)
        y_list.append(float(r["bRate"]) if r.get("bRate") not in (None, "") else float("nan"))

        if has_expanded:
            for s, target in (("A", dists_A), ("B", dists_B)):
                pairs = []
                for j in range(1, 10):
                    xx = r.get(f"x{s}{j}", "")
                    pp = r.get(f"p{s}{j}", "")
                    if xx not in ("", None) and pp not in ("", None):
                        pairs.append((float(xx), float(pp)))
                target.append(_repo_model.canonical(pairs))
        else:
            shapeA = r.get("LotShapeA", "-")
            numA = int(round(float(r.get("LotNumA", 1))))
            shapeB = r["LotShapeB"]
            if isinstance(shapeB, str) and shapeB.isdigit():
                shapeB = int(shapeB)
            numB = int(round(LotNumB))
            dists_A.append(_repo_model.generator_distribution(Ha, pHa, La, shapeA, numA))
            dists_B.append(
                _repo_model.generator_distribution(
                    float(r["Hb"]), float(r["pHb"]), float(r["Lb"]), shapeB, numB
                )
            )

    return _build_cache_from_packed(
        len(rows),
        np.array(y_list, dtype=np.float64),
        np.array(Ha_list, dtype=np.float64),
        np.array(pHa_list, dtype=np.float64),
        np.array(La_list, dtype=np.float64),
        np.array(LotNumB_list, dtype=np.float64),
        _pack_dist_rows(dists_A),
        _pack_dist_rows(dists_B),
    )


def prepare_training_cache(veri: Any) -> Dict[str, Any]:
    n_obs = veri.N

    def pack_opt(sec: str):
        d = veri.secenek[sec]
        m = d["_m"]
        cnt = m.sum(axis=1)
        off = np.zeros(n_obs, dtype=np.int32)
        off[1:] = np.cumsum(cnt)[:-1]
        rows = np.repeat(np.arange(n_obs, dtype=np.int32), cnt)
        return (
            rows,
            off,
            cnt.astype(np.float64),
            d["x"][m].astype(np.float64),
            d["p"][m].astype(np.float64),
            d["Pge"][m].astype(np.float64),
            d["Pgt"][m].astype(np.float64),
            d["Ple"][m].astype(np.float64),
            d["Plt"][m].astype(np.float64),
        )

    return _build_cache_from_packed(
        n_obs,
        veri.y.astype(np.float64),
        veri.ozellik["Ha"].astype(np.float64),
        veri.ozellik["pHa"].astype(np.float64),
        veri.ozellik["La"].astype(np.float64),
        veri.ozellik["LotNumB"].astype(np.float64),
        pack_opt("A"),
        pack_opt("B"),
    )


def forward_and_grad(
    th14: np.ndarray,
    D: Dict[str, Any],
    use_c0: bool = False,
    dec_ws: bool = False,
    use_b0: bool = False,
    mask: np.ndarray | None = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact MSE and analytical gradient for the 14-parameter master super-family.

    th14 order: [ap, bsc, c1, c2, c0, d, d2, kn, ts, ww, weq, ws, q, b0]
    """
    ap, bsc, c1, c2, c0, d1, d2, kn, ts, ww, weq, ws, q, b0 = th14
    rA, offA, rB, offB = D["rA"], D["offA"], D["rB"], D["offB"]

    if use_c0:
        zA = D["xA"] - c0
        zB = D["xB"] - c0
        nzA = zA != 0.0
        nzB = zB != 0.0
        lA = np.where(nzA, np.log(np.where(nzA, np.abs(zA), 1.0)), 0.0)
        lB = np.where(nzB, np.log(np.where(nzB, np.abs(zB), 1.0)), 0.0)
        uA_num = np.where(nzA, np.sign(zA) * np.exp(ap * lA), 0.0)
        uB_num = np.where(nzB, np.sign(zB) * np.exp(ap * lB), 0.0)
        duA_dc0 = np.where(nzA, -ap * uA_num / np.where(nzA, zA, 1.0), 0.0)
        duB_dc0 = np.where(nzB, -ap * uB_num / np.where(nzB, zB, 1.0), 0.0)
    else:
        lA, lB = D["lxA"], D["lxB"]
        uA_num = D["sxA"] * np.exp(D["lxA"] * ap)
        uB_num = D["sxB"] * np.exp(D["lxB"] * ap)
        duA_dc0 = 0.0
        duB_dc0 = 0.0

    uB = D["sxB"] * np.exp(D["lxB"] * ap)
    uHa = D["sHa"] * np.exp(D["lHa"] * ap)
    uLa = D["sLa"] * np.exp(D["lLa"] * ap)
    uHa_r = uHa[rB]
    uLa_r = uLa[rB]

    E1A = D["sC1A"] * np.exp(D["lC1A"] * d1)
    E2A = D["sC2A"] * np.exp(D["lC2A"] * d2)
    E1B = D["sC1B"] * np.exp(D["lC1B"] * d1)
    E2B = D["sC2B"] * np.exp(D["lC2B"] * d2)
    wA = E1A - E2A + weq * D["inv_nA_r"]
    wB = E1B - E2B + weq * D["inv_nB_r"]
    dew = np.add.reduceat(wB * uB_num, offB) - np.add.reduceat(wA * uA_num, offA)

    pw0 = D["spHa"] * np.exp(D["lpHa"] * c2)
    pw0_r = pw0[rB]
    pw = c1 * pw0_r
    diffH = uB - uHa_r
    diffL = uB - uLa_r
    sdiffH = np.sign(diffH)
    sdiffL = np.sign(diffL)
    dH = np.abs(diffH)
    dL = np.abs(diffL)
    dHL = dH - dL
    m_disp = dL + pw * dHL
    dw = D["pB"] + (ws if dec_ws else weq) * D["inv_nB_r"]
    rawS = np.add.reduceat(dw * m_disp, offB)
    posS = rawS > 1e-9
    S = np.where(posS, rawS, 1.0)
    lS = np.where(posS, np.log(S), 0.0)
    inv_den = np.where(posS, np.exp(-bsc * lS), 0.0)
    dv = dew * inv_den + kn * D["diff_inv_n"]

    eq = np.exp(D["lpB"] * q)
    m_win = D["sdLB"] + pw * D["sdHLB"]
    pwin = np.add.reduceat(eq * m_win, offB)

    inv_temp = np.exp(-ts * D["inv_LotB"])
    sap = b0 if use_b0 else 0.0
    z = dv * inv_temp + sap + ww * pwin
    pr = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))

    if mask is None:
        err = pr - D["y"]
        dn = float(D["N"])
    else:
        err = np.where(mask, pr - D["y"], 0.0)
        dn = float(mask.sum())
    loss = float(np.sum(err * err) / dn)

    gz = (2.0 / dn) * err * pr * (1.0 - pr)
    g_b0 = float(np.sum(gz)) if use_b0 else 0.0
    g_ww = float(np.dot(gz, pwin))
    gdv = gz * inv_temp
    g_ts = float(-np.dot(gz * dv * inv_temp, D["inv_LotB"]))
    g_kn = float(np.dot(gdv, D["diff_inv_n"]))
    g_dew = gdv * inv_den
    g_bsc = float(-np.dot(gdv * dew * inv_den, lS))
    g_S_rB = (np.where(posS, -gdv * dew * inv_den * bsc / S, 0.0))[rB]
    gz_ww_B = (gz * ww)[rB]
    g_q = float(np.dot(gz_ww_B * eq * m_win, D["lpB"]))
    g_pw = g_S_rB * dw * dHL + gz_ww_B * eq * D["sdHLB"]
    g_c1 = float(np.dot(g_pw, pw0_r))
    g_c2 = float(np.dot(g_pw, c1 * pw0_r * D["lpHa_r"]))

    g_ewB = g_dew[rB]
    g_ewA = -g_dew[rA]
    g_d1 = float(np.dot(g_ewB * uB_num, D["lC1B"] * E1B) + np.dot(g_ewA * uA_num, D["lC1A"] * E1A))
    g_d2 = float(-np.dot(g_ewB * uB_num, D["lC2B"] * E2B) - np.dot(g_ewA * uA_num, D["lC2A"] * E2A))
    if dec_ws:
        g_weq = float(np.dot(g_ewB * uB_num, D["inv_nB_r"]) + np.dot(g_ewA * uA_num, D["inv_nA_r"]))
        g_ws = float(np.dot(g_S_rB * m_disp, D["inv_nB_r"]))
    else:
        g_weq = float(
            np.dot(g_ewB * uB_num, D["inv_nB_r"])
            + np.dot(g_ewA * uA_num, D["inv_nA_r"])
            + np.dot(g_S_rB * m_disp, D["inv_nB_r"])
        )
        g_ws = 0.0
    g_c0 = float(np.dot(g_ewB * wB, duB_dc0) + np.dot(g_ewA * wA, duA_dc0)) if use_c0 else 0.0
    g_dH = g_S_rB * dw * pw
    g_dL = g_S_rB * dw * (1.0 - pw)
    g_uB_S = g_dH * sdiffH + g_dL * sdiffL
    g_ap = float(
        np.dot(g_ewA * wA, lA * uA_num)
        + np.dot(g_ewB * wB, lB * uB_num)
        + np.dot(g_uB_S, D["lxB"] * uB)
        - np.dot(g_dH * sdiffH, D["lHa"][rB] * uHa_r)
        - np.dot(g_dL * sdiffL, D["lLa"][rB] * uLa_r)
    )
    grad = np.array([g_ap, g_bsc, g_c1, g_c2, g_c0, g_d1, g_d2, g_kn, g_ts, g_ww, g_weq, g_ws, g_q, g_b0])
    return loss, grad, pr


BOUNDS_14: List[Tuple[float, float]] = [
    (0.25, 1.05),   # 0: ap
    (0.40, 1.25),   # 1: bsc
    (0.65, 1.15),   # 2: c1
    (0.25, 1.25),   # 3: c2
    (-0.80, 1.20),  # 4: c0 (USD aspiration / zero-outcome reference shift)
    (0.40, 1.25),   # 5: d
    (0.40, 1.25),   # 6: d2
    (-0.70, 0.20),  # 7: kn
    (-0.90, 0.20),  # 8: ts
    (0.05, 1.20),   # 9: ww
    (0.00, 0.55),   # 10: weq
    (0.00, 0.55),   # 11: ws
    (0.25, 1.25),   # 12: q
    (-0.20, 0.20),  # 13: b0
]

INIT_14 = np.array([
    0.588, 0.826, 0.955, 0.675, 0.195, 0.845, 0.828, -0.220, -0.255, 0.430, 0.150, 0.160, 0.680, -0.032
], dtype=np.float64)

MODEL_SPECS: List[Dict[str, Any]] = [
    {
        "ad": "fsp_cpt_neoadd_decws_qc2_b0_80d_12p",
        "variant": "decws_qc2_b0_12p",
        "aciklama": (
            "Degerleme (weq/n) ile yayilim (ws/nB) esit-agirlik orneklemesini ayiran ve "
            "kazanma olasiligi egriligini neo-additif referans egriligine (q=c2) baglayan "
            "80-dugum 12-parametre CPT-BEAST modeli"
        ),
        "free_idx": [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 13],
        "ties": {4: 0.0, 12: "=3"},
        "names": ["ap", "bsc", "c1", "c2", "d", "d2", "kn", "ts", "ww", "weq", "ws", "b0"],
        "c2_sym": "c2",
        "dw_w_sym": "ws",
        "ek_mode": "pow_c2",
        "use_c0": False,
        "dec_ws": True,
        "use_b0": True,
        "seed": 202612101,
    },
    {
        "ad": "fsp_cpt_neoadd_uzero_upb_80d_11p",
        "variant": "uzero_upb_11p",
        "aciklama": (
            "Payda u(x-c0) pozitif referans kaymasiyla sifir-sonuc (0 USD) kacinmasini yakalayan "
            "ve [@u, pB] egrilik paylasimiyla 80 dugum 11 parametrede genelleme saglayan CPT-BEAST modeli"
        ),
        "free_idx": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "ties": {11: "=10", 12: "=0", 13: 0.0},
        "names": ["ap", "bsc", "c1", "c2", "c0", "d", "d2", "kn", "ts", "ww", "weq"],
        "c2_sym": "c2",
        "dw_w_sym": "weq",
        "ek_mode": "u_pB",
        "use_c0": True,
        "dec_ws": False,
        "use_b0": False,
        "seed": 202612102,
    },
    {
        "ad": "fsp_cpt_neoadd_upb_tied9p_78d_9p",
        "variant": "upb_tied9p",
        "aciklama": (
            "Deger, referans olasilik ve kazanma olasiligi egriliklerini tek us (ap) altinda "
            "birlestirerek 78 dugum ve 9 parametrede yuksek tutumluluk saglayan CPT-NeoAdd-BEAST modeli"
        ),
        "free_idx": [0, 1, 2, 5, 6, 7, 8, 9, 10],
        "ties": {3: "=0", 4: 0.0, 11: "=10", 12: "=0", 13: 0.0},
        "names": ["ap", "bsc", "c1", "d", "d2", "kn", "ts", "ww", "weq"],
        "c2_sym": "ap",
        "dw_w_sym": "weq",
        "ek_mode": "u_pB",
        "use_c0": False,
        "dec_ws": False,
        "use_b0": False,
        "seed": 202612103,
    },
]

_SPEC_BY_NAME: Dict[str, Dict[str, Any]] = {}
for _s in MODEL_SPECS:
    _SPEC_BY_NAME[_s["ad"]] = _s
    _SPEC_BY_NAME[_s["variant"]] = _s


def loss_and_grad(
    theta: np.ndarray,
    ds: Dict[str, Any],
    variant_name: str,
    mask: np.ndarray | None = None,
) -> Tuple[float, np.ndarray]:
    """Evaluate exact MSE and analytical gradient for a named model variant."""
    if variant_name not in _SPEC_BY_NAME:
        raise KeyError(f"Unknown model variant: {variant_name!r}")
    spec = _SPEC_BY_NAME[variant_name]
    idx = spec["free_idx"]
    ties = spec["ties"]
    rev_ties: Dict[int, List[int]] = {}
    for fk, fv in ties.items():
        if isinstance(fv, str) and fv.startswith("="):
            rev_ties.setdefault(int(fv[1:]), []).append(fk)

    th14 = np.zeros(14, dtype=np.float64)
    for k, ii in enumerate(idx):
        th14[ii] = float(theta[k])
    for fk, fv in ties.items():
        th14[fk] = th14[int(fv[1:])] if isinstance(fv, str) else float(fv)

    loss, g14, _ = forward_and_grad(
        th14,
        ds,
        use_c0=spec["use_c0"],
        dec_ws=spec["dec_ws"],
        use_b0=spec["use_b0"],
        mask=mask,
    )
    gx = np.array([g14[ii] + sum(g14[fk] for fk in rev_ties.get(ii, [])) for ii in idx], dtype=np.float64)
    return loss, gx


def check_grad(ds: Dict[str, Any], variant_name: str, theta: np.ndarray) -> float:
    """Finite-difference L2 gradient check for a named model variant."""
    th = np.asarray(theta, dtype=np.float64)
    return float(
        _scipy_check_grad(
            lambda z: loss_and_grad(z, ds, variant_name)[0],
            lambda z: loss_and_grad(z, ds, variant_name)[1],
            th,
        )
    )


def build_json_model(spec: Dict[str, Any], x_opt: np.ndarray, train_mse: float) -> Dict[str, Any]:
    params = {name: round(float(val), 10) for name, val in zip(spec["names"], x_opt)}
    num_u: List[Any] = ["@u", ["sub", "x", "c0"]] if spec["use_c0"] else ["@u", "x"]
    ek_w: Any = ["@u", "pB"] if spec["ek_mode"] == "u_pB" else ["pow", "pB", "c2"]
    secim_obj: Dict[str, Any] = {"sicaklik": ["exp", ["div", "ts", "LotNumB"]]}
    if spec["use_b0"]:
        secim_obj["sapma"] = "b0"
    return {
        "ad": spec["ad"],
        "aciklama": spec["aciklama"],
        "parametreler": params,
        "fonksiyonlar": {
            "u": {"argumanlar": ["v"], "govde": ["pow", "v", "ap"]},
            "m": {
                "argumanlar": ["a1", "b1"],
                "govde": [
                    "add",
                    "b1",
                    ["mul", ["mul", "c1", ["pow", "pHa", spec["c2_sym"]]], ["sub", "a1", "b1"]],
                ],
            },
        },
        "deger": [
            "add",
            [
                "div",
                [
                    "wsum",
                    [
                        "add",
                        [
                            "sub",
                            ["pow", ["ifpos", "x", "Pge", "Ple"], "d"],
                            ["pow", ["ifpos", "x", "Pgt", "Plt"], "d2"],
                        ],
                        ["div", "weq", "n"],
                    ],
                    num_u,
                ],
                [
                    "pow",
                    [
                        "wsum",
                        ["add", "pB", ["div", spec["dw_w_sym"], "nB"]],
                        [
                            "@m",
                            ["abs", ["sub", ["@u", "xB"], ["@u", "Ha"]]],
                            ["abs", ["sub", ["@u", "xB"], ["@u", "La"]]],
                        ],
                    ],
                    "bsc",
                ],
            ],
            ["div", "kn", "n"],
        ],
        "ek": [
            "mul",
            "ww",
            [
                "wsum",
                ek_w,
                ["@m", ["sign", ["sub", "xB", "Ha"]], ["sign", ["sub", "xB", "La"]]],
            ],
        ],
        "secim": secim_obj,
        "egitim_hatasi": round(float(train_mse), 6),
    }


def fit_single_spec(spec: Dict[str, Any], D: Dict[str, Any], de_maxiter: int = 8, de_popsize: int = 3) -> Dict[str, Any]:
    t0 = time.time()
    idx = spec["free_idx"]
    ties = spec["ties"]
    bounds = [BOUNDS_14[i] for i in idx]
    rev_ties: Dict[int, List[int]] = {}
    for fk, fv in ties.items():
        if isinstance(fv, str) and fv.startswith("="):
            rev_ties.setdefault(int(fv[1:]), []).append(fk)

    def unpack(x: np.ndarray) -> np.ndarray:
        th = np.zeros(14, dtype=np.float64)
        for k, ii in enumerate(idx):
            th[ii] = x[k]
        for fk, fv in ties.items():
            th[fk] = th[int(fv[1:])] if isinstance(fv, str) else float(fv)
        return th

    def loss_only(x: np.ndarray) -> float:
        return forward_and_grad(
            unpack(x), D, use_c0=spec["use_c0"], dec_ws=spec["dec_ws"], use_b0=spec["use_b0"]
        )[0]

    def _spec_loss_and_grad(x: np.ndarray, mask: np.ndarray | None = None) -> Tuple[float, np.ndarray]:
        loss, g14, _ = forward_and_grad(
            unpack(x), D, use_c0=spec["use_c0"], dec_ws=spec["dec_ws"], use_b0=spec["use_b0"], mask=mask
        )
        gx = np.array([g14[ii] + sum(g14[fk] for fk in rev_ties.get(ii, [])) for ii in idx])
        return loss, gx

    x0_warm = np.array([INIT_14[i] for i in idx], dtype=np.float64)
    r_warm = minimize(
        lambda x: _spec_loss_and_grad(x, None),
        x0_warm,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 160, "ftol": 1e-14, "gtol": 1e-9},
    )
    res_de = differential_evolution(
        loss_only,
        bounds=bounds,
        maxiter=de_maxiter,
        popsize=de_popsize,
        mutation=(0.5, 1.0),
        recombination=0.8,
        seed=spec["seed"],
        polish=False,
        init="latinhypercube",
    )
    r_de_lbfgs = minimize(
        lambda x: _spec_loss_and_grad(x, None),
        res_de.x,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 160, "ftol": 1e-14, "gtol": 1e-9},
    )
    x_seed = r_warm.x if r_warm.fun <= r_de_lbfgs.fun else r_de_lbfgs.x
    r_powell = minimize(
        loss_only,
        x_seed,
        method="Powell",
        bounds=bounds,
        options={"maxfev": 140, "ftol": 1e-12, "xtol": 1e-7},
    )
    x_mid_best = r_powell.x if r_powell.fun <= loss_only(x_seed) else x_seed
    r_final = minimize(
        lambda x: _spec_loss_and_grad(x, None),
        x_mid_best,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 120, "ftol": 1e-15, "gtol": 1e-10},
    )
    x_opt = r_final.x if r_final.fun <= loss_only(x_mid_best) else x_mid_best
    train_mse = float(loss_only(x_opt))

    # Leak-free 5-fold out-of-fold cross-validation from neutral box midpoint
    n_obs = D["N"]
    rng = np.random.default_rng(20261206)
    folds = rng.permutation(n_obs) % 5
    oof = np.zeros(n_obs, dtype=np.float64)
    x0_neutral = np.array([0.5 * (lo + hi) for lo, hi in bounds], dtype=np.float64)
    for fk in range(5):
        tr_mask = folds != fk
        va_mask = folds == fk
        rk = minimize(
            lambda x: _spec_loss_and_grad(x, tr_mask),
            x0_neutral,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 110, "ftol": 1e-12},
        )
        oof[va_mask] = forward_and_grad(
            unpack(rk.x), D, use_c0=spec["use_c0"], dec_ws=spec["dec_ws"], use_b0=spec["use_b0"]
        )[2][va_mask]
    cv5_mse = float(np.mean((oof - D["y"]) ** 2))

    model_json = build_json_model(spec, x_opt, train_mse)
    return {
        "ad": spec["ad"],
        "train_mse": train_mse,
        "cv5_mse": cv5_mse,
        "elapsed_s": round(time.time() - t0, 2),
        "model": model_json,
    }


def run_pipeline(egitim_csv: str, cikti_json: str, de_maxiter: int = 8, de_popsize: int = 3) -> List[Dict[str, Any]]:
    if "gizli" in os.path.basename(egitim_csv).lower():
        raise ValueError("Security violation: access to gizli_sinama.csv is strictly prohibited.")
    veri = yp.csv_oku(egitim_csv)
    D = prepare_training_cache(veri)

    grad_err = float(
        _scipy_check_grad(
            lambda z: forward_and_grad(z, D, use_c0=True, dec_ws=True, use_b0=True)[0],
            lambda z: forward_and_grad(z, D, use_c0=True, dec_ws=True, use_b0=True)[1],
            INIT_14,
        )
    )
    if grad_err > 1e-6:
        raise RuntimeError(f"Analytical gradient check failed: {grad_err}")
    print(f"[GATE-1] Training data loaded (N={veri.N}), check_grad={grad_err:.2e}")

    results: List[Dict[str, Any]] = []
    models_out: List[Dict[str, Any]] = []
    for spec in MODEL_SPECS:
        rec = fit_single_spec(spec, D, de_maxiter=de_maxiter, de_popsize=de_popsize)
        m = rec["model"]
        dog = yp.puanla(m, veri)
        if not dog.get("gecerli"):
            raise RuntimeError(f"Invalid model {m['ad']}: {dog}")
        if abs(dog["mse"] - rec["train_mse"]) > 1e-8:
            raise RuntimeError(f"Interpreter mismatch on {m['ad']}: {dog['mse']} vs {rec['train_mse']}")
        if dog["dugum"] > 80 or dog["parametre"] > 12:
            raise RuntimeError(f"Complexity bound exceeded on {m['ad']}: {dog}")
        m["egitim_hatasi"] = round(float(dog["mse"]), 6)
        rec["dugum"] = int(dog["dugum"])
        rec["parametre"] = int(dog["parametre"])
        rec["derinlik"] = int(dog["derinlik"])
        rec["exact_mse"] = float(dog["mse"])
        results.append(rec)
        models_out.append(m)
        print(
            f"{m['ad']}: GECERLI mse={dog['mse']:.6f} (exact={dog['mse']:.8f}, cv5={rec['cv5_mse']:.8f}) "
            f"dugum={dog['dugum']} parametre={dog['parametre']} derinlik={dog['derinlik']} ({rec['elapsed_s']:.2f}s)"
        )

    payload = json.dumps(models_out, ensure_ascii=False, indent=2) + "\n"
    if chr(36) in payload:
        raise RuntimeError("Forbidden ASCII-36 byte detected in JSON payload.")
    with open(cikti_json, "w", encoding="utf-8") as fh:
        fh.write(payload)

    proc = subprocess.run(
        [sys.executable, os.path.join(KARAR_DIR, "yerel_puanla.py"), "puanla", cikti_json, "--veri", egitim_csv],
        capture_output=True,
        text=True,
        check=True,
    )
    print("\n[YEREL_PUANLA_CLI]")
    print(proc.stdout.strip())

    with open(HERE, "rb") as bf:
        raw_script = bf.read()
    with open(cikti_json, "rb") as jf:
        raw_json = jf.read()
    if 36 in raw_script or 36 in raw_json:
        raise RuntimeError("Forbidden ASCII-36 byte detected.")
    print(
        f"[AUDIT] script_sha256={hashlib.sha256(raw_script).hexdigest()} "
        f"json_sha256={hashlib.sha256(raw_json).hexdigest()} chr36=0"
    )
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="IS-KARAR-MODEL-01 2026-12-10 CPT-NeoAdd-BEAST optimizer")
    ap.add_argument("--veri", default=os.path.join(KARAR_DIR, "egitim.csv"))
    ap.add_argument("--cikti", default=os.path.join(KARAR_DIR, "karar_fsporkulubu9_20261210.json"))
    ap.add_argument("--de-maxiter", type=int, default=6)
    ap.add_argument("--de-popsize", type=int, default=3)
    args = ap.parse_args()
    run_pipeline(args.veri, args.cikti, args.de_maxiter, args.de_popsize)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
