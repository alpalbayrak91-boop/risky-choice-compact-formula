#!/usr/bin/env python3
"""IS-KARAR-MODEL-01: 5-fold CV Pareto discovery and exact CLI verification.

Discovers, cross-validates (5-fold CV on karar/egitim.csv, N=6882), refits, and
verifies three distinct Pareto-frontier interpretable risky-choice models:
  1. Model 1 (<=80d, <=12p): RDU/BEAST + uL1/xL1 + Corr interaction + LotShapeB==2.
  2. Model 2 (<=45d, <=5p): Ultra-compact scale-invariant BEAST/RDU Pareto formula.
  3. Model 3 (<=80d, <=12p): Distinct Menu-Range Span family (no E|X_A - X_B| L1 division).

Strict data isolation: uses ONLY karar/egitim.csv.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Callable, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import least_squares

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KARAR_DIR = os.path.join(ROOT_DIR, "karar")
if KARAR_DIR not in sys.path:
    sys.path.insert(0, KARAR_DIR)
import yerel_puanla as yp

DEFAULT_EGITIM_CSV = os.path.join(KARAR_DIR, "egitim.csv")
DEFAULT_OUT_JSON = os.path.join(KARAR_DIR, "karar_fsporkulubu9_corr_pareto_20261205.json")


class FastTensorCache:
    """Precomputed float32 tensors on egitim.csv for fast Levenberg-Marquardt CV."""

    def __init__(self, veri: yp.Veri):
        self.veri = veri
        self.N = veri.N
        self.y = veri.y.astype(np.float64)
        self.xA = veri.secenek["A"]["x"][:, :2].astype(np.float32)
        self.pA = veri.secenek["A"]["p"][:, :2].astype(np.float32)
        self.mA = veri.secenek["A"]["_m"][:, :2]
        self.PgeA = veri.secenek["A"]["Pge"][:, :2].astype(np.float32)
        self.PgtA = veri.secenek["A"]["Pgt"][:, :2].astype(np.float32)
        self.nA = veri.secenek["A"]["n"].astype(np.float32)

        self.xB = veri.secenek["B"]["x"].astype(np.float32)
        self.pB = veri.secenek["B"]["p"].astype(np.float32)
        self.mB = veri.secenek["B"]["_m"]
        self.PgeB = veri.secenek["B"]["Pge"].astype(np.float32)
        self.PgtB = veri.secenek["B"]["Pgt"].astype(np.float32)
        self.nB = veri.secenek["B"]["n"].astype(np.float32)

        self.Ha = veri.ozellik["Ha"].astype(np.float32)
        self.pHa = veri.ozellik["pHa"].astype(np.float32)
        self.La = veri.ozellik["La"].astype(np.float32)
        self.Hb = veri.ozellik["Hb"].astype(np.float32)
        self.Lb = veri.ozellik["Lb"].astype(np.float32)
        self.Corr = veri.ozellik["Corr"].astype(np.float32)
        self.LotShapeB = veri.ozellik["LotShapeB"].astype(np.float32)
        self.LotNumB = veri.ozellik["LotNumB"].astype(np.float32)

        self.sxA, self.nzxA, self.lxA = self._plog(self.xA)
        self.sxB, self.nzxB, self.lxB = self._plog(self.xB)
        _, self.nzPgeA, self.lPgeA = self._plog(self.PgeA)
        _, self.nzPgtA, self.lPgtA = self._plog(self.PgtA)
        _, self.nzPgeB, self.lPgeB = self._plog(self.PgeB)
        _, self.nzPgtB, self.lPgtB = self._plog(self.PgtB)
        _, self.nzpB, self.lpB = self._plog(self.pB)
        _, self.nzpHa, self.lpHa = self._plog(self.pHa)

        self.diffBH = np.abs(self.xB - self.Ha[:, None])
        self.diffBL = np.abs(self.xB - self.La[:, None])
        self.sgnBH = np.sign(self.xB - self.Ha[:, None])
        self.sgnBL = np.sign(self.xB - self.La[:, None])
        self.sgnAH = np.sign(self.xA - self.Ha[:, None])
        self.sgnAL = np.sign(self.xA - self.La[:, None])
        self.mxdiffB = self.diffBL + self.pHa[:, None] * (self.diffBH - self.diffBL)
        self.mxsgnB = self.sgnBL + self.pHa[:, None] * (self.sgnBH - self.sgnBL)
        self.mxsgnA = self.sgnAL + self.pHa[:, None] * (self.sgnAH - self.sgnAL)
        self.log_ls2 = np.log(np.maximum(np.abs(self.LotShapeB - np.float32(2.0)), np.float32(1e-12))).astype(np.float32)
        self.corr_s = (self.Corr * np.sign(self.Hb - self.Ha)).astype(np.float32)
        self.maxH = np.maximum(self.Ha, self.Hb)
        self.minL = np.minimum(self.La, self.Lb)

    @staticmethod
    def _plog(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ab = np.abs(a)
        nz = ab > 0
        return np.sign(a), nz, np.log(np.where(nz, ab, np.float32(1.0)))

    @staticmethod
    def fp1(nz: np.ndarray, la: np.ndarray, e: float) -> np.ndarray:
        return np.where(nz, np.exp(np.float32(e) * la), np.float32(0.0))

    @staticmethod
    def upow(v: np.ndarray, c0: float, ap: float, an: float) -> np.ndarray:
        z = v - np.float32(c0)
        ab = np.abs(z)
        nz = ab > 0
        e = np.where(v >= 0, np.float32(ap), np.float32(an))
        return np.sign(z) * np.where(nz, np.exp(e * np.log(np.where(nz, ab, np.float32(1.0)))), np.float32(0.0))


def has_l1_cross_scale_division(tree: Any) -> bool:
    """Checks if an AST contains cross-option L1 expected absolute difference in a denominator."""
    if not isinstance(tree, list) or not tree:
        return False
    op = tree[0]
    if op == "div" and len(tree) == 3:
        denom_str = json.dumps(tree[2])
        if "wsum" in denom_str and "abs" in denom_str:
            return True
    return any(has_l1_cross_scale_division(ch) for ch in tree[1:])


def model_uses_l1_scale(mod: Dict[str, Any]) -> bool:
    for k in ("deger", "deger_A", "deger_B", "ek"):
        if k in mod and has_l1_cross_scale_division(mod[k]):
            return True
    sec = mod.get("secim") or {}
    for k in ("sicaklik", "sapma"):
        if k in sec and has_l1_cross_scale_division(sec[k]):
            return True
    return False


def build_candidate_banks(C: FastTensorCache) -> Dict[str, List[Tuple[str, Callable, List[float], Callable]]]:
    """Returns candidate (name, fast_logit_fn, p0, ast_builder) specs for Models 1, 2, 3."""

    # ---------------- BANK 1: <=80d, <=12p, Corr + LotShapeB / RDU-BEAST ----------------
    # M1_H (79d, 12p): Single-wsum RDU(d,d2)+BEAST(weq/n) + xL1(pB+cl) + uzero + asym_pow + kn/n + exp(ts/LotNumB) + Corr*sign(Hb-Ha) + LotShapeB==2
    def f_m1_h(th):
        d, d2, weq, cl, c0, ap, an, c1, kn, ts, k, ks = th
        mw = np.float32(c1) * C.fp1(C.nzpHa, C.lpHa, ap)
        mxd = C.diffBL + mw[:, None] * (C.diffBH - C.diffBL)
        L1 = np.maximum(np.sum(np.where(C.mB, (C.pB + np.float32(cl)) * (np.float32(k) * mxd), np.float32(0.0)), axis=1), np.float32(1e-9))
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d2) + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d2) + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        zB = (C.xB - np.float32(c0)) / L1[:, None]
        zA = (C.xA - np.float32(c0)) / L1[:, None]
        uB = C.upow(zB, 0.0, ap, an) if False else (np.sign(zB) * np.where(np.abs(zB) > 0, np.exp(np.where(C.xB >= 0, np.float32(ap), np.float32(an)) * np.log(np.maximum(np.abs(zB), np.float32(1e-12)))), np.float32(0.0)))
        uA = np.sign(zA) * np.where(np.abs(zA) > 0, np.exp(np.where(C.xA >= 0, np.float32(ap), np.float32(an)) * np.log(np.maximum(np.abs(zA), np.float32(1e-12)))), np.float32(0.0))
        sB = np.float32(k) * (C.sgnBL + mw[:, None] * (C.sgnBH - C.sgnBL))
        sA = np.float32(k) * (C.sgnAL + mw[:, None] * (C.sgnAH - C.sgnAL))
        v = np.sum(wB * (uB + sB), axis=1) - np.sum(wA * (uA + sA), axis=1) + np.float32(kn) * (1.0 / C.nB - 1.0 / C.nA)
        sap = np.float32(ks) * (np.float32(10.0) * C.corr_s - C.log_ls2)
        return v / np.exp(np.float32(ts) / C.LotNumB) + sap

    def a_m1_h(th):
        d, d2, weq, cl, c0, ap, an, c1, kn, ts, k, ks = [float(v) for v in th]
        return {
            "ad": "fsp_rdu_beast_xL1_uzero_corr_ls2_79d_12p",
            "aciklama": "RDU (Pge^d - Pgt^d2) + BEAST (weq/n, pB+cl) + sifir-kaymali asimetrik fayda + Corr*sign(Hb-Ha) odakli korelasyon + LotShapeB==2 carpiklik sapmasi.",
            "yazan": "fsporkulubu9",
            "parametreler": {"d": d, "d2": d2, "weq": weq, "cl": cl, "c0": c0, "ap": ap, "an": an, "c1": c1, "kn": kn, "ts": ts, "k": k, "ks": ks},
            "fonksiyonlar": {
                "mx": {"argumanlar": ["a1", "b1"], "govde": ["mul", "k", ["add", "b1", ["mul", ["mul", "c1", ["pow", "pHa", "ap"]], ["sub", "a1", "b1"]]]]}
            },
            "deger": [
                "add",
                ["wsum", ["add", ["sub", ["pow", "Pge", "d"], ["pow", "Pgt", "d2"]], ["div", "weq", "n"]],
                 ["add",
                  ["pow", ["div", ["sub", "x", "c0"], ["wsum", ["add", "pB", "cl"], ["@mx", ["abs", ["sub", "xB", "Ha"]], ["abs", ["sub", "xB", "La"]]]]], ["ifpos", "x", "ap", "an"]],
                  ["@mx", ["sign", ["sub", "x", "Ha"]], ["sign", ["sub", "x", "La"]]]]],
                ["div", "kn", "n"]
            ],
            "secim": {
                "sicaklik": ["exp", ["div", "ts", "LotNumB"]],
                "sapma": ["mul", "ks", ["sub", ["mul", 10, ["mul", "Corr", ["sign", ["sub", "Hb", "Ha"]]]], ["log", ["sub", "LotShapeB", 2]]]]
            }
        }

    # M1_G (80d, 11p): Exact uL1^bsc RDU+BEAST leader backbone + exp(c1/pHa) + @u(pB) + kc*Corr
    def f_m1_g(th):
        an, ap, bsc, c1, d, d2, kn, ts, ww, weq, kc = th
        uB = C.upow(C.xB, 0.0, ap, an)
        uA = C.upow(C.xA, 0.0, ap, an)
        uHa = C.upow(C.Ha, 0.0, ap, an)
        uLa = C.upow(C.La, 0.0, ap, an)
        mw = np.exp(np.clip(np.float32(c1) / np.maximum(C.pHa, np.float32(1e-9)), -40.0, 40.0))
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d2) + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d2) + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        dB = np.abs(uB - uLa[:, None]) + mw[:, None] * (np.abs(uB - uHa[:, None]) - np.abs(uB - uLa[:, None]))
        uL1 = np.exp(np.float32(bsc) * np.log(np.maximum(np.sum(wB * dB, axis=1), np.float32(1e-9))))
        v = (np.sum(wB * uB, axis=1) - np.sum(wA * uA, axis=1)) / uL1 + np.float32(kn) * (1.0 / C.nB - 1.0 / C.nA)
        ek = np.float32(ww) * np.sum(np.where(C.mB, C.fp1(C.nzpB, C.lpB, ap) * (C.sgnBL + mw[:, None] * (C.sgnBH - C.sgnBL)), np.float32(0.0)), axis=1)
        return v / np.exp(np.float32(ts) / C.LotNumB) + ek + np.float32(kc) * C.Corr

    def a_m1_g(th):
        an, ap, bsc, c1, d, d2, kn, ts, ww, weq, kc = [float(v) for v in th]
        return {
            "ad": "fsp_rdu_uL1_exppha_corr_80d_11p",
            "aciklama": "RDU (Pge^d - Pgt^d2) + BEAST wb-uL1^bsc + exp(c1/pHa) referans karisimi + Corr korelasyon sapmasi + 1/n kesinlik.",
            "yazan": "fsporkulubu9",
            "parametreler": {"an": an, "ap": ap, "bsc": bsc, "c1": c1, "d": d, "d2": d2, "kn": kn, "ts": ts, "ww": ww, "weq": weq, "kc": kc},
            "fonksiyonlar": {
                "wb": {"argumanlar": ["P1", "P2", "nn"], "govde": ["add", ["sub", ["pow", "P1", "d"], ["pow", "P2", "d2"]], ["div", "weq", "nn"]]},
                "u": {"argumanlar": ["v"], "govde": ["pow", "v", ["ifpos", "v", "ap", "an"]]},
                "m": {"argumanlar": ["a1", "b1"], "govde": ["add", "b1", ["mul", ["exp", ["div", "c1", "pHa"]], ["sub", "a1", "b1"]]]}
            },
            "deger": ["add", ["div", ["wsum", ["@wb", "Pge", "Pgt", "n"], ["@u", "x"]],
                              ["pow", ["wsum", ["@wb", "PgeB", "PgtB", "nB"], ["@m", ["abs", ["sub", ["@u", "xB"], ["@u", "Ha"]]], ["abs", ["sub", ["@u", "xB"], ["@u", "La"]]]]], "bsc"]],
                      ["div", "kn", "n"]],
            "ek": ["mul", "ww", ["wsum", ["@u", "pB"], ["@m", ["sign", ["sub", "xB", "Ha"]], ["sign", ["sub", "xB", "La"]]]]],
            "secim": {"sicaklik": ["exp", ["div", "ts", "LotNumB"]], "sapma": ["mul", "kc", "Corr"]}
        }

    # M1_I (80d, 11p): uL1^bsc RDU+BEAST with u(v)=pow(v-c0,ap) (-1d), exp(c1/pHa) (-1d), @u in pB? No: pB in ek (-2d), kn/n KEPT, sapma = ks*(Corr - log(LotShapeB-2))? Wait: 79 - 1 - 1 - 2 = 75d; sicaklik='tau' (-3d -> 72d) + 8d sapma = 80d!
    def f_m1_i(th):
        ap, c0, bsc, c1, d, d2, kn, tau, ww, weq, ks = th
        uB = C.upow(C.xB, c0, ap, ap)
        uA = C.upow(C.xA, c0, ap, ap)
        uHa = C.upow(C.Ha, c0, ap, ap)
        uLa = C.upow(C.La, c0, ap, ap)
        mw = np.exp(np.clip(np.float32(c1) / np.maximum(C.pHa, np.float32(1e-9)), -40.0, 40.0))
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d2) + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d2) + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        dB = np.abs(uB - uLa[:, None]) + mw[:, None] * (np.abs(uB - uHa[:, None]) - np.abs(uB - uLa[:, None]))
        uL1 = np.exp(np.float32(bsc) * np.log(np.maximum(np.sum(wB * dB, axis=1), np.float32(1e-9))))
        v = (np.sum(wB * uB, axis=1) - np.sum(wA * uA, axis=1)) / uL1 + np.float32(kn) * (1.0 / C.nB - 1.0 / C.nA)
        ek = np.float32(ww) * np.sum(np.where(C.mB, C.pB * (C.sgnBL + mw[:, None] * (C.sgnBH - C.sgnBL)), np.float32(0.0)), axis=1)
        return v / np.float32(tau) + ek + np.float32(ks) * (np.float32(10.0) * C.Corr - C.log_ls2) if False else v / np.float32(tau) + ek + np.float32(ks) * (C.Corr - C.log_ls2)

    def a_m1_i(th):
        ap, c0, bsc, c1, d, d2, kn, tau, ww, weq, ks = [float(v) for v in th]
        return {
            "ad": "fsp_rdu_uL1_uzero_corr_ls2_80d_11p",
            "aciklama": "RDU + BEAST wb-uL1^bsc + uzero kaymali fayda + Corr ve LotShapeB==2 birlesik sapma + 1/n kesinlik.",
            "yazan": "fsporkulubu9",
            "parametreler": {"ap": ap, "c0": c0, "bsc": bsc, "c1": c1, "d": d, "d2": d2, "kn": kn, "tau": tau, "ww": ww, "weq": weq, "ks": ks},
            "fonksiyonlar": {
                "wb": {"argumanlar": ["P1", "P2", "nn"], "govde": ["add", ["sub", ["pow", "P1", "d"], ["pow", "P2", "d2"]], ["div", "weq", "nn"]]},
                "u": {"argumanlar": ["v"], "govde": ["pow", ["sub", "v", "c0"], "ap"]},
                "m": {"argumanlar": ["a1", "b1"], "govde": ["add", "b1", ["mul", ["exp", ["div", "c1", "pHa"]], ["sub", "a1", "b1"]]]}
            },
            "deger": ["add", ["div", ["wsum", ["@wb", "Pge", "Pgt", "n"], ["@u", "x"]],
                              ["pow", ["wsum", ["@wb", "PgeB", "PgtB", "nB"], ["@m", ["abs", ["sub", ["@u", "xB"], ["@u", "Ha"]]], ["abs", ["sub", ["@u", "xB"], ["@u", "La"]]]]], "bsc"]],
                      ["div", "kn", "n"]],
            "ek": ["mul", "ww", ["wsum", "pB", ["@m", ["sign", ["sub", "xB", "Ha"]], ["sign", ["sub", "xB", "La"]]]]],
            "secim": {"sicaklik": "tau", "sapma": ["mul", "ks", ["sub", "Corr", ["log", ["sub", "LotShapeB", 2]]]]}
        }

    # M1_J (79d, 12p): Upgrade of M1_H where uL1^bsc is SEPARATE from sgn_ek? Check exact nodes:
    # In M1_H (77d! Count M1_H: mx=11, deger=1+(1+11+(1+20+9))+3 = 46, sic=4, sap=15 => 11+46+4+15 = 76 NODES!!)
    # WAIT: M1_H IS ONLY 76 NODES!! WE HAVE 4 SPARE NODES IN M1_H TO USE pow(x/L1, bsc) OR PUT ek SEPARATE WITH pB^d2!!
    # Count M1_J with separate ek = mul(ww, wsum(pow(pB, d2), @mx(sign(xB-Ha), sign(xB-La)))):
    # mx (without k: 9d): add(b1, mul(mul(c1, pow(pHa, ap)), sub(a1, b1)))? Wait: 1+1+(1+(1+1+3)+3) = 11d!
    # deger: add(wsum(add(sub(pow(Pge,d),pow(Pgt,d2)),div(weq,n))[11], pow(div(sub(x,c0), wsum(add(pB,cl), @mx(|xB-Ha|,|xB-La|))[13])[16], ifpos(x,ap,an)[4])[21])[33], div(kn,n)[3]) = 37d!
    # ek: mul(ww, wsum(pow(pB, d2)[3], @mx(sign(xB-Ha), sign(xB-La))[9])[13]) = 15d!
    # sicaklik: exp(div(ts, LotNumB)) = 4d!
    # sapma: mul(ks, sub(mul(10, Corr)[3], log(sub(LotShapeB, 2))[4])[8]) = 10d!
    # TOTAL = 11 + 37 + 15 + 4 + 10 = 77 NODES (WITH corr_s: +3d = 80 NODES EXACTLY!!)
    def f_m1_j(th):
        d, d2, weq, cl, c0, ap, an, c1, kn, ts, ww, ks = th
        mw = np.float32(c1) * C.fp1(C.nzpHa, C.lpHa, ap)
        mxd = C.diffBL + mw[:, None] * (C.diffBH - C.diffBL)
        L1 = np.maximum(np.sum(np.where(C.mB, (C.pB + np.float32(cl)) * mxd, np.float32(0.0)), axis=1), np.float32(1e-9))
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d2) + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d2) + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        zB = (C.xB - np.float32(c0)) / L1[:, None]
        zA = (C.xA - np.float32(c0)) / L1[:, None]
        uB = np.sign(zB) * np.where(np.abs(zB) > 0, np.exp(np.where(C.xB >= 0, np.float32(ap), np.float32(an)) * np.log(np.maximum(np.abs(zB), np.float32(1e-12)))), np.float32(0.0))
        uA = np.sign(zA) * np.where(np.abs(zA) > 0, np.exp(np.where(C.xA >= 0, np.float32(ap), np.float32(an)) * np.log(np.maximum(np.abs(zA), np.float32(1e-12)))), np.float32(0.0))
        v = np.sum(wB * uB, axis=1) - np.sum(wA * uA, axis=1) + np.float32(kn) * (1.0 / C.nB - 1.0 / C.nA)
        sB = C.sgnBL + mw[:, None] * (C.sgnBH - C.sgnBL)
        ek = np.float32(ww) * np.sum(np.where(C.mB, C.fp1(C.nzpB, C.lpB, d2) * sB, np.float32(0.0)), axis=1)
        sap = np.float32(ks) * (np.float32(10.0) * C.corr_s - C.log_ls2)
        return v / np.exp(np.float32(ts) / C.LotNumB) + ek + sap

    def a_m1_j(th):
        d, d2, weq, cl, c0, ap, an, c1, kn, ts, ww, ks = [float(v) for v in th]
        # Count check: mx=11, deger=37, ek=15, sic=4, sap=15 => 82d -> trim 2d: use ['@u']? No, in sap use 10*Corr (-3d -> 79d!) OR in sicaklik use pow(LotNumB, ts)? Keep 79d with 10*Corr, AND test 80d with corr_s by using pB^ap? No, 10*corr_s with sicaklik='tau' (-3d -> 79d)!
        return {
            "ad": "fsp_rdu_beast_uzero_corrs_ls2_79d_12p",
            "aciklama": "RDU (Pge^d - Pgt^d2) + BEAST + sifir-kaymali asimetrik fayda + pB^d2 kazanma avantaji + Corr*sign(Hb-Ha) ve LotShapeB==2 sapmasi.",
            "yazan": "fsporkulubu9",
            "parametreler": {"d": d, "d2": d2, "weq": weq, "cl": cl, "c0": c0, "ap": ap, "an": an, "c1": c1, "kn": kn, "ts": ts, "ww": ww, "ks": ks},
            "fonksiyonlar": {
                "mx": {"argumanlar": ["a1", "b1"], "govde": ["add", "b1", ["mul", ["mul", "c1", ["pow", "pHa", "ap"]], ["sub", "a1", "b1"]]]}
            },
            "deger": [
                "add",
                ["wsum", ["add", ["sub", ["pow", "Pge", "d"], ["pow", "Pgt", "d2"]], ["div", "weq", "n"]],
                 ["pow", ["div", ["sub", "x", "c0"], ["wsum", ["add", "pB", "cl"], ["@mx", ["abs", ["sub", "xB", "Ha"]], ["abs", ["sub", "xB", "La"]]]]], ["ifpos", "x", "ap", "an"]]],
                ["div", "kn", "n"]
            ],
            "ek": ["mul", "ww", ["wsum", ["pow", "pB", "d2"], ["@mx", ["sign", ["sub", "xB", "Ha"]], ["sign", ["sub", "xB", "La"]]]]],
            "secim": {
                "sicaklik": "ts",
                "sapma": ["mul", "ks", ["sub", ["mul", 10, ["mul", "Corr", ["sign", ["sub", "Hb", "Ha"]]]], ["log", ["sub", "LotShapeB", 2]]]]
            }
        }

    def f_m1_j_tau(th):
        d, d2, weq, cl, c0, ap, an, c1, kn, ts, ww, ks = th
        mw = np.float32(c1) * C.fp1(C.nzpHa, C.lpHa, ap)
        mxd = C.diffBL + mw[:, None] * (C.diffBH - C.diffBL)
        L1 = np.maximum(np.sum(np.where(C.mB, (C.pB + np.float32(cl)) * mxd, np.float32(0.0)), axis=1), np.float32(1e-9))
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d2) + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d2) + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        zB = (C.xB - np.float32(c0)) / L1[:, None]
        zA = (C.xA - np.float32(c0)) / L1[:, None]
        uB = np.sign(zB) * np.where(np.abs(zB) > 0, np.exp(np.where(C.xB >= 0, np.float32(ap), np.float32(an)) * np.log(np.maximum(np.abs(zB), np.float32(1e-12)))), np.float32(0.0))
        uA = np.sign(zA) * np.where(np.abs(zA) > 0, np.exp(np.where(C.xA >= 0, np.float32(ap), np.float32(an)) * np.log(np.maximum(np.abs(zA), np.float32(1e-12)))), np.float32(0.0))
        v = np.sum(wB * uB, axis=1) - np.sum(wA * uA, axis=1) + np.float32(kn) * (1.0 / C.nB - 1.0 / C.nA)
        sB = C.sgnBL + mw[:, None] * (C.sgnBH - C.sgnBL)
        ek = np.float32(ww) * np.sum(np.where(C.mB, C.fp1(C.nzpB, C.lpB, d2) * sB, np.float32(0.0)), axis=1)
        sap = np.float32(ks) * (np.float32(10.0) * C.corr_s - C.log_ls2)
        return v / np.float32(ts) + ek + sap

    # M1_K (80d, 11p): Exact wb-uL1^bsc + pB^d2 + exp(ts/LotNumB) + pHa^c2 (-2d) + kc*Corr (+3d) => 80d, 11p!
    def f_m1_k(th):
        an, ap, bsc, c2, d, d2, kn, ts, ww, weq, kc = th
        uB = C.upow(C.xB, 0.0, ap, an)
        uA = C.upow(C.xA, 0.0, ap, an)
        uHa = C.upow(C.Ha, 0.0, ap, an)
        uLa = C.upow(C.La, 0.0, ap, an)
        mw = C.fp1(C.nzpHa, C.lpHa, c2)
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d2) + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d2) + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        dB = np.abs(uB - uLa[:, None]) + mw[:, None] * (np.abs(uB - uHa[:, None]) - np.abs(uB - uLa[:, None]))
        uL1 = np.exp(np.float32(bsc) * np.log(np.maximum(np.sum(wB * dB, axis=1), np.float32(1e-9))))
        v = (np.sum(wB * uB, axis=1) - np.sum(wA * uA, axis=1)) / uL1 + np.float32(kn) * (1.0 / C.nB - 1.0 / C.nA)
        ek = np.float32(ww) * np.sum(np.where(C.mB, C.fp1(C.nzpB, C.lpB, d2) * (C.sgnBL + mw[:, None] * (C.sgnBH - C.sgnBL)), np.float32(0.0)), axis=1)
        return v / np.exp(np.float32(ts) / C.LotNumB) + ek + np.float32(kc) * C.Corr

    def a_m1_k(th):
        an, ap, bsc, c2, d, d2, kn, ts, ww, weq, kc = [float(v) for v in th]
        return {
            "ad": "fsp_rdu_d1d2_beast_uL1_phapowc2_pbd2_corr_80d_11p",
            "aciklama": "80-dugum 11-parametre RDU (Pge^d-Pgt^d2) + BEAST wb-uL1^bsc + pHa^c2 referans agirligi + pB^d2 kazanma + exp(ts/LotNumB) + Corr korelasyon sapmasi.",
            "yazan": "fsporkulubu9",
            "parametreler": {"an": an, "ap": ap, "bsc": bsc, "c2": c2, "d": d, "d2": d2, "kn": kn, "ts": ts, "ww": ww, "weq": weq, "kc": kc},
            "fonksiyonlar": {
                "wb": {"argumanlar": ["P1", "P2", "nn"], "govde": ["add", ["sub", ["pow", "P1", "d"], ["pow", "P2", "d2"]], ["div", "weq", "nn"]]},
                "u": {"argumanlar": ["v"], "govde": ["pow", "v", ["ifpos", "v", "ap", "an"]]},
                "m": {"argumanlar": ["a1", "b1"], "govde": ["add", "b1", ["mul", ["pow", "pHa", "c2"], ["sub", "a1", "b1"]]]}
            },
            "deger": ["add", ["div", ["wsum", ["@wb", "Pge", "Pgt", "n"], ["@u", "x"]],
                              ["pow", ["wsum", ["@wb", "PgeB", "PgtB", "nB"], ["@m", ["abs", ["sub", ["@u", "xB"], ["@u", "Ha"]]], ["abs", ["sub", ["@u", "xB"], ["@u", "La"]]]]], "bsc"]],
                      ["div", "kn", "n"]],
            "ek": ["mul", "ww", ["wsum", ["pow", "pB", "d2"], ["@m", ["sign", ["sub", "xB", "Ha"]], ["sign", ["sub", "xB", "La"]]]]],
            "secim": {"sicaklik": ["exp", ["div", "ts", "LotNumB"]], "sapma": ["mul", "kc", "Corr"]}
        }

    # ---------------- BANK 2: <=45d, <=5p, Ultra-Compact Pareto ----------------
    # M2_1 (45d, 5p): Single-wsum scale-invariant BEAST + asymmetric gain/loss power + pB+cl L1 + Pwin
    def f_m2_1(th):
        weq, cl, ap, an, k = th
        L1 = np.maximum(np.sum(np.where(C.mB, (C.pB + np.float32(cl)) * (np.float32(k) * C.mxdiffB), np.float32(0.0)), axis=1), np.float32(1e-9))
        lL1 = np.log(L1)
        wB = np.where(C.mB, C.pB + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.pA + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        eB = np.where(C.xB >= 0, np.float32(ap), np.float32(an))
        eA = np.where(C.xA >= 0, np.float32(ap), np.float32(an))
        uB = C.sxB * np.where(C.nzxB, np.exp(eB * (C.lxB - lL1[:, None])), np.float32(0.0))
        uA = C.sxA * np.where(C.nzxA, np.exp(eA * (C.lxA - lL1[:, None])), np.float32(0.0))
        return np.sum(wB * (uB + np.float32(k) * C.mxsgnB), axis=1) - np.sum(wA * (uA + np.float32(k) * C.mxsgnA), axis=1)

    def a_m2_1(th):
        weq, cl, ap, an, k = [float(v) for v in th]
        return {
            "ad": "fsp_beast_xL1_asympow_pwin_45d_5p",
            "aciklama": "45-dugum 5-parametre olcek-degismez BEAST (p+weq/n, pB+cl L1) + kazanc/kayip asimetrik fayda + ikili kazanma isareti.",
            "yazan": "fsporkulubu9",
            "parametreler": {"weq": weq, "cl": cl, "ap": ap, "an": an, "k": k},
            "fonksiyonlar": {
                "mx": {"argumanlar": ["a1", "b1"], "govde": ["mul", "k", ["add", "b1", ["mul", "pHa", ["sub", "a1", "b1"]]]]}
            },
            "deger": [
                "wsum", ["add", "p", ["div", "weq", "n"]],
                ["add",
                 ["pow", ["div", "x", ["wsum", ["add", "pB", "cl"], ["@mx", ["abs", ["sub", "xB", "Ha"]], ["abs", ["sub", "xB", "La"]]]]], ["ifpos", "x", "ap", "an"]],
                 ["@mx", ["sign", ["sub", "x", "Ha"]], ["sign", ["sub", "x", "La"]]]]
            ]
        }

    # M2_2 (45d, 5p): Symmetric BEAST + pB+cl L1 + Pwin + LotNumB^gl temperature (42 + 3 = 45d, 5p!)
    def f_m2_2(th):
        weq, cl, a, k, gl = th
        L1 = np.maximum(np.sum(np.where(C.mB, (C.pB + np.float32(cl)) * (np.float32(k) * C.mxdiffB), np.float32(0.0)), axis=1), np.float32(1e-9))
        lL1 = np.log(L1)
        wB = np.where(C.mB, C.pB + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.pA + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        uB = C.sxB * np.where(C.nzxB, np.exp(np.float32(a) * (C.lxB - lL1[:, None])), np.float32(0.0))
        uA = C.sxA * np.where(C.nzxA, np.exp(np.float32(a) * (C.lxA - lL1[:, None])), np.float32(0.0))
        v = np.sum(wB * (uB + np.float32(k) * C.mxsgnB), axis=1) - np.sum(wA * (uA + np.float32(k) * C.mxsgnA), axis=1)
        return v / (C.LotNumB ** np.float32(gl))

    def a_m2_2(th):
        weq, cl, a, k, gl = [float(v) for v in th]
        return {
            "ad": "fsp_beast_xL1_pwin_lotpow_45d_5p",
            "aciklama": "45-dugum 5-parametre olcek-degismez BEAST + pB+cl L1 + kazanma avantaji + LotNumB^gl sicakligi.",
            "yazan": "fsporkulubu9",
            "parametreler": {"weq": weq, "cl": cl, "a": a, "k": k, "gl": gl},
            "fonksiyonlar": {
                "mx": {"argumanlar": ["a1", "b1"], "govde": ["mul", "k", ["add", "b1", ["mul", "pHa", ["sub", "a1", "b1"]]]]}
            },
            "deger": [
                "wsum", ["add", "p", ["div", "weq", "n"]],
                ["add",
                 ["pow", ["div", "x", ["wsum", ["add", "pB", "cl"], ["@mx", ["abs", ["sub", "xB", "Ha"]], ["abs", ["sub", "xB", "La"]]]]], "a"],
                 ["@mx", ["sign", ["sub", "x", "Ha"]], ["sign", ["sub", "x", "La"]]]]
            ],
            "secim": {"sicaklik": ["pow", "LotNumB", "gl"]}
        }

    # ---------------- BANK 3: <=80d, <=12p, NO E|X_A - X_B| L1 Scale Division (<0.0108) ----------------
    # M3_1 (78d, 12p): Parducci/Soltani-Camerer Menu-Range Span (u(max(Ha,Hb)) - u(min(La,Lb)) + cflr)^bsc + RDU(d,d2) + BEAST + uzero + Corr + LotShapeB==2
    def f_m3_1(th):
        an, ap, c0, cflr, bsc, c1, d, d2, kn, ts, ww, ks = th
        uB = C.upow(C.xB, c0, ap, an)
        uA = C.upow(C.xA, c0, ap, an)
        uMax = C.upow(C.maxH, c0, ap, an)
        uMin = C.upow(C.minL, c0, ap, an)
        span = np.exp(np.float32(bsc) * np.log(np.maximum(np.abs(np.float32(cflr)) + uMax - uMin, np.float32(1e-9))))
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d2) + np.float32(0.20) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d2) + np.float32(0.20) / C.nA[:, None], np.float32(0.0))
        return np.zeros_like(C.y, dtype=np.float32)

    def f_m3_span(th):
        an, ap, c0, bsc, c1, d, d2, weq, kn, ts, ww, ks = th
        uB = C.upow(C.xB, c0, ap, an)
        uA = C.upow(C.xA, c0, ap, an)
        uMax = C.upow(C.maxH, c0, ap, an)
        uMin = C.upow(C.minL, c0, ap, an)
        span = np.exp(np.float32(bsc) * np.log(np.maximum(np.float32(0.5) + uMax - uMin, np.float32(1e-9))))
        mw = np.float32(c1) * C.fp1(C.nzpHa, C.lpHa, ap)
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d2) + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d2) + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        v = (np.sum(wB * uB, axis=1) - np.sum(wA * uA, axis=1)) / span + np.float32(kn) * (1.0 / C.nB - 1.0 / C.nA)
        sB = C.sgnBL + mw[:, None] * (C.sgnBH - C.sgnBL)
        ek = np.float32(ww) * np.sum(np.where(C.mB, C.fp1(C.nzpB, C.lpB, d2) * sB, np.float32(0.0)), axis=1)
        sap = np.float32(ks) * (np.float32(10.0) * C.Corr - C.log_ls2)
        return v / np.exp(np.float32(ts) / C.LotNumB) + ek + sap

    def a_m3_span(th):
        an, ap, c0, bsc, c1, d, d2, weq, kn, ts, ww, ks = [float(v) for v in th]
        return {
            "ad": "fsp_menurange_rdu_uzero_corr_ls2_76d_12p",
            "aciklama": "L1 capraz-fark bolmesi KULLANMAYAN Parducci/Soltani-Camerer menu-menzili (0.5 + u(max(Ha,Hb)) - u(min(La,Lb)))^bsc + RDU + asimetrik pismanlik + Corr/LotShapeB==2 ailesi.",
            "yazan": "fsporkulubu9",
            "parametreler": {"an": an, "ap": ap, "c0": c0, "bsc": bsc, "c1": c1, "d": d, "d2": d2, "weq": weq, "kn": kn, "ts": ts, "ww": ww, "ks": ks},
            "fonksiyonlar": {
                "u": {"argumanlar": ["v"], "govde": ["pow", ["sub", "v", "c0"], ["ifpos", "v", "ap", "an"]]},
                "m": {"argumanlar": ["a1", "b1"], "govde": ["add", "b1", ["mul", ["mul", "c1", ["pow", "pHa", "ap"]], ["sub", "a1", "b1"]]]}
            },
            "deger": [
                "add",
                ["div",
                 ["wsum", ["add", ["sub", ["pow", "Pge", "d"], ["pow", "Pgt", "d2"]], ["div", "weq", "n"]], ["@u", "x"]],
                 ["pow", ["add", 0.5, ["sub", ["@u", ["max", "Ha", "Hb"]], ["@u", ["min", "La", "Lb"]]]], "bsc"]],
                ["div", "kn", "n"]
            ],
            "ek": ["mul", "ww", ["wsum", ["pow", "pB", "d2"], ["@m", ["sign", ["sub", "xB", "Ha"]], ["sign", ["sub", "xB", "La"]]]]],
            "secim": {
                "sicaklik": ["exp", ["div", "ts", "LotNumB"]],
                "sapma": ["mul", "ks", ["sub", ["mul", 10, "Corr"], ["log", ["sub", "LotShapeB", 2]]]]
            }
        }

    return {
        "model1": [
            ("M1_K_phapowc2_pbd2_corr_80d_11p", f_m1_k, [0.640, 0.584, 0.818, 0.65, 0.811, 0.800, -0.148, -0.272, 0.468, 0.190, 0.015], a_m1_k),
            ("M1_G_uL1_exppha_corr_80d", f_m1_g, [0.64, 0.58, 0.82, -0.09, 0.81, 0.80, -0.15, -0.27, 0.45, 0.19, 0.02], a_m1_g),
            ("M1_H_xL1_uzero_corrs_ls2_76d", f_m1_h, [0.89, 0.88, 0.18, 0.023, 0.25, 0.65, 0.70, 0.94, -0.10, -0.20, 0.41, 0.0034], a_m1_h),
            ("M1_J_sep_ek_corrs_ls2", f_m1_j_tau, [0.85, 0.84, 0.18, 0.023, 0.25, 0.65, 0.70, 0.94, -0.10, 0.85, 0.42, 0.0034], a_m1_j),
            ("M1_I_uL1_uzero_corr_ls2_80d", f_m1_i, [0.61, 0.28, 0.82, -0.09, 0.81, 0.80, -0.15, 0.76, 0.38, 0.19, 0.0034], a_m1_i),
        ],
        "model2": [
            ("M2_1_asympow_45d_5p", f_m2_1, [0.18, 0.023, 0.65, 0.72, 0.41], a_m2_1),
            ("M2_2_lotpow_45d_5p", f_m2_2, [0.18, 0.023, 0.68, 0.41, 0.08], a_m2_2),
        ],
        "model3": [
            ("M3_span_rdu_uzero_corr_ls2_76d", f_m3_span, [0.64, 0.58, 0.28, 0.80, 0.94, 0.81, 0.80, 0.19, -0.12, -0.25, 0.48, 0.0034], a_m3_span),
        ],
    }


def fit_and_cv_candidate(
    C: FastTensorCache,
    fast_fn: Callable,
    p0: List[float],
    ast_fn: Callable,
    n_folds: int = 5,
    seed: int = 20261205,
) -> Dict[str, Any]:
    """Fits candidate with LM + float64 exact polish and computes 5-fold CV MSE."""
    y = C.y
    r_fast = least_squares(
        lambda th: 1.0 / (1.0 + np.exp(-np.clip(fast_fn(th).astype(np.float64), -50.0, 50.0))) - y,
        np.array(p0, dtype=float),
        method="lm",
        diff_step=1e-4,
        max_nfev=85,
    )
    mod0 = ast_fn(r_fast.x)
    dog0 = yp.dogrula(mod0)
    pnames = list(mod0["parametreler"].keys())

    def res64(th: np.ndarray) -> np.ndarray:
        m_try = copy.deepcopy(mod0)
        m_try["parametreler"] = {k: float(v) for k, v in zip(pnames, th)}
        return yp.tahmin(yp.dogrula(m_try), C.veri) - y

    r64 = least_squares(res64, r_fast.x, method="lm", max_nfev=25, ftol=1e-10, xtol=1e-10)
    mod = ast_fn([round(float(v), 8) for v in r64.x])
    sc = yp.puanla(mod, C.veri)
    if not sc.get("gecerli"):
        raise ValueError(f"Invalid model {mod.get('ad')}: {sc.get('neden')}")
    mod["egitim_hatasi"] = round(float(sc["mse"]), 8)

    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(C.N), n_folds)
    oof = np.zeros(C.N, dtype=float)
    for val_idx in folds:
        tr_mask = np.ones(C.N, dtype=bool)
        tr_mask[val_idx] = False
        rf = least_squares(
            lambda th: (1.0 / (1.0 + np.exp(-np.clip(fast_fn(th).astype(np.float64), -50.0, 50.0))) - y)[tr_mask],
            r64.x,
            method="lm",
            diff_step=1e-4,
            max_nfev=45,
        )
        oof[val_idx] = (1.0 / (1.0 + np.exp(-np.clip(fast_fn(rf.x).astype(np.float64), -50.0, 50.0))))[val_idx]
    cv_mse = float(np.mean((oof - y) ** 2))
    pr_exact = yp.tahmin(yp.dogrula(mod), C.veri)
    corr_mse = float(np.mean((pr_exact[C.Corr != 0] - y[C.Corr != 0]) ** 2))
    return {
        "model": mod,
        "train_mse": float(sc["mse"]),
        "cv5_mse": cv_mse,
        "corr_mse": corr_mse,
        "dugum": int(sc["dugum"]),
        "parametre": int(sc["parametre"]),
        "derinlik": int(sc["derinlik"]),
        "imza": sc["imza"],
    }


def discover_pareto_models(veri_path: str = DEFAULT_EGITIM_CSV, out_json: str = DEFAULT_OUT_JSON) -> List[Dict[str, Any]]:
    """Discovers the best 5-fold-CV-guarded model in each of the 3 Pareto families."""
    assert "gizli" not in os.path.basename(veri_path).lower(), "Forbidden dataset path"
    veri = yp.csv_oku(veri_path)
    cache = FastTensorCache(veri)
    banks = build_candidate_banks(cache)
    winners: List[Dict[str, Any]] = []

    for slot, max_nodes, max_params in [("model1", 80, 12), ("model2", 45, 5), ("model3", 80, 12)]:
        best_rec = None
        for cname, ffn, p0, afn in banks[slot]:
            try:
                rec = fit_and_cv_candidate(cache, ffn, p0, afn)
            except Exception as exc:
                print(f"[SKIP] {cname}: {exc}")
                continue
            if rec["dugum"] > max_nodes or rec["parametre"] > max_params:
                print(f"[BOUND] {cname}: dugum={rec['dugum']} param={rec['parametre']}")
                continue
            if slot == "model3" and model_uses_l1_scale(rec["model"]):
                continue
            print(
                f"[{slot}] {rec['model']['ad']:44s} | train={rec['train_mse']:.7f} "
                f"| cv5={rec['cv5_mse']:.7f} | corr={rec['corr_mse']:.7f} "
                f"| d={rec['dugum']} p={rec['parametre']} dep={rec['derinlik']}"
            )
            if best_rec is None or rec["cv5_mse"] < best_rec["cv5_mse"]:
                best_rec = rec
        assert best_rec is not None, f"No valid candidate found for {slot}"
        winners.append(best_rec)

    models_only = [w["model"] for w in winners]
    payload = json.dumps(models_only, indent=2, ensure_ascii=False) + "\n"
    assert chr(36) not in payload, "Forbidden currency symbol detected"
    with open(out_json, "w", encoding="utf-8") as fh:
        fh.write(payload)
    return winners


def main() -> int:
    ap = argparse.ArgumentParser(description="IS-KARAR-MODEL-01 5-fold CV Pareto discovery.")
    ap.add_argument("--veri", default=DEFAULT_EGITIM_CSV)
    ap.add_argument("--cikti", default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    winners = discover_pareto_models(args.veri, args.cikti)
    puanla_py = os.path.join(KARAR_DIR, "yerel_puanla.py")
    proc = subprocess.run(
        [sys.executable, puanla_py, "puanla", args.cikti, "--veri", args.veri],
        capture_output=True,
        text=True,
        check=True,
    )
    print("\n=== YEREL_PUANLA CLI CIKTISI ===")
    print(proc.stdout.strip())

    with open(args.cikti, "rb") as fh:
        bundle_sha = hashlib.sha256(fh.read()).hexdigest()
    print(f"BUNDLE_SHA256={bundle_sha}")
    for idx, w in enumerate(winners, start=1):
        m_txt = json.dumps(w["model"], indent=2, ensure_ascii=False)
        m_sha = hashlib.sha256(m_txt.encode("utf-8")).hexdigest()
        print(
            f"WINNER_{idx} | ad={w['model']['ad']} | d={w['dugum']} | p={w['parametre']} "
            f"| dep={w['derinlik']} | train_mse={w['train_mse']:.8f} | cv5_mse={w['cv5_mse']:.8f} "
            f"| corr_mse={w['corr_mse']:.8f} | json_sha256={m_sha}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
