#!/usr/bin/env python3
"""IS-KARAR-MODEL-01: <=70d/<=8p Pareto agaclari kesif ve 5-katli CV dogrulama araci.

Kesfedilen ve karar/egitim.csv (N=6882) uzerinde 5-katli capraz dogrulamayla
(5-fold CV) test edilen 3 farkli yorumlanabilir Pareto karar ailesi:
  1. Model 1 (<=70d, <=8p): RDU + neo-additif uL1^bsc + Corr ve LotShapeB==2 (<0.00940 MSE).
  2. Model 2 (<=60d, <=7p): Orta-kompakt tek-wsum RDU + BEAST uL1^bsc (<0.00960 MSE).
  3. Model 3 (<=50d, <=6p): Ultra-kompakt odeme-uzayi RDU + BEAST xL1 (<0.00985 MSE).

Veri yalitimi: YALNIZCA karar/egitim.csv okunur.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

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
DEFAULT_OUT_JSON = os.path.join(KARAR_DIR, "karar_fsporkulubu9_70d_8p_20261206.json")


class FastTensorCache:
    """karar/egitim.csv uzerinde hizli Levenberg-Marquardt uyumu icin on-hesapli tensorler."""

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
        self.Corr = veri.ozellik["Corr"].astype(np.float32)
        self.LotShapeB = veri.ozellik["LotShapeB"].astype(np.float32)
        self.LotNumB = veri.ozellik["LotNumB"].astype(np.float32)

        self.sxA, self.nzxA, self.lxA = self._plog(self.xA)
        self.sxB, self.nzxB, self.lxB = self._plog(self.xB)
        self.sHa, self.nzHa, self.lHa = self._plog(self.Ha)
        self.sLa, self.nzLa, self.lLa = self._plog(self.La)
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
        self.log_ls2 = np.log(
            np.maximum(np.abs(self.LotShapeB - np.float32(2.0)), np.float32(1e-12))
        ).astype(np.float32)

    @staticmethod
    def _plog(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ab = np.abs(a)
        nz = ab > 0
        return np.sign(a), nz, np.log(np.where(nz, ab, np.float32(1.0)))

    @staticmethod
    def fp1(nz: np.ndarray, la: np.ndarray, e: float) -> np.ndarray:
        return np.where(nz, np.exp(np.float32(e) * la), np.float32(0.0))

    def u_vec(self, ap: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.sxB * self.fp1(self.nzxB, self.lxB, ap),
            self.sxA * self.fp1(self.nzxA, self.lxA, ap),
            self.sHa * self.fp1(self.nzHa, self.lHa, ap),
            self.sLa * self.fp1(self.nzLa, self.lLa, ap),
        )


def build_candidate_banks(
    C: FastTensorCache,
) -> Dict[str, List[Tuple[str, Callable, List[float], Callable]]]:
    """3 Pareto yuvasi icin (ad, hizli_lojit_fn, baslangic_p0, ast_uretici) aday bankasi."""

    # ---------------- YUVA 1: <=70d, <=8p, RDU + uL1^bsc + Corr & LotShapeB==2 ----------------
    def f_m1_1(th: np.ndarray) -> np.ndarray:
        ap, bsc, c1, cl, d, ww, weq, ks = th
        uB, uA, uHa, uLa = C.u_vec(ap)
        mw = np.float32(c1) * C.fp1(C.nzpHa, C.lpHa, ap)
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d) + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d) + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        dw = np.where(C.mB, C.pB + np.float32(cl), np.float32(0.0))
        dB = np.abs(uB - uLa[:, None]) + mw[:, None] * (np.abs(uB - uHa[:, None]) - np.abs(uB - uLa[:, None]))
        uL1 = np.exp(np.float32(bsc) * np.log(np.maximum(np.sum(dw * dB, axis=1), np.float32(1e-9))))
        v = (np.sum(wB * uB, axis=1) - np.sum(wA * uA, axis=1)) / uL1
        ek = np.float32(ww) * np.sum(
            np.where(C.mB, C.fp1(C.nzpB, C.lpB, ap) * (C.sgnBL + mw[:, None] * (C.sgnBH - C.sgnBL)), np.float32(0.0)),
            axis=1,
        )
        return v + ek + np.float32(ks) * (C.Corr - C.log_ls2)

    def a_m1_1(th: List[float]) -> Dict[str, Any]:
        ap, bsc, c1, cl, d, ww, weq, ks = [float(v) for v in th]
        return {
            "ad": "fsp_rdu_neoadd_uL1_corr_ls2_70d_8p",
            "aciklama": "70-dugum 8-parametre tek-uslu RDU (Pge^d-Pgt^d+weq/n) + neo-additif alt-kesinlik (c1*pHa^ap) + BEAST tabanli (pB+cl) uL1^bsc yayilim bolmesi + u(pB) baskinlik isareti + Corr ve LotShapeB==2 yapisal sapmasi.",
            "yazan": "fsporkulubu9",
            "parametreler": {"ap": ap, "bsc": bsc, "c1": c1, "cl": cl, "d": d, "ww": ww, "weq": weq, "ks": ks},
            "fonksiyonlar": {
                "u": {"argumanlar": ["v"], "govde": ["pow", "v", "ap"]},
                "m": {"argumanlar": ["a1", "b1"], "govde": ["add", "b1", ["mul", ["mul", "c1", ["pow", "pHa", "ap"]], ["sub", "a1", "b1"]]]},
            },
            "deger": [
                "div",
                ["wsum", ["add", ["sub", ["pow", "Pge", "d"], ["pow", "Pgt", "d"]], ["div", "weq", "n"]], ["@u", "x"]],
                ["pow", ["wsum", ["add", "pB", "cl"], ["@m", ["abs", ["sub", ["@u", "xB"], ["@u", "Ha"]]], ["abs", ["sub", ["@u", "xB"], ["@u", "La"]]]]], "bsc"],
            ],
            "ek": ["mul", "ww", ["wsum", ["@u", "pB"], ["@m", ["sign", ["sub", "xB", "Ha"]], ["sign", ["sub", "xB", "La"]]]]],
            "secim": {"sapma": ["mul", "ks", ["sub", "Corr", ["log", ["sub", "LotShapeB", 2]]]]},
        }

    def f_m1_2(th: np.ndarray) -> np.ndarray:
        ap, bsc, c1, d, tau, ww, weq, ks = th
        uB, uA, uHa, uLa = C.u_vec(ap)
        mw = np.float32(c1) * C.fp1(C.nzpHa, C.lpHa, ap)
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d) + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d) + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        dw = np.where(C.mB, C.fp1(C.nzpB, C.lpB, ap), np.float32(0.0))
        dB = np.abs(uB - uLa[:, None]) + mw[:, None] * (np.abs(uB - uHa[:, None]) - np.abs(uB - uLa[:, None]))
        uL1 = np.exp(np.float32(bsc) * np.log(np.maximum(np.sum(dw * dB, axis=1), np.float32(1e-9))))
        v = (np.sum(wB * uB, axis=1) - np.sum(wA * uA, axis=1)) / uL1
        ek = np.float32(ww) * np.sum(
            np.where(C.mB, C.fp1(C.nzpB, C.lpB, ap) * (C.sgnBL + mw[:, None] * (C.sgnBH - C.sgnBL)), np.float32(0.0)),
            axis=1,
        )
        return v / np.float32(tau) + ek + np.float32(ks) * (C.Corr - C.log_ls2)

    def a_m1_2(th: List[float]) -> Dict[str, Any]:
        ap, bsc, c1, d, tau, ww, weq, ks = [float(v) for v in th]
        return {
            "ad": "fsp_rdu_neoadd_upB_tau_corr_ls2_70d_8p",
            "aciklama": "70-dugum 8-parametre RDU + neo-additif c1*pHa^ap + u(pB) agirlikli uL1^bsc + tau sicakligi + Corr ve LotShapeB==2 sapmasi.",
            "yazan": "fsporkulubu9",
            "parametreler": {"ap": ap, "bsc": bsc, "c1": c1, "d": d, "tau": tau, "ww": ww, "weq": weq, "ks": ks},
            "fonksiyonlar": {
                "u": {"argumanlar": ["v"], "govde": ["pow", "v", "ap"]},
                "m": {"argumanlar": ["a1", "b1"], "govde": ["add", "b1", ["mul", ["mul", "c1", ["pow", "pHa", "ap"]], ["sub", "a1", "b1"]]]},
            },
            "deger": [
                "div",
                ["wsum", ["add", ["sub", ["pow", "Pge", "d"], ["pow", "Pgt", "d"]], ["div", "weq", "n"]], ["@u", "x"]],
                ["pow", ["wsum", ["@u", "pB"], ["@m", ["abs", ["sub", ["@u", "xB"], ["@u", "Ha"]]], ["abs", ["sub", ["@u", "xB"], ["@u", "La"]]]]], "bsc"],
            ],
            "ek": ["mul", "ww", ["wsum", ["@u", "pB"], ["@m", ["sign", ["sub", "xB", "Ha"]], ["sign", ["sub", "xB", "La"]]]]],
            "secim": {"sicaklik": "tau", "sapma": ["mul", "ks", ["sub", "Corr", ["log", ["sub", "LotShapeB", 2]]]]},
        }

    def f_m1_3(th: np.ndarray) -> np.ndarray:
        ap, bsc, c1, cl, d, ww, weq, ks = th
        uB, uA, uHa, uLa = C.u_vec(ap)
        mw = np.float32(c1) * C.fp1(C.nzpHa, C.lpHa, ap)
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d) + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d) + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        dw = np.where(C.mB, C.pB + np.float32(cl), np.float32(0.0))
        dB = np.abs(uB - uLa[:, None]) + mw[:, None] * (np.abs(uB - uHa[:, None]) - np.abs(uB - uLa[:, None]))
        uL1 = np.exp(np.float32(bsc) * np.log(np.maximum(np.sum(dw * dB, axis=1), np.float32(1e-9))))
        sB = np.float32(ww) * (C.sgnBL + mw[:, None] * (C.sgnBH - C.sgnBL))
        sA = np.float32(ww) * (C.sgnAL + mw[:, None] * (C.sgnAH - C.sgnAL))
        v = (np.sum(wB * uB, axis=1) - np.sum(wA * uA, axis=1)) / uL1 + np.sum(wB * sB, axis=1) - np.sum(wA * sA, axis=1)
        return v + np.float32(ks) * (np.float32(10.0) * C.Corr - C.log_ls2)

    def a_m1_3(th: List[float]) -> Dict[str, Any]:
        ap, bsc, c1, cl, d, ww, weq, ks = [float(v) for v in th]
        return {
            "ad": "fsp_rdu_neoadd_uL1_merged_corr10_70d_8p",
            "aciklama": "70-dugum 8-parametre tek-wsum birlesik RDU + neo-additif c1*pHa^ap + (pB+cl) uL1^bsc + 10*Corr ve LotShapeB==2 sapmasi.",
            "yazan": "fsporkulubu9",
            "parametreler": {"ap": ap, "bsc": bsc, "c1": c1, "cl": cl, "d": d, "ww": ww, "weq": weq, "ks": ks},
            "fonksiyonlar": {
                "u": {"argumanlar": ["v"], "govde": ["pow", "v", "ap"]},
                "m": {"argumanlar": ["a1", "b1"], "govde": ["add", "b1", ["mul", ["mul", "c1", ["pow", "pHa", "ap"]], ["sub", "a1", "b1"]]]},
            },
            "deger": [
                "wsum",
                ["add", ["sub", ["pow", "Pge", "d"], ["pow", "Pgt", "d"]], ["div", "weq", "n"]],
                [
                    "add",
                    ["div", ["@u", "x"], ["pow", ["wsum", ["add", "pB", "cl"], ["@m", ["abs", ["sub", ["@u", "xB"], ["@u", "Ha"]]], ["abs", ["sub", ["@u", "xB"], ["@u", "La"]]]]], "bsc"]],
                    ["mul", "ww", ["@m", ["sign", ["sub", "x", "Ha"]], ["sign", ["sub", "x", "La"]]]],
                ],
            ],
            "secim": {"sapma": ["mul", "ks", ["sub", ["mul", 10, "Corr"], ["log", ["sub", "LotShapeB", 2]]]]},
        }

    # ---------------- YUVA 2: <=60d, <=7p, Orta-Kompakt RDU/BEAST Pareto ----------------
    def f_m2_1(th: np.ndarray) -> np.ndarray:
        ap, bsc, c1, cl, d, ww, weq = th
        uB, uA, uHa, uLa = C.u_vec(ap)
        mw = np.float32(c1) * C.fp1(C.nzpHa, C.lpHa, ap)
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d) + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d) + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        dw = np.where(C.mB, C.pB + np.float32(cl), np.float32(0.0))
        dB = np.abs(uB - uLa[:, None]) + mw[:, None] * (np.abs(uB - uHa[:, None]) - np.abs(uB - uLa[:, None]))
        uL1 = np.exp(np.float32(bsc) * np.log(np.maximum(np.sum(dw * dB, axis=1), np.float32(1e-9))))
        sB = np.float32(ww) * (C.sgnBL + mw[:, None] * (C.sgnBH - C.sgnBL))
        sA = np.float32(ww) * (C.sgnAL + mw[:, None] * (C.sgnAH - C.sgnAL))
        return (np.sum(wB * uB, axis=1) - np.sum(wA * uA, axis=1)) / uL1 + np.sum(wB * sB, axis=1) - np.sum(wA * sA, axis=1)

    def a_m2_1(th: List[float]) -> Dict[str, Any]:
        ap, bsc, c1, cl, d, ww, weq = [float(v) for v in th]
        return {
            "ad": "fsp_rdu_neoadd_uL1_merged_60d_7p",
            "aciklama": "60-dugum 7-parametre tek-wsum orta-kompakt RDU (Pge^d-Pgt^d+weq/n) + neo-additif alt-kesinlik (c1*pHa^ap) + BEAST (pB+cl) uL1^bsc + sira-agirlikli baskinlik isareti.",
            "yazan": "fsporkulubu9",
            "parametreler": {"ap": ap, "bsc": bsc, "c1": c1, "cl": cl, "d": d, "ww": ww, "weq": weq},
            "fonksiyonlar": {
                "u": {"argumanlar": ["v"], "govde": ["pow", "v", "ap"]},
                "m": {"argumanlar": ["a1", "b1"], "govde": ["add", "b1", ["mul", ["mul", "c1", ["pow", "pHa", "ap"]], ["sub", "a1", "b1"]]]},
            },
            "deger": [
                "wsum",
                ["add", ["sub", ["pow", "Pge", "d"], ["pow", "Pgt", "d"]], ["div", "weq", "n"]],
                [
                    "add",
                    ["div", ["@u", "x"], ["pow", ["wsum", ["add", "pB", "cl"], ["@m", ["abs", ["sub", ["@u", "xB"], ["@u", "Ha"]]], ["abs", ["sub", ["@u", "xB"], ["@u", "La"]]]]], "bsc"]],
                    ["mul", "ww", ["@m", ["sign", ["sub", "x", "Ha"]], ["sign", ["sub", "x", "La"]]]],
                ],
            ],
        }

    def f_m2_2(th: np.ndarray) -> np.ndarray:
        ap, bsc, c2, cl, d, ww, weq = th
        uB, uA, uHa, uLa = C.u_vec(ap)
        mw = C.fp1(C.nzpHa, C.lpHa, c2)
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d) + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d) + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        dw = np.where(C.mB, C.pB + np.float32(cl), np.float32(0.0))
        dB = np.abs(uB - uLa[:, None]) + mw[:, None] * (np.abs(uB - uHa[:, None]) - np.abs(uB - uLa[:, None]))
        uL1 = np.exp(np.float32(bsc) * np.log(np.maximum(np.sum(dw * dB, axis=1), np.float32(1e-9))))
        v = (np.sum(wB * uB, axis=1) - np.sum(wA * uA, axis=1)) / uL1
        ek = np.float32(ww) * np.sum(
            np.where(C.mB, C.fp1(C.nzpB, C.lpB, ap) * (C.sgnBL + mw[:, None] * (C.sgnBH - C.sgnBL)), np.float32(0.0)),
            axis=1,
        )
        return v + ek

    def a_m2_2(th: List[float]) -> Dict[str, Any]:
        ap, bsc, c2, cl, d, ww, weq = [float(v) for v in th]
        return {
            "ad": "fsp_rdu_phapow_uL1_sep_60d_7p",
            "aciklama": "60-dugum 7-parametre ayrik-ek RDU + pHa^c2 referans egriligi + (pB+cl) uL1^bsc + u(pB) kazanma avantaji.",
            "yazan": "fsporkulubu9",
            "parametreler": {"ap": ap, "bsc": bsc, "c2": c2, "cl": cl, "d": d, "ww": ww, "weq": weq},
            "fonksiyonlar": {
                "u": {"argumanlar": ["v"], "govde": ["pow", "v", "ap"]},
                "m": {"argumanlar": ["a1", "b1"], "govde": ["add", "b1", ["mul", ["pow", "pHa", "c2"], ["sub", "a1", "b1"]]]},
            },
            "deger": [
                "div",
                ["wsum", ["add", ["sub", ["pow", "Pge", "d"], ["pow", "Pgt", "d"]], ["div", "weq", "n"]], ["@u", "x"]],
                ["pow", ["wsum", ["add", "pB", "cl"], ["@m", ["abs", ["sub", ["@u", "xB"], ["@u", "Ha"]]], ["abs", ["sub", ["@u", "xB"], ["@u", "La"]]]]], "bsc"],
            ],
            "ek": ["mul", "ww", ["wsum", ["@u", "pB"], ["@m", ["sign", ["sub", "xB", "Ha"]], ["sign", ["sub", "xB", "La"]]]]],
        }

    # ---------------- YUVA 3: <=50d, <=6p, Ultra-Kompakt RDU + BEAST Pareto ----------------
    def f_m3_1(th: np.ndarray) -> np.ndarray:
        d, weq, cl, ap, k, tau = th
        L1 = np.maximum(
            np.sum(np.where(C.mB, (C.pB + np.float32(cl)) * (np.float32(k) * C.mxdiffB), np.float32(0.0)), axis=1),
            np.float32(1e-9),
        )
        lL1 = np.log(L1)
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d) + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d) + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        uB = C.sxB * np.where(C.nzxB, np.exp(np.float32(ap) * (C.lxB - lL1[:, None])), np.float32(0.0))
        uA = C.sxA * np.where(C.nzxA, np.exp(np.float32(ap) * (C.lxA - lL1[:, None])), np.float32(0.0))
        v = np.sum(wB * (uB + np.float32(k) * C.mxsgnB), axis=1) - np.sum(wA * (uA + np.float32(k) * C.mxsgnA), axis=1)
        return v / np.float32(tau)

    def a_m3_1(th: List[float]) -> Dict[str, Any]:
        d, weq, cl, ap, k, tau = [float(v) for v in th]
        return {
            "ad": "fsp_rdu_beast_xL1_tau_49d_6p",
            "aciklama": "49-dugum 6-parametre ultra-kompakt olcek-degismez odeme-uzayi RDU (Pge^d-Pgt^d+weq/n) + BEAST (pB+cl) xL1 + baskinlik isareti + tau sicakligi.",
            "yazan": "fsporkulubu9",
            "parametreler": {"d": d, "weq": weq, "cl": cl, "ap": ap, "k": k, "tau": tau},
            "fonksiyonlar": {
                "mx": {"argumanlar": ["a1", "b1"], "govde": ["mul", "k", ["add", "b1", ["mul", "pHa", ["sub", "a1", "b1"]]]]},
            },
            "deger": [
                "wsum",
                ["add", ["sub", ["pow", "Pge", "d"], ["pow", "Pgt", "d"]], ["div", "weq", "n"]],
                [
                    "add",
                    ["pow", ["div", "x", ["wsum", ["add", "pB", "cl"], ["@mx", ["abs", ["sub", "xB", "Ha"]], ["abs", ["sub", "xB", "La"]]]]], "ap"],
                    ["@mx", ["sign", ["sub", "x", "Ha"]], ["sign", ["sub", "x", "La"]]],
                ],
            ],
            "secim": {"sicaklik": "tau"},
        }

    def f_m3_2(th: np.ndarray) -> np.ndarray:
        d, d2, weq, cl, ap, k = th
        mw = C.fp1(C.nzpHa, C.lpHa, ap)
        mxd = C.diffBL + mw[:, None] * (C.diffBH - C.diffBL)
        L1 = np.maximum(
            np.sum(np.where(C.mB, (C.pB + np.float32(cl)) * (np.float32(k) * mxd), np.float32(0.0)), axis=1),
            np.float32(1e-9),
        )
        lL1 = np.log(L1)
        wB = np.where(C.mB, C.fp1(C.nzPgeB, C.lPgeB, d) - C.fp1(C.nzPgtB, C.lPgtB, d2) + np.float32(weq) / C.nB[:, None], np.float32(0.0))
        wA = np.where(C.mA, C.fp1(C.nzPgeA, C.lPgeA, d) - C.fp1(C.nzPgtA, C.lPgtA, d2) + np.float32(weq) / C.nA[:, None], np.float32(0.0))
        uB = C.sxB * np.where(C.nzxB, np.exp(np.float32(ap) * (C.lxB - lL1[:, None])), np.float32(0.0))
        uA = C.sxA * np.where(C.nzxA, np.exp(np.float32(ap) * (C.lxA - lL1[:, None])), np.float32(0.0))
        sB = np.float32(k) * (C.sgnBL + mw[:, None] * (C.sgnBH - C.sgnBL))
        sA = np.float32(k) * (C.sgnAL + mw[:, None] * (C.sgnAH - C.sgnAL))
        return np.sum(wB * (uB + sB), axis=1) - np.sum(wA * (uA + sA), axis=1)

    def a_m3_2(th: List[float]) -> Dict[str, Any]:
        d, d2, weq, cl, ap, k = [float(v) for v in th]
        return {
            "ad": "fsp_rdu_d1d2_beast_xL1_phapow_50d_6p",
            "aciklama": "50-dugum 6-parametre cift-uslu RDU (Pge^d-Pgt^d2+weq/n) + pHa^ap referans agirlikli BEAST xL1.",
            "yazan": "fsporkulubu9",
            "parametreler": {"d": d, "d2": d2, "weq": weq, "cl": cl, "ap": ap, "k": k},
            "fonksiyonlar": {
                "mx": {"argumanlar": ["a1", "b1"], "govde": ["mul", "k", ["add", "b1", ["mul", ["pow", "pHa", "ap"], ["sub", "a1", "b1"]]]]},
            },
            "deger": [
                "wsum",
                ["add", ["sub", ["pow", "Pge", "d"], ["pow", "Pgt", "d2"]], ["div", "weq", "n"]],
                [
                    "add",
                    ["pow", ["div", "x", ["wsum", ["add", "pB", "cl"], ["@mx", ["abs", ["sub", "xB", "Ha"]], ["abs", ["sub", "xB", "La"]]]]], "ap"],
                    ["@mx", ["sign", ["sub", "x", "Ha"]], ["sign", ["sub", "x", "La"]]],
                ],
            ],
        }

    return {
        "model1": [
            ("M1_1_sep_neoadd_cl_corr_ls2_70d_8p", f_m1_1, [0.62987387, 0.73700745, 0.95667692, 0.03677790, 0.89986738, 0.40630136, 0.17258515, 0.00382843], a_m1_1),
            ("M1_2_sep_neoadd_upB_tau_corr_ls2_70d_8p", f_m1_2, [0.606, 0.806, 0.926, 0.859, 0.850, 0.462, 0.206, 0.0040], a_m1_2),
            ("M1_3_merged_neoadd_cl_corr10_70d_8p", f_m1_3, [0.611, 0.740, 0.890, 0.046, 0.870, 0.489, 0.208, 0.0038], a_m1_3),
        ],
        "model2": [
            ("M2_1_merged_neoadd_cl_60d_7p", f_m2_1, [0.61138582, 0.74013464, 0.89021220, 0.04571846, 0.86962085, 0.48918313, 0.20780794], a_m2_1),
            ("M2_2_sep_phapow_cl_60d_7p", f_m2_2, [0.610, 0.800, 0.680, 0.050, 0.860, 0.460, 0.200], a_m2_2),
        ],
        "model3": [
            ("M3_1_rdu_beast_xL1_tau_49d_6p", f_m3_1, [0.88328650, 0.18802158, 0.02919633, 0.66683959, 0.42794745, 0.94844937], a_m3_1),
            ("M3_2_rdu_d1d2_xL1_phapow_50d_6p", f_m3_2, [0.890, 0.880, 0.200, 0.030, 0.680, 0.420], a_m3_2),
        ],
    }


def fit_candidate_fast(
    C: FastTensorCache,
    fast_fn: Callable,
    p0: List[float],
    ast_fn: Callable,
    max_nfev: int = 28,
) -> Dict[str, Any]:
    """Adayi hizli LM ile uyarlar ve yerel_puanla.puanla ile dogrular."""
    y = C.y
    r_fast = least_squares(
        lambda th: 1.0 / (1.0 + np.exp(-np.clip(fast_fn(th).astype(np.float64), -50.0, 50.0))) - y,
        np.array(p0, dtype=float),
        method="lm",
        diff_step=1e-4,
        max_nfev=max_nfev,
    )
    mod = ast_fn([round(float(v), 8) for v in r_fast.x])
    sc = yp.puanla(mod, C.veri)
    if not sc.get("gecerli"):
        raise ValueError(f"Gecersiz model {mod.get('ad')}: {sc.get('neden')}")
    mod["egitim_hatasi"] = round(float(sc["mse"]), 8)
    return {
        "model": mod,
        "x_opt": r_fast.x,
        "fast_fn": fast_fn,
        "ast_fn": ast_fn,
        "train_mse": float(sc["mse"]),
        "dugum": int(sc["dugum"]),
        "parametre": int(sc["parametre"]),
        "derinlik": int(sc["derinlik"]),
        "imza": sc["imza"],
    }


def fit_and_cv_candidate(
    C: FastTensorCache,
    fast_fn: Callable,
    p0: List[float],
    ast_fn: Callable,
    n_folds: int = 5,
    seed: int = 20261206,
    pre_fitted: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """LM uyumu + yerel_puanla kesin puanlamasi + 5-katli CV MSE hesabi."""
    rec = dict(pre_fitted) if pre_fitted is not None else fit_candidate_fast(C, fast_fn, p0, ast_fn)
    y = C.y
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(C.N), n_folds)
    oof = np.zeros(C.N, dtype=float)
    fold_mses: List[float] = []
    for val_idx in folds:
        tr_mask = np.ones(C.N, dtype=bool)
        tr_mask[val_idx] = False
        rf = least_squares(
            lambda th: (1.0 / (1.0 + np.exp(-np.clip(fast_fn(th).astype(np.float64), -50.0, 50.0))) - y)[tr_mask],
            rec["x_opt"],
            method="lm",
            diff_step=1e-4,
            max_nfev=22,
        )
        pred_val = (1.0 / (1.0 + np.exp(-np.clip(fast_fn(rf.x).astype(np.float64), -50.0, 50.0))))[val_idx]
        oof[val_idx] = pred_val
        fold_mses.append(float(np.mean((pred_val - y[val_idx]) ** 2)))

    rec["cv5_mse"] = float(np.mean((oof - y) ** 2))
    rec["fold_mses"] = fold_mses
    pr_exact = yp.tahmin(yp.dogrula(rec["model"]), C.veri)
    rec["corr_mse"] = float(np.mean((pr_exact[C.Corr != 0] - y[C.Corr != 0]) ** 2))
    return rec


def discover_pareto_models(
    veri_path: str = DEFAULT_EGITIM_CSV,
    out_json: str = DEFAULT_OUT_JSON,
) -> List[Dict[str, Any]]:
    """3 Pareto yuvasinin her birinde en dusuk hatali modeli secer, 5-fold CV ile dogrular ve JSON'a yazar."""
    if os.path.basename(veri_path).lower() != "egitim.csv":
        raise ValueError("Yalnizca egitim.csv kullanilabilir")
    veri = yp.csv_oku(veri_path)
    cache = FastTensorCache(veri)
    banks = build_candidate_banks(cache)
    winners: List[Dict[str, Any]] = []

    slot_specs = [
        ("model1", 70, 8, 0.00940),
        ("model2", 60, 7, 0.00960),
        ("model3", 50, 6, 0.00985),
    ]
    for slot, max_nodes, max_params, mse_bound in slot_specs:
        best_fast = None
        for cname, ffn, p0, afn in banks[slot]:
            rec = fit_candidate_fast(cache, ffn, p0, afn)
            if rec["dugum"] > max_nodes or rec["parametre"] > max_params:
                continue
            if slot == "model1":
                dumped = json.dumps(rec["model"])
                if "Corr" not in dumped or "LotShapeB" not in dumped:
                    continue
            print(
                f"[{slot}] {rec['model']['ad']:44s} | train={rec['train_mse']:.8f} "
                f"| d={rec['dugum']} p={rec['parametre']} dep={rec['derinlik']}"
            )
            if best_fast is None or rec["train_mse"] < best_fast["train_mse"]:
                best_fast = rec
        if best_fast is None or best_fast["train_mse"] >= mse_bound:
            raise RuntimeError(f"Yuva {slot} hedef MSE sinirini saglamadi: {best_fast}")
        win_cv = fit_and_cv_candidate(
            cache,
            best_fast["fast_fn"],
            list(best_fast["x_opt"]),
            best_fast["ast_fn"],
            pre_fitted=best_fast,
        )
        winners.append(win_cv)

    models_only = [w["model"] for w in winners]
    payload = json.dumps(models_only, indent=2, ensure_ascii=False) + "\n"
    if chr(36) in payload:
        raise ValueError("Yasakli karakter tespit edildi")
    with open(out_json, "w", encoding="utf-8") as fh:
        fh.write(payload)
    return winners


def main() -> int:
    ap = argparse.ArgumentParser(description="IS-KARAR-MODEL-01 <=70d/<=8p Pareto kesif ve CV dogrulama.")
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
        folds_str = ",".join(f"{fm:.8f}" for fm in w["fold_mses"])
        print(
            f"WINNER_{idx} | ad={w['model']['ad']} | d={w['dugum']} | p={w['parametre']} "
            f"| dep={w['derinlik']} | train_mse={w['train_mse']:.8f} | cv5_mse={w['cv5_mse']:.8f} "
            f"| corr_mse={w['corr_mse']:.8f} | folds=[{folds_str}] | json_sha256={m_sha}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
