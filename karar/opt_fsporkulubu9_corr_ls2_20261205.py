#!/usr/bin/env python3
"""TAKIP-KARAR-CORR-LS2-80D-20261206 (IS-KARAR-MODEL-01) fast LM + 5-fold CV verifier.

Uses ONLY karar/egitim.csv (N=6882), enforces <= 80 AST nodes and <= 12 parameters
under karar/yerel_puanla.py rules, and computes 5-fold CV MSE (seed=20261205) in ~22s.
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import time

AZAMI_DUGUM = 80
AZAMI_DERINLIK = 20
AZAMI_PARAMETRE = 12
AZAMI_MUTLAK_DEGER = 1e6
EPS_BOL = 1e-9
EPS_LOG = 1e-12
K = 9

IKILI = {"add", "sub", "mul", "div", "pow", "min", "max"}
TEKLI = {"neg", "exp", "log", "abs", "sign"}
UCLU = {"ifpos"}
INDIRGE1 = {"sum", "omax", "omin"}
INDIRGE2 = {"wsum", "argmax_al"}
VEKTOR_ADLARI = ["x", "p", "Pge", "Pgt", "Ple", "Plt"]
SKALER_SECENEK = ["n"]
OZELLIKLER = ["Ha", "pHa", "La", "Hb", "pHb", "Lb", "LotShapeB", "LotNumB", "Corr", "Block"]
ACIK_ADLAR = {v + s: (v, s) for s in ("A", "B") for v in VEKTOR_ADLARI + SKALER_SECENEK}
SIMETRIK_ADLAR = set(VEKTOR_ADLARI + SKALER_SECENEK) | {v + "o" for v in VEKTOR_ADLARI + SKALER_SECENEK}


def _sabit_serbest_mi(v: float) -> bool:
    return abs(v) <= 10 and float(v * 2).is_integer()


class _Sayac:
    def __init__(self) -> None:
        self.dugum = 0
        self.sabitler: set = set()


def _agac_dogrula(n, kapsam: set, fonksiyonlar: dict, sayac: _Sayac, derinlik: int, govde: bool) -> int:
    if derinlik > AZAMI_DERINLIK:
        raise ValueError(f"derinlik > {AZAMI_DERINLIK}")
    sayac.dugum += 1
    if sayac.dugum > AZAMI_DUGUM:
        raise ValueError(f"dugum > {AZAMI_DUGUM} ({sayac.dugum})")
    if isinstance(n, bool) or n is None:
        raise ValueError("bool/none")
    if isinstance(n, (int, float)):
        v = float(n)
        if not math.isfinite(v) or abs(v) > AZAMI_MUTLAK_DEGER:
            raise ValueError(f"sabit gecersiz: {n}")
        if not _sabit_serbest_mi(v):
            sayac.sabitler.add(v)
        return derinlik
    if isinstance(n, str):
        if n not in kapsam:
            raise ValueError(f"bilinmeyen ad: {n!r}")
        return derinlik
    op, args = n[0], n[1:]
    if op.startswith("@"):
        ad = op[1:]
        if govde:
            raise ValueError("govde icinde islev cagrisi yasak")
        if len(args) != len(fonksiyonlar[ad]["argumanlar"]):
            raise ValueError(f"islev {ad} arg sayisi yanlis")
    else:
        bek = (
            2 if (op in IKILI or op in INDIRGE2)
            else 1 if (op in TEKLI or op in INDIRGE1)
            else 3 if op in UCLU else None
        )
        if bek != len(args):
            raise ValueError(f"{op} beklenen={bek}, verilen={len(args)}")
    d = derinlik
    for a in args:
        d = max(d, _agac_dogrula(a, kapsam, fonksiyonlar, sayac, derinlik + 1, govde))
    return d


def dogrula_ast(model: dict) -> dict:
    txt = json.dumps(model, ensure_ascii=False)
    if len(txt) > 20000:
        raise ValueError("JSON > 20000")
    if chr(36) in txt:
        raise ValueError("chr(36) yasak")
    par = model.get("parametreler") or {}
    fonks = model.get("fonksiyonlar") or {}
    sayac = _Sayac()
    derinlik = 0
    girdiler = set(ACIK_ADLAR) | set(OZELLIKLER) | set(par)
    for _, f in fonks.items():
        argl = f["argumanlar"]
        derinlik = max(
            derinlik,
            _agac_dogrula(f["govde"], set(argl) | set(par) | set(OZELLIKLER), fonks, sayac, 1, True),
        )
    agaclar = [("deger", girdiler | SIMETRIK_ADLAR)] if "deger" in model else [("deger_A", girdiler), ("deger_B", girdiler)]
    if "ek" in model:
        agaclar.append(("ek", girdiler))
    secim = model.get("secim") or {}
    skaler_kapsam = set(par) | set(OZELLIKLER)
    for alan in ("sicaklik", "sapma"):
        if alan in secim:
            derinlik = max(derinlik, _agac_dogrula(secim[alan], skaler_kapsam, fonks, sayac, 1, False))
    for ad, kapsam in agaclar:
        derinlik = max(derinlik, _agac_dogrula(model[ad], kapsam, fonks, sayac, 1, False))
    ps = len(par) + len(sayac.sabitler)
    if ps > AZAMI_PARAMETRE:
        raise ValueError(f"parametre {ps} > {AZAMI_PARAMETRE}")
    return {"dugum": sayac.dugum, "parametre": ps, "derinlik": derinlik}


def birlestir(sonuclar):
    d = {}
    for pp, xx in sonuclar:
        pp, xx = float(pp), float(xx)
        if pp > 0:
            d[xx] = d.get(xx, 0.0) + pp
    top = sum(d.values())
    return [(pp / top, xx) for xx, pp in sorted(d.items())] if top > 0 else []


def sgn(v: float) -> float:
    return 1.0 if v > 0.0 else (-1.0 if v < 0.0 else 0.0)


def build_ast_from_cfg(name: str, desc: str, p: dict, cfg: dict) -> dict:
    par = {}
    fonks = {}
    if cfg["den_mode"] == "wb":
        fonks["wb"] = {
            "argumanlar": ["P1", "P2", "nn"],
            "govde": ["add", ["sub", ["pow", "P1", "d"], ["pow", "P2", "d2"]], ["div", "weq", "nn"]],
        }
    if cfg["u_mode"] == "sym":
        fonks["u"] = {"argumanlar": ["v"], "govde": ["pow", "v", "ap"]}
        for k in ("d", "d2", "ap", "weq", "bsc", "kn", "ww"):
            par[k] = round(float(p[k]), 8)
    else:
        fonks["u"] = {"argumanlar": ["v"], "govde": ["pow", "v", ["ifpos", "v", "ap", "an"]]}
        for k in ("d", "d2", "ap", "an", "weq", "bsc", "kn", "ww"):
            par[k] = round(float(p[k]), 8)

    mm = cfg["m_mode"]
    if mm == "c1_pha_c2":
        par["c1"] = round(float(p["c1"]), 8)
        par["c2"] = round(float(p["c2"]), 8)
        fonks["m"] = {"argumanlar": ["a1", "b1"], "govde": ["add", "b1", ["mul", ["mul", "c1", ["pow", "pHa", "c2"]], ["sub", "a1", "b1"]]]}
    elif mm == "pha_c2":
        par["c2"] = round(float(p["c2"]), 8)
        fonks["m"] = {"argumanlar": ["a1", "b1"], "govde": ["add", "b1", ["mul", ["pow", "pHa", "c2"], ["sub", "a1", "b1"]]]}
    elif mm == "exp_pha":
        par["c1"] = round(float(p["c1"]), 8)
        fonks["m"] = {"argumanlar": ["a1", "b1"], "govde": ["add", "b1", ["mul", ["exp", ["div", "c1", "pHa"]], ["sub", "a1", "b1"]]]}

    if cfg["den_mode"] == "wb":
        num_w = ["@wb", "Pge", "Pgt", "n"]
        den_w = ["@wb", "PgeB", "PgtB", "nB"]
    else:
        if cfg.get("cpt", False):
            num_w = ["add", ["sub", ["pow", ["ifpos", "x", "Pge", "Ple"], "d"], ["pow", ["ifpos", "x", "Pgt", "Plt"], "d2"]], ["div", "weq", "n"]]
        else:
            num_w = ["add", ["sub", ["pow", "Pge", "d"], ["pow", "Pgt", "d2"]], ["div", "weq", "n"]]
        den_w = ["@u", "pB"]

    deger = [
        "add",
        [
            "div",
            ["wsum", num_w, ["@u", "x"]],
            ["pow", ["wsum", den_w, ["@m", ["abs", ["sub", ["@u", "xB"], ["@u", "Ha"]]], ["abs", ["sub", ["@u", "xB"], ["@u", "La"]]]]], "bsc"],
        ],
        ["div", "kn", "n"],
    ]
    ek_w = ["@u", "pB"] if cfg["ek_mode"] == "u_pB" else ["pow", "pB", "d2"]
    ek = ["mul", "ww", ["wsum", ek_w, ["@m", ["sign", ["sub", "xB", "Ha"]], ["sign", ["sub", "xB", "La"]]]]]

    secim = {}
    if cfg["tau_mode"] == "exp_inv":
        par["ts"] = round(float(p["ts"]), 8)
        secim["sicaklik"] = ["exp", ["div", "ts", "LotNumB"]]
    else:
        par["tau"] = round(float(p["ts"]), 8)
        secim["sicaklik"] = "tau"

    sm = cfg["sap_mode"]
    if sm == "corr_1p":
        par["kc"] = round(float(p["kc"]), 8)
        secim["sapma"] = ["mul", "kc", "Corr"]
    elif sm == "corr_ls2_1p":
        par["ks"] = round(float(p["kc"]), 8)
        secim["sapma"] = ["mul", "ks", ["sub", "Corr", ["log", ["sub", "LotShapeB", 2]]]]
    elif sm == "corrs_ls2_1p":
        par["ks"] = round(float(p["kc"]), 8)
        secim["sapma"] = ["mul", "ks", ["sub", ["mul", "Corr", ["sign", ["sub", "Hb", "Ha"]]], ["log", ["sub", "LotShapeB", 2]]]]
    elif sm == "corrs_ls2_2p":
        par["kc"] = round(float(p["kc"]), 8)
        par["kls"] = round(float(p["kls"]), 8)
        secim["sapma"] = ["sub", ["mul", "kc", ["mul", "Corr", ["sign", ["sub", "Hb", "Ha"]]]], ["mul", "kls", ["log", ["sub", "LotShapeB", 2]]]]

    return {
        "ad": name,
        "aciklama": desc,
        "yazan": "fsporkulubu9",
        "parametreler": par,
        "fonksiyonlar": fonks,
        "deger": deger,
        "ek": ek,
        "secim": secim,
    }


def run_final_all() -> None:
    t0 = time.time()
    egitim_path = "/workspace/karar/egitim.csv"
    if not os.path.exists(egitim_path):
        egitim_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "egitim.csv")

    rows = []
    with open(egitim_path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            for s in ("A", "B"):
                sonuc = []
                for j in range(1, K + 1):
                    xx, pp = r.get(f"x{s}{j}", ""), r.get(f"p{s}{j}", "")
                    if xx not in ("", None) and pp not in ("", None):
                        sonuc.append((float(pp), float(xx)))
                r[s] = birlestir(sonuc)
            rows.append(r)

    N = len(rows)
    y = [float(r["bRate"]) for r in rows]
    oz = {f: [float(r[f]) for r in rows] for f in OZELLIKLER}
    uniq_x = sorted(set(xx for r in rows for s in ("A", "B") for _, xx in r[s]) | set(oz["Ha"]) | set(oz["La"]))
    x_to_id = {v: i for i, v in enumerate(uniq_x)}

    rowA, rowB = [], []
    pset = set([0.0, 1.0]) | set(oz["pHa"])
    for r in rows:
        for s, dst in (("A", rowA), ("B", rowB)):
            sc = r[s]
            ps = [pp for pp, _ in sc]; xs = [xx for _, xx in sc]; m = len(sc)
            ges = [min(1.0, max(0.0, sum(ps[j:]))) for j in range(m)]
            gts = [min(1.0, max(0.0, sum(ps[j + 1 :]))) for j in range(m)]
            ples = [min(1.0, max(0.0, sum(ps[: j + 1]))) for j in range(m)]
            plts = [min(1.0, max(0.0, sum(ps[:j]))) for j in range(m)]
            pset.update(ps); pset.update(ges); pset.update(gts); pset.update(ples); pset.update(plts)
            dst.append((ps, xs, ges, gts, ples, plts, float(m)))

    uniq_p = sorted(pset)
    p_to_id = {v: i for i, v in enumerate(uniq_p)}
    Ha_id = [x_to_id[v] for v in oz["Ha"]]; La_id = [x_to_id[v] for v in oz["La"]]
    pHa_id = [p_to_id[v] for v in oz["pHa"]]; pHa_raw = oz["pHa"]
    inv_nA = [1.0 / rowA[i][6] for i in range(N)]; inv_nB = [1.0 / rowB[i][6] for i in range(N)]
    d_inv_n = [inv_nB[i] - inv_nA[i] for i in range(N)]
    inv_LotNumB = [1.0 / v for v in oz["LotNumB"]]
    Corr = oz["Corr"]; LotShapeB = oz["LotShapeB"]
    corr_s = [Corr[i] * sgn(oz["Hb"][i] - oz["Ha"][i]) for i in range(N)]
    log_ls2 = [math.log(max(abs(v - 2.0), EPS_LOG)) for v in LotShapeB]

    encA = [([p_to_id[v] for v in ges], [p_to_id[v] for v in gts], [p_to_id[v] for v in ples], [p_to_id[v] for v in plts], [x_to_id[xx] for xx in xs], [xx >= 0.0 for xx in xs]) for ps, xs, ges, gts, ples, plts, _ in rowA]
    encB = []
    for i, (ps, xs, ges, gts, ples, plts, _) in enumerate(rowB):
        ha, la = oz["Ha"][i], oz["La"][i]
        encB.append(([p_to_id[v] for v in ps], [p_to_id[v] for v in ges], [p_to_id[v] for v in gts], [p_to_id[v] for v in ples], [p_to_id[v] for v in plts], [x_to_id[xx] for xx in xs], [xx >= 0.0 for xx in xs], [sgn(xx - ha) for xx in xs], [sgn(xx - la) for xx in xs]))

    def compute_st1(d, d2, ap, an, cfg):
        p_d = [v**d if v > 0.0 else 0.0 for v in uniq_p]
        p_d2 = [v**d2 if v > 0.0 else 0.0 for v in uniq_p]
        p_ap = [v**ap if v > 0.0 else 0.0 for v in uniq_p]
        if cfg["u_mode"] == "sym":
            u_lut = [(1.0 if v > 0.0 else (-1.0 if v < 0.0 else 0.0)) * (abs(v) ** ap) if v != 0.0 else 0.0 for v in uniq_x]
        else:
            u_lut = [(1.0 if v > 0.0 else -1.0) * (abs(v) ** (ap if v >= 0.0 else an)) if v != 0.0 else 0.0 for v in uniq_x]
        cpt = cfg.get("cpt", False)
        dm = cfg["den_mode"]; em = cfg["ek_mode"]
        base_du = [0.0] * N; eq_du = [0.0] * N
        db0 = [0.0] * N; dd0 = [0.0] * N; dbf = [0.0] * N; ddf = [0.0] * N
        eb0 = [0.0] * N; ed0 = [0.0] * N
        for i in range(N):
            gesA, gtsA, plesA, pltsA, xsA, posA = encA[i]
            rA = 0.0; sA = 0.0
            if cpt:
                for ge, gt, ple, plt, xid, ipos in zip(gesA, gtsA, plesA, pltsA, xsA, posA):
                    ux = u_lut[xid]
                    rw = (p_d[ge] - p_d2[gt]) if ipos else (p_d[ple] - p_d2[plt])
                    rA += rw * ux; sA += ux
            else:
                for ge, gt, xid in zip(gesA, gtsA, xsA):
                    ux = u_lut[xid]
                    rA += (p_d[ge] - p_d2[gt]) * ux; sA += ux
            sA *= inv_nA[i]
            psB, gesB, gtsB, plesB, pltsB, xsB, posB, shB, slB = encB[i]
            uha = u_lut[Ha_id[i]]; ula = u_lut[La_id[i]]; inb = inv_nB[i]
            rB = 0.0; sB = 0.0; b0 = 0.0; d0 = 0.0; bf = 0.0; df = 0.0; e0 = 0.0; ed = 0.0
            for pid, ge, gt, ple, plt, xid, ipos, sh, sl in zip(psB, gesB, gtsB, plesB, pltsB, xsB, posB, shB, slB):
                ux = u_lut[xid]
                rw = ((p_d[ge] - p_d2[gt]) if ipos else (p_d[ple] - p_d2[plt])) if cpt else (p_d[ge] - p_d2[gt])
                rB += rw * ux; sB += ux
                dl = abs(ux - ula); ddiff = abs(ux - uha) - dl
                if dm == "u_pB": dw = p_ap[pid]
                elif dm == "wb": dw = rw; bf += dl * inb; df += ddiff * inb
                b0 += dw * dl; d0 += dw * ddiff
                ew = p_ap[pid] if em == "u_pB" else p_d2[pid]
                e0 += ew * sl; ed += ew * (sh - sl)
            base_du[i] = rB - rA; eq_du[i] = sB * inb - sA
            db0[i] = b0; dd0[i] = d0; dbf[i] = bf; ddf[i] = df
            eb0[i] = e0; ed0[i] = ed
        return (base_du, eq_du, db0, dd0, dbf, ddf, eb0, ed0, p_ap)

    def eval_st2(st1, p, cfg, idx_list=None):
        base_du, eq_du, db0, dd0, dbf, ddf, eb0, ed0, p_ap = st1
        weq, bsc, c1, c2, kn, ts, ww, kc, kls = (
            p["weq"], p["bsc"], p["c1"], p["c2"], p["kn"], p["ts"], p["ww"], p["kc"], p["kls"]
        )
        mm = cfg["m_mode"]
        if mm == "c1_pha_c2":
            p_c2 = [v**c2 if v > 0.0 else 0.0 for v in uniq_p]
            mw = [c1 * p_c2[pid] for pid in pHa_id]
        elif mm == "pha_c2":
            p_c2 = [v**c2 if v > 0.0 else 0.0 for v in uniq_p]
            mw = [p_c2[pid] for pid in pHa_id]
        elif mm == "exp_pha":
            mw = [math.exp(max(-50.0, min(50.0, c1 / v))) if v >= EPS_BOL else 0.0 for v in pHa_raw]
        dm = cfg["den_mode"]; tm = cfg["tau_mode"]; sm = cfg["sap_mode"]
        exp_fn = math.exp
        indices = range(N) if idx_list is None else idx_list
        out = [0.0] * len(indices)
        for out_j, i in enumerate(indices):
            mwi = mw[i]
            den = db0[i] + mwi * dd0[i]
            if dm == "wb":
                den += weq * (dbf[i] + mwi * ddf[i])
            dn = (1.0 if den > 0.0 else (-1.0 if den < 0.0 else 0.0)) * (abs(den) ** bsc) if den != 0.0 else 0.0
            dv = (base_du[i] + weq * eq_du[i]) / dn if abs(dn) >= EPS_BOL else 0.0
            dv += kn * d_inv_n[i]
            tau = exp_fn(ts * inv_LotNumB[i]) if tm == "exp_inv" else ts
            z = dv / tau + ww * (eb0[i] + mwi * ed0[i])
            if sm == "corr_1p": z += kc * Corr[i]
            elif sm == "corr_ls2_1p": z += kc * (Corr[i] - log_ls2[i])
            elif sm == "corrs_ls2_1p": z += kc * (corr_s[i] - log_ls2[i])
            elif sm == "corrs_ls2_2p": z += kc * corr_s[i] - kls * log_ls2[i]
            out[out_j] = 1.0 / (1.0 + exp_fn(-max(-50.0, min(50.0, z))))
        return out

    def solve_lin(A, b):
        m = len(b); M = [r[:] + [bi] for r, bi in zip(A, b)]
        for k in range(m):
            piv = max(range(k, m), key=lambda r: abs(M[r][k])); M[k], M[piv] = M[piv], M[k]
            dg = M[k][k]
            if abs(dg) < 1e-15: continue
            for j in range(k, m + 1): M[k][j] /= dg
            for r in range(m):
                if r != k and M[r][k] != 0.0:
                    f = M[r][k]
                    for j in range(k, m + 1): M[r][j] -= f * M[k][j]
        return [M[i][m] for i in range(m)]

    ST1_KEYS = {"d", "d2", "ap", "an"}

    def fit_lm(p0, keys, cfg, idx_list=None, max_iter=12):
        par = dict(p0)
        y_sub = y if idx_list is None else [y[i] for i in idx_list]
        M_len = len(y_sub)
        st1 = compute_st1(par["d"], par["d2"], par["ap"], par["an"], cfg)
        pr = eval_st2(st1, par, cfg, idx_list)
        res = [pr[j] - y_sub[j] for j in range(M_len)]
        cost = math.sumprod(res, res)
        lam = 1e-2; eps = 1e-5; P = len(keys)
        for _ in range(max_iter):
            J = []
            for k in keys:
                step = eps * max(1.0, abs(par[k]))
                pt = dict(par); pt[k] += step
                pk = eval_st2(compute_st1(pt["d"], pt["d2"], pt["ap"], pt["an"], cfg), pt, cfg, idx_list) if k in ST1_KEYS else eval_st2(st1, pt, cfg, idx_list)
                J.append([(pk[j] - pr[j]) / step for j in range(M_len)])
            JTJ = [[0.0] * P for _ in range(P)]; JTr = [0.0] * P
            for a in range(P):
                JTr[a] = -math.sumprod(J[a], res)
                for b in range(a, P):
                    v = math.sumprod(J[a], J[b]); JTJ[a][b] = v; JTJ[b][a] = v
            acc = False; rel = 1.0
            for _ in range(5):
                Am = [r[:] for r in JTJ]
                for a in range(P): Am[a][a] += lam * max(JTJ[a][a], 1e-6)
                dl = solve_lin(Am, JTr); pn = dict(par)
                for k, dk in zip(keys, dl): pn[k] += dk
                if pn["d"] <= 0.05 or pn["d2"] <= 0.05 or pn["ap"] <= 0.05 or (cfg["u_mode"] == "asym" and pn["an"] <= 0.05): lam *= 10.0; continue
                if cfg["tau_mode"] == "const" and pn["ts"] <= 0.05: lam *= 10.0; continue
                st1n = compute_st1(pn["d"], pn["d2"], pn["ap"], pn["an"], cfg)
                prn = eval_st2(st1n, pn, cfg, idx_list)
                rn = [prn[j] - y_sub[j] for j in range(M_len)]
                cn = math.sumprod(rn, rn)
                if cn < cost:
                    rel = (cost - cn) / cost; par, st1, pr, res, cost = pn, st1n, prn, rn, cn
                    lam = max(lam * 0.3, 1e-7); acc = True; break
                else: lam *= 8.0
            if (acc and rel < 1e-9) or (not acc and lam > 1e6): break
        return par, cost / M_len, pr

    def cv5_eval(p_warm, keys, cfg, seed=20261205):
        rng = random.Random(seed)
        perm = list(range(N))
        rng.shuffle(perm)
        folds = [perm[k * N // 5 : (k + 1) * N // 5] for k in range(5)]
        oof_sq = 0.0
        fold_mses = []
        for val_idx in folds:
            val_set = set(val_idx)
            tr_idx = [i for i in range(N) if i not in val_set]
            pf, _, _ = fit_lm(p_warm, keys, cfg, idx_list=tr_idx, max_iter=4)
            st1_v = compute_st1(pf["d"], pf["d2"], pf["ap"], pf["an"], cfg)
            pr_v = eval_st2(st1_v, pf, cfg, idx_list=val_idx)
            fmse = sum((pr_v[j] - y[val_idx[j]]) ** 2 for j in range(len(val_idx))) / len(val_idx)
            fold_mses.append(round(fmse, 8))
            oof_sq += fmse * len(val_idx)
        return oof_sq / N, fold_mses

    base_p = {
        "d": 0.820, "d2": 0.801, "ap": 0.598, "an": 0.640, "weq": 0.135,
        "bsc": 0.795, "c1": 0.946, "c2": 0.627, "kn": -0.131, "ts": 0.725,
        "ww": 0.396, "kc": 0.00323, "kls": 0.0031,
    }

    candidates = [
        ("BASELINE_fsp_rdu_d1d2_beast_uL1_phapowc2_pbd2_corr_80d_11p",
         "Baseline 80d 11p Corr-only model",
         ["d", "d2", "ap", "an", "weq", "bsc", "c2", "kn", "ts", "ww", "kc"],
         {"u_mode": "asym", "cpt": False, "m_mode": "pha_c2", "den_mode": "wb", "ek_mode": "pB_d2", "tau_mode": "exp_inv", "sap_mode": "corr_1p"},
         {"d": 0.8108, "d2": 0.8001, "ap": 0.5844, "an": 0.6402, "weq": 0.1904, "bsc": 0.8184, "c2": 0.6508, "kn": -0.1481, "ts": -0.2719, "ww": 0.4682, "kc": 0.0151}, 3),
        ("fsp_cpt_beast_uL1_c1phac2_corr_ls2_80d_11p",
         "Kazanc/kayip sira-bagimli RDU/CPT karar agirliklari + BEAST (weq/n, u(pB)-uL1^bsc) + c1*pHa^c2 referans karisimi + Corr ve sifir-parametreli LotShapeB==2 birlesik sapmasi (80d, 11p).",
         ["d", "d2", "ap", "weq", "bsc", "c1", "c2", "kn", "ts", "ww", "kc"],
         {"u_mode": "sym", "cpt": True, "m_mode": "c1_pha_c2", "den_mode": "u_pB", "ek_mode": "u_pB", "tau_mode": "const", "sap_mode": "corr_ls2_1p"},
         {"d": 0.82005091, "d2": 0.80082723, "ap": 0.59860003, "weq": 0.12752297, "bsc": 0.79407632, "c1": 0.94677742, "c2": 0.62729161, "kn": -0.130565, "ts": 0.72467899, "ww": 0.39564564, "kc": 0.00322915}, 4),
        ("fsp_rdu_beast_wb_uL1_c1phac2_corr_ls2_80d_11p",
         "Saf RDU (Pge^d - Pgt^d2) + BEAST wb-uL1^bsc omurgasi + c1*pHa^c2 referans karisimi + Corr ve sifir-parametreli LotShapeB==2 carpiklik sapmasi (80d, 11p).",
         ["d", "d2", "ap", "weq", "bsc", "c1", "c2", "kn", "ts", "ww", "kc"],
         {"u_mode": "sym", "cpt": False, "m_mode": "c1_pha_c2", "den_mode": "wb", "ek_mode": "u_pB", "tau_mode": "const", "sap_mode": "corr_ls2_1p"},
         {"ts": 0.82, "kc": 0.0032}, 12),
        ("fsp_rdu_beast_uL1_exppha_corrs_ls2_80d_11p",
         "Saf RDU (Pge^d - Pgt^d2) + BEAST u(pB)-uL1^bsc + exp(c1/pHa) referans karisimi + bagimsiz katsayili Corr*sign(Hb-Ha) ve sifir-parametreli LotShapeB==2 sapmasi (80d, 11p).",
         ["d", "d2", "ap", "weq", "bsc", "c1", "kn", "ts", "ww", "kc", "kls"],
         {"u_mode": "sym", "cpt": False, "m_mode": "exp_pha", "den_mode": "u_pB", "ek_mode": "u_pB", "tau_mode": "const", "sap_mode": "corrs_ls2_2p"},
         {"c1": -0.09, "ts": 0.73, "kc": 0.036, "kls": 0.0031}, 12),
    ]

    fitted = []
    for name, desc, keys, cfg, ov, n_it in candidates:
        ti = time.time()
        pi = dict(base_p); pi.update(ov)
        pf, mse, pr = fit_lm(pi, keys, cfg, max_iter=n_it)
        mod = build_ast_from_cfg(name, desc, pf, cfg)
        dog = dogrula_ast(mod)
        cmse = sum((pr[i] - y[i]) ** 2 for i in range(N) if Corr[i] != 0.0) / sum(1 for i in range(N) if Corr[i] != 0.0)
        lmse = sum((pr[i] - y[i]) ** 2 for i in range(N) if LotShapeB[i] == 2.0) / sum(1 for i in range(N) if LotShapeB[i] == 2.0)
        mod["egitim_hatasi"] = round(mse, 8)
        print(f"{name:52s} | train={mse:.8f} | corr={cmse:.7f} | ls2={lmse:.7f} | d={dog['dugum']} p={dog['parametre']} dep={dog['derinlik']} | ({time.time()-ti:.2f}s)")
        fitted.append((name, pf, keys, cfg, mod, dog, mse, cmse, lmse))

    print("\n=== 5-FOLD CV (seed=20261205) ===")
    for name, pf, keys, cfg, mod, dog, mse, cmse, lmse in fitted:
        tc = time.time()
        cv_mse, fmses = cv5_eval(pf, keys, cfg, seed=20261205)
        print(f"CV5 | {name:52s} | train={mse:.8f} | cv5={cv_mse:.8f} | corr={cmse:.8f} | ls2={lmse:.8f} | folds={fmses} | ({time.time()-tc:.2f}s)")
        print("MODEL_JSON:" + json.dumps(mod, ensure_ascii=False))

    print(f"TOTAL_ELAPSED={time.time()-t0:.2f}s")


if __name__ == "__main__":
    run_final_all()
