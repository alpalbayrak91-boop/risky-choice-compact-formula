"""Offline + optional full-choices13k unit tests for the 2026-12-10 CPT-NeoAdd-BEAST
models (decoupled weq/ws + q=c2 12p, positive zero-outcome aversion shift u(x-c0) 11p,
and unified-curvature 78d/9p). Runs standalone in CI without network or external CSVs."""
import csv
import json
import math
import os
import sys
import tempfile
import unittest
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO_ROOT)

import candidates as C  # noqa: E402
import model as M  # noqa: E402
import robustness as R  # noqa: E402
from tools import karar_cpt_uzero_decws_20261210 as K  # noqa: E402

MODELS_JSON = os.path.join(REPO_ROOT, "models", "karar_fsporkulubu9_20261210.json")
TOOL_PY = os.path.join(REPO_ROOT, "tools", "karar_cpt_uzero_decws_20261210.py")
EGITIM_CSV = os.path.abspath(os.path.join(REPO_ROOT, "..", "..", "karar", "egitim.csv"))

SAMPLE_PROBLEMS = [
    dict(Ha=3.0, pHa=1.0, La=0.0, LotShapeA="-", LotNumA=1, Hb=4.0, pHb=0.8, Lb=0.0, LotShapeB="-", LotNumB=1, Amb=0, Corr=0),
    dict(Ha=5.0, pHa=0.6, La=-1.0, LotShapeA="-", LotNumA=1, Hb=8.0, pHb=0.3, Lb=2.0, LotShapeB="R-skew", LotNumB=4, Amb=0, Corr=0),
    dict(Ha=-2.0, pHa=0.25, La=-9.0, LotShapeA="-", LotNumA=1, Hb=-4.0, pHb=0.7, Lb=-1.0, LotShapeB="Symm", LotNumB=5, Amb=1, Corr=-1),
]


def spow_scalar(a, b):
    if abs(a) < 1e-12:
        return 0.0
    return math.copysign(abs(a) ** b, a)


def eval_ast_node(node, env, funcs):
    if isinstance(node, (int, float)):
        return float(node)
    if isinstance(node, str):
        return float(env[node])
    op = node[0]
    if op.startswith("@"):
        fn = funcs[op[1:]]
        vals = [eval_ast_node(a, env, funcs) for a in node[1:]]
        sub_env = dict(env)
        for k, v in zip(fn["argumanlar"], vals):
            sub_env[k] = v
        return eval_ast_node(fn["govde"], sub_env, funcs)
    if op == "add":
        return eval_ast_node(node[1], env, funcs) + eval_ast_node(node[2], env, funcs)
    if op == "sub":
        return eval_ast_node(node[1], env, funcs) - eval_ast_node(node[2], env, funcs)
    if op == "mul":
        return eval_ast_node(node[1], env, funcs) * eval_ast_node(node[2], env, funcs)
    if op == "div":
        den = eval_ast_node(node[2], env, funcs)
        return 0.0 if abs(den) < 1e-9 else eval_ast_node(node[1], env, funcs) / den
    if op == "pow":
        return spow_scalar(eval_ast_node(node[1], env, funcs), eval_ast_node(node[2], env, funcs))
    if op == "abs":
        return abs(eval_ast_node(node[1], env, funcs))
    if op == "exp":
        return math.exp(max(-50.0, min(50.0, eval_ast_node(node[1], env, funcs))))
    if op == "sign":
        v = eval_ast_node(node[1], env, funcs)
        return 1.0 if v > 0.0 else (-1.0 if v < 0.0 else 0.0)
    if op == "ifpos":
        cond = eval_ast_node(node[1], env, funcs)
        return eval_ast_node(node[2] if cond >= 0.0 else node[3], env, funcs)
    if op == "wsum":
        xs, ps = env["__dist_x__"], env["__dist_p__"]
        n = len(xs)
        acc = 0.0
        for i in range(n):
            xi, pi = xs[i], ps[i]
            row_env = dict(env)
            row_env["x"] = xi
            row_env["p"] = pi
            row_env["n"] = float(n)
            if "__is_deger__" in env:
                row_env["Pge"] = sum(pj for xj, pj in zip(xs, ps) if xj >= xi - 1e-12)
                row_env["Pgt"] = sum(pj for xj, pj in zip(xs, ps) if xj > xi + 1e-12)
                row_env["Ple"] = sum(pj for xj, pj in zip(xs, ps) if xj <= xi + 1e-12)
                row_env["Plt"] = sum(pj for xj, pj in zip(xs, ps) if xj < xi - 1e-12)
            else:
                row_env["xB"] = xi
                row_env["pB"] = pi
            w = eval_ast_node(node[1], row_env, funcs)
            g = eval_ast_node(node[2], row_env, funcs)
            acc += w * g
        return acc
    raise ValueError(f"Unsupported op: {op}")


def scalar_eval_json_model(spec, pr):
    A = M.generator_distribution(pr["Ha"], pr["pHa"], pr["La"], pr["LotShapeA"], pr["LotNumA"])
    B = M.generator_distribution(pr["Hb"], pr["pHb"], pr["Lb"], pr["LotShapeB"], pr["LotNumB"])
    ax, ap = [t[0] for t in A], [t[1] for t in A]
    bx, bp = [t[0] for t in B], [t[1] for t in B]
    funcs = spec.get("fonksiyonlar", {})
    base = dict(spec["parametreler"])
    base.update({
        "Ha": float(pr["Ha"]), "pHa": float(pr["pHa"]), "La": float(pr["La"]),
        "Hb": float(pr["Hb"]), "pHb": float(pr["pHb"]), "Lb": float(pr["Lb"]),
        "LotNumA": float(pr["LotNumA"]), "LotNumB": float(pr["LotNumB"]),
        "nA": float(len(A)), "nB": float(len(B)),
    })
    vals = []
    for xs, ps in [(ax, ap), (bx, bp)]:
        env_lot = dict(base)
        env_lot["__dist_x__"] = xs
        env_lot["__dist_p__"] = ps
        env_lot["__is_deger__"] = True
        env_lot["n"] = float(len(xs))
        vals.append(_eval_deger_tree(spec["deger"], env_lot, funcs, bx, bp))
    va, vb = vals
    env_ek = dict(base)
    env_ek["__dist_x__"] = bx
    env_ek["__dist_p__"] = bp
    ek = eval_ast_node(spec["ek"], env_ek, funcs) if "ek" in spec else 0.0
    sec = spec.get("secim", {})
    tau = eval_ast_node(sec.get("sicaklik", 1.0), base, funcs)
    b0 = eval_ast_node(sec.get("sapma", 0.0), base, funcs)
    z = (vb - va) / max(tau, 1e-9) + b0 + ek
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))


def _eval_deger_tree(node, env_lot, funcs, bx, bp):
    if isinstance(node, (int, float, str)):
        return eval_ast_node(node, env_lot, funcs)
    op = node[0]
    if op == "wsum":
        s = json.dumps(node)
        if '"pB"' in s or '"xB"' in s:
            env_b = {k: v for k, v in env_lot.items() if k != "__is_deger__"}
            env_b["__dist_x__"] = bx
            env_b["__dist_p__"] = bp
            return eval_ast_node(node, env_b, funcs)
        xs, ps = env_lot["__dist_x__"], env_lot["__dist_p__"]
        n = len(xs)
        acc = 0.0
        for i in range(n):
            xi, pi = xs[i], ps[i]
            row_env = dict(env_lot)
            row_env["x"] = xi
            row_env["p"] = pi
            row_env["n"] = float(n)
            row_env["Pge"] = sum(pj for xj, pj in zip(xs, ps) if xj >= xi - 1e-12)
            row_env["Pgt"] = sum(pj for xj, pj in zip(xs, ps) if xj > xi + 1e-12)
            row_env["Ple"] = sum(pj for xj, pj in zip(xs, ps) if xj <= xi + 1e-12)
            row_env["Plt"] = sum(pj for xj, pj in zip(xs, ps) if xj < xi - 1e-12)
            w = _eval_deger_tree(node[1], row_env, funcs, bx, bp)
            g = _eval_deger_tree(node[2], row_env, funcs, bx, bp)
            acc += w * g
        return acc
    if op.startswith("@"):
        fn = funcs[op[1:]]
        vals = [_eval_deger_tree(a, env_lot, funcs, bx, bp) for a in node[1:]]
        sub_env = dict(env_lot)
        for k, v in zip(fn["argumanlar"], vals):
            sub_env[k] = v
        return _eval_deger_tree(fn["govde"], sub_env, funcs, bx, bp)
    args = [_eval_deger_tree(a, env_lot, funcs, bx, bp) for a in node[1:]]
    if op == "add":
        return args[0] + args[1]
    if op == "sub":
        return args[0] - args[1]
    if op == "mul":
        return args[0] * args[1]
    if op == "div":
        return 0.0 if abs(args[1]) < 1e-9 else args[0] / args[1]
    if op == "pow":
        return spow_scalar(args[0], args[1])
    if op == "abs":
        return abs(args[0])
    if op == "ifpos":
        return args[1] if args[0] >= 0.0 else args[2]
    raise ValueError(f"Unsupported op in deger: {op}")


class TestKararCptUzeroDecws20261210(unittest.TestCase):
    def setUp(self):
        with open(MODELS_JSON, "r", encoding="utf-8") as f:
            self.payload = json.load(f)
        self.models = self.payload["modeller"] if isinstance(self.payload, dict) else self.payload

    def test_zero_ascii36_compliance(self):
        for path in [MODELS_JSON, TOOL_PY, os.path.abspath(__file__)]:
            with open(path, "rb") as fh:
                raw = fh.read()
            self.assertEqual(raw.count(36), 0, f"ASCII-36 found in {path}")

    def test_ast_and_parameter_budgets(self):
        self.assertEqual(len(self.models), 3)
        expected = [
            ("fsp_cpt_neoadd_decws_qc2_b0_80d_12p", 80, 12),
            ("fsp_cpt_neoadd_uzero_upb_80d_11p", 80, 11),
            ("fsp_cpt_neoadd_upb_tied9p_78d_9p", 78, 9),
        ]
        for m, (name, want_nodes, want_params) in zip(self.models, expected):
            self.assertEqual(m["ad"], name)
            self.assertEqual(K.model_nodes(m), want_nodes)
            self.assertLessEqual(K.model_nodes(m), 80)
            self.assertEqual(len(m["parametreler"]), want_params)
            self.assertLessEqual(len(m["parametreler"]), 12)
            self.assertLessEqual(K.model_depth(m), 20)
            self.assertLessEqual(len(json.dumps(m, separators=(",", ":"))), 20000)

    def test_scalar_ast_matches_analytical_forward_and_grad(self):
        rows = []
        for pr, br in zip(SAMPLE_PROBLEMS, [0.55, 0.72, 0.78]):
            r = {k: str(v) for k, v in pr.items()}
            r["bRate"] = str(br)
            r["Block"] = "1"
            r["Feedback"] = "0"
            rows.append(r)
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="") as tf:
            writer = csv.DictWriter(tf, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
            tmp_csv = tf.name
        try:
            ds = K.load_dataset(tmp_csv)
            variant_map = [
                ("decws_qc2_b0_12p", ["ap", "bsc", "c1", "c2", "d", "d2", "kn", "ts", "ww", "weq", "ws", "b0"]),
                ("uzero_upb_11p", ["ap", "bsc", "c1", "c2", "c0", "d", "d2", "kn", "ts", "ww", "weq"]),
                ("upb_tied9p", ["ap", "bsc", "c1", "d", "d2", "kn", "ts", "ww", "weq"]),
            ]
            for spec, (vname, keys) in zip(self.models, variant_map):
                theta = np.array([spec["parametreler"][k] for k in keys], dtype=np.float64)
                mse_vec, _ = K.loss_and_grad(theta, ds, vname)
                preds_scalar = np.array([scalar_eval_json_model(spec, pr) for pr in SAMPLE_PROBLEMS])
                mse_scalar = float(np.mean((preds_scalar - ds["y"]) ** 2))
                self.assertAlmostEqual(mse_vec, mse_scalar, places=11)
                self.assertLess(K.check_grad(ds, vname, theta), 1e-6)
        finally:
            os.unlink(tmp_csv)

    def test_candidates_numpy_matches_scalar_ast_and_robustness_registry(self):
        v = M.build_arrays(SAMPLE_PROBLEMS)
        for spec, key in zip(self.models, ["fsp12", "fsp11", "fsp9"]):
            self.assertIn(key, R.MODELS)
            predict, names, start = R.MODELS[key]
            self.assertEqual(len(names), len(spec["parametreler"]))
            preds_np = predict(v, dict(start))
            preds_scalar = np.array([scalar_eval_json_model(spec, pr) for pr in SAMPLE_PROBLEMS])
            for g, w in zip(preds_np, preds_scalar):
                self.assertAlmostEqual(float(g), float(w), places=11, msg=key)
            self.assertIs(predict, getattr(C, f"predict_{key}"))

    def test_full_choices13k_train_mse_if_present(self):
        if not os.path.exists(EGITIM_CSV):
            return
        ds = K.load_dataset(EGITIM_CSV)
        expected_mse = [
            ("decws_qc2_b0_12p", ["ap", "bsc", "c1", "c2", "d", "d2", "kn", "ts", "ww", "weq", "ws", "b0"], 0.00906287),
            ("uzero_upb_11p", ["ap", "bsc", "c1", "c2", "c0", "d", "d2", "kn", "ts", "ww", "weq"], 0.00908447),
            ("upb_tied9p", ["ap", "bsc", "c1", "d", "d2", "kn", "ts", "ww", "weq"], 0.00911969),
        ]
        for spec, (vname, keys, want_mse) in zip(self.models, expected_mse):
            theta = np.array([spec["parametreler"][k] for k in keys], dtype=np.float64)
            mse, _ = K.loss_and_grad(theta, ds, vname)
            self.assertAlmostEqual(mse, want_mse, places=6)


if __name__ == "__main__":
    unittest.main()
