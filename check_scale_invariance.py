"""Check for the 12-parameter formula: the two utility scales (su, lam) enter only through
rho = lam / su  and  kappa_u = su ** (1 - bsc).

Reason: u(x) = s * sign(x) |x|**ap with s in {su, lam}. Scaling s by c multiplies the numerator of V by c and the scale S by c,
so sum(pi u) / S**bsc is multiplied by c**(1 - bsc); the terms kn / n_X, E and the temperature do not change.
Part 1 verifies this identity numerically (needs choices13k, downloaded at run time).
Part 2 reads the stored 50-split log and reports the spread of su, lam, rho and kappa_u over the 50 re-fits.

Usage: python check_scale_invariance.py [--cache DIR]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_eval as F, model12 as M12  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def logit_first_term_only(v, th):
    t = dict(th, kn=0.0, w_win=0.0)  # keep only (V1_B - V1_A) / N_B**gl
    p = np.clip(M12.predict(v, t), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="")
    a = ap.parse_args()
    v, y = F.load_c13k(a.cache)
    th = json.load(open(os.path.join(HERE, "results_12p.json")))["cpc18_numpy_rerun_reproduce_12p"]["p12"]["params_fit_on_9831"]
    rho, ku = th["lam"] / th["su"], th["su"] ** (1 - th["bsc"])
    za = logit_first_term_only(v, th)
    zb = logit_first_term_only(v, dict(th, su=1.0, lam=rho))
    m = np.abs(zb) < 30
    print("fit on 9,831: rho = %.4f, kappa_u = %.4f" % (rho, ku))
    print("max |z(su,lam) - kappa_u * z(1,rho)| over 9,831 problems: %.2e (max |z| = %.3f)"
          % (np.max(np.abs(za[m] - ku * zb[m])), np.max(np.abs(za[m]))))
    rows = [json.loads(l) for l in open(os.path.join(HERE, "results", "choices13k_50splits_8p_vs_12p.jsonl"))]
    r = [x["params"] for x in rows if x["model"] == "p12"]
    for name, vals in (("su", [p["su"] for p in r]), ("lam", [p["lam"] for p in r]),
                       ("rho", [p["lam"] / p["su"] for p in r]),
                       ("kappa_u", [p["su"] ** (1 - p["bsc"]) for p in r])):
        vals = np.array(vals)
        print("%-8s mean %.4f  sd %.4f  relative sd %.2f%%  (%d splits)" % (name, vals.mean(), vals.std(ddof=1),
                                                                         100 * vals.std(ddof=1) / vals.mean(), len(vals)))


if __name__ == "__main__":
    main()
