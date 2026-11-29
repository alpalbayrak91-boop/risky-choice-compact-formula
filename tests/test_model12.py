"""Accuracy tests for the second formula (12 parameters). Run: python -m unittest discover -s tests
(or pytest). No network needed."""
import math, os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import model as M  # noqa: E402
import model12 as M12  # noqa: E402

PROBLEMS = [
    dict(Ha=3, pHa=1, La=0, LotShapeA="-", LotNumA=1, Hb=4, pHb=0.8, Lb=0, LotShapeB="-", LotNumB=1),
    dict(Ha=5, pHa=0.6, La=-1, LotShapeA="-", LotNumA=1, Hb=8, pHb=0.3, Lb=2, LotShapeB="R-skew", LotNumB=4),
    dict(Ha=-2, pHa=0.25, La=-9, LotShapeA="-", LotNumA=1, Hb=-4, pHb=0.7, Lb=-1, LotShapeB="Symm", LotNumB=5),
]
# Predictions of the search's own expression interpreter (80-node JSON tree, evaluated at M12.SEARCH_VALUES).
# Recorded from the interpreter on 29 Nov 2026; the vectorised numpy code agrees to about 1e-16.
EXPECTED = [0.5251632154446909, 0.7077041580460894, 0.791713734613112]


def spow(a, b):
    return 0.0 if a == 0 else math.copysign(abs(a) ** b, a)


def scalar_predict(pr, th):
    """Straight transcription of the definition in the README, one problem at a time, no arrays."""
    A = M.generator_distribution(pr["Ha"], pr["pHa"], pr["La"], pr["LotShapeA"], pr["LotNumA"])
    B = M.generator_distribution(pr["Hb"], pr["pHb"], pr["Lb"], pr["LotShapeB"], pr["LotNumB"])
    u = lambda x: (th["su"] if x >= 0 else th["lam"]) * spow(x, th["ap"])  # noqa: E731

    def pis(dist):
        n = len(dist)
        return [spow(sum(q for y, q in dist if y >= x), th["d"]) - spow(sum(q for y, q in dist if y > x), th["d2"])
                + th["weq"] / n for x, _ in dist]

    piA, piB = pis(A), pis(B)
    qq = th["c1"] * pr["pHa"] + th["c2"]
    S = 0.0
    for (x, _), w in zip(B, piB):
        a1, b1 = abs(u(x) - u(pr["Ha"])), abs(u(x) - u(pr["La"]))
        S += w * (b1 + qq * (a1 - b1))
    den = spow(S, th["bsc"])
    val = lambda dist, pi: (sum(w * u(x) for (x, _), w in zip(dist, pi)) / den if abs(den) >= 1e-9 else 0.0) \
        + th["kn"] / len(dist)  # noqa: E731
    sg = lambda t: (t > 0) - (t < 0)  # noqa: E731
    E = th["w_win"] * sum(spow(p, th["d2"]) * (sg(x - pr["La"]) + qq * (sg(x - pr["Ha"]) - sg(x - pr["La"])))
                          for x, p in B)
    z = (val(B, piB) - val(A, piA)) / (spow(pr["LotNumB"], th["gl"])) + E
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))


class SecondFormula(unittest.TestCase):
    def test_twelve_parameters(self):
        self.assertEqual(len(M12.PARAM_NAMES), 12)
        self.assertEqual(set(M12.PARAM_NAMES), set(M12.SEARCH_VALUES))

    def test_known_predictions_from_search_interpreter(self):
        p = M12.predict(M.build_arrays(PROBLEMS), M12.SEARCH_VALUES)
        for got, want in zip(p, EXPECTED):
            self.assertAlmostEqual(float(got), want, places=12)

    def test_matches_scalar_transcription(self):
        p = M12.predict(M.build_arrays(PROBLEMS), M12.SEARCH_VALUES)
        for got, pr in zip(p, PROBLEMS):
            self.assertAlmostEqual(float(got), scalar_predict(pr, M12.SEARCH_VALUES), places=12)

    def test_probabilities_are_valid(self):
        p = M12.predict(M.build_arrays(PROBLEMS), M12.SEARCH_VALUES)
        self.assertTrue(all(0.0 < float(x) < 1.0 for x in p))

    def test_first_formula_still_runs(self):
        # The 8-parameter formula still runs next to the new one (it is not modified).
        th = {"g": 0.6584864446218511, "d": 0.7921010366410883, "a": 0.7684843845294657, "bsc": 0.9054999379896341,
              "w_rdu": 2.5255804668176625, "w_win": 0.5559475217081705, "tau_s": 4.334568235872028,
              "w_lot": 0.12963839740711164}
        p8 = M.predict(M.build_arrays(PROBLEMS[:1]), th)
        self.assertTrue(0.0 < float(p8[0]) < 1.0)


if __name__ == "__main__":
    unittest.main()
