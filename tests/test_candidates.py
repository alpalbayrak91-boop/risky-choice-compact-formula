"""Candidate formulas (candidates.py) against predictions of the search's expression interpreter, recorded on
2 Dec 2026 for 8 choices13k problems at the submitted parameter values. No network needed."""
import json, os, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import model as M  # noqa: E402
import robustness as R  # noqa: E402

REF = json.load(open(os.path.join(HERE, "candidate_reference.json")))


class Candidates(unittest.TestCase):
    def test_against_interpreter(self):
        v = M.build_arrays(REF["problems"])
        for name, want in REF["expected"].items():
            predict, names, start = R.MODELS[name]
            got = predict(v, dict(start))
            for g, w in zip(got, want):
                self.assertAlmostEqual(float(g), w, places=9, msg=name)

    def test_variants_have_fewer_free_parameters(self):
        for name, d in R.VARIANTS.items():
            _, free, _, _ = R.spec(name)
            self.assertLess(len(free), 12, name)


if __name__ == "__main__":
    unittest.main()
