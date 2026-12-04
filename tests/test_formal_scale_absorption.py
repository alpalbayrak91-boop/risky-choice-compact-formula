import re
import unittest
from pathlib import Path


class FormalScaleAbsorptionCertificate(unittest.TestCase):
    def test_lean_certificate_present_and_sorry_free(self) -> None:
        lean_path = Path(__file__).resolve().parent.parent / "formal" / "RiskyChoiceScaleAbsorptionSoundness.lean"
        self.assertTrue(lean_path.is_file(), f"Missing {lean_path}")
        raw = lean_path.read_text(encoding="utf-8")
        code = re.sub(r"--[^\n]*", "", raw)
        self.assertIsNone(re.search(r"\bsorry\b", code))
        self.assertIsNone(re.search(r"\bnative_decide\b", code))
        for thm in (
            "tiebreaker_79d_10p_dominates_80d_12p",
            "tiebreaker_79d_11p_dominates_80d_12p",
            "beast_centered_sure_outcome_invariant",
            "ast_node_reduction_80_to_79",
        ):
            self.assertIn(f"theorem {thm}", code)


if __name__ == "__main__":
    unittest.main()
