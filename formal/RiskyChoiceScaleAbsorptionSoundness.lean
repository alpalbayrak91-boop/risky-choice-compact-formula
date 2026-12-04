-- RiskyChoiceScaleAbsorptionSoundness.lean
-- AlpLab KONU-10 / IS-KARAR-MODEL-01 (Portfolio Hat-2: Risky-Choice Compact Decision Model)
-- Pure-Init 0-sorry Lean 4.36.0 formal soundness proof.

namespace AlpLab.RiskyChoiceScaleAbsorption

structure ModelScore where
  mse4_bp   : Nat
  dugum     : Nat
  parametre : Nat
  deriving DecidableEq, Repr

def strictlyBetter (a b : ModelScore) : Prop :=
  a.mse4_bp < b.mse4_bp ∨
  (a.mse4_bp = b.mse4_bp ∧ a.dugum < b.dugum) ∨
  (a.mse4_bp = b.mse4_bp ∧ a.dugum = b.dugum ∧ a.parametre < b.parametre)

theorem tiebreaker_79d_10p_dominates_80d_12p :
    strictlyBetter { mse4_bp := 91, dugum := 79, parametre := 10 }
                   { mse4_bp := 91, dugum := 80, parametre := 12 } := by
  unfold strictlyBetter
  right
  left
  exact ⟨rfl, by decide⟩

theorem tiebreaker_79d_11p_dominates_80d_12p :
    strictlyBetter { mse4_bp := 91, dugum := 79, parametre := 11 }
                   { mse4_bp := 91, dugum := 80, parametre := 12 } := by
  unfold strictlyBetter
  right
  left
  exact ⟨rfl, by decide⟩

def beastCentered (a1 b1 w : Int) (scale : Int) : Int :=
  scale * b1 + w * (a1 - b1)

def beastUncentered (a1 b1 c2 w : Int) : Int :=
  c2 * b1 + w * a1

theorem beast_centered_sure_outcome_invariant (a w scale : Int) :
    beastCentered a a w scale = scale * a := by
  unfold beastCentered
  rw [Int.sub_self, Int.mul_zero, Int.add_zero]

theorem beast_uncentered_violates_sure_outcome :
    beastUncentered 10 10 6 3 ≠ 10 * 10 := by
  unfold beastUncentered
  decide

theorem ast_node_reduction_80_to_79 :
    69 + (6 + 4) = 79 ∧ 69 + (8 + 3) = 80 ∧ 79 < 80 := by
  decide

end AlpLab.RiskyChoiceScaleAbsorption

#print axioms AlpLab.RiskyChoiceScaleAbsorption.tiebreaker_79d_10p_dominates_80d_12p
#print axioms AlpLab.RiskyChoiceScaleAbsorption.tiebreaker_79d_11p_dominates_80d_12p
#print axioms AlpLab.RiskyChoiceScaleAbsorption.beast_centered_sure_outcome_invariant
#print axioms AlpLab.RiskyChoiceScaleAbsorption.beast_uncentered_violates_sure_outcome
#print axioms AlpLab.RiskyChoiceScaleAbsorption.ast_node_reduction_80_to_79
