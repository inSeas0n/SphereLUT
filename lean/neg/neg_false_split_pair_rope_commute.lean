/-
  Negative Control (`rc = 1` required): Falsely claims splitting a RoPE frequency pair
  (permuting only the A half while leaving the B half unpermuted) still commutes with `ropeA`.
-/
import EzKvFusionProof

open EzKvFusion

theorem neg_false_split_pair_rope_commute :
    ∀ (π : Nat → Nat) (c s xA xB : Nat → Int),
      ropeA (reindex π c) (reindex π s) (reindex π xA) xB 0
      = reindex π (ropeA c s xA xB) 0 := by
  intro π c s xA xB
  rfl
