/-
  Negative Control (`rc = 1` required): Falsely claims online EMA mean drift (`μA1 ≠ μA2`)
  preserves bit-exact `--prefix-cache` residual keys across turns.
-/
import EzKvFusionProof

open EzKvFusion

theorem neg_false_ema_prefix_invariance :
    ∀ (π : Nat → Nat) (c s γA γB kA kB μA1 μA2 μB : Nat → Int),
      staticResidKeyA π c s γA γB kA kB μA1 μB 0
      = staticResidKeyA π c s γA γB kA kB μA2 μB 0 := by
  intro π c s γA γB kA kB μA1 μA2 μB
  rfl
