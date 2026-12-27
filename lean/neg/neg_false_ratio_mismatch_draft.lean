/-
  Negative Soundness Control 3 (MUST FAIL Lean 4.36.0 typechecking):
  Falsely claims that sampling `d ~ Q_masked` while dividing by the UNNORMALIZED
  raw draft probability `Q_raw(d)` in the Leviathan–Kalman acceptance ratio
  `min(1, P_masked(d) / Q_raw(d))` preserves the exact masked target distribution `P_masked`.

  Counterexample:
    M = {0, 1}, Q_raw(0) = 1/4, Q_raw(1) = 1/4 (so Z_Q = 1/2, Q_masked(0) = Q_masked(1) = 1/2),
    P_masked(0) = 1/4, P_masked(1) = 3/4.
    Using unnormalized Q_raw(0) = 1/4 in the ratio gives accept prob min(1, (1/4)/(1/4)) = 1,
    so token 0 is emitted with probability >= Q_masked(0) * 1 = 1/2 > 1/4 = P_masked(0)!
-/

import SpecGrammarProof

open SpecGrammarLUT

namespace SpecGrammarNegRatio

/-- False claim (dropping `hsumQ : sumList Q M = DQ` from `SpecGrammarLUT.masked_lk_step_exact_marginal`):
    Using unnormalized raw draft denominator `DQ = 4` when `sumList Q_raw [0, 1] = 2` yields
    `lkSingleStepProb [0, 1] P Q_raw 4 4 _ _ 1 = 32/128 = 1/4 ≠ 3/4 = targetProb [0, 1] P 4 _ 1`. -/
theorem neg_claim_ratio_mismatch_preserves_target :
    let P : Nat → Nat := fun t => if t == 0 then 1 else 3
    let QRaw : Nat → Nat := fun _ => 1
    PosQ.equiv
      (lkSingleStepProb [0, 1] P QRaw 4 4 (by omega) (by omega) 1)
      (targetProb [0, 1] P 4 (by omega) 1) := by
  -- Reduces directly to `128 = 384`, which is unprovable!
  rfl

end SpecGrammarNegRatio
