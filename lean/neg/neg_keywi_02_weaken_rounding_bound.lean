/-
  Negative Control 2 (`rc = 1` required): Falsely weakens the L1 rounding bound by halving
  `delta_inf` (`2 * |dotN m u delta| ≤ l1NormN m u * delta_inf`).
  Concrete counterexample: m=1, u=(1), delta=(2), delta_inf=2 -> 2 * 2 = 4 > 1 * 2 = 2.
-/
import KeyWiCertProof

open KeyWiCert

theorem neg_keywi_02_weaken_rounding_bound :
    let u : Nat → Int := fun _ => 1
    let delta : Nat → Int := fun _ => 2
    absInt (delta 0) ≤ 2 →
    2 * absInt (dotN 1 u delta) ≤ l1NormN 1 u * 2 := by
  decide
