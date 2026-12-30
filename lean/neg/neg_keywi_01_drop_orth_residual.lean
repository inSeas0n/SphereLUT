/-
  Negative Control 1 (`rc = 1` required): Falsely drops the omitted orthogonal residual
  term `eps_orth` (`dotN d q_orth r_orth`) from the KeyWi skip soundness gate.
  Concrete counterexample: d=2, m=1, D=[[1],[0]], q=(0,2), k=(0,5), k_hat=(0,0),
  c_hat=(0), delta=(0), r_orth=(0,5), eps_round=0, eps_fp=0, tau=1 -> |10 - 0| = 10 > 1.
-/
import KeyWiCertProof

open KeyWiCert

theorem neg_keywi_01_drop_orth_residual :
    let D : Nat → Nat → Int := fun j i => if j = 0 ∧ i = 0 then 1 else 0
    let q : Nat → Int := fun j => if j = 1 then 2 else 0
    let k : Nat → Int := fun j => if j = 1 then 5 else 0
    let k_hat : Nat → Int := fun _ => 0
    let c_hat : Nat → Int := fun _ => 0
    let delta : Nat → Int := fun _ => 0
    let r_orth : Nat → Int := fun j => if j = 1 then 5 else 0
    absInt (dotN 1 (projT 2 D q) delta) ≤ 0 →
    absInt (dotN 1 (projT 2 D q) (projT 2 D r_orth)) ≤ 0 →
    absInt (dotN 2 q k - (dotN 2 q k_hat + dotN 1 (projT 2 D q) c_hat)) ≤ 1 := by
  decide
