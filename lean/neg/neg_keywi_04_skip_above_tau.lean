/-
  Negative Control 4 (`rc = 1` required): Falsely permits skipping DRAM fetch when the
  certified bound exceeds `tau` (`eps_round + eps_orth + eps_fp = tau + 1`).
  Concrete counterexample: d=1, m=1, D=[[1]], q=(1), k=(5), k_hat=(0), c_hat=(0),
  delta=(5), r_orth=(0), eps_round=5, eps_orth=0, eps_fp=0, tau=4 -> |5 - 0| = 5 > 4.
-/
import KeyWiCertProof

open KeyWiCert

theorem neg_keywi_04_skip_above_tau :
    let D : Nat → Nat → Int := fun _ _ => 1
    let q : Nat → Int := fun _ => 1
    let k : Nat → Int := fun _ => 5
    let k_hat : Nat → Int := fun _ => 0
    let c_hat : Nat → Int := fun _ => 0
    let delta : Nat → Int := fun _ => 5
    let r_orth : Nat → Int := fun _ => 0
    absInt (dotN 1 (projT 1 D q) delta) ≤ 5 →
    absInt (dotN 1 (vecSub q (recon 1 D (projT 1 D q))) r_orth) ≤ 0 →
    absInt (dotN 1 (projT 1 D q) (projT 1 D r_orth)) ≤ 0 →
    (5 + 0 + 0 ≤ 4 + 1) →
    absInt (dotN 1 q k - (dotN 1 q k_hat + dotN 1 (projT 1 D q) c_hat)) ≤ 4 := by
  decide
