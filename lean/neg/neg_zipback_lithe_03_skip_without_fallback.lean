/-
  Negative Control 3 (`rc = 1` required): Falsely claims skipping ZipBack fallback when
  KeyWi does NOT certify (`eps_total = 10 > tau = 4`) still bounds logit error by `tau`.
  Concrete counterexample: d=2, m=1, D=[[1],[0]], q=(0,2), k=(0,5), k_hat=(0,0),
  c_hat=(0), delta=(0), r_orth=(0,5), eps_total=10 > tau=4 -> |10 - 0| = 10 > 4.
-/
import ZipBackLitheProof

open ZipBackLithe
open KeyWiCert

theorem neg_zipback_lithe_03_skip_without_fallback :
    let D : Nat → Nat → Int := fun j i => if j = 0 ∧ i = 0 then 1 else 0
    let q : Nat → Int := fun j => if j = 1 then 2 else 0
    let k : Nat → Int := fun j => if j = 1 then 5 else 0
    let k_hat : Nat → Int := fun _ => 0
    let c_hat : Nat → Int := fun _ => 0
    let approx_no_fallback := dotN 2 q k_hat + dotN 1 (projT 2 D q) c_hat
    (10 > 4) →
    absInt (dotN 2 q k - approx_no_fallback) ≤ 4 := by
  decide
