/-
  Negative Control 3 (`rc = 1` required): Falsely flips the sign of the RoPE 90-degree
  phase generator `J(a, b) = (-b, a)` to `wrongJ(a, b) = (b, a)`.
  Concrete counterexample: c=0, s=1, v=(0, 1) -> pairRope=(-1, 0) ≠ pairLinComb=(1, 0).
-/
import KeyWiCertProof

open KeyWiCert

def wrongJ (v : Int × Int) : Int × Int := (v.2, v.1)

theorem neg_keywi_03_wrong_rope_j_sign :
    pairRope 0 1 (0, 1) = pairLinComb 0 1 (0, 1) (wrongJ (0, 1)) := by
  decide
