/-
  Negative Control 2 (`rc = 1` required): Falsely claims a corrupted non-orthogonal
  Hadamard block (`badH` replacing the `(1, 1)` entry `-1` with `+1`) satisfies
  column orthogonality `(badH^T badH)_{0, 1} = 0`.
  Concrete counterexample: `1 * 1 + 1 * 1 = 2 ≠ 0`.
-/
import ZipBackLitheProof

open ZipBackLithe
open KeyWiCert

def badHadamard2 (r c : Nat) : Int :=
  if r = 1 ∧ c = 1 then 1 else hadamard 1 r c

theorem neg_zipback_lithe_02_non_ortho_hadamard :
    sumN (fun r => badHadamard2 r 0 * badHadamard2 r 1) 2 = 0 := by
  decide
