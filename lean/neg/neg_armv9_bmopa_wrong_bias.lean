/-
  Mandatory Hard-Negative Soundness Control for `Armv9SphereLutSme2Proof.lean`.
  MUST FAIL Lean elaboration: wrong Dual-Packed BMOPA bias (`- 16` instead of `- 32`)
  gives `32 = 48` at `c0 = c1 = d0 = d1 = 0`.
-/

namespace Armv9SphereLutSme2Neg

def bipolarBit (u v : Nat) : Int := if u % 2 == v % 2 then 1 else -1
def xnorBitVal (u v : Nat) : Int := if u % 2 == v % 2 then 1 else 0

def bipolarDot : Nat → Nat → Nat → Int
  | 0, _, _ => 0
  | k + 1, u, v => bipolarBit u v + bipolarDot k (u / 2) (v / 2)

def xnorPop : Nat → Nat → Nat → Int
  | 0, _, _ => 0
  | k + 1, u, v => xnorBitVal u v + xnorPop k (u / 2) (v / 2)

theorem neg_false_dual_packed_k4_wrong_bias :
    bipolarDot 16 0 0 + bipolarDot 16 0 0 = 2 * xnorPop 32 0 0 - 16 := by
  decide

end Armv9SphereLutSme2Neg
