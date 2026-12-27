/-
  Negative Soundness Control 7 (MUST FAIL Lean 4.36.0 typechecking):
  Falsely claims that a lossy Qwen3 `<think>...</think>` stream splitter (which drops the
  first content token after `</think>`) still satisfies exact lossless round-trip
  reconstruction `openTok :: p.1 ++ closeTok :: p.2 = openTok :: r ++ closeTok :: c`.
  Fails strictly on `[151667, 10, 151668] = [151667, 10, 151668, 20]`.
-/

import SpecGrammarProof

open SpecGrammarLUT

namespace SpecGrammarNegThinkSplitLossy

/-- Lossy wrapper dropping the first post-`</think>` content token after `SpecGrammarLUT.splitThinkStream`. -/
def splitThinkStreamLossy (openTok closeTok : Nat) (xs : List Nat) : List Nat × List Nat :=
  let p := splitThinkStream openTok closeTok xs
  (p.1, p.2.tail)

/-- False claim: dropping the first content token after `SpecGrammarLUT.splitThinkStream` still
    satisfies the `qwen3_think_partition_bijection` round-trip on `[151667, 10, 151668, 20]`. -/
theorem neg_claim_lossy_think_split_bijective :
    let openTok : Nat := 151667
    let closeTok : Nat := 151668
    let r : List Nat := [10]
    let c : List Nat := [20]
    let p := splitThinkStreamLossy openTok closeTok (openTok :: r ++ closeTok :: c)
    openTok :: p.1 ++ closeTok :: p.2 = openTok :: r ++ closeTok :: c := by
  -- Reduces directly to `[151667, 10, 151668] = [151667, 10, 151668, 20]`, unprovable!
  rfl

end SpecGrammarNegThinkSplitLossy
