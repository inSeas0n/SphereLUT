/-
  Negative Control (`rc = 1` required): Falsely claims applying RoPE BEFORE non-uniform
  per-head QK-RMSNorm (`diagMul γ`) equals applying RoPE AFTER `diagMul γ`.
  Concrete counterexample: γA=1, γB=3, c=0, s=1, kA=1, kB=0 gives `0` vs `0` on A and `3` vs `1` on B.
-/
import EzKvFusionProof

open EzKvFusion

theorem neg_false_pre_qknorm_rope_separation :
    ∀ (γA γB kA kB c s : Nat → Int),
      diagMul γB (ropeB c s kA kB) 0 = ropeB c s (diagMul γA kA) (diagMul γB kB) 0 := by
  intro γA γB kA kB c s
  rfl
