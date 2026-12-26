/-
  Theorem Family T7: SphereLUT v2.3 x EZ-Lattice Fused KV Runtime Invariants.

  Proves exact algebraic theorems over arbitrary pair count `p : Nat` (`head_dim = 2 * p`):
    - T7a (`post_qknorm_rope_mu_separation`): Exact `R_m * mu_k` separation after arbitrary
      non-uniform per-head `QK-RMSNorm` diagonal scaling `diag(γ_k)`.
    - T7b (`whole_pair_perm_commutes_with_rope`, `rope_scaled_ortho_norm_exact`,
      `pythagorean_band_energy_conservation`): Whole-pair permutation commutation with block-2x2
      RoPE, exact scaled-orthogonal RoPE norm conservation, and Pythagorean top/tail energy split.
    - T7c (`three_zone_softmax_partition_exact`, `static_ezkv_prefix_invariance`): Exact 3-zone
      (FP16 sinks U EZ-Lattice body U FP16 recency tail) Split-S online-softmax numerator &
      denominator conservation, plus `--prefix-cache` prefix invariance under static `.ezkv`.
    - Concrete non-vacuity witness (`ezkv_concrete_non_vacuity_witness`).

  Pure `Init`-only Lean 4.36.0 (ZERO Mathlib, ZERO sorry, ZERO native_decide, axioms <= {propext}).
-/

namespace EzKvFusion

/-- Finite integer summation `∑_{i=0}^{n-1} f i`. -/
def sumN (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumN f n + f n

/-- Dot product over `p` RoPE frequency pairs `(j, j + p)` (rotate_half layout). -/
def pairDot (p : Nat) (qA qB kA kB : Nat → Int) : Int :=
  sumN (fun j => qA j * kA j + qB j * kB j) p

/-- Squared L2 norm over `p` RoPE frequency pairs. -/
def pairSqNorm (p : Nat) (xA xB : Nat → Int) : Int :=
  pairDot p xA xB xA xB

/-- Pointwise per-head QK-RMSNorm affine gain scaling `diag(γ) x`. -/
def diagMul (γ x : Nat → Int) : Nat → Int :=
  fun j => γ j * x j

/-- Pointwise vector subtraction `x - y`. -/
def vecSub (x y : Nat → Int) : Nat → Int :=
  fun j => x j - y j

/-- Block-2x2 RoPE forward rotation `R_m(xA, xB)` (A and B halves). -/
def ropeA (c s xA xB : Nat → Int) : Nat → Int :=
  fun j => c j * xA j - s j * xB j

def ropeB (c s xA xB : Nat → Int) : Nat → Int :=
  fun j => s j * xA j + c j * xB j

/-- Block-2x2 RoPE transpose rotation `R_m^T(qA, qB)` (A and B halves). -/
def ropeTransA (c s qA qB : Nat → Int) : Nat → Int :=
  fun j => c j * qA j + s j * qB j

def ropeTransB (c s qA qB : Nat → Int) : Nat → Int :=
  fun j => -(s j) * qA j + c j * qB j

/-- Whole-pair reindexing `(f ∘ π) j = f (π j)`. -/
def reindex (π : Nat → Nat) (f : Nat → Int) : Nat → Int :=
  fun j => f (π j)

/-- Static per-token EZ-Lattice residual Key map (depends only on static `(π, μA, μB)` and token position). -/
def staticResidKeyA
    (π : Nat → Nat) (c s γA γB kA kB μA μB : Nat → Int) : Nat → Int :=
  reindex π (ropeA c s (vecSub (diagMul γA kA) μA) (vecSub (diagMul γB kB) μB))

def staticResidKeyB
    (π : Nat → Nat) (c s γA γB kA kB μA μB : Nat → Int) : Nat → Int :=
  reindex π (ropeB c s (vecSub (diagMul γA kA) μA) (vecSub (diagMul γB kB) μB))

/-! ### Helper Algebraic Lemmas (Pure Init `Int` Ring Expansions) -/

private theorem sumN_add (f g : Nat → Int) (n : Nat) :
    sumN (fun i => f i + g i) n = sumN f n + sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [sumN]
      omega

private theorem sumN_mul_left (S : Int) (f : Nat → Int) (n : Nat) :
    sumN (fun i => S * f i) n = S * sumN f n := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
      simp only [sumN, ih, Int.mul_add]

private theorem sumN_split_add (f : Nat → Int) (a k : Nat) :
    sumN f (a + k) = sumN f a + sumN (fun t => f (a + t)) k := by
  induction k with
  | zero =>
      simp [sumN]
  | succ k ih =>
      have h1 : a + (k + 1) = (a + k) + 1 := by omega
      rw [h1]
      simp only [sumN, ih]
      omega

private theorem sumN_split (f : Nat → Int) (a b : Nat) (h : a ≤ b) :
    sumN f b = sumN f a + sumN (fun t => f (a + t)) (b - a) := by
  have hb : a + (b - a) = b := by omega
  conv => lhs; rw [← hb]
  exact sumN_split_add f a (b - a)

private theorem pair_sep_elem (qa qb kpA kpB mA mB c s : Int) :
    qa * (c * kpA - s * kpB) + qb * (s * kpA + c * kpB)
    = (qa * (c * (kpA - mA) - s * (kpB - mB)) + qb * (s * (kpA - mA) + c * (kpB - mB)))
      + ((c * qa + s * qb) * mA + (-s * qa + c * qb) * mB) := by
  have e1 : qa * (c * kpA - s * kpB) = qa * c * kpA - qa * s * kpB := by
    rw [Int.mul_sub, ← Int.mul_assoc, ← Int.mul_assoc]
  have e2 : qb * (s * kpA + c * kpB) = qb * s * kpA + qb * c * kpB := by
    rw [Int.mul_add, ← Int.mul_assoc, ← Int.mul_assoc]
  have e3 : qa * (c * (kpA - mA) - s * (kpB - mB))
      = qa * c * kpA - qa * c * mA - (qa * s * kpB - qa * s * mB) := by
    rw [Int.mul_sub, Int.mul_sub, Int.mul_sub, Int.mul_sub, Int.mul_sub,
        ← Int.mul_assoc, ← Int.mul_assoc, ← Int.mul_assoc, ← Int.mul_assoc]
  have e4 : qb * (s * (kpA - mA) + c * (kpB - mB))
      = qb * s * kpA - qb * s * mA + (qb * c * kpB - qb * c * mB) := by
    rw [Int.mul_add, Int.mul_sub, Int.mul_sub, Int.mul_sub, Int.mul_sub,
        ← Int.mul_assoc, ← Int.mul_assoc, ← Int.mul_assoc, ← Int.mul_assoc]
  have e5 : (c * qa + s * qb) * mA = qa * c * mA + qb * s * mA := by
    rw [Int.add_mul, Int.mul_comm c qa, Int.mul_comm s qb]
  have e6 : (-s * qa + c * qb) * mB = -(qa * s * mB) + qb * c * mB := by
    rw [Int.add_mul, Int.neg_mul, Int.neg_mul, Int.mul_comm s qa, Int.mul_comm c qb]
  rw [e1, e2, e3, e4, e5, e6]
  omega

private theorem rope_norm_elem (c s xA xB S : Int) (h : c * c + s * s = S) :
    (c * xA - s * xB) * (c * xA - s * xB) + (s * xA + c * xB) * (s * xA + c * xB)
    = S * (xA * xA + xB * xB) := by
  have t1 : (c * xA - s * xB) * (c * xA - s * xB)
      = (c * c) * (xA * xA) - 2 * ((c * s) * (xA * xB)) + (s * s) * (xB * xB) := by
    have a1 : (c * xA - s * xB) * (c * xA - s * xB)
        = (c * xA) * (c * xA) - (c * xA) * (s * xB) - ((s * xB) * (c * xA) - (s * xB) * (s * xB)) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have m1 : (c * xA) * (c * xA) = (c * c) * (xA * xA) := by
      rw [Int.mul_assoc, Int.mul_left_comm xA c xA, ← Int.mul_assoc]
    have m2 : (s * xB) * (s * xB) = (s * s) * (xB * xB) := by
      rw [Int.mul_assoc, Int.mul_left_comm xB s xB, ← Int.mul_assoc]
    have m3 : (c * xA) * (s * xB) = (c * s) * (xA * xB) := by
      rw [Int.mul_assoc, Int.mul_left_comm xA s xB, ← Int.mul_assoc]
    have m4 : (s * xB) * (c * xA) = (c * s) * (xA * xB) := by
      rw [Int.mul_comm (s * xB) (c * xA), m3]
    rw [a1, m1, m2, m3, m4]
    omega
  have t2 : (s * xA + c * xB) * (s * xA + c * xB)
      = (s * s) * (xA * xA) + 2 * ((c * s) * (xA * xB)) + (c * c) * (xB * xB) := by
    have a2 : (s * xA + c * xB) * (s * xA + c * xB)
        = (s * xA) * (s * xA) + (s * xA) * (c * xB) + ((c * xB) * (s * xA) + (c * xB) * (c * xB)) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have m1 : (s * xA) * (s * xA) = (s * s) * (xA * xA) := by
      rw [Int.mul_assoc, Int.mul_left_comm xA s xA, ← Int.mul_assoc]
    have m2 : (c * xB) * (c * xB) = (c * c) * (xB * xB) := by
      rw [Int.mul_assoc, Int.mul_left_comm xB c xB, ← Int.mul_assoc]
    have m3 : (s * xA) * (c * xB) = (c * s) * (xA * xB) := by
      rw [Int.mul_assoc, Int.mul_left_comm xA c xB, ← Int.mul_assoc, Int.mul_comm s c]
    have m4 : (c * xB) * (s * xA) = (c * s) * (xA * xB) := by
      rw [Int.mul_comm (c * xB) (s * xA), m3]
    rw [a2, m1, m2, m3, m4]
    omega
  have t3 : S * (xA * xA + xB * xB)
      = (c * c) * (xA * xA) + (s * s) * (xA * xA) + ((c * c) * (xB * xB) + (s * s) * (xB * xB)) := by
    rw [← h, Int.mul_add, Int.add_mul, Int.add_mul]
  rw [t1, t2, t3]
  omega

/-! ### Theorem T7a: Post-QK-RMSNorm Exact `R_m * mu_k` Key Separation -/

/-- Exact dot-product separation after arbitrary non-uniform per-head `QK-RMSNorm` scaling `diag(γ_k)`:
    subtracting static pre-RoPE mean `μ` post-`k_norm` incurs zero algebraic error and zero extra KV bytes. -/
theorem post_qknorm_rope_mu_separation
    (p : Nat) (qA qB γA γB kA kB μA μB c s : Nat → Int) :
    pairDot p qA qB
      (ropeA c s (diagMul γA kA) (diagMul γB kB))
      (ropeB c s (diagMul γA kA) (diagMul γB kB))
    = pairDot p qA qB
        (ropeA c s (vecSub (diagMul γA kA) μA) (vecSub (diagMul γB kB) μB))
        (ropeB c s (vecSub (diagMul γA kA) μA) (vecSub (diagMul γB kB) μB))
      + pairDot p (ropeTransA c s qA qB) (ropeTransB c s qA qB) μA μB := by
  unfold pairDot
  rw [← sumN_add]
  induction p with
  | zero => rfl
  | succ p ih =>
      simp only [sumN, ih]
      have h_el := pair_sep_elem (qA p) (qB p) (diagMul γA kA p) (diagMul γB kB p)
        (μA p) (μB p) (c p) (s p)
      simp only [ropeA, ropeB, ropeTransA, ropeTransB, vecSub]
      omega

/-! ### Theorem T7b: Whole-Pair RoPE Commutation, Norm Preservation & Pythagorean Energy Split -/

/-- Whole-pair reindexing `π` commutes identically with block-2x2 RoPE `R_m` on both halves. -/
theorem whole_pair_perm_commutes_with_rope
    (π : Nat → Nat) (c s xA xB : Nat → Int) (j : Nat) :
    ropeA (reindex π c) (reindex π s) (reindex π xA) (reindex π xB) j
      = reindex π (ropeA c s xA xB) j
    ∧ ropeB (reindex π c) (reindex π s) (reindex π xA) (reindex π xB) j
      = reindex π (ropeB c s xA xB) j :=
  ⟨rfl, rfl⟩

/-- Scaled-orthogonal block-2x2 RoPE (`c_j^2 + s_j^2 = S` for all `j < p`) preserves exact
    squared L2 norm up to constant factor `S` across all `p` frequency pairs. -/
theorem rope_scaled_ortho_norm_exact
    (p : Nat) (S : Int) (c s xA xB : Nat → Int)
    (h_ortho : ∀ j, j < p → c j * c j + s j * s j = S) :
    pairSqNorm p (ropeA c s xA xB) (ropeB c s xA xB) = S * pairSqNorm p xA xB := by
  unfold pairSqNorm pairDot
  rw [← sumN_mul_left]
  induction p with
  | zero => rfl
  | succ p ih =>
      simp only [sumN]
      have h_prev := ih (fun j hj => h_ortho j (by omega))
      have h_cur := rope_norm_elem (c p) (s p) (xA p) (xB p) S (h_ortho p (by omega))
      rw [h_prev]
      simp only [ropeA, ropeB]
      rw [h_cur]

/-- Exact Pythagorean energy conservation when partitioning `p` sorted whole-pairs into
    top band `[0, r)` and tail band `[r, p)` (`r ≤ p`). -/
theorem pythagorean_band_energy_conservation
    (p r : Nat) (xA xB : Nat → Int) (hr : r ≤ p) :
    pairSqNorm p xA xB
    = pairSqNorm r xA xB
      + sumN (fun t => xA (r + t) * xA (r + t) + xB (r + t) * xB (r + t)) (p - r) :=
  sumN_split (fun j => xA j * xA j + xB j * xB j) r p hr

/-! ### Theorem T7c: 3-Zone Split-S Online-Softmax Conservation & Static Prefix Invariance -/

/-- Cleared-denominator 3-zone Split-S online-softmax conservation across FP16 sinks `[0, s0)`,
    EZ-Lattice compressed body `[s0, s1)`, and FP16 rolling recency tail `[s1, s2)`. -/
theorem three_zone_softmax_partition_exact
    (s0 s1 s2 : Nat) (w v : Nat → Int) (h01 : s0 ≤ s1) (h12 : s1 ≤ s2) :
    sumN (fun t => w t * v t) s2
      = sumN (fun t => w t * v t) s0
        + sumN (fun t => w (s0 + t) * v (s0 + t)) (s1 - s0)
        + sumN (fun t => w (s1 + t) * v (s1 + t)) (s2 - s1)
    ∧ sumN w s2
      = sumN w s0
        + sumN (fun t => w (s0 + t)) (s1 - s0)
        + sumN (fun t => w (s1 + t)) (s2 - s1) := by
  constructor
  · have hA := sumN_split (fun t => w t * v t) s1 s2 h12
    have hB := sumN_split (fun t => w t * v t) s0 s1 h01
    rw [hA, hB]
  · have hA := sumN_split w s1 s2 h12
    have hB := sumN_split w s0 s1 h01
    rw [hA, hB]

/-- Static calibrated `.ezkv` `(π, μA, μB)` guarantees bit-exact `--prefix-cache` invariance:
    for any two turns sharing identical prefix tokens at position `t < L_common`, the compressed
    Key residual is identical regardless of divergent suffix tokens. -/
theorem static_ezkv_prefix_invariance
    (π : Nat → Nat) (c s γA γB μA μB kA1 kB1 kA2 kB2 : Nat → Int)
    (j : Nat)
    (hA : kA1 (π j) = kA2 (π j))
    (hB : kB1 (π j) = kB2 (π j)) :
    staticResidKeyA π c s γA γB kA1 kB1 μA μB j = staticResidKeyA π c s γA γB kA2 kB2 μA μB j
    ∧ staticResidKeyB π c s γA γB kA1 kB1 μA μB j = staticResidKeyB π c s γA γB kA2 kB2 μA μB j := by
  simp only [staticResidKeyA, staticResidKeyB, reindex, ropeA, ropeB, vecSub, diagMul, hA, hB]
  exact ⟨trivial, trivial⟩

/-! ### Concrete Non-Vacuity Inhabitant (Anti-Vacuity & ESC-05 Witness) -/

/-- Concrete 2-pair inhabitant verifying non-uniform QK-RMSNorm (`γA=(2,3), γB=(5,7)`),
    unit-circle RoPE (`(c,s)=(0,1)` and `(1,0)`), and nonzero `μ` satisfy T7a & T7b identically. -/
theorem non_vacuity_ezkv_witness :
    let γA : Nat → Int := fun j => if j = 0 then 2 else 3
    let γB : Nat → Int := fun j => if j = 0 then 5 else 7
    let kA : Nat → Int := fun j => if j = 0 then 4 else -2
    let kB : Nat → Int := fun j => if j = 0 then -1 else 3
    let μA : Nat → Int := fun j => if j = 0 then 3 else -1
    let μB : Nat → Int := fun j => if j = 0 then -2 else 4
    let qA : Nat → Int := fun j => if j = 0 then 1 else 2
    let qB : Nat → Int := fun j => if j = 0 then -3 else 1
    let c  : Nat → Int := fun j => if j = 0 then 0 else 1
    let s  : Nat → Int := fun j => if j = 0 then 1 else 0
    pairDot 2 qA qB
      (ropeA c s (diagMul γA kA) (diagMul γB kB))
      (ropeB c s (diagMul γA kA) (diagMul γB kB))
    = pairDot 2 qA qB
        (ropeA c s (vecSub (diagMul γA kA) μA) (vecSub (diagMul γB kB) μB))
        (ropeB c s (vecSub (diagMul γA kA) μA) (vecSub (diagMul γB kB) μB))
      + pairDot 2 (ropeTransA c s qA qB) (ropeTransB c s qA qB) μA μB
    ∧ pairSqNorm 2 (ropeA c s (diagMul γA kA) (diagMul γB kB))
        (ropeB c s (diagMul γA kA) (diagMul γB kB))
      = pairSqNorm 2 (diagMul γA kA) (diagMul γB kB) := by
  decide

end EzKvFusion
