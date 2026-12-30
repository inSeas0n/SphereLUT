/-
  Theorem Family T8: SphereLUT v2.4 KeyWi Certified KV Reads (arXiv:2612.31856).

  Proves exact algebraic and sound-certification invariants over arbitrary head dimension
  `d : Nat` and prefill-subspace rank `m : Nat` in pure `Init`-only Lean 4.36.0:
    - T8a (`keywi_ortho_decomp_exact`): Exact decomposition of quantization-error inner product
      `dotN d q e` into `dotN m u c_hat + dotN m u delta + dotN d q_orth r_orth + dotN m u proj_r`
      where `e = recon m D (vecAdd c_hat delta) + r_orth`, `u = projT d D q`,
      `q_orth = vecSub q (recon m D u)`, and `proj_r = projT d D r_orth` (holds even under
      non-zero finite-precision basis orthogonality defect `D^T D ≠ I_m`).
    - T8b (`keywi_l1_rounding_bound_sound`, `keywi_cauchy_schwarz_sq_bound`): Exact L1 rounding
      bound `|dotN m u delta| ≤ l1NormN m u * delta_inf` when `∀ i < m, |delta i| ≤ delta_inf`,
      plus exact integer Cauchy-Schwarz `(dotN n a b)^2 ≤ sqNormN n a * sqNormN n b` proved via
      inductive Lagrange identity (zero `Real.sqrt`, zero Mathlib).
    - T8c (`keywi_skip_soundness_gate`): Deterministic DRAM-fetch skip soundness: if
      `eps_round ≥ |dotN m u delta|`, `eps_orth ≥ |dotN d q_orth r_orth|`,
      `eps_fp ≥ |dotN m u proj_r|`, and `eps_round + eps_orth + eps_fp ≤ tau`, then
      `|true_logit - corrected_logit| ≤ tau`.
    - T8d (`keywi_rope_phase_closed_invariance`): Block-2x2 RoPE rotation
      `R(c, s)(xA, xB) = (c*xA - s*xB, s*xA + c*xB)` lies identically in the linear span of
      `(xA, xB)` and `J(xA, xB) = (-xB, xA)`, so any `J`-closed linear subspace is invariant
      under arbitrary decode-position RoPE rotations.
    - T8e (`keywi_concrete_non_vacuity_witness`): Explicit non-trivial concrete witness (`d=4, m=2`)
      simultaneously inhabiting `T8a`–`T8d` (`ESC-05` anti-vacuity cure).

  Pure `Init`-only Lean 4.36.0 (ZERO Mathlib, ZERO sorry, ZERO native_decide,
  axioms <= {propext, Classical.choice, Quot.sound}; 4/6 strictly <= {propext, Quot.sound}).
-/

namespace KeyWiCert

/-- Finite integer summation `∑_{i=0}^{n-1} f i`. -/
def sumN (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumN f n + f n

/-- Integer absolute value `|x|` staying in `Int`. -/
def absInt (x : Int) : Int :=
  if x < 0 then -x else x

/-- Finite integer inner product `∑_{i=0}^{n-1} a i * b i`. -/
def dotN (n : Nat) (a b : Nat → Int) : Int :=
  sumN (fun i => a i * b i) n

/-- Finite integer L1 norm `∑_{i=0}^{n-1} |a i|`. -/
def l1NormN (n : Nat) (a : Nat → Int) : Int :=
  sumN (fun i => absInt (a i)) n

/-- Finite integer squared L2 norm `∑_{i=0}^{n-1} (a i)^2`. -/
def sqNormN (n : Nat) (a : Nat → Int) : Int :=
  dotN n a a

/-- Pointwise vector addition `a + b`. -/
def vecAdd (a b : Nat → Int) : Nat → Int :=
  fun i => a i + b i

/-- Pointwise vector subtraction `a - b`. -/
def vecSub (a b : Nat → Int) : Nat → Int :=
  fun i => a i - b i

/-- Basis reconstruction `(D * x)_j = ∑_{i=0}^{m-1} D j i * x i` for `D : Z^{d × m}`. -/
def recon (m : Nat) (D : Nat → Nat → Int) (x : Nat → Int) : Nat → Int :=
  fun j => sumN (fun i => D j i * x i) m

/-- Transpose projection `(D^T * v)_i = ∑_{j=0}^{d-1} D j i * v j` for `D : Z^{d × m}`. -/
def projT (d : Nat) (D : Nat → Nat → Int) (v : Nat → Int) : Nat → Int :=
  fun i => sumN (fun j => D j i * v j) d

/-- Block-2x2 RoPE 90-degree phase generator `J(a, b) = (-b, a)`. -/
def pairJ (v : Int × Int) : Int × Int :=
  (-v.2, v.1)

/-- Block-2x2 RoPE rotation `R(c, s)(a, b) = (c * a - s * b, s * a + c * b)`. -/
def pairRope (c s : Int) (v : Int × Int) : Int × Int :=
  (c * v.1 - s * v.2, s * v.1 + c * v.2)

/-- Linear combination `α • u + β • w` in `Z × Z`. -/
def pairLinComb (α β : Int) (u w : Int × Int) : Int × Int :=
  (α * u.1 + β * w.1, α * u.2 + β * w.2)

/-- Multi-pair RoPE forward rotation halves `R_m(xA, xB)`. -/
def ropeA (c s xA xB : Nat → Int) : Nat → Int :=
  fun j => c j * xA j - s j * xB j

def ropeB (c s xA xB : Nat → Int) : Nat → Int :=
  fun j => s j * xA j + c j * xB j

/-! ### Helper Algebraic Lemmas (Pure Init `Int` Ring & Order Properties) -/

private theorem sumN_congr (f g : Nat → Int) (n : Nat) (h : ∀ i, i < n → f i = g i) :
    sumN f n = sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [sumN]
      have hprev := ih (fun i hi => h i (by omega))
      have hcur := h n (by omega)
      rw [hprev, hcur]

private theorem sumN_add (f g : Nat → Int) (n : Nat) :
    sumN (fun i => f i + g i) n = sumN f n + sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [sumN, ih]
      omega

private theorem sumN_sub (f g : Nat → Int) (n : Nat) :
    sumN (fun i => f i - g i) n = sumN f n - sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [sumN, ih]
      omega

private theorem sumN_mul_left (c : Int) (f : Nat → Int) (n : Nat) :
    sumN (fun i => c * f i) n = c * sumN f n := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
      simp only [sumN, ih, Int.mul_add]

private theorem sumN_mul_right (f : Nat → Int) (c : Int) (n : Nat) :
    sumN (fun i => f i * c) n = sumN f n * c := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
      simp only [sumN, ih, Int.add_mul]

private theorem sumN_swap (f : Nat → Nat → Int) (d m : Nat) :
    sumN (fun j => sumN (fun i => f j i) m) d =
    sumN (fun i => sumN (fun j => f j i) d) m := by
  induction d with
  | zero =>
      simp only [sumN]
      induction m with
      | zero => rfl
      | succ m ihm =>
          simp only [sumN, ← ihm]
          omega
  | succ d ihd =>
      simp only [sumN]
      rw [ihd, ← sumN_add]

private theorem dotN_comm (n : Nat) (a b : Nat → Int) :
    dotN n a b = dotN n b a := by
  unfold dotN
  apply sumN_congr
  intro i _
  exact Int.mul_comm (a i) (b i)

private theorem dotN_add_right (n : Nat) (a b c : Nat → Int) :
    dotN n a (vecAdd b c) = dotN n a b + dotN n a c := by
  unfold dotN vecAdd
  rw [← sumN_add]
  apply sumN_congr
  intro i _
  exact Int.mul_add (a i) (b i) (c i)

private theorem dotN_sub_right (n : Nat) (a b c : Nat → Int) :
    dotN n a (vecSub b c) = dotN n a b - dotN n a c := by
  unfold dotN vecSub
  rw [← sumN_sub]
  apply sumN_congr
  intro i _
  exact Int.mul_sub (a i) (b i) (c i)

private theorem dotN_recon_eq_dotN_projT (d m : Nat) (D : Nat → Nat → Int) (v x : Nat → Int) :
    dotN d v (recon m D x) = dotN m (projT d D v) x := by
  unfold dotN recon projT
  have hL :
      sumN (fun j => v j * sumN (fun i => D j i * x i) m) d
      = sumN (fun j => sumN (fun i => v j * (D j i * x i)) m) d := by
    apply sumN_congr
    intro j _
    exact (sumN_mul_left (v j) (fun i => D j i * x i) m).symm
  have hR :
      sumN (fun i => sumN (fun j => D j i * v j) d * x i) m
      = sumN (fun i => sumN (fun j => (D j i * v j) * x i) d) m := by
    apply sumN_congr
    intro i _
    exact (sumN_mul_right (fun j => D j i * v j) (x i) d).symm
  rw [hL, hR, sumN_swap]
  apply sumN_congr
  intro i _
  apply sumN_congr
  intro j _
  rw [← Int.mul_assoc, Int.mul_comm (v j) (D j i)]

private theorem absInt_nonneg (x : Int) : 0 ≤ absInt x := by
  unfold absInt
  split <;> omega

private theorem absInt_add_le (a b : Int) : absInt (a + b) ≤ absInt a + absInt b := by
  unfold absInt
  split <;> split <;> split <;> omega

private theorem absInt_ofNat (n : Nat) : absInt (Int.ofNat n) = Int.ofNat n := by
  unfold absInt
  change (if (n : Int) < 0 then -(n : Int) else (n : Int)) = (n : Int)
  split <;> omega

private theorem absInt_negSucc (n : Nat) : absInt (Int.negSucc n) = Int.ofNat (n + 1) := by
  unfold absInt
  change (if Int.negSucc n < 0 then -Int.negSucc n else Int.negSucc n) = ((n + 1 : Nat) : Int)
  split <;> omega

private theorem absInt_mul (a b : Int) : absInt (a * b) = absInt a * absInt b := by
  cases a with
  | ofNat m =>
      cases b with
      | ofNat n =>
          rw [absInt_ofNat, absInt_ofNat]
          exact absInt_ofNat (m * n)
      | negSucc n =>
          rw [absInt_ofNat, absInt_negSucc]
          cases m with
          | zero => simp [absInt]
          | succ m =>
              have hneg : Int.ofNat (m + 1) * Int.negSucc n = Int.negSucc ((m + 1) * (n + 1) - 1) := by
                change Int.negOfNat ((m + 1) * (n + 1)) = Int.negSucc ((m + 1) * (n + 1) - 1)
                cases hk : (m + 1) * (n + 1) with
                | zero => exact absurd hk (Nat.mul_ne_zero (Nat.succ_ne_zero m) (Nat.succ_ne_zero n))
                | succ k => rfl
              rw [hneg, absInt_negSucc]
              have hpos : (m + 1) * (n + 1) - 1 + 1 = (m + 1) * (n + 1) := by
                have hgt : 0 < (m + 1) * (n + 1) := Nat.mul_pos (Nat.succ_pos m) (Nat.succ_pos n)
                omega
              rw [hpos]
              rfl
  | negSucc m =>
      cases b with
      | ofNat n =>
          rw [absInt_negSucc, absInt_ofNat]
          cases n with
          | zero => simp [absInt]
          | succ n =>
              have hneg : Int.negSucc m * Int.ofNat (n + 1) = Int.negSucc ((m + 1) * (n + 1) - 1) := by
                change Int.negOfNat ((m + 1) * (n + 1)) = Int.negSucc ((m + 1) * (n + 1) - 1)
                cases hk : (m + 1) * (n + 1) with
                | zero => exact absurd hk (Nat.mul_ne_zero (Nat.succ_ne_zero m) (Nat.succ_ne_zero n))
                | succ k => rfl
              rw [hneg, absInt_negSucc]
              have hpos : (m + 1) * (n + 1) - 1 + 1 = (m + 1) * (n + 1) := by
                have hgt : 0 < (m + 1) * (n + 1) := Nat.mul_pos (Nat.succ_pos m) (Nat.succ_pos n)
                omega
              rw [hpos]
              rfl
      | negSucc n =>
          rw [absInt_negSucc, absInt_negSucc]
          exact absInt_ofNat ((m + 1) * (n + 1))

private theorem mul_le_mul_nonneg_left (a b c : Int) (hbc : b ≤ c) (ha : 0 ≤ a) :
    a * b ≤ a * c := by
  have hdiff : 0 ≤ a * (c - b) := by
    cases a with
    | ofNat m =>
        cases hd : c - b with
        | ofNat k => exact Int.natCast_nonneg (m * k)
        | negSucc k => omega
    | negSucc m => omega
  rw [Int.mul_sub] at hdiff
  omega

private theorem sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases x with
  | ofNat n => exact Int.natCast_nonneg (n * n)
  | negSucc n => exact Int.natCast_nonneg ((n + 1) * (n + 1))

private theorem sumN_sq_nonneg (f : Nat → Int) (n : Nat) :
    0 ≤ sumN (fun i => f i * f i) n := by
  induction n with
  | zero =>
      simp [sumN]
  | succ n ih =>
      simp only [sumN]
      have hcur : 0 ≤ f n * f n := sq_nonneg (f n)
      omega

private theorem lagrange_term_expand (ai bi x y : Int) :
    (ai * y - bi * x) * (ai * y - bi * x)
    = (ai * ai) * (y * y) + (bi * bi) * (x * x) - 2 * ((ai * bi) * (x * y)) := by
  have h1 : (ai * y - bi * x) * (ai * y - bi * x)
      = (ai * y) * (ai * y) - (ai * y) * (bi * x) - ((bi * x) * (ai * y) - (bi * x) * (bi * x)) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  have m1 : (ai * y) * (ai * y) = (ai * ai) * (y * y) := by
    rw [Int.mul_assoc, Int.mul_left_comm y ai y, ← Int.mul_assoc]
  have m2 : (bi * x) * (bi * x) = (bi * bi) * (x * x) := by
    rw [Int.mul_assoc, Int.mul_left_comm x bi x, ← Int.mul_assoc]
  have m3 : (ai * y) * (bi * x) = (ai * bi) * (x * y) := by
    rw [Int.mul_assoc, Int.mul_left_comm y bi x, ← Int.mul_assoc, Int.mul_comm y x]
  have m4 : (bi * x) * (ai * y) = (ai * bi) * (x * y) := by
    rw [Int.mul_comm (bi * x) (ai * y), m3]
  rw [h1, m1, m2, m3, m4]
  omega

private theorem cs_step_identity (A B C x y : Int) :
    (A + x * x) * (B + y * y) - (C + x * y) * (C + x * y)
    = (A * B - C * C) + (A * (y * y) + B * (x * x) - 2 * (C * (x * y))) := by
  have hL : (A + x * x) * (B + y * y)
      = A * B + A * (y * y) + ((x * x) * B + (x * x) * (y * y)) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
  have hR : (C + x * y) * (C + x * y)
      = C * C + C * (x * y) + ((x * y) * C + (x * y) * (x * y)) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
  have m1 : (x * x) * B = B * (x * x) := Int.mul_comm (x * x) B
  have m2 : (x * y) * C = C * (x * y) := Int.mul_comm (x * y) C
  have m3 : (x * y) * (x * y) = (x * x) * (y * y) := by
    rw [Int.mul_assoc, Int.mul_left_comm y x y, ← Int.mul_assoc]
  rw [hL, hR, m1, m2, m3]
  omega

/-! ### Theorem T8a: Exact Orthogonal Quantization-Error Inner-Product Decomposition -/

/-- Exact KeyWi inner-product decomposition for arbitrary basis `D : Z^{d × m}` (including
    non-zero finite-precision orthogonality defect `D^T D ≠ I_m`):
    when `e = D(c_hat + delta) + r_orth`, `u = D^T q`, `q_orth = q - D u`, and `proj_r = D^T r_orth`,
      `q^T e = u^T c_hat + u^T delta + q_orth^T r_orth + u^T proj_r`. -/
theorem keywi_ortho_decomp_exact
    (d m : Nat) (D : Nat → Nat → Int)
    (q e c_hat delta r_orth : Nat → Int)
    (he : ∀ j, j < d → e j = recon m D (vecAdd c_hat delta) j + r_orth j) :
    let u := projT d D q
    let q_orth := vecSub q (recon m D u)
    let proj_r := projT d D r_orth
    dotN d q e
    = dotN m u c_hat + dotN m u delta + dotN d q_orth r_orth + dotN m u proj_r := by
  intro u q_orth proj_r
  have he_dot : dotN d q e = dotN d q (vecAdd (recon m D (vecAdd c_hat delta)) r_orth) := by
    unfold dotN
    apply sumN_congr
    intro j hj
    change q j * e j = q j * (recon m D (vecAdd c_hat delta) j + r_orth j)
    rw [he j hj]
  rw [he_dot, dotN_add_right]
  have h1 : dotN d q (recon m D (vecAdd c_hat delta)) = dotN m u c_hat + dotN m u delta := by
    rw [dotN_recon_eq_dotN_projT, dotN_add_right]
  have hq_split :
      dotN d q r_orth = dotN d (recon m D u) r_orth + dotN d q_orth r_orth := by
    unfold dotN q_orth vecSub
    rw [← sumN_add]
    apply sumN_congr
    intro j _
    have hs : recon m D u j * r_orth j + (q j - recon m D u j) * r_orth j
        = (recon m D u j + (q j - recon m D u j)) * r_orth j := (Int.add_mul _ _ _).symm
    rw [hs]
    have hq : recon m D u j + (q j - recon m D u j) = q j := by omega
    rw [hq]
  have h2 : dotN d (recon m D u) r_orth = dotN m u proj_r := by
    rw [dotN_comm, dotN_recon_eq_dotN_projT, dotN_comm]
  rw [h1, hq_split, h2]
  omega

/-! ### Theorem T8b: Exact L1 Rounding Bound & Integer Cauchy-Schwarz Bound -/

/-- Exact Hölder `(ℓ₁, ℓ∞)` rounding error bound:
    if `|delta i| ≤ delta_inf` for all `i < m`, then `|u^T delta| ≤ ||u||_1 * delta_inf`. -/
theorem keywi_l1_rounding_bound_sound
    (m : Nat) (u delta : Nat → Int) (delta_inf : Int)
    (h_bound : ∀ i, i < m → absInt (delta i) ≤ delta_inf) :
    absInt (dotN m u delta) ≤ l1NormN m u * delta_inf := by
  induction m with
  | zero =>
      simp [dotN, l1NormN, sumN, absInt]
  | succ m ih =>
      have h_prev := ih (fun i hi => h_bound i (by omega))
      have h_cur := h_bound m (by omega)
      unfold dotN l1NormN
      simp only [sumN]
      have h_tri := absInt_add_le (dotN m u delta) (u m * delta m)
      have h_mul_abs : absInt (u m * delta m) = absInt (u m) * absInt (delta m) :=
        absInt_mul (u m) (delta m)
      have h_u_nn : 0 ≤ absInt (u m) := absInt_nonneg (u m)
      have h_term : absInt (u m) * absInt (delta m) ≤ absInt (u m) * delta_inf :=
        mul_le_mul_nonneg_left (absInt (u m)) (absInt (delta m)) delta_inf h_cur h_u_nn
      have h_dist : (l1NormN m u + absInt (u m)) * delta_inf
          = l1NormN m u * delta_inf + absInt (u m) * delta_inf :=
        Int.add_mul (l1NormN m u) (absInt (u m)) delta_inf
      unfold dotN at h_tri h_prev
      unfold l1NormN at h_prev h_dist
      omega

/-- Exact integer Cauchy-Schwarz inequality `(a^T b)^2 ≤ ||a||_2^2 * ||b||_2^2`
    over arbitrary dimension `n : Nat`, proved constructively via Lagrange's identity
    (zero `Real.sqrt`, zero Mathlib). -/
theorem keywi_cauchy_schwarz_sq_bound (n : Nat) (a b : Nat → Int) :
    dotN n a b * dotN n a b ≤ sqNormN n a * sqNormN n b := by
  induction n with
  | zero =>
      simp [dotN, sqNormN, sumN]
  | succ n ih =>
      unfold sqNormN dotN
      simp only [sumN]
      let A := sumN (fun i => a i * a i) n
      let B := sumN (fun i => b i * b i) n
      let C := sumN (fun i => a i * b i) n
      let x := a n
      let y := b n
      have h_lag :
          sumN (fun i => (a i * y - b i * x) * (a i * y - b i * x)) n
          = A * (y * y) + B * (x * x) - 2 * (C * (x * y)) := by
        have h1 :
            sumN (fun i => (a i * y - b i * x) * (a i * y - b i * x)) n
            = sumN (fun i => ((a i * a i) * (y * y) + (b i * b i) * (x * x))
                - 2 * ((a i * b i) * (x * y))) n := by
          apply sumN_congr
          intro i _
          exact lagrange_term_expand (a i) (b i) x y
        rw [h1, sumN_sub, sumN_add, sumN_mul_right, sumN_mul_right, sumN_mul_left, sumN_mul_right]
      have h_lag_nn : 0 ≤ A * (y * y) + B * (x * x) - 2 * (C * (x * y)) := by
        rw [← h_lag]
        exact sumN_sq_nonneg (fun i => a i * y - b i * x) n
      have h_step := cs_step_identity A B C x y
      have h_ih : C * C ≤ A * B := ih
      change (C + x * y) * (C + x * y) ≤ (A + x * x) * (B + y * y)
      omega

/-! ### Theorem T8c: Deterministic DRAM-Fetch Skip Soundness Gate -/

/-- Sound KeyWi skip gate: if `eps_round`, `eps_orth`, and `eps_fp` upper-bound the three
    exact residual components and `eps_round + eps_orth + eps_fp ≤ tau`, then the corrected
    logit error `|q^T k - (q^T k_hat + u^T c_hat)|` is deterministically `≤ tau`, certifying
    a safe FP16 DRAM fetch skip. -/
theorem keywi_skip_soundness_gate
    (d m : Nat) (D : Nat → Nat → Int)
    (q k k_hat c_hat delta r_orth : Nat → Int)
    (eps_round eps_orth eps_fp tau : Int)
    (he : ∀ j, j < d → vecSub k k_hat j = recon m D (vecAdd c_hat delta) j + r_orth j)
    (h_round : absInt (dotN m (projT d D q) delta) ≤ eps_round)
    (h_orth : absInt (dotN d (vecSub q (recon m D (projT d D q))) r_orth) ≤ eps_orth)
    (h_fp : absInt (dotN m (projT d D q) (projT d D r_orth)) ≤ eps_fp)
    (h_gate : eps_round + eps_orth + eps_fp ≤ tau) :
    let true_logit := dotN d q k
    let corrected_logit := dotN d q k_hat + dotN m (projT d D q) c_hat
    absInt (true_logit - corrected_logit) ≤ tau := by
  intro true_logit corrected_logit
  have h_decomp := keywi_ortho_decomp_exact d m D q (vecSub k k_hat) c_hat delta r_orth he
  have h_sub : dotN d q k - dotN d q k_hat = dotN d q (vecSub k k_hat) :=
    (dotN_sub_right d q k k_hat).symm
  have h_err :
      true_logit - corrected_logit
      = dotN m (projT d D q) delta
        + (dotN d (vecSub q (recon m D (projT d D q))) r_orth
          + dotN m (projT d D q) (projT d D r_orth)) := by
    dsimp only [true_logit, corrected_logit]
    dsimp only at h_decomp
    omega
  rw [h_err]
  have h_t1 := absInt_add_le
    (dotN m (projT d D q) delta)
    (dotN d (vecSub q (recon m D (projT d D q))) r_orth + dotN m (projT d D q) (projT d D r_orth))
  have h_t2 := absInt_add_le
    (dotN d (vecSub q (recon m D (projT d D q))) r_orth)
    (dotN m (projT d D q) (projT d D r_orth))
  omega

/-! ### Theorem T8d: RoPE-Phase-Closed Subspace Rotation Invariance -/

/-- Any block-2x2 RoPE rotation `R(c, s)(xA, xB) = (c*xA - s*xB, s*xA + c*xB)` lies identically
    in `span{(xA, xB), J(xA, xB)}` where `J(xA, xB) = (-xB, xA)`; consequently, any linear
    subspace closed under `J` is invariant under arbitrary decode-position RoPE rotations
    (both per-pair and across arbitrary `p` frequency pairs). -/
theorem keywi_rope_phase_closed_invariance
    (p : Nat)
    (S : Nat → (Int × Int) → Prop)
    (h_lin : ∀ j α β u w, S j u → S j w → S j (pairLinComb α β u w))
    (h_J : ∀ j u, S j u → S j (pairJ u))
    (c s xA xB : Nat → Int) :
    (∀ j, (ropeA c s xA xB j, ropeB c s xA xB j)
        = pairLinComb (c j) (s j) (xA j, xB j) (pairJ (xA j, xB j)))
    ∧ (∀ (v : Int × Int) (cj sj : Int), pairRope cj sj v = pairLinComb cj sj v (pairJ v))
    ∧ ((∀ j, j < p → S j (xA j, xB j)) →
        (∀ j, j < p → S j (ropeA c s xA xB j, ropeB c s xA xB j))) := by
  have h_pair : ∀ (v : Int × Int) (cj sj : Int),
      pairRope cj sj v = pairLinComb cj sj v (pairJ v) := by
    intro v cj sj
    rcases v with ⟨a, b⟩
    unfold pairRope pairLinComb pairJ
    dsimp only
    refine Prod.ext ?_ ?_
    · rw [Int.mul_neg]
      omega
    · omega
  have h_multi : ∀ j, (ropeA c s xA xB j, ropeB c s xA xB j)
      = pairLinComb (c j) (s j) (xA j, xB j) (pairJ (xA j, xB j)) := by
    intro j
    exact h_pair (xA j, xB j) (c j) (s j)
  refine ⟨h_multi, h_pair, ?_⟩
  intro hx j hj
  rw [h_multi j]
  exact h_lin j (c j) (s j) (xA j, xB j) (pairJ (xA j, xB j)) (hx j hj) (h_J j _ (hx j hj))

/-! ### Theorem T8e: Concrete Non-Vacuity Witness (Anti-Vacuity & ESC-05 Cure) -/

/-- Explicit concrete `d = 4, m = 2` witness simultaneously inhabiting T8a, T8b (L1 & Cauchy-Schwarz),
    T8c (strict skip gate certification), and T8d (Pythagorean RoPE `(c, s) = (3, 4)`). -/
theorem keywi_concrete_non_vacuity_witness :
    let D : Nat → Nat → Int := fun j i => if j = i then 1 else 0
    let k_hat : Nat → Int := fun j => match j with | 0 => 2 | 1 => -1 | 2 => 3 | _ => 4
    let c_hat : Nat → Int := fun i => if i = 0 then 3 else -2
    let delta : Nat → Int := fun i => if i = 0 then 1 else -1
    let r_orth : Nat → Int := fun j => match j with | 0 => 0 | 1 => 0 | 2 => 2 | _ => -1
    let e : Nat → Int := vecAdd (recon 2 D (vecAdd c_hat delta)) r_orth
    let k : Nat → Int := vecAdd k_hat e
    let q : Nat → Int := fun j => match j with | 0 => 2 | 1 => 1 | 2 => 1 | _ => -2
    let u := projT 4 D q
    let q_orth := vecSub q (recon 2 D u)
    let proj_r := projT 4 D r_orth
    dotN 4 q e = dotN 2 u c_hat + dotN 2 u delta + dotN 4 q_orth r_orth + dotN 2 u proj_r
    ∧ absInt (dotN 2 u delta) ≤ l1NormN 2 u * 1
    ∧ dotN 4 q_orth r_orth * dotN 4 q_orth r_orth ≤ sqNormN 4 q_orth * sqNormN 4 r_orth
    ∧ absInt (dotN 4 q k - (dotN 4 q k_hat + dotN 2 u c_hat)) ≤ 8
    ∧ pairRope 3 4 (2, -1) = pairLinComb 3 4 (2, -1) (pairJ (2, -1)) := by
  decide

end KeyWiCert
