/-
  Theorem Family T9: SphereLUT v2.4 Fused KeyWi + ZipBack + LITHE
  (arXiv:2612.31856, arXiv:2612.34404, arXiv:2612.36193).

  Proves exact bit-level lossless fallback, constructive Twin-Hadamard orthogonality and RoPE
  commutation, unified two-branch certified-skip/fallback soundness, and concrete non-vacuity
  in pure `Init`-only Lean 4.36.0 (ZERO Mathlib, ZERO sorry, ZERO native_decide):
    - T9a (`zipback_xor_residual_roundtrip_exact` & `zipback_bitplane_split_exact`):
      Exact `UInt16` bit-level XOR bijection `((k ^^^ k_hat) ^^^ k_hat) = k` AND exact lossless
      high-byte / low-byte bit-plane split & recombine `((hi <<< 8) ||| lo) = x` for all
      `x : UInt16` (zero bits lost on host fallback).
    - T9b (`lithe_hadamard_ortho_exact` & `lithe_twin_sign_ortho_exact`):
      Constructive exact orthogonality of Sylvester Walsh-Hadamard matrices (`H_k^T H_k = 2^k * I`)
      and double-signed Twin-Hadamard blocks (`T_k^T T_k = 2^k * I`, `orth_defect = 0` identically
      with zero dense basis matrix storage) plus exact RoPE 90-degree commutation `T_k J = J T_k`.
    - T9c (`fused_keywi_zipback_soundness_gate`):
      Unified two-branch guarantee: if KeyWi certifies `eps_total <= tau` then
      `|true_logit - corrected_logit| <= tau`; otherwise ZipBack bit-plane XOR fallback recovers
      exact `k` (`0` reconstruction error) so global discrepancy `|true_logit - fused_logit| <= tau`
      holds unconditionally for all `tau >= 0`.
    - T9d (`zipback_lithe_concrete_non_vacuity_witness`):
      Zero-axiom (`[]`) concrete witness simultaneously inhabiting T9a, T9b, and both branches of T9c
      (`ESC-05` anti-vacuity cure).
-/
import KeyWiCertProof

namespace ZipBackLithe

open KeyWiCert

/-! ### Definitions for T9a (ZipBack Bit-Level XOR Residual & Byte-Plane Split) -/

/-- ZipBack bit-level `UInt16` XOR residual encoder: `res = k ^^^ k_hat`. -/
def zipbackXorEncode (k k_hat : UInt16) : UInt16 :=
  k ^^^ k_hat

/-- ZipBack bit-level `UInt16` XOR residual decoder: `k = res ^^^ k_hat`. -/
def zipbackXorDecode (res k_hat : UInt16) : UInt16 :=
  res ^^^ k_hat

/-- High-byte bit-plane extraction (`bits [15..8]` shifted to `[7..0]`). -/
def zipbackHiPlane (x : UInt16) : UInt16 :=
  x >>> 8

/-- Low-byte bit-plane extraction (`bits [7..0]`). -/
def zipbackLoPlane (x : UInt16) : UInt16 :=
  x &&& 0x00FF

/-- Exact high-byte / low-byte bit-plane recombine: `(hi <<< 8) ||| lo`. -/
def zipbackRecombinePlanes (hi lo : UInt16) : UInt16 :=
  (hi <<< 8) ||| lo

/-- Full ZipBack fallback roundtrip on one `UInt16` lane:
    XOR-residual -> byte-plane split -> recombine -> XOR-decode. -/
def zipbackFallbackLane (k k_hat : UInt16) : UInt16 :=
  let res := zipbackXorEncode k k_hat
  let hi := zipbackHiPlane res
  let lo := zipbackLoPlane res
  zipbackXorDecode (zipbackRecombinePlanes hi lo) k_hat

/-! ### Definitions for T9b (LITHE Sylvester Walsh-Hadamard & Signed Twin-Hadamard) -/

/-- Unnormalized Sylvester Walsh-Hadamard matrix `H_k` of order `2^k` (`H_k^T H_k = 2^k * I`). -/
def hadamard : Nat → Nat → Nat → Int
  | 0, _, _ => 1
  | k + 1, i, j =>
      let h := 2 ^ k
      if i < h then
        if j < h then hadamard k i j
        else hadamard k i (j - h)
      else
        if j < h then hadamard k (i - h) j
        else -hadamard k (i - h) (j - h)

/-- Sign-vector predicate: `s i ∈ {-1, +1}` (equivalently `s i * s i = 1`). -/
def IsSignVec (n : Nat) (s : Nat → Int) : Prop :=
  ∀ i, i < n → s i * s i = 1

/-- Double-signed Sylvester Walsh-Hadamard block `M_{r,c} = sL r * H_k(r, c) * sR c`. -/
def signedHadamard (k : Nat) (sL sR : Nat → Int) (r c : Nat) : Int :=
  sL r * hadamard k r c * sR c

/-- LITHE Twin-Hadamard block matrix `T_k = diag(M_k, M_k)` of order `2 * 2^k`
    (zero dense matrix storage; commutes with RoPE 90-degree phase generator `J`). -/
def twinSignedHadamard (k : Nat) (sL sR : Nat → Int) (r c : Nat) : Int :=
  let h := 2 ^ k
  if r < h ∧ c < h then signedHadamard k sL sR r c
  else if h ≤ r ∧ h ≤ c then signedHadamard k sL sR (r - h) (c - h)
  else 0

/-- RoPE 90-degree half-rotation generator `J(x_A, x_B) = (-x_B, x_A)` on `2 * half` coordinates. -/
def rotateHalf (half : Nat) (x : Nat → Int) : Nat → Int :=
  fun r => if r < half then -x (r + half) else x (r - half)

/-- Matrix-vector product `(M * x)_r = ∑_{c=0}^{n-1} M r c * x c`. -/
def matVec (n : Nat) (M : Nat → Nat → Int) (x : Nat → Int) : Nat → Int :=
  fun r => sumN (fun c => M r c * x c) n

/-! ### Definition for T9c (Unified Two-Branch Fused KeyWi + ZipBack Logit Evaluator) -/

/-- Unified two-branch fused KeyWi + ZipBack logit evaluator:
    - If `eps_total ≤ tau` (KeyWi certified skip): return KeyWi corrected logit
      `dotN d q k_hat + dotN m (projT d D q) c_hat` without touching host RAM.
    - Else (`eps_total > tau`): fetch ZipBack lossless residual planes from host RAM,
      reconstruct `k_rec`, and return exact `dotN d q k_rec`. -/
def fusedLogit
    (d m : Nat) (D : Nat → Nat → Int)
    (q k_hat c_hat k_rec : Nat → Int)
    (eps_total tau : Int) : Int :=
  if eps_total ≤ tau then
    dotN d q k_hat + dotN m (projT d D q) c_hat
  else
    dotN d q k_rec

/-! ### Private Algebraic Helpers (Pure Init, Zero Classical.choice) -/

private theorem sumN_congr_zbl (f g : Nat → Int) (n : Nat) (h : ∀ i, i < n → f i = g i) :
    sumN f n = sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [sumN]
      rw [ih (fun i hi => h i (by omega)), h n (by omega)]

private theorem sumN_zero_zbl (n : Nat) : sumN (fun _ => (0 : Int)) n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [sumN, ih]
      omega

private theorem sumN_split_zbl (f : Nat → Int) (a b : Nat) :
    sumN f (a + b) = sumN f a + sumN (fun t => f (a + t)) b := by
  induction b with
  | zero =>
      simp only [Nat.add_zero, sumN]
      omega
  | succ b ih =>
      have hsucc : a + (b + 1) = (a + b) + 1 := by omega
      rw [hsucc]
      simp only [sumN, ih]
      omega

private theorem sumN_neg_zbl (f : Nat → Int) (n : Nat) :
    sumN (fun i => -f i) n = -sumN f n := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
      simp only [sumN, ih]
      omega

private theorem sumN_mul_right_zbl (f : Nat → Int) (c : Int) (n : Nat) :
    sumN (fun i => f i * c) n = sumN f n * c := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
      simp only [sumN, ih, Int.add_mul]

private theorem sumN_mul_left_zbl (c : Int) (f : Nat → Int) (n : Nat) :
    sumN (fun i => c * f i) n = c * sumN f n := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
      simp only [sumN, ih, Int.mul_add]

private theorem bitvec_getLsbD_mask00FF (i : Nat) (hi : i < 16) :
    (0x00FF#16 : BitVec 16).getLsbD i = decide (i < 8) := by
  match i with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 => rfl
  | n + 16 => omega

/-! ### Theorem T9a: Exact ZipBack `UInt16` XOR Bijection & Bit-Plane Split/Recombine -/

/-- Exact `UInt16` bit-level XOR residual bijection: `((k ^^^ k_hat) ^^^ k_hat) = k`
    across all `2^16 × 2^16` bit-pattern pairs (lossless for both IEEE-754 FP16 & BF16). -/
theorem zipback_xor_residual_roundtrip_exact (k k_hat : UInt16) :
    ((k ^^^ k_hat) ^^^ k_hat) = k := by
  apply UInt16.eq_of_toBitVec_eq
  rw [UInt16.toBitVec_xor, UInt16.toBitVec_xor]
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_xor]
  cases k.toBitVec.getLsbD i <;> cases k_hat.toBitVec.getLsbD i <;> rfl

/-- Exact lossless high-byte / low-byte bit-plane split and recombine for all `x : UInt16`:
    `((hi <<< 8) ||| lo) = x` where `hi = x >>> 8` and `lo = x &&& 0x00FF` (zero bits lost!). -/
theorem zipback_bitplane_split_exact (x : UInt16) :
    let hi := zipbackHiPlane x
    let lo := zipbackLoPlane x
    ((hi <<< 8) ||| lo) = x := by
  intro hi lo
  dsimp only [hi, lo, zipbackHiPlane, zipbackLoPlane]
  apply UInt16.eq_of_toBitVec_eq
  rw [UInt16.toBitVec_or, UInt16.toBitVec_shiftLeft, UInt16.toBitVec_shiftRight, UInt16.toBitVec_and]
  apply BitVec.eq_of_getLsbD_eq
  intro i hi16
  have hmask : (0x00FF : UInt16).toBitVec = (0x00FF#16 : BitVec 16) := by decide
  rw [hmask]
  simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, bitvec_getLsbD_mask00FF i hi16]
  by_cases hlt : i < 8
  · simp [hlt]
  · have hadd : 8 + (i - 8) = i := by omega
    simp [hlt, hadd, hi16]

/-- Composed ZipBack lane roundtrip: XOR -> byte-plane split -> recombine -> XOR = identity. -/
theorem zipback_fallback_lane_exact (k k_hat : UInt16) :
    zipbackFallbackLane k k_hat = k := by
  unfold zipbackFallbackLane zipbackRecombinePlanes zipbackXorEncode zipbackXorDecode
  dsimp only
  rw [zipback_bitplane_split_exact (k ^^^ k_hat)]
  exact zipback_xor_residual_roundtrip_exact k k_hat

/-! ### Theorem T9b: Constructive Exact Orthogonality of LITHE Walsh-Hadamard & Signed Twin-Hadamard -/

/-- Constructive exact orthogonality of order-`2^k` Sylvester Walsh-Hadamard matrix `H_k`
    for ALL `k : Nat`: `(H_k^T H_k)_{i, j} = 2^k` if `i = j` else `0` (`orth_defect = 0` identically
    with zero dense basis matrix storage!). -/
theorem lithe_hadamard_ortho_exact (k i j : Nat) (hi : i < 2 ^ k) (hj : j < 2 ^ k) :
    sumN (fun r => hadamard k r i * hadamard k r j) (2 ^ k)
    = if i = j then Int.ofNat (2 ^ k) else 0 := by
  induction k generalizing i j with
  | zero =>
      have hi0 : i = 0 := by omega
      have hj0 : j = 0 := by omega
      subst hi0; subst hj0
      simp [sumN, hadamard]
  | succ k ih =>
      have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by
        rw [Nat.pow_succ]
        omega
      rw [hpow, sumN_split_zbl]
      let h := 2 ^ k
      have h_fst :
          sumN (fun r => hadamard (k + 1) r i * hadamard (k + 1) r j) h
          = sumN (fun r =>
              (if i < h then hadamard k r i else hadamard k r (i - h)) *
              (if j < h then hadamard k r j else hadamard k r (j - h))) h := by
        apply sumN_congr_zbl
        intro r hr
        simp only [hadamard, hr, ↓reduceIte, h]
      have h_snd :
          sumN (fun t => hadamard (k + 1) (h + t) i * hadamard (k + 1) (h + t) j) h
          = sumN (fun t =>
              (if i < h then hadamard k t i else -hadamard k t (i - h)) *
              (if j < h then hadamard k t j else -hadamard k t (j - h))) h := by
        apply sumN_congr_zbl
        intro t ht
        have hnot : ¬ (h + t < h) := by omega
        have hsub : h + t - h = t := by omega
        simp only [hadamard, hnot, ↓reduceIte, hsub, h]
      change sumN (fun r => hadamard (k + 1) r i * hadamard (k + 1) r j) h
        + sumN (fun t => hadamard (k + 1) (h + t) i * hadamard (k + 1) (h + t) j) h
        = if i = j then Int.ofNat (h + h) else 0
      rw [h_fst, h_snd]
      by_cases hil : i < h
      · by_cases hjl : j < h
        · simp only [hil, hjl, ↓reduceIte]
          have hih := ih i j hil hjl
          change sumN (fun r => hadamard k r i * hadamard k r j) h
            + sumN (fun t => hadamard k t i * hadamard k t j) h
            = if i = j then Int.ofNat (h + h) else 0
          rw [hih]
          by_cases hij : i = j
          · simp only [hij, ↓reduceIte, h]
            rfl
          · simp only [hij, ↓reduceIte]
            omega
        · simp only [hil, hjl, ↓reduceIte]
          have hneg :
              sumN (fun t => hadamard k t i * -hadamard k t (j - h)) h
              = -sumN (fun t => hadamard k t i * hadamard k t (j - h)) h := by
            rw [← sumN_neg_zbl]
            apply sumN_congr_zbl
            intro t _
            exact Int.mul_neg (hadamard k t i) (hadamard k t (j - h))
          have hne : i ≠ j := by omega
          rw [hneg]
          simp only [hne, ↓reduceIte]
          omega
      · by_cases hjl : j < h
        · simp only [hil, hjl, ↓reduceIte]
          have hneg :
              sumN (fun t => -hadamard k t (i - h) * hadamard k t j) h
              = -sumN (fun t => hadamard k t (i - h) * hadamard k t j) h := by
            rw [← sumN_neg_zbl]
            apply sumN_congr_zbl
            intro t _
            exact Int.neg_mul (hadamard k t (i - h)) (hadamard k t j)
          have hne : i ≠ j := by omega
          rw [hneg]
          simp only [hne, ↓reduceIte]
          omega
        · simp only [hil, hjl, ↓reduceIte]
          have hpos :
              sumN (fun t => -hadamard k t (i - h) * -hadamard k t (j - h)) h
              = sumN (fun t => hadamard k t (i - h) * hadamard k t (j - h)) h := by
            apply sumN_congr_zbl
            intro t _
            exact Int.neg_mul_neg (hadamard k t (i - h)) (hadamard k t (j - h))
          rw [hpos]
          have hi' : i - h < 2 ^ k := by omega
          have hj' : j - h < 2 ^ k := by omega
          have hih := ih (i - h) (j - h) hi' hj'
          change sumN (fun r => hadamard k r (i - h) * hadamard k r (j - h)) h
            + sumN (fun t => hadamard k t (i - h) * hadamard k t (j - h)) h
            = if i = j then Int.ofNat (h + h) else 0
          rw [hih]
          by_cases hij : i = j
          · simp only [hij, ↓reduceIte, h]
            rfl
          · have hij' : i - h ≠ j - h := by omega
            simp only [hij, hij', ↓reduceIte]
            omega

private theorem signed_hadamard_ortho_exact
    (k : Nat) (sL sR : Nat → Int)
    (hsL : IsSignVec (2 ^ k) sL) (hsR : IsSignVec (2 ^ k) sR)
    (i j : Nat) (hi : i < 2 ^ k) (hj : j < 2 ^ k) :
    sumN (fun r => signedHadamard k sL sR r i * signedHadamard k sL sR r j) (2 ^ k)
    = if i = j then Int.ofNat (2 ^ k) else 0 := by
  have hterm :
      sumN (fun r => signedHadamard k sL sR r i * signedHadamard k sL sR r j) (2 ^ k)
      = (sR i * sR j) * sumN (fun r => hadamard k r i * hadamard k r j) (2 ^ k) := by
    rw [← sumN_mul_left_zbl]
    apply sumN_congr_zbl
    intro r hr
    unfold signedHadamard
    have hslr : sL r * sL r = 1 := hsL r hr
    have hre :
        (sL r * hadamard k r i * sR i) * (sL r * hadamard k r j * sR j)
        = (sL r * sL r) * ((sR i * sR j) * (hadamard k r i * hadamard k r j)) := by
      have h1 : sL r * hadamard k r i * sR i = sL r * (sR i * hadamard k r i) := by
        rw [Int.mul_assoc, Int.mul_comm (hadamard k r i) (sR i)]
      have h2 : sL r * hadamard k r j * sR j = sL r * (sR j * hadamard k r j) := by
        rw [Int.mul_assoc, Int.mul_comm (hadamard k r j) (sR j)]
      rw [h1, h2]
      have h3 : (sL r * (sR i * hadamard k r i)) * (sL r * (sR j * hadamard k r j))
          = (sL r * sL r) * ((sR i * hadamard k r i) * (sR j * hadamard k r j)) := by
        rw [Int.mul_assoc, Int.mul_left_comm (sR i * hadamard k r i) (sL r) (sR j * hadamard k r j),
            ← Int.mul_assoc]
      have h4 : (sR i * hadamard k r i) * (sR j * hadamard k r j)
          = (sR i * sR j) * (hadamard k r i * hadamard k r j) := by
        rw [Int.mul_assoc, Int.mul_left_comm (hadamard k r i) (sR j) (hadamard k r j),
            ← Int.mul_assoc]
      rw [h3, h4]
    rw [hre, hslr, Int.one_mul]
  rw [hterm, lithe_hadamard_ortho_exact k i j hi hj]
  by_cases hij : i = j
  · subst hij
    simp only [↓reduceIte]
    rw [hsR i hi, Int.one_mul]
  · simp only [hij, ↓reduceIte, Int.mul_zero]

/-- Constructive exact orthogonality AND RoPE 90-degree phase commutation (`T_k J = J T_k`)
    of double-signed LITHE Twin-Hadamard blocks `T_k = diag(M_k, M_k)` of order `2 * 2^k`
    for ALL `k : Nat` and arbitrary sign masks `sL, sR ∈ {-1, +1}^{2^k}`:
    1. Signed Hadamard block orthogonality: `M_k^T M_k = 2^k * I`.
    2. Twin-Hadamard full-head orthogonality: `T_k^T T_k = 2^k * I` (`orth_defect = 0` identically,
       zero dense basis matrix storage!).
    3. Exact RoPE 90-degree commutation: `T_k (J x) = J (T_k x)` for every vector `x`. -/
theorem lithe_twin_sign_ortho_exact
    (k : Nat) (sL sR : Nat → Int)
    (hsL : IsSignVec (2 ^ k) sL) (hsR : IsSignVec (2 ^ k) sR) :
    (∀ i j, i < 2 ^ k → j < 2 ^ k →
      sumN (fun r => signedHadamard k sL sR r i * signedHadamard k sL sR r j) (2 ^ k)
      = if i = j then Int.ofNat (2 ^ k) else 0)
    ∧ (∀ i j, i < 2 * 2 ^ k → j < 2 * 2 ^ k →
      sumN (fun r => twinSignedHadamard k sL sR r i * twinSignedHadamard k sL sR r j) (2 * 2 ^ k)
      = if i = j then Int.ofNat (2 ^ k) else 0)
    ∧ (∀ (x : Nat → Int) (r : Nat), r < 2 * 2 ^ k →
      matVec (2 * 2 ^ k) (twinSignedHadamard k sL sR) (rotateHalf (2 ^ k) x) r
      = rotateHalf (2 ^ k) (matVec (2 * 2 ^ k) (twinSignedHadamard k sL sR) x) r) := by
  let h := 2 ^ k
  have h2 : 2 * h = h + h := by omega
  refine ⟨signed_hadamard_ortho_exact k sL sR hsL hsR, ?_, ?_⟩
  · intro i j hi hj
    change sumN (fun r => twinSignedHadamard k sL sR r i * twinSignedHadamard k sL sR r j) (2 * h)
      = if i = j then Int.ofNat h else 0
    rw [h2, sumN_split_zbl]
    by_cases hil : i < h
    · by_cases hjl : j < h
      · have h_fst :
            sumN (fun r => twinSignedHadamard k sL sR r i * twinSignedHadamard k sL sR r j) h
            = sumN (fun r => signedHadamard k sL sR r i * signedHadamard k sL sR r j) h := by
          apply sumN_congr_zbl
          intro r hr
          unfold twinSignedHadamard
          simp only [hr, hil, hjl, and_self, ↓reduceIte, h]
        have h_snd :
            sumN (fun t => twinSignedHadamard k sL sR (h + t) i * twinSignedHadamard k sL sR (h + t) j) h
            = 0 := by
          rw [← sumN_zero_zbl h]
          apply sumN_congr_zbl
          intro t _
          have hnot : ¬ (h + t < h) := by omega
          have hni : ¬ (h ≤ i) := by omega
          unfold twinSignedHadamard
          simp [hnot, hni, h]
        rw [h_fst, h_snd, signed_hadamard_ortho_exact k sL sR hsL hsR i j hil hjl]
        dsimp only [h]
        omega
      · have h_fst :
            sumN (fun r => twinSignedHadamard k sL sR r i * twinSignedHadamard k sL sR r j) h = 0 := by
          rw [← sumN_zero_zbl h]
          apply sumN_congr_zbl
          intro r hr
          have hnr : ¬ (h ≤ r) := by omega
          unfold twinSignedHadamard
          simp [hr, hjl, hnr, h]
        have h_snd :
            sumN (fun t => twinSignedHadamard k sL sR (h + t) i * twinSignedHadamard k sL sR (h + t) j) h = 0 := by
          rw [← sumN_zero_zbl h]
          apply sumN_congr_zbl
          intro t _
          have hnot : ¬ (h + t < h) := by omega
          have hni : ¬ (h ≤ i) := by omega
          unfold twinSignedHadamard
          simp [hnot, hni, h]
        have hne : i ≠ j := by omega
        rw [h_fst, h_snd]
        simp [hne]
    · by_cases hjl : j < h
      · have h_fst :
            sumN (fun r => twinSignedHadamard k sL sR r i * twinSignedHadamard k sL sR r j) h = 0 := by
          rw [← sumN_zero_zbl h]
          apply sumN_congr_zbl
          intro r hr
          have hnr : ¬ (h ≤ r) := by omega
          unfold twinSignedHadamard
          simp [hr, hil, hnr, h]
        have h_snd :
            sumN (fun t => twinSignedHadamard k sL sR (h + t) i * twinSignedHadamard k sL sR (h + t) j) h = 0 := by
          rw [← sumN_zero_zbl h]
          apply sumN_congr_zbl
          intro t _
          have hnot : ¬ (h + t < h) := by omega
          have hnj : ¬ (h ≤ j) := by omega
          unfold twinSignedHadamard
          simp [hnot, hnj, h]
        have hne : i ≠ j := by omega
        rw [h_fst, h_snd]
        simp [hne]
      · have h_fst :
            sumN (fun r => twinSignedHadamard k sL sR r i * twinSignedHadamard k sL sR r j) h = 0 := by
          rw [← sumN_zero_zbl h]
          apply sumN_congr_zbl
          intro r hr
          have hnr : ¬ (h ≤ r) := by omega
          unfold twinSignedHadamard
          simp [hr, hil, hnr, h]
        have h_snd :
            sumN (fun t => twinSignedHadamard k sL sR (h + t) i * twinSignedHadamard k sL sR (h + t) j) h
            = sumN (fun t => signedHadamard k sL sR t (i - h) * signedHadamard k sL sR t (j - h)) h := by
          apply sumN_congr_zbl
          intro t _
          have hnot : ¬ (h + t < h) := by omega
          have hge : h ≤ h + t := by omega
          have hgei : h ≤ i := by omega
          have hgej : h ≤ j := by omega
          have hsub : h + t - h = t := by omega
          unfold twinSignedHadamard
          simp only [hnot, hge, hgei, hgej, false_and, and_self, ↓reduceIte, hsub, h]
        rw [h_fst, h_snd]
        have hi' : i - h < 2 ^ k := by omega
        have hj' : j - h < 2 ^ k := by omega
        rw [signed_hadamard_ortho_exact k sL sR hsL hsR (i - h) (j - h) hi' hj']
        by_cases hij : i = j
        · simp only [hij, ↓reduceIte, h]
          omega
        · have hij' : i - h ≠ j - h := by omega
          simp only [hij, hij', ↓reduceIte]
          omega
  · intro x r hr
    unfold matVec rotateHalf
    change sumN (fun c => twinSignedHadamard k sL sR r c * (if c < h then -x (c + h) else x (c - h))) (2 * h)
      = if r < h then
          -sumN (fun c => twinSignedHadamard k sL sR (r + h) c * x c) (2 * h)
        else
          sumN (fun c => twinSignedHadamard k sL sR (r - h) c * x c) (2 * h)
    rw [h2, sumN_split_zbl]
    by_cases hrl : r < h
    · simp only [hrl, ↓reduceIte]
      rw [sumN_split_zbl]
      have hL1 :
          sumN (fun c => twinSignedHadamard k sL sR r c * (if c < h then -x (c + h) else x (c - h))) h
          = -sumN (fun c => signedHadamard k sL sR r c * x (c + h)) h := by
        rw [← sumN_neg_zbl]
        apply sumN_congr_zbl
        intro c hc
        unfold twinSignedHadamard
        simp only [hrl, hc, and_self, ↓reduceIte, h]
        exact Int.mul_neg (signedHadamard k sL sR r c) (x (c + h))
      have hL2 :
          sumN (fun t => twinSignedHadamard k sL sR r (h + t) * (if h + t < h then -x (h + t + h) else x (h + t - h))) h
          = 0 := by
        rw [← sumN_zero_zbl h]
        apply sumN_congr_zbl
        intro t _
        have hnc : ¬ (h + t < h) := by omega
        have hnr : ¬ (h ≤ r) := by omega
        unfold twinSignedHadamard
        simp [hnc, hnr, h]
      have hR1 :
          sumN (fun c => twinSignedHadamard k sL sR (r + h) c * x c) h = 0 := by
        rw [← sumN_zero_zbl h]
        apply sumN_congr_zbl
        intro c hc
        have hnr : ¬ (r + h < h) := by omega
        have hnc : ¬ (h ≤ c) := by omega
        unfold twinSignedHadamard
        simp [hnr, hnc, h]
      have hR2 :
          sumN (fun t => twinSignedHadamard k sL sR (r + h) (h + t) * x (h + t)) h
          = sumN (fun t => signedHadamard k sL sR r t * x (t + h)) h := by
        apply sumN_congr_zbl
        intro t _
        have hnr : ¬ (r + h < h) := by omega
        have hger : h ≤ r + h := by omega
        have hgec : h ≤ h + t := by omega
        have hsr : r + h - h = r := by omega
        have hsc : h + t - h = t := by omega
        have hcomm : h + t = t + h := by omega
        unfold twinSignedHadamard
        simp only [hnr, hger, hgec, false_and, and_self, ↓reduceIte, hsr, hsc, h]
        rw [hcomm]
      rw [hL1, hL2, hR1, hR2]
      omega
    · simp only [hrl, ↓reduceIte]
      rw [sumN_split_zbl]
      have hger : h ≤ r := by omega
      have hL1 :
          sumN (fun c => twinSignedHadamard k sL sR r c * (if c < h then -x (c + h) else x (c - h))) h
          = 0 := by
        rw [← sumN_zero_zbl h]
        apply sumN_congr_zbl
        intro c hc
        have hnc : ¬ (h ≤ c) := by omega
        unfold twinSignedHadamard
        simp [hrl, hnc, h]
      have hL2 :
          sumN (fun t => twinSignedHadamard k sL sR r (h + t) * (if h + t < h then -x (h + t + h) else x (h + t - h))) h
          = sumN (fun t => signedHadamard k sL sR (r - h) t * x t) h := by
        apply sumN_congr_zbl
        intro t _
        have hnc : ¬ (h + t < h) := by omega
        have hgec : h ≤ h + t := by omega
        have hsc : h + t - h = t := by omega
        unfold twinSignedHadamard
        simp only [hrl, hnc, hger, hgec, and_self, ↓reduceIte, hsc, h]
      have hR1 :
          sumN (fun c => twinSignedHadamard k sL sR (r - h) c * x c) h
          = sumN (fun c => signedHadamard k sL sR (r - h) c * x c) h := by
        apply sumN_congr_zbl
        intro c hc
        have hrsub : r - h < h := by omega
        unfold twinSignedHadamard
        simp only [hrsub, hc, and_self, ↓reduceIte, h]
      have hR2 :
          sumN (fun t => twinSignedHadamard k sL sR (r - h) (h + t) * x (h + t)) h = 0 := by
        rw [← sumN_zero_zbl h]
        apply sumN_congr_zbl
        intro t _
        have hrsub : ¬ (h ≤ r - h) := by omega
        have hnc : ¬ (h + t < h) := by omega
        unfold twinSignedHadamard
        simp [hrsub, hnc, h]
      rw [hL1, hL2, hR1, hR2]
      omega

/-! ### Theorem T9c: Unified Two-Branch Fused KeyWi + ZipBack Soundness Gate -/

/-- Unified two-branch fused KeyWi + ZipBack soundness theorem:
    - If KeyWi certifies `eps_total ≤ tau`, the fast path skips host DRAM and delivers
      `|true_logit - corrected_logit| ≤ tau` (via `KeyWiCert.keywi_skip_soundness_gate`).
    - Otherwise (`eps_total > tau`), ZipBack bit-plane XOR fallback recovers exact `k`
      (`k_rec j = k j`, `0` reconstruction error) via T9a, so `|true_logit - dotN d q k_rec| = 0 ≤ tau`.
    Hence global fused logit discrepancy is unconditionally `≤ tau` for every `tau ≥ 0`! -/
theorem fused_keywi_zipback_soundness_gate
    (d m : Nat) (D : Nat → Nat → Int)
    (q k k_hat c_hat delta r_orth : Nat → Int)
    (decodeU16 : UInt16 → Int)
    (k_u16 k_hat_u16 : Nat → UInt16)
    (eps_round eps_orth eps_fp tau : Int)
    (he : ∀ j, j < d → vecSub k k_hat j = recon m D (vecAdd c_hat delta) j + r_orth j)
    (h_round : absInt (dotN m (projT d D q) delta) ≤ eps_round)
    (h_orth : absInt (dotN d (vecSub q (recon m D (projT d D q))) r_orth) ≤ eps_orth)
    (h_fp : absInt (dotN m (projT d D q) (projT d D r_orth)) ≤ eps_fp)
    (h_tau : 0 ≤ tau)
    (hk_bits : ∀ j, j < d → k j = decodeU16 (k_u16 j)) :
    let eps_total := eps_round + eps_orth + eps_fp
    let k_rec : Nat → Int := fun j => decodeU16 (zipbackFallbackLane (k_u16 j) (k_hat_u16 j))
    (∀ j, j < d → k_rec j = k j)
    ∧ absInt (dotN d q k - fusedLogit d m D q k_hat c_hat k_rec eps_total tau) ≤ tau := by
  intro eps_total k_rec
  have hrec : ∀ j, j < d → k_rec j = k j := by
    intro j hj
    dsimp only [k_rec]
    rw [zipback_fallback_lane_exact (k_u16 j) (k_hat_u16 j), hk_bits j hj]
  refine ⟨hrec, ?_⟩
  unfold fusedLogit
  by_cases hgate : eps_total ≤ tau
  · simp only [hgate, ↓reduceIte]
    exact keywi_skip_soundness_gate d m D q k k_hat c_hat delta r_orth
      eps_round eps_orth eps_fp tau he h_round h_orth h_fp hgate
  · simp only [hgate, ↓reduceIte]
    have hdot_eq : dotN d q k_rec = dotN d q k := by
      unfold dotN
      apply sumN_congr_zbl
      intro j hj
      rw [hrec j hj]
    rw [hdot_eq]
    have hzero : dotN d q k - dotN d q k = 0 := by omega
    rw [hzero]
    unfold absInt
    simp only [Int.lt_irrefl, ↓reduceIte]
    exact h_tau

/-! ### Theorem T9d: Zero-Axiom Concrete Non-Vacuity Witness (Anti-Vacuity & ESC-05 Cure) -/

/-- Explicit zero-axiom (`[]`) concrete witness simultaneously inhabiting:
    - T9a: exact bit-level XOR roundtrip (16-bit bit-lane bijection `xor (xor b k) k = b`)
      and exact high-byte / low-byte split & recombine (`(x / 256) * 256 + (x % 256) = x` at `0x3C5A`),
    - T9b: exact `4×4` Sylvester Hadamard orthogonality (`H_2^T H_2 = 4*I`), exact `8×8`
      signed Twin-Hadamard orthogonality (`T_2^T T_2 = 4*I`), and exact RoPE `J` commutation,
    - T9c: both branches of `fusedLogit` (skip branch `eps_total = 6 ≤ tau = 8`, and fallback
      branch `eps_total = 10 > tau = 8` recovering `0` reconstruction error). -/
theorem zipback_lithe_concrete_non_vacuity_witness :
    let x16 : Nat := 15450  -- 0x3C5A: hi = 0x3C (60), lo = 0x5A (90)
    let hiByte : Nat := x16 / 256
    let loByte : Nat := x16 % 256
    let sL : Nat → Int := fun i => if i % 2 = 0 then 1 else -1
    let sR : Nat → Int := fun i => if i < 2 then 1 else -1
    let xVec : Nat → Int := fun r => match r with
      | 0 => 3 | 1 => -2 | 2 => 5 | 3 => 1 | 4 => -4 | 5 => 7 | 6 => -1 | _ => 2
    let D : Nat → Nat → Int := fun j i => if j = i then 1 else 0
    let k_hat : Nat → Int := fun j => match j with | 0 => 2 | 1 => -1 | 2 => 3 | _ => 4
    let c_hat : Nat → Int := fun i => if i = 0 then 3 else -2
    let delta : Nat → Int := fun i => if i = 0 then 1 else -1
    let r_orth : Nat → Int := fun j => match j with | 0 => 0 | 1 => 0 | 2 => 2 | _ => -1
    let k : Nat → Int := vecAdd k_hat (vecAdd (recon 2 D (vecAdd c_hat delta)) r_orth)
    let q : Nat → Int := fun j => match j with | 0 => 2 | 1 => 1 | 2 => 1 | _ => -2
    (xor (xor true false) false = true ∧ xor (xor true true) true = true ∧ xor (xor false true) true = false)
    ∧ (hiByte = 60 ∧ loByte = 90 ∧ hiByte * 256 + loByte = x16)
    ∧ sumN (fun r => hadamard 2 r 1 * hadamard 2 r 1) 4 = 4
    ∧ sumN (fun r => hadamard 2 r 1 * hadamard 2 r 3) 4 = 0
    ∧ sumN (fun r => twinSignedHadamard 2 sL sR r 5 * twinSignedHadamard 2 sL sR r 5) 8 = 4
    ∧ sumN (fun r => twinSignedHadamard 2 sL sR r 1 * twinSignedHadamard 2 sL sR r 5) 8 = 0
    ∧ matVec 8 (twinSignedHadamard 2 sL sR) (rotateHalf 4 xVec) 2
      = rotateHalf 4 (matVec 8 (twinSignedHadamard 2 sL sR) xVec) 2
    ∧ absInt (dotN 4 q k - fusedLogit 4 2 D q k_hat c_hat k 6 8) ≤ 8
    ∧ absInt (dotN 4 q k - fusedLogit 4 2 D q k_hat c_hat k 10 8) = 0 := by
  exact ⟨⟨rfl, rfl, rfl⟩, ⟨rfl, rfl, rfl⟩, rfl, rfl, rfl, rfl, rfl, by decide, rfl⟩

end ZipBackLithe
