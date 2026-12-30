import SphereLUT

/-!
# The Theorems of SphereLUT & SpecGrammarLUT, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.36.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` or `Iff.rfl` how every core definition and predicate
  used by the main theorems unfolds into primitive Lean `Init` types (`Nat`, `Int`, `Bool`, `List`).
- Each theorem `example` restates all 51 core paper theorems across `DualBentK4Proof` (6 theorems),
  `RmsRescalingProof` (5 theorems), `SpecGrammarProof` (18 theorems covering T1–T5b and T6b),
  `QkNormRotationProof` (3 theorems covering T6a), `EzKvFusionProof` (6 theorems covering T7a–T7c),
  `KeyWiCertProof` (6 theorems covering T8a–T8e), and `ZipBackLitheProof` (7 theorems covering
  T9a–T9d) with their full un-abbreviated types.
- Every `#guard_msgs` block pins the exact live axiom footprint of its audited theorem strictly
  within standard Lean core axioms (`⊆ {propext, Classical.choice, Quot.sound}`; `31/51` strictly
  `⊆ {propext, Quot.sound}`, `5/51` zero-axiom, `0` `sorryAx`, `0` `Lean.ofReduceBool`,
  `0` `Lean.trustCompiler`, `0` custom axioms).
-/

open DualBentK4
open RmsRescaling
open SpecGrammarLUT
open QkNormRotation
open EzKvFusion
open KeyWiCert

namespace SphereLUT.Challenge

/-! ## Definitions (Definitional Unfolding Checks) -/

example (n : Nat) :
    parity4 n =
      ((n &&& 1) + ((n >>> 1) &&& 1) + ((n >>> 2) &&& 1) + ((n >>> 3) &&& 1)) &&& 1 := rfl

example (s r j x : Nat) :
    k4Coord s r j x =
      if ((s ^^^ (((kMask r) >>> x) &&& 1) ^^^ parity4 (j &&& x)) &&& 1) == 1 then -1 else 1 :=
  rfl

example (rw ra jd : Nat) :
    dualBentBit rw ra jd = ((kDualBentMask rw ra) >>> jd) &&& 1 := rfl

example (sw rw jw sa ra ja : Nat) :
    dualBentDot sw rw jw sa ra ja =
      let sd := (sw ^^^ sa) &&& 1
      let jd := (jw ^^^ ja) &&& 15
      if rw == ra then
        if jd == 0 then (if sd == 0 then 16 else -16) else 0
      else
        if ((sd ^^^ dualBentBit rw ra jd) &&& 1) == 0 then 4 else -4 := rfl

example :
    checkTableSymmetry =
      (List.range 8).all (fun rw =>
        (List.range 8).all fun ra =>
          (kDualBentMask rw ra == kDualBentMask ra rw) &&
          (if rw == ra then kDualBentMask rw ra == 0 else true)) := rfl

example (rw ra : Nat) :
    checkCosetPair rw ra =
      (List.range 16).all (fun jw =>
        (List.range 16).all fun ja =>
          k4Dot 0 rw jw 0 ra ja == dualBentDot 0 rw jw 0 ra ja) := rfl

example :
    checkAllLinePairs =
      (List.range 8).all (fun rw =>
        (List.range 8).all fun ra =>
          checkCosetPair rw ra) := rfl

example :
    checkSignFlipAll =
      (List.range 2).all (fun sw =>
        (List.range 2).all fun sa =>
          (List.range 8).all fun rw =>
            (List.range 8).all fun ra =>
              (List.range 16).all fun jw =>
                k4Dot sw rw jw sa ra 0 == dualBentDot sw rw jw sa ra 0) := rfl

example (m : Nat) :
    pfaffian4 m =
      let b0 := m &&& 1
      let b1 := (m >>> 1) &&& 1
      let b2 := (m >>> 2) &&& 1
      let b3 := (m >>> 3) &&& 1
      let b4 := (m >>> 4) &&& 1
      let b5 := (m >>> 5) &&& 1
      ((b0 &&& b5) ^^^ (b1 &&& b4) ^^^ (b2 &&& b3)) &&& 1 := rfl

example :
    invSkew4 = (List.range 64).filter (fun m => pfaffian4 m == 1) := rfl

example :
    hasNoDim3LinearKerdock =
      invSkew4.all (fun m1 =>
        invSkew4.all fun m2 =>
          if m2 ≤ m1 then true
          else if pfaffian4 (m1 ^^^ m2) == 0 then true
          else
            invSkew4.all fun m3 =>
              if m3 ≤ m2 then true
              else
                (pfaffian4 (m1 ^^^ m3) == 0) ||
                (pfaffian4 (m2 ^^^ m3) == 0) ||
                (pfaffian4 (m1 ^^^ m2 ^^^ m3) == 0)) := rfl

example (c : Nat → Int) : directPV c [] = 0 := rfl

example (c : Nat → Int) (w : Int) (idx : Nat) (tl : List (Int × Nat)) :
    directPV c ((w, idx) :: tl) = w * c idx + directPV c tl := rfl

example (k : Nat) : histWeight k [] = 0 := rfl

example (k : Nat) (w : Int) (idx : Nat) (tl : List (Int × Nat)) :
    histWeight k ((w, idx) :: tl) = (if idx = k then w else 0) + histWeight k tl := rfl

example (c : Nat → Int) (xs : List (Int × Nat)) : histSum c xs [] = 0 := rfl

example (c : Nat → Int) (xs : List (Int × Nat)) (k : Nat) (ks : List Nat) :
    histSum c xs (k :: ks) = histWeight k xs * c k + histSum c xs ks := rfl

example (a b : PosQ) :
    PosQ.equiv a b ↔ a.num * b.den = b.num * a.den := Iff.rfl

example (a b : PosQ) :
    PosQ.mul a b = ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.hden b.hden⟩ := rfl

example (a b : Nat) : posPart a b = a - b := rfl

example {Tok : Type} (f : Tok → Nat) : sumList f [] = 0 := rfl

example {Tok : Type} (f : Tok → Nat) (x : Tok) (xs : List Tok) :
    sumList f (x :: xs) = f x + sumList f xs := rfl

example {Tok : Type} [DecidableEq Tok] (M : List Tok)
    (P : Tok → Nat) (DP : Nat) (hDP : DP > 0) (x : Tok) :
    targetProb M P DP hDP x = if x ∈ M then ⟨P x, DP, hDP⟩ else ⟨0, 1, Nat.zero_lt_one⟩ := rfl

example {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok) (st : DecodeState State Tok) :
    stepwiseStep A oracle st =
      let nextTok := match A.allowed st.gstate with
        | [t] => t
        | _   => oracle st.gstate st.emitted
      { pos := st.pos + 1
        lastCommitted := nextTok
        gstate := A.step st.gstate nextTok
        emitted := st.emitted ++ [nextTok] } := rfl

example {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok)
    (st : DecodeState State Tok) (F : List Tok) (sL : State) :
    immediatePrefillStep A oracle st F sL =
      let emF := st.emitted ++ F
      let t0 := match A.allowed sL with
        | [t] => t
        | _   => oracle sL emF
      { pos := st.pos + F.length + 1
        lastCommitted := t0
        gstate := A.step sL t0
        emitted := emF ++ [t0] } := rfl

example {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok)
    (st : DecodeState State Tok) (F D_acc : List Tok) (sAcc : State) :
    fusedFDStepNonTerminal A oracle st F D_acc sAcc =
      let emAcc := st.emitted ++ F ++ D_acc
      let tNext := match A.allowed sAcc with
        | [t] => t
        | _   => oracle sAcc emAcc
      { pos := st.pos + F.length + D_acc.length + 1
        lastCommitted := tNext
        gstate := A.step sAcc tNext
        emitted := emAcc ++ [tNext] } := rfl

example (f : Nat → Int) : SpecGrammarLUT.sumRange f 0 = 0 := rfl

example (f : Nat → Int) (n : Nat) : SpecGrammarLUT.sumRange f (n + 1) = SpecGrammarLUT.sumRange f n + f n := rfl

example (γ : Nat → Int) : sumSqNat γ 0 = 0 := rfl

example (γ : Nat → Int) (n : Nat) :
    sumSqNat γ (n + 1) = sumSqNat γ n + (γ n * γ n).toNat := rfl

example (γ : Nat → Int) (gram : Nat → Nat → Int) (n : Nat) :
    stageQuadForm γ gram n =
      SpecGrammarLUT.sumRange (fun i => SpecGrammarLUT.sumRange (fun j => γ i * γ j * gram i j) n) n := rfl

example {Val : Type} (kv : KvCache Val) (pos0 : Nat) (vals : List Val) :
    kvWriteBatch kv pos0 vals =
      { slots := fun s =>
          if h : pos0 ≤ s ∧ s < pos0 + vals.length then
            vals[s - pos0]'(by omega)
          else
            kv.slots s
        len := pos0 + vals.length } := rfl

example {Val : Type} (kv : KvCache Val) (newPos : Nat) :
    kvRollback kv newPos = { slots := kv.slots, len := newPos } := rfl

example {Val : Type} (a b : KvCache Val) :
    KvCausalEq a b ↔ a.len = b.len ∧ ∀ s, s < a.len → a.slots s = b.slots s := Iff.rfl

example {Tok Val : Type} (kvEntry : List Tok → Val) (tokens : List Tok) (start : Nat) :
    kvEntriesFrom kvEntry tokens start =
      (List.range (tokens.length - start)).map (fun i => kvEntry (tokens.take (start + i + 1))) :=
  rfl

example {Tok Val : Type} (kvEntry : List Tok → Val)
    (kv : KvCache Val) (tokens : List Tok) (n : Nat) :
    KvValid kvEntry kv tokens n ↔
      n ≤ kv.len ∧ n ≤ tokens.length ∧ ∀ i, i < n → kv.slots i = kvEntry (tokens.take (i + 1)) :=
  Iff.rfl

example {Tok : Type} (a b : List Tok) (common : Nat) :
    PrefixAgree a b common ↔
      common ≤ a.length ∧ common ≤ b.length ∧ ∀ i, i < common → a[i]? = b[i]? := Iff.rfl

example {DfaState Tok : Type} (G : AgentGrammarSpec DfaState Tok) :
    G.toDFA = ⟨G.step, G.allowed⟩ := rfl

example {DfaState Tok : Type} (G : AgentGrammarSpec DfaState Tok)
    (pick : AgentFsmState DfaState Tok → Option Tok) (s : AgentFsmState DfaState Tok) :
    agentRollout G pick 0 s = s := rfl

example {DfaState Tok : Type} (G : AgentGrammarSpec DfaState Tok)
    (pick : AgentFsmState DfaState Tok → Option Tok) (fuel : Nat) (s : AgentFsmState DfaState Tok) :
    agentRollout G pick (fuel + 1) s =
      match pick s with
      | none => s
      | some t => agentRollout G pick fuel (G.step s t) := rfl

example {DfaState Tok : Type} (G : Qwen3GrammarSpec DfaState Tok) :
    G.toDFA = ⟨G.step, G.allowed⟩ := rfl

example {Tok : Type} [DecidableEq Tok] (delim : Tok) :
    splitBeforeFirst delim [] = ([], none) := rfl

example {Tok : Type} [DecidableEq Tok] (delim x : Tok) (xs : List Tok) :
    splitBeforeFirst delim (x :: xs) =
      if x = delim then ([], some xs)
      else let res := splitBeforeFirst delim xs; (x :: res.1, res.2) := rfl

example (n : Nat) (u v : Nat → Int) :
    QkNormRotation.dot n u v = QkNormRotation.sumRange (fun i => u i * v i) n := rfl

example (n : Nat) (v : Nat → Int) :
    QkNormRotation.sqNorm n v = QkNormRotation.dot n v v := rfl

example (n : Nat) (A : Nat → Nat → Int) (x : Nat → Int) :
    QkNormRotation.matVec n A x = fun i => QkNormRotation.sumRange (fun j => A i j * x j) n := rfl

example (k : Nat) (A B : Nat → Nat → Int) :
    QkNormRotation.matMul k A B = fun i j => QkNormRotation.sumRange (fun t => A i t * B t j) k := rfl

example (A : Nat → Nat → Int) :
    QkNormRotation.matTranspose A = fun i j => A j i := rfl

example (γ x : Nat → Int) :
    QkNormRotation.diagScale γ x = fun i => γ i * x i := rfl

example (h d : Nat) (v : Nat → Int) :
    QkNormRotation.headSlice h d v = fun j => v (h * d + j) := rfl

example (n : Nat) (s : Int) (R : Nat → Nat → Int) :
    QkNormRotation.IsScaledOrtho n s R ↔
      ∀ i j, i < n → j < n → QkNormRotation.sumRange (fun k => R k i * R k j) n = if i = j then s else 0 :=
  Iff.rfl

example (T : Nat) (α : Nat → Int) (V : Nat → Nat → Int) :
    QkNormRotation.headAttnOut T α V = fun j => QkNormRotation.sumRange (fun t => α t * V t j) T := rfl

example (numHeads d : Nat) (Wo : Nat → Nat → Nat → Int) (headOut : Nat → Nat → Int) :
    QkNormRotation.multiHeadOutProj numHeads d Wo headOut =
      fun i => QkNormRotation.sumRange (fun h => QkNormRotation.sumRange (fun j => Wo h i j * headOut h j) d) numHeads :=
  rfl

/-! ## Module 1 (`DualBentK4Proof`): 56-Byte Dual-Bent K(4) Algebra & Histogram P@V (6 Theorems) -/

example : checkTableSymmetry = true :=
  dual_bent_table_56b_symmetric

example : checkAllLinePairs = true :=
  dual_bent_k4_all_16384_lines

example : checkSignFlipAll = true :=
  dual_bent_k4_sign_symmetry

example : invSkew4.length = 28 :=
  invSkew4_card

example : hasNoDim3LinearKerdock = true :=
  no_f2_linear_kerdock_dim3

example (c : Nat → Int) (ks : List Nat) (hnd : ks.Nodup) :
    ∀ xs : List (Int × Nat), (∀ p ∈ xs, p.2 ∈ ks) →
      histSum c xs ks = directPV c xs :=
  histogram_pv_exact c ks hnd

/-! ## Module 2 (`RmsRescalingProof`): Double-Quant NSR, Strict MSE Order & KKT Dominance (5 Theorems) -/

example (aw bw aa ba : Int)
    (haw : 0 < aw) (hbw : 0 < bw) (haa : 0 < aa) (hba : 0 < ba) :
    (bw + aw) * (ba + aa) - bw * ba > aw * ba + aa * bw :=
  double_quant_nsr_strict aw bw aa ba haw hbw haa hba

example (p q : Int) (hq : 0 < q) (hpq : q < p) :
    p * p - q * q < 2 * p * (p - q) :=
  mse_mmse_lt_rms p q hq hpq

example (p q : Int) (hq : 0 < q) (hpq : q < p) :
    2 * (p - q) * (q * q) < (p * p - q * q) * p :=
  mse_rms_lt_unbiased p q hq hpq

example (aw bw aa ba M B : Int)
    (haw : 0 < aw) (hbw : aw < bw)
    (haa : 0 < aa) (hba : aa < ba)
    (hB : 0 < B) (hMB : B < M)
    (hkkt : aw * (ba - aa) * B = aa * (bw - aw) * M) :
    aa * bw < aw * ba :=
  kkt_asymmetric_rate_dominance aw bw aa ba M B haw hbw haa hba hB hMB hkkt

example (p q : Int) (hq : 0 < q) (hpq : q < p) :
    q * q < p * p ∧ (p * q) * (p * q) = (q * p) * (q * p) :=
  rms_exact_unit_variance p q hq hpq

/-! ## Module 3 (`SpecGrammarProof`): Theorem Families T1–T5b (15 Theorems) -/

/-! ### T1: Multi-Step Stateful Masked Leviathan–Kalman Exact Identity (3 Theorems) -/

example {Tok : Type} [DecidableEq Tok]
    (M : List Tok) (P Q : Tok → Nat) (DP DQ : Nat)
    (hDP : DP > 0) (hDQ : DQ > 0)
    (hsumP : sumList P M = DP) (hsumQ : sumList Q M = DQ)
    (x : Tok) :
    PosQ.equiv (lkSingleStepProb M P Q DP DQ hDP hDQ x) (targetProb M P DP hDP x) :=
  masked_lk_step_exact_marginal M P Q DP DQ hDP hDQ hsumP hsumQ x

example {Tok : Type} [DecidableEq Tok]
    (P Q : Tok → Nat) (DP DQ : Nat) (hDP : DP > 0) (hDQ : DQ > 0) :
    (∀ x : Tok, PosQ.equiv (targetProb ([] : List Tok) P DP hDP x) ⟨0, 1, Nat.zero_lt_one⟩) ∧
    (∀ t : Tok, P t = DP → Q t = DQ →
      PosQ.equiv (lkSingleStepProb [t] P Q DP DQ hDP hDQ t) ⟨1, 1, Nat.zero_lt_one⟩ ∧
      ∀ x : Tok, x ≠ t →
        PosQ.equiv (lkSingleStepProb [t] P Q DP DQ hDP hDQ x) ⟨0, 1, Nat.zero_lt_one⟩) :=
  masked_lk_singleton_and_empty P Q DP DQ hDP hDQ

example {State Tok : Type} [DecidableEq Tok]
    (A : GrammarDFA State Tok) (Mdl : StatefulSpecModel State Tok A) (eos : Tok)
    (w : List Tok) (s : State) (hist : List Tok) :
    PosQ.equiv (jointSpecLKProb A Mdl eos s hist w) (jointTargetProb A Mdl eos s hist w) :=
  masked_lk_multistep_exact A Mdl eos w s hist

/-! ### T2: Immediate-Prefill `F` & Fused `F + D` Observational Equivalence (3 Theorems) -/

example {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok)
    (st : DecodeState State Tok) {F : List Tok} {sL : State}
    (hF : ForcedChain A st.gstate F sL) :
    immediatePrefillStep A oracle st F sL = stepwiseRun A oracle (F.length + 1) st :=
  immediate_prefill_obs_equiv A oracle st hF

example {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok)
    (st : DecodeState State Tok) {F D_acc : List Tok} {sL sAcc : State}
    (hF : ForcedChain A st.gstate F sL)
    (hD : AcceptedDraftPrefix A oracle sL (st.emitted ++ F) D_acc sAcc) :
    fusedFDStepNonTerminal A oracle st F D_acc sAcc =
      stepwiseRun A oracle (F.length + D_acc.length + 1) st :=
  fused_fd_obs_equiv A oracle st hF hD

example {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok)
    (st : DecodeState State Tok) {F D_acc : List Tok} {sL sAcc : State}
    (hF : ForcedChain A st.gstate F sL)
    (hD : AcceptedDraftPrefix A oracle sL (st.emitted ++ F) D_acc sAcc) :
    let stEnd := stepwiseRun A oracle (F.length + D_acc.length) st
    stEnd.emitted = st.emitted ++ F ++ D_acc ∧
    stEnd.gstate = sAcc ∧
    stEnd.pos + 1 = st.pos + F.length + D_acc.length + 1 :=
  fused_fd_terminal_equiv A oracle st hF hD

/-! ### T3: Prefix RMS Rescaling Exact Squared Variance Conservation (1 Theorem) -/

example (γ : Nat → Int) (gram : Nat → Nat → Int) (E : Nat) (hE : E > 0)
    (d S : Nat) (hSd : sumSqNat γ d > 0)
    (hortho : ∀ i j, gram i j = if i = j then Int.ofNat E else 0) :
    let normSqFull := stageQuadForm γ gram S
    let normSqPref := stageQuadForm γ gram d
    let kappaSq : PosQ := ⟨sumSqNat γ S, sumSqNat γ d, hSd⟩
    let prefVar : PosQ := ⟨E * sumSqNat γ d, 1, Nat.zero_lt_one⟩
    let fullVar : PosQ := ⟨E * sumSqNat γ S, 1, Nat.zero_lt_one⟩
    normSqFull = Int.ofNat (E * sumSqNat γ S) ∧
    normSqPref = Int.ofNat (E * sumSqNat γ d) ∧
    PosQ.equiv (PosQ.mul kappaSq prefVar) fullVar ∧
    Int.ofNat (sumSqNat γ S) * normSqPref = Int.ofNat (sumSqNat γ d) * normSqFull :=
  prefix_rms_squared_variance_conservation γ gram E hE d S hSd hortho

/-! ### T4: Abstract Positional KV-Map Rollback & Stale-Tail Overwrite Invariance (2 Theorems) -/

example {Val : Type}
    (kv0 : KvCache Val) (pos_start : Nat)
    (draftVals acceptedVals rejectedTail : List Val) :
    let kvAfterDraft  := kvWriteBatch kv0 pos_start draftVals
    let kvResetDraft  := kvRollback kvAfterDraft pos_start
    let kvAfterVerify := kvWriteBatch kvResetDraft pos_start (acceptedVals ++ rejectedTail)
    let kvAfterCommit := kvRollback kvAfterVerify (pos_start + acceptedVals.length)
    let kvSequential  := kvWriteBatch kv0 pos_start acceptedVals
    KvCausalEq kvAfterCommit kvSequential :=
  kv_map_spec_rollback_invariance kv0 pos_start draftVals acceptedVals rejectedTail

example {Val : Type}
    (kv0 : KvCache Val) (pos_start : Nat)
    (draftVals acceptedVals rejectedTail nextVals : List Val) :
    let kvAfterCommit :=
      kvRollback
        (kvWriteBatch (kvRollback (kvWriteBatch kv0 pos_start draftVals) pos_start)
          pos_start (acceptedVals ++ rejectedTail))
        (pos_start + acceptedVals.length)
    let kvSequential := kvWriteBatch kv0 pos_start acceptedVals
    KvCausalEq
      (kvWriteBatch kvAfterCommit (pos_start + acceptedVals.length) nextVals)
      (kvWriteBatch kvSequential  (pos_start + acceptedVals.length) nextVals) :=
  kv_map_stale_tail_overwrite_safe kv0 pos_start draftVals acceptedVals rejectedTail nextVals

/-! ### T5a: LCP Prefix-KV Reuse Soundness, Dual-Engine Sync & Mismatch Counterexample (3 Theorems) -/

example {Tok Val : Type}
    (kvEntry : List Tok → Val) (emptyVal : Val)
    (kvOld : KvCache Val) (tokensOld tokensNew : List Tok) (common : Nat)
    (hvalid : KvValid kvEntry kvOld tokensOld common)
    (hagree : PrefixAgree tokensOld tokensNew common) :
    let kvReused := kvWriteBatch (kvRollback kvOld common) common (kvEntriesFrom kvEntry tokensNew common)
    let kvFresh  := kvWriteBatch ⟨fun _ => emptyVal, 0⟩ 0 (kvEntriesFrom kvEntry tokensNew 0)
    KvCausalEq kvReused kvFresh :=
  lcp_prefix_kv_reuse_sound kvEntry emptyVal kvOld tokensOld tokensNew common hvalid hagree

example {Tok ValT ValD : Type}
    (kvEntryT : List Tok → ValT) (kvEntryD : List Tok → ValD)
    (emptyT : ValT) (emptyD : ValD)
    (kvT : KvCache ValT) (kvD : KvCache ValD)
    (tokensOld tokensNew : List Tok) (common : Nat)
    (hvalidT : KvValid kvEntryT kvT tokensOld (min common (min kvT.len kvD.len)))
    (hvalidD : KvValid kvEntryD kvD tokensOld (min common (min kvT.len kvD.len)))
    (hagree : PrefixAgree tokensOld tokensNew common) :
    let cEff := min common (min kvT.len kvD.len)
    let kvT' := kvWriteBatch (kvRollback kvT cEff) cEff (kvEntriesFrom kvEntryT tokensNew cEff)
    let kvD' := kvWriteBatch (kvRollback kvD cEff) cEff (kvEntriesFrom kvEntryD tokensNew cEff)
    let kvTFresh := kvWriteBatch ⟨fun _ => emptyT, 0⟩ 0 (kvEntriesFrom kvEntryT tokensNew 0)
    let kvDFresh := kvWriteBatch ⟨fun _ => emptyD, 0⟩ 0 (kvEntriesFrom kvEntryD tokensNew 0)
    KvCausalEq kvT' kvTFresh ∧
    KvCausalEq kvD' kvDFresh ∧
    kvT'.len = kvD'.len ∧
    kvT'.len = tokensNew.length :=
  dual_engine_prefix_sync_exact kvEntryT kvEntryD emptyT emptyD kvT kvD tokensOld tokensNew common hvalidT hvalidD hagree

example {Tok Val : Type}
    (kvEntry : List Tok → Val) (emptyVal : Val)
    (hinj : ∀ u v, kvEntry u = kvEntry v → u = v)
    (kvOld : KvCache Val) (tokensOld tokensNew : List Tok) (common k : Nat)
    (hvalid : KvValid kvEntry kvOld tokensOld common)
    (hnewLen : common ≤ tokensNew.length)
    (hk : k < common)
    (hmismatch : tokensOld[k]? ≠ tokensNew[k]?) :
    let kvReused := kvWriteBatch (kvRollback kvOld common) common (kvEntriesFrom kvEntry tokensNew common)
    let kvFresh  := kvWriteBatch ⟨fun _ => emptyVal, 0⟩ 0 (kvEntriesFrom kvEntry tokensNew 0)
    ¬ KvCausalEq kvReused kvFresh :=
  prefix_mismatch_not_sound kvEntry emptyVal hinj kvOld tokensOld tokensNew common k hvalid hnewLen hk hmismatch

/-! ### T5b: 7-Phase Dynamic `<tool_call>` Automaton Equivalence & Bounded-Call Safety (3 Theorems) -/

example {DfaState Tok : Type}
    (G : AgentGrammarSpec DfaState Tok)
    (oracle : AgentFsmState DfaState Tok → List Tok → Tok)
    (st : DecodeState (AgentFsmState DfaState Tok) Tok)
    {F D_acc : List Tok} {sL sAcc : AgentFsmState DfaState Tok}
    (hF : ForcedChain G.toDFA st.gstate F sL)
    (hAcc : AcceptedDraftPrefix G.toDFA oracle sL (st.emitted ++ F) D_acc sAcc) :
    immediatePrefillStep G.toDFA oracle st F sL =
      stepwiseRun G.toDFA oracle (F.length + 1) st ∧
    fusedFDStepNonTerminal G.toDFA oracle st F D_acc sAcc =
      stepwiseRun G.toDFA oracle (F.length + D_acc.length + 1) st :=
  tool_phase_fd_obs_equiv G oracle st hF hAcc

example {DfaState Tok : Type} [DecidableEq Tok]
    (G : AgentGrammarSpec DfaState Tok)
    (Mdl : StatefulSpecModel (AgentFsmState DfaState Tok) Tok G.toDFA) (eos : Tok)
    (w : List Tok) (s : AgentFsmState DfaState Tok) (hist : List Tok) :
    PosQ.equiv (jointSpecLKProb G.toDFA Mdl eos s hist w)
               (jointTargetProb G.toDFA Mdl eos s hist w) :=
  tool_phase_lk_multistep_exact G Mdl eos w s hist

example {DfaState Tok : Type}
    (G : AgentGrammarSpec DfaState Tok)
    (pick : AgentFsmState DfaState Tok → Option Tok)
    (hpick : ∀ s t, pick s = some t → t ∈ G.allowed s)
    (fuel : Nat) (s : AgentFsmState DfaState Tok)
    (hinit : s.toolCallsEmitted ≤ s.maxToolCalls) :
    (agentRollout G pick fuel s).toolCallsEmitted ≤ (agentRollout G pick fuel s).maxToolCalls :=
  tool_phase_max_calls_invariant G pick hpick fuel s hinit

/-! ### T6b: Qwen3 Native `</think>` CRANE, Empty-Prefix Equivalence & Partition Bijection (3 Theorems) -/

example {DfaState Tok : Type}
    (G : Qwen3GrammarSpec DfaState Tok)
    (oracle : Qwen3FsmState DfaState Tok → List Tok → Tok)
    (st : DecodeState (Qwen3FsmState DfaState Tok) Tok)
    {F D_acc : List Tok} {sL sAcc : Qwen3FsmState DfaState Tok}
    (hF : ForcedChain G.toDFA st.gstate F sL)
    (hAcc : AcceptedDraftPrefix G.toDFA oracle sL (st.emitted ++ F) D_acc sAcc) :
    immediatePrefillStep G.toDFA oracle st F sL =
      stepwiseRun G.toDFA oracle (F.length + 1) st ∧
    fusedFDStepNonTerminal G.toDFA oracle st F D_acc sAcc =
      stepwiseRun G.toDFA oracle (F.length + D_acc.length + 1) st ∧
    (∀ s, s.phase = Qwen3Phase.Thinking → (G.step s G.thinkCloseTok).phase ≠ Qwen3Phase.Thinking) ∧
    (∀ s t, s.phase = Qwen3Phase.Thinking → t ≠ G.thinkCloseTok →
      s.thinkTokens + 1 ≥ s.maxThinkTokens → (G.step s t).phase = Qwen3Phase.InjectingTokens) :=
  qwen3_native_think_fd_obs_equiv G oracle st hF hAcc

example {State Tok : Type}
    (A : GrammarDFA State Tok) (oracle : State → List Tok → Tok)
    (st0 : DecodeState State Tok) {P : List Tok} {sPost : State}
    (hP : ForcedChain A st0.gstate P sPost) (lcPost : Tok) (n : Nat) :
    let stForce := stepwiseRun A oracle (P.length + n) st0
    let stPref  := stepwiseRun A (fun s em => oracle s ((st0.emitted ++ P) ++ em)) n
      { pos := st0.pos + P.length, lastCommitted := lcPost, gstate := sPost, emitted := [] }
    stForce.emitted = st0.emitted ++ P ++ stPref.emitted ∧
    stForce.gstate = stPref.gstate ∧
    stForce.pos = stPref.pos :=
  qwen3_disable_thinking_prefix_equiv A oracle st0 hP lcPost n

example {Tok : Type} [DecidableEq Tok]
    (openTok closeTok : Tok) (hNe : openTok ≠ closeTok) :
    (∀ r c : List Tok, closeTok ∉ r →
      let p := splitThinkStream openTok closeTok (openTok :: r ++ closeTok :: c)
      p = (r, c) ∧ openTok :: p.1 ++ closeTok :: p.2 = openTok :: r ++ closeTok :: c) ∧
    (∀ c : List Tok, closeTok ∉ c → c.head? ≠ some openTok →
      splitThinkStream openTok closeTok c = ([], c)) ∧
    (∀ r : List Tok, closeTok ∉ r →
      splitThinkStream openTok closeTok (openTok :: r) = (r, [])) :=
  qwen3_think_partition_bijection openTok closeTok hNe

/-! ## Module 4 (`QkNormRotationProof`): Theorem Family T6a (3 Theorems) -/

example (H h d : Nat) (s : Int)
    (W R1 : Nat → Nat → Int) (γ x : Nat → Int)
    (hortho : IsScaledOrtho H s R1) :
    let u  := headSlice h d (matVec H W x)
    let u' := headSlice h d (matVec H (matMul H W (matTranspose R1)) (matVec H R1 x))
    (∀ j, u' j = s * u j) ∧
    sqNorm d u' = (s * s) * sqNorm d u ∧
    (∀ j, (diagScale γ u' j * diagScale γ u' j) * sqNorm d u =
          (diagScale γ u j * diagScale γ u j) * sqNorm d u') :=
  r1_qknorm_exact_invariance H h d s W R1 γ x hortho

example (numHeads d T : Nat) (s : Int)
    (R2 : Nat → Nat → Int)
    (α : Nat → Nat → Int)
    (V : Nat → Nat → Nat → Int)
    (Wo : Nat → Nat → Nat → Int)
    (hortho : IsScaledOrtho d s R2) (i : Nat) :
    let VRot : Nat → Nat → Nat → Int := fun h t => matVec d R2 (V h t)
    let WoRot : Nat → Nat → Nat → Int := fun h => matMul d (Wo h) (matTranspose R2)
    let attnOrig : Nat → Nat → Int := fun h => headAttnOut T (α h) (V h)
    let attnRot  : Nat → Nat → Int := fun h => headAttnOut T (α h) (VRot h)
    multiHeadOutProj numHeads d WoRot attnRot i =
      s * multiHeadOutProj numHeads d Wo attnOrig i :=
  r2_value_output_exact_invariance numHeads d T s R2 α V Wo hortho i

example :
    IsScaledOrtho 2 2 hadamard2 ∧
    ∀ c : Int, ¬ (∀ i, i < 2 →
      diagScale nonUniformGain (matVec 2 hadamard2 basisVec0) i =
      c * matVec 2 hadamard2 (diagScale nonUniformGain basisVec0) i) :=
  post_qproj_rotation_qknorm_noncomm

/-! ## Strict Exact Axiom Pinning (`⊆ {propext, Classical.choice, Quot.sound}`, `0 sorryAx`) -/

/-- info: 'DualBentK4.dual_bent_table_56b_symmetric' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms DualBentK4.dual_bent_table_56b_symmetric

/-- info: 'DualBentK4.dual_bent_k4_all_16384_lines' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms DualBentK4.dual_bent_k4_all_16384_lines

/-- info: 'DualBentK4.dual_bent_k4_sign_symmetry' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms DualBentK4.dual_bent_k4_sign_symmetry

/-- info: 'DualBentK4.invSkew4_card' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms DualBentK4.invSkew4_card

/-- info: 'DualBentK4.no_f2_linear_kerdock_dim3' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms DualBentK4.no_f2_linear_kerdock_dim3

/-- info: 'DualBentK4.histogram_pv_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms DualBentK4.histogram_pv_exact

/-- info: 'RmsRescaling.double_quant_nsr_strict' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms RmsRescaling.double_quant_nsr_strict

/-- info: 'RmsRescaling.mse_mmse_lt_rms' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms RmsRescaling.mse_mmse_lt_rms

/-- info: 'RmsRescaling.mse_rms_lt_unbiased' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms RmsRescaling.mse_rms_lt_unbiased

/-- info: 'RmsRescaling.kkt_asymmetric_rate_dominance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms RmsRescaling.kkt_asymmetric_rate_dominance

/-- info: 'RmsRescaling.rms_exact_unit_variance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms RmsRescaling.rms_exact_unit_variance

/-- info: 'SpecGrammarLUT.masked_lk_step_exact_marginal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.masked_lk_step_exact_marginal

/-- info: 'SpecGrammarLUT.masked_lk_singleton_and_empty' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.masked_lk_singleton_and_empty

/-- info: 'SpecGrammarLUT.masked_lk_multistep_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.masked_lk_multistep_exact

/-- info: 'SpecGrammarLUT.immediate_prefill_obs_equiv' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.immediate_prefill_obs_equiv

/-- info: 'SpecGrammarLUT.fused_fd_obs_equiv' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.fused_fd_obs_equiv

/-- info: 'SpecGrammarLUT.fused_fd_terminal_equiv' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.fused_fd_terminal_equiv

/-- info: 'SpecGrammarLUT.prefix_rms_squared_variance_conservation' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.prefix_rms_squared_variance_conservation

/-- info: 'SpecGrammarLUT.kv_map_spec_rollback_invariance' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.kv_map_spec_rollback_invariance

/-- info: 'SpecGrammarLUT.kv_map_stale_tail_overwrite_safe' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.kv_map_stale_tail_overwrite_safe

/-- info: 'SpecGrammarLUT.lcp_prefix_kv_reuse_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.lcp_prefix_kv_reuse_sound

/-- info: 'SpecGrammarLUT.dual_engine_prefix_sync_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.dual_engine_prefix_sync_exact

/-- info: 'SpecGrammarLUT.prefix_mismatch_not_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.prefix_mismatch_not_sound

/-- info: 'SpecGrammarLUT.tool_phase_fd_obs_equiv' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.tool_phase_fd_obs_equiv

/-- info: 'SpecGrammarLUT.tool_phase_lk_multistep_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.tool_phase_lk_multistep_exact

/-- info: 'SpecGrammarLUT.tool_phase_max_calls_invariant' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.tool_phase_max_calls_invariant

/-- info: 'SpecGrammarLUT.qwen3_native_think_fd_obs_equiv' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.qwen3_native_think_fd_obs_equiv

/-- info: 'SpecGrammarLUT.qwen3_disable_thinking_prefix_equiv' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.qwen3_disable_thinking_prefix_equiv

/-- info: 'SpecGrammarLUT.qwen3_think_partition_bijection' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SpecGrammarLUT.qwen3_think_partition_bijection

/-- info: 'QkNormRotation.r1_qknorm_exact_invariance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QkNormRotation.r1_qknorm_exact_invariance

/-- info: 'QkNormRotation.r2_value_output_exact_invariance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QkNormRotation.r2_value_output_exact_invariance

/-- info: 'QkNormRotation.post_qproj_rotation_qknorm_noncomm' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms QkNormRotation.post_qproj_rotation_qknorm_noncomm

/-! ## Theorem Family T7 (`EzKvFusionProof`: 6 Theorems, Strictly `<= {propext, Quot.sound}`) -/

example (p : Nat) (qA qB γA γB kA kB μA μB c s : Nat → Int) :
    EzKvFusion.pairDot p qA qB
      (EzKvFusion.ropeA c s (EzKvFusion.diagMul γA kA) (EzKvFusion.diagMul γB kB))
      (EzKvFusion.ropeB c s (EzKvFusion.diagMul γA kA) (EzKvFusion.diagMul γB kB))
    = EzKvFusion.pairDot p qA qB
        (EzKvFusion.ropeA c s (EzKvFusion.vecSub (EzKvFusion.diagMul γA kA) μA) (EzKvFusion.vecSub (EzKvFusion.diagMul γB kB) μB))
        (EzKvFusion.ropeB c s (EzKvFusion.vecSub (EzKvFusion.diagMul γA kA) μA) (EzKvFusion.vecSub (EzKvFusion.diagMul γB kB) μB))
      + EzKvFusion.pairDot p (EzKvFusion.ropeTransA c s qA qB) (EzKvFusion.ropeTransB c s qA qB) μA μB :=
  EzKvFusion.post_qknorm_rope_mu_separation p qA qB γA γB kA kB μA μB c s

example (π : Nat → Nat) (c s xA xB : Nat → Int) (j : Nat) :
    EzKvFusion.ropeA (EzKvFusion.reindex π c) (EzKvFusion.reindex π s) (EzKvFusion.reindex π xA) (EzKvFusion.reindex π xB) j
      = EzKvFusion.reindex π (EzKvFusion.ropeA c s xA xB) j
    ∧ EzKvFusion.ropeB (EzKvFusion.reindex π c) (EzKvFusion.reindex π s) (EzKvFusion.reindex π xA) (EzKvFusion.reindex π xB) j
      = EzKvFusion.reindex π (EzKvFusion.ropeB c s xA xB) j :=
  EzKvFusion.whole_pair_perm_commutes_with_rope π c s xA xB j

example (p : Nat) (S : Int) (c s xA xB : Nat → Int)
    (h_ortho : ∀ j, j < p → c j * c j + s j * s j = S) :
    EzKvFusion.pairSqNorm p (EzKvFusion.ropeA c s xA xB) (EzKvFusion.ropeB c s xA xB)
      = S * EzKvFusion.pairSqNorm p xA xB :=
  EzKvFusion.rope_scaled_ortho_norm_exact p S c s xA xB h_ortho

example (p r : Nat) (xA xB : Nat → Int) (hr : r ≤ p) :
    EzKvFusion.pairSqNorm p xA xB
    = EzKvFusion.pairSqNorm r xA xB
      + EzKvFusion.sumN (fun t => xA (r + t) * xA (r + t) + xB (r + t) * xB (r + t)) (p - r) :=
  EzKvFusion.pythagorean_band_energy_conservation p r xA xB hr

example (s0 s1 s2 : Nat) (w v : Nat → Int) (h01 : s0 ≤ s1) (h12 : s1 ≤ s2) :
    EzKvFusion.sumN (fun t => w t * v t) s2
      = EzKvFusion.sumN (fun t => w t * v t) s0
        + EzKvFusion.sumN (fun t => w (s0 + t) * v (s0 + t)) (s1 - s0)
        + EzKvFusion.sumN (fun t => w (s1 + t) * v (s1 + t)) (s2 - s1)
    ∧ EzKvFusion.sumN w s2
      = EzKvFusion.sumN w s0
        + EzKvFusion.sumN (fun t => w (s0 + t)) (s1 - s0)
        + EzKvFusion.sumN (fun t => w (s1 + t)) (s2 - s1) :=
  EzKvFusion.three_zone_softmax_partition_exact s0 s1 s2 w v h01 h12

example (π : Nat → Nat) (c s γA γB μA μB kA1 kB1 kA2 kB2 : Nat → Int)
    (j : Nat)
    (hA : kA1 (π j) = kA2 (π j))
    (hB : kB1 (π j) = kB2 (π j)) :
    EzKvFusion.staticResidKeyA π c s γA γB kA1 kB1 μA μB j = EzKvFusion.staticResidKeyA π c s γA γB kA2 kB2 μA μB j
    ∧ EzKvFusion.staticResidKeyB π c s γA γB kA1 kB1 μA μB j = EzKvFusion.staticResidKeyB π c s γA γB kA2 kB2 μA μB j :=
  EzKvFusion.static_ezkv_prefix_invariance π c s γA γB μA μB kA1 kB1 kA2 kB2 j hA hB

/-- info: 'EzKvFusion.post_qknorm_rope_mu_separation' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EzKvFusion.post_qknorm_rope_mu_separation

/-- info: 'EzKvFusion.whole_pair_perm_commutes_with_rope' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms EzKvFusion.whole_pair_perm_commutes_with_rope

/-- info: 'EzKvFusion.rope_scaled_ortho_norm_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EzKvFusion.rope_scaled_ortho_norm_exact

/-- info: 'EzKvFusion.pythagorean_band_energy_conservation' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EzKvFusion.pythagorean_band_energy_conservation

/-- info: 'EzKvFusion.three_zone_softmax_partition_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EzKvFusion.three_zone_softmax_partition_exact

/-- info: 'EzKvFusion.static_ezkv_prefix_invariance' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EzKvFusion.static_ezkv_prefix_invariance

/-- info: 'EzKvFusion.non_vacuity_ezkv_witness' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms EzKvFusion.non_vacuity_ezkv_witness

/-! ## Theorem Family T8 (`KeyWiCertProof`: 6 Theorems, Strictly Standard Core `<= {propext, Classical.choice, Quot.sound}`) -/

example (f : Nat → Int) : KeyWiCert.sumN f 0 = 0 := rfl

example (f : Nat → Int) (n : Nat) : KeyWiCert.sumN f (n + 1) = KeyWiCert.sumN f n + f n := rfl

example (x : Int) : KeyWiCert.absInt x = if x < 0 then -x else x := rfl

example (n : Nat) (a b : Nat → Int) :
    KeyWiCert.dotN n a b = KeyWiCert.sumN (fun i => a i * b i) n := rfl

example (n : Nat) (a : Nat → Int) :
    KeyWiCert.l1NormN n a = KeyWiCert.sumN (fun i => KeyWiCert.absInt (a i)) n := rfl

example (n : Nat) (a : Nat → Int) :
    KeyWiCert.sqNormN n a = KeyWiCert.dotN n a a := rfl

example (m : Nat) (D : Nat → Nat → Int) (x : Nat → Int) :
    KeyWiCert.recon m D x = fun j => KeyWiCert.sumN (fun i => D j i * x i) m := rfl

example (d : Nat) (D : Nat → Nat → Int) (v : Nat → Int) :
    KeyWiCert.projT d D v = fun i => KeyWiCert.sumN (fun j => D j i * v j) d := rfl

example (v : Int × Int) : KeyWiCert.pairJ v = (-v.2, v.1) := rfl

example (c s : Int) (v : Int × Int) :
    KeyWiCert.pairRope c s v = (c * v.1 - s * v.2, s * v.1 + c * v.2) := rfl

example (α β : Int) (u w : Int × Int) :
    KeyWiCert.pairLinComb α β u w = (α * u.1 + β * w.1, α * u.2 + β * w.2) := rfl

example (d m : Nat) (D : Nat → Nat → Int)
    (q e c_hat delta r_orth : Nat → Int)
    (he : ∀ j, j < d → e j = KeyWiCert.recon m D (KeyWiCert.vecAdd c_hat delta) j + r_orth j) :
    let u := KeyWiCert.projT d D q
    let q_orth := KeyWiCert.vecSub q (KeyWiCert.recon m D u)
    let proj_r := KeyWiCert.projT d D r_orth
    KeyWiCert.dotN d q e
    = KeyWiCert.dotN m u c_hat + KeyWiCert.dotN m u delta
      + KeyWiCert.dotN d q_orth r_orth + KeyWiCert.dotN m u proj_r :=
  KeyWiCert.keywi_ortho_decomp_exact d m D q e c_hat delta r_orth he

example (m : Nat) (u delta : Nat → Int) (delta_inf : Int)
    (h_bound : ∀ i, i < m → KeyWiCert.absInt (delta i) ≤ delta_inf) :
    KeyWiCert.absInt (KeyWiCert.dotN m u delta) ≤ KeyWiCert.l1NormN m u * delta_inf :=
  KeyWiCert.keywi_l1_rounding_bound_sound m u delta delta_inf h_bound

example (n : Nat) (a b : Nat → Int) :
    KeyWiCert.dotN n a b * KeyWiCert.dotN n a b ≤ KeyWiCert.sqNormN n a * KeyWiCert.sqNormN n b :=
  KeyWiCert.keywi_cauchy_schwarz_sq_bound n a b

example (d m : Nat) (D : Nat → Nat → Int)
    (q k k_hat c_hat delta r_orth : Nat → Int)
    (eps_round eps_orth eps_fp tau : Int)
    (he : ∀ j, j < d → KeyWiCert.vecSub k k_hat j = KeyWiCert.recon m D (KeyWiCert.vecAdd c_hat delta) j + r_orth j)
    (h_round : KeyWiCert.absInt (KeyWiCert.dotN m (KeyWiCert.projT d D q) delta) ≤ eps_round)
    (h_orth : KeyWiCert.absInt (KeyWiCert.dotN d (KeyWiCert.vecSub q (KeyWiCert.recon m D (KeyWiCert.projT d D q))) r_orth) ≤ eps_orth)
    (h_fp : KeyWiCert.absInt (KeyWiCert.dotN m (KeyWiCert.projT d D q) (KeyWiCert.projT d D r_orth)) ≤ eps_fp)
    (h_gate : eps_round + eps_orth + eps_fp ≤ tau) :
    let true_logit := KeyWiCert.dotN d q k
    let corrected_logit := KeyWiCert.dotN d q k_hat + KeyWiCert.dotN m (KeyWiCert.projT d D q) c_hat
    KeyWiCert.absInt (true_logit - corrected_logit) ≤ tau :=
  KeyWiCert.keywi_skip_soundness_gate d m D q k k_hat c_hat delta r_orth eps_round eps_orth eps_fp tau he h_round h_orth h_fp h_gate

example (p : Nat)
    (S : Nat → (Int × Int) → Prop)
    (h_lin : ∀ j α β u w, S j u → S j w → S j (KeyWiCert.pairLinComb α β u w))
    (h_J : ∀ j u, S j u → S j (KeyWiCert.pairJ u))
    (c s xA xB : Nat → Int) :
    (∀ j, (KeyWiCert.ropeA c s xA xB j, KeyWiCert.ropeB c s xA xB j)
        = KeyWiCert.pairLinComb (c j) (s j) (xA j, xB j) (KeyWiCert.pairJ (xA j, xB j)))
    ∧ (∀ (v : Int × Int) (cj sj : Int), KeyWiCert.pairRope cj sj v = KeyWiCert.pairLinComb cj sj v (KeyWiCert.pairJ v))
    ∧ ((∀ j, j < p → S j (xA j, xB j)) →
        (∀ j, j < p → S j (KeyWiCert.ropeA c s xA xB j, KeyWiCert.ropeB c s xA xB j))) :=
  KeyWiCert.keywi_rope_phase_closed_invariance p S h_lin h_J c s xA xB

example :
    let D : Nat → Nat → Int := fun j i => if j = i then 1 else 0
    let k_hat : Nat → Int := fun j => match j with | 0 => 2 | 1 => -1 | 2 => 3 | _ => 4
    let c_hat : Nat → Int := fun i => if i = 0 then 3 else -2
    let delta : Nat → Int := fun i => if i = 0 then 1 else -1
    let r_orth : Nat → Int := fun j => match j with | 0 => 0 | 1 => 0 | 2 => 2 | _ => -1
    let e : Nat → Int := KeyWiCert.vecAdd (KeyWiCert.recon 2 D (KeyWiCert.vecAdd c_hat delta)) r_orth
    let k : Nat → Int := KeyWiCert.vecAdd k_hat e
    let q : Nat → Int := fun j => match j with | 0 => 2 | 1 => 1 | 2 => 1 | _ => -2
    let u := KeyWiCert.projT 4 D q
    let q_orth := KeyWiCert.vecSub q (KeyWiCert.recon 2 D u)
    let proj_r := KeyWiCert.projT 4 D r_orth
    KeyWiCert.dotN 4 q e = KeyWiCert.dotN 2 u c_hat + KeyWiCert.dotN 2 u delta + KeyWiCert.dotN 4 q_orth r_orth + KeyWiCert.dotN 2 u proj_r
    ∧ KeyWiCert.absInt (KeyWiCert.dotN 2 u delta) ≤ KeyWiCert.l1NormN 2 u * 1
    ∧ KeyWiCert.dotN 4 q_orth r_orth * KeyWiCert.dotN 4 q_orth r_orth ≤ KeyWiCert.sqNormN 4 q_orth * KeyWiCert.sqNormN 4 r_orth
    ∧ KeyWiCert.absInt (KeyWiCert.dotN 4 q k - (KeyWiCert.dotN 4 q k_hat + KeyWiCert.dotN 2 u c_hat)) ≤ 8
    ∧ KeyWiCert.pairRope 3 4 (2, -1) = KeyWiCert.pairLinComb 3 4 (2, -1) (KeyWiCert.pairJ (2, -1)) :=
  KeyWiCert.keywi_concrete_non_vacuity_witness

/-- info: 'KeyWiCert.keywi_ortho_decomp_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KeyWiCert.keywi_ortho_decomp_exact

/-- info: 'KeyWiCert.keywi_l1_rounding_bound_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KeyWiCert.keywi_l1_rounding_bound_sound

/-- info: 'KeyWiCert.keywi_cauchy_schwarz_sq_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KeyWiCert.keywi_cauchy_schwarz_sq_bound

/-- info: 'KeyWiCert.keywi_skip_soundness_gate' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KeyWiCert.keywi_skip_soundness_gate

/-- info: 'KeyWiCert.keywi_rope_phase_closed_invariance' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KeyWiCert.keywi_rope_phase_closed_invariance

/-- info: 'KeyWiCert.keywi_concrete_non_vacuity_witness' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms KeyWiCert.keywi_concrete_non_vacuity_witness

/-! ## Theorem Family T9 (`ZipBackLitheProof`: 7 Theorems, Strictly Constructive `<= {propext, Quot.sound}`, Zero-Axiom Witness) -/

example (k k_hat : UInt16) : ZipBackLithe.zipbackXorEncode k k_hat = k ^^^ k_hat := rfl

example (res k_hat : UInt16) : ZipBackLithe.zipbackXorDecode res k_hat = res ^^^ k_hat := rfl

example (x : UInt16) : ZipBackLithe.zipbackHiPlane x = x >>> 8 := rfl

example (x : UInt16) : ZipBackLithe.zipbackLoPlane x = x &&& 0x00FF := rfl

example (hi lo : UInt16) : ZipBackLithe.zipbackRecombinePlanes hi lo = (hi <<< 8) ||| lo := rfl

example (k k_hat : UInt16) :
    ZipBackLithe.zipbackFallbackLane k k_hat =
      ZipBackLithe.zipbackXorDecode
        (ZipBackLithe.zipbackRecombinePlanes
          (ZipBackLithe.zipbackHiPlane (ZipBackLithe.zipbackXorEncode k k_hat))
          (ZipBackLithe.zipbackLoPlane (ZipBackLithe.zipbackXorEncode k k_hat)))
        k_hat := rfl

example (i j : Nat) : ZipBackLithe.hadamard 0 i j = 1 := rfl

example (n : Nat) (s : Nat → Int) :
    ZipBackLithe.IsSignVec n s ↔ ∀ i, i < n → s i * s i = 1 := Iff.rfl

example (k : Nat) (sL sR : Nat → Int) (r c : Nat) :
    ZipBackLithe.signedHadamard k sL sR r c = sL r * ZipBackLithe.hadamard k r c * sR c := rfl

example (half : Nat) (x : Nat → Int) (r : Nat) :
    ZipBackLithe.rotateHalf half x r = if r < half then -x (r + half) else x (r - half) := rfl

example (n : Nat) (M : Nat → Nat → Int) (x : Nat → Int) :
    ZipBackLithe.matVec n M x = fun r => KeyWiCert.sumN (fun c => M r c * x c) n := rfl

example (d m : Nat) (D : Nat → Nat → Int)
    (q k_hat c_hat k_rec : Nat → Int) (eps_total tau : Int) :
    ZipBackLithe.fusedLogit d m D q k_hat c_hat k_rec eps_total tau =
      if eps_total ≤ tau then
        KeyWiCert.dotN d q k_hat + KeyWiCert.dotN m (KeyWiCert.projT d D q) c_hat
      else
        KeyWiCert.dotN d q k_rec := rfl

example (k k_hat : UInt16) :
    ((k ^^^ k_hat) ^^^ k_hat) = k :=
  ZipBackLithe.zipback_xor_residual_roundtrip_exact k k_hat

example (x : UInt16) :
    let hi := ZipBackLithe.zipbackHiPlane x
    let lo := ZipBackLithe.zipbackLoPlane x
    ((hi <<< 8) ||| lo) = x :=
  ZipBackLithe.zipback_bitplane_split_exact x

example (k k_hat : UInt16) :
    ZipBackLithe.zipbackFallbackLane k k_hat = k :=
  ZipBackLithe.zipback_fallback_lane_exact k k_hat

example (k i j : Nat) (hi : i < 2 ^ k) (hj : j < 2 ^ k) :
    KeyWiCert.sumN (fun r => ZipBackLithe.hadamard k r i * ZipBackLithe.hadamard k r j) (2 ^ k)
    = if i = j then Int.ofNat (2 ^ k) else 0 :=
  ZipBackLithe.lithe_hadamard_ortho_exact k i j hi hj

example (k : Nat) (sL sR : Nat → Int)
    (hsL : ZipBackLithe.IsSignVec (2 ^ k) sL) (hsR : ZipBackLithe.IsSignVec (2 ^ k) sR) :
    (∀ i j, i < 2 ^ k → j < 2 ^ k →
      KeyWiCert.sumN (fun r => ZipBackLithe.signedHadamard k sL sR r i * ZipBackLithe.signedHadamard k sL sR r j) (2 ^ k)
      = if i = j then Int.ofNat (2 ^ k) else 0)
    ∧ (∀ i j, i < 2 * 2 ^ k → j < 2 * 2 ^ k →
      KeyWiCert.sumN (fun r => ZipBackLithe.twinSignedHadamard k sL sR r i * ZipBackLithe.twinSignedHadamard k sL sR r j) (2 * 2 ^ k)
      = if i = j then Int.ofNat (2 ^ k) else 0)
    ∧ (∀ (x : Nat → Int) (r : Nat), r < 2 * 2 ^ k →
      ZipBackLithe.matVec (2 * 2 ^ k) (ZipBackLithe.twinSignedHadamard k sL sR) (ZipBackLithe.rotateHalf (2 ^ k) x) r
      = ZipBackLithe.rotateHalf (2 ^ k) (ZipBackLithe.matVec (2 * 2 ^ k) (ZipBackLithe.twinSignedHadamard k sL sR) x) r) :=
  ZipBackLithe.lithe_twin_sign_ortho_exact k sL sR hsL hsR

example (d m : Nat) (D : Nat → Nat → Int)
    (q k k_hat c_hat delta r_orth : Nat → Int)
    (decodeU16 : UInt16 → Int)
    (k_u16 k_hat_u16 : Nat → UInt16)
    (eps_round eps_orth eps_fp tau : Int)
    (he : ∀ j, j < d → KeyWiCert.vecSub k k_hat j = KeyWiCert.recon m D (KeyWiCert.vecAdd c_hat delta) j + r_orth j)
    (h_round : KeyWiCert.absInt (KeyWiCert.dotN m (KeyWiCert.projT d D q) delta) ≤ eps_round)
    (h_orth : KeyWiCert.absInt (KeyWiCert.dotN d (KeyWiCert.vecSub q (KeyWiCert.recon m D (KeyWiCert.projT d D q))) r_orth) ≤ eps_orth)
    (h_fp : KeyWiCert.absInt (KeyWiCert.dotN m (KeyWiCert.projT d D q) (KeyWiCert.projT d D r_orth)) ≤ eps_fp)
    (h_tau : 0 ≤ tau)
    (hk_bits : ∀ j, j < d → k j = decodeU16 (k_u16 j)) :
    let eps_total := eps_round + eps_orth + eps_fp
    let k_rec : Nat → Int := fun j => decodeU16 (ZipBackLithe.zipbackFallbackLane (k_u16 j) (k_hat_u16 j))
    (∀ j, j < d → k_rec j = k j)
    ∧ KeyWiCert.absInt (KeyWiCert.dotN d q k - ZipBackLithe.fusedLogit d m D q k_hat c_hat k_rec eps_total tau) ≤ tau :=
  ZipBackLithe.fused_keywi_zipback_soundness_gate d m D q k k_hat c_hat delta r_orth decodeU16 k_u16 k_hat_u16 eps_round eps_orth eps_fp tau he h_round h_orth h_fp h_tau hk_bits

example :
    let x16 : Nat := 15450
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
    let k : Nat → Int := KeyWiCert.vecAdd k_hat (KeyWiCert.vecAdd (KeyWiCert.recon 2 D (KeyWiCert.vecAdd c_hat delta)) r_orth)
    let q : Nat → Int := fun j => match j with | 0 => 2 | 1 => 1 | 2 => 1 | _ => -2
    (xor (xor true false) false = true ∧ xor (xor true true) true = true ∧ xor (xor false true) true = false)
    ∧ (hiByte = 60 ∧ loByte = 90 ∧ hiByte * 256 + loByte = x16)
    ∧ KeyWiCert.sumN (fun r => ZipBackLithe.hadamard 2 r 1 * ZipBackLithe.hadamard 2 r 1) 4 = 4
    ∧ KeyWiCert.sumN (fun r => ZipBackLithe.hadamard 2 r 1 * ZipBackLithe.hadamard 2 r 3) 4 = 0
    ∧ KeyWiCert.sumN (fun r => ZipBackLithe.twinSignedHadamard 2 sL sR r 5 * ZipBackLithe.twinSignedHadamard 2 sL sR r 5) 8 = 4
    ∧ KeyWiCert.sumN (fun r => ZipBackLithe.twinSignedHadamard 2 sL sR r 1 * ZipBackLithe.twinSignedHadamard 2 sL sR r 5) 8 = 0
    ∧ ZipBackLithe.matVec 8 (ZipBackLithe.twinSignedHadamard 2 sL sR) (ZipBackLithe.rotateHalf 4 xVec) 2
      = ZipBackLithe.rotateHalf 4 (ZipBackLithe.matVec 8 (ZipBackLithe.twinSignedHadamard 2 sL sR) xVec) 2
    ∧ KeyWiCert.absInt (KeyWiCert.dotN 4 q k - ZipBackLithe.fusedLogit 4 2 D q k_hat c_hat k 6 8) ≤ 8
    ∧ KeyWiCert.absInt (KeyWiCert.dotN 4 q k - ZipBackLithe.fusedLogit 4 2 D q k_hat c_hat k 10 8) = 0 :=
  ZipBackLithe.zipback_lithe_concrete_non_vacuity_witness

/-- info: 'ZipBackLithe.zipback_xor_residual_roundtrip_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZipBackLithe.zipback_xor_residual_roundtrip_exact

/-- info: 'ZipBackLithe.zipback_bitplane_split_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZipBackLithe.zipback_bitplane_split_exact

/-- info: 'ZipBackLithe.zipback_fallback_lane_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZipBackLithe.zipback_fallback_lane_exact

/-- info: 'ZipBackLithe.lithe_hadamard_ortho_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZipBackLithe.lithe_hadamard_ortho_exact

/-- info: 'ZipBackLithe.lithe_twin_sign_ortho_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZipBackLithe.lithe_twin_sign_ortho_exact

/-- info: 'ZipBackLithe.fused_keywi_zipback_soundness_gate' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZipBackLithe.fused_keywi_zipback_soundness_gate

/-- info: 'ZipBackLithe.zipback_lithe_concrete_non_vacuity_witness' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ZipBackLithe.zipback_lithe_concrete_non_vacuity_witness

/-! ## Theorem Family T10: Certified Split-K Sink+Recency-Seeded Sparse-Page EZ-KV Decode -/

example (init tau s : Int) (seedScores allScores : List Int)
    (hsub : ∀ x, x ∈ seedScores → x ∈ allScores)
    (hskip : s ≤ CertifiedPageSkip.listMax init seedScores - tau) :
    CertifiedPageSkip.listMax init seedScores ≤ CertifiedPageSkip.listMax init allScores ∧
    s ≤ CertifiedPageSkip.listMax init allScores - tau :=
  CertifiedPageSkip.splitk_seed_monotonicity init tau s seedScores allScores hsub hskip

example (epsW : Int) (xs : List (Int × Int))
    (hcap : CertifiedPageSkip.AllWeightCapped epsW xs) :
    0 ≤ CertifiedPageSkip.weightTotal xs ∧
    CertifiedPageSkip.weightTotal xs ≤ (xs.length : Int) * epsW :=
  CertifiedPageSkip.omitted_mass_cardinality_bound epsW xs hcap

example (epsW vMax : Int) (kept omitted : List (Int × Int))
    (hv : 0 ≤ vMax)
    (hkept_b : CertifiedPageSkip.AllBounded vMax kept)
    (homit_b : CertifiedPageSkip.AllBounded vMax omitted)
    (homit_c : CertifiedPageSkip.AllWeightCapped epsW omitted)
    (hz_pos : 0 < CertifiedPageSkip.weightTotal kept) :
    let nKeep := CertifiedPageSkip.weightedSum kept
    let nSkip := CertifiedPageSkip.weightedSum omitted
    let zKeep := CertifiedPageSkip.weightTotal kept
    let wSkip := CertifiedPageSkip.weightTotal omitted
    CertifiedPageSkip.absInt (nKeep * (zKeep + wSkip) - (nKeep + nSkip) * zKeep)
      ≤ 2 * ((omitted.length : Int) * epsW) * zKeep * vMax :=
  CertifiedPageSkip.omitted_mass_and_output_perturbation_exact epsW vMax kept omitted hv hkept_b homit_b homit_c hz_pos

example (G : Nat) (tau : Int) (blockMax mSeed mTrue : Nat → Int)
    (hseed : ∀ g, g < G → mSeed g ≤ mTrue g)
    (hgate : ∀ g, g < G → blockMax g ≤ mSeed g - tau) :
    ∀ g, g < G → ∀ s, s ≤ blockMax g → s ≤ mTrue g - tau :=
  CertifiedPageSkip.gqa_union_page_skip_sound G tau blockMax mSeed mTrue hseed hgate

example (epsW : Int) (w0 w1 : List (Int × Int))
    (hc0 : CertifiedPageSkip.AllWeightCapped epsW w0)
    (hc1 : CertifiedPageSkip.AllWeightCapped epsW w1) :
    CertifiedPageSkip.AllWeightCapped epsW (w0 ++ w1) ∧
    CertifiedPageSkip.weightTotal (w0 ++ w1) ≤ ((w0.length + w1.length : Nat) : Int) * epsW :=
  CertifiedPageSkip.warp_partition_skip_sound epsW w0 w1 hc0 hc1

example (n : Nat) (a b : Nat → Int) :
    CertifiedPageSkip.dotN n a b * CertifiedPageSkip.dotN n a b
      ≤ CertifiedPageSkip.sqNormN n a * CertifiedPageSkip.sqNormN n b :=
  CertifiedPageSkip.cauchy_schwarz_sq_int n a b

example (d : Nat) (q k c : Nat → Int) (rSq : Int)
    (hr : CertifiedPageSkip.sqNormN d (CertifiedPageSkip.vecSub k c) ≤ rSq) :
    CertifiedPageSkip.dotN d q (CertifiedPageSkip.vecSub k c)
      * CertifiedPageSkip.dotN d q (CertifiedPageSkip.vecSub k c)
      ≤ CertifiedPageSkip.sqNormN d q * rSq :=
  CertifiedPageSkip.page_envelope_cs_sq_sound d q k c rSq hr

example :
    let seedScores : List Int := [20, 18]
    let allScores : List Int := [20, 18, 4, 2, 19]
    let kept : List (Int × Int) := [(1000, 5), (500, -3)]
    let omitted : List (Int × Int) := [(1, 8), (1, -6)]
    CertifiedPageSkip.listMax (-100) seedScores ≤ CertifiedPageSkip.listMax (-100) allScores ∧
    CertifiedPageSkip.absInt
      (CertifiedPageSkip.weightedSum kept * (CertifiedPageSkip.weightTotal kept + CertifiedPageSkip.weightTotal omitted)
       - (CertifiedPageSkip.weightedSum kept + CertifiedPageSkip.weightedSum omitted) * CertifiedPageSkip.weightTotal kept)
      ≤ 2 * ((omitted.length : Int) * 1) * CertifiedPageSkip.weightTotal kept * 10 :=
  CertifiedPageSkip.pageskip_concrete_non_vacuity_witness

/-- info: 'CertifiedPageSkip.splitk_seed_monotonicity' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CertifiedPageSkip.splitk_seed_monotonicity

/-- info: 'CertifiedPageSkip.omitted_mass_cardinality_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CertifiedPageSkip.omitted_mass_cardinality_bound

/-- info: 'CertifiedPageSkip.omitted_mass_and_output_perturbation_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CertifiedPageSkip.omitted_mass_and_output_perturbation_exact

/-- info: 'CertifiedPageSkip.gqa_union_page_skip_sound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CertifiedPageSkip.gqa_union_page_skip_sound

/-- info: 'CertifiedPageSkip.warp_partition_skip_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CertifiedPageSkip.warp_partition_skip_sound

/-- info: 'CertifiedPageSkip.cauchy_schwarz_sq_int' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CertifiedPageSkip.cauchy_schwarz_sq_int

/-- info: 'CertifiedPageSkip.page_envelope_cs_sq_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CertifiedPageSkip.page_envelope_cs_sq_sound

/-- info: 'CertifiedPageSkip.pageskip_concrete_non_vacuity_witness' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CertifiedPageSkip.pageskip_concrete_non_vacuity_witness

end SphereLUT.Challenge
