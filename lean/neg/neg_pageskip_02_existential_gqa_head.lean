import CertifiedPageSkipProof

/-!
  Hard-Negative Control 2 (`neg_pageskip_02_existential_gqa_head`):
  MUST FAIL (`rc = 1`). Attempts to claim that skipping a shared KV page when only
  ONE head (`g = 0`) is dominated implies ALL heads (`g < 2`) are dominated.
-/

open CertifiedPageSkip

theorem bad_existential_gqa_skip :
    ∀ (blockMax mSeed : Nat → Int),
      (∃ g, g < 2 ∧ blockMax g ≤ mSeed g - 14) →
      (∀ g, g < 2 → blockMax g ≤ mSeed g - 14) := by
  intro blockMax mSeed ⟨g, hg, hle⟩ g' hg'
  omega
