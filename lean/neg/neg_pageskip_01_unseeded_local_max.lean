import CertifiedPageSkipProof

/-!
  Hard-Negative Control 1 (`neg_pageskip_01_unseeded_local_max`):
  MUST FAIL (`rc = 1`). Attempts to prove that an unseeded Split-K CTA's local max
  (`m_local = 4` on `[4, 2]`) bounds a token (`s = 19`) in another split, or that
  pruning `s ≤ m_local - tau` implies `s ≤ m_true - tau` when `m_local` is NOT bounded
  by `m_true` in the wrong direction (`m_true ≤ m_local` is FALSE!).
-/

open CertifiedPageSkip

theorem bad_unseeded_local_max_dominates_global :
    listMax (-100) [20, 18, 4, 2] ≤ listMax (-100) [4, 2] := by
  decide
