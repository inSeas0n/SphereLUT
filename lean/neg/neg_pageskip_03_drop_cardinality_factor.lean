import CertifiedPageSkipProof

/-!
  Hard-Negative Control 3 (`neg_pageskip_03_drop_cardinality_factor`):
  MUST FAIL (`rc = 1`). Attempts to drop the `omitted.length` cardinality factor from
  the omitted softmax mass bound (`weightTotal omitted ≤ epsW` is FALSE for `N_skip = 2`!).
-/

open CertifiedPageSkip

theorem bad_drop_cardinality_factor :
    weightTotal [(1, 8), (1, -6)] ≤ 1 := by
  decide
