import CertifiedPageSkipProof

/-!
  Hard-Negative Control 4 (`neg_pageskip_04_drop_page_radius`):
  MUST FAIL (`rc = 1`). Attempts to bound `dotN 2 q k ≤ dotN 2 q c` by dropping the
  `||q|| * R_page` radius slack term in the centroid-ball envelope check.
-/

open CertifiedPageSkip

theorem bad_drop_page_radius :
    let q : Nat → Int := fun i => if i == 0 then 3 else 4
    let c : Nat → Int := fun _ => 0
    let k : Nat → Int := fun i => if i == 0 then 1 else 2
    dotN 2 q k ≤ dotN 2 q c := by
  decide
