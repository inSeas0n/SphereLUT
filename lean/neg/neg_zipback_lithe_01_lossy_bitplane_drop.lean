/-
  Negative Control 1 (`rc = 1` required): Falsely claims dropping the low-byte bit-plane
  (`(zipbackHiPlane x <<< 8) = x`) is lossless on `UInt16`.
  Concrete counterexample: `x = 0x3C5A` -> `(0x3C5A >>> 8) <<< 8 = 0x3C00 ≠ 0x3C5A`.
-/
import ZipBackLitheProof

open ZipBackLithe

theorem neg_zipback_lithe_01_lossy_bitplane_drop :
    let x : UInt16 := 0x3C5A
    (zipbackHiPlane x <<< 8) = x := by
  decide
