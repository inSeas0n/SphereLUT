"""Tests for SphereLUT v2.4 Fused KeyWi + ZipBack + LITHE CPU Stage-0."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from lattice_llm.ezkv_codec import PROFILE_EZLATTICE2_64B, PROFILE_EZLATTICE3_96B  # noqa: E402
from scripts import w70_keywi_zipback_lithe_stage0 as w70  # noqa: E402


def test_bf16_sortable_and_zigzag_bijections_exhaustive_all_65536() -> None:
    """Bijective ordered-uint16 and zigzag transforms invert 100% across all 65,536 patterns."""
    all_u16 = np.arange(65536, dtype=np.uint16)
    rec = w70.ordered_u16_to_bf16_u16(w70.bf16_u16_to_ordered_u16(all_u16))
    assert np.array_equal(rec, all_u16)

    all_i16 = np.arange(-32768, 32768, dtype=np.int16)
    rec_i16 = w70.zigzag_decode_u16(w70.zigzag_encode_i16(all_i16))
    assert np.array_equal(rec_i16, all_i16)


def test_zipback_direct_and_residual_100pct_lossless_and_compressive() -> None:
    """ZipBack direct & residual codecs reconstruct 100% bit-exact BF16 with < 256 B footprint."""
    wl = w70.synthesize_bf16_fused_workload(
        seed=4242,
        n_keys=256,
        n_prefill_q=128,
        n_decode_q=32,
        profile_id=PROFILE_EZLATTICE2_64B,
    )
    zb = w70.evaluate_zipback_roundtrip(wl["k_bf16_u16"], wl["khat_bf16_u16"])
    assert zb["direct_bf16"]["lossless_100pct"] is True
    assert zb["direct_bf16"]["bit_mismatches"] == 0
    assert zb["direct_bf16"]["mean_framed_bytes"] < w70.BF16_KEY_BYTES
    assert zb["direct_bf16"]["compression_ratio_slot"] > 1.30

    assert zb["residual_bf16"]["lossless_100pct"] is True
    assert zb["residual_bf16"]["bit_mismatches"] == 0
    assert zb["residual_bf16"]["mean_framed_bytes"] < w70.BF16_KEY_BYTES
    assert zb["residual_bf16"]["compression_ratio_framed"] > 1.25


def test_lithe_twin_hadamard_orthogonality_and_rope_commutation() -> None:
    """LITHE twin-Hadamard block rotation satisfies T^T T = I and T J = J T across block sizes."""
    for b in (8, 16, 32, 64):
        T = w70.build_twin_hadamard_block_matrix(128, block_size=b)
        inv = w70.verify_twin_hadamard_invariants(T)
        assert inv["orthogonality_l2_err"] < 1e-13
        assert inv["symmetry_fro_err"] < 1e-13
        assert inv["rope_commutation_fro_err"] < 1e-13

    rng = np.random.default_rng(1337)
    q_pref = rng.standard_normal((128, 128))
    D_fast, defect_f, meta_f = w70.extract_lithe_twin_hadamard_basis(
        q_pref, m_dirs=24, block_size=64, mode="fast_select"
    )
    assert D_fast.shape == (128, 24)
    assert defect_f < 1e-12
    assert meta_f["dense_basis_bytes"] == 0

    with pytest.raises(ValueError):
        w70.build_twin_hadamard_block_matrix(128, block_size=48)


def test_fused_hard_negative_mutants_all_caught() -> None:
    """Verify >= 4/4 (6/6) hard-negative mutants across KeyWi, LITHE, & ZipBack are caught."""
    wl = w70.synthesize_bf16_fused_workload(
        seed=8888,
        n_keys=128,
        n_prefill_q=128,
        n_decode_q=32,
        profile_id=PROFILE_EZLATTICE3_96B,
    )
    mut = w70.run_fused_hard_negative_mutants(wl)
    assert mut["all_mutants_caught"] is True
    assert mut["mutants_caught"] == 6
    assert mut["clean_adversarial_raw_violations"] == 0
    assert mut["clean_adversarial_corr_violations"] == 0
    assert mut["m1_drop_rounding_violations"] > 0
    assert mut["m2_drop_orth_residual_violations"] > 0
    assert mut["m3_scale_0p85_violations"] > 0
    assert mut["m4_non_orthonormal_lithe_rejected"] is True
    assert mut["m5_corrupted_zipback_residual_crc_rejected"] is True
    assert mut["m6_truncated_zipback_direct_rejected"] is True


def test_fused_stage0_over_100k_pairs_zero_violations_and_lf_receipt(tmp_path: Path) -> None:
    """Full W70 pipeline verifies >= 100,000 (q,k) pairs, 0 violations, lossless ZipBack, & LF JSON."""
    out_path = tmp_path / "w70_keywi_zipback_lithe_receipt.json"
    receipt = w70.run_stage0(out_path)
    assert receipt["schema_version"] == "w70.keywi_zipback_lithe.stage0.v1"
    assert receipt["cuda_available"] is False
    assert receipt["total_unique_qk_pairs_verified"] >= 100_000
    assert receipt["total_soundness_violations"] == 0
    assert receipt["zipback_100pct_lossless_all_regimes"] is True
    assert receipt["hard_negative_mutants"]["all_mutants_caught"] is True
    assert receipt["hard_negative_mutants"]["mutants_caught"] >= 4
    assert receipt["promotion_verdict"] == "PROMOTE"

    raw = out_path.read_bytes()
    assert b"\r\n" not in raw
    loaded = json.loads(raw.decode("utf-8"))
    assert loaded["total_unique_qk_pairs_verified"] >= 100_000
    assert loaded["total_soundness_violations"] == 0
