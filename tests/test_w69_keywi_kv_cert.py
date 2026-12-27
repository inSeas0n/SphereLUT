"""Tests for SphereLUT v2.4 KeyWi (arXiv:2612.31856) CPU Reference Stage-0."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from lattice_llm.ezkv_codec import PROFILE_EZLATTICE2_64B, PROFILE_EZLATTICE3_96B  # noqa: E402
from scripts.w69_keywi_kv_cert_stage0 import (  # noqa: E402
    audit_soundness,
    build_keywi_index,
    ceil_fp16_np,
    compute_certified_bounds,
    encode_ue5m3_ceil_np,
    evaluate_regime,
    extract_prefill_directions,
    run_hard_negative_mutants,
    run_stage0,
    synthesize_anisotropic_ezkv_workload,
)


def test_ceiling_codecs_never_underbound() -> None:
    """Ceiling FP16 and ceiling UE5M3 must satisfy `decoded >= input` bit-for-bit."""
    rng = np.random.default_rng(12345)
    vals = np.concatenate(
        [
            np.array([0.0, 1e-7, 1e-4, 0.1234567, 1.0, 3.14159265, 99.99]),
            rng.exponential(scale=2.5, size=2048),
        ]
    )
    h = ceil_fp16_np(vals)
    assert np.all(h.astype(np.float64) >= vals)

    code, dec = encode_ue5m3_ceil_np(vals)
    assert code.dtype == np.uint8
    assert np.all(dec >= vals)


def test_prefill_direction_decomposition_exact_orthogonality() -> None:
    """Verify `k_err = D c + r_orth` with `D^T D = I_m` and `D^T r_orth ~ 0`."""
    rng = np.random.default_rng(42)
    q_pref = rng.standard_normal((128, 128))
    for rope_closed in (False, True):
        D, defect = extract_prefill_directions(q_pref, m_dirs=16, rope_closed=rope_closed)
        assert D.shape == (128, 16)
        assert defect < 1e-12

        e = rng.standard_normal((64, 128))
        c = e @ D
        r_orth = e - c @ D.T
        assert float(np.max(np.abs(r_orth @ D))) < 1e-12
        assert float(np.max(np.abs((c @ D.T + r_orth) - e))) < 1e-12


def test_zero_soundness_violations_across_over_10000_pairs_and_profiles() -> None:
    """Verify 0 soundness violations on >= 16,384 (q, k) pairs for both EZ2 and EZ3 profiles."""
    for prof_id, seed in ((PROFILE_EZLATTICE2_64B, 101), (PROFILE_EZLATTICE3_96B, 202)):
        wl = synthesize_anisotropic_ezkv_workload(
            seed=seed,
            n_keys=256,
            n_prefill_q=256,
            n_decode_q=64,
            profile_id=prof_id,
            decode_pos_offset=1024,
            shift_mix=0.10,
        )
        res = evaluate_regime(f"test_p{prof_id}", wl, m_dirs=16, coeff_bits=4)
        assert res["total_qk_pairs"] == 16384
        assert res["soundness"]["total_violations"] == 0
        assert res["soundness"]["keywi_raw"]["sound"] is True
        assert res["soundness"]["keywi_corrected"]["sound"] is True
        assert res["soundness"]["baseline_cs"]["sound"] is True
        assert res["soundness"]["baseline_band_cs"]["sound"] is True


def test_keywi_strictly_tighter_than_baselines_under_prefill_shift() -> None:
    """Verify KeyWi achieves >= 15 pp certified read-skip lift over Cauchy-Schwarz & EZ band-CS."""
    wl = synthesize_anisotropic_ezkv_workload(
        seed=20261228,
        n_keys=256,
        n_prefill_q=256,
        n_decode_q=64,
        profile_id=PROFILE_EZLATTICE2_64B,
        decode_pos_offset=2048,
        shift_mix=0.10,
    )
    res_std = evaluate_regime("shifted_ez2_std", wl, m_dirs=16, rope_closed=False, primary_tau=0.45)
    res_rc = evaluate_regime("shifted_ez2_rc", wl, m_dirs=24, rope_closed=True, primary_tau=0.45)
    assert res_std["soundness"]["total_violations"] == 0
    assert res_rc["soundness"]["total_violations"] == 0

    for res in (res_std, res_rc):
        p = res["primary_tau_summary"]
        assert p["lift_pp_raw_vs_cs"] >= 15.0
        assert p["lift_pp_raw_vs_band_cs"] >= 15.0
        assert p["lift_pp_corr_vs_cs"] >= 15.0
        assert p["lift_pp_corr_vs_band_cs"] >= 15.0
        assert p["net_dram_bytes_per_key_keywi_corr"] < p["net_dram_bytes_per_key_band_cs"]

    # RoPE-phase-closed basis strictly improves shifted-query subspace capture & skip rate
    assert res_rc["mean_query_subspace_energy_frac"] > res_std["mean_query_subspace_energy_frac"]
    assert (
        res_rc["primary_tau_summary"]["skip_rate_keywi_corrected"]
        > res_std["primary_tau_summary"]["skip_rate_keywi_corrected"]
    )


def test_hard_negative_corrupted_bound_mutants_caught() -> None:
    """Verify all 4 corrupted-bound mutants are caught while clean adversarial queries have 0 violations."""
    wl = synthesize_anisotropic_ezkv_workload(
        seed=777,
        n_keys=128,
        n_prefill_q=128,
        n_decode_q=32,
        profile_id=PROFILE_EZLATTICE2_64B,
        decode_pos_offset=512,
        shift_mix=0.15,
    )
    mut = run_hard_negative_mutants(wl, m_dirs=16, coeff_bits=4)
    assert mut["all_mutants_caught"] is True
    assert mut["clean_adversarial_raw_violations"] == 0
    assert mut["clean_adversarial_corr_violations"] == 0
    assert mut["mutant_drop_rounding_violations"] > 0
    assert mut["mutant_drop_orth_residual_violations"] > 0
    assert mut["mutant_scale_0p85_violations"] > 0
    assert mut["mutant_mismatched_basis_violations"] > 0


def test_exact_edge_cases_and_invalid_inputs() -> None:
    """Zero quantization error yields zero bound; invalid dimensions fail closed."""
    rng = np.random.default_rng(11)
    k = rng.standard_normal((16, 128))
    q = rng.standard_normal((8, 128))
    perm = np.arange(128, dtype=np.int64)
    idx = build_keywi_index(
        k, k, q, profile_id=PROFILE_EZLATTICE2_64B, dim_perm=perm, m_dirs=8, coeff_bits=4
    )
    bounds = compute_certified_bounds(q, idx, logit_scale=1.0 / math.sqrt(128.0))
    assert float(np.max(bounds["keywi_corrected"])) < 1e-10
    assert audit_soundness(np.zeros((8, 16)), bounds["keywi_corrected"])["violations"] == 0

    with pytest.raises(ValueError):
        extract_prefill_directions(q, m_dirs=256)
    with pytest.raises(ValueError):
        build_keywi_index(k, k, q, profile_id=99, dim_perm=perm)


def test_stage0_receipt_generation_and_promotion_verdict(tmp_path: Path) -> None:
    """Run full Stage-0 CPU reference pipeline and verify deterministic JSON receipt."""
    out_path = tmp_path / "w69_keywi_stage0_receipt.json"
    receipt = run_stage0(out_path)
    assert receipt["promotion_verdict"] == "PROMOTE"
    assert out_path.is_file()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "w69.keywi_kv_cert.stage0.v1"
    assert loaded["cuda_available"] is False
    assert loaded["total_qk_pairs_verified"] >= 10_000
    assert loaded["total_soundness_violations"] == 0
    assert loaded["hard_negative_mutants"]["all_mutants_caught"] is True
    assert loaded["promotion_verdict"] == "PROMOTE"
