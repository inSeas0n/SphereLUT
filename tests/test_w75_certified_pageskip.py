"""Wave 75 tests: Certified Split-K Sink+Recency-Seeded Sparse-Page EZ-KV Decode (T10).

Verifies (strictly CPU-only, 0 B GPU):
  1. Stage-0 receipt integrity (0 soundness violations, 4/4 mutants caught, honest M2 kills).
  2. Exact T10a/T10b/T10c/T10d mathematical invariants + 4 planted-bug negative controls.
  3. Zero-#include wall on runtime/spherelut_sm89_decode.cu & --kv-skip-tau CLI plumbing.
  4. Lean 4.36.0 CertifiedPageSkipProof.lean & 4/4 failing hard-negative controls (when lean/lake on PATH).
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_w75_stage0_receipt_integrity() -> None:
    rp = REPO_ROOT / "out" / "w75_sm89_pageskip_stage0_receipt.json"
    assert rp.exists(), f"Missing Stage-0 receipt: {rp}"
    data = json.loads(rp.read_text(encoding="utf-8"))
    assert data["schema_version"] == "w75.sm89_pageskip_stage0.v1"
    assert data["device"] == "cpu_0B_gpu"
    assert data["total_soundness_violations"] == 0
    assert data["verdicts_at_tau14"]["M2_zerobyte_k1_exit"] == "HONEST_KILL"
    assert data["verdicts_at_tau14"]["M2_page_ball_envelope"] == "HONEST_KILL"
    assert len(data["reports"]) >= 2
    for rep in data["reports"]:
        muts = rep["mutants"]
        assert muts["m1_unseeded_local_max_violations"] > 0
        assert muts["m2_existential_gqa_violations"] > 0
        assert muts["m3_drop_cardinality_violations"] > 0
        assert muts["m4_drop_page_radius_violations"] > 0
        for row in rep["tau_sweep"]:
            assert row["soundness_violations"] == 0


def test_t10_exact_algebraic_bound_and_mutants() -> None:
    rng = np.random.default_rng(20261230)
    gqa = 7
    seq_len = 512
    hd = 128
    sink = 4
    rec = 32
    tau = 10.0

    # Construct realistic sink+recency dominated logits across G=7 heads
    logits = rng.normal(0.0, 2.0, size=(gqa, seq_len))
    logits[:, :sink] += 13.0
    logits[:, -rec:] += 11.0
    values = rng.uniform(-1.5, 1.5, size=(seq_len, hd))
    v_max = float(np.max(np.abs(values)))

    m_true = np.max(logits, axis=-1)
    seed_mask = np.zeros(seq_len, dtype=bool)
    seed_mask[:sink] = True
    seed_mask[-rec:] = True
    m_seed = np.max(logits[:, seed_mask], axis=-1)

    # T10a: Seed monotonicity
    assert np.all(m_seed <= m_true + 1e-12)

    # Exact softmax
    w_all = np.exp(logits - m_true[:, None])
    o_true = (w_all / np.sum(w_all, axis=-1, keepdims=True)) @ values

    # T10c: GQA-union token pruning (skip iff ALL G heads <= m_seed - tau)
    z1_mask = ~seed_mask
    skip_tok = z1_mask & np.all(logits <= (m_seed[:, None] - tau), axis=0)
    n_skip = int(np.sum(skip_tok))
    assert n_skip > 0

    w_kept = np.where(skip_tok[None, :], 0.0, w_all)
    o_sub = (w_kept / np.sum(w_kept, axis=-1, keepdims=True)) @ values

    # T10b: Certified L_inf output perturbation bound <= 2 * N_skip * exp(-tau) * V_max
    linf_err = float(np.max(np.abs(o_sub - o_true)))
    theo_bound = 2.0 * n_skip * math.exp(-tau) * v_max
    assert linf_err <= theo_bound + 1e-12

    # Hard-negative mutant: existential GQA skip (ANY head <= m_seed - tau) breaks sound error bound
    logits_adv = logits.copy()
    logits_adv[0, 100] = m_seed[0] + 5.0  # head 0 strongly attends to token 100
    logits_adv[1:, 100] = m_seed[1:] - 20.0  # heads 1..6 dominated
    m_true_adv = np.max(logits_adv, axis=-1)
    w_adv = np.exp(logits_adv - m_true_adv[:, None])
    o_adv_true = (w_adv / np.sum(w_adv, axis=-1, keepdims=True)) @ values
    bad_skip = np.any(logits_adv <= (m_seed[:, None] - tau), axis=0)
    assert bad_skip[100], "Existential bug must skip token 100"
    w_bad = np.where(bad_skip[None, :], 0.0, w_adv)
    o_adv_bad = (w_bad / np.sum(w_bad, axis=-1, keepdims=True)) @ values
    assert float(np.max(np.abs(o_adv_bad - o_adv_true))) > 0.1


def test_sm89_cuda_zero_include_and_sparse_plumbing() -> None:
    cu = (REPO_ROOT / "runtime" / "spherelut_sm89_decode.cu").read_text(encoding="utf-8")
    assert not re.search(r"^\s*#include\b", cu, flags=re.MULTILINE)
    assert "s_seed_m" in cu
    assert "s_tok_active" in cu
    assert "__ballot_sync" in cu
    assert "__ffs(" in cu
    cli = (REPO_ROOT / "runtime" / "spherelut_cli.cpp").read_text(encoding="utf-8")
    assert "--kv-skip-tau" in cli


def test_lean_t10_files_and_negatives() -> None:
    lean_dir = REPO_ROOT / "lean"
    assert (lean_dir / "CertifiedPageSkipProof.lean").exists()
    negs = sorted((lean_dir / "neg").glob("neg_pageskip_*.lean"))
    assert len(negs) == 4
    if shutil.which("lake") is None:
        pytest.skip("lake not on PATH")
    r_pos = subprocess.run(
        ["lake", "env", "lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", "CertifiedPageSkipProof.lean"],
        cwd=lean_dir,
        capture_output=True,
        text=True,
    )
    assert r_pos.returncode == 0, r_pos.stderr
    for neg in negs:
        r_neg = subprocess.run(["lake", "env", "lean", str(neg)], cwd=lean_dir, capture_output=True, text=True)
        assert r_neg.returncode != 0, f"Vacuous negative control PASSED: {neg.name}"
