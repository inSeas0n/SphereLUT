"""Verification gate for SphereLUT ARMv9.3 SVE2 + SME2 K(4) kernels & Lean 4.36.0 proofs."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = ROOT / "lean"
RECEIPT = ROOT / "results" / "spherelut_arm_sve2_sme2_tensor_g6.json"


def _find_lean() -> str | None:
    found = shutil.which("lean")
    if found:
        return found
    elan_lean = Path.home() / ".elan" / "bin" / ("lean.exe" if os.name == "nt" else "lean")
    return str(elan_lean) if elan_lean.is_file() else None


def test_armv9_spherelut_sme2_lean_positive_and_hard_negative() -> None:
    lean_exe = _find_lean()
    assert lean_exe is not None, "lean executable not found"

    pos = subprocess.run(
        [lean_exe, "-D", "warningAsError=true", "-D", "warn.sorry=true", "Armv9SphereLutSme2Proof.lean"],
        cwd=LEAN_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=120,
    )
    assert pos.returncode == 0, f"Positive Lean proof failed:\n{pos.stdout}\n{pos.stderr}"
    assert "sorryAx" not in pos.stdout
    assert "dual_packed_k4_bmopa32_exact" in pos.stdout

    neg = subprocess.run(
        [lean_exe, "-D", "warningAsError=true", "-D", "warn.sorry=true", "neg/neg_armv9_bmopa_wrong_bias.lean"],
        cwd=LEAN_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=60,
    )
    assert neg.returncode != 0, "Hard-negative neg_armv9_bmopa_wrong_bias.lean MUST fail Lean elaboration"


def test_armv9_spherelut_sme2_live_tensor_g6_receipt() -> None:
    assert RECEIPT.is_file(), f"Missing live Tensor G6 receipt: {RECEIPT}"
    data = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert data["ok"] is True
    assert data["cross_arch_parity"]["lut16_100k_exact"] is True
    assert data["cross_arch_parity"]["k4_bmopa_2048d_exact"] is True
    assert data["cross_arch_parity"]["k4_bmopa_16x64_2048d_exact"] is True
    assert data["cross_arch_parity"]["int8_smopa_512d_exact"] is True
    assert data["cross_arch_parity"]["int8_smopa_16x64_512d_exact"] is True

    arm = data["fold_tensor_g6"]
    assert arm["arch"] == "aarch64"
    assert arm["online_cores"] >= 4
    assert arm["sme2_cores_verified"] >= 1
    assert arm["sme2_bmopa_active"] is True
    assert arm["sme2_smopa_active"] is True
    assert arm["lut16_mismatches"] == 0
    assert arm["k4_bmopa_mismatches"] == 0
    assert arm["k4_bmopa_16x64_mismatches"] == 0
    assert arm["int8_smopa_mismatches"] == 0
    assert arm["int8_smopa_16x64_mismatches"] == 0
    assert arm["multicore_mismatches"] == 0
    assert arm["k4_bmopa_speedup_vs_scalar"] >= 5.0
    assert arm["k4_bmopa_16x64_speedup_vs_scalar"] >= 5.0
    assert arm["int8_smopa_speedup_vs_scalar"] >= 5.0
    assert arm["int8_smopa_16x64_speedup_vs_scalar"] >= 5.0
    assert arm["multicore_lut16_sve2_mvps"]["tmax"] > arm["multicore_lut16_sve2_mvps"]["t1"]
    het = arm["heterogeneous_fused_pipeline"]
    assert het["prime_sme2_threads"] == 1
    assert het["worker_sve2_threads"] == 6
    assert het["mismatches"] == 0
    assert het["concurrent_k4_bmopa_16x64_gops"] >= 5000.0
    assert het["concurrent_int8_smopa_16x64_gops"] >= 1000.0
    assert het["concurrent_k4_workers_lut16_mvps"] >= 1000.0
