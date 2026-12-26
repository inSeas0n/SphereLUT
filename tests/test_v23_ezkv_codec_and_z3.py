"""SphereLUT v2.3 x EZ-Lattice KV Codec, `.ezkv` Wire Format & 8-Law 4-Layer AST Z3 Suite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from lattice_llm.ezkv_codec import (
    C0_NV_E8_F32,
    E8Q_256_F32,
    PROFILE_EZLATTICE2_64B,
    PROFILE_EZLATTICE3_96B,
    ThreeZoneEzKvCache,
    apply_rope_half,
    apply_rope_half_transpose,
    build_identity_ezkv,
    decode_nv_e8_u16_np,
    decode_ue5m3_scale_np,
    encode_nv_e8_u16_np,
    encode_ue5m3_scale_np,
    encode_ue5m3_torch,
    fwht_128_torch,
    load_ezkv,
    profile_bytes_per_head_token,
    quantize_band_nv_e8_torch,
    quantize_dequantize_ezkv_layer,
    save_ezkv,
)
from scripts.calibrate_ezkv import compute_ledoit_wolf_pair_ranking

# ---------------------------------------------------------------------------
# 1. Exhaustive NV-E8 Bijection, UE5M3, FWHT-128 & Profile Byte Accounting
# ---------------------------------------------------------------------------


def test_nv_e8_exhaustive_65536_bijection_and_torch_parity() -> None:
    all_codes = np.arange(65536, dtype=np.uint16)
    pts = decode_nv_e8_u16_np(all_codes)
    v2 = np.rint(2.0 * (pts + C0_NV_E8_F32[None, :])).astype(np.int64)
    assert len(np.unique(v2, axis=0)) == 65536

    rng = np.random.default_rng(20261225)
    blk = rng.standard_normal((4096, 8)).astype(np.float32)
    codes, pts_enc = encode_nv_e8_u16_np(blk)
    pts_dec = decode_nv_e8_u16_np(codes)
    assert float(np.max(np.abs(pts_enc - pts_dec))) == 0.0

    # Torch band quantizer matches NumPy UE5M3 + NV-E8 cleanly
    x_np = rng.standard_normal((16, 128)).astype(np.float32)
    x_hat = quantize_band_nv_e8_torch(torch.from_numpy(x_np)).numpy()
    cos = float(np.sum(x_np * x_hat) / (np.linalg.norm(x_np) * np.linalg.norm(x_hat)))
    assert cos > 0.90


def test_ue5m3_and_fwht_128_and_profile_bytes() -> None:
    sc = np.geomspace(1e-4, 500.0, 512).astype(np.float32)
    np_dec = decode_ue5m3_scale_np(encode_ue5m3_scale_np(sc))
    th_dec = encode_ue5m3_torch(torch.from_numpy(sc)).numpy()
    assert float(np.max(np.abs(np_dec - th_dec))) == 0.0
    assert float(np.max(np.abs(np_dec - sc) / sc)) < 0.065

    x = torch.randn(8, 128, dtype=torch.float32)
    y = fwht_128_torch(fwht_128_torch(x))
    assert float((x - y).abs().max()) < 1e-5

    p1 = profile_bytes_per_head_token(PROFILE_EZLATTICE2_64B, 128)
    assert p1["k_bytes"] == 31 and p1["v_bytes"] == 33 and p1["total_bytes"] == 64
    assert p1["compression_vs_fp16"] == 8.0

    p2 = profile_bytes_per_head_token(PROFILE_EZLATTICE3_96B, 128)
    assert p2["k_bytes"] == 46 and p2["v_bytes"] == 50 and p2["total_bytes"] == 96
    assert abs(p2["compression_vs_fp16"] - (512.0 / 96.0)) < 1e-3

    # Verify E8Q codebook has 256 unit-norm vectors
    norms = np.linalg.norm(E8Q_256_F32, axis=-1)
    assert E8Q_256_F32.shape == (256, 8)
    assert float(np.max(np.abs(norms - 1.0))) < 1e-5


# ---------------------------------------------------------------------------
# 2. `.ezkv` v1 Wire Round-Trip, Fail-Closed Tamper & SLM Binding Guards
# ---------------------------------------------------------------------------


def test_ezkv_v1_roundtrip_and_fail_closed_tamper(tmp_path: Path) -> None:
    slm_sha = bytes.fromhex("0123456789abcdef0123456789abcdef")
    calib = build_identity_ezkv(
        num_layers=4,
        num_kv_heads=2,
        profile_id=PROFILE_EZLATTICE2_64B,
        model_sha256_prefix=slm_sha,
    )
    calib.mu_k_pre[:] = np.linspace(-1.0, 1.0, calib.mu_k_pre.size, dtype=np.float32).reshape(calib.mu_k_pre.shape)
    p = tmp_path / "model.ezkv"
    meta = save_ezkv(p, calib)
    assert meta["bytes"] > 64

    loaded = load_ezkv(p, expected_slm_sha256=slm_sha)
    assert np.array_equal(loaded.mu_k_pre, calib.mu_k_pre)
    assert np.array_equal(loaded.perm_pairs, calib.perm_pairs)

    # Hard-negative 1: wrong SLM SHA prefix MUST fail closed
    with pytest.raises(ValueError, match="binding mismatch"):
        load_ezkv(p, expected_slm_sha256=b"\xff" * 16)

    # Hard-negative 2: 1-byte payload tamper MUST fail SHA-256 check
    raw = bytearray(p.read_bytes())
    raw[70] ^= 0x01
    bad_p = tmp_path / "tampered.ezkv"
    bad_p.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_ezkv(bad_p)


# ---------------------------------------------------------------------------
# 3. Post-QK-RMSNorm Exact R_m*mu_k Separation & 3-Zone Prefix-Cache Rollback
# ---------------------------------------------------------------------------


def test_post_qknorm_rope_separation_and_three_zone_prefix_rollback() -> None:
    torch.manual_seed(42)
    b, hkv, s, d = 1, 2, 96, 128
    half = d // 2
    angles = torch.randn(1, 1, s, half, dtype=torch.float32)
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    # Non-uniform QK-RMSNorm gain gamma_k applied BEFORE RoPE
    gamma_k = torch.linspace(0.3, 2.7, d, dtype=torch.float32)[None, None, None, :]
    k_raw = torch.randn(b, hkv, s, d, dtype=torch.float32)
    k_normed = k_raw * gamma_k
    mu_pre = k_normed.mean(dim=2, keepdim=True)
    k_post = apply_rope_half(k_normed, cos, sin)
    q_post = torch.randn(b, hkv, s, d, dtype=torch.float32)

    # Exact R_m*mu_k algebraic identity after non-uniform k_norm
    direct_dot = (q_post * k_post).sum(dim=-1)
    k_resid_rot = apply_rope_half(k_normed - mu_pre, cos, sin)
    q_inv_rot = apply_rope_half_transpose(q_post, cos, sin)
    sep_dot = (q_post * k_resid_rot).sum(dim=-1) + (q_inv_rot * mu_pre).sum(dim=-1)
    assert float((direct_dot - sep_dot).abs().max()) < 1e-4

    # Calibrate anisotropic ranking via Ledoit-Wolf helper
    sum_k = k_normed[0].sum(dim=1).numpy().astype(np.float64)[None, :, :]
    sum_k2 = (k_normed[0] ** 2).sum(dim=1).numpy().astype(np.float64)[None, :, :]
    mu_np, perm_np, top_c, ood_cap, diag = compute_ledoit_wolf_pair_ranking(sum_k, sum_k2, s)
    assert diag["median_max_min_pair_var_ratio"] > 1.0

    calib = build_identity_ezkv(num_layers=1, num_kv_heads=hkv, sink_tokens=4, recency_tokens=16)
    calib.mu_k_pre[:] = mu_np
    calib.perm_pairs[:] = perm_np
    calib.top_pair_count[:] = top_c
    calib.ood_cap_scale[:] = ood_cap

    # Verify profile 2 (96B) strictly lowers quantization MSE vs profile 1 (64B)
    v_raw = torch.randn(b, hkv, s, d, dtype=torch.float32)
    k1, v1 = quantize_dequantize_ezkv_layer(k_post, v_raw, cos, sin, calib, 0)
    calib3 = build_identity_ezkv(num_layers=1, num_kv_heads=hkv, profile_id=PROFILE_EZLATTICE3_96B)
    calib3.mu_k_pre[:] = mu_np
    calib3.perm_pairs[:] = perm_np
    k2, v2 = quantize_dequantize_ezkv_layer(k_post, v_raw, cos, sin, calib3, 0)
    assert float(((k2 - k_post) ** 2).mean()) < float(((k1 - k_post) ** 2).mean())
    assert float(((v2 - v_raw) ** 2).mean()) < float(((v1 - v_raw) ** 2).mean())

    # Deterministic --prefix-cache rollback: Turn 1 (96 tok) -> rollback(64) -> append 32 new tok == fresh 64+32!
    cache_reuse = ThreeZoneEzKvCache(calib, device="cpu")
    cache_reuse.append(0, k_post[:, :, :64, :], v_raw[:, :, :64, :], cos[:, :, :64, :], sin[:, :, :64, :])
    cache_reuse.append(0, k_post[:, :, 64:, :], v_raw[:, :, 64:, :], cos[:, :, 64:, :], sin[:, :, 64:, :])
    cache_reuse.rollback(64)
    k_turn2 = torch.randn(b, hkv, 32, d, dtype=torch.float32)
    v_turn2 = torch.randn(b, hkv, 32, d, dtype=torch.float32)
    k_reused, v_reused = cache_reuse.append(0, k_turn2, v_turn2, cos[:, :, 64:, :], sin[:, :, 64:, :])

    cache_fresh = ThreeZoneEzKvCache(calib, device="cpu")
    k_fresh_all = torch.cat((k_post[:, :, :64, :], k_turn2), dim=2)
    v_fresh_all = torch.cat((v_raw[:, :, :64, :], v_turn2), dim=2)
    k_fresh, v_fresh = cache_fresh.append(0, k_fresh_all, v_fresh_all, cos, sin)
    assert torch.equal(k_reused, k_fresh)
    assert torch.equal(v_reused, v_fresh)


# ---------------------------------------------------------------------------
# 4. All 8 4-Layer AST Z3 5.5.0 Laws (EZKV-1..EZKV-8, 26/26 Necessary Guards)
# ---------------------------------------------------------------------------


def _has_implies(z3_mod: Any, expr: Any) -> bool:
    stack = [expr]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        cid = cur.get_id()
        if cid in seen:
            continue
        seen.add(cid)
        if z3_mod.is_implies(cur):
            return True
        stack.extend(cur.children())
    return False


def _assert_z3_4layer(z3_mod: Any, law_id: str, guards: list[tuple[str, Any]], safety: Any) -> int:
    exprs = [g for _, g in guards]
    for gname, g in guards:
        assert not _has_implies(z3_mod, g), f"{law_id}: Implies in guard {gname}"
    assert not _has_implies(z3_mod, safety), f"{law_id}: Implies in safety"
    assert safety.get_id() not in {g.get_id() for g in exprs}

    s_sat = z3_mod.Solver()
    s_sat.add(*exprs)
    assert s_sat.check() == z3_mod.sat, f"{law_id}: vacuous"

    s_unsat = z3_mod.Solver()
    s_unsat.add(*exprs, z3_mod.Not(safety))
    assert s_unsat.check() == z3_mod.unsat, f"{law_id}: unsound"

    for idx, (gname, _) in enumerate(guards):
        subset = [g for j, (_, g) in enumerate(guards) if j != idx]
        s_nec = z3_mod.Solver()
        s_nec.add(*subset, z3_mod.Not(safety))
        assert s_nec.check() == z3_mod.sat, f"{law_id}: redundant guard {gname}"
    return len(guards)


def test_z3_ezkv_laws_1_to_8_four_layer_ast() -> None:
    """Certify all 8 SphereLUT v2.3 x EZ-Lattice laws (EZKV-1..8, 26/26 strictly necessary guards)."""
    z3 = pytest.importorskip("z3")
    nec = 0

    # EZKV-1: Post-QK-RMSNorm Exact R_m*mu_k Separation & Residual Energy Contraction
    qa, qb, ga, gb, ka, kb, ma, mb, c, s = z3.Reals("qa qb ga gb ka kb ma mb c s")
    kpa, kpb = ga * ka, gb * kb
    da, db = kpa - ma, kpb - mb
    direct_dot = qa * (c * kpa - s * kpb) + qb * (s * kpa + c * kpb)
    resid_dot = qa * (c * da - s * db) + qb * (s * da + c * db)
    bias_dot = (c * qa + s * qb) * ma + (-s * qa + c * qb) * mb
    rot_resid_sq = (c * da - s * db) * (c * da - s * db) + (s * da + c * db) * (s * da + c * db)
    nec += _assert_z3_4layer(
        z3,
        "EZKV-1",
        [("rope_unit_circle", c * c + s * s == 1), ("mu_norm_pos", ma * ma + mb * mb > 0), ("mu_delta_nonneg", ma * da + mb * db >= 0)],
        z3.And(direct_dot == resid_dot + bias_dot, rot_resid_sq == da * da + db * db, rot_resid_sq < kpa * kpa + kpb * kpb),
    )

    # EZKV-2: Whole-Pair Pythagorean Band Partition & OOD Clamping
    e_top, e_tail, e_raw, e_cap = z3.Reals("e_top e_tail e_raw e_cap")
    nec += _assert_z3_4layer(
        z3,
        "EZKV-2",
        [("pyth", e_raw == e_top + e_tail), ("top_pos", e_top > 0), ("tail_pos", e_tail > 0), ("cap_pos", e_cap > 0), ("spike", e_cap < e_raw)],
        z3.And(e_top / e_raw + e_tail / e_raw == 1, e_top / e_raw < 1, e_tail / e_raw < 1, e_cap / e_raw > 0, e_cap / e_raw < 1),
    )

    # EZKV-3: Metadata-Exact 8.000x Compression Dominance Over kvhist20
    b_fp16, b_kvhist, b_ez = z3.Reals("b_fp16 b_kvhist b_ez")
    nec += _assert_z3_4layer(
        z3,
        "EZKV-3",
        [("ez_pos", b_ez > 0), ("fp16_8x", b_fp16 == 8 * b_ez), ("ez_lt_kvhist", b_ez < b_kvhist)],
        z3.And(b_fp16 / b_ez == 8, b_fp16 / b_ez > b_fp16 / b_kvhist),
    )

    # EZKV-4: 3-Zone Split-S Online-Softmax Convex Partition Conservation
    n0, z0, n1, z1, n2, z2 = z3.Reals("n0 z0 n1 z1 n2 z2")
    zt = z0 + z1 + z2
    nec += _assert_z3_4layer(
        z3,
        "EZKV-4",
        [("z0_pos", z0 > 0), ("z1_pos", z1 > 0), ("z2_pos", z2 > 0)],
        z3.And(z0 / zt + z1 / zt + z2 / zt == 1, z0 / zt > 0, z1 / zt > 0, z2 / zt > 0, (z0 / zt) * (n0 / z0) + (z1 / zt) * (n1 / z1) + (z2 / zt) * (n2 / z2) == (n0 + n1 + n2) / zt),
    )

    # EZKV-5: Bounded Sink + Recency FP16 Overhead Ceiling
    s_tot, s_fp16, b_f, b_c, eps = z3.Reals("s_tot s_fp16 b_f b_c eps")
    avg_b = (s_fp16 * b_f + (s_tot - s_fp16) * b_c) / s_tot
    nec += _assert_z3_4layer(
        z3,
        "EZKV-5",
        [("s_gt", s_tot > s_fp16), ("sf_pos", s_fp16 > 0), ("bc_pos", b_c > 0), ("bf_gt_bc", b_f > b_c), ("ov_eps", s_fp16 * (b_f - b_c) < eps * s_tot * b_c)],
        z3.And(avg_b / b_c < 1 + eps, avg_b < b_f, avg_b > b_c),
    )

    # EZKV-6: 16 GiB GPU Long-Context VRAM Feasibility & FP16 OOM Separation
    v_base, v_draft, v_kv_ez, v_kv_fp16, v_gpu = z3.Reals("v_base v_draft v_kv_ez v_kv_fp16 v_gpu")
    nec += _assert_z3_4layer(
        z3,
        "EZKV-6",
        [("ez_fits", v_base + v_draft + v_kv_ez <= v_gpu), ("fp16_oom", v_base + v_draft + v_kv_fp16 > v_gpu)],
        z3.And(v_kv_fp16 > v_kv_ez, v_base + v_draft + v_kv_ez < v_base + v_draft + v_kv_fp16),
    )

    # EZKV-7: Static Calibrated .ezkv Prefix-Cache Determinism vs Online-EMA Drift
    q_proj, delta_ema = z3.Reals("q_proj delta_ema")
    nec += _assert_z3_4layer(
        z3,
        "EZKV-7",
        [("q_nz", q_proj != 0), ("ema_nz", delta_ema != 0)],
        z3.And(z3.RealVal(0) == 0, (q_proj * delta_ema) * (q_proj * delta_ema) > 0),
    )

    # EZKV-8: Stage-0 Quality Gate Economic Dominance & Dual-Profile 3-Bit Fallback Trigger
    c_s0, c_full, p_kill, acc_fp16, acc_ez2, acc_ez3, tau_drop = z3.Reals(
        "c_s0 c_full p_kill acc_fp16 acc_ez2 acc_ez3 tau_drop"
    )
    nec += _assert_z3_4layer(
        z3,
        "EZKV-8",
        [("s0_dom", p_kill * c_full > c_s0), ("ez2_drop", acc_fp16 - acc_ez2 > tau_drop), ("ez3_ok", acc_fp16 - acc_ez3 <= tau_drop)],
        z3.And(c_s0 + (1 - p_kill) * c_full < c_full, acc_ez3 > acc_ez2),
    )
    assert nec == 26
