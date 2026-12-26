"""SphereLUT v2.3 x EZ-Lattice Fused KV-Cache Reference Codec & `.ezkv` v1 Wire Format.

Implements bit-exact Python/NumPy/PyTorch reference primitives matching `ez-lattice` v2.0
(`cuda/ez_lattice_sm89.cu` + `src/ez_lattice/kv_v2.py`) for `SphereLUT` `--kv-mode ezlattice`:
  - `.ezkv` v1 binary sidecar (`EZKV1\\0\\0\\0`, 64 B header + payload + trailing SHA-256,
    bound fail-closed to target `.slm` `file_sha256[0..16)`).
  - Unsigned 8-bit `UE5M3` positive scale codec (bias=19, 3 mantissa bits, exact in 5 ALU ops).
  - Bijective shifted-Voronoi `NV-E8` (`uint16`, 65,536/65,536 zero-collision `C0_NV_E8_F32`).
  - Spherical `E8Q` (`uint8`, 240 E8 root shell-1 + 16 signed axis vectors = 256 codewords).
  - Post-`QK-RMSNorm` exact `R_m * mu_k` separation (exact for both Qwen3 per-head `k_norm`
    and Qwen2.5 `k_bias`, zero KV bytes for mean separation).
  - Exact metadata-exact profiles (`head_dim == 128`):
      * `profile_id = 1` (`ezlattice2_64B`, exact `64.0 B = 8.000x` vs `512 B` FP16):
          Key `31 B` = `16` dims INT4 (`8+1 B`) + `48` dims `NV-E8` (`12+1 B`) + `64` dims `E8Q` (`8+1 B`);
          Value `33 B` = `FWHT-128` + `128` dims `NV-E8` (`32+1 B`).
      * `profile_id = 2` (`ezlattice3_96B`, exact `96.0 B = 5.333x` vs `512 B` FP16):
          Key `46 B` = `16` dims INT8 (`16+1 B`) + `112` dims `NV-E8` (`28+1 B`);
          Value `50 B` = `FWHT-128` + `128` dims `NV-E8` (`32+1 B`) + `128` dims residual `E8Q` (`16+1 B`).
  - `ThreeZoneEzKvCache`: Zone 0 FP16 attention sinks (`sink=4`), Zone 1 EZ-Lattice body,
    Zone 2 rolling FP16 recency window (`recency=64`), with deterministic `--prefix-cache`
    `rollback(common_len)` invariance.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

EZKV_MAGIC: bytes = b"EZKV1\x00\x00\x00"
EZKV_VERSION: int = 1
EZKV_HEADER_SIZE: int = 64
# Exact 64-byte header: 8s (8) + 8*I (32) + 16s (16) + 8s (8) = 64 bytes
EZKV_HEADER_STRUCT = struct.Struct("<8sIIIIIIII16s8s")
assert EZKV_HEADER_STRUCT.size == EZKV_HEADER_SIZE

PROFILE_EZLATTICE2_64B: int = 1
PROFILE_EZLATTICE3_96B: int = 2

DEFAULT_SINK_TOKENS: int = 4
DEFAULT_RECENCY_TOKENS: int = 64
DEFAULT_NV_E8_BETA: float = 1.00

# Exact unimodular E8 generator matrix B (det(B) = 1)
_B_E8 = np.zeros((8, 8), dtype=np.float64)
_B_E8[0, 0] = 2.0
for _j in range(1, 7):
    _B_E8[_j - 1, _j] = -1.0
    _B_E8[_j, _j] = 1.0
_B_E8[:, 7] = 0.5
B_E8_F64: np.ndarray = _B_E8
B_E8_INV_F64: np.ndarray = np.linalg.inv(_B_E8)
B_E8_INV_F32: np.ndarray = B_E8_INV_F64.astype(np.float32)

# Exhaustively verified zero-collision shifted-Voronoi E8 offset (exact multiples of 1/1024).
# Guarantees 65,536/65,536 bijective uint16 codes and 0 float32 round-trip drift.
C0_NV_E8_F32: np.ndarray = np.array(
    [
        128.0 / 1024.0,
        407.0 / 1024.0,
        282.0 / 1024.0,
        -281.0 / 1024.0,
        -205.0 / 1024.0,
        383.0 / 1024.0,
        -507.0 / 1024.0,
        329.0 / 1024.0,
    ],
    dtype=np.float32,
)


def build_e8_256_codebook_np() -> np.ndarray:
    """Build deterministic unit-norm 256 x 8 E8Q codebook (240 E8 roots + 16 signed axes)."""
    vecs: list[list[float]] = []
    # 112 integer roots: +/-1 in two coordinates, normalized by 1/sqrt(2)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i in range(8):
        for j in range(i + 1, 8):
            for si in (-1.0, 1.0):
                for sj in (-1.0, 1.0):
                    v = [0.0] * 8
                    v[i] = si * inv_s2
                    v[j] = sj * inv_s2
                    vecs.append(v)
    # 128 half-integer roots: (+/- 1/sqrt(8))^8 with even number of minus signs
    inv_s8 = 1.0 / math.sqrt(8.0)
    for mask in range(256):
        if bin(mask).count("1") % 2 == 0:
            vecs.append([(-inv_s8 if ((mask >> b) & 1) else inv_s8) for b in range(8)])
    # 16 signed coordinate axes (unit norm)
    for i in range(8):
        for s in (-1.0, 1.0):
            v = [0.0] * 8
            v[i] = s
            vecs.append(v)
    cb = np.asarray(vecs, dtype=np.float32)
    assert cb.shape == (256, 8)
    return cb


E8Q_256_F32: np.ndarray = build_e8_256_codebook_np()


def profile_bytes_per_head_token(profile_id: int, head_dim: int = 128) -> dict[str, Any]:
    """Exact metadata-exact byte accounting per (K, V) head-token for HD=128."""
    if head_dim != 128:
        raise ValueError(f"EZ-Lattice KV requires head_dim == 128, got {head_dim}")
    if profile_id == PROFILE_EZLATTICE2_64B:
        k_bytes = 9 + 13 + 9  # 16*INT4(8+1) + 48*NV-E8(12+1) + 64*E8Q(8+1) = 31 B
        v_bytes = 32 + 1      # 128*NV-E8(32+1) = 33 B
        name = "ezlattice2_64B"
    elif profile_id == PROFILE_EZLATTICE3_96B:
        k_bytes = 17 + 29     # 16*INT8(16+1) + 112*NV-E8(28+1) = 46 B
        v_bytes = 33 + 17     # 128*NV-E8(32+1) + 128*E8Q_resid(16+1) = 50 B
        name = "ezlattice3_96B"
    else:
        raise ValueError(f"Unsupported profile_id: {profile_id}")
    tot = k_bytes + v_bytes
    fp16_bytes = 4 * head_dim
    return {
        "profile_id": profile_id,
        "profile_name": name,
        "k_bytes": k_bytes,
        "v_bytes": v_bytes,
        "total_bytes": tot,
        "fp16_bytes": fp16_bytes,
        "compression_vs_fp16": round(fp16_bytes / tot, 4),
        "effective_bpd": round((tot * 8.0) / (2.0 * head_dim), 4),
    }


# ---------------------------------------------------------------------------
# 1. Bit-Exact UE5M3 Positive Scale Codec & Bijective NV-E8 (q=4, uint16)
# ---------------------------------------------------------------------------


def encode_ue5m3_scale_np(s: np.ndarray) -> np.ndarray:
    """Encode non-negative float32 scales into unsigned 8-bit UE5M3 (bias=19, 3 mantissa bits)."""
    x = np.maximum(np.asarray(s, dtype=np.float32), np.float32(0.0))
    bits = x.view(np.uint32)
    exp_f32 = ((bits >> 23) & np.uint32(0xFF)).astype(np.int32) - 127
    mant_f32 = bits & np.uint32(0x7FFFFF)
    mant_round = ((mant_f32 + np.uint32(0x80000)) >> 20).astype(np.int32)
    carry = mant_round >= 8
    exp_adj = exp_f32 + carry.astype(np.int32)
    mant_adj = np.where(carry, 0, mant_round)
    e_code = exp_adj + 19
    out = np.zeros(x.shape, dtype=np.uint8)
    under = (x <= 0.0) | (e_code <= 0)
    over = e_code >= 31
    normal = (~under) & (~over)
    out[over] = np.uint8(0xFF)
    out[normal] = (
        (e_code[normal].astype(np.uint32) << 3) | mant_adj[normal].astype(np.uint32)
    ).astype(np.uint8)
    return out


def decode_ue5m3_scale_np(code: np.ndarray) -> np.ndarray:
    """Bit-exact float32 decode of unsigned UE5M3 scale (matches sm_89 device helper)."""
    c = np.asarray(code, dtype=np.uint8).astype(np.uint32)
    e = (c >> 3) & np.uint32(0x1F)
    m = c & np.uint32(0x7)
    f_bits = np.where(c == 0, np.uint32(0), ((e + np.uint32(108)) << 23) | (m << 20))
    return f_bits.view(np.float32)


def q_dn_strict_f32(x: np.ndarray) -> np.ndarray:
    """Strictly shift-covariant D8 CVP in float32 (exact match to sm_89 d8_cvp_lane8)."""
    xf = np.asarray(x, dtype=np.float32)
    q = np.floor(xf + np.float32(0.5))
    diff = xf - q
    par = (np.sum(q.astype(np.int32), axis=-1) & 1) != 0
    if np.any(par):
        idx = np.flatnonzero(par)
        j = np.argmax(np.abs(diff[idx]), axis=-1)
        q[idx, j] += np.where(diff[idx, j] >= 0.0, np.float32(1.0), np.float32(-1.0))
    return q


def q_e8_strict_f32(x: np.ndarray) -> np.ndarray:
    """Strictly shift-covariant unimodular E8 CVP in float32 (exact match to sm_89 e8_cvp_lane8)."""
    xf = np.asarray(x, dtype=np.float32)
    q0 = q_dn_strict_f32(xf)
    q1 = q_dn_strict_f32(xf - np.float32(0.5)) + np.float32(0.5)
    d0 = np.sum((xf - q0) ** 2, axis=-1)
    d1 = np.sum((xf - q1) ** 2, axis=-1)
    return np.where((d0 <= d1)[..., None], q0, q1)


def encode_nv_e8_u16_np(
    blk: np.ndarray,
    beta: float = DEFAULT_NV_E8_BETA,
    c0: np.ndarray = C0_NV_E8_F32,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode (N, 8) normalized float32 blocks into bijective uint16 NV-E8 (q=4) codes."""
    bf = np.asarray(blk, dtype=np.float32)
    y = bf / np.float32(beta)
    u = q_e8_strict_f32(y + c0[None, :])
    qc = q_e8_strict_f32((u - c0[None, :]) * np.float32(0.25))
    ov = np.any(np.abs(qc) > np.float32(1e-4), axis=-1)
    if np.any(ov):
        idx = np.flatnonzero(ov)
        lo = np.zeros(len(idx), dtype=np.float32)
        hi = np.ones(len(idx), dtype=np.float32)
        y_ov = y[idx]
        best_u = np.broadcast_to(q_e8_strict_f32(c0[None, :]), y_ov.shape).copy()
        for _ in range(7):
            mid = np.float32(0.5) * (lo + hi)
            u_try = q_e8_strict_f32(y_ov * mid[:, None] + c0[None, :])
            qc_try = q_e8_strict_f32((u_try - c0[None, :]) * np.float32(0.25))
            ok = ~np.any(np.abs(qc_try) > np.float32(1e-4), axis=-1)
            best_u[ok] = u_try[ok]
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        u[idx] = best_u

    k = np.rint(u.astype(np.float64) @ B_E8_INV_F64.T).astype(np.int64) & 3
    codes = np.zeros(len(bf), dtype=np.uint16)
    for j in range(8):
        codes |= k[:, j].astype(np.uint16) << np.uint16(2 * j)
    return codes, (u - c0[None, :]).astype(np.float32)


def decode_nv_e8_u16_np(
    codes: np.ndarray,
    c0: np.ndarray = C0_NV_E8_F32,
) -> np.ndarray:
    """LUT-free O(8) decode from uint16 codes -> exact float32 (N, 8) points."""
    c = np.asarray(codes, dtype=np.uint16)
    k = np.empty((len(c), 8), dtype=np.float32)
    for j in range(8):
        k[:, j] = ((c >> np.uint16(2 * j)) & np.uint16(3)).astype(np.float32)
    up = np.empty_like(k)
    h7 = np.float32(0.5) * k[:, 7]
    up[:, 0] = np.float32(2.0) * k[:, 0] - k[:, 1] + h7
    for j in range(1, 6):
        up[:, j] = k[:, j] - k[:, j + 1] + h7
    up[:, 6] = k[:, 6] + h7
    up[:, 7] = h7
    qc = q_e8_strict_f32((up - c0[None, :]) * np.float32(0.25))
    return (up - np.float32(4.0) * qc - c0[None, :]).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Vectorized PyTorch GPU/CPU Codec Helpers (Matching NumPy/sm_89 Exactness)
# ---------------------------------------------------------------------------

_C0_DEVICE_CACHE: dict[torch.device, torch.Tensor] = {}
_E8Q_DEVICE_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_c0_tensor(device: torch.device) -> torch.Tensor:
    t = _C0_DEVICE_CACHE.get(device)
    if t is None:
        t = torch.as_tensor(C0_NV_E8_F32, device=device, dtype=torch.float32).unsqueeze(0)
        _C0_DEVICE_CACHE[device] = t
    return t


def _get_e8q_tensor(device: torch.device) -> torch.Tensor:
    t = _E8Q_DEVICE_CACHE.get(device)
    if t is None:
        t = torch.as_tensor(E8Q_256_F32, device=device, dtype=torch.float32)
        _E8Q_DEVICE_CACHE[device] = t
    return t


def encode_ue5m3_torch(s: torch.Tensor) -> torch.Tensor:
    """Quantize non-negative float32 tensor to UE5M3 and immediately return decoded float32."""
    x = torch.clamp(s.to(torch.float32), min=0.0)
    bits = x.view(torch.int32)
    exp_f32 = ((bits >> 23) & 0xFF) - 127
    mant_f32 = bits & 0x7FFFFF
    mant_round = (mant_f32 + 0x80000) >> 20
    carry = mant_round >= 8
    exp_adj = exp_f32 + carry.to(torch.int32)
    mant_adj = torch.where(carry, torch.zeros_like(mant_round), mant_round)
    e_code = exp_adj + 19
    under = (x <= 0.0) | (e_code <= 0)
    over = e_code >= 31
    c = torch.where(
        under,
        torch.zeros_like(e_code),
        torch.where(over, torch.full_like(e_code, 255), (e_code << 3) | mant_adj),
    )
    e = (c >> 3) & 0x1F
    m = c & 0x7
    f_bits = torch.where(c == 0, torch.zeros_like(c), ((e + 108) << 23) | (m << 20))
    return f_bits.to(torch.int32).view(torch.float32)


def _q_dn_strict_torch(x: torch.Tensor) -> torch.Tensor:
    """Branchless strictly shift-covariant D8 CVP (zero GPU->CPU syncs, bit-exact to NumPy)."""
    q = torch.floor(x + 0.5)
    diff = x - q
    par = (q.to(torch.int32).sum(dim=-1, keepdim=True) & 1) != 0
    j = torch.argmax(diff.abs(), dim=-1, keepdim=True)
    d_sel = torch.gather(diff, -1, j)
    step = torch.where(d_sel >= 0.0, torch.ones_like(d_sel), -torch.ones_like(d_sel))
    step = torch.where(par, step, torch.zeros_like(step))
    return q.scatter_add(-1, j, step)


def _q_e8_strict_torch(x: torch.Tensor) -> torch.Tensor:
    q0 = _q_dn_strict_torch(x)
    q1 = _q_dn_strict_torch(x - 0.5) + 0.5
    d0 = ((x - q0) ** 2).sum(dim=-1, keepdim=True)
    d1 = ((x - q1) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(d0 <= d1, q0, q1)


def quantize_band_nv_e8_torch(
    x: torch.Tensor,
    *,
    beta: float = DEFAULT_NV_E8_BETA,
) -> torch.Tensor:
    """Vectorized GPU/CPU bijective NV-E8 + UE5M3 band quantizer matching `encode_nv_e8_u16_np`."""
    orig_shape = x.shape
    w = orig_shape[-1]
    assert w % 8 == 0
    xf = x.to(torch.float32)
    rms = torch.sqrt(torch.mean(xf * xf, dim=-1, keepdim=True)).clamp_min(1e-6)
    y = (xf / rms).reshape(-1, 8) / float(beta)
    c0 = _get_c0_tensor(xf.device)
    u = _q_e8_strict_torch(y + c0)
    qc = _q_e8_strict_torch((u - c0) * 0.25)
    ov = (qc.abs() > 1e-4).any(dim=-1)
    if y.shape[0] <= 2048:
        # Branchless decode fast-path: zero GPU->CPU syncs, bit-identical to sparse path.
        lo = torch.zeros((y.shape[0], 1), device=xf.device, dtype=torch.float32)
        hi = torch.ones((y.shape[0], 1), device=xf.device, dtype=torch.float32)
        best_u = _q_e8_strict_torch(c0).expand_as(y)
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            u_try = _q_e8_strict_torch(y * mid + c0)
            qc_try = _q_e8_strict_torch((u_try - c0) * 0.25)
            ok = ~(qc_try.abs() > 1e-4).any(dim=-1, keepdim=True)
            best_u = torch.where(ok, u_try, best_u)
            lo = torch.where(ok, mid, lo)
            hi = torch.where(ok, hi, mid)
        u = torch.where(ov.unsqueeze(-1), best_u, u)
    elif ov.any():
        idx = torch.nonzero(ov, as_tuple=False).squeeze(-1)
        y_ov = y[idx]
        lo = torch.zeros((len(idx), 1), device=xf.device, dtype=torch.float32)
        hi = torch.ones((len(idx), 1), device=xf.device, dtype=torch.float32)
        best_u = _q_e8_strict_torch(c0).expand_as(y_ov).clone()
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            u_try = _q_e8_strict_torch(y_ov * mid + c0)
            qc_try = _q_e8_strict_torch((u_try - c0) * 0.25)
            ok = ~(qc_try.abs() > 1e-4).any(dim=-1, keepdim=True)
            best_u = torch.where(ok, u_try, best_u)
            lo = torch.where(ok, mid, lo)
            hi = torch.where(ok, hi, mid)
        u[idx] = best_u

    pts = (u - c0).reshape(orig_shape)
    num = (xf * pts).sum(dim=-1, keepdim=True)
    den = (pts * pts).sum(dim=-1, keepdim=True).clamp_min(1e-8)
    alpha = encode_ue5m3_torch(torch.clamp(num / den, min=0.0))
    return (pts * alpha).to(x.dtype)


def quantize_band_e8q_torch(x: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
    """Vectorized 1-bpd spherical E8Q (256 codewords) + UE5M3 band quantizer."""
    orig_shape = x.shape
    xf = x.to(torch.float32)
    blks = xf.reshape(-1, 8)
    dots = blks @ cb.T
    best_id = torch.argmax(dots, dim=-1)
    pts = cb[best_id].reshape(orig_shape)
    num = (xf * pts).sum(dim=-1, keepdim=True)
    den = (pts * pts).sum(dim=-1, keepdim=True).clamp_min(1e-8)
    alpha = encode_ue5m3_torch(torch.clamp(num / den, min=0.0))
    return (pts * alpha).to(x.dtype)


def quantize_band_scalar_sym_torch(x: torch.Tensor, *, bits: int) -> torch.Tensor:
    """Vectorized symmetric INT4/INT8 scalar band quantizer + UE5M3 scale."""
    xf = x.to(torch.float32)
    qmax = float((1 << (bits - 1)) - 1)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    sc = encode_ue5m3_torch(amax).clamp_min(1e-6)
    q = torch.clamp(torch.floor((xf / sc) * qmax + 0.5), -qmax, qmax)
    return (q * (sc / qmax)).to(x.dtype)


def fwht_128_torch(x: torch.Tensor) -> torch.Tensor:
    """Normalized orthonormal Fast Walsh-Hadamard Transform along last dim (size 128)."""
    orig_shape = x.shape
    assert orig_shape[-1] == 128
    h = x.to(torch.float32).reshape(-1, 128)
    step = 1
    while step < 128:
        h = h.reshape(-1, 128 // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2).reshape(-1, 128)
        step *= 2
    return (h * (1.0 / math.sqrt(128.0))).reshape(orig_shape).to(x.dtype)


# ---------------------------------------------------------------------------
# 3. `.ezkv` v1 Binary Sidecar Container (SHA-256 & `.slm` Prefix Bound)
# ---------------------------------------------------------------------------


@dataclass
class EzKvCalibration:
    """Per-layer, per-KV-head static EZ-Lattice KV calibration metadata (`~185 KiB` on 14B)."""

    profile_id: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    sink_tokens: int
    recency_tokens: int
    flags: int
    model_sha256_prefix: bytes  # 16 bytes (bound to target .slm file_sha256[0..16), or zeros if HF)
    mu_k_pre: np.ndarray        # [L, Hkv, 128] float32 (post-k_norm, pre-RoPE mean!)
    perm_pairs: np.ndarray      # [L, Hkv, 64] uint8 (bijection on 0..63 RoPE pairs)
    top_pair_count: np.ndarray  # [L, Hkv] uint8 (number of top whole-pairs in K1)
    ood_cap_scale: np.ndarray   # [L, Hkv] float32 (Pythagorean OOD tail scale cap)

    def validate(self) -> None:
        if self.profile_id not in (PROFILE_EZLATTICE2_64B, PROFILE_EZLATTICE3_96B):
            raise ValueError(f"Invalid profile_id={self.profile_id}")
        if self.head_dim != 128:
            raise ValueError(f"Expected head_dim == 128, got {self.head_dim}")
        if len(self.model_sha256_prefix) != 16:
            raise ValueError("model_sha256_prefix must be exactly 16 bytes")
        half = self.head_dim // 2
        if self.mu_k_pre.shape != (self.num_layers, self.num_kv_heads, self.head_dim):
            raise ValueError(f"mu_k_pre shape mismatch: {self.mu_k_pre.shape}")
        if self.perm_pairs.shape != (self.num_layers, self.num_kv_heads, half):
            raise ValueError(f"perm_pairs shape mismatch: {self.perm_pairs.shape}")
        if self.top_pair_count.shape != (self.num_layers, self.num_kv_heads):
            raise ValueError(f"top_pair_count shape mismatch: {self.top_pair_count.shape}")
        if self.ood_cap_scale.shape != (self.num_layers, self.num_kv_heads):
            raise ValueError(f"ood_cap_scale shape mismatch: {self.ood_cap_scale.shape}")
        if not np.all(np.isfinite(self.mu_k_pre)) or not np.all(np.isfinite(self.ood_cap_scale)):
            raise ValueError("Non-finite calibration tensor detected")
        # Verify every perm_pairs row is a strict bijection of 0..63
        ref = np.arange(half, dtype=np.uint8)
        for li in range(self.num_layers):
            for hi in range(self.num_kv_heads):
                if not np.array_equal(np.sort(self.perm_pairs[li, hi]), ref):
                    raise ValueError(f"perm_pairs[{li},{hi}] is not a valid bijection on 0..{half - 1}")

    def expand_dim_permutation(self, layer_idx: int) -> np.ndarray:
        """Expand whole-pair permutation [Hkv, 64] into coordinate permutation [Hkv, 128].

        Pairs `(p, p + 64)` (Qwen3/HuggingFace rotate_half convention) stay adjacent in band order:
        for pair rank `r` -> original pair `p = perm_pairs[l, h, r]` -> coords `(2*r, 2*r+1) = (p, p+64)`.
        """
        p = self.perm_pairs[layer_idx].astype(np.int64)  # [Hkv, 64]
        out = np.empty((self.num_kv_heads, 128), dtype=np.int64)
        out[:, 0::2] = p
        out[:, 1::2] = p + 64
        return out


def save_ezkv(path: str | Path, calib: EzKvCalibration) -> dict[str, Any]:
    """Serialize `EzKvCalibration` to atomic `.ezkv` v1 binary file with trailing SHA-256."""
    calib.validate()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = EZKV_HEADER_STRUCT.pack(
        EZKV_MAGIC,
        EZKV_VERSION,
        int(calib.profile_id),
        int(calib.num_layers),
        int(calib.num_kv_heads),
        int(calib.head_dim),
        int(calib.sink_tokens),
        int(calib.recency_tokens),
        int(calib.flags),
        bytes(calib.model_sha256_prefix),
        b"\x00" * 8,
    )
    payload = b"".join(
        [
            np.ascontiguousarray(calib.mu_k_pre, dtype="<f4").tobytes(),
            np.ascontiguousarray(calib.perm_pairs, dtype=np.uint8).tobytes(),
            np.ascontiguousarray(calib.top_pair_count, dtype=np.uint8).tobytes(),
            np.ascontiguousarray(calib.ood_cap_scale, dtype="<f4").tobytes(),
        ]
    )
    digest = hashlib.sha256(header + payload).digest()
    blob = header + payload + digest
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_bytes(blob)
    tmp.replace(p)
    return {
        "path": str(p),
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "profile_id": calib.profile_id,
    }


def load_ezkv(
    path: str | Path,
    *,
    expected_slm_sha256: str | bytes | None = None,
) -> EzKvCalibration:
    """Load and fail-closed verify `.ezkv` v1 binary sidecar (SHA-256 + optional `.slm` bind)."""
    blob = Path(path).read_bytes()
    if len(blob) < EZKV_HEADER_SIZE + 32:
        raise ValueError(f"Truncated .ezkv file ({len(blob)} bytes)")
    body, trailing_sha = blob[:-32], blob[-32:]
    if hashlib.sha256(body).digest() != trailing_sha:
        raise ValueError("EZKV integrity error: SHA-256 mismatch (corrupt or tampered sidecar)")

    (
        magic,
        ver,
        profile_id,
        num_layers,
        num_kv_heads,
        head_dim,
        sink_tokens,
        recency_tokens,
        flags,
        model_sha_pref,
        _reserved,
    ) = EZKV_HEADER_STRUCT.unpack_from(body, 0)
    if magic != EZKV_MAGIC:
        raise ValueError(f"Invalid EZKV magic: {magic!r}")
    if ver != EZKV_VERSION:
        raise ValueError(f"Unsupported EZKV version: {ver}")

    if expected_slm_sha256 is not None:
        exp_bytes = (
            bytes.fromhex(expected_slm_sha256)
            if isinstance(expected_slm_sha256, str)
            else bytes(expected_slm_sha256)
        )[:16]
        if model_sha_pref != exp_bytes:
            raise ValueError(
                f"EZKV model binding mismatch: sidecar={model_sha_pref.hex()} != slm={exp_bytes.hex()}"
            )

    half = head_dim // 2
    off = EZKV_HEADER_SIZE
    n_mu = num_layers * num_kv_heads * head_dim * 4
    n_perm = num_layers * num_kv_heads * half
    n_top = num_layers * num_kv_heads
    n_cap = num_layers * num_kv_heads * 4
    expected_body = off + n_mu + n_perm + n_top + n_cap
    if len(body) != expected_body:
        raise ValueError(f"EZKV payload size mismatch: got {len(body)}, expected {expected_body}")

    mu_k = np.frombuffer(body, dtype="<f4", count=num_layers * num_kv_heads * head_dim, offset=off).reshape(
        (num_layers, num_kv_heads, head_dim)
    ).copy()
    off += n_mu
    perm = np.frombuffer(body, dtype=np.uint8, count=n_perm, offset=off).reshape(
        (num_layers, num_kv_heads, half)
    ).copy()
    off += n_perm
    top_c = np.frombuffer(body, dtype=np.uint8, count=n_top, offset=off).reshape(
        (num_layers, num_kv_heads)
    ).copy()
    off += n_top
    ood_cap = np.frombuffer(body, dtype="<f4", count=num_layers * num_kv_heads, offset=off).reshape(
        (num_layers, num_kv_heads)
    ).copy()

    calib = EzKvCalibration(
        profile_id=int(profile_id),
        num_layers=int(num_layers),
        num_kv_heads=int(num_kv_heads),
        head_dim=int(head_dim),
        sink_tokens=int(sink_tokens),
        recency_tokens=int(recency_tokens),
        flags=int(flags),
        model_sha256_prefix=bytes(model_sha_pref),
        mu_k_pre=mu_k,
        perm_pairs=perm,
        top_pair_count=top_c,
        ood_cap_scale=ood_cap,
    )
    calib.validate()
    return calib


def build_identity_ezkv(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int = 128,
    profile_id: int = PROFILE_EZLATTICE2_64B,
    sink_tokens: int = DEFAULT_SINK_TOKENS,
    recency_tokens: int = DEFAULT_RECENCY_TOKENS,
    model_sha256_prefix: bytes = b"\x00" * 16,
) -> EzKvCalibration:
    """Create an identity-permutation, zero-mean calibration (useful for synthetic parity tests)."""
    half = head_dim // 2
    perm = np.broadcast_to(np.arange(half, dtype=np.uint8), (num_layers, num_kv_heads, half)).copy()
    return EzKvCalibration(
        profile_id=profile_id,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sink_tokens=sink_tokens,
        recency_tokens=recency_tokens,
        flags=0,
        model_sha256_prefix=model_sha256_prefix,
        mu_k_pre=np.zeros((num_layers, num_kv_heads, head_dim), dtype=np.float32),
        perm_pairs=perm,
        top_pair_count=np.full((num_layers, num_kv_heads), 8, dtype=np.uint8),
        ood_cap_scale=np.full((num_layers, num_kv_heads), 1e6, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# 4. Post-k_norm R_m*mu_k Separation & 3-Zone Reference EZ-Lattice KV Engine
# ---------------------------------------------------------------------------


def apply_rope_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply HuggingFace/Qwen3 rotate_half RoPE: `(x0*c - x1*s, x1*c + x0*s)`."""
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat((x0 * cos - x1 * sin, x1 * cos + x0 * sin), dim=-1)


def apply_rope_half_transpose(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply exact inverse/transpose RoPE `R_m^T x = (x0*c + x1*s, x1*c - x0*s)`."""
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat((x0 * cos + x1 * sin, x1 * cos - x0 * sin), dim=-1)


def quantize_dequantize_ezkv_layer(
    k_post_rope: torch.Tensor,
    v_raw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    calib: EzKvCalibration,
    layer_idx: int,
    *,
    e8q_cb: torch.Tensor | None = None,
    mu_pre_t: torch.Tensor | None = None,
    dim_perm_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate bit-exact EZ-Lattice compressed body quantization on one layer.

    Inputs:
      k_post_rope: [B, Hkv, S, 128] (post-k_norm, post-RoPE keys)
      v_raw:       [B, Hkv, S, 128] (raw values)
      cos, sin:    [B, 1, S, 64] or [1, 1, S, 64] RoPE tables matching `k_post_rope` positions.

    Returns `(k_hat_post_rope, v_hat)` preserving exact `R_m * mu_k` separation:
      `k_hat_post_rope = Q_EZ(k_post_rope - R_m(mu_k_pre)) + R_m(mu_k_pre)`.
    """
    dev = k_post_rope.device
    dt = k_post_rope.dtype
    cb = (
        e8q_cb
        if (e8q_cb is not None and e8q_cb.device == dev and e8q_cb.dtype == torch.float32)
        else _get_e8q_tensor(dev)
    )
    mu_pre = (
        mu_pre_t
        if (mu_pre_t is not None and mu_pre_t.device == dev)
        else torch.as_tensor(calib.mu_k_pre[layer_idx], device=dev, dtype=torch.float32)[None, :, None, :]
    )
    rm_mu = apply_rope_half(
        mu_pre.expand(k_post_rope.shape[0], -1, k_post_rope.shape[2], -1),
        cos.to(torch.float32),
        sin.to(torch.float32),
    )
    k_resid = k_post_rope.to(torch.float32) - rm_mu

    # Permute residual keys into whole-pair band order [Hkv, 128]
    dim_perm = (
        dim_perm_t
        if (dim_perm_t is not None and dim_perm_t.device == dev)
        else torch.as_tensor(calib.expand_dim_permutation(layer_idx), device=dev, dtype=torch.long)
    )
    idx_gather = dim_perm[None, :, None, :].expand_as(k_resid)
    k_perm = torch.gather(k_resid, dim=-1, index=idx_gather)

    if calib.profile_id == PROFILE_EZLATTICE2_64B:
        # 16 dims INT4 + 48 dims NV-E8 + 64 dims E8Q = 31 B
        k1 = quantize_band_scalar_sym_torch(k_perm[..., :16], bits=4)
        k2 = quantize_band_nv_e8_torch(k_perm[..., 16:64])
        k3 = quantize_band_e8q_torch(k_perm[..., 64:128], cb)
        k_perm_hat = torch.cat((k1, k2, k3), dim=-1)
    elif calib.profile_id == PROFILE_EZLATTICE3_96B:
        # 16 dims INT8 + 112 dims NV-E8 = 46 B
        k1 = quantize_band_scalar_sym_torch(k_perm[..., :16], bits=8)
        k2 = quantize_band_nv_e8_torch(k_perm[..., 16:128])
        k_perm_hat = torch.cat((k1, k2), dim=-1)
    else:
        raise ValueError(f"Unsupported profile_id={calib.profile_id}")

    # Scatter back to original RoPE coordinate order + add exact R_m * mu_k_pre
    k_resid_hat = torch.empty_like(k_perm_hat)
    k_resid_hat.scatter_(dim=-1, index=idx_gather, src=k_perm_hat)
    k_hat = (k_resid_hat + rm_mu).to(dt)

    # Value path: on-chip normalized FWHT-128 -> bijective NV-E8 (+ residual E8Q for profile 2) -> inverse FWHT-128
    v_rot = fwht_128_torch(v_raw.to(torch.float32))
    v_s1 = quantize_band_nv_e8_torch(v_rot)
    if calib.profile_id == PROFILE_EZLATTICE3_96B:
        v_s2 = quantize_band_e8q_torch(v_rot - v_s1, cb)
        v_rot_hat = v_s1 + v_s2
    else:
        v_rot_hat = v_s1
    v_hat = fwht_128_torch(v_rot_hat).to(dt)
    return k_hat, v_hat


class ThreeZoneEzKvCache:
    """Reference 3-zone (FP16 sinks + EZ-Lattice body + rolling FP16 recency) KV cache.

    Supports deterministic `--prefix-cache` `rollback(common_len)` with zero drift because
    Zone 1 compressed pages depend strictly on static `(P_EZ_K, mu_k_pre)` and token position.
    """

    def __init__(self, calib: EzKvCalibration, *, device: str | torch.device = "cpu") -> None:
        self.calib = calib
        self.device = torch.device(device)
        self._e8q_cb = torch.as_tensor(E8Q_256_F32, device=self.device, dtype=torch.float32)
        # Per-layer caches storing reconstructed tensors per position for bit-exact reference checks
        # alongside raw FP16 recency ring so rollback and flush are 100% deterministic.
        self._k_fp16_raw: list[torch.Tensor | None] = [None] * calib.num_layers
        self._v_fp16_raw: list[torch.Tensor | None] = [None] * calib.num_layers
        self._cos_raw: list[torch.Tensor | None] = [None] * calib.num_layers
        self._sin_raw: list[torch.Tensor | None] = [None] * calib.num_layers
        self._k_compressed: list[torch.Tensor | None] = [None] * calib.num_layers
        self._v_compressed: list[torch.Tensor | None] = [None] * calib.num_layers

    def seq_len(self, layer_idx: int = 0) -> int:
        t = self._k_fp16_raw[layer_idx]
        return 0 if t is None else int(t.shape[2])

    def append(
        self,
        layer_idx: int,
        k_post_rope: torch.Tensor,
        v_raw: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append `[B, Hkv, S_new, 128]` and return exact 3-zone effective `(K_eff, V_eff)`."""
        k_in = k_post_rope.to(self.device)
        v_in = v_raw.to(self.device)
        c_in = cos.to(self.device)
        s_in = sin.to(self.device)

        prev_k = self._k_fp16_raw[layer_idx]
        prev_v = self._v_fp16_raw[layer_idx]
        prev_c = self._cos_raw[layer_idx]
        prev_s = self._sin_raw[layer_idx]
        if prev_k is None or prev_v is None or prev_c is None or prev_s is None:
            k_all, v_all, c_all, s_all = k_in, v_in, c_in, s_in
        else:
            k_all = torch.cat((prev_k, k_in), dim=2)
            v_all = torch.cat((prev_v, v_in), dim=2)
            c_all = torch.cat((prev_c, c_in), dim=2)
            s_all = torch.cat((prev_s, s_in), dim=2)
        self._k_fp16_raw[layer_idx] = k_all
        self._v_fp16_raw[layer_idx] = v_all
        self._cos_raw[layer_idx] = c_all
        self._sin_raw[layer_idx] = s_all

        tot = int(k_all.shape[2])
        sink = min(self.calib.sink_tokens, tot)
        rec_start = max(sink, tot - self.calib.recency_tokens)
        comp_len = rec_start - sink

        if comp_len <= 0:
            self._k_compressed[layer_idx] = None
            self._v_compressed[layer_idx] = None
            return k_all, v_all

        cur_kc = self._k_compressed[layer_idx]
        cur_vc = self._v_compressed[layer_idx]
        prev_comp = 0 if cur_kc is None else int(cur_kc.shape[2])
        if comp_len > prev_comp:
            sl_start = sink + prev_comp
            sl_end = sink + comp_len
            kc_new, vc_new = quantize_dequantize_ezkv_layer(
                k_all[:, :, sl_start:sl_end, :],
                v_all[:, :, sl_start:sl_end, :],
                c_all[:, :, sl_start:sl_end, :],
                s_all[:, :, sl_start:sl_end, :],
                self.calib,
                layer_idx,
                e8q_cb=self._e8q_cb,
            )
            if cur_kc is None or cur_vc is None:
                cur_kc, cur_vc = kc_new, vc_new
            else:
                cur_kc = torch.cat((cur_kc, kc_new), dim=2)
                cur_vc = torch.cat((cur_vc, vc_new), dim=2)
            self._k_compressed[layer_idx] = cur_kc
            self._v_compressed[layer_idx] = cur_vc

        parts_k: list[torch.Tensor] = []
        parts_v: list[torch.Tensor] = []
        if sink > 0:
            parts_k.append(k_all[:, :, :sink, :])
            parts_v.append(v_all[:, :, :sink, :])
        assert cur_kc is not None and cur_vc is not None
        parts_k.append(cur_kc[:, :, :comp_len, :])
        parts_v.append(cur_vc[:, :, :comp_len, :])
        if rec_start < tot:
            parts_k.append(k_all[:, :, rec_start:, :])
            parts_v.append(v_all[:, :, rec_start:, :])
        return torch.cat(parts_k, dim=2), torch.cat(parts_v, dim=2)

    def rollback(self, common_len: int) -> None:
        """Deterministic `--prefix-cache` rollback to `common_len` tokens (0 prefix drift)."""
        if common_len < 0:
            raise ValueError(f"common_len must be >= 0, got {common_len}")
        for li in range(self.calib.num_layers):
            rk = self._k_fp16_raw[li]
            rv = self._v_fp16_raw[li]
            rc = self._cos_raw[li]
            rs = self._sin_raw[li]
            if rk is None or rv is None or rc is None or rs is None:
                continue
            cur = int(rk.shape[2])
            keep = min(common_len, cur)
            if keep == 0:
                self._k_fp16_raw[li] = None
                self._v_fp16_raw[li] = None
                self._cos_raw[li] = None
                self._sin_raw[li] = None
                self._k_compressed[li] = None
                self._v_compressed[li] = None
                continue
            self._k_fp16_raw[li] = rk[:, :, :keep, :]
            self._v_fp16_raw[li] = rv[:, :, :keep, :]
            self._cos_raw[li] = rc[:, :, :keep, :]
            self._sin_raw[li] = rs[:, :, :keep, :]
            sink = min(self.calib.sink_tokens, keep)
            comp_keep = max(0, keep - self.calib.recency_tokens - sink)
            ck = self._k_compressed[li]
            cv = self._v_compressed[li]
            if comp_keep == 0:
                self._k_compressed[li] = None
                self._v_compressed[li] = None
            elif ck is not None and cv is not None:
                self._k_compressed[li] = ck[:, :, :comp_keep, :]
                self._v_compressed[li] = cv[:, :, :comp_keep, :]
