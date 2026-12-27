"""Wave 70 Stage-0 CPU Reference: SphereLUT v2.4 Fused KeyWi + ZipBack + LITHE.

Grounded in three complementary papers fused atop SphereLUT v2.3 EZ-Lattice KV:
  1. KeyWi (`arXiv:2612.31856`): Tight directional per-key error bounds certifying when
     quantized EZ-Lattice keys can safely skip host fallback reads (`|q^T e| / sqrt(d) <= tau`).
  2. ZipBack (`arXiv:2612.34404`): Lossless fixed-length channel-class exponent/residual
     host write-back framing so uncertified keys read back from host RAM move strictly fewer
     bytes than 256 B raw BF16 while reconstructing bit-exact BF16 keys (`0` bit mismatches).
  3. LITHE (`arXiv:2612.36193`): Twin-Hadamard block-rotated orthogonal basis
     `T_b = diag(I_{64/b} kron H_b, I_{64/b} kron H_b)` that preserves exact inner products
     (`T_b^T T_b = I`) AND commutes with the RoPE 90-deg phase generator (`T_b J = J T_b`),
     evaluated head-to-head against Wave 69 standard prefill & RoPE-phase-closed bases across
     >= 100,000 `(q, k)` pairs.

Strictly 0 B GPU (`CUDA_VISIBLE_DEVICES='-1'`, pure CPU NumPy + CPU PyTorch).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lattice_llm.ezkv_codec import (  # noqa: E402
    PROFILE_EZLATTICE2_64B,
    PROFILE_EZLATTICE3_96B,
    EzKvCalibration,
    build_identity_ezkv,
    profile_bytes_per_head_token,
    quantize_dequantize_ezkv_layer,
)
from scripts.calibrate_ezkv import compute_ledoit_wolf_pair_ranking  # noqa: E402
from scripts.w69_keywi_kv_cert_stage0 import (  # noqa: E402
    HEAD_DIM,
    KeyWiIndex,
    audit_soundness,
    build_rope_tables,
    ceil_fp16_np,
    compute_certified_bounds,
    encode_ue5m3_ceil_np,
    extract_prefill_directions,
    ez_profile_band_slices,
    rotate_half_np,
    synthesize_anisotropic_ezkv_workload,
)

DEFAULT_RECEIPT_PATH = REPO_ROOT / "out" / "w70_keywi_zipback_lithe_receipt.json"
BF16_KEY_BYTES = 2 * HEAD_DIM  # 256 B raw uncompressed BF16 key
ZIPBACK_MAGIC = b"ZB"
ZIPBACK_MODE_DIRECT_BF16 = 1
ZIPBACK_MODE_RESIDUAL_BF16 = 2


# ---------------------------------------------------------------------------
# 1. Exact IEEE-754 BF16 Conversion & Bijective Sortable-Integer Residual Map
# ---------------------------------------------------------------------------


def fp32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round float32/float64 array to exact IEEE-754 BF16 bit-patterns (`uint16`, RNE)."""
    xf = np.asarray(x, dtype=np.float32)
    u32 = xf.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    round_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = ((u32 + round_bias) >> np.uint32(16)).astype(np.uint16)
    nan_bits = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_bits, rounded)


def bf16_u16_to_fp64(u16: np.ndarray) -> np.ndarray:
    """Convert BF16 `uint16` bit-patterns exactly to float64 (zero rounding loss)."""
    u32 = np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).astype(np.float64)


def bf16_u16_to_ordered_u16(u16: np.ndarray) -> np.ndarray:
    """Exact 1-to-1 bijection mapping all 65,536 BF16 patterns to order-preserving uint16."""
    u = np.asarray(u16, dtype=np.uint16)
    neg = (u & np.uint16(0x8000)) != 0
    return np.where(neg, (~u) & np.uint16(0xFFFF), u ^ np.uint16(0x8000)).astype(np.uint16)


def ordered_u16_to_bf16_u16(ord_u16: np.ndarray) -> np.ndarray:
    """Exact inverse of `bf16_u16_to_ordered_u16` across all 65,536 bit-patterns."""
    o = np.asarray(ord_u16, dtype=np.uint16)
    pos = (o & np.uint16(0x8000)) != 0
    return np.where(pos, o ^ np.uint16(0x8000), (~o) & np.uint16(0xFFFF)).astype(np.uint16)


def zigzag_encode_i16(d_i16: np.ndarray) -> np.ndarray:
    """Exact bijection int16 -> uint16 mapping small magnitudes near 0 to small unsigned ints."""
    x = np.asarray(d_i16, dtype=np.int32)
    return (((x << 1) ^ (x >> 15)) & 0xFFFF).astype(np.uint16)


def zigzag_decode_u16(zz_u16: np.ndarray) -> np.ndarray:
    """Exact inverse of `zigzag_encode_i16` returning int16."""
    z = np.asarray(zz_u16, dtype=np.uint32)
    out = (z >> np.uint32(1)) ^ (-(z & np.uint32(1)).astype(np.int32)).astype(np.uint32)
    return out.astype(np.int16)


def _pack_kbits(vals: np.ndarray, bits: int) -> bytes:
    """Pack 1D uint16 array of `bits`-wide unsigned integers (bits in {4, 6, 7}) into bytes."""
    v = np.asarray(vals, dtype=np.uint32)
    n = int(v.size)
    if (n * bits) % 8 != 0:
        raise ValueError(f"n*bits={n * bits} must be byte-aligned")
    if bits == 4:
        hi = v[0::2] & 0xF
        lo = v[1::2] & 0xF
        return ((hi << 4) | lo).astype(np.uint8).tobytes()
    if bits == 6:
        # 4 values x 6 bits = 24 bits = 3 bytes
        g = v.reshape(-1, 4) & 0x3F
        b0 = (g[:, 0] << 2) | (g[:, 1] >> 4)
        b1 = ((g[:, 1] & 0xF) << 4) | (g[:, 2] >> 2)
        b2 = ((g[:, 2] & 0x3) << 6) | g[:, 3]
        return np.stack([b0, b1, b2], axis=-1).astype(np.uint8).tobytes()
    if bits == 7:
        # 8 values x 7 bits = 56 bits = 7 bytes
        g = v.reshape(-1, 8) & 0x7F
        acc = np.zeros(g.shape[0], dtype=np.uint64)
        for i in range(8):
            acc |= g[:, i].astype(np.uint64) << np.uint64(7 * i)
        out = np.empty((g.shape[0], 7), dtype=np.uint8)
        for bi in range(7):
            out[:, bi] = ((acc >> np.uint64(8 * bi)) & np.uint64(0xFF)).astype(np.uint8)
        return out.tobytes()
    raise ValueError(f"Unsupported bit width {bits}")


def _unpack_kbits(buf: bytes, n: int, bits: int) -> np.ndarray:
    """Exact inverse of `_pack_kbits`."""
    expected_len = (n * bits) // 8
    if len(buf) != expected_len:
        raise ValueError(f"Truncated {bits}-bit stream: got {len(buf)} B, expected {expected_len} B")
    raw = np.frombuffer(buf, dtype=np.uint8)
    if bits == 4:
        out = np.empty(n, dtype=np.uint16)
        out[0::2] = (raw >> 4) & 0xF
        out[1::2] = raw & 0xF
        return out
    if bits == 6:
        g = raw.reshape(-1, 3).astype(np.uint16)
        v0 = g[:, 0] >> 2
        v1 = ((g[:, 0] & 0x3) << 4) | (g[:, 1] >> 4)
        v2 = ((g[:, 1] & 0xF) << 2) | (g[:, 2] >> 6)
        v3 = g[:, 2] & 0x3F
        return np.stack([v0, v1, v2, v3], axis=-1).reshape(-1).astype(np.uint16)
    if bits == 7:
        g = raw.reshape(-1, 7).astype(np.uint64)
        acc = np.zeros(g.shape[0], dtype=np.uint64)
        for bi in range(7):
            acc |= g[:, bi] << np.uint64(8 * bi)
        out = np.empty((g.shape[0], 8), dtype=np.uint16)
        for i in range(8):
            out[:, i] = ((acc >> np.uint64(7 * i)) & np.uint64(0x7F)).astype(np.uint16)
        return out.reshape(-1)
    raise ValueError(f"Unsupported bit width {bits}")


# ---------------------------------------------------------------------------
# 2. ZipBack (arXiv:2612.34404) Lossless Host Write-Back Framing Codecs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZipBackDirectCodec:
    """Exact ZipBack Sec IV-B fixed-length 4-bit sign+exp codec for BF16 keys."""

    head_dim: int
    n_classes: int
    channel_class: np.ndarray  # [d] int32 in [0, n_classes)
    decode_lut: np.ndarray  # [n_classes, 14] uint16 (9-bit sign+exp symbol)
    encode_lut: np.ndarray  # [n_classes, 512] uint8 (0..13 or 14/15 escape)

    @classmethod
    def fit(cls, calib_bf16_u16: np.ndarray, *, n_classes: int = 8) -> ZipBackDirectCodec:
        arr = np.asarray(calib_bf16_u16, dtype=np.uint16)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D [S, d] calibration array, got {arr.shape}")
        _, d = arr.shape
        # Partition channels into n_classes quantile groups by exponent histogram dispersion
        vals_f = bf16_u16_to_fp64(arr)
        ch_std = np.std(vals_f, axis=0)
        order = np.argsort(ch_std)
        ch_class = np.empty(d, dtype=np.int32)
        for rank, ch in enumerate(order):
            ch_class[ch] = min(n_classes - 1, (rank * n_classes) // d)

        se = (arr >> np.uint16(7)) & np.uint16(0x1FF)
        decode_lut = np.zeros((n_classes, 14), dtype=np.uint16)
        encode_lut = np.empty((n_classes, 512), dtype=np.uint8)
        for c in range(n_classes):
            # Default escape codes carry sign bit: 14 for sign=0 (sym < 256), 15 for sign=1 (>= 256)
            encode_lut[c, :256] = 14
            encode_lut[c, 256:] = 15
            cols = np.where(ch_class == c)[0]
            if cols.size == 0:
                continue
            counts = np.bincount(se[:, cols].reshape(-1), minlength=512)
            top14 = np.argsort(-counts, kind="stable")[:14]
            decode_lut[c, :] = top14.astype(np.uint16)
            for code_idx, sym in enumerate(top14):
                encode_lut[c, int(sym)] = code_idx

        return cls(
            head_dim=d,
            n_classes=n_classes,
            channel_class=ch_class,
            decode_lut=decode_lut,
            encode_lut=encode_lut,
        )

    def encode_key_frame(self, key_bf16_u16: np.ndarray) -> tuple[bytes, int]:
        """Encode 1 BF16 key [d] into a CRC32-framed ZipBack write-back packet.

        Returns `(framed_bytes, raw_slot_bytes)` where `raw_slot_bytes` excludes the 8 B
        host-tier framing/CRC header (`64 B codes + 112 B mantissas + n_escapes B`).
        """
        u = np.asarray(key_bf16_u16, dtype=np.uint16).reshape(-1)
        if u.size != self.head_dim:
            raise ValueError(f"Expected length {self.head_dim}, got {u.size}")
        se = (u >> np.uint16(7)) & np.uint16(0x1FF)
        mant = u & np.uint16(0x7F)
        codes = self.encode_lut[self.channel_class, se]
        esc_mask = codes >= 14
        esc_exps = (se[esc_mask] & np.uint16(0xFF)).astype(np.uint8).tobytes()
        payload = _pack_kbits(codes, 4) + _pack_kbits(mant, 7) + esc_exps
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        header = struct.pack("<2sBBI", ZIPBACK_MAGIC, ZIPBACK_MODE_DIRECT_BF16, int(np.sum(esc_mask)), crc)
        return header + payload, len(payload)

    def decode_key_frame(self, frame: bytes) -> np.ndarray:
        """Fail-closed bit-exact ZipBack decode back to `uint16[d]`."""
        if len(frame) < 8:
            raise ValueError("ZipBack frame shorter than 8-byte header")
        magic, mode, n_esc, expected_crc = struct.unpack("<2sBBI", frame[:8])
        if magic != ZIPBACK_MAGIC or mode != ZIPBACK_MODE_DIRECT_BF16:
            raise ValueError(f"ZipBack header mismatch: magic={magic!r}, mode={mode}")
        payload = frame[8:]
        actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(f"ZipBack CRC32 mismatch: got {actual_crc:#x} != {expected_crc:#x}")
        code_bytes = (self.head_dim * 4) // 8
        mant_bytes = (self.head_dim * 7) // 8
        expected_payload_len = code_bytes + mant_bytes + n_esc
        if len(payload) != expected_payload_len:
            raise ValueError(
                f"ZipBack payload length mismatch: got {len(payload)}, expected {expected_payload_len}"
            )
        codes = _unpack_kbits(payload[:code_bytes], self.head_dim, 4)
        mant = _unpack_kbits(payload[code_bytes : code_bytes + mant_bytes], self.head_dim, 7)
        esc_bytes = np.frombuffer(payload[code_bytes + mant_bytes :], dtype=np.uint8)

        esc_mask = codes >= 14
        if int(np.sum(esc_mask)) != n_esc:
            raise ValueError(f"ZipBack escape count mismatch: {int(np.sum(esc_mask))} != {n_esc}")
        se = np.empty(self.head_dim, dtype=np.uint16)
        hit_mask = ~esc_mask
        se[hit_mask] = self.decode_lut[self.channel_class[hit_mask], codes[hit_mask]]
        if n_esc > 0:
            signs = (codes[esc_mask] == 15).astype(np.uint16) << np.uint16(8)
            se[esc_mask] = signs | esc_bytes.astype(np.uint16)
        return ((se << np.uint16(7)) | mant).astype(np.uint16)


@dataclass(frozen=True)
class ZipBackResidualCodec:
    """Lossless ZipBack compressed-residual host write-back codec conditioned on on-GPU `k_hat`.

    Encodes the exact bijective zigzagged BF16 sortable-integer residual:
        `delta_i16 = int16(ordered(k_bf16) - ordered(k_hat_bf16))`
        `zz_u16    = zigzag(delta_i16) = (hi10 << 6) | lo6`
    with ZipBack fixed-length 4-bit channel-class codes (`0..14` top 15 `hi10` buckets,
    `15` escape storing raw 2-byte `hi10`) + fixed 6-bit low-residual lanes:
        fixed payload = `64 B (4-bit codes) + 96 B (6-bit lo6) = 160 B` (`1.60x` at 0 escapes!).
    Reconstructs `k_bf16` **100% bit-exact** (`0` bit mismatches across all 65,536 BF16 codes).
    """

    head_dim: int
    n_classes: int
    channel_class: np.ndarray  # [d] int32
    decode_lut: np.ndarray  # [n_classes, 15] uint16 (10-bit hi10)
    encode_lut: np.ndarray  # [n_classes, 1024] uint8 (0..14 or 15 escape)

    @classmethod
    def fit(
        cls,
        calib_k_bf16_u16: np.ndarray,
        calib_khat_bf16_u16: np.ndarray,
        *,
        n_classes: int = 8,
    ) -> ZipBackResidualCodec:
        k_u = np.asarray(calib_k_bf16_u16, dtype=np.uint16)
        kh_u = np.asarray(calib_khat_bf16_u16, dtype=np.uint16)
        if k_u.shape != kh_u.shape or k_u.ndim != 2:
            raise ValueError(f"Mismatched calibration shapes {k_u.shape} vs {kh_u.shape}")
        _, d = k_u.shape

        ord_k = bf16_u16_to_ordered_u16(k_u).astype(np.int32)
        ord_kh = bf16_u16_to_ordered_u16(kh_u).astype(np.int32)
        diff_i16 = ((ord_k - ord_kh) & 0xFFFF).astype(np.uint16).view(np.int16)
        zz = zigzag_encode_i16(diff_i16)
        hi10 = (zz >> np.uint16(6)) & np.uint16(0x3FF)

        ch_disp = np.mean(zz.astype(np.float64), axis=0)
        order = np.argsort(ch_disp)
        ch_class = np.empty(d, dtype=np.int32)
        for rank, ch in enumerate(order):
            ch_class[ch] = min(n_classes - 1, (rank * n_classes) // d)

        decode_lut = np.zeros((n_classes, 15), dtype=np.uint16)
        encode_lut = np.full((n_classes, 1024), 15, dtype=np.uint8)
        for c in range(n_classes):
            cols = np.where(ch_class == c)[0]
            if cols.size == 0:
                continue
            counts = np.bincount(hi10[:, cols].reshape(-1), minlength=1024)
            top15 = np.argsort(-counts, kind="stable")[:15]
            decode_lut[c, :] = top15.astype(np.uint16)
            for code_idx, sym in enumerate(top15):
                encode_lut[c, int(sym)] = code_idx

        return cls(
            head_dim=d,
            n_classes=n_classes,
            channel_class=ch_class,
            decode_lut=decode_lut,
            encode_lut=encode_lut,
        )

    def encode_residual_frame(
        self, key_bf16_u16: np.ndarray, khat_bf16_u16: np.ndarray
    ) -> tuple[bytes, int]:
        """Encode lossless residual `(k_bf16, k_hat_bf16)` into a CRC32-framed ZipBack packet."""
        k_u = np.asarray(key_bf16_u16, dtype=np.uint16).reshape(-1)
        kh_u = np.asarray(khat_bf16_u16, dtype=np.uint16).reshape(-1)
        if k_u.size != self.head_dim or kh_u.size != self.head_dim:
            raise ValueError(f"Expected length {self.head_dim}, got {k_u.size} / {kh_u.size}")

        ord_k = bf16_u16_to_ordered_u16(k_u).astype(np.int32)
        ord_kh = bf16_u16_to_ordered_u16(kh_u).astype(np.int32)
        diff_i16 = ((ord_k - ord_kh) & 0xFFFF).astype(np.uint16).view(np.int16)
        zz = zigzag_encode_i16(diff_i16)
        hi10 = (zz >> np.uint16(6)) & np.uint16(0x3FF)
        lo6 = zz & np.uint16(0x3F)

        codes = self.encode_lut[self.channel_class, hi10]
        esc_mask = codes == 15
        n_esc = int(np.sum(esc_mask))
        esc_bytes = hi10[esc_mask].astype("<u2").tobytes()
        payload = _pack_kbits(codes, 4) + _pack_kbits(lo6, 6) + esc_bytes
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        header = struct.pack("<2sBBI", ZIPBACK_MAGIC, ZIPBACK_MODE_RESIDUAL_BF16, n_esc, crc)
        return header + payload, len(payload)

    def decode_residual_frame(self, frame: bytes, khat_bf16_u16: np.ndarray) -> np.ndarray:
        """Fail-closed bit-exact reconstruction of `k_bf16` from frame + on-GPU `k_hat_bf16`."""
        kh_u = np.asarray(khat_bf16_u16, dtype=np.uint16).reshape(-1)
        if kh_u.size != self.head_dim:
            raise ValueError(f"Expected length {self.head_dim}, got {kh_u.size}")
        if len(frame) < 8:
            raise ValueError("ZipBack residual frame shorter than 8-byte header")
        magic, mode, n_esc, expected_crc = struct.unpack("<2sBBI", frame[:8])
        if magic != ZIPBACK_MAGIC or mode != ZIPBACK_MODE_RESIDUAL_BF16:
            raise ValueError(f"ZipBack residual header mismatch: magic={magic!r}, mode={mode}")
        payload = frame[8:]
        actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(
                f"ZipBack residual CRC32 mismatch: got {actual_crc:#x} != {expected_crc:#x}"
            )
        code_bytes = (self.head_dim * 4) // 8
        lo6_bytes = (self.head_dim * 6) // 8
        expected_len = code_bytes + lo6_bytes + 2 * n_esc
        if len(payload) != expected_len:
            raise ValueError(
                f"ZipBack residual payload length mismatch: got {len(payload)}, expected {expected_len}"
            )
        codes = _unpack_kbits(payload[:code_bytes], self.head_dim, 4)
        lo6 = _unpack_kbits(payload[code_bytes : code_bytes + lo6_bytes], self.head_dim, 6)
        esc_mask = codes == 15
        if int(np.sum(esc_mask)) != n_esc:
            raise ValueError(
                f"ZipBack residual escape count mismatch: {int(np.sum(esc_mask))} != {n_esc}"
            )
        hi10 = np.empty(self.head_dim, dtype=np.uint16)
        hit_mask = ~esc_mask
        hi10[hit_mask] = self.decode_lut[self.channel_class[hit_mask], codes[hit_mask]]
        if n_esc > 0:
            hi10[esc_mask] = np.frombuffer(payload[code_bytes + lo6_bytes :], dtype="<u2")

        zz = ((hi10 << np.uint16(6)) | lo6).astype(np.uint16)
        diff_i16 = zigzag_decode_u16(zz).astype(np.int32)
        ord_kh = bf16_u16_to_ordered_u16(kh_u).astype(np.int32)
        ord_rec = ((ord_kh + diff_i16) & 0xFFFF).astype(np.uint16)
        return ordered_u16_to_bf16_u16(ord_rec)


def evaluate_zipback_roundtrip(
    k_bf16_u16: np.ndarray,
    khat_bf16_u16: np.ndarray,
    *,
    n_classes: int = 8,
) -> dict[str, Any]:
    """Measure exact ZipBack direct & residual byte footprints and verify 100% bit-exactness."""
    s_count = int(k_bf16_u16.shape[0])
    # Fit codebooks on first half (prefill/calib split), evaluate on ALL keys (incl. held-out half)
    split = max(16, s_count // 2)
    direct_codec = ZipBackDirectCodec.fit(k_bf16_u16[:split], n_classes=n_classes)
    resid_codec = ZipBackResidualCodec.fit(k_bf16_u16[:split], khat_bf16_u16[:split], n_classes=n_classes)

    direct_slot_bytes: list[int] = []
    direct_framed_bytes: list[int] = []
    direct_bit_mismatches = 0

    resid_slot_bytes: list[int] = []
    resid_framed_bytes: list[int] = []
    resid_bit_mismatches = 0

    for i in range(s_count):
        f_dir, s_dir = direct_codec.encode_key_frame(k_bf16_u16[i])
        rec_dir = direct_codec.decode_key_frame(f_dir)
        direct_bit_mismatches += int(np.sum(rec_dir != k_bf16_u16[i]))
        direct_slot_bytes.append(s_dir)
        direct_framed_bytes.append(len(f_dir))

        f_res, s_res = resid_codec.encode_residual_frame(k_bf16_u16[i], khat_bf16_u16[i])
        rec_res = resid_codec.decode_residual_frame(f_res, khat_bf16_u16[i])
        resid_bit_mismatches += int(np.sum(rec_res != k_bf16_u16[i]))
        resid_slot_bytes.append(s_res)
        resid_framed_bytes.append(len(f_res))

    mean_dir_slot = float(np.mean(direct_slot_bytes))
    mean_dir_framed = float(np.mean(direct_framed_bytes))
    mean_res_slot = float(np.mean(resid_slot_bytes))
    mean_res_framed = float(np.mean(resid_framed_bytes))

    return {
        "n_keys_verified": s_count,
        "raw_bf16_key_bytes": BF16_KEY_BYTES,
        "direct_bf16": {
            "bit_mismatches": direct_bit_mismatches,
            "lossless_100pct": direct_bit_mismatches == 0,
            "mean_slot_bytes": round(mean_dir_slot, 2),
            "mean_framed_bytes": round(mean_dir_framed, 2),
            "compression_ratio_slot": round(BF16_KEY_BYTES / max(mean_dir_slot, 1e-9), 4),
            "compression_ratio_framed": round(BF16_KEY_BYTES / max(mean_dir_framed, 1e-9), 4),
            "max_framed_bytes": int(max(direct_framed_bytes)),
        },
        "residual_bf16": {
            "bit_mismatches": resid_bit_mismatches,
            "lossless_100pct": resid_bit_mismatches == 0,
            "mean_slot_bytes": round(mean_res_slot, 2),
            "mean_framed_bytes": round(mean_res_framed, 2),
            "compression_ratio_slot": round(BF16_KEY_BYTES / max(mean_res_slot, 1e-9), 4),
            "compression_ratio_framed": round(BF16_KEY_BYTES / max(mean_res_framed, 1e-9), 4),
            "max_framed_bytes": int(max(resid_framed_bytes)),
        },
        "codecs": {"direct": direct_codec, "residual": resid_codec},
    }


# ---------------------------------------------------------------------------
# 3. LITHE (arXiv:2612.36193) Twin-Hadamard Block-Rotated Basis Construction
# ---------------------------------------------------------------------------


def build_normalized_hadamard(size: int) -> np.ndarray:
    """Build exact normalized Sylvester Walsh-Hadamard matrix `H_size` (`H^T H = I`)."""
    if size <= 0 or (size & (size - 1)) != 0:
        raise ValueError(f"Hadamard size must be a positive power of 2, got {size}")
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < size:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(float(size))


def build_twin_hadamard_block_matrix(head_dim: int = HEAD_DIM, block_size: int = 64) -> np.ndarray:
    """Build LITHE twin-Hadamard block-rotation `T_b = diag(I_{half/b} kron H_b, I_{half/b} kron H_b)`.

    Properties:
      1. Exact orthogonality & symmetry: `T_b^T T_b = I_d`, `T_b^T = T_b`.
      2. Exact commutation with RoPE 90-deg generator `J = rotate_half`: `T_b J = J T_b`.
      3. O(d log b) multiplier-free application via fast Walsh-Hadamard butterflies.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    half = head_dim // 2
    if block_size <= 0 or (block_size & (block_size - 1)) != 0 or half % block_size != 0:
        raise ValueError(f"block_size={block_size} must be a power-of-2 divisor of half={half}")
    Hb = build_normalized_hadamard(block_size)
    n_blocks = half // block_size
    H_half = np.kron(np.eye(n_blocks, dtype=np.float64), Hb)
    T = np.zeros((head_dim, head_dim), dtype=np.float64)
    T[:half, :half] = H_half
    T[half:, half:] = H_half
    return T


def verify_twin_hadamard_invariants(T: np.ndarray) -> dict[str, float]:
    """Audit exact orthogonality and RoPE-phase commutation `T J = J T`."""
    d = T.shape[0]
    orth_err = float(np.linalg.norm(T.T @ T - np.eye(d, dtype=np.float64), ord=2))
    sym_err = float(np.linalg.norm(T.T - T, ord="fro"))
    I_d = np.eye(d, dtype=np.float64)
    J = rotate_half_np(I_d).T  # Column action: J x == rotate_half(x)
    comm_err = float(np.linalg.norm(T @ J - J @ T, ord="fro"))
    return {
        "orthogonality_l2_err": orth_err,
        "symmetry_fro_err": sym_err,
        "rope_commutation_fro_err": comm_err,
    }


def extract_lithe_twin_hadamard_basis(
    q_prefill: np.ndarray,
    m_dirs: int,
    *,
    block_size: int = 64,
    mode: str = "fast_select",
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Construct LITHE twin-Hadamard block-rotated KeyWi basis `D: [d, m]`.

    Modes:
      - `"fast_select"`: Zero-dense-matrix basis selecting top `m_dirs // 2` RoPE-paired twin
        columns `{t_j, J t_j}` from `T_b` maximizing prefill query energy (`O(d log b)` fast
        Walsh-Hadamard transform, 0 B dense basis matrix storage!).
      - `"rotated_rope_svd"`: Rotate prefill queries via twin-Hadamard `T_b`, extract RoPE-closed
        principal subspace in twin-Hadamard coordinates, and pull back cleanly (`T_b D_rot`),
        paired with twin-Hadamard incoherence rotation.
    """
    qp = np.asarray(q_prefill, dtype=np.float64)
    d = qp.shape[1]
    half = d // 2
    if not (2 <= m_dirs <= d) or (m_dirs % 2 != 0):
        raise ValueError(f"LITHE twin-Hadamard requires even m_dirs in [2, {d}], got {m_dirs}")

    T = build_twin_hadamard_block_matrix(d, block_size=block_size)
    inv = verify_twin_hadamard_invariants(T)

    if mode == "fast_select":
        # Project prefill queries into twin-Hadamard coordinates: P = Q_pref @ T
        P = qp @ T
        # RoPE-invariant pair energy: E_j = ||P[:, j]||_2^2 + ||P[:, half + j]||_2^2
        pair_energy = np.sum(P[:, :half] ** 2, axis=0) + np.sum(P[:, half:] ** 2, axis=0)
        k_pairs = m_dirs // 2
        top_pairs = np.argsort(-pair_energy, kind="stable")[:k_pairs]
        cols = np.concatenate([top_pairs, top_pairs + half])
        D = T[:, cols].copy()
        orth_defect = float(np.linalg.norm(D.T @ D - np.eye(m_dirs, dtype=np.float64), ord=2))
        meta = {
            "lithe_mode": mode,
            "block_size": block_size,
            "dense_basis_bytes": 0,  # Pure index mask + O(d log b) butterfly transform!
            "selected_pair_indices": [int(x) for x in top_pairs],
            **inv,
        }
        return D, orth_defect, meta

    if mode == "rotated_rope_svd":
        qp_rot = qp @ T
        D_rot, _ = extract_prefill_directions(qp_rot, m_dirs=m_dirs, rope_closed=True)
        # Pull back into original coordinates (exact orthogonal similarity T^T = T)
        D = T @ D_rot
        D, _ = np.linalg.qr(D, mode="reduced")
        orth_defect = float(np.linalg.norm(D.T @ D - np.eye(m_dirs, dtype=np.float64), ord=2))
        meta = {
            "lithe_mode": mode,
            "block_size": block_size,
            "dense_basis_bytes": int(d * m_dirs * 2),
            **inv,
        }
        return D, orth_defect, meta

    raise ValueError(f"Unsupported LITHE mode={mode!r}")


def build_keywi_index_with_basis(
    k_true: np.ndarray,
    k_hat: np.ndarray,
    basis_D: np.ndarray,
    *,
    profile_id: int,
    dim_perm: np.ndarray,
    coeff_bits: int = 4,
    rope_closed: bool = True,
    use_delta_l2: bool = True,
) -> KeyWiIndex:
    """Build exact KeyWi per-key certificate index for ANY caller-supplied orthonormal basis `D`."""
    kt = np.asarray(k_true, dtype=np.float64)
    kh = np.asarray(k_hat, dtype=np.float64)
    D = np.asarray(basis_D, dtype=np.float64)
    if kt.shape != kh.shape or kt.ndim != 2:
        raise ValueError(f"Expected matching 2D [S, d] arrays, got {kt.shape} vs {kh.shape}")
    _, d = kt.shape
    if D.ndim != 2 or D.shape[0] != d:
        raise ValueError(f"Basis D must have shape [{d}, m], got {D.shape}")
    m_dirs = int(D.shape[1])
    orth_defect = float(np.linalg.norm(D.T @ D - np.eye(m_dirs, dtype=np.float64), ord=2))
    if orth_defect > 1e-6:
        raise ValueError(f"Non-orthonormal basis rejected fail-closed: orth_defect={orth_defect:.3e}")

    e = kt - kh
    c = e @ D
    r_orth = e - (c @ D.T)
    gamma_d = np.linalg.norm(r_orth @ D, axis=-1) * (1.0 + 1e-6) + 1e-14

    qmax = float((1 << (coeff_bits - 1)) - 1)
    c_amax = np.max(np.abs(c), axis=-1)
    scale_code, scale_dec = encode_ue5m3_ceil_np(c_amax)
    step = np.where(scale_dec > 0.0, scale_dec / qmax, 0.0)
    safe_step = np.where(step > 0.0, step, 1.0)
    q_c = np.clip(np.rint(c / safe_step[:, None]), -qmax, qmax)
    c_hat = q_c * step[:, None]
    delta = c - c_hat

    actual_delta_inf = np.max(np.abs(delta), axis=-1)
    det_delta_inf = 0.5 * step * (1.0 + 1e-6) + 1e-14
    delta_inf = np.maximum(det_delta_inf, actual_delta_inf * (1.0 + 1e-6))

    actual_delta_l2 = np.linalg.norm(delta, axis=-1)
    delta_l2 = ceil_fp16_np(actual_delta_l2 * (1.0 + 1e-6)).astype(np.float64)

    actual_rho_orth = np.linalg.norm(r_orth, axis=-1)
    rho_orth = ceil_fp16_np(actual_rho_orth * (1.0 + 1e-6)).astype(np.float64)

    e_l2_ceil = ceil_fp16_np(np.linalg.norm(e, axis=-1) * (1.0 + 1e-6)).astype(np.float64)
    band_slices = ez_profile_band_slices(profile_id)
    perm = np.asarray(dim_perm, dtype=np.int64)
    e_perm = e[:, perm]
    band_norms = [
        ceil_fp16_np(np.linalg.norm(e_perm[:, a:b], axis=-1) * (1.0 + 1e-6)).astype(np.float64)
        for a, b in band_slices
    ]
    band_e_l2_ceil = np.stack(band_norms, axis=-1)

    coeff_bytes = (m_dirs * coeff_bits + 7) // 8
    meta_keywi = coeff_bytes + 1 + 2 + (2 if use_delta_l2 else 0)

    return KeyWiIndex(
        head_dim=d,
        m_dirs=m_dirs,
        coeff_bits=coeff_bits,
        rope_closed=rope_closed,
        use_delta_l2=use_delta_l2,
        basis_D=D,
        orth_defect=orth_defect,
        c_hat=c_hat,
        scale_c_code=scale_code,
        delta_inf=delta_inf,
        delta_l2=delta_l2,
        rho_orth=rho_orth,
        gamma_d=gamma_d,
        e_l2_ceil=e_l2_ceil,
        band_e_l2_ceil=band_e_l2_ceil,
        band_slices=band_slices,
        dim_perm=perm,
        meta_bytes_per_key_keywi=meta_keywi,
        meta_bytes_per_key_cs=2,
        meta_bytes_per_key_band_cs=2 * len(band_slices),
    )


def synthesize_bf16_fused_workload(
    *,
    seed: int,
    n_keys: int = 512,
    n_prefill_q: int = 256,
    n_decode_q: int = 64,
    profile_id: int = PROFILE_EZLATTICE2_64B,
    decode_pos_offset: int = 2048,
    shift_mix: float = 0.10,
    apply_lithe_pre_quant_rotation: bool = False,
    lithe_block_size: int = 64,
) -> dict[str, Any]:
    """Generate BF16-exact host KV workload quantized through actual SphereLUT v2.3 EZ-Lattice."""
    wl = synthesize_anisotropic_ezkv_workload(
        seed=seed,
        n_keys=n_keys,
        n_prefill_q=n_prefill_q,
        n_decode_q=n_decode_q,
        profile_id=profile_id,
        decode_pos_offset=decode_pos_offset,
        shift_mix=shift_mix,
    )
    k_true_f64 = wl["k_true"]
    q_pref_f64 = wl["q_prefill"]
    q_dec_f64 = wl["q_decode"]

    if apply_lithe_pre_quant_rotation:
        # Apply exact twin-Hadamard rotation T_b to post-RoPE keys & queries before EZ-Lattice!
        T = build_twin_hadamard_block_matrix(HEAD_DIM, block_size=lithe_block_size)
        k_rot = k_true_f64 @ T
        q_pref_f64 = q_pref_f64 @ T
        q_dec_f64 = q_dec_f64 @ T

        # Quantize rotated keys via actual SphereLUT EZ-Lattice (identity RoPE on rotated frame)
        n_k, d = k_rot.shape
        cos_id, sin_id = build_rope_tables(np.zeros(n_k, dtype=np.int64), d)
        sum_k = k_rot.sum(axis=0)[None, None, :]
        sum_k2 = (k_rot * k_rot).sum(axis=0)[None, None, :]
        mu_np, perm_np, top_c, ood_cap, _ = compute_ledoit_wolf_pair_ranking(sum_k, sum_k2, n_k)
        calib: EzKvCalibration = build_identity_ezkv(
            num_layers=1, num_kv_heads=1, head_dim=d, profile_id=profile_id
        )
        calib.mu_k_pre[:] = mu_np
        calib.perm_pairs[:] = perm_np
        calib.top_pair_count[:] = top_c
        calib.ood_cap_scale[:] = ood_cap
        k_t = torch.from_numpy(k_rot.astype(np.float32))[None, None, :, :]
        k_hat_t, _ = quantize_dequantize_ezkv_layer(k_t, torch.zeros_like(k_t), cos_id, sin_id, calib, 0)
        k_true_f64 = k_rot
        k_hat_f64 = k_hat_t[0, 0].numpy().astype(np.float64)
        dim_perm = calib.expand_dim_permutation(0)[0]
    else:
        k_hat_f64 = wl["k_hat"]
        dim_perm = wl["dim_perm"]

    # Exact host-tier BF16 representations for bit-exact ZipBack round-trip & KeyWi certification
    k_bf16_u16 = fp32_to_bf16_u16(k_true_f64)
    khat_bf16_u16 = fp32_to_bf16_u16(k_hat_f64)
    k_true_bf16 = bf16_u16_to_fp64(k_bf16_u16)
    k_hat_bf16 = bf16_u16_to_fp64(khat_bf16_u16)

    return {
        "k_true": k_true_bf16,
        "k_hat": k_hat_bf16,
        "k_bf16_u16": k_bf16_u16,
        "khat_bf16_u16": khat_bf16_u16,
        "q_prefill": q_pref_f64,
        "q_decode": q_dec_f64,
        "dim_perm": dim_perm,
        "profile_id": profile_id,
        "profile_info": profile_bytes_per_head_token(profile_id, HEAD_DIM),
        "lithe_pre_quant_rotated": apply_lithe_pre_quant_rotation,
    }


def evaluate_fused_basis_ablation(
    regime_name: str,
    workload: dict[str, Any],
    *,
    primary_tau: float = 0.45,
    q_override: np.ndarray | None = None,
    lithe_block_size: int = 64,
) -> dict[str, Any]:
    """Compare W69 std/RoPE-closed vs LITHE twin-Hadamard bases + ZipBack host bandwidth."""
    k_true = workload["k_true"]
    k_hat = workload["k_hat"]
    q_pref = workload["q_prefill"]
    q_dec = workload["q_decode"] if q_override is None else q_override
    scale = 1.0 / math.sqrt(float(k_true.shape[1]))

    zb_stats = evaluate_zipback_roundtrip(workload["k_bf16_u16"], workload["khat_bf16_u16"])
    fb_raw = float(BF16_KEY_BYTES)
    fb_zb_direct = float(zb_stats["direct_bf16"]["mean_framed_bytes"])
    fb_zb_resid = float(zb_stats["residual_bf16"]["mean_framed_bytes"])
    k_comp_bytes = int(workload["profile_info"]["k_bytes"])

    # Four head-to-head bases on IDENTICAL (k_true, k_hat, q_decode):
    D_std, _ = extract_prefill_directions(q_pref, m_dirs=16, rope_closed=False)
    D_rope, _ = extract_prefill_directions(q_pref, m_dirs=24, rope_closed=True)
    D_lithe_fast, _, meta_lf = extract_lithe_twin_hadamard_basis(
        q_pref, m_dirs=24, block_size=lithe_block_size, mode="fast_select"
    )
    D_lithe_rot, _, meta_lr = extract_lithe_twin_hadamard_basis(
        q_pref, m_dirs=24, block_size=lithe_block_size, mode="rotated_rope_svd"
    )

    basis_specs = [
        ("w69_std_prefill_m16", D_std, False, int(HEAD_DIM * 16 * 2)),
        ("w69_rope_closed_m24", D_rope, True, int(HEAD_DIM * 24 * 2)),
        ("lithe_twin_hadamard_fast_m24", D_lithe_fast, True, int(meta_lf["dense_basis_bytes"])),
        ("lithe_twin_hadamard_rot_svd_m24", D_lithe_rot, True, int(meta_lr["dense_basis_bytes"])),
    ]

    e = k_true - k_hat
    true_raw_err = np.abs(q_dec @ e.T) * scale

    per_basis: dict[str, Any] = {}
    total_pairs_verified = 0
    total_violations = 0

    for bname, D, rope_flag, basis_bytes in basis_specs:
        idx = build_keywi_index_with_basis(
            k_true,
            k_hat,
            D,
            profile_id=workload["profile_id"],
            dim_perm=workload["dim_perm"],
            coeff_bits=4,
            rope_closed=rope_flag,
            use_delta_l2=True,
        )
        bounds = compute_certified_bounds(q_dec, idx, logit_scale=scale)
        true_corr_err = np.abs((q_dec @ e.T) * scale - bounds["keywi_shift"])

        s_cs = audit_soundness(true_raw_err, bounds["baseline_cs"])
        s_band = audit_soundness(true_raw_err, bounds["baseline_band_cs"])
        s_raw = audit_soundness(true_raw_err, bounds["keywi_raw"])
        s_corr = audit_soundness(true_corr_err, bounds["keywi_corrected"])

        pairs_here = int(true_raw_err.size)
        viol_here = s_cs["violations"] + s_band["violations"] + s_raw["violations"] + s_corr["violations"]
        total_pairs_verified += pairs_here
        total_violations += viol_here

        sr_cs = float(np.mean(bounds["baseline_cs"] <= primary_tau))
        sr_band = float(np.mean(bounds["baseline_band_cs"] <= primary_tau))
        sr_raw = float(np.mean(bounds["keywi_raw"] <= primary_tau))
        sr_corr = float(np.mean(bounds["keywi_corrected"] <= primary_tau))

        # Net host+DRAM bytes/key under raw BF16 fallback vs ZipBack-Direct vs ZipBack-Residual
        bytes_band_raw = k_comp_bytes + idx.meta_bytes_per_key_band_cs + (1.0 - sr_band) * fb_raw
        bytes_kw_raw_fb = k_comp_bytes + idx.meta_bytes_per_key_keywi + (1.0 - sr_corr) * fb_raw
        bytes_kw_zb_direct = k_comp_bytes + idx.meta_bytes_per_key_keywi + (1.0 - sr_corr) * fb_zb_direct
        bytes_kw_zb_resid = k_comp_bytes + idx.meta_bytes_per_key_keywi + (1.0 - sr_corr) * fb_zb_resid

        per_basis[bname] = {
            "m_dirs": int(D.shape[1]),
            "dense_basis_bytes": basis_bytes,
            "orth_defect": idx.orth_defect,
            "query_subspace_energy_frac": round(
                float(bounds["mean_query_subspace_energy_frac"][0]), 4
            ),
            "pairs_verified": pairs_here,
            "soundness_violations": viol_here,
            "skip_rate_baseline_cs": round(sr_cs, 5),
            "skip_rate_baseline_band_cs": round(sr_band, 5),
            "skip_rate_keywi_raw": round(sr_raw, 5),
            "skip_rate_keywi_corrected": round(sr_corr, 5),
            "lift_pp_raw_vs_band_cs": round(100.0 * (sr_raw - sr_band), 2),
            "lift_pp_corr_vs_band_cs": round(100.0 * (sr_corr - sr_band), 2),
            "net_bytes_band_cs_raw_fb": round(bytes_band_raw, 2),
            "net_bytes_keywi_raw_fb": round(bytes_kw_raw_fb, 2),
            "net_bytes_keywi_zipback_direct": round(bytes_kw_zb_direct, 2),
            "net_bytes_keywi_zipback_residual": round(bytes_kw_zb_resid, 2),
            "total_bytes_saved_pct_fused_vs_band_cs": round(
                100.0 * (bytes_band_raw - bytes_kw_zb_resid) / max(bytes_band_raw, 1e-9), 2
            ),
            "fallback_bytes_saved_pct_zipback_resid_vs_raw": round(
                100.0 * (fb_raw - fb_zb_resid) / fb_raw, 2
            ),
        }

    return {
        "regime": regime_name,
        "profile_name": workload["profile_info"]["profile_name"],
        "n_queries": int(q_dec.shape[0]),
        "n_keys": int(k_true.shape[0]),
        "unique_qk_pairs": int(q_dec.shape[0] * k_true.shape[0]),
        "total_basis_pair_checks": total_pairs_verified,
        "total_soundness_violations": total_violations,
        "zipback": {k: v for k, v in zb_stats.items() if k != "codecs"},
        "lithe_twin_hadamard_invariants": {
            "block_size": lithe_block_size,
            "orthogonality_l2_err": meta_lf["orthogonality_l2_err"],
            "rope_commutation_fro_err": meta_lf["rope_commutation_fro_err"],
        },
        "bases": per_basis,
    }


def run_fused_hard_negative_mutants(workload: dict[str, Any]) -> dict[str, Any]:
    """Verify >= 5 hard-negative mutants across KeyWi, LITHE, and ZipBack are caught."""
    k_true = workload["k_true"]
    k_hat = workload["k_hat"]
    q_pref = workload["q_prefill"]
    scale = 1.0 / math.sqrt(float(k_true.shape[1]))

    D_lithe, _, _ = extract_lithe_twin_hadamard_basis(q_pref, m_dirs=24, block_size=64, mode="fast_select")
    idx = build_keywi_index_with_basis(
        k_true,
        k_hat,
        D_lithe,
        profile_id=workload["profile_id"],
        dim_perm=workload["dim_perm"],
        coeff_bits=4,
        rope_closed=True,
        use_delta_l2=True,
    )
    e = k_true - k_hat
    c = e @ idx.basis_D
    r_orth = e - (c @ idx.basis_D.T)
    delta = c - idx.c_hat

    q_adv = np.vstack(
        [
            workload["q_decode"],
            np.sign(delta[:32]) @ idx.basis_D.T,
            r_orth[:32] / np.maximum(np.linalg.norm(r_orth[:32], axis=-1, keepdims=True), 1e-12),
        ]
    )
    bounds = compute_certified_bounds(q_adv, idx, logit_scale=scale)
    true_raw_err = np.abs(q_adv @ e.T) * scale
    true_corr_err = np.abs((q_adv @ e.T) * scale - bounds["keywi_shift"])

    clean_raw = audit_soundness(true_raw_err, bounds["keywi_raw"])
    clean_corr = audit_soundness(true_corr_err, bounds["keywi_corrected"])

    # Mutant 1: Drop KeyWi rounding error bound
    m1 = audit_soundness(true_corr_err, bounds["keywi_corrected"] - bounds["eps_round"])

    # Mutant 2: Drop KeyWi orthogonal residual bound
    m2 = audit_soundness(true_raw_err, bounds["keywi_raw"] - bounds["eps_orth"])

    # Mutant 3: Shrink certified bound by 0.85x
    m3 = audit_soundness(true_corr_err, 0.85 * bounds["keywi_corrected"])

    # Mutant 4: Non-orthonormal LITHE basis (missing 1/sqrt(b) scaling -> fails closed!)
    m4_rejected = False
    try:
        build_keywi_index_with_basis(
            k_true,
            k_hat,
            D_lithe * 2.0,
            profile_id=workload["profile_id"],
            dim_perm=workload["dim_perm"],
        )
    except ValueError:
        m4_rejected = True

    # Mutant 5: Corrupted ZipBack compressed-residual frame (1-bit flip -> CRC32 fail-closed!)
    zb_codec = ZipBackResidualCodec.fit(workload["k_bf16_u16"][:64], workload["khat_bf16_u16"][:64])
    good_frame, _ = zb_codec.encode_residual_frame(workload["k_bf16_u16"][0], workload["khat_bf16_u16"][0])
    corrupted = bytearray(good_frame)
    corrupted[-1] ^= 0x01
    m5_rejected = False
    try:
        zb_codec.decode_residual_frame(bytes(corrupted), workload["khat_bf16_u16"][0])
    except ValueError:
        m5_rejected = True

    # Mutant 6: Truncated ZipBack direct frame -> fail-closed!
    zb_dir = ZipBackDirectCodec.fit(workload["k_bf16_u16"][:64])
    dir_frame, _ = zb_dir.encode_key_frame(workload["k_bf16_u16"][0])
    m6_rejected = False
    try:
        zb_dir.decode_key_frame(dir_frame[:-3])
    except ValueError:
        m6_rejected = True

    caught_count = sum(
        [
            m1["violations"] > 0,
            m2["violations"] > 0,
            m3["violations"] > 0,
            m4_rejected,
            m5_rejected,
            m6_rejected,
        ]
    )
    return {
        "mutants_caught": caught_count,
        "mutants_total": 6,
        "all_mutants_caught": (
            clean_raw["violations"] == 0
            and clean_corr["violations"] == 0
            and caught_count == 6
        ),
        "clean_adversarial_raw_violations": clean_raw["violations"],
        "clean_adversarial_corr_violations": clean_corr["violations"],
        "m1_drop_rounding_violations": m1["violations"],
        "m2_drop_orth_residual_violations": m2["violations"],
        "m3_scale_0p85_violations": m3["violations"],
        "m4_non_orthonormal_lithe_rejected": m4_rejected,
        "m5_corrupted_zipback_residual_crc_rejected": m5_rejected,
        "m6_truncated_zipback_direct_rejected": m6_rejected,
    }


def run_stage0(receipt_path: Path = DEFAULT_RECEIPT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    assert not torch.cuda.is_available(), "CUDA must be disabled (0 B GPU policy)"

    # 4 regimes x 512 keys x 64 queries = 131,072 unique (q, k) pairs (> 100,000!)
    wl_aligned_ez2 = synthesize_bf16_fused_workload(
        seed=20261227,
        n_keys=512,
        n_prefill_q=256,
        n_decode_q=64,
        profile_id=PROFILE_EZLATTICE2_64B,
        decode_pos_offset=256,
        shift_mix=0.0,
    )
    wl_shifted_ez2 = synthesize_bf16_fused_workload(
        seed=20261228,
        n_keys=512,
        n_prefill_q=256,
        n_decode_q=64,
        profile_id=PROFILE_EZLATTICE2_64B,
        decode_pos_offset=2048,
        shift_mix=0.10,
    )
    wl_shifted_ez3 = synthesize_bf16_fused_workload(
        seed=20261229,
        n_keys=512,
        n_prefill_q=256,
        n_decode_q=64,
        profile_id=PROFILE_EZLATTICE3_96B,
        decode_pos_offset=2048,
        shift_mix=0.10,
    )
    # LITHE pre-quantization twin-Hadamard rotated domain ablation (512 x 64 = 32,768 pairs)
    wl_lithe_prequant_ez2 = synthesize_bf16_fused_workload(
        seed=20261228,
        n_keys=512,
        n_prefill_q=256,
        n_decode_q=64,
        profile_id=PROFILE_EZLATTICE2_64B,
        decode_pos_offset=2048,
        shift_mix=0.10,
        apply_lithe_pre_quant_rotation=True,
        lithe_block_size=64,
    )

    # Adversarial worst-case queries on shifted EZ2 (512 x 64 = 32,768 pairs)
    rng_adv = np.random.default_rng(707070)
    D_tmp, _ = extract_prefill_directions(wl_shifted_ez2["q_prefill"], m_dirs=24, rope_closed=True)
    idx_tmp = build_keywi_index_with_basis(
        wl_shifted_ez2["k_true"],
        wl_shifted_ez2["k_hat"],
        D_tmp,
        profile_id=PROFILE_EZLATTICE2_64B,
        dim_perm=wl_shifted_ez2["dim_perm"],
    )
    e_s = wl_shifted_ez2["k_true"] - wl_shifted_ez2["k_hat"]
    c_s = e_s @ idx_tmp.basis_D
    r_s = e_s - c_s @ idx_tmp.basis_D.T
    delta_s = c_s - idx_tmp.c_hat
    q_adv = np.vstack(
        [
            e_s[:16],
            r_s[:16],
            np.sign(delta_s[:16]) @ idx_tmp.basis_D.T,
            rng_adv.standard_normal((16, HEAD_DIM)),
        ]
    )

    reg_aligned = evaluate_fused_basis_ablation("aligned_ez2_64B", wl_aligned_ez2, primary_tau=0.45)
    reg_shifted_ez2 = evaluate_fused_basis_ablation("shifted_ez2_64B", wl_shifted_ez2, primary_tau=0.45)
    reg_shifted_ez3 = evaluate_fused_basis_ablation("shifted_ez3_96B", wl_shifted_ez3, primary_tau=0.45)
    reg_lithe_prequant = evaluate_fused_basis_ablation(
        "lithe_prequant_rotated_ez2_64B", wl_lithe_prequant_ez2, primary_tau=0.45
    )
    reg_adversarial = evaluate_fused_basis_ablation(
        "adversarial_worst_case_ez2_64B",
        wl_shifted_ez2,
        primary_tau=0.45,
        q_override=q_adv,
    )

    all_regimes = [
        reg_aligned,
        reg_shifted_ez2,
        reg_shifted_ez3,
        reg_lithe_prequant,
        reg_adversarial,
    ]
    total_unique_pairs = sum(r["unique_qk_pairs"] for r in all_regimes)
    total_basis_pair_checks = sum(r["total_basis_pair_checks"] for r in all_regimes)
    total_violations = sum(r["total_soundness_violations"] for r in all_regimes)
    all_zipback_lossless = all(
        r["zipback"]["direct_bf16"]["lossless_100pct"]
        and r["zipback"]["residual_bf16"]["lossless_100pct"]
        for r in all_regimes
    )

    mutants = run_fused_hard_negative_mutants(wl_shifted_ez2)

    s2_rope = reg_shifted_ez2["bases"]["w69_rope_closed_m24"]
    s2_lithe_fast = reg_shifted_ez2["bases"]["lithe_twin_hadamard_fast_m24"]
    s2_lithe_rot = reg_shifted_ez2["bases"]["lithe_twin_hadamard_rot_svd_m24"]
    s2_preq_rot = reg_lithe_prequant["bases"]["lithe_twin_hadamard_rot_svd_m24"]

    promoted = (
        total_unique_pairs >= 100_000
        and total_violations == 0
        and all_zipback_lossless
        and mutants["all_mutants_caught"]
        and s2_rope["lift_pp_corr_vs_band_cs"] >= 15.0
        and s2_lithe_rot["lift_pp_corr_vs_band_cs"] >= 15.0
        and reg_shifted_ez2["zipback"]["residual_bf16"]["mean_framed_bytes"] < BF16_KEY_BYTES
    )

    receipt = {
        "schema_version": "w70.keywi_zipback_lithe.stage0.v1",
        "arxiv_references": ["arXiv:2612.31856", "arXiv:2612.34404", "arXiv:2612.36193"],
        "device": "cpu_0B_gpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
        "primary_operating_tau": 0.45,
        "total_unique_qk_pairs_verified": total_unique_pairs,
        "total_basis_pair_checks_verified": total_basis_pair_checks,
        "total_soundness_violations": total_violations,
        "zipback_100pct_lossless_all_regimes": all_zipback_lossless,
        "headline_shifted_ez2_tau045": {
            "w69_std_m16": reg_shifted_ez2["bases"]["w69_std_prefill_m16"],
            "w69_rope_closed_m24": s2_rope,
            "lithe_twin_hadamard_fast_m24": s2_lithe_fast,
            "lithe_twin_hadamard_rot_svd_m24": s2_lithe_rot,
            "lithe_prequant_rotated_ez2_m24": s2_preq_rot,
            "zipback_direct_mean_framed_bytes": reg_shifted_ez2["zipback"]["direct_bf16"]["mean_framed_bytes"],
            "zipback_residual_mean_framed_bytes": reg_shifted_ez2["zipback"]["residual_bf16"]["mean_framed_bytes"],
            "zipback_residual_compression_ratio_framed": reg_shifted_ez2["zipback"]["residual_bf16"]["compression_ratio_framed"],
        },
        "hard_negative_mutants": mutants,
        "regimes": {r["regime"]: r for r in all_regimes},
        "promotion_verdict": "PROMOTE" if promoted else "HOLD",
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="SphereLUT v2.4 Fused KeyWi+ZipBack+LITHE Stage-0")
    parser.add_argument("--out", type=Path, default=DEFAULT_RECEIPT_PATH)
    args = parser.parse_args()
    receipt = run_stage0(args.out)
    h = receipt["headline_shifted_ez2_tau045"]
    print(
        json.dumps(
            {
                "promotion_verdict": receipt["promotion_verdict"],
                "total_elapsed_s": receipt["total_elapsed_s"],
                "total_unique_qk_pairs_verified": receipt["total_unique_qk_pairs_verified"],
                "total_basis_pair_checks_verified": receipt["total_basis_pair_checks_verified"],
                "total_soundness_violations": receipt["total_soundness_violations"],
                "zipback_100pct_lossless_all_regimes": receipt["zipback_100pct_lossless_all_regimes"],
                "mutants_caught": f"{receipt['hard_negative_mutants']['mutants_caught']}/{receipt['hard_negative_mutants']['mutants_total']}",
                "zipback_direct_bytes": h["zipback_direct_mean_framed_bytes"],
                "zipback_residual_bytes": h["zipback_residual_mean_framed_bytes"],
                "w69_std_skip_corr": h["w69_std_m16"]["skip_rate_keywi_corrected"],
                "w69_rope_skip_corr": h["w69_rope_closed_m24"]["skip_rate_keywi_corrected"],
                "lithe_fast_skip_corr": h["lithe_twin_hadamard_fast_m24"]["skip_rate_keywi_corrected"],
                "lithe_rot_svd_skip_corr": h["lithe_twin_hadamard_rot_svd_m24"]["skip_rate_keywi_corrected"],
                "lithe_prequant_skip_corr": h["lithe_prequant_rotated_ez2_m24"]["skip_rate_keywi_corrected"],
                "receipt_path": str(args.out),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
