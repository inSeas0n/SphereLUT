"""Track 71-S: SphereLUT v2.4 Fused KeyWi (m=24) + ZipBack + LITHE Lean 4.36.0 & C++20 AVX-512 Suite.

Verifies:
  1. Pure-Init Lean 4.36.0 `lake build` (`ZipBackLitheProof` Theorem Family T9a-T9d, `SphereLUT`,
     `Challenge.lean` `#guard_msgs` axiom pins <= {propext, Classical.choice, Quot.sound},
     zero Mathlib/sorry/native_decide, zero axioms on concrete witness).
  2. All 3/3 failing `by decide` negative controls under `lean/neg/neg_zipback_lithe_*.lean`
     (`rc = 1` with `decide` falsity).
  3. Header-only C++20 AVX-512 + scalar `runtime/ezkv_zipback_lithe_v24.hpp` compiled under
     MSVC `/O2 /arch:AVX512 /std:c++20 /W4 /WX` (0 warnings, 0 B GPU) and verified against
     `scripts/w70_keywi_zipback_lithe_stage0.py`:
       - `sizeof(KeyWiMeta24) == 17`, `alignof(KeyWiMeta24) == 1`, zero ceiling under-bounds
       - 0 soundness violations & 0 false skips across >= 32,768 shifted + adversarial `(q, k)`
         pairs for BOTH `m=24` RoPE-closed KeyWi AND zero-basis `LITHE` Twin-Hadamard
       - Exact `0.0` AVX-512 vs scalar diff across `prepare_query24`, `score_key24`, `fwht128_lithe`
         (both `double` and `float`)
       - Exact `orth_defect == 0.0` and `||T J - J T||_F == 0.0` for `fwht128_lithe` with trivial
         and arbitrary 64-bit Twin-Hadamard sign masks (`0 B` dense basis DRAM)
       - 100% bit-exact lossless FP16/BF16 round-trip across ALL keys + exhaustive all-65,536
         `uint16_t` sweep (`0` bit mismatches!) + fail-closed CRC32/truncation/trailing-garbage
         hard-negative rejection
       - All edge regressions (sub-threshold UE5M3 `(1..2)*2^-19`, `> 7680` overflow fail-closed,
         cancelling Walsh-Hadamard query, `NaN`/`Inf` fail-closed) + 6/6 hard-negative mutants
       - Emits paired CPU throughput & DRAM-savings receipt
         `out/w71_zipback_lithe_cpp_lean_receipt.json` (100% LF, strictly 0 B GPU).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HIPPO_TELEMETRY", "0")
os.environ.setdefault("CONNECTOME_DISABLE_LEDGER", "1")
os.environ.setdefault("ELAN_NO_UPDATE", "1")
os.environ.setdefault("PYTHONUTF8", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"
RUNTIME_DIR = REPO_ROOT / "runtime"
RECEIPT_PATH = REPO_ROOT / "out" / "w71_zipback_lithe_cpp_lean_receipt.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lattice_llm.ezkv_codec import (  # noqa: E402
    PROFILE_EZLATTICE2_64B,
    PROFILE_EZLATTICE3_96B,
)
from scripts.w69_keywi_kv_cert_stage0 import (  # noqa: E402
    HEAD_DIM,
    compute_certified_bounds,
    extract_prefill_directions,
)
from scripts.w70_keywi_zipback_lithe_stage0 import (  # noqa: E402
    BF16_KEY_BYTES,
    build_keywi_index_with_basis,
    extract_lithe_twin_hadamard_basis,
    synthesize_bf16_fused_workload,
)

T9_THEOREMS: tuple[str, ...] = (
    "ZipBackLithe.zipback_xor_residual_roundtrip_exact",
    "ZipBackLithe.zipback_bitplane_split_exact",
    "ZipBackLithe.zipback_fallback_lane_exact",
    "ZipBackLithe.lithe_hadamard_ortho_exact",
    "ZipBackLithe.lithe_twin_sign_ortho_exact",
    "ZipBackLithe.fused_keywi_zipback_soundness_gate",
    "ZipBackLithe.zipback_lithe_concrete_non_vacuity_witness",
)

NEG_T9_FILES: tuple[str, ...] = (
    "neg/neg_zipback_lithe_01_lossy_bitplane_drop.lean",
    "neg/neg_zipback_lithe_02_non_ortho_hadamard.lean",
    "neg/neg_zipback_lithe_03_skip_without_fallback.lean",
)

FORBIDDEN_AXIOMS: tuple[str, ...] = (
    "sorryAx",
    "Lean.ofReduceBool",
    "Lean.trustCompiler",
)

CPP_HARNESS_SOURCE = r"""
#include "ezkv_zipback_lithe_v24.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace spherelut::zipback_lithe;

namespace {

template <typename T>
bool read_exact(std::ifstream& in, T* dst, std::size_t count) {
    return static_cast<bool>(
        in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count * sizeof(T)))
    );
}

template <typename T>
bool write_exact(std::ofstream& out, const T* src, std::size_t count) {
    return static_cast<bool>(
        out.write(reinterpret_cast<const char*>(src), static_cast<std::streamsize>(count * sizeof(T)))
    );
}

double dot128_f64(const double* a, const double* b) noexcept {
    double acc = 0.0;
    for (int j = 0; j < kHeadDim; ++j) acc += a[j] * b[j];
    return acc;
}

struct LitheSelfTest {
    bool ok = false;
    double orth_err_trivial = 0.0;
    double orth_err_signed = 0.0;
    double rope_comm_err_trivial = 0.0;
    double rope_comm_err_signed = 0.0;
    double max_avx_vs_scalar_f64 = 0.0;
    double max_avx_vs_scalar_f32 = 0.0;
};

struct ZipBackSelfTest {
    bool exhaustive_65536_ok = false;
    int all_keys_fp16_mismatches = 0;
    int all_keys_bf16_mismatches = 0;
    bool all_bitflips_rejected = false;
    bool all_truncations_rejected = false;
    bool trailing_garbage_rejected = false;
    bool canonical_bitmap_rejected = false;
    bool oob_zrun_rejected = false;
    double mean_framed_bytes_fp16 = 0.0;
    double mean_framed_bytes_bf16 = 0.0;
    int max_framed_bytes_fp16 = 0;
    int max_framed_bytes_bf16 = 0;
    double encode_ns_per_key = 0.0;
    double decode_ns_per_key = 0.0;
};

struct EdgeRegressions24 {
    bool subthreshold_ue5m3_sweep_ok = false;
    bool subthreshold_e2e_ok = false;
    bool overflow_fail_closed_ok = false;
    bool walsh_cancel_ok = false;
    bool nan_inf_fail_closed_ok = false;
    double walsh_max_avx_vs_scalar_u = 0.0;
    double walsh_max_avx_vs_scalar_eps = 0.0;
    int walsh_violations_scalar = 0;
    int walsh_violations_avx512 = 0;
};

bool self_test_codecs() {
    for (int i = 0; i < 4096; ++i) {
        const double v = (i == 0) ? 0.0 : std::pow(10.0, -4.5 + 8.5 * (static_cast<double>(i) / 4095.0));
        const uint16_t h = float_to_fp16_ceil(v);
        const double h_dec = static_cast<double>(fp16_to_float(h));
        if (v <= 65504.0 && h_dec < v) return false;
        if (fp16_to_float(h) != fp16_to_float_scalar(h)) return false;

        if (v <= 7680.0) {
            const uint8_t u = encode_ue5m3_ceil(v);
            const double u_dec = static_cast<double>(decode_ue5m3_scale(u));
            if (u_dec < v) return false;
        }
    }
    int8_t q_in[kDirs24];
    int8_t q_out[kDirs24];
    uint8_t packed[12];
    for (int i = 0; i < kDirs24; ++i) {
        q_in[i] = static_cast<int8_t>((i % 15) - 7);
    }
    pack_c_hat24_4bit(q_in, packed);
    unpack_c_hat24_4bit_int(packed, q_out);
    for (int i = 0; i < kDirs24; ++i) {
        if (q_in[i] != q_out[i]) return false;
    }
    return true;
}

LitheSelfTest run_lithe_self_test() {
    LitheSelfTest st{};
    const uint64_t masks_in[2] = {0ULL, 0xA55A1234DEADBEEFULL};
    const uint64_t masks_out[2] = {0ULL, 0x5AA5F00DCAFEBABEULL};

    double orth_errs[2] = {0.0, 0.0};
    double comm_errs[2] = {0.0, 0.0};

    for (int m = 0; m < 2; ++m) {
        const uint64_t sin_m = masks_in[m];
        const uint64_t sout_m = masks_out[m];

        // Materialize explicit 128x128 operator T by applying fwht128_lithe to e_0..e_127
        std::vector<double> T_cols(static_cast<std::size_t>(kHeadDim) * kHeadDim, 0.0);
        for (int c = 0; c < kHeadDim; ++c) {
            double e_d[kHeadDim]{};
            float e_f[kHeadDim]{};
            e_d[c] = 1.0;
            e_f[c] = 1.0f;

            double ys_d[kHeadDim]{};
            double ya_d[kHeadDim]{};
            float ys_f[kHeadDim]{};
            float ya_f[kHeadDim]{};
            fwht128_lithe_scalar(e_d, ys_d, sin_m, sout_m);
            fwht128_lithe_avx512(e_d, ya_d, sin_m, sout_m);
            fwht128_lithe_scalar(e_f, ys_f, sin_m, sout_m);
            fwht128_lithe_avx512(e_f, ya_f, sin_m, sout_m);

            for (int r = 0; r < kHeadDim; ++r) {
                st.max_avx_vs_scalar_f64 = std::max(st.max_avx_vs_scalar_f64, std::abs(ya_d[r] - ys_d[r]));
                st.max_avx_vs_scalar_f32 = std::max(
                    st.max_avx_vs_scalar_f32, static_cast<double>(std::abs(ya_f[r] - ys_f[r]))
                );
                T_cols[static_cast<std::size_t>(c) * kHeadDim + static_cast<std::size_t>(r)] = ya_d[r];
            }
        }

        // Exact ||T^T T - I_128||_F
        double orth_sq = 0.0;
        for (int i = 0; i < kHeadDim; ++i) {
            for (int j = 0; j < kHeadDim; ++j) {
                const double dot = dot128_f64(
                    T_cols.data() + static_cast<std::size_t>(i) * kHeadDim,
                    T_cols.data() + static_cast<std::size_t>(j) * kHeadDim
                );
                const double diff = dot - ((i == j) ? 1.0 : 0.0);
                orth_sq += diff * diff;
            }
        }
        orth_errs[m] = std::sqrt(orth_sq);

        // Exact ||T J - J T||_F via rotate_half action on e_c
        double comm_sq = 0.0;
        for (int c = 0; c < kHeadDim; ++c) {
            double je[kHeadDim]{};
            if (c < kHalfDim) {
                je[c + kHalfDim] = 1.0;
            } else {
                je[c - kHalfDim] = -1.0;
            }
            double t_je[kHeadDim]{};
            fwht128_lithe_avx512(je, t_je, sin_m, sout_m);

            const double* t_ec = T_cols.data() + static_cast<std::size_t>(c) * kHeadDim;
            double j_tec[kHeadDim]{};
            for (int r = 0; r < kHalfDim; ++r) {
                j_tec[r] = -t_ec[r + kHalfDim];
                j_tec[r + kHalfDim] = t_ec[r];
            }
            for (int r = 0; r < kHeadDim; ++r) {
                const double diff = t_je[r] - j_tec[r];
                comm_sq += diff * diff;
            }
        }
        comm_errs[m] = std::sqrt(comm_sq);

        // Random dense vector float/double AVX-512 vs scalar parity
        double xd[kHeadDim];
        float xf[kHeadDim];
        for (int j = 0; j < kHeadDim; ++j) {
            const double val = std::sin(0.37 * static_cast<double>(j + 1) + 1.3 * static_cast<double>(m)) * 7.25;
            xd[j] = val;
            xf[j] = static_cast<float>(val);
        }
        double ysd[kHeadDim], yad[kHeadDim];
        float ysf[kHeadDim], yaf[kHeadDim];
        fwht128_lithe_scalar(xd, ysd, sin_m, sout_m);
        fwht128_lithe_avx512(xd, yad, sin_m, sout_m);
        fwht128_lithe_scalar(xf, ysf, sin_m, sout_m);
        fwht128_lithe_avx512(xf, yaf, sin_m, sout_m);
        for (int j = 0; j < kHeadDim; ++j) {
            st.max_avx_vs_scalar_f64 = std::max(st.max_avx_vs_scalar_f64, std::abs(yad[j] - ysd[j]));
            st.max_avx_vs_scalar_f32 = std::max(
                st.max_avx_vs_scalar_f32, static_cast<double>(std::abs(yaf[j] - ysf[j]))
            );
        }
    }

    st.orth_err_trivial = orth_errs[0];
    st.orth_err_signed = orth_errs[1];
    st.rope_comm_err_trivial = comm_errs[0];
    st.rope_comm_err_signed = comm_errs[1];
    st.ok = (st.orth_err_trivial == 0.0) &&
            (st.orth_err_signed == 0.0) &&
            (st.rope_comm_err_trivial == 0.0) &&
            (st.rope_comm_err_signed == 0.0) &&
            (st.max_avx_vs_scalar_f64 == 0.0) &&
            (st.max_avx_vs_scalar_f32 == 0.0);
    return st;
}

ZipBackSelfTest run_zipback_self_test(
    const double* k_true,
    const double* k_hat,
    const uint16_t* k_bf16_u16,
    const uint16_t* khat_bf16_u16,
    int n_keys,
    int bench_iters
) {
    ZipBackSelfTest zb{};

    // 1. Exhaustive all 65,536 uint16_t patterns (512 frames x 128 lanes) with diverse k_hat
    bool ex_ok = true;
    uint16_t k_ex[kHeadDim];
    uint16_t kh_ex[kHeadDim];
    uint16_t rec_ex[kHeadDim];
    uint8_t frame[kZipBackMaxFrameBytes];
    for (int blk = 0; blk < 512; ++blk) {
        for (int j = 0; j < kHeadDim; ++j) {
            const uint16_t v = static_cast<uint16_t>(blk * kHeadDim + j);
            k_ex[j] = v;
            // Mix exact matches, same-high-byte, and arbitrary bit differences
            if ((blk & 3) == 0) kh_ex[j] = v;
            else if ((blk & 3) == 1) kh_ex[j] = static_cast<uint16_t>(v ^ static_cast<uint16_t>(j & 0x1F));
            else kh_ex[j] = static_cast<uint16_t>((v * 40503u) ^ 0xA55Au);
        }
        std::size_t flen = 0u;
        if (!zipback_encode_fp16(k_ex, kh_ex, frame, sizeof(frame), flen)) {
            ex_ok = false;
            break;
        }
        if (!zipback_decode_fp16(frame, flen, kh_ex, rec_ex)) {
            ex_ok = false;
            break;
        }
        if (std::memcmp(k_ex, rec_ex, sizeof(k_ex)) != 0) {
            ex_ok = false;
            break;
        }
    }
    zb.exhaustive_65536_ok = ex_ok;

    // 2. Real EZ-Lattice keys: BOTH IEEE-754 FP16 and BF16 100% lossless round-trip
    std::vector<uint16_t> k_fp16(static_cast<std::size_t>(n_keys) * kHeadDim);
    std::vector<uint16_t> kh_fp16(static_cast<std::size_t>(n_keys) * kHeadDim);
    for (std::size_t i = 0; i < k_fp16.size(); ++i) {
        k_fp16[i] = float_to_fp16_rne(static_cast<float>(k_true[i]));
        kh_fp16[i] = float_to_fp16_rne(static_cast<float>(k_hat[i]));
    }

    std::size_t sum_fp16 = 0u;
    std::size_t sum_bf16 = 0u;
    std::vector<uint8_t> saved_frame0;
    for (int s = 0; s < n_keys; ++s) {
        const uint16_t* kf = k_fp16.data() + static_cast<std::size_t>(s) * kHeadDim;
        const uint16_t* khf = kh_fp16.data() + static_cast<std::size_t>(s) * kHeadDim;
        std::size_t flen_f = 0u;
        const bool enc_f = zipback_encode_fp16(kf, khf, frame, sizeof(frame), flen_f);
        uint16_t rec_f[kHeadDim];
        const bool dec_f = enc_f && zipback_decode_fp16(frame, flen_f, khf, rec_f);
        if (!dec_f) {
            zb.all_keys_fp16_mismatches += kHeadDim;
        } else {
            for (int j = 0; j < kHeadDim; ++j) {
                if (rec_f[j] != kf[j]) ++zb.all_keys_fp16_mismatches;
            }
        }
        sum_fp16 += flen_f;
        zb.max_framed_bytes_fp16 = std::max(zb.max_framed_bytes_fp16, static_cast<int>(flen_f));
        if (s == 0) {
            saved_frame0.assign(frame, frame + flen_f);
        }

        const uint16_t* kb = k_bf16_u16 + static_cast<std::size_t>(s) * kHeadDim;
        const uint16_t* khb = khat_bf16_u16 + static_cast<std::size_t>(s) * kHeadDim;
        std::size_t flen_b = 0u;
        const bool enc_b = zipback_encode_fp16(kb, khb, frame, sizeof(frame), flen_b);
        uint16_t rec_b[kHeadDim];
        const bool dec_b = enc_b && zipback_decode_fp16(frame, flen_b, khb, rec_b);
        if (!dec_b) {
            zb.all_keys_bf16_mismatches += kHeadDim;
        } else {
            for (int j = 0; j < kHeadDim; ++j) {
                if (rec_b[j] != kb[j]) ++zb.all_keys_bf16_mismatches;
            }
        }
        sum_bf16 += flen_b;
        zb.max_framed_bytes_bf16 = std::max(zb.max_framed_bytes_bf16, static_cast<int>(flen_b));
    }
    zb.mean_framed_bytes_fp16 = static_cast<double>(sum_fp16) / static_cast<double>(n_keys);
    zb.mean_framed_bytes_bf16 = static_cast<double>(sum_bf16) / static_cast<double>(n_keys);

    // 3. Hard-negative integrity tests on saved_frame0:
    //    (a) EVERY 1-bit flip across EVERY byte in the entire frame must return false!
    bool bitflip_ok = !saved_frame0.empty();
    for (std::size_t byte_i = 0; byte_i < saved_frame0.size() && bitflip_ok; ++byte_i) {
        for (int bit = 0; bit < 8; ++bit) {
            std::vector<uint8_t> bad = saved_frame0;
            bad[byte_i] ^= static_cast<uint8_t>(1u << bit);
            if (zipback_decode_fp16(bad.data(), bad.size(), kh_fp16.data(), rec_ex)) {
                bitflip_ok = false;
                break;
            }
        }
    }
    zb.all_bitflips_rejected = bitflip_ok;

    //    (b) EVERY truncation length [0 .. saved_frame0.size() - 1] must return false!
    bool trunc_ok = !saved_frame0.empty();
    for (std::size_t tlen = 0; tlen < saved_frame0.size(); ++tlen) {
        if (zipback_decode_fp16(saved_frame0.data(), tlen, kh_fp16.data(), rec_ex)) {
            trunc_ok = false;
            break;
        }
    }
    zb.all_truncations_rejected = trunc_ok;

    //    (c) Trailing garbage (+1 byte and +4 bytes) must return false!
    std::vector<uint8_t> trail1 = saved_frame0;
    trail1.push_back(0x00u);
    std::vector<uint8_t> trail4 = saved_frame0;
    trail4.insert(trail4.end(), {0xDEu, 0xADu, 0xBEu, 0xEFu});
    zb.trailing_garbage_rejected =
        !zipback_decode_fp16(trail1.data(), trail1.size(), kh_fp16.data(), rec_ex) &&
        !zipback_decode_fp16(trail4.data(), trail4.size(), kh_fp16.data(), rec_ex);

    //    (d) Malformed canonical bitmap (0x00 stored in a non-zero slot WITH valid CRC32!) -> false
    {
        uint8_t bad_bm[8 + 17 + 2]{};
        bad_bm[0] = kZipBackMagic0;
        bad_bm[1] = kZipBackMagic1;
        bad_bm[2] = static_cast<uint8_t>(kZipBackProfileFp16Xor | (2u << 2) | 1u);  // hi=bitmap, lo=zrun
        bad_bm[3] = static_cast<uint8_t>(19u - 1u);
        bad_bm[8 + 0] = 0x01u;   // bit 0 set in hi bitmap
        bad_bm[8 + 16] = 0x00u;  // ILLEGAL zero value in non-zero bitmap slot!
        bad_bm[8 + 17] = 0x00u;  // lo zrun: 128 zeros
        bad_bm[8 + 18] = 128u;
        uint32_t crc = zipback_crc32_update(0u, bad_bm, 4u);
        crc = zipback_crc32_update(crc, bad_bm + 8, 19u);
        bad_bm[4] = static_cast<uint8_t>(crc & 0xFFu);
        bad_bm[5] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
        bad_bm[6] = static_cast<uint8_t>((crc >> 16) & 0xFFu);
        bad_bm[7] = static_cast<uint8_t>((crc >> 24) & 0xFFu);
        zb.canonical_bitmap_rejected = !zipback_decode_fp16(bad_bm, sizeof(bad_bm), kh_fp16.data(), rec_ex);
    }

    //    (e) Out-of-bounds zero-run count (129 zeros WITH valid CRC32!) -> false
    {
        uint8_t bad_zr[8 + 4]{};
        bad_zr[0] = kZipBackMagic0;
        bad_zr[1] = kZipBackMagic1;
        bad_zr[2] = static_cast<uint8_t>(kZipBackProfileFp16Xor | (2u << 2) | 2u);
        bad_zr[3] = static_cast<uint8_t>(4u - 1u);
        bad_zr[8] = 0x00u;
        bad_zr[9] = 129u;   // OOB > 128!
        bad_zr[10] = 0x00u;
        bad_zr[11] = 128u;
        uint32_t crc = zipback_crc32_update(0u, bad_zr, 4u);
        crc = zipback_crc32_update(crc, bad_zr + 8, 4u);
        bad_zr[4] = static_cast<uint8_t>(crc & 0xFFu);
        bad_zr[5] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
        bad_zr[6] = static_cast<uint8_t>((crc >> 16) & 0xFFu);
        bad_zr[7] = static_cast<uint8_t>((crc >> 24) & 0xFFu);
        zb.oob_zrun_rejected = !zipback_decode_fp16(bad_zr, sizeof(bad_zr), kh_fp16.data(), rec_ex);
    }

    // 4. ZipBack encode / decode throughput microbench
    const int zb_iters = std::max(20, bench_iters);
    std::vector<uint8_t> encoded_pool(static_cast<std::size_t>(n_keys) * kZipBackMaxFrameBytes);
    std::vector<std::size_t> encoded_lens(static_cast<std::size_t>(n_keys));
    volatile uint64_t zb_sink = 0;

    const auto t0_enc = std::chrono::steady_clock::now();
    for (int it = 0; it < zb_iters; ++it) {
        for (int s = 0; s < n_keys; ++s) {
            std::size_t flen = 0u;
            zipback_encode_fp16(
                k_fp16.data() + static_cast<std::size_t>(s) * kHeadDim,
                kh_fp16.data() + static_cast<std::size_t>(s) * kHeadDim,
                encoded_pool.data() + static_cast<std::size_t>(s) * kZipBackMaxFrameBytes,
                kZipBackMaxFrameBytes,
                flen
            );
            encoded_lens[static_cast<std::size_t>(s)] = flen;
            zb_sink += flen;
        }
    }
    const auto t1_enc = std::chrono::steady_clock::now();

    const auto t0_dec = std::chrono::steady_clock::now();
    for (int it = 0; it < zb_iters; ++it) {
        for (int s = 0; s < n_keys; ++s) {
            zipback_decode_fp16(
                encoded_pool.data() + static_cast<std::size_t>(s) * kZipBackMaxFrameBytes,
                encoded_lens[static_cast<std::size_t>(s)],
                kh_fp16.data() + static_cast<std::size_t>(s) * kHeadDim,
                rec_ex
            );
            zb_sink += rec_ex[0];
        }
    }
    const auto t1_dec = std::chrono::steady_clock::now();
    (void)zb_sink;

    const double total_keys = static_cast<double>(zb_iters) * static_cast<double>(n_keys);
    zb.encode_ns_per_key = std::chrono::duration<double, std::nano>(t1_enc - t0_enc).count() / total_keys;
    zb.decode_ns_per_key = std::chrono::duration<double, std::nano>(t1_dec - t0_dec).count() / total_keys;
    return zb;
}

EdgeRegressions24 run_edge_regressions24() {
    EdgeRegressions24 er{};
    const double two_m19 = std::ldexp(1.0, -19);

    // 1. Sub-threshold UE5M3 sweep over (1.0 .. 2.0) * 2^-19 + end-to-end 1.937 * 2^-19
    bool sweep_ok = true;
    for (int i = 0; i <= 2048; ++i) {
        const double mult = 1.0 + static_cast<double>(i) / 2048.0;
        const double s = mult * two_m19;
        const uint8_t code = encode_ue5m3_ceil(s);
        const double dec = static_cast<double>(decode_ue5m3_scale(code));
        if (dec < s) {
            sweep_ok = false;
            break;
        }
    }
    er.subthreshold_ue5m3_sweep_ok = sweep_ok;

    std::vector<double> D_id(static_cast<std::size_t>(kHeadDim) * kDirs24, 0.0);
    for (int i = 0; i < kDirs24; ++i) D_id[static_cast<std::size_t>(i) * kDirs24 + static_cast<std::size_t>(i)] = 1.0;
    KeyWiBasis24 b_id{};
    init_basis24_from_row_major(b_id, D_id.data());

    {
        double kt[kHeadDim]{};
        double kh[kHeadDim]{};
        kt[0] = 1.937 * two_m19;
        KeyWiMeta24 m{};
        pack_key_meta24(b_id, kt, kh, m);
        const double sc_dec = static_cast<double>(decode_ue5m3_scale(m.scale_c_ue5m3));

        float q[kHeadDim]{};
        q[0] = 1.0f;
        KeyWiQueryPrep24 ps{}, pa{};
        prepare_query24_scalar(b_id, q, ps);
        prepare_query24_avx512(b_id, q, pa);
        const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        const KeyWiScoreResult24 rs = score_key24_from_approx_scalar(b_id, ps, 0.0f, m, scale, 0.45f);
        const KeyWiScoreResult24 ra = score_key24_from_approx_avx512(b_id, pa, 0.0f, m, scale, 0.45f);
        const double true_err_s = std::abs(kt[0] * static_cast<double>(scale) - static_cast<double>(rs.shift_logit));
        const double true_err_a = std::abs(kt[0] * static_cast<double>(scale) - static_cast<double>(ra.shift_logit));
        er.subthreshold_e2e_ok =
            (sc_dec >= kt[0]) &&
            (true_err_s <= static_cast<double>(rs.eps_total)) &&
            (true_err_a <= static_cast<double>(ra.eps_total));
    }

    // 2. UE5M3 overflow (||c||_inf = 10000.0 > 7680.0): fail-closed even when q_orth == 0
    {
        double kt[kHeadDim]{};
        double kh[kHeadDim]{};
        kt[0] = 10000.0;
        KeyWiMeta24 m{};
        pack_key_meta24(b_id, kt, kh, m);

        float q[kHeadDim]{};
        q[0] = 1.0f;
        KeyWiQueryPrep24 ps{}, pa{};
        prepare_query24_scalar(b_id, q, ps);
        prepare_query24_avx512(b_id, q, pa);
        const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        const float huge_tau = 1e6f;
        const KeyWiScoreResult24 rs = score_key24_from_approx_scalar(b_id, ps, 0.0f, m, scale, huge_tau);
        const KeyWiScoreResult24 ra = score_key24_from_approx_avx512(b_id, pa, 0.0f, m, scale, huge_tau);
        KeyWiScoreResult24 rb{};
        const int skip_cnt = certify_batch24_avx512(b_id, pa, nullptr, &m, 1, scale, huge_tau, &rb);

        er.overflow_fail_closed_ok =
            (m.rho_orth_fp16 == kFp16PosInf) &&
            (m.delta_l2_fp16 == kFp16PosInf) &&
            (ps.q_orth_l2 == 0.0f) && (pa.q_orth_l2 == 0.0f) &&
            std::isinf(rs.eps_total) && (rs.eps_total > 0.0f) && !rs.skip &&
            std::isinf(ra.eps_total) && (ra.eps_total > 0.0f) && !ra.skip &&
            std::isinf(rb.eps_total) && (rb.eps_total > 0.0f) && !rb.skip &&
            (skip_cnt == 0);
    }

    // 3. Cancelling Walsh-Hadamard query (+1131000 / +1.40 / -1131000) on scalar & AVX-512
    {
        std::vector<double> D_wh(static_cast<std::size_t>(kHeadDim) * kDirs24, 0.0);
        const double inv_s128 = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
        for (int j = 0; j < kHeadDim; ++j) {
            for (int i = 0; i < kDirs24; ++i) {
                int bits = i & j;
                int parity = 0;
                while (bits) {
                    parity ^= (bits & 1);
                    bits >>= 1;
                }
                D_wh[static_cast<std::size_t>(j) * kDirs24 + static_cast<std::size_t>(i)] =
                    parity ? -inv_s128 : inv_s128;
            }
        }
        KeyWiBasis24 b_wh{};
        init_basis24_from_row_major(b_wh, D_wh.data());

        float q_wh[kHeadDim]{};
        for (int j = 0; j < 63; ++j) q_wh[j] = 1131000.0f;
        q_wh[63] = 1131000.0f + 1.40f;
        for (int j = 64; j < 128; ++j) q_wh[j] = -1131000.0f;

        double q_wh_64[kHeadDim]{};
        for (int j = 0; j < kHeadDim; ++j) q_wh_64[j] = static_cast<double>(q_wh[j]);

        constexpr int n_wh_keys = 24;
        std::vector<double> kt_wh(static_cast<std::size_t>(n_wh_keys) * kHeadDim, 0.0);
        std::vector<double> kh_wh(static_cast<std::size_t>(n_wh_keys) * kHeadDim, 0.0);
        for (int s = 0; s < n_wh_keys; ++s) {
            for (int j = 0; j < kHeadDim; ++j) {
                const double sub = ((s % 2 == 0) ? 0.37 : -0.53) *
                    D_wh[static_cast<std::size_t>(j) * kDirs24 + static_cast<std::size_t>(s % kDirs24)];
                const double orth = (j == 63) ? (0.05 * (s + 1)) : ((j == 127) ? (-0.05 * (s + 1)) : 0.0);
                kt_wh[static_cast<std::size_t>(s) * kHeadDim + static_cast<std::size_t>(j)] = sub + orth;
            }
        }
        std::vector<KeyWiMeta24> metas_wh(n_wh_keys);
        pack_keys_meta24(b_wh, kt_wh.data(), kh_wh.data(), n_wh_keys, metas_wh.data());

        KeyWiQueryPrep24 ps{}, pa{};
        prepare_query24_scalar(b_wh, q_wh, ps);
        prepare_query24_avx512(b_wh, q_wh, pa);
        for (int i = 0; i < kDirs24; ++i) {
            er.walsh_max_avx_vs_scalar_u = std::max(
                er.walsh_max_avx_vs_scalar_u, static_cast<double>(std::abs(pa.u[i] - ps.u[i]))
            );
        }

        const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        const float tau = 0.45f;
        std::vector<KeyWiScoreResult24> res_s(n_wh_keys), res_a(n_wh_keys);
        certify_batch24_scalar(b_wh, ps, nullptr, metas_wh.data(), n_wh_keys, scale, tau, res_s.data());
        certify_batch24_avx512(b_wh, pa, nullptr, metas_wh.data(), n_wh_keys, scale, tau, res_a.data());

        bool wh_no_false_skips = true;
        for (int s = 0; s < n_wh_keys; ++s) {
            const double true_dot = dot128_f64(q_wh_64, kt_wh.data() + static_cast<std::size_t>(s) * kHeadDim);
            const double err_s = std::abs(true_dot * static_cast<double>(scale) - static_cast<double>(res_s[s].shift_logit));
            const double err_a = std::abs(true_dot * static_cast<double>(scale) - static_cast<double>(res_a[s].shift_logit));
            if (err_s > static_cast<double>(res_s[s].eps_total)) ++er.walsh_violations_scalar;
            if (err_a > static_cast<double>(res_a[s].eps_total)) ++er.walsh_violations_avx512;
            if ((res_s[s].skip && err_s > tau) || (res_a[s].skip && err_a > tau)) wh_no_false_skips = false;
            er.walsh_max_avx_vs_scalar_eps = std::max(
                er.walsh_max_avx_vs_scalar_eps,
                static_cast<double>(std::abs(res_a[s].eps_total - res_s[s].eps_total))
            );
        }
        er.walsh_cancel_ok =
            (er.walsh_violations_scalar == 0) &&
            (er.walsh_violations_avx512 == 0) &&
            wh_no_false_skips &&
            (er.walsh_max_avx_vs_scalar_u == 0.0) &&
            (er.walsh_max_avx_vs_scalar_eps == 0.0);
    }

    // 4. NaN / Inf fail-closed across codecs, pack_key_meta24, pack_key_meta24_lithe, and scorers
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double pinf = std::numeric_limits<double>::infinity();
        const float qnan_f = std::numeric_limits<float>::quiet_NaN();

        const bool codec_ok =
            (float_to_fp16_ceil(qnan) == kFp16PosInf) &&
            (float_to_fp16_ceil(pinf) == kFp16PosInf) &&
            (encode_ue5m3_ceil(qnan) == 0xFFu) &&
            (encode_ue5m3_ceil(pinf) == 0xFFu);

        double kt_nan[kHeadDim]{};
        double kt_inf[kHeadDim]{};
        double kh_zero[kHeadDim]{};
        kt_nan[0] = qnan;
        kt_inf[0] = pinf;
        KeyWiMeta24 m_nan{}, m_inf{}, m_ok{}, m_lithe_nan{};
        pack_key_meta24(b_id, kt_nan, kh_zero, m_nan);
        pack_key_meta24(b_id, kt_inf, kh_zero, m_inf);
        pack_key_meta24(b_id, kh_zero, kh_zero, m_ok);

        const uint8_t default_pairs[kPairs12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
        LitheFastBasis24 b_lithe{};
        init_lithe_fast_basis24(b_lithe, default_pairs);
        pack_key_meta24_lithe(b_lithe, kt_nan, kh_zero, m_lithe_nan);

        float q_valid[kHeadDim]{};
        q_valid[0] = 1.0f;
        float q_nan[kHeadDim]{};
        q_nan[0] = qnan_f;

        KeyWiQueryPrep24 pv_s{}, pv_a{}, pn_s{}, pn_a{};
        prepare_query24_scalar(b_id, q_valid, pv_s);
        prepare_query24_avx512(b_id, q_valid, pv_a);
        prepare_query24_scalar(b_id, q_nan, pn_s);
        prepare_query24_avx512(b_id, q_nan, pn_a);

        const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        const float huge_tau = 1e6f;
        const auto s_nan = score_key24_from_approx_scalar(b_id, pv_s, 0.0f, m_nan, scale, huge_tau);
        const auto a_nan = score_key24_from_approx_avx512(b_id, pv_a, 0.0f, m_nan, scale, huge_tau);
        const auto s_inf = score_key24_from_approx_scalar(b_id, pv_s, 0.0f, m_inf, scale, huge_tau);
        const auto a_inf = score_key24_from_approx_avx512(b_id, pv_a, 0.0f, m_inf, scale, huge_tau);
        const auto s_qnan = score_key24_from_approx_scalar(b_id, pn_s, 0.0f, m_ok, scale, huge_tau);
        const auto a_qnan = score_key24_from_approx_avx512(b_id, pn_a, 0.0f, m_ok, scale, huge_tau);
        KeyWiScoreResult24 b_nan{};
        const int b_skip = certify_batch24_avx512(b_id, pv_a, nullptr, &m_nan, 1, scale, huge_tau, &b_nan);

        er.nan_inf_fail_closed_ok =
            codec_ok &&
            (m_nan.rho_orth_fp16 == kFp16PosInf) && (m_nan.delta_l2_fp16 == kFp16PosInf) &&
            (m_inf.rho_orth_fp16 == kFp16PosInf) && (m_inf.delta_l2_fp16 == kFp16PosInf) &&
            (m_lithe_nan.rho_orth_fp16 == kFp16PosInf) && (m_lithe_nan.delta_l2_fp16 == kFp16PosInf) &&
            !s_nan.skip && std::isinf(s_nan.eps_total) &&
            !a_nan.skip && std::isinf(a_nan.eps_total) &&
            !s_inf.skip && std::isinf(s_inf.eps_total) &&
            !a_inf.skip && std::isinf(a_inf.eps_total) &&
            !s_qnan.skip && std::isinf(s_qnan.eps_total) &&
            !a_qnan.skip && std::isinf(a_qnan.eps_total) &&
            !b_nan.skip && std::isinf(b_nan.eps_total) && (b_skip == 0);
    }

    return er;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: zbl_harness <workload.bin> <rope_out.bin> <lithe_out.bin> <bench_iters>\n";
        return 2;
    }
    const std::string in_path = argv[1];
    const std::string rope_out_path = argv[2];
    const std::string lithe_out_path = argv[3];
    const int bench_iters = std::max(1, std::atoi(argv[4]));

    if (!self_test_codecs()) {
        std::cerr << "Codec self-test failed\n";
        return 3;
    }
    const LitheSelfTest lithe_st = run_lithe_self_test();
    const EdgeRegressions24 er = run_edge_regressions24();

    std::ifstream in(in_path, std::ios::binary);
    if (!in) {
        std::cerr << "Failed to open input: " << in_path << "\n";
        return 4;
    }

    int32_t n_keys = 0;
    int32_t n_queries = 0;
    int32_t n_bands = 0;
    int32_t k_comp_bytes = 0;
    float logit_scale = 0.0f;
    float tau = 0.0f;
    if (!read_exact(in, &n_keys, 1) || !read_exact(in, &n_queries, 1) ||
        !read_exact(in, &n_bands, 1) || !read_exact(in, &k_comp_bytes, 1) ||
        !read_exact(in, &logit_scale, 1) || !read_exact(in, &tau, 1)) {
        std::cerr << "Failed reading header\n";
        return 5;
    }

    std::vector<double> D_rope_row(static_cast<std::size_t>(kHeadDim) * kDirs24);
    uint8_t lithe_pairs[kPairs12]{};
    std::vector<double> k_true(static_cast<std::size_t>(n_keys) * kHeadDim);
    std::vector<double> k_hat(static_cast<std::size_t>(n_keys) * kHeadDim);
    std::vector<uint16_t> k_bf16_u16(static_cast<std::size_t>(n_keys) * kHeadDim);
    std::vector<uint16_t> khat_bf16_u16(static_cast<std::size_t>(n_keys) * kHeadDim);
    std::vector<double> q_dec(static_cast<std::size_t>(n_queries) * kHeadDim);
    std::vector<int32_t> dim_perm(kHeadDim);
    std::vector<int32_t> band_bounds(static_cast<std::size_t>(n_bands) * 2);
    std::vector<float> band_e_l2(static_cast<std::size_t>(n_keys) * static_cast<std::size_t>(n_bands));

    if (!read_exact(in, D_rope_row.data(), D_rope_row.size()) ||
        !read_exact(in, lithe_pairs, kPairs12) ||
        !read_exact(in, k_true.data(), k_true.size()) ||
        !read_exact(in, k_hat.data(), k_hat.size()) ||
        !read_exact(in, k_bf16_u16.data(), k_bf16_u16.size()) ||
        !read_exact(in, khat_bf16_u16.data(), khat_bf16_u16.size()) ||
        !read_exact(in, q_dec.data(), q_dec.size()) ||
        !read_exact(in, dim_perm.data(), dim_perm.size()) ||
        !read_exact(in, band_bounds.data(), band_bounds.size()) ||
        !read_exact(in, band_e_l2.data(), band_e_l2.size())) {
        std::cerr << "Failed reading workload arrays\n";
        return 6;
    }

    const ZipBackSelfTest zb_st = run_zipback_self_test(
        k_true.data(), k_hat.data(), k_bf16_u16.data(), khat_bf16_u16.data(), n_keys, bench_iters
    );

    std::vector<float> k_hat_f32(k_hat.size());
    for (std::size_t i = 0; i < k_hat.size(); ++i) k_hat_f32[i] = static_cast<float>(k_hat[i]);
    std::vector<float> q_dec_f32(q_dec.size());
    for (std::size_t i = 0; i < q_dec.size(); ++i) q_dec_f32[i] = static_cast<float>(q_dec[i]);

    // Precompute ground-truth dots
    const std::size_t total_pairs = static_cast<std::size_t>(n_queries) * static_cast<std::size_t>(n_keys);
    std::vector<float> approx_dots_f32(total_pairs);
    std::vector<double> true_dots_f64(total_pairs);
    std::vector<double> approx_dots_f64(total_pairs);
    for (int qi = 0; qi < n_queries; ++qi) {
        const double* q64 = q_dec.data() + static_cast<std::size_t>(qi) * kHeadDim;
        const float* q32 = q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim;
        for (int s = 0; s < n_keys; ++s) {
            const std::size_t idx = static_cast<std::size_t>(qi) * static_cast<std::size_t>(n_keys) + static_cast<std::size_t>(s);
            const double* kt64 = k_true.data() + static_cast<std::size_t>(s) * kHeadDim;
            const double* kh64 = k_hat.data() + static_cast<std::size_t>(s) * kHeadDim;
            const float* kh32 = k_hat_f32.data() + static_cast<std::size_t>(s) * kHeadDim;
            true_dots_f64[idx] = dot128_f64(q64, kt64);
            approx_dots_f64[idx] = dot128_f64(q64, kh64);
            approx_dots_f32[idx] = dot128_avx512(q32, kh32);
        }
    }

    // -----------------------------------------------------------------------
    // Track A: RoPE-Phase-Closed KeyWi m=24 (17 B/key)
    // -----------------------------------------------------------------------
    KeyWiBasis24 basis_rope{};
    init_basis24_from_row_major(basis_rope, D_rope_row.data());
    std::vector<KeyWiMeta24> metas_rope(static_cast<std::size_t>(n_keys));
    pack_keys_meta24(basis_rope, k_true.data(), k_hat.data(), n_keys, metas_rope.data());

    std::vector<float> rope_eps_total(total_pairs), rope_eps_raw(total_pairs), rope_shift(total_pairs);
    std::vector<float> rope_eps_round(total_pairs), rope_eps_orth(total_pairs), rope_eps_fp(total_pairs);
    std::vector<uint8_t> rope_skip(total_pairs);

    int rope_corr_viol = 0, rope_raw_viol = 0, rope_false_skips = 0, rope_skips_total = 0;
    float rope_max_avx_eps = 0.0f, rope_max_avx_shift = 0.0f, rope_max_avx_u = 0.0f, rope_max_avx_qo = 0.0f;
    int mut1_drop_orth_viol = 0, mut2_halve_sc_viol = 0, mut3_wrong_qorth_viol = 0, mut4_inv_skip_false = 0;

    std::vector<KeyWiScoreResult24> res_avx(static_cast<std::size_t>(n_keys));
    std::vector<KeyWiScoreResult24> res_scl(static_cast<std::size_t>(n_keys));

    for (int qi = 0; qi < n_queries; ++qi) {
        const float* q32 = q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim;
        KeyWiQueryPrep24 pa{}, ps{};
        prepare_query24_avx512(basis_rope, q32, pa);
        prepare_query24_scalar(basis_rope, q32, ps);
        for (int i = 0; i < kDirs24; ++i) rope_max_avx_u = std::max(rope_max_avx_u, std::abs(pa.u[i] - ps.u[i]));
        for (int j = 0; j < kHeadDim; ++j) rope_max_avx_qo = std::max(rope_max_avx_qo, std::abs(pa.q_orth[j] - ps.q_orth[j]));

        const float* ad_row = approx_dots_f32.data() + static_cast<std::size_t>(qi) * static_cast<std::size_t>(n_keys);
        certify_batch24_avx512(basis_rope, pa, ad_row, metas_rope.data(), n_keys, logit_scale, tau, res_avx.data());
        certify_batch24_scalar(basis_rope, ps, ad_row, metas_rope.data(), n_keys, logit_scale, tau, res_scl.data());

        const float wrong_qo_l2 = std::abs(pa.q_l2 - pa.u_l2);
        for (int s = 0; s < n_keys; ++s) {
            const std::size_t idx = static_cast<std::size_t>(qi) * static_cast<std::size_t>(n_keys) + static_cast<std::size_t>(s);
            const KeyWiScoreResult24& ra = res_avx[static_cast<std::size_t>(s)];
            const KeyWiScoreResult24& rs = res_scl[static_cast<std::size_t>(s)];
            rope_max_avx_eps = std::max(rope_max_avx_eps, std::abs(ra.eps_total - rs.eps_total));
            rope_max_avx_shift = std::max(rope_max_avx_shift, std::abs(ra.shift_logit - rs.shift_logit));

            rope_eps_total[idx] = ra.eps_total;
            rope_eps_raw[idx] = ra.eps_raw;
            rope_shift[idx] = ra.shift_logit;
            rope_eps_round[idx] = ra.eps_round;
            rope_eps_orth[idx] = ra.eps_orth;
            rope_eps_fp[idx] = ra.eps_fp;
            rope_skip[idx] = ra.skip ? 1u : 0u;
            rope_skips_total += ra.skip ? 1 : 0;

            const double true_err_raw = std::abs(true_dots_f64[idx] - approx_dots_f64[idx]) * static_cast<double>(logit_scale);
            const double true_err_corr = std::abs(
                (true_dots_f64[idx] - approx_dots_f64[idx]) * static_cast<double>(logit_scale)
                - static_cast<double>(ra.shift_logit)
            );
            if (true_err_corr > static_cast<double>(ra.eps_total)) ++rope_corr_viol;
            if (true_err_raw > static_cast<double>(ra.eps_raw)) ++rope_raw_viol;
            if (ra.skip && true_err_corr > static_cast<double>(tau)) ++rope_false_skips;

            // Mutants 1..4
            if (true_err_corr > static_cast<double>(ra.eps_round + ra.eps_fp)) ++mut1_drop_orth_viol;

            KeyWiMeta24 m2 = metas_rope[static_cast<std::size_t>(s)];
            m2.scale_c_ue5m3 = encode_ue5m3_scale(0.5f * decode_ue5m3_scale(m2.scale_c_ue5m3));
            const auto r2 = score_key24_from_approx_avx512(basis_rope, pa, ad_row[s], m2, logit_scale, tau);
            const double err2 = std::abs(
                (true_dots_f64[idx] - approx_dots_f64[idx]) * static_cast<double>(logit_scale)
                - static_cast<double>(r2.shift_logit)
            );
            if (err2 > static_cast<double>(r2.eps_total)) ++mut2_halve_sc_viol;

            const float rho = fp16_to_float(metas_rope[static_cast<std::size_t>(s)].rho_orth_fp16);
            if (true_err_corr > static_cast<double>(ra.eps_round + ra.eps_fp + (wrong_qo_l2 * rho) * logit_scale)) {
                ++mut3_wrong_qorth_viol;
            }
            if ((ra.eps_total > tau) && true_err_corr > static_cast<double>(tau)) ++mut4_inv_skip_false;
        }
    }

    // -----------------------------------------------------------------------
    // Track B: Zero-Basis LITHE Twin-Hadamard m=24 (0 B dense basis DRAM!)
    // -----------------------------------------------------------------------
    LitheFastBasis24 basis_lithe{};
    init_lithe_fast_basis24(basis_lithe, lithe_pairs, 0ULL, 0ULL);
    std::vector<KeyWiMeta24> metas_lithe(static_cast<std::size_t>(n_keys));
    pack_keys_meta24_lithe(basis_lithe, k_true.data(), k_hat.data(), n_keys, metas_lithe.data());

    std::vector<float> lithe_eps_total(total_pairs), lithe_eps_raw(total_pairs), lithe_shift(total_pairs);
    std::vector<float> lithe_eps_round(total_pairs), lithe_eps_orth(total_pairs), lithe_eps_fp(total_pairs);
    std::vector<uint8_t> lithe_skip(total_pairs);

    int lithe_corr_viol = 0, lithe_raw_viol = 0, lithe_false_skips = 0, lithe_skips_total = 0;
    float lithe_max_avx_eps = 0.0f, lithe_max_avx_shift = 0.0f, lithe_max_avx_u = 0.0f, lithe_max_avx_qo = 0.0f;

    for (int qi = 0; qi < n_queries; ++qi) {
        const float* q32 = q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim;
        KeyWiQueryPrep24 pa{}, ps{};
        prepare_query24_lithe_avx512(basis_lithe, q32, pa);
        prepare_query24_lithe_scalar(basis_lithe, q32, ps);
        for (int i = 0; i < kDirs24; ++i) lithe_max_avx_u = std::max(lithe_max_avx_u, std::abs(pa.u[i] - ps.u[i]));
        for (int j = 0; j < kHeadDim; ++j) lithe_max_avx_qo = std::max(lithe_max_avx_qo, std::abs(pa.q_orth[j] - ps.q_orth[j]));

        const float* ad_row = approx_dots_f32.data() + static_cast<std::size_t>(qi) * static_cast<std::size_t>(n_keys);
        certify_batch24_avx512(basis_lithe, pa, ad_row, metas_lithe.data(), n_keys, logit_scale, tau, res_avx.data());
        certify_batch24_scalar(basis_lithe, ps, ad_row, metas_lithe.data(), n_keys, logit_scale, tau, res_scl.data());

        for (int s = 0; s < n_keys; ++s) {
            const std::size_t idx = static_cast<std::size_t>(qi) * static_cast<std::size_t>(n_keys) + static_cast<std::size_t>(s);
            const KeyWiScoreResult24& ra = res_avx[static_cast<std::size_t>(s)];
            const KeyWiScoreResult24& rs = res_scl[static_cast<std::size_t>(s)];
            lithe_max_avx_eps = std::max(lithe_max_avx_eps, std::abs(ra.eps_total - rs.eps_total));
            lithe_max_avx_shift = std::max(lithe_max_avx_shift, std::abs(ra.shift_logit - rs.shift_logit));

            lithe_eps_total[idx] = ra.eps_total;
            lithe_eps_raw[idx] = ra.eps_raw;
            lithe_shift[idx] = ra.shift_logit;
            lithe_eps_round[idx] = ra.eps_round;
            lithe_eps_orth[idx] = ra.eps_orth;
            lithe_eps_fp[idx] = ra.eps_fp;
            lithe_skip[idx] = ra.skip ? 1u : 0u;
            lithe_skips_total += ra.skip ? 1 : 0;

            const double true_err_raw = std::abs(true_dots_f64[idx] - approx_dots_f64[idx]) * static_cast<double>(logit_scale);
            const double true_err_corr = std::abs(
                (true_dots_f64[idx] - approx_dots_f64[idx]) * static_cast<double>(logit_scale)
                - static_cast<double>(ra.shift_logit)
            );
            if (true_err_corr > static_cast<double>(ra.eps_total)) ++lithe_corr_viol;
            if (true_err_raw > static_cast<double>(ra.eps_raw)) ++lithe_raw_viol;
            if (ra.skip && true_err_corr > static_cast<double>(tau)) ++lithe_false_skips;
        }
    }

    // Write binary results for Python parity check
    auto write_pack = [&](const std::string& path,
                          const std::vector<float>& et, const std::vector<float>& eraw,
                          const std::vector<float>& sh, const std::vector<float>& ernd,
                          const std::vector<float>& eort, const std::vector<float>& efp,
                          const std::vector<uint8_t>& sk) -> bool {
        std::ofstream out(path, std::ios::binary);
        return out &&
               write_exact(out, et.data(), et.size()) &&
               write_exact(out, eraw.data(), eraw.size()) &&
               write_exact(out, sh.data(), sh.size()) &&
               write_exact(out, ernd.data(), ernd.size()) &&
               write_exact(out, eort.data(), eort.size()) &&
               write_exact(out, efp.data(), efp.size()) &&
               write_exact(out, sk.data(), sk.size());
    };
    if (!write_pack(rope_out_path, rope_eps_total, rope_eps_raw, rope_shift, rope_eps_round, rope_eps_orth, rope_eps_fp, rope_skip) ||
        !write_pack(lithe_out_path, lithe_eps_total, lithe_eps_raw, lithe_shift, lithe_eps_round, lithe_eps_orth, lithe_eps_fp, lithe_skip)) {
        std::cerr << "Failed writing output binaries\n";
        return 7;
    }

    // -----------------------------------------------------------------------
    // Paired CPU Throughput Microbench (KeyWi m=24 AVX-512 vs Scalar vs Band-CS + FWHT-128)
    // -----------------------------------------------------------------------
    std::vector<uint16_t> band_e_fp16(band_e_l2.size());
    for (std::size_t i = 0; i < band_e_l2.size(); ++i) {
        band_e_fp16[i] = float_to_fp16_ceil(static_cast<double>(band_e_l2[i]));
    }
    volatile uint64_t sink = 0;
    int band_cs_skips_once = 0;

    for (int w = 0; w < 5; ++w) {
        for (int qi = 0; qi < n_queries; ++qi) {
            KeyWiQueryPrep24 p{};
            prepare_query24_avx512(basis_rope, q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim, p);
            sink += static_cast<uint64_t>(certify_batch24_avx512(
                basis_rope, p, approx_dots_f32.data() + static_cast<std::size_t>(qi) * static_cast<std::size_t>(n_keys),
                metas_rope.data(), n_keys, logit_scale, tau, res_avx.data()
            ));
        }
    }
    const auto t0_avx = std::chrono::steady_clock::now();
    for (int it = 0; it < bench_iters; ++it) {
        for (int qi = 0; qi < n_queries; ++qi) {
            KeyWiQueryPrep24 p{};
            prepare_query24_avx512(basis_rope, q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim, p);
            sink += static_cast<uint64_t>(certify_batch24_avx512(
                basis_rope, p, approx_dots_f32.data() + static_cast<std::size_t>(qi) * static_cast<std::size_t>(n_keys),
                metas_rope.data(), n_keys, logit_scale, tau, res_avx.data()
            ));
        }
    }
    const auto t1_avx = std::chrono::steady_clock::now();

    const auto t0_scl = std::chrono::steady_clock::now();
    for (int it = 0; it < bench_iters; ++it) {
        for (int qi = 0; qi < n_queries; ++qi) {
            KeyWiQueryPrep24 p{};
            prepare_query24_scalar(basis_rope, q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim, p);
            sink += static_cast<uint64_t>(certify_batch24_scalar(
                basis_rope, p, approx_dots_f32.data() + static_cast<std::size_t>(qi) * static_cast<std::size_t>(n_keys),
                metas_rope.data(), n_keys, logit_scale, tau, res_scl.data()
            ));
        }
    }
    const auto t1_scl = std::chrono::steady_clock::now();

    const auto t0_lithe_avx = std::chrono::steady_clock::now();
    for (int it = 0; it < bench_iters; ++it) {
        for (int qi = 0; qi < n_queries; ++qi) {
            KeyWiQueryPrep24 p{};
            prepare_query24_lithe_avx512(basis_lithe, q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim, p);
            sink += static_cast<uint64_t>(certify_batch24_avx512(
                basis_lithe, p, approx_dots_f32.data() + static_cast<std::size_t>(qi) * static_cast<std::size_t>(n_keys),
                metas_lithe.data(), n_keys, logit_scale, tau, res_avx.data()
            ));
        }
    }
    const auto t1_lithe_avx = std::chrono::steady_clock::now();

    const auto t0_band = std::chrono::steady_clock::now();
    for (int it = 0; it < bench_iters; ++it) {
        int iter_skips = 0;
        for (int qi = 0; qi < n_queries; ++qi) {
            const float* q32 = q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim;
            float q_bl2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = 0; b < n_bands; ++b) {
                const int a = band_bounds[static_cast<std::size_t>(2 * b)];
                const int e_end = band_bounds[static_cast<std::size_t>(2 * b + 1)];
                float sq = 0.0f;
                for (int idx = a; idx < e_end; ++idx) {
                    const float qv = q32[dim_perm[static_cast<std::size_t>(idx)]];
                    sq += qv * qv;
                }
                q_bl2[b] = std::sqrt(sq);
            }
            for (int s = 0; s < n_keys; ++s) {
                const uint16_t* be = band_e_fp16.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(n_bands);
                float bsum = 0.0f;
                for (int b = 0; b < n_bands; ++b) {
                    bsum += q_bl2[b] * fp16_to_float(be[b]);
                }
                iter_skips += ((bsum * logit_scale) <= tau) ? 1 : 0;
            }
        }
        if (it == 0) band_cs_skips_once = iter_skips;
        sink += static_cast<uint64_t>(iter_skips);
    }
    const auto t1_band = std::chrono::steady_clock::now();

    // Pure FWHT-128 throughput (AVX-512 vs scalar, float)
    const int fwht_iters = std::max(200, bench_iters * 10);
    float fwht_buf[kHeadDim];
    const auto t0_fwht_avx = std::chrono::steady_clock::now();
    for (int it = 0; it < fwht_iters; ++it) {
        for (int qi = 0; qi < n_queries; ++qi) {
            fwht128_lithe_avx512(
                q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim,
                fwht_buf, 0xA55A1234DEADBEEFULL, 0x5AA5F00DCAFEBABEULL
            );
            sink += static_cast<uint64_t>(fwht_buf[0] > 0.0f);
        }
    }
    const auto t1_fwht_avx = std::chrono::steady_clock::now();

    const auto t0_fwht_scl = std::chrono::steady_clock::now();
    for (int it = 0; it < fwht_iters; ++it) {
        for (int qi = 0; qi < n_queries; ++qi) {
            fwht128_lithe_scalar(
                q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim,
                fwht_buf, 0xA55A1234DEADBEEFULL, 0x5AA5F00DCAFEBABEULL
            );
            sink += static_cast<uint64_t>(fwht_buf[0] > 0.0f);
        }
    }
    const auto t1_fwht_scl = std::chrono::steady_clock::now();

    const double total_bench_pairs = static_cast<double>(bench_iters) * static_cast<double>(total_pairs);
    const double avx_ns = std::chrono::duration<double, std::nano>(t1_avx - t0_avx).count();
    const double scl_ns = std::chrono::duration<double, std::nano>(t1_scl - t0_scl).count();
    const double lithe_avx_ns = std::chrono::duration<double, std::nano>(t1_lithe_avx - t0_lithe_avx).count();
    const double band_ns = std::chrono::duration<double, std::nano>(t1_band - t0_band).count();
    const double fwht_vecs = static_cast<double>(fwht_iters) * static_cast<double>(n_queries);
    const double fwht_avx_ns = std::chrono::duration<double, std::nano>(t1_fwht_avx - t0_fwht_avx).count() / fwht_vecs;
    const double fwht_scl_ns = std::chrono::duration<double, std::nano>(t1_fwht_scl - t0_fwht_scl).count() / fwht_vecs;

    const double sr_rope = static_cast<double>(rope_skips_total) / static_cast<double>(total_pairs);
    const double sr_lithe = static_cast<double>(lithe_skips_total) / static_cast<double>(total_pairs);
    const double sr_band = static_cast<double>(band_cs_skips_once) / static_cast<double>(total_pairs);

    const double dram_band_raw = static_cast<double>(k_comp_bytes + 2 * n_bands) + (1.0 - sr_band) * 256.0;
    const double dram_rope_raw = static_cast<double>(k_comp_bytes + kMetaBytes24) + (1.0 - sr_rope) * 256.0;
    const double dram_rope_zb_fp16 = static_cast<double>(k_comp_bytes + kMetaBytes24) + (1.0 - sr_rope) * zb_st.mean_framed_bytes_fp16;
    const double dram_rope_zb_bf16 = static_cast<double>(k_comp_bytes + kMetaBytes24) + (1.0 - sr_rope) * zb_st.mean_framed_bytes_bf16;
    const double dram_saved_pct_fused_fp16 = 100.0 * (dram_band_raw - dram_rope_zb_fp16) / std::max(dram_band_raw, 1e-9);
    const double dram_saved_pct_fused_bf16 = 100.0 * (dram_band_raw - dram_rope_zb_bf16) / std::max(dram_band_raw, 1e-9);

    std::cout << std::fixed << std::setprecision(8)
              << "{"
              << "\"sizeof_KeyWiMeta24\":" << sizeof(KeyWiMeta24) << ","
              << "\"alignof_KeyWiMeta24\":" << alignof(KeyWiMeta24) << ","
              << "\"avx512_enabled\":" << (SPHERELUT_ZBL_HAS_AVX512 ? "true" : "false") << ","
              << "\"kFp32UlpGuard\":" << kFp32UlpGuard << ","
              << "\"total_pairs\":" << total_pairs << ","
              << "\"rope_m24\":{"
              << "\"basis_orth_defect\":" << basis_rope.orth_defect << ","
              << "\"basis_gamma_d_guard\":" << basis_rope.gamma_d_guard << ","
              << "\"corr_violations\":" << rope_corr_viol << ","
              << "\"raw_violations\":" << rope_raw_viol << ","
              << "\"false_skips\":" << rope_false_skips << ","
              << "\"max_avx_vs_scalar_eps\":" << rope_max_avx_eps << ","
              << "\"max_avx_vs_scalar_shift\":" << rope_max_avx_shift << ","
              << "\"max_avx_vs_scalar_u\":" << rope_max_avx_u << ","
              << "\"max_avx_vs_scalar_qorth\":" << rope_max_avx_qo
              << "},"
              << "\"lithe_fast_m24\":{"
              << "\"dense_basis_bytes\":0,"
              << "\"basis_orth_defect\":" << basis_lithe.orth_defect << ","
              << "\"basis_gamma_d_guard\":" << basis_lithe.gamma_d_guard << ","
              << "\"corr_violations\":" << lithe_corr_viol << ","
              << "\"raw_violations\":" << lithe_raw_viol << ","
              << "\"false_skips\":" << lithe_false_skips << ","
              << "\"max_avx_vs_scalar_eps\":" << lithe_max_avx_eps << ","
              << "\"max_avx_vs_scalar_shift\":" << lithe_max_avx_shift << ","
              << "\"max_avx_vs_scalar_u\":" << lithe_max_avx_u << ","
              << "\"max_avx_vs_scalar_qorth\":" << lithe_max_avx_qo << ","
              << "\"fwht_self_test_ok\":" << (lithe_st.ok ? "true" : "false") << ","
              << "\"fwht_orth_err_trivial\":" << lithe_st.orth_err_trivial << ","
              << "\"fwht_orth_err_signed\":" << lithe_st.orth_err_signed << ","
              << "\"fwht_rope_comm_err_trivial\":" << lithe_st.rope_comm_err_trivial << ","
              << "\"fwht_rope_comm_err_signed\":" << lithe_st.rope_comm_err_signed << ","
              << "\"fwht_max_avx_vs_scalar_f64\":" << lithe_st.max_avx_vs_scalar_f64 << ","
              << "\"fwht_max_avx_vs_scalar_f32\":" << lithe_st.max_avx_vs_scalar_f32
              << "},"
              << "\"zipback\":{"
              << "\"exhaustive_65536_ok\":" << (zb_st.exhaustive_65536_ok ? "true" : "false") << ","
              << "\"all_keys_fp16_mismatches\":" << zb_st.all_keys_fp16_mismatches << ","
              << "\"all_keys_bf16_mismatches\":" << zb_st.all_keys_bf16_mismatches << ","
              << "\"all_bitflips_rejected\":" << (zb_st.all_bitflips_rejected ? "true" : "false") << ","
              << "\"all_truncations_rejected\":" << (zb_st.all_truncations_rejected ? "true" : "false") << ","
              << "\"trailing_garbage_rejected\":" << (zb_st.trailing_garbage_rejected ? "true" : "false") << ","
              << "\"canonical_bitmap_rejected\":" << (zb_st.canonical_bitmap_rejected ? "true" : "false") << ","
              << "\"oob_zrun_rejected\":" << (zb_st.oob_zrun_rejected ? "true" : "false") << ","
              << "\"mean_framed_bytes_fp16\":" << zb_st.mean_framed_bytes_fp16 << ","
              << "\"mean_framed_bytes_bf16\":" << zb_st.mean_framed_bytes_bf16 << ","
              << "\"max_framed_bytes_fp16\":" << zb_st.max_framed_bytes_fp16 << ","
              << "\"max_framed_bytes_bf16\":" << zb_st.max_framed_bytes_bf16 << ","
              << "\"compression_ratio_fp16\":" << (256.0 / std::max(zb_st.mean_framed_bytes_fp16, 1e-9)) << ","
              << "\"compression_ratio_bf16\":" << (256.0 / std::max(zb_st.mean_framed_bytes_bf16, 1e-9)) << ","
              << "\"encode_ns_per_key\":" << zb_st.encode_ns_per_key << ","
              << "\"decode_ns_per_key\":" << zb_st.decode_ns_per_key
              << "},"
              << "\"edge_regressions\":{"
              << "\"subthreshold_ue5m3_sweep_ok\":" << (er.subthreshold_ue5m3_sweep_ok ? "true" : "false") << ","
              << "\"subthreshold_e2e_ok\":" << (er.subthreshold_e2e_ok ? "true" : "false") << ","
              << "\"overflow_fail_closed_ok\":" << (er.overflow_fail_closed_ok ? "true" : "false") << ","
              << "\"walsh_cancel_ok\":" << (er.walsh_cancel_ok ? "true" : "false") << ","
              << "\"nan_inf_fail_closed_ok\":" << (er.nan_inf_fail_closed_ok ? "true" : "false") << ","
              << "\"walsh_violations_scalar\":" << er.walsh_violations_scalar << ","
              << "\"walsh_violations_avx512\":" << er.walsh_violations_avx512 << ","
              << "\"walsh_max_avx_vs_scalar_u\":" << er.walsh_max_avx_vs_scalar_u << ","
              << "\"walsh_max_avx_vs_scalar_eps\":" << er.walsh_max_avx_vs_scalar_eps
              << "},"
              << "\"mutants\":{"
              << "\"m1_drop_eps_orth_violations\":" << mut1_drop_orth_viol << ","
              << "\"m2_halve_s_c_violations\":" << mut2_halve_sc_viol << ","
              << "\"m3_wrong_q_orth_violations\":" << mut3_wrong_qorth_viol << ","
              << "\"m4_inverted_skip_false_skips\":" << mut4_inv_skip_false << ","
              << "\"m5_zipback_bitflip_rejected\":" << (zb_st.all_bitflips_rejected ? "true" : "false") << ","
              << "\"m6_zipback_trunc_and_trail_rejected\":"
              << ((zb_st.all_truncations_rejected && zb_st.trailing_garbage_rejected) ? "true" : "false")
              << "},"
              << "\"bench\":{"
              << "\"bench_iters\":" << bench_iters << ","
              << "\"keywi24_avx512_ns_per_key\":" << (avx_ns / total_bench_pairs) << ","
              << "\"keywi24_avx512_mkeys_per_sec\":" << (total_bench_pairs / (avx_ns * 1e-3)) << ","
              << "\"keywi24_scalar_ns_per_key\":" << (scl_ns / total_bench_pairs) << ","
              << "\"keywi24_scalar_mkeys_per_sec\":" << (total_bench_pairs / (scl_ns * 1e-3)) << ","
              << "\"lithe24_avx512_ns_per_key\":" << (lithe_avx_ns / total_bench_pairs) << ","
              << "\"lithe24_avx512_mkeys_per_sec\":" << (total_bench_pairs / (lithe_avx_ns * 1e-3)) << ","
              << "\"band_cs_ns_per_key\":" << (band_ns / total_bench_pairs) << ","
              << "\"band_cs_mkeys_per_sec\":" << (total_bench_pairs / (band_ns * 1e-3)) << ","
              << "\"avx512_speedup_vs_scalar\":" << (scl_ns / std::max(avx_ns, 1.0)) << ","
              << "\"fwht128_avx512_ns_per_vec\":" << fwht_avx_ns << ","
              << "\"fwht128_scalar_ns_per_vec\":" << fwht_scl_ns << ","
              << "\"fwht128_avx512_speedup\":" << (fwht_scl_ns / std::max(fwht_avx_ns, 1e-9)) << ","
              << "\"skip_rate_rope_m24\":" << sr_rope << ","
              << "\"skip_rate_lithe_fast_m24\":" << sr_lithe << ","
              << "\"skip_rate_band_cs\":" << sr_band << ","
              << "\"lift_pp_rope24_vs_band_cs\":" << (100.0 * (sr_rope - sr_band)) << ","
              << "\"net_dram_bytes_band_cs_raw\":" << dram_band_raw << ","
              << "\"net_dram_bytes_rope24_raw\":" << dram_rope_raw << ","
              << "\"net_dram_bytes_rope24_zipback_fp16\":" << dram_rope_zb_fp16 << ","
              << "\"net_dram_bytes_rope24_zipback_bf16\":" << dram_rope_zb_bf16 << ","
              << "\"dram_bytes_saved_pct_fused_fp16\":" << dram_saved_pct_fused_fp16 << ","
              << "\"dram_bytes_saved_pct_fused_bf16\":" << dram_saved_pct_fused_bf16 << ","
              << "\"sink\":" << static_cast<uint64_t>(sink)
              << "}"
              << "}\n";
    return 0;
}
"""


def _safe_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["HIPPO_TELEMETRY"] = "0"
    env["CONNECTOME_DISABLE_LEDGER"] = "1"
    env["ELAN_NO_UPDATE"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


def _discover_vcvars64() -> Path | None:
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.is_file():
        proc = subprocess.run(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            cand = Path(proc.stdout.strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if cand.is_file():
                return cand
    for raw in (
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
    ):
        cand = Path(raw)
        if cand.is_file():
            return cand
    return None


def _compile_zbl_harness(build_dir: Path) -> tuple[Path, str, int]:
    src = build_dir / "zbl_test_harness.cpp"
    src.write_text(CPP_HARNESS_SOURCE.lstrip("\n"), encoding="utf-8", newline="\n")
    exe = build_dir / ("zbl_test_harness.exe" if os.name == "nt" else "zbl_test_harness")

    vcvars = _discover_vcvars64() if os.name == "nt" else None
    if vcvars is not None:
        obj_dir = build_dir / "obj"
        obj_dir.mkdir(parents=True, exist_ok=True)
        bat = build_dir / "build_zbl_harness.bat"
        bat_content = (
            "@echo off\n"
            f'call "{vcvars}" >nul || exit /b 1\n'
            f'cl /nologo /O2 /arch:AVX512 /std:c++20 /EHsc /W4 /WX '
            f'/I"{RUNTIME_DIR}" /Fo"{obj_dir}\\\\" /Fe"{exe}" "{src}"\n'
        )
        bat.write_text(bat_content, encoding="utf-8", newline="\r\n")
        proc = subprocess.run(
            ["cmd.exe", "/c", str(bat)],
            capture_output=True,
            text=True,
            env=_safe_env(),
            check=False,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        warn_count = len(re.findall(r"\bwarning\s+C\d+:", combined, flags=re.IGNORECASE))
        assert proc.returncode == 0, f"MSVC /W4 /WX compile failed:\n{combined}"
        assert warn_count == 0, f"Unexpected compiler warnings ({warn_count}):\n{combined}"
        assert exe.is_file()
        return exe, "msvc_cl_avx512_w4_wx", warn_count

    for compiler in ("clang++", "g++"):
        comp_path = shutil.which(compiler)
        if comp_path is not None:
            proc = subprocess.run(
                [
                    comp_path,
                    "-O3",
                    "-std=c++20",
                    "-mavx512f",
                    "-mf16c",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{RUNTIME_DIR}",
                    str(src),
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
                env=_safe_env(),
                check=False,
            )
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            assert proc.returncode == 0, f"{compiler} compile failed:\n{combined}"
            assert exe.is_file()
            return exe, f"{compiler}_avx512_werror", 0

    raise RuntimeError("No C++20 compiler found (checked MSVC vswhere/vcvars64, clang++, g++)")


def _write_workload_bin(
    path: Path,
    *,
    D_rope: np.ndarray,
    lithe_pairs: list[int],
    k_true: np.ndarray,
    k_hat: np.ndarray,
    k_bf16_u16: np.ndarray,
    khat_bf16_u16: np.ndarray,
    q_dec: np.ndarray,
    dim_perm: np.ndarray,
    band_slices: tuple[tuple[int, int], ...],
    band_e_l2: np.ndarray,
    k_comp_bytes: int,
    logit_scale: float,
    tau: float,
) -> None:
    n_keys = int(k_true.shape[0])
    n_queries = int(q_dec.shape[0])
    n_bands = len(band_slices)
    assert len(lithe_pairs) == 12
    band_bounds = np.array([v for pair in band_slices for v in pair], dtype="<i4")
    with path.open("wb") as f:
        f.write(struct.pack("<iiiiff", n_keys, n_queries, n_bands, k_comp_bytes, logit_scale, tau))
        f.write(np.ascontiguousarray(D_rope, dtype="<f8").tobytes())
        f.write(np.asarray(lithe_pairs, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(k_true, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(k_hat, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(k_bf16_u16, dtype="<u2").tobytes())
        f.write(np.ascontiguousarray(khat_bf16_u16, dtype="<u2").tobytes())
        f.write(np.ascontiguousarray(q_dec, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(dim_perm, dtype="<i4").tobytes())
        f.write(band_bounds.tobytes())
        f.write(np.ascontiguousarray(band_e_l2, dtype="<f4").tobytes())


def _read_results_bin(path: Path, n_queries: int, n_keys: int) -> dict[str, np.ndarray]:
    n = n_queries * n_keys
    raw = path.read_bytes()
    off = 0
    eps_total = np.frombuffer(raw, dtype="<f4", count=n, offset=off).reshape(n_queries, n_keys).copy()
    off += n * 4
    eps_raw = np.frombuffer(raw, dtype="<f4", count=n, offset=off).reshape(n_queries, n_keys).copy()
    off += n * 4
    shift = np.frombuffer(raw, dtype="<f4", count=n, offset=off).reshape(n_queries, n_keys).copy()
    off += n * 4
    eps_round = np.frombuffer(raw, dtype="<f4", count=n, offset=off).reshape(n_queries, n_keys).copy()
    off += n * 4
    eps_orth = np.frombuffer(raw, dtype="<f4", count=n, offset=off).reshape(n_queries, n_keys).copy()
    off += n * 4
    eps_fp = np.frombuffer(raw, dtype="<f4", count=n, offset=off).reshape(n_queries, n_keys).copy()
    off += n * 4
    skip = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off).reshape(n_queries, n_keys).astype(bool)
    off += n
    assert off == len(raw)
    return {
        "eps_total": eps_total,
        "eps_raw": eps_raw,
        "shift": shift,
        "eps_round": eps_round,
        "eps_orth": eps_orth,
        "eps_fp": eps_fp,
        "skip": skip,
    }


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def _audit_lean_t9_suite() -> dict[str, Any]:
    lean_path = LEAN_DIR / "ZipBackLitheProof.lean"
    raw_bytes = lean_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "ZipBackLitheProof.lean must be 100% LF"
    lean_code = _strip_lean_comments(raw_bytes.decode("utf-8"))
    assert "import Mathlib" not in lean_code
    assert not re.search(r"\bnative_decide\b", lean_code)
    assert not re.search(r"\bbv_decide\b", lean_code)
    assert not re.search(r"\bsorry\b", lean_code)

    # Check Challenge.lean pins all T9 theorems
    challenge_src = (LEAN_DIR / "Challenge.lean").read_text(encoding="utf-8")
    for thm in T9_THEOREMS:
        assert f"#print axioms {thm}" in challenge_src, f"Missing #print axioms pin in Challenge.lean: {thm}"

    build_proc = subprocess.run(
        ["lake", "build"],
        cwd=LEAN_DIR,
        capture_output=True,
        text=True,
        env=_safe_env(),
        check=False,
    )
    assert build_proc.returncode == 0, f"lake build failed:\n{build_proc.stdout}\n{build_proc.stderr}"

    axiom_script = (
        "import ZipBackLitheProof\n"
        + "\n".join(f"#print axioms {thm}" for thm in T9_THEOREMS)
        + "\n"
    )
    ax_proc = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        cwd=LEAN_DIR,
        input=axiom_script,
        capture_output=True,
        text=True,
        env=_safe_env(),
        check=False,
    )
    assert ax_proc.returncode == 0, f"axiom audit failed:\n{ax_proc.stdout}\n{ax_proc.stderr}"

    axiom_map: dict[str, list[str]] = {}
    for line in ax_proc.stdout.splitlines():
        s = line.strip()
        for thm in T9_THEOREMS:
            if f"'{thm}'" not in s:
                continue
            if "does not depend on any axioms" in s:
                axiom_map[thm] = []
            elif "depends on axioms:" in s:
                bracket = s.split("depends on axioms:", 1)[1].strip()
                items = [x.strip() for x in bracket.strip("[]").split(",") if x.strip()]
                axiom_map[thm] = items
    assert len(axiom_map) == len(T9_THEOREMS), f"Missing T9 theorem axioms: {axiom_map}"
    for thm, axs in axiom_map.items():
        for bad in FORBIDDEN_AXIOMS:
            assert bad not in axs, f"Forbidden axiom {bad} found in {thm}: {axs}"
        assert set(axs) <= {"propext", "Classical.choice", "Quot.sound"}, (
            f"Unexpected axioms in {thm}: {axs}"
        )
    assert axiom_map["ZipBackLithe.zipback_lithe_concrete_non_vacuity_witness"] == []

    neg_results: dict[str, dict[str, Any]] = {}
    for rel in NEG_T9_FILES:
        neg_path = LEAN_DIR / rel
        assert neg_path.is_file(), f"Missing negative control: {neg_path}"
        assert b"\r\n" not in neg_path.read_bytes(), f"{rel} must be 100% LF"
        proc = subprocess.run(
            ["lake", "env", "lean", str(neg_path)],
            cwd=LEAN_DIR,
            capture_output=True,
            text=True,
            env=_safe_env(),
            check=False,
        )
        out_all = (proc.stdout or "") + "\n" + (proc.stderr or "")
        has_decide_false = ("decide" in out_all.lower()) and ("false" in out_all.lower())
        neg_results[rel] = {
            "returncode": int(proc.returncode),
            "decide_falsity_confirmed": has_decide_false,
        }
        assert proc.returncode == 1, f"Negative control did not fail with rc=1: {rel} (rc={proc.returncode})"
        assert has_decide_false, f"Negative control did not fail via decide falsity: {rel}\n{out_all}"

    return {
        "toolchain": (LEAN_DIR / "lean-toolchain").read_text(encoding="utf-8").strip(),
        "lake_build_rc": build_proc.returncode,
        "t9_theorem_count": len(T9_THEOREMS),
        "t9_axioms": axiom_map,
        "zero_forbidden_axioms": True,
        "neg_controls_failed_count": sum(1 for v in neg_results.values() if v["returncode"] == 1),
        "neg_controls_total": len(NEG_T9_FILES),
        "neg_controls": neg_results,
    }


@pytest.fixture(scope="module")
def lean_t9_audit_result() -> dict[str, Any]:
    return _audit_lean_t9_suite()


@pytest.fixture(scope="module")
def compiled_zbl_harness(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str, int]:
    build_dir = tmp_path_factory.mktemp("zbl_cpp20_build")
    return _compile_zbl_harness(build_dir)


def test_lean_t9_build_axioms_and_negative_controls(lean_t9_audit_result: dict[str, Any]) -> None:
    """Verify Lean 4.36.0 `lake build`, `Challenge.lean` T9 axiom pins, and 3/3 failing neg controls."""
    assert lean_t9_audit_result["lake_build_rc"] == 0
    assert lean_t9_audit_result["t9_theorem_count"] == len(T9_THEOREMS)
    assert lean_t9_audit_result["neg_controls_failed_count"] == 3


def test_cpp20_zipback_lithe_parity_soundness_mutants_and_receipt(
    compiled_zbl_harness: tuple[Path, str, int],
    lean_t9_audit_result: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify C++20 AVX-512 KeyWi-24 + LITHE + ZipBack parity, 0 violations, 6/6 mutants, and receipt."""
    exe_path, compiler_id, compiler_warnings = compiled_zbl_harness
    assert compiler_warnings == 0
    assert b"\r\n" not in (RUNTIME_DIR / "ezkv_zipback_lithe_v24.hpp").read_bytes()

    scale = 1.0 / math.sqrt(float(HEAD_DIM))
    tau = 0.45

    # Regime 1: Shifted EZ2-64B (256 keys x 128 queries [64 decode + 64 adversarial] = 32,768 pairs)
    wl_ez2 = synthesize_bf16_fused_workload(
        seed=20261228,
        n_keys=256,
        n_prefill_q=256,
        n_decode_q=64,
        profile_id=PROFILE_EZLATTICE2_64B,
        decode_pos_offset=2048,
        shift_mix=0.10,
    )
    D_rope_ez2, _ = extract_prefill_directions(wl_ez2["q_prefill"], m_dirs=24, rope_closed=True)
    D_lithe_ez2, _, meta_lithe_ez2 = extract_lithe_twin_hadamard_basis(
        wl_ez2["q_prefill"], m_dirs=24, block_size=64, mode="fast_select"
    )
    lithe_pairs_ez2 = list(meta_lithe_ez2["selected_pair_indices"])

    idx_rope_ez2 = build_keywi_index_with_basis(
        wl_ez2["k_true"],
        wl_ez2["k_hat"],
        D_rope_ez2,
        profile_id=PROFILE_EZLATTICE2_64B,
        dim_perm=wl_ez2["dim_perm"],
        coeff_bits=4,
        rope_closed=True,
        use_delta_l2=True,
    )
    idx_lithe_ez2 = build_keywi_index_with_basis(
        wl_ez2["k_true"],
        wl_ez2["k_hat"],
        D_lithe_ez2,
        profile_id=PROFILE_EZLATTICE2_64B,
        dim_perm=wl_ez2["dim_perm"],
        coeff_bits=4,
        rope_closed=True,
        use_delta_l2=True,
    )

    e_s = wl_ez2["k_true"] - wl_ez2["k_hat"]
    c_s = e_s @ idx_rope_ez2.basis_D
    r_s = e_s - c_s @ idx_rope_ez2.basis_D.T
    delta_s = c_s - idx_rope_ez2.c_hat
    rng_adv = np.random.default_rng(20261227)
    q_adv = np.vstack(
        [
            e_s[:16],
            r_s[:16],
            np.sign(delta_s[:16]) @ idx_rope_ez2.basis_D.T,
            rng_adv.standard_normal((16, HEAD_DIM)),
        ]
    )
    q_combined_ez2 = np.vstack([wl_ez2["q_decode"], q_adv])
    assert q_combined_ez2.shape == (128, HEAD_DIM)

    py_rope_ez2 = compute_certified_bounds(q_combined_ez2, idx_rope_ez2, logit_scale=scale)
    py_lithe_ez2 = compute_certified_bounds(q_combined_ez2, idx_lithe_ez2, logit_scale=scale)

    wl_bin_ez2 = tmp_path / "wl_ez2_combined.bin"
    rope_out_ez2 = tmp_path / "rope_ez2.bin"
    lithe_out_ez2 = tmp_path / "lithe_ez2.bin"
    _write_workload_bin(
        wl_bin_ez2,
        D_rope=D_rope_ez2,
        lithe_pairs=lithe_pairs_ez2,
        k_true=wl_ez2["k_true"],
        k_hat=wl_ez2["k_hat"],
        k_bf16_u16=wl_ez2["k_bf16_u16"],
        khat_bf16_u16=wl_ez2["khat_bf16_u16"],
        q_dec=q_combined_ez2,
        dim_perm=wl_ez2["dim_perm"],
        band_slices=idx_rope_ez2.band_slices,
        band_e_l2=idx_rope_ez2.band_e_l2_ceil,
        k_comp_bytes=int(wl_ez2["profile_info"]["k_bytes"]),
        logit_scale=scale,
        tau=tau,
    )

    proc_ez2 = subprocess.run(
        [str(exe_path), str(wl_bin_ez2), str(rope_out_ez2), str(lithe_out_ez2), "100"],
        capture_output=True,
        text=True,
        env=_safe_env(),
        check=False,
    )
    assert proc_ez2.returncode == 0, f"Harness failed:\n{proc_ez2.stdout}\n{proc_ez2.stderr}"
    cpp_ez2 = json.loads(proc_ez2.stdout.strip())
    arr_rope_ez2 = _read_results_bin(rope_out_ez2, q_combined_ez2.shape[0], wl_ez2["k_true"].shape[0])
    arr_lithe_ez2 = _read_results_bin(lithe_out_ez2, q_combined_ez2.shape[0], wl_ez2["k_true"].shape[0])

    # Wire layout & global soundness invariants
    assert cpp_ez2["sizeof_KeyWiMeta24"] == 17
    assert cpp_ez2["alignof_KeyWiMeta24"] == 1
    assert cpp_ez2["kFp32UlpGuard"] >= 1.6e-5 - 1e-12
    assert cpp_ez2["total_pairs"] == 32768

    # Track A: m=24 RoPE-closed KeyWi soundness + exact 0.0 AVX-512 vs scalar diff
    rm = cpp_ez2["rope_m24"]
    assert rm["corr_violations"] == 0
    assert rm["raw_violations"] == 0
    assert rm["false_skips"] == 0
    assert rm["max_avx_vs_scalar_eps"] == 0.0
    assert rm["max_avx_vs_scalar_shift"] == 0.0
    assert rm["max_avx_vs_scalar_u"] == 0.0
    assert rm["max_avx_vs_scalar_qorth"] == 0.0

    # Track B: Zero-basis LITHE Twin-Hadamard soundness + exact 0.0 orth_defect & AVX-512 vs scalar diff
    lm = cpp_ez2["lithe_fast_m24"]
    assert lm["dense_basis_bytes"] == 0
    assert lm["basis_orth_defect"] == 0.0
    assert lm["corr_violations"] == 0
    assert lm["raw_violations"] == 0
    assert lm["false_skips"] == 0
    assert lm["max_avx_vs_scalar_eps"] == 0.0
    assert lm["max_avx_vs_scalar_shift"] == 0.0
    assert lm["max_avx_vs_scalar_u"] == 0.0
    assert lm["max_avx_vs_scalar_qorth"] == 0.0
    assert lm["fwht_self_test_ok"] is True
    assert lm["fwht_orth_err_trivial"] == 0.0
    assert lm["fwht_orth_err_signed"] == 0.0
    assert lm["fwht_rope_comm_err_trivial"] == 0.0
    assert lm["fwht_rope_comm_err_signed"] == 0.0
    assert lm["fwht_max_avx_vs_scalar_f64"] == 0.0
    assert lm["fwht_max_avx_vs_scalar_f32"] == 0.0

    # ZipBack 100% lossless + fail-closed integrity checks
    zb = cpp_ez2["zipback"]
    assert zb["exhaustive_65536_ok"] is True
    assert zb["all_keys_fp16_mismatches"] == 0
    assert zb["all_keys_bf16_mismatches"] == 0
    assert zb["all_bitflips_rejected"] is True
    assert zb["all_truncations_rejected"] is True
    assert zb["trailing_garbage_rejected"] is True
    assert zb["canonical_bitmap_rejected"] is True
    assert zb["oob_zrun_rejected"] is True
    assert zb["mean_framed_bytes_fp16"] < BF16_KEY_BYTES
    assert zb["mean_framed_bytes_bf16"] < BF16_KEY_BYTES

    # Edge regressions (subthreshold, overflow, Walsh cancel, NaN/Inf)
    er = cpp_ez2["edge_regressions"]
    assert er["subthreshold_ue5m3_sweep_ok"] is True
    assert er["subthreshold_e2e_ok"] is True
    assert er["overflow_fail_closed_ok"] is True
    assert er["walsh_cancel_ok"] is True
    assert er["walsh_violations_scalar"] == 0
    assert er["walsh_violations_avx512"] == 0
    assert er["walsh_max_avx_vs_scalar_u"] == 0.0
    assert er["walsh_max_avx_vs_scalar_eps"] == 0.0
    assert er["nan_inf_fail_closed_ok"] is True

    # 6/6 hard-negative mutants caught
    mut = cpp_ez2["mutants"]
    assert mut["m1_drop_eps_orth_violations"] > 0
    assert mut["m2_halve_s_c_violations"] > 0
    assert mut["m3_wrong_q_orth_violations"] > 0
    assert mut["m4_inverted_skip_false_skips"] > 0
    assert mut["m5_zipback_bitflip_rejected"] is True
    assert mut["m6_zipback_trunc_and_trail_rejected"] is True

    # Python vs C++ geometric parity (<= 1e-5) for BOTH RoPE-closed m=24 and LITHE fast m=24
    py_geom_rope = py_rope_ez2["eps_round"] + py_rope_ez2["eps_orth"]
    cpp_geom_rope = arr_rope_ez2["eps_round"] + arr_rope_ez2["eps_orth"]
    max_diff_geom_rope = float(np.max(np.abs(cpp_geom_rope - py_geom_rope)))
    max_diff_shift_rope = float(np.max(np.abs(arr_rope_ez2["shift"] - py_rope_ez2["keywi_shift"])))
    min_slack_rope = float(np.min(arr_rope_ez2["eps_total"] - py_rope_ez2["keywi_corrected"]))
    assert max_diff_geom_rope <= 1e-5, f"max_diff_geom_rope={max_diff_geom_rope}"
    assert max_diff_shift_rope <= 1e-5, f"max_diff_shift_rope={max_diff_shift_rope}"
    assert min_slack_rope >= -1e-6, f"C++ RoPE-24 under-bounded Python: {min_slack_rope}"

    py_geom_lithe = py_lithe_ez2["eps_round"] + py_lithe_ez2["eps_orth"]
    cpp_geom_lithe = arr_lithe_ez2["eps_round"] + arr_lithe_ez2["eps_orth"]
    max_diff_geom_lithe = float(np.max(np.abs(cpp_geom_lithe - py_geom_lithe)))
    max_diff_shift_lithe = float(np.max(np.abs(arr_lithe_ez2["shift"] - py_lithe_ez2["keywi_shift"])))
    min_slack_lithe = float(np.min(arr_lithe_ez2["eps_total"] - py_lithe_ez2["keywi_corrected"]))
    assert max_diff_geom_lithe <= 1e-5, f"max_diff_geom_lithe={max_diff_geom_lithe}"
    assert max_diff_shift_lithe <= 1e-5, f"max_diff_shift_lithe={max_diff_shift_lithe}"
    assert min_slack_lithe >= -1e-6, f"C++ LITHE-24 under-bounded Python: {min_slack_lithe}"

    # Ground-truth float64 skip check (0 false skips, 0 unsound extra skips vs Python)
    true_err_rope = np.abs((q_combined_ez2 @ e_s.T) * scale - arr_rope_ez2["shift"].astype(np.float64))
    true_err_lithe = np.abs((q_combined_ez2 @ e_s.T) * scale - arr_lithe_ez2["shift"].astype(np.float64))
    assert int(np.sum(true_err_rope > arr_rope_ez2["eps_total"].astype(np.float64))) == 0
    assert int(np.sum(true_err_lithe > arr_lithe_ez2["eps_total"].astype(np.float64))) == 0
    assert int(np.sum(arr_rope_ez2["skip"] & (true_err_rope > tau))) == 0
    assert int(np.sum(arr_lithe_ez2["skip"] & (true_err_lithe > tau))) == 0
    assert int(np.sum(arr_rope_ez2["skip"] & ~(py_rope_ez2["keywi_corrected"] <= tau))) == 0
    assert int(np.sum(arr_lithe_ez2["skip"] & ~(py_lithe_ez2["keywi_corrected"] <= tau))) == 0

    # Regime 2: Decode-only shifted EZ2-64B (16,384 pairs) paired CPU microbench
    wl_bin_bench = tmp_path / "wl_ez2_decode.bin"
    rope_out_bench = tmp_path / "rope_decode.bin"
    lithe_out_bench = tmp_path / "lithe_decode.bin"
    _write_workload_bin(
        wl_bin_bench,
        D_rope=D_rope_ez2,
        lithe_pairs=lithe_pairs_ez2,
        k_true=wl_ez2["k_true"],
        k_hat=wl_ez2["k_hat"],
        k_bf16_u16=wl_ez2["k_bf16_u16"],
        khat_bf16_u16=wl_ez2["khat_bf16_u16"],
        q_dec=wl_ez2["q_decode"],
        dim_perm=wl_ez2["dim_perm"],
        band_slices=idx_rope_ez2.band_slices,
        band_e_l2=idx_rope_ez2.band_e_l2_ceil,
        k_comp_bytes=int(wl_ez2["profile_info"]["k_bytes"]),
        logit_scale=scale,
        tau=tau,
    )
    proc_bench = subprocess.run(
        [str(exe_path), str(wl_bin_bench), str(rope_out_bench), str(lithe_out_bench), "250"],
        capture_output=True,
        text=True,
        env=_safe_env(),
        check=False,
    )
    assert proc_bench.returncode == 0, f"Bench failed:\n{proc_bench.stdout}\n{proc_bench.stderr}"
    cpp_bench = json.loads(proc_bench.stdout.strip())
    assert cpp_bench["rope_m24"]["corr_violations"] == 0
    assert cpp_bench["lithe_fast_m24"]["corr_violations"] == 0
    assert cpp_bench["bench"]["lift_pp_rope24_vs_band_cs"] >= 20.0
    assert cpp_bench["bench"]["dram_bytes_saved_pct_fused_fp16"] > 30.0
    assert cpp_bench["bench"]["dram_bytes_saved_pct_fused_bf16"] > 30.0

    # Regime 3: Shifted EZ3-96B (16,384 pairs) parity, ZipBack lossless, & soundness
    wl_ez3 = synthesize_bf16_fused_workload(
        seed=20261229,
        n_keys=256,
        n_prefill_q=256,
        n_decode_q=64,
        profile_id=PROFILE_EZLATTICE3_96B,
        decode_pos_offset=2048,
        shift_mix=0.10,
    )
    D_rope_ez3, _ = extract_prefill_directions(wl_ez3["q_prefill"], m_dirs=24, rope_closed=True)
    D_lithe_ez3, _, meta_lithe_ez3 = extract_lithe_twin_hadamard_basis(
        wl_ez3["q_prefill"], m_dirs=24, block_size=64, mode="fast_select"
    )
    idx_rope_ez3 = build_keywi_index_with_basis(
        wl_ez3["k_true"],
        wl_ez3["k_hat"],
        D_rope_ez3,
        profile_id=PROFILE_EZLATTICE3_96B,
        dim_perm=wl_ez3["dim_perm"],
        coeff_bits=4,
        rope_closed=True,
        use_delta_l2=True,
    )
    idx_lithe_ez3 = build_keywi_index_with_basis(
        wl_ez3["k_true"],
        wl_ez3["k_hat"],
        D_lithe_ez3,
        profile_id=PROFILE_EZLATTICE3_96B,
        dim_perm=wl_ez3["dim_perm"],
        coeff_bits=4,
        rope_closed=True,
        use_delta_l2=True,
    )
    py_rope_ez3 = compute_certified_bounds(wl_ez3["q_decode"], idx_rope_ez3, logit_scale=scale)
    py_lithe_ez3 = compute_certified_bounds(wl_ez3["q_decode"], idx_lithe_ez3, logit_scale=scale)

    wl_bin_ez3 = tmp_path / "wl_ez3.bin"
    rope_out_ez3 = tmp_path / "rope_ez3.bin"
    lithe_out_ez3 = tmp_path / "lithe_ez3.bin"
    _write_workload_bin(
        wl_bin_ez3,
        D_rope=D_rope_ez3,
        lithe_pairs=list(meta_lithe_ez3["selected_pair_indices"]),
        k_true=wl_ez3["k_true"],
        k_hat=wl_ez3["k_hat"],
        k_bf16_u16=wl_ez3["k_bf16_u16"],
        khat_bf16_u16=wl_ez3["khat_bf16_u16"],
        q_dec=wl_ez3["q_decode"],
        dim_perm=wl_ez3["dim_perm"],
        band_slices=idx_rope_ez3.band_slices,
        band_e_l2=idx_rope_ez3.band_e_l2_ceil,
        k_comp_bytes=int(wl_ez3["profile_info"]["k_bytes"]),
        logit_scale=scale,
        tau=tau,
    )
    proc_ez3 = subprocess.run(
        [str(exe_path), str(wl_bin_ez3), str(rope_out_ez3), str(lithe_out_ez3), "100"],
        capture_output=True,
        text=True,
        env=_safe_env(),
        check=False,
    )
    assert proc_ez3.returncode == 0, f"EZ3 harness failed:\n{proc_ez3.stdout}\n{proc_ez3.stderr}"
    cpp_ez3 = json.loads(proc_ez3.stdout.strip())
    arr_rope_ez3 = _read_results_bin(rope_out_ez3, wl_ez3["q_decode"].shape[0], wl_ez3["k_true"].shape[0])
    arr_lithe_ez3 = _read_results_bin(lithe_out_ez3, wl_ez3["q_decode"].shape[0], wl_ez3["k_true"].shape[0])

    max_diff_geom_rope_ez3 = float(
        np.max(np.abs((arr_rope_ez3["eps_round"] + arr_rope_ez3["eps_orth"]) - (py_rope_ez3["eps_round"] + py_rope_ez3["eps_orth"])))
    )
    max_diff_geom_lithe_ez3 = float(
        np.max(np.abs((arr_lithe_ez3["eps_round"] + arr_lithe_ez3["eps_orth"]) - (py_lithe_ez3["eps_round"] + py_lithe_ez3["eps_orth"])))
    )
    assert cpp_ez3["rope_m24"]["corr_violations"] == 0
    assert cpp_ez3["lithe_fast_m24"]["corr_violations"] == 0
    assert cpp_ez3["rope_m24"]["max_avx_vs_scalar_eps"] == 0.0
    assert cpp_ez3["lithe_fast_m24"]["max_avx_vs_scalar_eps"] == 0.0
    assert cpp_ez3["zipback"]["all_keys_fp16_mismatches"] == 0
    assert cpp_ez3["zipback"]["all_keys_bf16_mismatches"] == 0
    assert max_diff_geom_rope_ez3 <= 1e-5
    assert max_diff_geom_lithe_ez3 <= 1e-5

    # Emit persistent Track 71-S receipt (100% LF, atomic write)
    receipt = {
        "schema_version": "w71.zipback_lithe_cpp_lean.v1",
        "arxiv_references": ["arXiv:2612.31856", "arXiv:2612.34404", "arXiv:2612.36193"],
        "device": "cpu_0B_gpu",
        "compiler": compiler_id,
        "compiler_warnings": compiler_warnings,
        "avx512_enabled": bool(cpp_ez2["avx512_enabled"]),
        "kFp32UlpGuard": float(cpp_ez2["kFp32UlpGuard"]),
        "wire_layout": {
            "struct": "spherelut::zipback_lithe::KeyWiMeta24",
            "sizeof_bytes": int(cpp_ez2["sizeof_KeyWiMeta24"]),
            "alignof_bytes": int(cpp_ez2["alignof_KeyWiMeta24"]),
            "raw_fp16_key_bytes": BF16_KEY_BYTES,
        },
        "lean_t9": lean_t9_audit_result,
        "cpp_parity_and_soundness": {
            "total_pairs_verified_per_basis": int(cpp_ez2["total_pairs"] + cpp_ez3["total_pairs"]),
            "total_basis_pair_checks": int(2 * (cpp_ez2["total_pairs"] + cpp_ez3["total_pairs"])),
            "ez2_shifted_plus_adversarial_pairs": int(cpp_ez2["total_pairs"]),
            "ez3_shifted_pairs": int(cpp_ez3["total_pairs"]),
            "total_soundness_violations": int(
                rm["corr_violations"]
                + rm["raw_violations"]
                + lm["corr_violations"]
                + lm["raw_violations"]
                + cpp_ez3["rope_m24"]["corr_violations"]
                + cpp_ez3["lithe_fast_m24"]["corr_violations"]
            ),
            "total_false_skips": int(
                rm["false_skips"]
                + lm["false_skips"]
                + cpp_ez3["rope_m24"]["false_skips"]
                + cpp_ez3["lithe_fast_m24"]["false_skips"]
            ),
            "rope_m24_ez2": {
                **rm,
                "max_abs_diff_geom_vs_python": max_diff_geom_rope,
                "max_abs_diff_shift_vs_python": max_diff_shift_rope,
                "min_slack_vs_python": min_slack_rope,
            },
            "lithe_fast_m24_ez2": {
                **lm,
                "max_abs_diff_geom_vs_python": max_diff_geom_lithe,
                "max_abs_diff_shift_vs_python": max_diff_shift_lithe,
                "min_slack_vs_python": min_slack_lithe,
            },
            "ez3_max_abs_diff_geom_rope": max_diff_geom_rope_ez3,
            "ez3_max_abs_diff_geom_lithe": max_diff_geom_lithe_ez3,
            "zipback_ez2": zb,
            "zipback_ez3": cpp_ez3["zipback"],
            "edge_regressions": er,
            "hard_negative_mutants_caught": 6,
            "hard_negative_mutants_total": 6,
            "hard_negative_mutants": mut,
        },
        "paired_cpu_microbench_ez2_shifted_tau_0p45": cpp_bench["bench"],
        "paired_cpu_microbench_ez3_shifted_tau_0p45": cpp_ez3["bench"],
    }
    target_receipt = (
        RECEIPT_PATH
        if os.environ.get("SPHERELUT_WRITE_RECEIPT") == "1"
        else (tmp_path / RECEIPT_PATH.name)
    )
    target_receipt.parent.mkdir(parents=True, exist_ok=True)
    tmp_receipt = target_receipt.with_suffix(".json.tmp")
    tmp_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp_receipt.replace(target_receipt)
    assert target_receipt.is_file()
    assert b"\r\n" not in target_receipt.read_bytes()
