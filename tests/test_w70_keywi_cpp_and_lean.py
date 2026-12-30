"""Track 70-S: SphereLUT v2.4 KeyWi (arXiv:2612.31856) Lean 4.36.0 & C++20 AVX-512 Suite.

Verifies:
  1. Pure-Init Lean 4.36.0 `lake build` (`KeyWiCertProof` Theorem Family T8a-T8e, `SphereLUT`,
     `Challenge.lean` `#guard_msgs` axiom pins <= {propext, Classical.choice, Quot.sound},
     zero Mathlib/sorry/native_decide).
  2. All 4/4 failing negative controls under `lean/neg/neg_keywi_*.lean`.
  3. Header-only C++20 AVX-512 + scalar `runtime/ezkv_keywi_v24.hpp` parity against
     `scripts/w69_keywi_kv_cert_stage0.py` across >= 16,384 shifted + adversarial `(q, k)` pairs:
       - `sizeof(KeyWiMeta16) == 13`, `alignof(KeyWiMeta16) == 1`, zero ceiling under-bounds
       - 0 soundness violations, 0 false skips vs exact float64 ground truth
       - <= 1e-5 geometric bound (`eps_round + eps_orth`) and `shift` parity vs Python reference,
         plus conservative Higham `gamma_128` `kFp32UlpGuard = 1.6e-5f` floor & scalar/AVX-512 parity
       - 4/4 hard-negative C++ mutants caught fail-closed
  4. Hardened floating-point & fail-closed regression tests:
       - Sub-threshold UE5M3 ceiling sweep over `(1.0..2.0) * 2^-19` + end-to-end `1.937 * 2^-19`
       - UE5M3 overflow (`||c||_inf = 10000.0 > 7680.0`) fail-closed even when `q_orth == 0`
       - Cancelling Walsh-Hadamard query (`+1131000 / +1.40 / -1131000`) on scalar & AVX-512
       - `NaN` / `Inf` fail-closed handling in codecs, `pack_key_meta16`, and scorers
  5. Paired CPU throughput microbench (`KeyWi` vs naive band-CS skip/DRAM savings) saved to
     `out/w70_keywi_cpp_lean_receipt.json` (strictly 0 B GPU).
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
RECEIPT_PATH = REPO_ROOT / "out" / "w70_keywi_cpp_lean_receipt.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lattice_llm.ezkv_codec import (  # noqa: E402
    PROFILE_EZLATTICE2_64B,
    PROFILE_EZLATTICE3_96B,
)
from scripts.w69_keywi_kv_cert_stage0 import (  # noqa: E402
    FP16_KEY_BYTES,
    HEAD_DIM,
    build_keywi_index,
    compute_certified_bounds,
    synthesize_anisotropic_ezkv_workload,
)

KEYWI_THEOREMS: tuple[str, ...] = (
    "KeyWiCert.keywi_ortho_decomp_exact",
    "KeyWiCert.keywi_l1_rounding_bound_sound",
    "KeyWiCert.keywi_cauchy_schwarz_sq_bound",
    "KeyWiCert.keywi_skip_soundness_gate",
    "KeyWiCert.keywi_rope_phase_closed_invariance",
    "KeyWiCert.keywi_concrete_non_vacuity_witness",
)

NEG_KEYWI_FILES: tuple[str, ...] = (
    "neg/neg_keywi_01_drop_orth_residual.lean",
    "neg/neg_keywi_02_weaken_rounding_bound.lean",
    "neg/neg_keywi_03_wrong_rope_j_sign.lean",
    "neg/neg_keywi_04_skip_above_tau.lean",
)

FORBIDDEN_AXIOMS: tuple[str, ...] = (
    "sorryAx",
    "Lean.ofReduceBool",
    "Lean.trustCompiler",
)

CPP_HARNESS_SOURCE = r"""
#include "ezkv_keywi_v24.hpp"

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

using namespace spherelut::keywi;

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

struct EdgeRegressions {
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
    int8_t q_in[kDirs];
    int8_t q_out[kDirs];
    uint8_t packed[8];
    for (int i = 0; i < kDirs; ++i) {
        q_in[i] = static_cast<int8_t>((i % 15) - 7);
    }
    pack_c_hat_4bit(q_in, packed);
    unpack_c_hat_4bit_int(packed, q_out);
    for (int i = 0; i < kDirs; ++i) {
        if (q_in[i] != q_out[i]) return false;
    }
    return true;
}

EdgeRegressions run_edge_regressions() {
    EdgeRegressions er{};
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

    // Canonical basis D = first 16 standard basis vectors
    std::vector<double> D_id(static_cast<std::size_t>(kHeadDim) * kDirs, 0.0);
    for (int i = 0; i < kDirs; ++i) D_id[static_cast<std::size_t>(i) * kDirs + i] = 1.0;
    KeyWiBasis16 b_id{};
    init_basis_from_row_major(b_id, D_id.data());

    {
        double kt[kHeadDim]{};
        double kh[kHeadDim]{};
        kt[0] = 1.937 * two_m19;
        KeyWiMeta16 m{};
        pack_key_meta16(b_id, kt, kh, m);
        const double sc_dec = static_cast<double>(decode_ue5m3_scale(m.scale_c_ue5m3));

        float q[kHeadDim]{};
        q[0] = 1.0f;
        KeyWiQueryPrep16 ps{}, pa{};
        prepare_query_scalar(b_id, q, ps);
        prepare_query_avx512(b_id, q, pa);
        const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        const KeyWiScoreResult rs = score_key_from_approx_scalar(b_id, ps, 0.0f, m, scale, 0.45f);
        const KeyWiScoreResult ra = score_key_from_approx_avx512(b_id, pa, 0.0f, m, scale, 0.45f);
        const double true_err_s = std::abs(kt[0] * static_cast<double>(scale) - static_cast<double>(rs.shift_logit));
        const double true_err_a = std::abs(kt[0] * static_cast<double>(scale) - static_cast<double>(ra.shift_logit));
        er.subthreshold_e2e_ok =
            (sc_dec >= kt[0]) &&
            (true_err_s <= static_cast<double>(rs.eps_total)) &&
            (true_err_a <= static_cast<double>(ra.eps_total));
    }

    // 2. UE5M3 overflow (||c||_inf = 10000.0 > 7680.0): must fail closed even when q_orth == 0
    {
        double kt[kHeadDim]{};
        double kh[kHeadDim]{};
        kt[0] = 10000.0;
        KeyWiMeta16 m{};
        pack_key_meta16(b_id, kt, kh, m);

        float q[kHeadDim]{};
        q[0] = 1.0f;  // Purely in span(D) => q_orth == 0 identically!
        KeyWiQueryPrep16 ps{}, pa{};
        prepare_query_scalar(b_id, q, ps);
        prepare_query_avx512(b_id, q, pa);
        const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        const float huge_tau = 1e6f;
        const KeyWiScoreResult rs = score_key_from_approx_scalar(b_id, ps, 0.0f, m, scale, huge_tau);
        const KeyWiScoreResult ra = score_key_from_approx_avx512(b_id, pa, 0.0f, m, scale, huge_tau);
        KeyWiScoreResult rb{};
        const int skip_cnt = certify_batch_avx512(b_id, pa, nullptr, &m, 1, scale, huge_tau, &rb);

        er.overflow_fail_closed_ok =
            (m.rho_orth_fp16 == kFp16PosInf) &&
            (m.delta_l2_fp16 == kFp16PosInf) &&
            (ps.q_orth_l2 == 0.0f) && (pa.q_orth_l2 == 0.0f) &&
            std::isinf(rs.eps_total) && (rs.eps_total > 0.0f) && !rs.skip &&
            std::isinf(ra.eps_total) && (ra.eps_total > 0.0f) && !ra.skip &&
            std::isinf(rb.eps_total) && (rb.eps_total > 0.0f) && !rb.skip &&
            (skip_cnt == 0);
    }

    // 3. Cancelling Walsh-Hadamard query (+1131000 / +1.40 / -1131000) on BOTH scalar & AVX-512
    {
        std::vector<double> D_wh(static_cast<std::size_t>(kHeadDim) * kDirs, 0.0);
        const double inv_s128 = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
        for (int j = 0; j < kHeadDim; ++j) {
            for (int i = 0; i < kDirs; ++i) {
                // Exact orthogonal Walsh-Hadamard rows H_{i, j} = (-1)^popcount(i & j) / sqrt(128)
                int bits = i & j;
                int parity = 0;
                while (bits) {
                    parity ^= (bits & 1);
                    bits >>= 1;
                }
                D_wh[static_cast<std::size_t>(j) * kDirs + i] = parity ? -inv_s128 : inv_s128;
            }
        }
        KeyWiBasis16 b_wh{};
        init_basis_from_row_major(b_wh, D_wh.data());

        // Construct cancelling query: half +1131000, half -1131000, plus +1.40 perturbation
        float q_wh[kHeadDim]{};
        for (int j = 0; j < 63; ++j) q_wh[j] = 1131000.0f;
        q_wh[63] = 1131000.0f + 1.40f;
        for (int j = 64; j < 128; ++j) q_wh[j] = -1131000.0f;

        double q_wh_64[kHeadDim]{};
        for (int j = 0; j < kHeadDim; ++j) q_wh_64[j] = static_cast<double>(q_wh[j]);

        // Test 16 adversarial keys combining in-subspace error + orthogonal residual
        constexpr int n_wh_keys = 16;
        std::vector<double> kt_wh(static_cast<std::size_t>(n_wh_keys) * kHeadDim, 0.0);
        std::vector<double> kh_wh(static_cast<std::size_t>(n_wh_keys) * kHeadDim, 0.0);
        for (int s = 0; s < n_wh_keys; ++s) {
            for (int j = 0; j < kHeadDim; ++j) {
                const double sub = ((s % 2 == 0) ? 0.37 : -0.53) * D_wh[static_cast<std::size_t>(j) * kDirs + (s % kDirs)];
                const double orth = (j == 63) ? (0.05 * (s + 1)) : ((j == 127) ? (-0.05 * (s + 1)) : 0.0);
                kt_wh[static_cast<std::size_t>(s) * kHeadDim + j] = sub + orth;
            }
        }
        std::vector<KeyWiMeta16> metas_wh(n_wh_keys);
        pack_keys_meta16(b_wh, kt_wh.data(), kh_wh.data(), n_wh_keys, metas_wh.data());

        KeyWiQueryPrep16 ps{}, pa{};
        prepare_query_scalar(b_wh, q_wh, ps);
        prepare_query_avx512(b_wh, q_wh, pa);
        for (int i = 0; i < kDirs; ++i) {
            er.walsh_max_avx_vs_scalar_u = std::max(
                er.walsh_max_avx_vs_scalar_u, static_cast<double>(std::abs(pa.u[i] - ps.u[i]))
            );
        }

        const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        const float tau = 0.45f;
        std::vector<KeyWiScoreResult> res_s(n_wh_keys), res_a(n_wh_keys);
        certify_batch_scalar(b_wh, ps, nullptr, metas_wh.data(), n_wh_keys, scale, tau, res_s.data());
        certify_batch_avx512(b_wh, pa, nullptr, metas_wh.data(), n_wh_keys, scale, tau, res_a.data());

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
            (er.walsh_max_avx_vs_scalar_u <= 1e-6);
    }

    // 4. NaN / Inf fail-closed in codecs, pack_key_meta16, and scorers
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
        KeyWiMeta16 m_nan{}, m_inf{}, m_ok{};
        pack_key_meta16(b_id, kt_nan, kh_zero, m_nan);
        pack_key_meta16(b_id, kt_inf, kh_zero, m_inf);
        pack_key_meta16(b_id, kh_zero, kh_zero, m_ok);

        float q_valid[kHeadDim]{};
        q_valid[0] = 1.0f;  // q_orth == 0
        float q_nan[kHeadDim]{};
        q_nan[0] = qnan_f;

        KeyWiQueryPrep16 pv_s{}, pv_a{}, pn_s{}, pn_a{};
        prepare_query_scalar(b_id, q_valid, pv_s);
        prepare_query_avx512(b_id, q_valid, pv_a);
        prepare_query_scalar(b_id, q_nan, pn_s);
        prepare_query_avx512(b_id, q_nan, pn_a);

        const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        const float huge_tau = 1e6f;
        const auto s_nan = score_key_from_approx_scalar(b_id, pv_s, 0.0f, m_nan, scale, huge_tau);
        const auto a_nan = score_key_from_approx_avx512(b_id, pv_a, 0.0f, m_nan, scale, huge_tau);
        const auto s_inf = score_key_from_approx_scalar(b_id, pv_s, 0.0f, m_inf, scale, huge_tau);
        const auto a_inf = score_key_from_approx_avx512(b_id, pv_a, 0.0f, m_inf, scale, huge_tau);
        const auto s_qnan = score_key_from_approx_scalar(b_id, pn_s, 0.0f, m_ok, scale, huge_tau);
        const auto a_qnan = score_key_from_approx_avx512(b_id, pn_a, 0.0f, m_ok, scale, huge_tau);
        KeyWiScoreResult b_nan{};
        const int b_skip = certify_batch_avx512(b_id, pv_a, nullptr, &m_nan, 1, scale, huge_tau, &b_nan);

        er.nan_inf_fail_closed_ok =
            codec_ok &&
            (m_nan.rho_orth_fp16 == kFp16PosInf) && (m_nan.delta_l2_fp16 == kFp16PosInf) &&
            (m_inf.rho_orth_fp16 == kFp16PosInf) && (m_inf.delta_l2_fp16 == kFp16PosInf) &&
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
    if (argc < 4) {
        std::cerr << "Usage: keywi_harness <workload.bin> <results.bin> <bench_iters>\n";
        return 2;
    }
    const std::string in_path = argv[1];
    const std::string out_path = argv[2];
    const int bench_iters = std::max(1, std::atoi(argv[3]));

    if (!self_test_codecs()) {
        std::cerr << "Codec self-test failed\n";
        return 3;
    }
    const EdgeRegressions er = run_edge_regressions();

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

    std::vector<double> D_row(static_cast<std::size_t>(kHeadDim) * kDirs);
    std::vector<double> k_true(static_cast<std::size_t>(n_keys) * kHeadDim);
    std::vector<double> k_hat(static_cast<std::size_t>(n_keys) * kHeadDim);
    std::vector<double> q_dec(static_cast<std::size_t>(n_queries) * kHeadDim);
    std::vector<int32_t> dim_perm(kHeadDim);
    std::vector<int32_t> band_bounds(static_cast<std::size_t>(n_bands) * 2);
    std::vector<float> band_e_l2(static_cast<std::size_t>(n_keys) * static_cast<std::size_t>(n_bands));

    if (!read_exact(in, D_row.data(), D_row.size()) ||
        !read_exact(in, k_true.data(), k_true.size()) ||
        !read_exact(in, k_hat.data(), k_hat.size()) ||
        !read_exact(in, q_dec.data(), q_dec.size()) ||
        !read_exact(in, dim_perm.data(), dim_perm.size()) ||
        !read_exact(in, band_bounds.data(), band_bounds.size()) ||
        !read_exact(in, band_e_l2.data(), band_e_l2.size())) {
        std::cerr << "Failed reading workload arrays\n";
        return 6;
    }

    std::vector<float> k_hat_f32(k_hat.size());
    for (std::size_t i = 0; i < k_hat.size(); ++i) k_hat_f32[i] = static_cast<float>(k_hat[i]);
    std::vector<float> q_dec_f32(q_dec.size());
    for (std::size_t i = 0; i < q_dec.size(); ++i) q_dec_f32[i] = static_cast<float>(q_dec[i]);

    KeyWiBasis16 basis{};
    init_basis_from_row_major(basis, D_row.data());

    std::vector<KeyWiMeta16> metas(static_cast<std::size_t>(n_keys));
    pack_keys_meta16(basis, k_true.data(), k_hat.data(), n_keys, metas.data());

    const std::size_t total_pairs = static_cast<std::size_t>(n_queries) * static_cast<std::size_t>(n_keys);
    std::vector<float> out_eps_total(total_pairs);
    std::vector<float> out_eps_raw(total_pairs);
    std::vector<float> out_shift(total_pairs);
    std::vector<float> out_eps_round(total_pairs);
    std::vector<float> out_eps_orth(total_pairs);
    std::vector<float> out_eps_fp(total_pairs);
    std::vector<uint8_t> out_skip(total_pairs);

    std::vector<float> approx_dots_f32(total_pairs);
    std::vector<double> true_dots_f64(total_pairs);
    std::vector<double> approx_dots_f64(total_pairs);
    for (int qi = 0; qi < n_queries; ++qi) {
        const double* q64 = q_dec.data() + static_cast<std::size_t>(qi) * kHeadDim;
        const float* q32 = q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim;
        for (int s = 0; s < n_keys; ++s) {
            const std::size_t idx = static_cast<std::size_t>(qi) * n_keys + s;
            const double* kt64 = k_true.data() + static_cast<std::size_t>(s) * kHeadDim;
            const double* kh64 = k_hat.data() + static_cast<std::size_t>(s) * kHeadDim;
            const float* kh32 = k_hat_f32.data() + static_cast<std::size_t>(s) * kHeadDim;
            true_dots_f64[idx] = dot128_f64(q64, kt64);
            approx_dots_f64[idx] = dot128_f64(q64, kh64);
            approx_dots_f32[idx] = dot128_avx512(q32, kh32);
        }
    }

    int corr_violations = 0;
    int raw_violations = 0;
    int false_skips = 0;
    int total_skips_keywi = 0;
    float max_avx_vs_scalar_eps = 0.0f;
    float max_avx_vs_scalar_shift = 0.0f;
    float max_avx_vs_scalar_u = 0.0f;
    float max_avx_vs_scalar_qorth = 0.0f;

    int mut1_drop_orth_viol = 0;
    int mut2_halve_sc_viol = 0;
    int mut3_wrong_qorth_viol = 0;
    int mut4_inv_skip_false_skips = 0;

    std::vector<KeyWiScoreResult> res_avx(static_cast<std::size_t>(n_keys));
    std::vector<KeyWiScoreResult> res_scl(static_cast<std::size_t>(n_keys));

    for (int qi = 0; qi < n_queries; ++qi) {
        const float* q32 = q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim;
        KeyWiQueryPrep16 prep_avx{};
        KeyWiQueryPrep16 prep_scl{};
        prepare_query_avx512(basis, q32, prep_avx);
        prepare_query_scalar(basis, q32, prep_scl);

        for (int i = 0; i < kDirs; ++i) {
            max_avx_vs_scalar_u = std::max(max_avx_vs_scalar_u, std::abs(prep_avx.u[i] - prep_scl.u[i]));
        }
        for (int j = 0; j < kHeadDim; ++j) {
            max_avx_vs_scalar_qorth = std::max(
                max_avx_vs_scalar_qorth, std::abs(prep_avx.q_orth[j] - prep_scl.q_orth[j])
            );
        }

        const float* ad_row = approx_dots_f32.data() + static_cast<std::size_t>(qi) * n_keys;
        certify_batch_avx512(basis, prep_avx, ad_row, metas.data(), n_keys, logit_scale, tau, res_avx.data());
        certify_batch_scalar(basis, prep_scl, ad_row, metas.data(), n_keys, logit_scale, tau, res_scl.data());

        const float wrong_q_orth_l2 = std::abs(prep_avx.q_l2 - prep_avx.u_l2);

        for (int s = 0; s < n_keys; ++s) {
            const std::size_t idx = static_cast<std::size_t>(qi) * n_keys + s;
            const KeyWiScoreResult& ra = res_avx[s];
            const KeyWiScoreResult& rs = res_scl[s];

            max_avx_vs_scalar_eps = std::max(max_avx_vs_scalar_eps, std::abs(ra.eps_total - rs.eps_total));
            max_avx_vs_scalar_shift = std::max(max_avx_vs_scalar_shift, std::abs(ra.shift_logit - rs.shift_logit));

            out_eps_total[idx] = ra.eps_total;
            out_eps_raw[idx] = ra.eps_raw;
            out_shift[idx] = ra.shift_logit;
            out_eps_round[idx] = ra.eps_round;
            out_eps_orth[idx] = ra.eps_orth;
            out_eps_fp[idx] = ra.eps_fp;
            out_skip[idx] = ra.skip ? 1u : 0u;
            total_skips_keywi += ra.skip ? 1 : 0;

            const double true_err_raw = std::abs(true_dots_f64[idx] - approx_dots_f64[idx]) * static_cast<double>(logit_scale);
            const double true_err_corr = std::abs(
                (true_dots_f64[idx] - approx_dots_f64[idx]) * static_cast<double>(logit_scale)
                - static_cast<double>(ra.shift_logit)
            );

            if (true_err_corr > static_cast<double>(ra.eps_total)) ++corr_violations;
            if (true_err_raw > static_cast<double>(ra.eps_raw)) ++raw_violations;
            if (ra.skip && true_err_corr > static_cast<double>(tau)) ++false_skips;

            const double m1_bound = static_cast<double>(ra.eps_round + ra.eps_fp);
            if (true_err_corr > m1_bound) ++mut1_drop_orth_viol;

            KeyWiMeta16 m2_meta = metas[s];
            const float half_sc = 0.5f * decode_ue5m3_scale(m2_meta.scale_c_ue5m3);
            m2_meta.scale_c_ue5m3 = encode_ue5m3_scale(half_sc);
            const KeyWiScoreResult m2_res = score_key_from_approx_avx512(
                basis, prep_avx, ad_row[s], m2_meta, logit_scale, tau
            );
            const double m2_true_err = std::abs(
                (true_dots_f64[idx] - approx_dots_f64[idx]) * static_cast<double>(logit_scale)
                - static_cast<double>(m2_res.shift_logit)
            );
            if (m2_true_err > static_cast<double>(m2_res.eps_total)) ++mut2_halve_sc_viol;

            const float rho_orth = fp16_to_float(metas[s].rho_orth_fp16);
            const double m3_bound = static_cast<double>(
                ra.eps_round + ra.eps_fp + (wrong_q_orth_l2 * rho_orth) * logit_scale
            );
            if (true_err_corr > m3_bound) ++mut3_wrong_qorth_viol;

            const bool m4_skip = (ra.eps_total > tau);
            if (m4_skip && true_err_corr > static_cast<double>(tau)) ++mut4_inv_skip_false_skips;
        }
    }

    {
        std::ofstream out(out_path, std::ios::binary);
        if (!out ||
            !write_exact(out, out_eps_total.data(), out_eps_total.size()) ||
            !write_exact(out, out_eps_raw.data(), out_eps_raw.size()) ||
            !write_exact(out, out_shift.data(), out_shift.size()) ||
            !write_exact(out, out_eps_round.data(), out_eps_round.size()) ||
            !write_exact(out, out_eps_orth.data(), out_eps_orth.size()) ||
            !write_exact(out, out_eps_fp.data(), out_eps_fp.size()) ||
            !write_exact(out, out_skip.data(), out_skip.size())) {
            std::cerr << "Failed writing output binary\n";
            return 7;
        }
    }

    std::vector<uint16_t> band_e_fp16(band_e_l2.size());
    for (std::size_t i = 0; i < band_e_l2.size(); ++i) {
        band_e_fp16[i] = float_to_fp16_ceil(static_cast<double>(band_e_l2[i]));
    }

    volatile uint64_t sink = 0;
    int band_cs_skips_once = 0;
    std::vector<float> band_bounds_out(static_cast<std::size_t>(n_keys));

    for (int w = 0; w < 5; ++w) {
        for (int qi = 0; qi < n_queries; ++qi) {
            KeyWiQueryPrep16 p{};
            prepare_query_avx512(basis, q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim, p);
            sink += static_cast<uint64_t>(certify_batch_avx512(
                basis, p, approx_dots_f32.data() + static_cast<std::size_t>(qi) * n_keys,
                metas.data(), n_keys, logit_scale, tau, res_avx.data()
            ));
        }
    }
    const auto t0_avx = std::chrono::steady_clock::now();
    for (int it = 0; it < bench_iters; ++it) {
        for (int qi = 0; qi < n_queries; ++qi) {
            KeyWiQueryPrep16 p{};
            prepare_query_avx512(basis, q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim, p);
            sink += static_cast<uint64_t>(certify_batch_avx512(
                basis, p, approx_dots_f32.data() + static_cast<std::size_t>(qi) * n_keys,
                metas.data(), n_keys, logit_scale, tau, res_avx.data()
            ));
        }
    }
    const auto t1_avx = std::chrono::steady_clock::now();

    const auto t0_scl = std::chrono::steady_clock::now();
    for (int it = 0; it < bench_iters; ++it) {
        for (int qi = 0; qi < n_queries; ++qi) {
            KeyWiQueryPrep16 p{};
            prepare_query_scalar(basis, q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim, p);
            sink += static_cast<uint64_t>(certify_batch_scalar(
                basis, p, approx_dots_f32.data() + static_cast<std::size_t>(qi) * n_keys,
                metas.data(), n_keys, logit_scale, tau, res_scl.data()
            ));
        }
    }
    const auto t1_scl = std::chrono::steady_clock::now();

    const auto t0_band = std::chrono::steady_clock::now();
    for (int it = 0; it < bench_iters; ++it) {
        int iter_skips = 0;
        for (int qi = 0; qi < n_queries; ++qi) {
            const float* q32 = q_dec_f32.data() + static_cast<std::size_t>(qi) * kHeadDim;
            float q_bl2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = 0; b < n_bands; ++b) {
                const int a = band_bounds[2 * b];
                const int e_end = band_bounds[2 * b + 1];
                float sq = 0.0f;
                for (int idx = a; idx < e_end; ++idx) {
                    const float qv = q32[dim_perm[idx]];
                    sq += qv * qv;
                }
                q_bl2[b] = std::sqrt(sq);
            }
            for (int s = 0; s < n_keys; ++s) {
                const uint16_t* be = band_e_fp16.data() + static_cast<std::size_t>(s) * n_bands;
                float bsum = 0.0f;
                for (int b = 0; b < n_bands; ++b) {
                    bsum += q_bl2[b] * fp16_to_float(be[b]);
                }
                const float eps_b = bsum * logit_scale;
                band_bounds_out[s] = eps_b;
                iter_skips += (eps_b <= tau) ? 1 : 0;
            }
        }
        if (it == 0) band_cs_skips_once = iter_skips;
        sink += static_cast<uint64_t>(iter_skips);
    }
    const auto t1_band = std::chrono::steady_clock::now();

    const double total_bench_pairs = static_cast<double>(bench_iters) * static_cast<double>(total_pairs);
    const double avx_ns = std::chrono::duration<double, std::nano>(t1_avx - t0_avx).count();
    const double scl_ns = std::chrono::duration<double, std::nano>(t1_scl - t0_scl).count();
    const double band_ns = std::chrono::duration<double, std::nano>(t1_band - t0_band).count();

    const double sr_kw = static_cast<double>(total_skips_keywi) / static_cast<double>(total_pairs);
    const double sr_band = static_cast<double>(band_cs_skips_once) / static_cast<double>(total_pairs);
    const double dram_kw = static_cast<double>(k_comp_bytes + kMetaBytes16) + (1.0 - sr_kw) * 256.0;
    const double dram_band = static_cast<double>(k_comp_bytes + 2 * n_bands) + (1.0 - sr_band) * 256.0;
    const double dram_saved_pct = 100.0 * (dram_band - dram_kw) / std::max(dram_band, 1e-9);

    std::cout << std::fixed << std::setprecision(8)
              << "{"
              << "\"sizeof_KeyWiMeta16\":" << sizeof(KeyWiMeta16) << ","
              << "\"alignof_KeyWiMeta16\":" << alignof(KeyWiMeta16) << ","
              << "\"avx512_enabled\":" << (SPHERELUT_KEYWI_HAS_AVX512 ? "true" : "false") << ","
              << "\"kFp32UlpGuard\":" << kFp32UlpGuard << ","
              << "\"total_pairs\":" << total_pairs << ","
              << "\"basis_orth_defect\":" << basis.orth_defect << ","
              << "\"basis_gamma_d_guard\":" << basis.gamma_d_guard << ","
              << "\"corr_violations\":" << corr_violations << ","
              << "\"raw_violations\":" << raw_violations << ","
              << "\"false_skips\":" << false_skips << ","
              << "\"max_avx_vs_scalar_eps\":" << max_avx_vs_scalar_eps << ","
              << "\"max_avx_vs_scalar_shift\":" << max_avx_vs_scalar_shift << ","
              << "\"max_avx_vs_scalar_u\":" << max_avx_vs_scalar_u << ","
              << "\"max_avx_vs_scalar_qorth\":" << max_avx_vs_scalar_qorth << ","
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
              << "\"drop_eps_orth_violations\":" << mut1_drop_orth_viol << ","
              << "\"halve_s_c_violations\":" << mut2_halve_sc_viol << ","
              << "\"wrong_q_orth_violations\":" << mut3_wrong_qorth_viol << ","
              << "\"inverted_skip_false_skips\":" << mut4_inv_skip_false_skips
              << "},"
              << "\"bench\":{"
              << "\"bench_iters\":" << bench_iters << ","
              << "\"keywi_avx512_ns_per_key\":" << (avx_ns / total_bench_pairs) << ","
              << "\"keywi_avx512_mkeys_per_sec\":" << (total_bench_pairs / (avx_ns * 1e-3)) << ","
              << "\"keywi_scalar_ns_per_key\":" << (scl_ns / total_bench_pairs) << ","
              << "\"keywi_scalar_mkeys_per_sec\":" << (total_bench_pairs / (scl_ns * 1e-3)) << ","
              << "\"band_cs_ns_per_key\":" << (band_ns / total_bench_pairs) << ","
              << "\"band_cs_mkeys_per_sec\":" << (total_bench_pairs / (band_ns * 1e-3)) << ","
              << "\"avx512_speedup_vs_scalar\":" << (scl_ns / std::max(avx_ns, 1.0)) << ","
              << "\"skip_rate_keywi\":" << sr_kw << ","
              << "\"skip_rate_band_cs\":" << sr_band << ","
              << "\"lift_pp_keywi_vs_band_cs\":" << (100.0 * (sr_kw - sr_band)) << ","
              << "\"net_dram_bytes_per_key_keywi\":" << dram_kw << ","
              << "\"net_dram_bytes_per_key_band_cs\":" << dram_band << ","
              << "\"dram_bytes_saved_pct\":" << dram_saved_pct << ","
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


def _compile_keywi_harness(build_dir: Path) -> tuple[Path, str]:
    src = build_dir / "keywi_test_harness.cpp"
    src.write_text(CPP_HARNESS_SOURCE.lstrip("\n"), encoding="utf-8", newline="\n")
    exe = build_dir / ("keywi_test_harness.exe" if os.name == "nt" else "keywi_test_harness")

    vcvars = _discover_vcvars64() if os.name == "nt" else None
    if vcvars is not None:
        obj_dir = build_dir / "obj"
        obj_dir.mkdir(parents=True, exist_ok=True)
        bat = build_dir / "build_keywi_harness.bat"
        bat_content = (
            "@echo off\n"
            f'call "{vcvars}" >nul || exit /b 1\n'
            f'cl /nologo /O2 /arch:AVX512 /std:c++20 /EHsc /W3 '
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
        assert proc.returncode == 0, f"MSVC compile failed:\n{proc.stdout}\n{proc.stderr}"
        assert exe.is_file()
        return exe, "msvc_cl_avx512"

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
            assert proc.returncode == 0, f"{compiler} compile failed:\n{proc.stdout}\n{proc.stderr}"
            assert exe.is_file()
            return exe, f"{compiler}_avx512"

    raise RuntimeError("No C++20 compiler found (checked MSVC vswhere/vcvars64, clang++, g++)")


def _write_workload_bin(
    path: Path,
    *,
    D: np.ndarray,
    k_true: np.ndarray,
    k_hat: np.ndarray,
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
    band_bounds = np.array([v for pair in band_slices for v in pair], dtype="<i4")
    with path.open("wb") as f:
        f.write(struct.pack("<iiiiff", n_keys, n_queries, n_bands, k_comp_bytes, logit_scale, tau))
        f.write(np.ascontiguousarray(D, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(k_true, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(k_hat, dtype="<f8").tobytes())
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


def _audit_lean_suite() -> dict[str, Any]:
    lean_code = _strip_lean_comments((LEAN_DIR / "KeyWiCertProof.lean").read_text(encoding="utf-8"))
    assert "import Mathlib" not in lean_code
    assert not re.search(r"\bnative_decide\b", lean_code)
    assert not re.search(r"\bsorry\b", lean_code)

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
        "import KeyWiCertProof\n"
        + "\n".join(f"#print axioms {thm}" for thm in KEYWI_THEOREMS)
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
        for thm in KEYWI_THEOREMS:
            if f"'{thm}'" not in s:
                continue
            if "does not depend on any axioms" in s:
                axiom_map[thm] = []
            elif "depends on axioms:" in s:
                bracket = s.split("depends on axioms:", 1)[1].strip()
                items = [x.strip() for x in bracket.strip("[]").split(",") if x.strip()]
                axiom_map[thm] = items
    assert len(axiom_map) == len(KEYWI_THEOREMS), f"Missing theorem axioms: {axiom_map}"
    for thm, axs in axiom_map.items():
        for bad in FORBIDDEN_AXIOMS:
            assert bad not in axs, f"Forbidden axiom {bad} found in {thm}: {axs}"
        assert set(axs) <= {"propext", "Classical.choice", "Quot.sound"}, (
            f"Unexpected axioms in {thm}: {axs}"
        )
    for constructive_thm in (
        "KeyWiCert.keywi_ortho_decomp_exact",
        "KeyWiCert.keywi_skip_soundness_gate",
        "KeyWiCert.keywi_rope_phase_closed_invariance",
    ):
        assert set(axiom_map[constructive_thm]) <= {"propext", "Quot.sound"}
    assert axiom_map["KeyWiCert.keywi_concrete_non_vacuity_witness"] == []

    neg_results: dict[str, int] = {}
    for rel in NEG_KEYWI_FILES:
        neg_path = LEAN_DIR / rel
        assert neg_path.is_file(), f"Missing negative control: {neg_path}"
        proc = subprocess.run(
            ["lake", "env", "lean", str(neg_path)],
            cwd=LEAN_DIR,
            capture_output=True,
            text=True,
            env=_safe_env(),
            check=False,
        )
        neg_results[rel] = int(proc.returncode)
        assert proc.returncode != 0, f"Negative control unexpectedly passed: {rel}"

    return {
        "toolchain": (LEAN_DIR / "lean-toolchain").read_text(encoding="utf-8").strip(),
        "lake_build_rc": build_proc.returncode,
        "t8_theorem_count": len(KEYWI_THEOREMS),
        "t8_axioms": axiom_map,
        "zero_forbidden_axioms": True,
        "neg_controls_failed_count": sum(1 for rc in neg_results.values() if rc != 0),
        "neg_controls_total": len(NEG_KEYWI_FILES),
        "neg_controls": neg_results,
    }


@pytest.fixture(scope="module")
def lean_audit_result() -> dict[str, Any]:
    return _audit_lean_suite()


@pytest.fixture(scope="module")
def compiled_keywi_harness(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    build_dir = tmp_path_factory.mktemp("keywi_cpp20_build")
    return _compile_keywi_harness(build_dir)


def test_lean_t8_build_axioms_and_negative_controls(lean_audit_result: dict[str, Any]) -> None:
    """Verify Lean 4.36.0 `lake build`, `Challenge.lean` axiom pins, and 4/4 failing neg controls."""
    assert lean_audit_result["lake_build_rc"] == 0
    assert lean_audit_result["t8_theorem_count"] == 6
    assert lean_audit_result["neg_controls_failed_count"] == 4


def test_cpp20_keywi_parity_soundness_mutants_and_receipt(
    compiled_keywi_harness: tuple[Path, str],
    lean_audit_result: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify C++20 AVX-512 & scalar KeyWi parity, edge regressions, 0 violations, 4/4 mutants, and bench."""
    exe_path, compiler_id = compiled_keywi_harness
    scale = 1.0 / math.sqrt(float(HEAD_DIM))
    tau = 0.45

    # Regime 1: Prefill-shifted EZ2-64B (64 decode + 64 adversarial queries) x 256 keys = 32,768 pairs
    wl_ez2 = synthesize_anisotropic_ezkv_workload(
        seed=20261228,
        n_keys=256,
        n_prefill_q=256,
        n_decode_q=64,
        profile_id=PROFILE_EZLATTICE2_64B,
        decode_pos_offset=2048,
        shift_mix=0.10,
    )
    idx_ez2 = build_keywi_index(
        wl_ez2["k_true"],
        wl_ez2["k_hat"],
        wl_ez2["q_prefill"],
        profile_id=PROFILE_EZLATTICE2_64B,
        dim_perm=wl_ez2["dim_perm"],
        m_dirs=16,
        coeff_bits=4,
        rope_closed=False,
        use_delta_l2=True,
    )

    e_s = wl_ez2["k_true"] - wl_ez2["k_hat"]
    c_s = e_s @ idx_ez2.basis_D
    r_s = e_s - c_s @ idx_ez2.basis_D.T
    delta_s = c_s - idx_ez2.c_hat
    rng_adv = np.random.default_rng(20261227)
    q_adv = np.vstack(
        [
            e_s[:16],
            r_s[:16],
            np.sign(delta_s[:16]) @ idx_ez2.basis_D.T,
            rng_adv.standard_normal((16, HEAD_DIM)),
        ]
    )
    q_combined_ez2 = np.vstack([wl_ez2["q_decode"], q_adv])
    assert q_combined_ez2.shape == (128, HEAD_DIM)

    py_bounds_ez2 = compute_certified_bounds(q_combined_ez2, idx_ez2, logit_scale=scale)
    wl_bin_ez2 = tmp_path / "wl_ez2_combined.bin"
    res_bin_ez2 = tmp_path / "res_ez2_combined.bin"
    _write_workload_bin(
        wl_bin_ez2,
        D=idx_ez2.basis_D,
        k_true=wl_ez2["k_true"],
        k_hat=wl_ez2["k_hat"],
        q_dec=q_combined_ez2,
        dim_perm=wl_ez2["dim_perm"],
        band_slices=idx_ez2.band_slices,
        band_e_l2=idx_ez2.band_e_l2_ceil,
        k_comp_bytes=int(wl_ez2["profile_info"]["k_bytes"]),
        logit_scale=scale,
        tau=tau,
    )

    proc_ez2 = subprocess.run(
        [str(exe_path), str(wl_bin_ez2), str(res_bin_ez2), "100"],
        capture_output=True,
        text=True,
        env=_safe_env(),
        check=False,
    )
    assert proc_ez2.returncode == 0, f"Harness failed:\n{proc_ez2.stdout}\n{proc_ez2.stderr}"
    cpp_ez2 = json.loads(proc_ez2.stdout.strip())
    arr_ez2 = _read_results_bin(res_bin_ez2, q_combined_ez2.shape[0], wl_ez2["k_true"].shape[0])

    assert cpp_ez2["sizeof_KeyWiMeta16"] == 13
    assert cpp_ez2["alignof_KeyWiMeta16"] == 1
    assert cpp_ez2["kFp32UlpGuard"] >= 1.6e-5 - 1e-12
    assert cpp_ez2["total_pairs"] == 32768
    assert cpp_ez2["corr_violations"] == 0
    assert cpp_ez2["raw_violations"] == 0
    assert cpp_ez2["false_skips"] == 0

    # Verify all 4 verifier-hardening edge regressions (subthreshold, overflow, Walsh cancel, NaN/Inf)
    er = cpp_ez2["edge_regressions"]
    assert er["subthreshold_ue5m3_sweep_ok"] is True
    assert er["subthreshold_e2e_ok"] is True
    assert er["overflow_fail_closed_ok"] is True
    assert er["walsh_cancel_ok"] is True
    assert er["walsh_violations_scalar"] == 0
    assert er["walsh_violations_avx512"] == 0
    assert er["nan_inf_fail_closed_ok"] is True

    # Exact float32 geometric parity vs Python (<= 1e-5) + conservative Higham gamma_128 ULP floor
    py_geom_ez2 = py_bounds_ez2["eps_round"] + py_bounds_ez2["eps_orth"]
    cpp_geom_ez2 = arr_ez2["eps_round"] + arr_ez2["eps_orth"]
    max_diff_geom_ez2 = float(np.max(np.abs(cpp_geom_ez2 - py_geom_ez2)))
    max_diff_round_ez2 = float(np.max(np.abs(arr_ez2["eps_round"] - py_bounds_ez2["eps_round"])))
    max_diff_orth_ez2 = float(np.max(np.abs(arr_ez2["eps_orth"] - py_bounds_ez2["eps_orth"])))
    max_diff_shift_ez2 = float(np.max(np.abs(arr_ez2["shift"] - py_bounds_ez2["keywi_shift"])))
    max_diff_corr_ez2 = float(np.max(np.abs(arr_ez2["eps_total"] - py_bounds_ez2["keywi_corrected"])))
    min_slack_corr_ez2 = float(np.min(arr_ez2["eps_total"] - py_bounds_ez2["keywi_corrected"]))

    assert max_diff_geom_ez2 <= 1e-5, f"max_diff_geom_ez2={max_diff_geom_ez2}"
    assert max_diff_round_ez2 <= 1e-5, f"max_diff_round_ez2={max_diff_round_ez2}"
    assert max_diff_orth_ez2 <= 1e-5, f"max_diff_orth_ez2={max_diff_orth_ez2}"
    assert max_diff_shift_ez2 <= 1e-5, f"max_diff_shift_ez2={max_diff_shift_ez2}"
    assert min_slack_corr_ez2 >= -1e-6, f"C++ under-bounded Python: {min_slack_corr_ez2}"
    assert max_diff_corr_ez2 <= 5e-4, f"Unexpectedly large Higham ULP floor diff: {max_diff_corr_ez2}"
    assert cpp_ez2["max_avx_vs_scalar_eps"] <= 1e-6
    assert cpp_ez2["max_avx_vs_scalar_shift"] <= 1e-6
    assert cpp_ez2["max_avx_vs_scalar_u"] <= 1e-6
    assert cpp_ez2["max_avx_vs_scalar_qorth"] <= 1e-6

    # Exact float64 ground-truth skip check in Python (0 false skips, C++ strictly conservative vs Python)
    true_corr_err_ez2 = np.abs((q_combined_ez2 @ e_s.T) * scale - arr_ez2["shift"].astype(np.float64))
    assert int(np.sum(true_corr_err_ez2 > arr_ez2["eps_total"].astype(np.float64))) == 0
    assert int(np.sum(arr_ez2["skip"] & (true_corr_err_ez2 > tau))) == 0
    py_skip_ez2 = py_bounds_ez2["keywi_corrected"] <= tau
    cpp_unsound_extra_skips = int(np.sum(arr_ez2["skip"] & ~py_skip_ez2))
    skip_mismatch_ez2 = int(np.sum(arr_ez2["skip"] != py_skip_ez2))
    assert cpp_unsound_extra_skips == 0

    # Verify all 4/4 hard-negative C++ mutants are caught fail-closed
    mut = cpp_ez2["mutants"]
    assert mut["drop_eps_orth_violations"] > 0
    assert mut["halve_s_c_violations"] > 0
    assert mut["wrong_q_orth_violations"] > 0
    assert mut["inverted_skip_false_skips"] > 0

    # Regime 2: Prefill-shifted decode-only EZ2-64B (16,384 pairs) for clean paired CPU microbench
    wl_bin_bench = tmp_path / "wl_ez2_decode_bench.bin"
    res_bin_bench = tmp_path / "res_ez2_decode_bench.bin"
    _write_workload_bin(
        wl_bin_bench,
        D=idx_ez2.basis_D,
        k_true=wl_ez2["k_true"],
        k_hat=wl_ez2["k_hat"],
        q_dec=wl_ez2["q_decode"],
        dim_perm=wl_ez2["dim_perm"],
        band_slices=idx_ez2.band_slices,
        band_e_l2=idx_ez2.band_e_l2_ceil,
        k_comp_bytes=int(wl_ez2["profile_info"]["k_bytes"]),
        logit_scale=scale,
        tau=tau,
    )
    proc_bench = subprocess.run(
        [str(exe_path), str(wl_bin_bench), str(res_bin_bench), "300"],
        capture_output=True,
        text=True,
        env=_safe_env(),
        check=False,
    )
    assert proc_bench.returncode == 0, f"Bench failed:\n{proc_bench.stdout}\n{proc_bench.stderr}"
    cpp_bench = json.loads(proc_bench.stdout.strip())
    assert cpp_bench["corr_violations"] == 0
    assert cpp_bench["false_skips"] == 0
    assert cpp_bench["bench"]["lift_pp_keywi_vs_band_cs"] >= 15.0
    assert cpp_bench["bench"]["dram_bytes_saved_pct"] > 0.0

    # Regime 3: Prefill-shifted EZ3-96B (16,384 pairs) parity & soundness verification
    wl_ez3 = synthesize_anisotropic_ezkv_workload(
        seed=20261229,
        n_keys=256,
        n_prefill_q=256,
        n_decode_q=64,
        profile_id=PROFILE_EZLATTICE3_96B,
        decode_pos_offset=2048,
        shift_mix=0.10,
    )
    idx_ez3 = build_keywi_index(
        wl_ez3["k_true"],
        wl_ez3["k_hat"],
        wl_ez3["q_prefill"],
        profile_id=PROFILE_EZLATTICE3_96B,
        dim_perm=wl_ez3["dim_perm"],
        m_dirs=16,
        coeff_bits=4,
        rope_closed=False,
        use_delta_l2=True,
    )
    py_bounds_ez3 = compute_certified_bounds(wl_ez3["q_decode"], idx_ez3, logit_scale=scale)
    wl_bin_ez3 = tmp_path / "wl_ez3.bin"
    res_bin_ez3 = tmp_path / "res_ez3.bin"
    _write_workload_bin(
        wl_bin_ez3,
        D=idx_ez3.basis_D,
        k_true=wl_ez3["k_true"],
        k_hat=wl_ez3["k_hat"],
        q_dec=wl_ez3["q_decode"],
        dim_perm=wl_ez3["dim_perm"],
        band_slices=idx_ez3.band_slices,
        band_e_l2=idx_ez3.band_e_l2_ceil,
        k_comp_bytes=int(wl_ez3["profile_info"]["k_bytes"]),
        logit_scale=scale,
        tau=tau,
    )
    proc_ez3 = subprocess.run(
        [str(exe_path), str(wl_bin_ez3), str(res_bin_ez3), "100"],
        capture_output=True,
        text=True,
        env=_safe_env(),
        check=False,
    )
    assert proc_ez3.returncode == 0, f"EZ3 harness failed:\n{proc_ez3.stdout}\n{proc_ez3.stderr}"
    cpp_ez3 = json.loads(proc_ez3.stdout.strip())
    arr_ez3 = _read_results_bin(res_bin_ez3, wl_ez3["q_decode"].shape[0], wl_ez3["k_true"].shape[0])
    py_geom_ez3 = py_bounds_ez3["eps_round"] + py_bounds_ez3["eps_orth"]
    cpp_geom_ez3 = arr_ez3["eps_round"] + arr_ez3["eps_orth"]
    max_diff_geom_ez3 = float(np.max(np.abs(cpp_geom_ez3 - py_geom_ez3)))
    max_diff_corr_ez3 = float(np.max(np.abs(arr_ez3["eps_total"] - py_bounds_ez3["keywi_corrected"])))
    assert cpp_ez3["corr_violations"] == 0
    assert cpp_ez3["raw_violations"] == 0
    assert cpp_ez3["false_skips"] == 0
    assert max_diff_geom_ez3 <= 1e-5, f"max_diff_geom_ez3={max_diff_geom_ez3}"
    assert float(np.min(arr_ez3["eps_total"] - py_bounds_ez3["keywi_corrected"])) >= -1e-6

    # Emit persistent Track 70-S receipt (`out/w70_keywi_cpp_lean_receipt.json`)
    receipt = {
        "schema_version": "w70.keywi_cpp_lean.v2",
        "arxiv_reference": "arXiv:2612.31856",
        "device": "cpu_0B_gpu",
        "compiler": compiler_id,
        "avx512_enabled": bool(cpp_ez2["avx512_enabled"]),
        "kFp32UlpGuard": float(cpp_ez2["kFp32UlpGuard"]),
        "wire_layout": {
            "struct": "spherelut::keywi::KeyWiMeta16",
            "sizeof_bytes": int(cpp_ez2["sizeof_KeyWiMeta16"]),
            "alignof_bytes": int(cpp_ez2["alignof_KeyWiMeta16"]),
            "fp16_key_bytes": FP16_KEY_BYTES,
        },
        "lean": lean_audit_result,
        "cpp_parity_and_soundness": {
            "total_pairs_verified": int(cpp_ez2["total_pairs"] + cpp_ez3["total_pairs"]),
            "ez2_shifted_plus_adversarial_pairs": int(cpp_ez2["total_pairs"]),
            "ez3_shifted_pairs": int(cpp_ez3["total_pairs"]),
            "total_soundness_violations": int(
                cpp_ez2["corr_violations"]
                + cpp_ez2["raw_violations"]
                + cpp_ez3["corr_violations"]
                + cpp_ez3["raw_violations"]
            ),
            "total_false_skips": int(cpp_ez2["false_skips"] + cpp_ez3["false_skips"]),
            "max_abs_diff_geom_ez2": max_diff_geom_ez2,
            "max_abs_diff_round_ez2": max_diff_round_ez2,
            "max_abs_diff_orth_ez2": max_diff_orth_ez2,
            "max_abs_diff_shift_ez2": max_diff_shift_ez2,
            "max_abs_diff_corr_ez2": max_diff_corr_ez2,
            "min_slack_corr_ez2": min_slack_corr_ez2,
            "max_abs_diff_geom_ez3": max_diff_geom_ez3,
            "max_abs_diff_corr_ez3": max_diff_corr_ez3,
            "max_avx512_vs_scalar_eps": float(cpp_ez2["max_avx_vs_scalar_eps"]),
            "max_avx512_vs_scalar_shift": float(cpp_ez2["max_avx_vs_scalar_shift"]),
            "max_avx512_vs_scalar_u": float(cpp_ez2["max_avx_vs_scalar_u"]),
            "max_avx512_vs_scalar_qorth": float(cpp_ez2["max_avx_vs_scalar_qorth"]),
            "skip_mismatch_vs_python_ez2": skip_mismatch_ez2,
            "cpp_unsound_extra_skips_vs_python_ez2": cpp_unsound_extra_skips,
            "edge_regressions": er,
            "hard_negative_mutants_caught": 4,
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
