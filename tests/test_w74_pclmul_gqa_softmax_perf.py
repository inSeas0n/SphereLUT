"""Track 74-S: SphereLUT v2.4 PCLMULQDQ CRC32, GQA-Shared KeyWi24, Mixed-Key Exact Dot & AVX-512 Blocked Softmax.

Verifies Wave 74 optimizations across `runtime/ezkv_zipback_lithe_v24.hpp` and
`runtime/spherelut_avx512_kv_cert.hpp` strictly on CPU (0 B GPU, 100% LF, 0 warnings):

  1. Dual-compile MSVC `/W4 /WX` builds (`0` warnings each):
     - AVX-512BW + PCLMULQDQ (`/O2 /arch:AVX512 /std:c++20 /EHsc /W4 /WX`)
     - Pure scalar (`/O2 /std:c++20 /EHsc /W4 /WX`, verifying both default non-AVX512 AND
       `SPHERELUT_ZBL_FORCE_SCALAR`)
     - Plus clean `/c /O2 /arch:AVX512 /std:c++20 /EHsc /W3 /WX` compile of
       `runtime/spherelut_avx512_decode.cpp` (`0` warnings).
  2. Hardware PCLMULQDQ IEEE-802.3 CRC32 parity (`zipback_crc32_update_pclmul` vs
     `zipback_crc32_update_slice8` vs `zipback_crc32_update_ref`) across ALL lengths `0..4096`,
     ALL unaligned byte offsets `0..63`, multi-chunk streaming splits, empty/null inputs, and
     `"123456789" == 0xCBF43926u`, plus paired ABBA timing (`pclmul` vs `slice8` vs `ref`).
  3. GQA-shared `certify_gqa_batch24_avx512` vs `certify_gqa_batch24_scalar` vs
     `certify_batch24_scalar`: exact `0.0` diff (`0` bit mismatches) across
     `n_fin_q in {1, 4, 7, 8, 12, 20}`, dense & LITHE bases, `0x7C00u` sentinels, `NaN`/`Inf`
     queries, non-contiguous `head_indices`, and `tau == 0`.
  4. `dot128_gqa_q16_f64_preq` & `dot128_gqa_q16_f64_preq_indexed` exact `0.0` bit-parity vs
     `dot128_gqa_q16_f64_indexed` across `n_active in {1, 4, 7, 8, 12, 20, 33}` (FP16 & BF16).
  5. `exp_f32x16_avx512` accuracy (`< 2 ULP` max error vs `std::exp` across `10^6` inputs) and
     exact edge cases (`-inf`, `-88.722839f`, `0`, `+88.722839f`, `+inf`, `NaN`).
  6. Mixed-key corrupt-frame isolation test: on a key where head 0 skips and head 1 falls back
     with a bit-flipped ZipBack frame, head 0 receives its valid certified logit, head 1 fails
     closed to `-inf`, `all_ok == false`, and `fallback_corrupt_rejected == 1`.
  7. Live `rope_ctx512`, `rope_ctx2048`, `lithe_ctx512` ABBA suite comparing W74 fused vs
     W73/W72 baselines vs untouched `attention_step_fp16_reference`, verifying `0/71,680` RoPE
     + `0/14,336` LITHE logit violations, `tau == 0` exact recovery (`max_logit_err == 0.0`,
     `max_attn_err < 1e-6`), blocked-softmax exact-logit accuracy (`tau = 1e-15` -> `< 1e-6`),
     and `fully_skipped_zero_read_verified == true`.
  8. Emits 100%-LF `out/w74_pclmul_gqa_perf_receipt.json`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HIPPO_TELEMETRY", "0")
os.environ.setdefault("CONNECTOME_DISABLE_LEDGER", "1")
os.environ.setdefault("ELAN_NO_UPDATE", "1")
os.environ.setdefault("PYTHONUTF8", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = REPO_ROOT / "runtime"
RECEIPT_PATH = REPO_ROOT / "out" / "w74_pclmul_gqa_perf_receipt.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tests.test_w72_live_avx512_kv_attention import (  # noqa: E402
    GQA_REP,
    H_KV,
    H_Q,
    HEAD_DIM,
    PRIMARY_TAU,
    RECENCY_TAIL,
    SINK_TOKENS,
    _build_qwen25_gqa_workload,
    _discover_vcvars64,
    _safe_env,
    _write_gqa_workload_bin,
)

# Recorded W72 & W73 baseline latencies from receipts
W72_BASELINE_ROPE_CTX512_US = 4933.61
W72_BASELINE_ROPE_CTX2048_US = 25425.345
W72_BASELINE_LITHE_CTX512_US = 6717.5575

W73_BASELINE_ROPE_CTX512_US = 784.95
W73_BASELINE_ROPE_CTX2048_US = 3589.95
W73_BASELINE_LITHE_CTX512_US = 890.775
W73_BASELINE_ZIPBACK_DECODE_NS = 145.58919271
W73_BASELINE_CRC32_240B_NS = 100.7


CPP_W74_HARNESS = r"""
#include "spherelut_avx512_kv_cert.hpp"

#include <algorithm>
#include <array>
#include <bit>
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

using namespace spherelut::kv_cert;
using namespace spherelut::zipback_lithe;

namespace {

template <typename T>
bool read_exact(std::ifstream& in, T* dst, std::size_t count) {
    return static_cast<bool>(
        in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count * sizeof(T)))
    );
}

inline uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline double median_of(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const std::size_t n = vals.size();
    return (n & 1u) ? vals[n / 2u] : 0.5 * (vals[n / 2u - 1u] + vals[n / 2u]);
}

// Exact EZ-Lattice2-64B K-path quantizer matching W72/W73 workload generator
inline uint8_t ez_f32_to_ue5m3(float x) noexcept {
    if (!(x > 0.0f)) return 0u;
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    int32_t exp_f32 = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant_f32 = bits & 0x7FFFFFu;
    int32_t mant_round = static_cast<int32_t>((mant_f32 + 0x80000u) >> 20);
    if (mant_round >= 8) {
        mant_round = 0;
        exp_f32 += 1;
    }
    const int32_t e_code = exp_f32 + 19;
    if (e_code <= 0) return 0u;
    if (e_code >= 31) return 0xFFu;
    return static_cast<uint8_t>((static_cast<uint32_t>(e_code) << 3) | (static_cast<uint32_t>(mant_round) & 7u));
}

inline float ez_ue5m3_to_f32(uint8_t c) noexcept {
    if (c == 0u) return 0.0f;
    const uint32_t cu = static_cast<uint32_t>(c);
    const uint32_t e = (cu >> 3) & 0x1Fu;
    const uint32_t m = cu & 7u;
    const uint32_t f_bits = ((e + 108u) << 23) | (m << 20);
    return std::bit_cast<float>(f_bits);
}

inline const std::array<float, 8>& ez_c0() noexcept {
    static constexpr std::array<float, 8> kC0 = {
        128.0f / 1024.0f, 407.0f / 1024.0f, 282.0f / 1024.0f, -281.0f / 1024.0f,
        -205.0f / 1024.0f, 383.0f / 1024.0f, -507.0f / 1024.0f, 329.0f / 1024.0f,
    };
    return kC0;
}

inline void ez_d8_cvp_8(const float x[8], float q[8]) noexcept {
    int32_t sum_q = 0;
    float diff[8];
    for (int i = 0; i < 8; ++i) {
        q[i] = std::floor(x[i] + 0.5f);
        diff[i] = x[i] - q[i];
        sum_q += static_cast<int32_t>(q[i]);
    }
    if ((sum_q & 1) != 0) {
        int best_j = 0;
        float best_ad = std::fabs(diff[0]);
        for (int i = 1; i < 8; ++i) {
            const float ad = std::fabs(diff[i]);
            if (ad > best_ad) {
                best_ad = ad;
                best_j = i;
            }
        }
        q[best_j] += (diff[best_j] >= 0.0f) ? 1.0f : -1.0f;
    }
}

inline void ez_e8_cvp_8(const float x[8], float out[8]) noexcept {
    float q0[8], q1[8], x_half[8];
    ez_d8_cvp_8(x, q0);
    for (int i = 0; i < 8; ++i) x_half[i] = x[i] - 0.5f;
    ez_d8_cvp_8(x_half, q1);
    float d0 = 0.0f, d1 = 0.0f;
    for (int i = 0; i < 8; ++i) {
        q1[i] += 0.5f;
        const float e0 = x[i] - q0[i];
        const float e1 = x[i] - q1[i];
        d0 += e0 * e0;
        d1 += e1 * e1;
    }
    const float* pick = (d0 <= d1) ? q0 : q1;
    for (int i = 0; i < 8; ++i) out[i] = pick[i];
}

inline uint16_t ez_nv_e8_encode_8(const float x_norm[8], float out_pt[8]) noexcept {
    const auto& c0 = ez_c0();
    float in_u[8], u[8], scaled[8], qc[8];
    for (int i = 0; i < 8; ++i) in_u[i] = x_norm[i] + c0[i];
    ez_e8_cvp_8(in_u, u);
    for (int i = 0; i < 8; ++i) scaled[i] = (u[i] - c0[i]) * 0.25f;
    ez_e8_cvp_8(scaled, qc);
    bool ov = false;
    for (int i = 0; i < 8; ++i) {
        if (std::fabs(qc[i]) > 1e-4f) {
            ov = true;
            break;
        }
    }
    if (ov) {
        float lo = 0.0f;
        float hi = 1.0f;
        float best_u[8];
        ez_e8_cvp_8(c0.data(), best_u);
        for (int it = 0; it < 7; ++it) {
            const float mid = 0.5f * (lo + hi);
            float try_in[8], u_try[8], qc_try[8];
            for (int i = 0; i < 8; ++i) try_in[i] = x_norm[i] * mid + c0[i];
            ez_e8_cvp_8(try_in, u_try);
            for (int i = 0; i < 8; ++i) scaled[i] = (u_try[i] - c0[i]) * 0.25f;
            ez_e8_cvp_8(scaled, qc_try);
            bool bad = false;
            for (int i = 0; i < 8; ++i) {
                if (std::fabs(qc_try[i]) > 1e-4f) {
                    bad = true;
                    break;
                }
            }
            if (!bad) {
                for (int i = 0; i < 8; ++i) best_u[i] = u_try[i];
                lo = mid;
            } else {
                hi = mid;
            }
        }
        for (int i = 0; i < 8; ++i) u[i] = best_u[i];
    }
    for (int i = 0; i < 8; ++i) out_pt[i] = u[i] - c0[i];

    float suf = 0.0f;
    const float u7 = u[7];
    uint16_t code = 0u;
    for (int sub = 7; sub >= 0; --sub) {
        int32_t k_lane = 0;
        if (sub == 7) {
            k_lane = static_cast<int32_t>(std::floor(2.0f * u7 + 0.5f));
        } else {
            suf += u[sub];
            if (sub == 0) {
                k_lane = static_cast<int32_t>(std::floor((suf - 7.0f * u7) * 0.5f + 0.5f));
            } else {
                k_lane = static_cast<int32_t>(std::floor(suf - static_cast<float>(7 - sub) * u7 + 0.5f));
            }
        }
        code |= static_cast<uint16_t>((k_lane & 3) << (2 * sub));
    }
    return code;
}

inline const std::vector<float>& ez_e8q_cb() {
    static const std::vector<float> kCb = []() {
        std::vector<float> cb;
        cb.reserve(256 * 8);
        const float inv_s2 = static_cast<float>(1.0 / std::sqrt(2.0));
        const float inv_s8 = static_cast<float>(1.0 / std::sqrt(8.0));
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                for (float si : {-1.0f, 1.0f}) {
                    for (float sj : {-1.0f, 1.0f}) {
                        float v[8]{};
                        v[i] = si * inv_s2;
                        v[j] = sj * inv_s2;
                        cb.insert(cb.end(), v, v + 8);
                    }
                }
            }
        }
        for (int mask = 0; mask < 256; ++mask) {
            int pop = 0;
            for (int b = 0; b < 8; ++b) pop += (mask >> b) & 1;
            if ((pop & 1) == 0) {
                for (int b = 0; b < 8; ++b) {
                    cb.push_back(((mask >> b) & 1) ? -inv_s8 : inv_s8);
                }
            }
        }
        for (int i = 0; i < 8; ++i) {
            for (float s : {-1.0f, 1.0f}) {
                float v[8]{};
                v[i] = s;
                cb.insert(cb.end(), v, v + 8);
            }
        }
        return cb;
    }();
    return kCb;
}

inline void quantize_ezlattice2_k_31b(
    const float k_post[128],
    const float mu_pre[128],
    const uint8_t perm_pairs[64],
    const float cos_p[64],
    const float sin_p[64],
    float k_hat_out[128]
) noexcept {
    const auto& cb = ez_e8q_cb();
    float mu_rot[128];
    float k_res[128];
    for (int i = 0; i < 64; ++i) {
        const float ma = mu_pre[i];
        const float mb = mu_pre[i + 64];
        mu_rot[i] = ma * cos_p[i] - mb * sin_p[i];
        mu_rot[i + 64] = mb * cos_p[i] + ma * sin_p[i];
        k_res[i] = k_post[i] - mu_rot[i];
        k_res[i + 64] = k_post[i + 64] - mu_rot[i + 64];
    }
    float zk[128];
    for (int r = 0; r < 64; ++r) {
        const int p = static_cast<int>(perm_pairs[r]);
        zk[2 * r] = k_res[p];
        zk[2 * r + 1] = k_res[p + 64];
    }
    float zk_hat[128];
    float amax = 1e-6f;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(zk[i]));
    const float sc_q1 = std::max(ez_ue5m3_to_f32(ez_f32_to_ue5m3(amax)), 1e-6f);
    const float step_k1 = sc_q1 * (1.0f / 7.0f);
    for (int i = 0; i < 16; ++i) {
        const float qv = std::clamp(std::floor((zk[i] / sc_q1) * 7.0f + 0.5f), -7.0f, 7.0f);
        zk_hat[i] = qv * step_k1;
    }
    float ss_k2 = 0.0f;
    for (int i = 16; i < 64; ++i) ss_k2 += zk[i] * zk[i];
    const float rms_k2 = std::max(std::sqrt(ss_k2 / 48.0f), 1e-6f);
    float num_k2 = 0.0f, den_k2 = 0.0f;
    float pts_k2[6][8];
    for (int b = 0; b < 6; ++b) {
        float xn[8];
        for (int j = 0; j < 8; ++j) xn[j] = zk[16 + b * 8 + j] / rms_k2;
        (void)ez_nv_e8_encode_8(xn, pts_k2[b]);
        for (int j = 0; j < 8; ++j) {
            num_k2 += zk[16 + b * 8 + j] * pts_k2[b][j];
            den_k2 += pts_k2[b][j] * pts_k2[b][j];
        }
    }
    const float sc_k2 = ez_ue5m3_to_f32(ez_f32_to_ue5m3((den_k2 > 1e-8f && num_k2 > 0.0f) ? (num_k2 / den_k2) : 0.0f));
    for (int b = 0; b < 6; ++b) {
        for (int j = 0; j < 8; ++j) zk_hat[16 + b * 8 + j] = pts_k2[b][j] * sc_k2;
    }
    float num_k3 = 0.0f, den_k3 = 0.0f;
    int best_ids[8];
    for (int b = 0; b < 8; ++b) {
        const float* xb = zk + 64 + b * 8;
        float best_d = -1e30f;
        int best_id = 0;
        for (int cw = 0; cw < 256; ++cw) {
            const float* cp = cb.data() + static_cast<std::size_t>(cw) * 8;
            const float d = xb[0] * cp[0] + xb[1] * cp[1] + xb[2] * cp[2] + xb[3] * cp[3]
                          + xb[4] * cp[4] + xb[5] * cp[5] + xb[6] * cp[6] + xb[7] * cp[7];
            if (d > best_d) {
                best_d = d;
                best_id = cw;
            }
        }
        best_ids[b] = best_id;
        const float* bp = cb.data() + static_cast<std::size_t>(best_id) * 8;
        for (int j = 0; j < 8; ++j) {
            num_k3 += xb[j] * bp[j];
            den_k3 += bp[j] * bp[j];
        }
    }
    const float sc_k3 = ez_ue5m3_to_f32(ez_f32_to_ue5m3((den_k3 > 1e-8f && num_k3 > 0.0f) ? (num_k3 / den_k3) : 0.0f));
    for (int b = 0; b < 8; ++b) {
        const float* bp = cb.data() + static_cast<std::size_t>(best_ids[b]) * 8;
        for (int j = 0; j < 8; ++j) zk_hat[64 + b * 8 + j] = bp[j] * sc_k3;
    }
    for (int r = 0; r < 64; ++r) {
        const int p = static_cast<int>(perm_pairs[r]);
        k_hat_out[p] = zk_hat[2 * r] + mu_rot[p];
        k_hat_out[p + 64] = zk_hat[2 * r + 1] + mu_rot[p + 64];
    }
}

// ---------------------------------------------------------------------------
// 1. Hardware PCLMULQDQ CRC32 Exhaustive Parity & ABBA Microbenchmark
// ---------------------------------------------------------------------------

struct Crc32W74Report {
    bool pclmul_enabled = false;
    bool standard_123456789_ok = false;
    uint32_t standard_123456789_val = 0;
    bool empty_null_ok = false;
    int total_cases = 0;
    int mismatches = 0;
    double ref_ns_per_240b = 0.0;
    double slice8_ns_per_240b = 0.0;
    double pclmul_ns_per_240b = 0.0;
    double speedup_vs_slice8 = 0.0;
    double speedup_vs_ref = 0.0;
    double slice8_ns_per_4096b = 0.0;
    double pclmul_ns_per_4096b = 0.0;
    double speedup_4096b_vs_slice8 = 0.0;
};

Crc32W74Report run_crc32_w74_tests(bool run_bench) {
    Crc32W74Report rep{};
    rep.pclmul_enabled = (SPHERELUT_ZBL_HAS_PCLMUL != 0);

    const uint8_t std_vec[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    const uint32_t c_pub = zipback_crc32(std_vec, 9u);
    const uint32_t c_pcl = spherelut::zipback_lithe::detail::zipback_crc32_update_pclmul(0u, std_vec, 9u);
    const uint32_t c_sl8 = spherelut::zipback_lithe::detail::zipback_crc32_update_slice8(0u, std_vec, 9u);
    const uint32_t c_ref = spherelut::zipback_lithe::detail::zipback_crc32_update_ref(0u, std_vec, 9u);
    rep.standard_123456789_val = c_pub;
    rep.standard_123456789_ok =
        (c_pub == 0xCBF43926u) && (c_pcl == 0xCBF43926u) && (c_sl8 == 0xCBF43926u) && (c_ref == 0xCBF43926u);

    rep.empty_null_ok =
        (zipback_crc32_update(0x13579BDFu, nullptr, 0u) == 0x13579BDFu) &&
        (zipback_crc32_update(0x13579BDFu, std_vec, 0u) == 0x13579BDFu) &&
        (spherelut::zipback_lithe::detail::zipback_crc32_update_pclmul(0x13579BDFu, nullptr, 0u) == 0x13579BDFu) &&
        (spherelut::zipback_lithe::detail::zipback_crc32_update_pclmul(0x13579BDFu, std_vec, 0u) == 0x13579BDFu) &&
        (spherelut::zipback_lithe::detail::zipback_crc32_update_slice8(0x13579BDFu, nullptr, 0u) == 0x13579BDFu);

    alignas(64) uint8_t buf[4096 + 64];
    uint64_t rng = 0x202612270074ULL;
    for (std::size_t i = 0; i < sizeof(buf); ++i) {
        buf[i] = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
    }

    // 1. ALL lengths 0..4096 with rotating unaligned offsets 0..63 (4097 cases)
    for (std::size_t len = 0; len <= 4096u; ++len) {
        const std::size_t off = len & 63u;
        const uint32_t seed = (len & 1u) ? static_cast<uint32_t>(splitmix64(rng)) : 0u;
        const uint32_t c0 = zipback_crc32_update(seed, buf + off, len);
        const uint32_t c1 = spherelut::zipback_lithe::detail::zipback_crc32_update_pclmul(seed, buf + off, len);
        const uint32_t c2 = spherelut::zipback_lithe::detail::zipback_crc32_update_slice8(seed, buf + off, len);
        ++rep.total_cases;
        if (c0 != c2 || c1 != c2) ++rep.mismatches;
        if (len <= 512u || (len % 256u) == 0u || len == 4096u) {
            const uint32_t c3 = spherelut::zipback_lithe::detail::zipback_crc32_update_ref(seed, buf + off, len);
            if (c0 != c3) ++rep.mismatches;
        }
    }

    // 2. ALL 64 unaligned offsets 0..63 across critical folding/tail boundary lengths (64 * 25 = 1600 cases)
    const std::size_t crit_lens[] = {
        0u, 1u, 4u, 7u, 8u, 15u, 16u, 31u, 32u, 63u, 64u, 65u, 79u, 80u,
        95u, 127u, 128u, 129u, 191u, 192u, 232u, 240u, 256u, 513u, 4096u
    };
    for (std::size_t off = 0; off < 64u; ++off) {
        for (std::size_t len : crit_lens) {
            const uint32_t seed = static_cast<uint32_t>(splitmix64(rng));
            const uint32_t c0 = zipback_crc32_update(seed, buf + off, len);
            const uint32_t c1 = spherelut::zipback_lithe::detail::zipback_crc32_update_pclmul(seed, buf + off, len);
            const uint32_t c2 = spherelut::zipback_lithe::detail::zipback_crc32_update_slice8(seed, buf + off, len);
            ++rep.total_cases;
            if (c0 != c2 || c1 != c2) ++rep.mismatches;
            if (len <= 256u) {
                const uint32_t c3 = spherelut::zipback_lithe::detail::zipback_crc32_update_ref(seed, buf + off, len);
                if (c0 != c3) ++rep.mismatches;
            }
        }
    }

    // 3. Multi-chunk streaming splits (2-chunk & 3-chunk including ZipBack 4B+payload and cross-64B cuts)
    const std::size_t stream_totals[] = {0u, 1u, 4u, 63u, 64u, 65u, 127u, 128u, 236u, 240u, 260u, 512u, 1024u, 4096u};
    for (std::size_t total : stream_totals) {
        for (std::size_t cut1 = 0; cut1 <= total; cut1 += std::max<std::size_t>(1u, total / 9u)) {
            const uint32_t seed = static_cast<uint32_t>(splitmix64(rng));
            const uint32_t ref_s = spherelut::zipback_lithe::detail::zipback_crc32_update_slice8(seed, buf + 13, total);
            uint32_t s2 = zipback_crc32_update(seed, buf + 13, cut1);
            s2 = zipback_crc32_update(s2, buf + 13 + cut1, total - cut1);
            ++rep.total_cases;
            if (s2 != ref_s) ++rep.mismatches;

            const std::size_t cut2 = cut1 + (total - cut1) / 2u;
            uint32_t s3 = zipback_crc32_update(seed, buf + 13, cut1);
            s3 = zipback_crc32_update(s3, buf + 13 + cut1, cut2 - cut1);
            s3 = zipback_crc32_update(s3, buf + 13 + cut2, total - cut2);
            ++rep.total_cases;
            if (s3 != ref_s) ++rep.mismatches;
        }
    }

    if (!run_bench) return rep;

    // 4. Paired ABBA benchmark on 240B (ZipBack payload size) and 4096B
    constexpr int kRounds = 6;
    constexpr int kIters240 = 20000;
    volatile uint32_t sink = 0u;

    auto bench_ref_240 = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t acc = 0u;
        for (int it = 0; it < kIters240; ++it) {
            acc = spherelut::zipback_lithe::detail::zipback_crc32_update_ref(acc, buf + (it & 15), 240u);
        }
        const auto t1 = std::chrono::steady_clock::now();
        sink ^= acc;
        return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kIters240);
    };
    auto bench_sl8_240 = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t acc = 0u;
        for (int it = 0; it < kIters240; ++it) {
            acc = spherelut::zipback_lithe::detail::zipback_crc32_update_slice8(acc, buf + (it & 15), 240u);
        }
        const auto t1 = std::chrono::steady_clock::now();
        sink ^= acc;
        return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kIters240);
    };
    auto bench_pcl_240 = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t acc = 0u;
        for (int it = 0; it < kIters240; ++it) {
            acc = zipback_crc32_update(acc, buf + (it & 15), 240u);
        }
        const auto t1 = std::chrono::steady_clock::now();
        sink ^= acc;
        return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kIters240);
    };

    (void)bench_ref_240();
    (void)bench_sl8_240();
    (void)bench_pcl_240();
    std::vector<double> r240, s240, p240;
    for (int r = 0; r < kRounds; ++r) {
        r240.push_back(bench_ref_240());
        s240.push_back(bench_sl8_240());
        p240.push_back(bench_pcl_240());
        p240.push_back(bench_pcl_240());
        s240.push_back(bench_sl8_240());
        r240.push_back(bench_ref_240());
    }
    rep.ref_ns_per_240b = median_of(r240);
    rep.slice8_ns_per_240b = median_of(s240);
    rep.pclmul_ns_per_240b = median_of(p240);
    rep.speedup_vs_slice8 = (rep.pclmul_ns_per_240b > 0.0) ? (rep.slice8_ns_per_240b / rep.pclmul_ns_per_240b) : 0.0;
    rep.speedup_vs_ref = (rep.pclmul_ns_per_240b > 0.0) ? (rep.ref_ns_per_240b / rep.pclmul_ns_per_240b) : 0.0;

    constexpr int kIters4k = 4000;
    auto bench_sl8_4k = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t acc = 0u;
        for (int it = 0; it < kIters4k; ++it) {
            acc = spherelut::zipback_lithe::detail::zipback_crc32_update_slice8(acc, buf + (it & 15), 4096u);
        }
        const auto t1 = std::chrono::steady_clock::now();
        sink ^= acc;
        return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kIters4k);
    };
    auto bench_pcl_4k = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t acc = 0u;
        for (int it = 0; it < kIters4k; ++it) {
            acc = zipback_crc32_update(acc, buf + (it & 15), 4096u);
        }
        const auto t1 = std::chrono::steady_clock::now();
        sink ^= acc;
        return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kIters4k);
    };
    (void)bench_sl8_4k();
    (void)bench_pcl_4k();
    std::vector<double> s4k, p4k;
    for (int r = 0; r < kRounds; ++r) {
        s4k.push_back(bench_sl8_4k());
        p4k.push_back(bench_pcl_4k());
        p4k.push_back(bench_pcl_4k());
        s4k.push_back(bench_sl8_4k());
    }
    rep.slice8_ns_per_4096b = median_of(s4k);
    rep.pclmul_ns_per_4096b = median_of(p4k);
    rep.speedup_4096b_vs_slice8 = (rep.pclmul_ns_per_4096b > 0.0) ? (rep.slice8_ns_per_4096b / rep.pclmul_ns_per_4096b) : 0.0;
    (void)sink;
    return rep;
}

// ---------------------------------------------------------------------------
// 2. GQA-Shared `certify_gqa_batch24_avx512` & `dot128_gqa_q16_f64_preq` Exact Parity
// ---------------------------------------------------------------------------

struct GqaCertPreqReport {
    int cert_shapes_tested = 0;
    int cert_pairs_checked = 0;
    double cert_max_abs_diff = 0.0;
    int cert_bit_mismatches = 0;
    int cert_skip_mismatches = 0;
    bool sentinel_nan_inf_tau0_ok = false;
    int preq_shapes_tested = 0;
    double preq_max_diff_fp16 = 0.0;
    double preq_max_diff_bf16 = 0.0;
    double preq_max_diff_indexed = 0.0;
    int preq_bit_mismatches = 0;
};

inline bool same_float_bits_or_both_nan(float a, float b) noexcept {
    if (std::isnan(a) && std::isnan(b)) return true;
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

GqaCertPreqReport run_gqa_cert_and_preq_tests(const std::vector<double>& D_rope, const std::vector<uint8_t>& lithe_pairs) {
    GqaCertPreqReport rep{};
    uint64_t rng = 0xCAFEBABE0074ULL;

    KeyWiBasis24 dense_b{};
    init_basis24_from_row_major(dense_b, D_rope.data());
    dense_b.gamma_d_guard = 2.5e-6f;
    dense_b.orth_defect = 3.125e-5f;  // Non-zero orth_defect stresses exact FMA/mul evaluation order!

    LitheFastBasis24 lithe_b{};
    init_lithe_fast_basis24(lithe_b, lithe_pairs.data(), 0xA5A5A5A55A5A5A5AULL, 0x3C3C3C3CC3C3C3C3ULL);
    lithe_b.gamma_d_guard = 1.5e-6f;

    constexpr int kKeys = 16;
    std::vector<KeyWiMeta24> metas(kKeys);
    for (int s = 0; s < kKeys; ++s) {
        double kt[kHeadDim], kh[kHeadDim];
        for (int j = 0; j < kHeadDim; ++j) {
            kt[j] = static_cast<double>(static_cast<int64_t>(splitmix64(rng) & 0xFFFFu) - 32768) / 8192.0;
            kh[j] = kt[j] + static_cast<double>(static_cast<int64_t>(splitmix64(rng) & 0x3FFFu) - 8192) / 65536.0;
        }
        pack_key_meta24(dense_b, kt, kh, metas[static_cast<std::size_t>(s)]);
    }
    // Inject explicit 0x7C00u fail-closed sentinels on keys 3 & 11 (rho_orth and delta_l2)
    set_meta24_fail_closed(metas[3]);
    metas[11].rho_orth_fp16 = kFp16PosInf;
    metas[12].delta_l2_fp16 = 0x7E01u;  // FP16 NaN sentinel

    constexpr float kInvSqrtD = 0.08838834764831845f;
    const int nq_list[] = {1, 4, 7, 8, 12, 20};
    const float tau_list[] = {0.45f, 0.0f, std::numeric_limits<float>::quiet_NaN()};
    bool edge_ok = true;

    for (int nq : nq_list) {
        ++rep.cert_shapes_tested;
        const int total_slots = nq + 3;
        std::vector<KeyWiQueryPrep24> preps(static_cast<std::size_t>(total_slots));
        std::vector<int> head_idx(static_cast<std::size_t>(nq));
        for (int s = 0; s < total_slots; ++s) {
            float qv[kHeadDim];
            for (int j = 0; j < kHeadDim; ++j) {
                qv[j] = static_cast<float>(
                    static_cast<double>(static_cast<int64_t>(splitmix64(rng) & 0xFFFFu) - 32768) / 8192.0
                );
            }
            prepare_query24_avx512(dense_b, qv, preps[static_cast<std::size_t>(s)]);
        }
        // Inject NaN & +Inf query preps on selected heads (testing fail-closed parity!)
        if (nq >= 4) {
            preps[static_cast<std::size_t>(total_slots - 2)].u_l1 = std::numeric_limits<float>::quiet_NaN();
            preps[static_cast<std::size_t>(total_slots - 1)].q_orth_l2 = std::numeric_limits<float>::infinity();
        }
        for (int i = 0; i < nq; ++i) {
            head_idx[static_cast<std::size_t>(i)] = (i == nq - 1 && nq >= 4) ? (total_slots - 2)
                                                  : (i == nq - 2 && nq >= 4) ? (total_slots - 1)
                                                  : i;
        }

        for (float tau : tau_list) {
            std::vector<KeyWiScoreResult24> out_avx(static_cast<std::size_t>(kKeys * nq));
            std::vector<KeyWiScoreResult24> out_sca(static_cast<std::size_t>(kKeys * nq));
            std::vector<KeyWiScoreResult24> out_ref(static_cast<std::size_t>(kKeys));

            const int sk_avx = certify_gqa_batch24_avx512(
                dense_b, preps.data(), head_idx.data(), nq, metas.data(), kKeys, kInvSqrtD, tau, out_avx.data()
            );
            const int sk_sca = certify_gqa_batch24_scalar(
                dense_b, preps.data(), head_idx.data(), nq, metas.data(), kKeys, kInvSqrtD, tau, out_sca.data()
            );
            int sk_ref_total = 0;
            for (int i = 0; i < nq; ++i) {
                const int g = head_idx[static_cast<std::size_t>(i)];
                sk_ref_total += certify_batch24_scalar(
                    dense_b, preps[static_cast<std::size_t>(g)], nullptr, metas.data(), kKeys, kInvSqrtD, tau, out_ref.data()
                );
                for (int s = 0; s < kKeys; ++s) {
                    ++rep.cert_pairs_checked;
                    const auto& ra = out_avx[static_cast<std::size_t>(s * nq + i)];
                    const auto& rs = out_sca[static_cast<std::size_t>(s * nq + i)];
                    const auto& rr = out_ref[static_cast<std::size_t>(s)];
                    auto chk = [&](float x, float y) {
                        if (!same_float_bits_or_both_nan(x, y)) ++rep.cert_bit_mismatches;
                        if (std::isfinite(x) && std::isfinite(y)) {
                            rep.cert_max_abs_diff = std::max(
                                rep.cert_max_abs_diff, std::abs(static_cast<double>(x) - static_cast<double>(y))
                            );
                        }
                    };
                    chk(ra.shift_logit, rr.shift_logit);
                    chk(ra.eps_round, rr.eps_round);
                    chk(ra.eps_orth, rr.eps_orth);
                    chk(ra.eps_fp, rr.eps_fp);
                    chk(ra.eps_total, rr.eps_total);
                    chk(ra.eps_raw, rr.eps_raw);
                    chk(rs.shift_logit, rr.shift_logit);
                    chk(rs.eps_total, rr.eps_total);
                    chk(rs.eps_raw, rr.eps_raw);
                    if (ra.skip != rr.skip || rs.skip != rr.skip) ++rep.cert_skip_mismatches;
                    if ((s == 3 || s == 11 || s == 12 || tau == 0.0f || std::isnan(tau)) && (ra.skip || rs.skip)) {
                        edge_ok = false;
                    }
                    if (nq >= 4 && (i == nq - 1 || i == nq - 2) && (ra.skip || rs.skip)) {
                        edge_ok = false;
                    }
                }
            }
            if (sk_avx != sk_ref_total || sk_sca != sk_ref_total) ++rep.cert_skip_mismatches;
        }

        // Also test LITHE basis with head_indices == nullptr
        std::vector<KeyWiScoreResult24> out_l_avx(static_cast<std::size_t>(kKeys * nq));
        std::vector<KeyWiScoreResult24> out_l_ref(static_cast<std::size_t>(kKeys));
        (void)certify_gqa_batch24_avx512(
            lithe_b, preps.data(), nullptr, nq, metas.data(), kKeys, kInvSqrtD, 0.45f, out_l_avx.data()
        );
        for (int i = 0; i < nq; ++i) {
            (void)certify_batch24_scalar(
                lithe_b, preps[static_cast<std::size_t>(i)], nullptr, metas.data(), kKeys, kInvSqrtD, 0.45f, out_l_ref.data()
            );
            for (int s = 0; s < kKeys; ++s) {
                ++rep.cert_pairs_checked;
                const auto& ra = out_l_avx[static_cast<std::size_t>(s * nq + i)];
                const auto& rr = out_l_ref[static_cast<std::size_t>(s)];
                if (!same_float_bits_or_both_nan(ra.shift_logit, rr.shift_logit) ||
                    !same_float_bits_or_both_nan(ra.eps_total, rr.eps_total) ||
                    !same_float_bits_or_both_nan(ra.eps_raw, rr.eps_raw)) {
                    ++rep.cert_bit_mismatches;
                }
                if (ra.skip != rr.skip) ++rep.cert_skip_mismatches;
            }
        }
    }
    rep.sentinel_nan_inf_tau0_ok = edge_ok;

    // Pre-converted q_f64 dot parity across {1, 4, 7, 8, 12, 20, 33}
    const int preq_list[] = {1, 4, 7, 8, 12, 20, 33};
    for (int nq : preq_list) {
        ++rep.preq_shapes_tested;
        std::vector<float> q_grp(static_cast<std::size_t>(nq) * kCertHeadDim);
        std::vector<spherelut::kv_cert::detail::QF64_128> q_f64(static_cast<std::size_t>(nq));
        std::vector<int> all_idx(static_cast<std::size_t>(nq));
        std::vector<int> sub_idx;
        for (int g = 0; g < nq; ++g) {
            all_idx[static_cast<std::size_t>(g)] = g;
            if ((g % 2) == 0) sub_idx.push_back(g);
            for (int j = 0; j < kCertHeadDim; ++j) {
                q_grp[static_cast<std::size_t>(g) * kCertHeadDim + static_cast<std::size_t>(j)] =
                    static_cast<float>(static_cast<double>(static_cast<int64_t>(splitmix64(rng) & 0xFFFFFu) - 524288) / 65536.0);
            }
            spherelut::kv_cert::detail::convert_f32_to_f64_128(
                q_grp.data() + static_cast<std::size_t>(g) * kCertHeadDim, q_f64[static_cast<std::size_t>(g)].v
            );
        }
        uint16_t k_fp16[kCertHeadDim], k_bf16[kCertHeadDim];
        for (int j = 0; j < kCertHeadDim; ++j) {
            const float kv = static_cast<float>(
                static_cast<double>(static_cast<int64_t>(splitmix64(rng) & 0xFFFFFu) - 524288) / 65536.0
            );
            k_fp16[j] = float_to_fp16_rne(kv);
            k_bf16[j] = float_to_bf16_rne(kv);
        }
        std::vector<double> d_preq_f(static_cast<std::size_t>(nq)), d_ref_f(static_cast<std::size_t>(nq));
        std::vector<double> d_preq_b(static_cast<std::size_t>(nq)), d_ref_b(static_cast<std::size_t>(nq));
        spherelut::kv_cert::detail::dot128_gqa_q16_f64_preq(q_f64.data(), nq, k_fp16, ZipBackProfile::FP16, d_preq_f.data());
        spherelut::kv_cert::detail::dot128_gqa_q16_f64_indexed(q_grp.data(), all_idx.data(), nq, k_fp16, ZipBackProfile::FP16, d_ref_f.data());
        spherelut::kv_cert::detail::dot128_gqa_q16_f64_preq(q_f64.data(), nq, k_bf16, ZipBackProfile::BF16, d_preq_b.data());
        spherelut::kv_cert::detail::dot128_gqa_q16_f64_indexed(q_grp.data(), all_idx.data(), nq, k_bf16, ZipBackProfile::BF16, d_ref_b.data());

        for (int g = 0; g < nq; ++g) {
            rep.preq_max_diff_fp16 = std::max(rep.preq_max_diff_fp16, std::abs(d_preq_f[static_cast<std::size_t>(g)] - d_ref_f[static_cast<std::size_t>(g)]));
            rep.preq_max_diff_bf16 = std::max(rep.preq_max_diff_bf16, std::abs(d_preq_b[static_cast<std::size_t>(g)] - d_ref_b[static_cast<std::size_t>(g)]));
            if (std::bit_cast<uint64_t>(d_preq_f[static_cast<std::size_t>(g)]) != std::bit_cast<uint64_t>(d_ref_f[static_cast<std::size_t>(g)]) ||
                std::bit_cast<uint64_t>(d_preq_b[static_cast<std::size_t>(g)]) != std::bit_cast<uint64_t>(d_ref_b[static_cast<std::size_t>(g)])) {
                ++rep.preq_bit_mismatches;
            }
        }

        const int n_sub = static_cast<int>(sub_idx.size());
        std::vector<double> d_sub_p(static_cast<std::size_t>(n_sub)), d_sub_r(static_cast<std::size_t>(n_sub));
        spherelut::kv_cert::detail::dot128_gqa_q16_f64_preq_indexed(q_f64.data(), sub_idx.data(), n_sub, k_fp16, ZipBackProfile::FP16, d_sub_p.data());
        spherelut::kv_cert::detail::dot128_gqa_q16_f64_indexed(q_grp.data(), sub_idx.data(), n_sub, k_fp16, ZipBackProfile::FP16, d_sub_r.data());
        for (int i = 0; i < n_sub; ++i) {
            rep.preq_max_diff_indexed = std::max(rep.preq_max_diff_indexed, std::abs(d_sub_p[static_cast<std::size_t>(i)] - d_sub_r[static_cast<std::size_t>(i)]));
            if (std::bit_cast<uint64_t>(d_sub_p[static_cast<std::size_t>(i)]) != std::bit_cast<uint64_t>(d_sub_r[static_cast<std::size_t>(i)])) {
                ++rep.preq_bit_mismatches;
            }
        }
    }
    return rep;
}

// ---------------------------------------------------------------------------
// 3. `exp_f32x16_avx512` 10^6-Input ULP & Edge-Case Accuracy Test
// ---------------------------------------------------------------------------

struct ExpF32Report {
    bool avx512_exp_tested = false;
    int total_inputs = 0;
    uint32_t max_ulp = 0;
    int ulp_ge_2_count = 0;
    int ulp_eq_1_count = 0;
    bool edge_cases_ok = false;
};

ExpF32Report run_exp_f32x16_tests() {
    ExpF32Report rep{};
    constexpr int kN = 1000000;
    std::vector<float> xs(static_cast<std::size_t>(kN));
    // 600k across full (-88.72283f, 88.72283f), 200k in softmax range [-25, 2], 200k in [-1, 1]
    for (int i = 0; i < 600000; ++i) {
        const double t = static_cast<double>(i) / 599999.0;
        xs[static_cast<std::size_t>(i)] = static_cast<float>(-88.72283 + t * (2.0 * 88.72283));
    }
    for (int i = 0; i < 200000; ++i) {
        const double t = static_cast<double>(i) / 199999.0;
        xs[static_cast<std::size_t>(600000 + i)] = static_cast<float>(-25.0 + t * 27.0);
    }
    for (int i = 0; i < 200000; ++i) {
        const double t = static_cast<double>(i) / 199999.0;
        xs[static_cast<std::size_t>(800000 + i)] = static_cast<float>(-1.0 + t * 2.0);
    }

    std::vector<float> ys(static_cast<std::size_t>(kN));
#if SPHERELUT_KVCERT_HAS_AVX512
    rep.avx512_exp_tested = true;
    for (int i = 0; i < kN; i += 16) {
        const __m512 vx = _mm512_loadu_ps(xs.data() + i);
        _mm512_storeu_ps(ys.data() + i, spherelut::kv_cert::detail::exp_f32x16_avx512(vx));
    }
#else
    rep.avx512_exp_tested = false;
    for (int i = 0; i < kN; ++i) {
        ys[static_cast<std::size_t>(i)] = spherelut::kv_cert::detail::exp_f32_clamped_scalar(xs[static_cast<std::size_t>(i)]);
    }
#endif

    rep.total_inputs = kN;
    for (int i = 0; i < kN; ++i) {
        const float got = ys[static_cast<std::size_t>(i)];
        const float ref = std::exp(xs[static_cast<std::size_t>(i)]);
        const uint32_t gu = std::bit_cast<uint32_t>(got);
        const uint32_t ru = std::bit_cast<uint32_t>(ref);
        const uint32_t ulp = (gu >= ru) ? (gu - ru) : (ru - gu);
        if (ulp > rep.max_ulp) rep.max_ulp = ulp;
        if (ulp >= 2u) ++rep.ulp_ge_2_count;
        if (ulp == 1u) ++rep.ulp_eq_1_count;
    }

    // Exact edge cases: -inf, -100, -88.722839, -0.0, +0.0, +88.722839, +100, +inf, qNaN, sNaN
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    alignas(64) float edge_in[16] = {
        -inf, -1000.0f, -88.722839f, -0.0f,
        0.0f, 88.722839f, 1000.0f, inf,
        qnan, -qnan, -88.72284f, 88.72284f,
        -1.0f, 1.0f, -10.0f, 10.0f
    };
    alignas(64) float edge_out[16]{};
#if SPHERELUT_KVCERT_HAS_AVX512
    _mm512_store_ps(edge_out, spherelut::kv_cert::detail::exp_f32x16_avx512(_mm512_load_ps(edge_in)));
#else
    for (int i = 0; i < 16; ++i) edge_out[i] = spherelut::kv_cert::detail::exp_f32_clamped_scalar(edge_in[i]);
#endif
    bool eok = true;
    eok = eok && (edge_out[0] == 0.0f) && !std::signbit(edge_out[0]);
    eok = eok && (edge_out[1] == 0.0f);
    eok = eok && (edge_out[2] == 0.0f);
    eok = eok && (edge_out[3] == 1.0f);
    eok = eok && (edge_out[4] == 1.0f);
    eok = eok && std::isinf(edge_out[5]) && (edge_out[5] > 0.0f);
    eok = eok && std::isinf(edge_out[6]) && (edge_out[6] > 0.0f);
    eok = eok && std::isinf(edge_out[7]) && (edge_out[7] > 0.0f);
    eok = eok && std::isnan(edge_out[8]);
    eok = eok && std::isnan(edge_out[9]);
    eok = eok && (edge_out[10] == 0.0f);
    eok = eok && std::isinf(edge_out[11]) && (edge_out[11] > 0.0f);
    rep.edge_cases_ok = eok;
    return rep;
}

// ---------------------------------------------------------------------------
// 4. Mixed-Key Corrupt-Frame Isolation Test
// ---------------------------------------------------------------------------

struct MixedCorruptIsolationReport {
    bool found_mixed_slot = false;
    int mixed_pos = -1;
    bool all_ok_false = false;
    uint64_t corrupt_rejected = 0;
    bool head0_skip_valid_certified = false;
    bool head0_matches_solo_exact = false;
    bool head1_fb_masked_neginf = false;
    bool outputs_all_finite = false;
    double head0_logit_err = 0.0;
};

MixedCorruptIsolationReport run_mixed_corrupt_isolation_test(
    const std::vector<double>& D_rope,
    const std::vector<float>& k_all,
    const std::vector<float>& k_hat_all,
    const std::vector<float>& v_all,
    const std::vector<float>& q_step_512,
    int max_ctx_stride
) {
    MixedCorruptIsolationReport rep{};
    constexpr int kCtx = 128;
    constexpr int kSink = 4;
    constexpr int kTail = 16;
    constexpr float kTau = 0.45f;
    constexpr float kInvSqrtD = 0.08838834764831845f;

    CertifiedKvCacheConfig cfg{};
    cfg.num_kv_heads = 1;
    cfg.head_dim = kCertHeadDim;
    cfg.max_ctx = kCtx;
    cfg.sink_tokens = kSink;
    cfg.recency_tail = kTail;
    cfg.tau = kTau;
    cfg.use_lithe_zero_basis = false;
    cfg.zipback_profile = ZipBackProfile::BF16_OR_FP16;
    cfg.k_approx_bytes = kDefaultEzLattice2KBytes;

    CertifiedKvLayerCache cache(cfg);
    cache.set_basis_dense(0, D_rope.data());
    std::vector<uint16_t> k_ref(static_cast<std::size_t>(kCtx) * kCertHeadDim);
    std::vector<uint16_t> v_ref(static_cast<std::size_t>(kCtx) * kCertHeadDim);
    for (int pos = 0; pos < kCtx; ++pos) {
        const std::size_t src = static_cast<std::size_t>(pos) * kCertHeadDim;
        const std::size_t dst = static_cast<std::size_t>(pos) * kCertHeadDim;
        (void)cache.append_kv(0, pos, k_all.data() + src, k_hat_all.data() + src, v_all.data() + src);
        for (int j = 0; j < kCertHeadDim; ++j) {
            k_ref[dst + static_cast<std::size_t>(j)] = float_to_fp16_rne(k_all[src + static_cast<std::size_t>(j)]);
            v_ref[dst + static_cast<std::size_t>(j)] = float_to_fp16_rne(v_all[src + static_cast<std::size_t>(j)]);
        }
    }
    (void)max_ctx_stride;

    // Craft 2 queries: head 0 = clean small query that skips; head 1 = amplified query (10x) that falls back!
    alignas(64) float q_pair[2 * kCertHeadDim];
    std::memcpy(q_pair + 0, q_step_512.data(), kCertHeadDim * sizeof(float));
    for (int j = 0; j < kCertHeadDim; ++j) {
        q_pair[kCertHeadDim + j] = q_step_512[static_cast<std::size_t>(j)] * 10.0f;
    }

    KeyWiBasis24 db{};
    init_basis24_from_row_major(db, D_rope.data());
    db.gamma_d_guard = cache.basis_gamma_d_guard(0);
    KeyWiQueryPrep24 p0{}, p1{};
    prepare_query24_avx512(db, q_pair + 0, p0);
    prepare_query24_avx512(db, q_pair + kCertHeadDim, p1);

    int target_pos = -1;
    for (int pos = kSink; pos < kCtx - kTail; ++pos) {
        const auto& m = cache.key_meta(0, pos);
        const auto r0 = score_key24_from_approx_avx512(db, p0, 0.0f, m, kInvSqrtD, kTau);
        const auto r1 = score_key24_from_approx_avx512(db, p1, 0.0f, m, kInvSqrtD, kTau);
        if (r0.skip && !r1.skip) {
            target_pos = pos;
            break;
        }
    }
    if (target_pos < 0) return rep;
    rep.found_mixed_slot = true;
    rep.mixed_pos = target_pos;

    // Flip 1 bit in ZipBack frame at target_pos!
    uint8_t* frame = cache.zipback_frame_data(0, target_pos);
    const std::size_t flen = cache.zipback_frame_len(0, target_pos);
    if (flen > 10u) frame[flen / 2u] ^= 0x04u;

    // Run head 0 solo first to get its exact certified logit at target_pos
    float out_solo[kCertHeadDim]{};
    std::vector<float> logits_solo(kCtx);
    CertifiedKvStepStats st_solo{};
    const bool ok_solo = cache.attention_step_ezlattice_keywi_zipback(
        0, q_pair + 0, 1, kCtx, kTau, out_solo, st_solo, logits_solo.data()
    );
    (void)ok_solo;

    // Run paired (head 0 = skip, head 1 = fallback) on the SAME corrupted slot!
    float out_pair[2 * kCertHeadDim]{};
    std::vector<float> logits_pair(2 * kCtx);
    CertifiedKvStepStats st_pair{};
    const bool ok_pair = cache.attention_step_ezlattice_keywi_zipback(
        0, q_pair, 2, kCtx, kTau, out_pair, st_pair, logits_pair.data()
    );

    // Reference exact logits for head 0
    float out_ref[2 * kCertHeadDim]{};
    std::vector<float> logits_ref(2 * kCtx);
    attention_step_fp16_reference(
        q_pair, 2, k_ref.data(), v_ref.data(), kCtx, ZipBackProfile::BF16_OR_FP16, out_ref, logits_ref.data()
    );

    const float lg0 = logits_pair[static_cast<std::size_t>(target_pos)];
    const float lg1 = logits_pair[static_cast<std::size_t>(kCtx + target_pos)];
    const float lg0_solo = logits_solo[static_cast<std::size_t>(target_pos)];
    const float lg0_ref = logits_ref[static_cast<std::size_t>(target_pos)];

    rep.all_ok_false = !ok_pair;
    rep.corrupt_rejected = st_pair.fallback_corrupt_rejected;
    rep.head0_logit_err = std::abs(static_cast<double>(lg0) - static_cast<double>(lg0_ref));
    rep.head0_skip_valid_certified = std::isfinite(lg0) && (rep.head0_logit_err <= static_cast<double>(kTau));
    rep.head0_matches_solo_exact = (std::bit_cast<uint32_t>(lg0) == std::bit_cast<uint32_t>(lg0_solo));
    rep.head1_fb_masked_neginf = std::isinf(lg1) && (lg1 < 0.0f);
    bool fin = true;
    for (float x : out_pair) {
        if (!std::isfinite(x)) fin = false;
    }
    rep.outputs_all_finite = fin;
    return rep;
}

// ---------------------------------------------------------------------------
// 5. ZipBack ABBA Decode Speedup & Live Certified KV Attention ABBA Suite
// ---------------------------------------------------------------------------

struct ZipBackW74Report {
    double ref_decode_ns = 0.0;
    double w74_decode_ns = 0.0;
    double decode_speedup_vs_ref = 0.0;
    int real_keys_mismatches = 0;
};

ZipBackW74Report run_zipback_w74_bench(
    const std::vector<float>& k_all,
    const std::vector<float>& k_hat_all,
    bool run_bench
) {
    ZipBackW74Report rep{};
    constexpr int kN = 512;
    std::vector<uint16_t> k_fp16(static_cast<std::size_t>(kN) * kCertHeadDim);
    std::vector<uint16_t> kh_fp16(static_cast<std::size_t>(kN) * kCertHeadDim);
    std::vector<uint8_t> pool(static_cast<std::size_t>(kN) * kZipBackMaxFrameBytes);
    std::vector<std::size_t> flens(static_cast<std::size_t>(kN));
    uint16_t dec_fast[kCertHeadDim], dec_ref[kCertHeadDim];

    for (int s = 0; s < kN; ++s) {
        const std::size_t off = static_cast<std::size_t>(s) * kCertHeadDim;
        for (int j = 0; j < kCertHeadDim; ++j) {
            k_fp16[off + static_cast<std::size_t>(j)] = float_to_fp16_rne(k_all[off + static_cast<std::size_t>(j)]);
            kh_fp16[off + static_cast<std::size_t>(j)] = float_to_fp16_rne(k_hat_all[off + static_cast<std::size_t>(j)]);
        }
        uint8_t* dst = pool.data() + static_cast<std::size_t>(s) * kZipBackMaxFrameBytes;
        std::size_t lf = 0u;
        const bool ef = zipback_encode_fp16(k_fp16.data() + off, kh_fp16.data() + off, dst, kZipBackMaxFrameBytes, lf);
        flens[static_cast<std::size_t>(s)] = lf;
        const bool df = zipback_decode_fp16(dst, lf, kh_fp16.data() + off, dec_fast);
        const bool dr = spherelut::zipback_lithe::detail::zipback_decode_fp16_scalar(dst, lf, kh_fp16.data() + off, dec_ref, true);
        if (!ef || !df || !dr || std::memcmp(dec_fast, k_fp16.data() + off, kFp16KeyBytes) != 0 ||
            std::memcmp(dec_fast, dec_ref, kFp16KeyBytes) != 0) {
            ++rep.real_keys_mismatches;
        }
    }
    if (!run_bench) return rep;

    constexpr int kAbbaRounds = 5;
    constexpr int kIters = 20;
    volatile uint64_t sink = 0u;
    auto bench_ref = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            for (int s = 0; s < kN; ++s) {
                (void)spherelut::zipback_lithe::detail::zipback_decode_fp16_scalar(
                    pool.data() + static_cast<std::size_t>(s) * kZipBackMaxFrameBytes,
                    flens[static_cast<std::size_t>(s)],
                    kh_fp16.data() + static_cast<std::size_t>(s) * kCertHeadDim,
                    dec_ref,
                    true
                );
                sink += dec_ref[0];
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::nano>(t1 - t0).count() /
               (static_cast<double>(kIters) * static_cast<double>(kN));
    };
    auto bench_w74 = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            for (int s = 0; s < kN; ++s) {
                (void)zipback_decode_fp16(
                    pool.data() + static_cast<std::size_t>(s) * kZipBackMaxFrameBytes,
                    flens[static_cast<std::size_t>(s)],
                    kh_fp16.data() + static_cast<std::size_t>(s) * kCertHeadDim,
                    dec_fast
                );
                sink += dec_fast[0];
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::nano>(t1 - t0).count() /
               (static_cast<double>(kIters) * static_cast<double>(kN));
    };
    (void)bench_ref();
    (void)bench_w74();
    std::vector<double> r_s, f_s;
    for (int r = 0; r < kAbbaRounds; ++r) {
        r_s.push_back(bench_ref());
        f_s.push_back(bench_w74());
        f_s.push_back(bench_w74());
        r_s.push_back(bench_ref());
    }
    (void)sink;
    rep.ref_decode_ns = median_of(r_s);
    rep.w74_decode_ns = median_of(f_s);
    rep.decode_speedup_vs_ref = (rep.w74_decode_ns > 0.0) ? (rep.ref_decode_ns / rep.w74_decode_ns) : 0.0;
    return rep;
}

struct LiveRegimeReport {
    int ctx = 0;
    bool use_lithe = false;
    uint64_t total_pairs = 0;
    uint64_t logit_violations = 0;
    double max_logit_err = 0.0;
    double max_attn_out_err = 0.0;
    double tau0_max_logit_err = 0.0;
    double tau0_max_attn_err = 0.0;
    uint64_t tau0_body_skips = 0;
    double blocked_exact_max_logit_err = 0.0;
    double blocked_exact_max_attn_err = 0.0;
    uint64_t blocked_exact_body_skips = 0;
    CertifiedKvStepStats agg_stats{};
    double bytes_saved_pct = 0.0;
    double fused_us_per_step = 0.0;
    double fp16_us_per_step = 0.0;
    bool fully_skipped_zero_read_verified = false;
    int fully_skipped_slots_poisoned = 0;
};

LiveRegimeReport run_live_abba_regime(
    int num_kv_heads,
    int gqa_rep,
    int ctx,
    int sink_tokens,
    int recency_tail,
    float tau,
    bool use_lithe,
    int bench_iters,
    bool run_bench,
    const std::vector<double>& D_rope,
    const std::vector<uint8_t>& lithe_pairs,
    const std::vector<float>& k_all,
    const std::vector<float>& k_hat_all,
    const std::vector<float>& v_all,
    const std::vector<float>& q_step,
    int max_ctx_stride
) {
    LiveRegimeReport rm{};
    rm.ctx = ctx;
    rm.use_lithe = use_lithe;
    rm.total_pairs = static_cast<uint64_t>(num_kv_heads) * static_cast<uint64_t>(gqa_rep) * static_cast<uint64_t>(ctx);

    CertifiedKvCacheConfig cfg{};
    cfg.num_kv_heads = num_kv_heads;
    cfg.head_dim = kCertHeadDim;
    cfg.max_ctx = ctx;
    cfg.sink_tokens = sink_tokens;
    cfg.recency_tail = recency_tail;
    cfg.tau = tau;
    cfg.use_lithe_zero_basis = use_lithe;
    cfg.zipback_profile = ZipBackProfile::BF16_OR_FP16;
    cfg.k_approx_bytes = kDefaultEzLattice2KBytes;

    CertifiedKvLayerCache cache(cfg);
    for (int kh = 0; kh < num_kv_heads; ++kh) {
        if (use_lithe) {
            cache.set_basis_lithe(kh, lithe_pairs.data() + static_cast<std::size_t>(kh) * kPairs12, 0ULL, 0ULL);
        } else {
            cache.set_basis_dense(kh, D_rope.data() + static_cast<std::size_t>(kh) * kCertHeadDim * kDirs24);
        }
    }

    std::vector<uint16_t> k_ref_fp16(static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(ctx) * kCertHeadDim);
    std::vector<uint16_t> v_ref_fp16(static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(ctx) * kCertHeadDim);
    for (int kh = 0; kh < num_kv_heads; ++kh) {
        for (int pos = 0; pos < ctx; ++pos) {
            const std::size_t src_off =
                (static_cast<std::size_t>(kh) * static_cast<std::size_t>(max_ctx_stride) +
                 static_cast<std::size_t>(pos)) * kCertHeadDim;
            const std::size_t ref_off =
                (static_cast<std::size_t>(kh) * static_cast<std::size_t>(ctx) +
                 static_cast<std::size_t>(pos)) * kCertHeadDim;
            const float* kp = k_all.data() + src_off;
            const float* khp = k_hat_all.data() + src_off;
            const float* vp = v_all.data() + src_off;
            for (int j = 0; j < kCertHeadDim; ++j) {
                k_ref_fp16[ref_off + static_cast<std::size_t>(j)] = float_to_fp16_rne(kp[j]);
                v_ref_fp16[ref_off + static_cast<std::size_t>(j)] = float_to_fp16_rne(vp[j]);
            }
            (void)cache.append_kv(kh, pos, kp, khp, vp);
        }
    }

    std::vector<float> out_fused(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
    std::vector<float> out_ref(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
    std::vector<float> out_tau0(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
    std::vector<float> out_blk_ex(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
    std::vector<float> logits_fused(static_cast<std::size_t>(gqa_rep) * static_cast<std::size_t>(ctx));
    std::vector<float> logits_ref(static_cast<std::size_t>(gqa_rep) * static_cast<std::size_t>(ctx));
    std::vector<float> logits_tau0(static_cast<std::size_t>(gqa_rep) * static_cast<std::size_t>(ctx));
    std::vector<float> logits_blk_ex(static_cast<std::size_t>(gqa_rep) * static_cast<std::size_t>(ctx));

    for (int kh = 0; kh < num_kv_heads; ++kh) {
        const float* qg = q_step.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(gqa_rep) * kCertHeadDim;
        const uint16_t* k_seq = k_ref_fp16.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(ctx) * kCertHeadDim;
        const uint16_t* v_seq = v_ref_fp16.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(ctx) * kCertHeadDim;

        CertifiedKvStepStats st{};
        const bool ok = cache.attention_step_ezlattice_keywi_zipback(
            kh, qg, gqa_rep, ctx, tau, out_fused.data(), st, logits_fused.data()
        );
        if (!ok) rm.logit_violations += 1u;
        rm.agg_stats.merge(st);

        attention_step_fp16_reference(
            qg, gqa_rep, k_seq, v_seq, ctx, ZipBackProfile::BF16_OR_FP16, out_ref.data(), logits_ref.data()
        );

        for (std::size_t idx = 0; idx < logits_fused.size(); ++idx) {
            const double diff = std::abs(static_cast<double>(logits_fused[idx]) - static_cast<double>(logits_ref[idx]));
            if (diff > rm.max_logit_err) rm.max_logit_err = diff;
            if (diff > static_cast<double>(tau)) ++rm.logit_violations;
        }
        for (std::size_t oi = 0; oi < out_fused.size(); ++oi) {
            const double err = std::abs(static_cast<double>(out_fused[oi]) - static_cast<double>(out_ref[oi]));
            if (err > rm.max_attn_out_err) rm.max_attn_out_err = err;
        }

        // Exact recovery test at tau = 0.0
        CertifiedKvStepStats st0{};
        (void)cache.attention_step_ezlattice_keywi_zipback(
            kh, qg, gqa_rep, ctx, 0.0f, out_tau0.data(), st0, logits_tau0.data()
        );
        rm.tau0_body_skips += st0.keys_body_skipped;
        for (std::size_t idx = 0; idx < logits_tau0.size(); ++idx) {
            rm.tau0_max_logit_err = std::max(
                rm.tau0_max_logit_err,
                std::abs(static_cast<double>(logits_tau0[idx]) - static_cast<double>(logits_ref[idx]))
            );
        }
        for (std::size_t oi = 0; oi < out_tau0.size(); ++oi) {
            rm.tau0_max_attn_err = std::max(
                rm.tau0_max_attn_err,
                std::abs(static_cast<double>(out_tau0[oi]) - static_cast<double>(out_ref[oi]))
            );
        }

        // Blocked-softmax exact-logit accuracy test (tau = 1e-15 > 0 exercises blocked AVX-512 softmax
        // across ALL body + tail keys while forcing 0 skips -> 0.0 exact logits!)
        CertifiedKvStepStats st_bx{};
        (void)cache.attention_step_ezlattice_keywi_zipback(
            kh, qg, gqa_rep, ctx, 1e-15f, out_blk_ex.data(), st_bx, logits_blk_ex.data()
        );
        rm.blocked_exact_body_skips += st_bx.keys_body_skipped;
        for (std::size_t idx = 0; idx < logits_blk_ex.size(); ++idx) {
            rm.blocked_exact_max_logit_err = std::max(
                rm.blocked_exact_max_logit_err,
                std::abs(static_cast<double>(logits_blk_ex[idx]) - static_cast<double>(logits_ref[idx]))
            );
        }
        for (std::size_t oi = 0; oi < out_blk_ex.size(); ++oi) {
            rm.blocked_exact_max_attn_err = std::max(
                rm.blocked_exact_max_attn_err,
                std::abs(static_cast<double>(out_blk_ex[oi]) - static_cast<double>(out_ref[oi]))
            );
        }
    }

    rm.bytes_saved_pct = (rm.agg_stats.bytes_read_fp16_baseline > 0u)
        ? (100.0 * static_cast<double>(
               static_cast<int64_t>(rm.agg_stats.bytes_read_fp16_baseline) -
               static_cast<int64_t>(rm.agg_stats.bytes_read_fused)
           ) / static_cast<double>(rm.agg_stats.bytes_read_fp16_baseline))
        : 0.0;

    if (run_bench) {
        const int kAbbaRounds = 8;
        const int iters_per_sample = std::max(1, (ctx >= 1024) ? (bench_iters / 16) : (bench_iters / 8));
        volatile double bench_sink = 0.0;
        auto run_fused_block = [&]() {
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters_per_sample; ++it) {
                for (int kh = 0; kh < num_kv_heads; ++kh) {
                    const float* qg = q_step.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(gqa_rep) * kCertHeadDim;
                    CertifiedKvStepStats st{};
                    (void)cache.attention_step_ezlattice_keywi_zipback(kh, qg, gqa_rep, ctx, tau, out_fused.data(), st);
                    bench_sink += static_cast<double>(out_fused[0]);
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            return (std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(iters_per_sample)) * 1e-3;
        };
        auto run_fp16_block = [&]() {
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters_per_sample; ++it) {
                for (int kh = 0; kh < num_kv_heads; ++kh) {
                    const float* qg = q_step.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(gqa_rep) * kCertHeadDim;
                    const uint16_t* k_seq = k_ref_fp16.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(ctx) * kCertHeadDim;
                    const uint16_t* v_seq = v_ref_fp16.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(ctx) * kCertHeadDim;
                    attention_step_fp16_reference(qg, gqa_rep, k_seq, v_seq, ctx, ZipBackProfile::BF16_OR_FP16, out_ref.data());
                    bench_sink += static_cast<double>(out_ref[0]);
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            return (std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(iters_per_sample)) * 1e-3;
        };

        for (int w = 0; w < 2; ++w) {
            (void)run_fused_block();
            (void)run_fp16_block();
        }
        std::vector<double> fused_samples, fp16_samples;
        for (int r = 0; r < kAbbaRounds; ++r) {
            fused_samples.push_back(run_fused_block());
            fp16_samples.push_back(run_fp16_block());
            fp16_samples.push_back(run_fp16_block());
            fused_samples.push_back(run_fused_block());
        }
        (void)bench_sink;
        rm.fused_us_per_step = median_of(fused_samples);
        rm.fp16_us_per_step = median_of(fp16_samples);
    }

    // Proof of ZERO ZipBack reads on fully-skipped slots
    {
        const int n_sink = std::min(sink_tokens, ctx);
        const int tail_start = std::max(n_sink, ctx - recency_tail);
        constexpr float kInvSqrtD = 0.08838834764831845f;
        int poisoned = 0;
        bool all_match = true;
        for (int kh = 0; kh < num_kv_heads; ++kh) {
            const float* qg = q_step.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(gqa_rep) * kCertHeadDim;
            std::vector<float> out_before(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
            CertifiedKvStepStats st_before{};
            (void)cache.attention_step_ezlattice_keywi_zipback(kh, qg, gqa_rep, ctx, tau, out_before.data(), st_before);

            std::vector<KeyWiQueryPrep24> preps(static_cast<std::size_t>(gqa_rep));
            LitheFastBasis24 lb{};
            KeyWiBasis24 db{};
            if (use_lithe) {
                init_lithe_fast_basis24(lb, lithe_pairs.data() + static_cast<std::size_t>(kh) * kPairs12);
                lb.gamma_d_guard = cache.basis_gamma_d_guard(kh);
                for (int g = 0; g < gqa_rep; ++g) {
                    prepare_query24_lithe_avx512(lb, qg + static_cast<std::size_t>(g) * kCertHeadDim, preps[static_cast<std::size_t>(g)]);
                }
            } else {
                init_basis24_from_row_major(db, D_rope.data() + static_cast<std::size_t>(kh) * kCertHeadDim * kDirs24);
                db.gamma_d_guard = cache.basis_gamma_d_guard(kh);
                for (int g = 0; g < gqa_rep; ++g) {
                    prepare_query24_avx512(db, qg + static_cast<std::size_t>(g) * kCertHeadDim, preps[static_cast<std::size_t>(g)]);
                }
            }

            for (int pos = n_sink; pos < tail_start; ++pos) {
                const auto& m = cache.key_meta(kh, pos);
                bool all_skip = true;
                for (int g = 0; g < gqa_rep; ++g) {
                    const auto r = use_lithe
                        ? score_key24_from_approx_avx512(lb, preps[static_cast<std::size_t>(g)], 0.0f, m, kInvSqrtD, tau)
                        : score_key24_from_approx_avx512(db, preps[static_cast<std::size_t>(g)], 0.0f, m, kInvSqrtD, tau);
                    if (!r.skip) {
                        all_skip = false;
                        break;
                    }
                }
                if (all_skip) {
                    uint8_t* fp = cache.zipback_frame_data(kh, pos);
                    const std::size_t fl = cache.zipback_frame_len(kh, pos);
                    if (fl > 0u) {
                        std::memset(fp, 0xFF, fl);
                        ++poisoned;
                    }
                }
            }

            std::vector<float> out_after(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
            CertifiedKvStepStats st_after{};
            const bool ok_after = cache.attention_step_ezlattice_keywi_zipback(kh, qg, gqa_rep, ctx, tau, out_after.data(), st_after);
            if (!ok_after || st_after.fallback_corrupt_rejected != 0u ||
                st_after.unique_fallback_decodes != st_before.unique_fallback_decodes ||
                std::memcmp(out_before.data(), out_after.data(), out_before.size() * sizeof(float)) != 0) {
                all_match = false;
            }
        }
        const int total_body_slots = num_kv_heads * std::max(0, tail_start - n_sink);
        const int expected_fully_skipped =
            total_body_slots - static_cast<int>(rm.agg_stats.unique_fallback_decodes);
        if (poisoned == 0 && expected_fully_skipped == 0 && num_kv_heads > 0) {
            const float* q0 = q_step.data();
            std::vector<float> out_b(kCertHeadDim), out_a(kCertHeadDim);
            CertifiedKvStepStats st_b{}, st_a{};
            (void)cache.attention_step_ezlattice_keywi_zipback(0, q0, 1, ctx, tau, out_b.data(), st_b);
            KeyWiQueryPrep24 p0{};
            LitheFastBasis24 lb{};
            KeyWiBasis24 db{};
            if (use_lithe) {
                init_lithe_fast_basis24(lb, lithe_pairs.data());
                lb.gamma_d_guard = cache.basis_gamma_d_guard(0);
                prepare_query24_lithe_avx512(lb, q0, p0);
            } else {
                init_basis24_from_row_major(db, D_rope.data());
                db.gamma_d_guard = cache.basis_gamma_d_guard(0);
                prepare_query24_avx512(db, q0, p0);
            }
            for (int pos = n_sink; pos < tail_start; ++pos) {
                const auto& m = cache.key_meta(0, pos);
                const auto r = use_lithe
                    ? score_key24_from_approx_avx512(lb, p0, 0.0f, m, kInvSqrtD, tau)
                    : score_key24_from_approx_avx512(db, p0, 0.0f, m, kInvSqrtD, tau);
                if (r.skip) {
                    uint8_t* fp = cache.zipback_frame_data(0, pos);
                    const std::size_t fl = cache.zipback_frame_len(0, pos);
                    if (fl > 0u) {
                        std::memset(fp, 0xFF, fl);
                        ++poisoned;
                    }
                }
            }
            const bool ok_a = cache.attention_step_ezlattice_keywi_zipback(0, q0, 1, ctx, tau, out_a.data(), st_a);
            if (!ok_a || st_a.fallback_corrupt_rejected != 0u ||
                st_a.unique_fallback_decodes != st_b.unique_fallback_decodes ||
                std::memcmp(out_b.data(), out_a.data(), out_b.size() * sizeof(float)) != 0) {
                all_match = false;
            }
        }
        rm.fully_skipped_slots_poisoned = poisoned;
        rm.fully_skipped_zero_read_verified = all_match && (poisoned > 0);
    }

    return rm;
}

void print_live_regime_json(const LiveRegimeReport& r) {
    std::cout << "{"
              << "\"ctx\":" << r.ctx << ","
              << "\"use_lithe_zero_basis\":" << (r.use_lithe ? "true" : "false") << ","
              << "\"total_pairs\":" << r.total_pairs << ","
              << "\"logit_violations\":" << r.logit_violations << ","
              << "\"max_logit_err\":" << r.max_logit_err << ","
              << "\"max_attn_out_err\":" << r.max_attn_out_err << ","
              << "\"tau0_max_logit_err\":" << r.tau0_max_logit_err << ","
              << "\"tau0_max_attn_err\":" << r.tau0_max_attn_err << ","
              << "\"tau0_body_skips\":" << r.tau0_body_skips << ","
              << "\"blocked_exact_max_logit_err\":" << r.blocked_exact_max_logit_err << ","
              << "\"blocked_exact_max_attn_err\":" << r.blocked_exact_max_attn_err << ","
              << "\"blocked_exact_body_skips\":" << r.blocked_exact_body_skips << ","
              << "\"keys_body_skipped\":" << r.agg_stats.keys_body_skipped << ","
              << "\"keys_body_fallback_zipback\":" << r.agg_stats.keys_body_fallback_zipback << ","
              << "\"unique_fallback_decodes\":" << r.agg_stats.unique_fallback_decodes << ","
              << "\"fallback_corrupt_rejected\":" << r.agg_stats.fallback_corrupt_rejected << ","
              << "\"dense_basis_bytes\":" << r.agg_stats.dense_basis_bytes << ","
              << "\"bytes_read_fused\":" << r.agg_stats.bytes_read_fused << ","
              << "\"bytes_read_fp16_baseline\":" << r.agg_stats.bytes_read_fp16_baseline << ","
              << "\"bytes_saved_pct\":" << r.bytes_saved_pct << ","
              << "\"skip_rate_body\":" << r.agg_stats.skip_rate_body << ","
              << "\"fused_us_per_step\":" << r.fused_us_per_step << ","
              << "\"fp16_us_per_step\":" << r.fp16_us_per_step << ","
              << "\"fully_skipped_slots_poisoned\":" << r.fully_skipped_slots_poisoned << ","
              << "\"fully_skipped_zero_read_verified\":" << (r.fully_skipped_zero_read_verified ? "true" : "false")
              << "}";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: w74_harness <workload.bin> <bench_iters> [skip_bench=0|1]\n";
        return 2;
    }
    const std::string wl_path = argv[1];
    const int bench_iters = std::max(4, std::atoi(argv[2]));
    const bool run_bench = (argc < 4) || (std::atoi(argv[3]) == 0);

    std::ifstream in(wl_path, std::ios::binary);
    if (!in) {
        std::cerr << "Failed opening workload: " << wl_path << "\n";
        return 3;
    }

    int32_t num_kv_heads = 0, gqa_rep = 0, max_ctx = 0, sink_tokens = 0, recency_tail = 0;
    float tau = 0.0f;
    if (!read_exact(in, &num_kv_heads, 1) || !read_exact(in, &gqa_rep, 1) ||
        !read_exact(in, &max_ctx, 1) || !read_exact(in, &sink_tokens, 1) ||
        !read_exact(in, &recency_tail, 1) || !read_exact(in, &tau, 1)) {
        std::cerr << "Failed reading workload header\n";
        return 4;
    }

    std::vector<double> D_rope(static_cast<std::size_t>(num_kv_heads) * kCertHeadDim * kDirs24);
    std::vector<uint8_t> lithe_pairs(static_cast<std::size_t>(num_kv_heads) * kPairs12);
    std::vector<float> mu_k_pre(static_cast<std::size_t>(num_kv_heads) * kCertHeadDim);
    std::vector<uint8_t> perm_pairs(static_cast<std::size_t>(num_kv_heads) * kHalfDim);
    std::vector<float> rope_cos(static_cast<std::size_t>(max_ctx) * kHalfDim);
    std::vector<float> rope_sin(static_cast<std::size_t>(max_ctx) * kHalfDim);
    std::vector<float> k_all(static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(max_ctx) * kCertHeadDim);
    std::vector<float> v_all(static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(max_ctx) * kCertHeadDim);
    std::vector<float> q_step_512(static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
    std::vector<float> q_step_2048(static_cast<std::size_t>(num_kv_heads) * static_cast<std::size_t>(gqa_rep) * kCertHeadDim);

    if (!read_exact(in, D_rope.data(), D_rope.size()) ||
        !read_exact(in, lithe_pairs.data(), lithe_pairs.size()) ||
        !read_exact(in, mu_k_pre.data(), mu_k_pre.size()) ||
        !read_exact(in, perm_pairs.data(), perm_pairs.size()) ||
        !read_exact(in, rope_cos.data(), rope_cos.size()) ||
        !read_exact(in, rope_sin.data(), rope_sin.size()) ||
        !read_exact(in, k_all.data(), k_all.size()) ||
        !read_exact(in, v_all.data(), v_all.size()) ||
        !read_exact(in, q_step_512.data(), q_step_512.size()) ||
        !read_exact(in, q_step_2048.data(), q_step_2048.size())) {
        std::cerr << "Failed reading workload arrays\n";
        return 5;
    }

    std::vector<float> k_hat_all(k_all.size(), 0.0f);
    for (int kh = 0; kh < num_kv_heads; ++kh) {
        const float* mu_h = mu_k_pre.data() + static_cast<std::size_t>(kh) * kCertHeadDim;
        const uint8_t* perm_h = perm_pairs.data() + static_cast<std::size_t>(kh) * kHalfDim;
        for (int pos = 0; pos < max_ctx; ++pos) {
            const std::size_t off =
                (static_cast<std::size_t>(kh) * static_cast<std::size_t>(max_ctx) +
                 static_cast<std::size_t>(pos)) * kCertHeadDim;
            quantize_ezlattice2_k_31b(
                k_all.data() + off,
                mu_h,
                perm_h,
                rope_cos.data() + static_cast<std::size_t>(pos) * kHalfDim,
                rope_sin.data() + static_cast<std::size_t>(pos) * kHalfDim,
                k_hat_all.data() + off
            );
        }
    }

    const Crc32W74Report crc_rep = run_crc32_w74_tests(run_bench);
    const GqaCertPreqReport gqa_rep_test = run_gqa_cert_and_preq_tests(D_rope, lithe_pairs);
    const ExpF32Report exp_rep = run_exp_f32x16_tests();
    const MixedCorruptIsolationReport iso_rep = run_mixed_corrupt_isolation_test(
        D_rope, k_all, k_hat_all, v_all, q_step_512, max_ctx
    );
    const ZipBackW74Report zb_rep = run_zipback_w74_bench(k_all, k_hat_all, run_bench);

    const LiveRegimeReport m_rope_512 = run_live_abba_regime(
        num_kv_heads, gqa_rep, 512, sink_tokens, recency_tail, tau, false, bench_iters, run_bench,
        D_rope, lithe_pairs, k_all, k_hat_all, v_all, q_step_512, max_ctx
    );
    const LiveRegimeReport m_rope_2048 = run_live_abba_regime(
        num_kv_heads, gqa_rep, max_ctx, sink_tokens, recency_tail, tau, false, std::max(8, bench_iters / 2), run_bench,
        D_rope, lithe_pairs, k_all, k_hat_all, v_all, q_step_2048, max_ctx
    );
    const LiveRegimeReport m_lithe_512 = run_live_abba_regime(
        num_kv_heads, gqa_rep, 512, sink_tokens, recency_tail, tau, true, bench_iters, run_bench,
        D_rope, lithe_pairs, k_all, k_hat_all, v_all, q_step_512, max_ctx
    );

    std::cout << std::fixed << std::setprecision(8)
              << "{"
              << "\"avx512f_enabled\":" << (SPHERELUT_KVCERT_HAS_AVX512 ? "true" : "false") << ","
              << "\"avx512bw_enabled\":" << (SPHERELUT_KVCERT_HAS_AVX512BW ? "true" : "false") << ","
              << "\"pclmul_enabled\":" << (SPHERELUT_ZBL_HAS_PCLMUL ? "true" : "false") << ","
              << "\"crc32\":{"
              << "\"pclmul_enabled\":" << (crc_rep.pclmul_enabled ? "true" : "false") << ","
              << "\"standard_123456789_ok\":" << (crc_rep.standard_123456789_ok ? "true" : "false") << ","
              << "\"standard_123456789_hex\":\"" << std::hex << std::uppercase << crc_rep.standard_123456789_val << std::dec << "\","
              << "\"empty_null_ok\":" << (crc_rep.empty_null_ok ? "true" : "false") << ","
              << "\"total_cases\":" << crc_rep.total_cases << ","
              << "\"mismatches\":" << crc_rep.mismatches << ","
              << "\"ref_ns_per_240b\":" << crc_rep.ref_ns_per_240b << ","
              << "\"slice8_ns_per_240b\":" << crc_rep.slice8_ns_per_240b << ","
              << "\"pclmul_ns_per_240b\":" << crc_rep.pclmul_ns_per_240b << ","
              << "\"speedup_vs_slice8\":" << crc_rep.speedup_vs_slice8 << ","
              << "\"speedup_vs_ref\":" << crc_rep.speedup_vs_ref << ","
              << "\"slice8_ns_per_4096b\":" << crc_rep.slice8_ns_per_4096b << ","
              << "\"pclmul_ns_per_4096b\":" << crc_rep.pclmul_ns_per_4096b << ","
              << "\"speedup_4096b_vs_slice8\":" << crc_rep.speedup_4096b_vs_slice8
              << "},\"gqa_cert_preq\":{"
              << "\"cert_shapes_tested\":" << gqa_rep_test.cert_shapes_tested << ","
              << "\"cert_pairs_checked\":" << gqa_rep_test.cert_pairs_checked << ","
              << "\"cert_max_abs_diff\":" << gqa_rep_test.cert_max_abs_diff << ","
              << "\"cert_bit_mismatches\":" << gqa_rep_test.cert_bit_mismatches << ","
              << "\"cert_skip_mismatches\":" << gqa_rep_test.cert_skip_mismatches << ","
              << "\"sentinel_nan_inf_tau0_ok\":" << (gqa_rep_test.sentinel_nan_inf_tau0_ok ? "true" : "false") << ","
              << "\"preq_shapes_tested\":" << gqa_rep_test.preq_shapes_tested << ","
              << "\"preq_max_diff_fp16\":" << gqa_rep_test.preq_max_diff_fp16 << ","
              << "\"preq_max_diff_bf16\":" << gqa_rep_test.preq_max_diff_bf16 << ","
              << "\"preq_max_diff_indexed\":" << gqa_rep_test.preq_max_diff_indexed << ","
              << "\"preq_bit_mismatches\":" << gqa_rep_test.preq_bit_mismatches
              << "},\"exp_f32x16\":{"
              << "\"avx512_exp_tested\":" << (exp_rep.avx512_exp_tested ? "true" : "false") << ","
              << "\"total_inputs\":" << exp_rep.total_inputs << ","
              << "\"max_ulp\":" << exp_rep.max_ulp << ","
              << "\"ulp_ge_2_count\":" << exp_rep.ulp_ge_2_count << ","
              << "\"ulp_eq_1_count\":" << exp_rep.ulp_eq_1_count << ","
              << "\"edge_cases_ok\":" << (exp_rep.edge_cases_ok ? "true" : "false")
              << "},\"mixed_corrupt_isolation\":{"
              << "\"found_mixed_slot\":" << (iso_rep.found_mixed_slot ? "true" : "false") << ","
              << "\"mixed_pos\":" << iso_rep.mixed_pos << ","
              << "\"all_ok_false\":" << (iso_rep.all_ok_false ? "true" : "false") << ","
              << "\"corrupt_rejected\":" << iso_rep.corrupt_rejected << ","
              << "\"head0_skip_valid_certified\":" << (iso_rep.head0_skip_valid_certified ? "true" : "false") << ","
              << "\"head0_matches_solo_exact\":" << (iso_rep.head0_matches_solo_exact ? "true" : "false") << ","
              << "\"head1_fb_masked_neginf\":" << (iso_rep.head1_fb_masked_neginf ? "true" : "false") << ","
              << "\"outputs_all_finite\":" << (iso_rep.outputs_all_finite ? "true" : "false") << ","
              << "\"head0_logit_err\":" << iso_rep.head0_logit_err
              << "},\"zipback\":{"
              << "\"ref_decode_ns\":" << zb_rep.ref_decode_ns << ","
              << "\"w74_decode_ns\":" << zb_rep.w74_decode_ns << ","
              << "\"decode_speedup_vs_ref\":" << zb_rep.decode_speedup_vs_ref << ","
              << "\"real_keys_mismatches\":" << zb_rep.real_keys_mismatches
              << "},\"regimes\":{"
              << "\"rope_ctx512\":";
    print_live_regime_json(m_rope_512);
    std::cout << ",\"rope_ctx2048\":";
    print_live_regime_json(m_rope_2048);
    std::cout << ",\"lithe_ctx512\":";
    print_live_regime_json(m_lithe_512);
    std::cout << "}}\n";
    return 0;
}
"""


def _compile_w74_variant(build_dir: Path, *, mode: str) -> tuple[Path, str, int]:
    """Compile the W74 harness in either 'avx512_pclmul', 'scalar_default', or 'scalar_forced' mode."""
    src = build_dir / "w74_pclmul_gqa_harness.cpp"
    if not src.exists():
        src.write_text(CPP_W74_HARNESS.lstrip("\n"), encoding="utf-8", newline="\n")
    exe = build_dir / (f"w74_{mode}.exe" if os.name == "nt" else f"w74_{mode}")

    vcvars = _discover_vcvars64() if os.name == "nt" else None
    if vcvars is not None:
        obj_dir = build_dir / f"obj_{mode}"
        obj_dir.mkdir(parents=True, exist_ok=True)
        bat = build_dir / f"build_{mode}.bat"
        if mode == "avx512_pclmul":
            extra_flags = "/arch:AVX512"
            tag = "msvc_cl_avx512_pclmul_w4_wx"
        elif mode == "scalar_default":
            extra_flags = ""
            tag = "msvc_cl_scalar_w4_wx"
        elif mode == "scalar_forced":
            extra_flags = "/arch:AVX512 /DSPHERELUT_ZBL_FORCE_SCALAR"
            tag = "msvc_cl_force_scalar_w4_wx"
        else:
            raise ValueError(f"Unknown mode: {mode}")

        bat.write_text(
            "@echo off\n"
            f'call "{vcvars}" >nul || exit /b 1\n'
            f'cl /nologo /O2 {extra_flags} /std:c++20 /EHsc /W4 /WX '
            f'/I"{RUNTIME_DIR}" /Fo"{obj_dir}\\\\" /Fe"{exe}" "{src}"\n',
            encoding="utf-8",
            newline="\r\n",
        )
        proc = subprocess.run(
            ["cmd.exe", "/c", str(bat)],
            capture_output=True,
            text=True,
            env=_safe_env(),
            check=False,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        warn_count = len(re.findall(r"\bwarning\s+C\d+:", combined, flags=re.IGNORECASE))
        assert proc.returncode == 0, f"MSVC {mode} /W4 /WX compile failed:\n{combined}"
        assert warn_count == 0, f"Unexpected MSVC {mode} /W4 warnings ({warn_count}):\n{combined}"
        assert exe.is_file()
        return exe, tag, warn_count

    for compiler in ("clang++", "g++"):
        comp_path = shutil.which(compiler)
        if comp_path is not None:
            if mode == "avx512_pclmul":
                flags = ["-mavx512f", "-mavx512bw", "-mf16c", "-mpclmul"]
            elif mode == "scalar_default":
                flags = []
            else:
                flags = ["-DSPHERELUT_ZBL_FORCE_SCALAR"]
            proc = subprocess.run(
                [
                    comp_path,
                    "-O3",
                    "-std=c++20",
                    *flags,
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
            assert proc.returncode == 0, f"{compiler} {mode} compile failed:\n{combined}"
            assert exe.is_file()
            return exe, f"{compiler}_{mode}_werror", 0

    raise RuntimeError("No C++20 compiler found")


def _verify_decode_object_compile(build_dir: Path) -> tuple[str, int]:
    decode_cpp = RUNTIME_DIR / "spherelut_avx512_decode.cpp"
    vcvars = _discover_vcvars64() if os.name == "nt" else None
    if vcvars is not None:
        obj_path = build_dir / "spherelut_avx512_decode.obj"
        bat = build_dir / "compile_decode_obj.bat"
        bat.write_text(
            "@echo off\n"
            f'call "{vcvars}" >nul || exit /b 1\n'
            f'cl /nologo /c /O2 /arch:AVX512 /std:c++20 /EHsc /W3 /WX '
            f'/I"{RUNTIME_DIR}" /Fo"{obj_path}" "{decode_cpp}"\n',
            encoding="utf-8",
            newline="\r\n",
        )
        proc = subprocess.run(
            ["cmd.exe", "/c", str(bat)],
            capture_output=True,
            text=True,
            env=_safe_env(),
            check=False,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        warn_count = len(re.findall(r"\bwarning\s+C\d+:", combined, flags=re.IGNORECASE))
        assert proc.returncode == 0, f"MSVC /c /W3 /WX decode obj compile failed:\n{combined}"
        assert warn_count == 0, f"Unexpected decode obj warnings ({warn_count}):\n{combined}"
        assert obj_path.is_file()
        return "msvc_cl_c_avx512_w3_wx", warn_count

    for compiler in ("clang++", "g++"):
        comp_path = shutil.which(compiler)
        if comp_path is not None:
            obj_path = build_dir / "spherelut_avx512_decode.o"
            proc = subprocess.run(
                [
                    comp_path,
                    "-c",
                    "-O3",
                    "-std=c++20",
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512vl",
                    "-mf16c",
                    "-mpclmul",
                    "-Wall",
                    "-Werror",
                    f"-I{RUNTIME_DIR}",
                    str(decode_cpp),
                    "-o",
                    str(obj_path),
                ],
                capture_output=True,
                text=True,
                env=_safe_env(),
                check=False,
            )
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            assert proc.returncode == 0, f"{compiler} decode obj compile failed:\n{combined}"
            assert obj_path.is_file()
            return f"{compiler}_c_avx512_werror", 0

    raise RuntimeError("No C++20 compiler found")


@pytest.fixture(scope="module")
def w74_build_artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    build_dir = tmp_path_factory.mktemp("w74_pclmul_gqa_build")
    avx_exe, avx_tag, avx_warns = _compile_w74_variant(build_dir, mode="avx512_pclmul")
    sca_exe, sca_tag, sca_warns = _compile_w74_variant(build_dir, mode="scalar_default")
    frc_exe, frc_tag, frc_warns = _compile_w74_variant(build_dir, mode="scalar_forced")
    dec_tag, dec_warns = _verify_decode_object_compile(build_dir)
    return {
        "avx_exe": avx_exe,
        "avx_compiler": avx_tag,
        "avx_warnings": avx_warns,
        "scalar_exe": sca_exe,
        "scalar_compiler": sca_tag,
        "scalar_warnings": sca_warns,
        "force_scalar_exe": frc_exe,
        "force_scalar_compiler": frc_tag,
        "force_scalar_warnings": frc_warns,
        "decode_compiler": dec_tag,
        "decode_warnings": dec_warns,
    }


def test_w74_lf_hygiene_and_dual_compile_zero_warnings(w74_build_artifacts: dict[str, Any]) -> None:
    """Verify 100% LF hygiene and 0 warnings under AVX-512+PCLMUL, pure scalar, force-scalar, & decode obj."""
    for path in (
        RUNTIME_DIR / "ezkv_zipback_lithe_v24.hpp",
        RUNTIME_DIR / "spherelut_avx512_kv_cert.hpp",
        Path(__file__).resolve(),
    ):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"{path.name} must be 100% LF (0 CR bytes)"

    assert w74_build_artifacts["avx_warnings"] == 0
    assert w74_build_artifacts["scalar_warnings"] == 0
    assert w74_build_artifacts["force_scalar_warnings"] == 0
    assert w74_build_artifacts["decode_warnings"] == 0


def test_w74_pclmul_gqa_softmax_parity_isolation_and_abba_receipt(
    w74_build_artifacts: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify PCLMULQDQ CRC32, GQA KeyWi24, PreQ dot, exp_f32x16, mixed-key isolation, scalar parity, & ABBA perf."""
    wl = _build_qwen25_gqa_workload(
        seed=20261230, num_kv_heads=H_KV, gqa_rep=GQA_REP, max_ctx=2048, shift_mix=0.10
    )
    wl_bin = tmp_path / "w74_qwen25_gqa_ctx2048.bin"
    _write_gqa_workload_bin(wl_bin, wl, tau=PRIMARY_TAU)

    # 1. Execute AVX-512BW + PCLMULQDQ full verification & ABBA benchmark
    proc_avx = subprocess.run(
        [str(w74_build_artifacts["avx_exe"]), str(wl_bin), "32", "0"],
        capture_output=True,
        text=True,
        env=_safe_env(),
        check=False,
    )
    assert proc_avx.returncode == 0, f"W74 AVX-512 harness failed:\n{proc_avx.stdout}\n{proc_avx.stderr}"
    res: dict[str, Any] = json.loads(proc_avx.stdout.strip())

    # 2. Execute pure scalar build (correctness-only, skip_bench=1) to verify scalar parity!
    proc_sca = subprocess.run(
        [str(w74_build_artifacts["scalar_exe"]), str(wl_bin), "4", "1"],
        capture_output=True,
        text=True,
        env=_safe_env(),
        check=False,
    )
    assert proc_sca.returncode == 0, f"W74 scalar harness failed:\n{proc_sca.stdout}\n{proc_sca.stderr}"
    res_sca: dict[str, Any] = json.loads(proc_sca.stdout.strip())
    assert res_sca["avx512f_enabled"] is False
    assert res_sca["pclmul_enabled"] is False
    assert res_sca["crc32"]["mismatches"] == 0
    assert res_sca["gqa_cert_preq"]["cert_bit_mismatches"] == 0
    assert res_sca["gqa_cert_preq"]["preq_bit_mismatches"] == 0
    assert res_sca["exp_f32x16"]["edge_cases_ok"] is True
    assert res_sca["mixed_corrupt_isolation"]["all_ok_false"] is True
    assert res_sca["mixed_corrupt_isolation"]["head0_skip_valid_certified"] is True
    assert res_sca["mixed_corrupt_isolation"]["head1_fb_masked_neginf"] is True
    assert res_sca["regimes"]["rope_ctx512"]["logit_violations"] == 0
    assert res_sca["regimes"]["rope_ctx2048"]["logit_violations"] == 0
    assert res_sca["regimes"]["lithe_ctx512"]["logit_violations"] == 0

    # 3. Validate AVX-512BW + PCLMULQDQ flags
    assert res["avx512f_enabled"] is True
    assert res["avx512bw_enabled"] is True
    assert res["pclmul_enabled"] is True

    # 4. Hardware PCLMULQDQ CRC32 parity (>= 2,500 cases) & speedup
    crc = res["crc32"]
    assert crc["pclmul_enabled"] is True
    assert crc["standard_123456789_ok"] is True
    assert crc["standard_123456789_hex"] == "CBF43926"
    assert crc["empty_null_ok"] is True
    assert crc["total_cases"] >= 2500
    assert crc["mismatches"] == 0
    assert crc["speedup_vs_slice8"] >= 2.0, f"Expected PCLMUL vs slice8 >= 2.0x on 240B, got {crc['speedup_vs_slice8']:.2f}x"
    assert crc["speedup_vs_ref"] >= 40.0, f"Expected PCLMUL vs ref >= 40x on 240B, got {crc['speedup_vs_ref']:.2f}x"

    # 5. GQA-shared certify_gqa_batch24_avx512 & pre-converted q_f64 dot exact 0.0 parity
    gqa = res["gqa_cert_preq"]
    assert gqa["cert_shapes_tested"] == 6
    assert gqa["cert_max_abs_diff"] == 0.0
    assert gqa["cert_bit_mismatches"] == 0
    assert gqa["cert_skip_mismatches"] == 0
    assert gqa["sentinel_nan_inf_tau0_ok"] is True
    assert gqa["preq_shapes_tested"] == 7
    assert gqa["preq_max_diff_fp16"] == 0.0
    assert gqa["preq_max_diff_bf16"] == 0.0
    assert gqa["preq_max_diff_indexed"] == 0.0
    assert gqa["preq_bit_mismatches"] == 0

    # 6. exp_f32x16_avx512 < 2 ULP across 10^6 inputs + exact edge cases
    exp = res["exp_f32x16"]
    assert exp["avx512_exp_tested"] is True
    assert exp["total_inputs"] == 1000000
    assert exp["max_ulp"] < 2, f"Expected exp_f32x16 max_ulp < 2, got {exp['max_ulp']}"
    assert exp["ulp_ge_2_count"] == 0
    assert exp["edge_cases_ok"] is True

    # 7. Mixed-key corrupt-frame isolation
    iso = res["mixed_corrupt_isolation"]
    assert iso["found_mixed_slot"] is True
    assert iso["all_ok_false"] is True
    assert iso["corrupt_rejected"] == 1
    assert iso["head0_skip_valid_certified"] is True
    assert iso["head0_matches_solo_exact"] is True
    assert iso["head1_fb_masked_neginf"] is True
    assert iso["outputs_all_finite"] is True

    # 8. ZipBack decode parity & speedup
    zb = res["zipback"]
    assert zb["real_keys_mismatches"] == 0
    assert zb["decode_speedup_vs_ref"] >= 25.0

    # 9. Live certified KV attention soundness, zero-read, blocked-softmax accuracy, & latency
    regimes = res["regimes"]
    r512 = regimes["rope_ctx512"]
    r2048 = regimes["rope_ctx2048"]
    l512 = regimes["lithe_ctx512"]

    assert r512["total_pairs"] + r2048["total_pairs"] == 71680
    assert r512["logit_violations"] + r2048["logit_violations"] == 0
    assert l512["total_pairs"] == 14336
    assert l512["logit_violations"] == 0
    assert l512["dense_basis_bytes"] == 0

    for name, rm in (("rope_ctx512", r512), ("rope_ctx2048", r2048), ("lithe_ctx512", l512)):
        assert rm["max_logit_err"] <= PRIMARY_TAU, f"{name} exceeded tau"
        assert rm["tau0_body_skips"] == 0
        assert rm["tau0_max_logit_err"] == 0.0
        assert rm["tau0_max_attn_err"] < 1e-6
        assert rm["blocked_exact_body_skips"] == 0
        assert rm["blocked_exact_max_logit_err"] == 0.0
        assert rm["blocked_exact_max_attn_err"] < 1e-6, (
            f"{name} blocked softmax exact-logit attn err too high: {rm['blocked_exact_max_attn_err']}"
        )
        assert rm["fallback_corrupt_rejected"] == 0
        assert rm["fully_skipped_zero_read_verified"] is True

    assert 52.0 <= r512["bytes_saved_pct"] <= 53.5
    assert 40.0 <= r2048["bytes_saved_pct"] <= 41.0

    # Must beat W73 baseline cleanly on all 3 live regimes!
    assert r512["fused_us_per_step"] < W73_BASELINE_ROPE_CTX512_US
    assert r2048["fused_us_per_step"] < W73_BASELINE_ROPE_CTX2048_US
    assert l512["fused_us_per_step"] < W73_BASELINE_LITHE_CTX512_US

    # 10. Emit 100%-LF receipt out/w74_pclmul_gqa_perf_receipt.json
    receipt = {
        "schema_version": "w74.pclmul_gqa_softmax_perf.v1",
        "arxiv_references": ["arXiv:2612.31856", "arXiv:2612.34404", "arXiv:2612.36193"],
        "device": "cpu_0B_gpu",
        "gqa_geometry": {
            "model_family": "Qwen2.5-7B-like",
            "num_q_heads": H_Q,
            "num_kv_heads": H_KV,
            "gqa_rep": GQA_REP,
            "head_dim": HEAD_DIM,
            "sink_tokens": SINK_TOKENS,
            "recency_tail": RECENCY_TAIL,
            "primary_tau": PRIMARY_TAU,
        },
        "build": {
            "avx512_pclmul_compiler": w74_build_artifacts["avx_compiler"],
            "avx512_pclmul_warnings": w74_build_artifacts["avx_warnings"],
            "scalar_compiler": w74_build_artifacts["scalar_compiler"],
            "scalar_warnings": w74_build_artifacts["scalar_warnings"],
            "force_scalar_compiler": w74_build_artifacts["force_scalar_compiler"],
            "force_scalar_warnings": w74_build_artifacts["force_scalar_warnings"],
            "decode_obj_compiler": w74_build_artifacts["decode_compiler"],
            "decode_obj_warnings": w74_build_artifacts["decode_warnings"],
            "avx512f_enabled": bool(res["avx512f_enabled"]),
            "avx512bw_enabled": bool(res["avx512bw_enabled"]),
            "pclmul_enabled": bool(res["pclmul_enabled"]),
            "scalar_build_parity_verified": True,
        },
        "crc32": {
            **crc,
            "w73_slice8_baseline_ns_per_240b": W73_BASELINE_CRC32_240B_NS,
        },
        "gqa_cert_preq": gqa,
        "exp_f32x16": exp,
        "mixed_corrupt_isolation": iso,
        "zipback_abba": {
            **zb,
            "w73_baseline_decode_ns": W73_BASELINE_ZIPBACK_DECODE_NS,
            "speedup_vs_w73": W73_BASELINE_ZIPBACK_DECODE_NS / zb["w74_decode_ns"],
        },
        "live_attention_abba": {
            "total_rope_pairs": int(r512["total_pairs"] + r2048["total_pairs"]),
            "total_rope_logit_violations": int(r512["logit_violations"] + r2048["logit_violations"]),
            "rope_ctx512": {
                **r512,
                "w72_baseline_fused_us": W72_BASELINE_ROPE_CTX512_US,
                "w73_baseline_fused_us": W73_BASELINE_ROPE_CTX512_US,
                "speedup_vs_w72": W72_BASELINE_ROPE_CTX512_US / r512["fused_us_per_step"],
                "speedup_vs_w73": W73_BASELINE_ROPE_CTX512_US / r512["fused_us_per_step"],
                "ratio_vs_fp16": r512["fused_us_per_step"] / r512["fp16_us_per_step"],
            },
            "rope_ctx2048": {
                **r2048,
                "w72_baseline_fused_us": W72_BASELINE_ROPE_CTX2048_US,
                "w73_baseline_fused_us": W73_BASELINE_ROPE_CTX2048_US,
                "speedup_vs_w72": W72_BASELINE_ROPE_CTX2048_US / r2048["fused_us_per_step"],
                "speedup_vs_w73": W73_BASELINE_ROPE_CTX2048_US / r2048["fused_us_per_step"],
                "ratio_vs_fp16": r2048["fused_us_per_step"] / r2048["fp16_us_per_step"],
            },
            "lithe_ctx512": {
                **l512,
                "w72_baseline_fused_us": W72_BASELINE_LITHE_CTX512_US,
                "w73_baseline_fused_us": W73_BASELINE_LITHE_CTX512_US,
                "speedup_vs_w72": W72_BASELINE_LITHE_CTX512_US / l512["fused_us_per_step"],
                "speedup_vs_w73": W73_BASELINE_LITHE_CTX512_US / l512["fused_us_per_step"],
                "ratio_vs_fp16": l512["fused_us_per_step"] / l512["fp16_us_per_step"],
            },
        },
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
    assert b"\r" not in target_receipt.read_bytes()
