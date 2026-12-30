"""Track 73-S: SphereLUT v2.4 Slicing-by-8 CRC32, AVX-512BW ZipBack & Fused GQA Dot Perf Suite.

Verifies Wave 73 optimizations across `runtime/ezkv_zipback_lithe_v24.hpp` and
`runtime/spherelut_avx512_kv_cert.hpp` strictly on CPU (0 B GPU, 100% LF, 0 warnings):

  1. Clean MSVC `/O2 /arch:AVX512 /std:c++20 /EHsc /W4 /WX` build (`0` warnings) of the
     Wave 73 test/bench harness, PLUS clean MSVC `/c /O2 /arch:AVX512 /std:c++20 /EHsc /W3 /WX`
     object compile (`0` warnings) of `runtime/spherelut_avx512_decode.cpp`.
  2. Exhaustive IEEE-802.3 CRC32 bit-parity (`zipback_crc32_update` vs
     `detail::zipback_crc32_update_ref`) across all lengths `0..264`, alignment offsets `0..7`,
     multi-chunk streaming splits, and `"123456789" == 0xCBF43926u`.
  3. ZipBack encode/decode AVX-512BW vs scalar bit-parity across all 65,536 `uint16_t` values,
     all 4 plane modes (raw / bitmap / zero-run / nibble), real EZ-Lattice2-64B keys, plus
     1-bit flip / truncation / trailing-garbage / non-canonical rejection with output zeroing.
  4. `detail::all_q16_finite_128` AVX-512BW vs scalar parity across all 65,536 `uint16_t` values
     and boundary lanes for FP16 & BF16.
  5. `detail::dot128_gqa_q16_f64` vs per-head `detail::dot128_f32_q16_f64` (`0.0` exact max diff
     across `n_q_per_kv in {1, 7, 16, 20, 33}` for both FP16 & BF16, contiguous and masked).
  6. Paired ABBA benchmark comparing naive bit-by-bit reference vs Wave 73 ZipBack decode
     (`>= 8x` target) and live `rope_ctx512` / `rope_ctx2048` / `lithe_ctx512` certified KV
     attention latency (`>= 5x` target vs W72 baselines `4,933.61 us` / `25,425.35 us` /
     `6,717.56 us`), verifying `0/71,680` RoPE + `0/14,336` LITHE logit violations, exact `0.0`
     `tau = 0.0` recovery error, `40.2%–52.6%` DRAM saved, and zero ZipBack reads on fully-skipped
     slots.
  7. Emits 100%-LF `out/w73_zipback_gqa_perf_receipt.json`.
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
RECEIPT_PATH = REPO_ROOT / "out" / "w73_zipback_gqa_perf_receipt.json"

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

# Recorded Wave 72 baseline latencies from out/w72_live_avx512_kv_attention_receipt.json
W72_BASELINE_ROPE_CTX512_US = 4933.61
W72_BASELINE_ROPE_CTX2048_US = 25425.345
W72_BASELINE_LITHE_CTX512_US = 6717.5575
W71_BASELINE_ZIPBACK_DECODE_NS = 2480.2265625


CPP_W73_HARNESS = r"""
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

// Exact EZ-Lattice2-64B K-path quantizer matching Wave 72 workload generator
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
// 1. Exhaustive Slicing-by-8 CRC32 Parity & ABBA Microbench
// ---------------------------------------------------------------------------

struct Crc32TestReport {
    bool standard_123456789_ok = false;
    uint32_t standard_123456789_val = 0;
    std::size_t table_bytes = 0;
    int len_align_cases = 0;
    int len_align_mismatches = 0;
    int multichunk_cases = 0;
    int multichunk_mismatches = 0;
    bool empty_null_ok = false;
    double ref_ns_per_240b = 0.0;
    double slice8_ns_per_240b = 0.0;
    double speedup = 0.0;
};

Crc32TestReport run_crc32_tests() {
    Crc32TestReport rep{};
    rep.table_bytes = sizeof(spherelut::zipback_lithe::detail::kCrc32Slice8);

    const uint8_t std_vec[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    const uint32_t c_fast = zipback_crc32(std_vec, 9u);
    const uint32_t c_ref = spherelut::zipback_lithe::detail::zipback_crc32_update_ref(0u, std_vec, 9u);
    rep.standard_123456789_val = c_fast;
    rep.standard_123456789_ok = (c_fast == 0xCBF43926u) && (c_ref == 0xCBF43926u);

    rep.empty_null_ok =
        (zipback_crc32_update(0x12345678u, nullptr, 0u) == 0x12345678u) &&
        (zipback_crc32_update(0x12345678u, std_vec, 0u) == 0x12345678u) &&
        (spherelut::zipback_lithe::detail::zipback_crc32_update_ref(0x12345678u, nullptr, 0u) == 0x12345678u);

    alignas(64) uint8_t buf[300];
    uint64_t rng = 0x202612270073ULL;
    for (std::size_t i = 0; i < sizeof(buf); ++i) {
        buf[i] = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
    }

    // All lengths 0..264 x all alignment offsets 0..7
    for (std::size_t off = 0; off < 8u; ++off) {
        for (std::size_t len = 0; len <= 264u; ++len) {
            const uint32_t seed = (len & 1u) ? static_cast<uint32_t>(splitmix64(rng)) : 0u;
            const uint32_t a = zipback_crc32_update(seed, buf + off, len);
            const uint32_t b = spherelut::zipback_lithe::detail::zipback_crc32_update_ref(seed, buf + off, len);
            ++rep.len_align_cases;
            if (a != b) ++rep.len_align_mismatches;
        }
    }

    // Multi-chunk streaming parity across 2-chunk, 3-chunk, and 4-chunk splits (incl. ZipBack 4B+payload pattern)
    const std::size_t chunk_lens[] = {0u, 1u, 3u, 4u, 7u, 8u, 9u, 15u, 16u, 31u, 64u, 127u, 240u, 256u, 264u};
    for (std::size_t total : chunk_lens) {
        for (std::size_t cut1 = 0; cut1 <= total; cut1 += std::max<std::size_t>(1u, total / 7u)) {
            const uint32_t seed = static_cast<uint32_t>(splitmix64(rng));
            const uint32_t ref_full =
                spherelut::zipback_lithe::detail::zipback_crc32_update_ref(seed, buf + 3, total);
            uint32_t fast_2 = zipback_crc32_update(seed, buf + 3, cut1);
            fast_2 = zipback_crc32_update(fast_2, buf + 3 + cut1, total - cut1);
            ++rep.multichunk_cases;
            if (fast_2 != ref_full) ++rep.multichunk_mismatches;

            const std::size_t cut2 = cut1 + (total - cut1) / 2u;
            uint32_t fast_3 = zipback_crc32_update(seed, buf + 3, cut1);
            fast_3 = zipback_crc32_update(fast_3, buf + 3 + cut1, cut2 - cut1);
            fast_3 = zipback_crc32_update(fast_3, buf + 3 + cut2, total - cut2);
            ++rep.multichunk_cases;
            if (fast_3 != ref_full) ++rep.multichunk_mismatches;
        }
    }

    // Paired ABBA microbenchmark on 240-byte ZipBack-sized payload (median across 5 ABBA rounds)
    constexpr int kRounds = 5;
    constexpr int kIters = 10000;
    volatile uint32_t sink = 0u;
    std::vector<double> ref_samples;
    std::vector<double> fast_samples;
    auto bench_ref = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t acc = 0u;
        for (int it = 0; it < kIters; ++it) {
            acc = spherelut::zipback_lithe::detail::zipback_crc32_update_ref(acc, buf + (it & 7), 240u);
        }
        const auto t1 = std::chrono::steady_clock::now();
        sink ^= acc;
        return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kIters);
    };
    auto bench_fast = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t acc = 0u;
        for (int it = 0; it < kIters; ++it) {
            acc = zipback_crc32_update(acc, buf + (it & 7), 240u);
        }
        const auto t1 = std::chrono::steady_clock::now();
        sink ^= acc;
        return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kIters);
    };
    (void)bench_ref();
    (void)bench_fast();
    for (int r = 0; r < kRounds; ++r) {
        ref_samples.push_back(bench_ref());
        fast_samples.push_back(bench_fast());
        fast_samples.push_back(bench_fast());
        ref_samples.push_back(bench_ref());
    }
    (void)sink;
    rep.ref_ns_per_240b = median_of(ref_samples);
    rep.slice8_ns_per_240b = median_of(fast_samples);
    rep.speedup = (rep.slice8_ns_per_240b > 0.0) ? (rep.ref_ns_per_240b / rep.slice8_ns_per_240b) : 0.0;
    return rep;
}

// ---------------------------------------------------------------------------
// 2. ZipBack AVX-512BW vs Scalar Parity, Integrity Rejection & ABBA Speedup
// ---------------------------------------------------------------------------

struct ZipBackTestReport {
    bool avx512bw_enabled = false;
    bool exhaustive_65536_parity_ok = false;
    bool all_4_modes_exercised = false;
    int mode_counts[4]{};
    bool all_bitflips_rejected_zeroed = false;
    bool all_truncations_rejected_zeroed = false;
    bool trailing_garbage_rejected_zeroed = false;
    bool noncanonical_bitmap_lo_hi_rejected_zeroed = false;
    bool noncanonical_nibble_lo_hi_rejected_zeroed = false;
    bool truncated_bitmap_nibble_rejected_zeroed = false;
    bool oob_zrun_rejected_zeroed = false;
    int real_keys_parity_mismatches = 0;
    double naive_ref_decode_ns = 0.0;
    double w73_fast_decode_ns = 0.0;
    double decode_speedup = 0.0;
    double w73_encode_ns = 0.0;
    double mean_frame_bytes_fp16 = 0.0;
};

bool is_all_zero_u16(const uint16_t a[kHeadDim]) noexcept {
    for (int j = 0; j < kHeadDim; ++j) {
        if (a[j] != 0u) return false;
    }
    return true;
}

void fill_poison_u16(uint16_t a[kHeadDim]) noexcept {
    for (int j = 0; j < kHeadDim; ++j) a[j] = 0xBEEFu;
}

ZipBackTestReport run_zipback_tests(const std::vector<uint16_t>& k_fp16, const std::vector<uint16_t>& kh_fp16, int n_keys) {
    ZipBackTestReport rep{};
    rep.avx512bw_enabled = (SPHERELUT_ZBL_HAS_AVX512BW != 0);

    // 1. Exhaustive 65,536 uint16_t sweep + crafted inputs forcing all 4 plane modes {0,1,2,3}
    bool ex_ok = true;
    uint16_t k_ex[kHeadDim], kh_ex[kHeadDim], dec_fast[kHeadDim], dec_scal[kHeadDim], dec_ref[kHeadDim];
    uint8_t fr_fast[kZipBackMaxFrameBytes], fr_scal[kZipBackMaxFrameBytes];

    for (int blk = 0; blk < 516; ++blk) {
        for (int j = 0; j < kHeadDim; ++j) {
            if (blk < 512) {
                const uint16_t v = static_cast<uint16_t>(blk * kHeadDim + j);
                k_ex[j] = v;
                if ((blk & 3) == 0) kh_ex[j] = v;
                else if ((blk & 3) == 1) kh_ex[j] = static_cast<uint16_t>(v ^ static_cast<uint16_t>(j & 0x1F));
                else kh_ex[j] = static_cast<uint16_t>((v * 40503u) ^ 0xA55Au);
            } else if (blk == 512) {
                // Force mode 0 (raw high-entropy both planes)
                k_ex[j] = static_cast<uint16_t>(0x1337u + static_cast<uint16_t>(j * 257u));
                kh_ex[j] = static_cast<uint16_t>((j * 997u) ^ 0xC3A5u);
            } else if (blk == 513) {
                // Force mode 1 (sparse non-zero bitmap scattered across both 64-bit halves)
                kh_ex[j] = 0x3C00u;
                const bool hit = (j % 7 == 0);
                k_ex[j] = hit ? static_cast<uint16_t>(0x3C00u ^ 0xF3E7u) : 0x3C00u;
            } else if (blk == 514) {
                // Force mode 2 (long zero runs)
                kh_ex[j] = 0x4000u;
                k_ex[j] = (j == 12 || j == 99) ? static_cast<uint16_t>(0x4000u ^ 0xAB12u) : 0x4000u;
            } else {
                // Force mode 3 (small nibbles < 15 with occasional >= 15 escapes in both halves)
                kh_ex[j] = 0x2200u;
                const uint8_t hi = (j == 5 || j == 71 || j == 127) ? 0xE5u : static_cast<uint8_t>((j % 14) + 1);
                const uint8_t lo = (j == 3 || j == 88) ? 0xD2u : static_cast<uint8_t>((j % 13) + 1);
                k_ex[j] = static_cast<uint16_t>(kh_ex[j] ^ ((static_cast<uint16_t>(hi) << 8) | lo));
            }
        }
        std::size_t lf = 0u, ls = 0u;
        const bool ef = zipback_encode_fp16(k_ex, kh_ex, fr_fast, sizeof(fr_fast), lf);
        const bool es = spherelut::zipback_lithe::detail::zipback_encode_fp16_scalar(
            k_ex, kh_ex, fr_scal, sizeof(fr_scal), ls, true
        );
        if (!ef || !es || lf != ls || std::memcmp(fr_fast, fr_scal, lf) != 0) {
            ex_ok = false;
            break;
        }
        const uint8_t hi_mode = fr_fast[2] & 0x03u;
        const uint8_t lo_mode = (fr_fast[2] >> 2) & 0x03u;
        ++rep.mode_counts[hi_mode];
        ++rep.mode_counts[lo_mode];

        fill_poison_u16(dec_fast);
        fill_poison_u16(dec_scal);
        fill_poison_u16(dec_ref);
        const bool df = zipback_decode_fp16(fr_fast, lf, kh_ex, dec_fast);
        const bool ds = spherelut::zipback_lithe::detail::zipback_decode_fp16_scalar(fr_fast, lf, kh_ex, dec_scal, false);
        const bool dr = spherelut::zipback_lithe::detail::zipback_decode_fp16_scalar(fr_fast, lf, kh_ex, dec_ref, true);
        if (!df || !ds || !dr ||
            std::memcmp(dec_fast, k_ex, sizeof(k_ex)) != 0 ||
            std::memcmp(dec_fast, dec_scal, sizeof(k_ex)) != 0 ||
            std::memcmp(dec_fast, dec_ref, sizeof(k_ex)) != 0) {
            ex_ok = false;
            break;
        }
    }
    rep.exhaustive_65536_parity_ok = ex_ok;
    rep.all_4_modes_exercised =
        (rep.mode_counts[0] > 0) && (rep.mode_counts[1] > 0) &&
        (rep.mode_counts[2] > 0) && (rep.mode_counts[3] > 0);

    // 2. Real EZ-Lattice2-64B FP16 keys encode/decode parity + pool for ABBA benchmark
    std::vector<uint8_t> pool(static_cast<std::size_t>(n_keys) * kZipBackMaxFrameBytes);
    std::vector<std::size_t> flens(static_cast<std::size_t>(n_keys));
    std::size_t sum_bytes = 0u;
    for (int s = 0; s < n_keys; ++s) {
        const uint16_t* kf = k_fp16.data() + static_cast<std::size_t>(s) * kHeadDim;
        const uint16_t* khf = kh_fp16.data() + static_cast<std::size_t>(s) * kHeadDim;
        uint8_t* dst = pool.data() + static_cast<std::size_t>(s) * kZipBackMaxFrameBytes;
        std::size_t lf = 0u, ls = 0u;
        const bool ef = zipback_encode_fp16(kf, khf, dst, kZipBackMaxFrameBytes, lf);
        const bool es = spherelut::zipback_lithe::detail::zipback_encode_fp16_scalar(
            kf, khf, fr_scal, sizeof(fr_scal), ls, false
        );
        flens[static_cast<std::size_t>(s)] = lf;
        sum_bytes += lf;
        if (!ef || !es || lf != ls || std::memcmp(dst, fr_scal, lf) != 0) {
            ++rep.real_keys_parity_mismatches;
            continue;
        }
        const bool df = zipback_decode_fp16(dst, lf, khf, dec_fast);
        const bool ds = spherelut::zipback_lithe::detail::zipback_decode_fp16_scalar(dst, lf, khf, dec_scal, false);
        if (!df || !ds || std::memcmp(dec_fast, kf, sizeof(dec_fast)) != 0 ||
            std::memcmp(dec_fast, dec_scal, sizeof(dec_fast)) != 0) {
            ++rep.real_keys_parity_mismatches;
        }
    }
    rep.mean_frame_bytes_fp16 = static_cast<double>(sum_bytes) / static_cast<double>(n_keys);

    // 3. Fail-closed integrity & canonicality checks (must return false AND zero out_k_u16!)
    const uint8_t* f0 = pool.data();
    const std::size_t f0_len = flens[0];
    const uint16_t* kh0 = kh_fp16.data();

    bool bf_ok = (f0_len > 8u);
    for (std::size_t bi = 0; bi < f0_len && bf_ok; ++bi) {
        for (int bit = 0; bit < 8; ++bit) {
            std::vector<uint8_t> bad(f0, f0 + f0_len);
            bad[bi] ^= static_cast<uint8_t>(1u << bit);
            fill_poison_u16(dec_fast);
            if (zipback_decode_fp16(bad.data(), bad.size(), kh0, dec_fast) || !is_all_zero_u16(dec_fast)) {
                bf_ok = false;
                break;
            }
        }
    }
    rep.all_bitflips_rejected_zeroed = bf_ok;

    bool tr_ok = (f0_len > 8u);
    for (std::size_t tl = 0; tl < f0_len; ++tl) {
        fill_poison_u16(dec_fast);
        if (zipback_decode_fp16(f0, tl, kh0, dec_fast) || !is_all_zero_u16(dec_fast)) {
            tr_ok = false;
            break;
        }
    }
    rep.all_truncations_rejected_zeroed = tr_ok;

    {
        std::vector<uint8_t> t1(f0, f0 + f0_len);
        t1.push_back(0x00u);
        fill_poison_u16(dec_fast);
        const bool r1 = !zipback_decode_fp16(t1.data(), t1.size(), kh0, dec_fast) && is_all_zero_u16(dec_fast);

        // Trailing garbage inside payload WITH valid CRC32
        uint8_t inner_trail[8 + 5]{};
        inner_trail[0] = kZipBackMagic0;
        inner_trail[1] = kZipBackMagic1;
        inner_trail[2] = static_cast<uint8_t>(kZipBackProfileFp16Xor | (2u << 2) | 2u);
        inner_trail[3] = static_cast<uint8_t>(5u - 1u);
        inner_trail[8] = 0x00u; inner_trail[9] = 128u;
        inner_trail[10] = 0x00u; inner_trail[11] = 128u;
        inner_trail[12] = 0xAAu;  // trailing garbage byte inside payload!
        uint32_t crc = zipback_crc32_update(0u, inner_trail, 4u);
        crc = zipback_crc32_update(crc, inner_trail + 8, 5u);
        inner_trail[4] = static_cast<uint8_t>(crc & 0xFFu);
        inner_trail[5] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
        inner_trail[6] = static_cast<uint8_t>((crc >> 16) & 0xFFu);
        inner_trail[7] = static_cast<uint8_t>((crc >> 24) & 0xFFu);
        fill_poison_u16(dec_fast);
        const bool r2 = !zipback_decode_fp16(inner_trail, sizeof(inner_trail), kh0, dec_fast) && is_all_zero_u16(dec_fast);
        rep.trailing_garbage_rejected_zeroed = r1 && r2;
    }

    auto stamp_crc = [](uint8_t* frame, std::size_t payload_len) {
        uint32_t crc = zipback_crc32_update(0u, frame, 4u);
        crc = zipback_crc32_update(crc, frame + 8, payload_len);
        frame[4] = static_cast<uint8_t>(crc & 0xFFu);
        frame[5] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
        frame[6] = static_cast<uint8_t>((crc >> 16) & 0xFFu);
        frame[7] = static_cast<uint8_t>((crc >> 24) & 0xFFu);
    };

    // Non-canonical mode 1 bitmap (v == 0 in first 64-bit word AND in second 64-bit word, WITH valid CRC32)
    {
        auto test_bad_bm = [&](int byte_idx, uint8_t bit_mask) {
            uint8_t bad_bm[8 + 17 + 2]{};
            bad_bm[0] = kZipBackMagic0;
            bad_bm[1] = kZipBackMagic1;
            bad_bm[2] = static_cast<uint8_t>(kZipBackProfileFp16Xor | (2u << 2) | 1u);
            bad_bm[3] = static_cast<uint8_t>(19u - 1u);
            bad_bm[8 + byte_idx] = bit_mask;
            bad_bm[8 + 16] = 0x00u;  // illegal zero literal in set bitmap bit
            bad_bm[8 + 17] = 0x00u;
            bad_bm[8 + 18] = 128u;
            stamp_crc(bad_bm, 19u);
            fill_poison_u16(dec_fast);
            return !zipback_decode_fp16(bad_bm, sizeof(bad_bm), kh0, dec_fast) && is_all_zero_u16(dec_fast);
        };
        rep.noncanonical_bitmap_lo_hi_rejected_zeroed = test_bad_bm(0, 0x01u) && test_bad_bm(15, 0x80u);
    }

    // Non-canonical mode 3 nibble (escaped byte < 15 in first 64B half AND second 64B half, WITH valid CRC32)
    {
        auto test_bad_nib = [&](int nib_byte, uint8_t nib_val) {
            uint8_t bad_nb[8 + 65 + 2]{};
            bad_nb[0] = kZipBackMagic0;
            bad_nb[1] = kZipBackMagic1;
            bad_nb[2] = static_cast<uint8_t>(kZipBackProfileFp16Xor | (2u << 2) | 3u);
            bad_nb[3] = static_cast<uint8_t>(67u - 1u);
            bad_nb[8 + nib_byte] = nib_val;
            bad_nb[8 + 64] = 14u;  // illegal escaped value < 15!
            bad_nb[8 + 65] = 0x00u;
            bad_nb[8 + 66] = 128u;
            stamp_crc(bad_nb, 67u);
            fill_poison_u16(dec_fast);
            return !zipback_decode_fp16(bad_nb, sizeof(bad_nb), kh0, dec_fast) && is_all_zero_u16(dec_fast);
        };
        rep.noncanonical_nibble_lo_hi_rejected_zeroed = test_bad_nib(0, 0x0Fu) && test_bad_nib(63, 0xF0u);
    }

    // Truncated mode 1 bitmap (2 bits set, only 1 literal byte) & mode 3 nibble (2 escapes, only 1 byte) WITH valid CRC32
    {
        uint8_t tr_bm[8 + 17]{};
        tr_bm[0] = kZipBackMagic0; tr_bm[1] = kZipBackMagic1;
        tr_bm[2] = static_cast<uint8_t>(kZipBackProfileFp16Xor | (2u << 2) | 1u);
        tr_bm[3] = static_cast<uint8_t>(17u - 1u);
        tr_bm[8 + 0] = 0x03u;  // 2 bits set, only 1 byte follows
        tr_bm[8 + 16] = 0x77u;
        stamp_crc(tr_bm, 17u);
        fill_poison_u16(dec_fast);
        const bool r_bm = !zipback_decode_fp16(tr_bm, sizeof(tr_bm), kh0, dec_fast) && is_all_zero_u16(dec_fast);

        uint8_t tr_nb[8 + 65]{};
        tr_nb[0] = kZipBackMagic0; tr_nb[1] = kZipBackMagic1;
        tr_nb[2] = static_cast<uint8_t>(kZipBackProfileFp16Xor | (2u << 2) | 3u);
        tr_nb[3] = static_cast<uint8_t>(65u - 1u);
        tr_nb[8 + 0] = 0xFFu;  // 2 escapes, only 1 byte follows
        tr_nb[8 + 64] = 0xAAu;
        stamp_crc(tr_nb, 65u);
        fill_poison_u16(dec_fast);
        const bool r_nb = !zipback_decode_fp16(tr_nb, sizeof(tr_nb), kh0, dec_fast) && is_all_zero_u16(dec_fast);
        rep.truncated_bitmap_nibble_rejected_zeroed = r_bm && r_nb;
    }

    // OOB zero-run (run=0 and run=129) WITH valid CRC32
    {
        uint8_t zr1[8 + 4]{kZipBackMagic0, kZipBackMagic1, static_cast<uint8_t>(kZipBackProfileFp16Xor | (2u << 2) | 2u), 3u,
                           0, 0, 0, 0, 0x00u, 129u, 0x00u, 128u};
        stamp_crc(zr1, 4u);
        fill_poison_u16(dec_fast);
        const bool r1 = !zipback_decode_fp16(zr1, sizeof(zr1), kh0, dec_fast) && is_all_zero_u16(dec_fast);

        uint8_t zr2[8 + 4]{kZipBackMagic0, kZipBackMagic1, static_cast<uint8_t>(kZipBackProfileFp16Xor | (2u << 2) | 2u), 3u,
                           0, 0, 0, 0, 0x00u, 0u, 0x00u, 128u};
        stamp_crc(zr2, 4u);
        fill_poison_u16(dec_fast);
        const bool r2 = !zipback_decode_fp16(zr2, sizeof(zr2), kh0, dec_fast) && is_all_zero_u16(dec_fast);
        rep.oob_zrun_rejected_zeroed = r1 && r2;
    }

    // 4. Paired ABBA ZipBack Decode Benchmark: naive bit-by-bit ref vs Wave 73 fast decode
    constexpr int kAbbaRounds = 4;
    constexpr int kDecodeIters = 12;
    volatile uint64_t zb_sink = 0u;

    auto bench_naive = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kDecodeIters; ++it) {
            for (int s = 0; s < n_keys; ++s) {
                (void)spherelut::zipback_lithe::detail::zipback_decode_fp16_scalar(
                    pool.data() + static_cast<std::size_t>(s) * kZipBackMaxFrameBytes,
                    flens[static_cast<std::size_t>(s)],
                    kh_fp16.data() + static_cast<std::size_t>(s) * kHeadDim,
                    dec_ref,
                    true
                );
                zb_sink += dec_ref[0];
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::nano>(t1 - t0).count() /
               (static_cast<double>(kDecodeIters) * static_cast<double>(n_keys));
    };

    auto bench_w73 = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kDecodeIters; ++it) {
            for (int s = 0; s < n_keys; ++s) {
                (void)zipback_decode_fp16(
                    pool.data() + static_cast<std::size_t>(s) * kZipBackMaxFrameBytes,
                    flens[static_cast<std::size_t>(s)],
                    kh_fp16.data() + static_cast<std::size_t>(s) * kHeadDim,
                    dec_fast
                );
                zb_sink += dec_fast[0];
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::nano>(t1 - t0).count() /
               (static_cast<double>(kDecodeIters) * static_cast<double>(n_keys));
    };

    // Warmup
    (void)bench_naive();
    (void)bench_w73();

    std::vector<double> naive_samples;
    std::vector<double> w73_samples;
    for (int r = 0; r < kAbbaRounds; ++r) {
        naive_samples.push_back(bench_naive());
        w73_samples.push_back(bench_w73());
        w73_samples.push_back(bench_w73());
        naive_samples.push_back(bench_naive());
    }
    rep.naive_ref_decode_ns = median_of(naive_samples);
    rep.w73_fast_decode_ns = median_of(w73_samples);
    rep.decode_speedup = (rep.w73_fast_decode_ns > 0.0) ? (rep.naive_ref_decode_ns / rep.w73_fast_decode_ns) : 0.0;

    // Also measure Wave 73 encode ns/key
    const auto te0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kDecodeIters; ++it) {
        for (int s = 0; s < n_keys; ++s) {
            std::size_t out_l = 0u;
            (void)zipback_encode_fp16(
                k_fp16.data() + static_cast<std::size_t>(s) * kHeadDim,
                kh_fp16.data() + static_cast<std::size_t>(s) * kHeadDim,
                fr_fast,
                sizeof(fr_fast),
                out_l
            );
            zb_sink += out_l;
        }
    }
    const auto te1 = std::chrono::steady_clock::now();
    rep.w73_encode_ns = std::chrono::duration<double, std::nano>(te1 - te0).count() /
                        (static_cast<double>(kDecodeIters) * static_cast<double>(n_keys));
    (void)zb_sink;
    return rep;
}

// ---------------------------------------------------------------------------
// 3. `all_q16_finite_128` & `dot128_gqa_q16_f64` Exact Parity Tests
// ---------------------------------------------------------------------------

struct GqaKernelTestReport {
    bool all_q16_finite_fp16_ok = false;
    bool all_q16_finite_bf16_ok = false;
    double max_diff_fp16 = 0.0;
    double max_diff_bf16 = 0.0;
    double max_diff_masked = 0.0;
    int bit_mismatches = 0;
    int shapes_tested = 0;
};

GqaKernelTestReport run_gqa_kernel_tests() {
    GqaKernelTestReport rep{};

    // 1. Exhaustive all 65,536 uint16_t values across all ZMM boundaries for FP16 & BF16
    auto check_finite_profile = [](ZipBackProfile prof) -> bool {
        uint16_t vec[kCertHeadDim]{};
        const int lanes[] = {0, 1, 31, 32, 63, 64, 95, 96, 127};
        for (int lane : lanes) {
            std::memset(vec, 0, sizeof(vec));
            for (uint32_t u = 0; u < 65536u; ++u) {
                vec[lane] = static_cast<uint16_t>(u);
                const bool a = spherelut::kv_cert::detail::all_q16_finite_128(vec, prof);
                const bool b = spherelut::kv_cert::detail::all_q16_finite_128_scalar(vec, prof);
                if (a != b) return false;
            }
        }
        return true;
    };
    rep.all_q16_finite_fp16_ok = check_finite_profile(ZipBackProfile::FP16);
    rep.all_q16_finite_bf16_ok = check_finite_profile(ZipBackProfile::BF16);

    // 2. Exact 0.0 bit-parity for dot128_gqa_q16_f64 across n_q_per_kv in {1, 7, 16, 20, 33}
    uint64_t rng = 0xDEADBEEF0073ULL;
    const int nq_list[] = {1, 7, 16, 20, 33};
    for (int nq : nq_list) {
        ++rep.shapes_tested;
        std::vector<float> q_group(static_cast<std::size_t>(nq) * kCertHeadDim);
        uint16_t k_fp16[kCertHeadDim];
        uint16_t k_bf16[kCertHeadDim];
        for (float& x : q_group) {
            const double u = static_cast<double>(static_cast<int64_t>(splitmix64(rng) & 0xFFFFFu) - 524288) / 65536.0;
            x = static_cast<float>(u);
        }
        for (int j = 0; j < kCertHeadDim; ++j) {
            const float kv = static_cast<float>(
                static_cast<double>(static_cast<int64_t>(splitmix64(rng) & 0xFFFFFu) - 524288) / 65536.0
            );
            k_fp16[j] = float_to_fp16_rne(kv);
            k_bf16[j] = float_to_bf16_rne(kv);
        }

        std::vector<double> dots_gqa_f(static_cast<std::size_t>(nq), -999.0);
        std::vector<double> dots_gqa_b(static_cast<std::size_t>(nq), -999.0);
        spherelut::kv_cert::detail::dot128_gqa_q16_f64(
            q_group.data(), nq, k_fp16, ZipBackProfile::FP16, dots_gqa_f.data()
        );
        spherelut::kv_cert::detail::dot128_gqa_q16_f64(
            q_group.data(), nq, k_bf16, ZipBackProfile::BF16, dots_gqa_b.data()
        );

        std::vector<uint8_t> mask(static_cast<std::size_t>(nq), 0u);
        for (int g = 0; g < nq; ++g) {
            mask[static_cast<std::size_t>(g)] = ((g % 3) != 1) ? 1u : 0u;
        }
        std::vector<double> dots_masked(static_cast<std::size_t>(nq), -777.0);
        spherelut::kv_cert::detail::dot128_gqa_q16_f64(
            q_group.data(), nq, k_fp16, ZipBackProfile::FP16, dots_masked.data(), mask.data()
        );

        for (int g = 0; g < nq; ++g) {
            const float* qg = q_group.data() + static_cast<std::size_t>(g) * kCertHeadDim;
            const double ref_f = spherelut::kv_cert::detail::dot128_f32_q16_f64(qg, k_fp16, ZipBackProfile::FP16);
            const double ref_b = spherelut::kv_cert::detail::dot128_f32_q16_f64(qg, k_bf16, ZipBackProfile::BF16);
            const double df = std::abs(dots_gqa_f[static_cast<std::size_t>(g)] - ref_f);
            const double db = std::abs(dots_gqa_b[static_cast<std::size_t>(g)] - ref_b);
            rep.max_diff_fp16 = std::max(rep.max_diff_fp16, df);
            rep.max_diff_bf16 = std::max(rep.max_diff_bf16, db);
            if (std::bit_cast<uint64_t>(dots_gqa_f[static_cast<std::size_t>(g)]) != std::bit_cast<uint64_t>(ref_f) ||
                std::bit_cast<uint64_t>(dots_gqa_b[static_cast<std::size_t>(g)]) != std::bit_cast<uint64_t>(ref_b)) {
                ++rep.bit_mismatches;
            }
            if (mask[static_cast<std::size_t>(g)] != 0u) {
                const double dm = std::abs(dots_masked[static_cast<std::size_t>(g)] - ref_f);
                rep.max_diff_masked = std::max(rep.max_diff_masked, dm);
                if (std::bit_cast<uint64_t>(dots_masked[static_cast<std::size_t>(g)]) != std::bit_cast<uint64_t>(ref_f)) {
                    ++rep.bit_mismatches;
                }
            } else if (dots_masked[static_cast<std::size_t>(g)] != -777.0) {
                ++rep.bit_mismatches;
            }
        }
    }
    return rep;
}

// ---------------------------------------------------------------------------
// 4. Live Certified KV Attention ABBA Benchmark & Zero-Read Proof
// ---------------------------------------------------------------------------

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
    std::vector<float> logits_fused(static_cast<std::size_t>(gqa_rep) * static_cast<std::size_t>(ctx));
    std::vector<float> logits_ref(static_cast<std::size_t>(gqa_rep) * static_cast<std::size_t>(ctx));
    std::vector<float> logits_tau0(static_cast<std::size_t>(gqa_rep) * static_cast<std::size_t>(ctx));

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
    }

    rm.bytes_saved_pct = (rm.agg_stats.bytes_read_fp16_baseline > 0u)
        ? (100.0 * static_cast<double>(
               static_cast<int64_t>(rm.agg_stats.bytes_read_fp16_baseline) -
               static_cast<int64_t>(rm.agg_stats.bytes_read_fused)
           ) / static_cast<double>(rm.agg_stats.bytes_read_fp16_baseline))
        : 0.0;

    // Paired ABBA latency benchmark (fused vs FP16 reference, short interleaved A-B-B-A bursts
    // so individual samples stay well below OS scheduler quantum; median across 16 paired samples).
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
    std::vector<double> fused_samples;
    std::vector<double> fp16_samples;
    fused_samples.reserve(static_cast<std::size_t>(2 * kAbbaRounds));
    fp16_samples.reserve(static_cast<std::size_t>(2 * kAbbaRounds));
    for (int r = 0; r < kAbbaRounds; ++r) {
        fused_samples.push_back(run_fused_block());
        fp16_samples.push_back(run_fp16_block());
        fp16_samples.push_back(run_fp16_block());
        fused_samples.push_back(run_fused_block());
    }
    (void)bench_sink;
    rm.fused_us_per_step = median_of(fused_samples);
    rm.fp16_us_per_step = median_of(fp16_samples);

    // Proof of ZERO ZipBack reads on fully-skipped slots:
    // Poison every body slot where ALL gqa_rep heads skip, then verify attention_step returns true
    // with 0 corrupt rejections and bit-exact identical output!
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
            // When GQA=7 has >=1 fallback head per slot (e.g. LITHE tau=0.45), also verify zero-read
            // directly on a single query head (n_q_per_kv = 1) where many slots are fully skipped!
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
        std::cerr << "Usage: w73_harness <workload.bin> <bench_iters>\n";
        return 2;
    }
    const std::string wl_path = argv[1];
    const int bench_iters = std::max(4, std::atoi(argv[2]));

    const Crc32TestReport crc_rep = run_crc32_tests();
    const GqaKernelTestReport gqa_rep_test = run_gqa_kernel_tests();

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

    // Extract 512 real EZ-Lattice2-64B FP16 keys for ZipBack parity & ABBA decode benchmark
    constexpr int kZbBenchKeys = 512;
    std::vector<uint16_t> zb_k_fp16(static_cast<std::size_t>(kZbBenchKeys) * kCertHeadDim);
    std::vector<uint16_t> zb_kh_fp16(static_cast<std::size_t>(kZbBenchKeys) * kCertHeadDim);
    for (int s = 0; s < kZbBenchKeys; ++s) {
        const std::size_t off = static_cast<std::size_t>(s) * kCertHeadDim;
        for (int j = 0; j < kCertHeadDim; ++j) {
            zb_k_fp16[off + static_cast<std::size_t>(j)] = float_to_fp16_rne(k_all[off + static_cast<std::size_t>(j)]);
            zb_kh_fp16[off + static_cast<std::size_t>(j)] = float_to_fp16_rne(k_hat_all[off + static_cast<std::size_t>(j)]);
        }
    }
    const ZipBackTestReport zb_rep = run_zipback_tests(zb_k_fp16, zb_kh_fp16, kZbBenchKeys);

    const LiveRegimeReport m_rope_512 = run_live_abba_regime(
        num_kv_heads, gqa_rep, 512, sink_tokens, recency_tail, tau, false, bench_iters,
        D_rope, lithe_pairs, k_all, k_hat_all, v_all, q_step_512, max_ctx
    );
    const LiveRegimeReport m_rope_2048 = run_live_abba_regime(
        num_kv_heads, gqa_rep, max_ctx, sink_tokens, recency_tail, tau, false, std::max(8, bench_iters / 2),
        D_rope, lithe_pairs, k_all, k_hat_all, v_all, q_step_2048, max_ctx
    );
    const LiveRegimeReport m_lithe_512 = run_live_abba_regime(
        num_kv_heads, gqa_rep, 512, sink_tokens, recency_tail, tau, true, bench_iters,
        D_rope, lithe_pairs, k_all, k_hat_all, v_all, q_step_512, max_ctx
    );

    std::cout << std::fixed << std::setprecision(8)
              << "{"
              << "\"avx512f_enabled\":" << (SPHERELUT_KVCERT_HAS_AVX512 ? "true" : "false") << ","
              << "\"avx512bw_enabled\":" << (SPHERELUT_KVCERT_HAS_AVX512BW ? "true" : "false") << ","
              << "\"crc32\":{"
              << "\"standard_123456789_ok\":" << (crc_rep.standard_123456789_ok ? "true" : "false") << ","
              << "\"standard_123456789_hex\":\"" << std::hex << std::uppercase << crc_rep.standard_123456789_val << std::dec << "\","
              << "\"table_bytes\":" << crc_rep.table_bytes << ","
              << "\"len_align_cases\":" << crc_rep.len_align_cases << ","
              << "\"len_align_mismatches\":" << crc_rep.len_align_mismatches << ","
              << "\"multichunk_cases\":" << crc_rep.multichunk_cases << ","
              << "\"multichunk_mismatches\":" << crc_rep.multichunk_mismatches << ","
              << "\"empty_null_ok\":" << (crc_rep.empty_null_ok ? "true" : "false") << ","
              << "\"ref_ns_per_240b\":" << crc_rep.ref_ns_per_240b << ","
              << "\"slice8_ns_per_240b\":" << crc_rep.slice8_ns_per_240b << ","
              << "\"speedup\":" << crc_rep.speedup
              << "},\"zipback\":{"
              << "\"avx512bw_enabled\":" << (zb_rep.avx512bw_enabled ? "true" : "false") << ","
              << "\"exhaustive_65536_parity_ok\":" << (zb_rep.exhaustive_65536_parity_ok ? "true" : "false") << ","
              << "\"all_4_modes_exercised\":" << (zb_rep.all_4_modes_exercised ? "true" : "false") << ","
              << "\"all_bitflips_rejected_zeroed\":" << (zb_rep.all_bitflips_rejected_zeroed ? "true" : "false") << ","
              << "\"all_truncations_rejected_zeroed\":" << (zb_rep.all_truncations_rejected_zeroed ? "true" : "false") << ","
              << "\"trailing_garbage_rejected_zeroed\":" << (zb_rep.trailing_garbage_rejected_zeroed ? "true" : "false") << ","
              << "\"noncanonical_bitmap_lo_hi_rejected_zeroed\":" << (zb_rep.noncanonical_bitmap_lo_hi_rejected_zeroed ? "true" : "false") << ","
              << "\"noncanonical_nibble_lo_hi_rejected_zeroed\":" << (zb_rep.noncanonical_nibble_lo_hi_rejected_zeroed ? "true" : "false") << ","
              << "\"truncated_bitmap_nibble_rejected_zeroed\":" << (zb_rep.truncated_bitmap_nibble_rejected_zeroed ? "true" : "false") << ","
              << "\"oob_zrun_rejected_zeroed\":" << (zb_rep.oob_zrun_rejected_zeroed ? "true" : "false") << ","
              << "\"real_keys_parity_mismatches\":" << zb_rep.real_keys_parity_mismatches << ","
              << "\"mean_frame_bytes_fp16\":" << zb_rep.mean_frame_bytes_fp16 << ","
              << "\"naive_ref_decode_ns\":" << zb_rep.naive_ref_decode_ns << ","
              << "\"w73_fast_decode_ns\":" << zb_rep.w73_fast_decode_ns << ","
              << "\"decode_speedup\":" << zb_rep.decode_speedup << ","
              << "\"w73_encode_ns\":" << zb_rep.w73_encode_ns
              << "},\"gqa_kernels\":{"
              << "\"all_q16_finite_fp16_ok\":" << (gqa_rep_test.all_q16_finite_fp16_ok ? "true" : "false") << ","
              << "\"all_q16_finite_bf16_ok\":" << (gqa_rep_test.all_q16_finite_bf16_ok ? "true" : "false") << ","
              << "\"max_diff_fp16\":" << gqa_rep_test.max_diff_fp16 << ","
              << "\"max_diff_bf16\":" << gqa_rep_test.max_diff_bf16 << ","
              << "\"max_diff_masked\":" << gqa_rep_test.max_diff_masked << ","
              << "\"bit_mismatches\":" << gqa_rep_test.bit_mismatches << ","
              << "\"shapes_tested\":" << gqa_rep_test.shapes_tested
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


def _compile_w73_harness(build_dir: Path) -> tuple[Path, str, int]:
    src = build_dir / "w73_zipback_gqa_harness.cpp"
    src.write_text(CPP_W73_HARNESS.lstrip("\n"), encoding="utf-8", newline="\n")
    exe = build_dir / ("w73_zipback_gqa_harness.exe" if os.name == "nt" else "w73_zipback_gqa_harness")

    vcvars = _discover_vcvars64() if os.name == "nt" else None
    if vcvars is not None:
        obj_dir = build_dir / "obj_w73"
        obj_dir.mkdir(parents=True, exist_ok=True)
        bat = build_dir / "build_w73.bat"
        bat.write_text(
            "@echo off\n"
            f'call "{vcvars}" >nul || exit /b 1\n'
            f'cl /nologo /O2 /arch:AVX512 /std:c++20 /EHsc /W4 /WX '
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
        assert proc.returncode == 0, f"MSVC /W4 /WX compile failed:\n{combined}"
        assert warn_count == 0, f"Unexpected MSVC /W4 warnings ({warn_count}):\n{combined}"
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
                    "-mavx512bw",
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
            return exe, f"{compiler}_avx512bw_werror", 0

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
def w73_build_artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    build_dir = tmp_path_factory.mktemp("w73_zipback_gqa_build")
    exe_path, harness_compiler, harness_warnings = _compile_w73_harness(build_dir)
    decode_compiler, decode_warnings = _verify_decode_object_compile(build_dir)
    return {
        "exe_path": exe_path,
        "harness_compiler": harness_compiler,
        "harness_warnings": harness_warnings,
        "decode_compiler": decode_compiler,
        "decode_warnings": decode_warnings,
    }


def test_w73_lf_hygiene_and_decode_object_compile(w73_build_artifacts: dict[str, Any]) -> None:
    """Verify 100% LF hygiene on Wave 73 headers/tests and 0-warning MSVC /c /W3 /WX decode compile."""
    for path in (
        RUNTIME_DIR / "ezkv_zipback_lithe_v24.hpp",
        RUNTIME_DIR / "spherelut_avx512_kv_cert.hpp",
        Path(__file__).resolve(),
    ):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"{path.name} must be 100% LF (0 CR bytes)"

    assert w73_build_artifacts["harness_warnings"] == 0
    assert w73_build_artifacts["decode_warnings"] == 0


def test_w73_crc32_zipback_gqa_parity_and_abba_perf_receipt(
    w73_build_artifacts: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify Slicing-by-8 CRC32, AVX-512BW ZipBack, fused GQA dot parity, ABBA speedups, & receipt."""
    wl = _build_qwen25_gqa_workload(
        seed=20261230, num_kv_heads=H_KV, gqa_rep=GQA_REP, max_ctx=2048, shift_mix=0.10
    )
    wl_bin = tmp_path / "w73_qwen25_gqa_ctx2048.bin"
    _write_gqa_workload_bin(wl_bin, wl, tau=PRIMARY_TAU)

    proc = subprocess.run(
        [str(w73_build_artifacts["exe_path"]), str(wl_bin), "32"],
        capture_output=True,
        text=True,
        env=_safe_env(),
        check=False,
    )
    assert proc.returncode == 0, f"W73 harness failed:\n{proc.stdout}\n{proc.stderr}"
    res: dict[str, Any] = json.loads(proc.stdout.strip())

    assert res["avx512f_enabled"] is True
    assert res["avx512bw_enabled"] is True

    # 1. Exhaustive Slicing-by-8 CRC32 parity
    crc = res["crc32"]
    assert crc["standard_123456789_ok"] is True
    assert crc["standard_123456789_hex"] == "CBF43926"
    assert crc["table_bytes"] == 8192
    assert crc["len_align_cases"] == 265 * 8
    assert crc["len_align_mismatches"] == 0
    assert crc["multichunk_cases"] > 0
    assert crc["multichunk_mismatches"] == 0
    assert crc["empty_null_ok"] is True
    assert crc["speedup"] >= 10.0, f"Expected Slicing-by-8 CRC32 speedup >= 10x, got {crc['speedup']:.2f}x"

    # 2. ZipBack AVX-512BW vs scalar parity, fail-closed rejection, & >= 8x decode speedup
    zb = res["zipback"]
    assert zb["avx512bw_enabled"] is True
    assert zb["exhaustive_65536_parity_ok"] is True
    assert zb["all_4_modes_exercised"] is True
    assert zb["all_bitflips_rejected_zeroed"] is True
    assert zb["all_truncations_rejected_zeroed"] is True
    assert zb["trailing_garbage_rejected_zeroed"] is True
    assert zb["noncanonical_bitmap_lo_hi_rejected_zeroed"] is True
    assert zb["noncanonical_nibble_lo_hi_rejected_zeroed"] is True
    assert zb["truncated_bitmap_nibble_rejected_zeroed"] is True
    assert zb["oob_zrun_rejected_zeroed"] is True
    assert zb["real_keys_parity_mismatches"] == 0
    assert zb["decode_speedup"] >= 8.0, (
        f"Expected ZipBack decode ABBA speedup >= 8.0x, got {zb['decode_speedup']:.2f}x "
        f"(ref={zb['naive_ref_decode_ns']:.1f} ns, w73={zb['w73_fast_decode_ns']:.1f} ns)"
    )

    # 3. all_q16_finite_128 & dot128_gqa_q16_f64 exact 0.0 parity across {1, 7, 16, 20, 33}
    gqa = res["gqa_kernels"]
    assert gqa["all_q16_finite_fp16_ok"] is True
    assert gqa["all_q16_finite_bf16_ok"] is True
    assert gqa["shapes_tested"] == 5
    assert gqa["max_diff_fp16"] == 0.0
    assert gqa["max_diff_bf16"] == 0.0
    assert gqa["max_diff_masked"] == 0.0
    assert gqa["bit_mismatches"] == 0

    # 4. Live certified KV attention latency & soundness across rope_ctx512, rope_ctx2048, lithe_ctx512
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
        assert rm["tau0_body_skips"] == 0, f"{name} skipped at tau=0"
        assert rm["tau0_max_logit_err"] == 0.0, f"{name} tau=0 logit err != 0.0"
        assert rm["tau0_max_attn_err"] == 0.0, f"{name} tau=0 attn err != 0.0"
        assert rm["fallback_corrupt_rejected"] == 0, f"{name} unexpected corrupt rejection"
        assert rm["fully_skipped_zero_read_verified"] is True, f"{name} read zipback_frames_ on skipped slot"

    assert 52.0 <= r512["bytes_saved_pct"] <= 53.5, f"Unexpected rope_ctx512 bytes_saved_pct: {r512['bytes_saved_pct']}"
    assert 40.0 <= r2048["bytes_saved_pct"] <= 41.0, f"Unexpected rope_ctx2048 bytes_saved_pct: {r2048['bytes_saved_pct']}"

    speedup_r512 = W72_BASELINE_ROPE_CTX512_US / r512["fused_us_per_step"]
    speedup_r2048 = W72_BASELINE_ROPE_CTX2048_US / r2048["fused_us_per_step"]
    speedup_l512 = W72_BASELINE_LITHE_CTX512_US / l512["fused_us_per_step"]

    assert speedup_r512 >= 5.0, (
        f"Expected rope_ctx512 >= 5.0x vs W72 ({W72_BASELINE_ROPE_CTX512_US:.2f} us), "
        f"got {r512['fused_us_per_step']:.2f} us ({speedup_r512:.2f}x)"
    )
    assert speedup_r2048 >= 5.0, (
        f"Expected rope_ctx2048 >= 5.0x vs W72 ({W72_BASELINE_ROPE_CTX2048_US:.2f} us), "
        f"got {r2048['fused_us_per_step']:.2f} us ({speedup_r2048:.2f}x)"
    )
    assert speedup_l512 >= 5.0, (
        f"Expected lithe_ctx512 >= 5.0x vs W72 ({W72_BASELINE_LITHE_CTX512_US:.2f} us), "
        f"got {l512['fused_us_per_step']:.2f} us ({speedup_l512:.2f}x)"
    )

    # 5. Emit 100%-LF receipt out/w73_zipback_gqa_perf_receipt.json
    receipt = {
        "schema_version": "w73.zipback_gqa_perf.v1",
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
            "harness_compiler": w73_build_artifacts["harness_compiler"],
            "harness_warnings": w73_build_artifacts["harness_warnings"],
            "decode_obj_compiler": w73_build_artifacts["decode_compiler"],
            "decode_obj_warnings": w73_build_artifacts["decode_warnings"],
            "avx512f_enabled": bool(res["avx512f_enabled"]),
            "avx512bw_enabled": bool(res["avx512bw_enabled"]),
        },
        "crc32": crc,
        "zipback_abba": {
            **zb,
            "w71_baseline_decode_ns": W71_BASELINE_ZIPBACK_DECODE_NS,
            "speedup_vs_w71_receipt": W71_BASELINE_ZIPBACK_DECODE_NS / zb["w73_fast_decode_ns"],
        },
        "gqa_kernels": gqa,
        "live_attention_abba": {
            "total_rope_pairs": int(r512["total_pairs"] + r2048["total_pairs"]),
            "total_rope_logit_violations": int(r512["logit_violations"] + r2048["logit_violations"]),
            "rope_ctx512": {
                **r512,
                "w72_baseline_fused_us": W72_BASELINE_ROPE_CTX512_US,
                "speedup_vs_w72": speedup_r512,
                "ratio_vs_fp16": r512["fused_us_per_step"] / r512["fp16_us_per_step"],
            },
            "rope_ctx2048": {
                **r2048,
                "w72_baseline_fused_us": W72_BASELINE_ROPE_CTX2048_US,
                "speedup_vs_w72": speedup_r2048,
                "ratio_vs_fp16": r2048["fused_us_per_step"] / r2048["fp16_us_per_step"],
            },
            "lithe_ctx512": {
                **l512,
                "w72_baseline_fused_us": W72_BASELINE_LITHE_CTX512_US,
                "speedup_vs_w72": speedup_l512,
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
