"""Track 72-S: SphereLUT v2.4 Live End-to-End CPU AVX-512 Certified KV Attention Decode Suite.

Verifies `runtime/spherelut_avx512_kv_cert.hpp` (wired with blind-verified
`runtime/ezkv_zipback_lithe_v24.hpp`) and additive `CpuAvx512Engine` integration in
`runtime/spherelut_avx512_decode.{hpp,cpp}` strictly on CPU (0 B GPU):

  1. MSVC `/O2 /arch:AVX512 /std:c++20 /EHsc /W4 /WX` clean compile (`0` warnings) of
     `spherelut_avx512_kv_cert.hpp`, plus clean compile + linkage check of
     `spherelut_avx512_decode.{hpp,cpp}` (`/W3 /WX`, `0` warnings).
  2. Live multi-head GQA online-softmax attention (`H_q = 28, H_kv = 4, d = 128`) at BOTH
     `ctx = 512` (14,336 pairs) and `ctx = 2048` (57,344 pairs) using real 31 B EZ-Lattice2-64B
     approximated keys (`k_hat`), 17 B `KeyWiMeta24`, lossless CRC32 `ZipBack`, and FP16 `V`:
       - `0` logit bound violations (`max |logit_fused - logit_fp16| <= tau`)
       - Bounded softmax output accuracy (`max |attn_out_fused - attn_out_fp16|` strictly bounded
         by the exact Lipschitz softmax theorem `tanh(tau / 2) * max_range_V`)
       - `tau = 0.0` forces `0%` body skips and exact FP16 recovery (`max_err < 1e-5`)
       - Measured end-to-end KV DRAM bytes saved `>= 40%` vs FP16 baseline at `ctx = 2048, tau = 0.45`
       - Real multi-head AVX-512 attention timing vs FP16 reference
  3. All 5/5 hard-negative controls:
       (1) 1-bit corrupted ZipBack CRC frame detected fail-closed (`fallback_corrupt_rejected > 0`)
       (2) `tau = 0.0` (plus negative/NaN/+inf `tau`) forces `0` skips + exact FP16 recovery
       (3) `NaN` key in body fails closed without poisoning `gamma_d_guard` or sibling keys
       (4) `NaN` query fails closed (`0` skips; sibling heads in GQA group unpoisoned)
       (5) `LITHE` zero-basis mode (`dense_basis_bytes == 0`) achieves `0` logit violations across
           all `ctx = 512` heads (`14,336` pairs)
  4. Emits paired receipt `out/w72_live_avx512_kv_attention_receipt.json` (100% LF, 0 B GPU).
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
os.environ.setdefault("PYTHONUTF8", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = REPO_ROOT / "runtime"
RECEIPT_PATH = REPO_ROOT / "out" / "w72_live_avx512_kv_attention_receipt.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scripts.w69_keywi_kv_cert_stage0 import (  # noqa: E402
    HEAD_DIM,
    extract_prefill_directions,
)
from scripts.w70_keywi_zipback_lithe_stage0 import (  # noqa: E402
    extract_lithe_twin_hadamard_basis,
)

H_Q = 28
H_KV = 4
GQA_REP = H_Q // H_KV  # 7
SINK_TOKENS = 4
RECENCY_TAIL = 32
PRIMARY_TAU = 0.45
ROPE_THETA = 1_000_000.0


CPP_KV_CERT_HARNESS = r"""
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

// ---------------------------------------------------------------------------
// Exact SphereLUT v2.3 EZ-Lattice2-64B K-Path Encoder/Dequantizer (31 B/key)
// Matches `runtime/slm_format.hpp` & `src/lattice_llm/ezkv_codec.py` bit-exact.
// ---------------------------------------------------------------------------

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
        128.0f / 1024.0f,
        407.0f / 1024.0f,
        282.0f / 1024.0f,
        -281.0f / 1024.0f,
        -205.0f / 1024.0f,
        383.0f / 1024.0f,
        -507.0f / 1024.0f,
        329.0f / 1024.0f,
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

    // Band K1 (0..15): INT4 + UE5M3 (8 B + 1 B)
    float amax = 1e-6f;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(zk[i]));
    const float sc_q1 = std::max(ez_ue5m3_to_f32(ez_f32_to_ue5m3(amax)), 1e-6f);
    const float step_k1 = sc_q1 * (1.0f / 7.0f);
    for (int i = 0; i < 16; ++i) {
        const float qv = std::clamp(std::floor((zk[i] / sc_q1) * 7.0f + 0.5f), -7.0f, 7.0f);
        zk_hat[i] = qv * step_k1;
    }

    // Band K2 (16..63): 6 x 8D bijective NV-E8 + UE5M3 (12 B + 1 B)
    float ss_k2 = 0.0f;
    for (int i = 16; i < 64; ++i) ss_k2 += zk[i] * zk[i];
    const float rms_k2 = std::max(std::sqrt(ss_k2 / 48.0f), 1e-6f);
    float num_k2 = 0.0f;
    float den_k2 = 0.0f;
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

    // Band K3 (64..127): 8 x 8D spherical E8Q + UE5M3 (8 B + 1 B)
    float num_k3 = 0.0f;
    float den_k3 = 0.0f;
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

struct RegimeMetrics {
    int ctx = 0;
    bool use_lithe = false;
    float tau = 0.0f;
    uint64_t total_pairs = 0;
    uint64_t logit_violations = 0;
    double max_logit_err = 0.0;
    double max_sink_tail_logit_err = 0.0;
    double max_attn_out_err = 0.0;
    double lipschitz_attn_bound = 0.0;
    bool lipschitz_ok = false;
    double tau0_max_logit_err = 0.0;
    double tau0_max_attn_err = 0.0;
    uint64_t tau0_body_skips = 0;
    CertifiedKvStepStats agg_stats{};
    double bytes_saved_pct = 0.0;
    double fused_us_per_step = 0.0;
    double fp16_us_per_step = 0.0;
    double fused_ns_per_pair = 0.0;
    double fp16_ns_per_pair = 0.0;
    int first_fallback_kh = -1;
    int first_fallback_pos = -1;
};

RegimeMetrics run_gqa_regime(
    int num_kv_heads,
    int gqa_rep,
    int ctx,
    int sink_tokens,
    int recency_tail,
    float tau,
    bool use_lithe,
    int bench_iters,
    const std::vector<double>& D_rope,       // [H_kv, 128, 24]
    const std::vector<uint8_t>& lithe_pairs, // [H_kv, 12]
    const std::vector<float>& k_all,         // [H_kv, max_ctx, 128]
    const std::vector<float>& k_hat_all,     // [H_kv, max_ctx, 128]
    const std::vector<float>& v_all,         // [H_kv, max_ctx, 128]
    const std::vector<float>& q_step,        // [H_kv, gqa_rep, 128]
    int max_ctx_stride
) {
    RegimeMetrics rm{};
    rm.ctx = ctx;
    rm.use_lithe = use_lithe;
    rm.tau = tau;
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

    // Build exact FP16 reference K & V buffers and populate CertifiedKvLayerCache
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

    const int n_sink = std::min(sink_tokens, ctx);
    const int tail_start = std::max(n_sink, ctx - recency_tail);

    std::vector<float> out_fused(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
    std::vector<float> out_ref(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
    std::vector<float> out_tau0(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
    std::vector<float> logits_fused(static_cast<std::size_t>(gqa_rep) * static_cast<std::size_t>(ctx));
    std::vector<float> logits_ref(static_cast<std::size_t>(gqa_rep) * static_cast<std::size_t>(ctx));
    std::vector<float> logits_tau0(static_cast<std::size_t>(gqa_rep) * static_cast<std::size_t>(ctx));

    double max_lip_bound = 0.0;
    bool all_lip_ok = true;

    for (int kh = 0; kh < num_kv_heads; ++kh) {
        const float* qg = q_step.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(gqa_rep) * kCertHeadDim;
        const uint16_t* k_seq = k_ref_fp16.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(ctx) * kCertHeadDim;
        const uint16_t* v_seq = v_ref_fp16.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(ctx) * kCertHeadDim;

        CertifiedKvStepStats st{};
        const bool ok = cache.attention_step_ezlattice_keywi_zipback(
            kh, qg, gqa_rep, ctx, tau, out_fused.data(), st, logits_fused.data()
        );
        if (!ok) {
            rm.logit_violations += 1u;
        }
        rm.agg_stats.merge(st);

        attention_step_fp16_reference(
            qg, gqa_rep, k_seq, v_seq, ctx, ZipBackProfile::BF16_OR_FP16, out_ref.data(), logits_ref.data()
        );

        // Compute per-coordinate exact V range [min, max] for Lipschitz softmax theorem:
        //   |o_fused[j] - o_fp16[j]| <= tanh(tau / 2) * (max_s V[s, j] - min_s V[s, j])
        double v_range[kCertHeadDim];
        for (int j = 0; j < kCertHeadDim; ++j) {
            double vmin = std::numeric_limits<double>::infinity();
            double vmax = -std::numeric_limits<double>::infinity();
            for (int s = 0; s < ctx; ++s) {
                const double vj = static_cast<double>(fp16_to_float(v_seq[static_cast<std::size_t>(s) * kCertHeadDim + static_cast<std::size_t>(j)]));
                if (vj < vmin) vmin = vj;
                if (vj > vmax) vmax = vj;
            }
            v_range[j] = vmax - vmin;
        }
        const double tanh_half_tau = std::tanh(0.5 * static_cast<double>(tau));

        for (int g = 0; g < gqa_rep; ++g) {
            for (int s = 0; s < ctx; ++s) {
                const std::size_t idx = static_cast<std::size_t>(g) * static_cast<std::size_t>(ctx) + static_cast<std::size_t>(s);
                const double diff = std::abs(static_cast<double>(logits_fused[idx]) - static_cast<double>(logits_ref[idx]));
                if (diff > rm.max_logit_err) rm.max_logit_err = diff;
                if (diff > static_cast<double>(tau)) {
                    ++rm.logit_violations;
                }
                if (s < n_sink || s >= tail_start) {
                    if (diff > rm.max_sink_tail_logit_err) rm.max_sink_tail_logit_err = diff;
                } else if (rm.first_fallback_pos < 0 && diff == 0.0) {
                    // Identify a genuine body fallback position (where fused == exact FP16)
                    const auto& m = cache.key_meta(kh, s);
                    if (!is_meta24_fail_closed(m)) {
                        KeyWiQueryPrep24 prep{};
                        if (use_lithe) {
                            LitheFastBasis24 lb{};
                            init_lithe_fast_basis24(lb, lithe_pairs.data() + static_cast<std::size_t>(kh) * kPairs12);
                            prepare_query24_lithe_avx512(lb, qg + static_cast<std::size_t>(g) * kCertHeadDim, prep);
                            const auto r = score_key24_from_approx_avx512(lb, prep, 0.0f, m, 0.08838834764831845f, tau);
                            if (!r.skip) {
                                rm.first_fallback_kh = kh;
                                rm.first_fallback_pos = s;
                            }
                        } else {
                            KeyWiBasis24 db{};
                            init_basis24_from_row_major(db, D_rope.data() + static_cast<std::size_t>(kh) * kCertHeadDim * kDirs24);
                            prepare_query24_avx512(db, qg + static_cast<std::size_t>(g) * kCertHeadDim, prep);
                            const auto r = score_key24_from_approx_avx512(db, prep, 0.0f, m, 0.08838834764831845f, tau);
                            if (!r.skip) {
                                rm.first_fallback_kh = kh;
                                rm.first_fallback_pos = s;
                            }
                        }
                    }
                }
            }

            for (int j = 0; j < kCertHeadDim; ++j) {
                const std::size_t oi = static_cast<std::size_t>(g) * kCertHeadDim + static_cast<std::size_t>(j);
                const double err = std::abs(static_cast<double>(out_fused[oi]) - static_cast<double>(out_ref[oi]));
                const double lip_j = tanh_half_tau * v_range[j];
                if (err > rm.max_attn_out_err) rm.max_attn_out_err = err;
                if (lip_j > max_lip_bound) max_lip_bound = lip_j;
                if (err > lip_j + 1e-4) {
                    all_lip_ok = false;
                }
            }
        }

        // Exact tau = 0.0 recovery check (0% skips + exact FP16 logits & attention output!)
        CertifiedKvStepStats st0{};
        (void)cache.attention_step_ezlattice_keywi_zipback(
            kh, qg, gqa_rep, ctx, 0.0f, out_tau0.data(), st0, logits_tau0.data()
        );
        rm.tau0_body_skips += st0.keys_body_skipped;
        for (std::size_t idx = 0; idx < logits_tau0.size(); ++idx) {
            const double d0 = std::abs(static_cast<double>(logits_tau0[idx]) - static_cast<double>(logits_ref[idx]));
            if (d0 > rm.tau0_max_logit_err) rm.tau0_max_logit_err = d0;
        }
        for (std::size_t oi = 0; oi < out_tau0.size(); ++oi) {
            const double a0 = std::abs(static_cast<double>(out_tau0[oi]) - static_cast<double>(out_ref[oi]));
            if (a0 > rm.tau0_max_attn_err) rm.tau0_max_attn_err = a0;
        }
    }

    rm.lipschitz_attn_bound = max_lip_bound;
    rm.lipschitz_ok = all_lip_ok;
    rm.bytes_saved_pct = (rm.agg_stats.bytes_read_fp16_baseline > 0u)
        ? (100.0 * static_cast<double>(
               static_cast<int64_t>(rm.agg_stats.bytes_read_fp16_baseline) -
               static_cast<int64_t>(rm.agg_stats.bytes_read_fused)
           ) / static_cast<double>(rm.agg_stats.bytes_read_fp16_baseline))
        : 0.0;

    // Timed multi-head GQA AVX-512 benchmark (zero debug buffers!)
    volatile double bench_sink = 0.0;
    const int warmup = 3;
    for (int w = 0; w < warmup; ++w) {
        for (int kh = 0; kh < num_kv_heads; ++kh) {
            const float* qg = q_step.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(gqa_rep) * kCertHeadDim;
            CertifiedKvStepStats st{};
            cache.attention_step_ezlattice_keywi_zipback(kh, qg, gqa_rep, ctx, tau, out_fused.data(), st);
            bench_sink += static_cast<double>(out_fused[0]);
        }
    }

    const auto t0_fused = std::chrono::steady_clock::now();
    for (int it = 0; it < bench_iters; ++it) {
        for (int kh = 0; kh < num_kv_heads; ++kh) {
            const float* qg = q_step.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(gqa_rep) * kCertHeadDim;
            CertifiedKvStepStats st{};
            cache.attention_step_ezlattice_keywi_zipback(kh, qg, gqa_rep, ctx, tau, out_fused.data(), st);
            bench_sink += static_cast<double>(out_fused[0]);
        }
    }
    const auto t1_fused = std::chrono::steady_clock::now();

    for (int w = 0; w < warmup; ++w) {
        for (int kh = 0; kh < num_kv_heads; ++kh) {
            const float* qg = q_step.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(gqa_rep) * kCertHeadDim;
            const uint16_t* k_seq = k_ref_fp16.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(ctx) * kCertHeadDim;
            const uint16_t* v_seq = v_ref_fp16.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(ctx) * kCertHeadDim;
            attention_step_fp16_reference(qg, gqa_rep, k_seq, v_seq, ctx, ZipBackProfile::BF16_OR_FP16, out_ref.data());
            bench_sink += static_cast<double>(out_ref[0]);
        }
    }
    const auto t0_fp16 = std::chrono::steady_clock::now();
    for (int it = 0; it < bench_iters; ++it) {
        for (int kh = 0; kh < num_kv_heads; ++kh) {
            const float* qg = q_step.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(gqa_rep) * kCertHeadDim;
            const uint16_t* k_seq = k_ref_fp16.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(ctx) * kCertHeadDim;
            const uint16_t* v_seq = v_ref_fp16.data() + static_cast<std::size_t>(kh) * static_cast<std::size_t>(ctx) * kCertHeadDim;
            attention_step_fp16_reference(qg, gqa_rep, k_seq, v_seq, ctx, ZipBackProfile::BF16_OR_FP16, out_ref.data());
            bench_sink += static_cast<double>(out_ref[0]);
        }
    }
    const auto t1_fp16 = std::chrono::steady_clock::now();
    (void)bench_sink;

    const double fused_ns = std::chrono::duration<double, std::nano>(t1_fused - t0_fused).count();
    const double fp16_ns = std::chrono::duration<double, std::nano>(t1_fp16 - t0_fp16).count();
    rm.fused_us_per_step = (fused_ns / static_cast<double>(bench_iters)) * 1e-3;
    rm.fp16_us_per_step = (fp16_ns / static_cast<double>(bench_iters)) * 1e-3;
    rm.fused_ns_per_pair = fused_ns / (static_cast<double>(bench_iters) * static_cast<double>(rm.total_pairs));
    rm.fp16_ns_per_pair = fp16_ns / (static_cast<double>(bench_iters) * static_cast<double>(rm.total_pairs));
    return rm;
}

struct HardNegatives {
    // HN-1: 1-bit ZipBack CRC corruption fail-closed
    bool hn1_corrupt_tau045_detected = false;
    uint64_t hn1_corrupt_tau045_rejected = 0;
    bool hn1_corrupt_tau045_out_finite = false;
    bool hn1_corrupt_tau0_detected = false;
    uint64_t hn1_corrupt_tau0_rejected = 0;

    // HN-2: tau = 0.0 / negative / NaN / +inf fail-closed
    bool hn2_tau0_zero_skips_exact = false;
    bool hn2_neg_nan_inf_tau_zero_skips = false;

    // HN-3: NaN key in body fails closed without poisoning sibling keys
    bool hn3_nan_key_append_failed_closed = false;
    bool hn3_nan_key_meta_sentinel = false;
    bool hn3_gamma_d_unpoisoned = false;
    uint64_t hn3_nan_key_rejected = 0;
    uint64_t hn3_sibling_logit_violations = 0;
    double hn3_sibling_skip_rate = 0.0;
    bool hn3_attn_out_all_finite = false;
    double hn3_attn_out_err_vs_clean_ref = 0.0;
    bool hn3_lipschitz_ok = false;

    // HN-4: NaN query fails closed (0 skips, sibling GQA heads unpoisoned)
    bool hn4_all_nan_q_zero_skips = false;
    bool hn4_mixed_nan_q_sibling_ok = false;
    uint64_t hn4_mixed_sibling_violations = 0;

    // HN-5: LITHE zero-basis mode (dense_basis_bytes == 0, 0 violations across all ctx=512 heads)
    uint64_t hn5_dense_basis_bytes = 999999;
    uint64_t hn5_lithe_logit_violations = 0;
    double hn5_lithe_max_logit_err = 0.0;
    bool hn5_lithe_lipschitz_ok = false;
    bool hn5_lithe_tau0_exact = false;
};

HardNegatives run_hard_negatives(
    int num_kv_heads,
    int gqa_rep,
    int sink_tokens,
    int recency_tail,
    float tau,
    const std::vector<double>& D_rope,
    const std::vector<float>& k_all,
    const std::vector<float>& k_hat_all,
    const std::vector<float>& v_all,
    const std::vector<float>& q_step_512,
    int max_ctx_stride,
    const RegimeMetrics& lithe_512,
    int fallback_kh,
    int fallback_pos
) {
    HardNegatives hn{};
    constexpr int kCtx = 512;

    CertifiedKvCacheConfig cfg{};
    cfg.num_kv_heads = num_kv_heads;
    cfg.head_dim = kCertHeadDim;
    cfg.max_ctx = kCtx;
    cfg.sink_tokens = sink_tokens;
    cfg.recency_tail = recency_tail;
    cfg.tau = tau;
    cfg.use_lithe_zero_basis = false;
    cfg.zipback_profile = ZipBackProfile::BF16_OR_FP16;
    cfg.k_approx_bytes = kDefaultEzLattice2KBytes;

    // Helper to build a fresh populated cache
    auto make_cache = [&]() {
        CertifiedKvLayerCache c(cfg);
        for (int kh = 0; kh < num_kv_heads; ++kh) {
            c.set_basis_dense(kh, D_rope.data() + static_cast<std::size_t>(kh) * kCertHeadDim * kDirs24);
            for (int pos = 0; pos < kCtx; ++pos) {
                const std::size_t off =
                    (static_cast<std::size_t>(kh) * static_cast<std::size_t>(max_ctx_stride) +
                     static_cast<std::size_t>(pos)) * kCertHeadDim;
                (void)c.append_kv(kh, pos, k_all.data() + off, k_hat_all.data() + off, v_all.data() + off);
            }
        }
        return c;
    };

    // -----------------------------------------------------------------------
    // HN-1: 1-bit corrupted ZipBack CRC frame detected fail-closed
    // -----------------------------------------------------------------------
    {
        CertifiedKvLayerCache c1 = make_cache();
        const int bad_kh = (fallback_kh >= 0 && fallback_kh < num_kv_heads) ? fallback_kh : 0;
        const int bad_pos = (fallback_pos >= sink_tokens && fallback_pos < kCtx - recency_tail) ? fallback_pos : 40;
        uint8_t* frame = c1.zipback_frame_data(bad_kh, bad_pos);
        const std::size_t flen = c1.zipback_frame_len(bad_kh, bad_pos);
        if (flen > 10u) {
            frame[flen / 2u] ^= 0x01u;  // Single 1-bit flip inside ZipBack payload!
        }

        const float* qg = q_step_512.data() + static_cast<std::size_t>(bad_kh) * static_cast<std::size_t>(gqa_rep) * kCertHeadDim;
        std::vector<float> out_bad(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
        std::vector<float> logits_bad(static_cast<std::size_t>(gqa_rep) * kCtx);
        CertifiedKvStepStats st_tau{};
        const bool ok_tau = c1.attention_step_ezlattice_keywi_zipback(
            bad_kh, qg, gqa_rep, kCtx, tau, out_bad.data(), st_tau, logits_bad.data()
        );
        bool all_fin = true;
        for (float x : out_bad) {
            if (!std::isfinite(x)) all_fin = false;
        }
        hn.hn1_corrupt_tau045_detected = (!ok_tau) && (st_tau.fallback_corrupt_rejected > 0u);
        hn.hn1_corrupt_tau045_rejected = st_tau.fallback_corrupt_rejected;
        hn.hn1_corrupt_tau045_out_finite = all_fin;

        CertifiedKvStepStats st_t0{};
        const bool ok_t0 = c1.attention_step_ezlattice_keywi_zipback(
            bad_kh, qg, gqa_rep, kCtx, 0.0f, out_bad.data(), st_t0
        );
        hn.hn1_corrupt_tau0_detected = (!ok_t0) && (st_t0.fallback_corrupt_rejected == static_cast<uint64_t>(gqa_rep));
        hn.hn1_corrupt_tau0_rejected = st_t0.fallback_corrupt_rejected;
    }

    // -----------------------------------------------------------------------
    // HN-2: tau = 0.0 forces 0 skips + exact FP16 recovery; negative/NaN/+inf fail closed
    // -----------------------------------------------------------------------
    {
        CertifiedKvLayerCache c2 = make_cache();
        const float* qg = q_step_512.data();
        std::vector<float> out_t0(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
        std::vector<float> out_ref(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
        std::vector<float> logits_t0(static_cast<std::size_t>(gqa_rep) * kCtx);
        std::vector<float> logits_ref(static_cast<std::size_t>(gqa_rep) * kCtx);

        std::vector<uint16_t> k_ref(static_cast<std::size_t>(kCtx) * kCertHeadDim);
        std::vector<uint16_t> v_ref(static_cast<std::size_t>(kCtx) * kCertHeadDim);
        for (int pos = 0; pos < kCtx; ++pos) {
            const std::size_t src = static_cast<std::size_t>(pos) * kCertHeadDim;
            for (int j = 0; j < kCertHeadDim; ++j) {
                k_ref[src + static_cast<std::size_t>(j)] = float_to_fp16_rne(k_all[src + static_cast<std::size_t>(j)]);
                v_ref[src + static_cast<std::size_t>(j)] = float_to_fp16_rne(v_all[src + static_cast<std::size_t>(j)]);
            }
        }
        attention_step_fp16_reference(qg, gqa_rep, k_ref.data(), v_ref.data(), kCtx, ZipBackProfile::BF16_OR_FP16, out_ref.data(), logits_ref.data());

        CertifiedKvStepStats st0{};
        const bool ok0 = c2.attention_step_ezlattice_keywi_zipback(0, qg, gqa_rep, kCtx, 0.0f, out_t0.data(), st0, logits_t0.data());
        double max_l = 0.0;
        double max_o = 0.0;
        for (std::size_t i = 0; i < logits_t0.size(); ++i) max_l = std::max(max_l, std::abs(static_cast<double>(logits_t0[i]) - static_cast<double>(logits_ref[i])));
        for (std::size_t i = 0; i < out_t0.size(); ++i) max_o = std::max(max_o, std::abs(static_cast<double>(out_t0[i]) - static_cast<double>(out_ref[i])));
        hn.hn2_tau0_zero_skips_exact = ok0 && (st0.keys_body_skipped == 0u) && (st0.skip_rate_body == 0.0) && (max_l < 1e-5) && (max_o < 1e-5);

        CertifiedKvStepStats st_neg{}, st_nan{}, st_inf{};
        const bool ok_neg = c2.attention_step_ezlattice_keywi_zipback(0, qg, gqa_rep, kCtx, -0.5f, out_t0.data(), st_neg);
        const bool ok_nan = c2.attention_step_ezlattice_keywi_zipback(0, qg, gqa_rep, kCtx, std::numeric_limits<float>::quiet_NaN(), out_t0.data(), st_nan);
        const bool ok_inf = c2.attention_step_ezlattice_keywi_zipback(0, qg, gqa_rep, kCtx, std::numeric_limits<float>::infinity(), out_t0.data(), st_inf);
        hn.hn2_neg_nan_inf_tau_zero_skips =
            (!ok_neg) && (st_neg.keys_body_skipped == 0u) &&
            (!ok_nan) && (st_nan.keys_body_skipped == 0u) &&
            (!ok_inf) && (st_inf.keys_body_skipped == 0u);
    }

    // -----------------------------------------------------------------------
    // HN-3: NaN key in body fails closed without poisoning sibling keys
    // -----------------------------------------------------------------------
    {
        CertifiedKvLayerCache c3 = make_cache();
        constexpr int kNanPos = 50;
        float k_nan[kCertHeadDim];
        std::memcpy(k_nan, k_all.data() + static_cast<std::size_t>(kNanPos) * kCertHeadDim, sizeof(k_nan));
        k_nan[7] = std::numeric_limits<float>::quiet_NaN();
        const float* kh_orig = k_hat_all.data() + static_cast<std::size_t>(kNanPos) * kCertHeadDim;
        const float* v_orig = v_all.data() + static_cast<std::size_t>(kNanPos) * kCertHeadDim;

        const bool app_ok = c3.append_kv(0, kNanPos, k_nan, kh_orig, v_orig);
        hn.hn3_nan_key_append_failed_closed = !app_ok;
        hn.hn3_nan_key_meta_sentinel = is_meta24_fail_closed(c3.key_meta(0, kNanPos));
        hn.hn3_gamma_d_unpoisoned = std::isfinite(c3.basis_gamma_d_guard(0));

        const float* qg = q_step_512.data();
        std::vector<float> out_nan_k(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
        std::vector<float> logits_nan_k(static_cast<std::size_t>(gqa_rep) * kCtx);
        CertifiedKvStepStats st3{};
        const bool ok3 = c3.attention_step_ezlattice_keywi_zipback(
            0, qg, gqa_rep, kCtx, tau, out_nan_k.data(), st3, logits_nan_k.data()
        );
        (void)ok3;
        hn.hn3_nan_key_rejected = st3.fallback_corrupt_rejected;
        hn.hn3_sibling_skip_rate = st3.skip_rate_body;

        bool out_fin = true;
        for (float x : out_nan_k) {
            if (!std::isfinite(x)) out_fin = false;
        }
        hn.hn3_attn_out_all_finite = out_fin;

        // Reference exact FP16 attention over sibling keys (marking kNanPos non-finite -> masked to -inf)
        std::vector<uint16_t> k_ref(static_cast<std::size_t>(kCtx) * kCertHeadDim);
        std::vector<uint16_t> v_ref(static_cast<std::size_t>(kCtx) * kCertHeadDim);
        for (int pos = 0; pos < kCtx; ++pos) {
            const std::size_t src = static_cast<std::size_t>(pos) * kCertHeadDim;
            for (int j = 0; j < kCertHeadDim; ++j) {
                k_ref[src + static_cast<std::size_t>(j)] = (pos == kNanPos && j == 7)
                    ? static_cast<uint16_t>(0x7E00u)
                    : float_to_fp16_rne(k_all[src + static_cast<std::size_t>(j)]);
                v_ref[src + static_cast<std::size_t>(j)] = float_to_fp16_rne(v_all[src + static_cast<std::size_t>(j)]);
            }
        }
        std::vector<float> out_ref(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
        std::vector<float> logits_ref(static_cast<std::size_t>(gqa_rep) * kCtx);
        attention_step_fp16_reference(qg, gqa_rep, k_ref.data(), v_ref.data(), kCtx, ZipBackProfile::BF16_OR_FP16, out_ref.data(), logits_ref.data());

        for (int g = 0; g < gqa_rep; ++g) {
            for (int s = 0; s < kCtx; ++s) {
                const std::size_t idx = static_cast<std::size_t>(g) * kCtx + static_cast<std::size_t>(s);
                if (s == kNanPos) {
                    if (!(std::isinf(logits_nan_k[idx]) && logits_nan_k[idx] < 0.0f)) {
                        ++hn.hn3_sibling_logit_violations;
                    }
                } else {
                    const double diff = std::abs(static_cast<double>(logits_nan_k[idx]) - static_cast<double>(logits_ref[idx]));
                    if (diff > static_cast<double>(tau)) ++hn.hn3_sibling_logit_violations;
                }
            }
        }

        double max_range = 0.0;
        for (int j = 0; j < kCertHeadDim; ++j) {
            double vmin = std::numeric_limits<double>::infinity();
            double vmax = -std::numeric_limits<double>::infinity();
            for (int s = 0; s < kCtx; ++s) {
                if (s == kNanPos) continue;
                const double vj = static_cast<double>(fp16_to_float(v_ref[static_cast<std::size_t>(s) * kCertHeadDim + static_cast<std::size_t>(j)]));
                vmin = std::min(vmin, vj);
                vmax = std::max(vmax, vj);
            }
            max_range = std::max(max_range, vmax - vmin);
        }
        double max_oe = 0.0;
        for (std::size_t i = 0; i < out_nan_k.size(); ++i) {
            max_oe = std::max(max_oe, std::abs(static_cast<double>(out_nan_k[i]) - static_cast<double>(out_ref[i])));
        }
        hn.hn3_attn_out_err_vs_clean_ref = max_oe;
        hn.hn3_lipschitz_ok = (max_oe <= std::tanh(0.5 * static_cast<double>(tau)) * max_range + 1e-4);
    }

    // -----------------------------------------------------------------------
    // HN-4: NaN query fails closed (0 skips; sibling heads in GQA group unpoisoned)
    // -----------------------------------------------------------------------
    {
        CertifiedKvLayerCache c4 = make_cache();
        std::vector<float> q_all_nan(
            q_step_512.begin(),
            q_step_512.begin() + static_cast<std::ptrdiff_t>(gqa_rep * kCertHeadDim)
        );
        for (int g = 0; g < gqa_rep; ++g) {
            q_all_nan[static_cast<std::size_t>(g) * kCertHeadDim + 3u] = std::numeric_limits<float>::quiet_NaN();
        }
        std::vector<float> out_qnan(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
        CertifiedKvStepStats st_all_nan{};
        const bool ok_all_nan = c4.attention_step_ezlattice_keywi_zipback(
            0, q_all_nan.data(), gqa_rep, kCtx, tau, out_qnan.data(), st_all_nan
        );
        hn.hn4_all_nan_q_zero_skips =
            (!ok_all_nan) &&
            (st_all_nan.keys_body_skipped == 0u) &&
            (st_all_nan.skip_rate_body == 0.0) &&
            std::isnan(out_qnan[0]);

        // Mixed: only head 0 has NaN, sibling heads 1..6 remain valid & unpoisoned!
        std::vector<float> q_mixed(
            q_step_512.begin(),
            q_step_512.begin() + static_cast<std::ptrdiff_t>(gqa_rep * kCertHeadDim)
        );
        q_mixed[3] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> logits_mix(static_cast<std::size_t>(gqa_rep) * kCtx);
        CertifiedKvStepStats st_mix{};
        const bool ok_mix = c4.attention_step_ezlattice_keywi_zipback(
            0, q_mixed.data(), gqa_rep, kCtx, tau, out_qnan.data(), st_mix, logits_mix.data()
        );

        std::vector<uint16_t> k_ref(static_cast<std::size_t>(kCtx) * kCertHeadDim);
        std::vector<uint16_t> v_ref(static_cast<std::size_t>(kCtx) * kCertHeadDim);
        for (int pos = 0; pos < kCtx; ++pos) {
            const std::size_t src = static_cast<std::size_t>(pos) * kCertHeadDim;
            for (int j = 0; j < kCertHeadDim; ++j) {
                k_ref[src + static_cast<std::size_t>(j)] = float_to_fp16_rne(k_all[src + static_cast<std::size_t>(j)]);
                v_ref[src + static_cast<std::size_t>(j)] = float_to_fp16_rne(v_all[src + static_cast<std::size_t>(j)]);
            }
        }
        std::vector<float> out_ref(static_cast<std::size_t>(gqa_rep) * kCertHeadDim);
        std::vector<float> logits_ref(static_cast<std::size_t>(gqa_rep) * kCtx);
        attention_step_fp16_reference(q_mixed.data(), gqa_rep, k_ref.data(), v_ref.data(), kCtx, ZipBackProfile::BF16_OR_FP16, out_ref.data(), logits_ref.data());

        bool sib_fin = true;
        for (int g = 1; g < gqa_rep; ++g) {
            for (int j = 0; j < kCertHeadDim; ++j) {
                if (!std::isfinite(out_qnan[static_cast<std::size_t>(g) * kCertHeadDim + static_cast<std::size_t>(j)])) {
                    sib_fin = false;
                }
            }
            for (int s = 0; s < kCtx; ++s) {
                const std::size_t idx = static_cast<std::size_t>(g) * kCtx + static_cast<std::size_t>(s);
                const double diff = std::abs(static_cast<double>(logits_mix[idx]) - static_cast<double>(logits_ref[idx]));
                if (diff > static_cast<double>(tau)) ++hn.hn4_mixed_sibling_violations;
            }
        }
        hn.hn4_mixed_nan_q_sibling_ok =
            (!ok_mix) && std::isnan(out_qnan[0]) && sib_fin && (hn.hn4_mixed_sibling_violations == 0u);
    }

    // -----------------------------------------------------------------------
    // HN-5: LITHE zero-basis mode (dense_basis_bytes == 0, 0 violations across all ctx=512 heads)
    // -----------------------------------------------------------------------
    hn.hn5_dense_basis_bytes = lithe_512.agg_stats.dense_basis_bytes;
    hn.hn5_lithe_logit_violations = lithe_512.logit_violations;
    hn.hn5_lithe_max_logit_err = lithe_512.max_logit_err;
    hn.hn5_lithe_lipschitz_ok = lithe_512.lipschitz_ok;
    hn.hn5_lithe_tau0_exact =
        (lithe_512.tau0_body_skips == 0u) &&
        (lithe_512.tau0_max_logit_err < 1e-5) &&
        (lithe_512.tau0_max_attn_err < 1e-5);

    return hn;
}

struct DefectRegressions {
    // Reg-1: copy_slot replicating seed_kv_for_bench(512) with sink=4, recency_tail=32, seed_n=16
    uint64_t seed512_keys_tail_fp16 = 0;
    uint64_t seed512_keys_sink_fp16 = 0;
    uint64_t seed512_corrupt_rejected = 0;
    uint64_t seed512_logit_violations = 0;
    double seed512_tau0_max_logit_err = 0.0;
    double seed512_tau0_max_attn_err = 0.0;
    uint64_t seed512_tau0_body_skips = 0;
    bool seed512_ok = false;

    // Reg-2: cross-zone copy_slot (sink=16, seed_n=16 -> body, plus body -> sink)
    uint64_t xzone_keys_sink_fp16 = 0;
    uint64_t xzone_keys_tail_fp16 = 0;
    uint64_t xzone_corrupt_rejected = 0;
    uint64_t xzone_logit_violations = 0;
    double xzone_tau0_max_logit_err = 0.0;
    double xzone_tau0_max_attn_err = 0.0;
    bool xzone_out_all_finite = false;
    bool xzone_body_to_sink_ok = false;

    // Reg-3: n_q_per_kv = 20 (> kStackMaxQ = 16 -> exercises 64B-aligned heap_acc path!)
    uint64_t heap20_logit_violations = 0;
    uint64_t heap20_corrupt_rejected = 0;
    double heap20_tau0_max_logit_err = 0.0;
    double heap20_tau0_max_attn_err = 0.0;
    uint64_t heap20_tau0_body_skips = 0;
    bool heap20_ok = false;
};

DefectRegressions run_defect_regressions(
    float tau,
    const std::vector<double>& D_rope,
    const std::vector<float>& k_all,
    const std::vector<float>& k_hat_all,
    const std::vector<float>& v_all,
    const std::vector<float>& q_step_512
) {
    DefectRegressions reg{};

    // -----------------------------------------------------------------------
    // Reg-1: seed_kv_for_bench(512) with sink=4, recency_tail=32, seed_n=16
    // -----------------------------------------------------------------------
    {
        constexpr int kCtx = 512;
        constexpr int kSink = 4;
        constexpr int kTail = 32;
        constexpr int kSeedN = 16;

        CertifiedKvCacheConfig cfg{};
        cfg.num_kv_heads = 1;
        cfg.head_dim = kCertHeadDim;
        cfg.max_ctx = kCtx;
        cfg.sink_tokens = kSink;
        cfg.recency_tail = kTail;
        cfg.tau = tau;
        cfg.use_lithe_zero_basis = false;
        cfg.zipback_profile = ZipBackProfile::BF16_OR_FP16;
        cfg.k_approx_bytes = kDefaultEzLattice2KBytes;

        CertifiedKvLayerCache cache(cfg);
        cache.set_basis_dense(0, D_rope.data());

        std::vector<uint16_t> k_ref(static_cast<std::size_t>(kCtx) * kCertHeadDim);
        std::vector<uint16_t> v_ref(static_cast<std::size_t>(kCtx) * kCertHeadDim);

        for (int p = 0; p < kSeedN; ++p) {
            const std::size_t off = static_cast<std::size_t>(p) * kCertHeadDim;
            (void)cache.append_kv(0, p, k_all.data() + off, k_hat_all.data() + off, v_all.data() + off);
            for (int j = 0; j < kCertHeadDim; ++j) {
                k_ref[off + static_cast<std::size_t>(j)] = float_to_fp16_rne(k_all[off + static_cast<std::size_t>(j)]);
                v_ref[off + static_cast<std::size_t>(j)] = float_to_fp16_rne(v_all[off + static_cast<std::size_t>(j)]);
            }
        }
        const int src_lo = std::min(kSink, kSeedN - 1);
        const int src_span = std::max(1, kSeedN - src_lo);
        for (int p = kSeedN; p < kCtx; ++p) {
            const int src_p = src_lo + ((p - kSeedN) % src_span);
            cache.copy_slot(0, src_p, p);
            std::memcpy(
                k_ref.data() + static_cast<std::size_t>(p) * kCertHeadDim,
                k_ref.data() + static_cast<std::size_t>(src_p) * kCertHeadDim,
                kFp16KeyBytes
            );
            std::memcpy(
                v_ref.data() + static_cast<std::size_t>(p) * kCertHeadDim,
                v_ref.data() + static_cast<std::size_t>(src_p) * kCertHeadDim,
                kFp16KeyBytes
            );
        }

        const float* q1 = q_step_512.data();
        float out_f[kCertHeadDim]{};
        float out_r[kCertHeadDim]{};
        float out_t0[kCertHeadDim]{};
        std::vector<float> l_f(kCtx), l_r(kCtx), l_t0(kCtx);
        CertifiedKvStepStats st{}, st0{};
        const bool ok_f = cache.attention_step_ezlattice_keywi_zipback(0, q1, 1, kCtx, tau, out_f, st, l_f.data());
        const bool ok_0 = cache.attention_step_ezlattice_keywi_zipback(0, q1, 1, kCtx, 0.0f, out_t0, st0, l_t0.data());
        attention_step_fp16_reference(q1, 1, k_ref.data(), v_ref.data(), kCtx, ZipBackProfile::BF16_OR_FP16, out_r, l_r.data());

        reg.seed512_keys_tail_fp16 = st.keys_tail_fp16;
        reg.seed512_keys_sink_fp16 = st.keys_sink_fp16;
        reg.seed512_corrupt_rejected = st.fallback_corrupt_rejected + st0.fallback_corrupt_rejected;
        reg.seed512_tau0_body_skips = st0.keys_body_skipped;
        for (int s = 0; s < kCtx; ++s) {
            const double df = std::abs(static_cast<double>(l_f[static_cast<std::size_t>(s)]) - static_cast<double>(l_r[static_cast<std::size_t>(s)]));
            if (df > static_cast<double>(tau)) ++reg.seed512_logit_violations;
            const double d0 = std::abs(static_cast<double>(l_t0[static_cast<std::size_t>(s)]) - static_cast<double>(l_r[static_cast<std::size_t>(s)]));
            reg.seed512_tau0_max_logit_err = std::max(reg.seed512_tau0_max_logit_err, d0);
        }
        for (int j = 0; j < kCertHeadDim; ++j) {
            reg.seed512_tau0_max_attn_err = std::max(
                reg.seed512_tau0_max_attn_err,
                std::abs(static_cast<double>(out_t0[j]) - static_cast<double>(out_r[j]))
            );
        }
        reg.seed512_ok = ok_f && ok_0 &&
                         (st.keys_tail_fp16 == static_cast<uint64_t>(kTail)) &&
                         (st.keys_sink_fp16 == static_cast<uint64_t>(kSink)) &&
                         (reg.seed512_corrupt_rejected == 0u) &&
                         (reg.seed512_logit_violations == 0u) &&
                         (reg.seed512_tau0_body_skips == 0u) &&
                         (reg.seed512_tau0_max_logit_err < 1e-5) &&
                         (reg.seed512_tau0_max_attn_err < 1e-5);
    }

    // -----------------------------------------------------------------------
    // Reg-2: cross-zone copy_slot (sink=16, seed_n=16 -> body, plus body -> sink)
    // -----------------------------------------------------------------------
    {
        constexpr int kCtx = 128;
        constexpr int kSink = 16;
        constexpr int kTail = 32;
        constexpr int kSeedN = 16;

        CertifiedKvCacheConfig cfg{};
        cfg.num_kv_heads = 1;
        cfg.head_dim = kCertHeadDim;
        cfg.max_ctx = kCtx;
        cfg.sink_tokens = kSink;
        cfg.recency_tail = kTail;
        cfg.tau = tau;
        cfg.use_lithe_zero_basis = false;
        cfg.zipback_profile = ZipBackProfile::BF16_OR_FP16;
        cfg.k_approx_bytes = kDefaultEzLattice2KBytes;

        CertifiedKvLayerCache cache(cfg);
        cache.set_basis_dense(0, D_rope.data());

        std::vector<uint16_t> k_ref(static_cast<std::size_t>(kCtx) * kCertHeadDim);
        std::vector<uint16_t> v_ref(static_cast<std::size_t>(kCtx) * kCertHeadDim);

        for (int p = 0; p < kSeedN; ++p) {
            const std::size_t off = static_cast<std::size_t>(p) * kCertHeadDim;
            (void)cache.append_kv(0, p, k_all.data() + off, k_hat_all.data() + off, v_all.data() + off);
            for (int j = 0; j < kCertHeadDim; ++j) {
                k_ref[off + static_cast<std::size_t>(j)] = float_to_fp16_rne(k_all[off + static_cast<std::size_t>(j)]);
                v_ref[off + static_cast<std::size_t>(j)] = float_to_fp16_rne(v_all[off + static_cast<std::size_t>(j)]);
            }
        }
        // Copy sink position 15 (< sink_tokens=16) into body positions 16..127 (>= sink_tokens)
        for (int p = kSeedN; p < kCtx; ++p) {
            cache.copy_slot(0, 15, p);
            std::memcpy(
                k_ref.data() + static_cast<std::size_t>(p) * kCertHeadDim,
                k_ref.data() + static_cast<std::size_t>(15) * kCertHeadDim,
                kFp16KeyBytes
            );
            std::memcpy(
                v_ref.data() + static_cast<std::size_t>(p) * kCertHeadDim,
                v_ref.data() + static_cast<std::size_t>(15) * kCertHeadDim,
                kFp16KeyBytes
            );
        }

        const float* q1 = q_step_512.data();
        float out_f[kCertHeadDim]{};
        float out_r[kCertHeadDim]{};
        float out_t0[kCertHeadDim]{};
        std::vector<float> l_f(kCtx), l_r(kCtx), l_t0(kCtx);
        CertifiedKvStepStats st{}, st0{};
        const bool ok_f = cache.attention_step_ezlattice_keywi_zipback(0, q1, 1, kCtx, tau, out_f, st, l_f.data());
        const bool ok_0 = cache.attention_step_ezlattice_keywi_zipback(0, q1, 1, kCtx, 0.0f, out_t0, st0, l_t0.data());
        attention_step_fp16_reference(q1, 1, k_ref.data(), v_ref.data(), kCtx, ZipBackProfile::BF16_OR_FP16, out_r, l_r.data());

        reg.xzone_keys_sink_fp16 = st.keys_sink_fp16;
        reg.xzone_keys_tail_fp16 = st.keys_tail_fp16;
        reg.xzone_corrupt_rejected = st.fallback_corrupt_rejected + st0.fallback_corrupt_rejected;
        bool all_fin = ok_f && ok_0;
        for (int j = 0; j < kCertHeadDim; ++j) {
            if (!std::isfinite(out_f[j]) || !std::isfinite(out_t0[j])) all_fin = false;
            reg.xzone_tau0_max_attn_err = std::max(
                reg.xzone_tau0_max_attn_err,
                std::abs(static_cast<double>(out_t0[j]) - static_cast<double>(out_r[j]))
            );
        }
        for (int s = 0; s < kCtx; ++s) {
            const double df = std::abs(static_cast<double>(l_f[static_cast<std::size_t>(s)]) - static_cast<double>(l_r[static_cast<std::size_t>(s)]));
            if (df > static_cast<double>(tau)) ++reg.xzone_logit_violations;
            const double d0 = std::abs(static_cast<double>(l_t0[static_cast<std::size_t>(s)]) - static_cast<double>(l_r[static_cast<std::size_t>(s)]));
            reg.xzone_tau0_max_logit_err = std::max(reg.xzone_tau0_max_logit_err, d0);
        }
        reg.xzone_out_all_finite = all_fin;

        // Also test body -> sink (from an evicted body slot pos=20 into sink slot pos=0!)
        cache.copy_slot(0, 20, 0);
        CertifiedKvStepStats st_b2s{};
        const bool ok_b2s = cache.attention_step_ezlattice_keywi_zipback(0, q1, 1, kCtx, 0.0f, out_t0, st_b2s);
        reg.xzone_body_to_sink_ok =
            ok_b2s && cache.is_key_valid(0, 0) && (st_b2s.fallback_corrupt_rejected == 0u);
    }

    // -----------------------------------------------------------------------
    // Reg-3: n_q_per_kv = 20 (> kStackMaxQ = 16 -> exercises heap_acc path!)
    // -----------------------------------------------------------------------
    {
        constexpr int kCtx = 512;
        constexpr int kNq = 20;

        CertifiedKvCacheConfig cfg{};
        cfg.num_kv_heads = 1;
        cfg.head_dim = kCertHeadDim;
        cfg.max_ctx = kCtx;
        cfg.sink_tokens = 4;
        cfg.recency_tail = 32;
        cfg.tau = tau;
        cfg.use_lithe_zero_basis = false;
        cfg.zipback_profile = ZipBackProfile::BF16_OR_FP16;
        cfg.k_approx_bytes = kDefaultEzLattice2KBytes;

        CertifiedKvLayerCache cache(cfg);
        cache.set_basis_dense(0, D_rope.data());

        std::vector<uint16_t> k_ref(static_cast<std::size_t>(kCtx) * kCertHeadDim);
        std::vector<uint16_t> v_ref(static_cast<std::size_t>(kCtx) * kCertHeadDim);
        for (int p = 0; p < kCtx; ++p) {
            const std::size_t off = static_cast<std::size_t>(p) * kCertHeadDim;
            (void)cache.append_kv(0, p, k_all.data() + off, k_hat_all.data() + off, v_all.data() + off);
            for (int j = 0; j < kCertHeadDim; ++j) {
                k_ref[off + static_cast<std::size_t>(j)] = float_to_fp16_rne(k_all[off + static_cast<std::size_t>(j)]);
                v_ref[off + static_cast<std::size_t>(j)] = float_to_fp16_rne(v_all[off + static_cast<std::size_t>(j)]);
            }
        }

        // Build 20 distinct query heads (first 20 heads from q_step_512 across all 28 Q heads)
        std::vector<float> q20(
            q_step_512.begin(),
            q_step_512.begin() + static_cast<std::ptrdiff_t>(kNq * kCertHeadDim)
        );
        std::vector<float> out_f(static_cast<std::size_t>(kNq) * kCertHeadDim);
        std::vector<float> out_r(static_cast<std::size_t>(kNq) * kCertHeadDim);
        std::vector<float> out_t0(static_cast<std::size_t>(kNq) * kCertHeadDim);
        std::vector<float> l_f(static_cast<std::size_t>(kNq) * kCtx);
        std::vector<float> l_r(static_cast<std::size_t>(kNq) * kCtx);
        std::vector<float> l_t0(static_cast<std::size_t>(kNq) * kCtx);

        CertifiedKvStepStats st{}, st0{};
        const bool ok_f = cache.attention_step_ezlattice_keywi_zipback(0, q20.data(), kNq, kCtx, tau, out_f.data(), st, l_f.data());
        const bool ok_0 = cache.attention_step_ezlattice_keywi_zipback(0, q20.data(), kNq, kCtx, 0.0f, out_t0.data(), st0, l_t0.data());
        attention_step_fp16_reference(q20.data(), kNq, k_ref.data(), v_ref.data(), kCtx, ZipBackProfile::BF16_OR_FP16, out_r.data(), l_r.data());

        reg.heap20_corrupt_rejected = st.fallback_corrupt_rejected + st0.fallback_corrupt_rejected;
        reg.heap20_tau0_body_skips = st0.keys_body_skipped;
        for (std::size_t i = 0; i < l_f.size(); ++i) {
            const double df = std::abs(static_cast<double>(l_f[i]) - static_cast<double>(l_r[i]));
            if (df > static_cast<double>(tau)) ++reg.heap20_logit_violations;
            const double d0 = std::abs(static_cast<double>(l_t0[i]) - static_cast<double>(l_r[i]));
            reg.heap20_tau0_max_logit_err = std::max(reg.heap20_tau0_max_logit_err, d0);
        }
        bool fin20 = ok_f && ok_0;
        for (std::size_t i = 0; i < out_f.size(); ++i) {
            if (!std::isfinite(out_f[i]) || !std::isfinite(out_t0[i])) fin20 = false;
            reg.heap20_tau0_max_attn_err = std::max(
                reg.heap20_tau0_max_attn_err,
                std::abs(static_cast<double>(out_t0[i]) - static_cast<double>(out_r[i]))
            );
        }
        reg.heap20_ok = fin20 &&
                        (reg.heap20_corrupt_rejected == 0u) &&
                        (reg.heap20_logit_violations == 0u) &&
                        (reg.heap20_tau0_body_skips == 0u) &&
                        (reg.heap20_tau0_max_logit_err < 1e-5) &&
                        (reg.heap20_tau0_max_attn_err < 1e-5);
    }

    return reg;
}

void print_regime_json(const RegimeMetrics& rm) {
    std::cout << "{"
              << "\"ctx\":" << rm.ctx << ","
              << "\"use_lithe_zero_basis\":" << (rm.use_lithe ? "true" : "false") << ","
              << "\"tau\":" << rm.tau << ","
              << "\"total_pairs\":" << rm.total_pairs << ","
              << "\"logit_violations\":" << rm.logit_violations << ","
              << "\"max_logit_err\":" << rm.max_logit_err << ","
              << "\"max_sink_tail_logit_err\":" << rm.max_sink_tail_logit_err << ","
              << "\"max_attn_out_err\":" << rm.max_attn_out_err << ","
              << "\"lipschitz_attn_bound\":" << rm.lipschitz_attn_bound << ","
              << "\"lipschitz_ok\":" << (rm.lipschitz_ok ? "true" : "false") << ","
              << "\"tau0_max_logit_err\":" << rm.tau0_max_logit_err << ","
              << "\"tau0_max_attn_err\":" << rm.tau0_max_attn_err << ","
              << "\"tau0_body_skips\":" << rm.tau0_body_skips << ","
              << "\"keys_total\":" << rm.agg_stats.keys_total << ","
              << "\"keys_sink_fp16\":" << rm.agg_stats.keys_sink_fp16 << ","
              << "\"keys_tail_fp16\":" << rm.agg_stats.keys_tail_fp16 << ","
              << "\"keys_body_skipped\":" << rm.agg_stats.keys_body_skipped << ","
              << "\"keys_body_fallback_zipback\":" << rm.agg_stats.keys_body_fallback_zipback << ","
              << "\"fallback_corrupt_rejected\":" << rm.agg_stats.fallback_corrupt_rejected << ","
              << "\"unique_fallback_decodes\":" << rm.agg_stats.unique_fallback_decodes << ","
              << "\"dense_basis_bytes\":" << rm.agg_stats.dense_basis_bytes << ","
              << "\"bytes_read_fused\":" << rm.agg_stats.bytes_read_fused << ","
              << "\"bytes_read_fp16_baseline\":" << rm.agg_stats.bytes_read_fp16_baseline << ","
              << "\"bytes_saved_pct\":" << rm.bytes_saved_pct << ","
              << "\"max_cert_eps\":" << rm.agg_stats.max_cert_eps << ","
              << "\"skip_rate_body\":" << rm.agg_stats.skip_rate_body << ","
              << "\"fused_us_per_step\":" << rm.fused_us_per_step << ","
              << "\"fp16_us_per_step\":" << rm.fp16_us_per_step << ","
              << "\"fused_ns_per_pair\":" << rm.fused_ns_per_pair << ","
              << "\"fp16_ns_per_pair\":" << rm.fp16_ns_per_pair
              << "}";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: kv_cert_harness <workload.bin> <bench_iters>\n";
        return 2;
    }
    const std::string in_path = argv[1];
    const int bench_iters = std::max(1, std::atoi(argv[2]));

    std::ifstream in(in_path, std::ios::binary);
    if (!in) {
        std::cerr << "Failed to open workload: " << in_path << "\n";
        return 3;
    }

    int32_t num_kv_heads = 0;
    int32_t gqa_rep = 0;
    int32_t max_ctx = 0;
    int32_t sink_tokens = 0;
    int32_t recency_tail = 0;
    float tau = 0.45f;
    if (!read_exact(in, &num_kv_heads, 1) || !read_exact(in, &gqa_rep, 1) ||
        !read_exact(in, &max_ctx, 1) || !read_exact(in, &sink_tokens, 1) ||
        !read_exact(in, &recency_tail, 1) || !read_exact(in, &tau, 1)) {
        std::cerr << "Failed reading header\n";
        return 4;
    }

    const std::size_t h_kv_u = static_cast<std::size_t>(num_kv_heads);
    const std::size_t max_c_u = static_cast<std::size_t>(max_ctx);
    const std::size_t gqa_u = static_cast<std::size_t>(gqa_rep);

    std::vector<double> D_rope(h_kv_u * kCertHeadDim * kDirs24);
    std::vector<uint8_t> lithe_pairs(h_kv_u * kPairs12);
    std::vector<float> mu_k_pre(h_kv_u * kCertHeadDim);
    std::vector<uint8_t> perm_pairs(h_kv_u * 64u);
    std::vector<float> rope_cos(max_c_u * 64u);
    std::vector<float> rope_sin(max_c_u * 64u);
    std::vector<float> k_all(h_kv_u * max_c_u * kCertHeadDim);
    std::vector<float> v_all(h_kv_u * max_c_u * kCertHeadDim);
    std::vector<float> q_step_512(h_kv_u * gqa_u * kCertHeadDim);
    std::vector<float> q_step_2048(h_kv_u * gqa_u * kCertHeadDim);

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

    // Quantize all H_kv x max_ctx keys through exact 31 B EZ-Lattice2-64B K-codec on CPU!
    std::vector<float> k_hat_all(k_all.size());
    for (int kh = 0; kh < num_kv_heads; ++kh) {
        const float* mu_h = mu_k_pre.data() + static_cast<std::size_t>(kh) * kCertHeadDim;
        const uint8_t* perm_h = perm_pairs.data() + static_cast<std::size_t>(kh) * 64u;
        for (int pos = 0; pos < max_ctx; ++pos) {
            const std::size_t off =
                (static_cast<std::size_t>(kh) * max_c_u + static_cast<std::size_t>(pos)) * kCertHeadDim;
            quantize_ezlattice2_k_31b(
                k_all.data() + off,
                mu_h,
                perm_h,
                rope_cos.data() + static_cast<std::size_t>(pos) * 64u,
                rope_sin.data() + static_cast<std::size_t>(pos) * 64u,
                k_hat_all.data() + off
            );
        }
    }

    // Run full Qwen2.5-7B-like GQA regimes (H_q=28, H_kv=4, d=128)
    const RegimeMetrics m_rope_512 = run_gqa_regime(
        num_kv_heads, gqa_rep, 512, sink_tokens, recency_tail, tau, false, bench_iters,
        D_rope, lithe_pairs, k_all, k_hat_all, v_all, q_step_512, max_ctx
    );
    const RegimeMetrics m_rope_2048 = run_gqa_regime(
        num_kv_heads, gqa_rep, 2048, sink_tokens, recency_tail, tau, false, std::max(5, bench_iters / 2),
        D_rope, lithe_pairs, k_all, k_hat_all, v_all, q_step_2048, max_ctx
    );
    const RegimeMetrics m_lithe_512 = run_gqa_regime(
        num_kv_heads, gqa_rep, 512, sink_tokens, recency_tail, tau, true, bench_iters,
        D_rope, lithe_pairs, k_all, k_hat_all, v_all, q_step_512, max_ctx
    );

    const HardNegatives hn = run_hard_negatives(
        num_kv_heads, gqa_rep, sink_tokens, recency_tail, tau,
        D_rope, k_all, k_hat_all, v_all, q_step_512, max_ctx,
        m_lithe_512, m_rope_512.first_fallback_kh, m_rope_512.first_fallback_pos
    );
    const DefectRegressions reg = run_defect_regressions(
        tau, D_rope, k_all, k_hat_all, v_all, q_step_512
    );

    std::cout << std::fixed << std::setprecision(8)
              << "{"
              << "\"avx512_enabled\":" << (SPHERELUT_KVCERT_HAS_AVX512 ? "true" : "false") << ","
              << "\"sizeof_KeyWiMeta24\":" << sizeof(KeyWiMeta24) << ","
              << "\"num_q_heads\":" << (num_kv_heads * gqa_rep) << ","
              << "\"num_kv_heads\":" << num_kv_heads << ","
              << "\"head_dim\":" << kCertHeadDim << ","
              << "\"sink_tokens\":" << sink_tokens << ","
              << "\"recency_tail\":" << recency_tail << ","
              << "\"rope_ctx512\":";
    print_regime_json(m_rope_512);
    std::cout << ",\"rope_ctx2048\":";
    print_regime_json(m_rope_2048);
    std::cout << ",\"lithe_ctx512\":";
    print_regime_json(m_lithe_512);
    std::cout << ",\"hard_negatives\":{"
              << "\"hn1_corrupt_tau045_detected\":" << (hn.hn1_corrupt_tau045_detected ? "true" : "false") << ","
              << "\"hn1_corrupt_tau045_rejected\":" << hn.hn1_corrupt_tau045_rejected << ","
              << "\"hn1_corrupt_tau045_out_finite\":" << (hn.hn1_corrupt_tau045_out_finite ? "true" : "false") << ","
              << "\"hn1_corrupt_tau0_detected\":" << (hn.hn1_corrupt_tau0_detected ? "true" : "false") << ","
              << "\"hn1_corrupt_tau0_rejected\":" << hn.hn1_corrupt_tau0_rejected << ","
              << "\"hn2_tau0_zero_skips_exact\":" << (hn.hn2_tau0_zero_skips_exact ? "true" : "false") << ","
              << "\"hn2_neg_nan_inf_tau_zero_skips\":" << (hn.hn2_neg_nan_inf_tau_zero_skips ? "true" : "false") << ","
              << "\"hn3_nan_key_append_failed_closed\":" << (hn.hn3_nan_key_append_failed_closed ? "true" : "false") << ","
              << "\"hn3_nan_key_meta_sentinel\":" << (hn.hn3_nan_key_meta_sentinel ? "true" : "false") << ","
              << "\"hn3_gamma_d_unpoisoned\":" << (hn.hn3_gamma_d_unpoisoned ? "true" : "false") << ","
              << "\"hn3_nan_key_rejected\":" << hn.hn3_nan_key_rejected << ","
              << "\"hn3_sibling_logit_violations\":" << hn.hn3_sibling_logit_violations << ","
              << "\"hn3_sibling_skip_rate\":" << hn.hn3_sibling_skip_rate << ","
              << "\"hn3_attn_out_all_finite\":" << (hn.hn3_attn_out_all_finite ? "true" : "false") << ","
              << "\"hn3_attn_out_err_vs_clean_ref\":" << hn.hn3_attn_out_err_vs_clean_ref << ","
              << "\"hn3_lipschitz_ok\":" << (hn.hn3_lipschitz_ok ? "true" : "false") << ","
              << "\"hn4_all_nan_q_zero_skips\":" << (hn.hn4_all_nan_q_zero_skips ? "true" : "false") << ","
              << "\"hn4_mixed_nan_q_sibling_ok\":" << (hn.hn4_mixed_nan_q_sibling_ok ? "true" : "false") << ","
              << "\"hn4_mixed_sibling_violations\":" << hn.hn4_mixed_sibling_violations << ","
              << "\"hn5_dense_basis_bytes\":" << hn.hn5_dense_basis_bytes << ","
              << "\"hn5_lithe_logit_violations\":" << hn.hn5_lithe_logit_violations << ","
              << "\"hn5_lithe_max_logit_err\":" << hn.hn5_lithe_max_logit_err << ","
              << "\"hn5_lithe_lipschitz_ok\":" << (hn.hn5_lithe_lipschitz_ok ? "true" : "false") << ","
              << "\"hn5_lithe_tau0_exact\":" << (hn.hn5_lithe_tau0_exact ? "true" : "false")
              << "},\"regressions\":{"
              << "\"seed512_keys_tail_fp16\":" << reg.seed512_keys_tail_fp16 << ","
              << "\"seed512_keys_sink_fp16\":" << reg.seed512_keys_sink_fp16 << ","
              << "\"seed512_corrupt_rejected\":" << reg.seed512_corrupt_rejected << ","
              << "\"seed512_logit_violations\":" << reg.seed512_logit_violations << ","
              << "\"seed512_tau0_max_logit_err\":" << reg.seed512_tau0_max_logit_err << ","
              << "\"seed512_tau0_max_attn_err\":" << reg.seed512_tau0_max_attn_err << ","
              << "\"seed512_tau0_body_skips\":" << reg.seed512_tau0_body_skips << ","
              << "\"seed512_ok\":" << (reg.seed512_ok ? "true" : "false") << ","
              << "\"xzone_keys_sink_fp16\":" << reg.xzone_keys_sink_fp16 << ","
              << "\"xzone_keys_tail_fp16\":" << reg.xzone_keys_tail_fp16 << ","
              << "\"xzone_corrupt_rejected\":" << reg.xzone_corrupt_rejected << ","
              << "\"xzone_logit_violations\":" << reg.xzone_logit_violations << ","
              << "\"xzone_tau0_max_logit_err\":" << reg.xzone_tau0_max_logit_err << ","
              << "\"xzone_tau0_max_attn_err\":" << reg.xzone_tau0_max_attn_err << ","
              << "\"xzone_out_all_finite\":" << (reg.xzone_out_all_finite ? "true" : "false") << ","
              << "\"xzone_body_to_sink_ok\":" << (reg.xzone_body_to_sink_ok ? "true" : "false") << ","
              << "\"heap20_logit_violations\":" << reg.heap20_logit_violations << ","
              << "\"heap20_corrupt_rejected\":" << reg.heap20_corrupt_rejected << ","
              << "\"heap20_tau0_max_logit_err\":" << reg.heap20_tau0_max_logit_err << ","
              << "\"heap20_tau0_max_attn_err\":" << reg.heap20_tau0_max_attn_err << ","
              << "\"heap20_tau0_body_skips\":" << reg.heap20_tau0_body_skips << ","
              << "\"heap20_ok\":" << (reg.heap20_ok ? "true" : "false")
              << "}}\n";
    return 0;
}
"""

CPP_DECODE_LINKAGE_PROBE = r"""
#include "spherelut_avx512_decode.hpp"

#include <iostream>

int main() {
    slm::RunOptions opts;
    opts.kv_mode = "ezlattice_keywi_zipback";
    opts.max_context = 512;
    opts.num_threads = 2;

    // Verify SpinThreadPool & CpuAvx512Engine symbols link cleanly without GPU!
    slm::SpinThreadPool pool(2);
    int sum = 0;
    int parts[2] = {0, 0};
    pool.parallel_for([&](int tid, int nt) {
        parts[tid] = tid + nt;
    });
    sum = parts[0] + parts[1];

    // Verify method pointer types on CpuAvx512Engine for v2.4 certified KV telemetry & tau control
    using StatsFn = const spherelut::kv_cert::CertifiedKvStepStats& (slm::CpuAvx512Engine::*)() const;
    using SetTauFn = void (slm::CpuAvx512Engine::*)(float);
    StatsFn p_stats = &slm::CpuAvx512Engine::kv_cert_stats;
    SetTauFn p_tau = &slm::CpuAvx512Engine::set_kv_cert_tau;
    if (p_stats == nullptr || p_tau == nullptr || sum != 5) {
        return 1;
    }
    std::cout << "{\"decode_linkage_ok\":true,\"kv_mode\":\"" << opts.kv_mode
              << "\",\"sizeof_CpuAvx512Engine\":" << sizeof(slm::CpuAvx512Engine)
              << ",\"spin_pool_sum\":" << sum << "}\n";
    return 0;
}
"""


def _safe_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["HIPPO_TELEMETRY"] = "0"
    env["CONNECTOME_DISABLE_LEDGER"] = "1"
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


def _compile_kv_cert_harness(build_dir: Path) -> tuple[Path, str, int]:
    src = build_dir / "kv_cert_harness.cpp"
    src.write_text(CPP_KV_CERT_HARNESS.lstrip("\n"), encoding="utf-8", newline="\n")
    exe = build_dir / ("kv_cert_harness.exe" if os.name == "nt" else "kv_cert_harness")

    vcvars = _discover_vcvars64() if os.name == "nt" else None
    if vcvars is not None:
        obj_dir = build_dir / "obj_cert"
        obj_dir.mkdir(parents=True, exist_ok=True)
        bat = build_dir / "build_kv_cert.bat"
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

    raise RuntimeError("No C++20 compiler found")


def _compile_decode_linkage_probe(build_dir: Path) -> tuple[Path, str, int]:
    src = build_dir / "decode_linkage_probe.cpp"
    src.write_text(CPP_DECODE_LINKAGE_PROBE.lstrip("\n"), encoding="utf-8", newline="\n")
    exe = build_dir / ("decode_linkage_probe.exe" if os.name == "nt" else "decode_linkage_probe")
    decode_cpp = RUNTIME_DIR / "spherelut_avx512_decode.cpp"

    vcvars = _discover_vcvars64() if os.name == "nt" else None
    if vcvars is not None:
        obj_dir = build_dir / "obj_decode"
        obj_dir.mkdir(parents=True, exist_ok=True)
        bat = build_dir / "build_decode_probe.bat"
        bat.write_text(
            "@echo off\n"
            f'call "{vcvars}" >nul || exit /b 1\n'
            f'cl /nologo /O2 /arch:AVX512 /std:c++20 /EHsc /W3 /WX '
            f'/I"{RUNTIME_DIR}" /Fo"{obj_dir}\\\\" /Fe"{exe}" "{src}" "{decode_cpp}"\n',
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
        assert proc.returncode == 0, f"CpuAvx512Engine compile/link failed:\n{combined}"
        assert warn_count == 0, f"Unexpected CpuAvx512Engine warnings ({warn_count}):\n{combined}"
        assert exe.is_file()
        return exe, "msvc_cl_avx512_w3_wx", warn_count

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
                    "-mavx512vl",
                    "-mf16c",
                    "-Wall",
                    "-Werror",
                    f"-I{RUNTIME_DIR}",
                    str(src),
                    str(decode_cpp),
                    "-pthread",
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
                env=_safe_env(),
                check=False,
            )
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            assert proc.returncode == 0, f"{compiler} decode link failed:\n{combined}"
            assert exe.is_file()
            return exe, f"{compiler}_avx512_werror", 0

    raise RuntimeError("No C++20 compiler found")


def _apply_rope_np(x: np.ndarray, cos_t: np.ndarray, sin_t: np.ndarray) -> np.ndarray:
    """Apply exact half-split RoPE rotation on last dim `d = 128`."""
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    return np.concatenate([x0 * cos_t - x1 * sin_t, x1 * cos_t + x0 * sin_t], axis=-1)


def _build_qwen25_gqa_workload(
    *,
    seed: int = 20261230,
    num_kv_heads: int = H_KV,
    gqa_rep: int = GQA_REP,
    max_ctx: int = 2048,
    shift_mix: float = 0.10,
) -> dict[str, np.ndarray]:
    """Synthesize Qwen2.5-7B-like anisotropic post-RoPE GQA KV + query workload on CPU."""
    rng = np.random.default_rng(seed)
    half = HEAD_DIM // 2

    inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, HEAD_DIM, 2, dtype=np.float64) / float(HEAD_DIM)))
    pos_all = np.arange(max_ctx + 1, dtype=np.float64)
    ang = np.outer(pos_all, inv_freq)
    rope_cos_all = np.cos(ang)  # [max_ctx + 1, 64]
    rope_sin_all = np.sin(ang)

    D_rope = np.zeros((num_kv_heads, HEAD_DIM, 24), dtype=np.float64)
    lithe_pairs = np.zeros((num_kv_heads, 12), dtype=np.uint8)
    mu_k_pre = np.zeros((num_kv_heads, HEAD_DIM), dtype=np.float32)
    perm_pairs = np.zeros((num_kv_heads, half), dtype=np.uint8)
    k_all = np.zeros((num_kv_heads, max_ctx, HEAD_DIM), dtype=np.float32)
    v_all = np.zeros((num_kv_heads, max_ctx, HEAD_DIM), dtype=np.float32)
    q_step_512 = np.zeros((num_kv_heads, gqa_rep, HEAD_DIM), dtype=np.float32)
    q_step_2048 = np.zeros((num_kv_heads, gqa_rep, HEAD_DIM), dtype=np.float32)

    for kh in range(num_kv_heads):
        # Exact canonical SphereLUT v2.3/v2.4 Qwen2.5/Qwen3 anisotropic post-QK-RMSNorm spectrum
        # (matching `scripts/w69_keywi_kv_cert_stage0.py::synthesize_anisotropic_ezkv_workload`)
        pair_order = rng.permutation(half)
        pair_stds = np.empty(half, dtype=np.float64)
        for rank, pid in enumerate(pair_order):
            if rank < 8:
                pair_stds[pid] = 2.1 * (0.93**rank)
            elif rank < 32:
                pair_stds[pid] = 0.72 * (0.97 ** (rank - 8))
            else:
                pair_stds[pid] = 0.30 * (0.985 ** (rank - 32))
        ch_stds = np.concatenate([pair_stds, pair_stds], axis=0)

        mu_h = rng.standard_normal(HEAD_DIM) * (0.65 * ch_stds)
        k_pre = mu_h[None, :] + rng.standard_normal((max_ctx, HEAD_DIM)) * ch_stds[None, :]

        # Rank pairs by pre-RoPE energy (exact EZ-Lattice2-64B calibration ordering)
        k_centered = k_pre - np.mean(k_pre[:256], axis=0, keepdims=True)
        pair_var = np.var(k_centered[:, :half], axis=0) + np.var(k_centered[:, half:], axis=0)
        perm_h = np.argsort(-pair_var, kind="stable").astype(np.uint8)

        k_post = _apply_rope_np(k_pre, rope_cos_all[:max_ctx], rope_sin_all[:max_ctx])

        # Anisotropic attention head query subspace weighted toward low-frequency RoPE pairs
        subspace_rank = 12
        iso_noise_std = 0.08
        freq_weight = np.linspace(0.35, 1.45, half)
        w_dim = np.concatenate([freq_weight, freq_weight])
        u_sub, _ = np.linalg.qr(rng.standard_normal((HEAD_DIM, subspace_rank)) * w_dim[:, None], mode="reduced")
        u_shift, _ = np.linalg.qr(rng.standard_normal((HEAD_DIM, subspace_rank)), mode="reduced")
        sv_q = np.geomspace(2.2, 0.55, subspace_rank)

        z_pref = rng.standard_normal((256, subspace_rank)) * sv_q[None, :]
        q_pref_pre = z_pref @ u_sub.T + rng.standard_normal((256, HEAD_DIM)) * iso_noise_std
        q_pref_post = _apply_rope_np(q_pref_pre, rope_cos_all[:256], rope_sin_all[:256])

        D_h, _ = extract_prefill_directions(q_pref_post, m_dirs=24, rope_closed=True)
        _, _, lithe_meta = extract_lithe_twin_hadamard_basis(
            q_pref_post, m_dirs=24, block_size=64, mode="fast_select"
        )

        # Decode GQA queries (gqa_rep = 7 heads sharing kv_head kh) with realistic shift_mix
        def _sample_decode_q(decode_pos: int) -> np.ndarray:
            z_dec = rng.standard_normal((gqa_rep, subspace_rank)) * sv_q[None, :]
            z_dec_shift = rng.standard_normal((gqa_rep, subspace_rank)) * sv_q[None, :]
            q_pre = (
                math.sqrt(1.0 - shift_mix) * (z_dec @ u_sub.T)
                + math.sqrt(shift_mix) * (z_dec_shift @ u_shift.T)
                + rng.standard_normal((gqa_rep, HEAD_DIM)) * iso_noise_std
            )
            return _apply_rope_np(
                q_pre,
                rope_cos_all[decode_pos : decode_pos + 1],
                rope_sin_all[decode_pos : decode_pos + 1],
            ).astype(np.float32)

        v_h = rng.normal(0.0, 0.55, size=(max_ctx, HEAD_DIM))
        # Realistic sink tokens carry slightly stronger value magnitude
        v_h[:SINK_TOKENS] *= 1.5

        D_rope[kh] = D_h
        lithe_pairs[kh] = np.asarray(lithe_meta["selected_pair_indices"], dtype=np.uint8)
        mu_k_pre[kh] = np.mean(k_pre[:256], axis=0).astype(np.float32)
        perm_pairs[kh] = perm_h
        k_all[kh] = k_post.astype(np.float32)
        v_all[kh] = v_h.astype(np.float32)
        q_step_512[kh] = _sample_decode_q(512)
        q_step_2048[kh] = _sample_decode_q(2048)

    return {
        "D_rope": D_rope,
        "lithe_pairs": lithe_pairs,
        "mu_k_pre": mu_k_pre,
        "perm_pairs": perm_pairs,
        "rope_cos": rope_cos_all[:max_ctx].astype(np.float32),
        "rope_sin": rope_sin_all[:max_ctx].astype(np.float32),
        "k_all": k_all,
        "v_all": v_all,
        "q_step_512": q_step_512,
        "q_step_2048": q_step_2048,
    }


def _write_gqa_workload_bin(path: Path, wl: dict[str, np.ndarray], *, tau: float) -> None:
    with path.open("wb") as f:
        f.write(
            struct.pack(
                "<iiiiif",
                H_KV,
                GQA_REP,
                int(wl["k_all"].shape[1]),
                SINK_TOKENS,
                RECENCY_TAIL,
                float(tau),
            )
        )
        f.write(np.ascontiguousarray(wl["D_rope"], dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(wl["lithe_pairs"], dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(wl["mu_k_pre"], dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(wl["perm_pairs"], dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(wl["rope_cos"], dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(wl["rope_sin"], dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(wl["k_all"], dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(wl["v_all"], dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(wl["q_step_512"], dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(wl["q_step_2048"], dtype="<f4").tobytes())


@pytest.fixture(scope="module")
def compiled_kv_cert_harness(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str, int]:
    build_dir = tmp_path_factory.mktemp("w72_kv_cert_build")
    return _compile_kv_cert_harness(build_dir)


@pytest.fixture(scope="module")
def compiled_decode_linkage_probe(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str, int]:
    build_dir = tmp_path_factory.mktemp("w72_decode_link_build")
    return _compile_decode_linkage_probe(build_dir)


def test_w72_lf_hygiene_and_cpu_decode_engine_linkage(
    compiled_decode_linkage_probe: tuple[Path, str, int],
) -> None:
    """Verify 100% LF hygiene and zero-warning CpuAvx512Engine header/source compile & linkage."""
    for rel in (
        "spherelut_avx512_kv_cert.hpp",
        "spherelut_avx512_decode.hpp",
        "spherelut_avx512_decode.cpp",
    ):
        raw = (RUNTIME_DIR / rel).read_bytes()
        assert b"\r\n" not in raw, f"{rel} must use 100% LF line endings"

    exe_path, compiler_id, warn_count = compiled_decode_linkage_probe
    assert warn_count == 0
    proc = subprocess.run(
        [str(exe_path)],
        capture_output=True,
        text=True,
        env=_safe_env(),
        check=False,
    )
    assert proc.returncode == 0, f"Decode linkage probe failed:\n{proc.stdout}\n{proc.stderr}"
    payload = json.loads(proc.stdout.strip())
    assert payload["decode_linkage_ok"] is True
    assert payload["kv_mode"] == "ezlattice_keywi_zipback"
    assert payload["sizeof_CpuAvx512Engine"] > 0
    assert payload["spin_pool_sum"] == 5
    assert "w3_wx" in compiler_id or "werror" in compiler_id


def test_w72_live_avx512_gqa_certified_kv_attention_and_receipt(
    compiled_kv_cert_harness: tuple[Path, str, int],
    compiled_decode_linkage_probe: tuple[Path, str, int],
    tmp_path: Path,
) -> None:
    """Verify live Qwen2.5-7B-like GQA AVX-512 certified KV attention at ctx=512 & ctx=2048, 5/5 HN, & receipt."""
    exe_path, compiler_id, warn_count = compiled_kv_cert_harness
    _, decode_compiler_id, decode_warn_count = compiled_decode_linkage_probe
    assert warn_count == 0
    assert decode_warn_count == 0

    wl = _build_qwen25_gqa_workload(seed=20261230, num_kv_heads=H_KV, gqa_rep=GQA_REP, max_ctx=2048, shift_mix=0.10)
    wl_bin = tmp_path / "qwen25_gqa_ctx2048.bin"
    _write_gqa_workload_bin(wl_bin, wl, tau=PRIMARY_TAU)

    proc = subprocess.run(
        [str(exe_path), str(wl_bin), "40"],
        capture_output=True,
        text=True,
        env=_safe_env(),
        check=False,
    )
    assert proc.returncode == 0, f"KV-cert harness failed:\n{proc.stdout}\n{proc.stderr}"
    res: dict[str, Any] = json.loads(proc.stdout.strip())

    assert res["avx512_enabled"] is True
    assert res["sizeof_KeyWiMeta24"] == 17
    assert res["num_q_heads"] == H_Q
    assert res["num_kv_heads"] == H_KV
    assert res["head_dim"] == HEAD_DIM

    # 1. ctx = 512 & ctx = 2048 RoPE-closed m=24 live GQA attention invariants
    for key, expected_ctx in (("rope_ctx512", 512), ("rope_ctx2048", 2048)):
        rm = res[key]
        assert rm["ctx"] == expected_ctx
        assert rm["total_pairs"] == H_Q * expected_ctx
        assert rm["logit_violations"] == 0, f"{key} had logit violations: {rm}"
        assert rm["max_logit_err"] <= PRIMARY_TAU
        assert rm["max_sink_tail_logit_err"] == 0.0
        assert rm["max_cert_eps"] <= PRIMARY_TAU
        assert rm["lipschitz_ok"] is True
        assert rm["max_attn_out_err"] <= rm["lipschitz_attn_bound"] + 1e-4
        assert rm["fallback_corrupt_rejected"] == 0
        assert rm["tau0_body_skips"] == 0
        assert rm["tau0_max_logit_err"] < 1e-5
        assert rm["tau0_max_attn_err"] < 1e-5
        assert rm["keys_total"] == H_Q * expected_ctx
        assert (
            rm["keys_sink_fp16"]
            + rm["keys_tail_fp16"]
            + rm["keys_body_skipped"]
            + rm["keys_body_fallback_zipback"]
            == rm["keys_total"]
        )
        assert rm["skip_rate_body"] > 0.50
        assert rm["fused_us_per_step"] > 0.0
        assert rm["fp16_us_per_step"] > 0.0

    # End-to-end KV DRAM bytes saved >= 40% vs FP16 baseline at ctx = 2048, tau = 0.45
    assert res["rope_ctx2048"]["bytes_saved_pct"] >= 40.0, (
        f"Expected >= 40% KV bytes saved at ctx=2048, got {res['rope_ctx2048']['bytes_saved_pct']:.2f}%"
    )

    # 2. All 5/5 hard-negative controls
    hn = res["hard_negatives"]
    # HN-1: 1-bit ZipBack CRC corruption detected fail-closed
    assert hn["hn1_corrupt_tau045_detected"] is True
    assert hn["hn1_corrupt_tau045_rejected"] > 0
    assert hn["hn1_corrupt_tau045_out_finite"] is True
    assert hn["hn1_corrupt_tau0_detected"] is True
    assert hn["hn1_corrupt_tau0_rejected"] == GQA_REP

    # HN-2: tau = 0.0 forces 0 skips + exact FP16 recovery; neg/NaN/+inf tau fail closed
    assert hn["hn2_tau0_zero_skips_exact"] is True
    assert hn["hn2_neg_nan_inf_tau_zero_skips"] is True

    # HN-3: NaN key in body fails closed without poisoning sibling keys
    assert hn["hn3_nan_key_append_failed_closed"] is True
    assert hn["hn3_nan_key_meta_sentinel"] is True
    assert hn["hn3_gamma_d_unpoisoned"] is True
    assert hn["hn3_nan_key_rejected"] == GQA_REP
    assert hn["hn3_sibling_logit_violations"] == 0
    assert hn["hn3_sibling_skip_rate"] > 0.40
    assert hn["hn3_attn_out_all_finite"] is True
    assert hn["hn3_lipschitz_ok"] is True

    # HN-4: NaN query fails closed (0 skips, sibling GQA heads unpoisoned)
    assert hn["hn4_all_nan_q_zero_skips"] is True
    assert hn["hn4_mixed_nan_q_sibling_ok"] is True
    assert hn["hn4_mixed_sibling_violations"] == 0

    # HN-5: LITHE zero-basis mode (dense_basis_bytes == 0, 0 logit violations across all ctx=512 heads)
    assert hn["hn5_dense_basis_bytes"] == 0
    assert hn["hn5_lithe_logit_violations"] == 0
    assert hn["hn5_lithe_max_logit_err"] <= PRIMARY_TAU
    assert hn["hn5_lithe_lipschitz_ok"] is True
    assert hn["hn5_lithe_tau0_exact"] is True
    assert res["lithe_ctx512"]["dense_basis_bytes"] == 0
    assert res["lithe_ctx512"]["logit_violations"] == 0

    # 2b. Verifier-caught regressions: seed_kv_for_bench(512) recency ring, cross-zone copy_slot, & n_q=20 heap_acc
    reg = res["regressions"]
    assert reg["seed512_ok"] is True, f"seed_kv_for_bench(512) copy_slot regression failed: {reg}"
    assert reg["seed512_keys_tail_fp16"] == 32
    assert reg["seed512_keys_sink_fp16"] == 4
    assert reg["seed512_corrupt_rejected"] == 0
    assert reg["seed512_logit_violations"] == 0
    assert reg["seed512_tau0_body_skips"] == 0
    assert reg["seed512_tau0_max_logit_err"] < 1e-5
    assert reg["seed512_tau0_max_attn_err"] < 1e-5

    assert reg["xzone_keys_sink_fp16"] == 16
    assert reg["xzone_keys_tail_fp16"] == 32
    assert reg["xzone_corrupt_rejected"] == 0
    assert reg["xzone_logit_violations"] == 0
    assert reg["xzone_tau0_max_logit_err"] < 1e-5
    assert reg["xzone_tau0_max_attn_err"] < 1e-5
    assert reg["xzone_out_all_finite"] is True
    assert reg["xzone_body_to_sink_ok"] is True

    assert reg["heap20_ok"] is True, f"n_q_per_kv=20 heap_acc regression failed: {reg}"
    assert reg["heap20_logit_violations"] == 0
    assert reg["heap20_corrupt_rejected"] == 0
    assert reg["heap20_tau0_body_skips"] == 0
    assert reg["heap20_tau0_max_logit_err"] < 1e-5
    assert reg["heap20_tau0_max_attn_err"] < 1e-5

    # 3. Emit paired Track 72-S receipt (100% LF, atomic write)
    receipt = {
        "schema_version": "w72.live_avx512_kv_attention.v1",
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
            "kv_cert_compiler": compiler_id,
            "kv_cert_warnings": warn_count,
            "decode_engine_compiler": decode_compiler_id,
            "decode_engine_warnings": decode_warn_count,
            "avx512_enabled": bool(res["avx512_enabled"]),
            "sizeof_KeyWiMeta24": int(res["sizeof_KeyWiMeta24"]),
        },
        "regimes": {
            "rope_ctx512": res["rope_ctx512"],
            "rope_ctx2048": res["rope_ctx2048"],
            "lithe_ctx512": res["lithe_ctx512"],
        },
        "hard_negatives": {
            "passed": 5,
            "total": 5,
            "details": hn,
        },
        "regressions": {
            "passed": 3,
            "total": 3,
            "details": reg,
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
    assert b"\r\n" not in target_receipt.read_bytes()
