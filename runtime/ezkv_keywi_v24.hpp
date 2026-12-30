#pragma once

// SphereLUT v2.4 KeyWi Certified KV Reads (arXiv:2612.31856)
// Header-only C++20 Certificate Pack/Unpack + Scalar & AVX-512F Scorer.
//
// Wire layout (`KeyWiMeta16`, exactly 13 bytes/key for m=16, 4-bit symmetric c_hat):
//   [0..7]   c_packed[8]    : 16 x 4-bit biased symmetric codes (nibble = q + 7, q in [-7, +7])
//   [8]      scale_c_ue5m3  : UE5M3 ceiling scale s_c >= ||c||_inf (bias=19, 3 mantissa bits)
//   [9..10]  rho_orth_fp16  : IEEE-754 binary16 ceiling of ||r_orth||_2 (`0x7C00` = fail-closed +inf)
//   [11..12] delta_l2_fp16  : IEEE-754 binary16 ceiling of ||c - c_hat||_2 (`0x7C00` = fail-closed +inf)
// Basis-level orthogonality defect & `gamma_D` guard (`||D^T r_orth||_2`) live in `KeyWiBasis16`
// (amortized 0 B/key across the KV cache) and are folded into `eps_fp` on every score call.
//
// Soundness theorem (Lean 4.36.0 `KeyWiCertProof.lean`, Theorem Family T8):
//   `eps_total` certifies quantization error `|q^T (k - k_hat) - u^T c_hat| * logit_scale`
//   (assuming IEEE-754 default `FE_TONEAREST` rounding mode):
//     q^T (k - k_hat) = u^T c_hat + u^T delta + q_orth^T r_orth + u^T (D^T r_orth)
//     u         = D^T q                      (accumulated in float64 per query; zero cancellation drift)
//     q_orth    = q - D u                    (direct non-cancelling residual in float64)
//     eps_round = min(||u||_1 * delta_inf, ||u||_2 * delta_l2)
//     eps_orth  = ||q_orth||_2 * rho_orth
//     eps_fp    = ||u||_2 * gamma_D_eff + kFp32UlpGuard * ||q||_2 * (rho_orth + 4*s_c) + 1e-12
//     eps_total = (eps_round + eps_orth + eps_fp) * logit_scale
//     skip      = finite(eps_total) && !sentinel(meta) && (eps_total <= tau)

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__AVX512F__)
#include <immintrin.h>
#define SPHERELUT_KEYWI_HAS_AVX512 1
#else
#define SPHERELUT_KEYWI_HAS_AVX512 0
#endif

namespace spherelut::keywi {

inline constexpr int kHeadDim = 128;
inline constexpr int kDirs = 16;
inline constexpr int kCoeffBits = 4;
inline constexpr int kQMax = 7;
inline constexpr int kMetaBytes16 = 13;
// Conservative float32 rounding guard >= 2 * Higham gamma_128(f32) (~1.53e-5)
inline constexpr float kFp32UlpGuard = 1.6e-5f;
inline constexpr uint16_t kFp16PosInf = 0x7C00u;

// ---------------------------------------------------------------------------
// 1. Packed 13-Byte Per-Key Wire Layout (`KeyWiMeta16`)
// ---------------------------------------------------------------------------

#if defined(_MSC_VER)
#pragma pack(push, 1)
#endif
struct
#if defined(__GNUC__) || defined(__clang__)
__attribute__((packed))
#endif
KeyWiMeta16 {
    uint8_t c_packed[8];      // 16 x 4-bit biased symmetric codes: nibble = q + 7 (q in [-7, +7])
    uint8_t scale_c_ue5m3;    // UE5M3 ceiling scale s_c >= ||c||_inf
    uint16_t rho_orth_fp16;   // IEEE-754 FP16 ceiling of ||r_orth||_2 (`0x7C00` = fail-closed +inf)
    uint16_t delta_l2_fp16;   // IEEE-754 FP16 ceiling of ||c - c_hat||_2 (`0x7C00` = fail-closed +inf)
};
#if defined(_MSC_VER)
#pragma pack(pop)
#endif

static_assert(sizeof(KeyWiMeta16) == kMetaBytes16, "KeyWiMeta16 must be exactly 13 bytes");
static_assert(alignof(KeyWiMeta16) == 1, "KeyWiMeta16 must be 1-byte packed");
static_assert(offsetof(KeyWiMeta16, c_packed) == 0, "c_packed offset mismatch");
static_assert(offsetof(KeyWiMeta16, scale_c_ue5m3) == 8, "scale_c_ue5m3 offset mismatch");
static_assert(offsetof(KeyWiMeta16, rho_orth_fp16) == 9, "rho_orth_fp16 offset mismatch");
static_assert(offsetof(KeyWiMeta16, delta_l2_fp16) == 11, "delta_l2_fp16 offset mismatch");

// Per-head shared orthonormal prefill direction basis (m=16, d=128) + gamma_D guard.
struct alignas(64) KeyWiBasis16 {
    alignas(64) float D_col[kDirs][kHeadDim]{};     // Column-major float32 D_col[i][j] = D[j, i]
    alignas(64) double D_col_f64[kDirs][kHeadDim]{};// Exact 64B-aligned float64 copy for pack & query prep
    float orth_defect = 0.0f;                       // ||D^T D - I_16||_F (>= spectral norm)
    float gamma_d_guard = 1e-14f;                   // Conservative basis-wide max ||D^T r_orth||_2
    bool has_f64_basis = false;
};

// Prepared per-query projection state (computed once per query in float64, amortized over S keys).
struct alignas(64) KeyWiQueryPrep16 {
    alignas(64) float u[kDirs]{};                   // u = D^T q
    alignas(64) float q_orth[kHeadDim]{};           // q_orth = q - D u (direct, non-cancelling)
    float u_l1 = 0.0f;                              // ||u||_1
    float u_l2 = 0.0f;                              // ||u||_2
    float q_orth_l2 = 0.0f;                         // ||q_orth||_2
    float q_l2 = 0.0f;                              // ||q||_2
};

// Per-(q, k) certified score and skip verdict.
struct KeyWiScoreResult {
    float approx_logit = 0.0f;      // (q^T k_hat) * logit_scale
    float shift_logit = 0.0f;       // (u^T c_hat) * logit_scale
    float corrected_logit = 0.0f;   // (q^T k_hat + u^T c_hat) * logit_scale
    float eps_round = 0.0f;         // min(||u||_1 * delta_inf, ||u||_2 * delta_l2) * logit_scale
    float eps_orth = 0.0f;          // (||q_orth||_2 * rho_orth) * logit_scale
    float eps_fp = 0.0f;            // (||u||_2 * gamma_D_eff + fp_ulp_guard) * logit_scale
    float eps_total = 0.0f;         // eps_round + eps_orth + eps_fp (= keywi_corrected bound)
    float eps_raw = 0.0f;           // |shift_logit| + eps_total     (= keywi_raw bound)
    bool skip = false;              // sound skip decision: finite && !sentinel && (eps_total <= tau)
};

// ---------------------------------------------------------------------------
// 2. Bit-Exact UE5M3 & IEEE-754 FP16 Ceiling Codecs (Zero Under-Bounding, Fail-Closed NaN/Inf)
// ---------------------------------------------------------------------------

inline uint8_t encode_ue5m3_scale(float s) noexcept {
    if (std::isnan(s) || std::isinf(s)) return (std::isnan(s) || s > 0.0f) ? 0xFFu : 0u;
    const float x = (s > 0.0f) ? s : 0.0f;
    if (x <= 0.0f) return 0u;
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const int32_t exp_f32 = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant_f32 = bits & 0x7FFFFFu;
    const int32_t mant_round = static_cast<int32_t>((mant_f32 + 0x80000u) >> 20);
    const bool carry = (mant_round >= 8);
    const int32_t exp_adj = exp_f32 + (carry ? 1 : 0);
    const int32_t mant_adj = carry ? 0 : mant_round;
    const int32_t e_code = exp_adj + 19;
    if (e_code <= 0) return 0u;
    if (e_code >= 31) return 0xFFu;
    return static_cast<uint8_t>((static_cast<uint32_t>(e_code) << 3) | static_cast<uint32_t>(mant_adj));
}

inline float decode_ue5m3_scale(uint8_t code) noexcept {
    if (code == 0u) return 0.0f;
    const uint32_t c = static_cast<uint32_t>(code);
    const uint32_t e = (c >> 3) & 0x1Fu;
    const uint32_t m = c & 0x7u;
    const uint32_t f_bits = ((e + 108u) << 23) | (m << 20);
    return std::bit_cast<float>(f_bits);
}

inline uint8_t encode_ue5m3_ceil(double s) noexcept {
    if (std::isnan(s) || std::isinf(s)) return 0xFFu;
    if (!(s > 0.0)) return 0u;
    uint32_t code = encode_ue5m3_scale(static_cast<float>(s));
    double dec = static_cast<double>(decode_ue5m3_scale(static_cast<uint8_t>(code)));
    while (dec < s && code < 255u) {
        ++code;
        dec = static_cast<double>(decode_ue5m3_scale(static_cast<uint8_t>(code)));
    }
    return static_cast<uint8_t>(code);
}

inline float fp16_to_float_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

inline float fp16_to_float(uint16_t h) noexcept {
#if SPHERELUT_KEYWI_HAS_AVX512 && (defined(__F16C__) || defined(_MSC_VER))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return fp16_to_float_scalar(h);
#endif
}

inline uint16_t float_to_fp16_nearest_nonneg(float x) noexcept {
    if (std::isnan(x)) return kFp16PosInf;
    if (x <= 0.0f) return 0x0000u;
    if (x > 65504.0f) return kFp16PosInf;  // +inf fail-closed
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp < -24) {
        return 0x0000u;
    }
    if (exp < -14) {
        const uint32_t sig = 0x00800000u | mant;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        const uint32_t sub = sig >> shift;
        return static_cast<uint16_t>(sub);
    }
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15);
    const uint32_t h_mant = mant >> 13;
    return static_cast<uint16_t>((h_exp << 10) | h_mant);
}

inline uint16_t float_to_fp16_ceil(double x) noexcept {
    if (std::isnan(x)) return kFp16PosInf;
    if (std::isinf(x)) return (x > 0.0) ? kFp16PosInf : 0x0000u;
    if (!(x > 0.0)) return 0x0000u;
    if (x > 65504.0) return kFp16PosInf;  // +inf fail-closed ceiling
    uint16_t h = float_to_fp16_nearest_nonneg(static_cast<float>(x));
    while (static_cast<double>(fp16_to_float_scalar(h)) < x && h < kFp16PosInf) {
        ++h;
    }
    return h;
}

inline bool is_fp16_nonfinite(uint16_t h) noexcept {
    return (h & kFp16PosInf) == kFp16PosInf;
}

inline bool is_meta_fail_closed(const KeyWiMeta16& meta) noexcept {
    return meta.rho_orth_fp16 == kFp16PosInf || meta.delta_l2_fp16 == kFp16PosInf ||
           is_fp16_nonfinite(meta.rho_orth_fp16) || is_fp16_nonfinite(meta.delta_l2_fp16);
}

// ---------------------------------------------------------------------------
// 3. 4-Bit Symmetric Coefficient Pack / Unpack (`[-7, +7]` <-> nibbles `[0..14]`)
// ---------------------------------------------------------------------------

inline void pack_c_hat_4bit(const int8_t q[kDirs], uint8_t out[8]) noexcept {
    for (int b = 0; b < 8; ++b) {
        const int q0 = std::clamp(static_cast<int>(q[2 * b]), -kQMax, kQMax) + kQMax;
        const int q1 = std::clamp(static_cast<int>(q[2 * b + 1]), -kQMax, kQMax) + kQMax;
        out[b] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
}

inline void unpack_c_hat_4bit_int(const uint8_t in[8], int8_t out_q[kDirs]) noexcept {
    for (int b = 0; b < 8; ++b) {
        const uint8_t byte = in[b];
        out_q[2 * b] = static_cast<int8_t>(static_cast<int>(byte & 0xFu) - kQMax);
        out_q[2 * b + 1] = static_cast<int8_t>(static_cast<int>((byte >> 4) & 0xFu) - kQMax);
    }
}

inline void unpack_c_hat_f32(const KeyWiMeta16& meta, float out_c_hat[kDirs]) noexcept {
    const float scale_c = decode_ue5m3_scale(meta.scale_c_ue5m3);
    const float step = (scale_c > 0.0f) ? (scale_c / static_cast<float>(kQMax)) : 0.0f;
    for (int b = 0; b < 8; ++b) {
        const uint8_t byte = meta.c_packed[b];
        const int q0 = static_cast<int>(byte & 0xFu) - kQMax;
        const int q1 = static_cast<int>((byte >> 4) & 0xFu) - kQMax;
        out_c_hat[2 * b] = static_cast<float>(q0) * step;
        out_c_hat[2 * b + 1] = static_cast<float>(q1) * step;
    }
}

// ---------------------------------------------------------------------------
// 4. Basis Initialization & Per-Key Certificate Packing (Fail-Closed on Overflow / NaN / Inf)
// ---------------------------------------------------------------------------

inline void compute_basis_orth_defect(KeyWiBasis16& basis) noexcept {
    double frob_sq = 0.0;
    for (int i = 0; i < kDirs; ++i) {
        for (int k = 0; k < kDirs; ++k) {
            double dot = 0.0;
            for (int j = 0; j < kHeadDim; ++j) {
                dot += basis.D_col_f64[i][j] * basis.D_col_f64[k][j];
            }
            const double diff = dot - ((i == k) ? 1.0 : 0.0);
            frob_sq += diff * diff;
        }
    }
    // Conservative upper bound on ||D^T D - I||_2 (Frobenius >= spectral norm)
    basis.orth_defect = static_cast<float>(std::sqrt(frob_sq) * (1.0 + 1e-6));
}

inline void init_basis_from_row_major(KeyWiBasis16& basis, const double* D_row_major) noexcept {
    for (int j = 0; j < kHeadDim; ++j) {
        for (int i = 0; i < kDirs; ++i) {
            const double v = D_row_major[j * kDirs + i];
            basis.D_col_f64[i][j] = v;
            basis.D_col[i][j] = static_cast<float>(v);
        }
    }
    basis.has_f64_basis = true;
    basis.gamma_d_guard = 1e-14f;
    compute_basis_orth_defect(basis);
}

inline void init_basis_from_row_major(KeyWiBasis16& basis, const float* D_row_major) noexcept {
    for (int j = 0; j < kHeadDim; ++j) {
        for (int i = 0; i < kDirs; ++i) {
            const float v = D_row_major[j * kDirs + i];
            basis.D_col[i][j] = v;
            basis.D_col_f64[i][j] = static_cast<double>(v);
        }
    }
    basis.has_f64_basis = false;
    basis.gamma_d_guard = 1e-14f;
    compute_basis_orth_defect(basis);
}

inline void set_meta_fail_closed(KeyWiMeta16& out_meta, float* out_gamma_d = nullptr) noexcept {
    std::memset(out_meta.c_packed, 0, sizeof(out_meta.c_packed));
    out_meta.scale_c_ue5m3 = 0xFFu;
    out_meta.rho_orth_fp16 = kFp16PosInf;
    out_meta.delta_l2_fp16 = kFp16PosInf;
    if (out_gamma_d != nullptr) {
        *out_gamma_d = std::numeric_limits<float>::infinity();
    }
}

// Pack one key's exact 13-byte `KeyWiMeta16` certificate from (k_true, k_hat) in float64.
// Fails closed (rho_orth_fp16 = delta_l2_fp16 = 0x7C00u) on any non-finite input or UE5M3 overflow.
inline void pack_key_meta16(
    const KeyWiBasis16& basis,
    const double* k_true,
    const double* k_hat,
    KeyWiMeta16& out_meta,
    float* out_gamma_d = nullptr
) noexcept {
    double e[kHeadDim];
    for (int j = 0; j < kHeadDim; ++j) {
        if (!std::isfinite(k_true[j]) || !std::isfinite(k_hat[j])) {
            set_meta_fail_closed(out_meta, out_gamma_d);
            return;
        }
        const double ej = k_true[j] - k_hat[j];
        if (!std::isfinite(ej)) {
            set_meta_fail_closed(out_meta, out_gamma_d);
            return;
        }
        e[j] = ej;
    }

    // c = D^T e
    double c[kDirs];
    double c_amax = 0.0;
    for (int i = 0; i < kDirs; ++i) {
        double acc = 0.0;
        const double* col = basis.D_col_f64[i];
        for (int j = 0; j < kHeadDim; ++j) {
            acc += col[j] * e[j];
        }
        if (!std::isfinite(acc)) {
            set_meta_fail_closed(out_meta, out_gamma_d);
            return;
        }
        c[i] = acc;
        const double a = std::abs(acc);
        if (a > c_amax) c_amax = a;
    }

    // r_orth = e - D c
    double r_orth[kHeadDim];
    double r_orth_sq = 0.0;
    for (int j = 0; j < kHeadDim; ++j) {
        double recon_j = 0.0;
        for (int i = 0; i < kDirs; ++i) {
            recon_j += basis.D_col_f64[i][j] * c[i];
        }
        const double rj = e[j] - recon_j;
        r_orth[j] = rj;
        r_orth_sq += rj * rj;
    }

    // Exact gamma_D = ||D^T r_orth||_2 * (1 + 1e-6) + 1e-14
    double dt_r_sq = 0.0;
    for (int i = 0; i < kDirs; ++i) {
        double acc = 0.0;
        const double* col = basis.D_col_f64[i];
        for (int j = 0; j < kHeadDim; ++j) {
            acc += col[j] * r_orth[j];
        }
        dt_r_sq += acc * acc;
    }

    if (!std::isfinite(c_amax) || !std::isfinite(r_orth_sq) || !std::isfinite(dt_r_sq)) {
        set_meta_fail_closed(out_meta, out_gamma_d);
        return;
    }

    // Ceiling-safe UE5M3 scale; fail closed if ||c||_inf exceeds UE5M3 max (7680.0)
    const uint8_t sc_code = encode_ue5m3_ceil(c_amax);
    const double sc_dec = static_cast<double>(decode_ue5m3_scale(sc_code));
    if (!std::isfinite(sc_dec) || sc_dec < c_amax) {
        set_meta_fail_closed(out_meta, out_gamma_d);
        return;
    }
    const double step = (sc_dec > 0.0) ? (sc_dec / static_cast<double>(kQMax)) : 0.0;

    int8_t q_c[kDirs];
    double delta_sq = 0.0;
    for (int i = 0; i < kDirs; ++i) {
        if (step > 0.0) {
            const double qf = std::clamp(std::nearbyint(c[i] / step), -7.0, 7.0);
            q_c[i] = static_cast<int8_t>(qf);
            const double d_i = c[i] - qf * step;
            delta_sq += d_i * d_i;
        } else {
            q_c[i] = 0;
            delta_sq += c[i] * c[i];
        }
    }

    if (!std::isfinite(delta_sq)) {
        set_meta_fail_closed(out_meta, out_gamma_d);
        return;
    }

    const double key_gamma_d = std::sqrt(dt_r_sq) * (1.0 + 1e-6) + 1e-14;
    if (out_gamma_d != nullptr) {
        *out_gamma_d = static_cast<float>(key_gamma_d);
    }

    pack_c_hat_4bit(q_c, out_meta.c_packed);
    out_meta.scale_c_ue5m3 = sc_code;
    out_meta.rho_orth_fp16 = float_to_fp16_ceil(std::sqrt(r_orth_sq) * (1.0 + 1e-6));
    out_meta.delta_l2_fp16 = float_to_fp16_ceil(std::sqrt(delta_sq) * (1.0 + 1e-6));
}

// Float32 overload for runtime packing directly from host/device FP32 buffers.
inline void pack_key_meta16(
    const KeyWiBasis16& basis,
    const float* k_true,
    const float* k_hat,
    KeyWiMeta16& out_meta,
    float* out_gamma_d = nullptr
) noexcept {
    double kt[kHeadDim];
    double kh[kHeadDim];
    for (int j = 0; j < kHeadDim; ++j) {
        kt[j] = static_cast<double>(k_true[j]);
        kh[j] = static_cast<double>(k_hat[j]);
    }
    pack_key_meta16(basis, kt, kh, out_meta, out_gamma_d);
}

// Batch pack S keys and update `basis.gamma_d_guard` across all finite keys in the cache.
inline void pack_keys_meta16(
    KeyWiBasis16& basis,
    const double* k_true_batch,
    const double* k_hat_batch,
    int n_keys,
    KeyWiMeta16* out_metas
) noexcept {
    float max_gd = basis.gamma_d_guard;
    for (int s = 0; s < n_keys; ++s) {
        float gd = 0.0f;
        pack_key_meta16(
            basis,
            k_true_batch + static_cast<std::size_t>(s) * kHeadDim,
            k_hat_batch + static_cast<std::size_t>(s) * kHeadDim,
            out_metas[s],
            &gd
        );
        if (std::isfinite(gd) && gd > max_gd) max_gd = gd;
    }
    basis.gamma_d_guard = max_gd;
}

// ---------------------------------------------------------------------------
// 5. Query Preparation (Float64 Accumulation): Scalar Reference & AVX-512F Fast Path
// ---------------------------------------------------------------------------

inline void prepare_query_scalar(
    const KeyWiBasis16& basis,
    const float* q,
    KeyWiQueryPrep16& prep
) noexcept {
    double u_f64[kDirs];
    double u_l1 = 0.0;
    double u_sq = 0.0;
    for (int i = 0; i < kDirs; ++i) {
        const double* col = basis.D_col_f64[i];
        double acc = 0.0;
        for (int j = 0; j < kHeadDim; ++j) {
            acc += col[j] * static_cast<double>(q[j]);
        }
        u_f64[i] = acc;
        prep.u[i] = static_cast<float>(acc);
        u_l1 += std::abs(acc);
        u_sq += acc * acc;
    }

    // Direct non-cancelling orthogonal residual in float64: q_orth = q - D u
    double qo_sq = 0.0;
    double q_sq = 0.0;
    for (int j = 0; j < kHeadDim; ++j) {
        const double qj = static_cast<double>(q[j]);
        double qoj = qj;
        for (int i = 0; i < kDirs; ++i) {
            qoj -= u_f64[i] * basis.D_col_f64[i][j];
        }
        prep.q_orth[j] = static_cast<float>(qoj);
        qo_sq += qoj * qoj;
        q_sq += qj * qj;
    }

    prep.u_l1 = static_cast<float>(u_l1);
    prep.u_l2 = static_cast<float>(std::sqrt(u_sq));
    prep.q_orth_l2 = static_cast<float>(std::sqrt(qo_sq));
    prep.q_l2 = static_cast<float>(std::sqrt(q_sq));
}

inline void prepare_query_avx512(
    const KeyWiBasis16& basis,
    const float* q,
    KeyWiQueryPrep16& prep
) noexcept {
#if SPHERELUT_KEYWI_HAS_AVX512
    // Promote q[0..127] to 16 AVX-512F __m512d registers (16 x 8 = 128 doubles)
    __m512d vq[16];
    __m512d vq_sq0 = _mm512_setzero_pd();
    __m512d vq_sq1 = _mm512_setzero_pd();
    for (int b = 0; b < 16; b += 2) {
        vq[b] = _mm512_cvtps_pd(_mm256_loadu_ps(q + b * 8));
        vq[b + 1] = _mm512_cvtps_pd(_mm256_loadu_ps(q + (b + 1) * 8));
        vq_sq0 = _mm512_fmadd_pd(vq[b], vq[b], vq_sq0);
        vq_sq1 = _mm512_fmadd_pd(vq[b + 1], vq[b + 1], vq_sq1);
    }

    // u[i] = D_col_f64[i]^T q in double precision (eliminates float32 cancellation divergence)
    double u_f64[kDirs];
    double u_l1 = 0.0;
    double u_sq = 0.0;
    for (int i = 0; i < kDirs; ++i) {
        const double* col = basis.D_col_f64[i];
        __m512d acc0 = _mm512_mul_pd(_mm512_load_pd(col + 0), vq[0]);
        __m512d acc1 = _mm512_mul_pd(_mm512_load_pd(col + 8), vq[1]);
        for (int b = 2; b < 16; b += 2) {
            acc0 = _mm512_fmadd_pd(_mm512_load_pd(col + b * 8), vq[b], acc0);
            acc1 = _mm512_fmadd_pd(_mm512_load_pd(col + (b + 1) * 8), vq[b + 1], acc1);
        }
        const double ui = _mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
        u_f64[i] = ui;
        prep.u[i] = static_cast<float>(ui);
        u_l1 += std::abs(ui);
        u_sq += ui * ui;
    }

    // Direct non-cancelling q_orth = q - sum_i u[i] * D_col_f64[i] in 16 __m512d accumulators
    __m512d vqo[16];
    for (int b = 0; b < 16; ++b) {
        vqo[b] = vq[b];
    }
    for (int i = 0; i < kDirs; ++i) {
        const __m512d vui = _mm512_set1_pd(u_f64[i]);
        const double* col = basis.D_col_f64[i];
        for (int b = 0; b < 16; ++b) {
            vqo[b] = _mm512_fnmadd_pd(vui, _mm512_load_pd(col + b * 8), vqo[b]);
        }
    }

    __m512d vqo_sq0 = _mm512_setzero_pd();
    __m512d vqo_sq1 = _mm512_setzero_pd();
    for (int b = 0; b < 16; b += 2) {
        _mm256_store_ps(prep.q_orth + b * 8, _mm512_cvtpd_ps(vqo[b]));
        _mm256_store_ps(prep.q_orth + (b + 1) * 8, _mm512_cvtpd_ps(vqo[b + 1]));
        vqo_sq0 = _mm512_fmadd_pd(vqo[b], vqo[b], vqo_sq0);
        vqo_sq1 = _mm512_fmadd_pd(vqo[b + 1], vqo[b + 1], vqo_sq1);
    }

    prep.u_l1 = static_cast<float>(u_l1);
    prep.u_l2 = static_cast<float>(std::sqrt(u_sq));
    prep.q_orth_l2 = static_cast<float>(std::sqrt(_mm512_reduce_add_pd(_mm512_add_pd(vqo_sq0, vqo_sq1))));
    prep.q_l2 = static_cast<float>(std::sqrt(_mm512_reduce_add_pd(_mm512_add_pd(vq_sq0, vq_sq1))));
#else
    prepare_query_scalar(basis, q, prep);
#endif
}

inline void prepare_query(
    const KeyWiBasis16& basis,
    const float* q,
    KeyWiQueryPrep16& prep
) noexcept {
#if SPHERELUT_KEYWI_HAS_AVX512
    prepare_query_avx512(basis, q, prep);
#else
    prepare_query_scalar(basis, q, prep);
#endif
}

// ---------------------------------------------------------------------------
// 6. Per-Key & Batch Scorers: Scalar Reference & AVX-512F Fast Path
// ---------------------------------------------------------------------------

inline float dot128_scalar(const float* a, const float* b) noexcept {
    float acc = 0.0f;
    for (int j = 0; j < kHeadDim; ++j) {
        acc += a[j] * b[j];
    }
    return acc;
}

inline float dot128_avx512(const float* a, const float* b) noexcept {
#if SPHERELUT_KEYWI_HAS_AVX512
    __m512 acc0 = _mm512_mul_ps(_mm512_loadu_ps(a + 0), _mm512_loadu_ps(b + 0));
    __m512 acc1 = _mm512_mul_ps(_mm512_loadu_ps(a + 16), _mm512_loadu_ps(b + 16));
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 32), _mm512_loadu_ps(b + 32), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 48), _mm512_loadu_ps(b + 48), acc1);
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 64), _mm512_loadu_ps(b + 64), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 80), _mm512_loadu_ps(b + 80), acc1);
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 96), _mm512_loadu_ps(b + 96), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 112), _mm512_loadu_ps(b + 112), acc1);
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#else
    return dot128_scalar(a, b);
#endif
}

inline KeyWiScoreResult score_key_from_approx_scalar(
    const KeyWiBasis16& basis,
    const KeyWiQueryPrep16& prep,
    float approx_raw_dot,
    const KeyWiMeta16& meta,
    float logit_scale,
    float tau
) noexcept {
    const float scale_c = decode_ue5m3_scale(meta.scale_c_ue5m3);
    const float step = (scale_c > 0.0f) ? (scale_c / static_cast<float>(kQMax)) : 0.0f;
    const float rho_orth = fp16_to_float_scalar(meta.rho_orth_fp16);
    const float delta_l2 = fp16_to_float_scalar(meta.delta_l2_fp16);

    float dot_q = 0.0f;
    for (int b = 0; b < 8; ++b) {
        const uint8_t byte = meta.c_packed[b];
        const int q0 = static_cast<int>(byte & 0xFu) - kQMax;
        const int q1 = static_cast<int>((byte >> 4) & 0xFu) - kQMax;
        dot_q += prep.u[2 * b] * static_cast<float>(q0) + prep.u[2 * b + 1] * static_cast<float>(q1);
    }
    const float shift_raw = dot_q * step;

    const float delta_inf = 0.5f * step * (1.0f + 1e-6f) + 1e-14f;
    const float eps_round_raw = std::min(prep.u_l1 * delta_inf, prep.u_l2 * delta_l2);
    const float eps_orth_raw = prep.q_orth_l2 * rho_orth;
    const float e_norm_ub = rho_orth + 4.0f * scale_c;
    const float eps_fp_raw =
        prep.u_l2 * (basis.gamma_d_guard + basis.orth_defect * (4.0f * scale_c))
        + kFp32UlpGuard * prep.q_l2 * e_norm_ub
        + 1e-12f;

    KeyWiScoreResult r{};
    r.approx_logit = approx_raw_dot * logit_scale;
    r.shift_logit = shift_raw * logit_scale;
    r.corrected_logit = (approx_raw_dot + shift_raw) * logit_scale;
    r.eps_round = eps_round_raw * logit_scale;
    r.eps_orth = eps_orth_raw * logit_scale;
    r.eps_fp = eps_fp_raw * logit_scale;
    r.eps_total = (eps_round_raw + eps_orth_raw + eps_fp_raw) * logit_scale;

    const bool bad = is_meta_fail_closed(meta) || !std::isfinite(prep.u_l1) ||
                     !std::isfinite(prep.u_l2) || !std::isfinite(prep.q_orth_l2) ||
                     !std::isfinite(prep.q_l2) || !std::isfinite(logit_scale) ||
                     !std::isfinite(tau) || !std::isfinite(r.eps_total);
    if (bad) {
        const float inf = std::numeric_limits<float>::infinity();
        r.eps_total = inf;
        r.eps_raw = inf;
        r.skip = false;
    } else {
        r.eps_raw = std::abs(r.shift_logit) + r.eps_total;
        r.skip = (r.eps_total <= tau);
    }
    return r;
}

inline KeyWiScoreResult score_key_scalar(
    const KeyWiBasis16& basis,
    const KeyWiQueryPrep16& prep,
    const float* q,
    const float* k_hat,
    const KeyWiMeta16& meta,
    float logit_scale,
    float tau
) noexcept {
    const float approx_dot = (q != nullptr && k_hat != nullptr) ? dot128_scalar(q, k_hat) : 0.0f;
    return score_key_from_approx_scalar(basis, prep, approx_dot, meta, logit_scale, tau);
}

inline KeyWiScoreResult score_key_from_approx_avx512(
    const KeyWiBasis16& basis,
    const KeyWiQueryPrep16& prep,
    float approx_raw_dot,
    const KeyWiMeta16& meta,
    float logit_scale,
    float tau
) noexcept {
#if SPHERELUT_KEYWI_HAS_AVX512
    const float scale_c = decode_ue5m3_scale(meta.scale_c_ue5m3);
    const float step = (scale_c > 0.0f) ? (scale_c / static_cast<float>(kQMax)) : 0.0f;
    const float rho_orth = fp16_to_float(meta.rho_orth_fp16);
    const float delta_l2 = fp16_to_float(meta.delta_l2_fp16);

    uint32_t lo32 = 0u;
    uint32_t hi32 = 0u;
    std::memcpy(&lo32, meta.c_packed, 4);
    std::memcpy(&hi32, meta.c_packed + 4, 4);

    const __m512i vpacked = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int>(lo32))),
        _mm256_set1_epi32(static_cast<int>(hi32)),
        1
    );
    const __m512i vshift = _mm512_setr_epi32(
        0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28
    );
    const __m512i vnib = _mm512_and_si512(_mm512_srlv_epi32(vpacked, vshift), _mm512_set1_epi32(0xF));
    const __m512 vc_q = _mm512_cvtepi32_ps(_mm512_sub_epi32(vnib, _mm512_set1_epi32(kQMax)));
    const __m512 vu = _mm512_load_ps(prep.u);
    const float dot_q = _mm512_reduce_add_ps(_mm512_mul_ps(vu, vc_q));
    const float shift_raw = dot_q * step;

    const float delta_inf = 0.5f * step * (1.0f + 1e-6f) + 1e-14f;
    const float eps_round_raw = std::min(prep.u_l1 * delta_inf, prep.u_l2 * delta_l2);
    const float eps_orth_raw = prep.q_orth_l2 * rho_orth;
    const float e_norm_ub = rho_orth + 4.0f * scale_c;
    const float eps_fp_raw =
        prep.u_l2 * (basis.gamma_d_guard + basis.orth_defect * (4.0f * scale_c))
        + kFp32UlpGuard * prep.q_l2 * e_norm_ub
        + 1e-12f;

    KeyWiScoreResult r{};
    r.approx_logit = approx_raw_dot * logit_scale;
    r.shift_logit = shift_raw * logit_scale;
    r.corrected_logit = (approx_raw_dot + shift_raw) * logit_scale;
    r.eps_round = eps_round_raw * logit_scale;
    r.eps_orth = eps_orth_raw * logit_scale;
    r.eps_fp = eps_fp_raw * logit_scale;
    r.eps_total = (eps_round_raw + eps_orth_raw + eps_fp_raw) * logit_scale;

    const bool bad = is_meta_fail_closed(meta) || !std::isfinite(prep.u_l1) ||
                     !std::isfinite(prep.u_l2) || !std::isfinite(prep.q_orth_l2) ||
                     !std::isfinite(prep.q_l2) || !std::isfinite(logit_scale) ||
                     !std::isfinite(tau) || !std::isfinite(r.eps_total);
    if (bad) {
        const float inf = std::numeric_limits<float>::infinity();
        r.eps_total = inf;
        r.eps_raw = inf;
        r.skip = false;
    } else {
        r.eps_raw = std::abs(r.shift_logit) + r.eps_total;
        r.skip = (r.eps_total <= tau);
    }
    return r;
#else
    return score_key_from_approx_scalar(basis, prep, approx_raw_dot, meta, logit_scale, tau);
#endif
}

inline KeyWiScoreResult score_key_avx512(
    const KeyWiBasis16& basis,
    const KeyWiQueryPrep16& prep,
    const float* q,
    const float* k_hat,
    const KeyWiMeta16& meta,
    float logit_scale,
    float tau
) noexcept {
    const float approx_dot = (q != nullptr && k_hat != nullptr) ? dot128_avx512(q, k_hat) : 0.0f;
    return score_key_from_approx_avx512(basis, prep, approx_dot, meta, logit_scale, tau);
}

inline KeyWiScoreResult score_key(
    const KeyWiBasis16& basis,
    const KeyWiQueryPrep16& prep,
    const float* q,
    const float* k_hat,
    const KeyWiMeta16& meta,
    float logit_scale,
    float tau
) noexcept {
#if SPHERELUT_KEYWI_HAS_AVX512
    return score_key_avx512(basis, prep, q, k_hat, meta, logit_scale, tau);
#else
    return score_key_scalar(basis, prep, q, k_hat, meta, logit_scale, tau);
#endif
}

// Fast batched certificate scan for a prepared query across `n_keys` packed 13 B certificates.
inline int certify_batch_scalar(
    const KeyWiBasis16& basis,
    const KeyWiQueryPrep16& prep,
    const float* approx_raw_dots,   // [n_keys] or nullptr
    const KeyWiMeta16* metas,       // [n_keys]
    int n_keys,
    float logit_scale,
    float tau,
    KeyWiScoreResult* out_results   // [n_keys]
) noexcept {
    int skipped = 0;
    for (int s = 0; s < n_keys; ++s) {
        const float ad = (approx_raw_dots != nullptr) ? approx_raw_dots[s] : 0.0f;
        out_results[s] = score_key_from_approx_scalar(basis, prep, ad, metas[s], logit_scale, tau);
        skipped += out_results[s].skip ? 1 : 0;
    }
    return skipped;
}

inline int certify_batch_avx512(
    const KeyWiBasis16& basis,
    const KeyWiQueryPrep16& prep,
    const float* approx_raw_dots,   // [n_keys] or nullptr
    const KeyWiMeta16* metas,       // [n_keys]
    int n_keys,
    float logit_scale,
    float tau,
    KeyWiScoreResult* out_results   // [n_keys]
) noexcept {
#if SPHERELUT_KEYWI_HAS_AVX512
    const __m512 vu = _mm512_load_ps(prep.u);
    const __m512i vshift = _mm512_setr_epi32(
        0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28
    );
    const __m512i vmask = _mm512_set1_epi32(0xF);
    const __m512i vbias = _mm512_set1_epi32(kQMax);
    const float qmax_f = static_cast<float>(kQMax);
    const float u_l1 = prep.u_l1;
    const float u_l2 = prep.u_l2;
    const float qo_l2 = prep.q_orth_l2;
    const float q_l2 = prep.q_l2;
    const float gd_base = basis.gamma_d_guard;
    const float orth_def4 = 4.0f * basis.orth_defect;
    const float ulp_q = kFp32UlpGuard * q_l2;
    const bool query_bad = !std::isfinite(u_l1) || !std::isfinite(u_l2) ||
                           !std::isfinite(qo_l2) || !std::isfinite(q_l2) ||
                           !std::isfinite(logit_scale) || !std::isfinite(tau);
    const float inf = std::numeric_limits<float>::infinity();

    int skipped = 0;
    for (int s = 0; s < n_keys; ++s) {
        const KeyWiMeta16& meta = metas[s];
        const float scale_c = decode_ue5m3_scale(meta.scale_c_ue5m3);
        const float step = (scale_c > 0.0f) ? (scale_c / qmax_f) : 0.0f;
        const float rho_orth = fp16_to_float(meta.rho_orth_fp16);
        const float delta_l2 = fp16_to_float(meta.delta_l2_fp16);

        uint32_t lo32 = 0u;
        uint32_t hi32 = 0u;
        std::memcpy(&lo32, meta.c_packed, 4);
        std::memcpy(&hi32, meta.c_packed + 4, 4);

        const __m512i vpacked = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int>(lo32))),
            _mm256_set1_epi32(static_cast<int>(hi32)),
            1
        );
        const __m512i vnib = _mm512_and_si512(_mm512_srlv_epi32(vpacked, vshift), vmask);
        const __m512 vc_q = _mm512_cvtepi32_ps(_mm512_sub_epi32(vnib, vbias));
        const float dot_q = _mm512_reduce_add_ps(_mm512_mul_ps(vu, vc_q));
        const float shift_raw = dot_q * step;

        const float delta_inf = 0.5f * step * (1.0f + 1e-6f) + 1e-14f;
        const float eps_round_raw = std::min(u_l1 * delta_inf, u_l2 * delta_l2);
        const float eps_orth_raw = qo_l2 * rho_orth;
        const float eps_fp_raw =
            u_l2 * (gd_base + orth_def4 * scale_c)
            + ulp_q * (rho_orth + 4.0f * scale_c)
            + 1e-12f;

        const float ad = (approx_raw_dots != nullptr) ? approx_raw_dots[s] : 0.0f;
        KeyWiScoreResult& r = out_results[s];
        r.approx_logit = ad * logit_scale;
        r.shift_logit = shift_raw * logit_scale;
        r.corrected_logit = (ad + shift_raw) * logit_scale;
        r.eps_round = eps_round_raw * logit_scale;
        r.eps_orth = eps_orth_raw * logit_scale;
        r.eps_fp = eps_fp_raw * logit_scale;
        r.eps_total = (eps_round_raw + eps_orth_raw + eps_fp_raw) * logit_scale;

        if (query_bad || is_meta_fail_closed(meta) || !std::isfinite(r.eps_total)) {
            r.eps_total = inf;
            r.eps_raw = inf;
            r.skip = false;
        } else {
            r.eps_raw = std::abs(r.shift_logit) + r.eps_total;
            r.skip = (r.eps_total <= tau);
        }
        skipped += r.skip ? 1 : 0;
    }
    return skipped;
#else
    return certify_batch_scalar(basis, prep, approx_raw_dots, metas, n_keys, logit_scale, tau, out_results);
#endif
}

inline int certify_batch(
    const KeyWiBasis16& basis,
    const KeyWiQueryPrep16& prep,
    const float* approx_raw_dots,
    const KeyWiMeta16* metas,
    int n_keys,
    float logit_scale,
    float tau,
    KeyWiScoreResult* out_results
) noexcept {
#if SPHERELUT_KEYWI_HAS_AVX512
    return certify_batch_avx512(basis, prep, approx_raw_dots, metas, n_keys, logit_scale, tau, out_results);
#else
    return certify_batch_scalar(basis, prep, approx_raw_dots, metas, n_keys, logit_scale, tau, out_results);
#endif
}

inline int score_batch(
    const KeyWiBasis16& basis,
    const KeyWiQueryPrep16& prep,
    const float* q,
    const float* k_hat_batch,       // [n_keys, 128] or nullptr
    const KeyWiMeta16* metas,       // [n_keys]
    int n_keys,
    float logit_scale,
    float tau,
    KeyWiScoreResult* out_results   // [n_keys]
) noexcept {
    int skipped = 0;
    for (int s = 0; s < n_keys; ++s) {
        const float* kh = (k_hat_batch != nullptr) ? (k_hat_batch + static_cast<std::size_t>(s) * kHeadDim) : nullptr;
        out_results[s] = score_key(basis, prep, q, kh, metas[s], logit_scale, tau);
        skipped += out_results[s].skip ? 1 : 0;
    }
    return skipped;
}

}  // namespace spherelut::keywi
