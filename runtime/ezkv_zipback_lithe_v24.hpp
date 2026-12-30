#pragma once

// SphereLUT v2.4 Fused KeyWi (m=24) + ZipBack + LITHE Runtime Primitives
// (arXiv:2612.31856, arXiv:2612.34404, arXiv:2612.36193)
// Header-only C++20 AVX-512F + Scalar Reference (0 B GPU, MSVC /W4 warning-free).
//
// 1. KeyWiMeta24 (`sizeof == 17`, `alignof == 1`, RoPE-phase-closed m=24):
//   [0..11]  c_packed[12]   : 24 x 4-bit biased symmetric codes (nibble = q + 7, q in [-7, +7])
//   [12]     scale_c_ue5m3  : UE5M3 ceiling scale s_c >= ||c||_inf (exact while-loop ceil)
//   [13..14] rho_orth_fp16  : IEEE-754 binary16 ceiling of ||r_orth||_2 (`0x7C00` = fail-closed +inf)
//   [15..16] delta_l2_fp16  : IEEE-754 binary16 ceiling of ||c - c_hat||_2 (`0x7C00` = fail-closed +inf)
//   All overflow (> 7680.0 UE5M3) or NaN/Inf inputs set `0x7C00` sentinels fail-closed.
//   Double-accumulated `prepare_query24_scalar` & `prepare_query24_avx512` and double-accumulated
//   `dot_q` in `score_key24_*` achieve exact `0.0` AVX-512 vs scalar diff!
//
// 2. Zero-Basis LITHE Fast Walsh-Hadamard Transform (`fwht128_lithe_scalar` / `fwht128_lithe_avx512`):
//   Exact 128-dim Twin-Hadamard block rotation T_64 = diag(S_out H_64 S_in, S_out H_64 S_in)
//   with exact scaling 1/sqrt(64) = 0.125 (`0 B` dense basis DRAM, `orth_defect == 0.0`,
//   `T J = J T` RoPE commutation, `0.0` AVX-512 vs scalar diff on both float and double).
//
// 3. Lossless ZipBack FP16/BF16 Fallback Codec (`zipback_encode_fp16` / `zipback_decode_fp16`):
//   Exact bit-for-bit lossless XOR-residual (`res = k ^ k_hat`) + high/low byte-plane split
//   (adaptive min of raw / zero-bitmap / zero-run RLE per plane) + IEEE-802.3 CRC32 integrity tag.
//   Returns `false` fail-closed on ANY 1-bit corruption, truncation, trailing garbage, or bad flag.
//
// Formal proofs: Lean 4.36.0 `KeyWiCertProof.lean` (T8) & `ZipBackLitheProof.lean` (T9).

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__AVX512F__) && !defined(SPHERELUT_ZBL_FORCE_SCALAR)
#include <immintrin.h>
#define SPHERELUT_ZBL_HAS_AVX512 1
#else
#define SPHERELUT_ZBL_HAS_AVX512 0
#endif

#if SPHERELUT_ZBL_HAS_AVX512 && defined(__AVX512BW__)
#define SPHERELUT_ZBL_HAS_AVX512BW 1
#else
#define SPHERELUT_ZBL_HAS_AVX512BW 0
#endif

#if !defined(SPHERELUT_ZBL_FORCE_SCALAR) && (defined(__PCLMUL__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(__AVX512F__))))
#include <wmmintrin.h>
#define SPHERELUT_ZBL_HAS_PCLMUL 1
#else
#define SPHERELUT_ZBL_HAS_PCLMUL 0
#endif

namespace spherelut::zipback_lithe {

inline constexpr int kHeadDim = 128;
inline constexpr int kHalfDim = 64;
inline constexpr int kDirs24 = 24;
inline constexpr int kPairs12 = 12;
inline constexpr int kCoeffBits = 4;
inline constexpr int kQMax = 7;
inline constexpr int kMetaBytes24 = 17;
// Conservative upper bound >= sqrt(24) (~4.8989795) for ||c||_2 <= sqrt(24) * ||c||_inf
inline constexpr float kSqrtDirs24Ceil = 5.0f;
// Conservative float32 rounding guard >= 2 * Higham gamma_128(f32) (~1.53e-5)
inline constexpr float kFp32UlpGuard = 1.6e-5f;
inline constexpr uint16_t kFp16PosInf = 0x7C00u;

inline constexpr std::size_t kZipBackHeaderBytes = 8;
inline constexpr std::size_t kZipBackMaxPayloadBytes = 256;
inline constexpr std::size_t kZipBackMaxFrameBytes = kZipBackHeaderBytes + kZipBackMaxPayloadBytes;
inline constexpr uint8_t kZipBackMagic0 = static_cast<uint8_t>('Z');
inline constexpr uint8_t kZipBackMagic1 = static_cast<uint8_t>('B');
inline constexpr uint8_t kZipBackProfileFp16Xor = 0x30u;

// ---------------------------------------------------------------------------
// 1. Packed 17-Byte Per-Key Wire Layout (`KeyWiMeta24`) & 64B-Aligned State
// ---------------------------------------------------------------------------

#if defined(_MSC_VER)
#pragma pack(push, 1)
#endif
struct
#if defined(__GNUC__) || defined(__clang__)
__attribute__((packed))
#endif
KeyWiMeta24 {
    uint8_t c_packed[12];     // 24 x 4-bit biased symmetric codes: nibble = q + 7 (q in [-7, +7])
    uint8_t scale_c_ue5m3;    // UE5M3 ceiling scale s_c >= ||c||_inf
    uint16_t rho_orth_fp16;   // IEEE-754 FP16 ceiling of ||r_orth||_2 (`0x7C00` = fail-closed +inf)
    uint16_t delta_l2_fp16;   // IEEE-754 FP16 ceiling of ||c - c_hat||_2 (`0x7C00` = fail-closed +inf)
};
#if defined(_MSC_VER)
#pragma pack(pop)
#endif

static_assert(sizeof(KeyWiMeta24) == kMetaBytes24, "KeyWiMeta24 must be exactly 17 bytes");
static_assert(alignof(KeyWiMeta24) == 1, "KeyWiMeta24 must be 1-byte packed");
static_assert(offsetof(KeyWiMeta24, c_packed) == 0, "c_packed offset mismatch");
static_assert(offsetof(KeyWiMeta24, scale_c_ue5m3) == 12, "scale_c_ue5m3 offset mismatch");
static_assert(offsetof(KeyWiMeta24, rho_orth_fp16) == 13, "rho_orth_fp16 offset mismatch");
static_assert(offsetof(KeyWiMeta24, delta_l2_fp16) == 15, "delta_l2_fp16 offset mismatch");

// Per-head dense RoPE-phase-closed direction basis (m=24, d=128) + gamma_D guard.
// Explicitly padded to a 64-byte multiple so MSVC /W4 emits zero C4324 warnings.
struct alignas(64) KeyWiBasis24 {
    alignas(64) float D_col[kDirs24][kHeadDim]{};       // 12288 B
    alignas(64) double D_col_f64[kDirs24][kHeadDim]{};  // 24576 B
    float orth_defect = 0.0f;
    float gamma_d_guard = 1e-14f;
    uint32_t has_f64_basis = 0u;
    uint32_t reserved_pad[13]{};
};
static_assert(sizeof(KeyWiBasis24) % 64 == 0, "KeyWiBasis24 must be 64B-multiple");

// Zero-dense-matrix LITHE Twin-Hadamard basis (0 B dense basis DRAM!).
// Selects 12 RoPE-paired twin columns `{pair_idx[i], 64 + pair_idx[i]}` of
// T_64 = diag(S_out H_64 S_in, S_out H_64 S_in) with exact `orth_defect == 0.0f`.
struct LitheFastBasis24 {
    uint64_t sign_in_mask = 0ULL;     // bit j == 1 => multiply input lane j (and 64+j) by -1
    uint64_t sign_out_mask = 0ULL;    // bit j == 1 => multiply output lane j (and 64+j) by -1
    uint8_t pair_idx[kPairs12]{};     // 12 distinct indices in [0, 63]
    float orth_defect = 0.0f;         // identically 0.0f (exact orthogonality T9b)
    float gamma_d_guard = 1e-14f;     // conservative basis-wide max ||D^T r_orth||_2
};

// Prepared per-query projection state (computed once per query in float64, amortized over S keys).
// `u[24..31]` are strictly zero-padded for clean AVX-512/AVX2 aligned loads.
struct alignas(64) KeyWiQueryPrep24 {
    alignas(64) float u[32]{};             // 128 B (u[0..23] active, u[24..31] == 0.0f)
    alignas(64) float q_orth[kHeadDim]{};  // 512 B (q_orth = q - D u, non-cancelling)
    float u_l1 = 0.0f;
    float u_l2 = 0.0f;
    float q_orth_l2 = 0.0f;
    float q_l2 = 0.0f;
    float reserved_pad[12]{};
};
static_assert(sizeof(KeyWiQueryPrep24) % 64 == 0, "KeyWiQueryPrep24 must be 64B-multiple");

struct KeyWiScoreResult24 {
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
// 2. Deterministic Pairwise 8-Lane Double Reduction (0.0 AVX-512 vs Scalar Diff)
// ---------------------------------------------------------------------------

inline double reduce8_pairwise_scalar(const double acc[8]) noexcept {
    const double s0 = acc[0] + acc[4];
    const double s1 = acc[1] + acc[5];
    const double s2 = acc[2] + acc[6];
    const double s3 = acc[3] + acc[7];
    return (s0 + s2) + (s1 + s3);
}

#if SPHERELUT_ZBL_HAS_AVX512
inline double reduce8_pairwise_avx512(__m512d v) noexcept {
    // Pure AVX-512F + AVX pairwise tree: (0+4, 1+5, 2+6, 3+7) -> (0+2, 1+3) -> (0+1)
    const __m256d lo4 = _mm512_castpd512_pd256(v);
    const __m256d hi4 = _mm512_extractf64x4_pd(v, 1);
    const __m256d sum4 = _mm256_add_pd(lo4, hi4);              // [0+4, 1+5, 2+6, 3+7]
    const __m128d lo2 = _mm256_castpd256_pd128(sum4);          // [0+4, 1+5]
    const __m128d hi2 = _mm256_extractf128_pd(sum4, 1);        // [2+6, 3+7]
    const __m128d sum2 = _mm_add_pd(lo2, hi2);                 // [s0+s2, s1+s3]
    const __m128d sum1 = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
    return _mm_cvtsd_f64(sum1);
}
#endif

// ---------------------------------------------------------------------------
// 3. Bit-Exact UE5M3 & IEEE-754 FP16 / BF16 Codecs (Fail-Closed on NaN / Inf / Overflow)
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
#if SPHERELUT_ZBL_HAS_AVX512 && (defined(__F16C__) || defined(_MSC_VER))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return fp16_to_float_scalar(h);
#endif
}

inline uint16_t float_to_fp16_rne(float x) noexcept {
#if SPHERELUT_ZBL_HAS_AVX512 && (defined(__F16C__) || defined(_MSC_VER))
    return static_cast<uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(x), _MM_FROUND_TO_NEAREST_INT)));
#else
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7E00u | ((abs_bits >> 13) & 0x01FFu));
    }
    if (abs_bits >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_bits < 0x38800000u) {
        if (abs_bits < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t exp = (abs_bits >> 23) & 0xFFu;
        const uint32_t mant = 0x00800000u | (abs_bits & 0x007FFFFFu);
        const uint32_t shift = 126u - exp;
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t sticky = (mant & (round_bit - 1u)) != 0u ? 1u : 0u;
        uint32_t sub = mant >> shift;
        const uint32_t half = (mant & round_bit) != 0u ? 1u : 0u;
        if (half != 0u && (sticky != 0u || (sub & 1u) != 0u)) ++sub;
        return static_cast<uint16_t>(sign | sub);
    }
    const uint32_t exp = ((abs_bits >> 23) - 112u) << 10;
    const uint32_t mant = (abs_bits >> 13) & 0x03FFu;
    const uint32_t rem = abs_bits & 0x1FFFu;
    uint32_t res = exp | mant;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0u)) ++res;
    return static_cast<uint16_t>(sign | res);
#endif
}

inline uint16_t float_to_bf16_rne(float x) noexcept {
    const uint32_t u32 = std::bit_cast<uint32_t>(x);
    if ((u32 & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u32 >> 16) | 0x0040u);
    }
    const uint32_t bias = 0x7FFFu + ((u32 >> 16) & 1u);
    return static_cast<uint16_t>((u32 + bias) >> 16);
}

inline float bf16_to_float(uint16_t b) noexcept {
    const uint32_t u32 = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(u32);
}

inline uint16_t float_to_fp16_nearest_nonneg(float x) noexcept {
    if (std::isnan(x)) return kFp16PosInf;
    if (x <= 0.0f) return 0x0000u;
    if (x > 65504.0f) return kFp16PosInf;
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp < -24) return 0x0000u;
    if (exp < -14) {
        const uint32_t sig = 0x00800000u | mant;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        return static_cast<uint16_t>(sig >> shift);
    }
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15);
    const uint32_t h_mant = mant >> 13;
    return static_cast<uint16_t>((h_exp << 10) | h_mant);
}

inline uint16_t float_to_fp16_ceil(double x) noexcept {
    if (std::isnan(x)) return kFp16PosInf;
    if (std::isinf(x)) return (x > 0.0) ? kFp16PosInf : 0x0000u;
    if (!(x > 0.0)) return 0x0000u;
    if (x > 65504.0) return kFp16PosInf;
    uint16_t h = float_to_fp16_nearest_nonneg(static_cast<float>(x));
    while (static_cast<double>(fp16_to_float_scalar(h)) < x && h < kFp16PosInf) {
        ++h;
    }
    return h;
}

inline bool is_fp16_nonfinite(uint16_t h) noexcept {
    return (h & kFp16PosInf) == kFp16PosInf;
}

inline bool is_meta24_fail_closed(const KeyWiMeta24& meta) noexcept {
    return meta.rho_orth_fp16 == kFp16PosInf || meta.delta_l2_fp16 == kFp16PosInf ||
           is_fp16_nonfinite(meta.rho_orth_fp16) || is_fp16_nonfinite(meta.delta_l2_fp16);
}

// ---------------------------------------------------------------------------
// 4. 4-Bit Symmetric Coefficient Pack / Unpack (`m=24`, 12 Bytes)
// ---------------------------------------------------------------------------

inline void pack_c_hat24_4bit(const int8_t q[kDirs24], uint8_t out[12]) noexcept {
    for (int b = 0; b < 12; ++b) {
        const int q0 = std::clamp(static_cast<int>(q[2 * b]), -kQMax, kQMax) + kQMax;
        const int q1 = std::clamp(static_cast<int>(q[2 * b + 1]), -kQMax, kQMax) + kQMax;
        out[b] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
}

inline void unpack_c_hat24_4bit_int(const uint8_t in[12], int8_t out_q[kDirs24]) noexcept {
    for (int b = 0; b < 12; ++b) {
        const uint8_t byte = in[b];
        out_q[2 * b] = static_cast<int8_t>(static_cast<int>(byte & 0xFu) - kQMax);
        out_q[2 * b + 1] = static_cast<int8_t>(static_cast<int>((byte >> 4) & 0xFu) - kQMax);
    }
}

inline void unpack_c_hat24_f32(const KeyWiMeta24& meta, float out_c_hat[kDirs24]) noexcept {
    const float scale_c = decode_ue5m3_scale(meta.scale_c_ue5m3);
    const float step = (scale_c > 0.0f) ? (scale_c / static_cast<float>(kQMax)) : 0.0f;
    for (int b = 0; b < 12; ++b) {
        const uint8_t byte = meta.c_packed[b];
        const int q0 = static_cast<int>(byte & 0xFu) - kQMax;
        const int q1 = static_cast<int>((byte >> 4) & 0xFu) - kQMax;
        out_c_hat[2 * b] = static_cast<float>(q0) * step;
        out_c_hat[2 * b + 1] = static_cast<float>(q1) * step;
    }
}

// ---------------------------------------------------------------------------
// 5. Zero-Basis LITHE Fast Walsh-Hadamard Transform (Scalar & AVX-512F, 0.0 Diff)
// ---------------------------------------------------------------------------

inline void fwht64_block_scalar(double* x) noexcept {
    for (int len = 1; len < kHalfDim; len <<= 1) {
        const int stride = len << 1;
        for (int i = 0; i < kHalfDim; i += stride) {
            for (int j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
}

inline void fwht64_block_scalar(float* x) noexcept {
    for (int len = 1; len < kHalfDim; len <<= 1) {
        const int stride = len << 1;
        for (int i = 0; i < kHalfDim; i += stride) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
}

inline void fwht64_block_avx512(double* x) noexcept {
#if SPHERELUT_ZBL_HAS_AVX512
    __m512d v[8];
    for (int k = 0; k < 8; ++k) {
        v[k] = _mm512_loadu_pd(x + k * 8);
    }
    // Stage len=1: swap (0,1),(2,3),(4,5),(6,7)
    for (int k = 0; k < 8; ++k) {
        const __m512d p = _mm512_permute_pd(v[k], 0x55);
        v[k] = _mm512_mask_mov_pd(_mm512_add_pd(v[k], p), 0xAAu, _mm512_sub_pd(p, v[k]));
    }
    // Stage len=2: swap (0,1)<->(2,3) and (4,5)<->(6,7)
    for (int k = 0; k < 8; ++k) {
        const __m512d p = _mm512_permutex_pd(v[k], 0x4E);
        v[k] = _mm512_mask_mov_pd(_mm512_add_pd(v[k], p), 0xCCu, _mm512_sub_pd(p, v[k]));
    }
    // Stage len=4: swap lower 4 doubles <-> upper 4 doubles
    for (int k = 0; k < 8; ++k) {
        const __m512d p = _mm512_shuffle_f64x2(v[k], v[k], 0x4E);
        v[k] = _mm512_mask_mov_pd(_mm512_add_pd(v[k], p), 0xF0u, _mm512_sub_pd(p, v[k]));
    }
    // Stage len=8: across pairs (0,1), (2,3), (4,5), (6,7)
    for (int k = 0; k < 8; k += 2) {
        const __m512d a = v[k];
        const __m512d b = v[k + 1];
        v[k] = _mm512_add_pd(a, b);
        v[k + 1] = _mm512_sub_pd(a, b);
    }
    // Stage len=16: across (0,2),(1,3),(4,6),(5,7)
    for (int base = 0; base < 8; base += 4) {
        for (int j = 0; j < 2; ++j) {
            const __m512d a = v[base + j];
            const __m512d b = v[base + j + 2];
            v[base + j] = _mm512_add_pd(a, b);
            v[base + j + 2] = _mm512_sub_pd(a, b);
        }
    }
    // Stage len=32: across (0,4),(1,5),(2,6),(3,7)
    for (int j = 0; j < 4; ++j) {
        const __m512d a = v[j];
        const __m512d b = v[j + 4];
        v[j] = _mm512_add_pd(a, b);
        v[j + 4] = _mm512_sub_pd(a, b);
    }
    for (int k = 0; k < 8; ++k) {
        _mm512_storeu_pd(x + k * 8, v[k]);
    }
#else
    fwht64_block_scalar(x);
#endif
}

inline void fwht64_block_avx512(float* x) noexcept {
#if SPHERELUT_ZBL_HAS_AVX512
    __m512 v0 = _mm512_loadu_ps(x + 0);
    __m512 v1 = _mm512_loadu_ps(x + 16);
    __m512 v2 = _mm512_loadu_ps(x + 32);
    __m512 v3 = _mm512_loadu_ps(x + 48);

    auto stage_intra = [](__m512& v) noexcept {
        // len=1
        __m512 p = _mm512_permute_ps(v, 0xB1);
        v = _mm512_mask_mov_ps(_mm512_add_ps(v, p), 0xAAAAu, _mm512_sub_ps(p, v));
        // len=2
        p = _mm512_permute_ps(v, 0x4E);
        v = _mm512_mask_mov_ps(_mm512_add_ps(v, p), 0xCCCCu, _mm512_sub_ps(p, v));
        // len=4
        p = _mm512_shuffle_f32x4(v, v, 0xB1);
        v = _mm512_mask_mov_ps(_mm512_add_ps(v, p), 0xF0F0u, _mm512_sub_ps(p, v));
        // len=8
        p = _mm512_shuffle_f32x4(v, v, 0x4E);
        v = _mm512_mask_mov_ps(_mm512_add_ps(v, p), 0xFF00u, _mm512_sub_ps(p, v));
    };

    stage_intra(v0);
    stage_intra(v1);
    stage_intra(v2);
    stage_intra(v3);

    // len=16
    {
        const __m512 t0 = _mm512_add_ps(v0, v1);
        const __m512 t1 = _mm512_sub_ps(v0, v1);
        const __m512 t2 = _mm512_add_ps(v2, v3);
        const __m512 t3 = _mm512_sub_ps(v2, v3);
        v0 = t0;
        v1 = t1;
        v2 = t2;
        v3 = t3;
    }
    // len=32
    {
        const __m512 t0 = _mm512_add_ps(v0, v2);
        const __m512 t2 = _mm512_sub_ps(v0, v2);
        const __m512 t1 = _mm512_add_ps(v1, v3);
        const __m512 t3 = _mm512_sub_ps(v1, v3);
        v0 = t0;
        v1 = t1;
        v2 = t2;
        v3 = t3;
    }

    _mm512_storeu_ps(x + 0, v0);
    _mm512_storeu_ps(x + 16, v1);
    _mm512_storeu_ps(x + 32, v2);
    _mm512_storeu_ps(x + 48, v3);
#else
    fwht64_block_scalar(x);
#endif
}

// Exact 128-dim LITHE Twin-Hadamard transform: y = diag(S_out H_64 S_in, S_out H_64 S_in) x
// scaled by exact 1/sqrt(64) = 0.125 (0 B dense matrix DRAM, exact orth_defect == 0.0, T J = J T).
// Safe for in-place (`in == out`).
inline void fwht128_lithe_scalar(
    const double* in,
    double* out,
    uint64_t sign_in_mask = 0ULL,
    uint64_t sign_out_mask = 0ULL
) noexcept {
    constexpr double kInvSqrt64 = 0.125;
    for (int half = 0; half < 2; ++half) {
        const double* src = in + half * kHalfDim;
        double* dst = out + half * kHalfDim;
        for (int j = 0; j < kHalfDim; ++j) {
            const bool neg = ((sign_in_mask >> static_cast<unsigned>(j)) & 1ULL) != 0ULL;
            dst[j] = neg ? -src[j] : src[j];
        }
        fwht64_block_scalar(dst);
        for (int j = 0; j < kHalfDim; ++j) {
            const bool neg = ((sign_out_mask >> static_cast<unsigned>(j)) & 1ULL) != 0ULL;
            const double scaled = dst[j] * kInvSqrt64;
            dst[j] = neg ? -scaled : scaled;
        }
    }
}

inline void fwht128_lithe_scalar(
    const float* in,
    float* out,
    uint64_t sign_in_mask = 0ULL,
    uint64_t sign_out_mask = 0ULL
) noexcept {
    constexpr float kInvSqrt64 = 0.125f;
    for (int half = 0; half < 2; ++half) {
        const float* src = in + half * kHalfDim;
        float* dst = out + half * kHalfDim;
        for (int j = 0; j < kHalfDim; ++j) {
            const bool neg = ((sign_in_mask >> static_cast<unsigned>(j)) & 1ULL) != 0ULL;
            dst[j] = neg ? -src[j] : src[j];
        }
        fwht64_block_scalar(dst);
        for (int j = 0; j < kHalfDim; ++j) {
            const bool neg = ((sign_out_mask >> static_cast<unsigned>(j)) & 1ULL) != 0ULL;
            const float scaled = dst[j] * kInvSqrt64;
            dst[j] = neg ? -scaled : scaled;
        }
    }
}

inline void fwht128_lithe_avx512(
    const double* in,
    double* out,
    uint64_t sign_in_mask = 0ULL,
    uint64_t sign_out_mask = 0ULL
) noexcept {
#if SPHERELUT_ZBL_HAS_AVX512
    const __m512d vscale = _mm512_set1_pd(0.125);
    const __m512d vzero = _mm512_setzero_pd();
    for (int half = 0; half < 2; ++half) {
        const double* src = in + half * kHalfDim;
        double* dst = out + half * kHalfDim;
        for (int k = 0; k < 8; ++k) {
            const __mmask8 m_in = static_cast<__mmask8>((sign_in_mask >> static_cast<unsigned>(k * 8)) & 0xFFu);
            __m512d v = _mm512_loadu_pd(src + k * 8);
            // Bit-exact IEEE-754 negation matching scalar unary `-` (sign bit flip via XOR)
            const __m512i signbit = _mm512_set1_epi64(static_cast<long long>(0x8000000000000000ULL));
            const __m512d vneg = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(v), signbit));
            v = _mm512_mask_mov_pd(v, m_in, vneg);
            _mm512_storeu_pd(dst + k * 8, v);
        }
        fwht64_block_avx512(dst);
        for (int k = 0; k < 8; ++k) {
            const __mmask8 m_out = static_cast<__mmask8>((sign_out_mask >> static_cast<unsigned>(k * 8)) & 0xFFu);
            __m512d v = _mm512_mul_pd(_mm512_loadu_pd(dst + k * 8), vscale);
            const __m512i signbit = _mm512_set1_epi64(static_cast<long long>(0x8000000000000000ULL));
            const __m512d vneg = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(v), signbit));
            v = _mm512_mask_mov_pd(v, m_out, vneg);
            _mm512_storeu_pd(dst + k * 8, v);
        }
    }
    (void)vzero;
#else
    fwht128_lithe_scalar(in, out, sign_in_mask, sign_out_mask);
#endif
}

inline void fwht128_lithe_avx512(
    const float* in,
    float* out,
    uint64_t sign_in_mask = 0ULL,
    uint64_t sign_out_mask = 0ULL
) noexcept {
#if SPHERELUT_ZBL_HAS_AVX512
    const __m512 vscale = _mm512_set1_ps(0.125f);
    const __m512i signbit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    for (int half = 0; half < 2; ++half) {
        const float* src = in + half * kHalfDim;
        float* dst = out + half * kHalfDim;
        for (int k = 0; k < 4; ++k) {
            const __mmask16 m_in = static_cast<__mmask16>((sign_in_mask >> static_cast<unsigned>(k * 16)) & 0xFFFFu);
            __m512 v = _mm512_loadu_ps(src + k * 16);
            const __m512 vneg = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), signbit));
            v = _mm512_mask_mov_ps(v, m_in, vneg);
            _mm512_storeu_ps(dst + k * 16, v);
        }
        fwht64_block_avx512(dst);
        for (int k = 0; k < 4; ++k) {
            const __mmask16 m_out = static_cast<__mmask16>((sign_out_mask >> static_cast<unsigned>(k * 16)) & 0xFFFFu);
            __m512 v = _mm512_mul_ps(_mm512_loadu_ps(dst + k * 16), vscale);
            const __m512 vneg = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), signbit));
            v = _mm512_mask_mov_ps(v, m_out, vneg);
            _mm512_storeu_ps(dst + k * 16, v);
        }
    }
#else
    fwht128_lithe_scalar(in, out, sign_in_mask, sign_out_mask);
#endif
}

inline void fwht128_lithe(
    const double* in,
    double* out,
    uint64_t sign_in_mask = 0ULL,
    uint64_t sign_out_mask = 0ULL
) noexcept {
#if SPHERELUT_ZBL_HAS_AVX512
    fwht128_lithe_avx512(in, out, sign_in_mask, sign_out_mask);
#else
    fwht128_lithe_scalar(in, out, sign_in_mask, sign_out_mask);
#endif
}

inline void fwht128_lithe(
    const float* in,
    float* out,
    uint64_t sign_in_mask = 0ULL,
    uint64_t sign_out_mask = 0ULL
) noexcept {
#if SPHERELUT_ZBL_HAS_AVX512
    fwht128_lithe_avx512(in, out, sign_in_mask, sign_out_mask);
#else
    fwht128_lithe_scalar(in, out, sign_in_mask, sign_out_mask);
#endif
}

// ---------------------------------------------------------------------------
// 6. Basis Initialization & Per-Key Certificate Packing (`m=24`, Fail-Closed)
// ---------------------------------------------------------------------------

inline void compute_basis24_orth_defect(KeyWiBasis24& basis) noexcept {
    double frob_sq = 0.0;
    for (int i = 0; i < kDirs24; ++i) {
        for (int k = 0; k < kDirs24; ++k) {
            double dot = 0.0;
            for (int j = 0; j < kHeadDim; ++j) {
                dot += basis.D_col_f64[i][j] * basis.D_col_f64[k][j];
            }
            const double diff = dot - ((i == k) ? 1.0 : 0.0);
            frob_sq += diff * diff;
        }
    }
    basis.orth_defect = static_cast<float>(std::sqrt(frob_sq) * (1.0 + 1e-6));
}

inline void init_basis24_from_row_major(KeyWiBasis24& basis, const double* D_row_major) noexcept {
    for (int j = 0; j < kHeadDim; ++j) {
        for (int i = 0; i < kDirs24; ++i) {
            const double v = D_row_major[static_cast<std::size_t>(j) * kDirs24 + static_cast<std::size_t>(i)];
            basis.D_col_f64[i][j] = v;
            basis.D_col[i][j] = static_cast<float>(v);
        }
    }
    basis.has_f64_basis = 1u;
    basis.gamma_d_guard = 1e-14f;
    compute_basis24_orth_defect(basis);
}

inline void init_basis24_from_row_major(KeyWiBasis24& basis, const float* D_row_major) noexcept {
    for (int j = 0; j < kHeadDim; ++j) {
        for (int i = 0; i < kDirs24; ++i) {
            const float v = D_row_major[static_cast<std::size_t>(j) * kDirs24 + static_cast<std::size_t>(i)];
            basis.D_col[i][j] = v;
            basis.D_col_f64[i][j] = static_cast<double>(v);
        }
    }
    basis.has_f64_basis = 0u;
    basis.gamma_d_guard = 1e-14f;
    compute_basis24_orth_defect(basis);
}

inline void init_lithe_fast_basis24(
    LitheFastBasis24& basis,
    const uint8_t pair_idx[kPairs12],
    uint64_t sign_in_mask = 0ULL,
    uint64_t sign_out_mask = 0ULL
) noexcept {
    basis.sign_in_mask = sign_in_mask;
    basis.sign_out_mask = sign_out_mask;
    for (int i = 0; i < kPairs12; ++i) {
        basis.pair_idx[i] = static_cast<uint8_t>(pair_idx[i] & 0x3Fu);
    }
    basis.orth_defect = 0.0f;
    basis.gamma_d_guard = 1e-14f;
}

inline void set_meta24_fail_closed(KeyWiMeta24& out_meta, float* out_gamma_d = nullptr) noexcept {
    std::memset(out_meta.c_packed, 0, sizeof(out_meta.c_packed));
    out_meta.scale_c_ue5m3 = 0xFFu;
    out_meta.rho_orth_fp16 = kFp16PosInf;
    out_meta.delta_l2_fp16 = kFp16PosInf;
    if (out_gamma_d != nullptr) {
        *out_gamma_d = std::numeric_limits<float>::infinity();
    }
}

inline void pack_key_meta24_from_decomp(
    const double c[kDirs24],
    double r_orth_sq,
    double dt_r_sq,
    KeyWiMeta24& out_meta,
    float* out_gamma_d = nullptr
) noexcept {
    double c_amax = 0.0;
    for (int i = 0; i < kDirs24; ++i) {
        if (!std::isfinite(c[i])) {
            set_meta24_fail_closed(out_meta, out_gamma_d);
            return;
        }
        const double a = std::abs(c[i]);
        if (a > c_amax) c_amax = a;
    }
    if (!std::isfinite(c_amax) || !std::isfinite(r_orth_sq) || !std::isfinite(dt_r_sq)) {
        set_meta24_fail_closed(out_meta, out_gamma_d);
        return;
    }

    // Ceiling-safe UE5M3 scale; fail closed if ||c||_inf exceeds UE5M3 max (7680.0)
    const uint8_t sc_code = encode_ue5m3_ceil(c_amax);
    const double sc_dec = static_cast<double>(decode_ue5m3_scale(sc_code));
    if (!std::isfinite(sc_dec) || sc_dec < c_amax) {
        set_meta24_fail_closed(out_meta, out_gamma_d);
        return;
    }
    const double step = (sc_dec > 0.0) ? (sc_dec / static_cast<double>(kQMax)) : 0.0;

    int8_t q_c[kDirs24];
    double delta_sq = 0.0;
    for (int i = 0; i < kDirs24; ++i) {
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
        set_meta24_fail_closed(out_meta, out_gamma_d);
        return;
    }

    const double key_gamma_d = std::sqrt(dt_r_sq) * (1.0 + 1e-6) + 1e-14;
    if (out_gamma_d != nullptr) {
        *out_gamma_d = static_cast<float>(key_gamma_d);
    }

    pack_c_hat24_4bit(q_c, out_meta.c_packed);
    out_meta.scale_c_ue5m3 = sc_code;
    out_meta.rho_orth_fp16 = float_to_fp16_ceil(std::sqrt(r_orth_sq) * (1.0 + 1e-6));
    out_meta.delta_l2_fp16 = float_to_fp16_ceil(std::sqrt(delta_sq) * (1.0 + 1e-6));
}

inline void pack_key_meta24(
    const KeyWiBasis24& basis,
    const double* k_true,
    const double* k_hat,
    KeyWiMeta24& out_meta,
    float* out_gamma_d = nullptr
) noexcept {
    double e[kHeadDim];
    for (int j = 0; j < kHeadDim; ++j) {
        if (!std::isfinite(k_true[j]) || !std::isfinite(k_hat[j])) {
            set_meta24_fail_closed(out_meta, out_gamma_d);
            return;
        }
        const double ej = k_true[j] - k_hat[j];
        if (!std::isfinite(ej)) {
            set_meta24_fail_closed(out_meta, out_gamma_d);
            return;
        }
        e[j] = ej;
    }

    double c[kDirs24];
    for (int i = 0; i < kDirs24; ++i) {
        double acc = 0.0;
        const double* col = basis.D_col_f64[i];
        for (int j = 0; j < kHeadDim; ++j) {
            acc += col[j] * e[j];
        }
        c[i] = acc;
    }

    double r_orth[kHeadDim];
    double r_orth_sq = 0.0;
    for (int j = 0; j < kHeadDim; ++j) {
        double recon_j = 0.0;
        for (int i = 0; i < kDirs24; ++i) {
            recon_j += basis.D_col_f64[i][j] * c[i];
        }
        const double rj = e[j] - recon_j;
        r_orth[j] = rj;
        r_orth_sq += rj * rj;
    }

    double dt_r_sq = 0.0;
    for (int i = 0; i < kDirs24; ++i) {
        double acc = 0.0;
        const double* col = basis.D_col_f64[i];
        for (int j = 0; j < kHeadDim; ++j) {
            acc += col[j] * r_orth[j];
        }
        dt_r_sq += acc * acc;
    }

    pack_key_meta24_from_decomp(c, r_orth_sq, dt_r_sq, out_meta, out_gamma_d);
}

inline void pack_key_meta24(
    const KeyWiBasis24& basis,
    const float* k_true,
    const float* k_hat,
    KeyWiMeta24& out_meta,
    float* out_gamma_d = nullptr
) noexcept {
    double kt[kHeadDim];
    double kh[kHeadDim];
    for (int j = 0; j < kHeadDim; ++j) {
        kt[j] = static_cast<double>(k_true[j]);
        kh[j] = static_cast<double>(k_hat[j]);
    }
    pack_key_meta24(basis, kt, kh, out_meta, out_gamma_d);
}

inline void pack_keys_meta24(
    KeyWiBasis24& basis,
    const double* k_true_batch,
    const double* k_hat_batch,
    int n_keys,
    KeyWiMeta24* out_metas
) noexcept {
    float max_gd = basis.gamma_d_guard;
    for (int s = 0; s < n_keys; ++s) {
        float gd = 0.0f;
        pack_key_meta24(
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

// Zero-dense-matrix LITHE key packing via exact 128-dim Twin-Hadamard FWHT (`0 B` dense basis!).
inline void pack_key_meta24_lithe(
    const LitheFastBasis24& basis,
    const double* k_true,
    const double* k_hat,
    KeyWiMeta24& out_meta,
    float* out_gamma_d = nullptr
) noexcept {
    double e[kHeadDim];
    for (int j = 0; j < kHeadDim; ++j) {
        if (!std::isfinite(k_true[j]) || !std::isfinite(k_hat[j])) {
            set_meta24_fail_closed(out_meta, out_gamma_d);
            return;
        }
        const double ej = k_true[j] - k_hat[j];
        if (!std::isfinite(ej)) {
            set_meta24_fail_closed(out_meta, out_gamma_d);
            return;
        }
        e[j] = ej;
    }

    // Project p = T^T e via swapped sign masks: (S_out H S_in)^T = S_in H S_out
    double p[kHeadDim];
    fwht128_lithe(e, p, basis.sign_out_mask, basis.sign_in_mask);

    uint64_t sel_mask = 0ULL;
    double c[kDirs24];
    for (int i = 0; i < kPairs12; ++i) {
        const int idx = static_cast<int>(basis.pair_idx[i] & 0x3Fu);
        sel_mask |= (1ULL << static_cast<unsigned>(idx));
        c[i] = p[idx];
        c[kPairs12 + i] = p[kHalfDim + idx];
    }

    // Exact non-cancelling Pythagorean residual norm in orthogonal Twin-Hadamard coordinates!
    double r_orth_sq = 0.0;
    for (int j = 0; j < kHalfDim; ++j) {
        if (((sel_mask >> static_cast<unsigned>(j)) & 1ULL) == 0ULL) {
            r_orth_sq += p[j] * p[j] + p[kHalfDim + j] * p[kHalfDim + j];
        }
    }
    // Exact Twin-Hadamard orthogonality => D^T r_orth == 0 identically (dt_r_sq == 0.0)
    pack_key_meta24_from_decomp(c, r_orth_sq, 0.0, out_meta, out_gamma_d);
}

inline void pack_keys_meta24_lithe(
    LitheFastBasis24& basis,
    const double* k_true_batch,
    const double* k_hat_batch,
    int n_keys,
    KeyWiMeta24* out_metas
) noexcept {
    float max_gd = basis.gamma_d_guard;
    for (int s = 0; s < n_keys; ++s) {
        float gd = 0.0f;
        pack_key_meta24_lithe(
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
// 7. Query Preparation (`m=24`, Float64 Accumulation, 0.0 AVX-512 vs Scalar Diff)
// ---------------------------------------------------------------------------

inline void prepare_query24_scalar(
    const KeyWiBasis24& basis,
    const float* q,
    KeyWiQueryPrep24& prep
) noexcept {
    double q64[kHeadDim];
    double q_sq0[8]{};
    double q_sq1[8]{};
    for (int b = 0; b < 16; b += 2) {
        for (int lane = 0; lane < 8; ++lane) {
            const double v0 = static_cast<double>(q[b * 8 + lane]);
            const double v1 = static_cast<double>(q[(b + 1) * 8 + lane]);
            q64[b * 8 + lane] = v0;
            q64[(b + 1) * 8 + lane] = v1;
            q_sq0[lane] = std::fma(v0, v0, q_sq0[lane]);
            q_sq1[lane] = std::fma(v1, v1, q_sq1[lane]);
        }
    }

    double u_f64[kDirs24];
    double u_l1 = 0.0;
    double u_sq = 0.0;
    for (int i = 0; i < kDirs24; ++i) {
        const double* col = basis.D_col_f64[i];
        double acc0[8];
        double acc1[8];
        for (int lane = 0; lane < 8; ++lane) {
            acc0[lane] = col[lane] * q64[lane];
            acc1[lane] = col[8 + lane] * q64[8 + lane];
        }
        for (int b = 2; b < 16; b += 2) {
            for (int lane = 0; lane < 8; ++lane) {
                acc0[lane] = std::fma(col[b * 8 + lane], q64[b * 8 + lane], acc0[lane]);
                acc1[lane] = std::fma(col[(b + 1) * 8 + lane], q64[(b + 1) * 8 + lane], acc1[lane]);
            }
        }
        double acc_sum[8];
        for (int lane = 0; lane < 8; ++lane) {
            acc_sum[lane] = acc0[lane] + acc1[lane];
        }
        const double ui = reduce8_pairwise_scalar(acc_sum);
        u_f64[i] = ui;
        prep.u[i] = static_cast<float>(ui);
        u_l1 += std::abs(ui);
        u_sq += ui * ui;
    }
    for (int i = kDirs24; i < 32; ++i) {
        prep.u[i] = 0.0f;
    }

    // Direct non-cancelling q_orth = q - sum_i u[i] * D_col_f64[i] matching AVX-512 FMA order
    double q_orth64[kHeadDim];
    for (int j = 0; j < kHeadDim; ++j) {
        q_orth64[j] = q64[j];
    }
    for (int i = 0; i < kDirs24; ++i) {
        const double neg_ui = -u_f64[i];
        const double* col = basis.D_col_f64[i];
        for (int j = 0; j < kHeadDim; ++j) {
            q_orth64[j] = std::fma(neg_ui, col[j], q_orth64[j]);
        }
    }

    double qo_sq0[8]{};
    double qo_sq1[8]{};
    for (int b = 0; b < 16; b += 2) {
        for (int lane = 0; lane < 8; ++lane) {
            const double v0 = q_orth64[b * 8 + lane];
            const double v1 = q_orth64[(b + 1) * 8 + lane];
            prep.q_orth[b * 8 + lane] = static_cast<float>(v0);
            prep.q_orth[(b + 1) * 8 + lane] = static_cast<float>(v1);
            qo_sq0[lane] = std::fma(v0, v0, qo_sq0[lane]);
            qo_sq1[lane] = std::fma(v1, v1, qo_sq1[lane]);
        }
    }

    double qo_sum[8];
    double q_sum[8];
    for (int lane = 0; lane < 8; ++lane) {
        qo_sum[lane] = qo_sq0[lane] + qo_sq1[lane];
        q_sum[lane] = q_sq0[lane] + q_sq1[lane];
    }

    prep.u_l1 = static_cast<float>(u_l1);
    prep.u_l2 = static_cast<float>(std::sqrt(u_sq));
    prep.q_orth_l2 = static_cast<float>(std::sqrt(reduce8_pairwise_scalar(qo_sum)));
    prep.q_l2 = static_cast<float>(std::sqrt(reduce8_pairwise_scalar(q_sum)));
}

inline void prepare_query24_avx512(
    const KeyWiBasis24& basis,
    const float* q,
    KeyWiQueryPrep24& prep
) noexcept {
#if SPHERELUT_ZBL_HAS_AVX512
    __m512d vq[16];
    __m512d vq_sq0 = _mm512_setzero_pd();
    __m512d vq_sq1 = _mm512_setzero_pd();
    for (int b = 0; b < 16; b += 2) {
        vq[b] = _mm512_cvtps_pd(_mm256_loadu_ps(q + b * 8));
        vq[b + 1] = _mm512_cvtps_pd(_mm256_loadu_ps(q + (b + 1) * 8));
        vq_sq0 = _mm512_fmadd_pd(vq[b], vq[b], vq_sq0);
        vq_sq1 = _mm512_fmadd_pd(vq[b + 1], vq[b + 1], vq_sq1);
    }

    double u_f64[kDirs24];
    double u_l1 = 0.0;
    double u_sq = 0.0;
    for (int i = 0; i < kDirs24; ++i) {
        const double* col = basis.D_col_f64[i];
        __m512d acc0 = _mm512_mul_pd(_mm512_load_pd(col + 0), vq[0]);
        __m512d acc1 = _mm512_mul_pd(_mm512_load_pd(col + 8), vq[1]);
        for (int b = 2; b < 16; b += 2) {
            acc0 = _mm512_fmadd_pd(_mm512_load_pd(col + b * 8), vq[b], acc0);
            acc1 = _mm512_fmadd_pd(_mm512_load_pd(col + (b + 1) * 8), vq[b + 1], acc1);
        }
        const double ui = reduce8_pairwise_avx512(_mm512_add_pd(acc0, acc1));
        u_f64[i] = ui;
        prep.u[i] = static_cast<float>(ui);
        u_l1 += std::abs(ui);
        u_sq += ui * ui;
    }
    for (int i = kDirs24; i < 32; ++i) {
        prep.u[i] = 0.0f;
    }

    __m512d vqo[16];
    for (int b = 0; b < 16; ++b) {
        vqo[b] = vq[b];
    }
    for (int i = 0; i < kDirs24; ++i) {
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
    prep.q_orth_l2 = static_cast<float>(std::sqrt(reduce8_pairwise_avx512(_mm512_add_pd(vqo_sq0, vqo_sq1))));
    prep.q_l2 = static_cast<float>(std::sqrt(reduce8_pairwise_avx512(_mm512_add_pd(vq_sq0, vq_sq1))));
#else
    prepare_query24_scalar(basis, q, prep);
#endif
}

inline void prepare_query24(
    const KeyWiBasis24& basis,
    const float* q,
    KeyWiQueryPrep24& prep
) noexcept {
#if SPHERELUT_ZBL_HAS_AVX512
    prepare_query24_avx512(basis, q, prep);
#else
    prepare_query24_scalar(basis, q, prep);
#endif
}

// Zero-basis LITHE query preparation via exact 128-dim Twin-Hadamard FWHT (0.0 AVX-512 vs scalar diff!).
inline void prepare_query24_lithe_impl(
    const LitheFastBasis24& basis,
    const float* q,
    KeyWiQueryPrep24& prep,
    bool use_avx512
) noexcept {
    double q64[kHeadDim];
    double q_sq = 0.0;
    for (int j = 0; j < kHeadDim; ++j) {
        const double qj = static_cast<double>(q[j]);
        q64[j] = qj;
        q_sq += qj * qj;
    }

    double p[kHeadDim];
    if (use_avx512) {
        fwht128_lithe_avx512(q64, p, basis.sign_out_mask, basis.sign_in_mask);
    } else {
        fwht128_lithe_scalar(q64, p, basis.sign_out_mask, basis.sign_in_mask);
    }

    uint64_t sel_mask = 0ULL;
    double u_l1 = 0.0;
    double u_sq = 0.0;
    for (int i = 0; i < kPairs12; ++i) {
        const int idx = static_cast<int>(basis.pair_idx[i] & 0x3Fu);
        sel_mask |= (1ULL << static_cast<unsigned>(idx));
        const double u0 = p[idx];
        const double u1 = p[kHalfDim + idx];
        prep.u[i] = static_cast<float>(u0);
        prep.u[kPairs12 + i] = static_cast<float>(u1);
        u_l1 += std::abs(u0) + std::abs(u1);
        u_sq += u0 * u0 + u1 * u1;
    }
    for (int i = kDirs24; i < 32; ++i) {
        prep.u[i] = 0.0f;
    }

    double p_orth[kHeadDim];
    double qo_sq = 0.0;
    for (int j = 0; j < kHalfDim; ++j) {
        if (((sel_mask >> static_cast<unsigned>(j)) & 1ULL) != 0ULL) {
            p_orth[j] = 0.0;
            p_orth[kHalfDim + j] = 0.0;
        } else {
            p_orth[j] = p[j];
            p_orth[kHalfDim + j] = p[kHalfDim + j];
            qo_sq += p[j] * p[j] + p[kHalfDim + j] * p[kHalfDim + j];
        }
    }

    double qo64[kHeadDim];
    if (use_avx512) {
        fwht128_lithe_avx512(p_orth, qo64, basis.sign_in_mask, basis.sign_out_mask);
    } else {
        fwht128_lithe_scalar(p_orth, qo64, basis.sign_in_mask, basis.sign_out_mask);
    }
    for (int j = 0; j < kHeadDim; ++j) {
        prep.q_orth[j] = static_cast<float>(qo64[j]);
    }

    prep.u_l1 = static_cast<float>(u_l1);
    prep.u_l2 = static_cast<float>(std::sqrt(u_sq));
    prep.q_orth_l2 = static_cast<float>(std::sqrt(qo_sq));
    prep.q_l2 = static_cast<float>(std::sqrt(q_sq));
}

inline void prepare_query24_lithe_scalar(
    const LitheFastBasis24& basis,
    const float* q,
    KeyWiQueryPrep24& prep
) noexcept {
    prepare_query24_lithe_impl(basis, q, prep, false);
}

inline void prepare_query24_lithe_avx512(
    const LitheFastBasis24& basis,
    const float* q,
    KeyWiQueryPrep24& prep
) noexcept {
    prepare_query24_lithe_impl(basis, q, prep, true);
}

// ---------------------------------------------------------------------------
// 8. Per-Key & Batch Scorers (`m=24`, Scalar & AVX-512F, Exact 0.0 Diff)
// ---------------------------------------------------------------------------

inline float dot128_scalar(const float* a, const float* b) noexcept {
    double acc = 0.0;
    for (int j = 0; j < kHeadDim; ++j) {
        acc += static_cast<double>(a[j]) * static_cast<double>(b[j]);
    }
    return static_cast<float>(acc);
}

inline float dot128_avx512(const float* a, const float* b) noexcept {
#if SPHERELUT_ZBL_HAS_AVX512
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    for (int blk = 0; blk < 16; blk += 2) {
        const __m512d va0 = _mm512_cvtps_pd(_mm256_loadu_ps(a + blk * 8));
        const __m512d vb0 = _mm512_cvtps_pd(_mm256_loadu_ps(b + blk * 8));
        const __m512d va1 = _mm512_cvtps_pd(_mm256_loadu_ps(a + (blk + 1) * 8));
        const __m512d vb1 = _mm512_cvtps_pd(_mm256_loadu_ps(b + (blk + 1) * 8));
        acc0 = _mm512_fmadd_pd(va0, vb0, acc0);
        acc1 = _mm512_fmadd_pd(va1, vb1, acc1);
    }
    return static_cast<float>(reduce8_pairwise_avx512(_mm512_add_pd(acc0, acc1)));
#else
    return dot128_scalar(a, b);
#endif
}

inline KeyWiScoreResult24 score_key24_core_scalar(
    float basis_orth_defect,
    float basis_gamma_d_guard,
    const KeyWiQueryPrep24& prep,
    float approx_raw_dot,
    const KeyWiMeta24& meta,
    float logit_scale,
    float tau
) noexcept {
    const float scale_c = decode_ue5m3_scale(meta.scale_c_ue5m3);
    const float step = (scale_c > 0.0f) ? (scale_c / static_cast<float>(kQMax)) : 0.0f;
    const float rho_orth = fp16_to_float_scalar(meta.rho_orth_fp16);
    const float delta_l2 = fp16_to_float_scalar(meta.delta_l2_fp16);

    // 8-lane pairwise double accumulation matching AVX-512 exact order (0.0 diff!)
    double prod_lane[8]{};
    for (int blk = 0; blk < 3; ++blk) {
        for (int pair = 0; pair < 4; ++pair) {
            const uint8_t byte = meta.c_packed[blk * 4 + pair];
            const int q0 = static_cast<int>(byte & 0xFu) - kQMax;
            const int q1 = static_cast<int>((byte >> 4) & 0xFu) - kQMax;
            const int lane0 = pair * 2;
            const int lane1 = pair * 2 + 1;
            const int idx0 = blk * 8 + lane0;
            const int idx1 = blk * 8 + lane1;
            prod_lane[lane0] += static_cast<double>(prep.u[idx0] * static_cast<float>(q0));
            prod_lane[lane1] += static_cast<double>(prep.u[idx1] * static_cast<float>(q1));
        }
    }
    const float dot_q = static_cast<float>(reduce8_pairwise_scalar(prod_lane));
    const float shift_raw = dot_q * step;

    const float delta_inf = 0.5f * step * (1.0f + 1e-6f) + 1e-14f;
    const float eps_round_raw = std::min(prep.u_l1 * delta_inf, prep.u_l2 * delta_l2);
    const float eps_orth_raw = prep.q_orth_l2 * rho_orth;
    const float e_norm_ub = rho_orth + kSqrtDirs24Ceil * (1.0f + basis_orth_defect) * scale_c;
    const float eps_fp_raw =
        prep.u_l2 * (basis_gamma_d_guard + basis_orth_defect * (kSqrtDirs24Ceil * scale_c))
        + kFp32UlpGuard * prep.q_l2 * e_norm_ub
        + 1e-12f;

    KeyWiScoreResult24 r{};
    r.approx_logit = approx_raw_dot * logit_scale;
    r.shift_logit = shift_raw * logit_scale;
    r.corrected_logit = (approx_raw_dot + shift_raw) * logit_scale;
    r.eps_round = eps_round_raw * logit_scale;
    r.eps_orth = eps_orth_raw * logit_scale;
    r.eps_fp = eps_fp_raw * logit_scale;
    r.eps_total = (eps_round_raw + eps_orth_raw + eps_fp_raw) * logit_scale;

    const bool bad = is_meta24_fail_closed(meta) || !std::isfinite(prep.u_l1) ||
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

inline KeyWiScoreResult24 score_key24_core_avx512(
    float basis_orth_defect,
    float basis_gamma_d_guard,
    const KeyWiQueryPrep24& prep,
    float approx_raw_dot,
    const KeyWiMeta24& meta,
    float logit_scale,
    float tau
) noexcept {
#if SPHERELUT_ZBL_HAS_AVX512
    const float scale_c = decode_ue5m3_scale(meta.scale_c_ue5m3);
    const float step = (scale_c > 0.0f) ? (scale_c / static_cast<float>(kQMax)) : 0.0f;
    const float rho_orth = fp16_to_float(meta.rho_orth_fp16);
    const float delta_l2 = fp16_to_float(meta.delta_l2_fp16);

    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
    uint32_t w2 = 0u;
    std::memcpy(&w0, meta.c_packed + 0, 4);
    std::memcpy(&w1, meta.c_packed + 4, 4);
    std::memcpy(&w2, meta.c_packed + 8, 4);

    const __m512i vshift16 = _mm512_setr_epi32(
        0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28
    );
    const __m256i vshift8 = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m512i vpacked0 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int>(w0))),
        _mm256_set1_epi32(static_cast<int>(w1)),
        1
    );
    const __m512i vnib0 = _mm512_and_si512(_mm512_srlv_epi32(vpacked0, vshift16), _mm512_set1_epi32(0xF));
    const __m512 vc_q0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(vnib0, _mm512_set1_epi32(kQMax)));

    const __m256i vpacked1 = _mm256_set1_epi32(static_cast<int>(w2));
    const __m256i vnib1 = _mm256_and_si256(_mm256_srlv_epi32(vpacked1, vshift8), _mm256_set1_epi32(0xF));
    const __m256 vc_q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(vnib1, _mm256_set1_epi32(kQMax)));

    const __m512 p0 = _mm512_mul_ps(_mm512_load_ps(prep.u + 0), vc_q0);
    const __m256 p1 = _mm256_mul_ps(_mm256_load_ps(prep.u + 16), vc_q1);

    // Pure AVX-512F upper-half extract (no AVX512DQ required!) + exact 8-lane double sum
    const __m256 p0_lo = _mm512_castps512_ps256(p0);
    const __m256 p0_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(p0), 1));
    const __m512d d_sum = _mm512_add_pd(
        _mm512_add_pd(_mm512_cvtps_pd(p0_lo), _mm512_cvtps_pd(p0_hi)),
        _mm512_cvtps_pd(p1)
    );
    const float dot_q = static_cast<float>(reduce8_pairwise_avx512(d_sum));
    const float shift_raw = dot_q * step;

    const float delta_inf = 0.5f * step * (1.0f + 1e-6f) + 1e-14f;
    const float eps_round_raw = std::min(prep.u_l1 * delta_inf, prep.u_l2 * delta_l2);
    const float eps_orth_raw = prep.q_orth_l2 * rho_orth;
    const float e_norm_ub = rho_orth + kSqrtDirs24Ceil * (1.0f + basis_orth_defect) * scale_c;
    const float eps_fp_raw =
        prep.u_l2 * (basis_gamma_d_guard + basis_orth_defect * (kSqrtDirs24Ceil * scale_c))
        + kFp32UlpGuard * prep.q_l2 * e_norm_ub
        + 1e-12f;

    KeyWiScoreResult24 r{};
    r.approx_logit = approx_raw_dot * logit_scale;
    r.shift_logit = shift_raw * logit_scale;
    r.corrected_logit = (approx_raw_dot + shift_raw) * logit_scale;
    r.eps_round = eps_round_raw * logit_scale;
    r.eps_orth = eps_orth_raw * logit_scale;
    r.eps_fp = eps_fp_raw * logit_scale;
    r.eps_total = (eps_round_raw + eps_orth_raw + eps_fp_raw) * logit_scale;

    const bool bad = is_meta24_fail_closed(meta) || !std::isfinite(prep.u_l1) ||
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
    return score_key24_core_scalar(
        basis_orth_defect, basis_gamma_d_guard, prep, approx_raw_dot, meta, logit_scale, tau
    );
#endif
}

template <typename BasisT>
inline KeyWiScoreResult24 score_key24_from_approx_scalar(
    const BasisT& basis,
    const KeyWiQueryPrep24& prep,
    float approx_raw_dot,
    const KeyWiMeta24& meta,
    float logit_scale,
    float tau
) noexcept {
    return score_key24_core_scalar(
        basis.orth_defect, basis.gamma_d_guard, prep, approx_raw_dot, meta, logit_scale, tau
    );
}

template <typename BasisT>
inline KeyWiScoreResult24 score_key24_from_approx_avx512(
    const BasisT& basis,
    const KeyWiQueryPrep24& prep,
    float approx_raw_dot,
    const KeyWiMeta24& meta,
    float logit_scale,
    float tau
) noexcept {
    return score_key24_core_avx512(
        basis.orth_defect, basis.gamma_d_guard, prep, approx_raw_dot, meta, logit_scale, tau
    );
}

template <typename BasisT>
inline int certify_batch24_scalar(
    const BasisT& basis,
    const KeyWiQueryPrep24& prep,
    const float* approx_raw_dots,
    const KeyWiMeta24* metas,
    int n_keys,
    float logit_scale,
    float tau,
    KeyWiScoreResult24* out_results
) noexcept {
    int skipped = 0;
    for (int s = 0; s < n_keys; ++s) {
        const float ad = (approx_raw_dots != nullptr) ? approx_raw_dots[s] : 0.0f;
        out_results[s] = score_key24_from_approx_scalar(basis, prep, ad, metas[s], logit_scale, tau);
        skipped += out_results[s].skip ? 1 : 0;
    }
    return skipped;
}

template <typename BasisT>
inline int certify_batch24_avx512(
    const BasisT& basis,
    const KeyWiQueryPrep24& prep,
    const float* approx_raw_dots,
    const KeyWiMeta24* metas,
    int n_keys,
    float logit_scale,
    float tau,
    KeyWiScoreResult24* out_results
) noexcept {
#if SPHERELUT_ZBL_HAS_AVX512
    const __m512 vu0 = _mm512_load_ps(prep.u + 0);
    const __m256 vu1 = _mm256_load_ps(prep.u + 16);
    const __m512i vshift16 = _mm512_setr_epi32(
        0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28
    );
    const __m256i vshift8 = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m512i vmask16 = _mm512_set1_epi32(0xF);
    const __m256i vmask8 = _mm256_set1_epi32(0xF);
    const __m512i vbias16 = _mm512_set1_epi32(kQMax);
    const __m256i vbias8 = _mm256_set1_epi32(kQMax);
    const float qmax_f = static_cast<float>(kQMax);
    const float u_l1 = prep.u_l1;
    const float u_l2 = prep.u_l2;
    const float qo_l2 = prep.q_orth_l2;
    const float q_l2 = prep.q_l2;
    const float gd_base = basis.gamma_d_guard;
    const float orth_def = basis.orth_defect;
    const float orth_def5 = kSqrtDirs24Ceil * orth_def;
    const float c_norm_mul = kSqrtDirs24Ceil * (1.0f + orth_def);
    const float ulp_q = kFp32UlpGuard * q_l2;
    const bool query_bad = !std::isfinite(u_l1) || !std::isfinite(u_l2) ||
                           !std::isfinite(qo_l2) || !std::isfinite(q_l2) ||
                           !std::isfinite(logit_scale) || !std::isfinite(tau);
    const float inf = std::numeric_limits<float>::infinity();

    int skipped = 0;
    for (int s = 0; s < n_keys; ++s) {
        const KeyWiMeta24& meta = metas[s];
        const float scale_c = decode_ue5m3_scale(meta.scale_c_ue5m3);
        const float step = (scale_c > 0.0f) ? (scale_c / qmax_f) : 0.0f;
        const float rho_orth = fp16_to_float(meta.rho_orth_fp16);
        const float delta_l2 = fp16_to_float(meta.delta_l2_fp16);

        uint32_t w0 = 0u;
        uint32_t w1 = 0u;
        uint32_t w2 = 0u;
        std::memcpy(&w0, meta.c_packed + 0, 4);
        std::memcpy(&w1, meta.c_packed + 4, 4);
        std::memcpy(&w2, meta.c_packed + 8, 4);

        const __m512i vpacked0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int>(w0))),
            _mm256_set1_epi32(static_cast<int>(w1)),
            1
        );
        const __m512i vnib0 = _mm512_and_si512(_mm512_srlv_epi32(vpacked0, vshift16), vmask16);
        const __m512 vc_q0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(vnib0, vbias16));

        const __m256i vpacked1 = _mm256_set1_epi32(static_cast<int>(w2));
        const __m256i vnib1 = _mm256_and_si256(_mm256_srlv_epi32(vpacked1, vshift8), vmask8);
        const __m256 vc_q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(vnib1, vbias8));

        const __m512 p0 = _mm512_mul_ps(vu0, vc_q0);
        const __m256 p1 = _mm256_mul_ps(vu1, vc_q1);
        const __m256 p0_lo = _mm512_castps512_ps256(p0);
        const __m256 p0_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(p0), 1));
        const __m512d d_sum = _mm512_add_pd(
            _mm512_add_pd(_mm512_cvtps_pd(p0_lo), _mm512_cvtps_pd(p0_hi)),
            _mm512_cvtps_pd(p1)
        );
        const float dot_q = static_cast<float>(reduce8_pairwise_avx512(d_sum));
        const float shift_raw = dot_q * step;

        const float delta_inf = 0.5f * step * (1.0f + 1e-6f) + 1e-14f;
        const float eps_round_raw = std::min(u_l1 * delta_inf, u_l2 * delta_l2);
        const float eps_orth_raw = qo_l2 * rho_orth;
        const float eps_fp_raw =
            u_l2 * (gd_base + orth_def5 * scale_c)
            + ulp_q * (rho_orth + c_norm_mul * scale_c)
            + 1e-12f;

        const float ad = (approx_raw_dots != nullptr) ? approx_raw_dots[s] : 0.0f;
        KeyWiScoreResult24& r = out_results[s];
        r.approx_logit = ad * logit_scale;
        r.shift_logit = shift_raw * logit_scale;
        r.corrected_logit = (ad + shift_raw) * logit_scale;
        r.eps_round = eps_round_raw * logit_scale;
        r.eps_orth = eps_orth_raw * logit_scale;
        r.eps_fp = eps_fp_raw * logit_scale;
        r.eps_total = (eps_round_raw + eps_orth_raw + eps_fp_raw) * logit_scale;

        if (query_bad || is_meta24_fail_closed(meta) || !std::isfinite(r.eps_total)) {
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
    return certify_batch24_scalar(basis, prep, approx_raw_dots, metas, n_keys, logit_scale, tau, out_results);
#endif
}

// GQA-shared multi-query KeyWi-24 certification (scalar reference):
// Unpacks each `KeyWiMeta24` ONCE per key and computes `KeyWiScoreResult24` for all `n_active`
// active query heads (`preps[head_indices[i]]`, or `preps[i]` if `head_indices == nullptr`).
// Output layout is key-major: `out_results[s * n_active + i]` (bit-exact vs `certify_batch24_scalar`).
template <typename BasisT>
inline int certify_gqa_batch24_scalar(
    const BasisT& basis,
    const KeyWiQueryPrep24* preps,
    const int* head_indices,
    int n_active,
    const KeyWiMeta24* metas,
    int n_keys,
    float logit_scale,
    float tau,
    KeyWiScoreResult24* out_results,
    const float* approx_raw_dots = nullptr
) noexcept {
    if (n_active <= 0 || n_keys <= 0 || preps == nullptr || metas == nullptr || out_results == nullptr) {
        return 0;
    }
    const float qmax_f = static_cast<float>(kQMax);
    const float orth_def = basis.orth_defect;
    const float gd_base = basis.gamma_d_guard;
    const bool global_bad = !std::isfinite(logit_scale) || !std::isfinite(tau);
    const float inf = std::numeric_limits<float>::infinity();

    int skipped = 0;
    for (int s = 0; s < n_keys; ++s) {
        const KeyWiMeta24& meta = metas[s];
        const float scale_c = decode_ue5m3_scale(meta.scale_c_ue5m3);
        const float step = (scale_c > 0.0f) ? (scale_c / qmax_f) : 0.0f;
        const float rho_orth = fp16_to_float_scalar(meta.rho_orth_fp16);
        const float delta_l2 = fp16_to_float_scalar(meta.delta_l2_fp16);
        const bool meta_bad = is_meta24_fail_closed(meta);
        const float delta_inf = 0.5f * step * (1.0f + 1e-6f) + 1e-14f;
        const float e_norm_ub = rho_orth + kSqrtDirs24Ceil * (1.0f + orth_def) * scale_c;
        const float gd_eff = gd_base + orth_def * (kSqrtDirs24Ceil * scale_c);

        float q_f[kDirs24];
        for (int b = 0; b < 12; ++b) {
            const uint8_t byte = meta.c_packed[b];
            q_f[2 * b] = static_cast<float>(static_cast<int>(byte & 0xFu) - kQMax);
            q_f[2 * b + 1] = static_cast<float>(static_cast<int>((byte >> 4) & 0xFu) - kQMax);
        }

        const std::size_t row_off = static_cast<std::size_t>(s) * static_cast<std::size_t>(n_active);
        for (int i = 0; i < n_active; ++i) {
            const int g = (head_indices != nullptr) ? head_indices[i] : i;
            const KeyWiQueryPrep24& prep = preps[g];

            double prod_lane[8]{};
            for (int blk = 0; blk < 3; ++blk) {
                for (int lane = 0; lane < 8; ++lane) {
                    const int idx = blk * 8 + lane;
                    prod_lane[lane] += static_cast<double>(prep.u[idx] * q_f[idx]);
                }
            }
            const float dot_q = static_cast<float>(reduce8_pairwise_scalar(prod_lane));
            const float shift_raw = dot_q * step;

            const float eps_round_raw = std::min(prep.u_l1 * delta_inf, prep.u_l2 * delta_l2);
            const float eps_orth_raw = prep.q_orth_l2 * rho_orth;
            const float eps_fp_raw =
                prep.u_l2 * gd_eff
                + kFp32UlpGuard * prep.q_l2 * e_norm_ub
                + 1e-12f;

            const float ad = (approx_raw_dots != nullptr) ? approx_raw_dots[row_off + static_cast<std::size_t>(i)] : 0.0f;
            KeyWiScoreResult24& r = out_results[row_off + static_cast<std::size_t>(i)];
            r.approx_logit = ad * logit_scale;
            r.shift_logit = shift_raw * logit_scale;
            r.corrected_logit = (ad + shift_raw) * logit_scale;
            r.eps_round = eps_round_raw * logit_scale;
            r.eps_orth = eps_orth_raw * logit_scale;
            r.eps_fp = eps_fp_raw * logit_scale;
            r.eps_total = (eps_round_raw + eps_orth_raw + eps_fp_raw) * logit_scale;

            const bool q_bad = global_bad || !std::isfinite(prep.u_l1) || !std::isfinite(prep.u_l2) ||
                               !std::isfinite(prep.q_orth_l2) || !std::isfinite(prep.q_l2);
            if (meta_bad || q_bad || !std::isfinite(r.eps_total)) {
                r.eps_total = inf;
                r.eps_raw = inf;
                r.skip = false;
            } else {
                r.eps_raw = std::abs(r.shift_logit) + r.eps_total;
                r.skip = (r.eps_total <= tau);
            }
            skipped += r.skip ? 1 : 0;
        }
    }
    return skipped;
}

namespace detail {

#if SPHERELUT_ZBL_HAS_AVX512
template <int N>
inline int certify_gqa_batch24_reg_n(
    float orth_def,
    float gd_base,
    const KeyWiQueryPrep24* const* prep_ptrs,
    const KeyWiMeta24* metas,
    int n_keys,
    float logit_scale,
    float tau,
    KeyWiScoreResult24* out_results,
    const float* approx_raw_dots
) noexcept {
    static_assert(N >= 1 && N <= 8, "GQA KeyWi24 register tile must be 1..8");
    const __m512i vshift16 = _mm512_setr_epi32(
        0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28
    );
    const __m256i vshift8 = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m512i vmask16 = _mm512_set1_epi32(0xF);
    const __m256i vmask8 = _mm256_set1_epi32(0xF);
    const __m512i vbias16 = _mm512_set1_epi32(kQMax);
    const __m256i vbias8 = _mm256_set1_epi32(kQMax);
    const float qmax_f = static_cast<float>(kQMax);
    const bool global_bad = !std::isfinite(logit_scale) || !std::isfinite(tau);
    const float inf = std::numeric_limits<float>::infinity();

    __m512 vu0[N];
    __m256 vu1[N];
    float u_l1[N];
    float u_l2[N];
    float qo_l2[N];
    float ulp_q[N];
    bool q_bad[N];
    for (int h = 0; h < N; ++h) {
        const KeyWiQueryPrep24& p = *prep_ptrs[h];
        vu0[h] = _mm512_load_ps(p.u + 0);
        vu1[h] = _mm256_load_ps(p.u + 16);
        u_l1[h] = p.u_l1;
        u_l2[h] = p.u_l2;
        qo_l2[h] = p.q_orth_l2;
        ulp_q[h] = kFp32UlpGuard * p.q_l2;
        q_bad[h] = global_bad || !std::isfinite(p.u_l1) || !std::isfinite(p.u_l2) ||
                   !std::isfinite(p.q_orth_l2) || !std::isfinite(p.q_l2);
    }

    int skipped = 0;
    for (int s = 0; s < n_keys; ++s) {
        const KeyWiMeta24& meta = metas[s];
        const float scale_c = decode_ue5m3_scale(meta.scale_c_ue5m3);
        const float step = (scale_c > 0.0f) ? (scale_c / qmax_f) : 0.0f;
        const float rho_orth = fp16_to_float(meta.rho_orth_fp16);
        const float delta_l2 = fp16_to_float(meta.delta_l2_fp16);
        const bool meta_bad = is_meta24_fail_closed(meta);
        const float delta_inf = 0.5f * step * (1.0f + 1e-6f) + 1e-14f;
        const float e_norm_ub = rho_orth + kSqrtDirs24Ceil * (1.0f + orth_def) * scale_c;
        const float gd_eff = gd_base + orth_def * (kSqrtDirs24Ceil * scale_c);

        uint32_t w0 = 0u;
        uint32_t w1 = 0u;
        uint32_t w2 = 0u;
        std::memcpy(&w0, meta.c_packed + 0, 4);
        std::memcpy(&w1, meta.c_packed + 4, 4);
        std::memcpy(&w2, meta.c_packed + 8, 4);

        const __m512i vpacked0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int>(w0))),
            _mm256_set1_epi32(static_cast<int>(w1)),
            1
        );
        const __m512i vnib0 = _mm512_and_si512(_mm512_srlv_epi32(vpacked0, vshift16), vmask16);
        const __m512 vc_q0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(vnib0, vbias16));

        const __m256i vpacked1 = _mm256_set1_epi32(static_cast<int>(w2));
        const __m256i vnib1 = _mm256_and_si256(_mm256_srlv_epi32(vpacked1, vshift8), vmask8);
        const __m256 vc_q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(vnib1, vbias8));

        const std::size_t row_off = static_cast<std::size_t>(s) * static_cast<std::size_t>(N);
        for (int h = 0; h < N; ++h) {
            const __m512 p0 = _mm512_mul_ps(vu0[h], vc_q0);
            const __m256 p1 = _mm256_mul_ps(vu1[h], vc_q1);
            const __m256 p0_lo = _mm512_castps512_ps256(p0);
            const __m256 p0_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(p0), 1));
            const __m512d d_sum = _mm512_add_pd(
                _mm512_add_pd(_mm512_cvtps_pd(p0_lo), _mm512_cvtps_pd(p0_hi)),
                _mm512_cvtps_pd(p1)
            );
            const float dot_q = static_cast<float>(reduce8_pairwise_avx512(d_sum));
            const float shift_raw = dot_q * step;

            const float eps_round_raw = std::min(u_l1[h] * delta_inf, u_l2[h] * delta_l2);
            const float eps_orth_raw = qo_l2[h] * rho_orth;
            const float eps_fp_raw = u_l2[h] * gd_eff + ulp_q[h] * e_norm_ub + 1e-12f;

            const float ad = (approx_raw_dots != nullptr) ? approx_raw_dots[row_off + static_cast<std::size_t>(h)] : 0.0f;
            KeyWiScoreResult24& r = out_results[row_off + static_cast<std::size_t>(h)];
            r.approx_logit = ad * logit_scale;
            r.shift_logit = shift_raw * logit_scale;
            r.corrected_logit = (ad + shift_raw) * logit_scale;
            r.eps_round = eps_round_raw * logit_scale;
            r.eps_orth = eps_orth_raw * logit_scale;
            r.eps_fp = eps_fp_raw * logit_scale;
            r.eps_total = (eps_round_raw + eps_orth_raw + eps_fp_raw) * logit_scale;

            if (meta_bad || q_bad[h] || !std::isfinite(r.eps_total)) {
                r.eps_total = inf;
                r.eps_raw = inf;
                r.skip = false;
            } else {
                r.eps_raw = std::abs(r.shift_logit) + r.eps_total;
                r.skip = (r.eps_total <= tau);
            }
            skipped += r.skip ? 1 : 0;
        }
    }
    return skipped;
}

template <int N>
inline int certify_gqa_key24_tile_n(
    __m512 vc_q0,
    __m256 vc_q1,
    float step,
    float rho_orth,
    float delta_l2,
    float delta_inf,
    float e_norm_ub,
    float gd_eff,
    bool meta_bad,
    bool global_bad,
    float logit_scale,
    float tau,
    const KeyWiQueryPrep24* const* prep_ptrs,
    KeyWiScoreResult24* out_row,
    const float* approx_row
) noexcept {
    static_assert(N >= 1 && N <= 8, "GQA KeyWi24 key tile must be 1..8");
    const float inf = std::numeric_limits<float>::infinity();
    int skipped = 0;
    for (int h = 0; h < N; ++h) {
        const KeyWiQueryPrep24& prep = *prep_ptrs[h];
        const __m512 p0 = _mm512_mul_ps(_mm512_load_ps(prep.u + 0), vc_q0);
        const __m256 p1 = _mm256_mul_ps(_mm256_load_ps(prep.u + 16), vc_q1);
        const __m256 p0_lo = _mm512_castps512_ps256(p0);
        const __m256 p0_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(p0), 1));
        const __m512d d_sum = _mm512_add_pd(
            _mm512_add_pd(_mm512_cvtps_pd(p0_lo), _mm512_cvtps_pd(p0_hi)),
            _mm512_cvtps_pd(p1)
        );
        const float dot_q = static_cast<float>(reduce8_pairwise_avx512(d_sum));
        const float shift_raw = dot_q * step;

        const float eps_round_raw = std::min(prep.u_l1 * delta_inf, prep.u_l2 * delta_l2);
        const float eps_orth_raw = prep.q_orth_l2 * rho_orth;
        const float eps_fp_raw = prep.u_l2 * gd_eff + (kFp32UlpGuard * prep.q_l2) * e_norm_ub + 1e-12f;

        const float ad = (approx_row != nullptr) ? approx_row[h] : 0.0f;
        KeyWiScoreResult24& r = out_row[h];
        r.approx_logit = ad * logit_scale;
        r.shift_logit = shift_raw * logit_scale;
        r.corrected_logit = (ad + shift_raw) * logit_scale;
        r.eps_round = eps_round_raw * logit_scale;
        r.eps_orth = eps_orth_raw * logit_scale;
        r.eps_fp = eps_fp_raw * logit_scale;
        r.eps_total = (eps_round_raw + eps_orth_raw + eps_fp_raw) * logit_scale;

        const bool q_bad = global_bad || !std::isfinite(prep.u_l1) || !std::isfinite(prep.u_l2) ||
                           !std::isfinite(prep.q_orth_l2) || !std::isfinite(prep.q_l2);
        if (meta_bad || q_bad || !std::isfinite(r.eps_total)) {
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
}
#endif

}  // namespace detail

// GQA-shared multi-query KeyWi-24 certification (AVX-512F + scalar fallback):
// Unpacks each `KeyWiMeta24` ONCE per key into AVX-512 registers (`vc_q0`, `vc_q1`) and scores
// ALL `n_active` query heads simultaneously (register-tiled up to 8 heads/pass with pinned `vu0`/`vu1`).
// Output layout is key-major: `out_results[s * n_active + i]` (exact 0.0 diff vs `certify_batch24_scalar`).
template <typename BasisT>
inline int certify_gqa_batch24_avx512(
    const BasisT& basis,
    const KeyWiQueryPrep24* preps,
    const int* head_indices,
    int n_active,
    const KeyWiMeta24* metas,
    int n_keys,
    float logit_scale,
    float tau,
    KeyWiScoreResult24* out_results,
    const float* approx_raw_dots = nullptr
) noexcept {
    if (n_active <= 0 || n_keys <= 0 || preps == nullptr || metas == nullptr || out_results == nullptr) {
        return 0;
    }
#if SPHERELUT_ZBL_HAS_AVX512
    if (n_active <= 8) {
        const KeyWiQueryPrep24* prep_ptrs[8];
        for (int i = 0; i < n_active; ++i) {
            const int g = (head_indices != nullptr) ? head_indices[i] : i;
            prep_ptrs[i] = &preps[g];
        }
        switch (n_active) {
            case 1: return detail::certify_gqa_batch24_reg_n<1>(basis.orth_defect, basis.gamma_d_guard, prep_ptrs, metas, n_keys, logit_scale, tau, out_results, approx_raw_dots);
            case 2: return detail::certify_gqa_batch24_reg_n<2>(basis.orth_defect, basis.gamma_d_guard, prep_ptrs, metas, n_keys, logit_scale, tau, out_results, approx_raw_dots);
            case 3: return detail::certify_gqa_batch24_reg_n<3>(basis.orth_defect, basis.gamma_d_guard, prep_ptrs, metas, n_keys, logit_scale, tau, out_results, approx_raw_dots);
            case 4: return detail::certify_gqa_batch24_reg_n<4>(basis.orth_defect, basis.gamma_d_guard, prep_ptrs, metas, n_keys, logit_scale, tau, out_results, approx_raw_dots);
            case 5: return detail::certify_gqa_batch24_reg_n<5>(basis.orth_defect, basis.gamma_d_guard, prep_ptrs, metas, n_keys, logit_scale, tau, out_results, approx_raw_dots);
            case 6: return detail::certify_gqa_batch24_reg_n<6>(basis.orth_defect, basis.gamma_d_guard, prep_ptrs, metas, n_keys, logit_scale, tau, out_results, approx_raw_dots);
            case 7: return detail::certify_gqa_batch24_reg_n<7>(basis.orth_defect, basis.gamma_d_guard, prep_ptrs, metas, n_keys, logit_scale, tau, out_results, approx_raw_dots);
            case 8: return detail::certify_gqa_batch24_reg_n<8>(basis.orth_defect, basis.gamma_d_guard, prep_ptrs, metas, n_keys, logit_scale, tau, out_results, approx_raw_dots);
            default: break;
        }
    }

    // Large GQA groups (n_active > 8): unpack each KeyWiMeta24 ONCE per key, then tile 8 heads/pass.
    const __m512i vshift16 = _mm512_setr_epi32(
        0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28
    );
    const __m256i vshift8 = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m512i vmask16 = _mm512_set1_epi32(0xF);
    const __m256i vmask8 = _mm256_set1_epi32(0xF);
    const __m512i vbias16 = _mm512_set1_epi32(kQMax);
    const __m256i vbias8 = _mm256_set1_epi32(kQMax);
    const float qmax_f = static_cast<float>(kQMax);
    const float orth_def = basis.orth_defect;
    const float gd_base = basis.gamma_d_guard;
    const bool global_bad = !std::isfinite(logit_scale) || !std::isfinite(tau);

    int skipped = 0;
    for (int s = 0; s < n_keys; ++s) {
        const KeyWiMeta24& meta = metas[s];
        const float scale_c = decode_ue5m3_scale(meta.scale_c_ue5m3);
        const float step = (scale_c > 0.0f) ? (scale_c / qmax_f) : 0.0f;
        const float rho_orth = fp16_to_float(meta.rho_orth_fp16);
        const float delta_l2 = fp16_to_float(meta.delta_l2_fp16);
        const bool meta_bad = is_meta24_fail_closed(meta);
        const float delta_inf = 0.5f * step * (1.0f + 1e-6f) + 1e-14f;
        const float e_norm_ub = rho_orth + kSqrtDirs24Ceil * (1.0f + orth_def) * scale_c;
        const float gd_eff = gd_base + orth_def * (kSqrtDirs24Ceil * scale_c);

        uint32_t w0 = 0u;
        uint32_t w1 = 0u;
        uint32_t w2 = 0u;
        std::memcpy(&w0, meta.c_packed + 0, 4);
        std::memcpy(&w1, meta.c_packed + 4, 4);
        std::memcpy(&w2, meta.c_packed + 8, 4);

        const __m512i vpacked0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int>(w0))),
            _mm256_set1_epi32(static_cast<int>(w1)),
            1
        );
        const __m512i vnib0 = _mm512_and_si512(_mm512_srlv_epi32(vpacked0, vshift16), vmask16);
        const __m512 vc_q0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(vnib0, vbias16));

        const __m256i vpacked1 = _mm256_set1_epi32(static_cast<int>(w2));
        const __m256i vnib1 = _mm256_and_si256(_mm256_srlv_epi32(vpacked1, vshift8), vmask8);
        const __m256 vc_q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(vnib1, vbias8));

        const std::size_t row_off = static_cast<std::size_t>(s) * static_cast<std::size_t>(n_active);
        for (int base = 0; base < n_active; base += 8) {
            const int tile = std::min(8, n_active - base);
            const KeyWiQueryPrep24* prep_ptrs[8];
            for (int i = 0; i < tile; ++i) {
                const int g = (head_indices != nullptr) ? head_indices[base + i] : (base + i);
                prep_ptrs[i] = &preps[g];
            }
            KeyWiScoreResult24* out_row = out_results + row_off + static_cast<std::size_t>(base);
            const float* approx_row =
                (approx_raw_dots != nullptr) ? (approx_raw_dots + row_off + static_cast<std::size_t>(base)) : nullptr;
            switch (tile) {
                case 1: skipped += detail::certify_gqa_key24_tile_n<1>(vc_q0, vc_q1, step, rho_orth, delta_l2, delta_inf, e_norm_ub, gd_eff, meta_bad, global_bad, logit_scale, tau, prep_ptrs, out_row, approx_row); break;
                case 2: skipped += detail::certify_gqa_key24_tile_n<2>(vc_q0, vc_q1, step, rho_orth, delta_l2, delta_inf, e_norm_ub, gd_eff, meta_bad, global_bad, logit_scale, tau, prep_ptrs, out_row, approx_row); break;
                case 3: skipped += detail::certify_gqa_key24_tile_n<3>(vc_q0, vc_q1, step, rho_orth, delta_l2, delta_inf, e_norm_ub, gd_eff, meta_bad, global_bad, logit_scale, tau, prep_ptrs, out_row, approx_row); break;
                case 4: skipped += detail::certify_gqa_key24_tile_n<4>(vc_q0, vc_q1, step, rho_orth, delta_l2, delta_inf, e_norm_ub, gd_eff, meta_bad, global_bad, logit_scale, tau, prep_ptrs, out_row, approx_row); break;
                case 5: skipped += detail::certify_gqa_key24_tile_n<5>(vc_q0, vc_q1, step, rho_orth, delta_l2, delta_inf, e_norm_ub, gd_eff, meta_bad, global_bad, logit_scale, tau, prep_ptrs, out_row, approx_row); break;
                case 6: skipped += detail::certify_gqa_key24_tile_n<6>(vc_q0, vc_q1, step, rho_orth, delta_l2, delta_inf, e_norm_ub, gd_eff, meta_bad, global_bad, logit_scale, tau, prep_ptrs, out_row, approx_row); break;
                case 7: skipped += detail::certify_gqa_key24_tile_n<7>(vc_q0, vc_q1, step, rho_orth, delta_l2, delta_inf, e_norm_ub, gd_eff, meta_bad, global_bad, logit_scale, tau, prep_ptrs, out_row, approx_row); break;
                case 8: skipped += detail::certify_gqa_key24_tile_n<8>(vc_q0, vc_q1, step, rho_orth, delta_l2, delta_inf, e_norm_ub, gd_eff, meta_bad, global_bad, logit_scale, tau, prep_ptrs, out_row, approx_row); break;
                default: break;
            }
        }
    }
    return skipped;
#else
    return certify_gqa_batch24_scalar(
        basis, preps, head_indices, n_active, metas, n_keys, logit_scale, tau, out_results, approx_raw_dots
    );
#endif
}

// ---------------------------------------------------------------------------
// 9. Lossless ZipBack FP16/BF16 Fallback Codec (XOR-Residual + Byte-Plane/Zero-Run + CRC32)
// ---------------------------------------------------------------------------

namespace detail {

inline constexpr uint32_t kZipBackCrc32Poly = 0xEDB88320u;

// Bit-by-bit IEEE-802.3 (0xEDB88320u) reference implementation kept for exact parity & ABBA benchmarking.
inline uint32_t zipback_crc32_update_ref(uint32_t crc, const uint8_t* data, std::size_t len) noexcept {
    if (data == nullptr || len == 0u) return crc;
    uint32_t c = ~crc;
    for (std::size_t i = 0; i < len; ++i) {
        c ^= static_cast<uint32_t>(data[i]);
        for (int bit = 0; bit < 8; ++bit) {
            const uint32_t mask = (c & 1u) ? 0xFFFFFFFFu : 0u;
            c = (c >> 1) ^ (kZipBackCrc32Poly & mask);
        }
    }
    return ~c;
}

consteval std::array<std::array<uint32_t, 256>, 8> make_crc32_slice8_table() noexcept {
    std::array<std::array<uint32_t, 256>, 8> tbl{};
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int bit = 0; bit < 8; ++bit) {
            c = (c & 1u) ? ((c >> 1) ^ kZipBackCrc32Poly) : (c >> 1);
        }
        tbl[0][static_cast<std::size_t>(i)] = c;
    }
    for (std::size_t t = 1; t < 8u; ++t) {
        for (std::size_t i = 0; i < 256u; ++i) {
            const uint32_t prev = tbl[t - 1u][i];
            tbl[t][i] = (prev >> 8) ^ tbl[0][static_cast<std::size_t>(prev & 0xFFu)];
        }
    }
    return tbl;
}

// 8 KiB L1D-resident pure-C++20 consteval Slicing-by-8 IEEE-802.3 CRC32 lookup table (zero runtime init).
inline constexpr std::array<std::array<uint32_t, 256>, 8> kCrc32Slice8 = make_crc32_slice8_table();

inline uint64_t load_le64_unaligned(const uint8_t* p) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        uint64_t v = 0u;
        std::memcpy(&v, p, sizeof(v));
        return v;
    } else {
        return static_cast<uint64_t>(p[0]) |
               (static_cast<uint64_t>(p[1]) << 8) |
               (static_cast<uint64_t>(p[2]) << 16) |
               (static_cast<uint64_t>(p[3]) << 24) |
               (static_cast<uint64_t>(p[4]) << 32) |
               (static_cast<uint64_t>(p[5]) << 40) |
               (static_cast<uint64_t>(p[6]) << 48) |
               (static_cast<uint64_t>(p[7]) << 56);
    }
}

// Pure-C++20 consteval Slicing-by-8 IEEE-802.3 CRC32 (100% bit-exact to `zipback_crc32_update_ref`).
inline uint32_t zipback_crc32_update_slice8(uint32_t crc, const uint8_t* data, std::size_t len) noexcept {
    if (data == nullptr || len == 0u) return crc;
    const auto& tbl = kCrc32Slice8;
    uint32_t c = ~crc;
    const uint8_t* p = data;

    while (len >= 8u) {
        const uint64_t w = load_le64_unaligned(p);
        const uint32_t lo = static_cast<uint32_t>(w) ^ c;
        const uint32_t hi = static_cast<uint32_t>(w >> 32);
        const uint32_t a =
            (tbl[7][static_cast<std::size_t>(lo & 0xFFu)] ^
             tbl[6][static_cast<std::size_t>((lo >> 8) & 0xFFu)]) ^
            (tbl[5][static_cast<std::size_t>((lo >> 16) & 0xFFu)] ^
             tbl[4][static_cast<std::size_t>(lo >> 24)]);
        const uint32_t b =
            (tbl[3][static_cast<std::size_t>(hi & 0xFFu)] ^
             tbl[2][static_cast<std::size_t>((hi >> 8) & 0xFFu)]) ^
            (tbl[1][static_cast<std::size_t>((hi >> 16) & 0xFFu)] ^
             tbl[0][static_cast<std::size_t>(hi >> 24)]);
        c = a ^ b;
        p += 8u;
        len -= 8u;
    }

    while (len > 0u) {
        c = (c >> 8) ^ tbl[0][static_cast<std::size_t>((c ^ static_cast<uint32_t>(*p)) & 0xFFu)];
        ++p;
        --len;
    }
    return ~c;
}

// Hardware PCLMULQDQ bit-reflected IEEE-802.3 (0xEDB88320u) CRC32:
// 4-stream 64B parallel carryless-multiply folding + parallel 4->1 merge + 16B tail folding +
// 128->96->64->32 Barrett reduction + Slicing-by-8 <16B tail (100% bit-exact to ref & slice8).
inline uint32_t zipback_crc32_update_pclmul(uint32_t crc, const uint8_t* data, std::size_t len) noexcept {
#if SPHERELUT_ZBL_HAS_PCLMUL
    if (data == nullptr || len == 0u) return crc;
    if (len < 64u) return zipback_crc32_update_slice8(crc, data, len);

    const uint8_t* p = data;
    // Exact bit-reflected IEEE-802.3 constants: reflect32(x^k mod 0x104C11DB7) << 1
    const __m128i k_64b = _mm_set_epi64x(0x00000001c6e41596LL, 0x0000000154442bd4LL);  // x^480, x^544
    const __m128i k_48b = _mm_set_epi64x(0x0000000174359406LL, 0x000000003db1ecdcLL);  // x^352, x^416
    const __m128i k_32b = _mm_set_epi64x(0x000000015a546366LL, 0x00000000f1da05aaLL);  // x^224, x^288
    const __m128i k_16b = _mm_set_epi64x(0x00000000ccaa009eLL, 0x00000001751997d0LL);  // x^96,  x^160
    const __m128i k_64  = _mm_set_epi64x(0LL,                  0x0000000163cd6124LL);  // x^64
    const __m128i k_bar = _mm_set_epi64x(0x00000001db710641LL, 0x00000001f7011641LL);  // p_ref, mu_ref
    const __m128i mask32 = _mm_set_epi32(0, 0, 0, -1);

    auto fold_into = [](__m128i x, __m128i y, __m128i k) noexcept -> __m128i {
        const __m128i p0 = _mm_clmulepi64_si128(x, k, 0x00);
        const __m128i p1 = _mm_clmulepi64_si128(x, k, 0x11);
        return _mm_xor_si128(_mm_xor_si128(p0, p1), y);
    };

    const __m128i v_init = _mm_cvtsi32_si128(static_cast<int>(~crc));
    __m128i x0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 0)), v_init);
    __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
    __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32));
    __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48));
    p += 64u;
    len -= 64u;

    while (len >= 64u) {
        x0 = fold_into(x0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 0)), k_64b);
        x1 = fold_into(x1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)), k_64b);
        x2 = fold_into(x2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32)), k_64b);
        x3 = fold_into(x3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48)), k_64b);
        p += 64u;
        len -= 64u;
    }

    // Parallel 4 -> 1 merge in a single PCLMULQDQ latency stage
    const __m128i f0 = _mm_xor_si128(_mm_clmulepi64_si128(x0, k_48b, 0x00), _mm_clmulepi64_si128(x0, k_48b, 0x11));
    const __m128i f1 = _mm_xor_si128(_mm_clmulepi64_si128(x1, k_32b, 0x00), _mm_clmulepi64_si128(x1, k_32b, 0x11));
    const __m128i f2 = _mm_xor_si128(_mm_clmulepi64_si128(x2, k_16b, 0x00), _mm_clmulepi64_si128(x2, k_16b, 0x11));
    __m128i acc = _mm_xor_si128(_mm_xor_si128(f0, f1), _mm_xor_si128(f2, x3));

    while (len >= 16u) {
        acc = fold_into(acc, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), k_16b);
        p += 16u;
        len -= 16u;
    }

    // 128 -> 96 -> 64 -> 32 Barrett reduction (pure SSE2 + PCLMULQDQ)
    const __m128i t96 = _mm_xor_si128(_mm_clmulepi64_si128(acc, k_16b, 0x10), _mm_srli_si128(acc, 8));
    const __m128i u64 = _mm_xor_si128(
        _mm_clmulepi64_si128(_mm_and_si128(t96, mask32), k_64, 0x00),
        _mm_srli_si128(t96, 4)
    );
    const __m128i q = _mm_and_si128(
        _mm_clmulepi64_si128(_mm_and_si128(u64, mask32), k_bar, 0x00),
        mask32
    );
    const __m128i rem = _mm_xor_si128(u64, _mm_clmulepi64_si128(q, k_bar, 0x10));
    uint32_t out_crc = ~static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_srli_si128(rem, 4)));

    if (len > 0u) {
        out_crc = zipback_crc32_update_slice8(out_crc, p, len);
    }
    return out_crc;
#else
    return zipback_crc32_update_slice8(crc, data, len);
#endif
}

}  // namespace detail

// IEEE-802.3 CRC32: dispatches to hardware PCLMULQDQ (`len >= 64`) or consteval Slicing-by-8 (`< 64` / scalar).
inline uint32_t zipback_crc32_update(uint32_t crc, const uint8_t* data, std::size_t len) noexcept {
    if (data == nullptr || len == 0u) return crc;
#if SPHERELUT_ZBL_HAS_PCLMUL
    if (len >= 64u) {
        return detail::zipback_crc32_update_pclmul(crc, data, len);
    }
#endif
    return detail::zipback_crc32_update_slice8(crc, data, len);
}

inline uint32_t zipback_crc32(const uint8_t* data, std::size_t len) noexcept {
    return zipback_crc32_update(0u, data, len);
}

namespace detail {

inline void zipback_split_xor_planes_scalar(
    const uint16_t* k_u16,
    const uint16_t* k_hat_u16,
    uint8_t hi_plane[kHeadDim],
    uint8_t lo_plane[kHeadDim]
) noexcept {
    for (int j = 0; j < kHeadDim; ++j) {
        const uint16_t res = static_cast<uint16_t>(k_u16[j] ^ k_hat_u16[j]);
        hi_plane[j] = static_cast<uint8_t>(res >> 8);
        lo_plane[j] = static_cast<uint8_t>(res & 0x00FFu);
    }
}

inline void zipback_split_xor_planes(
    const uint16_t* k_u16,
    const uint16_t* k_hat_u16,
    uint8_t hi_plane[kHeadDim],
    uint8_t lo_plane[kHeadDim]
) noexcept {
#if SPHERELUT_ZBL_HAS_AVX512BW
    for (int base = 0; base < kHeadDim; base += 32) {
        const __m512i vk = _mm512_loadu_si512(reinterpret_cast<const void*>(k_u16 + base));
        const __m512i vkh = _mm512_loadu_si512(reinterpret_cast<const void*>(k_hat_u16 + base));
        const __m512i vres = _mm512_xor_si512(vk, vkh);
        const __m256i vlo = _mm512_cvtepi16_epi8(vres);
        const __m256i vhi = _mm512_cvtepi16_epi8(_mm512_srli_epi16(vres, 8));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo_plane + base), vlo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi_plane + base), vhi);
    }
#else
    zipback_split_xor_planes_scalar(k_u16, k_hat_u16, hi_plane, lo_plane);
#endif
}

inline void zipback_merge_xor_planes_scalar(
    const uint8_t hi_plane[kHeadDim],
    const uint8_t lo_plane[kHeadDim],
    const uint16_t* k_hat_u16,
    uint16_t* out_k_u16
) noexcept {
    for (int j = 0; j < kHeadDim; ++j) {
        const uint16_t res = static_cast<uint16_t>(
            (static_cast<uint16_t>(hi_plane[j]) << 8) | static_cast<uint16_t>(lo_plane[j])
        );
        out_k_u16[j] = static_cast<uint16_t>(res ^ k_hat_u16[j]);
    }
}

inline void zipback_merge_xor_planes(
    const uint8_t hi_plane[kHeadDim],
    const uint8_t lo_plane[kHeadDim],
    const uint16_t* k_hat_u16,
    uint16_t* out_k_u16
) noexcept {
#if SPHERELUT_ZBL_HAS_AVX512BW
    for (int base = 0; base < kHeadDim; base += 32) {
        const __m512i vlo = _mm512_cvtepu8_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo_plane + base))
        );
        const __m512i vhi = _mm512_slli_epi16(
            _mm512_cvtepu8_epi16(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi_plane + base))
            ),
            8
        );
        const __m512i vres = _mm512_or_si512(vhi, vlo);
        const __m512i vkh = _mm512_loadu_si512(reinterpret_cast<const void*>(k_hat_u16 + base));
        _mm512_storeu_si512(reinterpret_cast<void*>(out_k_u16 + base), _mm512_xor_si512(vres, vkh));
    }
#else
    zipback_merge_xor_planes_scalar(hi_plane, lo_plane, k_hat_u16, out_k_u16);
#endif
}

// Plane mode 0: raw 128 bytes
// Plane mode 1: 16-byte nonzero bitmap + nnz non-zero literal bytes (each strictly != 0)
// Plane mode 2: zero-run RLE (non-zero byte literal, 0x00 <count in 1..128> for consecutive zeros)
// Plane mode 3: 64-byte 4-bit nibble pack (0..14 literal, 15 escape + raw byte >= 15)
inline uint8_t encode_plane_best(const uint8_t plane[kHeadDim], uint8_t out_buf[kHeadDim], std::size_t& out_len) noexcept {
    // Candidate 1: zero-bitmap (16 B bitmap + nnz bytes)
    uint8_t bm_buf[kHeadDim + 16];
    std::memset(bm_buf, 0, 16);
    std::size_t bm_pos = 16;
    for (int j = 0; j < kHeadDim; ++j) {
        if (plane[j] != 0u) {
            bm_buf[j >> 3] |= static_cast<uint8_t>(1u << (j & 7));
            bm_buf[bm_pos++] = plane[j];
        }
    }

    // Candidate 2: zero-run RLE (bounded at <= 256 B)
    uint8_t zr_buf[256];
    std::size_t zr_pos = 0;
    for (int j = 0; j < kHeadDim; ) {
        if (plane[j] == 0u) {
            int run = 0;
            while (j < kHeadDim && plane[j] == 0u) {
                ++j;
                ++run;
            }
            zr_buf[zr_pos++] = 0x00u;
            zr_buf[zr_pos++] = static_cast<uint8_t>(run);
        } else {
            zr_buf[zr_pos++] = plane[j++];
        }
    }

    // Candidate 3: 4-bit nibble pack + 0xF escape (ideal for FP16 high-byte XOR residuals)
    uint8_t nib_buf[64 + kHeadDim];
    std::size_t nib_pos = 64;
    for (int b = 0; b < 64; ++b) {
        const uint8_t v0 = plane[2 * b];
        const uint8_t v1 = plane[2 * b + 1];
        const uint8_t n0 = (v0 < 15u) ? v0 : 15u;
        const uint8_t n1 = (v1 < 15u) ? v1 : 15u;
        nib_buf[b] = static_cast<uint8_t>(n0 | (n1 << 4));
        if (v0 >= 15u) nib_buf[nib_pos++] = v0;
        if (v1 >= 15u) nib_buf[nib_pos++] = v1;
    }

    // Select strictly smallest of {raw=128, bitmap=bm_pos, zrun=zr_pos, nibble=nib_pos}
    std::size_t best_len = kHeadDim;
    uint8_t best_mode = 0u;
    if (bm_pos < best_len) {
        best_len = bm_pos;
        best_mode = 1u;
    }
    if (zr_pos < best_len) {
        best_len = zr_pos;
        best_mode = 2u;
    }
    if (nib_pos < best_len) {
        best_len = nib_pos;
        best_mode = 3u;
    }

    if (best_mode == 0u) {
        std::memcpy(out_buf, plane, kHeadDim);
    } else if (best_mode == 1u) {
        std::memcpy(out_buf, bm_buf, best_len);
    } else if (best_mode == 2u) {
        std::memcpy(out_buf, zr_buf, best_len);
    } else {
        std::memcpy(out_buf, nib_buf, best_len);
    }
    out_len = best_len;
    return best_mode;
}

inline bool decode_plane_strict_scalar(
    uint8_t mode,
    const uint8_t* payload,
    std::size_t payload_len,
    std::size_t& cursor,
    uint8_t out_plane[kHeadDim]
) noexcept {
    if (mode == 0u) {
        if (cursor + kHeadDim > payload_len) return false;
        std::memcpy(out_plane, payload + cursor, kHeadDim);
        cursor += kHeadDim;
        return true;
    }
    if (mode == 1u) {
        if (cursor + 16u > payload_len) return false;
        const uint8_t* bitmap = payload + cursor;
        cursor += 16u;
        for (int j = 0; j < kHeadDim; ++j) {
            const bool nz = ((bitmap[j >> 3] >> (j & 7)) & 1u) != 0u;
            if (!nz) {
                out_plane[j] = 0u;
            } else {
                if (cursor >= payload_len) return false;
                const uint8_t v = payload[cursor++];
                if (v == 0u) return false;  // Canonicality guard: non-zero slot cannot store 0
                out_plane[j] = v;
            }
        }
        return true;
    }
    if (mode == 2u) {
        int pos = 0;
        while (pos < kHeadDim) {
            if (cursor >= payload_len) return false;
            const uint8_t b = payload[cursor++];
            if (b == 0u) {
                if (cursor >= payload_len) return false;
                const int run = static_cast<int>(payload[cursor++]);
                if (run <= 0 || pos + run > kHeadDim) return false;
                for (int r = 0; r < run; ++r) {
                    out_plane[pos++] = 0u;
                }
            } else {
                out_plane[pos++] = b;
            }
        }
        return true;
    }
    if (mode == 3u) {
        if (cursor + 64u > payload_len) return false;
        const uint8_t* nibs = payload + cursor;
        cursor += 64u;
        for (int b = 0; b < 64; ++b) {
            const uint8_t packed = nibs[b];
            const uint8_t n0 = packed & 0x0Fu;
            const uint8_t n1 = static_cast<uint8_t>((packed >> 4) & 0x0Fu);
            if (n0 < 15u) {
                out_plane[2 * b] = n0;
            } else {
                if (cursor >= payload_len) return false;
                const uint8_t v = payload[cursor++];
                if (v < 15u) return false;  // Canonicality guard: escaped byte must be >= 15
                out_plane[2 * b] = v;
            }
            if (n1 < 15u) {
                out_plane[2 * b + 1] = n1;
            } else {
                if (cursor >= payload_len) return false;
                const uint8_t v = payload[cursor++];
                if (v < 15u) return false;  // Canonicality guard: escaped byte must be >= 15
                out_plane[2 * b + 1] = v;
            }
        }
        return true;
    }
    return false;
}

inline bool decode_plane_strict(
    uint8_t mode,
    const uint8_t* payload,
    std::size_t payload_len,
    std::size_t& cursor,
    uint8_t out_plane[kHeadDim]
) noexcept {
    if (mode == 0u) {
        if (cursor + kHeadDim > payload_len) return false;
        std::memcpy(out_plane, payload + cursor, kHeadDim);
        cursor += kHeadDim;
        return true;
    }
    if (mode == 1u) {
        if (cursor + 16u > payload_len) return false;
        uint64_t w0 = load_le64_unaligned(payload + cursor);
        uint64_t w1 = load_le64_unaligned(payload + cursor + 8u);
        cursor += 16u;
        const std::size_t nnz = static_cast<std::size_t>(std::popcount(w0) + std::popcount(w1));
        if (cursor + nnz > payload_len) return false;
        std::memset(out_plane, 0, kHeadDim);
        const uint8_t* src = payload + cursor;
        std::size_t idx = 0u;
        while (w0 != 0u) {
            const int bit = std::countr_zero(w0);
            const uint8_t v = src[idx++];
            if (v == 0u) return false;  // Canonicality guard: non-zero slot cannot store 0
            out_plane[bit] = v;
            w0 &= (w0 - 1u);
        }
        while (w1 != 0u) {
            const int bit = std::countr_zero(w1);
            const uint8_t v = src[idx++];
            if (v == 0u) return false;  // Canonicality guard: non-zero slot cannot store 0
            out_plane[64 + bit] = v;
            w1 &= (w1 - 1u);
        }
        cursor += nnz;
        return true;
    }
    if (mode == 2u) {
        int pos = 0;
        while (pos < kHeadDim) {
            if (cursor >= payload_len) return false;
            const uint8_t b = payload[cursor++];
            if (b == 0u) {
                if (cursor >= payload_len) return false;
                const int run = static_cast<int>(payload[cursor++]);
                if (run <= 0 || pos + run > kHeadDim) return false;
                std::memset(out_plane + pos, 0, static_cast<std::size_t>(run));
                pos += run;
            } else {
                out_plane[pos++] = b;
            }
        }
        return true;
    }
    if (mode == 3u) {
        if (cursor + 64u > payload_len) return false;
        const uint8_t* nibs = payload + cursor;
        cursor += 64u;
#if SPHERELUT_ZBL_HAS_AVX512BW
        const __m512i mask_lo = _mm512_set1_epi16(0x000F);
        const __m512i mask_hi = _mm512_set1_epi16(0x00F0);
        const __m512i v15 = _mm512_set1_epi8(15);

        const __m512i raw0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(nibs)));
        const __m512i out0 = _mm512_or_si512(
            _mm512_and_si512(raw0, mask_lo),
            _mm512_slli_epi16(_mm512_and_si512(raw0, mask_hi), 4)
        );
        const __m512i raw1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(nibs + 32)));
        const __m512i out1 = _mm512_or_si512(
            _mm512_and_si512(raw1, mask_lo),
            _mm512_slli_epi16(_mm512_and_si512(raw1, mask_hi), 4)
        );

        uint64_t esc0 = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(out0, v15));
        uint64_t esc1 = static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(out1, v15));
        const std::size_t n_esc = static_cast<std::size_t>(std::popcount(esc0) + std::popcount(esc1));
        if (cursor + n_esc > payload_len) return false;

        _mm512_storeu_si512(reinterpret_cast<void*>(out_plane + 0), out0);
        _mm512_storeu_si512(reinterpret_cast<void*>(out_plane + 64), out1);

        const uint8_t* src = payload + cursor;
        std::size_t idx = 0u;
        while (esc0 != 0u) {
            const int bit = std::countr_zero(esc0);
            const uint8_t v = src[idx++];
            if (v < 15u) return false;  // Canonicality guard: escaped byte must be >= 15
            out_plane[bit] = v;
            esc0 &= (esc0 - 1u);
        }
        while (esc1 != 0u) {
            const int bit = std::countr_zero(esc1);
            const uint8_t v = src[idx++];
            if (v < 15u) return false;  // Canonicality guard: escaped byte must be >= 15
            out_plane[64 + bit] = v;
            esc1 &= (esc1 - 1u);
        }
        cursor += n_esc;
        return true;
#else
        for (int b = 0; b < 64; ++b) {
            const uint8_t packed = nibs[b];
            const uint8_t n0 = packed & 0x0Fu;
            const uint8_t n1 = static_cast<uint8_t>((packed >> 4) & 0x0Fu);
            if (n0 < 15u) {
                out_plane[2 * b] = n0;
            } else {
                if (cursor >= payload_len) return false;
                const uint8_t v = payload[cursor++];
                if (v < 15u) return false;  // Canonicality guard: escaped byte must be >= 15
                out_plane[2 * b] = v;
            }
            if (n1 < 15u) {
                out_plane[2 * b + 1] = n1;
            } else {
                if (cursor >= payload_len) return false;
                const uint8_t v = payload[cursor++];
                if (v < 15u) return false;  // Canonicality guard: escaped byte must be >= 15
                out_plane[2 * b + 1] = v;
            }
        }
        return true;
#endif
    }
    return false;
}

// Scalar reference ZipBack encoder (pure scalar split + Slicing-by-8 or ref CRC32) for AVX-512 vs scalar parity.
inline bool zipback_encode_fp16_scalar(
    const uint16_t* k_u16,
    const uint16_t* k_hat_u16,
    uint8_t* out_frame,
    std::size_t out_cap,
    std::size_t& out_frame_len,
    bool use_ref_crc32 = false
) noexcept {
    out_frame_len = 0u;
    if (k_u16 == nullptr || k_hat_u16 == nullptr || out_frame == nullptr) return false;

    uint8_t hi_plane[kHeadDim];
    uint8_t lo_plane[kHeadDim];
    zipback_split_xor_planes_scalar(k_u16, k_hat_u16, hi_plane, lo_plane);

    uint8_t hi_enc[kHeadDim];
    uint8_t lo_enc[kHeadDim];
    std::size_t hi_len = 0u;
    std::size_t lo_len = 0u;
    const uint8_t hi_mode = encode_plane_best(hi_plane, hi_enc, hi_len);
    const uint8_t lo_mode = encode_plane_best(lo_plane, lo_enc, lo_len);

    const std::size_t payload_len = hi_len + lo_len;
    if (payload_len == 0u || payload_len > kZipBackMaxPayloadBytes) return false;
    const std::size_t total_len = kZipBackHeaderBytes + payload_len;
    if (out_cap < total_len) return false;

    out_frame[0] = kZipBackMagic0;
    out_frame[1] = kZipBackMagic1;
    out_frame[2] = static_cast<uint8_t>(kZipBackProfileFp16Xor | (lo_mode << 2) | hi_mode);
    out_frame[3] = static_cast<uint8_t>(payload_len - 1u);

    std::memcpy(out_frame + kZipBackHeaderBytes, hi_enc, hi_len);
    std::memcpy(out_frame + kZipBackHeaderBytes + hi_len, lo_enc, lo_len);

    uint32_t crc = use_ref_crc32
        ? zipback_crc32_update_ref(0u, out_frame, 4u)
        : zipback_crc32_update(0u, out_frame, 4u);
    crc = use_ref_crc32
        ? zipback_crc32_update_ref(crc, out_frame + kZipBackHeaderBytes, payload_len)
        : zipback_crc32_update(crc, out_frame + kZipBackHeaderBytes, payload_len);
    out_frame[4] = static_cast<uint8_t>(crc & 0xFFu);
    out_frame[5] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
    out_frame[6] = static_cast<uint8_t>((crc >> 16) & 0xFFu);
    out_frame[7] = static_cast<uint8_t>((crc >> 24) & 0xFFu);

    out_frame_len = total_len;
    return true;
}

// Scalar reference ZipBack decoder (pure scalar plane decode + scalar merge; optional bit-by-bit CRC32 ref
// matching Wave 71/72 baseline for paired ABBA benchmarking and AVX-512 vs scalar parity tests).
inline bool zipback_decode_fp16_scalar(
    const uint8_t* frame,
    std::size_t frame_len,
    const uint16_t* k_hat_u16,
    uint16_t* out_k_u16,
    bool use_ref_crc32 = false
) noexcept {
    if (out_k_u16 != nullptr) {
        std::memset(out_k_u16, 0, static_cast<std::size_t>(kHeadDim) * sizeof(uint16_t));
    }
    if (frame == nullptr || k_hat_u16 == nullptr || out_k_u16 == nullptr) return false;
    if (frame_len < kZipBackHeaderBytes + 2u || frame_len > kZipBackMaxFrameBytes) return false;
    if (frame[0] != kZipBackMagic0 || frame[1] != kZipBackMagic1) return false;

    const uint8_t flags = frame[2];
    if ((flags & 0xF0u) != kZipBackProfileFp16Xor) return false;
    const uint8_t hi_mode = flags & 0x03u;
    const uint8_t lo_mode = (flags >> 2) & 0x03u;

    const std::size_t payload_len = static_cast<std::size_t>(frame[3]) + 1u;
    if (frame_len != kZipBackHeaderBytes + payload_len) return false;

    const uint32_t expected_crc =
        static_cast<uint32_t>(frame[4]) |
        (static_cast<uint32_t>(frame[5]) << 8) |
        (static_cast<uint32_t>(frame[6]) << 16) |
        (static_cast<uint32_t>(frame[7]) << 24);
    uint32_t actual_crc = use_ref_crc32
        ? zipback_crc32_update_ref(0u, frame, 4u)
        : zipback_crc32_update(0u, frame, 4u);
    actual_crc = use_ref_crc32
        ? zipback_crc32_update_ref(actual_crc, frame + kZipBackHeaderBytes, payload_len)
        : zipback_crc32_update(actual_crc, frame + kZipBackHeaderBytes, payload_len);
    if (actual_crc != expected_crc) return false;

    uint8_t hi_plane[kHeadDim];
    uint8_t lo_plane[kHeadDim];
    std::size_t cursor = 0u;
    const uint8_t* payload = frame + kZipBackHeaderBytes;
    if (!decode_plane_strict_scalar(hi_mode, payload, payload_len, cursor, hi_plane)) return false;
    if (!decode_plane_strict_scalar(lo_mode, payload, payload_len, cursor, lo_plane)) return false;
    if (cursor != payload_len) return false;

    zipback_merge_xor_planes_scalar(hi_plane, lo_plane, k_hat_u16, out_k_u16);
    return true;
}

}  // namespace detail

// Encode 128 x uint16_t (FP16 or BF16) key conditioned on on-GPU `k_hat_u16` into a
// CRC32-framed ZipBack packet (XOR residual + high/low byte-plane + bitmap/zero-run RLE).
// Frame layout (8 B header + [2..256] B payload = <= 264 B total):
//   [0..1] magic      : 'Z', 'B'
//   [2]    flags      : 0x30 | (lo_mode << 2) | hi_mode
//   [3]    len_m1     : uint8_t(payload_len - 1) (exact for all payload_len in [1..256])
//   [4..7] crc32      : little-endian IEEE-802.3 CRC32 over header[0..3] + payload
//   [8..]  payload    : hi_plane_encoded || lo_plane_encoded
inline bool zipback_encode_fp16(
    const uint16_t* k_u16,
    const uint16_t* k_hat_u16,
    uint8_t* out_frame,
    std::size_t out_cap,
    std::size_t& out_frame_len
) noexcept {
    out_frame_len = 0u;
    if (k_u16 == nullptr || k_hat_u16 == nullptr || out_frame == nullptr) return false;

    alignas(64) uint8_t hi_plane[kHeadDim];
    alignas(64) uint8_t lo_plane[kHeadDim];
    detail::zipback_split_xor_planes(k_u16, k_hat_u16, hi_plane, lo_plane);

    uint8_t hi_enc[kHeadDim];
    uint8_t lo_enc[kHeadDim];
    std::size_t hi_len = 0u;
    std::size_t lo_len = 0u;
    const uint8_t hi_mode = detail::encode_plane_best(hi_plane, hi_enc, hi_len);
    const uint8_t lo_mode = detail::encode_plane_best(lo_plane, lo_enc, lo_len);

    const std::size_t payload_len = hi_len + lo_len;
    if (payload_len == 0u || payload_len > kZipBackMaxPayloadBytes) return false;
    const std::size_t total_len = kZipBackHeaderBytes + payload_len;
    if (out_cap < total_len) return false;

    out_frame[0] = kZipBackMagic0;
    out_frame[1] = kZipBackMagic1;
    out_frame[2] = static_cast<uint8_t>(kZipBackProfileFp16Xor | (lo_mode << 2) | hi_mode);
    out_frame[3] = static_cast<uint8_t>(payload_len - 1u);

    std::memcpy(out_frame + kZipBackHeaderBytes, hi_enc, hi_len);
    std::memcpy(out_frame + kZipBackHeaderBytes + hi_len, lo_enc, lo_len);

    // CRC32 covers header[0..3] AND full payload so any 1-bit flip anywhere is caught fail-closed
    uint32_t crc = zipback_crc32_update(0u, out_frame, 4u);
    crc = zipback_crc32_update(crc, out_frame + kZipBackHeaderBytes, payload_len);
    out_frame[4] = static_cast<uint8_t>(crc & 0xFFu);
    out_frame[5] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
    out_frame[6] = static_cast<uint8_t>((crc >> 16) & 0xFFu);
    out_frame[7] = static_cast<uint8_t>((crc >> 24) & 0xFFu);

    out_frame_len = total_len;
    return true;
}

// Fail-closed bit-exact ZipBack decoder (Lean T9a: ((hi << 8) | lo) ^ k_hat == k).
// Returns `false` (zeroing `out_k_u16`) on ANY 1-bit corruption, truncation, trailing garbage,
// bad magic/profile/mode, CRC32 mismatch, or malformed plane stream.
inline bool zipback_decode_fp16(
    const uint8_t* frame,
    std::size_t frame_len,
    const uint16_t* k_hat_u16,
    uint16_t* out_k_u16
) noexcept {
    auto fail = [&]() noexcept -> bool {
        if (out_k_u16 != nullptr) {
            std::memset(out_k_u16, 0, static_cast<std::size_t>(kHeadDim) * sizeof(uint16_t));
        }
        return false;
    };

    if (frame == nullptr || k_hat_u16 == nullptr || out_k_u16 == nullptr) return fail();
    if (frame_len < kZipBackHeaderBytes + 2u || frame_len > kZipBackMaxFrameBytes) return fail();
    if (frame[0] != kZipBackMagic0 || frame[1] != kZipBackMagic1) return fail();

    const uint8_t flags = frame[2];
    if ((flags & 0xF0u) != kZipBackProfileFp16Xor) return fail();
    const uint8_t hi_mode = flags & 0x03u;
    const uint8_t lo_mode = (flags >> 2) & 0x03u;

    const std::size_t payload_len = static_cast<std::size_t>(frame[3]) + 1u;
    if (frame_len != kZipBackHeaderBytes + payload_len) return fail();

    const uint32_t expected_crc =
        static_cast<uint32_t>(frame[4]) |
        (static_cast<uint32_t>(frame[5]) << 8) |
        (static_cast<uint32_t>(frame[6]) << 16) |
        (static_cast<uint32_t>(frame[7]) << 24);
    uint32_t actual_crc = zipback_crc32_update(0u, frame, 4u);
    actual_crc = zipback_crc32_update(actual_crc, frame + kZipBackHeaderBytes, payload_len);
    if (actual_crc != expected_crc) return fail();

    alignas(64) uint8_t hi_plane[kHeadDim];
    alignas(64) uint8_t lo_plane[kHeadDim];
    std::size_t cursor = 0u;
    const uint8_t* payload = frame + kZipBackHeaderBytes;
    const uint8_t* hi_ptr = hi_plane;
    if (hi_mode == 0u) {
        if (cursor + kHeadDim > payload_len) return fail();
        hi_ptr = payload + cursor;
        cursor += kHeadDim;
    } else if (!detail::decode_plane_strict(hi_mode, payload, payload_len, cursor, hi_plane)) {
        return fail();
    }
    const uint8_t* lo_ptr = lo_plane;
    if (lo_mode == 0u) {
        if (cursor + kHeadDim > payload_len) return fail();
        lo_ptr = payload + cursor;
        cursor += kHeadDim;
    } else if (!detail::decode_plane_strict(lo_mode, payload, payload_len, cursor, lo_plane)) {
        return fail();
    }
    if (cursor != payload_len) return fail();  // Reject trailing garbage inside payload

    detail::zipback_merge_xor_planes(hi_ptr, lo_ptr, k_hat_u16, out_k_u16);
    return true;
}

}  // namespace spherelut::zipback_lithe
