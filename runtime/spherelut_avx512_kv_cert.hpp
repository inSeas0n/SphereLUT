#pragma once

// SphereLUT v2.4 Live End-to-End CPU AVX-512 Certified KV Attention Decode
// (arXiv:2612.31856 KeyWi, arXiv:2612.34404 ZipBack, arXiv:2612.36193 LITHE)
//
// Header-only C++20 AVX-512F + portable scalar fallback (0 B GPU, MSVC /W4 /WX clean).
//
// 3-Zone T7c Certified KV Cache Layout per Layer:
//   - Zone 1 (Sinks, [0 .. sink_tokens)): exact FP16/BF16 dot products (0 approx error).
//   - Zone 2 (Certified Body, [sink_tokens .. tail_start)):
//       * Compact EZ-Lattice approx key (`k_hat`) + 17 B `KeyWiMeta24` certificate
//       * Double-accumulated `prepare_query24_avx512` / `prepare_query24_lithe_avx512`
//       * AVX-512 KeyWi-24 skip certification (`eps_total <= tau`):
//           - SKIP: use certified corrected logit `(q^T k_hat + u^T c_hat) / sqrt(128)`
//                   without reading or decoding the ZipBack fallback frame!
//           - FALLBACK (`eps_total > tau` or `0x7C00u` sentinel or `tau == 0`):
//                   decode exact lossless `ZipBack` frame once per GQA group (`zipback_decode_fp16`,
//                   verifying IEEE-802.3 CRC32 fail-closed!) and compute exact logit (0 approx error!).
//   - Zone 3 (Recency Tail, [tail_start .. cur_len)): exact FP16/BF16 ring-buffer dot products.
//   - Numerically stable single-pass online softmax + AVX-512 FP16 weighted V accumulation.

#include "ezkv_zipback_lithe_v24.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__AVX512F__) && !defined(SPHERELUT_ZBL_FORCE_SCALAR)
#include <immintrin.h>
#define SPHERELUT_KVCERT_HAS_AVX512 1
#else
#define SPHERELUT_KVCERT_HAS_AVX512 0
#endif

#if SPHERELUT_KVCERT_HAS_AVX512 && defined(__AVX512BW__)
#define SPHERELUT_KVCERT_HAS_AVX512BW 1
#else
#define SPHERELUT_KVCERT_HAS_AVX512BW 0
#endif

namespace spherelut::kv_cert {

namespace zbl = spherelut::zipback_lithe;

inline constexpr int kCertHeadDim = zbl::kHeadDim;  // 128
inline constexpr std::size_t kFp16KeyBytes = static_cast<std::size_t>(kCertHeadDim) * sizeof(uint16_t);  // 256 B
inline constexpr int kDefaultEzLattice2KBytes = 31;  // EZ-Lattice2-64B K-path (8+12+8+3 = 31 B)

enum class ZipBackProfile : uint8_t {
    FP16 = 0,
    BF16 = 1,
    BF16_OR_FP16 = 2,
};

struct CertifiedKvCacheConfig {
    int num_kv_heads = 4;
    int head_dim = kCertHeadDim;
    int max_ctx = 2048;
    int sink_tokens = 4;
    int recency_tail = 32;
    float tau = 0.45f;
    bool use_lithe_zero_basis = false;
    ZipBackProfile zipback_profile = ZipBackProfile::BF16_OR_FP16;
    int k_approx_bytes = kDefaultEzLattice2KBytes;
};

struct CertifiedKvStepStats {
    uint64_t keys_total = 0;
    uint64_t keys_sink_fp16 = 0;
    uint64_t keys_tail_fp16 = 0;
    uint64_t keys_body_skipped = 0;
    uint64_t keys_body_fallback_zipback = 0;
    uint64_t fallback_corrupt_rejected = 0;
    uint64_t bytes_read_fused = 0;
    uint64_t bytes_read_fp16_baseline = 0;
    float max_cert_eps = 0.0f;
    double skip_rate_body = 0.0;
    uint64_t dense_basis_bytes = 0;
    uint64_t unique_fallback_decodes = 0;

    void merge(const CertifiedKvStepStats& o) noexcept {
        keys_total += o.keys_total;
        keys_sink_fp16 += o.keys_sink_fp16;
        keys_tail_fp16 += o.keys_tail_fp16;
        keys_body_skipped += o.keys_body_skipped;
        keys_body_fallback_zipback += o.keys_body_fallback_zipback;
        fallback_corrupt_rejected += o.fallback_corrupt_rejected;
        bytes_read_fused += o.bytes_read_fused;
        bytes_read_fp16_baseline += o.bytes_read_fp16_baseline;
        dense_basis_bytes += o.dense_basis_bytes;
        unique_fallback_decodes += o.unique_fallback_decodes;
        if (std::isnan(o.max_cert_eps) || std::isnan(max_cert_eps)) {
            max_cert_eps = std::numeric_limits<float>::infinity();
        } else if (o.max_cert_eps > max_cert_eps) {
            max_cert_eps = o.max_cert_eps;
        }
        const uint64_t body = keys_body_skipped + keys_body_fallback_zipback;
        skip_rate_body = (body > 0u) ? (static_cast<double>(keys_body_skipped) / static_cast<double>(body)) : 0.0;
    }
};

// ---------------------------------------------------------------------------
// AVX-512F + Scalar Low-Level Kernels (Double-Accumulated Dot & Online Softmax V)
// ---------------------------------------------------------------------------

namespace detail {

inline int next_pow2_ring(int recency_tail) noexcept {
    if (recency_tail <= 0) return 0;
    int ring = 1;
    while (ring < recency_tail) ring <<= 1;
    return ring;
}

inline uint16_t encode_q16(float x, ZipBackProfile profile) noexcept {
    if (profile == ZipBackProfile::BF16) {
        return zbl::float_to_bf16_rne(x);
    }
    return zbl::float_to_fp16_rne(x);
}

inline float decode_q16(uint16_t u, ZipBackProfile profile) noexcept {
    if (profile == ZipBackProfile::BF16) {
        return zbl::bf16_to_float(u);
    }
    return zbl::fp16_to_float(u);
}

inline bool is_q16_finite(uint16_t u, ZipBackProfile profile) noexcept {
    if (profile == ZipBackProfile::BF16) {
        return (u & 0x7F80u) != 0x7F80u;
    }
    return (u & 0x7C00u) != 0x7C00u;
}

inline bool all_q16_finite_128_scalar(const uint16_t* u, ZipBackProfile profile) noexcept {
    if (profile == ZipBackProfile::BF16) {
        for (int j = 0; j < kCertHeadDim; ++j) {
            if ((u[j] & 0x7F80u) == 0x7F80u) return false;
        }
        return true;
    }
    for (int j = 0; j < kCertHeadDim; ++j) {
        if ((u[j] & 0x7C00u) == 0x7C00u) return false;
    }
    return true;
}

inline bool all_q16_finite_128(const uint16_t* u, ZipBackProfile profile) noexcept {
#if SPHERELUT_KVCERT_HAS_AVX512BW
    const __m512i exp_mask = _mm512_set1_epi16(
        static_cast<short>(profile == ZipBackProfile::BF16 ? 0x7F80u : 0x7C00u)
    );
    const __m512i v0 = _mm512_and_si512(_mm512_loadu_si512(reinterpret_cast<const void*>(u + 0)), exp_mask);
    const __m512i v1 = _mm512_and_si512(_mm512_loadu_si512(reinterpret_cast<const void*>(u + 32)), exp_mask);
    const __m512i v2 = _mm512_and_si512(_mm512_loadu_si512(reinterpret_cast<const void*>(u + 64)), exp_mask);
    const __m512i v3 = _mm512_and_si512(_mm512_loadu_si512(reinterpret_cast<const void*>(u + 96)), exp_mask);
    const __mmask32 bad =
        _mm512_cmpeq_epi16_mask(v0, exp_mask) |
        _mm512_cmpeq_epi16_mask(v1, exp_mask) |
        _mm512_cmpeq_epi16_mask(v2, exp_mask) |
        _mm512_cmpeq_epi16_mask(v3, exp_mask);
    return bad == 0u;
#else
    return all_q16_finite_128_scalar(u, profile);
#endif
}

inline bool all_f32_finite_128(const float* x) noexcept {
    for (int j = 0; j < kCertHeadDim; ++j) {
        if (!std::isfinite(x[j])) return false;
    }
    return true;
}

// Double-accumulated AVX-512 dot product: float[128] . fp16[128] -> double (~1e-14 accuracy!)
inline double dot128_f32_fp16_f64(const float* q, const uint16_t* k_fp16) noexcept {
#if SPHERELUT_KVCERT_HAS_AVX512 && (defined(__F16C__) || defined(_MSC_VER))
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    for (int blk = 0; blk < 16; blk += 2) {
        const __m512d vq0 = _mm512_cvtps_pd(_mm256_loadu_ps(q + blk * 8));
        const __m256 kf0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_fp16 + blk * 8)));
        const __m512d vk0 = _mm512_cvtps_pd(kf0);

        const __m512d vq1 = _mm512_cvtps_pd(_mm256_loadu_ps(q + (blk + 1) * 8));
        const __m256 kf1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_fp16 + (blk + 1) * 8)));
        const __m512d vk1 = _mm512_cvtps_pd(kf1);

        acc0 = _mm512_fmadd_pd(vq0, vk0, acc0);
        acc1 = _mm512_fmadd_pd(vq1, vk1, acc1);
    }
    return zbl::reduce8_pairwise_avx512(_mm512_add_pd(acc0, acc1));
#else
    double acc0[8]{};
    double acc1[8]{};
    for (int blk = 0; blk < 16; blk += 2) {
        for (int lane = 0; lane < 8; ++lane) {
            const double q0 = static_cast<double>(q[blk * 8 + lane]);
            const double k0 = static_cast<double>(zbl::fp16_to_float_scalar(k_fp16[blk * 8 + lane]));
            const double q1 = static_cast<double>(q[(blk + 1) * 8 + lane]);
            const double k1 = static_cast<double>(zbl::fp16_to_float_scalar(k_fp16[(blk + 1) * 8 + lane]));
            acc0[lane] = std::fma(q0, k0, acc0[lane]);
            acc1[lane] = std::fma(q1, k1, acc1[lane]);
        }
    }
    double sum[8];
    for (int lane = 0; lane < 8; ++lane) sum[lane] = acc0[lane] + acc1[lane];
    return zbl::reduce8_pairwise_scalar(sum);
#endif
}

// Double-accumulated AVX-512 dot product: float[128] . bf16[128] -> double
inline double dot128_f32_bf16_f64(const float* q, const uint16_t* k_bf16) noexcept {
#if SPHERELUT_KVCERT_HAS_AVX512
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    for (int blk = 0; blk < 16; blk += 2) {
        const __m512d vq0 = _mm512_cvtps_pd(_mm256_loadu_ps(q + blk * 8));
        const __m256i raw0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_bf16 + blk * 8)));
        const __m256 kf0 = _mm256_castsi256_ps(_mm256_slli_epi32(raw0, 16));
        const __m512d vk0 = _mm512_cvtps_pd(kf0);

        const __m512d vq1 = _mm512_cvtps_pd(_mm256_loadu_ps(q + (blk + 1) * 8));
        const __m256i raw1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_bf16 + (blk + 1) * 8)));
        const __m256 kf1 = _mm256_castsi256_ps(_mm256_slli_epi32(raw1, 16));
        const __m512d vk1 = _mm512_cvtps_pd(kf1);

        acc0 = _mm512_fmadd_pd(vq0, vk0, acc0);
        acc1 = _mm512_fmadd_pd(vq1, vk1, acc1);
    }
    return zbl::reduce8_pairwise_avx512(_mm512_add_pd(acc0, acc1));
#else
    double acc0[8]{};
    double acc1[8]{};
    for (int blk = 0; blk < 16; blk += 2) {
        for (int lane = 0; lane < 8; ++lane) {
            const double q0 = static_cast<double>(q[blk * 8 + lane]);
            const double k0 = static_cast<double>(zbl::bf16_to_float(k_bf16[blk * 8 + lane]));
            const double q1 = static_cast<double>(q[(blk + 1) * 8 + lane]);
            const double k1 = static_cast<double>(zbl::bf16_to_float(k_bf16[(blk + 1) * 8 + lane]));
            acc0[lane] = std::fma(q0, k0, acc0[lane]);
            acc1[lane] = std::fma(q1, k1, acc1[lane]);
        }
    }
    double sum[8];
    for (int lane = 0; lane < 8; ++lane) sum[lane] = acc0[lane] + acc1[lane];
    return zbl::reduce8_pairwise_scalar(sum);
#endif
}

inline double dot128_f32_q16_f64(const float* q, const uint16_t* k_q16, ZipBackProfile profile) noexcept {
    if (profile == ZipBackProfile::BF16) {
        return dot128_f32_bf16_f64(q, k_q16);
    }
    return dot128_f32_fp16_f64(q, k_q16);
}

#if SPHERELUT_KVCERT_HAS_AVX512
template <bool IsBf16>
inline __m512d load8_q16_to_f64_avx512(const uint16_t* p) noexcept {
    if constexpr (IsBf16) {
        const __m256i raw = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
        const __m256 kf = _mm256_castsi256_ps(_mm256_slli_epi32(raw, 16));
        return _mm512_cvtps_pd(kf);
    } else {
        const __m256 kf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
        return _mm512_cvtps_pd(kf);
    }
}

template <bool IsBf16, int N>
inline void dot128_gqa_q16_f64_reg_n(
    const float* const* q_ptrs,
    const uint16_t* k_q16,
    double* out_dots
) noexcept {
    static_assert(N >= 1 && N <= 8, "GQA dot register tile must be 1..8");
    __m512d acc0[N];
    __m512d acc1[N];
    for (int h = 0; h < N; ++h) {
        acc0[h] = _mm512_setzero_pd();
        acc1[h] = _mm512_setzero_pd();
    }
    for (int blk = 0; blk < 16; blk += 2) {
        const __m512d vk0 = load8_q16_to_f64_avx512<IsBf16>(k_q16 + blk * 8);
        const __m512d vk1 = load8_q16_to_f64_avx512<IsBf16>(k_q16 + (blk + 1) * 8);
        for (int h = 0; h < N; ++h) {
            const float* qh = q_ptrs[h];
            const __m512d vq0 = _mm512_cvtps_pd(_mm256_loadu_ps(qh + blk * 8));
            const __m512d vq1 = _mm512_cvtps_pd(_mm256_loadu_ps(qh + (blk + 1) * 8));
            acc0[h] = _mm512_fmadd_pd(vq0, vk0, acc0[h]);
            acc1[h] = _mm512_fmadd_pd(vq1, vk1, acc1[h]);
        }
    }
    for (int h = 0; h < N; ++h) {
        out_dots[h] = zbl::reduce8_pairwise_avx512(_mm512_add_pd(acc0[h], acc1[h]));
    }
}

template <int N>
inline void dot128_gqa_f64buf_n(
    const float* const* q_ptrs,
    const double* k_f64,
    double* out_dots
) noexcept {
    static_assert(N >= 1 && N <= 8, "GQA dot buffer tile must be 1..8");
    __m512d acc0[N];
    __m512d acc1[N];
    for (int h = 0; h < N; ++h) {
        acc0[h] = _mm512_setzero_pd();
        acc1[h] = _mm512_setzero_pd();
    }
    for (int blk = 0; blk < 16; blk += 2) {
        const __m512d vk0 = _mm512_loadu_pd(k_f64 + blk * 8);
        const __m512d vk1 = _mm512_loadu_pd(k_f64 + (blk + 1) * 8);
        for (int h = 0; h < N; ++h) {
            const float* qh = q_ptrs[h];
            const __m512d vq0 = _mm512_cvtps_pd(_mm256_loadu_ps(qh + blk * 8));
            const __m512d vq1 = _mm512_cvtps_pd(_mm256_loadu_ps(qh + (blk + 1) * 8));
            acc0[h] = _mm512_fmadd_pd(vq0, vk0, acc0[h]);
            acc1[h] = _mm512_fmadd_pd(vq1, vk1, acc1[h]);
        }
    }
    for (int h = 0; h < N; ++h) {
        out_dots[h] = zbl::reduce8_pairwise_avx512(_mm512_add_pd(acc0[h], acc1[h]));
    }
}

template <bool IsBf16>
inline void dot128_gqa_q16_f64_dispatch_reg(
    const float* const* q_ptrs,
    int n_tile,
    const uint16_t* k_q16,
    double* out_dots
) noexcept {
    switch (n_tile) {
        case 1: dot128_gqa_q16_f64_reg_n<IsBf16, 1>(q_ptrs, k_q16, out_dots); break;
        case 2: dot128_gqa_q16_f64_reg_n<IsBf16, 2>(q_ptrs, k_q16, out_dots); break;
        case 3: dot128_gqa_q16_f64_reg_n<IsBf16, 3>(q_ptrs, k_q16, out_dots); break;
        case 4: dot128_gqa_q16_f64_reg_n<IsBf16, 4>(q_ptrs, k_q16, out_dots); break;
        case 5: dot128_gqa_q16_f64_reg_n<IsBf16, 5>(q_ptrs, k_q16, out_dots); break;
        case 6: dot128_gqa_q16_f64_reg_n<IsBf16, 6>(q_ptrs, k_q16, out_dots); break;
        case 7: dot128_gqa_q16_f64_reg_n<IsBf16, 7>(q_ptrs, k_q16, out_dots); break;
        case 8: dot128_gqa_q16_f64_reg_n<IsBf16, 8>(q_ptrs, k_q16, out_dots); break;
        default: break;
    }
}

inline void dot128_gqa_f64buf_dispatch(
    const float* const* q_ptrs,
    int n_tile,
    const double* k_f64,
    double* out_dots
) noexcept {
    switch (n_tile) {
        case 1: dot128_gqa_f64buf_n<1>(q_ptrs, k_f64, out_dots); break;
        case 2: dot128_gqa_f64buf_n<2>(q_ptrs, k_f64, out_dots); break;
        case 3: dot128_gqa_f64buf_n<3>(q_ptrs, k_f64, out_dots); break;
        case 4: dot128_gqa_f64buf_n<4>(q_ptrs, k_f64, out_dots); break;
        case 5: dot128_gqa_f64buf_n<5>(q_ptrs, k_f64, out_dots); break;
        case 6: dot128_gqa_f64buf_n<6>(q_ptrs, k_f64, out_dots); break;
        case 7: dot128_gqa_f64buf_n<7>(q_ptrs, k_f64, out_dots); break;
        case 8: dot128_gqa_f64buf_n<8>(q_ptrs, k_f64, out_dots); break;
        default: break;
    }
}

template <bool IsBf16>
inline void dot128_gqa_q16_f64_indexed_avx512(
    const float* q_group,
    const int* head_indices,
    int n_active,
    const uint16_t* k_q16,
    double* out_dots
) noexcept {
    if (n_active <= 0) return;
    if (n_active <= 8) {
        const float* q_ptrs[8];
        for (int i = 0; i < n_active; ++i) {
            q_ptrs[i] = q_group + static_cast<std::size_t>(head_indices[i]) * kCertHeadDim;
        }
        dot128_gqa_q16_f64_dispatch_reg<IsBf16>(q_ptrs, n_active, k_q16, out_dots);
        return;
    }

    // Convert k_q16[0..127] ONCE into L1D-resident f64 buffer, then tile 8 heads/pass.
    alignas(64) double k_f64[kCertHeadDim];
    for (int blk = 0; blk < 16; ++blk) {
        _mm512_storeu_pd(k_f64 + blk * 8, load8_q16_to_f64_avx512<IsBf16>(k_q16 + blk * 8));
    }
    for (int base = 0; base < n_active; base += 8) {
        const int tile = std::min(8, n_active - base);
        const float* q_ptrs[8];
        for (int i = 0; i < tile; ++i) {
            q_ptrs[i] = q_group + static_cast<std::size_t>(head_indices[base + i]) * kCertHeadDim;
        }
        dot128_gqa_f64buf_dispatch(q_ptrs, tile, k_f64, out_dots + base);
    }
}
#endif

// Fused multi-query GQA dot product over indexed active heads `head_indices[0..n_active-1]`:
// loads & converts `k_q16[0..127]` ONCE and writes `out_dots[i] = dot(q_group[head_indices[i]], k_q16)`
// with exact 0.0 numeric difference vs calling `dot128_f32_q16_f64` per head.
inline void dot128_gqa_q16_f64_indexed(
    const float* q_group,
    const int* head_indices,
    int n_active,
    const uint16_t* k_q16,
    ZipBackProfile profile,
    double* out_dots
) noexcept {
    if (n_active <= 0) return;
#if SPHERELUT_KVCERT_HAS_AVX512
    if (profile == ZipBackProfile::BF16) {
        dot128_gqa_q16_f64_indexed_avx512<true>(q_group, head_indices, n_active, k_q16, out_dots);
        return;
    }
#if defined(__F16C__) || defined(_MSC_VER)
    dot128_gqa_q16_f64_indexed_avx512<false>(q_group, head_indices, n_active, k_q16, out_dots);
    return;
#endif
#endif
    double k_f64[kCertHeadDim];
    if (profile == ZipBackProfile::BF16) {
        for (int j = 0; j < kCertHeadDim; ++j) {
            k_f64[j] = static_cast<double>(zbl::bf16_to_float(k_q16[j]));
        }
    } else {
        for (int j = 0; j < kCertHeadDim; ++j) {
            k_f64[j] = static_cast<double>(zbl::fp16_to_float_scalar(k_q16[j]));
        }
    }
    for (int i = 0; i < n_active; ++i) {
        const float* qh = q_group + static_cast<std::size_t>(head_indices[i]) * kCertHeadDim;
        double acc0[8]{};
        double acc1[8]{};
        for (int blk = 0; blk < 16; blk += 2) {
            for (int lane = 0; lane < 8; ++lane) {
                const double q0 = static_cast<double>(qh[blk * 8 + lane]);
                const double q1 = static_cast<double>(qh[(blk + 1) * 8 + lane]);
                acc0[lane] = std::fma(q0, k_f64[blk * 8 + lane], acc0[lane]);
                acc1[lane] = std::fma(q1, k_f64[(blk + 1) * 8 + lane], acc1[lane]);
            }
        }
        double sum[8];
        for (int lane = 0; lane < 8; ++lane) sum[lane] = acc0[lane] + acc1[lane];
        out_dots[i] = zbl::reduce8_pairwise_scalar(sum);
    }
}

// Fused multi-query GQA dot kernel for all active query heads in `0..n_q_per_kv-1`.
// When `active_mask == nullptr`, computes all `n_q_per_kv` heads into `out_dots[0..n_q_per_kv-1]`.
// When `active_mask != nullptr`, computes only heads where `active_mask[g] != 0` into `out_dots[g]`.
// Loads & converts `k_q16[0..127]` ONCE with exact 0.0 numeric difference vs `dot128_f32_q16_f64`.
inline void dot128_gqa_q16_f64(
    const float* q_group,
    int n_q_per_kv,
    const uint16_t* k_q16,
    ZipBackProfile profile,
    double* out_dots,
    const uint8_t* active_mask = nullptr
) noexcept {
    if (n_q_per_kv <= 0) return;

    if (active_mask == nullptr) {
#if SPHERELUT_KVCERT_HAS_AVX512
        const bool is_bf16 = (profile == ZipBackProfile::BF16);
#if defined(__F16C__) || defined(_MSC_VER)
        constexpr bool kHasFp16Avx512 = true;
#else
        constexpr bool kHasFp16Avx512 = false;
#endif
        if (is_bf16 || kHasFp16Avx512) {
            if (n_q_per_kv <= 8) {
                const float* q_ptrs[8];
                for (int g = 0; g < n_q_per_kv; ++g) {
                    q_ptrs[g] = q_group + static_cast<std::size_t>(g) * kCertHeadDim;
                }
                if (is_bf16) {
                    dot128_gqa_q16_f64_dispatch_reg<true>(q_ptrs, n_q_per_kv, k_q16, out_dots);
                } else if constexpr (kHasFp16Avx512) {
                    dot128_gqa_q16_f64_dispatch_reg<false>(q_ptrs, n_q_per_kv, k_q16, out_dots);
                }
                return;
            }
            alignas(64) double k_f64[kCertHeadDim];
            if (is_bf16) {
                for (int blk = 0; blk < 16; ++blk) {
                    _mm512_storeu_pd(k_f64 + blk * 8, load8_q16_to_f64_avx512<true>(k_q16 + blk * 8));
                }
            } else if constexpr (kHasFp16Avx512) {
                for (int blk = 0; blk < 16; ++blk) {
                    _mm512_storeu_pd(k_f64 + blk * 8, load8_q16_to_f64_avx512<false>(k_q16 + blk * 8));
                }
            }
            for (int base = 0; base < n_q_per_kv; base += 8) {
                const int tile = std::min(8, n_q_per_kv - base);
                const float* q_ptrs[8];
                for (int i = 0; i < tile; ++i) {
                    q_ptrs[i] = q_group + static_cast<std::size_t>(base + i) * kCertHeadDim;
                }
                dot128_gqa_f64buf_dispatch(q_ptrs, tile, k_f64, out_dots + base);
            }
            return;
        }
#endif
        for (int g = 0; g < n_q_per_kv; ++g) {
            out_dots[g] = dot128_f32_q16_f64(
                q_group + static_cast<std::size_t>(g) * kCertHeadDim, k_q16, profile
            );
        }
        return;
    }

    constexpr int kStackIdx = 32;
    int stack_idx[kStackIdx];
    double stack_out[kStackIdx];
    std::vector<int> heap_idx;
    std::vector<double> heap_out;
    int* idx_ptr = stack_idx;
    double* tmp_out = stack_out;
    if (n_q_per_kv > kStackIdx) {
        heap_idx.resize(static_cast<std::size_t>(n_q_per_kv));
        heap_out.resize(static_cast<std::size_t>(n_q_per_kv));
        idx_ptr = heap_idx.data();
        tmp_out = heap_out.data();
    }
    int n_active = 0;
    for (int g = 0; g < n_q_per_kv; ++g) {
        if (active_mask[g] != 0u) {
            idx_ptr[n_active++] = g;
        }
    }
    if (n_active == 0) return;
    dot128_gqa_q16_f64_indexed(q_group, idx_ptr, n_active, k_q16, profile, tmp_out);
    for (int i = 0; i < n_active; ++i) {
        out_dots[idx_ptr[i]] = tmp_out[i];
    }
}

// 64-byte cache-line-aligned pre-converted float64 query block (1024 B, exact multiple of 64 B -> 0 C4324).
struct alignas(64) QF64_128 {
    double v[kCertHeadDim]{};
};
static_assert(sizeof(QF64_128) == static_cast<std::size_t>(kCertHeadDim) * sizeof(double), "QF64_128 size mismatch");
static_assert(sizeof(QF64_128) % 64 == 0, "QF64_128 must be 64B-multiple");

inline void convert_f32_to_f64_128(const float* src, double* dst) noexcept {
#if SPHERELUT_KVCERT_HAS_AVX512
    for (int blk = 0; blk < 16; ++blk) {
        _mm512_store_pd(dst + blk * 8, _mm512_cvtps_pd(_mm256_loadu_ps(src + blk * 8)));
    }
#else
    for (int j = 0; j < kCertHeadDim; ++j) {
        dst[j] = static_cast<double>(src[j]);
    }
#endif
}

#if SPHERELUT_KVCERT_HAS_AVX512
template <bool IsBf16, int N>
inline void dot128_gqa_q16_f64_preq_reg_n(
    const QF64_128* q_f64,
    const uint16_t* k_q16,
    double* out_dots
) noexcept {
    static_assert(N >= 1 && N <= 8, "GQA preq dot register tile must be 1..8");
    __m512d acc0[N];
    __m512d acc1[N];
    for (int h = 0; h < N; ++h) {
        acc0[h] = _mm512_setzero_pd();
        acc1[h] = _mm512_setzero_pd();
    }
    for (int blk = 0; blk < 16; blk += 2) {
        const __m512d vk0 = load8_q16_to_f64_avx512<IsBf16>(k_q16 + blk * 8);
        const __m512d vk1 = load8_q16_to_f64_avx512<IsBf16>(k_q16 + (blk + 1) * 8);
        for (int h = 0; h < N; ++h) {
            const double* qh = q_f64[h].v;
            acc0[h] = _mm512_fmadd_pd(_mm512_load_pd(qh + blk * 8), vk0, acc0[h]);
            acc1[h] = _mm512_fmadd_pd(_mm512_load_pd(qh + (blk + 1) * 8), vk1, acc1[h]);
        }
    }
    for (int h = 0; h < N; ++h) {
        out_dots[h] = zbl::reduce8_pairwise_avx512(_mm512_add_pd(acc0[h], acc1[h]));
    }
}

template <int N>
inline void dot128_gqa_f64buf_preq_n(
    const QF64_128* q_f64,
    const double* k_f64,
    double* out_dots
) noexcept {
    static_assert(N >= 1 && N <= 8, "GQA preq buffer tile must be 1..8");
    __m512d acc0[N];
    __m512d acc1[N];
    for (int h = 0; h < N; ++h) {
        acc0[h] = _mm512_setzero_pd();
        acc1[h] = _mm512_setzero_pd();
    }
    for (int blk = 0; blk < 16; blk += 2) {
        const __m512d vk0 = _mm512_load_pd(k_f64 + blk * 8);
        const __m512d vk1 = _mm512_load_pd(k_f64 + (blk + 1) * 8);
        for (int h = 0; h < N; ++h) {
            const double* qh = q_f64[h].v;
            acc0[h] = _mm512_fmadd_pd(_mm512_load_pd(qh + blk * 8), vk0, acc0[h]);
            acc1[h] = _mm512_fmadd_pd(_mm512_load_pd(qh + (blk + 1) * 8), vk1, acc1[h]);
        }
    }
    for (int h = 0; h < N; ++h) {
        out_dots[h] = zbl::reduce8_pairwise_avx512(_mm512_add_pd(acc0[h], acc1[h]));
    }
}

template <bool IsBf16, int N>
inline void dot128_gqa_q16_f64_preq_ptrs_n(
    const double* const* q_ptrs,
    const uint16_t* k_q16,
    double* out_dots
) noexcept {
    static_assert(N >= 1 && N <= 8, "GQA preq ptrs tile must be 1..8");
    __m512d acc0[N];
    __m512d acc1[N];
    for (int h = 0; h < N; ++h) {
        acc0[h] = _mm512_setzero_pd();
        acc1[h] = _mm512_setzero_pd();
    }
    for (int blk = 0; blk < 16; blk += 2) {
        const __m512d vk0 = load8_q16_to_f64_avx512<IsBf16>(k_q16 + blk * 8);
        const __m512d vk1 = load8_q16_to_f64_avx512<IsBf16>(k_q16 + (blk + 1) * 8);
        for (int h = 0; h < N; ++h) {
            const double* qh = q_ptrs[h];
            acc0[h] = _mm512_fmadd_pd(_mm512_load_pd(qh + blk * 8), vk0, acc0[h]);
            acc1[h] = _mm512_fmadd_pd(_mm512_load_pd(qh + (blk + 1) * 8), vk1, acc1[h]);
        }
    }
    for (int h = 0; h < N; ++h) {
        out_dots[h] = zbl::reduce8_pairwise_avx512(_mm512_add_pd(acc0[h], acc1[h]));
    }
}

template <int N>
inline void dot128_gqa_f64buf_preq_ptrs_n(
    const double* const* q_ptrs,
    const double* k_f64,
    double* out_dots
) noexcept {
    static_assert(N >= 1 && N <= 8, "GQA preq ptrs buffer tile must be 1..8");
    __m512d acc0[N];
    __m512d acc1[N];
    for (int h = 0; h < N; ++h) {
        acc0[h] = _mm512_setzero_pd();
        acc1[h] = _mm512_setzero_pd();
    }
    for (int blk = 0; blk < 16; blk += 2) {
        const __m512d vk0 = _mm512_load_pd(k_f64 + blk * 8);
        const __m512d vk1 = _mm512_load_pd(k_f64 + (blk + 1) * 8);
        for (int h = 0; h < N; ++h) {
            const double* qh = q_ptrs[h];
            acc0[h] = _mm512_fmadd_pd(_mm512_load_pd(qh + blk * 8), vk0, acc0[h]);
            acc1[h] = _mm512_fmadd_pd(_mm512_load_pd(qh + (blk + 1) * 8), vk1, acc1[h]);
        }
    }
    for (int h = 0; h < N; ++h) {
        out_dots[h] = zbl::reduce8_pairwise_avx512(_mm512_add_pd(acc0[h], acc1[h]));
    }
}

template <bool IsBf16>
inline void dot128_gqa_q16_f64_preq_avx512(
    const QF64_128* q_f64,
    int n_active,
    const uint16_t* k_q16,
    double* out_dots
) noexcept {
    if (n_active <= 0) return;
    if (n_active <= 8) {
        switch (n_active) {
            case 1: dot128_gqa_q16_f64_preq_reg_n<IsBf16, 1>(q_f64, k_q16, out_dots); break;
            case 2: dot128_gqa_q16_f64_preq_reg_n<IsBf16, 2>(q_f64, k_q16, out_dots); break;
            case 3: dot128_gqa_q16_f64_preq_reg_n<IsBf16, 3>(q_f64, k_q16, out_dots); break;
            case 4: dot128_gqa_q16_f64_preq_reg_n<IsBf16, 4>(q_f64, k_q16, out_dots); break;
            case 5: dot128_gqa_q16_f64_preq_reg_n<IsBf16, 5>(q_f64, k_q16, out_dots); break;
            case 6: dot128_gqa_q16_f64_preq_reg_n<IsBf16, 6>(q_f64, k_q16, out_dots); break;
            case 7: dot128_gqa_q16_f64_preq_reg_n<IsBf16, 7>(q_f64, k_q16, out_dots); break;
            case 8: dot128_gqa_q16_f64_preq_reg_n<IsBf16, 8>(q_f64, k_q16, out_dots); break;
            default: break;
        }
        return;
    }
    alignas(64) double k_f64[kCertHeadDim];
    for (int blk = 0; blk < 16; ++blk) {
        _mm512_store_pd(k_f64 + blk * 8, load8_q16_to_f64_avx512<IsBf16>(k_q16 + blk * 8));
    }
    for (int base = 0; base < n_active; base += 8) {
        const int tile = std::min(8, n_active - base);
        switch (tile) {
            case 1: dot128_gqa_f64buf_preq_n<1>(q_f64 + base, k_f64, out_dots + base); break;
            case 2: dot128_gqa_f64buf_preq_n<2>(q_f64 + base, k_f64, out_dots + base); break;
            case 3: dot128_gqa_f64buf_preq_n<3>(q_f64 + base, k_f64, out_dots + base); break;
            case 4: dot128_gqa_f64buf_preq_n<4>(q_f64 + base, k_f64, out_dots + base); break;
            case 5: dot128_gqa_f64buf_preq_n<5>(q_f64 + base, k_f64, out_dots + base); break;
            case 6: dot128_gqa_f64buf_preq_n<6>(q_f64 + base, k_f64, out_dots + base); break;
            case 7: dot128_gqa_f64buf_preq_n<7>(q_f64 + base, k_f64, out_dots + base); break;
            case 8: dot128_gqa_f64buf_preq_n<8>(q_f64 + base, k_f64, out_dots + base); break;
            default: break;
        }
    }
}

template <bool IsBf16>
inline void dot128_gqa_q16_f64_preq_indexed_avx512(
    const QF64_128* q_f64,
    const int* active_idx,
    int n_active,
    const uint16_t* k_q16,
    double* out_dots
) noexcept {
    if (n_active <= 0) return;
    if (n_active <= 8) {
        const double* q_ptrs[8];
        for (int i = 0; i < n_active; ++i) q_ptrs[i] = q_f64[active_idx[i]].v;
        switch (n_active) {
            case 1: dot128_gqa_q16_f64_preq_ptrs_n<IsBf16, 1>(q_ptrs, k_q16, out_dots); break;
            case 2: dot128_gqa_q16_f64_preq_ptrs_n<IsBf16, 2>(q_ptrs, k_q16, out_dots); break;
            case 3: dot128_gqa_q16_f64_preq_ptrs_n<IsBf16, 3>(q_ptrs, k_q16, out_dots); break;
            case 4: dot128_gqa_q16_f64_preq_ptrs_n<IsBf16, 4>(q_ptrs, k_q16, out_dots); break;
            case 5: dot128_gqa_q16_f64_preq_ptrs_n<IsBf16, 5>(q_ptrs, k_q16, out_dots); break;
            case 6: dot128_gqa_q16_f64_preq_ptrs_n<IsBf16, 6>(q_ptrs, k_q16, out_dots); break;
            case 7: dot128_gqa_q16_f64_preq_ptrs_n<IsBf16, 7>(q_ptrs, k_q16, out_dots); break;
            case 8: dot128_gqa_q16_f64_preq_ptrs_n<IsBf16, 8>(q_ptrs, k_q16, out_dots); break;
            default: break;
        }
        return;
    }
    alignas(64) double k_f64[kCertHeadDim];
    for (int blk = 0; blk < 16; ++blk) {
        _mm512_store_pd(k_f64 + blk * 8, load8_q16_to_f64_avx512<IsBf16>(k_q16 + blk * 8));
    }
    for (int base = 0; base < n_active; base += 8) {
        const int tile = std::min(8, n_active - base);
        const double* q_ptrs[8];
        for (int i = 0; i < tile; ++i) q_ptrs[i] = q_f64[active_idx[base + i]].v;
        switch (tile) {
            case 1: dot128_gqa_f64buf_preq_ptrs_n<1>(q_ptrs, k_f64, out_dots + base); break;
            case 2: dot128_gqa_f64buf_preq_ptrs_n<2>(q_ptrs, k_f64, out_dots + base); break;
            case 3: dot128_gqa_f64buf_preq_ptrs_n<3>(q_ptrs, k_f64, out_dots + base); break;
            case 4: dot128_gqa_f64buf_preq_ptrs_n<4>(q_ptrs, k_f64, out_dots + base); break;
            case 5: dot128_gqa_f64buf_preq_ptrs_n<5>(q_ptrs, k_f64, out_dots + base); break;
            case 6: dot128_gqa_f64buf_preq_ptrs_n<6>(q_ptrs, k_f64, out_dots + base); break;
            case 7: dot128_gqa_f64buf_preq_ptrs_n<7>(q_ptrs, k_f64, out_dots + base); break;
            case 8: dot128_gqa_f64buf_preq_ptrs_n<8>(q_ptrs, k_f64, out_dots + base); break;
            default: break;
        }
    }
}
#endif

// Fused multi-query GQA dot using pre-converted 64B-aligned `q_f64[0..n_active-1]`
// (zero per-key f32->f64 query conversions; exact 0.0 diff vs `dot128_gqa_q16_f64_indexed`).
inline void dot128_gqa_q16_f64_preq(
    const QF64_128* q_f64,
    int n_active,
    const uint16_t* k_q16,
    ZipBackProfile profile,
    double* out_dots
) noexcept {
    if (n_active <= 0) return;
#if SPHERELUT_KVCERT_HAS_AVX512
    if (profile == ZipBackProfile::BF16) {
        dot128_gqa_q16_f64_preq_avx512<true>(q_f64, n_active, k_q16, out_dots);
        return;
    }
#if defined(__F16C__) || defined(_MSC_VER)
    dot128_gqa_q16_f64_preq_avx512<false>(q_f64, n_active, k_q16, out_dots);
    return;
#endif
#endif
    double k_f64[kCertHeadDim];
    if (profile == ZipBackProfile::BF16) {
        for (int j = 0; j < kCertHeadDim; ++j) k_f64[j] = static_cast<double>(zbl::bf16_to_float(k_q16[j]));
    } else {
        for (int j = 0; j < kCertHeadDim; ++j) k_f64[j] = static_cast<double>(zbl::fp16_to_float_scalar(k_q16[j]));
    }
    for (int i = 0; i < n_active; ++i) {
        const double* qh = q_f64[i].v;
        double acc0[8]{};
        double acc1[8]{};
        for (int blk = 0; blk < 16; blk += 2) {
            for (int lane = 0; lane < 8; ++lane) {
                acc0[lane] = std::fma(qh[blk * 8 + lane], k_f64[blk * 8 + lane], acc0[lane]);
                acc1[lane] = std::fma(qh[(blk + 1) * 8 + lane], k_f64[(blk + 1) * 8 + lane], acc1[lane]);
            }
        }
        double sum[8];
        for (int lane = 0; lane < 8; ++lane) sum[lane] = acc0[lane] + acc1[lane];
        out_dots[i] = zbl::reduce8_pairwise_scalar(sum);
    }
}

// Indexed variant of `dot128_gqa_q16_f64_preq` (dots `q_f64[active_idx[0..n_active-1]]` against `k_q16`).
inline void dot128_gqa_q16_f64_preq_indexed(
    const QF64_128* q_f64,
    const int* active_idx,
    int n_active,
    const uint16_t* k_q16,
    ZipBackProfile profile,
    double* out_dots
) noexcept {
    if (n_active <= 0) return;
#if SPHERELUT_KVCERT_HAS_AVX512
    if (profile == ZipBackProfile::BF16) {
        dot128_gqa_q16_f64_preq_indexed_avx512<true>(q_f64, active_idx, n_active, k_q16, out_dots);
        return;
    }
#if defined(__F16C__) || defined(_MSC_VER)
    dot128_gqa_q16_f64_preq_indexed_avx512<false>(q_f64, active_idx, n_active, k_q16, out_dots);
    return;
#endif
#endif
    double k_f64[kCertHeadDim];
    if (profile == ZipBackProfile::BF16) {
        for (int j = 0; j < kCertHeadDim; ++j) k_f64[j] = static_cast<double>(zbl::bf16_to_float(k_q16[j]));
    } else {
        for (int j = 0; j < kCertHeadDim; ++j) k_f64[j] = static_cast<double>(zbl::fp16_to_float_scalar(k_q16[j]));
    }
    for (int i = 0; i < n_active; ++i) {
        const double* qh = q_f64[active_idx[i]].v;
        double acc0[8]{};
        double acc1[8]{};
        for (int blk = 0; blk < 16; blk += 2) {
            for (int lane = 0; lane < 8; ++lane) {
                acc0[lane] = std::fma(qh[blk * 8 + lane], k_f64[blk * 8 + lane], acc0[lane]);
                acc1[lane] = std::fma(qh[(blk + 1) * 8 + lane], k_f64[(blk + 1) * 8 + lane], acc1[lane]);
            }
        }
        double sum[8];
        for (int lane = 0; lane < 8; ++lane) sum[lane] = acc0[lane] + acc1[lane];
        out_dots[i] = zbl::reduce8_pairwise_scalar(sum);
    }
}

#if SPHERELUT_KVCERT_HAS_AVX512
// Range-reduced Cody-Waite + Estrin degree-6 minimax exp(x) on [-ln(2)/2, ln(2)/2]
// with hardware VSCALEFPS scaling (subnormal-safe) and exact clamping:
//   x <= -88.722839f -> 0.0f
//   x >= +88.722839f -> +inf
//   NaN              -> NaN
// Max error vs std::exp across (-88.722839f, 88.722839f): <= 1 ULP (< 2 ULP).
inline __m512 exp_f32x16_avx512(__m512 x) noexcept {
    const __m512 v_lo = _mm512_set1_ps(-88.722839f);
    const __m512 v_hi = _mm512_set1_ps(88.722839f);
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_inf = _mm512_set1_ps(std::numeric_limits<float>::infinity());

    // Ordered quiet comparisons: NaN lanes yield 0 in both masks and propagate cleanly.
    const __mmask16 m_under = _mm512_cmp_ps_mask(x, v_lo, _CMP_LE_OQ);
    const __mmask16 m_over = _mm512_cmp_ps_mask(x, v_hi, _CMP_GE_OQ);
    const __m512 xc = _mm512_mask_mov_ps(x, static_cast<__mmask16>(m_under | m_over), v_zero);

    const __m512 v_log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 v_ln2_hi = _mm512_set1_ps(0.693147182464599609375f);
    const __m512 v_ln2_lo = _mm512_set1_ps(-1.90465429995776804525e-9f);

    const __m512 n_f = _mm512_roundscale_ps(
        _mm512_mul_ps(xc, v_log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC
    );
    __m512 r = _mm512_fnmadd_ps(n_f, v_ln2_hi, xc);
    r = _mm512_fnmadd_ps(n_f, v_ln2_lo, r);

    const __m512 r2 = _mm512_mul_ps(r, r);
    const __m512 c2 = _mm512_set1_ps(0.5f);
    const __m512 c3 = _mm512_set1_ps(0.16666534543f);
    const __m512 c4 = _mm512_set1_ps(0.041667237878f);
    const __m512 c5 = _mm512_set1_ps(0.0083674760535f);
    const __m512 c6 = _mm512_set1_ps(0.0013863793574f);

    const __m512 p23 = _mm512_fmadd_ps(c3, r, c2);
    const __m512 p45 = _mm512_fmadd_ps(c5, r, c4);
    const __m512 p46 = _mm512_fmadd_ps(c6, r2, p45);
    const __m512 q = _mm512_fmadd_ps(p46, r2, p23);
    const __m512 poly = _mm512_fmadd_ps(r, _mm512_fmadd_ps(q, r, v_one), v_one);

    __m512 res = _mm512_scalef_ps(poly, n_f);
    res = _mm512_mask_mov_ps(res, m_under, v_zero);
    res = _mm512_mask_mov_ps(res, m_over, v_inf);
    return res;
}
#endif

// Portable scalar companion for `exp_f32x16_avx512` (exact clamping contract).
inline float exp_f32_clamped_scalar(float x) noexcept {
    if (std::isnan(x)) return x;
    if (x <= -88.722839f) return 0.0f;
    if (x >= 88.722839f) return std::numeric_limits<float>::infinity();
    return std::exp(x);
}

// Register-tiled blocked V accumulation for one head over up to 8 active V rows:
//   acc[0..127] = alpha * acc[0..127] + sum_{k=0}^{n_v-1} w[k] * v_blk[k][0..127]
// Loads & stores `acc[0..127]` ONCE per block (in 8 ZMM registers on AVX-512), skipping exact w == 0.0f!
inline void blocked_softmax_accum_v_128(
    float alpha,
    const float* w_row,
    const int* active_b,
    int n_active_v,
    const float (*v_blk)[kCertHeadDim],
    float* acc
) noexcept {
#if SPHERELUT_KVCERT_HAS_AVX512
    __m512 a0, a1, a2, a3, a4, a5, a6, a7;
    if (alpha == 0.0f) {
        a0 = _mm512_setzero_ps();
        a1 = _mm512_setzero_ps();
        a2 = _mm512_setzero_ps();
        a3 = _mm512_setzero_ps();
        a4 = _mm512_setzero_ps();
        a5 = _mm512_setzero_ps();
        a6 = _mm512_setzero_ps();
        a7 = _mm512_setzero_ps();
    } else if (alpha == 1.0f) {
        a0 = _mm512_load_ps(acc + 0);
        a1 = _mm512_load_ps(acc + 16);
        a2 = _mm512_load_ps(acc + 32);
        a3 = _mm512_load_ps(acc + 48);
        a4 = _mm512_load_ps(acc + 64);
        a5 = _mm512_load_ps(acc + 80);
        a6 = _mm512_load_ps(acc + 96);
        a7 = _mm512_load_ps(acc + 112);
    } else {
        const __m512 va = _mm512_set1_ps(alpha);
        a0 = _mm512_mul_ps(va, _mm512_load_ps(acc + 0));
        a1 = _mm512_mul_ps(va, _mm512_load_ps(acc + 16));
        a2 = _mm512_mul_ps(va, _mm512_load_ps(acc + 32));
        a3 = _mm512_mul_ps(va, _mm512_load_ps(acc + 48));
        a4 = _mm512_mul_ps(va, _mm512_load_ps(acc + 64));
        a5 = _mm512_mul_ps(va, _mm512_load_ps(acc + 80));
        a6 = _mm512_mul_ps(va, _mm512_load_ps(acc + 96));
        a7 = _mm512_mul_ps(va, _mm512_load_ps(acc + 112));
    }
    for (int k = 0; k < n_active_v; ++k) {
        const float wk = w_row[active_b[k]];
        if (wk > 0.0f) {
            const __m512 vw = _mm512_set1_ps(wk);
            const float* vk = v_blk[k];
            a0 = _mm512_fmadd_ps(vw, _mm512_load_ps(vk + 0), a0);
            a1 = _mm512_fmadd_ps(vw, _mm512_load_ps(vk + 16), a1);
            a2 = _mm512_fmadd_ps(vw, _mm512_load_ps(vk + 32), a2);
            a3 = _mm512_fmadd_ps(vw, _mm512_load_ps(vk + 48), a3);
            a4 = _mm512_fmadd_ps(vw, _mm512_load_ps(vk + 64), a4);
            a5 = _mm512_fmadd_ps(vw, _mm512_load_ps(vk + 80), a5);
            a6 = _mm512_fmadd_ps(vw, _mm512_load_ps(vk + 96), a6);
            a7 = _mm512_fmadd_ps(vw, _mm512_load_ps(vk + 112), a7);
        }
    }
    _mm512_store_ps(acc + 0, a0);
    _mm512_store_ps(acc + 16, a1);
    _mm512_store_ps(acc + 32, a2);
    _mm512_store_ps(acc + 48, a3);
    _mm512_store_ps(acc + 64, a4);
    _mm512_store_ps(acc + 80, a5);
    _mm512_store_ps(acc + 96, a6);
    _mm512_store_ps(acc + 112, a7);
#else
    if (alpha == 0.0f) {
        std::memset(acc, 0, static_cast<std::size_t>(kCertHeadDim) * sizeof(float));
    } else if (alpha != 1.0f) {
        for (int j = 0; j < kCertHeadDim; ++j) acc[j] *= alpha;
    }
    for (int k = 0; k < n_active_v; ++k) {
        const float wk = w_row[active_b[k]];
        if (wk > 0.0f) {
            const float* vk = v_blk[k];
            for (int j = 0; j < kCertHeadDim; ++j) acc[j] += wk * vk[j];
        }
    }
#endif
}

inline void store_f32_to_fp16_128(const float* src, uint16_t* dst) noexcept {
#if SPHERELUT_KVCERT_HAS_AVX512 && (defined(__F16C__) || defined(_MSC_VER))
    for (int i = 0; i < kCertHeadDim; i += 16) {
        const __m512 v = _mm512_loadu_ps(src + i);
        const __m256i h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), h);
    }
#else
    for (int i = 0; i < kCertHeadDim; ++i) {
        dst[i] = zbl::float_to_fp16_rne(src[i]);
    }
#endif
}

inline void load_fp16_to_f32_128(const uint16_t* v_fp16, float* dst_f32) noexcept {
#if SPHERELUT_KVCERT_HAS_AVX512 && (defined(__F16C__) || defined(_MSC_VER))
    for (int i = 0; i < kCertHeadDim; i += 16) {
        const __m512 vv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v_fp16 + i)));
        _mm512_storeu_ps(dst_f32 + i, vv);
    }
#else
    for (int i = 0; i < kCertHeadDim; ++i) {
        dst_f32[i] = zbl::fp16_to_float_scalar(v_fp16[i]);
    }
#endif
}

// 64-byte cache-line-aligned 128-float accumulator block (exact multiple of 64 B -> 0 C4324 warnings).
struct alignas(64) Acc128 {
    float v[kCertHeadDim]{};
};
static_assert(sizeof(Acc128) == static_cast<std::size_t>(kCertHeadDim) * sizeof(float), "Acc128 size mismatch");
static_assert(sizeof(Acc128) % 64 == 0, "Acc128 must be 64B-multiple");

// Single-pass online softmax update: acc[0..127] = alpha * acc[0..127] + w * v_f32[0..127]
inline void online_softmax_axpby_128(float alpha, float w, const float* v_f32, float* acc) noexcept {
#if SPHERELUT_KVCERT_HAS_AVX512
    const __m512 vw = _mm512_set1_ps(w);
    if (alpha == 1.0f) {
        for (int i = 0; i < kCertHeadDim; i += 16) {
            const __m512 vo = _mm512_loadu_ps(acc + i);
            const __m512 vv = _mm512_loadu_ps(v_f32 + i);
            _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(vw, vv, vo));
        }
    } else if (alpha == 0.0f) {
        for (int i = 0; i < kCertHeadDim; i += 16) {
            const __m512 vv = _mm512_loadu_ps(v_f32 + i);
            _mm512_storeu_ps(acc + i, _mm512_mul_ps(vw, vv));
        }
    } else {
        const __m512 va = _mm512_set1_ps(alpha);
        for (int i = 0; i < kCertHeadDim; i += 16) {
            const __m512 vo = _mm512_loadu_ps(acc + i);
            const __m512 vv = _mm512_loadu_ps(v_f32 + i);
            _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(vw, vv, _mm512_mul_ps(va, vo)));
        }
    }
#else
    if (alpha == 1.0f) {
        for (int i = 0; i < kCertHeadDim; ++i) acc[i] += w * v_f32[i];
    } else if (alpha == 0.0f) {
        for (int i = 0; i < kCertHeadDim; ++i) acc[i] = w * v_f32[i];
    } else {
        for (int i = 0; i < kCertHeadDim; ++i) acc[i] = alpha * acc[i] + w * v_f32[i];
    }
#endif
}

inline void scale_store_128(float inv_l, const float* acc, float* dst) noexcept {
#if SPHERELUT_KVCERT_HAS_AVX512
    const __m512 vs = _mm512_set1_ps(inv_l);
    for (int i = 0; i < kCertHeadDim; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_loadu_ps(acc + i), vs));
    }
#else
    for (int i = 0; i < kCertHeadDim; ++i) {
        dst[i] = acc[i] * inv_l;
    }
#endif
}

inline void init_default_dense_basis(zbl::KeyWiBasis24& basis) noexcept {
    double D_row[kCertHeadDim * zbl::kDirs24]{};
    for (int i = 0; i < zbl::kDirs24; ++i) {
        D_row[static_cast<std::size_t>(i) * zbl::kDirs24 + static_cast<std::size_t>(i)] = 1.0;
    }
    zbl::init_basis24_from_row_major(basis, D_row);
}

inline void init_default_lithe_basis(zbl::LitheFastBasis24& basis) noexcept {
    static constexpr uint8_t kDefaultPairs[zbl::kPairs12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    zbl::init_lithe_fast_basis24(basis, kDefaultPairs, 0ULL, 0ULL);
}

}  // namespace detail

// ---------------------------------------------------------------------------
// 3-Zone T7c Certified KV Layer Cache (`CertifiedKvLayerCache`)
// ---------------------------------------------------------------------------

class CertifiedKvLayerCache {
public:
    CertifiedKvLayerCache() = default;

    explicit CertifiedKvLayerCache(const CertifiedKvCacheConfig& cfg) {
        init(cfg);
    }

    void init(const CertifiedKvCacheConfig& cfg) {
        cfg_ = cfg;
        if (cfg_.head_dim != kCertHeadDim) {
            cfg_.head_dim = kCertHeadDim;
        }
        if (cfg_.num_kv_heads < 1) cfg_.num_kv_heads = 1;
        if (cfg_.max_ctx < 1) cfg_.max_ctx = 1;
        if (cfg_.sink_tokens < 0) cfg_.sink_tokens = 0;
        if (cfg_.sink_tokens > cfg_.max_ctx) cfg_.sink_tokens = cfg_.max_ctx;
        if (cfg_.recency_tail < 0) cfg_.recency_tail = 0;
        if (cfg_.k_approx_bytes < 1) cfg_.k_approx_bytes = kDefaultEzLattice2KBytes;

        tail_ring_size_ = detail::next_pow2_ring(cfg_.recency_tail);
        tail_ring_mask_ = (tail_ring_size_ > 0) ? (tail_ring_size_ - 1) : 0;

        const std::size_t h_cnt = static_cast<std::size_t>(cfg_.num_kv_heads);
        const std::size_t max_c = static_cast<std::size_t>(cfg_.max_ctx);
        const std::size_t h_ctx = h_cnt * max_c;

        // Zone 1: exact FP16/BF16 sinks
        k_sink_q16_.assign(h_cnt * static_cast<std::size_t>(cfg_.sink_tokens) * kCertHeadDim, 0u);

        // Zone 3: exact FP16/BF16 recency tail ring buffer + slot position map
        k_tail_ring_q16_.assign(h_cnt * static_cast<std::size_t>(tail_ring_size_) * kCertHeadDim, 0u);
        tail_slot_pos_.assign(h_cnt * static_cast<std::size_t>(tail_ring_size_), -1);

        // Zone 2: quantized EZ-Lattice approx keys, 17 B KeyWiMeta24 certificates, & ZipBack fallback frames
        k_hat_q16_.assign(h_ctx * kCertHeadDim, 0u);
        metas_.assign(h_ctx, zbl::KeyWiMeta24{});
        for (std::size_t i = 0; i < h_ctx; ++i) {
            zbl::set_meta24_fail_closed(metas_[i]);
        }
        zipback_frames_.assign(h_ctx * zbl::kZipBackMaxFrameBytes, 0u);
        zipback_frame_lens_.assign(h_ctx, 0u);
        key_valid_.assign(h_ctx, 0u);

        // Exact FP16 V cache
        v_cache_fp16_.assign(h_ctx * kCertHeadDim, 0u);

        // Per-KV-head basis: dense `KeyWiBasis24` OR zero-basis `LitheFastBasis24` (`0 B` dense basis!)
        dense_bases_.clear();
        lithe_bases_.clear();
        if (cfg_.use_lithe_zero_basis) {
            lithe_bases_.resize(h_cnt);
            for (std::size_t kh = 0; kh < h_cnt; ++kh) {
                detail::init_default_lithe_basis(lithe_bases_[kh]);
            }
        } else {
            dense_bases_.resize(h_cnt);
            for (std::size_t kh = 0; kh < h_cnt; ++kh) {
                detail::init_default_dense_basis(dense_bases_[kh]);
            }
        }
    }

    void reset() noexcept {
        std::fill(tail_slot_pos_.begin(), tail_slot_pos_.end(), -1);
        std::fill(zipback_frame_lens_.begin(), zipback_frame_lens_.end(), static_cast<uint16_t>(0u));
        std::fill(key_valid_.begin(), key_valid_.end(), static_cast<uint8_t>(0u));
        for (auto& m : metas_) {
            zbl::set_meta24_fail_closed(m);
        }
        for (auto& b : dense_bases_) {
            b.gamma_d_guard = 1e-14f;
        }
        for (auto& b : lithe_bases_) {
            b.gamma_d_guard = 1e-14f;
        }
    }

    const CertifiedKvCacheConfig& config() const noexcept { return cfg_; }

    std::size_t dense_basis_bytes() const noexcept {
        return cfg_.use_lithe_zero_basis ? 0u : (dense_bases_.size() * sizeof(zbl::KeyWiBasis24));
    }

    std::size_t allocated_bytes() const noexcept {
        return k_sink_q16_.size() * sizeof(uint16_t)
             + k_tail_ring_q16_.size() * sizeof(uint16_t)
             + tail_slot_pos_.size() * sizeof(int32_t)
             + k_hat_q16_.size() * sizeof(uint16_t)
             + metas_.size() * sizeof(zbl::KeyWiMeta24)
             + zipback_frames_.size() * sizeof(uint8_t)
             + zipback_frame_lens_.size() * sizeof(uint16_t)
             + key_valid_.size() * sizeof(uint8_t)
             + v_cache_fp16_.size() * sizeof(uint16_t)
             + dense_basis_bytes()
             + lithe_bases_.size() * sizeof(zbl::LitheFastBasis24);
    }

    bool set_basis_dense(int kv_head, const double* D_row_major) noexcept {
        if (cfg_.use_lithe_zero_basis || kv_head < 0 || kv_head >= cfg_.num_kv_heads || D_row_major == nullptr) {
            return false;
        }
        zbl::init_basis24_from_row_major(dense_bases_[static_cast<std::size_t>(kv_head)], D_row_major);
        return true;
    }

    bool set_basis_dense(int kv_head, const float* D_row_major) noexcept {
        if (cfg_.use_lithe_zero_basis || kv_head < 0 || kv_head >= cfg_.num_kv_heads || D_row_major == nullptr) {
            return false;
        }
        zbl::init_basis24_from_row_major(dense_bases_[static_cast<std::size_t>(kv_head)], D_row_major);
        return true;
    }

    bool set_basis_lithe(
        int kv_head,
        const uint8_t pair_idx[zbl::kPairs12],
        uint64_t sign_in_mask = 0ULL,
        uint64_t sign_out_mask = 0ULL
    ) noexcept {
        if (!cfg_.use_lithe_zero_basis || kv_head < 0 || kv_head >= cfg_.num_kv_heads || pair_idx == nullptr) {
            return false;
        }
        zbl::init_lithe_fast_basis24(
            lithe_bases_[static_cast<std::size_t>(kv_head)], pair_idx, sign_in_mask, sign_out_mask
        );
        return true;
    }

    // Encode & append one KV slot (`pos` in [0 .. max_ctx - 1]):
    //   - Writes exact FP16 V
    //   - Zone 1 (`pos < sink_tokens`): stores exact FP16/BF16 sink key
    //   - Zone 2 & 3 (`pos >= sink_tokens`): stores exact FP16/BF16 recency ring entry,
    //     packs 17 B `KeyWiMeta24` certificate against exact quantized `k_q16`, and encodes
    //     lossless CRC32-framed `ZipBack` fallback packet conditioned on `k_hat_q16`.
    //   - Fails closed on ANY NaN / Inf / FP16-overflow without poisoning `basis.gamma_d_guard`
    //     or sibling keys.
    bool append_kv(
        int kv_head,
        int pos,
        const float* k_fp32,
        const float* k_hat_fp32,
        const float* v_fp32
    ) noexcept {
        if (kv_head < 0 || kv_head >= cfg_.num_kv_heads || pos < 0 || pos >= cfg_.max_ctx) {
            return false;
        }
        if (k_fp32 == nullptr || v_fp32 == nullptr) {
            return false;
        }

        const std::size_t slot = slot_index(kv_head, pos);
        const std::size_t vec_off = slot * kCertHeadDim;

        // Always store FP16 V (zeroing non-finite lanes? Keep exact IEEE-754 V; masked keys skip axpy!)
        detail::store_f32_to_fp16_128(v_fp32, v_cache_fp16_.data() + vec_off);

        // Convert k_fp32 -> exact target q16 (FP16 or BF16) and validate finiteness after rounding!
        uint16_t k_q16[kCertHeadDim];
        double k_true_f64[kCertHeadDim];
        bool k_ok = true;
        for (int j = 0; j < kCertHeadDim; ++j) {
            if (!std::isfinite(k_fp32[j])) {
                k_ok = false;
                k_q16[j] = zbl::kFp16PosInf;
                k_true_f64[j] = std::numeric_limits<double>::quiet_NaN();
            } else {
                const uint16_t u = detail::encode_q16(k_fp32[j], cfg_.zipback_profile);
                k_q16[j] = u;
                if (!detail::is_q16_finite(u, cfg_.zipback_profile)) {
                    k_ok = false;
                    k_true_f64[j] = std::numeric_limits<double>::quiet_NaN();
                } else {
                    k_true_f64[j] = static_cast<double>(detail::decode_q16(u, cfg_.zipback_profile));
                }
            }
        }

        if (!k_ok) {
            // Fail-closed ingestion: mark key invalid, set 0x7C00u meta sentinel, invalidate ZipBack frame,
            // and NEVER poison basis.gamma_d_guard or sibling keys!
            key_valid_[slot] = 0u;
            zbl::set_meta24_fail_closed(metas_[slot]);
            zipback_frame_lens_[slot] = 0u;
            std::memset(k_hat_q16_.data() + vec_off, 0, kFp16KeyBytes);
            if (pos < cfg_.sink_tokens) {
                const std::size_t soff =
                    (static_cast<std::size_t>(kv_head) * static_cast<std::size_t>(cfg_.sink_tokens) +
                     static_cast<std::size_t>(pos)) * kCertHeadDim;
                std::memcpy(k_sink_q16_.data() + soff, k_q16, kFp16KeyBytes);
            } else if (tail_ring_size_ > 0) {
                const int rslot = pos & tail_ring_mask_;
                const std::size_t ridx =
                    static_cast<std::size_t>(kv_head) * static_cast<std::size_t>(tail_ring_size_) +
                    static_cast<std::size_t>(rslot);
                tail_slot_pos_[ridx] = -1;
            }
            return false;
        }

        // Zone 1 (Sink): exact FP16/BF16 storage
        if (pos < cfg_.sink_tokens) {
            const std::size_t soff =
                (static_cast<std::size_t>(kv_head) * static_cast<std::size_t>(cfg_.sink_tokens) +
                 static_cast<std::size_t>(pos)) * kCertHeadDim;
            std::memcpy(k_sink_q16_.data() + soff, k_q16, kFp16KeyBytes);
            key_valid_[slot] = 1u;
            return true;
        }

        // Zone 3 (Recency tail ring): exact FP16/BF16 storage
        if (tail_ring_size_ > 0) {
            const int rslot = pos & tail_ring_mask_;
            const std::size_t ridx =
                static_cast<std::size_t>(kv_head) * static_cast<std::size_t>(tail_ring_size_) +
                static_cast<std::size_t>(rslot);
            std::memcpy(k_tail_ring_q16_.data() + ridx * kCertHeadDim, k_q16, kFp16KeyBytes);
            tail_slot_pos_[ridx] = pos;
        }

        // Zone 2 (Certified body): validate k_hat_fp32; if null/non-finite, zero k_hat and fail-close meta
        // while still encoding exact lossless ZipBack recovery frame!
        uint16_t k_hat_q16[kCertHeadDim]{};
        double k_hat_f64[kCertHeadDim]{};
        bool k_hat_ok = (k_hat_fp32 != nullptr);
        if (k_hat_ok) {
            for (int j = 0; j < kCertHeadDim; ++j) {
                if (!std::isfinite(k_hat_fp32[j])) {
                    k_hat_ok = false;
                    break;
                }
                const uint16_t u = detail::encode_q16(k_hat_fp32[j], cfg_.zipback_profile);
                if (!detail::is_q16_finite(u, cfg_.zipback_profile)) {
                    k_hat_ok = false;
                    break;
                }
                k_hat_q16[j] = u;
                k_hat_f64[j] = static_cast<double>(detail::decode_q16(u, cfg_.zipback_profile));
            }
        }
        if (!k_hat_ok) {
            std::memset(k_hat_q16, 0, sizeof(k_hat_q16));
            std::memset(k_hat_f64, 0, sizeof(k_hat_f64));
        }

        std::memcpy(k_hat_q16_.data() + vec_off, k_hat_q16, kFp16KeyBytes);

        // Pack 17 B KeyWiMeta24 certificate (updating gamma_d_guard ONLY on finite keys!)
        if (!k_hat_ok) {
            zbl::set_meta24_fail_closed(metas_[slot]);
        } else if (cfg_.use_lithe_zero_basis) {
            float gd = 0.0f;
            auto& basis = lithe_bases_[static_cast<std::size_t>(kv_head)];
            zbl::pack_key_meta24_lithe(basis, k_true_f64, k_hat_f64, metas_[slot], &gd);
            if (std::isfinite(gd) && gd > basis.gamma_d_guard) {
                basis.gamma_d_guard = gd;
            }
        } else {
            float gd = 0.0f;
            auto& basis = dense_bases_[static_cast<std::size_t>(kv_head)];
            zbl::pack_key_meta24(basis, k_true_f64, k_hat_f64, metas_[slot], &gd);
            if (std::isfinite(gd) && gd > basis.gamma_d_guard) {
                basis.gamma_d_guard = gd;
            }
        }

        // Encode lossless CRC32-framed ZipBack fallback frame conditioned on `k_hat_q16`
        uint8_t* frame_dst = zipback_frames_.data() + slot * zbl::kZipBackMaxFrameBytes;
        std::size_t frame_len = 0u;
        const bool zb_ok = zbl::zipback_encode_fp16(
            k_q16, k_hat_q16, frame_dst, zbl::kZipBackMaxFrameBytes, frame_len
        );
        if (!zb_ok || frame_len == 0u || frame_len > zbl::kZipBackMaxFrameBytes) {
            zbl::set_meta24_fail_closed(metas_[slot]);
            zipback_frame_lens_[slot] = 0u;
            key_valid_[slot] = 0u;
            return false;
        }
        zipback_frame_lens_[slot] = static_cast<uint16_t>(frame_len);
        key_valid_[slot] = 1u;
        return k_hat_ok;
    }

    // Copy an already-encoded KV slot across any zone combination (used by `seed_kv_for_bench` on CPU!).
    // Preserves recency-ring freshness even after `src_pos` has been evicted from the ring, and handles
    // cross-zone copies (`sink -> body`, `body -> sink`) without ever leaving half-populated slots.
    void copy_slot(int kv_head, int src_pos, int dst_pos) noexcept {
        if (kv_head < 0 || kv_head >= cfg_.num_kv_heads ||
            src_pos < 0 || src_pos >= cfg_.max_ctx ||
            dst_pos < 0 || dst_pos >= cfg_.max_ctx ||
            src_pos == dst_pos) {
            return;
        }
        const std::size_t kh_u = static_cast<std::size_t>(kv_head);
        const std::size_t s_slot = slot_index(kv_head, src_pos);
        const std::size_t d_slot = slot_index(kv_head, dst_pos);
        const bool src_in_sink = (src_pos < cfg_.sink_tokens);
        const bool dst_in_sink = (dst_pos < cfg_.sink_tokens);

        // Case 1: sink -> sink
        if (src_in_sink && dst_in_sink) {
            std::memcpy(
                v_cache_fp16_.data() + d_slot * kCertHeadDim,
                v_cache_fp16_.data() + s_slot * kCertHeadDim,
                kFp16KeyBytes
            );
            key_valid_[d_slot] = key_valid_[s_slot];
            const std::size_t s_off =
                (kh_u * static_cast<std::size_t>(cfg_.sink_tokens) + static_cast<std::size_t>(src_pos)) * kCertHeadDim;
            const std::size_t d_off =
                (kh_u * static_cast<std::size_t>(cfg_.sink_tokens) + static_cast<std::size_t>(dst_pos)) * kCertHeadDim;
            std::memcpy(k_sink_q16_.data() + d_off, k_sink_q16_.data() + s_off, kFp16KeyBytes);
            return;
        }

        // Case 2: body -> body (preserve recency ring even after src_pos was evicted from the ring!)
        if (!src_in_sink && !dst_in_sink) {
            std::memcpy(
                v_cache_fp16_.data() + d_slot * kCertHeadDim,
                v_cache_fp16_.data() + s_slot * kCertHeadDim,
                kFp16KeyBytes
            );
            key_valid_[d_slot] = key_valid_[s_slot];
            std::memcpy(
                k_hat_q16_.data() + d_slot * kCertHeadDim,
                k_hat_q16_.data() + s_slot * kCertHeadDim,
                kFp16KeyBytes
            );
            metas_[d_slot] = metas_[s_slot];
            zipback_frame_lens_[d_slot] = zipback_frame_lens_[s_slot];
            if (zipback_frame_lens_[s_slot] > 0u) {
                std::memcpy(
                    zipback_frames_.data() + d_slot * zbl::kZipBackMaxFrameBytes,
                    zipback_frames_.data() + s_slot * zbl::kZipBackMaxFrameBytes,
                    zipback_frame_lens_[s_slot]
                );
            }
            if (tail_ring_size_ > 0) {
                const int s_rslot = src_pos & tail_ring_mask_;
                const int d_rslot = dst_pos & tail_ring_mask_;
                const std::size_t s_ridx = kh_u * static_cast<std::size_t>(tail_ring_size_) + static_cast<std::size_t>(s_rslot);
                const std::size_t d_ridx = kh_u * static_cast<std::size_t>(tail_ring_size_) + static_cast<std::size_t>(d_rslot);
                if (key_valid_[s_slot] == 0u) {
                    tail_slot_pos_[d_ridx] = -1;
                } else if (tail_slot_pos_[s_ridx] == src_pos) {
                    if (s_ridx != d_ridx) {
                        std::memcpy(
                            k_tail_ring_q16_.data() + d_ridx * kCertHeadDim,
                            k_tail_ring_q16_.data() + s_ridx * kCertHeadDim,
                            kFp16KeyBytes
                        );
                    }
                    tail_slot_pos_[d_ridx] = dst_pos;
                } else if (zipback_frame_lens_[s_slot] > 0u) {
                    uint16_t k_exact_q16[kCertHeadDim];
                    const bool zb_ok = zbl::zipback_decode_fp16(
                        zipback_frames_.data() + s_slot * zbl::kZipBackMaxFrameBytes,
                        static_cast<std::size_t>(zipback_frame_lens_[s_slot]),
                        k_hat_q16_.data() + s_slot * kCertHeadDim,
                        k_exact_q16
                    ) && detail::all_q16_finite_128(k_exact_q16, cfg_.zipback_profile);
                    if (zb_ok) {
                        std::memcpy(k_tail_ring_q16_.data() + d_ridx * kCertHeadDim, k_exact_q16, kFp16KeyBytes);
                        tail_slot_pos_[d_ridx] = dst_pos;
                    } else {
                        tail_slot_pos_[d_ridx] = -1;
                    }
                } else {
                    tail_slot_pos_[d_ridx] = -1;
                }
            }
            return;
        }

        // Case 3: sink -> body (re-encode cleanly via append_kv so meta, ZipBack, & recency ring are populated!)
        if (src_in_sink && !dst_in_sink) {
            if (key_valid_[s_slot] != 0u) {
                const std::size_t s_off =
                    (kh_u * static_cast<std::size_t>(cfg_.sink_tokens) + static_cast<std::size_t>(src_pos)) * kCertHeadDim;
                const uint16_t* ks = k_sink_q16_.data() + s_off;
                alignas(64) float k_f32[kCertHeadDim];
                alignas(64) float v_f32[kCertHeadDim];
                for (int j = 0; j < kCertHeadDim; ++j) {
                    k_f32[j] = detail::decode_q16(ks[j], cfg_.zipback_profile);
                }
                detail::load_fp16_to_f32_128(v_cache_fp16_.data() + s_slot * kCertHeadDim, v_f32);
                (void)append_kv(kv_head, dst_pos, k_f32, k_f32, v_f32);
            } else {
                std::memcpy(
                    v_cache_fp16_.data() + d_slot * kCertHeadDim,
                    v_cache_fp16_.data() + s_slot * kCertHeadDim,
                    kFp16KeyBytes
                );
                key_valid_[d_slot] = 0u;
                zbl::set_meta24_fail_closed(metas_[d_slot]);
                zipback_frame_lens_[d_slot] = 0u;
                std::memset(k_hat_q16_.data() + d_slot * kCertHeadDim, 0, kFp16KeyBytes);
                if (tail_ring_size_ > 0) {
                    const int d_rslot = dst_pos & tail_ring_mask_;
                    const std::size_t d_ridx = kh_u * static_cast<std::size_t>(tail_ring_size_) + static_cast<std::size_t>(d_rslot);
                    tail_slot_pos_[d_ridx] = -1;
                }
            }
            return;
        }

        // Case 4: body -> sink (decode lossless exact key from recency ring or ZipBack into k_sink_q16_)
        std::memcpy(
            v_cache_fp16_.data() + d_slot * kCertHeadDim,
            v_cache_fp16_.data() + s_slot * kCertHeadDim,
            kFp16KeyBytes
        );
        const std::size_t d_off =
            (kh_u * static_cast<std::size_t>(cfg_.sink_tokens) + static_cast<std::size_t>(dst_pos)) * kCertHeadDim;
        bool restored = false;
        if (key_valid_[s_slot] != 0u) {
            if (tail_ring_size_ > 0) {
                const int s_rslot = src_pos & tail_ring_mask_;
                const std::size_t s_ridx = kh_u * static_cast<std::size_t>(tail_ring_size_) + static_cast<std::size_t>(s_rslot);
                if (tail_slot_pos_[s_ridx] == src_pos) {
                    std::memcpy(k_sink_q16_.data() + d_off, k_tail_ring_q16_.data() + s_ridx * kCertHeadDim, kFp16KeyBytes);
                    restored = detail::all_q16_finite_128(k_sink_q16_.data() + d_off, cfg_.zipback_profile);
                }
            }
            if (!restored && zipback_frame_lens_[s_slot] > 0u) {
                uint16_t k_exact_q16[kCertHeadDim];
                const bool zb_ok = zbl::zipback_decode_fp16(
                    zipback_frames_.data() + s_slot * zbl::kZipBackMaxFrameBytes,
                    static_cast<std::size_t>(zipback_frame_lens_[s_slot]),
                    k_hat_q16_.data() + s_slot * kCertHeadDim,
                    k_exact_q16
                ) && detail::all_q16_finite_128(k_exact_q16, cfg_.zipback_profile);
                if (zb_ok) {
                    std::memcpy(k_sink_q16_.data() + d_off, k_exact_q16, kFp16KeyBytes);
                    restored = true;
                }
            }
        }
        if (restored) {
            key_valid_[d_slot] = 1u;
        } else {
            key_valid_[d_slot] = 0u;
            std::memset(k_sink_q16_.data() + d_off, 0, kFp16KeyBytes);
        }
    }

    // Live multi-head GQA certified KV attention decode (`inv_sqrt_d = 1 / sqrt(128)`):
    //   - `q_group`:        [n_q_per_kv, 128] FP32 queries sharing `kv_head`
    //   - `attn_out_group`: [n_q_per_kv, 128] FP32 attention outputs
    //   - `stats`:          exact per-step counters, DRAM byte accounting, & skip rate
    //   - `out_logits_debug` (optional): if non-null, writes [n_q_per_kv, cur_len] logits used
    // Returns `true` iff all inputs were valid and zero corrupt/non-finite keys were rejected.
    bool attention_step_ezlattice_keywi_zipback(
        int kv_head,
        const float* q_group,
        int n_q_per_kv,
        int cur_len,
        float tau,
        float* attn_out_group,
        CertifiedKvStepStats& stats,
        float* out_logits_debug = nullptr
    ) const noexcept {
        stats = CertifiedKvStepStats{};
        stats.dense_basis_bytes = cfg_.use_lithe_zero_basis ? 0u : sizeof(zbl::KeyWiBasis24);

        if (kv_head < 0 || kv_head >= cfg_.num_kv_heads ||
            q_group == nullptr || attn_out_group == nullptr ||
            n_q_per_kv <= 0 || cur_len < 0 || cur_len > cfg_.max_ctx) {
            return false;
        }
        if (cur_len == 0) {
            std::memset(
                attn_out_group, 0,
                static_cast<std::size_t>(n_q_per_kv) * kCertHeadDim * sizeof(float)
            );
            return true;
        }

        constexpr float kInvSqrtD = 0.08838834764831845f;        // 1 / sqrt(128)
        constexpr double kInvSqrtD64 = 0.08838834764831844299;   // 1 / sqrt(128) in f64
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const float q_nan = std::numeric_limits<float>::quiet_NaN();
        const float pos_inf = std::numeric_limits<float>::infinity();

        const bool tau_valid = std::isfinite(tau) && (tau >= 0.0f);
        const bool allow_skip_tau = tau_valid && (tau > 0.0f);
        const float tau_eff = allow_skip_tau ? tau : -1.0f;
        bool all_ok = tau_valid;

        // Per-GQA-head scratch (stack-resident for typical n_q_per_kv <= 16, 64B-aligned vector fallback otherwise)
        constexpr int kStackMaxQ = 16;
        constexpr int kBatch = 8;
        zbl::KeyWiQueryPrep24 stack_preps[kStackMaxQ];
        detail::QF64_128 stack_q_f64[kStackMaxQ];
        uint8_t stack_q_finite[kStackMaxQ];
        int stack_fin_heads[kStackMaxQ];
        int stack_nonfin_heads[kStackMaxQ];
        float stack_max_l[kStackMaxQ];
        float stack_sum_e[kStackMaxQ];
        detail::Acc128 stack_acc[kStackMaxQ];
        float stack_logits[kStackMaxQ];
        int stack_skip_act[kStackMaxQ];
        int stack_fb_act[kStackMaxQ];
        double stack_dots[kStackMaxQ];
        zbl::KeyWiScoreResult24 stack_batch_res[kStackMaxQ * kBatch];
        alignas(64) float stack_blk_logits[kStackMaxQ * kBatch];
        alignas(64) float stack_blk_exp_in[kStackMaxQ * kBatch];
        alignas(64) float stack_blk_w[kStackMaxQ * kBatch];
        float stack_head_alpha[kStackMaxQ];
        uint8_t stack_head_active[kStackMaxQ];

        std::vector<zbl::KeyWiQueryPrep24> heap_preps;
        std::vector<detail::QF64_128> heap_q_f64;
        std::vector<uint8_t> heap_q_finite;
        std::vector<int> heap_fin_heads;
        std::vector<int> heap_nonfin_heads;
        std::vector<float> heap_max_l;
        std::vector<float> heap_sum_e;
        std::vector<detail::Acc128> heap_acc;
        std::vector<float> heap_logits;
        std::vector<int> heap_skip_act;
        std::vector<int> heap_fb_act;
        std::vector<double> heap_dots;
        std::vector<zbl::KeyWiScoreResult24> heap_batch_res;
        std::vector<float> heap_blk_logits;
        std::vector<float> heap_blk_exp_in;
        std::vector<float> heap_blk_w;
        std::vector<float> heap_head_alpha;
        std::vector<uint8_t> heap_head_active;

        zbl::KeyWiQueryPrep24* preps = stack_preps;
        detail::QF64_128* q_f64 = stack_q_f64;
        uint8_t* q_finite = stack_q_finite;
        int* fin_heads = stack_fin_heads;
        int* nonfin_heads = stack_nonfin_heads;
        float* max_l = stack_max_l;
        float* sum_e = stack_sum_e;
        detail::Acc128* acc = stack_acc;
        float* cur_logits = stack_logits;
        int* skip_act = stack_skip_act;
        int* fb_act = stack_fb_act;
        double* dots_buf = stack_dots;
        zbl::KeyWiScoreResult24* batch_res = stack_batch_res;
        float* blk_logits = stack_blk_logits;
        float* blk_exp_in = stack_blk_exp_in;
        float* blk_w = stack_blk_w;
        float* head_alpha = stack_head_alpha;
        uint8_t* head_active = stack_head_active;

        if (n_q_per_kv > kStackMaxQ) {
            const std::size_t nq = static_cast<std::size_t>(n_q_per_kv);
            const std::size_t nq_even = (nq + 1u) & ~static_cast<std::size_t>(1u);
            heap_preps.resize(nq);
            heap_q_f64.resize(nq);
            heap_q_finite.resize(nq);
            heap_fin_heads.resize(nq);
            heap_nonfin_heads.resize(nq);
            heap_max_l.resize(nq);
            heap_sum_e.resize(nq);
            heap_acc.resize(nq);
            heap_logits.resize(nq);
            heap_skip_act.resize(nq);
            heap_fb_act.resize(nq);
            heap_dots.resize(nq);
            heap_batch_res.resize(nq * static_cast<std::size_t>(kBatch));
            heap_blk_logits.resize(nq_even * static_cast<std::size_t>(kBatch));
            heap_blk_exp_in.resize(nq_even * static_cast<std::size_t>(kBatch));
            heap_blk_w.resize(nq_even * static_cast<std::size_t>(kBatch));
            heap_head_alpha.resize(nq);
            heap_head_active.resize(nq);
            preps = heap_preps.data();
            q_f64 = heap_q_f64.data();
            q_finite = heap_q_finite.data();
            fin_heads = heap_fin_heads.data();
            nonfin_heads = heap_nonfin_heads.data();
            max_l = heap_max_l.data();
            sum_e = heap_sum_e.data();
            acc = heap_acc.data();
            cur_logits = heap_logits.data();
            skip_act = heap_skip_act.data();
            fb_act = heap_fb_act.data();
            dots_buf = heap_dots.data();
            batch_res = heap_batch_res.data();
            blk_logits = heap_blk_logits.data();
            blk_exp_in = heap_blk_exp_in.data();
            blk_w = heap_blk_w.data();
            head_alpha = heap_head_alpha.data();
            head_active = heap_head_active.data();
        }

        // 1. Prepare all n_q_per_kv queries & pre-convert finite q -> 64B-aligned float64 ONCE!
        const std::size_t kh_u = static_cast<std::size_t>(kv_head);
        int n_fin_q = 0;
        int n_nonfin_q = 0;
        for (int g = 0; g < n_q_per_kv; ++g) {
            const float* qg = q_group + static_cast<std::size_t>(g) * kCertHeadDim;
            const bool fin = detail::all_f32_finite_128(qg);
            q_finite[g] = fin ? 1u : 0u;
            max_l[g] = neg_inf;
            sum_e[g] = 0.0f;
            std::memset(acc[g].v, 0, sizeof(acc[g].v));

            if (fin) {
                const int act_i = n_fin_q++;
                fin_heads[act_i] = g;
                detail::convert_f32_to_f64_128(qg, q_f64[act_i].v);
                if (cfg_.use_lithe_zero_basis) {
                    zbl::prepare_query24_lithe_avx512(lithe_bases_[kh_u], qg, preps[g]);
                } else {
                    zbl::prepare_query24_avx512(dense_bases_[kh_u], qg, preps[g]);
                }
            } else {
                nonfin_heads[n_nonfin_q++] = g;
                all_ok = false;
                stats.max_cert_eps = pos_inf;
            }
        }

        const int n_sink = std::min(cfg_.sink_tokens, cur_len);
        const int tail_start = std::max(n_sink, cur_len - cfg_.recency_tail);

        const std::size_t sink_head_off = kh_u * static_cast<std::size_t>(cfg_.sink_tokens) * kCertHeadDim;
        const std::size_t tail_head_base = kh_u * static_cast<std::size_t>(tail_ring_size_);
        const std::size_t slot_head_base = kh_u * static_cast<std::size_t>(cfg_.max_ctx);
        const uint64_t approx_meta_bytes =
            static_cast<uint64_t>(cfg_.k_approx_bytes) + static_cast<uint64_t>(zbl::kMetaBytes24);

        alignas(64) float v_f32[kCertHeadDim];
        alignas(64) float v_blk[kBatch][kCertHeadDim];
        alignas(64) uint16_t k_exact_q16[kCertHeadDim];

        auto apply_online_softmax_step = [&](int s) noexcept {
            const std::size_t slot = slot_head_base + static_cast<std::size_t>(s);
            bool any_active = false;
            if (out_logits_debug != nullptr) {
                for (int g = 0; g < n_q_per_kv; ++g) {
                    out_logits_debug[static_cast<std::size_t>(g) * static_cast<std::size_t>(cur_len) +
                                     static_cast<std::size_t>(s)] = cur_logits[g];
                }
            }
            for (int i = 0; i < n_fin_q; ++i) {
                if (std::isfinite(cur_logits[fin_heads[i]])) {
                    any_active = true;
                    break;
                }
            }
            if (!any_active) return;

            // Load V once into L1D/registers for all n_q_per_kv heads sharing this KV head!
            detail::load_fp16_to_f32_128(v_cache_fp16_.data() + slot * kCertHeadDim, v_f32);

            for (int i = 0; i < n_fin_q; ++i) {
                const int g = fin_heads[i];
                const float lg = cur_logits[g];
                if (!std::isfinite(lg)) continue;  // Fail-closed masked key (-inf -> weight 0.0)

                float* acc_g = acc[g].v;
                if (lg > max_l[g]) {
                    const float alpha = (sum_e[g] > 0.0f) ? std::exp(max_l[g] - lg) : 0.0f;
                    detail::online_softmax_axpby_128(alpha, 1.0f, v_f32, acc_g);
                    sum_e[g] = sum_e[g] * alpha + 1.0f;
                    max_l[g] = lg;
                } else {
                    const float w = std::exp(lg - max_l[g]);
                    sum_e[g] += w;
                    if (w > 0.0f) {
                        detail::online_softmax_axpby_128(1.0f, w, v_f32, acc_g);
                    }
                }
            }
        };

        // Vectorized AVX-512 blocked online softmax over up to kBatch=8 keys (`2 heads x 8 lanes = 1 ZMM`):
        // computes block max per head, vectorizes `exp_f32x16_avx512`, rescales `acc[g]` ONCE per block
        // in 8 ZMM registers, skips exact `w == 0.0f`, and skips V loads when all heads have `w == 0.0f`.
        auto apply_blocked_online_softmax = [&](int s_begin, int chunk) noexcept {
            if (out_logits_debug != nullptr) {
                for (int b = 0; b < chunk; ++b) {
                    const std::size_t col = static_cast<std::size_t>(s_begin + b);
                    for (int i = 0; i < n_fin_q; ++i) {
                        const int g = fin_heads[i];
                        out_logits_debug[static_cast<std::size_t>(g) * static_cast<std::size_t>(cur_len) + col] =
                            blk_logits[static_cast<std::size_t>(i) * kBatch + static_cast<std::size_t>(b)];
                    }
                    for (int i = 0; i < n_nonfin_q; ++i) {
                        const int g = nonfin_heads[i];
                        out_logits_debug[static_cast<std::size_t>(g) * static_cast<std::size_t>(cur_len) + col] = q_nan;
                    }
                }
            }
            if (n_fin_q == 0) return;

            bool any_head_active = false;
            for (int i = 0; i < n_fin_q; ++i) {
                const int g = fin_heads[i];
                const float* row = blk_logits + static_cast<std::size_t>(i) * kBatch;
                float* ein = blk_exp_in + static_cast<std::size_t>(i) * kBatch;

                float m_blk = neg_inf;
                for (int b = 0; b < chunk; ++b) {
                    const float lb = row[b];
                    if (std::isfinite(lb) && lb > m_blk) m_blk = lb;
                }
                if (!std::isfinite(m_blk)) {
                    head_active[i] = 0u;
                    head_alpha[i] = 1.0f;
                    for (int b = 0; b < kBatch; ++b) ein[b] = neg_inf;
                    continue;
                }

                any_head_active = true;
                head_active[i] = 1u;
                const float m_old = max_l[g];
                float m_new = m_old;
                if (m_blk > m_old) {
                    m_new = m_blk;
                    head_alpha[i] = (sum_e[g] > 0.0f) ? detail::exp_f32_clamped_scalar(m_old - m_new) : 0.0f;
                    sum_e[g] *= head_alpha[i];
                    max_l[g] = m_new;
                } else {
                    head_alpha[i] = 1.0f;
                }

                for (int b = 0; b < chunk; ++b) {
                    const float lb = row[b];
                    ein[b] = std::isfinite(lb) ? (lb - m_new) : neg_inf;
                }
                for (int b = chunk; b < kBatch; ++b) {
                    ein[b] = neg_inf;
                }
            }
            if (!any_head_active) return;

            // Pad trailing odd head slot so 16-lane AVX-512 paired exp loads are always cleanly in-bounds.
            if ((n_fin_q & 1) != 0) {
                float* pad_ein = blk_exp_in + static_cast<std::size_t>(n_fin_q) * kBatch;
                for (int b = 0; b < kBatch; ++b) pad_ein[b] = neg_inf;
            }

            // Vectorized exp: pack 2 heads x 8 keys = 16 floats per ZMM register!
#if SPHERELUT_KVCERT_HAS_AVX512
            for (int i = 0; i < n_fin_q; i += 2) {
                const std::size_t off = static_cast<std::size_t>(i) * kBatch;
                const __m512 vx = _mm512_loadu_ps(blk_exp_in + off);
                _mm512_storeu_ps(blk_w + off, detail::exp_f32x16_avx512(vx));
            }
#else
            for (int i = 0; i < n_fin_q; ++i) {
                const std::size_t off = static_cast<std::size_t>(i) * kBatch;
                for (int b = 0; b < kBatch; ++b) {
                    blk_w[off + static_cast<std::size_t>(b)] = detail::exp_f32_clamped_scalar(
                        blk_exp_in[off + static_cast<std::size_t>(b)]
                    );
                }
            }
#endif

            // Load FP16 V rows ONLY for keys where at least one head has non-zero softmax weight!
            int active_b[kBatch];
            int n_active_v = 0;
            for (int b = 0; b < chunk; ++b) {
                bool any_w = false;
                for (int i = 0; i < n_fin_q; ++i) {
                    if (blk_w[static_cast<std::size_t>(i) * kBatch + static_cast<std::size_t>(b)] > 0.0f) {
                        any_w = true;
                        break;
                    }
                }
                if (any_w) {
                    const std::size_t slot = slot_head_base + static_cast<std::size_t>(s_begin + b);
                    detail::load_fp16_to_f32_128(v_cache_fp16_.data() + slot * kCertHeadDim, v_blk[n_active_v]);
                    active_b[n_active_v++] = b;
                }
            }

            // Rescale & accumulate acc[g] ONCE per 8-key block per head!
            for (int i = 0; i < n_fin_q; ++i) {
                if (head_active[i] == 0u) continue;
                const int g = fin_heads[i];
                const float* w_row = blk_w + static_cast<std::size_t>(i) * kBatch;
                float block_sum = 0.0f;
                for (int b = 0; b < chunk; ++b) block_sum += w_row[b];
                sum_e[g] += block_sum;

                const float alpha = head_alpha[i];
                if (alpha != 1.0f || block_sum > 0.0f) {
                    detail::blocked_softmax_accum_v_128(alpha, w_row, active_b, n_active_v, v_blk, acc[g].v);
                }
            }
        };

        auto run_body_batch = [&](int s_begin, int s_end) noexcept {
            const int chunk = s_end - s_begin;
            if (chunk <= 0) return;

            // 1. GQA-shared KeyWi-24 certification: unpack each KeyWiMeta24 ONCE across all n_fin_q heads!
            if (allow_skip_tau && n_fin_q > 0) {
                const zbl::KeyWiMeta24* meta_chunk =
                    metas_.data() + slot_head_base + static_cast<std::size_t>(s_begin);
                if (cfg_.use_lithe_zero_basis) {
                    (void)zbl::certify_gqa_batch24_avx512(
                        lithe_bases_[kh_u],
                        preps,
                        fin_heads,
                        n_fin_q,
                        meta_chunk,
                        chunk,
                        kInvSqrtD,
                        tau_eff,
                        batch_res
                    );
                } else {
                    (void)zbl::certify_gqa_batch24_avx512(
                        dense_bases_[kh_u],
                        preps,
                        fin_heads,
                        n_fin_q,
                        meta_chunk,
                        chunk,
                        kInvSqrtD,
                        tau_eff,
                        batch_res
                    );
                }
            }

            // 2. Compute chunk logits using pre-converted q_f64 & mixed-key consolidated exact dot!
            for (int b = 0; b < chunk; ++b) {
                const int s = s_begin + b;
                const std::size_t slot = slot_head_base + static_cast<std::size_t>(s);
                const zbl::KeyWiMeta24& meta = metas_[slot];
                const uint16_t* k_hat_ptr = k_hat_q16_.data() + slot * kCertHeadDim;
                const bool key_cert_ok = (key_valid_[slot] != 0u) && !zbl::is_meta24_fail_closed(meta);
                const zbl::KeyWiScoreResult24* key_res =
                    batch_res + static_cast<std::size_t>(b) * static_cast<std::size_t>(n_fin_q);

                stats.keys_total += static_cast<uint64_t>(n_q_per_kv);
                stats.bytes_read_fp16_baseline += static_cast<uint64_t>(n_q_per_kv) * kFp16KeyBytes;

                int n_skip = 0;
                int n_fb_fin = 0;
                if (!allow_skip_tau || !key_cert_ok) {
                    for (int i = 0; i < n_fin_q; ++i) fb_act[n_fb_fin++] = i;
                } else {
                    for (int i = 0; i < n_fin_q; ++i) {
                        if (key_res[i].skip) {
                            skip_act[n_skip++] = i;
                        } else {
                            fb_act[n_fb_fin++] = i;
                        }
                    }
                }

                const int n_fb_total = n_fb_fin + n_nonfin_q;
                if (n_fb_total == 0) {
                    // ALL heads skipped: NEVER touch zipback_frames_!
                    if (n_fin_q > 0) {
                        detail::dot128_gqa_q16_f64_preq(
                            q_f64, n_fin_q, k_hat_ptr, cfg_.zipback_profile, dots_buf
                        );
                        for (int i = 0; i < n_fin_q; ++i) {
                            const auto& res = key_res[i];
                            blk_logits[static_cast<std::size_t>(i) * kBatch + static_cast<std::size_t>(b)] =
                                static_cast<float>(dots_buf[i] * kInvSqrtD64 + static_cast<double>(res.shift_logit));
                            if (std::isfinite(res.eps_total) && res.eps_total > stats.max_cert_eps) {
                                stats.max_cert_eps = res.eps_total;
                            }
                        }
                        stats.keys_body_skipped += static_cast<uint64_t>(n_fin_q);
                        stats.bytes_read_fused += static_cast<uint64_t>(n_fin_q) * approx_meta_bytes;
                    }
                } else {
                    // >= 1 head fell back: decode ZipBack frame ONCE for the GQA group!
                    ++stats.unique_fallback_decodes;
                    const uint8_t* frame_ptr = zipback_frames_.data() + slot * zbl::kZipBackMaxFrameBytes;
                    const std::size_t frame_len = static_cast<std::size_t>(zipback_frame_lens_[slot]);
                    const bool zb_ok =
                        (frame_len > 0u) &&
                        zbl::zipback_decode_fp16(frame_ptr, frame_len, k_hat_ptr, k_exact_q16) &&
                        detail::all_q16_finite_128(k_exact_q16, cfg_.zipback_profile);

                    if (n_skip > 0) {
                        stats.keys_body_skipped += static_cast<uint64_t>(n_skip);
                        stats.bytes_read_fused += static_cast<uint64_t>(n_skip) * approx_meta_bytes;
                    }
                    stats.keys_body_fallback_zipback += static_cast<uint64_t>(n_fb_total);
                    stats.bytes_read_fused +=
                        static_cast<uint64_t>(n_fb_total) * (approx_meta_bytes + static_cast<uint64_t>(frame_len));

                    if (zb_ok) {
                        // Mixed-key consolidated exact dot: compute ALL n_fin_q heads against k_exact_q16 in ONE pass!
                        if (n_fin_q > 0) {
                            detail::dot128_gqa_q16_f64_preq(
                                q_f64, n_fin_q, k_exact_q16, cfg_.zipback_profile, dots_buf
                            );
                            for (int i = 0; i < n_fin_q; ++i) {
                                const float lg = static_cast<float>(dots_buf[i] * kInvSqrtD64);
                                if (!std::isfinite(lg)) {
                                    ++stats.fallback_corrupt_rejected;
                                    all_ok = false;
                                    blk_logits[static_cast<std::size_t>(i) * kBatch + static_cast<std::size_t>(b)] = neg_inf;
                                } else {
                                    blk_logits[static_cast<std::size_t>(i) * kBatch + static_cast<std::size_t>(b)] = lg;
                                }
                            }
                        }
                    } else {
                        // Corrupt ZipBack frame isolation: fallback heads fail closed to -inf,
                        // while genuinely skipped heads STILL compute their valid certified k_hat + shift_logit!
                        stats.fallback_corrupt_rejected += static_cast<uint64_t>(n_fb_total);
                        all_ok = false;
                        for (int i = 0; i < n_fb_fin; ++i) {
                            blk_logits[static_cast<std::size_t>(fb_act[i]) * kBatch + static_cast<std::size_t>(b)] = neg_inf;
                        }
                        if (n_skip > 0) {
                            detail::dot128_gqa_q16_f64_preq_indexed(
                                q_f64, skip_act, n_skip, k_hat_ptr, cfg_.zipback_profile, dots_buf
                            );
                            for (int i = 0; i < n_skip; ++i) {
                                const int act_i = skip_act[i];
                                const auto& res = key_res[act_i];
                                blk_logits[static_cast<std::size_t>(act_i) * kBatch + static_cast<std::size_t>(b)] =
                                    static_cast<float>(dots_buf[i] * kInvSqrtD64 + static_cast<double>(res.shift_logit));
                                if (std::isfinite(res.eps_total) && res.eps_total > stats.max_cert_eps) {
                                    stats.max_cert_eps = res.eps_total;
                                }
                            }
                        }
                    }
                }
            }

            // 3. Online softmax: vectorized AVX-512 blocked path on tau > 0; exact bit-identical path on tau == 0.
            if (allow_skip_tau) {
                apply_blocked_online_softmax(s_begin, chunk);
            } else {
                for (int b = 0; b < chunk; ++b) {
                    for (int i = 0; i < n_fin_q; ++i) {
                        cur_logits[fin_heads[i]] =
                            blk_logits[static_cast<std::size_t>(i) * kBatch + static_cast<std::size_t>(b)];
                    }
                    for (int i = 0; i < n_nonfin_q; ++i) {
                        cur_logits[nonfin_heads[i]] = q_nan;
                    }
                    apply_online_softmax_step(s_begin + b);
                }
            }
        };

        // 2. Zone 1 (Sinks): exact FP16/BF16 fused GQA dot products (0 approx error)
        for (int s = 0; s < n_sink; ++s) {
            const std::size_t slot = slot_head_base + static_cast<std::size_t>(s);
            const uint16_t* k_sink_ptr =
                k_sink_q16_.data() + sink_head_off + static_cast<std::size_t>(s) * kCertHeadDim;
            const bool k_ok = (key_valid_[slot] != 0u) && detail::all_q16_finite_128(k_sink_ptr, cfg_.zipback_profile);

            stats.keys_total += static_cast<uint64_t>(n_q_per_kv);
            stats.keys_sink_fp16 += static_cast<uint64_t>(n_q_per_kv);
            stats.bytes_read_fp16_baseline += static_cast<uint64_t>(n_q_per_kv) * kFp16KeyBytes;
            stats.bytes_read_fused += static_cast<uint64_t>(n_q_per_kv) * kFp16KeyBytes;

            for (int i = 0; i < n_nonfin_q; ++i) {
                cur_logits[nonfin_heads[i]] = q_nan;
            }
            if (!k_ok) {
                if (n_fin_q > 0) {
                    stats.fallback_corrupt_rejected += static_cast<uint64_t>(n_fin_q);
                    all_ok = false;
                    for (int i = 0; i < n_fin_q; ++i) {
                        cur_logits[fin_heads[i]] = neg_inf;
                    }
                }
            } else if (n_fin_q > 0) {
                detail::dot128_gqa_q16_f64_preq(
                    q_f64, n_fin_q, k_sink_ptr, cfg_.zipback_profile, dots_buf
                );
                for (int i = 0; i < n_fin_q; ++i) {
                    cur_logits[fin_heads[i]] = static_cast<float>(dots_buf[i] * kInvSqrtD64);
                }
            }
            apply_online_softmax_step(s);
        }

        // 3. Zone 2 (Certified Body): GQA-shared KeyWi-24 cert (kBatch=8) + ZipBack fallback + blocked softmax
        for (int s0 = n_sink; s0 < tail_start; s0 += kBatch) {
            const int s1 = std::min(s0 + kBatch, tail_start);
            run_body_batch(s0, s1);
        }

        // 4. Zone 3 (Recency Tail): exact FP16/BF16 ring-buffer fused GQA dot products (0 approx error)
        for (int s = tail_start; s < cur_len; ) {
            bool use_ring = false;
            std::size_t ridx = 0u;
            if (tail_ring_size_ > 0) {
                const int rslot = s & tail_ring_mask_;
                ridx = tail_head_base + static_cast<std::size_t>(rslot);
                use_ring = (tail_slot_pos_[ridx] == s);
            }
            if (!use_ring) {
                run_body_batch(s, s + 1);
                ++s;
                continue;
            }

            if (allow_skip_tau) {
                // Batch up to kBatch=8 consecutive in-ring tail keys through blocked AVX-512 softmax!
                int chunk = 0;
                while (chunk < kBatch && (s + chunk) < cur_len) {
                    const int sc = s + chunk;
                    const int rslot_c = sc & tail_ring_mask_;
                    const std::size_t ridx_c = tail_head_base + static_cast<std::size_t>(rslot_c);
                    if (tail_slot_pos_[ridx_c] != sc) break;

                    const std::size_t slot = slot_head_base + static_cast<std::size_t>(sc);
                    const uint16_t* k_tail_ptr = k_tail_ring_q16_.data() + ridx_c * kCertHeadDim;
                    const bool k_ok = (key_valid_[slot] != 0u) && detail::all_q16_finite_128(k_tail_ptr, cfg_.zipback_profile);

                    stats.keys_total += static_cast<uint64_t>(n_q_per_kv);
                    stats.keys_tail_fp16 += static_cast<uint64_t>(n_q_per_kv);
                    stats.bytes_read_fp16_baseline += static_cast<uint64_t>(n_q_per_kv) * kFp16KeyBytes;
                    stats.bytes_read_fused += static_cast<uint64_t>(n_q_per_kv) * kFp16KeyBytes;

                    if (!k_ok) {
                        if (n_fin_q > 0) {
                            stats.fallback_corrupt_rejected += static_cast<uint64_t>(n_fin_q);
                            all_ok = false;
                            for (int i = 0; i < n_fin_q; ++i) {
                                blk_logits[static_cast<std::size_t>(i) * kBatch + static_cast<std::size_t>(chunk)] = neg_inf;
                            }
                        }
                    } else if (n_fin_q > 0) {
                        detail::dot128_gqa_q16_f64_preq(
                            q_f64, n_fin_q, k_tail_ptr, cfg_.zipback_profile, dots_buf
                        );
                        for (int i = 0; i < n_fin_q; ++i) {
                            blk_logits[static_cast<std::size_t>(i) * kBatch + static_cast<std::size_t>(chunk)] =
                                static_cast<float>(dots_buf[i] * kInvSqrtD64);
                        }
                    }
                    ++chunk;
                }
                apply_blocked_online_softmax(s, chunk);
                s += chunk;
            } else {
                const std::size_t slot = slot_head_base + static_cast<std::size_t>(s);
                const uint16_t* k_tail_ptr = k_tail_ring_q16_.data() + ridx * kCertHeadDim;
                const bool k_ok = (key_valid_[slot] != 0u) && detail::all_q16_finite_128(k_tail_ptr, cfg_.zipback_profile);

                stats.keys_total += static_cast<uint64_t>(n_q_per_kv);
                stats.keys_tail_fp16 += static_cast<uint64_t>(n_q_per_kv);
                stats.bytes_read_fp16_baseline += static_cast<uint64_t>(n_q_per_kv) * kFp16KeyBytes;
                stats.bytes_read_fused += static_cast<uint64_t>(n_q_per_kv) * kFp16KeyBytes;

                for (int i = 0; i < n_nonfin_q; ++i) {
                    cur_logits[nonfin_heads[i]] = q_nan;
                }
                if (!k_ok) {
                    if (n_fin_q > 0) {
                        stats.fallback_corrupt_rejected += static_cast<uint64_t>(n_fin_q);
                        all_ok = false;
                        for (int i = 0; i < n_fin_q; ++i) {
                            cur_logits[fin_heads[i]] = neg_inf;
                        }
                    }
                } else if (n_fin_q > 0) {
                    detail::dot128_gqa_q16_f64_preq(
                        q_f64, n_fin_q, k_tail_ptr, cfg_.zipback_profile, dots_buf
                    );
                    for (int i = 0; i < n_fin_q; ++i) {
                        cur_logits[fin_heads[i]] = static_cast<float>(dots_buf[i] * kInvSqrtD64);
                    }
                }
                apply_online_softmax_step(s);
                ++s;
            }
        }

        // 5. Finalize normalized attention outputs
        for (int g = 0; g < n_q_per_kv; ++g) {
            float* out_g = attn_out_group + static_cast<std::size_t>(g) * kCertHeadDim;
            const float* acc_g = acc[g].v;
            if (q_finite[g] == 0u) {
                for (int j = 0; j < kCertHeadDim; ++j) out_g[j] = q_nan;
            } else if (sum_e[g] > 0.0f && std::isfinite(sum_e[g])) {
                detail::scale_store_128(1.0f / sum_e[g], acc_g, out_g);
            } else {
                std::memset(out_g, 0, kCertHeadDim * sizeof(float));
            }
        }

        const uint64_t body_keys = stats.keys_body_skipped + stats.keys_body_fallback_zipback;
        stats.skip_rate_body =
            (body_keys > 0u) ? (static_cast<double>(stats.keys_body_skipped) / static_cast<double>(body_keys)) : 0.0;
        return all_ok;
    }

    // Diagnostic & hard-negative test accessors
    uint8_t* zipback_frame_data(int kv_head, int pos) noexcept {
        return zipback_frames_.data() + slot_index(kv_head, pos) * zbl::kZipBackMaxFrameBytes;
    }

    const uint8_t* zipback_frame_data(int kv_head, int pos) const noexcept {
        return zipback_frames_.data() + slot_index(kv_head, pos) * zbl::kZipBackMaxFrameBytes;
    }

    std::size_t zipback_frame_len(int kv_head, int pos) const noexcept {
        return static_cast<std::size_t>(zipback_frame_lens_[slot_index(kv_head, pos)]);
    }

    const zbl::KeyWiMeta24& key_meta(int kv_head, int pos) const noexcept {
        return metas_[slot_index(kv_head, pos)];
    }

    const uint16_t* v_fp16_ptr(int kv_head, int pos) const noexcept {
        return v_cache_fp16_.data() + slot_index(kv_head, pos) * kCertHeadDim;
    }

    bool is_key_valid(int kv_head, int pos) const noexcept {
        return key_valid_[slot_index(kv_head, pos)] != 0u;
    }

    float basis_gamma_d_guard(int kv_head) const noexcept {
        if (kv_head < 0 || kv_head >= cfg_.num_kv_heads) return std::numeric_limits<float>::infinity();
        const std::size_t kh = static_cast<std::size_t>(kv_head);
        return cfg_.use_lithe_zero_basis ? lithe_bases_[kh].gamma_d_guard : dense_bases_[kh].gamma_d_guard;
    }

private:
    std::size_t slot_index(int kv_head, int pos) const noexcept {
        return static_cast<std::size_t>(kv_head) * static_cast<std::size_t>(cfg_.max_ctx) +
               static_cast<std::size_t>(pos);
    }

    CertifiedKvCacheConfig cfg_{};
    int tail_ring_size_ = 0;
    int tail_ring_mask_ = 0;

    std::vector<uint16_t> k_sink_q16_;
    std::vector<uint16_t> k_tail_ring_q16_;
    std::vector<int32_t> tail_slot_pos_;

    std::vector<uint16_t> k_hat_q16_;
    std::vector<zbl::KeyWiMeta24> metas_;
    std::vector<uint8_t> zipback_frames_;
    std::vector<uint16_t> zipback_frame_lens_;
    std::vector<uint8_t> key_valid_;

    std::vector<uint16_t> v_cache_fp16_;

    std::vector<zbl::KeyWiBasis24> dense_bases_;
    std::vector<zbl::LitheFastBasis24> lithe_bases_;
};

// Exact FP16/BF16 reference GQA attention (same AVX-512 online softmax + double-accumulated dot)
// for apples-to-apples logit/output parity & latency benchmarking.
inline void attention_step_fp16_reference(
    const float* q_group,             // [n_q_per_kv, 128]
    int n_q_per_kv,
    const uint16_t* k_q16_seq,        // [cur_len, 128]
    const uint16_t* v_fp16_seq,       // [cur_len, 128]
    int cur_len,
    ZipBackProfile profile,
    float* attn_out_group,            // [n_q_per_kv, 128]
    float* out_logits_debug = nullptr // optional [n_q_per_kv, cur_len]
) noexcept {
    if (q_group == nullptr || k_q16_seq == nullptr || v_fp16_seq == nullptr ||
        attn_out_group == nullptr || n_q_per_kv <= 0 || cur_len <= 0) {
        return;
    }

    constexpr double kInvSqrtD64 = 0.08838834764831844299;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float q_nan = std::numeric_limits<float>::quiet_NaN();

    constexpr int kStackMaxQ = 16;
    uint8_t stack_q_finite[kStackMaxQ];
    int stack_fin_heads[kStackMaxQ];
    float stack_max_l[kStackMaxQ];
    float stack_sum_e[kStackMaxQ];
    detail::Acc128 stack_acc[kStackMaxQ];
    double stack_dots[kStackMaxQ];

    std::vector<uint8_t> heap_q_finite;
    std::vector<int> heap_fin_heads;
    std::vector<float> heap_max_l;
    std::vector<float> heap_sum_e;
    std::vector<detail::Acc128> heap_acc;
    std::vector<double> heap_dots;

    uint8_t* q_finite = stack_q_finite;
    int* fin_heads = stack_fin_heads;
    float* max_l = stack_max_l;
    float* sum_e = stack_sum_e;
    detail::Acc128* acc = stack_acc;
    double* dots_buf = stack_dots;

    if (n_q_per_kv > kStackMaxQ) {
        const std::size_t nq = static_cast<std::size_t>(n_q_per_kv);
        heap_q_finite.resize(nq);
        heap_fin_heads.resize(nq);
        heap_max_l.resize(nq);
        heap_sum_e.resize(nq);
        heap_acc.resize(nq);
        heap_dots.resize(nq);
        q_finite = heap_q_finite.data();
        fin_heads = heap_fin_heads.data();
        max_l = heap_max_l.data();
        sum_e = heap_sum_e.data();
        acc = heap_acc.data();
        dots_buf = heap_dots.data();
    }

    int n_fin_q = 0;
    for (int g = 0; g < n_q_per_kv; ++g) {
        const bool fin = detail::all_f32_finite_128(q_group + static_cast<std::size_t>(g) * kCertHeadDim);
        q_finite[g] = fin ? 1u : 0u;
        if (fin) fin_heads[n_fin_q++] = g;
        max_l[g] = neg_inf;
        sum_e[g] = 0.0f;
        std::memset(acc[g].v, 0, sizeof(acc[g].v));
    }

    alignas(64) float v_f32[kCertHeadDim];
    for (int s = 0; s < cur_len; ++s) {
        const uint16_t* ks = k_q16_seq + static_cast<std::size_t>(s) * kCertHeadDim;
        const bool k_ok = detail::all_q16_finite_128(ks, profile);
        if (k_ok && n_fin_q > 0) {
            detail::dot128_gqa_q16_f64_indexed(q_group, fin_heads, n_fin_q, ks, profile, dots_buf);
            detail::load_fp16_to_f32_128(v_fp16_seq + static_cast<std::size_t>(s) * kCertHeadDim, v_f32);
        }

        int fin_pos = 0;
        for (int g = 0; g < n_q_per_kv; ++g) {
            float lg = q_nan;
            if (q_finite[g] != 0u) {
                if (!k_ok) {
                    lg = neg_inf;
                } else {
                    lg = static_cast<float>(dots_buf[fin_pos++] * kInvSqrtD64);
                }
            }
            if (out_logits_debug != nullptr) {
                out_logits_debug[static_cast<std::size_t>(g) * static_cast<std::size_t>(cur_len) +
                                 static_cast<std::size_t>(s)] = lg;
            }
            if (q_finite[g] == 0u || !std::isfinite(lg)) continue;

            float* acc_g = acc[g].v;
            if (lg > max_l[g]) {
                const float alpha = (sum_e[g] > 0.0f) ? std::exp(max_l[g] - lg) : 0.0f;
                detail::online_softmax_axpby_128(alpha, 1.0f, v_f32, acc_g);
                sum_e[g] = sum_e[g] * alpha + 1.0f;
                max_l[g] = lg;
            } else {
                const float w = std::exp(lg - max_l[g]);
                sum_e[g] += w;
                if (w > 0.0f) {
                    detail::online_softmax_axpby_128(1.0f, w, v_f32, acc_g);
                }
            }
        }
    }

    for (int g = 0; g < n_q_per_kv; ++g) {
        float* out_g = attn_out_group + static_cast<std::size_t>(g) * kCertHeadDim;
        const float* acc_g = acc[g].v;
        if (q_finite[g] == 0u) {
            for (int j = 0; j < kCertHeadDim; ++j) out_g[j] = q_nan;
        } else if (sum_e[g] > 0.0f && std::isfinite(sum_e[g])) {
            detail::scale_store_128(1.0f / sum_e[g], acc_g, out_g);
        } else {
            std::memset(out_g, 0, kCertHeadDim * sizeof(float));
        }
    }
}

}  // namespace spherelut::kv_cert
