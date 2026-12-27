#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#if defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#include <intrin.h>
#define SPHERELUT_X86_SHANI_DISPATCH 1
#endif
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#include <immintrin.h>
#define SPHERELUT_X86_SHANI_DISPATCH 1
#endif
#endif

namespace slm {

static constexpr char kSlmMagic[8] = {'S', 'L', 'M', '1', '\0', '\0', '\0', '\0'};
static constexpr uint32_t kSlmVersion = 1u;

static constexpr uint32_t kFlagHasKvHist = 1u << 0;
static constexpr uint32_t kFlagHasMips = 1u << 1;
static constexpr uint32_t kFlagExactK4Fwht = 1u << 2;
static constexpr uint32_t kFlagCayleyR2Folded = 1u << 3;
static constexpr uint32_t kFlagHasQkNorm = 1u << 4;
static constexpr uint32_t kFlagTiedEmbeddings = 1u << 5;
static constexpr uint32_t kFlagHasEzKv = 1u << 6;

enum class Dtype : uint32_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    U8 = 3,
    I8 = 4,
    FP8_E4M3FN = 5,
    I32 = 6,
};

inline size_t dtype_nbytes(Dtype dt) {
    switch (dt) {
        case Dtype::F32: return 4;
        case Dtype::F16: return 2;
        case Dtype::BF16: return 2;
        case Dtype::U8: return 1;
        case Dtype::I8: return 1;
        case Dtype::FP8_E4M3FN: return 1;
        case Dtype::I32: return 4;
        default: throw std::runtime_error("Unknown SLM dtype");
    }
}

#pragma pack(push, 1)
struct SlmHeader {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t header_json_offset;
    uint64_t header_json_bytes;
    uint64_t tensor_table_offset;
    uint64_t num_tensors;
    uint64_t payload_offset;
    uint64_t payload_bytes;

    // Fixed model & quantization metadata (offset 64..159 = 96 bytes)
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t d_block;
    uint32_t m_stages;
    uint32_t group_size;
    uint32_t codebook_size;
    uint32_t mlp_fwht_block;
    uint32_t mips_rank;
    uint32_t mips_k_stages;
    uint32_t mips_top_k;
    uint32_t kv_sink_tokens;
    uint32_t kv_d_block;
    uint32_t kv_m_stages;
    float rms_norm_eps;
    float rope_theta;
    float bpd_eff;
    uint32_t reserved_cfg[3];

    uint8_t reserved_pad[64];   // offset 160..223
    uint8_t file_sha256[32];    // offset 224..255: SHA-256(bytes[0..224) || bytes[256..EOF))
};
static_assert(sizeof(SlmHeader) == 256, "SlmHeader must be exactly 256 bytes");

struct SlmTensorEntry {
    char name[64];
    uint32_t dtype;
    uint32_t ndims;
    uint64_t shape[4];
    uint64_t offset;  // relative to start of file
    uint64_t nbytes;
    uint64_t reserved;
};
static_assert(sizeof(SlmTensorEntry) == 128, "SlmTensorEntry must be exactly 128 bytes");
#pragma pack(pop)

// ============================================================================
// Pure C++20 SHA-256 (FIPS 180-4, zero external DLL dependencies)
// ============================================================================
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        bitlen_ = 0;
        buflen_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        size_t i = 0;
        if (buflen_ > 0) {
            size_t take = std::min(len, size_t(64) - buflen_);
            std::memcpy(buf_ + buflen_, data, take);
            buflen_ += take;
            i += take;
            if (buflen_ == 64) {
                compress(buf_);
                bitlen_ += 512;
                buflen_ = 0;
            }
        }
        if (i + 64 <= len) {
            size_t n_blocks = (len - i) >> 6;
#ifdef SPHERELUT_X86_SHANI_DISPATCH
            if (has_shani()) {
                compress_shani(data + i, n_blocks);
                bitlen_ += uint64_t(n_blocks) * 512u;
                i += n_blocks * 64u;
            } else
#endif
            {
                for (size_t b = 0; b < n_blocks; ++b) {
                    compress(data + i);
                    bitlen_ += 512;
                    i += 64;
                }
            }
        }
        if (i < len) {
            buflen_ = len - i;
            std::memcpy(buf_, data + i, buflen_);
        }
    }

    std::array<uint8_t, 32> digest() {
        uint64_t total_bits = bitlen_ + uint64_t(buflen_) * 8u;
        buf_[buflen_++] = 0x80u;
        if (buflen_ > 56) {
            std::memset(buf_ + buflen_, 0, 64 - buflen_);
            compress(buf_);
            buflen_ = 0;
        }
        std::memset(buf_ + buflen_, 0, 56 - buflen_);
        for (int j = 0; j < 8; ++j) {
            buf_[56 + j] = static_cast<uint8_t>((total_bits >> (56 - j * 8)) & 0xFFu);
        }
        compress(buf_);
        std::array<uint8_t, 32> out{};
        for (int j = 0; j < 8; ++j) {
            out[j * 4 + 0] = static_cast<uint8_t>((h_[j] >> 24) & 0xFFu);
            out[j * 4 + 1] = static_cast<uint8_t>((h_[j] >> 16) & 0xFFu);
            out[j * 4 + 2] = static_cast<uint8_t>((h_[j] >> 8) & 0xFFu);
            out[j * 4 + 3] = static_cast<uint8_t>(h_[j] & 0xFFu);
        }
        return out;
    }

    static std::string to_hex(const uint8_t d[32]) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string s(64, '0');
        for (int i = 0; i < 32; ++i) {
            s[i * 2] = kHex[(d[i] >> 4) & 0xFu];
            s[i * 2 + 1] = kHex[d[i] & 0xFu];
        }
        return s;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    static inline constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

#ifdef SPHERELUT_X86_SHANI_DISPATCH
    static bool has_shani() {
        static const bool supported = []() -> bool {
#ifdef _MSC_VER
            int r0[4]{}, r1[4]{}, r7[4]{};
            __cpuid(r0, 0);
            if (r0[0] < 7) return false;
            __cpuid(r1, 1);
            __cpuidex(r7, 7, 0);
            bool ssse3 = (r1[2] & (1 << 9)) != 0;
            bool sse41 = (r1[2] & (1 << 19)) != 0;
            bool sha = (r7[1] & (1 << 29)) != 0;
            return ssse3 && sse41 && sha;
#else
            unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
            if (__get_cpuid_max(0, nullptr) < 7) return false;
            __cpuid(1, eax, ebx, ecx, edx);
            bool ssse3 = (ecx & (1u << 9)) != 0;
            bool sse41 = (ecx & (1u << 19)) != 0;
            __cpuid_count(7, 0, eax, ebx, ecx, edx);
            bool sha = (ebx & (1u << 29)) != 0;
            return ssse3 && sse41 && sha;
#endif
        }();
        return supported;
    }

#if defined(__GNUC__) || defined(__clang__)
    __attribute__((target("sha,sse4.1")))
#endif
    void compress_shani(const uint8_t* data, size_t n_blocks) {
        const __m128i shuf_mask = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
        __m128i tmp = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&h_[0])), 0xB1);
        __m128i state1 = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&h_[4])), 0x1B);
        __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);
        state1 = _mm_blend_epi16(state1, tmp, 0xF0);

        for (size_t blk_i = 0; blk_i < n_blocks; ++blk_i) {
            const uint8_t* blk = data + blk_i * 64u;
            __m128i abef_save = state0;
            __m128i cdgh_save = state1;

            // Rounds 0..3
            __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 0)), shuf_mask);
            __m128i msg = _mm_add_epi32(msg0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kK[0])));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            msg = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

            // Rounds 4..7
            __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16)), shuf_mask);
            msg = _mm_add_epi32(msg1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kK[4])));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            msg = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg0 = _mm_sha256msg1_epu32(msg0, msg1);

            // Rounds 8..11
            __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 32)), shuf_mask);
            msg = _mm_add_epi32(msg2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kK[8])));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            msg = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg1 = _mm_sha256msg1_epu32(msg1, msg2);

            // Rounds 12..15
            __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 48)), shuf_mask);
            msg = _mm_add_epi32(msg3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kK[12])));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            tmp = _mm_alignr_epi8(msg3, msg2, 4);
            msg0 = _mm_add_epi32(msg0, tmp);
            msg0 = _mm_sha256msg2_epu32(msg0, msg3);
            msg = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            msg2 = _mm_sha256msg1_epu32(msg2, msg3);

            // Rounds 16..63 (unrolled directly so GCC/Clang target("sha,sse4.1") applies to all intrinsics!)
#define SPHERELUT_SHA256_STEP4(MCUR, MNEXT, MPREV1, KOFF, DO_MSG1, DO_MSG2) \
            do { \
                msg = _mm_add_epi32((MCUR), _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kK[(KOFF)]))); \
                state1 = _mm_sha256rnds2_epu32(state1, state0, msg); \
                if (DO_MSG2) { \
                    tmp = _mm_alignr_epi8((MCUR), (MPREV1), 4); \
                    (MNEXT) = _mm_add_epi32((MNEXT), tmp); \
                    (MNEXT) = _mm_sha256msg2_epu32((MNEXT), (MCUR)); \
                } \
                msg = _mm_shuffle_epi32(msg, 0x0E); \
                state0 = _mm_sha256rnds2_epu32(state0, state1, msg); \
                if (DO_MSG1) { \
                    (MPREV1) = _mm_sha256msg1_epu32((MPREV1), (MCUR)); \
                } \
            } while (0)

            SPHERELUT_SHA256_STEP4(msg0, msg1, msg3, 16, true,  true);
            SPHERELUT_SHA256_STEP4(msg1, msg2, msg0, 20, true,  true);
            SPHERELUT_SHA256_STEP4(msg2, msg3, msg1, 24, true,  true);
            SPHERELUT_SHA256_STEP4(msg3, msg0, msg2, 28, true,  true);
            SPHERELUT_SHA256_STEP4(msg0, msg1, msg3, 32, true,  true);
            SPHERELUT_SHA256_STEP4(msg1, msg2, msg0, 36, true,  true);
            SPHERELUT_SHA256_STEP4(msg2, msg3, msg1, 40, true,  true);
            SPHERELUT_SHA256_STEP4(msg3, msg0, msg2, 44, true,  true);
            SPHERELUT_SHA256_STEP4(msg0, msg1, msg3, 48, true,  true);
            SPHERELUT_SHA256_STEP4(msg1, msg2, msg0, 52, false, true);
            SPHERELUT_SHA256_STEP4(msg2, msg3, msg1, 56, false, true);
            SPHERELUT_SHA256_STEP4(msg3, msg0, msg2, 60, false, false);
#undef SPHERELUT_SHA256_STEP4

            state0 = _mm_add_epi32(state0, abef_save);
            state1 = _mm_add_epi32(state1, cdgh_save);
        }

        tmp = _mm_shuffle_epi32(state0, 0x1B);
        state1 = _mm_shuffle_epi32(state1, 0xB1);
        state0 = _mm_blend_epi16(tmp, state1, 0xF0);
        state1 = _mm_alignr_epi8(state1, tmp, 8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(&h_[0]), state0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(&h_[4]), state1);
    }
#endif

    void compress(const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[i * 4 + 0]) << 24) |
                   (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) << 8) |
                   uint32_t(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    std::array<uint32_t, 8> h_{};
    uint64_t bitlen_ = 0;
    uint8_t buf_[64]{};
    size_t buflen_ = 0;
};

// ============================================================================
// Exact IEEE / OCP Scalar Conversion Tables & Helpers
// ============================================================================

inline float fp8_e4m3fn_to_f32_scalar(uint8_t u) {
    uint32_t sign = (u >> 7) & 1u;
    uint32_t exp = (u >> 3) & 0xFu;
    uint32_t mant = u & 0x7u;
    float val = 0.0f;
    if (exp == 0u) {
        val = std::ldexp(static_cast<float>(mant), -9);  // mant * 2^-9
    } else if (exp == 15u && mant == 7u) {
        val = 0.0f;  // NaN in E4M3FN; scales are finite, clamp safely to 0
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

inline const std::array<float, 256>& fp8_e4m3fn_lut() {
    static const std::array<float, 256> kLut = []() {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) {
            t[i] = fp8_e4m3fn_to_f32_scalar(static_cast<uint8_t>(i));
        }
        return t;
    }();
    return kLut;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(u);
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
}

inline uint16_t f32_to_fp16_rne(float f) {
    uint32_t x = std::bit_cast<uint32_t>(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x >= 0x47800000u) {
        if (abs_x > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);  // NaN
        return static_cast<uint16_t>(sign | 0x7BFFu);  // saturate max finite
    }
    if (abs_x < 0x38800000u) {
        if (abs_x < 0x33000000u) return static_cast<uint16_t>(sign);
        uint32_t shift = 113u - (abs_x >> 23);
        uint32_t mant = (abs_x & 0x7FFFFFu) | 0x800000u;
        uint32_t rounded = (mant + (1u << (shift + 12)) - 1u + ((mant >> (shift + 13)) & 1u)) >> (shift + 13);
        return static_cast<uint16_t>(sign | rounded);
    }
    uint32_t exp = (abs_x >> 23) - 112u;
    uint32_t mant = abs_x & 0x7FFFFFu;
    uint32_t r = mant + 0xFFFu + ((mant >> 13) & 1u);
    if (r & 0x800000u) {
        r = 0;
        ++exp;
    }
    if (exp >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (exp << 10) | (r >> 13));
}

// Exact Kerdock K(4) bitmasks (verified bit-exact 0.0 diff against lattice_llm.codebooks.load_codebook("K4"))
static constexpr uint16_t kK4MaskBits[8] = {
    0x0000u, 0x6ac0u, 0xc6a0u, 0x24e8u, 0x7228u, 0xb848u, 0x1e88u, 0x5c60u
};

// ============================================================================
// Memory-Mapped SLM File Reader with Exact Full-File SHA-256 Verification
// ============================================================================
struct TensorView {
    std::string name;
    Dtype dtype = Dtype::F32;
    uint32_t ndims = 0;
    uint64_t shape[4]{};
    const uint8_t* data = nullptr;
    uint64_t nbytes = 0;

    uint64_t numel() const {
        uint64_t n = 1;
        for (uint32_t i = 0; i < ndims; ++i) n *= shape[i];
        return n;
    }
};

class SlmFile {
public:
    SlmFile() = default;
    ~SlmFile() { close(); }

    SlmFile(const SlmFile&) = delete;
    SlmFile& operator=(const SlmFile&) = delete;

    void open(const std::filesystem::path& path, bool verify_sha256 = true) {
        close();
        path_ = path;
#ifdef _WIN32
        std::wstring wpath = path.wstring();
        hFile_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("Failed to open SLM file: " + path.string());
        }
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(hFile_, &sz) || sz.QuadPart < static_cast<LONGLONG>(sizeof(SlmHeader))) {
            close();
            throw std::runtime_error("SLM file too small or unreadable: " + path.string());
        }
        file_size_ = static_cast<uint64_t>(sz.QuadPart);
        hMap_ = CreateFileMappingW(hFile_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap_) {
            close();
            throw std::runtime_error("CreateFileMappingW failed for: " + path.string());
        }
        base_ = static_cast<const uint8_t*>(MapViewOfFile(hMap_, FILE_MAP_READ, 0, 0, 0));
        if (!base_) {
            close();
            throw std::runtime_error("MapViewOfFile failed for: " + path.string());
        }
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open SLM file: " + path.string());
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(SlmHeader))) {
            close();
            throw std::runtime_error("SLM file too small or unreadable: " + path.string());
        }
        file_size_ = static_cast<uint64_t>(st.st_size);
        void* mapped = ::mmap(nullptr, static_cast<size_t>(file_size_), PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped == MAP_FAILED) {
            close();
            throw std::runtime_error("mmap failed for SLM file: " + path.string());
        }
        mmap_ptr_ = mapped;
        base_ = static_cast<const uint8_t*>(mapped);
#endif
        std::memcpy(&header_, base_, sizeof(SlmHeader));
        if (std::memcmp(header_.magic, kSlmMagic, 8) != 0) {
            close();
            throw std::runtime_error("Invalid SLM magic (expected SLM1\\0\\0\\0\\0)");
        }
        if (header_.version != kSlmVersion) {
            close();
            throw std::runtime_error("Unsupported SLM version: " + std::to_string(header_.version));
        }
        if (header_.header_json_offset + header_.header_json_bytes > file_size_ ||
            header_.tensor_table_offset + header_.num_tensors * sizeof(SlmTensorEntry) > file_size_ ||
            header_.payload_offset + header_.payload_bytes != file_size_) {
            close();
            throw std::runtime_error("SLM header bounds mismatch / truncated file");
        }

        if (verify_sha256) {
            Sha256 sha;
            sha.update(base_, 224);
            sha.update(base_ + 256, static_cast<size_t>(file_size_ - 256));
            auto got = sha.digest();
            if (std::memcmp(got.data(), header_.file_sha256, 32) != 0) {
                std::string exp_hex = Sha256::to_hex(header_.file_sha256);
                std::string got_hex = Sha256::to_hex(got.data());
                close();
                throw std::runtime_error(
                    "SLM SHA-256 checksum verification FAILED! expected=" + exp_hex + " got=" + got_hex);
            }
            sha256_verified_ = true;
        }

        header_json_.assign(reinterpret_cast<const char*>(base_ + header_.header_json_offset),
                            static_cast<size_t>(header_.header_json_bytes));

        const auto* entries = reinterpret_cast<const SlmTensorEntry*>(base_ + header_.tensor_table_offset);
        tensors_.reserve(static_cast<size_t>(header_.num_tensors));
        for (uint64_t i = 0; i < header_.num_tensors; ++i) {
            const auto& e = entries[i];
            if (e.offset < header_.payload_offset || e.offset + e.nbytes > file_size_) {
                close();
                throw std::runtime_error("SLM tensor entry out of bounds");
            }
            size_t nlen = 0;
            while (nlen < 64 && e.name[nlen] != '\0') ++nlen;
            TensorView tv;
            tv.name.assign(e.name, nlen);
            tv.dtype = static_cast<Dtype>(e.dtype);
            tv.ndims = e.ndims;
            for (int d = 0; d < 4; ++d) tv.shape[d] = e.shape[d];
            tv.data = base_ + e.offset;
            tv.nbytes = e.nbytes;
            tensors_.emplace(tv.name, tv);
        }
    }

    void close() {
        tensors_.clear();
        header_json_.clear();
        sha256_verified_ = false;
#ifdef _WIN32
        if (base_) { UnmapViewOfFile(base_); base_ = nullptr; }
        if (hMap_) { CloseHandle(hMap_); hMap_ = nullptr; }
        if (hFile_ != INVALID_HANDLE_VALUE) { CloseHandle(hFile_); hFile_ = INVALID_HANDLE_VALUE; }
#else
        if (mmap_ptr_ && file_size_ > 0) {
            ::munmap(mmap_ptr_, static_cast<size_t>(file_size_));
            mmap_ptr_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        base_ = nullptr;
#endif
        file_size_ = 0;
    }

    const SlmHeader& header() const { return header_; }
    const std::string& header_json() const { return header_json_; }
    uint64_t file_size() const { return file_size_; }
    bool sha256_verified() const { return sha256_verified_; }
    std::string sha256_hex() const { return Sha256::to_hex(header_.file_sha256); }

    bool has_qk_norm() const { return (header_.flags & kFlagHasQkNorm) != 0u; }
    bool has_tied_embeddings() const { return (header_.flags & kFlagTiedEmbeddings) != 0u; }
    bool has_ezkv() const { return (header_.flags & kFlagHasEzKv) != 0u; }
    uint32_t q_dim() const { return header_.num_q_heads * header_.head_dim; }
    uint32_t kv_dim() const { return header_.num_kv_heads * header_.head_dim; }

    // Lightweight zero-dep lookup of `"model_type": "<value>"` inside header_json_.
    std::string model_type() const {
        const std::string key = "\"model_type\"";
        size_t pos = header_json_.find(key);
        if (pos == std::string::npos) return {};
        pos += key.size();
        while (pos < header_json_.size() &&
               (header_json_[pos] == ' ' || header_json_[pos] == '\t' ||
                header_json_[pos] == '\r' || header_json_[pos] == '\n')) {
            ++pos;
        }
        if (pos >= header_json_.size() || header_json_[pos] != ':') return {};
        ++pos;
        while (pos < header_json_.size() &&
               (header_json_[pos] == ' ' || header_json_[pos] == '\t' ||
                header_json_[pos] == '\r' || header_json_[pos] == '\n')) {
            ++pos;
        }
        if (pos >= header_json_.size() || header_json_[pos] != '"') return {};
        ++pos;
        std::string out;
        while (pos < header_json_.size() && header_json_[pos] != '"') {
            if (header_json_[pos] == '\\' && pos + 1 < header_json_.size()) {
                ++pos;
            }
            out.push_back(header_json_[pos++]);
        }
        return out;
    }

    bool is_qwen3() const {
        const std::string mt = model_type();
        return mt == "qwen3" || has_qk_norm();
    }

    std::string lm_head_tensor_name() const {
        if (has_tensor("lm_head.weight")) return "lm_head.weight";
        if (has_tied_embeddings() && has_tensor("embed_tokens.weight")) return "embed_tokens.weight";
        return "lm_head.weight";
    }

    const TensorView& get_lm_head_tensor() const {
        return get_tensor(lm_head_tensor_name());
    }

    bool has_tensor(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }

    const TensorView& get_tensor(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("Missing required SLM tensor: " + name);
        }
        return it->second;
    }

    const TensorView* find_tensor(const std::string& name) const {
        auto it = tensors_.find(name);
        return (it == tensors_.end()) ? nullptr : &it->second;
    }

private:
    std::filesystem::path path_;
    SlmHeader header_{};
    std::string header_json_;
    uint64_t file_size_ = 0;
    bool sha256_verified_ = false;
    const uint8_t* base_ = nullptr;
    std::unordered_map<std::string, TensorView> tensors_;
#ifdef _WIN32
    HANDLE hFile_ = INVALID_HANDLE_VALUE;
    HANDLE hMap_ = nullptr;
#else
    int fd_ = -1;
    void* mmap_ptr_ = nullptr;
#endif
};

// ============================================================================
// SphereLUT v2.3 x EZ-Lattice `.ezkv` v1 Binary Sidecar & Exact Codec Helpers
// ============================================================================
static constexpr char kEzKvMagic[8] = {'E', 'Z', 'K', 'V', '1', '\0', '\0', '\0'};
static constexpr uint32_t kEzKvVersion = 1u;
static constexpr uint32_t kEzKvProfile2_64B = 1u;
static constexpr uint32_t kEzKvProfile3_96B = 2u;

#pragma pack(push, 1)
struct EzKvHeader {
    char magic[8];
    uint32_t version;
    uint32_t profile_id;
    uint32_t num_layers;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t sink_tokens;
    uint32_t recency_tokens;
    uint32_t flags;
    uint8_t model_sha256_prefix[16];
    uint8_t reserved[8];
};
static_assert(sizeof(EzKvHeader) == 64, "EzKvHeader must be exactly 64 bytes");
#pragma pack(pop)

inline int ezkv_recency_ring_size(int recency_tokens) {
    if (recency_tokens <= 0) return 0;
    // Guarantee ring >= recency_tokens + 128 (max WMMA prefill chunk BT=128) and power-of-2
    // so batched prefill & up to (ring - recency_tokens) prefix-cache rollbacks have 0 collisions!
    int need = recency_tokens + 128;
    int ring = 128;
    while (ring < need) ring <<= 1;
    return ring;
}

inline uint8_t ezkv_f32_to_ue5m3(float x) {
    if (!(x > 0.0f)) return 0u;
    uint32_t bits = std::bit_cast<uint32_t>(x);
    int32_t exp_f32 = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant_f32 = bits & 0x7FFFFFu;
    int32_t mant_round = static_cast<int32_t>((mant_f32 + 0x80000u) >> 20);
    if (mant_round >= 8) {
        mant_round = 0;
        exp_f32 += 1;
    }
    int32_t e_code = exp_f32 + 19;
    if (e_code <= 0) return 0u;
    if (e_code >= 31) return 0xFFu;
    return static_cast<uint8_t>((static_cast<uint32_t>(e_code) << 3) | (static_cast<uint32_t>(mant_round) & 7u));
}

inline float ezkv_ue5m3_to_f32(uint8_t c) {
    if (c == 0u) return 0.0f;
    uint32_t cu = static_cast<uint32_t>(c);
    uint32_t e = (cu >> 3) & 0x1Fu;
    uint32_t m = cu & 7u;
    uint32_t f_bits = ((e + 108u) << 23) | (m << 20);
    return std::bit_cast<float>(f_bits);
}

inline const std::array<float, 8>& ezkv_c0_nv_e8() {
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

inline void ezkv_d8_cvp_8(const float x[8], float q[8]) {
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
            float ad = std::fabs(diff[i]);
            if (ad > best_ad) {
                best_ad = ad;
                best_j = i;
            }
        }
        q[best_j] += (diff[best_j] >= 0.0f) ? 1.0f : -1.0f;
    }
}

inline void ezkv_e8_cvp_8(const float x[8], float out[8]) {
    float q0[8], q1[8], x_half[8];
    ezkv_d8_cvp_8(x, q0);
    for (int i = 0; i < 8; ++i) x_half[i] = x[i] - 0.5f;
    ezkv_d8_cvp_8(x_half, q1);
    float d0 = 0.0f, d1 = 0.0f;
    for (int i = 0; i < 8; ++i) {
        q1[i] += 0.5f;
        float e0 = x[i] - q0[i];
        float e1 = x[i] - q1[i];
        d0 += e0 * e0;
        d1 += e1 * e1;
    }
    const float* pick = (d0 <= d1) ? q0 : q1;
    for (int i = 0; i < 8; ++i) out[i] = pick[i];
}

inline uint16_t ezkv_nv_e8_encode_8(const float x_norm[8], float out_pt[8]) {
    const auto& c0 = ezkv_c0_nv_e8();
    float in_u[8], u[8], scaled[8], qc[8];
    for (int i = 0; i < 8; ++i) in_u[i] = x_norm[i] + c0[i];
    ezkv_e8_cvp_8(in_u, u);
    for (int i = 0; i < 8; ++i) scaled[i] = (u[i] - c0[i]) * 0.25f;
    ezkv_e8_cvp_8(scaled, qc);
    bool ov = false;
    for (int i = 0; i < 8; ++i) {
        if (std::fabs(qc[i]) > 1e-4f) { ov = true; break; }
    }
    if (ov) {
        float lo = 0.0f, hi = 1.0f;
        float best_u[8];
        ezkv_e8_cvp_8(c0.data(), best_u);
        for (int it = 0; it < 7; ++it) {
            float mid = 0.5f * (lo + hi);
            float try_in[8], u_try[8], qc_try[8];
            for (int i = 0; i < 8; ++i) try_in[i] = x_norm[i] * mid + c0[i];
            ezkv_e8_cvp_8(try_in, u_try);
            for (int i = 0; i < 8; ++i) scaled[i] = (u_try[i] - c0[i]) * 0.25f;
            ezkv_e8_cvp_8(scaled, qc_try);
            bool bad = false;
            for (int i = 0; i < 8; ++i) {
                if (std::fabs(qc_try[i]) > 1e-4f) { bad = true; break; }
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

    // Closed-form exact B_E8^-1 @ u mod 4 (matches nv_e8_encode_lane8 & B_E8_INV_F64)
    float suf = 0.0f;
    float u7 = u[7];
    uint16_t code = 0;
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

inline void ezkv_nv_e8_decode_8(uint16_t code, float out_pt[8]) {
    const auto& c0 = ezkv_c0_nv_e8();
    float k[8];
    for (int j = 0; j < 8; ++j) k[j] = static_cast<float>((code >> (2 * j)) & 3u);
    float h7 = 0.5f * k[7];
    float up[8];
    up[0] = 2.0f * k[0] - k[1] + h7;
    for (int j = 1; j < 6; ++j) up[j] = k[j] - k[j + 1] + h7;
    up[6] = k[6] + h7;
    up[7] = h7;
    float scaled[8], qc[8];
    for (int j = 0; j < 8; ++j) scaled[j] = (up[j] - c0[j]) * 0.25f;
    ezkv_e8_cvp_8(scaled, qc);
    for (int j = 0; j < 8; ++j) out_pt[j] = up[j] - 4.0f * qc[j] - c0[j];
}

// Deterministic 256 x 8 E8Q codebook (240 E8 roots + 16 signed axes), bit-exact to ezkv_codec.py
inline const std::vector<float>& ezkv_e8q_codebook() {
    static const std::vector<float> kCb = []() {
        std::vector<float> cb;
        cb.reserve(256 * 8);
        const float inv_s2 = static_cast<float>(1.0 / std::sqrt(2.0));
        const float inv_s8 = static_cast<float>(1.0 / std::sqrt(8.0));
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                for (float si : {-1.0f, 1.0f}) {
                    for (float sj : {-1.0f, 1.0f}) {
                        float v[8] = {};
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
                float v[8] = {};
                v[i] = s;
                cb.insert(cb.end(), v, v + 8);
            }
        }
        return cb;
    }();
    return kCb;
}

// Deterministic 65,536 x uint32 packed signed-4-bit NV-E8 decode LUT (256 KiB; 0.0 error!)
inline const std::vector<uint32_t>& ezkv_nve8_lut_u32() {
    static const std::vector<uint32_t> kLut = []() {
        const auto& c0 = ezkv_c0_nv_e8();
        std::vector<uint32_t> lut(65536, 0u);
        for (uint32_t code = 0; code < 65536u; ++code) {
            float pt[8];
            ezkv_nv_e8_decode_8(static_cast<uint16_t>(code), pt);
            uint32_t pk = 0u;
            for (int j = 0; j < 8; ++j) {
                float u = pt[j] + c0[j];
                int32_t q2 = static_cast<int32_t>(std::floor(2.0f * u + 0.5f));
                pk |= (static_cast<uint32_t>(q2) & 0xFu) << (4 * j);
            }
            lut[code] = pk;
        }
        return lut;
    }();
    return kLut;
}

inline int32_t ezkv_s4_unpack(uint32_t pk, int sub) {
    uint32_t nib = (pk >> (sub * 4)) & 0xFu;
    return (nib & 8u) ? static_cast<int32_t>(nib | 0xFFFFFFF0u) : static_cast<int32_t>(nib);
}

struct EzKvCalibration {
    uint32_t profile_id = kEzKvProfile2_64B;
    uint32_t num_layers = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 128;
    uint32_t sink_tokens = 4;
    uint32_t recency_tokens = 64;
    uint32_t flags = 0;
    std::array<uint8_t, 16> model_sha256_prefix{};

    std::vector<float> mu_k_pre;        // [L, Hkv, 128]
    std::vector<uint8_t> perm_pairs;    // [L, Hkv, 64]
    std::vector<uint8_t> top_pair_count;// [L, Hkv]
    std::vector<float> ood_cap_scale;   // [L, Hkv]

    void validate(const SlmHeader& slm_hdr) const {
        if (profile_id != kEzKvProfile2_64B) {
            throw std::runtime_error(
                "Unsupported EZKV profile_id=" + std::to_string(profile_id) +
                " (runtime locks profile_id=1 ezlattice2_64B)");
        }
        if (head_dim != 128u || slm_hdr.head_dim != 128u) {
            throw std::runtime_error("EZ-Lattice KV requires head_dim == 128");
        }
        if (num_layers != slm_hdr.num_layers || num_kv_heads != slm_hdr.num_kv_heads) {
            throw std::runtime_error(
                "EZKV shape mismatch vs .slm: ezkv=(" + std::to_string(num_layers) + "," +
                std::to_string(num_kv_heads) + ") != slm=(" + std::to_string(slm_hdr.num_layers) + "," +
                std::to_string(slm_hdr.num_kv_heads) + ")");
        }
        const size_t lh = static_cast<size_t>(num_layers) * num_kv_heads;
        if (mu_k_pre.size() != lh * 128u || perm_pairs.size() != lh * 64u ||
            top_pair_count.size() != lh || ood_cap_scale.size() != lh) {
            throw std::runtime_error("EZKV internal buffer size mismatch");
        }
        for (float v : mu_k_pre) {
            if (!std::isfinite(v)) throw std::runtime_error("EZKV non-finite mu_k_pre value");
        }
        for (float v : ood_cap_scale) {
            if (!std::isfinite(v)) throw std::runtime_error("EZKV non-finite ood_cap_scale value");
        }
        // Fail-closed bijection check on every perm_pairs[l, h, 0..63]
        for (size_t idx = 0; idx < lh; ++idx) {
            uint64_t seen_mask = 0ULL;
            const uint8_t* row = perm_pairs.data() + idx * 64u;
            for (int j = 0; j < 64; ++j) {
                if (row[j] >= 64u) {
                    throw std::runtime_error("EZKV perm_pairs value out of range [0..63]");
                }
                seen_mask |= (1ULL << row[j]);
            }
            if (seen_mask != 0xFFFFFFFFFFFFFFFFULL) {
                throw std::runtime_error("EZKV perm_pairs row is not a bijection on 0..63");
            }
        }
    }

    static EzKvCalibration load_from_file(const std::filesystem::path& path, const SlmFile& slm) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            throw std::runtime_error("Failed to open .ezkv sidecar file: " + path.string());
        }
        std::streamoff sz_off = ifs.tellg();
        if (sz_off < static_cast<std::streamoff>(sizeof(EzKvHeader) + 32)) {
            throw std::runtime_error("Truncated .ezkv sidecar file: " + path.string());
        }
        const size_t total_bytes = static_cast<size_t>(sz_off);
        std::vector<uint8_t> blob(total_bytes);
        ifs.seekg(0);
        if (!ifs.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(total_bytes))) {
            throw std::runtime_error("Failed to read .ezkv sidecar file: " + path.string());
        }

        const size_t body_bytes = total_bytes - 32u;
        Sha256 sha;
        sha.update(blob.data(), body_bytes);
        auto got_sha = sha.digest();
        if (std::memcmp(got_sha.data(), blob.data() + body_bytes, 32) != 0) {
            throw std::runtime_error("EZKV integrity error: trailing SHA-256 mismatch (corrupt or tampered sidecar)");
        }

        EzKvHeader hdr{};
        std::memcpy(&hdr, blob.data(), sizeof(EzKvHeader));
        if (std::memcmp(hdr.magic, kEzKvMagic, 8) != 0) {
            throw std::runtime_error("Invalid EZKV magic (expected EZKV1\\0\\0\\0)");
        }
        if (hdr.version != kEzKvVersion) {
            throw std::runtime_error("Unsupported EZKV version: " + std::to_string(hdr.version));
        }

        const auto& slm_hdr = slm.header();
        if (std::memcmp(hdr.model_sha256_prefix, slm_hdr.file_sha256, 16) != 0) {
            throw std::runtime_error(
                "EZKV model_sha256_prefix mismatch: sidecar does not match loaded .slm checkpoint");
        }

        if (hdr.head_dim != 128u || hdr.num_layers == 0u || hdr.num_kv_heads == 0u) {
            throw std::runtime_error("Invalid EZKV header dimensions");
        }
        const uint64_t lh = static_cast<uint64_t>(hdr.num_layers) * static_cast<uint64_t>(hdr.num_kv_heads);
        const uint64_t half = static_cast<uint64_t>(hdr.head_dim) / 2u;
        const uint64_t n_mu = lh * hdr.head_dim * sizeof(float);
        const uint64_t n_perm = lh * half;
        const uint64_t n_top = lh;
        const uint64_t n_cap = lh * sizeof(float);
        const uint64_t expected_body = sizeof(EzKvHeader) + n_mu + n_perm + n_top + n_cap;
        if (body_bytes != expected_body) {
            throw std::runtime_error("EZKV payload size mismatch");
        }

        EzKvCalibration c;
        c.profile_id = hdr.profile_id;
        c.num_layers = hdr.num_layers;
        c.num_kv_heads = hdr.num_kv_heads;
        c.head_dim = hdr.head_dim;
        c.sink_tokens = hdr.sink_tokens;
        c.recency_tokens = hdr.recency_tokens;
        c.flags = hdr.flags;
        std::memcpy(c.model_sha256_prefix.data(), hdr.model_sha256_prefix, 16);

        size_t off = sizeof(EzKvHeader);
        c.mu_k_pre.resize(static_cast<size_t>(lh * hdr.head_dim));
        std::memcpy(c.mu_k_pre.data(), blob.data() + off, static_cast<size_t>(n_mu));
        off += static_cast<size_t>(n_mu);

        c.perm_pairs.resize(static_cast<size_t>(n_perm));
        std::memcpy(c.perm_pairs.data(), blob.data() + off, static_cast<size_t>(n_perm));
        off += static_cast<size_t>(n_perm);

        c.top_pair_count.resize(static_cast<size_t>(n_top));
        std::memcpy(c.top_pair_count.data(), blob.data() + off, static_cast<size_t>(n_top));
        off += static_cast<size_t>(n_top);

        c.ood_cap_scale.resize(static_cast<size_t>(lh));
        std::memcpy(c.ood_cap_scale.data(), blob.data() + off, static_cast<size_t>(n_cap));

        c.validate(slm_hdr);
        return c;
    }

    static EzKvCalibration load_from_slm(const SlmFile& slm) {
        if (!slm.has_ezkv()) {
            throw std::runtime_error("SLM file lacks embedded EZ-Lattice KV metadata (kFlagHasEzKv not set)");
        }
        const auto& slm_hdr = slm.header();
        EzKvCalibration c;
        c.num_layers = slm_hdr.num_layers;
        c.num_kv_heads = slm_hdr.num_kv_heads;
        c.head_dim = slm_hdr.head_dim;
        c.profile_id = kEzKvProfile2_64B;
        c.sink_tokens = 4;
        c.recency_tokens = 64;
        c.flags = 0;
        std::memcpy(c.model_sha256_prefix.data(), slm_hdr.file_sha256, 16);

        if (const auto* cfg_tv = slm.find_tensor("ezkv.config")) {
            if (cfg_tv->dtype != Dtype::I32 || cfg_tv->numel() < 4) {
                throw std::runtime_error("Malformed embedded ezkv.config tensor");
            }
            const int32_t* cfg_i = reinterpret_cast<const int32_t*>(cfg_tv->data);
            c.profile_id = static_cast<uint32_t>(cfg_i[0]);
            c.sink_tokens = static_cast<uint32_t>(cfg_i[1]);
            c.recency_tokens = static_cast<uint32_t>(cfg_i[2]);
            c.flags = static_cast<uint32_t>(cfg_i[3]);
        }

        const size_t lh = static_cast<size_t>(c.num_layers) * c.num_kv_heads;
        c.mu_k_pre.resize(lh * 128u);
        c.perm_pairs.resize(lh * 64u);
        c.top_pair_count.assign(lh, 8u);
        c.ood_cap_scale.assign(lh, 1e6f);

        for (uint32_t l = 0; l < c.num_layers; ++l) {
            std::string pfx = "L" + std::to_string(l) + ".";
            const auto& mu_tv = slm.get_tensor(pfx + "ezkv_mu_k");
            const auto& pm_tv = slm.get_tensor(pfx + "ezkv_perm_pairs");
            if (mu_tv.dtype != Dtype::F32 || mu_tv.numel() != static_cast<uint64_t>(c.num_kv_heads) * 128u) {
                throw std::runtime_error("Malformed embedded " + pfx + "ezkv_mu_k tensor");
            }
            if (pm_tv.dtype != Dtype::U8 || pm_tv.numel() != static_cast<uint64_t>(c.num_kv_heads) * 64u) {
                throw std::runtime_error("Malformed embedded " + pfx + "ezkv_perm_pairs tensor");
            }
            std::memcpy(c.mu_k_pre.data() + static_cast<size_t>(l) * c.num_kv_heads * 128u,
                        mu_tv.data, static_cast<size_t>(mu_tv.nbytes));
            std::memcpy(c.perm_pairs.data() + static_cast<size_t>(l) * c.num_kv_heads * 64u,
                        pm_tv.data, static_cast<size_t>(pm_tv.nbytes));
            if (const auto* meta_tv = slm.find_tensor(pfx + "ezkv_meta")) {
                if (meta_tv->dtype != Dtype::F32 || meta_tv->numel() != static_cast<uint64_t>(c.num_kv_heads) * 2u) {
                    throw std::runtime_error("Malformed embedded " + pfx + "ezkv_meta tensor");
                }
                const float* mp = reinterpret_cast<const float*>(meta_tv->data);
                for (uint32_t h = 0; h < c.num_kv_heads; ++h) {
                    c.top_pair_count[static_cast<size_t>(l) * c.num_kv_heads + h] =
                        static_cast<uint8_t>(std::clamp(std::lrintf(mp[h * 2 + 0]), 0L, 64L));
                    c.ood_cap_scale[static_cast<size_t>(l) * c.num_kv_heads + h] = mp[h * 2 + 1];
                }
            }
        }
        c.validate(slm_hdr);
        return c;
    }

    static EzKvCalibration resolve(const SlmFile& slm, const std::string& sidecar_path) {
        if (!sidecar_path.empty()) {
            return load_from_file(std::filesystem::path(sidecar_path), slm);
        }
        if (slm.has_ezkv()) {
            return load_from_slm(slm);
        }
        throw std::runtime_error(
            "--kv-mode ezlattice requires --kv-calib <file.ezkv> or an .slm with embedded kFlagHasEzKv");
    }
};

}  // namespace slm
