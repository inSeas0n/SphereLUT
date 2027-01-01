// SphereLUT ARMv9.3 SVE2 (svtbl) + SME2 (Dual-Packed 2x16D K(4) BMOPA & INT8 SMOPA)
// Formally certified by lean/Armv9SphereLutSme2Proof.lean (Lean 4.36.0, 0 sorryAx).
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#include <setjmp.h>
#include <signal.h>
#if defined(__ARM_FEATURE_SVE2)
#include <arm_sve.h>
#endif
#endif

namespace {

inline constexpr std::array<std::uint16_t, 8> kKerdockNr16CosetMasks = {
    0x0000u, 0x6AC0u, 0xC6A0u, 0x24E8u, 0x7228u, 0xB848u, 0x1E88u, 0x5C60u
};

inline std::uint64_t splitmix64(std::uint64_t& s) noexcept {
    std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline std::uint64_t fnv1a_u64(std::uint64_t h, std::uint64_t x) noexcept {
    return (h ^ x) * 0x100000001b3ULL;
}

inline std::uint16_t k4_codeword_bits16(std::uint8_t s, std::uint8_t r, std::uint8_t j) noexcept {
    std::uint16_t mask = kKerdockNr16CosetMasks[r & 7u];
    std::uint16_t bits = 0;
    for (int x = 0; x < 16; ++x) {
        int qbit = (mask >> x) & 1;
        int lbit = __builtin_parity(static_cast<unsigned>(j & x));
        int bit = (s ^ qbit ^ lbit) & 1;
        bits |= static_cast<std::uint16_t>(bit << x);
    }
    return bits;
}

inline std::int32_t scalar_bipolar_dot16(std::uint16_t a, std::uint16_t b) noexcept {
    int hd = __builtin_popcount(static_cast<unsigned>(a ^ b) & 0xFFFFu);
    return 16 - 2 * hd;
}

inline void lut16_scalar(const std::uint8_t* idx, const std::int8_t lut[16], std::int32_t* out, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        std::int32_t acc = 0;
        const std::uint8_t* p = idx + i * 16;
        for (int j = 0; j < 16; ++j) acc += lut[p[j] & 15u];
        out[i] = acc;
    }
}

inline void lut16_sve2(const std::uint8_t* idx, const std::int8_t lut[16], std::int32_t* out, std::size_t n) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE2)
    svbool_t pg16 = svwhilelt_b8(0u, 16u);
    svint8_t vlut = svld1_s8(pg16, lut);
    for (std::size_t i = 0; i < n; ++i) {
        svuint8_t vidx = svld1_u8(pg16, idx + i * 16);
        out[i] = static_cast<std::int32_t>(svaddv_s8(pg16, svtbl_s8(vlut, vidx)));
    }
#else
    lut16_scalar(idx, lut, out, n);
#endif
}

inline void k4_dual_tile16x16_scalar(
    const std::uint32_t* a_blk,
    const std::uint32_t* b_blk,
    std::size_t n_blk,
    std::int32_t out_dots[256]) noexcept {
    for (std::size_t r = 0; r < 16; ++r) {
        for (std::size_t c = 0; c < 16; ++c) {
            std::int32_t acc = 0;
            for (std::size_t k = 0; k < n_blk; ++k) {
                std::uint32_t av = a_blk[k * 16 + r];
                std::uint32_t bv = b_blk[k * 16 + c];
                acc += scalar_bipolar_dot16(static_cast<std::uint16_t>(av & 0xFFFFu),
                                            static_cast<std::uint16_t>(bv & 0xFFFFu));
                acc += scalar_bipolar_dot16(static_cast<std::uint16_t>(av >> 16),
                                            static_cast<std::uint16_t>(bv >> 16));
            }
            out_dots[r * 16 + c] = acc;
        }
    }
}

// INT8 tile reference matching SME2 SMOPA layout: a_blk[k][16][4], b_blk[k][16][4] (16x16 dot of length 4*n_k)
inline void smopa_int8_tile16x16_scalar(
    const std::int8_t* a_blk,
    const std::int8_t* b_blk,
    std::size_t n_k,
    std::int32_t out_dots[256]) noexcept {
    for (std::size_t r = 0; r < 16; ++r) {
        for (std::size_t c = 0; c < 16; ++c) {
            std::int32_t acc = 0;
            for (std::size_t k = 0; k < n_k; ++k) {
                const std::int8_t* ap = a_blk + k * 64 + r * 4;
                const std::int8_t* bp = b_blk + k * 64 + c * 4;
                acc += static_cast<std::int32_t>(ap[0]) * bp[0] +
                       static_cast<std::int32_t>(ap[1]) * bp[1] +
                       static_cast<std::int32_t>(ap[2]) * bp[2] +
                       static_cast<std::int32_t>(ap[3]) * bp[3];
            }
            out_dots[r * 16 + c] = acc;
        }
    }
}

#if defined(__aarch64__)
sigjmp_buf g_sme_jmp;
void sme_sigill(int) { siglongjmp(g_sme_jmp, 1); }

bool has_sme2_svl64() noexcept {
    static const bool supported = []() noexcept {
        struct sigaction sa{}, old{};
        sa.sa_handler = sme_sigill;
        sigaction(SIGILL, &sa, &old);
        if (sigsetjmp(g_sme_jmp, 1) != 0) {
            sigaction(SIGILL, &old, nullptr);
            return false;
        }
        std::uint64_t svl = 0;
        __asm__ volatile(".arch_extension sme\n rdsvl %0, #1" : "=r"(svl));
        sigaction(SIGILL, &old, nullptr);
        return svl == 64ULL;
    }();
    return supported;
}

// Lean Theorem 1 (`dual_packed_k4_bmopa32_exact`): exact zero-waste 2*bmopa - 32*n_blk.
__attribute__((noinline)) bool k4_dual_tile16x16_bmopa_sme2(
    const std::uint32_t* a_blk,
    const std::uint32_t* b_blk,
    std::size_t n_blk,
    std::int32_t out_dots[256]) noexcept {
    if (!has_sme2_svl64()) {
        k4_dual_tile16x16_scalar(a_blk, b_blk, n_blk, out_dots);
        return false;
    }
    alignas(64) std::int32_t raw_tile[256];
    const std::uint32_t* ap = a_blk;
    const std::uint32_t* bp = b_blk;
    std::int32_t* op = raw_tile;
    std::size_t rem = n_blk;

    __asm__ volatile(
        ".arch_extension sme\n"
        ".arch_extension sme2\n"
        "smstart\n"
        "ptrue p0.s\n"
        "zero {za}\n"
        "cbz %[rem], 2f\n"
        "1:\n"
        "ld1w {z0.s}, p0/z, [%[ap]]\n"
        "ld1w {z1.s}, p0/z, [%[bp]]\n"
        "bmopa za0.s, p0/m, p0/m, z0.s, z1.s\n"
        "add %[ap], %[ap], #64\n"
        "add %[bp], %[bp], #64\n"
        "subs %[rem], %[rem], #1\n"
        "b.ne 1b\n"
        "2:\n"
        "mov w12, #0\n"
        "3:\n"
        "st1w {za0h.s[w12, 0]}, p0, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 3b\n"
        "smstop\n"
        : [ap] "+r"(ap), [bp] "+r"(bp), [op] "+r"(op), [rem] "+r"(rem)
        :
        : "x12", "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
          "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7",
          "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15");

    const std::int32_t bias = 32 * static_cast<std::int32_t>(n_blk);
    for (std::size_t i = 0; i < 256; ++i) out_dots[i] = 2 * raw_tile[i] - bias;
    return true;
}

__attribute__((noinline)) bool smopa_int8_tile16x16_sme2(
    const std::int8_t* a_blk,
    const std::int8_t* b_blk,
    std::size_t n_k,
    std::int32_t out_dots[256]) noexcept {
    if (!has_sme2_svl64()) {
        smopa_int8_tile16x16_scalar(a_blk, b_blk, n_k, out_dots);
        return false;
    }
    const std::int8_t* ap = a_blk;
    const std::int8_t* bp = b_blk;
    std::int32_t* op = out_dots;
    std::size_t rem = n_k;

    __asm__ volatile(
        ".arch_extension sme\n"
        ".arch_extension sme2\n"
        "smstart\n"
        "ptrue p0.b\n"
        "ptrue p1.s\n"
        "zero {za}\n"
        "cbz %[rem], 2f\n"
        "1:\n"
        "ld1b {z0.b}, p0/z, [%[ap]]\n"
        "ld1b {z1.b}, p0/z, [%[bp]]\n"
        "smopa za0.s, p0/m, p0/m, z0.b, z1.b\n"
        "add %[ap], %[ap], #64\n"
        "add %[bp], %[bp], #64\n"
        "subs %[rem], %[rem], #1\n"
        "b.ne 1b\n"
        "2:\n"
        "mov w12, #0\n"
        "3:\n"
        "st1w {za0h.s[w12, 0]}, p1, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 3b\n"
        "smstop\n"
        : [ap] "+r"(ap), [bp] "+r"(bp), [op] "+r"(op), [rem] "+r"(rem)
        :
        : "x12", "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
          "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7",
          "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15");
    return true;
}
#else
bool k4_dual_tile16x16_bmopa_sme2(const std::uint32_t* a, const std::uint32_t* b, std::size_t n, std::int32_t out[256]) noexcept {
    k4_dual_tile16x16_scalar(a, b, n, out);
    return false;
}
bool smopa_int8_tile16x16_sme2(const std::int8_t* a, const std::int8_t* b, std::size_t n, std::int32_t out[256]) noexcept {
    smopa_int8_tile16x16_scalar(a, b, n, out);
    return false;
}
#endif

}  // namespace

int main() {
    constexpr std::size_t N = 100000;
    constexpr int REPS_LUT = 200;
    constexpr std::size_t N_K4_BLK = 64;   // 64 * 32D = 2048D Dual-Packed K(4)
    constexpr std::size_t N_INT8_K = 128;  // 128 * 4 = 512D INT8
    constexpr int REPS_TILE = 30000;

    std::uint64_t rng = 0x202612315f310001ULL;
    std::vector<std::uint8_t> idx(N * 16);
    std::vector<std::int32_t> lut_s(N), lut_v(N);
    for (std::size_t i = 0; i < N * 16; ++i) idx[i] = static_cast<std::uint8_t>(splitmix64(rng) & 15u);
    const std::int8_t lut16[16] = {-120, -95, -72, -51, -33, -18, -7, -1, 1, 7, 18, 33, 51, 72, 95, 120};

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS_LUT; ++r) lut16_scalar(idx.data(), lut16, lut_s.data(), N);
    double dt_lut_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    auto t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS_LUT; ++r) lut16_sve2(idx.data(), lut16, lut_v.data(), N);
    double dt_lut_v = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

    std::uint64_t lut_mismatches = 0, chk_lut = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < N; ++i) {
        if (lut_s[i] != lut_v[i]) ++lut_mismatches;
        chk_lut = fnv1a_u64(chk_lut, static_cast<std::uint64_t>(static_cast<std::uint32_t>(lut_s[i])));
    }

    // Dual-Packed 2x16D K(4) SME2 BMOPA (zero padding waste!)
    alignas(64) std::uint32_t k4_a[N_K4_BLK * 16];
    alignas(64) std::uint32_t k4_b[N_K4_BLK * 16];
    for (std::size_t i = 0; i < N_K4_BLK * 16; ++i) {
        std::uint64_t w = splitmix64(rng);
        std::uint16_t a0 = k4_codeword_bits16(w & 1u, (w >> 1) & 7u, (w >> 4) & 15u);
        std::uint16_t a1 = k4_codeword_bits16((w >> 8) & 1u, (w >> 9) & 7u, (w >> 12) & 15u);
        std::uint16_t b0 = k4_codeword_bits16((w >> 16) & 1u, (w >> 17) & 7u, (w >> 20) & 15u);
        std::uint16_t b1 = k4_codeword_bits16((w >> 24) & 1u, (w >> 25) & 7u, (w >> 28) & 15u);
        k4_a[i] = static_cast<std::uint32_t>(a0) | (static_cast<std::uint32_t>(a1) << 16);
        k4_b[i] = static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 16);
    }
    alignas(64) std::int32_t k4_s[256]{}, k4_v[256]{};
    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < 400; ++r) k4_dual_tile16x16_scalar(k4_a, k4_b, N_K4_BLK, k4_s);
    double dt_k4_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() / 400.0;

    bool sme_bmopa = k4_dual_tile16x16_bmopa_sme2(k4_a, k4_b, N_K4_BLK, k4_v);
    auto t3 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS_TILE; ++r) k4_dual_tile16x16_bmopa_sme2(k4_a, k4_b, N_K4_BLK, k4_v);
    double dt_k4_v = std::chrono::duration<double>(std::chrono::steady_clock::now() - t3).count() / REPS_TILE;

    std::uint64_t k4_mismatches = 0, chk_k4 = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < 256; ++i) {
        if (k4_s[i] != k4_v[i]) ++k4_mismatches;
        chk_k4 = fnv1a_u64(chk_k4, static_cast<std::uint64_t>(static_cast<std::uint32_t>(k4_s[i])));
    }

    // Real INT8 SME2 SMOPA tile
    alignas(64) std::int8_t i8_a[N_INT8_K * 64];
    alignas(64) std::int8_t i8_b[N_INT8_K * 64];
    for (std::size_t i = 0; i < N_INT8_K * 64; ++i) {
        i8_a[i] = static_cast<std::int8_t>((splitmix64(rng) & 0x7Fu) - 64);
        i8_b[i] = static_cast<std::int8_t>((splitmix64(rng) & 0x7Fu) - 64);
    }
    alignas(64) std::int32_t i8_s[256]{}, i8_v[256]{};
    auto t4 = std::chrono::steady_clock::now();
    for (int r = 0; r < 400; ++r) smopa_int8_tile16x16_scalar(i8_a, i8_b, N_INT8_K, i8_s);
    double dt_i8_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t4).count() / 400.0;

    bool sme_smopa = smopa_int8_tile16x16_sme2(i8_a, i8_b, N_INT8_K, i8_v);
    auto t5 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS_TILE; ++r) smopa_int8_tile16x16_sme2(i8_a, i8_b, N_INT8_K, i8_v);
    double dt_i8_v = std::chrono::duration<double>(std::chrono::steady_clock::now() - t5).count() / REPS_TILE;

    std::uint64_t i8_mismatches = 0, chk_i8 = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < 256; ++i) {
        if (i8_s[i] != i8_v[i]) ++i8_mismatches;
        chk_i8 = fnv1a_u64(chk_i8, static_cast<std::uint64_t>(static_cast<std::uint32_t>(i8_s[i])));
    }

    const double lut_s_mvps = (static_cast<double>(N) * REPS_LUT) / dt_lut_s / 1e6;
    const double lut_v_mvps = (static_cast<double>(N) * REPS_LUT) / dt_lut_v / 1e6;
    const double k4_gops = (256.0 * static_cast<double>(N_K4_BLK) * 32.0 * 2.0) / dt_k4_v / 1e9;
    const double i8_gops = (256.0 * static_cast<double>(N_INT8_K) * 4.0 * 2.0) / dt_i8_v / 1e9;

    std::printf("{\n");
#if defined(__aarch64__)
    std::printf("  \"arch\": \"aarch64\",\n");
#else
    std::printf("  \"arch\": \"x86_64\",\n");
#endif
    std::printf("  \"sme2_bmopa_active\": %s,\n", sme_bmopa ? "true" : "false");
    std::printf("  \"sme2_smopa_active\": %s,\n", sme_smopa ? "true" : "false");
    std::printf("  \"checksum_lut16_100k\": \"0x%016" PRIx64 "\",\n", chk_lut);
    std::printf("  \"checksum_k4_bmopa_2048d\": \"0x%016" PRIx64 "\",\n", chk_k4);
    std::printf("  \"checksum_int8_smopa_512d\": \"0x%016" PRIx64 "\",\n", chk_i8);
    std::printf("  \"lut16_mismatches\": %" PRIu64 ",\n", lut_mismatches);
    std::printf("  \"k4_bmopa_mismatches\": %" PRIu64 ",\n", k4_mismatches);
    std::printf("  \"int8_smopa_mismatches\": %" PRIu64 ",\n", i8_mismatches);
    std::printf("  \"lut16_scalar_mvps\": %.2f,\n", lut_s_mvps);
    std::printf("  \"lut16_sve2_mvps\": %.2f,\n", lut_v_mvps);
    std::printf("  \"k4_bmopa_2048d_gops\": %.2f,\n", k4_gops);
    std::printf("  \"k4_bmopa_speedup_vs_scalar\": %.2f,\n", dt_k4_s / dt_k4_v);
    std::printf("  \"int8_smopa_512d_gops\": %.2f,\n", i8_gops);
    std::printf("  \"int8_smopa_speedup_vs_scalar\": %.2f\n", dt_i8_s / dt_i8_v);
    std::printf("}\n");
    return (lut_mismatches == 0 && k4_mismatches == 0 && i8_mismatches == 0) ? 0 : 1;
}
