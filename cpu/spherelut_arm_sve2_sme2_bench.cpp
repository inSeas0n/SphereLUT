// SphereLUT ARMv9.3 SVE2 (svtbl) + SME2 (4-Tile ZA0..ZA3 Dual-Packed 2x16D K(4) BMOPA & INT8 SMOPA)
// Formally certified by lean/Armv9SphereLutSme2Proof.lean (Lean 4.36.0, 0 sorryAx).
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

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

inline std::vector<int> detect_sorted_online_cores() {
    std::vector<int> cores;
#if defined(__linux__)
    cpu_set_t orig{};
    if (sched_getaffinity(0, sizeof(orig), &orig) == 0) {
        std::vector<std::pair<std::uint64_t, int>> ranked;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &orig)) continue;
            cpu_set_t mask{};
            CPU_ZERO(&mask);
            CPU_SET(c, &mask);
            if (sched_setaffinity(0, sizeof(mask), &mask) == 0) {
                std::uint64_t freq = static_cast<std::uint64_t>(c);
                char path[128];
                std::snprintf(path, sizeof(path),
                              "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
                if (FILE* f = std::fopen(path, "r")) {
                    unsigned long long khz = 0;
                    if (std::fscanf(f, "%llu", &khz) == 1 && khz > 0) freq = khz;
                    std::fclose(f);
                }
                ranked.emplace_back(freq, c);
            }
        }
        sched_setaffinity(0, sizeof(orig), &orig);
        std::sort(ranked.begin(), ranked.end(),
                  [](const auto& a, const auto& b) {
                      return (a.first != b.first) ? (a.first > b.first) : (a.second > b.second);
                  });
        for (const auto& p : ranked) cores.push_back(p.second);
    }
#endif
    if (cores.empty()) {
        unsigned hw = std::thread::hardware_concurrency();
        int n = hw > 0 ? static_cast<int>(hw) : 1;
        for (int c = 0; c < n; ++c) cores.push_back(c);
    }
    return cores;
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

inline void k4_dual_tile16x64_scalar(
    const std::uint32_t* a_blk,
    const std::uint32_t* b_4tiles,
    std::size_t n_blk,
    std::int32_t out_dots[1024]) noexcept {
    const std::size_t stride = n_blk * 16;
    for (std::size_t t = 0; t < 4; ++t) {
        k4_dual_tile16x16_scalar(a_blk, b_4tiles + t * stride, n_blk, out_dots + t * 256);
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

inline void smopa_int8_tile16x64_scalar(
    const std::int8_t* a_blk,
    const std::int8_t* b_4tiles,
    std::size_t n_k,
    std::int32_t out_dots[1024]) noexcept {
    const std::size_t stride = n_k * 64;
    for (std::size_t t = 0; t < 4; ++t) {
        smopa_int8_tile16x16_scalar(a_blk, b_4tiles + t * stride, n_k, out_dots + t * 256);
    }
}

#if defined(__aarch64__)
thread_local sigjmp_buf g_sme_jmp;
void sme_sigill(int) { siglongjmp(g_sme_jmp, 1); }

bool probe_sme2_this_thread() noexcept {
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
}

bool has_sme2_svl64() noexcept {
    static const bool supported = probe_sme2_this_thread();
    return supported;
}

int probe_sme2_cores(const std::vector<int>& cores) noexcept {
#if defined(__linux__)
    cpu_set_t orig{};
    if (sched_getaffinity(0, sizeof(orig), &orig) != 0) return has_sme2_svl64() ? 1 : 0;
    int verified = 0;
    for (int c : cores) {
        cpu_set_t mask{};
        CPU_ZERO(&mask);
        CPU_SET(c, &mask);
        if (sched_setaffinity(0, sizeof(mask), &mask) == 0 && probe_sme2_this_thread()) {
            ++verified;
        }
    }
    sched_setaffinity(0, sizeof(orig), &orig);
    return verified;
#else
    (void)cores;
    return has_sme2_svl64() ? 1 : 0;
#endif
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

// 4-tile ZA0..ZA3 Dual-Packed K(4) 16x64 SME2 BMOPA kernel (4x ILP, 4:1 activation reuse).
__attribute__((noinline)) bool k4_dual_tile16x64_bmopa_sme2(
    const std::uint32_t* a_blk,
    const std::uint32_t* b_4tiles,
    std::size_t n_blk,
    std::int32_t out_dots[1024]) noexcept {
    if (!has_sme2_svl64()) {
        k4_dual_tile16x64_scalar(a_blk, b_4tiles, n_blk, out_dots);
        return false;
    }
    alignas(64) std::int32_t raw_tiles[1024];
    const std::size_t stride = n_blk * 16;
    const std::uint32_t* ap = a_blk;
    const std::uint32_t* b0 = b_4tiles;
    const std::uint32_t* b1 = b_4tiles + stride;
    const std::uint32_t* b2 = b_4tiles + 2 * stride;
    const std::uint32_t* b3 = b_4tiles + 3 * stride;
    std::int32_t* op = raw_tiles;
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
        "ld1w {z1.s}, p0/z, [%[b0]]\n"
        "bmopa za0.s, p0/m, p0/m, z0.s, z1.s\n"
        "ld1w {z2.s}, p0/z, [%[b1]]\n"
        "bmopa za1.s, p0/m, p0/m, z0.s, z2.s\n"
        "ld1w {z3.s}, p0/z, [%[b2]]\n"
        "bmopa za2.s, p0/m, p0/m, z0.s, z3.s\n"
        "ld1w {z4.s}, p0/z, [%[b3]]\n"
        "bmopa za3.s, p0/m, p0/m, z0.s, z4.s\n"
        "add %[ap], %[ap], #64\n"
        "add %[b0], %[b0], #64\n"
        "add %[b1], %[b1], #64\n"
        "add %[b2], %[b2], #64\n"
        "add %[b3], %[b3], #64\n"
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
        "mov w12, #0\n"
        "4:\n"
        "st1w {za1h.s[w12, 0]}, p0, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 4b\n"
        "mov w12, #0\n"
        "5:\n"
        "st1w {za2h.s[w12, 0]}, p0, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 5b\n"
        "mov w12, #0\n"
        "6:\n"
        "st1w {za3h.s[w12, 0]}, p0, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 6b\n"
        "smstop\n"
        : [ap] "+r"(ap), [b0] "+r"(b0), [b1] "+r"(b1), [b2] "+r"(b2), [b3] "+r"(b3),
          [op] "+r"(op), [rem] "+r"(rem)
        :
        : "x12", "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
          "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7",
          "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15");

    const std::int32_t bias = 32 * static_cast<std::int32_t>(n_blk);
    for (std::size_t i = 0; i < 1024; ++i) out_dots[i] = 2 * raw_tiles[i] - bias;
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

// 4-tile ZA0..ZA3 INT8 16x64 SME2 SMOPA kernel (4x ILP, 4:1 activation reuse).
__attribute__((noinline)) bool smopa_int8_tile16x64_sme2(
    const std::int8_t* a_blk,
    const std::int8_t* b_4tiles,
    std::size_t n_k,
    std::int32_t out_dots[1024]) noexcept {
    if (!has_sme2_svl64()) {
        smopa_int8_tile16x64_scalar(a_blk, b_4tiles, n_k, out_dots);
        return false;
    }
    const std::size_t stride = n_k * 64;
    const std::int8_t* ap = a_blk;
    const std::int8_t* b0 = b_4tiles;
    const std::int8_t* b1 = b_4tiles + stride;
    const std::int8_t* b2 = b_4tiles + 2 * stride;
    const std::int8_t* b3 = b_4tiles + 3 * stride;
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
        "ld1b {z1.b}, p0/z, [%[b0]]\n"
        "smopa za0.s, p0/m, p0/m, z0.b, z1.b\n"
        "ld1b {z2.b}, p0/z, [%[b1]]\n"
        "smopa za1.s, p0/m, p0/m, z0.b, z2.b\n"
        "ld1b {z3.b}, p0/z, [%[b2]]\n"
        "smopa za2.s, p0/m, p0/m, z0.b, z3.b\n"
        "ld1b {z4.b}, p0/z, [%[b3]]\n"
        "smopa za3.s, p0/m, p0/m, z0.b, z4.b\n"
        "add %[ap], %[ap], #64\n"
        "add %[b0], %[b0], #64\n"
        "add %[b1], %[b1], #64\n"
        "add %[b2], %[b2], #64\n"
        "add %[b3], %[b3], #64\n"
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
        "mov w12, #0\n"
        "4:\n"
        "st1w {za1h.s[w12, 0]}, p1, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 4b\n"
        "mov w12, #0\n"
        "5:\n"
        "st1w {za2h.s[w12, 0]}, p1, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 5b\n"
        "mov w12, #0\n"
        "6:\n"
        "st1w {za3h.s[w12, 0]}, p1, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 6b\n"
        "smstop\n"
        : [ap] "+r"(ap), [b0] "+r"(b0), [b1] "+r"(b1), [b2] "+r"(b2), [b3] "+r"(b3),
          [op] "+r"(op), [rem] "+r"(rem)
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
int probe_sme2_cores(const std::vector<int>&) noexcept { return 0; }
bool k4_dual_tile16x16_bmopa_sme2(const std::uint32_t* a, const std::uint32_t* b, std::size_t n, std::int32_t out[256]) noexcept {
    k4_dual_tile16x16_scalar(a, b, n, out);
    return false;
}
bool k4_dual_tile16x64_bmopa_sme2(const std::uint32_t* a, const std::uint32_t* b, std::size_t n, std::int32_t out[1024]) noexcept {
    k4_dual_tile16x64_scalar(a, b, n, out);
    return false;
}
bool smopa_int8_tile16x16_sme2(const std::int8_t* a, const std::int8_t* b, std::size_t n, std::int32_t out[256]) noexcept {
    smopa_int8_tile16x16_scalar(a, b, n, out);
    return false;
}
bool smopa_int8_tile16x64_sme2(const std::int8_t* a, const std::int8_t* b, std::size_t n, std::int32_t out[1024]) noexcept {
    smopa_int8_tile16x64_scalar(a, b, n, out);
    return false;
}
#endif

template <typename Fn>
double run_multicore_throughput(
    int n_threads,
    const std::vector<int>& sorted_cores,
    double ops_per_thread,
    Fn&& worker_fn) {
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        threads.emplace_back([&, t]() {
#if defined(__linux__)
            if (t < static_cast<int>(sorted_cores.size())) {
                cpu_set_t mask{};
                CPU_ZERO(&mask);
                CPU_SET(sorted_cores[static_cast<std::size_t>(t)], &mask);
                sched_setaffinity(0, sizeof(mask), &mask);
            }
#endif
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) {
            }
            worker_fn(t);
        });
    }
    while (ready.load(std::memory_order_acquire) < n_threads) {
        std::this_thread::yield();
    }
    const auto t0 = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);
    for (auto& th : threads) th.join();
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return (ops_per_thread * static_cast<double>(n_threads)) / dt;
}

}  // namespace

int main() {
    constexpr std::size_t N = 100000;
    constexpr int REPS_LUT = 200;
    constexpr std::size_t N_K4_BLK = 64;   // 64 * 32D = 2048D Dual-Packed K(4)
    constexpr std::size_t N_INT8_K = 128;  // 128 * 4 = 512D INT8
    constexpr int REPS_TILE = 30000;

    const std::vector<int> sorted_cores = detect_sorted_online_cores();
    const int online_cores = static_cast<int>(sorted_cores.size());
    const int sme2_cores = probe_sme2_cores(sorted_cores);
    const std::array<int, 4> thread_counts = {
        1,
        std::min(2, online_cores),
        std::min(4, online_cores),
        online_cores
    };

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

    // Dual-Packed 2x16D K(4) SME2 BMOPA (16x16 & 4-tile 16x64)
    alignas(64) std::uint32_t k4_a[N_K4_BLK * 16];
    alignas(64) std::uint32_t k4_b[N_K4_BLK * 16];
    alignas(64) std::uint32_t k4_b4[4 * N_K4_BLK * 16];
    for (std::size_t i = 0; i < N_K4_BLK * 16; ++i) {
        std::uint64_t w = splitmix64(rng);
        std::uint16_t a0 = k4_codeword_bits16(w & 1u, (w >> 1) & 7u, (w >> 4) & 15u);
        std::uint16_t a1 = k4_codeword_bits16((w >> 8) & 1u, (w >> 9) & 7u, (w >> 12) & 15u);
        std::uint16_t b0 = k4_codeword_bits16((w >> 16) & 1u, (w >> 17) & 7u, (w >> 20) & 15u);
        std::uint16_t b1 = k4_codeword_bits16((w >> 24) & 1u, (w >> 25) & 7u, (w >> 28) & 15u);
        k4_a[i] = static_cast<std::uint32_t>(a0) | (static_cast<std::uint32_t>(a1) << 16);
        k4_b[i] = static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 16);
    }
    for (std::size_t i = 0; i < 4 * N_K4_BLK * 16; ++i) {
        std::uint64_t w = splitmix64(rng);
        std::uint16_t b0 = k4_codeword_bits16(w & 1u, (w >> 1) & 7u, (w >> 4) & 15u);
        std::uint16_t b1 = k4_codeword_bits16((w >> 8) & 1u, (w >> 9) & 7u, (w >> 12) & 15u);
        k4_b4[i] = static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 16);
    }

    alignas(64) std::int32_t k4_s[256]{}, k4_v[256]{};
    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < 400; ++r) k4_dual_tile16x16_scalar(k4_a, k4_b, N_K4_BLK, k4_s);
    double dt_k4_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() / 400.0;

    bool sme_bmopa = k4_dual_tile16x16_bmopa_sme2(k4_a, k4_b, N_K4_BLK, k4_v);
    const int reps_k4_1t = sme_bmopa ? REPS_TILE : 400;
    auto t3 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps_k4_1t; ++r) k4_dual_tile16x16_bmopa_sme2(k4_a, k4_b, N_K4_BLK, k4_v);
    double dt_k4_v = std::chrono::duration<double>(std::chrono::steady_clock::now() - t3).count() / reps_k4_1t;

    std::uint64_t k4_mismatches = 0, chk_k4 = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < 256; ++i) {
        if (k4_s[i] != k4_v[i]) ++k4_mismatches;
        chk_k4 = fnv1a_u64(chk_k4, static_cast<std::uint64_t>(static_cast<std::uint32_t>(k4_s[i])));
    }

    alignas(64) std::int32_t k4_64_s[1024]{}, k4_64_v[1024]{};
    auto t2b = std::chrono::steady_clock::now();
    for (int r = 0; r < 120; ++r) k4_dual_tile16x64_scalar(k4_a, k4_b4, N_K4_BLK, k4_64_s);
    double dt_k4_64_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2b).count() / 120.0;

    k4_dual_tile16x64_bmopa_sme2(k4_a, k4_b4, N_K4_BLK, k4_64_v);
    const int reps_k4_64 = sme_bmopa ? 25000 : 120;
    auto t3b = std::chrono::steady_clock::now();
    for (int r = 0; r < reps_k4_64; ++r) k4_dual_tile16x64_bmopa_sme2(k4_a, k4_b4, N_K4_BLK, k4_64_v);
    double dt_k4_64_v = std::chrono::duration<double>(std::chrono::steady_clock::now() - t3b).count() / reps_k4_64;

    std::uint64_t k4_64_mismatches = 0, chk_k4_64 = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < 1024; ++i) {
        if (k4_64_s[i] != k4_64_v[i]) ++k4_64_mismatches;
        chk_k4_64 = fnv1a_u64(chk_k4_64, static_cast<std::uint64_t>(static_cast<std::uint32_t>(k4_64_s[i])));
    }

    // Real INT8 SME2 SMOPA tiles (16x16 & 4-tile 16x64)
    alignas(64) std::int8_t i8_a[N_INT8_K * 64];
    alignas(64) std::int8_t i8_b[N_INT8_K * 64];
    alignas(64) std::int8_t i8_b4[4 * N_INT8_K * 64];
    for (std::size_t i = 0; i < N_INT8_K * 64; ++i) {
        i8_a[i] = static_cast<std::int8_t>((splitmix64(rng) & 0x7Fu) - 64);
        i8_b[i] = static_cast<std::int8_t>((splitmix64(rng) & 0x7Fu) - 64);
    }
    for (std::size_t i = 0; i < 4 * N_INT8_K * 64; ++i) {
        i8_b4[i] = static_cast<std::int8_t>((splitmix64(rng) & 0x7Fu) - 64);
    }

    alignas(64) std::int32_t i8_s[256]{}, i8_v[256]{};
    auto t4 = std::chrono::steady_clock::now();
    for (int r = 0; r < 400; ++r) smopa_int8_tile16x16_scalar(i8_a, i8_b, N_INT8_K, i8_s);
    double dt_i8_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t4).count() / 400.0;

    bool sme_smopa = smopa_int8_tile16x16_sme2(i8_a, i8_b, N_INT8_K, i8_v);
    const int reps_i8_1t = sme_smopa ? REPS_TILE : 400;
    auto t5 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps_i8_1t; ++r) smopa_int8_tile16x16_sme2(i8_a, i8_b, N_INT8_K, i8_v);
    double dt_i8_v = std::chrono::duration<double>(std::chrono::steady_clock::now() - t5).count() / reps_i8_1t;

    std::uint64_t i8_mismatches = 0, chk_i8 = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < 256; ++i) {
        if (i8_s[i] != i8_v[i]) ++i8_mismatches;
        chk_i8 = fnv1a_u64(chk_i8, static_cast<std::uint64_t>(static_cast<std::uint32_t>(i8_s[i])));
    }

    alignas(64) std::int32_t i8_64_s[1024]{}, i8_64_v[1024]{};
    auto t4b = std::chrono::steady_clock::now();
    for (int r = 0; r < 120; ++r) smopa_int8_tile16x64_scalar(i8_a, i8_b4, N_INT8_K, i8_64_s);
    double dt_i8_64_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t4b).count() / 120.0;

    smopa_int8_tile16x64_sme2(i8_a, i8_b4, N_INT8_K, i8_64_v);
    const int reps_i8_64 = sme_smopa ? 25000 : 120;
    auto t5b = std::chrono::steady_clock::now();
    for (int r = 0; r < reps_i8_64; ++r) smopa_int8_tile16x64_sme2(i8_a, i8_b4, N_INT8_K, i8_64_v);
    double dt_i8_64_v = std::chrono::duration<double>(std::chrono::steady_clock::now() - t5b).count() / reps_i8_64;

    std::uint64_t i8_64_mismatches = 0, chk_i8_64 = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < 1024; ++i) {
        if (i8_64_s[i] != i8_64_v[i]) ++i8_64_mismatches;
        chk_i8_64 = fnv1a_u64(chk_i8_64, static_cast<std::uint64_t>(static_cast<std::uint32_t>(i8_64_s[i])));
    }

    // Multi-core scaling (1T, 2T, 4T, online_cores) with per-thread exactness check
    std::atomic<std::uint64_t> mc_mismatches{0};
    std::array<double, 4> mc_k4_gops{};
    std::array<double, 4> mc_i8_gops{};
    std::array<double, 4> mc_lut_mvps{};

    const int mc_k4_reps = sme_bmopa ? 20000 : 100;
    const int mc_i8_reps = sme_smopa ? 20000 : 100;
    constexpr int MC_LUT_REPS = 600;
    const double k4_64_ops = 1024.0 * static_cast<double>(N_K4_BLK) * 32.0 * 2.0;
    const double i8_64_ops = 1024.0 * static_cast<double>(N_INT8_K) * 4.0 * 2.0;

    std::vector<std::vector<std::int32_t>> mc_lut_bufs(static_cast<std::size_t>(online_cores), std::vector<std::int32_t>(N, 0));

    for (std::size_t slot = 0; slot < thread_counts.size(); ++slot) {
        const int nt = thread_counts[slot];

        mc_k4_gops[slot] = run_multicore_throughput(
            nt, sorted_cores, static_cast<double>(mc_k4_reps) * k4_64_ops / 1e9,
            [&](int) {
                alignas(64) std::int32_t local_out[1024]{};
                for (int r = 0; r < mc_k4_reps; ++r) {
                    k4_dual_tile16x64_bmopa_sme2(k4_a, k4_b4, N_K4_BLK, local_out);
                }
                std::uint64_t bad = 0;
                for (std::size_t i = 0; i < 1024; ++i) {
                    if (local_out[i] != k4_64_s[i]) ++bad;
                }
                if (bad) mc_mismatches.fetch_add(bad, std::memory_order_relaxed);
            });

        mc_i8_gops[slot] = run_multicore_throughput(
            nt, sorted_cores, static_cast<double>(mc_i8_reps) * i8_64_ops / 1e9,
            [&](int) {
                alignas(64) std::int32_t local_out[1024]{};
                for (int r = 0; r < mc_i8_reps; ++r) {
                    smopa_int8_tile16x64_sme2(i8_a, i8_b4, N_INT8_K, local_out);
                }
                std::uint64_t bad = 0;
                for (std::size_t i = 0; i < 1024; ++i) {
                    if (local_out[i] != i8_64_s[i]) ++bad;
                }
                if (bad) mc_mismatches.fetch_add(bad, std::memory_order_relaxed);
            });

        mc_lut_mvps[slot] = run_multicore_throughput(
            nt, sorted_cores, static_cast<double>(N) * MC_LUT_REPS / 1e6,
            [&](int tid) {
                auto& local_out = mc_lut_bufs[static_cast<std::size_t>(tid)];
                for (int r = 0; r < MC_LUT_REPS; ++r) {
                    lut16_sve2(idx.data(), lut16, local_out.data(), N);
                }
                std::uint64_t bad = 0;
                for (std::size_t i = 0; i < N; ++i) {
                    if (local_out[i] != lut_s[i]) ++bad;
                }
                if (bad) mc_mismatches.fetch_add(bad, std::memory_order_relaxed);
            });
    }

    // Heterogeneous Fused Pipeline: 1 Prime SME2 (cpu6) + 6 Worker SVE2 LUT16 cores (cpu5..cpu0)
    const int het_workers = std::min(6, std::max(1, online_cores - 1));
    std::atomic<std::uint64_t> het_mismatches{0};

    auto run_het_window = [&](auto&& prime_step, auto&& prime_verify, double prime_ops_per_iter, bool prime_fast,
                              double& out_prime_gops, double& out_worker_mvps, double& out_window_ms) {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::atomic<bool> stop{false};
        std::atomic<std::uint64_t> prime_iters{0};
        std::atomic<std::uint64_t> worker_passes{0};
        const int batch = prime_fast ? 64 : 4;

        std::thread prime_th([&]() {
#if defined(__linux__)
            cpu_set_t mask{};
            CPU_ZERO(&mask);
            CPU_SET(sorted_cores[0], &mask);
            sched_setaffinity(0, sizeof(mask), &mask);
#endif
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) {
            }
            std::uint64_t iters = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                for (int b = 0; b < batch; ++b) prime_step();
                iters += static_cast<std::uint64_t>(batch);
            }
            prime_iters.store(iters, std::memory_order_relaxed);
            std::uint64_t bad = prime_verify();
            if (bad) het_mismatches.fetch_add(bad, std::memory_order_relaxed);
        });

        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(het_workers));
        for (int w = 0; w < het_workers; ++w) {
            workers.emplace_back([&, w]() {
#if defined(__linux__)
                const std::size_t core_idx = static_cast<std::size_t>((w + 1) < online_cores ? (w + 1) : (online_cores - 1));
                cpu_set_t mask{};
                CPU_ZERO(&mask);
                CPU_SET(sorted_cores[core_idx], &mask);
                sched_setaffinity(0, sizeof(mask), &mask);
#endif
                auto& llut = mc_lut_bufs[static_cast<std::size_t>(w)];
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) {
                }
                std::uint64_t passes = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    lut16_sve2(idx.data(), lut16, llut.data(), N);
                    ++passes;
                }
                worker_passes.fetch_add(passes, std::memory_order_relaxed);
                std::uint64_t bad = 0;
                for (std::size_t i = 0; i < N; ++i) {
                    if (llut[i] != lut_s[i]) ++bad;
                }
                if (bad) het_mismatches.fetch_add(bad, std::memory_order_relaxed);
            });
        }

        while (ready.load(std::memory_order_acquire) < (1 + het_workers)) {
            std::this_thread::yield();
        }
        const auto tw0 = std::chrono::steady_clock::now();
        go.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        stop.store(true, std::memory_order_release);
        prime_th.join();
        for (auto& th : workers) th.join();
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
        out_window_ms = dt * 1e3;
        out_prime_gops = (static_cast<double>(prime_iters.load()) * prime_ops_per_iter) / dt / 1e9;
        out_worker_mvps = (static_cast<double>(worker_passes.load()) * static_cast<double>(N)) / dt / 1e6;
    };

    alignas(64) std::int32_t het_k4_out[1024]{};
    double het_k4_gops = 0.0, het_k4_lut_mvps = 0.0, het_k4_ms = 0.0;
    run_het_window(
        [&]() { k4_dual_tile16x64_bmopa_sme2(k4_a, k4_b4, N_K4_BLK, het_k4_out); },
        [&]() {
            std::uint64_t bad = 0;
            for (std::size_t i = 0; i < 1024; ++i) if (het_k4_out[i] != k4_64_s[i]) ++bad;
            return bad;
        },
        k4_64_ops, sme_bmopa, het_k4_gops, het_k4_lut_mvps, het_k4_ms);

    alignas(64) std::int32_t het_i8_out[1024]{};
    double het_i8_gops = 0.0, het_i8_lut_mvps = 0.0, het_i8_ms = 0.0;
    run_het_window(
        [&]() { smopa_int8_tile16x64_sme2(i8_a, i8_b4, N_INT8_K, het_i8_out); },
        [&]() {
            std::uint64_t bad = 0;
            for (std::size_t i = 0; i < 1024; ++i) if (het_i8_out[i] != i8_64_s[i]) ++bad;
            return bad;
        },
        i8_64_ops, sme_smopa, het_i8_gops, het_i8_lut_mvps, het_i8_ms);

    const double lut_s_mvps = (static_cast<double>(N) * REPS_LUT) / dt_lut_s / 1e6;
    const double lut_v_mvps = (static_cast<double>(N) * REPS_LUT) / dt_lut_v / 1e6;
    const double k4_gops = (256.0 * static_cast<double>(N_K4_BLK) * 32.0 * 2.0) / dt_k4_v / 1e9;
    const double k4_64_gops = k4_64_ops / dt_k4_64_v / 1e9;
    const double i8_gops = (256.0 * static_cast<double>(N_INT8_K) * 4.0 * 2.0) / dt_i8_v / 1e9;
    const double i8_64_gops = i8_64_ops / dt_i8_64_v / 1e9;
    const std::uint64_t total_mc_bad = mc_mismatches.load();
    const std::uint64_t total_het_bad = het_mismatches.load();

    std::printf("{\n");
#if defined(__aarch64__)
    std::printf("  \"arch\": \"aarch64\",\n");
#else
    std::printf("  \"arch\": \"x86_64\",\n");
#endif
    std::printf("  \"online_cores\": %d,\n", online_cores);
    std::printf("  \"sme2_cores_verified\": %d,\n", sme2_cores);
    std::printf("  \"sme2_bmopa_active\": %s,\n", sme_bmopa ? "true" : "false");
    std::printf("  \"sme2_smopa_active\": %s,\n", sme_smopa ? "true" : "false");
    std::printf("  \"checksum_lut16_100k\": \"0x%016" PRIx64 "\",\n", chk_lut);
    std::printf("  \"checksum_k4_bmopa_2048d\": \"0x%016" PRIx64 "\",\n", chk_k4);
    std::printf("  \"checksum_k4_bmopa_16x64_2048d\": \"0x%016" PRIx64 "\",\n", chk_k4_64);
    std::printf("  \"checksum_int8_smopa_512d\": \"0x%016" PRIx64 "\",\n", chk_i8);
    std::printf("  \"checksum_int8_smopa_16x64_512d\": \"0x%016" PRIx64 "\",\n", chk_i8_64);
    std::printf("  \"lut16_mismatches\": %" PRIu64 ",\n", lut_mismatches);
    std::printf("  \"k4_bmopa_mismatches\": %" PRIu64 ",\n", k4_mismatches);
    std::printf("  \"k4_bmopa_16x64_mismatches\": %" PRIu64 ",\n", k4_64_mismatches);
    std::printf("  \"int8_smopa_mismatches\": %" PRIu64 ",\n", i8_mismatches);
    std::printf("  \"int8_smopa_16x64_mismatches\": %" PRIu64 ",\n", i8_64_mismatches);
    std::printf("  \"multicore_mismatches\": %" PRIu64 ",\n", total_mc_bad);
    std::printf("  \"lut16_scalar_mvps\": %.2f,\n", lut_s_mvps);
    std::printf("  \"lut16_sve2_mvps\": %.2f,\n", lut_v_mvps);
    std::printf("  \"k4_bmopa_2048d_gops\": %.2f,\n", k4_gops);
    std::printf("  \"k4_bmopa_speedup_vs_scalar\": %.2f,\n", dt_k4_s / dt_k4_v);
    std::printf("  \"k4_bmopa_16x64_2048d_gops\": %.2f,\n", k4_64_gops);
    std::printf("  \"k4_bmopa_16x64_speedup_vs_scalar\": %.2f,\n", dt_k4_64_s / dt_k4_64_v);
    std::printf("  \"int8_smopa_512d_gops\": %.2f,\n", i8_gops);
    std::printf("  \"int8_smopa_speedup_vs_scalar\": %.2f,\n", dt_i8_s / dt_i8_v);
    std::printf("  \"int8_smopa_16x64_512d_gops\": %.2f,\n", i8_64_gops);
    std::printf("  \"int8_smopa_16x64_speedup_vs_scalar\": %.2f,\n", dt_i8_64_s / dt_i8_64_v);
    std::printf("  \"multicore_threads\": [%d, %d, %d, %d],\n",
                thread_counts[0], thread_counts[1], thread_counts[2], thread_counts[3]);
    std::printf("  \"multicore_k4_bmopa_16x64_gops\": {\"t1\": %.2f, \"t2\": %.2f, \"t4\": %.2f, \"tmax\": %.2f},\n",
                mc_k4_gops[0], mc_k4_gops[1], mc_k4_gops[2], mc_k4_gops[3]);
    std::printf("  \"multicore_int8_smopa_16x64_gops\": {\"t1\": %.2f, \"t2\": %.2f, \"t4\": %.2f, \"tmax\": %.2f},\n",
                mc_i8_gops[0], mc_i8_gops[1], mc_i8_gops[2], mc_i8_gops[3]);
    std::printf("  \"multicore_lut16_sve2_mvps\": {\"t1\": %.2f, \"t2\": %.2f, \"t4\": %.2f, \"tmax\": %.2f},\n",
                mc_lut_mvps[0], mc_lut_mvps[1], mc_lut_mvps[2], mc_lut_mvps[3]);
    std::printf("  \"heterogeneous_fused_pipeline\": {\n");
    std::printf("    \"prime_sme2_threads\": 1,\n");
    std::printf("    \"worker_sve2_threads\": %d,\n", het_workers);
    std::printf("    \"k4_window_ms\": %.1f,\n", het_k4_ms);
    std::printf("    \"concurrent_k4_bmopa_16x64_gops\": %.2f,\n", het_k4_gops);
    std::printf("    \"k4_sme2_retention_pct\": %.1f,\n", (k4_64_gops > 0.0) ? (100.0 * het_k4_gops / k4_64_gops) : 0.0);
    std::printf("    \"concurrent_k4_workers_lut16_mvps\": %.2f,\n", het_k4_lut_mvps);
    std::printf("    \"int8_window_ms\": %.1f,\n", het_i8_ms);
    std::printf("    \"concurrent_int8_smopa_16x64_gops\": %.2f,\n", het_i8_gops);
    std::printf("    \"int8_sme2_retention_pct\": %.1f,\n", (i8_64_gops > 0.0) ? (100.0 * het_i8_gops / i8_64_gops) : 0.0);
    std::printf("    \"concurrent_int8_workers_lut16_mvps\": %.2f,\n", het_i8_lut_mvps);
    std::printf("    \"mismatches\": %" PRIu64 "\n", total_het_bad);
    std::printf("  }\n");
    std::printf("}\n");

    const bool ok = (lut_mismatches == 0 && k4_mismatches == 0 && k4_64_mismatches == 0 &&
                     i8_mismatches == 0 && i8_64_mismatches == 0 && total_mc_bad == 0 && total_het_bad == 0);
    return ok ? 0 : 1;
}
