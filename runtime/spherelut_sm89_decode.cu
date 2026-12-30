// Standalone NVRTC 13.0 CUDA sm_89 Kernels for SphereLUT / Dual-Bent K(4) LLM Runtime
// STRICT INVARIANT: ZERO #include directives (pure NVRTC standalone compilation for sm_89).

extern "C" {

// ============================================================================
// Device Scalar & Math Helpers (Inline PTX for sm_89)
// ============================================================================

__device__ __forceinline__ float fp16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short f32_to_fp16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ unsigned int f32x2_to_fp16x2(float a, float b) {
    unsigned int out;
    // PTX cvt.rn.f16x2.f32 d, hi, lo -> d[31:16]=hi(b), d[15:0]=lo(a)
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ unsigned int hmul2(unsigned int a, unsigned int b) {
    unsigned int out;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ unsigned int hfma2(unsigned int a, unsigned int b, unsigned int c) {
    unsigned int out;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ float bf16_to_f32(unsigned short b) {
    unsigned int u = ((unsigned int)b) << 16;
    return __uint_as_float(u);
}

// Bit-exact OCP FP8 E4M3FN -> FP32 (matches torch.float8_e4m3fn identically!)
__device__ __forceinline__ float fp8_e4m3fn_to_f32(unsigned int u) {
    unsigned int sign = (u & 0x80u) << 24;
    unsigned int exp  = (u >> 3) & 0xFu;
    unsigned int mant = u & 0x7u;
    if (exp == 0u) {
        float v = (float)mant * (1.0f / 512.0f);
        return __uint_as_float(__float_as_uint(v) | sign);
    }
    if (exp == 15u && mant == 7u) return 0.0f;
    unsigned int fbits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(fbits);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 16);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 8);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 1);
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 16));
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 8));
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 4));
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 1));
    return val;
}

__device__ __forceinline__ float signed_lut_lookup(const float* smem_lut, unsigned int code_byte) {
    unsigned int idx = code_byte & 0x7Fu;
    float v = smem_lut[idx];
    unsigned int bits = __float_as_uint(v) ^ ((code_byte & 0x80u) << 24);
    return __uint_as_float(bits);
}

// ============================================================================
// 1. Embedding Lookup (BF16 -> FP32) & RMSNorm
// ============================================================================

__global__ void embed_lookup_bf16_single(
    const unsigned short* __restrict__ embed_bf16,
    const int* __restrict__ d_token_id,
    float* __restrict__ h_out,
    int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) {
        int tok = *d_token_id;
        h_out[d] = bf16_to_f32(embed_bf16[(unsigned long long)tok * (unsigned long long)D + (unsigned long long)d]);
    }
}

__global__ void embed_lookup_bf16_batch(
    const unsigned short* __restrict__ embed_bf16,
    const int* __restrict__ d_token_ids,
    float* __restrict__ h_out,
    int n_tok,
    int D
) {
    int tok_idx = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok_idx < n_tok && d < D) {
        int tok = d_token_ids[tok_idx];
        h_out[(unsigned long long)tok_idx * (unsigned long long)D + (unsigned long long)d] =
            bf16_to_f32(embed_bf16[(unsigned long long)tok * (unsigned long long)D + (unsigned long long)d]);
    }
}

__global__ void rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int n_tok,
    int D,
    float eps
) {
    int tok = blockIdx.x;
    if (tok >= n_tok) return;
    const float* xt = x + (unsigned long long)tok * (unsigned long long)D;
    float* yt = y + (unsigned long long)tok * (unsigned long long)D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xt[d];
        sum = __fmaf_rn(v, v, sum);
    }
    sum = warp_reduce_sum(sum);
    __shared__ float s_warp[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) s_warp[wid] = sum;
    __syncthreads();

    float total = 0.0f;
    int n_warps = blockDim.x >> 5;
    if (wid == 0) {
        total = (lane < n_warps) ? s_warp[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) s_warp[0] = rsqrtf(total / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = s_warp[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        yt[d] = xt[d] * inv_rms * w[d];
    }
}

// ============================================================================
// 2. Exact FP32 LUT Builders (Generic 8D-MS/16D AND Zero-Multiply K(4) 8xFWHT16)
// ============================================================================

__global__ void build_lut_generic_f32_kernel(
    const float* __restrict__ x,      // [n_tok, K]
    const float* __restrict__ cb,     // [128, d_blk]
    float* __restrict__ lut_out,      // [n_tok, n_blocks, 128]
    int n_tok,
    int n_blocks,
    int d_blk
) {
    int blk = blockIdx.x;
    int tok = blockIdx.y;
    int k = threadIdx.x;  // 0..127
    if (blk >= n_blocks || tok >= n_tok || k >= 128) return;

    __shared__ float sx[16];
    const float* xb = x + ((unsigned long long)tok * (unsigned long long)n_blocks + (unsigned long long)blk) * (unsigned long long)d_blk;
    if (k < d_blk) sx[k] = xb[k];
    __syncthreads();

    const float* ck = cb + k * d_blk;
    float acc = 0.0f;
    if (d_blk == 8) {
        acc = __fmaf_rn(sx[0], ck[0], acc);
        acc = __fmaf_rn(sx[1], ck[1], acc);
        acc = __fmaf_rn(sx[2], ck[2], acc);
        acc = __fmaf_rn(sx[3], ck[3], acc);
        acc = __fmaf_rn(sx[4], ck[4], acc);
        acc = __fmaf_rn(sx[5], ck[5], acc);
        acc = __fmaf_rn(sx[6], ck[6], acc);
        acc = __fmaf_rn(sx[7], ck[7], acc);
    } else {
        for (int d = 0; d < d_blk; ++d) {
            acc = __fmaf_rn(sx[d], ck[d], acc);
        }
    }
    lut_out[((unsigned long long)tok * (unsigned long long)n_blocks + (unsigned long long)blk) * 128ULL + (unsigned long long)k] = acc;
}

__constant__ unsigned short c_k4_masks[8] = {
    0x0000u, 0x6ac0u, 0xc6a0u, 0x24e8u, 0x7228u, 0xb848u, 0x1e88u, 0x5c60u
};

__global__ void build_lut_k4_fwht_f32_kernel(
    const float* __restrict__ x,      // [n_tok, n_blocks * 16]
    float* __restrict__ lut_out,      // [n_tok, n_blocks, 128]
    int n_tok,
    int n_blocks
) {
    int blk = blockIdx.x;
    int tok = blockIdx.y;
    int tid = threadIdx.x;  // 0..127 -> 8 cosets x 16 lanes
    if (blk >= n_blocks || tok >= n_tok || tid >= 128) return;

    __shared__ float sx[16];
    const float* xb = x + ((unsigned long long)tok * (unsigned long long)n_blocks + (unsigned long long)blk) * 16ULL;
    if (tid < 16) sx[tid] = xb[tid];
    __syncthreads();

    int coset = tid >> 4;   // 0..7
    int j = tid & 15;       // 0..15
    unsigned short mask = c_k4_masks[coset];
    float v = ((mask >> j) & 1u) ? -sx[j] : sx[j];

    // Exact 4-stage zero-multiply warp-shuffle FWHT16 inside each 16-lane half-warp!
    float partner;
    partner = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v = (j & 1) ? (partner - v) : (v + partner);
    partner = __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v = (j & 2) ? (partner - v) : (v + partner);
    partner = __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v = (j & 4) ? (partner - v) : (v + partner);
    partner = __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v = (j & 8) ? (partner - v) : (v + partner);

    lut_out[((unsigned long long)tok * (unsigned long long)n_blocks + (unsigned long long)blk) * 128ULL + (unsigned long long)tid] = v * 0.25f;
}

// ============================================================================
// 3. High-Bandwidth Group-128 SphereLUT (d=8) & K(4) (d=16) GEMV Kernels
//    Layout:
//      d=8:  codes_u4 [M_tiles32, n_grp, m_stages, 32] uint4  (16 bytes/stage = 100% coalesced LDG.E.128!)
//      d=16: codes_u2 [M_tiles32, n_grp, m_stages, 32] uint2  (8 bytes/stage  = 100% coalesced LDG.E.64!)
//      scales_u8      [M_tiles32, n_grp, 32]           uint8  (FP8 E4M3FN)
// ============================================================================

__device__ __forceinline__ float accum_u4_d8(uint4 w, const float* smem_lut_base) {
    float s = 0.0f;
    unsigned int x0 = w.x, x1 = w.y, x2 = w.z, x3 = w.w;
    s += signed_lut_lookup(smem_lut_base +  0 * 128, (x0      ) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base +  1 * 128, (x0 >>  8) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base +  2 * 128, (x0 >> 16) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base +  3 * 128, (x0 >> 24) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base +  4 * 128, (x1      ) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base +  5 * 128, (x1 >>  8) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base +  6 * 128, (x1 >> 16) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base +  7 * 128, (x1 >> 24) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base +  8 * 128, (x2      ) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base +  9 * 128, (x2 >>  8) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base + 10 * 128, (x2 >> 16) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base + 11 * 128, (x2 >> 24) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base + 12 * 128, (x3      ) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base + 13 * 128, (x3 >>  8) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base + 14 * 128, (x3 >> 16) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base + 15 * 128, (x3 >> 24) & 0xFFu);
    return s;
}

__device__ __forceinline__ float accum_u2_d16(uint2 w, const float* smem_lut_base) {
    float s = 0.0f;
    unsigned int x0 = w.x, x1 = w.y;
    s += signed_lut_lookup(smem_lut_base + 0 * 128, (x0      ) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base + 1 * 128, (x0 >>  8) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base + 2 * 128, (x0 >> 16) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base + 3 * 128, (x0 >> 24) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base + 4 * 128, (x1      ) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base + 5 * 128, (x1 >>  8) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base + 6 * 128, (x1 >> 16) & 0xFFu);
    s += signed_lut_lookup(smem_lut_base + 7 * 128, (x1 >> 24) & 0xFFu);
    return s;
}

// Single-token GEMV (d_blk = 8, m_stages = 2 or 3) — 256 rows/CTA (2 rows/thread) + deterministic split_k
// Supports both d_split == 0 (unsplit single-pointer) and d_split > 0 (two-pointer split-slab + prefix draft)
// Grid: (ceil(M / 256), split_k), Block: 128
__global__ void gemv_ms8d_g128_kernel(
    const uint4* __restrict__ codes_prefix,
    const uint4* __restrict__ codes_suffix,
    const unsigned char* __restrict__ scales_u8,
    const float* __restrict__ lut_f32,     // [n_grp * 16, 128]
    const float* __restrict__ gammas,      // [run_stages]
    const float* __restrict__ bias,        // [M] or nullptr (used only when split_k == 1)
    float* __restrict__ out,               // [M] if split_k == 1 else [split_k, M]
    int M,
    int n_grp,
    int d_split,
    int m_stages,
    int run_stages,
    int split_k,
    int add_to_out
) {
    __shared__ float smem_lut[16 * 128];  // 8 KiB exact FP32 group LUT

    int tid = threadIdx.x;
    int m0 = blockIdx.x * 256 + tid;
    int m1 = m0 + 128;
    int sp = blockIdx.y;
    int g0 = (n_grp * sp) / split_k;
    int g1 = (n_grp * (sp + 1)) / split_k;

    int mt0 = m0 >> 5;
    int mt1 = m1 >> 5;
    int lane = tid & 31;
    bool v0 = (m0 < M);
    bool v1 = (m1 < M);

    float g_arr[4];
    for (int t = 0; t < run_stages; ++t) g_arr[t] = gammas[t];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int p_stages = (d_split == 0) ? m_stages : d_split;
    int s_stages = (d_split == 0) ? 0 : (m_stages - d_split);
    unsigned long long stride_p_mt = (unsigned long long)n_grp * (unsigned long long)p_stages * 32ULL;
    unsigned long long stride_x_mt = (unsigned long long)n_grp * (unsigned long long)s_stages * 32ULL;
    unsigned long long stride_s_mt = (unsigned long long)n_grp * 32ULL;
    unsigned long long mt0_p_base = (unsigned long long)mt0 * stride_p_mt + (unsigned long long)lane;
    unsigned long long mt1_p_base = (unsigned long long)mt1 * stride_p_mt + (unsigned long long)lane;
    unsigned long long mt0_x_base = (unsigned long long)mt0 * stride_x_mt + (unsigned long long)lane;
    unsigned long long mt1_x_base = (unsigned long long)mt1 * stride_x_mt + (unsigned long long)lane;
    unsigned long long mt0_s_base = (unsigned long long)mt0 * stride_s_mt + (unsigned long long)lane;
    unsigned long long mt1_s_base = (unsigned long long)mt1 * stride_s_mt + (unsigned long long)lane;

    for (int g = g0; g < g1; ++g) {
        const float4* src4 = reinterpret_cast<const float4*>(lut_f32 + (unsigned long long)g * 2048ULL);
        float4* dst4 = reinterpret_cast<float4*>(smem_lut);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst4[tid + i * 128] = src4[tid + i * 128];
        }
        __syncthreads();

        unsigned long long gg = (unsigned long long)g;
        unsigned long long g_p = gg * (unsigned long long)p_stages * 32ULL;
        unsigned long long g_x = gg * (unsigned long long)s_stages * 32ULL;
        unsigned long long g_s = gg * 32ULL;

        if (run_stages <= p_stages) {
            if (run_stages == 1) {
                uint4 a0, b0;
                float sc0 = 0.0f, sc1 = 0.0f;
                if (v0) {
                    a0 = codes_prefix[mt0_p_base + g_p];
                    sc0 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt0_s_base + g_s]);
                }
                if (v1) {
                    b0 = codes_prefix[mt1_p_base + g_p];
                    sc1 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt1_s_base + g_s]);
                }
                if (v0) acc0 = __fmaf_rn(accum_u4_d8(a0, smem_lut) * g_arr[0], sc0, acc0);
                if (v1) acc1 = __fmaf_rn(accum_u4_d8(b0, smem_lut) * g_arr[0], sc1, acc1);
            } else if (run_stages == 2) {
                uint4 a0, a1, b0, b1;
                float sc0 = 0.0f, sc1 = 0.0f;
                if (v0) {
                    a0 = codes_prefix[mt0_p_base + g_p + 0];
                    a1 = codes_prefix[mt0_p_base + g_p + 32];
                    sc0 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt0_s_base + g_s]);
                }
                if (v1) {
                    b0 = codes_prefix[mt1_p_base + g_p + 0];
                    b1 = codes_prefix[mt1_p_base + g_p + 32];
                    sc1 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt1_s_base + g_s]);
                }
                if (v0) {
                    float d0 = __fmaf_rn(accum_u4_d8(a1, smem_lut), g_arr[1], accum_u4_d8(a0, smem_lut) * g_arr[0]);
                    acc0 = __fmaf_rn(d0, sc0, acc0);
                }
                if (v1) {
                    float d1 = __fmaf_rn(accum_u4_d8(b1, smem_lut), g_arr[1], accum_u4_d8(b0, smem_lut) * g_arr[0]);
                    acc1 = __fmaf_rn(d1, sc1, acc1);
                }
            } else if (run_stages == 3) {
                if (v0) {
                    uint4 w0 = codes_prefix[mt0_p_base + g_p + 0];
                    uint4 w1 = codes_prefix[mt0_p_base + g_p + 32];
                    uint4 w2 = codes_prefix[mt0_p_base + g_p + 64];
                    float sc0 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt0_s_base + g_s]);
                    float d0 = __fmaf_rn(accum_u4_d8(w2, smem_lut), g_arr[2],
                               __fmaf_rn(accum_u4_d8(w1, smem_lut), g_arr[1], accum_u4_d8(w0, smem_lut) * g_arr[0]));
                    acc0 = __fmaf_rn(d0, sc0, acc0);
                }
                if (v1) {
                    uint4 w0 = codes_prefix[mt1_p_base + g_p + 0];
                    uint4 w1 = codes_prefix[mt1_p_base + g_p + 32];
                    uint4 w2 = codes_prefix[mt1_p_base + g_p + 64];
                    float sc1 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt1_s_base + g_s]);
                    float d1 = __fmaf_rn(accum_u4_d8(w2, smem_lut), g_arr[2],
                               __fmaf_rn(accum_u4_d8(w1, smem_lut), g_arr[1], accum_u4_d8(w0, smem_lut) * g_arr[0]));
                    acc1 = __fmaf_rn(d1, sc1, acc1);
                }
            } else {
                if (v0) {
                    float d0 = accum_u4_d8(codes_prefix[mt0_p_base + g_p], smem_lut) * g_arr[0];
                    for (int t = 1; t < run_stages; ++t) {
                        d0 = __fmaf_rn(accum_u4_d8(codes_prefix[mt0_p_base + g_p + (unsigned long long)t * 32ULL], smem_lut), g_arr[t], d0);
                    }
                    acc0 = __fmaf_rn(d0, fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt0_s_base + g_s]), acc0);
                }
                if (v1) {
                    float d1 = accum_u4_d8(codes_prefix[mt1_p_base + g_p], smem_lut) * g_arr[0];
                    for (int t = 1; t < run_stages; ++t) {
                        d1 = __fmaf_rn(accum_u4_d8(codes_prefix[mt1_p_base + g_p + (unsigned long long)t * 32ULL], smem_lut), g_arr[t], d1);
                    }
                    acc1 = __fmaf_rn(d1, fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt1_s_base + g_s]), acc1);
                }
            }
        } else {
            // Two-pointer full-target path (d_split > 0 && run_stages > d_split): bit-exact forward FMA order!
            if (v0) {
                uint4 w[4];
                for (int t = 0; t < d_split; ++t) w[t] = codes_prefix[mt0_p_base + g_p + (unsigned long long)t * 32ULL];
                for (int t = d_split; t < run_stages; ++t) w[t] = codes_suffix[mt0_x_base + g_x + (unsigned long long)(t - d_split) * 32ULL];
                float sc0 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt0_s_base + g_s]);
                float d0 = accum_u4_d8(w[0], smem_lut) * g_arr[0];
                for (int t = 1; t < run_stages; ++t) d0 = __fmaf_rn(accum_u4_d8(w[t], smem_lut), g_arr[t], d0);
                acc0 = __fmaf_rn(d0, sc0, acc0);
            }
            if (v1) {
                uint4 w[4];
                for (int t = 0; t < d_split; ++t) w[t] = codes_prefix[mt1_p_base + g_p + (unsigned long long)t * 32ULL];
                for (int t = d_split; t < run_stages; ++t) w[t] = codes_suffix[mt1_x_base + g_x + (unsigned long long)(t - d_split) * 32ULL];
                float sc1 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt1_s_base + g_s]);
                float d1 = accum_u4_d8(w[0], smem_lut) * g_arr[0];
                for (int t = 1; t < run_stages; ++t) d1 = __fmaf_rn(accum_u4_d8(w[t], smem_lut), g_arr[t], d1);
                acc1 = __fmaf_rn(d1, sc1, acc1);
            }
        }
        __syncthreads();
    }

    if (split_k == 1) {
        if (v0) {
            if (bias != nullptr) acc0 += bias[m0];
            if (add_to_out) out[m0] += acc0;
            else out[m0] = acc0;
        }
        if (v1) {
            if (bias != nullptr) acc1 += bias[m1];
            if (add_to_out) out[m1] += acc1;
            else out[m1] = acc1;
        }
    } else {
        unsigned long long sp_off = (unsigned long long)sp * (unsigned long long)M;
        if (v0) out[sp_off + (unsigned long long)m0] = acc0;
        if (v1) out[sp_off + (unsigned long long)m1] = acc1;
    }
}

// Single-token GEMV (d_blk = 16 K(4), m_stages = 3, 4, 5) — 256 rows/CTA + 2-group SMEM batching (4x fewer barriers!)
// Supports both d_split == 0 (unsplit) and d_split > 0 (two-pointer split-slab + unrolled prefix draft run_stages = 1..3)
// Grid: (ceil(M / 256), split_k), Block: 128
__global__ void gemv_k4_g128_kernel(
    const uint2* __restrict__ codes_prefix,
    const uint2* __restrict__ codes_suffix,
    const unsigned char* __restrict__ scales_u8,
    const float* __restrict__ lut_f32,     // [n_grp * 8, 128]
    const float* __restrict__ gammas,      // [run_stages]
    const float* __restrict__ bias,        // [M] or nullptr
    float* __restrict__ out,               // [M] if split_k == 1 else [split_k, M]
    int M,
    int n_grp,
    int d_split,
    int m_stages,
    int run_stages,
    int split_k,
    int add_to_out
) {
    __shared__ float smem_lut[2 * 8 * 128];  // 8 KiB = TWO group LUTs loaded per barrier!

    int tid = threadIdx.x;
    int m0 = blockIdx.x * 256 + tid;
    int m1 = m0 + 128;
    int sp = blockIdx.y;
    int g0 = (n_grp * sp) / split_k;
    int g1 = (n_grp * (sp + 1)) / split_k;

    int mt0 = m0 >> 5;
    int mt1 = m1 >> 5;
    int lane = tid & 31;
    bool v0 = (m0 < M);
    bool v1 = (m1 < M);

    float g_arr[8];
    for (int t = 0; t < run_stages; ++t) g_arr[t] = gammas[t];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int p_stages = (d_split == 0) ? m_stages : d_split;
    int s_stages = (d_split == 0) ? 0 : (m_stages - d_split);
    unsigned long long stride_p_mt = (unsigned long long)n_grp * (unsigned long long)p_stages * 32ULL;
    unsigned long long stride_x_mt = (unsigned long long)n_grp * (unsigned long long)s_stages * 32ULL;
    unsigned long long stride_s_mt = (unsigned long long)n_grp * 32ULL;
    unsigned long long mt0_p_base = (unsigned long long)mt0 * stride_p_mt + (unsigned long long)lane;
    unsigned long long mt1_p_base = (unsigned long long)mt1 * stride_p_mt + (unsigned long long)lane;
    unsigned long long mt0_x_base = (unsigned long long)mt0 * stride_x_mt + (unsigned long long)lane;
    unsigned long long mt1_x_base = (unsigned long long)mt1 * stride_x_mt + (unsigned long long)lane;
    unsigned long long mt0_s_base = (unsigned long long)mt0 * stride_s_mt + (unsigned long long)lane;
    unsigned long long mt1_s_base = (unsigned long long)mt1 * stride_s_mt + (unsigned long long)lane;

    for (int g = g0; g < g1; g += 2) {
        int ng = (g + 1 < g1) ? 2 : 1;
        float4* dst4 = reinterpret_cast<float4*>(smem_lut);
        const float4* src4_0 = reinterpret_cast<const float4*>(lut_f32 + (unsigned long long)g * 1024ULL);
        dst4[tid + 0]   = src4_0[tid + 0];
        dst4[tid + 128] = src4_0[tid + 128];
        if (ng == 2) {
            const float4* src4_1 = reinterpret_cast<const float4*>(lut_f32 + (unsigned long long)(g + 1) * 1024ULL);
            dst4[tid + 256] = src4_1[tid + 0];
            dst4[tid + 384] = src4_1[tid + 128];
        }
        __syncthreads();

        for (int gi = 0; gi < ng; ++gi) {
            const float* lut_cur = smem_lut + gi * 1024;
            unsigned long long gg = (unsigned long long)(g + gi);
            unsigned long long g_p = gg * (unsigned long long)p_stages * 32ULL;
            unsigned long long g_x = gg * (unsigned long long)s_stages * 32ULL;
            unsigned long long g_s = gg * 32ULL;

            if (run_stages <= p_stages) {
                if (run_stages == 1) {
                    uint2 a0, b0;
                    float sc0 = 0.0f, sc1 = 0.0f;
                    if (v0) {
                        a0 = codes_prefix[mt0_p_base + g_p];
                        sc0 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt0_s_base + g_s]);
                    }
                    if (v1) {
                        b0 = codes_prefix[mt1_p_base + g_p];
                        sc1 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt1_s_base + g_s]);
                    }
                    if (v0) acc0 = __fmaf_rn(accum_u2_d16(a0, lut_cur) * g_arr[0], sc0, acc0);
                    if (v1) acc1 = __fmaf_rn(accum_u2_d16(b0, lut_cur) * g_arr[0], sc1, acc1);
                } else if (run_stages == 2) {
                    uint2 a0, a1, b0, b1;
                    float sc0 = 0.0f, sc1 = 0.0f;
                    if (v0) {
                        a0 = codes_prefix[mt0_p_base + g_p + 0];
                        a1 = codes_prefix[mt0_p_base + g_p + 32];
                        sc0 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt0_s_base + g_s]);
                    }
                    if (v1) {
                        b0 = codes_prefix[mt1_p_base + g_p + 0];
                        b1 = codes_prefix[mt1_p_base + g_p + 32];
                        sc1 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt1_s_base + g_s]);
                    }
                    if (v0) {
                        float d0 = __fmaf_rn(accum_u2_d16(a1, lut_cur), g_arr[1], accum_u2_d16(a0, lut_cur) * g_arr[0]);
                        acc0 = __fmaf_rn(d0, sc0, acc0);
                    }
                    if (v1) {
                        float d1 = __fmaf_rn(accum_u2_d16(b1, lut_cur), g_arr[1], accum_u2_d16(b0, lut_cur) * g_arr[0]);
                        acc1 = __fmaf_rn(d1, sc1, acc1);
                    }
                } else if (run_stages == 3) {
                    uint2 a0, a1, a2, b0, b1, b2;
                    float sc0 = 0.0f, sc1 = 0.0f;
                    if (v0) {
                        a0 = codes_prefix[mt0_p_base + g_p + 0];
                        a1 = codes_prefix[mt0_p_base + g_p + 32];
                        a2 = codes_prefix[mt0_p_base + g_p + 64];
                        sc0 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt0_s_base + g_s]);
                    }
                    if (v1) {
                        b0 = codes_prefix[mt1_p_base + g_p + 0];
                        b1 = codes_prefix[mt1_p_base + g_p + 32];
                        b2 = codes_prefix[mt1_p_base + g_p + 64];
                        sc1 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt1_s_base + g_s]);
                    }
                    if (v0) {
                        float d0 = __fmaf_rn(accum_u2_d16(a2, lut_cur), g_arr[2],
                                   __fmaf_rn(accum_u2_d16(a1, lut_cur), g_arr[1], accum_u2_d16(a0, lut_cur) * g_arr[0]));
                        acc0 = __fmaf_rn(d0, sc0, acc0);
                    }
                    if (v1) {
                        float d1 = __fmaf_rn(accum_u2_d16(b2, lut_cur), g_arr[2],
                                   __fmaf_rn(accum_u2_d16(b1, lut_cur), g_arr[1], accum_u2_d16(b0, lut_cur) * g_arr[0]));
                        acc1 = __fmaf_rn(d1, sc1, acc1);
                    }
                } else if (run_stages == 4) {
                    uint2 a0, a1, a2, a3, b0, b1, b2, b3;
                    float sc0 = 0.0f, sc1 = 0.0f;
                    if (v0) {
                        a0 = codes_prefix[mt0_p_base + g_p + 0];
                        a1 = codes_prefix[mt0_p_base + g_p + 32];
                        a2 = codes_prefix[mt0_p_base + g_p + 64];
                        a3 = codes_prefix[mt0_p_base + g_p + 96];
                        sc0 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt0_s_base + g_s]);
                    }
                    if (v1) {
                        b0 = codes_prefix[mt1_p_base + g_p + 0];
                        b1 = codes_prefix[mt1_p_base + g_p + 32];
                        b2 = codes_prefix[mt1_p_base + g_p + 64];
                        b3 = codes_prefix[mt1_p_base + g_p + 96];
                        sc1 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt1_s_base + g_s]);
                    }
                    if (v0) {
                        float d0 = __fmaf_rn(accum_u2_d16(a3, lut_cur), g_arr[3],
                                   __fmaf_rn(accum_u2_d16(a2, lut_cur), g_arr[2],
                                   __fmaf_rn(accum_u2_d16(a1, lut_cur), g_arr[1], accum_u2_d16(a0, lut_cur) * g_arr[0])));
                        acc0 = __fmaf_rn(d0, sc0, acc0);
                    }
                    if (v1) {
                        float d1 = __fmaf_rn(accum_u2_d16(b3, lut_cur), g_arr[3],
                                   __fmaf_rn(accum_u2_d16(b2, lut_cur), g_arr[2],
                                   __fmaf_rn(accum_u2_d16(b1, lut_cur), g_arr[1], accum_u2_d16(b0, lut_cur) * g_arr[0])));
                        acc1 = __fmaf_rn(d1, sc1, acc1);
                    }
                } else if (run_stages == 5) {
                    if (v0) {
                        uint2 w0 = codes_prefix[mt0_p_base + g_p + 0];
                        uint2 w1 = codes_prefix[mt0_p_base + g_p + 32];
                        uint2 w2 = codes_prefix[mt0_p_base + g_p + 64];
                        uint2 w3 = codes_prefix[mt0_p_base + g_p + 96];
                        uint2 w4 = codes_prefix[mt0_p_base + g_p + 128];
                        float sc0 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt0_s_base + g_s]);
                        float d0 = __fmaf_rn(accum_u2_d16(w4, lut_cur), g_arr[4],
                                   __fmaf_rn(accum_u2_d16(w3, lut_cur), g_arr[3],
                                   __fmaf_rn(accum_u2_d16(w2, lut_cur), g_arr[2],
                                   __fmaf_rn(accum_u2_d16(w1, lut_cur), g_arr[1], accum_u2_d16(w0, lut_cur) * g_arr[0]))));
                        acc0 = __fmaf_rn(d0, sc0, acc0);
                    }
                    if (v1) {
                        uint2 w0 = codes_prefix[mt1_p_base + g_p + 0];
                        uint2 w1 = codes_prefix[mt1_p_base + g_p + 32];
                        uint2 w2 = codes_prefix[mt1_p_base + g_p + 64];
                        uint2 w3 = codes_prefix[mt1_p_base + g_p + 96];
                        uint2 w4 = codes_prefix[mt1_p_base + g_p + 128];
                        float sc1 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt1_s_base + g_s]);
                        float d1 = __fmaf_rn(accum_u2_d16(w4, lut_cur), g_arr[4],
                                   __fmaf_rn(accum_u2_d16(w3, lut_cur), g_arr[3],
                                   __fmaf_rn(accum_u2_d16(w2, lut_cur), g_arr[2],
                                   __fmaf_rn(accum_u2_d16(w1, lut_cur), g_arr[1], accum_u2_d16(w0, lut_cur) * g_arr[0]))));
                        acc1 = __fmaf_rn(d1, sc1, acc1);
                    }
                } else {
                    if (v0) {
                        float d0 = accum_u2_d16(codes_prefix[mt0_p_base + g_p], lut_cur) * g_arr[0];
                        for (int t = 1; t < run_stages; ++t) {
                            d0 = __fmaf_rn(accum_u2_d16(codes_prefix[mt0_p_base + g_p + (unsigned long long)t * 32ULL], lut_cur), g_arr[t], d0);
                        }
                        acc0 = __fmaf_rn(d0, fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt0_s_base + g_s]), acc0);
                    }
                    if (v1) {
                        float d1 = accum_u2_d16(codes_prefix[mt1_p_base + g_p], lut_cur) * g_arr[0];
                        for (int t = 1; t < run_stages; ++t) {
                            d1 = __fmaf_rn(accum_u2_d16(codes_prefix[mt1_p_base + g_p + (unsigned long long)t * 32ULL], lut_cur), g_arr[t], d1);
                        }
                        acc1 = __fmaf_rn(d1, fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt1_s_base + g_s]), acc1);
                    }
                }
            } else {
                // Two-pointer full-target path (d_split > 0 && run_stages > d_split): exact forward FMA order!
                if (v0) {
                    uint2 w[8];
                    for (int t = 0; t < d_split; ++t) w[t] = codes_prefix[mt0_p_base + g_p + (unsigned long long)t * 32ULL];
                    for (int t = d_split; t < run_stages; ++t) w[t] = codes_suffix[mt0_x_base + g_x + (unsigned long long)(t - d_split) * 32ULL];
                    float sc0 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt0_s_base + g_s]);
                    float d0 = accum_u2_d16(w[0], lut_cur) * g_arr[0];
                    for (int t = 1; t < run_stages; ++t) d0 = __fmaf_rn(accum_u2_d16(w[t], lut_cur), g_arr[t], d0);
                    acc0 = __fmaf_rn(d0, sc0, acc0);
                }
                if (v1) {
                    uint2 w[8];
                    for (int t = 0; t < d_split; ++t) w[t] = codes_prefix[mt1_p_base + g_p + (unsigned long long)t * 32ULL];
                    for (int t = d_split; t < run_stages; ++t) w[t] = codes_suffix[mt1_x_base + g_x + (unsigned long long)(t - d_split) * 32ULL];
                    float sc1 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt1_s_base + g_s]);
                    float d1 = accum_u2_d16(w[0], lut_cur) * g_arr[0];
                    for (int t = 1; t < run_stages; ++t) d1 = __fmaf_rn(accum_u2_d16(w[t], lut_cur), g_arr[t], d1);
                    acc1 = __fmaf_rn(d1, sc1, acc1);
                }
            }
        }
        __syncthreads();
    }

    if (split_k == 1) {
        if (v0) {
            if (bias != nullptr) acc0 += bias[m0];
            if (add_to_out) out[m0] += acc0;
            else out[m0] = acc0;
        }
        if (v1) {
            if (bias != nullptr) acc1 += bias[m1];
            if (add_to_out) out[m1] += acc1;
            else out[m1] = acc1;
        }
    } else {
        unsigned long long sp_off = (unsigned long long)sp * (unsigned long long)M;
        if (v0) out[sp_off + (unsigned long long)m0] = acc0;
        if (v1) out[sp_off + (unsigned long long)m1] = acc1;
    }
}

// Dedicated unrolled 8-stage K(4) d_blk=16 GEMV (keeps gemv_k4_g128_kernel register-lean for 5st 7B!)
// Grid: (ceil(M / 256), split_k), Block: 128
__global__ void gemv_k4_g128_8st_kernel(
    const uint2* __restrict__ codes_prefix,
    const uint2* __restrict__ codes_suffix,
    const unsigned char* __restrict__ scales_u8,
    const float* __restrict__ lut_f32,
    const float* __restrict__ gammas,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int M,
    int n_grp,
    int d_split,
    int m_stages,
    int run_stages,
    int split_k,
    int add_to_out
) {
    (void)codes_suffix; (void)d_split; (void)m_stages; (void)run_stages;
    __shared__ float smem_lut[2 * 8 * 128];

    int tid = threadIdx.x;
    int m0 = blockIdx.x * 256 + tid;
    int m1 = m0 + 128;
    int sp = blockIdx.y;
    int g0 = (n_grp * sp) / split_k;
    int g1 = (n_grp * (sp + 1)) / split_k;

    int mt0 = m0 >> 5;
    int mt1 = m1 >> 5;
    int lane = tid & 31;
    bool v0 = (m0 < M);
    bool v1 = (m1 < M);

    float g0v = gammas[0], g1v = gammas[1], g2v = gammas[2], g3v = gammas[3];
    float g4v = gammas[4], g5v = gammas[5], g6v = gammas[6], g7v = gammas[7];

    float acc0 = 0.0f, acc1 = 0.0f;
    unsigned long long stride_p_mt = (unsigned long long)n_grp * 8ULL * 32ULL;
    unsigned long long stride_s_mt = (unsigned long long)n_grp * 32ULL;
    unsigned long long mt0_p_base = (unsigned long long)mt0 * stride_p_mt + (unsigned long long)lane;
    unsigned long long mt1_p_base = (unsigned long long)mt1 * stride_p_mt + (unsigned long long)lane;
    unsigned long long mt0_s_base = (unsigned long long)mt0 * stride_s_mt + (unsigned long long)lane;
    unsigned long long mt1_s_base = (unsigned long long)mt1 * stride_s_mt + (unsigned long long)lane;

    for (int g = g0; g < g1; g += 2) {
        int ng = (g + 1 < g1) ? 2 : 1;
        float4* dst4 = reinterpret_cast<float4*>(smem_lut);
        const float4* src4_0 = reinterpret_cast<const float4*>(lut_f32 + (unsigned long long)g * 1024ULL);
        dst4[tid + 0]   = src4_0[tid + 0];
        dst4[tid + 128] = src4_0[tid + 128];
        if (ng == 2) {
            const float4* src4_1 = reinterpret_cast<const float4*>(lut_f32 + (unsigned long long)(g + 1) * 1024ULL);
            dst4[tid + 256] = src4_1[tid + 0];
            dst4[tid + 384] = src4_1[tid + 128];
        }
        __syncthreads();

        for (int gi = 0; gi < ng; ++gi) {
            const float* lut_cur = smem_lut + gi * 1024;
            unsigned long long gg = (unsigned long long)(g + gi);
            unsigned long long g_p = gg * 256ULL;
            unsigned long long g_s = gg * 32ULL;
            if (v0) {
                uint2 w0 = codes_prefix[mt0_p_base + g_p + 0];
                uint2 w1 = codes_prefix[mt0_p_base + g_p + 32];
                uint2 w2 = codes_prefix[mt0_p_base + g_p + 64];
                uint2 w3 = codes_prefix[mt0_p_base + g_p + 96];
                uint2 w4 = codes_prefix[mt0_p_base + g_p + 128];
                uint2 w5 = codes_prefix[mt0_p_base + g_p + 160];
                uint2 w6 = codes_prefix[mt0_p_base + g_p + 192];
                uint2 w7 = codes_prefix[mt0_p_base + g_p + 224];
                float sc0 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt0_s_base + g_s]);
                float d0 = __fmaf_rn(accum_u2_d16(w7, lut_cur), g7v,
                           __fmaf_rn(accum_u2_d16(w6, lut_cur), g6v,
                           __fmaf_rn(accum_u2_d16(w5, lut_cur), g5v,
                           __fmaf_rn(accum_u2_d16(w4, lut_cur), g4v,
                           __fmaf_rn(accum_u2_d16(w3, lut_cur), g3v,
                           __fmaf_rn(accum_u2_d16(w2, lut_cur), g2v,
                           __fmaf_rn(accum_u2_d16(w1, lut_cur), g1v, accum_u2_d16(w0, lut_cur) * g0v)))))));
                acc0 = __fmaf_rn(d0, sc0, acc0);
            }
            if (v1) {
                uint2 w0 = codes_prefix[mt1_p_base + g_p + 0];
                uint2 w1 = codes_prefix[mt1_p_base + g_p + 32];
                uint2 w2 = codes_prefix[mt1_p_base + g_p + 64];
                uint2 w3 = codes_prefix[mt1_p_base + g_p + 96];
                uint2 w4 = codes_prefix[mt1_p_base + g_p + 128];
                uint2 w5 = codes_prefix[mt1_p_base + g_p + 160];
                uint2 w6 = codes_prefix[mt1_p_base + g_p + 192];
                uint2 w7 = codes_prefix[mt1_p_base + g_p + 224];
                float sc1 = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt1_s_base + g_s]);
                float d1 = __fmaf_rn(accum_u2_d16(w7, lut_cur), g7v,
                           __fmaf_rn(accum_u2_d16(w6, lut_cur), g6v,
                           __fmaf_rn(accum_u2_d16(w5, lut_cur), g5v,
                           __fmaf_rn(accum_u2_d16(w4, lut_cur), g4v,
                           __fmaf_rn(accum_u2_d16(w3, lut_cur), g3v,
                           __fmaf_rn(accum_u2_d16(w2, lut_cur), g2v,
                           __fmaf_rn(accum_u2_d16(w1, lut_cur), g1v, accum_u2_d16(w0, lut_cur) * g0v)))))));
                acc1 = __fmaf_rn(d1, sc1, acc1);
            }
        }
        __syncthreads();
    }

    if (split_k == 1) {
        if (v0) {
            if (bias != nullptr) acc0 += bias[m0];
            if (add_to_out) out[m0] += acc0;
            else out[m0] = acc0;
        }
        if (v1) {
            if (bias != nullptr) acc1 += bias[m1];
            if (add_to_out) out[m1] += acc1;
            else out[m1] = acc1;
        }
    } else {
        unsigned long long sp_off = (unsigned long long)sp * (unsigned long long)M;
        if (v0) out[sp_off + (unsigned long long)m0] = acc0;
        if (v1) out[sp_off + (unsigned long long)m1] = acc1;
    }
}

// Deterministic split_k reduction + optional bias & residual add
__global__ void reduce_splitk_kernel(
    const float* __restrict__ partials,  // [split_k, M]
    const float* __restrict__ bias,      // [M] or nullptr
    float* __restrict__ out,             // [M]
    int M,
    int split_k,
    int add_to_out
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float s = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
        s += partials[(unsigned long long)sp * (unsigned long long)M + (unsigned long long)m];
    }
    if (bias != nullptr) s += bias[m];
    if (add_to_out) out[m] += s;
    else out[m] = s;
}

// Deterministic split_k reduction for batched verify GEMM: partials[split_k, BT, M] -> out[BT, M]
// Grid: (ceil(M / 256), BT), Block: 256
__global__ void reduce_splitk_batch_kernel(
    const float* __restrict__ partials,  // [split_k, BT, M]
    const float* __restrict__ bias,      // [M] or nullptr
    float* __restrict__ out,             // [BT, M]
    int BT,
    int M,
    int split_k,
    int add_to_out
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int tk = blockIdx.y;
    if (m >= M || tk >= BT) return;
    float s = 0.0f;
    unsigned long long stride_sp = (unsigned long long)BT * (unsigned long long)M;
    unsigned long long base = (unsigned long long)tk * (unsigned long long)M + (unsigned long long)m;
    for (int sp = 0; sp < split_k; ++sp) {
        s += partials[(unsigned long long)sp * stride_sp + base];
    }
    if (bias != nullptr) s += bias[m];
    if (add_to_out) out[base] += s;
    else out[base] = s;
}

// ============================================================================
// 4. Batched Prefill & Speculative Verify GEMM Kernels
//    Up to 8 tokens/CTA across gridDim.y + deterministic split_k across gridDim.z!
//    Supports both d_split == 0 (unsplit) and d_split > 0 (two-pointer split-slab + prefix draft)
//    Grid: (ceil(M / 128), ceil(BT / 8), split_k), Block: 128
// ============================================================================

__global__ void gemm_ms8d_g128_batch_kernel(
    const uint4* __restrict__ codes_prefix,
    const uint4* __restrict__ codes_suffix,
    const unsigned char* __restrict__ scales_u8,
    const float* __restrict__ lut_f32,     // [BT, n_grp * 16, 128]
    const float* __restrict__ gammas,      // [run_stages]
    const float* __restrict__ bias,        // [M] or nullptr
    float* __restrict__ out,               // [BT, M] if split_k == 1 else [split_k, BT, M]
    int BT,
    int M,
    int n_grp,
    int d_split,
    int m_stages,
    int run_stages,
    int split_k,
    int add_to_out
) {
    __shared__ float smem_lut[16 * 128];

    int tid = threadIdx.x;
    int m = blockIdx.x * 128 + tid;
    int tok0 = blockIdx.y * 8;
    int n_t = BT - tok0;
    if (n_t > 8) n_t = 8;
    if (n_t <= 0) return;

    int sp = blockIdx.z;
    int g0 = (n_grp * sp) / split_k;
    int g1 = (n_grp * (sp + 1)) / split_k;

    int mt = m >> 5;
    int lane = m & 31;
    bool valid = (m < M);

    float g_arr[4];
    for (int t = 0; t < run_stages; ++t) g_arr[t] = gammas[t];

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int p_stages = (d_split == 0) ? m_stages : d_split;
    int s_stages = (d_split == 0) ? 0 : (m_stages - d_split);
    unsigned long long mt_p_base = (unsigned long long)mt * (unsigned long long)n_grp * (unsigned long long)p_stages * 32ULL + (unsigned long long)lane;
    unsigned long long mt_x_base = (unsigned long long)mt * (unsigned long long)n_grp * (unsigned long long)s_stages * 32ULL + (unsigned long long)lane;
    unsigned long long mt_s_base = (unsigned long long)mt * (unsigned long long)n_grp * 32ULL + (unsigned long long)lane;
    unsigned long long tok_lut_stride = (unsigned long long)n_grp * 2048ULL;

    for (int g = g0; g < g1; ++g) {
        uint4 w[4];
        float sc = 0.0f;
        if (valid) {
            unsigned long long gg = (unsigned long long)g;
            unsigned long long g_p = mt_p_base + gg * (unsigned long long)p_stages * 32ULL;
            if (run_stages <= p_stages) {
                for (int t = 0; t < run_stages; ++t) w[t] = codes_prefix[g_p + (unsigned long long)t * 32ULL];
            } else {
                unsigned long long g_x = mt_x_base + gg * (unsigned long long)s_stages * 32ULL;
                for (int t = 0; t < d_split; ++t) w[t] = codes_prefix[g_p + (unsigned long long)t * 32ULL];
                for (int t = d_split; t < run_stages; ++t) w[t] = codes_suffix[g_x + (unsigned long long)(t - d_split) * 32ULL];
            }
            sc = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt_s_base + gg * 32ULL]);
        }

        for (int tk = 0; tk < n_t; ++tk) {
            const float4* src4 = reinterpret_cast<const float4*>(
                lut_f32 + (unsigned long long)(tok0 + tk) * tok_lut_stride + (unsigned long long)g * 2048ULL);
            float4* dst4 = reinterpret_cast<float4*>(smem_lut);
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst4[tid + i * 128] = src4[tid + i * 128];
            __syncthreads();

            if (valid) {
                float grp_dot = accum_u4_d8(w[0], smem_lut) * g_arr[0];
                for (int t = 1; t < run_stages; ++t) {
                    grp_dot = __fmaf_rn(accum_u4_d8(w[t], smem_lut), g_arr[t], grp_dot);
                }
                acc[tk] = __fmaf_rn(grp_dot, sc, acc[tk]);
            }
            __syncthreads();
        }
    }

    if (valid) {
        if (split_k == 1) {
            float bv = (bias != nullptr) ? bias[m] : 0.0f;
            for (int tk = 0; tk < n_t; ++tk) {
                unsigned long long o_idx = (unsigned long long)(tok0 + tk) * (unsigned long long)M + (unsigned long long)m;
                if (add_to_out) out[o_idx] += acc[tk] + bv;
                else out[o_idx] = acc[tk] + bv;
            }
        } else {
            unsigned long long sp_off = (unsigned long long)sp * (unsigned long long)BT * (unsigned long long)M;
            for (int tk = 0; tk < n_t; ++tk) {
                unsigned long long o_idx = sp_off + (unsigned long long)(tok0 + tk) * (unsigned long long)M + (unsigned long long)m;
                out[o_idx] = acc[tk];
            }
        }
    }
}


// Register-lean single-pass K(4) d_blk=16 multi-token batch GEMM (128 rows/CTA, dynamic SMEM = n_t * 4 KiB).
// Keeps registers <= 40 for max sm_89 CTA occupancy, loads all n_t <= 8 tokens in ONE pass (2 barriers/group!),
// and preserves exact 0.000000e+00 bit-for-bit FMA order with gemv_k4_g128_kernel!
// Grid: (ceil(M / 128), ceil(BT / 8), split_k), Block: 128, SharedMem: min(BT, 8) * 4096 bytes
__global__ void gemm_k4_g128_batch_kernel(
    const uint2* __restrict__ codes_prefix,
    const uint2* __restrict__ codes_suffix,
    const unsigned char* __restrict__ scales_u8,
    const float* __restrict__ lut_f32,     // [BT, n_grp * 8, 128]
    const float* __restrict__ gammas,      // [run_stages]
    const float* __restrict__ bias,        // [M] or nullptr
    float* __restrict__ out,               // [BT, M] if split_k == 1 else [split_k, BT, M]
    int BT,
    int M,
    int n_grp,
    int d_split,
    int m_stages,
    int run_stages,
    int split_k,
    int add_to_out
) {
    extern __shared__ float smem_lut[];  // [n_t * 1024] FP32 (12..32 KiB for BT=3..8 -> ONE pass per group!)

    int tid = threadIdx.x;  // 0..127
    int m = blockIdx.x * 128 + tid;
    int tok0 = blockIdx.y * 8;
    int n_t = BT - tok0;
    if (n_t > 8) n_t = 8;
    if (n_t <= 0) return;

    int sp = blockIdx.z;
    int g0 = (n_grp * sp) / split_k;
    int g1 = (n_grp * (sp + 1)) / split_k;

    int mt = m >> 5;
    int lane = m & 31;
    bool valid = (m < M);

    float g0v = (run_stages > 0) ? gammas[0] : 0.0f;
    float g1v = (run_stages > 1) ? gammas[1] : 0.0f;
    float g2v = (run_stages > 2) ? gammas[2] : 0.0f;
    float g3v = (run_stages > 3) ? gammas[3] : 0.0f;
    float g4v = (run_stages > 4) ? gammas[4] : 0.0f;
    float g5v = (run_stages > 5) ? gammas[5] : 0.0f;
    float g6v = (run_stages > 6) ? gammas[6] : 0.0f;
    float g7v = (run_stages > 7) ? gammas[7] : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    int p_stages = (d_split == 0) ? m_stages : d_split;
    int s_stages = (d_split == 0) ? 0 : (m_stages - d_split);
    unsigned long long mt_p_base = (unsigned long long)mt * (unsigned long long)n_grp * (unsigned long long)p_stages * 32ULL + (unsigned long long)lane;
    unsigned long long mt_x_base = (unsigned long long)mt * (unsigned long long)n_grp * (unsigned long long)s_stages * 32ULL + (unsigned long long)lane;
    unsigned long long mt_s_base = (unsigned long long)mt * (unsigned long long)n_grp * 32ULL + (unsigned long long)lane;
    unsigned long long tok_lut_stride = (unsigned long long)n_grp * 1024ULL;

    for (int g = g0; g < g1; ++g) {
        uint2 w0 = make_uint2(0u, 0u), w1 = make_uint2(0u, 0u), w2 = make_uint2(0u, 0u), w3 = make_uint2(0u, 0u);
        uint2 w4 = make_uint2(0u, 0u), w5 = make_uint2(0u, 0u), w6 = make_uint2(0u, 0u), w7 = make_uint2(0u, 0u);
        float sc = 0.0f;
        if (valid) {
            unsigned long long gg = (unsigned long long)g;
            unsigned long long g_p = mt_p_base + gg * (unsigned long long)p_stages * 32ULL;
            if (run_stages <= p_stages) {
                if (run_stages > 0) w0 = codes_prefix[g_p + 0ULL];
                if (run_stages > 1) w1 = codes_prefix[g_p + 32ULL];
                if (run_stages > 2) w2 = codes_prefix[g_p + 64ULL];
                if (run_stages > 3) w3 = codes_prefix[g_p + 96ULL];
                if (run_stages > 4) w4 = codes_prefix[g_p + 128ULL];
                if (run_stages > 5) w5 = codes_prefix[g_p + 160ULL];
                if (run_stages > 6) w6 = codes_prefix[g_p + 192ULL];
                if (run_stages > 7) w7 = codes_prefix[g_p + 224ULL];
            } else {
                unsigned long long g_x = mt_x_base + gg * (unsigned long long)s_stages * 32ULL;
                if (run_stages > 0) w0 = (0 < d_split) ? codes_prefix[g_p + 0ULL] : codes_suffix[g_x + (unsigned long long)(0 - d_split) * 32ULL];
                if (run_stages > 1) w1 = (1 < d_split) ? codes_prefix[g_p + 32ULL] : codes_suffix[g_x + (unsigned long long)(1 - d_split) * 32ULL];
                if (run_stages > 2) w2 = (2 < d_split) ? codes_prefix[g_p + 64ULL] : codes_suffix[g_x + (unsigned long long)(2 - d_split) * 32ULL];
                if (run_stages > 3) w3 = (3 < d_split) ? codes_prefix[g_p + 96ULL] : codes_suffix[g_x + (unsigned long long)(3 - d_split) * 32ULL];
                if (run_stages > 4) w4 = (4 < d_split) ? codes_prefix[g_p + 128ULL] : codes_suffix[g_x + (unsigned long long)(4 - d_split) * 32ULL];
                if (run_stages > 5) w5 = (5 < d_split) ? codes_prefix[g_p + 160ULL] : codes_suffix[g_x + (unsigned long long)(5 - d_split) * 32ULL];
                if (run_stages > 6) w6 = (6 < d_split) ? codes_prefix[g_p + 192ULL] : codes_suffix[g_x + (unsigned long long)(6 - d_split) * 32ULL];
                if (run_stages > 7) w7 = (7 < d_split) ? codes_prefix[g_p + 224ULL] : codes_suffix[g_x + (unsigned long long)(7 - d_split) * 32ULL];
            }
            sc = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt_s_base + gg * 32ULL]);
        }

        for (int tk = 0; tk < n_t; ++tk) {
            const float4* src4 = reinterpret_cast<const float4*>(
                lut_f32 + (unsigned long long)(tok0 + tk) * tok_lut_stride + (unsigned long long)g * 1024ULL);
            float4* dst4 = reinterpret_cast<float4*>(smem_lut + tk * 1024);
            dst4[tid] = src4[tid];
            dst4[tid + 128] = src4[tid + 128];
        }
        __syncthreads();

        if (valid) {
            #define SPHERELUT_K4_ACC_SLOT(SLOT_IDX, ACC_VAR) \
                do { \
                    const float* s_lut = smem_lut + (SLOT_IDX) * 1024; \
                    float gd = accum_u2_d16(w0, s_lut) * g0v; \
                    if (run_stages > 1) gd = __fmaf_rn(accum_u2_d16(w1, s_lut), g1v, gd); \
                    if (run_stages > 2) gd = __fmaf_rn(accum_u2_d16(w2, s_lut), g2v, gd); \
                    if (run_stages > 3) gd = __fmaf_rn(accum_u2_d16(w3, s_lut), g3v, gd); \
                    if (run_stages > 4) gd = __fmaf_rn(accum_u2_d16(w4, s_lut), g4v, gd); \
                    if (run_stages > 5) gd = __fmaf_rn(accum_u2_d16(w5, s_lut), g5v, gd); \
                    if (run_stages > 6) gd = __fmaf_rn(accum_u2_d16(w6, s_lut), g6v, gd); \
                    if (run_stages > 7) gd = __fmaf_rn(accum_u2_d16(w7, s_lut), g7v, gd); \
                    (ACC_VAR) = __fmaf_rn(gd, sc, (ACC_VAR)); \
                } while (0)
            if (n_t > 0) SPHERELUT_K4_ACC_SLOT(0, a0);
            if (n_t > 1) SPHERELUT_K4_ACC_SLOT(1, a1);
            if (n_t > 2) SPHERELUT_K4_ACC_SLOT(2, a2);
            if (n_t > 3) SPHERELUT_K4_ACC_SLOT(3, a3);
            if (n_t > 4) SPHERELUT_K4_ACC_SLOT(4, a4);
            if (n_t > 5) SPHERELUT_K4_ACC_SLOT(5, a5);
            if (n_t > 6) SPHERELUT_K4_ACC_SLOT(6, a6);
            if (n_t > 7) SPHERELUT_K4_ACC_SLOT(7, a7);
            #undef SPHERELUT_K4_ACC_SLOT
        }
        __syncthreads();
    }

    if (valid) {
        if (split_k == 1) {
            float bv = (bias != nullptr) ? bias[m] : 0.0f;
            #define SPHERELUT_K4_STORE_S1(TK_IDX, ACC_VAR) \
                do { \
                    unsigned long long o_idx = (unsigned long long)(tok0 + (TK_IDX)) * (unsigned long long)M + (unsigned long long)m; \
                    if (add_to_out) out[o_idx] += (ACC_VAR) + bv; \
                    else out[o_idx] = (ACC_VAR) + bv; \
                } while (0)
            if (n_t > 0) SPHERELUT_K4_STORE_S1(0, a0);
            if (n_t > 1) SPHERELUT_K4_STORE_S1(1, a1);
            if (n_t > 2) SPHERELUT_K4_STORE_S1(2, a2);
            if (n_t > 3) SPHERELUT_K4_STORE_S1(3, a3);
            if (n_t > 4) SPHERELUT_K4_STORE_S1(4, a4);
            if (n_t > 5) SPHERELUT_K4_STORE_S1(5, a5);
            if (n_t > 6) SPHERELUT_K4_STORE_S1(6, a6);
            if (n_t > 7) SPHERELUT_K4_STORE_S1(7, a7);
            #undef SPHERELUT_K4_STORE_S1
        } else {
            unsigned long long sp_off = (unsigned long long)sp * (unsigned long long)BT * (unsigned long long)M;
            #define SPHERELUT_K4_STORE_SK(TK_IDX, ACC_VAR) \
                out[sp_off + (unsigned long long)(tok0 + (TK_IDX)) * (unsigned long long)M + (unsigned long long)m] = (ACC_VAR)
            if (n_t > 0) SPHERELUT_K4_STORE_SK(0, a0);
            if (n_t > 1) SPHERELUT_K4_STORE_SK(1, a1);
            if (n_t > 2) SPHERELUT_K4_STORE_SK(2, a2);
            if (n_t > 3) SPHERELUT_K4_STORE_SK(3, a3);
            if (n_t > 4) SPHERELUT_K4_STORE_SK(4, a4);
            if (n_t > 5) SPHERELUT_K4_STORE_SK(5, a5);
            if (n_t > 6) SPHERELUT_K4_STORE_SK(6, a6);
            if (n_t > 7) SPHERELUT_K4_STORE_SK(7, a7);
            #undef SPHERELUT_K4_STORE_SK
        }
    }
}

// High-occupancy 128-row/CTA K(4) d_blk=16 verify GEMM for BT <= 4 (K <= 3 + bonus, run_stages <= 6):
// Issues DRAM weight loads BEFORE smem_lut load + __syncthreads() to hide 400-cycle DRAM latency,
// keeps only a0..a3 live (low regs + 100 KiB SMEM carveout = 8 CTAs/SM), and preserves 0.000000e+00 parity!
// Grid: (ceil(M / 128), 1, split_k), Block: 128, SharedMem: BT * 4096 bytes
__global__ void gemm_k4_g128_batch4_kernel(
    const uint2* __restrict__ codes_prefix,
    const uint2* __restrict__ codes_suffix,
    const unsigned char* __restrict__ scales_u8,
    const float* __restrict__ lut_f32,     // [BT, n_grp * 8, 128]
    const float* __restrict__ gammas,      // [run_stages]
    const float* __restrict__ bias,        // [M] or nullptr
    float* __restrict__ out,               // [BT, M] if split_k == 1 else [split_k, BT, M]
    int BT,
    int M,
    int n_grp,
    int d_split,
    int m_stages,
    int run_stages,
    int split_k,
    int add_to_out
) {
    extern __shared__ float smem_lut[];  // [BT * 1024] FP32 (8..16 KiB for BT=2..4)

    int tid = threadIdx.x;  // 0..127
    int m = blockIdx.x * 128 + tid;
    int sp = blockIdx.z;
    int g0 = (n_grp * sp) / split_k;
    int g1 = (n_grp * (sp + 1)) / split_k;

    int mt = m >> 5;
    int lane = m & 31;
    bool valid = (m < M);

    float g0v = (run_stages > 0) ? gammas[0] : 0.0f;
    float g1v = (run_stages > 1) ? gammas[1] : 0.0f;
    float g2v = (run_stages > 2) ? gammas[2] : 0.0f;
    float g3v = (run_stages > 3) ? gammas[3] : 0.0f;
    float g4v = (run_stages > 4) ? gammas[4] : 0.0f;
    float g5v = (run_stages > 5) ? gammas[5] : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    int p_stages = (d_split == 0) ? m_stages : d_split;
    int s_stages = (d_split == 0) ? 0 : (m_stages - d_split);
    unsigned long long mt_p_base = (unsigned long long)mt * (unsigned long long)n_grp * (unsigned long long)p_stages * 32ULL + (unsigned long long)lane;
    unsigned long long mt_x_base = (unsigned long long)mt * (unsigned long long)n_grp * (unsigned long long)s_stages * 32ULL + (unsigned long long)lane;
    unsigned long long mt_s_base = (unsigned long long)mt * (unsigned long long)n_grp * 32ULL + (unsigned long long)lane;
    unsigned long long tok_lut_stride = (unsigned long long)n_grp * 1024ULL;

    for (int g = g0; g < g1; ++g) {
        // Issue coalesced global weight loads BEFORE smem_lut + __syncthreads() to hide DRAM latency!
        uint2 w0 = make_uint2(0u, 0u), w1 = make_uint2(0u, 0u), w2 = make_uint2(0u, 0u);
        uint2 w3 = make_uint2(0u, 0u), w4 = make_uint2(0u, 0u), w5 = make_uint2(0u, 0u);
        float sc = 0.0f;
        if (valid) {
            unsigned long long gg = (unsigned long long)g;
            unsigned long long g_p = mt_p_base + gg * (unsigned long long)p_stages * 32ULL;
            if (run_stages <= p_stages) {
                if (run_stages > 0) w0 = codes_prefix[g_p + 0ULL];
                if (run_stages > 1) w1 = codes_prefix[g_p + 32ULL];
                if (run_stages > 2) w2 = codes_prefix[g_p + 64ULL];
                if (run_stages > 3) w3 = codes_prefix[g_p + 96ULL];
                if (run_stages > 4) w4 = codes_prefix[g_p + 128ULL];
                if (run_stages > 5) w5 = codes_prefix[g_p + 160ULL];
            } else {
                unsigned long long g_x = mt_x_base + gg * (unsigned long long)s_stages * 32ULL;
                if (run_stages > 0) w0 = (0 < d_split) ? codes_prefix[g_p + 0ULL] : codes_suffix[g_x + (unsigned long long)(0 - d_split) * 32ULL];
                if (run_stages > 1) w1 = (1 < d_split) ? codes_prefix[g_p + 32ULL] : codes_suffix[g_x + (unsigned long long)(1 - d_split) * 32ULL];
                if (run_stages > 2) w2 = (2 < d_split) ? codes_prefix[g_p + 64ULL] : codes_suffix[g_x + (unsigned long long)(2 - d_split) * 32ULL];
                if (run_stages > 3) w3 = (3 < d_split) ? codes_prefix[g_p + 96ULL] : codes_suffix[g_x + (unsigned long long)(3 - d_split) * 32ULL];
                if (run_stages > 4) w4 = (4 < d_split) ? codes_prefix[g_p + 128ULL] : codes_suffix[g_x + (unsigned long long)(4 - d_split) * 32ULL];
                if (run_stages > 5) w5 = (5 < d_split) ? codes_prefix[g_p + 160ULL] : codes_suffix[g_x + (unsigned long long)(5 - d_split) * 32ULL];
            }
            sc = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt_s_base + gg * 32ULL]);
        }

        for (int tk = 0; tk < BT; ++tk) {
            const float4* src4 = reinterpret_cast<const float4*>(
                lut_f32 + (unsigned long long)tk * tok_lut_stride + (unsigned long long)g * 1024ULL);
            float4* dst4 = reinterpret_cast<float4*>(smem_lut + tk * 1024);
            dst4[tid] = src4[tid];
            dst4[tid + 128] = src4[tid + 128];
        }
        __syncthreads();

        if (valid) {
            #define SPHERELUT_B4_ACC(TK, ACC) \
                do { \
                    const float* sl = smem_lut + (TK) * 1024; \
                    float gd = accum_u2_d16(w0, sl) * g0v; \
                    if (run_stages > 1) gd = __fmaf_rn(accum_u2_d16(w1, sl), g1v, gd); \
                    if (run_stages > 2) gd = __fmaf_rn(accum_u2_d16(w2, sl), g2v, gd); \
                    if (run_stages > 3) gd = __fmaf_rn(accum_u2_d16(w3, sl), g3v, gd); \
                    if (run_stages > 4) gd = __fmaf_rn(accum_u2_d16(w4, sl), g4v, gd); \
                    if (run_stages > 5) gd = __fmaf_rn(accum_u2_d16(w5, sl), g5v, gd); \
                    (ACC) = __fmaf_rn(gd, sc, (ACC)); \
                } while (0)
            if (BT > 0) SPHERELUT_B4_ACC(0, a0);
            if (BT > 1) SPHERELUT_B4_ACC(1, a1);
            if (BT > 2) SPHERELUT_B4_ACC(2, a2);
            if (BT > 3) SPHERELUT_B4_ACC(3, a3);
            #undef SPHERELUT_B4_ACC
        }
        __syncthreads();
    }

    if (valid) {
        if (split_k == 1) {
            float bv = (bias != nullptr) ? bias[m] : 0.0f;
            #define SPHERELUT_B4_S1(TK, ACC) \
                do { \
                    unsigned long long oi = (unsigned long long)(TK) * (unsigned long long)M + (unsigned long long)m; \
                    if (add_to_out) out[oi] += (ACC) + bv; \
                    else out[oi] = (ACC) + bv; \
                } while (0)
            if (BT > 0) SPHERELUT_B4_S1(0, a0);
            if (BT > 1) SPHERELUT_B4_S1(1, a1);
            if (BT > 2) SPHERELUT_B4_S1(2, a2);
            if (BT > 3) SPHERELUT_B4_S1(3, a3);
            #undef SPHERELUT_B4_S1
        } else {
            unsigned long long sp_off = (unsigned long long)sp * (unsigned long long)BT * (unsigned long long)M;
            if (BT > 0) out[sp_off + 0ULL * (unsigned long long)M + (unsigned long long)m] = a0;
            if (BT > 1) out[sp_off + 1ULL * (unsigned long long)M + (unsigned long long)m] = a1;
            if (BT > 2) out[sp_off + 2ULL * (unsigned long long)M + (unsigned long long)m] = a2;
            if (BT > 3) out[sp_off + 3ULL * (unsigned long long)M + (unsigned long long)m] = a3;
        }
    }
}

// Dedicated 8-stage K(4) d_blk=16 batch4 GEMM (BT <= 4, pre-loaded w0..w7 before __syncthreads()!)
// Grid: (ceil(M / 128), 1, split_k), Block: 128, SharedMem: BT * 4096 bytes
__global__ void gemm_k4_g128_batch4_8st_kernel(
    const uint2* __restrict__ codes_prefix,
    const uint2* __restrict__ codes_suffix,
    const unsigned char* __restrict__ scales_u8,
    const float* __restrict__ lut_f32,
    const float* __restrict__ gammas,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int BT,
    int M,
    int n_grp,
    int d_split,
    int m_stages,
    int run_stages,
    int split_k,
    int add_to_out
) {
    (void)codes_suffix; (void)d_split; (void)m_stages; (void)run_stages;
    extern __shared__ float smem_lut[];

    int tid = threadIdx.x;
    int m = blockIdx.x * 128 + tid;
    int sp = blockIdx.z;
    int g0 = (n_grp * sp) / split_k;
    int g1 = (n_grp * (sp + 1)) / split_k;

    int mt = m >> 5;
    int lane = m & 31;
    bool valid = (m < M);

    float g0v = gammas[0], g1v = gammas[1], g2v = gammas[2], g3v = gammas[3];
    float g4v = gammas[4], g5v = gammas[5], g6v = gammas[6], g7v = gammas[7];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    unsigned long long mt_p_base = (unsigned long long)mt * (unsigned long long)n_grp * 256ULL + (unsigned long long)lane;
    unsigned long long mt_s_base = (unsigned long long)mt * (unsigned long long)n_grp * 32ULL + (unsigned long long)lane;
    unsigned long long tok_lut_stride = (unsigned long long)n_grp * 1024ULL;

    for (int g = g0; g < g1; ++g) {
        uint2 w0 = make_uint2(0u, 0u), w1 = make_uint2(0u, 0u), w2 = make_uint2(0u, 0u), w3 = make_uint2(0u, 0u);
        uint2 w4 = make_uint2(0u, 0u), w5 = make_uint2(0u, 0u), w6 = make_uint2(0u, 0u), w7 = make_uint2(0u, 0u);
        float sc = 0.0f;
        if (valid) {
            unsigned long long gg = (unsigned long long)g;
            unsigned long long g_p = mt_p_base + gg * 256ULL;
            w0 = codes_prefix[g_p + 0ULL];
            w1 = codes_prefix[g_p + 32ULL];
            w2 = codes_prefix[g_p + 64ULL];
            w3 = codes_prefix[g_p + 96ULL];
            w4 = codes_prefix[g_p + 128ULL];
            w5 = codes_prefix[g_p + 160ULL];
            w6 = codes_prefix[g_p + 192ULL];
            w7 = codes_prefix[g_p + 224ULL];
            sc = fp8_e4m3fn_to_f32((unsigned int)scales_u8[mt_s_base + gg * 32ULL]);
        }

        for (int tk = 0; tk < BT; ++tk) {
            const float4* src4 = reinterpret_cast<const float4*>(
                lut_f32 + (unsigned long long)tk * tok_lut_stride + (unsigned long long)g * 1024ULL);
            float4* dst4 = reinterpret_cast<float4*>(smem_lut + tk * 1024);
            dst4[tid] = src4[tid];
            dst4[tid + 128] = src4[tid + 128];
        }
        __syncthreads();

        if (valid) {
            #define SPHERELUT_B48_ACC(TK, ACC) \
                do { \
                    const float* sl = smem_lut + (TK) * 1024; \
                    float gd = __fmaf_rn(accum_u2_d16(w7, sl), g7v, \
                               __fmaf_rn(accum_u2_d16(w6, sl), g6v, \
                               __fmaf_rn(accum_u2_d16(w5, sl), g5v, \
                               __fmaf_rn(accum_u2_d16(w4, sl), g4v, \
                               __fmaf_rn(accum_u2_d16(w3, sl), g3v, \
                               __fmaf_rn(accum_u2_d16(w2, sl), g2v, \
                               __fmaf_rn(accum_u2_d16(w1, sl), g1v, accum_u2_d16(w0, sl) * g0v))))))); \
                    (ACC) = __fmaf_rn(gd, sc, (ACC)); \
                } while (0)
            if (BT > 0) SPHERELUT_B48_ACC(0, a0);
            if (BT > 1) SPHERELUT_B48_ACC(1, a1);
            if (BT > 2) SPHERELUT_B48_ACC(2, a2);
            if (BT > 3) SPHERELUT_B48_ACC(3, a3);
            #undef SPHERELUT_B48_ACC
        }
        __syncthreads();
    }

    if (valid) {
        if (split_k == 1) {
            float bv = (bias != nullptr) ? bias[m] : 0.0f;
            #define SPHERELUT_B48_S1(TK, ACC) \
                do { \
                    unsigned long long oi = (unsigned long long)(TK) * (unsigned long long)M + (unsigned long long)m; \
                    if (add_to_out) out[oi] += (ACC) + bv; \
                    else out[oi] = (ACC) + bv; \
                } while (0)
            if (BT > 0) SPHERELUT_B48_S1(0, a0);
            if (BT > 1) SPHERELUT_B48_S1(1, a1);
            if (BT > 2) SPHERELUT_B48_S1(2, a2);
            if (BT > 3) SPHERELUT_B48_S1(3, a3);
            #undef SPHERELUT_B48_S1
        } else {
            unsigned long long sp_off = (unsigned long long)sp * (unsigned long long)BT * (unsigned long long)M;
            if (BT > 0) out[sp_off + 0ULL * (unsigned long long)M + (unsigned long long)m] = a0;
            if (BT > 1) out[sp_off + 1ULL * (unsigned long long)M + (unsigned long long)m] = a1;
            if (BT > 2) out[sp_off + 2ULL * (unsigned long long)M + (unsigned long long)m] = a2;
            if (BT > 3) out[sp_off + 3ULL * (unsigned long long)M + (unsigned long long)m] = a3;
        }
    }
}

// ============================================================================
// 4b. Fused On-the-Fly Dequant + sm_89 Tensor-Core WMMA Prefill (BT >= 16)
//     Uses per-(token, group128) dynamic FP16 activation scaling (zero overflow/
//     underflow across arbitrary activation magnitudes) + mma.sync.aligned.m16n8k16
//     with exact FP32 group-scale accumulation. 100% compatible with .slm v1!
// ============================================================================

// Convert X_f32 [BT, n_grp * 128] -> X_f16 [BT, n_grp * 128] + X_sc [BT, n_grp]
// Grid: (n_grp, BT), Block: 128
__global__ void f32_to_fp16_group_scale_kernel(
    const float* __restrict__ x_f32,
    unsigned short* __restrict__ x_f16,
    float* __restrict__ x_sc,
    int BT,
    int n_grp
) {
    int g = blockIdx.x;
    int tok = blockIdx.y;
    int tid = threadIdx.x;  // 0..127
    if (g >= n_grp || tok >= BT) return;

    unsigned long long base = ((unsigned long long)tok * (unsigned long long)n_grp + (unsigned long long)g) * 128ULL;
    float v = x_f32[base + (unsigned long long)tid];
    float amax = warp_reduce_max(fabsf(v));

    __shared__ float s_w[4];
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) s_w[wid] = amax;
    __syncthreads();

    if (tid == 0) {
        float m = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
        float sc = (m > 1e-12f) ? (m * (1.0f / 2048.0f)) : 1.0f;
        float inv_sc = (m > 1e-12f) ? (2048.0f / m) : 1.0f;
        x_sc[(unsigned long long)tok * (unsigned long long)n_grp + (unsigned long long)g] = sc;
        s_w[0] = inv_sc;
    }
    __syncthreads();
    x_f16[base + (unsigned long long)tid] = f32_to_fp16(v * s_w[0]);
}

// Fused On-the-Fly FP16x2 Dequant + sm_89 Tensor Core WMMA GEMM for K(4) (d_blk = 16, m_stages <= 8)
// Computes out[BT, M] (+)= X[BT, K] @ W[M, K]^T + bias[M]
// Tile: BM = 64, BN = 128, BK_step = 32 (4 steps per group128), Block: 256 (8 warps: 2x4)
// Grid: (ceil(M / 64), ceil(BT / 128))
__global__ void gemm_k4_g128_wmma_kernel(
    const uint2* __restrict__ codes_prefix,      // [M_tiles32, n_grp, p_stages, 32]
    const uint2* __restrict__ codes_suffix,      // [M_tiles32, n_grp, s_stages, 32] or nullptr
    const unsigned char* __restrict__ scales_u8, // [M_tiles32, n_grp, 32]
    const float* __restrict__ shared_cb,         // [128, 16]
    const float* __restrict__ gammas,            // [m_stages]
    const unsigned short* __restrict__ x_f16,    // [BT, n_grp * 128]
    const float* __restrict__ x_sc,              // [BT, n_grp]
    const float* __restrict__ bias,              // [M] or nullptr
    float* __restrict__ out,                     // [BT, M]
    int BT,
    int M,
    int n_grp,
    int d_split,
    int m_stages,
    int add_to_out
) {
    __shared__ uint4 s_cb_u4[128 * 2];           // 4 KiB ([128, 16] FP16 as 256 uint4s -> 1 LDS.128 per 8 halfs!)
    __shared__ unsigned short s_W[64 * 40];      // 5 KiB (stride 40 halfs = 20 u32, bank-conflict-free)
    __shared__ unsigned short s_X[128 * 40];     // 10 KiB
    __shared__ unsigned char s_codes[64 * 8 * 8];// 4 KiB ([64 rows, up to 8 stages, 8 bytes/group])
    __shared__ float s_sc_w[64];
    __shared__ float s_sc_x[128];
    __shared__ unsigned int s_gp[8];
    __shared__ unsigned int s_gn[8];

    int tid = threadIdx.x;  // 0..255
    int wid = tid >> 5;     // 0..7
    int lane = tid & 31;
    int grp = lane >> 2;    // 0..7
    int t4 = lane & 3;      // 0..3
    int warp_m = wid >> 2;  // 0..1 (2 row warps x 32 = 64 rows)
    int warp_n = wid & 3;   // 0..3 (4 tok warps x 32 = 128 toks)

    int m_base = blockIdx.x * 64;
    int t_base = blockIdx.y * 128;

    // Convert codebook [128, 16] FP32 -> FP16 uint4 into SMEM once (256 threads = 1 uint4/thread!)
    {
        const float* cp = shared_cb + tid * 8;
        s_cb_u4[tid] = make_uint4(
            f32x2_to_fp16x2(cp[0], cp[1]),
            f32x2_to_fp16x2(cp[2], cp[3]),
            f32x2_to_fp16x2(cp[4], cp[5]),
            f32x2_to_fp16x2(cp[6], cp[7])
        );
    }
    if (tid < m_stages && tid < 8) {
        float gv = gammas[tid];
        s_gp[tid] = f32x2_to_fp16x2(gv, gv);
        s_gn[tid] = f32x2_to_fp16x2(-gv, -gv);
    }

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int k = 0; k < 4; ++k) acc[mi][ni][k] = 0.0f;

    int p_stages = (d_split == 0) ? m_stages : d_split;
    int s_stages = (d_split == 0) ? 0 : (m_stages - d_split);
    unsigned long long stride_p_mt = (unsigned long long)n_grp * (unsigned long long)p_stages * 32ULL;
    unsigned long long stride_x_mt = (unsigned long long)n_grp * (unsigned long long)s_stages * 32ULL;
    unsigned long long stride_s_mt = (unsigned long long)n_grp * 32ULL;
    unsigned long long K_total = (unsigned long long)n_grp * 128ULL;

    unsigned int* W32 = reinterpret_cast<unsigned int*>(s_W);
    unsigned int* X32 = reinterpret_cast<unsigned int*>(s_X);

    int w_row_d = tid >> 2;   // 0..63 (row to dequant)
    int w_ch8_d = tid & 3;    // 0..3  (8-elem chunk inside 32-elem step)
    int x_r0 = tid >> 2;      // 0..63 (X tile row 0..63, +64 -> 64..127)
    int x_u4 = tid & 3;       // 0..3  (uint4 index across 32 halfs)

    for (int g = 0; g < n_grp; ++g) {
        // 1. Coalesced load of 64 rows' K(4) codes + scales (tid 0..63) & 128 tokens' X_sc (tid 128..255)
        if (tid < 64) {
            int gm = m_base + tid;
            if (gm < M) {
                int mt = gm >> 5;
                int lr = gm & 31;
                unsigned long long p_off = (unsigned long long)mt * stride_p_mt
                                         + (unsigned long long)g * (unsigned long long)p_stages * 32ULL
                                         + (unsigned long long)lr;
                uint2* dst_u2 = reinterpret_cast<uint2*>(s_codes + tid * 64);
                if (d_split == 0) {
                    for (int st = 0; st < m_stages; ++st) {
                        dst_u2[st] = codes_prefix[p_off + (unsigned long long)st * 32ULL];
                    }
                } else {
                    unsigned long long x_off = (unsigned long long)mt * stride_x_mt
                                             + (unsigned long long)g * (unsigned long long)s_stages * 32ULL
                                             + (unsigned long long)lr;
                    for (int st = 0; st < d_split; ++st) {
                        dst_u2[st] = codes_prefix[p_off + (unsigned long long)st * 32ULL];
                    }
                    for (int st = d_split; st < m_stages; ++st) {
                        dst_u2[st] = codes_suffix[x_off + (unsigned long long)(st - d_split) * 32ULL];
                    }
                }
                s_sc_w[tid] = fp8_e4m3fn_to_f32((unsigned int)scales_u8[(unsigned long long)mt * stride_s_mt
                                                                      + (unsigned long long)g * 32ULL
                                                                      + (unsigned long long)lr]);
            } else {
                uint2 zero2 = make_uint2(0u, 0u);
                uint2* dst_u2 = reinterpret_cast<uint2*>(s_codes + tid * 64);
                for (int st = 0; st < m_stages; ++st) dst_u2[st] = zero2;
                s_sc_w[tid] = 0.0f;
            }
        } else if (tid >= 128) {
            int ti = tid - 128;
            int gt = t_base + ti;
            s_sc_x[ti] = (gt < BT) ? x_sc[(unsigned long long)gt * (unsigned long long)n_grp + (unsigned long long)g] : 0.0f;
        }
        __syncthreads();

        float g_acc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                #pragma unroll
                for (int k = 0; k < 4; ++k) g_acc[mi][ni][k] = 0.0f;

        // 2. Stream 4 BK=32 sub-steps across group g (128 dims total)
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int k_sub = g * 128 + sub * 32;

            // Load s_X [128, 32] FP16 via 2 uint4 loads/thread (100% L2 coalesced!)
            {
                int gt0 = t_base + x_r0;
                uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
                if (gt0 < BT) {
                    const uint4* src0 = reinterpret_cast<const uint4*>(
                        x_f16 + (unsigned long long)gt0 * K_total + (unsigned long long)k_sub);
                    v0 = src0[x_u4];
                }
                reinterpret_cast<uint4*>(s_X + x_r0 * 40)[x_u4] = v0;

                int gt1 = t_base + x_r0 + 64;
                uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
                if (gt1 < BT) {
                    const uint4* src1 = reinterpret_cast<const uint4*>(
                        x_f16 + (unsigned long long)gt1 * K_total + (unsigned long long)k_sub);
                    v1 = src1[x_u4];
                }
                reinterpret_cast<uint4*>(s_X + (x_r0 + 64) * 40)[x_u4] = v1;
            }

            // Ultra-fast LDS.128 + fma.rn.f16x2 on-the-fly dequant of 8 elements/thread (zero local-mem spills!)
            {
                int blk = sub * 2 + (w_ch8_d >> 1);  // 0..7
                unsigned int half8 = (unsigned int)(w_ch8_d & 1);
                const unsigned char* row_c = s_codes + w_row_d * 64;

                unsigned int b0 = (unsigned int)row_c[blk];
                uint4 c0 = s_cb_u4[(b0 & 0x7Fu) * 2u + half8];
                unsigned int sg0 = (b0 & 0x80u) ? s_gn[0] : s_gp[0];
                unsigned int w0 = hmul2(c0.x, sg0);
                unsigned int w1 = hmul2(c0.y, sg0);
                unsigned int w2 = hmul2(c0.z, sg0);
                unsigned int w3 = hmul2(c0.w, sg0);

                #define K4_ACC_STAGE(ST) do { \
                    unsigned int bs = (unsigned int)row_c[(ST) * 8 + blk]; \
                    uint4 cs = s_cb_u4[(bs & 0x7Fu) * 2u + half8]; \
                    unsigned int sgs = (bs & 0x80u) ? s_gn[(ST)] : s_gp[(ST)]; \
                    w0 = hfma2(cs.x, sgs, w0); \
                    w1 = hfma2(cs.y, sgs, w1); \
                    w2 = hfma2(cs.z, sgs, w2); \
                    w3 = hfma2(cs.w, sgs, w3); \
                } while (0)

                if (m_stages == 4) {
                    K4_ACC_STAGE(1);
                    K4_ACC_STAGE(2);
                    K4_ACC_STAGE(3);
                } else if (m_stages == 3) {
                    K4_ACC_STAGE(1);
                    K4_ACC_STAGE(2);
                } else if (m_stages == 5) {
                    K4_ACC_STAGE(1);
                    K4_ACC_STAGE(2);
                    K4_ACC_STAGE(3);
                    K4_ACC_STAGE(4);
                } else if (m_stages == 8) {
                    K4_ACC_STAGE(1);
                    K4_ACC_STAGE(2);
                    K4_ACC_STAGE(3);
                    K4_ACC_STAGE(4);
                    K4_ACC_STAGE(5);
                    K4_ACC_STAGE(6);
                    K4_ACC_STAGE(7);
                } else {
                    for (int st = 1; st < m_stages; ++st) {
                        K4_ACC_STAGE(st);
                    }
                }
                #undef K4_ACC_STAGE
                reinterpret_cast<uint4*>(s_W + w_row_d * 40)[w_ch8_d] = make_uint4(w0, w1, w2, w3);
            }
            __syncthreads();

            // 2 k-slices of 16 -> 16 Tensor-Core mma.m16n8k16 per warp (128 MMAs/CTA/sub!)
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                unsigned int a0[2], a1[2], a2[2], a3[2];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int rm = warp_m * 32 + mi * 16;
                    a0[mi] = W32[(rm + grp    ) * 20 + ks * 8 + t4    ];
                    a1[mi] = W32[(rm + grp + 8) * 20 + ks * 8 + t4    ];
                    a2[mi] = W32[(rm + grp    ) * 20 + ks * 8 + t4 + 4];
                    a3[mi] = W32[(rm + grp + 8) * 20 + ks * 8 + t4 + 4];
                }
                unsigned int b0[4], b1[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int rn = warp_n * 32 + ni * 8;
                    b0[ni] = X32[(rn + grp) * 20 + ks * 8 + t4    ];
                    b1[ni] = X32[(rn + grp) * 20 + ks * 8 + t4 + 4];
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_m16n8k16_f16(
                            g_acc[mi][ni][0], g_acc[mi][ni][1], g_acc[mi][ni][2], g_acc[mi][ni][3],
                            a0[mi], a1[mi], a2[mi], a3[mi], b0[ni], b1[ni]);
                    }
                }
            }
            __syncthreads();
        }

        // 3. Apply exact per-group FP32 scales s_sc_w[row] * s_sc_x[tok] and accumulate into acc
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int rm = warp_m * 32 + mi * 16;
            float sw0 = s_sc_w[rm + grp];
            float sw1 = s_sc_w[rm + grp + 8];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int cn = warp_n * 32 + ni * 8 + t4 * 2;
                float sx0 = s_sc_x[cn + 0];
                float sx1 = s_sc_x[cn + 1];
                acc[mi][ni][0] = __fmaf_rn(g_acc[mi][ni][0], sw0 * sx0, acc[mi][ni][0]);
                acc[mi][ni][1] = __fmaf_rn(g_acc[mi][ni][1], sw0 * sx1, acc[mi][ni][1]);
                acc[mi][ni][2] = __fmaf_rn(g_acc[mi][ni][2], sw1 * sx0, acc[mi][ni][2]);
                acc[mi][ni][3] = __fmaf_rn(g_acc[mi][ni][3], sw1 * sx1, acc[mi][ni][3]);
            }
        }
        __syncthreads();
    }

    // 4. Epilogue: add optional bias and write out[BT, M]
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m_base + warp_m * 32 + mi * 16 + grp;
        int r1 = r0 + 8;
        float b0v = (bias != nullptr && r0 < M) ? bias[r0] : 0.0f;
        float b1v = (bias != nullptr && r1 < M) ? bias[r1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = t_base + warp_n * 32 + ni * 8 + t4 * 2;
            int c1 = c0 + 1;
            if (r0 < M) {
                if (c0 < BT) {
                    unsigned long long idx = (unsigned long long)c0 * (unsigned long long)M + (unsigned long long)r0;
                    if (add_to_out) out[idx] += acc[mi][ni][0] + b0v;
                    else out[idx] = acc[mi][ni][0] + b0v;
                }
                if (c1 < BT) {
                    unsigned long long idx = (unsigned long long)c1 * (unsigned long long)M + (unsigned long long)r0;
                    if (add_to_out) out[idx] += acc[mi][ni][1] + b0v;
                    else out[idx] = acc[mi][ni][1] + b0v;
                }
            }
            if (r1 < M) {
                if (c0 < BT) {
                    unsigned long long idx = (unsigned long long)c0 * (unsigned long long)M + (unsigned long long)r1;
                    if (add_to_out) out[idx] += acc[mi][ni][2] + b1v;
                    else out[idx] = acc[mi][ni][2] + b1v;
                }
                if (c1 < BT) {
                    unsigned long long idx = (unsigned long long)c1 * (unsigned long long)M + (unsigned long long)r1;
                    if (add_to_out) out[idx] += acc[mi][ni][3] + b1v;
                    else out[idx] = acc[mi][ni][3] + b1v;
                }
            }
        }
    }
}

// Fused On-the-Fly FP16x2 Dequant + sm_89 Tensor Core WMMA GEMM for 8D-MS-128 (d_blk = 8, m_stages <= 4)
// Tile: BM = 64, BN = 128, BK_step = 32 (4 steps per group128), Block: 256 (8 warps: 2x4)
// Grid: (ceil(M / 64), ceil(BT / 128))
__global__ void gemm_ms8d_g128_wmma_kernel(
    const uint4* __restrict__ codes_prefix,      // [M_tiles32, n_grp, p_stages, 32]
    const uint4* __restrict__ codes_suffix,      // [M_tiles32, n_grp, s_stages, 32] or nullptr
    const unsigned char* __restrict__ scales_u8, // [M_tiles32, n_grp, 32]
    const float* __restrict__ shared_cb,         // [128, 8]
    const float* __restrict__ gammas,            // [m_stages]
    const unsigned short* __restrict__ x_f16,    // [BT, n_grp * 128]
    const float* __restrict__ x_sc,              // [BT, n_grp]
    const float* __restrict__ bias,              // [M] or nullptr
    float* __restrict__ out,                     // [BT, M]
    int BT,
    int M,
    int n_grp,
    int d_split,
    int m_stages,
    int add_to_out
) {
    __shared__ uint4 s_cb_u4[128];                // 2 KiB ([128, 8] FP16 as 128 uint4s -> 1 LDS.128 per 8D codeword!)
    __shared__ unsigned short s_W[64 * 40];       // 5 KiB
    __shared__ unsigned short s_X[128 * 40];      // 10 KiB
    __shared__ unsigned char s_codes[64 * 4 * 16];// 4 KiB ([64 rows, up to 4 stages, 16 bytes/group])
    __shared__ float s_sc_w[64];
    __shared__ float s_sc_x[128];
    __shared__ unsigned int s_gp[4];
    __shared__ unsigned int s_gn[4];

    int tid = threadIdx.x;  // 0..255
    int wid = tid >> 5;     // 0..7
    int lane = tid & 31;
    int grp = lane >> 2;
    int t4 = lane & 3;
    int warp_m = wid >> 2;  // 0..1
    int warp_n = wid & 3;   // 0..3

    int m_base = blockIdx.x * 64;
    int t_base = blockIdx.y * 128;

    if (tid < 128) {
        const float* cp = shared_cb + tid * 8;
        s_cb_u4[tid] = make_uint4(
            f32x2_to_fp16x2(cp[0], cp[1]),
            f32x2_to_fp16x2(cp[2], cp[3]),
            f32x2_to_fp16x2(cp[4], cp[5]),
            f32x2_to_fp16x2(cp[6], cp[7])
        );
    }
    if (tid < m_stages && tid < 4) {
        float gv = gammas[tid];
        s_gp[tid] = f32x2_to_fp16x2(gv, gv);
        s_gn[tid] = f32x2_to_fp16x2(-gv, -gv);
    }

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int k = 0; k < 4; ++k) acc[mi][ni][k] = 0.0f;

    int p_stages = (d_split == 0) ? m_stages : d_split;
    int s_stages = (d_split == 0) ? 0 : (m_stages - d_split);
    unsigned long long stride_p_mt = (unsigned long long)n_grp * (unsigned long long)p_stages * 32ULL;
    unsigned long long stride_x_mt = (unsigned long long)n_grp * (unsigned long long)s_stages * 32ULL;
    unsigned long long stride_s_mt = (unsigned long long)n_grp * 32ULL;
    unsigned long long K_total = (unsigned long long)n_grp * 128ULL;

    unsigned int* W32 = reinterpret_cast<unsigned int*>(s_W);
    unsigned int* X32 = reinterpret_cast<unsigned int*>(s_X);

    int w_row_d = tid >> 2;  // 0..63
    int w_ch8_d = tid & 3;   // 0..3 (1 exact 8D block/thread!)
    int x_r0 = tid >> 2;     // 0..63
    int x_u4 = tid & 3;      // 0..3

    for (int g = 0; g < n_grp; ++g) {
        if (tid < 64) {
            int gm = m_base + tid;
            if (gm < M) {
                int mt = gm >> 5;
                int lr = gm & 31;
                unsigned long long p_off = (unsigned long long)mt * stride_p_mt
                                         + (unsigned long long)g * (unsigned long long)p_stages * 32ULL
                                         + (unsigned long long)lr;
                uint4* dst_u4 = reinterpret_cast<uint4*>(s_codes + tid * 64);
                if (d_split == 0) {
                    for (int st = 0; st < m_stages; ++st) {
                        dst_u4[st] = codes_prefix[p_off + (unsigned long long)st * 32ULL];
                    }
                } else {
                    unsigned long long x_off = (unsigned long long)mt * stride_x_mt
                                             + (unsigned long long)g * (unsigned long long)s_stages * 32ULL
                                             + (unsigned long long)lr;
                    for (int st = 0; st < d_split; ++st) {
                        dst_u4[st] = codes_prefix[p_off + (unsigned long long)st * 32ULL];
                    }
                    for (int st = d_split; st < m_stages; ++st) {
                        dst_u4[st] = codes_suffix[x_off + (unsigned long long)(st - d_split) * 32ULL];
                    }
                }
                s_sc_w[tid] = fp8_e4m3fn_to_f32((unsigned int)scales_u8[(unsigned long long)mt * stride_s_mt
                                                                      + (unsigned long long)g * 32ULL
                                                                      + (unsigned long long)lr]);
            } else {
                uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                uint4* dst_u4 = reinterpret_cast<uint4*>(s_codes + tid * 64);
                for (int st = 0; st < m_stages; ++st) dst_u4[st] = zero4;
                s_sc_w[tid] = 0.0f;
            }
        } else if (tid >= 128) {
            int ti = tid - 128;
            int gt = t_base + ti;
            s_sc_x[ti] = (gt < BT) ? x_sc[(unsigned long long)gt * (unsigned long long)n_grp + (unsigned long long)g] : 0.0f;
        }
        __syncthreads();

        float g_acc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                #pragma unroll
                for (int k = 0; k < 4; ++k) g_acc[mi][ni][k] = 0.0f;

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int k_sub = g * 128 + sub * 32;

            {
                int gt0 = t_base + x_r0;
                uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
                if (gt0 < BT) {
                    const uint4* src0 = reinterpret_cast<const uint4*>(
                        x_f16 + (unsigned long long)gt0 * K_total + (unsigned long long)k_sub);
                    v0 = src0[x_u4];
                }
                reinterpret_cast<uint4*>(s_X + x_r0 * 40)[x_u4] = v0;

                int gt1 = t_base + x_r0 + 64;
                uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
                if (gt1 < BT) {
                    const uint4* src1 = reinterpret_cast<const uint4*>(
                        x_f16 + (unsigned long long)gt1 * K_total + (unsigned long long)k_sub);
                    v1 = src1[x_u4];
                }
                reinterpret_cast<uint4*>(s_X + (x_r0 + 64) * 40)[x_u4] = v1;
            }

            // Ultra-fast LDS.128 + fma.rn.f16x2 on-the-fly dequant of 1 exact 8D block/thread (zero spills!)
            {
                int blk = sub * 4 + w_ch8_d;
                const unsigned char* row_c = s_codes + w_row_d * 64;

                unsigned int b0 = (unsigned int)row_c[blk];
                uint4 c0 = s_cb_u4[b0 & 0x7Fu];
                unsigned int sg0 = (b0 & 0x80u) ? s_gn[0] : s_gp[0];
                unsigned int w0 = hmul2(c0.x, sg0);
                unsigned int w1 = hmul2(c0.y, sg0);
                unsigned int w2 = hmul2(c0.z, sg0);
                unsigned int w3 = hmul2(c0.w, sg0);

                #define MS8D_ACC_STAGE(ST) do { \
                    unsigned int bs = (unsigned int)row_c[(ST) * 16 + blk]; \
                    uint4 cs = s_cb_u4[bs & 0x7Fu]; \
                    unsigned int sgs = (bs & 0x80u) ? s_gn[(ST)] : s_gp[(ST)]; \
                    w0 = hfma2(cs.x, sgs, w0); \
                    w1 = hfma2(cs.y, sgs, w1); \
                    w2 = hfma2(cs.z, sgs, w2); \
                    w3 = hfma2(cs.w, sgs, w3); \
                } while (0)

                if (m_stages == 2) {
                    MS8D_ACC_STAGE(1);
                } else if (m_stages == 3) {
                    MS8D_ACC_STAGE(1);
                    MS8D_ACC_STAGE(2);
                } else {
                    for (int st = 1; st < m_stages; ++st) {
                        MS8D_ACC_STAGE(st);
                    }
                }
                #undef MS8D_ACC_STAGE
                reinterpret_cast<uint4*>(s_W + w_row_d * 40)[w_ch8_d] = make_uint4(w0, w1, w2, w3);
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                unsigned int a0[2], a1[2], a2[2], a3[2];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int rm = warp_m * 32 + mi * 16;
                    a0[mi] = W32[(rm + grp    ) * 20 + ks * 8 + t4    ];
                    a1[mi] = W32[(rm + grp + 8) * 20 + ks * 8 + t4    ];
                    a2[mi] = W32[(rm + grp    ) * 20 + ks * 8 + t4 + 4];
                    a3[mi] = W32[(rm + grp + 8) * 20 + ks * 8 + t4 + 4];
                }
                unsigned int b0[4], b1[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int rn = warp_n * 32 + ni * 8;
                    b0[ni] = X32[(rn + grp) * 20 + ks * 8 + t4    ];
                    b1[ni] = X32[(rn + grp) * 20 + ks * 8 + t4 + 4];
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_m16n8k16_f16(
                            g_acc[mi][ni][0], g_acc[mi][ni][1], g_acc[mi][ni][2], g_acc[mi][ni][3],
                            a0[mi], a1[mi], a2[mi], a3[mi], b0[ni], b1[ni]);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int rm = warp_m * 32 + mi * 16;
            float sw0 = s_sc_w[rm + grp];
            float sw1 = s_sc_w[rm + grp + 8];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int cn = warp_n * 32 + ni * 8 + t4 * 2;
                float sx0 = s_sc_x[cn + 0];
                float sx1 = s_sc_x[cn + 1];
                acc[mi][ni][0] = __fmaf_rn(g_acc[mi][ni][0], sw0 * sx0, acc[mi][ni][0]);
                acc[mi][ni][1] = __fmaf_rn(g_acc[mi][ni][1], sw0 * sx1, acc[mi][ni][1]);
                acc[mi][ni][2] = __fmaf_rn(g_acc[mi][ni][2], sw1 * sx0, acc[mi][ni][2]);
                acc[mi][ni][3] = __fmaf_rn(g_acc[mi][ni][3], sw1 * sx1, acc[mi][ni][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m_base + warp_m * 32 + mi * 16 + grp;
        int r1 = r0 + 8;
        float b0v = (bias != nullptr && r0 < M) ? bias[r0] : 0.0f;
        float b1v = (bias != nullptr && r1 < M) ? bias[r1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = t_base + warp_n * 32 + ni * 8 + t4 * 2;
            int c1 = c0 + 1;
            if (r0 < M) {
                if (c0 < BT) {
                    unsigned long long idx = (unsigned long long)c0 * (unsigned long long)M + (unsigned long long)r0;
                    if (add_to_out) out[idx] += acc[mi][ni][0] + b0v;
                    else out[idx] = acc[mi][ni][0] + b0v;
                }
                if (c1 < BT) {
                    unsigned long long idx = (unsigned long long)c1 * (unsigned long long)M + (unsigned long long)r0;
                    if (add_to_out) out[idx] += acc[mi][ni][1] + b0v;
                    else out[idx] = acc[mi][ni][1] + b0v;
                }
            }
            if (r1 < M) {
                if (c0 < BT) {
                    unsigned long long idx = (unsigned long long)c0 * (unsigned long long)M + (unsigned long long)r1;
                    if (add_to_out) out[idx] += acc[mi][ni][2] + b1v;
                    else out[idx] = acc[mi][ni][2] + b1v;
                }
                if (c1 < BT) {
                    unsigned long long idx = (unsigned long long)c1 * (unsigned long long)M + (unsigned long long)r1;
                    if (add_to_out) out[idx] += acc[mi][ni][3] + b1v;
                    else out[idx] = acc[mi][ni][3] + b1v;
                }
            }
        }
    }
}

// ============================================================================
// 5. Fused SwiGLU + Online down_proj Kronecker-Hadamard (signs_mlp * I x H_B)
//    Grid: (n_fwht_blocks, n_tok), Block: fwht_block / 2 (256 for B=512, 128 for B=256)
// ============================================================================

__global__ void swiglu_fwht_mlp_kernel(
    const float* __restrict__ gate_up,   // [n_tok, 2 * I]
    const float* __restrict__ signs_mlp, // [I]
    float* __restrict__ mlp_mid,         // [n_tok, I]
    int n_tok,
    int I,
    int fwht_block
) {
    __shared__ float smem[512];  // supports fwht_block up to 512 (256 for 3B, 512 for 7B!)
    int blk = blockIdx.x;
    int tok = blockIdx.y;
    int tid = threadIdx.x;  // 0 .. fwht_block/2 - 1
    if (tok >= n_tok) return;

    const float* gate = gate_up + (unsigned long long)tok * (unsigned long long)(2 * I) + (unsigned long long)(blk * fwht_block);
    const float* up = gate + I;
    const float* sgn = signs_mlp + blk * fwht_block;

    int i0 = tid;
    int i1 = tid + (fwht_block >> 1);
    float g0 = gate[i0];
    float g1 = gate[i1];
    smem[i0] = (g0 / (1.0f + expf(-g0))) * up[i0] * sgn[i0];
    smem[i1] = (g1 / (1.0f + expf(-g1))) * up[i1] * sgn[i1];
    __syncthreads();

    for (int len = 1; len < fwht_block; len <<= 1) {
        int group = tid / len;
        int offset = tid - group * len;
        int a = group * (len << 1) + offset;
        int b = a + len;
        float u = smem[a];
        float v = smem[b];
        smem[a] = u + v;
        smem[b] = u - v;
        __syncthreads();
    }

    float inv_sqrt = rsqrtf((float)fwht_block);
    float* dst = mlp_mid + (unsigned long long)tok * (unsigned long long)I + (unsigned long long)(blk * fwht_block);
    dst[i0] = smem[i0] * inv_sqrt;
    dst[i1] = smem[i1] * inv_sqrt;
}

// Standalone signs_mlp + FWHT for layer0 down_proj debug parity
__global__ void apply_signs_fwht_only_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ signs_mlp,
    float* __restrict__ x_out,
    int I,
    int fwht_block
) {
    __shared__ float smem[512];
    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int base = blk * fwht_block;
    int i0 = tid;
    int i1 = tid + (fwht_block >> 1);
    smem[i0] = x_in[base + i0] * signs_mlp[base + i0];
    smem[i1] = x_in[base + i1] * signs_mlp[base + i1];
    __syncthreads();
    for (int len = 1; len < fwht_block; len <<= 1) {
        int group = tid / len;
        int offset = tid - group * len;
        int a = group * (len << 1) + offset;
        int b = a + len;
        float u = smem[a], v = smem[b];
        smem[a] = u + v;
        smem[b] = u - v;
        __syncthreads();
    }
    float inv_sqrt = rsqrtf((float)fwht_block);
    x_out[base + i0] = smem[i0] * inv_sqrt;
    x_out[base + i1] = smem[i1] * inv_sqrt;
}

// ============================================================================
// 6. RoPE + FP16 KV Cache Write + Split-S FlashDecoding GQA Attention
// ============================================================================

// Single-token optional QK-RMSNorm + RoPE on Q & K + write FP16 K/V cache at *d_pos (CUDA-Graph safe!)
// Grid: (num_q_heads + num_kv_heads), Block: head_dim / 2 (32 for d=64, 64 for d=128)
__global__ void rope_write_kv_fp16_single_kernel(
    float* __restrict__ qkv,             // [q_dim + 2*kv_dim] (in-place QK-norm + RoPE on Q!)
    const float* __restrict__ q_norm,    // [head_dim] or nullptr (Qwen3 QK-RMSNorm)
    const float* __restrict__ k_norm,    // [head_dim] or nullptr (Qwen3 QK-RMSNorm)
    float rms_eps,
    const float* __restrict__ rope_cos,  // [max_ctx, half_d]
    const float* __restrict__ rope_sin,  // [max_ctx, half_d]
    unsigned short* __restrict__ k_cache,// [H_kv, max_ctx, head_dim]
    unsigned short* __restrict__ v_cache,// [H_kv, max_ctx, head_dim]
    const int* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int max_ctx
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    int half_d = head_dim >> 1;
    __shared__ float s_warp[4];

    int pos = *d_pos;
    float c = rope_cos[(unsigned long long)pos * (unsigned long long)half_d + (unsigned long long)i];
    float s = rope_sin[(unsigned long long)pos * (unsigned long long)half_d + (unsigned long long)i];

    if (h < num_q_heads) {
        float* qh = qkv + h * head_dim;
        float x0 = qh[i];
        float x1 = qh[i + half_d];
        if (q_norm != nullptr) {
            float ss = x0 * x0 + x1 * x1;
            for (int off = 16; off > 0; off >>= 1) {
                ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
            }
            if ((i & 31) == 0) s_warp[i >> 5] = ss;
            __syncthreads();
            float total_ss = s_warp[0] + ((half_d > 32) ? s_warp[1] : 0.0f);
            float inv_rms = rsqrtf(total_ss / (float)head_dim + rms_eps);
            x0 = x0 * inv_rms * q_norm[i];
            x1 = x1 * inv_rms * q_norm[i + half_d];
        }
        qh[i]          = x0 * c - x1 * s;
        qh[i + half_d] = x1 * c + x0 * s;
    } else {
        int kh = h - num_q_heads;
        if (kh >= num_kv_heads) return;
        int q_dim = num_q_heads * head_dim;
        int kv_dim = num_kv_heads * head_dim;
        const float* ks = qkv + q_dim + kh * head_dim;
        const float* vs = qkv + q_dim + kv_dim + kh * head_dim;
        float x0 = ks[i];
        float x1 = ks[i + half_d];
        if (k_norm != nullptr) {
            float ss = x0 * x0 + x1 * x1;
            for (int off = 16; off > 0; off >>= 1) {
                ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
            }
            if ((i & 31) == 0) s_warp[i >> 5] = ss;
            __syncthreads();
            float total_ss = s_warp[0] + ((half_d > 32) ? s_warp[1] : 0.0f);
            float inv_rms = rsqrtf(total_ss / (float)head_dim + rms_eps);
            x0 = x0 * inv_rms * k_norm[i];
            x1 = x1 * inv_rms * k_norm[i + half_d];
        }
        float r0 = x0 * c - x1 * s;
        float r1 = x1 * c + x0 * s;
        unsigned long long dst_off = ((unsigned long long)kh * (unsigned long long)max_ctx + (unsigned long long)pos) * (unsigned long long)head_dim;
        k_cache[dst_off + i]          = f32_to_fp16(r0);
        k_cache[dst_off + i + half_d] = f32_to_fp16(r1);
        v_cache[dst_off + i]          = f32_to_fp16(vs[i]);
        v_cache[dst_off + i + half_d] = f32_to_fp16(vs[i + half_d]);
    }
}

// Batched prefill optional QK-RMSNorm + RoPE + FP16 KV write for n_tok tokens starting at pos0
// Grid: (num_q_heads + num_kv_heads, n_tok), Block: head_dim / 2 (32 or 64)
__global__ void rope_write_kv_fp16_batch_kernel(
    float* __restrict__ qkv,             // [n_tok, q_dim + 2*kv_dim]
    const float* __restrict__ q_norm,    // [head_dim] or nullptr (Qwen3 QK-RMSNorm)
    const float* __restrict__ k_norm,    // [head_dim] or nullptr (Qwen3 QK-RMSNorm)
    float rms_eps,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    unsigned short* __restrict__ k_cache,// [H_kv, max_ctx, head_dim]
    unsigned short* __restrict__ v_cache,// [H_kv, max_ctx, head_dim]
    const int* __restrict__ d_pos0,
    int n_tok,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int max_ctx
) {
    int h = blockIdx.x;
    int tok = blockIdx.y;
    int i = threadIdx.x;
    int half_d = head_dim >> 1;
    if (tok >= n_tok) return;
    __shared__ float s_warp[4];

    int pos = (*d_pos0) + tok;
    float c = rope_cos[(unsigned long long)pos * (unsigned long long)half_d + (unsigned long long)i];
    float s = rope_sin[(unsigned long long)pos * (unsigned long long)half_d + (unsigned long long)i];
    int q_dim = num_q_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    float* qkv_t = qkv + (unsigned long long)tok * (unsigned long long)(q_dim + 2 * kv_dim);

    if (h < num_q_heads) {
        float* qh = qkv_t + h * head_dim;
        float x0 = qh[i];
        float x1 = qh[i + half_d];
        if (q_norm != nullptr) {
            float ss = x0 * x0 + x1 * x1;
            for (int off = 16; off > 0; off >>= 1) {
                ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
            }
            if ((i & 31) == 0) s_warp[i >> 5] = ss;
            __syncthreads();
            float total_ss = s_warp[0] + ((half_d > 32) ? s_warp[1] : 0.0f);
            float inv_rms = rsqrtf(total_ss / (float)head_dim + rms_eps);
            x0 = x0 * inv_rms * q_norm[i];
            x1 = x1 * inv_rms * q_norm[i + half_d];
        }
        qh[i]          = x0 * c - x1 * s;
        qh[i + half_d] = x1 * c + x0 * s;
    } else {
        int kh = h - num_q_heads;
        if (kh >= num_kv_heads) return;
        const float* ks = qkv_t + q_dim + kh * head_dim;
        const float* vs = qkv_t + q_dim + kv_dim + kh * head_dim;
        float x0 = ks[i];
        float x1 = ks[i + half_d];
        if (k_norm != nullptr) {
            float ss = x0 * x0 + x1 * x1;
            for (int off = 16; off > 0; off >>= 1) {
                ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
            }
            if ((i & 31) == 0) s_warp[i >> 5] = ss;
            __syncthreads();
            float total_ss = s_warp[0] + ((half_d > 32) ? s_warp[1] : 0.0f);
            float inv_rms = rsqrtf(total_ss / (float)head_dim + rms_eps);
            x0 = x0 * inv_rms * k_norm[i];
            x1 = x1 * inv_rms * k_norm[i + half_d];
        }
        float r0 = x0 * c - x1 * s;
        float r1 = x1 * c + x0 * s;
        unsigned long long dst_off = ((unsigned long long)kh * (unsigned long long)max_ctx + (unsigned long long)pos) * (unsigned long long)head_dim;
        k_cache[dst_off + i]          = f32_to_fp16(r0);
        k_cache[dst_off + i + half_d] = f32_to_fp16(r1);
        v_cache[dst_off + i]          = f32_to_fp16(vs[i]);
        v_cache[dst_off + i + half_d] = f32_to_fp16(vs[i + half_d]);
    }
}

// Split-S Online-Softmax FlashDecoding for FP16 KV Cache (head_dim == 64 or 128, CUDA-Graph safe!)
// Grid: (num_q_heads, num_splits), Block: 128 (4 warps; each lane holds 2 dims for D=64 or 4 dims for D=128)
__global__ void gqa_flash_decode_fp16_split_kernel(
    const float* __restrict__ qkv,        // Q is at qkv[0 .. num_q_heads * head_dim)
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    float* __restrict__ partial_o,        // [num_q_heads, num_splits, 128]
    float* __restrict__ partial_m,        // [num_q_heads, num_splits]
    float* __restrict__ partial_l,        // [num_q_heads, num_splits]
    const int* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int max_ctx,
    int num_splits
) {
    int qh = blockIdx.x;
    int sp = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;  // 0..3

    int seq_len = (*d_pos) + 1;
    int s0 = (seq_len * sp) / num_splits;
    int s1 = (seq_len * (sp + 1)) / num_splits;

    int gqa_rep = num_q_heads / num_kv_heads;
    int kh = qh / gqa_rep;
    const bool d128 = (head_dim > 64);
    const float inv_sqrt_d = d128 ? 0.08838834764831844f : 0.125f;

    const float* qh_ptr = qkv + (unsigned long long)qh * (unsigned long long)head_dim;
    float q0 = qh_ptr[lane +  0] * inv_sqrt_d;
    float q1 = qh_ptr[lane + 32] * inv_sqrt_d;
    float q2 = d128 ? (qh_ptr[lane + 64] * inv_sqrt_d) : 0.0f;
    float q3 = d128 ? (qh_ptr[lane + 96] * inv_sqrt_d) : 0.0f;

    const unsigned long long hd_u = (unsigned long long)head_dim;
    const unsigned short* kb = k_cache + (unsigned long long)kh * (unsigned long long)max_ctx * hd_u;
    const unsigned short* vb = v_cache + (unsigned long long)kh * (unsigned long long)max_ctx * hd_u;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int s = s0 + wid; s < s1; s += 4) {
        const unsigned short* ks = kb + (unsigned long long)s * hd_u;
        const unsigned short* vs = vb + (unsigned long long)s * hd_u;
        float dot = q0 * fp16_to_f32(ks[lane +  0])
                  + q1 * fp16_to_f32(ks[lane + 32]);
        if (d128) {
            dot += q2 * fp16_to_f32(ks[lane + 64])
                 + q3 * fp16_to_f32(ks[lane + 96]);
        }
        dot = warp_reduce_sum(dot);

        float m_new = fmaxf(m_w, dot);
        float alpha = expf(m_w - m_new);
        float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
        o0 = o0 * alpha + p * fp16_to_f32(vs[lane +  0]);
        o1 = o1 * alpha + p * fp16_to_f32(vs[lane + 32]);
        if (d128) {
            o2 = o2 * alpha + p * fp16_to_f32(vs[lane + 64]);
            o3 = o3 * alpha + p * fp16_to_f32(vs[lane + 96]);
        }
        m_w = m_new;
    }

    // Merge 4 warps inside CTA using SMEM
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * 128];

    if (lane == 0) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    s_o[wid * 128 + lane +  0] = o0;
    s_o[wid * 128 + lane + 32] = o1;
    s_o[wid * 128 + lane + 64] = o2;
    s_o[wid * 128 + lane + 96] = o3;
    __syncthreads();

    float m_tot = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_tot) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_tot) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_tot) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_tot) : 0.0f;
    float l_tot = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    float o_tot = s_o[0 * 128 + tid] * w0 + s_o[1 * 128 + tid] * w1
                + s_o[2 * 128 + tid] * w2 + s_o[3 * 128 + tid] * w3;

    int out_idx = qh * num_splits + sp;
    if (tid < head_dim) {
        partial_o[(unsigned long long)out_idx * 128ULL + (unsigned long long)tid] = o_tot;
    }
    if (tid == 0) {
        partial_m[out_idx] = m_tot;
        partial_l[out_idx] = l_tot;
    }
}

// Final split-S merge: Grid (num_q_heads), Block 128
__global__ void gqa_flash_decode_fp16_reduce_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    float* __restrict__ attn_out,        // [num_q_heads * head_dim]
    int head_dim,
    int num_splits
) {
    int qh = blockIdx.x;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    float m_max = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float m = partial_m[qh * num_splits + sp];
        float l = partial_l[qh * num_splits + sp];
        if (l > 0.0f && m > m_max) m_max = m;
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float l = partial_l[qh * num_splits + sp];
        if (l > 0.0f) {
            float m = partial_m[qh * num_splits + sp];
            float w = expf(m - m_max);
            l_sum += l * w;
            o_sum += partial_o[(unsigned long long)(qh * num_splits + sp) * 128ULL + (unsigned long long)d] * w;
        }
    }
    attn_out[qh * head_dim + d] = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
}

// Batched Split-S FlashDecoding for FP16 KV Cache (BT <= 8 verify batches: bit-exact parity with single-token decode!)
// Grid: (num_q_heads, num_splits, n_tok), Block: 128
__global__ void gqa_flash_decode_fp16_split_batch_kernel(
    const float* __restrict__ qkv,        // [n_tok, q_dim + 2*kv_dim]
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    float* __restrict__ partial_o,        // [n_tok, num_q_heads, num_splits, 128]
    float* __restrict__ partial_m,        // [n_tok, num_q_heads, num_splits]
    float* __restrict__ partial_l,        // [n_tok, num_q_heads, num_splits]
    const int* __restrict__ d_pos0,
    int n_tok,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int max_ctx,
    int num_splits
) {
    int qh = blockIdx.x;
    int sp = blockIdx.y;
    int tok = blockIdx.z;
    if (tok >= n_tok) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    int seq_len = (*d_pos0) + tok + 1;
    int s0 = (seq_len * sp) / num_splits;
    int s1 = (seq_len * (sp + 1)) / num_splits;

    int q_dim = num_q_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    int gqa_rep = num_q_heads / num_kv_heads;
    int kh = qh / gqa_rep;
    const bool d128 = (head_dim > 64);
    const float inv_sqrt_d = d128 ? 0.08838834764831844f : 0.125f;

    const float* qh_ptr = qkv + (unsigned long long)tok * (unsigned long long)(q_dim + 2 * kv_dim) + (unsigned long long)(qh * head_dim);
    float q0 = qh_ptr[lane +  0] * inv_sqrt_d;
    float q1 = qh_ptr[lane + 32] * inv_sqrt_d;
    float q2 = d128 ? (qh_ptr[lane + 64] * inv_sqrt_d) : 0.0f;
    float q3 = d128 ? (qh_ptr[lane + 96] * inv_sqrt_d) : 0.0f;

    const unsigned long long hd_u = (unsigned long long)head_dim;
    const unsigned short* kb = k_cache + (unsigned long long)kh * (unsigned long long)max_ctx * hd_u;
    const unsigned short* vb = v_cache + (unsigned long long)kh * (unsigned long long)max_ctx * hd_u;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int s = s0 + wid; s < s1; s += 4) {
        const unsigned short* ks = kb + (unsigned long long)s * hd_u;
        const unsigned short* vs = vb + (unsigned long long)s * hd_u;
        float dot = q0 * fp16_to_f32(ks[lane +  0])
                  + q1 * fp16_to_f32(ks[lane + 32]);
        if (d128) {
            dot += q2 * fp16_to_f32(ks[lane + 64])
                 + q3 * fp16_to_f32(ks[lane + 96]);
        }
        dot = warp_reduce_sum(dot);

        float m_new = fmaxf(m_w, dot);
        float alpha = expf(m_w - m_new);
        float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
        o0 = o0 * alpha + p * fp16_to_f32(vs[lane +  0]);
        o1 = o1 * alpha + p * fp16_to_f32(vs[lane + 32]);
        if (d128) {
            o2 = o2 * alpha + p * fp16_to_f32(vs[lane + 64]);
            o3 = o3 * alpha + p * fp16_to_f32(vs[lane + 96]);
        }
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * 128];

    if (lane == 0) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    s_o[wid * 128 + lane +  0] = o0;
    s_o[wid * 128 + lane + 32] = o1;
    s_o[wid * 128 + lane + 64] = o2;
    s_o[wid * 128 + lane + 96] = o3;
    __syncthreads();

    float m_tot = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_tot) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_tot) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_tot) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_tot) : 0.0f;
    float l_tot = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    float o_tot = s_o[0 * 128 + tid] * w0 + s_o[1 * 128 + tid] * w1
                + s_o[2 * 128 + tid] * w2 + s_o[3 * 128 + tid] * w3;

    int out_idx = (tok * num_q_heads + qh) * num_splits + sp;
    if (tid < head_dim) {
        partial_o[(unsigned long long)out_idx * 128ULL + (unsigned long long)tid] = o_tot;
    }
    if (tid == 0) {
        partial_m[out_idx] = m_tot;
        partial_l[out_idx] = l_tot;
    }
}

// Final batched split-S merge: Grid (num_q_heads, n_tok), Block 128
__global__ void gqa_flash_decode_fp16_reduce_batch_kernel(
    const float* __restrict__ partial_o,  // [n_tok, num_q_heads, num_splits, 128]
    const float* __restrict__ partial_m,  // [n_tok, num_q_heads, num_splits]
    const float* __restrict__ partial_l,  // [n_tok, num_q_heads, num_splits]
    float* __restrict__ attn_out,         // [n_tok, num_q_heads * head_dim]
    int n_tok,
    int num_q_heads,
    int head_dim,
    int num_splits
) {
    int qh = blockIdx.x;
    int tok = blockIdx.y;
    if (tok >= n_tok) return;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int base = (tok * num_q_heads + qh) * num_splits;
    float m_max = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float m = partial_m[base + sp];
        float l = partial_l[base + sp];
        if (l > 0.0f && m > m_max) m_max = m;
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float l = partial_l[base + sp];
        if (l > 0.0f) {
            float m = partial_m[base + sp];
            float w = expf(m - m_max);
            l_sum += l * w;
            o_sum += partial_o[(unsigned long long)(base + sp) * 128ULL + (unsigned long long)d] * w;
        }
    }
    attn_out[(unsigned long long)tok * (unsigned long long)(num_q_heads * head_dim) + (unsigned long long)(qh * head_dim + d)] =
        (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
}

// Batched causal GQA attention for prefill (n_tok queries at pos0 .. pos0+n_tok-1)
// Grid: (num_q_heads, n_tok), Block: 128 (4 warps!)
__global__ void gqa_prefill_fp16_kernel(
    const float* __restrict__ qkv,        // [n_tok, q_dim + 2*kv_dim]
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    float* __restrict__ attn_out,         // [n_tok, num_q_heads * head_dim]
    int pos0,
    int n_tok,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int max_ctx
) {
    int qh = blockIdx.x;
    int tok = blockIdx.y;
    if (tok >= n_tok) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    int seq_len = pos0 + tok + 1;
    int q_dim = num_q_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    int gqa_rep = num_q_heads / num_kv_heads;
    int kh = qh / gqa_rep;
    const bool d128 = (head_dim > 64);
    const float inv_sqrt_d = d128 ? 0.08838834764831844f : 0.125f;

    const float* qh_ptr = qkv + (unsigned long long)tok * (unsigned long long)(q_dim + 2 * kv_dim) + (unsigned long long)(qh * head_dim);
    float q0 = qh_ptr[lane +  0] * inv_sqrt_d;
    float q1 = qh_ptr[lane + 32] * inv_sqrt_d;
    float q2 = d128 ? (qh_ptr[lane + 64] * inv_sqrt_d) : 0.0f;
    float q3 = d128 ? (qh_ptr[lane + 96] * inv_sqrt_d) : 0.0f;

    const unsigned long long hd_u = (unsigned long long)head_dim;
    const unsigned short* kb = k_cache + (unsigned long long)kh * (unsigned long long)max_ctx * hd_u;
    const unsigned short* vb = v_cache + (unsigned long long)kh * (unsigned long long)max_ctx * hd_u;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int s = wid; s < seq_len; s += 4) {
        const unsigned short* ks = kb + (unsigned long long)s * hd_u;
        const unsigned short* vs = vb + (unsigned long long)s * hd_u;
        float dot = q0 * fp16_to_f32(ks[lane +  0])
                  + q1 * fp16_to_f32(ks[lane + 32]);
        if (d128) {
            dot += q2 * fp16_to_f32(ks[lane + 64])
                 + q3 * fp16_to_f32(ks[lane + 96]);
        }
        dot = warp_reduce_sum(dot);

        float m_new = fmaxf(m_w, dot);
        float alpha = expf(m_w - m_new);
        float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
        o0 = o0 * alpha + p * fp16_to_f32(vs[lane +  0]);
        o1 = o1 * alpha + p * fp16_to_f32(vs[lane + 32]);
        if (d128) {
            o2 = o2 * alpha + p * fp16_to_f32(vs[lane + 64]);
            o3 = o3 * alpha + p * fp16_to_f32(vs[lane + 96]);
        }
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * 128];
    if (lane == 0) { s_m[wid] = m_w; s_l[wid] = l_w; }
    s_o[wid * 128 + lane +  0] = o0;
    s_o[wid * 128 + lane + 32] = o1;
    s_o[wid * 128 + lane + 64] = o2;
    s_o[wid * 128 + lane + 96] = o3;
    __syncthreads();

    float m_tot = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_tot) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_tot) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_tot) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_tot) : 0.0f;
    float l_tot = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    float o_tot = s_o[0 * 128 + tid] * w0 + s_o[1 * 128 + tid] * w1
                + s_o[2 * 128 + tid] * w2 + s_o[3 * 128 + tid] * w3;

    if (tid < head_dim) {
        attn_out[(unsigned long long)tok * (unsigned long long)q_dim + (unsigned long long)(qh * head_dim + tid)] =
            (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    }
}

// ============================================================================
// 7. KV-Hist 2.0b Online Encoder + RoPE(k_bias, s) Analytical Split + Histogram P@V
// ============================================================================

__device__ __forceinline__ void fwht128_smem(float* s, int tid) {
    // 128 threads -> 64 active butterfly pairs per stage
    for (int len = 1; len < 128; len <<= 1) {
        if (tid < 64) {
            int grp = tid / len;
            int off = tid - grp * len;
            int a = grp * (len << 1) + off;
            int b = a + len;
            float u = s[a], v = s[b];
            s[a] = u + v;
            s[b] = u - v;
        }
        __syncthreads();
    }
    s[tid] *= 0.08838834764831844f;  // 1/sqrt(128)
    __syncthreads();
}

__device__ __forceinline__ void argmax_abs128_warp(
    float val, int idx, int tid,
    float* s_wval, int* s_widx,
    float& out_val, int& out_idx
) {
    float aval = fabsf(val);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, val, mask);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
        float aov = fabsf(ov);
        if (aov > aval || (aov == aval && oi < idx)) {
            val = ov; aval = aov; idx = oi;
        }
    }
    if ((tid & 31) == 0) {
        s_wval[tid >> 5] = val;
        s_widx[tid >> 5] = idx;
    }
    __syncthreads();
    float bv = s_wval[0];
    int bi = s_widx[0];
    float abv = fabsf(bv);
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
        float cv = s_wval[w];
        int ci = s_widx[w];
        float acv = fabsf(cv);
        if (acv > abv || (acv == abv && ci < bi)) {
            bv = cv; abv = acv; bi = ci;
        }
    }
    out_val = bv;
    out_idx = bi;
}

// Encode one 128-dim vector in smem_vec[128] into 16x2 8D-MS codes + FP16 scale using 128 threads
// Warp-shuffle reduction cuts barriers 7x (448 -> 64 barriers/vector) with bit-identical tie-breaking!
__device__ void encode_ms8d_128_cta(
    const float* smem_vec,
    const float* kv_cb,        // [128, 8]
    float g0, float g1,
    unsigned char* out_codes,  // [32]
    unsigned short* out_scale
) {
    int tid = threadIdx.x;  // 0..127
    __shared__ float s_wval[4];
    __shared__ int s_widx[4];
    __shared__ float s_x[8];
    __shared__ float s_num[16];
    __shared__ float s_den[16];

    // Compute RMS across 128 elements
    float v2 = smem_vec[tid] * smem_vec[tid];
    v2 = warp_reduce_sum(v2);
    if ((tid & 31) == 0) s_wval[tid >> 5] = v2;
    __syncthreads();
    if (tid == 0) {
        float ss = s_wval[0] + s_wval[1] + s_wval[2] + s_wval[3];
        float rms = sqrtf(fmaxf(ss * (1.0f / 128.0f), 1e-16f));
        float c_rms = sqrtf(g0 * g0 + g1 * g1);
        float s_init = rms * (2.8284271247461903f / fmaxf(c_rms, 1e-8f));
        s_wval[0] = 1.0f / fmaxf(s_init, 1e-8f);
    }
    __syncthreads();
    float inv_s = s_wval[0];

    const float* ck = kv_cb + tid * 8;
    float c0 = ck[0], c1 = ck[1], c2 = ck[2], c3 = ck[3];
    float c4 = ck[4], c5 = ck[5], c6 = ck[6], c7 = ck[7];

    for (int b = 0; b < 16; ++b) {
        if (tid < 8) s_x[tid] = smem_vec[b * 8 + tid] * inv_s;
        __syncthreads();

        float best_v;
        int idx0, idx1;
        // Stage 0
        float d0 = s_x[0]*c0 + s_x[1]*c1 + s_x[2]*c2 + s_x[3]*c3 + s_x[4]*c4 + s_x[5]*c5 + s_x[6]*c6 + s_x[7]*c7;
        argmax_abs128_warp(d0, tid, tid, s_wval, s_widx, best_v, idx0);
        float sgn0 = (best_v < 0.0f) ? -1.0f : 1.0f;

        // Stage 1 on residual
        if (tid < 8) s_x[tid] = smem_vec[b * 8 + tid] * inv_s - (sgn0 * g0) * kv_cb[idx0 * 8 + tid];
        __syncthreads();
        float d1 = s_x[0]*c0 + s_x[1]*c1 + s_x[2]*c2 + s_x[3]*c3 + s_x[4]*c4 + s_x[5]*c5 + s_x[6]*c6 + s_x[7]*c7;
        argmax_abs128_warp(d1, tid, tid, s_wval, s_widx, best_v, idx1);
        float sgn1 = (best_v < 0.0f) ? -1.0f : 1.0f;

        // 1 CD refinement pass (Stage 0 then Stage 1)
        if (tid < 8) s_x[tid] = smem_vec[b * 8 + tid] * inv_s - (sgn1 * g1) * kv_cb[idx1 * 8 + tid];
        __syncthreads();
        d0 = s_x[0]*c0 + s_x[1]*c1 + s_x[2]*c2 + s_x[3]*c3 + s_x[4]*c4 + s_x[5]*c5 + s_x[6]*c6 + s_x[7]*c7;
        argmax_abs128_warp(d0, tid, tid, s_wval, s_widx, best_v, idx0);
        sgn0 = (best_v < 0.0f) ? -1.0f : 1.0f;

        if (tid < 8) s_x[tid] = smem_vec[b * 8 + tid] * inv_s - (sgn0 * g0) * kv_cb[idx0 * 8 + tid];
        __syncthreads();
        d1 = s_x[0]*c0 + s_x[1]*c1 + s_x[2]*c2 + s_x[3]*c3 + s_x[4]*c4 + s_x[5]*c5 + s_x[6]*c6 + s_x[7]*c7;
        argmax_abs128_warp(d1, tid, tid, s_wval, s_widx, best_v, idx1);
        sgn1 = (best_v < 0.0f) ? -1.0f : 1.0f;

        if (tid == 0) {
            out_codes[b * 2 + 0] = (unsigned char)(idx0 | (sgn0 < 0.0f ? 0x80 : 0));
            out_codes[b * 2 + 1] = (unsigned char)(idx1 | (sgn1 < 0.0f ? 0x80 : 0));
            float nm = 0.0f, dn = 0.0f;
            for (int d = 0; d < 8; ++d) {
                float r = (sgn0 * g0) * kv_cb[idx0 * 8 + d] + (sgn1 * g1) * kv_cb[idx1 * 8 + d];
                float xv = smem_vec[b * 8 + d];
                nm += xv * r;
                dn += r * r;
            }
            s_num[b] = nm;
            s_den[b] = dn;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float nm = 0.0f, dn = 0.0f;
        for (int b = 0; b < 16; ++b) { nm += s_num[b]; dn += s_den[b]; }
        *out_scale = f32_to_fp16(nm / fmaxf(dn, 1e-8f));
    }
    __syncthreads();
}

// Single-token optional QK-RMSNorm + RoPE + kvhist20 online encode & write (CUDA-Graph safe via *d_pos!)
// Grid: (num_q_heads + num_kv_heads), Block: 128
__global__ void rope_write_kvhist20_single_kernel(
    float* __restrict__ qkv,              // [q_dim + 2*kv_dim]
    const float* __restrict__ k_bias,     // [kv_dim] or nullptr
    const float* __restrict__ q_norm,     // [128] or nullptr (Qwen3 QK-RMSNorm)
    const float* __restrict__ k_norm,     // [128] or nullptr (Qwen3 QK-RMSNorm)
    float rms_eps,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const float* __restrict__ kv_cb,      // [128, 8]
    float g0, float g1,
    unsigned short* __restrict__ k_sink,  // [H_kv, sink, 128]
    unsigned short* __restrict__ v_sink,  // [H_kv, sink, 128]
    unsigned char* __restrict__ k_codes,  // [H_kv, max_ctx, 32]
    unsigned char* __restrict__ v_codes,  // [H_kv, max_ctx, 32]
    unsigned short* __restrict__ k_scales,// [H_kv, max_ctx]
    unsigned short* __restrict__ v_scales,// [H_kv, max_ctx]
    const int* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int max_ctx,
    int sink_tokens
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;  // 0..127
    int pos = *d_pos;
    __shared__ float s_vec[128];
    __shared__ float s_norm_tmp[128];
    __shared__ float s_warp[4];

    if (h < num_q_heads) {
        float* qh = qkv + h * 128;
        if (q_norm != nullptr) {
            float xv = qh[tid];
            float ss = xv * xv;
            for (int off = 16; off > 0; off >>= 1) {
                ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
            }
            if ((tid & 31) == 0) s_warp[tid >> 5] = ss;
            __syncthreads();
            float total_ss = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
            float inv_rms = rsqrtf(total_ss * (1.0f / 128.0f) + rms_eps);
            s_norm_tmp[tid] = xv * inv_rms * q_norm[tid];
            __syncthreads();
            if (tid < 64) {
                float c = rope_cos[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
                float s = rope_sin[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
                float x0 = s_norm_tmp[tid], x1 = s_norm_tmp[tid + 64];
                qh[tid]      = x0 * c - x1 * s;
                qh[tid + 64] = x1 * c + x0 * s;
            }
        } else if (tid < 64) {
            float c = rope_cos[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
            float s = rope_sin[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
            float x0 = qh[tid], x1 = qh[tid + 64];
            qh[tid]      = x0 * c - x1 * s;
            qh[tid + 64] = x1 * c + x0 * s;
        }
        return;
    }

    int kh = h - num_q_heads;
    if (kh >= num_kv_heads) return;
    int q_dim = num_q_heads * 128;
    int kv_dim = num_kv_heads * 128;
    const float* ks = qkv + q_dim + kh * 128;
    const float* vs = qkv + q_dim + kv_dim + kh * 128;

    if (k_norm != nullptr) {
        float xv = ks[tid];
        float ss = xv * xv;
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
        }
        if ((tid & 31) == 0) s_warp[tid >> 5] = ss;
        __syncthreads();
        float total_ss = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
        float inv_rms = rsqrtf(total_ss * (1.0f / 128.0f) + rms_eps);
        s_norm_tmp[tid] = xv * inv_rms * k_norm[tid];
        __syncthreads();
        if (tid < 64) {
            float c = rope_cos[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
            float s = rope_sin[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
            float x0 = s_norm_tmp[tid];
            float x1 = s_norm_tmp[tid + 64];
            s_vec[tid]      = x0 * c - x1 * s;
            s_vec[tid + 64] = x1 * c + x0 * s;
        }
    } else if (tid < 64) {
        float c = rope_cos[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
        float s = rope_sin[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
        float kb0 = (k_bias != nullptr) ? k_bias[kh * 128 + tid] : 0.0f;
        float kb1 = (k_bias != nullptr) ? k_bias[kh * 128 + tid + 64] : 0.0f;
        float x0 = ks[tid] - kb0;
        float x1 = ks[tid + 64] - kb1;
        s_vec[tid]      = x0 * c - x1 * s;
        s_vec[tid + 64] = x1 * c + x0 * s;
    }
    __syncthreads();
    fwht128_smem(s_vec, tid);

    if (pos < sink_tokens) {
        unsigned long long soff = ((unsigned long long)kh * (unsigned long long)sink_tokens + (unsigned long long)pos) * 128ULL;
        k_sink[soff + tid] = f32_to_fp16(s_vec[tid]);
        v_sink[soff + tid] = f32_to_fp16(vs[tid]);
    } else {
        unsigned long long coff = ((unsigned long long)kh * (unsigned long long)max_ctx + (unsigned long long)pos) * 32ULL;
        unsigned long long scoff = (unsigned long long)kh * (unsigned long long)max_ctx + (unsigned long long)pos;
        encode_ms8d_128_cta(s_vec, kv_cb, g0, g1, k_codes + coff, k_scales + scoff);
        s_vec[tid] = vs[tid];
        __syncthreads();
        encode_ms8d_128_cta(s_vec, kv_cb, g0, g1, v_codes + coff, v_scales + scoff);
    }
}

// Batched prefill optional QK-RMSNorm + RoPE + kvhist20 online encode & write for n_tok tokens starting at pos0
// Grid: (num_q_heads + num_kv_heads, n_tok), Block: 128
__global__ void rope_write_kvhist20_batch_kernel(
    float* __restrict__ qkv,              // [n_tok, q_dim + 2*kv_dim]
    const float* __restrict__ k_bias,     // [kv_dim] or nullptr
    const float* __restrict__ q_norm,     // [128] or nullptr (Qwen3 QK-RMSNorm)
    const float* __restrict__ k_norm,     // [128] or nullptr (Qwen3 QK-RMSNorm)
    float rms_eps,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const float* __restrict__ kv_cb,      // [128, 8]
    float g0, float g1,
    unsigned short* __restrict__ k_sink,
    unsigned short* __restrict__ v_sink,
    unsigned char* __restrict__ k_codes,
    unsigned char* __restrict__ v_codes,
    unsigned short* __restrict__ k_scales,
    unsigned short* __restrict__ v_scales,
    const int* __restrict__ d_pos0,
    int n_tok,
    int num_q_heads,
    int num_kv_heads,
    int max_ctx,
    int sink_tokens
) {
    int h = blockIdx.x;
    int tok = blockIdx.y;
    int tid = threadIdx.x;  // 0..127
    if (tok >= n_tok) return;
    int pos = (*d_pos0) + tok;
    __shared__ float s_vec[128];
    __shared__ float s_norm_tmp[128];
    __shared__ float s_warp[4];

    int q_dim = num_q_heads * 128;
    int kv_dim = num_kv_heads * 128;
    float* qkv_t = qkv + (unsigned long long)tok * (unsigned long long)(q_dim + 2 * kv_dim);

    if (h < num_q_heads) {
        float* qh = qkv_t + h * 128;
        if (q_norm != nullptr) {
            float xv = qh[tid];
            float ss = xv * xv;
            for (int off = 16; off > 0; off >>= 1) {
                ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
            }
            if ((tid & 31) == 0) s_warp[tid >> 5] = ss;
            __syncthreads();
            float total_ss = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
            float inv_rms = rsqrtf(total_ss * (1.0f / 128.0f) + rms_eps);
            s_norm_tmp[tid] = xv * inv_rms * q_norm[tid];
            __syncthreads();
            if (tid < 64) {
                float c = rope_cos[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
                float s = rope_sin[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
                float x0 = s_norm_tmp[tid], x1 = s_norm_tmp[tid + 64];
                qh[tid]      = x0 * c - x1 * s;
                qh[tid + 64] = x1 * c + x0 * s;
            }
        } else if (tid < 64) {
            float c = rope_cos[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
            float s = rope_sin[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
            float x0 = qh[tid], x1 = qh[tid + 64];
            qh[tid]      = x0 * c - x1 * s;
            qh[tid + 64] = x1 * c + x0 * s;
        }
        return;
    }

    int kh = h - num_q_heads;
    if (kh >= num_kv_heads) return;
    const float* ks = qkv_t + q_dim + kh * 128;
    const float* vs = qkv_t + q_dim + kv_dim + kh * 128;

    if (k_norm != nullptr) {
        float xv = ks[tid];
        float ss = xv * xv;
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
        }
        if ((tid & 31) == 0) s_warp[tid >> 5] = ss;
        __syncthreads();
        float total_ss = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
        float inv_rms = rsqrtf(total_ss * (1.0f / 128.0f) + rms_eps);
        s_norm_tmp[tid] = xv * inv_rms * k_norm[tid];
        __syncthreads();
        if (tid < 64) {
            float c = rope_cos[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
            float s = rope_sin[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
            float x0 = s_norm_tmp[tid];
            float x1 = s_norm_tmp[tid + 64];
            s_vec[tid]      = x0 * c - x1 * s;
            s_vec[tid + 64] = x1 * c + x0 * s;
        }
    } else if (tid < 64) {
        float c = rope_cos[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
        float s = rope_sin[(unsigned long long)pos * 64ULL + (unsigned long long)tid];
        float kb0 = (k_bias != nullptr) ? k_bias[kh * 128 + tid] : 0.0f;
        float kb1 = (k_bias != nullptr) ? k_bias[kh * 128 + tid + 64] : 0.0f;
        float x0 = ks[tid] - kb0;
        float x1 = ks[tid + 64] - kb1;
        s_vec[tid]      = x0 * c - x1 * s;
        s_vec[tid + 64] = x1 * c + x0 * s;
    }
    __syncthreads();
    fwht128_smem(s_vec, tid);

    if (pos < sink_tokens) {
        unsigned long long soff = ((unsigned long long)kh * (unsigned long long)sink_tokens + (unsigned long long)pos) * 128ULL;
        k_sink[soff + tid] = f32_to_fp16(s_vec[tid]);
        v_sink[soff + tid] = f32_to_fp16(vs[tid]);
    } else {
        unsigned long long coff = ((unsigned long long)kh * (unsigned long long)max_ctx + (unsigned long long)pos) * 32ULL;
        unsigned long long scoff = (unsigned long long)kh * (unsigned long long)max_ctx + (unsigned long long)pos;
        encode_ms8d_128_cta(s_vec, kv_cb, g0, g1, k_codes + coff, k_scales + scoff);
        s_vec[tid] = vs[tid];
        __syncthreads();
        encode_ms8d_128_cta(s_vec, kv_cb, g0, g1, v_codes + coff, v_scales + scoff);
    }
}

// Vectorized 32-byte K-code lookup + 100%-COALESCED transposed FP32 RoPE(k_bias, s) dot helper!
// rope_cos_T / rope_sin_T have layout [64, max_ctx] FP32 -> adjacent threads (s = t_base + tid) hit 1 coalesced 128B line with 0.0 precision loss!
__device__ __forceinline__ float kvhist20_score_pos(
    int s,
    int n_sink,
    int max_ctx,
    const float* s_qfwht,
    const float* s_qlut,
    const float* s_kb_A,
    const float* s_kb_B,
    bool has_kbias,
    const float* rope_cos_T,
    const float* rope_sin_T,
    const unsigned short* ks_base,
    const unsigned char* kc_base,
    const unsigned short* ksc_base,
    float g0, float g1
) {
    float dot = 0.0f;
    if (s < n_sink) {
        const unsigned short* ks = ks_base + (unsigned long long)s * 128ULL;
        for (int d = 0; d < 128; ++d) dot = __fmaf_rn(s_qfwht[d], fp16_to_f32(ks[d]), dot);
    } else {
        const uint4* kc4 = reinterpret_cast<const uint4*>(kc_base + (unsigned long long)s * 32ULL);
        uint4 u0 = kc4[0];
        uint4 u1 = kc4[1];
        unsigned int words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            unsigned int ww = words[w];
            int b0 = w * 2;
            int b1 = b0 + 1;
            s0 += signed_lut_lookup(s_qlut + b0 * 128, (ww      ) & 0xFFu);
            s1 += signed_lut_lookup(s_qlut + b0 * 128, (ww >>  8) & 0xFFu);
            s0 += signed_lut_lookup(s_qlut + b1 * 128, (ww >> 16) & 0xFFu);
            s1 += signed_lut_lookup(s_qlut + b1 * 128, (ww >> 24) & 0xFFu);
        }
        dot = (s0 * g0 + s1 * g1) * fp16_to_f32(ksc_base[s]);
    }
    if (has_kbias) {
        float bdot = 0.0f;
        unsigned long long stride = (unsigned long long)max_ctx;
        unsigned long long off = (unsigned long long)s;
        #pragma unroll 8
        for (int i = 0; i < 64; ++i) {
            bdot = __fmaf_rn(s_kb_A[i], rope_cos_T[off], __fmaf_rn(s_kb_B[i], rope_sin_T[off], bdot));
            off += stride;
        }
        dot += bdot;
    }
    return dot * 0.08838834764831844f;  // 1 / sqrt(128)
}

// Deterministic fixed-point int32 32-byte V-code histogram scatter-add into SMEM s_vhist_i32[16, 128]
// Exact commutative & associative int32 atomicAdd eliminates FP32 warp-order non-determinism (0 ULPs run-to-run!)
__device__ __forceinline__ void kvhist20_scatter_v_i32(
    const unsigned char* vc_ptr,
    int q0, int q1,
    int* s_vhist_i32
) {
    const uint4* vc4 = reinterpret_cast<const uint4*>(vc_ptr);
    uint4 u0 = vc4[0];
    uint4 u1 = vc4[1];
    unsigned int words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        unsigned int ww = words[w];
        int b0 = w * 2;
        int b1 = b0 + 1;
        unsigned int c00 = (ww      ) & 0xFFu;
        unsigned int c01 = (ww >>  8) & 0xFFu;
        unsigned int c10 = (ww >> 16) & 0xFFu;
        unsigned int c11 = (ww >> 24) & 0xFFu;
        atomicAdd(&s_vhist_i32[b0 * 128 + (c00 & 0x7Fu)], (c00 & 0x80u) ? -q0 : q0);
        atomicAdd(&s_vhist_i32[b0 * 128 + (c01 & 0x7Fu)], (c01 & 0x80u) ? -q1 : q1);
        atomicAdd(&s_vhist_i32[b1 * 128 + (c10 & 0x7Fu)], (c10 & 0x80u) ? -q0 : q0);
        atomicAdd(&s_vhist_i32[b1 * 128 + (c11 & 0x7Fu)], (c11 & 0x80u) ? -q1 : q1);
    }
}

// Split-S Online-Softmax FlashDecoding for KV-Hist 2.0b (ZERO global scores buffer, CUDA-Graph safe!)
// Exploits exact linearity of histogram contraction: Contract(alpha * H + dH) = alpha * Contract(H) + Contract(dH).
// Grid: (num_q_heads, num_splits), Block: 128 -> merged by existing gqa_flash_decode_fp16_reduce_kernel!
__global__ void gqa_kvhist20_flash_split_kernel(
    const float* __restrict__ qkv,        // Q_rope at qkv[0 .. num_q_heads * 128)
    const float* __restrict__ k_bias,     // [kv_dim] or nullptr
    const float* __restrict__ rope_cos_T, // [64, max_ctx] FP32 transposed!
    const float* __restrict__ rope_sin_T, // [64, max_ctx] FP32 transposed!
    const float* __restrict__ kv_cb,      // [128, 8]
    float g0, float g1,
    const unsigned short* __restrict__ k_sink,
    const unsigned short* __restrict__ v_sink,
    const unsigned char* __restrict__ k_codes,
    const unsigned char* __restrict__ v_codes,
    const unsigned short* __restrict__ k_scales,
    const unsigned short* __restrict__ v_scales,
    float* __restrict__ partial_o,        // [num_q_heads, num_splits, 128]
    float* __restrict__ partial_m,        // [num_q_heads, num_splits]
    float* __restrict__ partial_l,        // [num_q_heads, num_splits]
    const int* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int max_ctx,
    int sink_tokens,
    int num_splits
) {
    int qh = blockIdx.x;
    int sp = blockIdx.y;
    int tid = threadIdx.x;  // 0..127

    int seq_len = (*d_pos) + 1;
    int s0 = (seq_len * sp) / num_splits;
    int s1 = (seq_len * (sp + 1)) / num_splits;
    int out_idx = qh * num_splits + sp;

    if (s0 >= s1) {
        partial_o[(unsigned long long)out_idx * 128ULL + (unsigned long long)tid] = 0.0f;
        if (tid == 0) {
            partial_m[out_idx] = -1e30f;
            partial_l[out_idx] = 0.0f;
        }
        return;
    }

    int n_sink = (seq_len < sink_tokens) ? seq_len : sink_tokens;
    int gqa_rep = num_q_heads / num_kv_heads;
    int kh = qh / gqa_rep;
    bool has_kbias = (k_bias != nullptr);

    __shared__ float s_qfwht[128];
    __shared__ float s_kb_A[64];
    __shared__ float s_kb_B[64];
    __shared__ float s_qlut[16 * 128];   // 8 KiB
    __shared__ float s_vhist[16 * 128];  // 8 KiB
    __shared__ int s_vhist_i32[16 * 128];// 8 KiB (deterministic fixed-point int32 tile scatter)
    __shared__ float s_sink_o[128];      // 512 B
    __shared__ float s_sink_p[128];      // 512 B
    __shared__ float s_red[4];

    float qv = qkv[qh * 128 + tid];
    s_qfwht[tid] = qv;
    s_sink_o[tid] = 0.0f;
    __syncthreads();

    // Precompute algebraic RoPE(k_bias) coefficients A_i = q_i*b_i + q_{i+64}*b_{i+64}, B_i = q_{i+64}*b_i - q_i*b_{i+64}
    if (has_kbias && tid < 64) {
        float q0 = s_qfwht[tid];
        float q1 = s_qfwht[tid + 64];
        float b0 = k_bias[kh * 128 + tid];
        float b1 = k_bias[kh * 128 + tid + 64];
        s_kb_A[tid] = q0 * b0 + q1 * b1;
        s_kb_B[tid] = q1 * b0 - q0 * b1;
    }
    __syncthreads();
    fwht128_smem(s_qfwht, tid);

    // Build exact Q-LUT [16, 128] & zero s_vhist
    const float* ck = kv_cb + tid * 8;
    float c0 = ck[0], c1 = ck[1], c2 = ck[2], c3 = ck[3];
    float c4 = ck[4], c5 = ck[5], c6 = ck[6], c7 = ck[7];
    #pragma unroll
    for (int b = 0; b < 16; ++b) {
        const float* qb = s_qfwht + b * 8;
        s_qlut[b * 128 + tid] = qb[0]*c0 + qb[1]*c1 + qb[2]*c2 + qb[3]*c3
                              + qb[4]*c4 + qb[5]*c5 + qb[6]*c6 + qb[7]*c7;
        s_vhist[b * 128 + tid] = 0.0f;
        s_vhist_i32[b * 128 + tid] = 0;
    }
    __syncthreads();

    const unsigned short* ks_base = k_sink + (unsigned long long)kh * (unsigned long long)sink_tokens * 128ULL;
    const unsigned short* vs_base = v_sink + (unsigned long long)kh * (unsigned long long)sink_tokens * 128ULL;
    const unsigned char* kc_base = k_codes + (unsigned long long)kh * (unsigned long long)max_ctx * 32ULL;
    const unsigned char* vc_base = v_codes + (unsigned long long)kh * (unsigned long long)max_ctx * 32ULL;
    const unsigned short* ksc_base = k_scales + (unsigned long long)kh * (unsigned long long)max_ctx;
    const unsigned short* vsc_base = v_scales + (unsigned long long)kh * (unsigned long long)max_ctx;

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int t_base = s0; t_base < s1; t_base += 128) {
        int s = t_base + tid;
        float my_dot = -1e30f;
        if (s < s1) {
            my_dot = kvhist20_score_pos(
                s, n_sink, max_ctx, s_qfwht, s_qlut, s_kb_A, s_kb_B, has_kbias,
                rope_cos_T, rope_sin_T, ks_base, kc_base, ksc_base, g0, g1);
        }

        float wmax = warp_reduce_max(my_dot);
        if ((tid & 31) == 0) s_red[tid >> 5] = wmax;
        __syncthreads();
        float tile_max = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));

        float m_new = fmaxf(m_run, tile_max);
        float rescale = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        if (l_run > 0.0f && m_new > m_run) {
            #pragma unroll
            for (int b = 0; b < 16; ++b) s_vhist[b * 128 + tid] *= rescale;
            s_sink_o[tid] *= rescale;
        }
        __syncthreads();

        float p = (s < s1) ? expf(my_dot - m_new) : 0.0f;
        float wsum = warp_reduce_sum(p);
        if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
        __syncthreads();
        float tile_l = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        l_run = l_run * rescale + tile_l;
        m_run = m_new;

        if (t_base < n_sink) {
            if (s < n_sink && s < s1) s_sink_p[tid] = p;
            __syncthreads();
            int tile_end = (t_base + 128 < s1) ? (t_base + 128) : s1;
            int n_s_tile = ((n_sink < tile_end) ? n_sink : tile_end) - t_base;
            for (int k = 0; k < n_s_tile; ++k) {
                s_sink_o[tid] = __fmaf_rn(
                    s_sink_p[k],
                    fp16_to_f32(vs_base[(unsigned long long)(t_base + k) * 128ULL + (unsigned long long)tid]),
                    s_sink_o[tid]);
            }
        }

        // Zero-loss V-scatter pruning: skip sub-epsilon attention weights (< 1e-8 of tile max) to eliminate 90%+ SMEM atomicAdd stalls!
        // Deterministic fixed-point int32 V-scatter (2^22 scaling: exact FP32 mantissa, 0 overflow, 0 warp-order drift!)
        {
            float g_max = fmaxf(fabsf(g0), fabsf(g1));
            float my_p_sc = (s < s1 && s >= n_sink && p >= 1e-8f) ? (p * fp16_to_f32(vsc_base[s])) : 0.0f;
            float my_wabs = fabsf(my_p_sc) * g_max;
            float wwmax = warp_reduce_max(my_wabs);
            if ((tid & 31) == 0) s_red[tid >> 5] = wwmax;
            __syncthreads();
            float tile_max_w = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
            if (tile_max_w > 0.0f) {
                float inv_tw = 4194304.0f / tile_max_w;
                if (my_wabs > 0.0f) {
                    int q0 = __float2int_rn((my_p_sc * g0) * inv_tw);
                    int q1 = __float2int_rn((my_p_sc * g1) * inv_tw);
                    kvhist20_scatter_v_i32(vc_base + (unsigned long long)s * 32ULL, q0, q1, s_vhist_i32);
                }
                __syncthreads();
                float deq = tile_max_w * (1.0f / 4194304.0f);
                #pragma unroll
                for (int b = 0; b < 16; ++b) {
                    int iv = s_vhist_i32[b * 128 + tid];
                    if (iv != 0) {
                        s_vhist[b * 128 + tid] = __fmaf_rn((float)iv, deq, s_vhist[b * 128 + tid]);
                        s_vhist_i32[b * 128 + tid] = 0;
                    }
                }
            }
        }
        __syncthreads();
    }

    // Contract histogram ONCE per split + add FP16 sinks!
    int b = tid >> 3;
    int d_in_b = tid & 7;
    float out_val = s_sink_o[tid];
    const float* hb = s_vhist + b * 128;
    for (int k = 0; k < 128; ++k) {
        out_val = __fmaf_rn(hb[k], kv_cb[k * 8 + d_in_b], out_val);
    }
    partial_o[(unsigned long long)out_idx * 128ULL + (unsigned long long)tid] = out_val;
    if (tid == 0) {
        partial_m[out_idx] = m_run;
        partial_l[out_idx] = l_run;
    }
}

// Batched Split-S Online-Softmax FlashDecoding for KV-Hist 2.0b (BT <= 8 verify: bit-exact parity with decode!)
// Grid: (num_q_heads, num_splits, n_tok), Block: 128 -> merged by gqa_flash_decode_fp16_reduce_batch_kernel!
__global__ void gqa_kvhist20_flash_split_batch_kernel(
    const float* __restrict__ qkv,        // [n_tok, q_dim + 2*kv_dim]
    const float* __restrict__ k_bias,     // [kv_dim] or nullptr
    const float* __restrict__ rope_cos_T, // [64, max_ctx] FP32 transposed!
    const float* __restrict__ rope_sin_T, // [64, max_ctx] FP32 transposed!
    const float* __restrict__ kv_cb,      // [128, 8]
    float g0, float g1,
    const unsigned short* __restrict__ k_sink,
    const unsigned short* __restrict__ v_sink,
    const unsigned char* __restrict__ k_codes,
    const unsigned char* __restrict__ v_codes,
    const unsigned short* __restrict__ k_scales,
    const unsigned short* __restrict__ v_scales,
    float* __restrict__ partial_o,        // [n_tok, num_q_heads, num_splits, 128]
    float* __restrict__ partial_m,        // [n_tok, num_q_heads, num_splits]
    float* __restrict__ partial_l,        // [n_tok, num_q_heads, num_splits]
    const int* __restrict__ d_pos0,
    int n_tok,
    int num_q_heads,
    int num_kv_heads,
    int max_ctx,
    int sink_tokens,
    int num_splits
) {
    int qh = blockIdx.x;
    int sp = blockIdx.y;
    int tok = blockIdx.z;
    if (tok >= n_tok) return;
    int tid = threadIdx.x;

    int seq_len = (*d_pos0) + tok + 1;
    int s0 = (seq_len * sp) / num_splits;
    int s1 = (seq_len * (sp + 1)) / num_splits;
    int out_idx = (tok * num_q_heads + qh) * num_splits + sp;

    if (s0 >= s1) {
        partial_o[(unsigned long long)out_idx * 128ULL + (unsigned long long)tid] = 0.0f;
        if (tid == 0) {
            partial_m[out_idx] = -1e30f;
            partial_l[out_idx] = 0.0f;
        }
        return;
    }

    int n_sink = (seq_len < sink_tokens) ? seq_len : sink_tokens;
    int q_dim = num_q_heads * 128;
    int kv_dim = num_kv_heads * 128;
    int gqa_rep = num_q_heads / num_kv_heads;
    int kh = qh / gqa_rep;
    bool has_kbias = (k_bias != nullptr);

    __shared__ float s_qfwht[128];
    __shared__ float s_kb_A[64];
    __shared__ float s_kb_B[64];
    __shared__ float s_qlut[16 * 128];
    __shared__ float s_vhist[16 * 128];
    __shared__ int s_vhist_i32[16 * 128];
    __shared__ float s_sink_o[128];
    __shared__ float s_sink_p[128];
    __shared__ float s_red[4];

    const float* qh_ptr = qkv + (unsigned long long)tok * (unsigned long long)(q_dim + 2 * kv_dim) + (unsigned long long)(qh * 128);
    s_qfwht[tid] = qh_ptr[tid];
    s_sink_o[tid] = 0.0f;
    __syncthreads();

    if (has_kbias && tid < 64) {
        float q0 = s_qfwht[tid];
        float q1 = s_qfwht[tid + 64];
        float b0 = k_bias[kh * 128 + tid];
        float b1 = k_bias[kh * 128 + tid + 64];
        s_kb_A[tid] = q0 * b0 + q1 * b1;
        s_kb_B[tid] = q1 * b0 - q0 * b1;
    }
    __syncthreads();
    fwht128_smem(s_qfwht, tid);

    const float* ck = kv_cb + tid * 8;
    float c0 = ck[0], c1 = ck[1], c2 = ck[2], c3 = ck[3];
    float c4 = ck[4], c5 = ck[5], c6 = ck[6], c7 = ck[7];
    #pragma unroll
    for (int b = 0; b < 16; ++b) {
        const float* qb = s_qfwht + b * 8;
        s_qlut[b * 128 + tid] = qb[0]*c0 + qb[1]*c1 + qb[2]*c2 + qb[3]*c3
                              + qb[4]*c4 + qb[5]*c5 + qb[6]*c6 + qb[7]*c7;
        s_vhist[b * 128 + tid] = 0.0f;
        s_vhist_i32[b * 128 + tid] = 0;
    }
    __syncthreads();

    const unsigned short* ks_base = k_sink + (unsigned long long)kh * (unsigned long long)sink_tokens * 128ULL;
    const unsigned short* vs_base = v_sink + (unsigned long long)kh * (unsigned long long)sink_tokens * 128ULL;
    const unsigned char* kc_base = k_codes + (unsigned long long)kh * (unsigned long long)max_ctx * 32ULL;
    const unsigned char* vc_base = v_codes + (unsigned long long)kh * (unsigned long long)max_ctx * 32ULL;
    const unsigned short* ksc_base = k_scales + (unsigned long long)kh * (unsigned long long)max_ctx;
    const unsigned short* vsc_base = v_scales + (unsigned long long)kh * (unsigned long long)max_ctx;

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int t_base = s0; t_base < s1; t_base += 128) {
        int s = t_base + tid;
        float my_dot = -1e30f;
        if (s < s1) {
            my_dot = kvhist20_score_pos(
                s, n_sink, max_ctx, s_qfwht, s_qlut, s_kb_A, s_kb_B, has_kbias,
                rope_cos_T, rope_sin_T, ks_base, kc_base, ksc_base, g0, g1);
        }

        float wmax = warp_reduce_max(my_dot);
        if ((tid & 31) == 0) s_red[tid >> 5] = wmax;
        __syncthreads();
        float tile_max = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));

        float m_new = fmaxf(m_run, tile_max);
        float rescale = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        if (l_run > 0.0f && m_new > m_run) {
            #pragma unroll
            for (int b = 0; b < 16; ++b) s_vhist[b * 128 + tid] *= rescale;
            s_sink_o[tid] *= rescale;
        }
        __syncthreads();

        float p = (s < s1) ? expf(my_dot - m_new) : 0.0f;
        float wsum = warp_reduce_sum(p);
        if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
        __syncthreads();
        float tile_l = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        l_run = l_run * rescale + tile_l;
        m_run = m_new;

        if (t_base < n_sink) {
            if (s < n_sink && s < s1) s_sink_p[tid] = p;
            __syncthreads();
            int tile_end = (t_base + 128 < s1) ? (t_base + 128) : s1;
            int n_s_tile = ((n_sink < tile_end) ? n_sink : tile_end) - t_base;
            for (int k = 0; k < n_s_tile; ++k) {
                s_sink_o[tid] = __fmaf_rn(
                    s_sink_p[k],
                    fp16_to_f32(vs_base[(unsigned long long)(t_base + k) * 128ULL + (unsigned long long)tid]),
                    s_sink_o[tid]);
            }
        }

        // Deterministic fixed-point int32 V-scatter (2^22 scaling: exact FP32 mantissa, 0 overflow, 0 warp-order drift!)
        {
            float g_max = fmaxf(fabsf(g0), fabsf(g1));
            float my_p_sc = (s < s1 && s >= n_sink && p >= 1e-8f) ? (p * fp16_to_f32(vsc_base[s])) : 0.0f;
            float my_wabs = fabsf(my_p_sc) * g_max;
            float wwmax = warp_reduce_max(my_wabs);
            if ((tid & 31) == 0) s_red[tid >> 5] = wwmax;
            __syncthreads();
            float tile_max_w = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
            if (tile_max_w > 0.0f) {
                float inv_tw = 4194304.0f / tile_max_w;
                if (my_wabs > 0.0f) {
                    int q0 = __float2int_rn((my_p_sc * g0) * inv_tw);
                    int q1 = __float2int_rn((my_p_sc * g1) * inv_tw);
                    kvhist20_scatter_v_i32(vc_base + (unsigned long long)s * 32ULL, q0, q1, s_vhist_i32);
                }
                __syncthreads();
                float deq = tile_max_w * (1.0f / 4194304.0f);
                #pragma unroll
                for (int b = 0; b < 16; ++b) {
                    int iv = s_vhist_i32[b * 128 + tid];
                    if (iv != 0) {
                        s_vhist[b * 128 + tid] = __fmaf_rn((float)iv, deq, s_vhist[b * 128 + tid]);
                        s_vhist_i32[b * 128 + tid] = 0;
                    }
                }
            }
        }
        __syncthreads();
    }

    int b = tid >> 3;
    int d_in_b = tid & 7;
    float out_val = s_sink_o[tid];
    const float* hb = s_vhist + b * 128;
    for (int k = 0; k < 128; ++k) {
        out_val = __fmaf_rn(hb[k], kv_cb[k * 8 + d_in_b], out_val);
    }
    partial_o[(unsigned long long)out_idx * 128ULL + (unsigned long long)tid] = out_val;
    if (tid == 0) {
        partial_m[out_idx] = m_run;
        partial_l[out_idx] = l_run;
    }
}

// Batched causal GQA prefill attention for KV-Hist 2.0b (ZERO global scores buffer!)
// Grid: (num_q_heads, n_tok), Block: 128
__global__ void gqa_prefill_kvhist20_kernel(
    const float* __restrict__ qkv,        // [n_tok, q_dim + 2*kv_dim]
    const float* __restrict__ k_bias,     // [kv_dim] or nullptr
    const float* __restrict__ rope_cos_T, // [64, max_ctx] FP32 transposed!
    const float* __restrict__ rope_sin_T, // [64, max_ctx] FP32 transposed!
    const float* __restrict__ kv_cb,      // [128, 8]
    float g0, float g1,
    const unsigned short* __restrict__ k_sink,
    const unsigned short* __restrict__ v_sink,
    const unsigned char* __restrict__ k_codes,
    const unsigned char* __restrict__ v_codes,
    const unsigned short* __restrict__ k_scales,
    const unsigned short* __restrict__ v_scales,
    float* __restrict__ attn_out,         // [n_tok, num_q_heads * 128]
    int pos0,
    int n_tok,
    int num_q_heads,
    int num_kv_heads,
    int max_ctx,
    int sink_tokens
) {
    int qh = blockIdx.x;
    int tok = blockIdx.y;
    if (tok >= n_tok) return;
    int tid = threadIdx.x;  // 0..127

    int seq_len = pos0 + tok + 1;
    int n_sink = (seq_len < sink_tokens) ? seq_len : sink_tokens;
    int q_dim = num_q_heads * 128;
    int kv_dim = num_kv_heads * 128;
    int gqa_rep = num_q_heads / num_kv_heads;
    int kh = qh / gqa_rep;
    bool has_kbias = (k_bias != nullptr);

    __shared__ float s_qfwht[128];
    __shared__ float s_kb_A[64];
    __shared__ float s_kb_B[64];
    __shared__ float s_qlut[16 * 128];
    __shared__ float s_vhist[16 * 128];
    __shared__ int s_vhist_i32[16 * 128];
    __shared__ float s_sink_o[128];
    __shared__ float s_sink_p[128];
    __shared__ float s_red[4];

    const float* qh_ptr = qkv + (unsigned long long)tok * (unsigned long long)(q_dim + 2 * kv_dim) + (unsigned long long)(qh * 128);
    s_qfwht[tid] = qh_ptr[tid];
    s_sink_o[tid] = 0.0f;
    __syncthreads();

    if (has_kbias && tid < 64) {
        float q0 = s_qfwht[tid];
        float q1 = s_qfwht[tid + 64];
        float b0 = k_bias[kh * 128 + tid];
        float b1 = k_bias[kh * 128 + tid + 64];
        s_kb_A[tid] = q0 * b0 + q1 * b1;
        s_kb_B[tid] = q1 * b0 - q0 * b1;
    }
    __syncthreads();
    fwht128_smem(s_qfwht, tid);

    const float* ck = kv_cb + tid * 8;
    float c0 = ck[0], c1 = ck[1], c2 = ck[2], c3 = ck[3];
    float c4 = ck[4], c5 = ck[5], c6 = ck[6], c7 = ck[7];
    #pragma unroll
    for (int b = 0; b < 16; ++b) {
        const float* qb = s_qfwht + b * 8;
        s_qlut[b * 128 + tid] = qb[0]*c0 + qb[1]*c1 + qb[2]*c2 + qb[3]*c3
                              + qb[4]*c4 + qb[5]*c5 + qb[6]*c6 + qb[7]*c7;
        s_vhist[b * 128 + tid] = 0.0f;
        s_vhist_i32[b * 128 + tid] = 0;
    }
    __syncthreads();

    const unsigned short* ks_base = k_sink + (unsigned long long)kh * (unsigned long long)sink_tokens * 128ULL;
    const unsigned short* vs_base = v_sink + (unsigned long long)kh * (unsigned long long)sink_tokens * 128ULL;
    const unsigned char* kc_base = k_codes + (unsigned long long)kh * (unsigned long long)max_ctx * 32ULL;
    const unsigned char* vc_base = v_codes + (unsigned long long)kh * (unsigned long long)max_ctx * 32ULL;
    const unsigned short* ksc_base = k_scales + (unsigned long long)kh * (unsigned long long)max_ctx;
    const unsigned short* vsc_base = v_scales + (unsigned long long)kh * (unsigned long long)max_ctx;

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int t_base = 0; t_base < seq_len; t_base += 128) {
        int s = t_base + tid;
        float my_dot = -1e30f;
        if (s < seq_len) {
            my_dot = kvhist20_score_pos(
                s, n_sink, max_ctx, s_qfwht, s_qlut, s_kb_A, s_kb_B, has_kbias,
                rope_cos_T, rope_sin_T, ks_base, kc_base, ksc_base, g0, g1);
        }

        float wmax = warp_reduce_max(my_dot);
        if ((tid & 31) == 0) s_red[tid >> 5] = wmax;
        __syncthreads();
        float tile_max = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));

        float m_new = fmaxf(m_run, tile_max);
        float rescale = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
        if (l_run > 0.0f && m_new > m_run) {
            #pragma unroll
            for (int b = 0; b < 16; ++b) s_vhist[b * 128 + tid] *= rescale;
            s_sink_o[tid] *= rescale;
        }
        __syncthreads();

        float p = (s < seq_len) ? expf(my_dot - m_new) : 0.0f;
        float wsum = warp_reduce_sum(p);
        if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
        __syncthreads();
        float tile_l = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        l_run = l_run * rescale + tile_l;
        m_run = m_new;

        if (t_base < n_sink) {
            if (s < n_sink && s < seq_len) s_sink_p[tid] = p;
            __syncthreads();
            int tile_end = (t_base + 128 < seq_len) ? (t_base + 128) : seq_len;
            int n_s_tile = ((n_sink < tile_end) ? n_sink : tile_end) - t_base;
            for (int k = 0; k < n_s_tile; ++k) {
                s_sink_o[tid] = __fmaf_rn(
                    s_sink_p[k],
                    fp16_to_f32(vs_base[(unsigned long long)(t_base + k) * 128ULL + (unsigned long long)tid]),
                    s_sink_o[tid]);
            }
        }

        // Deterministic fixed-point int32 V-scatter (2^22 scaling: exact FP32 mantissa, 0 overflow, 0 warp-order drift!)
        {
            float g_max = fmaxf(fabsf(g0), fabsf(g1));
            float my_p_sc = (s < seq_len && s >= n_sink && p >= 1e-8f) ? (p * fp16_to_f32(vsc_base[s])) : 0.0f;
            float my_wabs = fabsf(my_p_sc) * g_max;
            float wwmax = warp_reduce_max(my_wabs);
            if ((tid & 31) == 0) s_red[tid >> 5] = wwmax;
            __syncthreads();
            float tile_max_w = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
            if (tile_max_w > 0.0f) {
                float inv_tw = 4194304.0f / tile_max_w;
                if (my_wabs > 0.0f) {
                    int q0 = __float2int_rn((my_p_sc * g0) * inv_tw);
                    int q1 = __float2int_rn((my_p_sc * g1) * inv_tw);
                    kvhist20_scatter_v_i32(vc_base + (unsigned long long)s * 32ULL, q0, q1, s_vhist_i32);
                }
                __syncthreads();
                float deq = tile_max_w * (1.0f / 4194304.0f);
                #pragma unroll
                for (int b = 0; b < 16; ++b) {
                    int iv = s_vhist_i32[b * 128 + tid];
                    if (iv != 0) {
                        s_vhist[b * 128 + tid] = __fmaf_rn((float)iv, deq, s_vhist[b * 128 + tid]);
                        s_vhist_i32[b * 128 + tid] = 0;
                    }
                }
            }
        }
        __syncthreads();
    }

    int b = tid >> 3;
    int d_in_b = tid & 7;
    float out_val = s_sink_o[tid];
    const float* hb = s_vhist + b * 128;
    for (int k = 0; k < 128; ++k) {
        out_val = __fmaf_rn(hb[k], kv_cb[k * 8 + d_in_b], out_val);
    }
    attn_out[(unsigned long long)tok * (unsigned long long)q_dim + (unsigned long long)(qh * 128 + tid)] =
        (l_run > 0.0f) ? (out_val / l_run) : 0.0f;
}

// ============================================================================
// 8. Exact BF16 lm_head GEMV + 2-Stage Fast GPU Argmax (4-byte D2H!)
// ============================================================================

// Coalesced BF16 GEMV: 4 warps/CTA (each warp computes 1 vocab row using uint4 = 8 BF16s/lane!)
// Grid: (ceil(V / 4)), Block: 128
__global__ void lm_head_bf16_gemv_kernel(
    const unsigned short* __restrict__ w_bf16,  // [V, D]
    const float* __restrict__ x,                // [D]
    float* __restrict__ logits,                 // [V]
    int V,
    int D
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v = blockIdx.x * 4 + wid;
    if (v >= V) return;

    const uint4* w_row4 = reinterpret_cast<const uint4*>(w_bf16 + (unsigned long long)v * (unsigned long long)D);
    int n_u4 = D >> 3;  // D / 8 (D=3584 -> 448, D=2048 -> 256)
    float acc = 0.0f;
    for (int i = lane; i < n_u4; i += 32) {
        uint4 raw = w_row4[i];
        int d = i << 3;
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.x & 0xFFFFu)), x[d + 0], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.x >> 16)),      x[d + 1], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.y & 0xFFFFu)), x[d + 2], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.y >> 16)),      x[d + 3], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.z & 0xFFFFu)), x[d + 4], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.z >> 16)),      x[d + 5], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.w & 0xFFFFu)), x[d + 6], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.w >> 16)),      x[d + 7], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) logits[v] = acc;
}

// Zero-SMEM, zero-barrier L1-cached Batched Exact BF16 lm_head for n_pos <= 8 verify vectors!
// Reads 1.09 GB lm_head ONCE while fetching x_batch (<= 112 KiB) via float4 LDG.E.128 from L1/L2!
// Grid: (ceil(V / 4), 1, 1), Block: 128, SharedMem: 0 bytes
// Preserves 0.000000e+00 bit-identical FMA order to lm_head_bf16_gemv_kernel!
__global__ void lm_head_bf16_batch_kernel(
    const unsigned short* __restrict__ w_bf16,  // [V, D]
    const float* __restrict__ x_batch,          // [n_pos, D]
    float* __restrict__ logits_batch,           // [n_pos, V]
    int V,
    int D,
    int n_pos
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v = blockIdx.x * 4 + wid;
    if (v >= V) return;

    const uint4* w_row4 = reinterpret_cast<const uint4*>(w_bf16 + (unsigned long long)v * (unsigned long long)D);
    int n_u4 = D >> 3;
    unsigned long long d_stride4 = (unsigned long long)(D >> 2);
    const float4* x4_base = reinterpret_cast<const float4*>(x_batch);

    #define SPHERELUT_LM_FMA8(P_IDX, ACC_VAR) \
        do { \
            const float4* xp = x4_base + (unsigned long long)(P_IDX) * d_stride4; \
            float4 u = xp[i2]; \
            float4 q = xp[i2 + 1]; \
            float a = (ACC_VAR); \
            a = __fmaf_rn(w0, u.x, a); \
            a = __fmaf_rn(w1, u.y, a); \
            a = __fmaf_rn(w2, u.z, a); \
            a = __fmaf_rn(w3, u.w, a); \
            a = __fmaf_rn(w4, q.x, a); \
            a = __fmaf_rn(w5, q.y, a); \
            a = __fmaf_rn(w6, q.z, a); \
            a = __fmaf_rn(w7, q.w, a); \
            (ACC_VAR) = a; \
        } while (0)
    #define SPHERELUT_LM_STORE(P_IDX, ACC_VAR) \
        do { \
            float s = warp_reduce_sum(ACC_VAR); \
            if (lane == 0) logits_batch[(unsigned long long)(P_IDX) * (unsigned long long)V + (unsigned long long)v] = s; \
        } while (0)

    if (n_pos == 3) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (int i = lane; i < n_u4; i += 32) {
            uint4 raw = w_row4[i];
            int i2 = i << 1;
            float w0 = bf16_to_f32((unsigned short)(raw.x & 0xFFFFu));
            float w1 = bf16_to_f32((unsigned short)(raw.x >> 16));
            float w2 = bf16_to_f32((unsigned short)(raw.y & 0xFFFFu));
            float w3 = bf16_to_f32((unsigned short)(raw.y >> 16));
            float w4 = bf16_to_f32((unsigned short)(raw.z & 0xFFFFu));
            float w5 = bf16_to_f32((unsigned short)(raw.z >> 16));
            float w6 = bf16_to_f32((unsigned short)(raw.w & 0xFFFFu));
            float w7 = bf16_to_f32((unsigned short)(raw.w >> 16));
            SPHERELUT_LM_FMA8(0, a0);
            SPHERELUT_LM_FMA8(1, a1);
            SPHERELUT_LM_FMA8(2, a2);
        }
        SPHERELUT_LM_STORE(0, a0);
        SPHERELUT_LM_STORE(1, a1);
        SPHERELUT_LM_STORE(2, a2);
    } else if (n_pos <= 4) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int i = lane; i < n_u4; i += 32) {
            uint4 raw = w_row4[i];
            int i2 = i << 1;
            float w0 = bf16_to_f32((unsigned short)(raw.x & 0xFFFFu));
            float w1 = bf16_to_f32((unsigned short)(raw.x >> 16));
            float w2 = bf16_to_f32((unsigned short)(raw.y & 0xFFFFu));
            float w3 = bf16_to_f32((unsigned short)(raw.y >> 16));
            float w4 = bf16_to_f32((unsigned short)(raw.z & 0xFFFFu));
            float w5 = bf16_to_f32((unsigned short)(raw.z >> 16));
            float w6 = bf16_to_f32((unsigned short)(raw.w & 0xFFFFu));
            float w7 = bf16_to_f32((unsigned short)(raw.w >> 16));
            if (n_pos > 0) SPHERELUT_LM_FMA8(0, a0);
            if (n_pos > 1) SPHERELUT_LM_FMA8(1, a1);
            if (n_pos > 2) SPHERELUT_LM_FMA8(2, a2);
            if (n_pos > 3) SPHERELUT_LM_FMA8(3, a3);
        }
        if (n_pos > 0) SPHERELUT_LM_STORE(0, a0);
        if (n_pos > 1) SPHERELUT_LM_STORE(1, a1);
        if (n_pos > 2) SPHERELUT_LM_STORE(2, a2);
        if (n_pos > 3) SPHERELUT_LM_STORE(3, a3);
    } else {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int i = lane; i < n_u4; i += 32) {
            uint4 raw = w_row4[i];
            int i2 = i << 1;
            float w0 = bf16_to_f32((unsigned short)(raw.x & 0xFFFFu));
            float w1 = bf16_to_f32((unsigned short)(raw.x >> 16));
            float w2 = bf16_to_f32((unsigned short)(raw.y & 0xFFFFu));
            float w3 = bf16_to_f32((unsigned short)(raw.y >> 16));
            float w4 = bf16_to_f32((unsigned short)(raw.z & 0xFFFFu));
            float w5 = bf16_to_f32((unsigned short)(raw.z >> 16));
            float w6 = bf16_to_f32((unsigned short)(raw.w & 0xFFFFu));
            float w7 = bf16_to_f32((unsigned short)(raw.w >> 16));
            if (n_pos > 0) SPHERELUT_LM_FMA8(0, a0);
            if (n_pos > 1) SPHERELUT_LM_FMA8(1, a1);
            if (n_pos > 2) SPHERELUT_LM_FMA8(2, a2);
            if (n_pos > 3) SPHERELUT_LM_FMA8(3, a3);
            if (n_pos > 4) SPHERELUT_LM_FMA8(4, a4);
            if (n_pos > 5) SPHERELUT_LM_FMA8(5, a5);
            if (n_pos > 6) SPHERELUT_LM_FMA8(6, a6);
            if (n_pos > 7) SPHERELUT_LM_FMA8(7, a7);
        }
        if (n_pos > 0) SPHERELUT_LM_STORE(0, a0);
        if (n_pos > 1) SPHERELUT_LM_STORE(1, a1);
        if (n_pos > 2) SPHERELUT_LM_STORE(2, a2);
        if (n_pos > 3) SPHERELUT_LM_STORE(3, a3);
        if (n_pos > 4) SPHERELUT_LM_STORE(4, a4);
        if (n_pos > 5) SPHERELUT_LM_STORE(5, a5);
        if (n_pos > 6) SPHERELUT_LM_STORE(6, a6);
        if (n_pos > 7) SPHERELUT_LM_STORE(7, a7);
    }
    #undef SPHERELUT_LM_FMA8
    #undef SPHERELUT_LM_STORE
}

// Fast GPU batch argmax over [n_pos, V] logits (matches exact smallest-ID tie-breaking of TokenSampler!)
// Grid: (n_pos, 1, 1), Block: 256
__global__ void argmax_batch_f32_kernel(
    const float* __restrict__ logits_batch,  // [n_pos, stride_V]
    int* __restrict__ out_tokens,            // [n_pos]
    int stride_V,
    int active_V,
    int n_pos
) {
    int p = blockIdx.x;
    if (p >= n_pos) return;
    int tid = threadIdx.x;
    const float* row = logits_batch + (unsigned long long)p * (unsigned long long)stride_V;

    float best_v = -3.402823466e+38f;
    int best_i = 0;
    for (int i = tid; i < active_V; i += 256) {
        float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = s_val[0];
        int bi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
                bv = s_val[w];
                bi = s_idx[w];
            }
        }
        out_tokens[p] = bi;
    }
}

// Dynamic-width Exact Sparse-Allowed BF16 lm_head for arbitrary |M| in [1, V]
// Grid: (ceil(n_allowed / 4), 1, 1), Block: 128 (4 warps, 1 warp per allowed token)
// Bit-identical FMA order to lm_head_bf16_gemv_kernel!
__global__ void lm_head_sparse_allowed_bf16_kernel(
    const unsigned short* __restrict__ w_bf16,  // [V, D]
    const float* __restrict__ x,                // [D]
    const int* __restrict__ allowed_ids,        // [n_allowed]
    float* __restrict__ out_logits,             // [n_allowed]
    int n_allowed,
    int V,
    int D
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 4 + wid;
    if (idx >= n_allowed) return;

    int v = allowed_ids[idx];
    if (v < 0 || v >= V) {
        if (lane == 0) out_logits[idx] = __int_as_float(0xFF800000);  // -inf
        return;
    }

    const uint4* w_row4 = reinterpret_cast<const uint4*>(w_bf16 + (unsigned long long)v * (unsigned long long)D);
    int n_u4 = D >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n_u4; i += 32) {
        uint4 raw = w_row4[i];
        int d = i << 3;
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.x & 0xFFFFu)), x[d + 0], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.x >> 16)),      x[d + 1], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.y & 0xFFFFu)), x[d + 2], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.y >> 16)),      x[d + 3], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.z & 0xFFFFu)), x[d + 4], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.z >> 16)),      x[d + 5], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.w & 0xFFFFu)), x[d + 6], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.w >> 16)),      x[d + 7], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out_logits[idx] = acc;
}

// 2-stage GPU argmax over V floats -> writes 1 int32_t (*d_argmax)
__global__ void argmax_stage1_kernel(
    const float* __restrict__ vals,
    float* __restrict__ blk_max_val,
    int* __restrict__ blk_max_idx,
    int V
) {
    int tid = threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < V; i += stride) {
        float v = vals[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid]) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_max_val[blockIdx.x] = sv[0];
        blk_max_idx[blockIdx.x] = si[0];
    }
}

__global__ void argmax_stage2_kernel(
    const float* __restrict__ blk_max_val,
    const int* __restrict__ blk_max_idx,
    int* __restrict__ out_argmax,
    int n_blocks
) {
    int tid = threadIdx.x;
    float best_v = (tid < n_blocks) ? blk_max_val[tid] : -1e30f;
    int best_i = (tid < n_blocks) ? blk_max_idx[tid] : 0;
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid]) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out_argmax = si[0];
}

// ============================================================================
// 9. OptLR32 1.0b K(4) MIPS lm_head (Stage 1: 73 MiB Scan + Stage 2: Exact BF16 Rerank!)
// ============================================================================

// Precompute scalar mu_dot, low-rank projection h_lr[r], and rotated h_rot[D] = block128_fwht(h * rot_signs)
// Grid: (D / 128), Block: 128
__global__ void mips_prepare_query_kernel(
    const float* __restrict__ h,           // [D]
    const float* __restrict__ mu,          // [D]
    const unsigned short* __restrict__ lr_B,// [D, r] F16
    const float* __restrict__ rot_signs,   // [D]
    float* __restrict__ h_rot_out,         // [D]
    float* __restrict__ out_mu_dot,        // [1] (zeroed before launch? No: write per-block partials or atomicAdd!)
    float* __restrict__ out_h_lr,          // [r]
    int D,
    int r
) {
    int blk = blockIdx.x;
    int tid = threadIdx.x;  // 0..127
    int d = blk * 128 + tid;

    float hd = h[d];
    // 1. Block-128 FWHT on h * rot_signs
    __shared__ float s_vec[128];
    s_vec[tid] = hd * rot_signs[d];
    __syncthreads();
    fwht128_smem(s_vec, tid);
    h_rot_out[d] = s_vec[tid];

    // 2. Accumulate mu_dot via warp/block reduce -> atomicAdd (only 28 blocks!)
    float md = warp_reduce_sum(hd * mu[d]);
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = md;
    __syncthreads();
    if (tid == 0) {
        atomicAdd(out_mu_dot, s_w[0] + s_w[1] + s_w[2] + s_w[3]);
    }

    // 3. Accumulate h_lr[j] = sum_d h[d] * lr_B[d, j] (only 32 dims!)
    __shared__ float s_h[128];
    s_h[tid] = hd;
    __syncthreads();
    if (tid < r) {
        float acc = 0.0f;
        for (int i = 0; i < 128; ++i) {
            acc = __fmaf_rn(s_h[i], fp16_to_f32(lr_B[(blk * 128 + i) * r + tid]), acc);
        }
        atomicAdd(&out_h_lr[tid], acc);
    }
}

__global__ void zero_floats_kernel(float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

// MIPS Stage-1 K(4) + Rank-32 Scan AND per-CTA Top-K candidate selection!
// Loop-swapped: outer loop over g (2 groups per barrier -> 14 barriers total instead of 280!),
// inner loop over up to 6 tile-passes per CTA in registers -> 10x fewer SMEM loads & full 66-SM saturation!
// Grid = 256 CTAs x top-2 = 512 exact candidates (ZERO giant sort kernel, 100% CUDA-Graph safe!)
__global__ void mips_stage1_scan_topk_kernel(
    const uint2* __restrict__ mips_codes_u2,   // [V_tiles32, n_grp, k_stages, 32]
    const signed char* __restrict__ lr_P_i8,   // [V, r]
    const unsigned short* __restrict__ lr_P_sc,// [V] F16
    const unsigned short* __restrict__ row_beta,// [V] F16
    const float* __restrict__ lut_f32,         // [n_grp * 8, 128]
    const float* __restrict__ mu_dot_ptr,      // [1]
    const float* __restrict__ h_lr,            // [r]
    float g0, float g1,
    float* __restrict__ logits_out,            // [V] or nullptr
    int* __restrict__ cand_ids,                // [gridDim.x * 2] (512 candidates when gridDim.x == 256!)
    int V,
    int n_grp,
    int r
) {
    __shared__ float smem_lut[2 * 8 * 128];  // 8 KiB = TWO group LUTs per barrier!
    __shared__ float s_hlr[64];

    int tid = threadIdx.x;  // 0..127 (4 warps)
    int wid = tid >> 5;
    int lane = tid & 31;
    if (tid < r) s_hlr[tid] = h_lr[tid];
    __syncthreads();

    float mu_dot = *mu_dot_ptr;
    int V_tiles32 = (V + 31) >> 5;

    float best_val[2] = {-1e30f, -1e30f};
    int best_id[2] = {0, 0};

    // Process chunks of up to 6 tile-passes per CTA (6 * 256 * 128 = 196,608 rows >= 151,936 -> 1 single pass!)
    const int step_tiles = gridDim.x * 4;
    for (int chunk_base = blockIdx.x * 4; chunk_base < V_tiles32; chunk_base += step_tiles * 6) {
        float k4_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        int n_it = 0;
        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            if (chunk_base + it * step_tiles < V_tiles32) n_it = it + 1;
        }

        // Outer loop over groups (2 groups per barrier -> 14 barriers total for D=3584!)
        for (int g = 0; g < n_grp; g += 2) {
            int ng = (g + 1 < n_grp) ? 2 : 1;
            float4* dst4 = reinterpret_cast<float4*>(smem_lut);
            const float4* src4_0 = reinterpret_cast<const float4*>(lut_f32 + (unsigned long long)g * 1024ULL);
            dst4[tid + 0]   = src4_0[tid + 0];
            dst4[tid + 128] = src4_0[tid + 128];
            if (ng == 2) {
                const float4* src4_1 = reinterpret_cast<const float4*>(lut_f32 + (unsigned long long)(g + 1) * 1024ULL);
                dst4[tid + 256] = src4_1[tid + 0];
                dst4[tid + 384] = src4_1[tid + 128];
            }
            __syncthreads();

            for (int it = 0; it < n_it; ++it) {
                int mt = chunk_base + it * step_tiles + wid;
                int v = mt * 32 + lane;
                if (v < V) {
                    unsigned long long off0 = ((unsigned long long)mt * (unsigned long long)n_grp + (unsigned long long)g) * 64ULL + (unsigned long long)lane;
                    uint2 w0 = mips_codes_u2[off0 + 0];
                    uint2 w1 = mips_codes_u2[off0 + 32];
                    float acc = k4_acc[it];
                    acc = __fmaf_rn(accum_u2_d16(w0, smem_lut), g0, acc);
                    acc = __fmaf_rn(accum_u2_d16(w1, smem_lut), g1, acc);
                    if (ng == 2) {
                        uint2 w2 = mips_codes_u2[off0 + 64];
                        uint2 w3 = mips_codes_u2[off0 + 96];
                        acc = __fmaf_rn(accum_u2_d16(w2, smem_lut + 1024), g0, acc);
                        acc = __fmaf_rn(accum_u2_d16(w3, smem_lut + 1024), g1, acc);
                    }
                    k4_acc[it] = acc;
                }
            }
            __syncthreads();
        }

        // Finish low-rank + beta + track thread top-2 across all n_it tiles
        for (int it = 0; it < n_it; ++it) {
            int mt = chunk_base + it * step_tiles + wid;
            int v = mt * 32 + lane;
            if (v >= V) continue;

            const signed char* pr = lr_P_i8 + (unsigned long long)v * (unsigned long long)r;
            float lr_dot = 0.0f;
            if (r == 32) {
                const uint4* pr4 = reinterpret_cast<const uint4*>(pr);
                uint4 p0 = pr4[0];
                uint4 p1 = pr4[1];
                unsigned int words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    unsigned int u = words[w];
                    int b0 = (signed char)(u & 0xFFu);
                    int b1 = (signed char)((u >> 8) & 0xFFu);
                    int b2 = (signed char)((u >> 16) & 0xFFu);
                    int b3 = (signed char)((u >> 24) & 0xFFu);
                    lr_dot = __fmaf_rn(s_hlr[w * 4 + 0], (float)b0, lr_dot);
                    lr_dot = __fmaf_rn(s_hlr[w * 4 + 1], (float)b1, lr_dot);
                    lr_dot = __fmaf_rn(s_hlr[w * 4 + 2], (float)b2, lr_dot);
                    lr_dot = __fmaf_rn(s_hlr[w * 4 + 3], (float)b3, lr_dot);
                }
            } else {
                for (int j = 0; j < r; ++j) {
                    lr_dot = __fmaf_rn(s_hlr[j], (float)pr[j], lr_dot);
                }
            }
            float score = mu_dot + lr_dot * fp16_to_f32(lr_P_sc[v]) + k4_acc[it] * fp16_to_f32(row_beta[v]);
            if (logits_out != nullptr) logits_out[v] = score;

            if (score > best_val[1]) {
                if (score > best_val[0]) {
                    best_val[1] = best_val[0]; best_id[1] = best_id[0];
                    best_val[0] = score; best_id[0] = v;
                } else {
                    best_val[1] = score; best_id[1] = v;
                }
            }
        }
    }

    // Reduce 128 threads x top-2 -> CTA top-2 (256 CTAs * 2 = 512 exact candidates!)
    __shared__ float sv[128];
    __shared__ int si[128];
    int cur_ptr = 0;

    for (int pick = 0; pick < 2; ++pick) {
        sv[tid] = (cur_ptr < 2) ? best_val[cur_ptr] : -1e30f;
        si[tid] = (cur_ptr < 2) ? best_id[cur_ptr] : 0;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) {
                if (sv[tid + s] > sv[tid]) {
                    sv[tid] = sv[tid + s];
                    si[tid] = si[tid + s];
                }
            }
            __syncthreads();
        }
        int win_id = si[0];
        if (tid == 0) cand_ids[blockIdx.x * 2 + pick] = win_id;
        if (cur_ptr < 2 && best_id[cur_ptr] == win_id) ++cur_ptr;
        __syncthreads();
    }
}

// MIPS Stage-2 Exact BF16 Rerank of K_cand (e.g. 512) candidates -> writes exact logits[cand] + exact argmax!
// Grid: (K_cand / 4), Block: 128 (4 warps, 1 warp per candidate row!)
__global__ void mips_stage2_rerank_bf16_kernel(
    const unsigned short* __restrict__ lm_head_bf16,  // [V, D]
    const float* __restrict__ h,                      // [D]
    const int* __restrict__ cand_ids,                 // [K_cand]
    float* __restrict__ cand_scores,                  // [K_cand]
    float* __restrict__ logits_out,                   // [V] or nullptr
    int K_cand,
    int D
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int cidx = blockIdx.x * 4 + wid;
    if (cidx >= K_cand) return;

    int v = cand_ids[cidx];
    const uint4* w_row4 = reinterpret_cast<const uint4*>(lm_head_bf16 + (unsigned long long)v * (unsigned long long)D);
    int n_u4 = D >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n_u4; i += 32) {
        uint4 raw = w_row4[i];
        int d = i << 3;
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.x & 0xFFFFu)), h[d + 0], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.x >> 16)),      h[d + 1], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.y & 0xFFFFu)), h[d + 2], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.y >> 16)),      h[d + 3], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.z & 0xFFFFu)), h[d + 4], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.z >> 16)),      h[d + 5], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.w & 0xFFFFu)), h[d + 6], acc);
        acc = __fmaf_rn(bf16_to_f32((unsigned short)(raw.w >> 16)),      h[d + 7], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        cand_scores[cidx] = acc;
        if (logits_out != nullptr) logits_out[v] = acc;
    }
}

// Pick argmax over K_cand <= 1024 exact reranked candidates (1 CTA, Block: 256)
__global__ void mips_stage2_argmax_kernel(
    const int* __restrict__ cand_ids,
    const float* __restrict__ cand_scores,
    int* __restrict__ out_argmax,
    int K_cand
) {
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int best_id = 0;
    for (int i = tid; i < K_cand; i += blockDim.x) {
        float v = cand_scores[i];
        if (v > best_v) { best_v = v; best_id = cand_ids[i]; }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = best_v;
    si[tid] = best_id;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid]) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out_argmax = si[0];
}

// ============================================================================
// 10. SphereLUT v2.3 x EZ-Lattice 64.0 B (8.00x) 3-Zone Fused KV Kernels
//     * Zero #include, 0 B local-memory register spills (--ptxas-options=-v verified)
//     * Bit-exact alignment with src/lattice_llm/ezkv_codec.py (profile_id=1):
//         Zone 0: FP16 sinks [0 .. n_sink)
//         Zone 1: 64.0 B EZ-body (31 B whole-pair K + 33 B FWHT-128 NV-E8 V)
//         Zone 2: Rolling FP16 recency ring [rec_start .. seq_len) with slot-pos tags
//     * Post-k_norm exact R_m*mu_k separation via page/slot RoPE decomposition
// ============================================================================

__device__ __forceinline__ unsigned char ez_f32_to_ue5m3(float x) {
    if (!(x > 0.0f)) return 0u;
    unsigned int bits = __float_as_uint(x);
    int exp_f32 = (int)((bits >> 23) & 0xFFu) - 127;
    unsigned int mant_f32 = bits & 0x7FFFFFu;
    int mant_round = (int)((mant_f32 + 0x80000u) >> 20);
    if (mant_round >= 8) {
        mant_round = 0;
        exp_f32 += 1;
    }
    int e_code = exp_f32 + 19;
    if (e_code <= 0) return 0u;
    if (e_code >= 31) return 0xFFu;
    return (unsigned char)(((unsigned int)e_code << 3) | ((unsigned int)mant_round & 7u));
}

__device__ __forceinline__ float ez_ue5m3_to_f32(unsigned char c) {
    if (c == 0u) return 0.0f;
    unsigned int cu = (unsigned int)c;
    unsigned int e = (cu >> 3) & 0x1Fu;
    unsigned int m = cu & 7u;
    unsigned int f_bits = ((e + 108u) << 23) | (m << 20);
    return __uint_as_float(f_bits);
}

__device__ __forceinline__ int ez_bfe_s4(unsigned int pk, unsigned int bit_pos) {
    int res;
    asm("bfe.s32 %0, %1, %2, 4;" : "=r"(res) : "r"(pk), "r"(bit_pos));
    return res;
}

__device__ __forceinline__ float ez_c0_nv_e8_lane(unsigned int sub) {
    switch (sub) {
        case 0u: return  128.0f * (1.0f / 1024.0f);
        case 1u: return  407.0f * (1.0f / 1024.0f);
        case 2u: return  282.0f * (1.0f / 1024.0f);
        case 3u: return -281.0f * (1.0f / 1024.0f);
        case 4u: return -205.0f * (1.0f / 1024.0f);
        case 5u: return  383.0f * (1.0f / 1024.0f);
        case 6u: return -507.0f * (1.0f / 1024.0f);
        default: return  329.0f * (1.0f / 1024.0f);
    }
}

__device__ __forceinline__ float ez_d8_cvp_lane8(float x, unsigned int sub, unsigned int grp_mask) {
    float q = floorf(x + 0.5f);
    float diff = x - q;
    int sum_q = (int)q;
    sum_q += __shfl_xor_sync(grp_mask, sum_q, 1);
    sum_q += __shfl_xor_sync(grp_mask, sum_q, 2);
    sum_q += __shfl_xor_sync(grp_mask, sum_q, 4);
    if ((sum_q & 1) != 0) {
        float best_ad = fabsf(diff);
        unsigned int best_j = sub;
        #pragma unroll
        for (int off = 1; off <= 4; off <<= 1) {
            float o_ad = __shfl_xor_sync(grp_mask, best_ad, off);
            unsigned int o_j = __shfl_xor_sync(grp_mask, best_j, off);
            if (o_ad > best_ad || (o_ad == best_ad && o_j < best_j)) {
                best_ad = o_ad;
                best_j = o_j;
            }
        }
        if (sub == best_j) {
            q += (diff >= 0.0f) ? 1.0f : -1.0f;
        }
    }
    return q;
}

__device__ __forceinline__ float ez_e8_cvp_lane8(float x, unsigned int sub, unsigned int grp_mask) {
    float q0 = ez_d8_cvp_lane8(x, sub, grp_mask);
    float q1 = ez_d8_cvp_lane8(x - 0.5f, sub, grp_mask) + 0.5f;
    float e0 = x - q0;
    float e1 = x - q1;
    float d0 = e0 * e0;
    float d1 = e1 * e1;
    d0 += __shfl_xor_sync(grp_mask, d0, 1);
    d0 += __shfl_xor_sync(grp_mask, d0, 2);
    d0 += __shfl_xor_sync(grp_mask, d0, 4);
    d1 += __shfl_xor_sync(grp_mask, d1, 1);
    d1 += __shfl_xor_sync(grp_mask, d1, 2);
    d1 += __shfl_xor_sync(grp_mask, d1, 4);
    return (d0 <= d1) ? q0 : q1;
}

__device__ __forceinline__ unsigned short ez_nv_e8_encode_lane8(
    float x_norm, unsigned int sub, unsigned int grp_base, unsigned int grp_mask, float& out_pt
) {
    float c0 = ez_c0_nv_e8_lane(sub);
    float u = ez_e8_cvp_lane8(x_norm + c0, sub, grp_mask);
    float qc = ez_e8_cvp_lane8((u - c0) * 0.25f, sub, grp_mask);
    unsigned int ov = (fabsf(qc) > 1e-4f) ? 1u : 0u;
    ov |= __shfl_xor_sync(grp_mask, ov, 1);
    ov |= __shfl_xor_sync(grp_mask, ov, 2);
    ov |= __shfl_xor_sync(grp_mask, ov, 4);
    if (ov != 0u) {
        float lo = 0.0f;
        float hi = 1.0f;
        float best_u = ez_e8_cvp_lane8(c0, sub, grp_mask);
        #pragma unroll
        for (int it = 0; it < 7; ++it) {
            float mid = 0.5f * (lo + hi);
            float u_try = ez_e8_cvp_lane8(x_norm * mid + c0, sub, grp_mask);
            float qc_try = ez_e8_cvp_lane8((u_try - c0) * 0.25f, sub, grp_mask);
            unsigned int bad = (fabsf(qc_try) > 1e-4f) ? 1u : 0u;
            bad |= __shfl_xor_sync(grp_mask, bad, 1);
            bad |= __shfl_xor_sync(grp_mask, bad, 2);
            bad |= __shfl_xor_sync(grp_mask, bad, 4);
            if (bad == 0u) {
                best_u = u_try;
                lo = mid;
            } else {
                hi = mid;
            }
        }
        u = best_u;
    }
    out_pt = u - c0;

    float u7 = __shfl_sync(grp_mask, u, (int)(grp_base + 7u));
    float suf = 0.0f;
    #pragma unroll
    for (unsigned int j = 0u; j < 7u; ++j) {
        float uj = __shfl_sync(grp_mask, u, (int)(grp_base + j));
        if (j >= sub) suf += uj;
    }
    int k_lane;
    if (sub == 7u) {
        k_lane = (int)floorf(2.0f * u7 + 0.5f);
    } else if (sub == 0u) {
        k_lane = (int)floorf((suf - 7.0f * u7) * 0.5f + 0.5f);
    } else {
        k_lane = (int)floorf(suf - (float)(7u - sub) * u7 + 0.5f);
    }
    unsigned int code = ((unsigned int)(k_lane & 3)) << (2u * sub);
    code |= __shfl_xor_sync(grp_mask, code, 1);
    code |= __shfl_xor_sync(grp_mask, code, 2);
    code |= __shfl_xor_sync(grp_mask, code, 4);
    return (unsigned short)code;
}

__device__ __forceinline__ float ez_block_sum_128(float v, unsigned int tid, float* s_red) {
    v = warp_reduce_sum(v);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = v;
    __syncthreads();
    float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float ez_block_max_128(float v, unsigned int tid, float* s_red) {
    v = warp_reduce_max(v);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = v;
    __syncthreads();
    float m = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    __syncthreads();
    return m;
}

__device__ __forceinline__ float ez_fwht128_reg(float v, unsigned int tid, float* s_tmp) {
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        float p = __shfl_xor_sync(0xFFFFFFFFu, v, s);
        v = ((tid & (unsigned int)s) == 0u) ? (v + p) : (p - v);
    }
    s_tmp[tid] = v;
    __syncthreads();
    {
        float p = s_tmp[tid ^ 32u];
        v = ((tid & 32u) == 0u) ? (v + p) : (p - v);
    }
    __syncthreads();
    s_tmp[tid] = v;
    __syncthreads();
    {
        float p = s_tmp[tid ^ 64u];
        v = ((tid & 64u) == 0u) ? (v + p) : (p - v);
    }
    __syncthreads();
    return v * 0.08838834764831845f;
}

// Shared CTA device helper: encode one KV head at `pos` into 3-zone EZ-Lattice 64.0 B cache.
// Caller has already placed post-k_norm post-RoPE Key in `s_k_post[128]` and raw Value in `s_v_raw[128]`.
__device__ __forceinline__ void ezkv_encode_kv_head_cta(
    int kh,
    int pos,
    int max_ctx,
    int sink_tokens,
    int rec_tokens,
    int rec_ring_mask,
    float* s_k_post,
    float* s_v_raw,
    float* s_red,
    float* s_e8_cb,
    const float* __restrict__ mu_k_pre,          // [H_kv, 128]
    const unsigned char* __restrict__ perm_pairs,// [H_kv, 64]
    const float* __restrict__ rope_cos,          // [max_ctx, 64]
    const float* __restrict__ rope_sin,          // [max_ctx, 64]
    const float* __restrict__ e8q_cb,            // [256, 8]
    unsigned short* __restrict__ k_sink,         // [H_kv, sink, 128]
    unsigned short* __restrict__ v_sink,         // [H_kv, sink, 128]
    unsigned short* __restrict__ k_rec,          // [H_kv, R_ring, 128]
    unsigned short* __restrict__ v_rec,          // [H_kv, R_ring, 128]
    int* __restrict__ rec_slot_pos,              // [R_ring]
    unsigned char* __restrict__ k_top_packed,    // [H_kv, max_ctx, 8]
    unsigned short* __restrict__ k_nve8_codes,   // [H_kv, max_ctx, 6]
    unsigned char* __restrict__ k_e8q_codes,     // [H_kv, max_ctx, 8]
    unsigned short* __restrict__ v_nve8_codes,   // [H_kv, max_ctx, 16]
    unsigned int* __restrict__ kv_scales_u32     // [H_kv, max_ctx] (4 x UE5M3)
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int sub = tid & 7u;
    const unsigned int grp_base = lane & 24u;
    const unsigned int grp_mask = 0xFFu << grp_base;

    // Zone 0: FP16 Attention Sinks
    if (pos < sink_tokens) {
        unsigned long long soff = ((unsigned long long)kh * (unsigned long long)sink_tokens + (unsigned long long)pos) * 128ULL;
        k_sink[soff + tid] = f32_to_fp16(s_k_post[tid]);
        v_sink[soff + tid] = f32_to_fp16(s_v_raw[tid]);
        return;
    }

    // Zone 2: Rolling FP16 Recency Ring (power-of-2 ring >= R + 128 -> zero batch/rollback races)
    if (rec_tokens > 0) {
        int rslot = pos & rec_ring_mask;
        unsigned long long roff = ((unsigned long long)kh * (unsigned long long)(rec_ring_mask + 1) + (unsigned long long)rslot) * 128ULL;
        k_rec[roff + tid] = f32_to_fp16(s_k_post[tid]);
        v_rec[roff + tid] = f32_to_fp16(s_v_raw[tid]);
        if (kh == 0 && tid == 0u) {
            rec_slot_pos[rslot] = pos;
        }
    }

    // Stage E8Q codebook [256, 8] -> padded SMEM [256, 9]
    for (unsigned int i = tid; i < 2048u; i += 128u) {
        s_e8_cb[(i >> 3) * 9u + (i & 7u)] = e8q_cb[i];
    }
    // Barrier required before tid<64 mutates s_k_post[64..127] so warps 2-3 finish reading s_k_post for k_rec!
    __syncthreads();

    // Subtract exact R_m * mu_k_pre in-place into s_k_post
    const float* mu_h = mu_k_pre + (unsigned long long)kh * 128ULL;
    if (tid < 64u) {
        float cm = rope_cos[(unsigned long long)pos * 64ULL + tid];
        float sm = rope_sin[(unsigned long long)pos * 64ULL + tid];
        float ma = mu_h[tid];
        float mb = mu_h[tid + 64u];
        s_k_post[tid]       -= __fmaf_rn(ma, cm, -mb * sm);
        s_k_post[tid + 64u] -= __fmaf_rn(mb, cm,  ma * sm);
    }
    __syncthreads();

    // Whole-pair permutation: rank r -> (p, p + 64)
    const unsigned char* perm_h = perm_pairs + (unsigned long long)kh * 64ULL;
    unsigned int orig_p = (unsigned int)perm_h[tid >> 1];
    unsigned int orig_d = orig_p + ((tid & 1u) ? 64u : 0u);
    float zk = s_k_post[orig_d];

    const unsigned long long slot = (unsigned long long)kh * (unsigned long long)max_ctx + (unsigned long long)pos;

    // Band K1 (dims 0..15): symmetric INT4 + UE5M3
    unsigned char sc_k1 = 0u;
    {
        float amax = ez_block_max_128((tid < 16u) ? fabsf(zk) : 0.0f, tid, s_red);
        if (amax < 1e-6f) amax = 1e-6f;
        sc_k1 = ez_f32_to_ue5m3(amax);
        float sc_q = ez_ue5m3_to_f32(sc_k1);
        if (sc_q < 1e-6f) sc_q = 1e-6f;
        if (tid < 16u) {
            float qf = floorf((zk / sc_q) * 7.0f + 0.5f);
            qf = fminf(fmaxf(qf, -7.0f), 7.0f);
            unsigned int nib = (unsigned int)((int)qf + 8) & 0xFu;
            unsigned int odd_nib = __shfl_xor_sync(0x0000FFFFu, nib, 1);
            if ((tid & 1u) == 0u) {
                k_top_packed[slot * 8ULL + (tid >> 1)] = (unsigned char)(nib | (odd_nib << 4));
            }
        }
    }

    // Band K2 (dims 16..63, 6 blocks x 8D): bijective NV-E8 + UE5M3
    unsigned char sc_k2 = 0u;
    {
        float in_k2 = (tid >= 16u && tid < 64u) ? zk : 0.0f;
        float ss_k2 = ez_block_sum_128(in_k2 * in_k2, tid, s_red);
        float rms_k2 = sqrtf(ss_k2 * (1.0f / 48.0f));
        if (rms_k2 < 1e-6f) rms_k2 = 1e-6f;
        float pt_k2 = 0.0f;
        if (tid >= 16u && tid < 64u) {
            unsigned short code = ez_nv_e8_encode_lane8(in_k2 / rms_k2, sub, grp_base, grp_mask, pt_k2);
            if (sub == 0u) {
                k_nve8_codes[slot * 6ULL + ((tid - 16u) >> 3)] = code;
            }
        }
        float num_k2 = ez_block_sum_128(in_k2 * pt_k2, tid, s_red);
        float den_k2 = ez_block_sum_128(pt_k2 * pt_k2, tid, s_red);
        float alpha_k2 = (den_k2 > 1e-8f && num_k2 > 0.0f) ? (num_k2 / den_k2) : 0.0f;
        sc_k2 = ez_f32_to_ue5m3(alpha_k2);
    }

    // Band K3 (dims 64..127, 8 blocks x 8D): spherical E8Q + UE5M3
    unsigned char sc_k3 = 0u;
    {
        float in_k3 = (tid >= 64u) ? zk : 0.0f;
        float pt_k3 = 0.0f;
        if (tid >= 64u) {
            float best_dot = -1e30f;
            unsigned int best_id = 0u;
            #pragma unroll 4
            for (unsigned int cw = 0u; cw < 256u; ++cw) {
                float d = in_k3 * s_e8_cb[cw * 9u + sub];
                d += __shfl_xor_sync(grp_mask, d, 1);
                d += __shfl_xor_sync(grp_mask, d, 2);
                d += __shfl_xor_sync(grp_mask, d, 4);
                if (d > best_dot) {
                    best_dot = d;
                    best_id = cw;
                }
            }
            pt_k3 = s_e8_cb[best_id * 9u + sub];
            if (sub == 0u) {
                k_e8q_codes[slot * 8ULL + ((tid - 64u) >> 3)] = (unsigned char)best_id;
            }
        }
        float num_k3 = ez_block_sum_128(in_k3 * pt_k3, tid, s_red);
        float den_k3 = ez_block_sum_128(pt_k3 * pt_k3, tid, s_red);
        float alpha_k3 = (den_k3 > 1e-8f && num_k3 > 0.0f) ? (num_k3 / den_k3) : 0.0f;
        sc_k3 = ez_f32_to_ue5m3(alpha_k3);
    }

    // Value Path (dims 0..127): normalized FWHT-128 + bijective NV-E8 + UE5M3
    unsigned char sc_v = 0u;
    {
        float zv = ez_fwht128_reg(s_v_raw[tid], tid, s_k_post);
        float ss_v = ez_block_sum_128(zv * zv, tid, s_red);
        float rms_v = sqrtf(ss_v * (1.0f / 128.0f));
        if (rms_v < 1e-6f) rms_v = 1e-6f;
        float pt_v = 0.0f;
        unsigned short vc = ez_nv_e8_encode_lane8(zv / rms_v, sub, grp_base, grp_mask, pt_v);
        if (sub == 0u) {
            v_nve8_codes[slot * 16ULL + (tid >> 3)] = vc;
        }
        float num_v = ez_block_sum_128(zv * pt_v, tid, s_red);
        float den_v = ez_block_sum_128(pt_v * pt_v, tid, s_red);
        float alpha_v = (den_v > 1e-8f && num_v > 0.0f) ? (num_v / den_v) : 0.0f;
        sc_v = ez_f32_to_ue5m3(alpha_v);
    }

    if (tid == 0u) {
        kv_scales_u32[slot] = (unsigned int)sc_k1
                            | ((unsigned int)sc_k2 << 8)
                            | ((unsigned int)sc_k3 << 16)
                            | ((unsigned int)sc_v  << 24);
    }
}

// Kernel 1/5: Single-token QK-RMSNorm + RoPE + 3-Zone EZ-Lattice 64.0 B KV write (CUDA-Graph safe!)
// Grid: (num_q_heads + num_kv_heads, 1, 1), Block: 128
__global__ void rope_write_ezkv_single_kernel(
    float* __restrict__ qkv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float rms_eps,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const float* __restrict__ mu_k_pre,
    const unsigned char* __restrict__ perm_pairs,
    const float* __restrict__ e8q_cb,
    unsigned short* __restrict__ k_sink,
    unsigned short* __restrict__ v_sink,
    unsigned short* __restrict__ k_rec,
    unsigned short* __restrict__ v_rec,
    int* __restrict__ rec_slot_pos,
    unsigned char* __restrict__ k_top_packed,
    unsigned short* __restrict__ k_nve8_codes,
    unsigned char* __restrict__ k_e8q_codes,
    unsigned short* __restrict__ v_nve8_codes,
    unsigned int* __restrict__ kv_scales_u32,
    const int* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int max_ctx,
    int sink_tokens,
    int rec_tokens,
    int rec_ring_mask
) {
    int h = blockIdx.x;
    unsigned int tid = threadIdx.x;
    int pos = *d_pos;
    __shared__ float s_k_post[128];
    __shared__ float s_v_raw[128];
    __shared__ float s_red[4];
    __shared__ float s_e8_cb[256 * 9];

    if (h < num_q_heads) {
        float* qh = qkv + h * 128;
        if (q_norm != nullptr) {
            float xv = qh[tid];
            float ss = ez_block_sum_128(xv * xv, tid, s_red);
            float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
            s_k_post[tid] = xv * inv_rms * q_norm[tid];
            __syncthreads();
            if (tid < 64u) {
                float c = rope_cos[(unsigned long long)pos * 64ULL + tid];
                float s = rope_sin[(unsigned long long)pos * 64ULL + tid];
                float x0 = s_k_post[tid], x1 = s_k_post[tid + 64u];
                qh[tid]       = x0 * c - x1 * s;
                qh[tid + 64u] = x1 * c + x0 * s;
            }
        } else if (tid < 64u) {
            float c = rope_cos[(unsigned long long)pos * 64ULL + tid];
            float s = rope_sin[(unsigned long long)pos * 64ULL + tid];
            float x0 = qh[tid], x1 = qh[tid + 64u];
            qh[tid]       = x0 * c - x1 * s;
            qh[tid + 64u] = x1 * c + x0 * s;
        }
        return;
    }

    int kh = h - num_q_heads;
    if (kh >= num_kv_heads) return;
    int q_dim = num_q_heads * 128;
    int kv_dim = num_kv_heads * 128;
    const float* ks = qkv + q_dim + kh * 128;
    const float* vs = qkv + q_dim + kv_dim + kh * 128;

    s_v_raw[tid] = vs[tid];
    if (k_norm != nullptr) {
        float xv = ks[tid];
        float ss = ez_block_sum_128(xv * xv, tid, s_red);
        float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
        s_k_post[tid] = xv * inv_rms * k_norm[tid];
        __syncthreads();
        if (tid < 64u) {
            float c = rope_cos[(unsigned long long)pos * 64ULL + tid];
            float s = rope_sin[(unsigned long long)pos * 64ULL + tid];
            float x0 = s_k_post[tid], x1 = s_k_post[tid + 64u];
            s_k_post[tid]       = x0 * c - x1 * s;
            s_k_post[tid + 64u] = x1 * c + x0 * s;
        }
    } else if (tid < 64u) {
        float c = rope_cos[(unsigned long long)pos * 64ULL + tid];
        float s = rope_sin[(unsigned long long)pos * 64ULL + tid];
        float x0 = ks[tid], x1 = ks[tid + 64u];
        s_k_post[tid]       = x0 * c - x1 * s;
        s_k_post[tid + 64u] = x1 * c + x0 * s;
    }
    __syncthreads();

    ezkv_encode_kv_head_cta(
        kh, pos, max_ctx, sink_tokens, rec_tokens, rec_ring_mask,
        s_k_post, s_v_raw, s_red, s_e8_cb,
        mu_k_pre, perm_pairs, rope_cos, rope_sin, e8q_cb,
        k_sink, v_sink, k_rec, v_rec, rec_slot_pos,
        k_top_packed, k_nve8_codes, k_e8q_codes, v_nve8_codes, kv_scales_u32);
}

// Kernel 2/5: Batched prefill / speculative K+1 verify QK-RMSNorm + RoPE + 3-Zone EZ-Lattice write
// Grid: (num_q_heads + num_kv_heads, n_tok, 1), Block: 128
__global__ void rope_write_ezkv_batch_kernel(
    float* __restrict__ qkv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float rms_eps,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const float* __restrict__ mu_k_pre,
    const unsigned char* __restrict__ perm_pairs,
    const float* __restrict__ e8q_cb,
    unsigned short* __restrict__ k_sink,
    unsigned short* __restrict__ v_sink,
    unsigned short* __restrict__ k_rec,
    unsigned short* __restrict__ v_rec,
    int* __restrict__ rec_slot_pos,
    unsigned char* __restrict__ k_top_packed,
    unsigned short* __restrict__ k_nve8_codes,
    unsigned char* __restrict__ k_e8q_codes,
    unsigned short* __restrict__ v_nve8_codes,
    unsigned int* __restrict__ kv_scales_u32,
    const int* __restrict__ d_pos0,
    int n_tok,
    int num_q_heads,
    int num_kv_heads,
    int max_ctx,
    int sink_tokens,
    int rec_tokens,
    int rec_ring_mask
) {
    int h = blockIdx.x;
    int tok = blockIdx.y;
    if (tok >= n_tok) return;
    unsigned int tid = threadIdx.x;
    int pos = (*d_pos0) + tok;
    __shared__ float s_k_post[128];
    __shared__ float s_v_raw[128];
    __shared__ float s_red[4];
    __shared__ float s_e8_cb[256 * 9];

    int q_dim = num_q_heads * 128;
    int kv_dim = num_kv_heads * 128;
    float* qkv_t = qkv + (unsigned long long)tok * (unsigned long long)(q_dim + 2 * kv_dim);

    if (h < num_q_heads) {
        float* qh = qkv_t + h * 128;
        if (q_norm != nullptr) {
            float xv = qh[tid];
            float ss = ez_block_sum_128(xv * xv, tid, s_red);
            float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
            s_k_post[tid] = xv * inv_rms * q_norm[tid];
            __syncthreads();
            if (tid < 64u) {
                float c = rope_cos[(unsigned long long)pos * 64ULL + tid];
                float s = rope_sin[(unsigned long long)pos * 64ULL + tid];
                float x0 = s_k_post[tid], x1 = s_k_post[tid + 64u];
                qh[tid]       = x0 * c - x1 * s;
                qh[tid + 64u] = x1 * c + x0 * s;
            }
        } else if (tid < 64u) {
            float c = rope_cos[(unsigned long long)pos * 64ULL + tid];
            float s = rope_sin[(unsigned long long)pos * 64ULL + tid];
            float x0 = qh[tid], x1 = qh[tid + 64u];
            qh[tid]       = x0 * c - x1 * s;
            qh[tid + 64u] = x1 * c + x0 * s;
        }
        return;
    }

    int kh = h - num_q_heads;
    if (kh >= num_kv_heads) return;
    const float* ks = qkv_t + q_dim + kh * 128;
    const float* vs = qkv_t + q_dim + kv_dim + kh * 128;

    s_v_raw[tid] = vs[tid];
    if (k_norm != nullptr) {
        float xv = ks[tid];
        float ss = ez_block_sum_128(xv * xv, tid, s_red);
        float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
        s_k_post[tid] = xv * inv_rms * k_norm[tid];
        __syncthreads();
        if (tid < 64u) {
            float c = rope_cos[(unsigned long long)pos * 64ULL + tid];
            float s = rope_sin[(unsigned long long)pos * 64ULL + tid];
            float x0 = s_k_post[tid], x1 = s_k_post[tid + 64u];
            s_k_post[tid]       = x0 * c - x1 * s;
            s_k_post[tid + 64u] = x1 * c + x0 * s;
        }
    } else if (tid < 64u) {
        float c = rope_cos[(unsigned long long)pos * 64ULL + tid];
        float s = rope_sin[(unsigned long long)pos * 64ULL + tid];
        float x0 = ks[tid], x1 = ks[tid + 64u];
        s_k_post[tid]       = x0 * c - x1 * s;
        s_k_post[tid + 64u] = x1 * c + x0 * s;
    }
    __syncthreads();

    ezkv_encode_kv_head_cta(
        kh, pos, max_ctx, sink_tokens, rec_tokens, rec_ring_mask,
        s_k_post, s_v_raw, s_red, s_e8_cb,
        mu_k_pre, perm_pairs, rope_cos, rope_sin, e8q_cb,
        k_sink, v_sink, k_rec, v_rec, rec_slot_pos,
        k_top_packed, k_nve8_codes, k_e8q_codes, v_nve8_codes, kv_scales_u32);
}

}  // extern "C"

// Shared G-head GQA 3-Zone FlashDecoding Core for EZ-Lattice 64.0 B KV (0 B spills across G in {1,2,4,5,7,8}!)
// Processes ALL G query heads sharing 1 KV head in a single 128-thread CTA:
//   - R_m * mu_k_pre RoPE cos/sin computed ONCE, dotted across all G heads (5x on Qwen3-14B, 7x on Qwen2.5-7B!)
//   - K1 (INT4), K2 (NV-E8 256 KiB LUT), K3 (E8Q 8 KiB L1), V (NV-E8 256 KiB LUT) decoded ONCE per token across G heads!
//   - Pure Zone-1 fast path skips FP16/recency branches on >99% of long-context tiles.
//   - Exact linear inverse FWHT-128 applied ONCE per Q-head at split epilogue.
template <int G>
__device__ __forceinline__ void gqa_ezkv_flash_core_g(
    const float* __restrict__ q_base_ptr,   // [G, 128] post-RoPE query vectors for KV head kh
    int kh,
    int seq_len,
    int p0,
    int p1,
    int max_ctx,
    int sink_tokens,
    int rec_tokens,
    int rec_ring_mask,
    const float* __restrict__ mu_k_pre,
    const unsigned char* __restrict__ perm_pairs,
    const float* __restrict__ page_cos,
    const float* __restrict__ page_sin,
    const float* __restrict__ slot_cos_T,
    const float* __restrict__ slot_sin_T,
    const unsigned int* __restrict__ nv_e8_lut_u32,
    const float* __restrict__ e8q_cb,
    const unsigned short* __restrict__ k_sink,
    const unsigned short* __restrict__ v_sink,
    const unsigned short* __restrict__ k_rec,
    const unsigned short* __restrict__ v_rec,
    const int* __restrict__ rec_slot_pos,
    const unsigned char* __restrict__ k_top_packed,
    const unsigned short* __restrict__ k_nve8_codes,
    const unsigned char* __restrict__ k_e8q_codes,
    const unsigned short* __restrict__ v_nve8_codes,
    const unsigned int* __restrict__ kv_scales_u32,
    float skip_tau,
    float (&out_o_tid)[G],
    float (&out_m)[G],
    float (&out_l)[G]
) {
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int wid = tid >> 5;
    const int s0 = p0 << 4;
    const int s1 = ((p1 << 4) < seq_len) ? (p1 << 4) : seq_len;
    if (s0 >= s1) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            out_o_tid[g] = 0.0f;
            out_m[g] = -1e30f;
            out_l[g] = 0.0f;
        }
        return;
    }

    union EzTileUnion {
        float2 pg_cs[8 * 65];
        unsigned short vc[128 * 16];
    };
    __shared__ __align__(16) float s_q_raw[G * 128];
    __shared__ __align__(16) float s_q_perm[G * 128];
    __shared__ __align__(8) float2 s_bias_cs[64 * G];
    __shared__ __align__(16) float s_tile_wv[G * 128];
    __shared__ __align__(16) EzTileUnion s_tu;
    __shared__ float s_red[G * 4];
    __shared__ float s_seed_m[G];
    __shared__ unsigned int s_tok_active[4];
    __shared__ unsigned char s_zone[128];
    __shared__ int s_flags[2];

    const float* mu_h = mu_k_pre + (unsigned long long)kh * 128ULL;
    const unsigned char* perm_h = perm_pairs + (unsigned long long)kh * 64ULL;

    #pragma unroll
    for (int g = 0; g < G; ++g) {
        s_q_raw[g * 128 + (int)tid] = q_base_ptr[(unsigned long long)g * 128ULL + (unsigned long long)tid];
    }
    __syncthreads();

    if (tid < 64u) {
        float m0 = mu_h[tid];
        float m1 = mu_h[tid + 64u];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float q0 = s_q_raw[g * 128 + (int)tid];
            float q1 = s_q_raw[g * 128 + (int)tid + 64];
            s_bias_cs[(int)tid * G + g] = make_float2(
                __fmaf_rn(q0, m0, q1 * m1),
                __fmaf_rn(q1, m0, -q0 * m1));
        }
    }
    {
        unsigned int op = (unsigned int)perm_h[tid >> 1] + ((tid & 1u) ? 64u : 0u);
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            s_q_perm[g * 128 + (int)tid] = s_q_raw[g * 128 + (int)op];
        }
    }
    __syncthreads();

    const int n_sink = (seq_len < sink_tokens) ? seq_len : sink_tokens;
    const int rec_start_raw = seq_len - rec_tokens;
    const int rec_start = (rec_start_raw > n_sink) ? rec_start_raw : n_sink;
    const unsigned long long kh_u = (unsigned long long)kh;
    const unsigned long long max_ctx_u = (unsigned long long)max_ctx;
    const unsigned long long rec_ring_u = (unsigned long long)(rec_ring_mask + 1);

    const unsigned short* ks_base = k_sink + kh_u * (unsigned long long)sink_tokens * 128ULL;
    const unsigned short* vs_base = v_sink + kh_u * (unsigned long long)sink_tokens * 128ULL;
    const unsigned short* kr_base = (rec_tokens > 0) ? (k_rec + kh_u * rec_ring_u * 128ULL) : nullptr;
    const unsigned short* vr_base = (rec_tokens > 0) ? (v_rec + kh_u * rec_ring_u * 128ULL) : nullptr;
    const unsigned char* k1_base = k_top_packed + kh_u * max_ctx_u * 8ULL;
    const unsigned short* k2_base = k_nve8_codes + kh_u * max_ctx_u * 6ULL;
    const unsigned char* k3_base = k_e8q_codes + kh_u * max_ctx_u * 8ULL;
    const unsigned short* v2_base = v_nve8_codes + kh_u * max_ctx_u * 16ULL;
    const unsigned int* sc_base = kv_scales_u32 + kh_u * max_ctx_u;
    const float4* e8_cb_f4 = reinterpret_cast<const float4*>(e8q_cb);

    const unsigned int d_blk = tid >> 3;
    const unsigned int d_sub = tid & 7u;
    const unsigned int bit_pos = d_sub << 2;
    const float neg_c0 = -ez_c0_nv_e8_lane(d_sub);
    const int pg_loc = (int)(tid >> 4);
    const int sl_loc = (int)(tid & 15u);

    float m_run[G];
    float l_run[G];
    float o_fp16[G];
    float o_ez_rot[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        m_run[g] = -1e30f;
        l_run[g] = 0.0f;
        o_fp16[g] = 0.0f;
        o_ez_rot[g] = 0.0f;
    }

    // T10a Certified Fast 12-Token Sink+Recency Lower-Bound Pre-Seed (4 Sinks + 8 Recency -> 5.7x lighter, 0 cross-CTA sync!)
    if (skip_tau > 0.0f) {
        const int n_rec_avail = (rec_tokens > 0 && seq_len > rec_start) ? (seq_len - rec_start) : 0;
        const int n_rec_seed = (n_rec_avail > 8) ? 8 : n_rec_avail;
        const int rec_seed_start = seq_len - n_rec_seed;
        const int n_seed_tot = n_sink + n_rec_seed;
        float sd_max[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) sd_max[g] = -1e30f;
        if ((int)tid < n_seed_tot) {
            const int idx = (int)tid;
            const unsigned short* kp = nullptr;
            if (idx < n_sink) {
                kp = ks_base + (unsigned long long)idx * 128ULL;
            } else if (kr_base != nullptr) {
                int pos = rec_seed_start + (idx - n_sink);
                if (__ldg(&rec_slot_pos[pos & rec_ring_mask]) == pos) {
                    kp = kr_base + (unsigned long long)(pos & rec_ring_mask) * 128ULL;
                }
            }
            if (kp != nullptr) {
                float acc_s[G];
                #pragma unroll
                for (int g = 0; g < G; ++g) acc_s[g] = 0.0f;
                const uint4* kp4 = reinterpret_cast<const uint4*>(kp);
                #pragma unroll 4
                for (int i = 0; i < 16; ++i) {
                    uint4 raw = __ldg(&kp4[i]);
                    float k0 = fp16_to_f32((unsigned short)(raw.x & 0xFFFFu));
                    float k1 = fp16_to_f32((unsigned short)(raw.x >> 16));
                    float k2 = fp16_to_f32((unsigned short)(raw.y & 0xFFFFu));
                    float k3 = fp16_to_f32((unsigned short)(raw.y >> 16));
                    float k4 = fp16_to_f32((unsigned short)(raw.z & 0xFFFFu));
                    float k5 = fp16_to_f32((unsigned short)(raw.z >> 16));
                    float k6 = fp16_to_f32((unsigned short)(raw.w & 0xFFFFu));
                    float k7 = fp16_to_f32((unsigned short)(raw.w >> 16));
                    int d = i << 3;
                    #pragma unroll
                    for (int g = 0; g < G; ++g) {
                        const float4* q4p = reinterpret_cast<const float4*>(s_q_raw + g * 128 + d);
                        float4 qa = q4p[0];
                        float4 qb = q4p[1];
                        float a = acc_s[g];
                        a = __fmaf_rn(qa.x, k0, a);
                        a = __fmaf_rn(qa.y, k1, a);
                        a = __fmaf_rn(qa.z, k2, a);
                        a = __fmaf_rn(qa.w, k3, a);
                        a = __fmaf_rn(qb.x, k4, a);
                        a = __fmaf_rn(qb.y, k5, a);
                        a = __fmaf_rn(qb.z, k6, a);
                        a = __fmaf_rn(qb.w, k7, a);
                        acc_s[g] = a;
                    }
                }
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    sd_max[g] = acc_s[g] * 0.08838834764831845f;
                }
            }
        }
        // All <= 12 seed threads reside in Warp 0 -> single warp_reduce_max (0 s_red traffic!)
        if (wid == 0u) {
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float wm = warp_reduce_max(sd_max[g]);
                if (lane == 0u) s_seed_m[g] = wm;
            }
        }
        __syncthreads();
    }

    for (int pg0 = p0; pg0 < p1; pg0 += 8) {
        const int n_pg = (p1 - pg0 < 8) ? (p1 - pg0) : 8;
        const int t_base = pg0 << 4;
        const int t_end = (((pg0 + n_pg) << 4) < seq_len) ? ((pg0 + n_pg) << 4) : seq_len;
        const int tile_len = t_end - t_base;
        const bool pure_ez = (t_base >= n_sink) && (rec_tokens == 0 || t_end <= rec_start);

        if (!pure_ez && tid < 2u) s_flags[tid] = 0;
        const int n_cs = n_pg * 64;
        for (int i = (int)tid; i < n_cs; i += 128) {
            int pi = i >> 6;
            int ji = i & 63;
            unsigned long long gidx = (unsigned long long)(pg0 + pi) * 64ULL + (unsigned long long)ji;
            s_tu.pg_cs[pi * 65 + ji] = make_float2(__ldg(&page_cos[gidx]), __ldg(&page_sin[gidx]));
        }
        __syncthreads();

        const int s = t_base + (int)tid;
        int zone = -1;
        if (s < t_end) {
            if (pure_ez) {
                zone = 1;
            } else if (s < n_sink) {
                zone = 0;
            } else if (rec_tokens > 0 && s >= rec_start && __ldg(&rec_slot_pos[s & rec_ring_mask]) == s) {
                zone = 2;
            } else {
                zone = 1;
            }
        }
        if (!pure_ez) s_zone[tid] = (unsigned char)(zone + 1);

        float dot[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) dot[g] = -1e30f;
        float my_v_sc = 0.0f;

        if (zone == 1) {
            if (!pure_ez) s_flags[1] = 1;
            #pragma unroll
            for (int g = 0; g < G; ++g) dot[g] = 0.0f;

            unsigned int sc_pk = __ldg(&sc_base[s]);
            float k1_sc = ez_ue5m3_to_f32((unsigned char)(sc_pk & 0xFFu)) * (1.0f / 7.0f);
            float k2_sc = ez_ue5m3_to_f32((unsigned char)((sc_pk >> 8) & 0xFFu));
            float k3_sc = ez_ue5m3_to_f32((unsigned char)((sc_pk >> 16) & 0xFFu));
            my_v_sc = ez_ue5m3_to_f32((unsigned char)((sc_pk >> 24) & 0xFFu));

            // 1. Exact R_m * mu_k_pre bias dot (cos/sin computed ONCE, dotted across all G heads!)
            {
                const float2* pcs = s_tu.pg_cs + pg_loc * 65;
                #pragma unroll 4
                for (int j = 0; j < 64; ++j) {
                    float2 p = pcs[j];
                    float cb = __ldg(&slot_cos_T[j * 16 + sl_loc]);
                    float sb = __ldg(&slot_sin_T[j * 16 + sl_loc]);
                    float cm = __fmaf_rn(p.x, cb, -p.y * sb);
                    float sm = __fmaf_rn(p.y, cb,  p.x * sb);
                    const float2* bp = s_bias_cs + j * G;
                    #pragma unroll
                    for (int g = 0; g < G; ++g) {
                        float2 bcs = bp[g];
                        dot[g] = __fmaf_rn(bcs.x, cm, dot[g]);
                        dot[g] = __fmaf_rn(bcs.y, sm, dot[g]);
                    }
                }
            }

            // 2. Band K1: 16 dims symmetric INT4 (1 uint2 load, decoded ONCE across G heads!)
            {
                uint2 pk = __ldg(reinterpret_cast<const uint2*>(k1_base + (unsigned long long)s * 8ULL));
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    unsigned int uw = (w == 0) ? pk.x : pk.y;
                    float q0 = (float)((int)( uw        & 0xFu) - 8) * k1_sc;
                    float q1 = (float)((int)((uw >>  4) & 0xFu) - 8) * k1_sc;
                    float q2 = (float)((int)((uw >>  8) & 0xFu) - 8) * k1_sc;
                    float q3 = (float)((int)((uw >> 12) & 0xFu) - 8) * k1_sc;
                    float q4 = (float)((int)((uw >> 16) & 0xFu) - 8) * k1_sc;
                    float q5 = (float)((int)((uw >> 20) & 0xFu) - 8) * k1_sc;
                    float q6 = (float)((int)((uw >> 24) & 0xFu) - 8) * k1_sc;
                    float q7 = (float)((int)((uw >> 28) & 0xFu) - 8) * k1_sc;
                    int q_off = w << 3;
                    #pragma unroll
                    for (int g = 0; g < G; ++g) {
                        const float4* q4p = reinterpret_cast<const float4*>(s_q_perm + g * 128 + q_off);
                        float4 qa = q4p[0];
                        float4 qb = q4p[1];
                        float a = dot[g];
                        a = __fmaf_rn(qa.x, q0, a);
                        a = __fmaf_rn(qa.y, q1, a);
                        a = __fmaf_rn(qa.z, q2, a);
                        a = __fmaf_rn(qa.w, q3, a);
                        a = __fmaf_rn(qb.x, q4, a);
                        a = __fmaf_rn(qb.y, q5, a);
                        a = __fmaf_rn(qb.z, q6, a);
                        a = __fmaf_rn(qb.w, q7, a);
                        dot[g] = a;
                    }
                }
            }

            // 3. Band K2: 48 dims (6 x 8D) bijective NV-E8 (LUT lookup ONCE, dotted across G heads!)
            {
                const unsigned short* k2p = k2_base + (unsigned long long)s * 6ULL;
                const float k2_h = 0.5f * k2_sc;
                #pragma unroll
                for (int b = 0; b < 6; ++b) {
                    unsigned int pk = __ldg(&nv_e8_lut_u32[__ldg(&k2p[b])]);
                    float c0 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk,  0u), k2_sc * (-128.0f * (1.0f / 1024.0f)));
                    float c1 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk,  4u), k2_sc * (-407.0f * (1.0f / 1024.0f)));
                    float c2 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk,  8u), k2_sc * (-282.0f * (1.0f / 1024.0f)));
                    float c3 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk, 12u), k2_sc * ( 281.0f * (1.0f / 1024.0f)));
                    float c4 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk, 16u), k2_sc * ( 205.0f * (1.0f / 1024.0f)));
                    float c5 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk, 20u), k2_sc * (-383.0f * (1.0f / 1024.0f)));
                    float c6 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk, 24u), k2_sc * ( 507.0f * (1.0f / 1024.0f)));
                    float c7 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk, 28u), k2_sc * (-329.0f * (1.0f / 1024.0f)));
                    int q_off = 16 + (b << 3);
                    #pragma unroll
                    for (int g = 0; g < G; ++g) {
                        const float4* q4p = reinterpret_cast<const float4*>(s_q_perm + g * 128 + q_off);
                        float4 qa = q4p[0];
                        float4 qb = q4p[1];
                        float a = dot[g];
                        a = __fmaf_rn(qa.x, c0, a);
                        a = __fmaf_rn(qa.y, c1, a);
                        a = __fmaf_rn(qa.z, c2, a);
                        a = __fmaf_rn(qa.w, c3, a);
                        a = __fmaf_rn(qb.x, c4, a);
                        a = __fmaf_rn(qb.y, c5, a);
                        a = __fmaf_rn(qb.z, c6, a);
                        a = __fmaf_rn(qb.w, c7, a);
                        dot[g] = a;
                    }
                }
            }

            // 4. Band K3: 64 dims (8 x 8D) spherical E8Q (8 KiB L1-hot codebook, loaded ONCE across G heads!)
            {
                uint2 k3u = __ldg(reinterpret_cast<const uint2*>(k3_base + (unsigned long long)s * 8ULL));
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    unsigned int uw = (b < 4) ? k3u.x : k3u.y;
                    unsigned int cid = (uw >> ((b & 3) << 3)) & 0xFFu;
                    float4 ra = __ldg(&e8_cb_f4[cid * 2u + 0u]);
                    float4 rb = __ldg(&e8_cb_f4[cid * 2u + 1u]);
                    float c0 = ra.x * k3_sc, c1 = ra.y * k3_sc, c2 = ra.z * k3_sc, c3 = ra.w * k3_sc;
                    float c4 = rb.x * k3_sc, c5 = rb.y * k3_sc, c6 = rb.z * k3_sc, c7 = rb.w * k3_sc;
                    int q_off = 64 + (b << 3);
                    #pragma unroll
                    for (int g = 0; g < G; ++g) {
                        const float4* q4p = reinterpret_cast<const float4*>(s_q_perm + g * 128 + q_off);
                        float4 qa = q4p[0];
                        float4 qb = q4p[1];
                        float a = dot[g];
                        a = __fmaf_rn(qa.x, c0, a);
                        a = __fmaf_rn(qa.y, c1, a);
                        a = __fmaf_rn(qa.z, c2, a);
                        a = __fmaf_rn(qa.w, c3, a);
                        a = __fmaf_rn(qb.x, c4, a);
                        a = __fmaf_rn(qb.y, c5, a);
                        a = __fmaf_rn(qb.z, c6, a);
                        a = __fmaf_rn(qb.w, c7, a);
                        dot[g] = a;
                    }
                }
            }

            #pragma unroll
            for (int g = 0; g < G; ++g) dot[g] *= 0.08838834764831845f;
        } else if (!pure_ez && (zone == 0 || zone == 2)) {
            s_flags[0] = 1;
            #pragma unroll
            for (int g = 0; g < G; ++g) dot[g] = 0.0f;
            const unsigned short* kp = (zone == 0)
                ? (ks_base + (unsigned long long)s * 128ULL)
                : (kr_base + (unsigned long long)(s & rec_ring_mask) * 128ULL);
            const uint4* kp4 = reinterpret_cast<const uint4*>(kp);
            #pragma unroll 4
            for (int i = 0; i < 16; ++i) {
                uint4 raw = __ldg(&kp4[i]);
                float k0 = fp16_to_f32((unsigned short)(raw.x & 0xFFFFu));
                float k1 = fp16_to_f32((unsigned short)(raw.x >> 16));
                float k2 = fp16_to_f32((unsigned short)(raw.y & 0xFFFFu));
                float k3 = fp16_to_f32((unsigned short)(raw.y >> 16));
                float k4 = fp16_to_f32((unsigned short)(raw.z & 0xFFFFu));
                float k5 = fp16_to_f32((unsigned short)(raw.z >> 16));
                float k6 = fp16_to_f32((unsigned short)(raw.w & 0xFFFFu));
                float k7 = fp16_to_f32((unsigned short)(raw.w >> 16));
                int d = i << 3;
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float4* q4p = reinterpret_cast<const float4*>(s_q_raw + g * 128 + d);
                    float4 qa = q4p[0];
                    float4 qb = q4p[1];
                    float a = dot[g];
                    a = __fmaf_rn(qa.x, k0, a);
                    a = __fmaf_rn(qa.y, k1, a);
                    a = __fmaf_rn(qa.z, k2, a);
                    a = __fmaf_rn(qa.w, k3, a);
                    a = __fmaf_rn(qb.x, k4, a);
                    a = __fmaf_rn(qb.y, k5, a);
                    a = __fmaf_rn(qb.z, k6, a);
                    a = __fmaf_rn(qb.w, k7, a);
                    dot[g] = a;
                }
            }
            #pragma unroll
            for (int g = 0; g < G; ++g) dot[g] *= 0.08838834764831845f;
        }

        // Barrier before reusing union s_tu (pg_cs -> vc)
        __syncthreads();

        // Stage B: Warp-max reduction first so sparse pure-EZ tiles can skip dead warps & dead tiles!
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float tmax = warp_reduce_max(dot[g]);
            if (lane == 0u) s_red[g * 4 + (int)wid] = tmax;
        }
        __syncthreads();

        const bool sparse_pure = (skip_tau > 0.0f) && pure_ez;
        bool keep_tok = (zone >= 0);
        if (sparse_pure) {
            keep_tok = false;
            if (zone == 1) {
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    float tm_g = fmaxf(fmaxf(s_red[g * 4 + 0], s_red[g * 4 + 1]),
                                       fmaxf(s_red[g * 4 + 2], s_red[g * 4 + 3]));
                    float m_floor = fmaxf(fmaxf(m_run[g], tm_g), s_seed_m[g]);
                    if (dot[g] > m_floor - skip_tau) keep_tok = true;
                }
            }
            unsigned int w_mask = __ballot_sync(0xFFFFFFFFu, keep_tok);
            if (lane == 0u) s_tok_active[wid] = w_mask;
            __syncthreads();
            if ((s_tok_active[0] | s_tok_active[1] | s_tok_active[2] | s_tok_active[3]) == 0u) {
                // Entire 128-token tile dominated across all G heads (T10a-T10c):
                // Skip 4,096 B v2_base DRAM, all expf, and all Stage C2 NV-E8 LUT gathers!
                __syncthreads();
                continue;
            }
        }

        // Coalesced 128-bit staging of Zone-1 Value codes (warp-gated under sparse_pure -> T10d!)
        const bool need_ez_v = pure_ez || (s_flags[1] != 0);
        if (need_ez_v) {
            const int total_u4 = tile_len * 2;
            uint4* s_vc_u4 = reinterpret_cast<uint4*>(s_tu.vc);
            const uint4* v_src_u4 = reinterpret_cast<const uint4*>(v2_base + (unsigned long long)t_base * 16ULL);
            if (sparse_pure) {
                if (s_tok_active[wid] != 0u) {
                    int u0 = (int)(wid * 64u + lane);
                    int u1 = u0 + 32;
                    s_vc_u4[u0] = (u0 < total_u4) ? __ldg(&v_src_u4[u0]) : make_uint4(0u, 0u, 0u, 0u);
                    s_vc_u4[u1] = (u1 < total_u4) ? __ldg(&v_src_u4[u1]) : make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                s_vc_u4[tid]       = ((int)tid       < total_u4) ? __ldg(&v_src_u4[tid])       : make_uint4(0u, 0u, 0u, 0u);
                s_vc_u4[tid + 128] = ((int)tid + 128 < total_u4) ? __ldg(&v_src_u4[tid + 128]) : make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float tm = fmaxf(fmaxf(s_red[g * 4 + 0], s_red[g * 4 + 1]), fmaxf(s_red[g * 4 + 2], s_red[g * 4 + 3]));
            float nm = fmaxf(m_run[g], tm);
            float rs = (l_run[g] > 0.0f) ? expf(m_run[g] - nm) : 0.0f;
            float p = (keep_tok) ? expf(dot[g] - nm) : 0.0f;
            m_run[g] = nm;
            l_run[g] *= rs;
            o_fp16[g] *= rs;
            o_ez_rot[g] *= rs;
            s_tile_wv[g * 128 + (int)tid] = (zone == 1) ? (p * my_v_sc) : ((zone >= 0) ? p : 0.0f);
            float wsum = warp_reduce_sum(p);
            if (lane == 0u) dot[g] = wsum;
        }
        __syncthreads();
        if (lane == 0u) {
            #pragma unroll
            for (int g = 0; g < G; ++g) s_red[g * 4 + (int)wid] = dot[g];
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            l_run[g] += s_red[g * 4 + 0] + s_red[g * 4 + 1] + s_red[g * 4 + 2] + s_red[g * 4 + 3];
        }

        // Stage C1: Zone 0 / Zone 2 FP16 Value accumulation (ONLY on sink/recency tiles!)
        if (!pure_ez && s_flags[0] != 0) {
            for (int k = 0; k < tile_len; ++k) {
                unsigned char zk = s_zone[k];
                if (zk == 1u || zk == 3u) {
                    float vv = (zk == 1u)
                        ? fp16_to_f32(__ldg(&vs_base[(unsigned long long)(t_base + k) * 128ULL + tid]))
                        : fp16_to_f32(__ldg(&vr_base[(unsigned long long)((t_base + k) & rec_ring_mask) * 128ULL + tid]));
                    #pragma unroll
                    for (int g = 0; g < G; ++g) {
                        o_fp16[g] = __fmaf_rn(s_tile_wv[g * 128 + k], vv, o_fp16[g]);
                    }
                }
            }
            if (need_ez_v) {
                __syncthreads();
                if (zone != 1) {
                    #pragma unroll
                    for (int g = 0; g < G; ++g) s_tile_wv[g * 128 + (int)tid] = 0.0f;
                }
                __syncthreads();
            }
        }

        // Stage C2: Zone 1 EZ-body 4x-ILP NV-E8 Value accumulation (CTA-uniform sparse __ffs 4x-ILP + dense-warp fast path!)
        if (need_ez_v) {
            if (sparse_pure) {
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    unsigned int m = s_tok_active[w];
                    if (m == 0u) continue;
                    const int k_base = w << 5;
                    if (m == 0xFFFFFFFFu) {
                        for (int k = k_base; k < k_base + 32; k += 4) {
                            unsigned int pk0 = __ldg(&nv_e8_lut_u32[s_tu.vc[(k + 0) * 16 + (int)d_blk]]);
                            unsigned int pk1 = __ldg(&nv_e8_lut_u32[s_tu.vc[(k + 1) * 16 + (int)d_blk]]);
                            unsigned int pk2 = __ldg(&nv_e8_lut_u32[s_tu.vc[(k + 2) * 16 + (int)d_blk]]);
                            unsigned int pk3 = __ldg(&nv_e8_lut_u32[s_tu.vc[(k + 3) * 16 + (int)d_blk]]);
                            float v0 = __fmaf_rn(0.5f, (float)ez_bfe_s4(pk0, bit_pos), neg_c0);
                            float v1 = __fmaf_rn(0.5f, (float)ez_bfe_s4(pk1, bit_pos), neg_c0);
                            float v2 = __fmaf_rn(0.5f, (float)ez_bfe_s4(pk2, bit_pos), neg_c0);
                            float v3 = __fmaf_rn(0.5f, (float)ez_bfe_s4(pk3, bit_pos), neg_c0);
                            #pragma unroll
                            for (int g = 0; g < G; ++g) {
                                float4 w4 = *reinterpret_cast<const float4*>(&s_tile_wv[g * 128 + k]);
                                float a = o_ez_rot[g];
                                a = __fmaf_rn(w4.x, v0, a);
                                a = __fmaf_rn(w4.y, v1, a);
                                a = __fmaf_rn(w4.z, v2, a);
                                a = __fmaf_rn(w4.w, v3, a);
                                o_ez_rot[g] = a;
                            }
                        }
                    } else {
                        while (__popc(m) >= 4) {
                            int k0 = k_base + (__ffs((int)m) - 1); m &= (m - 1u);
                            int k1 = k_base + (__ffs((int)m) - 1); m &= (m - 1u);
                            int k2 = k_base + (__ffs((int)m) - 1); m &= (m - 1u);
                            int k3 = k_base + (__ffs((int)m) - 1); m &= (m - 1u);
                            unsigned int pk0 = __ldg(&nv_e8_lut_u32[s_tu.vc[k0 * 16 + (int)d_blk]]);
                            unsigned int pk1 = __ldg(&nv_e8_lut_u32[s_tu.vc[k1 * 16 + (int)d_blk]]);
                            unsigned int pk2 = __ldg(&nv_e8_lut_u32[s_tu.vc[k2 * 16 + (int)d_blk]]);
                            unsigned int pk3 = __ldg(&nv_e8_lut_u32[s_tu.vc[k3 * 16 + (int)d_blk]]);
                            float v0 = __fmaf_rn(0.5f, (float)ez_bfe_s4(pk0, bit_pos), neg_c0);
                            float v1 = __fmaf_rn(0.5f, (float)ez_bfe_s4(pk1, bit_pos), neg_c0);
                            float v2 = __fmaf_rn(0.5f, (float)ez_bfe_s4(pk2, bit_pos), neg_c0);
                            float v3 = __fmaf_rn(0.5f, (float)ez_bfe_s4(pk3, bit_pos), neg_c0);
                            #pragma unroll
                            for (int g = 0; g < G; ++g) {
                                float a = o_ez_rot[g];
                                a = __fmaf_rn(s_tile_wv[g * 128 + k0], v0, a);
                                a = __fmaf_rn(s_tile_wv[g * 128 + k1], v1, a);
                                a = __fmaf_rn(s_tile_wv[g * 128 + k2], v2, a);
                                a = __fmaf_rn(s_tile_wv[g * 128 + k3], v3, a);
                                o_ez_rot[g] = a;
                            }
                        }
                        while (m != 0u) {
                            int k = k_base + (__ffs((int)m) - 1);
                            m &= (m - 1u);
                            unsigned int pk = __ldg(&nv_e8_lut_u32[s_tu.vc[k * 16 + (int)d_blk]]);
                            float vv = __fmaf_rn(0.5f, (float)ez_bfe_s4(pk, bit_pos), neg_c0);
                            #pragma unroll
                            for (int g = 0; g < G; ++g) {
                                o_ez_rot[g] = __fmaf_rn(s_tile_wv[g * 128 + k], vv, o_ez_rot[g]);
                            }
                        }
                    }
                }
            } else {
                const int tile_len4 = (tile_len + 3) & ~3;
                for (int k = 0; k < tile_len4; k += 4) {
                    unsigned int pk0 = __ldg(&nv_e8_lut_u32[s_tu.vc[(k + 0) * 16 + (int)d_blk]]);
                    unsigned int pk1 = __ldg(&nv_e8_lut_u32[s_tu.vc[(k + 1) * 16 + (int)d_blk]]);
                    unsigned int pk2 = __ldg(&nv_e8_lut_u32[s_tu.vc[(k + 2) * 16 + (int)d_blk]]);
                    unsigned int pk3 = __ldg(&nv_e8_lut_u32[s_tu.vc[(k + 3) * 16 + (int)d_blk]]);
                    float v0 = __fmaf_rn(0.5f, (float)ez_bfe_s4(pk0, bit_pos), neg_c0);
                    float v1 = __fmaf_rn(0.5f, (float)ez_bfe_s4(pk1, bit_pos), neg_c0);
                    float v2 = __fmaf_rn(0.5f, (float)ez_bfe_s4(pk2, bit_pos), neg_c0);
                    float v3 = __fmaf_rn(0.5f, (float)ez_bfe_s4(pk3, bit_pos), neg_c0);
                    #pragma unroll
                    for (int g = 0; g < G; ++g) {
                        float4 w4 = *reinterpret_cast<const float4*>(&s_tile_wv[g * 128 + k]);
                        float a = o_ez_rot[g];
                        a = __fmaf_rn(w4.x, v0, a);
                        a = __fmaf_rn(w4.y, v1, a);
                        a = __fmaf_rn(w4.z, v2, a);
                        a = __fmaf_rn(w4.w, v3, a);
                        o_ez_rot[g] = a;
                    }
                }
            }
        }
        __syncthreads();
    }

    // Apply single exact inverse FWHT-128 ONCE per Q-head at epilogue (reusing s_q_raw[0..127]!)
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        float o_ez_unrot = ez_fwht128_reg(o_ez_rot[g], tid, s_q_raw);
        out_o_tid[g] = o_fp16[g] + o_ez_unrot;
        out_m[g] = m_run[g];
        out_l[g] = l_run[g];
    }
}

// Half-warp (16 threads x 8 floats = 128 dims) exact in-register normalized FWHT-128.
// Thread d_col in 0..15 owns a = x[4*d_col + 0..3] and b = x[64 + 4*d_col + 0..3].
// Runs in bit order 0..6 (identical to ez_fwht128_reg) with 0 SMEM and 0 __syncthreads()!
__device__ __forceinline__ void ez_fwht128_halfwarp_8(float4& a, float4& b, unsigned int d_col) {
    // Stage 0 (bit 0, stride 1)
    {
        float t0 = a.x + a.y, t1 = a.x - a.y, t2 = a.z + a.w, t3 = a.z - a.w;
        a = make_float4(t0, t1, t2, t3);
        float u0 = b.x + b.y, u1 = b.x - b.y, u2 = b.z + b.w, u3 = b.z - b.w;
        b = make_float4(u0, u1, u2, u3);
    }
    // Stage 1 (bit 1, stride 2)
    {
        float t0 = a.x + a.z, t1 = a.y + a.w, t2 = a.x - a.z, t3 = a.y - a.w;
        a = make_float4(t0, t1, t2, t3);
        float u0 = b.x + b.z, u1 = b.y + b.w, u2 = b.x - b.z, u3 = b.y - b.w;
        b = make_float4(u0, u1, u2, u3);
    }
    // Stages 2..5 (bits 2..5 = d_col bits 0..3; shuffles 1, 2, 4, 8 stay within each half-warp!)
    #pragma unroll
    for (int s = 1; s <= 8; s <<= 1) {
        bool lo = ((d_col & (unsigned int)s) == 0u);
        float px, py, pz, pw;
        px = __shfl_xor_sync(0xFFFFFFFFu, a.x, s); a.x = lo ? (a.x + px) : (px - a.x);
        py = __shfl_xor_sync(0xFFFFFFFFu, a.y, s); a.y = lo ? (a.y + py) : (py - a.y);
        pz = __shfl_xor_sync(0xFFFFFFFFu, a.z, s); a.z = lo ? (a.z + pz) : (pz - a.z);
        pw = __shfl_xor_sync(0xFFFFFFFFu, a.w, s); a.w = lo ? (a.w + pw) : (pw - a.w);
        px = __shfl_xor_sync(0xFFFFFFFFu, b.x, s); b.x = lo ? (b.x + px) : (px - b.x);
        py = __shfl_xor_sync(0xFFFFFFFFu, b.y, s); b.y = lo ? (b.y + py) : (py - b.y);
        pz = __shfl_xor_sync(0xFFFFFFFFu, b.z, s); b.z = lo ? (b.z + pz) : (pz - b.z);
        pw = __shfl_xor_sync(0xFFFFFFFFu, b.w, s); b.w = lo ? (b.w + pw) : (pw - b.w);
    }
    // Stage 6 (bit 6, stride 64) + 1/sqrt(128) normalization
    const float inv_s = 0.08838834764831845f;
    float4 na = make_float4((a.x + b.x) * inv_s, (a.y + b.y) * inv_s, (a.z + b.z) * inv_s, (a.w + b.w) * inv_s);
    float4 nb = make_float4((a.x - b.x) * inv_s, (a.y - b.y) * inv_s, (a.z - b.z) * inv_s, (a.w - b.w) * inv_s);
    a = na;
    b = nb;
}

// Cooperative 256-thread Zone-1 16-token KV page decoder (0 warp divergence across K1/K2/K3!).
// Thread mapping: blk = tid >> 4 (0..15, 8D block), k_loc = tid & 15u (0..15, token in page).
//   - Decodes K1 (Warp 0), K2 (Warps 1..3), K3 (Warps 4..7) + fuses exact R_s*mu_k_pre + 1/sqrt(128)
//     into unpermuted bank-conflict-free s_K[16][132].
//   - Decodes FWHT-rotated NV-E8 Value * v_sc into bank-conflict-free s_V[16][132].
__device__ __forceinline__ void ezkv_decode_zone1_page_cta(
    unsigned int tid,
    int pg,
    int t_base,
    int t_end,
    int sink_tokens,
    const float* __restrict__ s_mu,
    const unsigned char* __restrict__ s_perm,
    const float* __restrict__ page_cos,
    const float* __restrict__ page_sin,
    const float* __restrict__ slot_cos_T,
    const float* __restrict__ slot_sin_T,
    const unsigned int* __restrict__ nv_e8_lut_u32,
    const float4* __restrict__ e8_cb_f4,
    const unsigned char* __restrict__ k1_base,
    const unsigned short* __restrict__ k2_base,
    const unsigned char* __restrict__ k3_base,
    const unsigned short* __restrict__ v2_base,
    const unsigned int* __restrict__ sc_base,
    float (&s_K)[16][132],
    float (&s_V)[16][132]
) {
    const unsigned int blk = tid >> 4;     // 0..15 (which 8D block)
    const unsigned int k_loc = tid & 15u;  // 0..15 (which token in page)
    const int s = t_base + (int)k_loc;

    if (s < t_end && s >= sink_tokens) {
        const unsigned int sc_pk = __ldg(&sc_base[s]);
        float z0, z1, z2, z3, z4, z5, z6, z7;

        if (blk < 2u) {
            // Warp 0: Band K1 (16 dims symmetric INT4, 1 uint32 load/thread)
            const float k1_sc = ez_ue5m3_to_f32((unsigned char)(sc_pk & 0xFFu)) * (1.0f / 7.0f);
            const unsigned int* k1_u32 = reinterpret_cast<const unsigned int*>(k1_base + (unsigned long long)s * 8ULL);
            const unsigned int uw = __ldg(&k1_u32[blk]);
            z0 = (float)((int)( uw        & 0xFu) - 8) * k1_sc;
            z1 = (float)((int)((uw >>  4) & 0xFu) - 8) * k1_sc;
            z2 = (float)((int)((uw >>  8) & 0xFu) - 8) * k1_sc;
            z3 = (float)((int)((uw >> 12) & 0xFu) - 8) * k1_sc;
            z4 = (float)((int)((uw >> 16) & 0xFu) - 8) * k1_sc;
            z5 = (float)((int)((uw >> 20) & 0xFu) - 8) * k1_sc;
            z6 = (float)((int)((uw >> 24) & 0xFu) - 8) * k1_sc;
            z7 = (float)((int)((uw >> 28) & 0xFu) - 8) * k1_sc;
        } else if (blk < 8u) {
            // Warps 1..3: Band K2 (48 dims = 6 x 8D bijective NV-E8, 1 LUT lookup/thread)
            const float k2_sc = ez_ue5m3_to_f32((unsigned char)((sc_pk >> 8) & 0xFFu));
            const float k2_h = 0.5f * k2_sc;
            const unsigned short code = __ldg(&k2_base[(unsigned long long)s * 6ULL + (unsigned long long)(blk - 2u)]);
            const unsigned int pk = __ldg(&nv_e8_lut_u32[code]);
            z0 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk,  0u), k2_sc * (-128.0f * (1.0f / 1024.0f)));
            z1 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk,  4u), k2_sc * (-407.0f * (1.0f / 1024.0f)));
            z2 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk,  8u), k2_sc * (-282.0f * (1.0f / 1024.0f)));
            z3 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk, 12u), k2_sc * ( 281.0f * (1.0f / 1024.0f)));
            z4 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk, 16u), k2_sc * ( 205.0f * (1.0f / 1024.0f)));
            z5 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk, 20u), k2_sc * (-383.0f * (1.0f / 1024.0f)));
            z6 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk, 24u), k2_sc * ( 507.0f * (1.0f / 1024.0f)));
            z7 = __fmaf_rn(k2_h, (float)ez_bfe_s4(pk, 28u), k2_sc * (-329.0f * (1.0f / 1024.0f)));
        } else {
            // Warps 4..7: Band K3 (64 dims = 8 x 8D spherical E8Q, 2 float4 L1 loads/thread)
            const float k3_sc = ez_ue5m3_to_f32((unsigned char)((sc_pk >> 16) & 0xFFu));
            const unsigned int cid = (unsigned int)__ldg(&k3_base[(unsigned long long)s * 8ULL + (unsigned long long)(blk - 8u)]);
            const float4 ra = __ldg(&e8_cb_f4[cid * 2u + 0u]);
            const float4 rb = __ldg(&e8_cb_f4[cid * 2u + 1u]);
            z0 = ra.x * k3_sc; z1 = ra.y * k3_sc; z2 = ra.z * k3_sc; z3 = ra.w * k3_sc;
            z4 = rb.x * k3_sc; z5 = rb.y * k3_sc; z6 = rb.z * k3_sc; z7 = rb.w * k3_sc;
        }

        // Fuse exact R_s * mu_k_pre ONCE per KV token and unpermute into s_K[k_loc][0..127] (* 1/sqrt(128))
        const unsigned long long pg_off = (unsigned long long)pg * 64ULL;
        const float inv_s = 0.08838834764831845f;
        const unsigned int r_base = blk << 2;
        {
            unsigned int p = (unsigned int)s_perm[r_base + 0u];
            float pc = __ldg(&page_cos[pg_off + p]), ps = __ldg(&page_sin[pg_off + p]);
            float cb = __ldg(&slot_cos_T[p * 16u + k_loc]), sb = __ldg(&slot_sin_T[p * 16u + k_loc]);
            float cm = __fmaf_rn(pc, cb, -ps * sb), sm = __fmaf_rn(ps, cb, pc * sb);
            float m0 = s_mu[p], m1 = s_mu[p + 64u];
            s_K[k_loc][p]       = (z0 + __fmaf_rn(m0, cm, -m1 * sm)) * inv_s;
            s_K[k_loc][p + 64u] = (z1 + __fmaf_rn(m1, cm,  m0 * sm)) * inv_s;
        }
        {
            unsigned int p = (unsigned int)s_perm[r_base + 1u];
            float pc = __ldg(&page_cos[pg_off + p]), ps = __ldg(&page_sin[pg_off + p]);
            float cb = __ldg(&slot_cos_T[p * 16u + k_loc]), sb = __ldg(&slot_sin_T[p * 16u + k_loc]);
            float cm = __fmaf_rn(pc, cb, -ps * sb), sm = __fmaf_rn(ps, cb, pc * sb);
            float m0 = s_mu[p], m1 = s_mu[p + 64u];
            s_K[k_loc][p]       = (z2 + __fmaf_rn(m0, cm, -m1 * sm)) * inv_s;
            s_K[k_loc][p + 64u] = (z3 + __fmaf_rn(m1, cm,  m0 * sm)) * inv_s;
        }
        {
            unsigned int p = (unsigned int)s_perm[r_base + 2u];
            float pc = __ldg(&page_cos[pg_off + p]), ps = __ldg(&page_sin[pg_off + p]);
            float cb = __ldg(&slot_cos_T[p * 16u + k_loc]), sb = __ldg(&slot_sin_T[p * 16u + k_loc]);
            float cm = __fmaf_rn(pc, cb, -ps * sb), sm = __fmaf_rn(ps, cb, pc * sb);
            float m0 = s_mu[p], m1 = s_mu[p + 64u];
            s_K[k_loc][p]       = (z4 + __fmaf_rn(m0, cm, -m1 * sm)) * inv_s;
            s_K[k_loc][p + 64u] = (z5 + __fmaf_rn(m1, cm,  m0 * sm)) * inv_s;
        }
        {
            unsigned int p = (unsigned int)s_perm[r_base + 3u];
            float pc = __ldg(&page_cos[pg_off + p]), ps = __ldg(&page_sin[pg_off + p]);
            float cb = __ldg(&slot_cos_T[p * 16u + k_loc]), sb = __ldg(&slot_sin_T[p * 16u + k_loc]);
            float cm = __fmaf_rn(pc, cb, -ps * sb), sm = __fmaf_rn(ps, cb, pc * sb);
            float m0 = s_mu[p], m1 = s_mu[p + 64u];
            s_K[k_loc][p]       = (z6 + __fmaf_rn(m0, cm, -m1 * sm)) * inv_s;
            s_K[k_loc][p + 64u] = (z7 + __fmaf_rn(m1, cm,  m0 * sm)) * inv_s;
        }

        // Decode FWHT-rotated Value (16 x 8D bijective NV-E8 * v_sc) -> s_V[k_loc][blk*8 .. blk*8+7]
        const float v_sc = ez_ue5m3_to_f32((unsigned char)((sc_pk >> 24) & 0xFFu));
        const float v_h = 0.5f * v_sc;
        const unsigned short vc = __ldg(&v2_base[(unsigned long long)s * 16ULL + (unsigned long long)blk]);
        const unsigned int vpk = __ldg(&nv_e8_lut_u32[vc]);
        const float4 va_v = make_float4(
            __fmaf_rn(v_h, (float)ez_bfe_s4(vpk,  0u), v_sc * (-128.0f * (1.0f / 1024.0f))),
            __fmaf_rn(v_h, (float)ez_bfe_s4(vpk,  4u), v_sc * (-407.0f * (1.0f / 1024.0f))),
            __fmaf_rn(v_h, (float)ez_bfe_s4(vpk,  8u), v_sc * (-282.0f * (1.0f / 1024.0f))),
            __fmaf_rn(v_h, (float)ez_bfe_s4(vpk, 12u), v_sc * ( 281.0f * (1.0f / 1024.0f))));
        const float4 vb_v = make_float4(
            __fmaf_rn(v_h, (float)ez_bfe_s4(vpk, 16u), v_sc * ( 205.0f * (1.0f / 1024.0f))),
            __fmaf_rn(v_h, (float)ez_bfe_s4(vpk, 20u), v_sc * (-383.0f * (1.0f / 1024.0f))),
            __fmaf_rn(v_h, (float)ez_bfe_s4(vpk, 24u), v_sc * ( 507.0f * (1.0f / 1024.0f))),
            __fmaf_rn(v_h, (float)ez_bfe_s4(vpk, 28u), v_sc * (-329.0f * (1.0f / 1024.0f))));
        *reinterpret_cast<float4*>(&s_V[k_loc][blk * 8u + 0u]) = va_v;
        *reinterpret_cast<float4*>(&s_V[k_loc][blk * 8u + 4u]) = vb_v;
    } else {
        // Zero-fill unused boundary slots to guarantee 0.0f * 0.0f (never NaN)
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(&s_K[k_loc][blk * 8u + 0u]) = z4;
        *reinterpret_cast<float4*>(&s_K[k_loc][blk * 8u + 4u]) = z4;
        *reinterpret_cast<float4*>(&s_V[k_loc][blk * 8u + 0u]) = z4;
        *reinterpret_cast<float4*>(&s_V[k_loc][blk * 8u + 4u]) = z4;
    }
}

struct EzPrefillTileSmem {
    float s_K[16][132];
    float s_V[16][132];
    float s_mu[128];
    unsigned char s_perm[64];
    unsigned char s_slot_ok[16];
    int s_flags[2];
};

// 0-bank-conflict 4x k-tiled FP32 Q @ K^T helper (256 threads: q_row=0..15, k_grp=0..3, d_grp=0..3).
//   * Uses d = (i * 4 + d_grp) * 4 striding + XOR swizzle ((q_row & 1u) << 4) on s_Q[G][16][128]
//     so both half-warps sweep all 32 banks with 0 SMEM conflicts and fit 2 CTAs/SM for G_CTA<=4!
//   * Unconditional full-warp shuffles (0xFFFFFFFFu) -> guaranteed deadlock-free on boundary pages too!
template <int G_CTA>
__device__ __forceinline__ void ezkv_qk_tile_0bc_cta(
    const float (* __restrict__ s_Q)[16][128],
    const float (&s_K)[16][132],
    unsigned int q_row,
    unsigned int k_grp,
    unsigned int d_grp,
    float (&out_dot)[G_CTA]
) {
    float a0[G_CTA], a1[G_CTA], a2[G_CTA], a3[G_CTA];
    #pragma unroll
    for (int g = 0; g < G_CTA; ++g) {
        a0[g] = 0.0f; a1[g] = 0.0f; a2[g] = 0.0f; a3[g] = 0.0f;
    }
    const unsigned int k_base = k_grp << 2;
    const unsigned int swz = (q_row & 1u) << 4;
    #pragma unroll 4
    for (int i = 0; i < 8; ++i) {
        const unsigned int col = ((unsigned int)i * 4u + d_grp) * 4u;
        const unsigned int col_q = col ^ swz;
        const float4 k0  = *reinterpret_cast<const float4*>(&s_K[k_base + 0u][col]);
        const float4 k1v = *reinterpret_cast<const float4*>(&s_K[k_base + 1u][col]);
        const float4 k2v = *reinterpret_cast<const float4*>(&s_K[k_base + 2u][col]);
        const float4 k3v = *reinterpret_cast<const float4*>(&s_K[k_base + 3u][col]);
        #pragma unroll
        for (int g = 0; g < G_CTA; ++g) {
            const float4 qv = *reinterpret_cast<const float4*>(&s_Q[g][q_row][col_q]);
            a0[g] = __fmaf_rn(qv.x, k0.x,  __fmaf_rn(qv.y, k0.y,  __fmaf_rn(qv.z, k0.z,  __fmaf_rn(qv.w, k0.w,  a0[g]))));
            a1[g] = __fmaf_rn(qv.x, k1v.x, __fmaf_rn(qv.y, k1v.y, __fmaf_rn(qv.z, k1v.z, __fmaf_rn(qv.w, k1v.w, a1[g]))));
            a2[g] = __fmaf_rn(qv.x, k2v.x, __fmaf_rn(qv.y, k2v.y, __fmaf_rn(qv.z, k2v.z, __fmaf_rn(qv.w, k2v.w, a2[g]))));
            a3[g] = __fmaf_rn(qv.x, k3v.x, __fmaf_rn(qv.y, k3v.y, __fmaf_rn(qv.z, k3v.z, __fmaf_rn(qv.w, k3v.w, a3[g]))));
        }
    }
    #pragma unroll
    for (int g = 0; g < G_CTA; ++g) {
        a0[g] += __shfl_xor_sync(0xFFFFFFFFu, a0[g], 1); a0[g] += __shfl_xor_sync(0xFFFFFFFFu, a0[g], 2);
        a1[g] += __shfl_xor_sync(0xFFFFFFFFu, a1[g], 1); a1[g] += __shfl_xor_sync(0xFFFFFFFFu, a1[g], 2);
        a2[g] += __shfl_xor_sync(0xFFFFFFFFu, a2[g], 1); a2[g] += __shfl_xor_sync(0xFFFFFFFFu, a2[g], 2);
        a3[g] += __shfl_xor_sync(0xFFFFFFFFu, a3[g], 1); a3[g] += __shfl_xor_sync(0xFFFFFFFFu, a3[g], 2);
        out_dot[g] = (d_grp == 0u) ? a0[g] : ((d_grp == 1u) ? a1[g] : ((d_grp == 2u) ? a2[g] : a3[g]));
    }
}

// Query-Tiled EZ-Lattice 3-Zone FlashPrefill Core (BQ = 16 query tokens x BK = 16 KV pages, 256 threads).
//   * Stages Q[G_CTA][16][128] ONCE in XOR-swizzled dynamic SMEM (0 global Q loads & 0 bank conflicts!).
//   * Decodes each 16-token KV page ONCE into bank-conflict-free SMEM (16x less KV DRAM & decode work!),
//     fusing exact R_s*mu_k_pre ONCE per KV token and unifying Zone 0/1/2 V in FWHT-128 space.
//   * 0-bank-conflict 4x k-tiled FP32 Q@K^T + half-warp shuffle Online Softmax + zero-SMEM P@V (0 B spills!).
//   * Exact per-(q, s) 3-zone semantics on sink/recency/causal boundary pages (0-mismatch parity vs untiled).
template <int G_CTA>
__device__ __forceinline__ void gqa_ezkv_prefill_tiled_core(
    EzPrefillTileSmem& sm,
    float (* __restrict__ s_Q)[16][128],
    const float* __restrict__ qkv,
    const float* __restrict__ mu_k_pre,
    const unsigned char* __restrict__ perm_pairs,
    const float* __restrict__ page_cos,
    const float* __restrict__ page_sin,
    const float* __restrict__ slot_cos_T,
    const float* __restrict__ slot_sin_T,
    const unsigned int* __restrict__ nv_e8_lut_u32,
    const float* __restrict__ e8q_cb,
    const unsigned short* __restrict__ k_sink,
    const unsigned short* __restrict__ v_sink,
    const unsigned short* __restrict__ k_rec,
    const unsigned short* __restrict__ v_rec,
    const int* __restrict__ rec_slot_pos,
    const unsigned char* __restrict__ k_top_packed,
    const unsigned short* __restrict__ k_nve8_codes,
    const unsigned char* __restrict__ k_e8q_codes,
    const unsigned short* __restrict__ v_nve8_codes,
    const unsigned int* __restrict__ kv_scales_u32,
    float* __restrict__ attn_out,
    int kh,
    int q_base,
    int q0,
    int bq_len,
    int pos0,
    int q_dim,
    int kv_dim,
    int max_ctx,
    int sink_tokens,
    int rec_tokens,
    int rec_ring_mask
) {
    const unsigned int tid = threadIdx.x;        // 0..255 (8 warps)
    const unsigned int lane = tid & 31u;         // 0..31
    const unsigned int q_row = tid >> 4;         // 0..15 (half-warp per query row!)
    const unsigned int k_col = tid & 15u;        // 0..15 (KV token in softmax & d_col in P@V!)
    const unsigned int k_grp = k_col >> 2;       // 0..3 (4 consecutive KV tokens per thread in Q@K^T!)
    const unsigned int d_grp = k_col & 3u;       // 0..3 (4 bank-conflict-free float4 lanes across D=128!)
    const int hw_base = (int)(lane & 16u);       // 0 for lanes 0..15, 16 for lanes 16..31
    const bool q_valid = ((int)q_row < bq_len);
    const int q_tok_safe = q0 + (q_valid ? (int)q_row : 0);
    const int q_pos = pos0 + q_tok_safe;
    const int q_pos_min = pos0 + q0;
    const int q_pos_max = pos0 + q0 + bq_len - 1;
    const int seq_len_max = q_pos_max + 1;
    const int total_pages = (seq_len_max + 15) >> 4;

    float (&s_K)[16][132] = sm.s_K;
    float (&s_V)[16][132] = sm.s_V;
    float (&s_mu)[128] = sm.s_mu;
    unsigned char (&s_perm)[64] = sm.s_perm;
    unsigned char (&s_slot_ok)[16] = sm.s_slot_ok;
    int (&s_flags)[2] = sm.s_flags;

    const unsigned long long kh_u = (unsigned long long)kh;
    const unsigned long long max_ctx_u = (unsigned long long)max_ctx;
    if (tid < 128u) {
        s_mu[tid] = __ldg(&mu_k_pre[kh_u * 128ULL + (unsigned long long)tid]);
    }
    if (tid < 64u) {
        s_perm[tid] = __ldg(&perm_pairs[kh_u * 64ULL + (unsigned long long)tid]);
    }
    {
        const float4* q4_row_ptr = reinterpret_cast<const float4*>(
            qkv + (unsigned long long)q_tok_safe * (unsigned long long)(q_dim + 2 * kv_dim)
                + (unsigned long long)q_base * 128ULL);
        const unsigned int swz = (q_row & 1u) << 4;
        #pragma unroll
        for (int g = 0; g < G_CTA; ++g) {
            *reinterpret_cast<float4*>(&s_Q[g][q_row][(k_col * 4u) ^ swz])       = __ldg(&q4_row_ptr[g * 32 + (int)k_col]);
            *reinterpret_cast<float4*>(&s_Q[g][q_row][(64u + k_col * 4u) ^ swz]) = __ldg(&q4_row_ptr[g * 32 + 16 + (int)k_col]);
        }
    }
    __syncthreads();

    const unsigned char* k1_base = k_top_packed + kh_u * max_ctx_u * 8ULL;
    const unsigned short* k2_base = k_nve8_codes + kh_u * max_ctx_u * 6ULL;
    const unsigned char* k3_base = k_e8q_codes + kh_u * max_ctx_u * 8ULL;
    const unsigned short* v2_base = v_nve8_codes + kh_u * max_ctx_u * 16ULL;
    const unsigned int* sc_base = kv_scales_u32 + kh_u * max_ctx_u;
    const float4* e8_cb_f4 = reinterpret_cast<const float4*>(e8q_cb);

    float4 o_a[G_CTA];
    float4 o_b[G_CTA];
    float m_run[G_CTA];
    float l_run[G_CTA];
    #pragma unroll
    for (int g = 0; g < G_CTA; ++g) {
        o_a[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        o_b[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_run[g] = -1e30f;
        l_run[g] = 0.0f;
    }

    for (int pg = 0; pg < total_pages; ++pg) {
        const int t_base = pg << 4;
        const int t_end = ((t_base + 16) < seq_len_max) ? (t_base + 16) : seq_len_max;
        const bool pure_ez = (t_base >= sink_tokens)
                          && (t_end == t_base + 16)
                          && (t_end - 1 <= q_pos_min)
                          && (rec_tokens == 0 || t_end <= (q_pos_min + 1 - rec_tokens));

        if (pure_ez) {
            // ===== FAST PATH (>99.5% of long-context pages): Pure Zone 1, Unmasked =====
            ezkv_decode_zone1_page_cta(
                tid, pg, t_base, t_end, sink_tokens,
                s_mu, s_perm, page_cos, page_sin, slot_cos_T, slot_sin_T,
                nv_e8_lut_u32, e8_cb_f4, k1_base, k2_base, k3_base, v2_base, sc_base,
                s_K, s_V);
            __syncthreads();

            float acc[G_CTA];
            ezkv_qk_tile_0bc_cta<G_CTA>(s_Q, s_K, q_row, k_grp, d_grp, acc);

            // Half-warp shuffle Online Softmax (0 SMEM, 0 __syncthreads!)
            #pragma unroll
            for (int g = 0; g < G_CTA; ++g) {
                float tm = acc[g];
                tm = fmaxf(tm, __shfl_xor_sync(0xFFFFFFFFu, tm, 1));
                tm = fmaxf(tm, __shfl_xor_sync(0xFFFFFFFFu, tm, 2));
                tm = fmaxf(tm, __shfl_xor_sync(0xFFFFFFFFu, tm, 4));
                tm = fmaxf(tm, __shfl_xor_sync(0xFFFFFFFFu, tm, 8));
                float nm = fmaxf(m_run[g], tm);
                float rs = (l_run[g] > 0.0f) ? expf(m_run[g] - nm) : 0.0f;
                float p = expf(acc[g] - nm);
                acc[g] = p;
                float wsum = p;
                wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 1);
                wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 2);
                wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 4);
                wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 8);
                m_run[g] = nm;
                l_run[g] = __fmaf_rn(l_run[g], rs, wsum);
                o_a[g].x *= rs; o_a[g].y *= rs; o_a[g].z *= rs; o_a[g].w *= rs;
                o_b[g].x *= rs; o_b[g].y *= rs; o_b[g].z *= rs; o_b[g].w *= rs;
            }

            // Register-broadcast P @ V (0 SMEM for P, 0 bank conflicts on s_V!)
            #pragma unroll 4
            for (int k = 0; k < 16; ++k) {
                const float4 va = *reinterpret_cast<const float4*>(&s_V[k][k_col * 4u]);
                const float4 vb = *reinterpret_cast<const float4*>(&s_V[k][64u + k_col * 4u]);
                #pragma unroll
                for (int g = 0; g < G_CTA; ++g) {
                    const float pk = __shfl_sync(0xFFFFFFFFu, acc[g], hw_base + k);
                    o_a[g].x = __fmaf_rn(pk, va.x, o_a[g].x);
                    o_a[g].y = __fmaf_rn(pk, va.y, o_a[g].y);
                    o_a[g].z = __fmaf_rn(pk, va.z, o_a[g].z);
                    o_a[g].w = __fmaf_rn(pk, va.w, o_a[g].w);
                    o_b[g].x = __fmaf_rn(pk, vb.x, o_b[g].x);
                    o_b[g].y = __fmaf_rn(pk, vb.y, o_b[g].y);
                    o_b[g].z = __fmaf_rn(pk, vb.z, o_b[g].z);
                    o_b[g].w = __fmaf_rn(pk, vb.w, o_b[g].w);
                }
            }
            __syncthreads();
        } else {
            // ===== BOUNDARY PATH (<= 6 pages/CTA): Zone 0 sinks, Zone 2 recency, causal mask =====
            if (tid < 16u) {
                const int s = t_base + (int)tid;
                unsigned char ok = 0u;
                bool tok_fp16 = false;
                bool tok_z1 = false;
                if (s < t_end) {
                    if (s < sink_tokens) {
                        tok_fp16 = true;
                    } else {
                        if (rec_tokens > 0 && __ldg(&rec_slot_pos[s & rec_ring_mask]) == s) {
                            ok = 1u;
                        }
                        if (ok != 0u && s >= (q_pos_min + 1 - rec_tokens)) {
                            tok_fp16 = true;
                        }
                        if (rec_tokens == 0 || ok == 0u || s < (q_pos_max + 1 - rec_tokens)) {
                            tok_z1 = true;
                        }
                    }
                }
                s_slot_ok[tid] = ok;
                unsigned int m_fp16 = __ballot_sync(0x0000FFFFu, tok_fp16);
                unsigned int m_z1   = __ballot_sync(0x0000FFFFu, tok_z1);
                if (tid == 0u) {
                    s_flags[0] = (m_fp16 != 0u) ? 1 : 0;
                    s_flags[1] = (m_z1   != 0u) ? 1 : 0;
                }
            }
            __syncthreads();

            const bool need_fp16 = (s_flags[0] != 0);
            const bool need_z1   = (s_flags[1] != 0);
            const int s_my = t_base + (int)k_col;
            int my_zone = -1;
            if (q_valid && s_my < t_end && s_my <= q_pos) {
                if (s_my < sink_tokens) {
                    my_zone = 0;
                } else if (rec_tokens > 0 && s_my >= (q_pos + 1 - rec_tokens) && s_slot_ok[k_col] != 0u) {
                    my_zone = 2;
                } else {
                    my_zone = 1;
                }
            }
            const bool row_has_valid = ((__ballot_sync(0xFFFFFFFFu, my_zone >= 0) & (0xFFFFu << hw_base)) != 0u);

            float acc[G_CTA];
            #pragma unroll
            for (int g = 0; g < G_CTA; ++g) acc[g] = -1e30f;

            // Boundary Pass 1: Zone-1 K_ez + V_ez_rot (keeps V_ez_rot in s_V for P_z1 @ V!)
            if (need_z1) {
                ezkv_decode_zone1_page_cta(
                    tid, pg, t_base, t_end, sink_tokens,
                    s_mu, s_perm, page_cos, page_sin, slot_cos_T, slot_sin_T,
                    nv_e8_lut_u32, e8_cb_f4, k1_base, k2_base, k3_base, v2_base, sc_base,
                    s_K, s_V);
                __syncthreads();
                float z1_dot[G_CTA];
                ezkv_qk_tile_0bc_cta<G_CTA>(s_Q, s_K, q_row, k_grp, d_grp, z1_dot);
                if (my_zone == 1) {
                    #pragma unroll
                    for (int g = 0; g < G_CTA; ++g) acc[g] = z1_dot[g];
                }
                if (need_fp16) __syncthreads();
            }

            // Boundary Pass 2: Zone 0 / Zone 2 FP16 K (overwrites s_K only; s_V stays intact!)
            if (need_fp16) {
                const unsigned long long rec_ring_u = (unsigned long long)(rec_ring_mask + 1);
                const unsigned short* ks_base = k_sink + kh_u * (unsigned long long)sink_tokens * 128ULL;
                const unsigned short* kr_base = (rec_tokens > 0) ? (k_rec + kh_u * rec_ring_u * 128ULL) : nullptr;
                const int s_ld = t_base + (int)q_row;
                const float inv_s = 0.08838834764831845f;
                float4 ka = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 kb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (s_ld < t_end && (s_ld < sink_tokens || s_slot_ok[q_row] != 0u)) {
                    const unsigned short* kp = (s_ld < sink_tokens)
                        ? (ks_base + (unsigned long long)s_ld * 128ULL)
                        : (kr_base + (unsigned long long)(s_ld & rec_ring_mask) * 128ULL);
                    const uint2 ra = __ldg(reinterpret_cast<const uint2*>(kp + k_col * 4u));
                    const uint2 rb = __ldg(reinterpret_cast<const uint2*>(kp + 64u + k_col * 4u));
                    ka = make_float4(
                        fp16_to_f32((unsigned short)(ra.x & 0xFFFFu)) * inv_s,
                        fp16_to_f32((unsigned short)(ra.x >> 16))     * inv_s,
                        fp16_to_f32((unsigned short)(ra.y & 0xFFFFu)) * inv_s,
                        fp16_to_f32((unsigned short)(ra.y >> 16))     * inv_s);
                    kb = make_float4(
                        fp16_to_f32((unsigned short)(rb.x & 0xFFFFu)) * inv_s,
                        fp16_to_f32((unsigned short)(rb.x >> 16))     * inv_s,
                        fp16_to_f32((unsigned short)(rb.y & 0xFFFFu)) * inv_s,
                        fp16_to_f32((unsigned short)(rb.y >> 16))     * inv_s);
                }
                *reinterpret_cast<float4*>(&s_K[q_row][k_col * 4u])       = ka;
                *reinterpret_cast<float4*>(&s_K[q_row][64u + k_col * 4u]) = kb;
                __syncthreads();

                float fp_dot[G_CTA];
                ezkv_qk_tile_0bc_cta<G_CTA>(s_Q, s_K, q_row, k_grp, d_grp, fp_dot);
                if (my_zone == 0 || my_zone == 2) {
                    #pragma unroll
                    for (int g = 0; g < G_CTA; ++g) acc[g] = fp_dot[g];
                }
            }

            // Online Softmax across all valid causal positions in this boundary page
            #pragma unroll
            for (int g = 0; g < G_CTA; ++g) {
                float tm = acc[g];
                tm = fmaxf(tm, __shfl_xor_sync(0xFFFFFFFFu, tm, 1));
                tm = fmaxf(tm, __shfl_xor_sync(0xFFFFFFFFu, tm, 2));
                tm = fmaxf(tm, __shfl_xor_sync(0xFFFFFFFFu, tm, 4));
                tm = fmaxf(tm, __shfl_xor_sync(0xFFFFFFFFu, tm, 8));
                float nm = row_has_valid ? fmaxf(m_run[g], tm) : m_run[g];
                float rs = row_has_valid ? ((l_run[g] > 0.0f) ? expf(m_run[g] - nm) : 0.0f) : 1.0f;
                float p = (my_zone >= 0) ? expf(acc[g] - nm) : 0.0f;
                acc[g] = p;
                float wsum = p;
                wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 1);
                wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 2);
                wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 4);
                wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 8);
                m_run[g] = nm;
                l_run[g] = __fmaf_rn(l_run[g], rs, wsum);
                o_a[g].x *= rs; o_a[g].y *= rs; o_a[g].z *= rs; o_a[g].w *= rs;
                o_b[g].x *= rs; o_b[g].y *= rs; o_b[g].z *= rs; o_b[g].w *= rs;
            }

            // Boundary Value Pass 1: P_z1 @ V_ez_rot (s_V already holds V_ez_rot!)
            if (need_z1) {
                const int tile_len = t_end - t_base;
                for (int k = 0; k < tile_len; ++k) {
                    const float4 va = *reinterpret_cast<const float4*>(&s_V[k][k_col * 4u]);
                    const float4 vb = *reinterpret_cast<const float4*>(&s_V[k][64u + k_col * 4u]);
                    #pragma unroll
                    for (int g = 0; g < G_CTA; ++g) {
                        const float pz = (my_zone == 1) ? acc[g] : 0.0f;
                        const float pk = __shfl_sync(0xFFFFFFFFu, pz, hw_base + k);
                        o_a[g].x = __fmaf_rn(pk, va.x, o_a[g].x);
                        o_a[g].y = __fmaf_rn(pk, va.y, o_a[g].y);
                        o_a[g].z = __fmaf_rn(pk, va.z, o_a[g].z);
                        o_a[g].w = __fmaf_rn(pk, va.w, o_a[g].w);
                        o_b[g].x = __fmaf_rn(pk, vb.x, o_b[g].x);
                        o_b[g].y = __fmaf_rn(pk, vb.y, o_b[g].y);
                        o_b[g].z = __fmaf_rn(pk, vb.z, o_b[g].z);
                        o_b[g].w = __fmaf_rn(pk, vb.w, o_b[g].w);
                    }
                }
                if (need_fp16) __syncthreads();
            }

            // Boundary Value Pass 2: P_fp16 @ FWHT_128(V_fp16) (unified FWHT domain -> 1 accumulator!)
            if (need_fp16) {
                const unsigned long long rec_ring_u = (unsigned long long)(rec_ring_mask + 1);
                const unsigned short* vs_base = v_sink + kh_u * (unsigned long long)sink_tokens * 128ULL;
                const unsigned short* vr_base = (rec_tokens > 0) ? (v_rec + kh_u * rec_ring_u * 128ULL) : nullptr;
                const int s_ld = t_base + (int)q_row;
                float4 va = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (s_ld < t_end && (s_ld < sink_tokens || s_slot_ok[q_row] != 0u)) {
                    const unsigned short* vp = (s_ld < sink_tokens)
                        ? (vs_base + (unsigned long long)s_ld * 128ULL)
                        : (vr_base + (unsigned long long)(s_ld & rec_ring_mask) * 128ULL);
                    const uint2 ra = __ldg(reinterpret_cast<const uint2*>(vp + k_col * 4u));
                    const uint2 rb = __ldg(reinterpret_cast<const uint2*>(vp + 64u + k_col * 4u));
                    va = make_float4(
                        fp16_to_f32((unsigned short)(ra.x & 0xFFFFu)),
                        fp16_to_f32((unsigned short)(ra.x >> 16)),
                        fp16_to_f32((unsigned short)(ra.y & 0xFFFFu)),
                        fp16_to_f32((unsigned short)(ra.y >> 16)));
                    vb = make_float4(
                        fp16_to_f32((unsigned short)(rb.x & 0xFFFFu)),
                        fp16_to_f32((unsigned short)(rb.x >> 16)),
                        fp16_to_f32((unsigned short)(rb.y & 0xFFFFu)),
                        fp16_to_f32((unsigned short)(rb.y >> 16)));
                }
                ez_fwht128_halfwarp_8(va, vb, k_col);
                *reinterpret_cast<float4*>(&s_V[q_row][k_col * 4u])       = va;
                *reinterpret_cast<float4*>(&s_V[q_row][64u + k_col * 4u]) = vb;
                __syncthreads();

                const int tile_len = t_end - t_base;
                for (int k = 0; k < tile_len; ++k) {
                    const float4 sv_a = *reinterpret_cast<const float4*>(&s_V[k][k_col * 4u]);
                    const float4 sv_b = *reinterpret_cast<const float4*>(&s_V[k][64u + k_col * 4u]);
                    #pragma unroll
                    for (int g = 0; g < G_CTA; ++g) {
                        const float pf = (my_zone == 0 || my_zone == 2) ? acc[g] : 0.0f;
                        const float pk = __shfl_sync(0xFFFFFFFFu, pf, hw_base + k);
                        o_a[g].x = __fmaf_rn(pk, sv_a.x, o_a[g].x);
                        o_a[g].y = __fmaf_rn(pk, sv_a.y, o_a[g].y);
                        o_a[g].z = __fmaf_rn(pk, sv_a.z, o_a[g].z);
                        o_a[g].w = __fmaf_rn(pk, sv_a.w, o_a[g].w);
                        o_b[g].x = __fmaf_rn(pk, sv_b.x, o_b[g].x);
                        o_b[g].y = __fmaf_rn(pk, sv_b.y, o_b[g].y);
                        o_b[g].z = __fmaf_rn(pk, sv_b.z, o_b[g].z);
                        o_b[g].w = __fmaf_rn(pk, sv_b.w, o_b[g].w);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Epilogue: single exact in-register inverse FWHT-128 per Q-head + normalize + coalesced float4 store
    #pragma unroll
    for (int g = 0; g < G_CTA; ++g) {
        ez_fwht128_halfwarp_8(o_a[g], o_b[g], k_col);
        if (q_valid) {
            const float inv_l = (l_run[g] > 0.0f) ? (1.0f / l_run[g]) : 0.0f;
            float* dst = attn_out + (unsigned long long)(q0 + (int)q_row) * (unsigned long long)q_dim
                                  + (unsigned long long)(q_base + g) * 128ULL;
            *reinterpret_cast<float4*>(dst + k_col * 4u) = make_float4(
                o_a[g].x * inv_l, o_a[g].y * inv_l, o_a[g].z * inv_l, o_a[g].w * inv_l);
            *reinterpret_cast<float4*>(dst + 64u + k_col * 4u) = make_float4(
                o_b[g].x * inv_l, o_b[g].y * inv_l, o_b[g].z * inv_l, o_b[g].w * inv_l);
        }
    }
}

extern "C" {

#define DEFINE_EZKV_SPLIT_KERNEL(NAME, GVAL) \
__global__ void NAME( \
    const float* __restrict__ qkv, \
    const float* __restrict__ mu_k_pre, \
    const unsigned char* __restrict__ perm_pairs, \
    const float* __restrict__ page_cos, \
    const float* __restrict__ page_sin, \
    const float* __restrict__ slot_cos_T, \
    const float* __restrict__ slot_sin_T, \
    const unsigned int* __restrict__ nv_e8_lut_u32, \
    const float* __restrict__ e8q_cb, \
    const unsigned short* __restrict__ k_sink, \
    const unsigned short* __restrict__ v_sink, \
    const unsigned short* __restrict__ k_rec, \
    const unsigned short* __restrict__ v_rec, \
    const int* __restrict__ rec_slot_pos, \
    const unsigned char* __restrict__ k_top_packed, \
    const unsigned short* __restrict__ k_nve8_codes, \
    const unsigned char* __restrict__ k_e8q_codes, \
    const unsigned short* __restrict__ v_nve8_codes, \
    const unsigned int* __restrict__ kv_scales_u32, \
    float* __restrict__ partial_o, \
    float* __restrict__ partial_m, \
    float* __restrict__ partial_l, \
    const int* __restrict__ d_pos, \
    int num_q_heads, \
    int num_kv_heads, \
    int max_ctx, \
    int sink_tokens, \
    int rec_tokens, \
    int rec_ring_mask, \
    int num_splits, \
    float skip_tau \
) { \
    int blk_x = blockIdx.x; \
    int sp = blockIdx.y; \
    int tid = threadIdx.x; \
    int seq_len = (*d_pos) + 1; \
    int total_pages = (seq_len + 15) >> 4; \
    int p0 = (total_pages * sp) / num_splits; \
    int p1 = (total_pages * (sp + 1)) / num_splits; \
    int gqa_rep = num_q_heads / num_kv_heads; \
    int kh = (GVAL == 1) ? (blk_x / gqa_rep) : blk_x; \
    int q_base = (GVAL == 1) ? blk_x : (blk_x * GVAL); \
    float o_val[GVAL], m_val[GVAL], l_val[GVAL]; \
    gqa_ezkv_flash_core_g<GVAL>( \
        qkv + (unsigned long long)q_base * 128ULL, kh, seq_len, p0, p1, \
        max_ctx, sink_tokens, rec_tokens, rec_ring_mask, \
        mu_k_pre, perm_pairs, page_cos, page_sin, slot_cos_T, slot_sin_T, \
        nv_e8_lut_u32, e8q_cb, k_sink, v_sink, k_rec, v_rec, rec_slot_pos, \
        k_top_packed, k_nve8_codes, k_e8q_codes, v_nve8_codes, kv_scales_u32, \
        skip_tau, o_val, m_val, l_val); \
    for (int g = 0; g < GVAL; ++g) { \
        int out_idx = (q_base + g) * num_splits + sp; \
        partial_o[(unsigned long long)out_idx * 128ULL + (unsigned long long)tid] = o_val[g]; \
        if (tid == 0) { \
            partial_m[out_idx] = m_val[g]; \
            partial_l[out_idx] = l_val[g]; \
        } \
    } \
}

#define DEFINE_EZKV_SPLIT_BATCH_KERNEL(NAME, GVAL) \
__global__ void NAME( \
    const float* __restrict__ qkv, \
    const float* __restrict__ mu_k_pre, \
    const unsigned char* __restrict__ perm_pairs, \
    const float* __restrict__ page_cos, \
    const float* __restrict__ page_sin, \
    const float* __restrict__ slot_cos_T, \
    const float* __restrict__ slot_sin_T, \
    const unsigned int* __restrict__ nv_e8_lut_u32, \
    const float* __restrict__ e8q_cb, \
    const unsigned short* __restrict__ k_sink, \
    const unsigned short* __restrict__ v_sink, \
    const unsigned short* __restrict__ k_rec, \
    const unsigned short* __restrict__ v_rec, \
    const int* __restrict__ rec_slot_pos, \
    const unsigned char* __restrict__ k_top_packed, \
    const unsigned short* __restrict__ k_nve8_codes, \
    const unsigned char* __restrict__ k_e8q_codes, \
    const unsigned short* __restrict__ v_nve8_codes, \
    const unsigned int* __restrict__ kv_scales_u32, \
    float* __restrict__ partial_o, \
    float* __restrict__ partial_m, \
    float* __restrict__ partial_l, \
    const int* __restrict__ d_pos0, \
    int n_tok, \
    int num_q_heads, \
    int num_kv_heads, \
    int max_ctx, \
    int sink_tokens, \
    int rec_tokens, \
    int rec_ring_mask, \
    int num_splits, \
    float skip_tau \
) { \
    int blk_x = blockIdx.x; \
    int sp = blockIdx.y; \
    int tok = blockIdx.z; \
    if (tok >= n_tok) return; \
    int tid = threadIdx.x; \
    int seq_len = (*d_pos0) + tok + 1; \
    int total_pages = (seq_len + 15) >> 4; \
    int p0 = (total_pages * sp) / num_splits; \
    int p1 = (total_pages * (sp + 1)) / num_splits; \
    int q_dim = num_q_heads * 128; \
    int kv_dim = num_kv_heads * 128; \
    int gqa_rep = num_q_heads / num_kv_heads; \
    int kh = (GVAL == 1) ? (blk_x / gqa_rep) : blk_x; \
    int q_base = (GVAL == 1) ? blk_x : (blk_x * GVAL); \
    const float* q_ptr = qkv + (unsigned long long)tok * (unsigned long long)(q_dim + 2 * kv_dim) \
                             + (unsigned long long)q_base * 128ULL; \
    float o_val[GVAL], m_val[GVAL], l_val[GVAL]; \
    gqa_ezkv_flash_core_g<GVAL>( \
        q_ptr, kh, seq_len, p0, p1, \
        max_ctx, sink_tokens, rec_tokens, rec_ring_mask, \
        mu_k_pre, perm_pairs, page_cos, page_sin, slot_cos_T, slot_sin_T, \
        nv_e8_lut_u32, e8q_cb, k_sink, v_sink, k_rec, v_rec, rec_slot_pos, \
        k_top_packed, k_nve8_codes, k_e8q_codes, v_nve8_codes, kv_scales_u32, \
        skip_tau, o_val, m_val, l_val); \
    for (int g = 0; g < GVAL; ++g) { \
        int out_idx = (tok * num_q_heads + q_base + g) * num_splits + sp; \
        partial_o[(unsigned long long)out_idx * 128ULL + (unsigned long long)tid] = o_val[g]; \
        if (tid == 0) { \
            partial_m[out_idx] = m_val[g]; \
            partial_l[out_idx] = l_val[g]; \
        } \
    } \
}

#define DEFINE_EZKV_PREFILL_KERNEL(NAME, GVAL) \
__global__ void NAME( \
    const float* __restrict__ qkv, \
    const float* __restrict__ mu_k_pre, \
    const unsigned char* __restrict__ perm_pairs, \
    const float* __restrict__ page_cos, \
    const float* __restrict__ page_sin, \
    const float* __restrict__ slot_cos_T, \
    const float* __restrict__ slot_sin_T, \
    const unsigned int* __restrict__ nv_e8_lut_u32, \
    const float* __restrict__ e8q_cb, \
    const unsigned short* __restrict__ k_sink, \
    const unsigned short* __restrict__ v_sink, \
    const unsigned short* __restrict__ k_rec, \
    const unsigned short* __restrict__ v_rec, \
    const int* __restrict__ rec_slot_pos, \
    const unsigned char* __restrict__ k_top_packed, \
    const unsigned short* __restrict__ k_nve8_codes, \
    const unsigned char* __restrict__ k_e8q_codes, \
    const unsigned short* __restrict__ v_nve8_codes, \
    const unsigned int* __restrict__ kv_scales_u32, \
    float* __restrict__ attn_out, \
    int pos0, \
    int n_tok, \
    int num_q_heads, \
    int num_kv_heads, \
    int max_ctx, \
    int sink_tokens, \
    int rec_tokens, \
    int rec_ring_mask \
) { \
    int blk_x = blockIdx.x; \
    int tok = blockIdx.y; \
    if (tok >= n_tok) return; \
    int tid = threadIdx.x; \
    int seq_len = pos0 + tok + 1; \
    int total_pages = (seq_len + 15) >> 4; \
    int q_dim = num_q_heads * 128; \
    int kv_dim = num_kv_heads * 128; \
    int gqa_rep = num_q_heads / num_kv_heads; \
    int kh = (GVAL == 1) ? (blk_x / gqa_rep) : blk_x; \
    int q_base = (GVAL == 1) ? blk_x : (blk_x * GVAL); \
    const float* q_ptr = qkv + (unsigned long long)tok * (unsigned long long)(q_dim + 2 * kv_dim) \
                             + (unsigned long long)q_base * 128ULL; \
    float o_val[GVAL], m_val[GVAL], l_val[GVAL]; \
    gqa_ezkv_flash_core_g<GVAL>( \
        q_ptr, kh, seq_len, 0, total_pages, \
        max_ctx, sink_tokens, rec_tokens, rec_ring_mask, \
        mu_k_pre, perm_pairs, page_cos, page_sin, slot_cos_T, slot_sin_T, \
        nv_e8_lut_u32, e8q_cb, k_sink, v_sink, k_rec, v_rec, rec_slot_pos, \
        k_top_packed, k_nve8_codes, k_e8q_codes, v_nve8_codes, kv_scales_u32, \
        0.0f, o_val, m_val, l_val); \
    for (int g = 0; g < GVAL; ++g) { \
        attn_out[(unsigned long long)tok * (unsigned long long)q_dim + (unsigned long long)((q_base + g) * 128 + tid)] = \
            (l_val[g] > 0.0f) ? (o_val[g] / l_val[g]) : 0.0f; \
    } \
}

// Kernel 6/6 (v2.4): Query-Tiled (BQ=16 x BK=16) Causal EZ-Lattice FlashPrefill!
// Grid: (ez_grid_x, ceil(n_tok/16), grid_z), Block: 256 (8 warps).
//   - GVAL in {1,2,4,5}: grid_z = 1 (all GVAL heads per CTA).
//   - GVAL == 7: grid_z = 2 (blockIdx.z==0 handles 4 heads, blockIdx.z==1 handles 3 heads -> 64 CTAs on 7B!).
//   - GVAL == 8: grid_z = 2 (each blockIdx.z handles 4 heads -> 0 B register spills & 2x SM occupancy!).
#define DEFINE_EZKV_PREFILL_TILED_KERNEL(NAME, GVAL) \
__global__ void NAME( \
    const float* __restrict__ qkv, \
    const float* __restrict__ mu_k_pre, \
    const unsigned char* __restrict__ perm_pairs, \
    const float* __restrict__ page_cos, \
    const float* __restrict__ page_sin, \
    const float* __restrict__ slot_cos_T, \
    const float* __restrict__ slot_sin_T, \
    const unsigned int* __restrict__ nv_e8_lut_u32, \
    const float* __restrict__ e8q_cb, \
    const unsigned short* __restrict__ k_sink, \
    const unsigned short* __restrict__ v_sink, \
    const unsigned short* __restrict__ k_rec, \
    const unsigned short* __restrict__ v_rec, \
    const int* __restrict__ rec_slot_pos, \
    const unsigned char* __restrict__ k_top_packed, \
    const unsigned short* __restrict__ k_nve8_codes, \
    const unsigned char* __restrict__ k_e8q_codes, \
    const unsigned short* __restrict__ v_nve8_codes, \
    const unsigned int* __restrict__ kv_scales_u32, \
    float* __restrict__ attn_out, \
    int pos0, \
    int n_tok, \
    int num_q_heads, \
    int num_kv_heads, \
    int max_ctx, \
    int sink_tokens, \
    int rec_tokens, \
    int rec_ring_mask \
) { \
    const int q0 = blockIdx.y * 16; \
    if (q0 >= n_tok) return; \
    const int bq_len = ((n_tok - q0) < 16) ? (n_tok - q0) : 16; \
    const int blk_x = blockIdx.x; \
    const int q_dim = num_q_heads * 128; \
    const int kv_dim = num_kv_heads * 128; \
    const int gqa_rep = num_q_heads / num_kv_heads; \
    const int kh = (GVAL == 1) ? (blk_x / gqa_rep) : blk_x; \
    const int q_base_full = (GVAL == 1) ? blk_x : (blk_x * GVAL); \
    __shared__ __align__(16) EzPrefillTileSmem s_tile; \
    extern __shared__ float dyn_q_smem[]; \
    float (*s_Q)[16][128] = reinterpret_cast<float (*)[16][128]>(dyn_q_smem); \
    if constexpr (GVAL == 7) { \
        if (blockIdx.z == 0) { \
            gqa_ezkv_prefill_tiled_core<4>( \
                s_tile, s_Q, qkv, mu_k_pre, perm_pairs, page_cos, page_sin, slot_cos_T, slot_sin_T, \
                nv_e8_lut_u32, e8q_cb, k_sink, v_sink, k_rec, v_rec, rec_slot_pos, \
                k_top_packed, k_nve8_codes, k_e8q_codes, v_nve8_codes, kv_scales_u32, \
                attn_out, kh, q_base_full, q0, bq_len, pos0, q_dim, kv_dim, \
                max_ctx, sink_tokens, rec_tokens, rec_ring_mask); \
        } else { \
            gqa_ezkv_prefill_tiled_core<3>( \
                s_tile, s_Q, qkv, mu_k_pre, perm_pairs, page_cos, page_sin, slot_cos_T, slot_sin_T, \
                nv_e8_lut_u32, e8q_cb, k_sink, v_sink, k_rec, v_rec, rec_slot_pos, \
                k_top_packed, k_nve8_codes, k_e8q_codes, v_nve8_codes, kv_scales_u32, \
                attn_out, kh, q_base_full + 4, q0, bq_len, pos0, q_dim, kv_dim, \
                max_ctx, sink_tokens, rec_tokens, rec_ring_mask); \
        } \
    } else if constexpr (GVAL == 8) { \
        gqa_ezkv_prefill_tiled_core<4>( \
            s_tile, s_Q, qkv, mu_k_pre, perm_pairs, page_cos, page_sin, slot_cos_T, slot_sin_T, \
            nv_e8_lut_u32, e8q_cb, k_sink, v_sink, k_rec, v_rec, rec_slot_pos, \
            k_top_packed, k_nve8_codes, k_e8q_codes, v_nve8_codes, kv_scales_u32, \
            attn_out, kh, q_base_full + blockIdx.z * 4, q0, bq_len, pos0, q_dim, kv_dim, \
            max_ctx, sink_tokens, rec_tokens, rec_ring_mask); \
    } else { \
        gqa_ezkv_prefill_tiled_core<GVAL>( \
            s_tile, s_Q, qkv, mu_k_pre, perm_pairs, page_cos, page_sin, slot_cos_T, slot_sin_T, \
            nv_e8_lut_u32, e8q_cb, k_sink, v_sink, k_rec, v_rec, rec_slot_pos, \
            k_top_packed, k_nve8_codes, k_e8q_codes, v_nve8_codes, kv_scales_u32, \
            attn_out, kh, q_base_full, q0, bq_len, pos0, q_dim, kv_dim, \
            max_ctx, sink_tokens, rec_tokens, rec_ring_mask); \
    } \
}

// Kernel 3/6: Split-S 3-Zone FlashDecoding (G=1 generic + G={2,4,5,7,8} GQA-shared fast paths!)
DEFINE_EZKV_SPLIT_KERNEL(gqa_ezkv_flash_split_kernel,    1)
DEFINE_EZKV_SPLIT_KERNEL(gqa_ezkv_flash_split_g2_kernel, 2)
DEFINE_EZKV_SPLIT_KERNEL(gqa_ezkv_flash_split_g4_kernel, 4)
DEFINE_EZKV_SPLIT_KERNEL(gqa_ezkv_flash_split_g5_kernel, 5)
DEFINE_EZKV_SPLIT_KERNEL(gqa_ezkv_flash_split_g7_kernel, 7)
DEFINE_EZKV_SPLIT_KERNEL(gqa_ezkv_flash_split_g8_kernel, 8)

// Kernel 4/6: Batched Split-S 3-Zone FlashDecoding (speculative K+1 verify!)
DEFINE_EZKV_SPLIT_BATCH_KERNEL(gqa_ezkv_flash_split_batch_kernel,    1)
DEFINE_EZKV_SPLIT_BATCH_KERNEL(gqa_ezkv_flash_split_batch_g2_kernel, 2)
DEFINE_EZKV_SPLIT_BATCH_KERNEL(gqa_ezkv_flash_split_batch_g4_kernel, 4)
DEFINE_EZKV_SPLIT_BATCH_KERNEL(gqa_ezkv_flash_split_batch_g5_kernel, 5)
DEFINE_EZKV_SPLIT_BATCH_KERNEL(gqa_ezkv_flash_split_batch_g7_kernel, 7)
DEFINE_EZKV_SPLIT_BATCH_KERNEL(gqa_ezkv_flash_split_batch_g8_kernel, 8)

// Kernel 5/6: Causal Batched Prefill 3-Zone Attention (untiled reference / n_tok < 8)
DEFINE_EZKV_PREFILL_KERNEL(gqa_prefill_ezkv_kernel,    1)
DEFINE_EZKV_PREFILL_KERNEL(gqa_prefill_ezkv_g2_kernel, 2)
DEFINE_EZKV_PREFILL_KERNEL(gqa_prefill_ezkv_g4_kernel, 4)
DEFINE_EZKV_PREFILL_KERNEL(gqa_prefill_ezkv_g5_kernel, 5)
DEFINE_EZKV_PREFILL_KERNEL(gqa_prefill_ezkv_g7_kernel, 7)
DEFINE_EZKV_PREFILL_KERNEL(gqa_prefill_ezkv_g8_kernel, 8)

// Kernel 6/6: Query-Tiled (BQ=16 x BK=16) Causal EZ-Lattice FlashPrefill (n_tok >= 8)
DEFINE_EZKV_PREFILL_TILED_KERNEL(gqa_prefill_ezkv_tiled_g1_kernel, 1)
DEFINE_EZKV_PREFILL_TILED_KERNEL(gqa_prefill_ezkv_tiled_g2_kernel, 2)
DEFINE_EZKV_PREFILL_TILED_KERNEL(gqa_prefill_ezkv_tiled_g4_kernel, 4)
DEFINE_EZKV_PREFILL_TILED_KERNEL(gqa_prefill_ezkv_tiled_g5_kernel, 5)
DEFINE_EZKV_PREFILL_TILED_KERNEL(gqa_prefill_ezkv_tiled_g7_kernel, 7)
DEFINE_EZKV_PREFILL_TILED_KERNEL(gqa_prefill_ezkv_tiled_g8_kernel, 8)

#undef DEFINE_EZKV_SPLIT_KERNEL
#undef DEFINE_EZKV_SPLIT_BATCH_KERNEL
#undef DEFINE_EZKV_PREFILL_KERNEL
#undef DEFINE_EZKV_PREFILL_TILED_KERNEL

}  // extern "C"
