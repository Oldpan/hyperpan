// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiaAI-Lab and TensorFold contributors.
// Hyperpan adaptation of the GB10 draft-only shortlist from muse_glimmer.cu.
#pragma once

// =================================================================================================
// 2-Stage 1-Bit + Block-64 FP8 mma_fp4 Shortlist for DFlash-2 lm_head (3.49 ms -> ~1.18 ms/round!)
// Target verification ALWAYS runs full 202,048-vocab lm_head -> 100% bit-exact lossless parity!
// =================================================================================================
namespace {

__device__ __forceinline__ uint32_t df2_bits8_to_e2m1x8(uint32_t b8) {
    uint32_t neg = (~b8) & 0xFFu;
    uint32_t x = (neg & 0x0Fu) | ((neg & 0xF0u) << 12);
    x = (x & 0x00030003u) | ((x & 0x000C000Cu) << 6);
    x = (x & 0x01010101u) | ((x & 0x02020202u) << 3);
    return 0x22222222u | (x << 3);
}

__device__ __forceinline__ uint32_t df2_f2u(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float df2_u2f(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

__device__ __forceinline__ uint8_t df2_f32_to_fp8(float v) {
    __nv_fp8_e4m3 x(v);
    return x.__x;
}

}  // namespace

// Startup Pass 1: Compute exact per-column mean of qmmf-packed lm_head [V, K].
// Grid: (K / 64, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_build_head1bit_mean(
    const unsigned char* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float gscale,
    int V,
    int K,
    float* __restrict__ col_mean
) {
    const int kg = blockIdx.x;
    const int KG = K / 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const uint2* w_u2 = reinterpret_cast<const uint2*>(w_codes);
    const uint32_t* s_u32 = reinterpret_cast<const uint32_t*>(w_scales);

    double sum0[8] = {0}, sum1[8] = {0};
    const int n_tiles64 = (V + 63) / 64;
    for (int nt64 = 0; nt64 < n_tiles64; ++nt64) {
        const int v = nt64 * 64 + warp * 8 + g;
        const bool valid = (v < V);
        const uint2 u = valid ? w_u2[(static_cast<size_t>(nt64) * KG + kg) * 256 + warp * 32 + lane] : make_uint2(0u, 0u);
        const uint32_t m0 = qmmf_to_mma4_b(u.x, t);
        const uint32_t m1 = qmmf_to_mma4_b(u.y, t);
        if (valid) {
            const uint32_t sb4 = s_u32[(static_cast<size_t>(nt64) * KG + kg) * 64 + warp * 8 + g];
            const float sc0 = fp8_e4m3_to_f32((sb4 >> ((t >> 1) * 8)) & 0xFFu) * gscale;
            const float sc1 = fp8_e4m3_to_f32((sb4 >> ((2 + (t >> 1)) * 8)) & 0xFFu) * gscale;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sum0[e] += static_cast<double>(e2m1_lut((m0 >> (e * 4)) & 15u) * sc0);
                sum1[e] += static_cast<double>(e2m1_lut((m1 >> (e * 4)) & 15u) * sc1);
            }
        }
    }

    __shared__ double sm[8][64];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        // Reduce across g = 0..7 (lanes t, t+4, t+8, ..., t+28)
        double a = sum0[e], b = sum1[e];
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        a += __shfl_xor_sync(0xffffffffu, a, 8);
        a += __shfl_xor_sync(0xffffffffu, a, 16);
        b += __shfl_xor_sync(0xffffffffu, b, 4);
        b += __shfl_xor_sync(0xffffffffu, b, 8);
        b += __shfl_xor_sync(0xffffffffu, b, 16);
        if (g == 0) {
            sm[warp][8 * t + e] = a;
            sm[warp][32 + 8 * t + e] = b;
        }
    }
    __syncthreads();
    if (tid < 64) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += sm[w][tid];
        col_mean[kg * 64 + tid] = static_cast<float>(tot / static_cast<double>(V));
    }
}

// Startup Pass 2: Pack 1-bit centered sign (native mma_fp4 B layout) + blk64 FP8 scales directly from qmmf lm_head!
// Grid: (npad / 64, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_build_head1bit_pack(
    const unsigned char* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float gscale,
    const float* __restrict__ col_mean,
    int V,
    int K,
    uint16_t* __restrict__ w1_mma4,
    uint8_t* __restrict__ sb64
) {
    const int nt64 = blockIdx.x;
    const int KG = K / 64;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int v = nt64 * 64 + warp * 8 + g;
    const bool valid = (v < V);
    const float inv_gs = 1.0f / fmaxf(gscale, 1e-12f);

    const uint2* w_u2 = reinterpret_cast<const uint2*>(w_codes);
    const uint32_t* s_u32 = reinterpret_cast<const uint32_t*>(w_scales);

    for (int kg = 0; kg < KG; ++kg) {
        const size_t base = static_cast<size_t>(nt64) * KG + kg;
        const uint2 u = valid ? w_u2[base * 256 + warp * 32 + lane] : make_uint2(0u, 0u);
        const uint32_t m0 = qmmf_to_mma4_b(u.x, t);
        const uint32_t m1 = qmmf_to_mma4_b(u.y, t);
        if (valid) {
            const uint32_t sb4 = s_u32[base * 64 + warp * 8 + g];
            const float sc0 = fp8_e4m3_to_f32((sb4 >> ((t >> 1) * 8)) & 0xFFu) * gscale;
            const float sc1 = fp8_e4m3_to_f32((sb4 >> ((2 + (t >> 1)) * 8)) & 0xFFu) * gscale;
            uint8_t lo8 = 0, hi8 = 0;
            float sum_abs = 0.0f;
            const int k0 = kg * 64 + 8 * t;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float val = e2m1_lut((m0 >> (e * 4)) & 15u) * sc0 - col_mean[k0 + e];
                sum_abs += fabsf(val);
                if (val >= 0.0f) lo8 |= (1u << e);
            }
            const int k1 = kg * 64 + 32 + 8 * t;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float val = e2m1_lut((m1 >> (e * 4)) & 15u) * sc1 - col_mean[k1 + e];
                sum_abs += fabsf(val);
                if (val >= 0.0f) hi8 |= (1u << e);
            }
            w1_mma4[base * 256 + warp * 32 + lane] = static_cast<uint16_t>(lo8) | (static_cast<uint16_t>(hi8) << 8);
            // Reduce mean_abs across t = 0..3 (all 64 elements of this kg block!)
            sum_abs += __shfl_xor_sync(0xffffffffu, sum_abs, 1);
            sum_abs += __shfl_xor_sync(0xffffffffu, sum_abs, 2);
            if (t == 0) {
                const float m64 = sum_abs * (1.0f / 64.0f);
                sb64[base * 64 + warp * 8 + g] = df2_f32_to_fp8(fminf(m64 * inv_gs, 448.0f));
            }
        } else {
            w1_mma4[base * 256 + warp * 32 + lane] = 0;
            if (t == 0) sb64[base * 64 + warp * 8 + g] = 0;
        }
    }
}

// Stage 1a: Quantize active (non-anchor) BF16 rows -> NVFP4 + reset d_rmax[m] & d_hist[m][0..255] in one launch!
// Grid: (out_rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_quant_h_nvfp4(
    const __nv_bfloat16* __restrict__ H,
    int out_rows,
    int K,
    int block_stride,
    uint8_t* __restrict__ ac,
    uint8_t* __restrict__ as,
    float* __restrict__ row_act,
    uint32_t* __restrict__ d_rmax,
    uint32_t* __restrict__ d_hist
) {
    const int r_out = blockIdx.x;
    const int tid = threadIdx.x;
    if (r_out >= out_rows) return;
    const int r_in = (block_stride > 1)
        ? ((r_out / (block_stride - 1)) * block_stride + 1 + (r_out % (block_stride - 1)))
        : r_out;
    const __nv_bfloat16* row = H + static_cast<size_t>(r_in) * K;

    // Reset histogram & row max for this output row (zero extra memset launches!).
    d_hist[r_out * 256 + tid] = 0u;
    if (tid == 0) d_rmax[r_out] = 0u;

    __shared__ float sm[256];
    float amax = 0.0f;
    for (int k = tid; k < K; k += 256) amax = fmaxf(amax, fabsf(__bfloat162float(row[k])));
    sm[tid] = amax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm[tid] = fmaxf(sm[tid], sm[tid + s]);
        __syncthreads();
    }
    const float act = fmaxf(sm[0] / 400.0f, 1e-6f);
    if (tid == 0) row_act[r_out] = act;
    const float inv_act = 1.0f / act;
    const int nblks = K / 16;
    for (int blk = tid; blk < nblks; blk += 256) {
        float bmax = 0.0f, vals[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            vals[e] = __bfloat162float(row[blk * 16 + e]);
            bmax = fmaxf(bmax, fabsf(vals[e]));
        }
        const nvfp4q::Scale sc = nvfp4q::block_scale(bmax, inv_act);
        uint32_t lo = 0, hi = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            lo |= (nvfp4q::e2m1(vals[2 * e] * sc.mul) | (nvfp4q::e2m1(vals[2 * e + 1] * sc.mul) << 4)) << (8 * e);
            hi |= (nvfp4q::e2m1(vals[8 + 2 * e] * sc.mul) | (nvfp4q::e2m1(vals[8 + 2 * e + 1] * sc.mul) << 4)) << (8 * e);
        }
        *reinterpret_cast<uint2*>(ac + static_cast<size_t>(r_out) * (K / 2) + blk * 8) = make_uint2(lo, hi);
        as[static_cast<size_t>(r_out) * (K / 16) + blk] = static_cast<uint8_t>(sc.sf8);
    }
}

namespace {

template <int BM>
__device__ __forceinline__ void df2_screen_1bit_impl(
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    const float* __restrict__ row_act,
    const uint16_t* __restrict__ w1_mma4,
    const uint8_t* __restrict__ sb64,
    float gscale,
    __half* __restrict__ scores,
    uint32_t* __restrict__ d_rmax,
    int M,
    int V_real,
    int V_pad,
    int K
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr int STAGES = (BM <= 32) ? 3 : 2, BN_TILES = 4, MT = BM / 16;
    struct Stage {
        uint4 a[2][BM][2];
        uint32_t sa[BM][2];
        uint16_t b[2][BN_TILES][256];
        uint32_t sb[2][BN_TILES][16];
    };
    __shared__ __align__(128) Stage st[STAGES];
    __shared__ uint32_t sm_rmax[BM];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int lrow = lane & 15, lchunk = lane >> 4;
    const int nt64_0 = blockIdx.x * BN_TILES;
    const int KG = K / 64;
    const int KG2 = KG / 2;

    if (tid < BM) sm_rmax[tid] = 0u;

    auto load = [&](int s, int kg2) {
        Stage& dst = st[s];
        if (tid < BM) {
            const bool sin_m = tid < M;
            cp8z(&dst.sa[tid][0], a_scales + static_cast<size_t>(sin_m ? tid : 0) * (K / 16) + kg2 * 8, sin_m);
        }
#pragma unroll
        for (int idx = tid; idx < 2 * BM * 2; idx += 128) {
            const int u = idx / (BM * 2), rem = idx % (BM * 2), r = rem >> 1, half = rem & 1;
            const bool ain = r < M;
            const int kg = kg2 * 2 + u;
            qmm_frag::cp16z(&dst.a[u][r][mma4::chunk<mma4::A4>(r, half)],
                            a_codes + static_cast<size_t>(ain ? r : 0) * (K / 2) + kg * 32 + half * 16, ain);
        }
        constexpr int B_U4 = 2 * BN_TILES * 32;
#pragma unroll
        for (int idx = tid; idx < B_U4; idx += 128) {
            const int u = idx / (BN_TILES * 32), rem = idx % (BN_TILES * 32), bt = rem >> 5, off = rem & 31;
            const int kg = kg2 * 2 + u, nt64 = nt64_0 + bt;
            const bool bin = (nt64 * 64) < V_pad;
            qmm_frag::cp16z(reinterpret_cast<uint4*>(dst.b[u][bt]) + off,
                            reinterpret_cast<const uint4*>(w1_mma4 + (static_cast<size_t>(bin ? nt64 : 0) * KG + kg) * 256) + off, bin);
        }
        if (tid < 2 * BN_TILES * 4) {
            const int u = tid / (BN_TILES * 4), rem = tid % (BN_TILES * 4), bt = rem >> 2, off = rem & 3;
            const int kg = kg2 * 2 + u, nt64 = nt64_0 + bt;
            const bool bin = (nt64 * 64) < V_pad;
            qmm_frag::cp16z(reinterpret_cast<uint4*>(dst.sb[u][bt]) + off,
                            reinterpret_cast<const uint4*>(sb64) + (static_cast<size_t>(bin ? nt64 : 0) * KG + kg) * 4 + off, bin);
        }
    };

    float acc[MT][8][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { if (s < KG2) load(s, s); qmm_frag::commit(); }

    for (int kg2 = 0; kg2 < KG2; ++kg2) {
        qmm_frag::wait<STAGES - 2>();
        __syncthreads();
        const int nxt = kg2 + STAGES - 1;
        if (nxt < KG2) load(nxt % STAGES, nxt);
        qmm_frag::commit();
        const Stage& p = st[kg2 % STAGES];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t a[MT][4], sa[MT];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r0 = i * 16, r = r0 + lrow;
                qmm_frag::ldmatrix4(a[i], &p.a[u][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                sa[i] = p.sa[r0 + g + (t & 1) * 8][u];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint16_t raw = p.b[u][warp][j * 32 + lane];
                const uint32_t b0 = df2_bits8_to_e2m1x8(raw & 0xFFu);
                const uint32_t b1 = df2_bits8_to_e2m1x8(raw >> 8);
                const uint8_t s8 = reinterpret_cast<const uint8_t*>(p.sb[u][warp])[j * 8 + g];
                const uint32_t sb = static_cast<uint32_t>(s8) * 0x01010101u;
#pragma unroll
                for (int i = 0; i < MT; ++i) mma4::mma_fp4(acc[i][j], a[i], b0, b1, sa[i], sb);
            }
        }
    }
    qmm_frag::wait<0>();

    const int v_warp0 = (nt64_0 + warp) * 64;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int row0 = i * 16 + g, row1 = row0 + 8;
        const float ra0 = (row0 < M) ? row_act[row0] * gscale : 0.0f;
        const float ra1 = (row1 < M) ? row_act[row1] * gscale : 0.0f;
        float mx0 = -1e30f, mx1 = -1e30f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = v_warp0 + j * 8 + t * 2;
            if (col >= V_real) continue;
            if (row0 < M) {
                const float v0 = acc[i][j][0] * ra0;
                const float v1 = (col + 1 < V_real) ? (acc[i][j][1] * ra0) : -65504.0f;
                mx0 = fmaxf(mx0, v0);
                if (col + 1 < V_real) mx0 = fmaxf(mx0, v1);
                if (col + 1 < V_real && (V_real & 1) == 0) {
                    *reinterpret_cast<__half2*>(scores + static_cast<size_t>(row0) * V_real + col) =
                        __floats2half2_rn(fminf(fmaxf(v0, -65504.0f), 65504.0f), fminf(fmaxf(v1, -65504.0f), 65504.0f));
                } else {
                    scores[static_cast<size_t>(row0) * V_real + col] = __float2half_rn(fminf(fmaxf(v0, -65504.0f), 65504.0f));
                    if (col + 1 < V_real) scores[static_cast<size_t>(row0) * V_real + col + 1] = __float2half_rn(fminf(fmaxf(v1, -65504.0f), 65504.0f));
                }
            }
            if (row1 < M) {
                const float v2 = acc[i][j][2] * ra1;
                const float v3 = (col + 1 < V_real) ? (acc[i][j][3] * ra1) : -65504.0f;
                mx1 = fmaxf(mx1, v2);
                if (col + 1 < V_real) mx1 = fmaxf(mx1, v3);
                if (col + 1 < V_real && (V_real & 1) == 0) {
                    *reinterpret_cast<__half2*>(scores + static_cast<size_t>(row1) * V_real + col) =
                        __floats2half2_rn(fminf(fmaxf(v2, -65504.0f), 65504.0f), fminf(fmaxf(v3, -65504.0f), 65504.0f));
                } else {
                    scores[static_cast<size_t>(row1) * V_real + col] = __float2half_rn(fminf(fmaxf(v2, -65504.0f), 65504.0f));
                    if (col + 1 < V_real) scores[static_cast<size_t>(row1) * V_real + col + 1] = __float2half_rn(fminf(fmaxf(v3, -65504.0f), 65504.0f));
                }
            }
        }
        // Warp-reduce row max across t = 0..3 -> 1 atomicMax per row per CTA (only 15..30 atomics/CTA!)
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        if (t == 0) {
            if (row0 < M) atomicMax(&sm_rmax[row0], df2_f2u(mx0));
            if (row1 < M) atomicMax(&sm_rmax[row1], df2_f2u(mx1));
        }
    }
    __syncthreads();
    if (tid < M) {
        const uint32_t u = sm_rmax[tid];
        if (u != 0u) atomicMax(&d_rmax[tid], u);
    }
#else
    (void)a_codes; (void)a_scales; (void)row_act; (void)w1_mma4; (void)sb64; (void)gscale;
    (void)scores; (void)d_rmax; (void)M; (void)V_real; (void)V_pad; (void)K;
    __trap();
#endif
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128, 4) tf_mg_df2_head_screen16(
    const uint8_t* __restrict__ a_codes, const uint8_t* __restrict__ a_scales, const float* __restrict__ row_act,
    const uint16_t* __restrict__ w1_mma4, const uint8_t* __restrict__ sb64, float gscale,
    __half* __restrict__ scores, uint32_t* __restrict__ d_rmax, int M, int V_real, int V_pad, int K
) { df2_screen_1bit_impl<16>(a_codes, a_scales, row_act, w1_mma4, sb64, gscale, scores, d_rmax, M, V_real, V_pad, K); }

extern "C" __global__ void __launch_bounds__(128, 4) tf_mg_df2_head_screen32(
    const uint8_t* __restrict__ a_codes, const uint8_t* __restrict__ a_scales, const float* __restrict__ row_act,
    const uint16_t* __restrict__ w1_mma4, const uint8_t* __restrict__ sb64, float gscale,
    __half* __restrict__ scores, uint32_t* __restrict__ d_rmax, int M, int V_real, int V_pad, int K
) { df2_screen_1bit_impl<32>(a_codes, a_scales, row_act, w1_mma4, sb64, gscale, scores, d_rmax, M, V_real, V_pad, K); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_df2_head_screen64(
    const uint8_t* __restrict__ a_codes, const uint8_t* __restrict__ a_scales, const float* __restrict__ row_act,
    const uint16_t* __restrict__ w1_mma4, const uint8_t* __restrict__ sb64, float gscale,
    __half* __restrict__ scores, uint32_t* __restrict__ d_rmax, int M, int V_real, int V_pad, int K
) { df2_screen_1bit_impl<64>(a_codes, a_scales, row_act, w1_mma4, sb64, gscale, scores, d_rmax, M, V_real, V_pad, K); }

// Stage 1.5a: Parallel 4-split histogram over [rmax - 32.0, rmax] (bin width 0.125), reading L2-hot FP16 scores!
// Grid: (out_rows, 4, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_shortlist_hist(
    const __half* __restrict__ scores,
    const uint32_t* __restrict__ d_rmax,
    uint32_t* __restrict__ d_hist,
    int out_rows,
    int V_real
) {
    __shared__ uint32_t sh[256];
    const int m = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    if (m >= out_rows) return;
    sh[tid] = 0u;
    __syncthreads();

    const float rmax = df2_u2f(d_rmax[m]);
    const int v8_tot = V_real >> 3;
    const int v8_per = (v8_tot + gridDim.y - 1) / gridDim.y;
    const int lo = sp * v8_per;
    const int hi = min(lo + v8_per, v8_tot);
    const uint4* row8 = reinterpret_cast<const uint4*>(scores + static_cast<size_t>(m) * V_real);

    constexpr float BIN_INV = 8.0f; // 256 bins cover [rmax - 32.0, rmax]
    for (int i = lo + tid; i < hi; i += 256) {
        const uint4 q = row8[i];
        const __half2* h2 = reinterpret_cast<const __half2*>(&q);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(h2[e]);
            const int b0 = __float2int_rd((rmax - f.x) * BIN_INV);
            const int b1 = __float2int_rd((rmax - f.y) * BIN_INV);
            if (b0 >= 0 && b0 < 256) atomicAdd(&sh[b0], 1u);
            if (b1 >= 0 && b1 < 256) atomicAdd(&sh[b1], 1u);
        }
    }
    __syncthreads();
    if (sh[tid] != 0u) atomicAdd(&d_hist[m * 256 + tid], sh[tid]);
}

// Stage 1.5b: Parallel 4-split bitset marking using exact global histogram cutoff K1_want (FP16 scores)!
// Grid: (out_rows, 4, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_shortlist_mark(
    const __half* __restrict__ scores,
    const uint32_t* __restrict__ d_rmax,
    const uint32_t* __restrict__ d_hist,
    uint32_t* __restrict__ bitset,
    int out_rows,
    int V_real,
    int K1_want
) {
    __shared__ float sm_thr;
    const int m = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (m >= out_rows) return;
    if (tid == 0) {
        const float rmax = df2_u2f(d_rmax[m]);
        const uint32_t* h = d_hist + m * 256;
        uint32_t cum = 0u;
        int cut = 255;
        for (int b = 0; b < 256; ++b) {
            cum += h[b];
            if (cum >= static_cast<uint32_t>(K1_want)) { cut = b; break; }
        }
        sm_thr = rmax - static_cast<float>(cut + 1) * 0.125f;
    }
    __syncthreads();
    const float thr = sm_thr;

    const int n_words = (V_real + 31) >> 5;
    const int w_per = (n_words + gridDim.y - 1) / gridDim.y;
    const int w_lo = sp * w_per;
    const int w_hi = min(w_lo + w_per, n_words);
    const __half* row = scores + static_cast<size_t>(m) * V_real;

    for (int w = w_lo + warp; w < w_hi; w += 8) {
        const int v = (w << 5) + lane;
        const bool keep = (v < V_real) && (__half2float(row[v]) >= thr);
        const uint32_t mask = __ballot_sync(0xffffffffu, keep);
        if (lane == 0 && mask != 0u) atomicOr(&bitset[w], mask);
    }
}

// Stage 1.5c: Compact bitset -> shortlist_ids[0..U) and auto-clear bitset for next round!
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_shortlist_compact(
    uint32_t* __restrict__ bitset,
    uint32_t* __restrict__ shortlist_ids,
    uint32_t* __restrict__ d_count,
    int n_words,
    int max_u
) {
    __shared__ uint32_t sm_tot;
    const int tid = threadIdx.x;
    if (tid == 0) sm_tot = 0u;
    __syncthreads();
    for (int w = tid; w < n_words; w += 256) {
        uint32_t bits = bitset[w];
        if (bits != 0u) {
            bitset[w] = 0u;
            const int cnt = __popc(bits);
            const uint32_t off = atomicAdd(&sm_tot, static_cast<uint32_t>(cnt));
            uint32_t pos = off;
            while (bits != 0u) {
                const int b = __ffs(bits) - 1;
                bits &= bits - 1;
                if (pos < static_cast<uint32_t>(max_u)) shortlist_ids[pos] = static_cast<uint32_t>((w << 5) + b);
                ++pos;
            }
        }
    }
    __syncthreads();
    if (tid == 0) *d_count = min(sm_tot, static_cast<uint32_t>(max_u));
}

namespace {

template <int BM, int STAGES>
__device__ __forceinline__ void df2_head_exact_shortlist_impl(
    const __nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w,
    const uint8_t* __restrict__ bs,
    float scale,
    const uint32_t* __restrict__ shortlist_ids,
    const uint32_t* __restrict__ d_count,
    float* __restrict__ out_short,
    int out_rows,
    int K_in,
    int block_stride,
    int max_u
) {
    using namespace qmm_frag;
    const uint32_t U = *d_count;
    const int u0 = blockIdx.x * 64;
    if (static_cast<uint32_t>(u0) >= U) return;

    constexpr int GS = 64, THREADS = 128;
    constexpr int MT = BM / 16, NT = 2;
    constexpr int ROW = GS * 2, CHUNKS = ROW / 16;
    constexpr int SX = BM * ROW;
    constexpr int STAGE = (SX + 127) / 128 * 128;
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int KG_in = K_in / GS;

    __shared__ __align__(128) unsigned char abuf[STAGES * STAGE];
    __shared__ uint32_t sm_v[64];
    if (tid < 64) {
        const uint32_t idx = static_cast<uint32_t>(u0 + tid);
        sm_v[tid] = (idx < U) ? shortlist_ids[idx] : 0u;
    }
    __syncthreads();

    const uint2* wptr[NT];
    const uint32_t* sptr[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int col = wn * 16 + j * 8 + g;
        const uint32_t v = sm_v[col];
        const size_t nt64 = v >> 6;
        const int loc = v & 63;
        const int jj = loc >> 3;
        const int gg = loc & 7;
        wptr[j] = reinterpret_cast<const uint2*>(w) + (nt64 * KG_in) * 256 + jj * 32 + gg * 4 + t;
        sptr[j] = reinterpret_cast<const uint32_t*>(bs) + (nt64 * KG_in) * 64 + loc;
    }

    auto stage = [&](int s) { return abuf + s * STAGE; };
    auto load_a = [&](int s, int kg) {
        unsigned char* p = stage(s);
        for (int c = tid; c < BM * CHUNKS; c += THREADS) {
            const int r = c / CHUNKS, ch = c % CHUNKS;
            const bool valid = r < out_rows;
            const int r_in = valid
                ? ((block_stride > 1) ? ((r / (block_stride - 1)) * block_stride + 1 + (r % (block_stride - 1))) : r)
                : 0;
            cp16z(p + r * ROW + swz<CHUNKS>(r, ch) * 16,
                  x + static_cast<size_t>(r_in) * K_in + kg * GS + ch * 8, valid);
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { if (s < KG_in) load_a(s, s); commit(); }

    for (int kg = 0; kg < KG_in; ++kg) {
        wait<STAGES - 2>();
        __syncthreads();
        const int nxt = kg + STAGES - 1;
        if (nxt < KG_in) load_a(nxt % STAGES, nxt);
        commit();
        const unsigned char* p = stage(kg % STAGES);
        uint2 wq[NT];
        uint32_t sv[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            wq[j] = __ldg(wptr[j] + static_cast<size_t>(kg) * 256);
            const uint32_t b4 = __ldg(sptr[j] + static_cast<size_t>(kg) * 64);
            const uint32_t s01 = tf_common::fp8pair_unit(b4, 0x7B807B80u);
            const uint32_t s23 = tf_common::fp8pair_unit(b4 >> 16, 0x7B807B80u);
            sv[j][0] = __byte_perm(s01, 0u, 0x1010u);
            sv[j][1] = __byte_perm(s01, 0u, 0x3232u);
            sv[j][2] = __byte_perm(s23, 0u, 0x1010u);
            sv[j][3] = __byte_perm(s23, 0u, 0x3232u);
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t b[NT][2];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const uint32_t word = kt < 2 ? wq[j].x : wq[j].y;
                const uint32_t v = (kt & 1) ? (word >> 8) : word;
                const uint32_t sel = (v & 0x77u) | ((v >> 8) & 0x7700u);
                const uint32_t lo = __byte_perm(0xC0800000u, 0xC0804000u, sel);
                const uint32_t hi = __byte_perm(0x3F3F3F00u, 0x40404040u, sel);
                const uint32_t b0 = __byte_perm(lo, hi, 0x6240u) | ((v << 12) & 0x80008000u);
                const uint32_t b1 = __byte_perm(lo, hi, 0x7351u) | ((v << 8) & 0x80008000u);
                asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(b[j][0]) : "r"(b0), "r"(sv[j][kt]));
                asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(b[j][1]) : "r"(b1), "r"(sv[j][kt]));
            }
            const int ch = kt * 2 + (lane >> 4);
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                uint32_t a[4];
                const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldmatrix4(a, p + r * ROW + swz<CHUNKS>(r, ch) * 16);
#pragma unroll
                for (int j = 0; j < NT; ++j) mma(acc[i][j], a, b[j][0], b[j][1]);
            }
        }
    }
    wait<0>();

#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = u0 + wn * 16 + j * 8 + t * 2;
            if (static_cast<uint32_t>(col) >= U) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = i * 16 + g + h * 8;
                if (row >= out_rows) continue;
                float* dst = out_short + static_cast<size_t>(row) * max_u + col;
                dst[0] = acc[i][j][2 * h] * scale;
                if (static_cast<uint32_t>(col + 1) < U) dst[1] = acc[i][j][2 * h + 1] * scale;
            }
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_df2_head_exact_shortlist16(
    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, const uint32_t* __restrict__ shortlist_ids, const uint32_t* __restrict__ d_count,
    float* __restrict__ out_short, int out_rows, int K_in, int block_stride, int max_u
) { df2_head_exact_shortlist_impl<16, 4>(x, w, bs, scale, shortlist_ids, d_count, out_short, out_rows, K_in, block_stride, max_u); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_df2_head_exact_shortlist32(
    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, const uint32_t* __restrict__ shortlist_ids, const uint32_t* __restrict__ d_count,
    float* __restrict__ out_short, int out_rows, int K_in, int block_stride, int max_u
) { df2_head_exact_shortlist_impl<32, 4>(x, w, bs, scale, shortlist_ids, d_count, out_short, out_rows, K_in, block_stride, max_u); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_df2_head_exact_shortlist64(
    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, const uint32_t* __restrict__ shortlist_ids, const uint32_t* __restrict__ d_count,
    float* __restrict__ out_short, int out_rows, int K_in, int block_stride, int max_u
) { df2_head_exact_shortlist_impl<64, 3>(x, w, bs, scale, shortlist_ids, d_count, out_short, out_rows, K_in, block_stride, max_u); }
// Stage 3: Exact top-k64 over U shortlisted columns (L2-hot!) with out_mult/softcap -> writes vals & ids!
// Grid: (out_rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_topk_shortlist(
    const float* __restrict__ out_short,
    const uint32_t* __restrict__ shortlist_ids,
    const uint32_t* __restrict__ d_count,
    int out_rows,
    int k_want,
    int max_u,
    float out_mult,
    float softcap,
    float* __restrict__ vals,
    uint32_t* __restrict__ ids
) {
    __shared__ float bv[512];
    __shared__ uint32_t bi[512];
    __shared__ int bn;
    __shared__ float sm_cut;
    __shared__ uint32_t sm_id_cut;
    __shared__ int nonfinite;

    const int r_out = blockIdx.x;
    const int t = threadIdx.x;
    if (r_out >= out_rows) return;

    const int U = min(static_cast<int>(*d_count), max_u);
    const float* x = out_short + static_cast<size_t>(r_out) * max_u;

    if (t == 0) {
        bn = 0;
        sm_cut = -CUDART_INF_F;
        sm_id_cut = 0x7fffffffu;
        nonfinite = 0;
    }
    __syncthreads();

    auto compact = [&]() {
        int cur = min(bn, 512);
        if (t >= cur) { bv[t] = -CUDART_INF_F; bi[t] = 0x7fffffffu; }
        if (t + 256 >= cur) { bv[t + 256] = -CUDART_INF_F; bi[t + 256] = 0x7fffffffu; }
        __syncthreads();
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int i = (pass == 0) ? t : (t + 256);
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const bool desc = ((i & k) == 0);
                        const float va = bv[i], vb = bv[ixj];
                        const uint32_t ia = bi[i], ib = bi[ixj];
                        const bool a_better = (va > vb) || (va == vb && ia < ib);
                        if (desc ? !a_better : a_better) {
                            bv[i] = vb; bi[i] = ib;
                            bv[ixj] = va; bi[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (t == 0) {
            bn = min(cur, k_want);
            if (cur >= k_want) {
                sm_cut = bv[k_want - 1];
                sm_id_cut = bi[k_want - 1];
            }
        }
        __syncthreads();
    };

    const int seed_end = min(256, U);
    if (t < seed_end) {
        const float val = x[t];
        if (!isfinite(val)) nonfinite = 1;
        bv[t] = val;
        bi[t] = shortlist_ids[t];
    } else {
        bv[t] = -CUDART_INF_F;
        bi[t] = 0x7fffffffu;
    }
    if (t == 0) bn = seed_end;
    __syncthreads();
    compact();

    float reg_cut = sm_cut;
    uint32_t reg_id_cut = sm_id_cut;
    for (int base = seed_end; base < U; base += 256) {
        const int i = base + t;
        const bool valid = (i < U);
        float v = -CUDART_INF_F;
        uint32_t id = 0x7fffffffu;
        bool take = false;
        if (valid) {
            v = x[i];
            id = shortlist_ids[i];
            if (!isfinite(v)) nonfinite = 1;
            else take = (v > reg_cut) || (v == reg_cut && id < reg_id_cut);
        }
        if (__syncthreads_or(take)) {
            if (take) {
                const int pos = atomicAdd(&bn, 1);
                if (pos < 512) { bv[pos] = v; bi[pos] = id; }
            }
            __syncthreads();
            if (bn >= 256) {
                compact();
                reg_cut = sm_cut;
                reg_id_cut = sm_id_cut;
            }
        }
    }
    compact();

    const size_t dst_off = static_cast<size_t>(r_out) * k_want;
    if (nonfinite) {
        if (t < k_want) {
            vals[dst_off + t] = -CUDART_INF_F;
            ids[dst_off + t] = 0xffffffffu;
        }
    } else if (t < k_want) {
        const float inv_cap = (softcap > 0.0f) ? (out_mult / softcap) : 0.0f;
        const float sc = (softcap > 0.0f) ? (softcap * tanhf(bv[t] * inv_cap)) : (bv[t] * out_mult);
        vals[dst_off + t] = sc;
        ids[dst_off + t] = bi[t];
    }
}
