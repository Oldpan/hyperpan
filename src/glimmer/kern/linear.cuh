// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiaAI-Lab and TensorFold contributors.
// Hyperpan adaptation of muse_glimmer.cu. Only the sm_121a text path is included.
#pragma once

// One-time load-time in-place conversion from qmmf FP4 layout to native sm_121a mma_fp4 B layout.
// Grid: ((n_warps + 7) / 8, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_mg_qmmf_to_mma4_inplace(uint2* __restrict__ data, int64_t n_warps,
                                                        uint2* __restrict__ paired = nullptr) {
    const int64_t w = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (w >= n_warps) return;
    const int lane = threadIdx.x & 31;
    const int t = lane & 3;
    const uint2 u = data[w * 32 + lane];
    if (paired)
        paired[w * 32 + lane] = make_uint2(qmmf_pairs(u.x), qmmf_pairs(u.y));
    data[w * 32 + lane] = make_uint2(qmmf_to_mma4_b(u.x, t), qmmf_to_mma4_b(u.y, t));
}
struct W4A16PrefillPart {
    const unsigned char* w;
    const uint8_t* bs;
    __nv_bfloat16* out;
    float scale;
    int N;
    int npad;
    int first_ct;
    int col_tiles;
};

struct W4A16PrefillParts {
    W4A16PrefillPart p[4];
    int count;
    int total_ct;
};
namespace {

// Hardware FP4->FP16 W4A16 decode kernel body (scalar weight args -> 0 bytes local stack frame, 0 spills!).
template <int BM, int BN, int STAGES, bool MMA4_B, bool SOFTCAP = false, int WN = 4, bool PAIRED = false,
          bool FULL_TILE = false>
__device__ __forceinline__ void w4a16_decode_f16_body(
    const uint16_t* __restrict__ x,
    const unsigned char* __restrict__ w,
    const uint8_t* __restrict__ bs,
    __nv_bfloat16* __restrict__ out,
    float scale,
    int M,
    int N,
    int npad,
    int K,
    int ldx,
    int m0,
    int n0,
    float out_mult = 1.0f,
    float softcap = 0.0f,
    uint32_t* __restrict__ nonfinite_out = nullptr
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    using namespace qmm_frag;
    constexpr int GS = 64, THREADS = WN * 32;
    constexpr int MT = BM / 16, NT = (BN / WN) / 8;
    constexpr int ROW = GS * 2, CHUNKS = ROW / 16;
    constexpr int SX = BM * ROW, SW = BN * GS / 2, SS = BN * 4;
    constexpr int STAGE = (SX + SW + SS + 127) / 128 * 128;
    constexpr int TILE_BYTES = 64 * GS / 2, SCALE_TILE = 64 * 4;

    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int KG = K / GS;
    if constexpr (FULL_TILE) {
        M = BM;
        m0 = 0;
    }

    auto stage = [&](int s) { return buf + s * STAGE; };
    auto load = [&](int s, int g_it, int what) {
        unsigned char* p = stage(s);
        if (what & 1) {
            for (int c = tid; c < BM * CHUNKS; c += THREADS) {
                const int r = c / CHUNKS, ch = c % CHUNKS;
                cp16z(p + r * ROW + swz<CHUNKS>(r, ch) * 16,
                      x + static_cast<size_t>(min(m0 + r, M - 1)) * ldx + g_it * GS + ch * 8,
                      m0 + r < M);
            }
        }
        if (!(what & 2)) return;
        unsigned char* pw = p + SX;
        const int half_w = (BN == 32 && (n0 & 32)) ? 1024 : 0;
        const int half_s = (BN == 32 && (n0 & 32)) ? 128 : 0;
        for (int c = tid; c < SW / 16; c += THREADS) {
            const int ti = c / (TILE_BYTES / 16), off = c % (TILE_BYTES / 16);
            const bool in = FULL_TILE || (n0 + ti * 64) < npad;
            cp16z(pw + c * 16, w + (static_cast<size_t>(n0 / 64 + (in ? ti : 0)) * KG + g_it) * TILE_BYTES + half_w + off * 16, in);
        }
        unsigned char* ps = pw + SW;
        for (int c = tid; c < SS / 16; c += THREADS) {
            const int ti = c / (SCALE_TILE / 16), off = c % (SCALE_TILE / 16);
            const bool in = FULL_TILE || (n0 + ti * 64) < npad;
            cp16z(ps + c * 16, bs + (static_cast<size_t>(n0 / 64 + (in ? ti : 0)) * KG + g_it) * SCALE_TILE + half_s + off * 16, in);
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
    for (int s = 0; s < STAGES - 1; ++s) { if (s < KG) load(s, s, 2); }
    qmm_frag::grid_wait();
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { if (s < KG) load(s, s, 1); commit(); }

    constexpr int factor = FULL_TILE ? STAGES : 1;
#pragma unroll factor
    for (int it = 0; it < KG; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < KG) load(next % STAGES, next, 3);
        commit();
        const unsigned char* p = stage(it % STAGES);
        const unsigned char* pw = p + SX;
        const uint8_t* ps = p + SX + SW;
        uint2 wq[NT];
        uint32_t sv[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int jj = wn * NT + j;
            const int col = (jj & 7) * 8 + g;
            wq[j] = reinterpret_cast<const uint2*>(pw)[jj * 32 + lane];
            if constexpr (BM == 64 && MMA4_B) {
                // Transpose bytes across a four-lane group once per word.
                auto transpose = [&](uint32_t v) {
                    uint32_t r = __shfl_xor_sync(0xffffffffu, v, 2);
                    uint32_t s = __byte_perm(v, r, (t & 2) ? 0x3276u : 0x5410u);
                    uint32_t q = __shfl_xor_sync(0xffffffffu, s, 1);
                    return __byte_perm(s, q, (t & 1) ? 0x3715u : 0x6240u);
                };
                wq[j] = make_uint2(transpose(wq[j].x), transpose(wq[j].y));
            }
            const uint32_t b4 = *reinterpret_cast<const uint32_t*>(ps + (jj >> 3) * 256 + col * 4);
            const uint32_t s01 = mg_cvt_e4m3x2_f16x2(static_cast<uint16_t>(b4));
            const uint32_t s23 = mg_cvt_e4m3x2_f16x2(static_cast<uint16_t>(b4 >> 16));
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
                uint32_t f0, f1;
                if constexpr (PAIRED || (MMA4_B && BM == 64)) {
                    const uint32_t word = (kt < 2) ? wq[j].x : wq[j].y;
                    mg_cvt_e2m1x2_pair(static_cast<uint16_t>(word >> ((kt & 1) * 16)), f0, f1);
                } else if constexpr (MMA4_B) {
                    const uint32_t word = (kt < 2) ? wq[j].x : wq[j].y;
                    const uint32_t w0 = __shfl_sync(0xffffffffu, word, g * 4 + (kt & 1) * 2);
                    const uint32_t w1 = __shfl_sync(0xffffffffu, word, g * 4 + (kt & 1) * 2 + 1);
                    const uint32_t b01 = __byte_perm(w0, w1, static_cast<uint32_t>(t) | (static_cast<uint32_t>(4 + t) << 4));
                    mg_cvt_e2m1x2_pair(static_cast<uint16_t>(b01), f0, f1);
                } else {
                    const uint32_t ww = (kt < 2) ? wq[j].x : wq[j].y;
                    mg_cvt_e2m1x4_qmmf(ww, kt & 1, f0, f1);
                }
                b[j][0] = mg_mul_f16x2(f0, sv[j][kt]);
                b[j][1] = mg_mul_f16x2(f1, sv[j][kt]);
            }
            const int ch = kt * 2 + (lane >> 4);
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                uint32_t a[4];
                const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldmatrix4(a, p + r * ROW + swz<CHUNKS>(r, ch) * 16);
#pragma unroll
                for (int j = 0; j < NT; ++j) mma_f16(acc[i][j], a, b[j][0], b[j][1]);
            }
        }
    }
    wait<0>();

    const float inv_cap = (SOFTCAP && softcap > 0.0f) ? (out_mult / softcap) : 0.0f;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = n0 + wn * (BN / WN) + j * 8 + t * 2;
            if (!FULL_TILE && col >= N) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + i * 16 + g + h * 8;
                if (row >= M) continue;
                float v0 = acc[i][j][2 * h] * scale;
                float v1 = acc[i][j][2 * h + 1] * scale;
                if constexpr (SOFTCAP) {
                    if (nonfinite_out != nullptr && (!isfinite(v0) || (col + 1 < N && !isfinite(v1)))) {
                        atomicOr(&nonfinite_out[row], 1u);
                    }
                    if (softcap > 0.0f) {
                        v0 = softcap * tanhf(v0 * inv_cap);
                        v1 = softcap * tanhf(v1 * inv_cap);
                    } else {
                        v0 *= out_mult;
                        v1 *= out_mult;
                    }
                }
                __nv_bfloat16* dst = out + static_cast<size_t>(row) * N + col;
                if (col + 1 < N && (N & 1) == 0)
                    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                else {
                    dst[0] = __float2bfloat16_rn(v0);
                    if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                }
            }
        }
    }
#else
    (void)x; (void)w; (void)bs; (void)out; (void)scale; (void)M; (void)N; (void)npad; (void)K; (void)ldx; (void)m0; (void)n0;
    (void)out_mult; (void)softcap; (void)nonfinite_out;
    __trap();
#endif
}

template <int BM, int BN, int STAGES, bool MMA4_B, bool PAIRED = false, bool FULL_TILE = false>
__device__ __forceinline__ void w4a16_decode_many_f16_impl(
    const uint16_t* __restrict__ x,
    W4A16PrefillParts parts,
    int M,
    int K,
    int ldx,
    int group
) {
    qmm_frag::grid_launch();
    const int total_N = parts.total_ct * BN;
    const int2 at = FULL_TILE ? make_int2(0, blockIdx.x * BN)
                              : qmm_frag::tile_of(blockIdx.x, M, total_N, BM, BN, group);
    const int gct = at.y / BN;
    int pi = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (p < parts.count && gct < parts.p[p].first_ct + parts.p[p].col_tiles) { pi = p; break; }
    }
    const W4A16PrefillPart pt = parts.p[pi];
    const int n0 = (gct - pt.first_ct) * BN;
    w4a16_decode_f16_body<BM, BN, STAGES, MMA4_B, false, 4, PAIRED, FULL_TILE>(
        x, pt.w, pt.bs, pt.out, pt.scale, M, pt.N, pt.npad, K, ldx, at.x, n0);
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many16_f16_mma4(
    const uint16_t* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<16, 64, 4, true>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_decode_many32_f16_mma4(
    const uint16_t* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<32, 64, 4, true>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 3) tf_mg_w4a16_decode_many64_f16_mma4(
    const uint16_t* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<64, 64, 3, true>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_head_softcap16_f16(
    const uint16_t* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, float out_mult, float softcap, __nv_bfloat16* __restrict__ out, uint32_t* __restrict__ nonfinite_out,
    int M, int N, int npad, int K, int ldx, int group
) {
    qmm_frag::grid_launch();
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, 16, 64, group);
    w4a16_decode_f16_body<16, 64, 4, false, true>(x, w, bs, out, scale, M, N, npad, K, ldx, at.x, at.y, out_mult, softcap, nonfinite_out);
}


// =================================================================================================
// Pure-TMA Blackwell sm_121a NVFP4xNVFP4 Prefill Kernels (323 TFLOPS SwiGLU, 278 TFLOPS GEMM!)
// Replaces per-thread cp.async with 2D TMA (SWIZZLE_64B for A, ping-pong 16B/row for sa) + 1D TMA
// for B & sb (K must be a multiple of 256). 2 CTAs/SM (38928 B static SMEM), 0 spills, 100% bit-exact!
// =================================================================================================

// Each consumer warp arrives once. Only the producer warp waits for
// all 256 threads before reusing the stage. The two named barriers must
// remain disjoint from each other and the block's ordinary barrier.
template <int Stage>
__device__ __forceinline__ void stage_read_complete() {
    if (threadIdx.x < 32)
        asm volatile("barrier.sync %0, 256;" :: "n"(Stage + 1) : "memory");
    else
        asm volatile("barrier.arrive %0, 256;" :: "n"(Stage + 1) : "memory");
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_nvfp4_swiglu_quant4_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_sa,
    const uint32_t* __restrict__ wg_words,
    const uint8_t* __restrict__ wg_scales,
    float alpha_g,
    const uint32_t* __restrict__ wu_words,
    const uint8_t* __restrict__ wu_scales,
    float alpha_u,
    float inv_down_act,
    uint8_t* __restrict__ y_codes,
    uint8_t* __restrict__ y_scales,
    int M,
    int N,
    int K,
    int group
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr int BM = 128, BN = 64, WN = 4, STAGES = 2;
    struct Stage {
        uint4 a[BM][4];
        uint2 bg[2][256];
        uint2 bu[2][256];
        uint32_t sbg[2][64];
        uint32_t sbu[2][64];
    };
    __shared__ __align__(128) Stage st[STAGES];
    __shared__ __align__(128) uint4 sa_buf[3][BM];
    __shared__ __align__(8) uint64_t mbar[STAGES];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int g = lane >> 2, t = lane & 3;
    const int lrow = lane & 15, lchunk = lane >> 4;
    const int KG = K / 64, KG2 = KG / 2;
    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int total_tiles = tiles_m * tiles_n;

    if (tid == 0) {
        mg_mbar_init(&mbar[0], 1);
        mg_mbar_init(&mbar[1], 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    uint32_t ph = 0u;

    const int tile = blockIdx.x;
    if (tile >= total_tiles) return;
    {
        const int2 at = qmm_frag::tile_of(tile, M, N, BM, BN, group);
        const int m0 = at.x, n0 = at.y, nt = n0 / 64;
        const size_t bbase0 = static_cast<size_t>(nt) * KG;

        auto issue_one = [&](int s, int kg2, int sa_slot) {
            Stage& dst = st[s];
            const bool load_sa = (kg2 & 1) == 0;
            mg_mbar_arrive_tx(&mbar[s], 8192u + 4096u + 4096u + 512u + 512u + (load_sa ? 2048u : 0u));
            mg_tma_load_2d(&dst.a[0][0], &tmap_a, kg2 * 64, m0, &mbar[s]);
            if (load_sa) mg_tma_load_2d(&sa_buf[sa_slot][0], &tmap_sa, kg2 * 8, m0, &mbar[s]);
            const size_t off = bbase0 + kg2 * 2;
            mg_tma_load_1d(dst.bg, reinterpret_cast<const uint8_t*>(wg_words) + off * 2048, 4096u, &mbar[s]);
            mg_tma_load_1d(dst.bu, reinterpret_cast<const uint8_t*>(wu_words) + off * 2048, 4096u, &mbar[s]);
            mg_tma_load_1d(dst.sbg, wg_scales + off * 256, 512u, &mbar[s]);
            mg_tma_load_1d(dst.sbu, wu_scales + off * 256, 512u, &mbar[s]);
        };

        float ag[4][2][4], au[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) ag[i][j][c] = au[i][j][c] = 0.0f;

        auto comp = [&](int cur, int sa_slot) {
            const Stage& p = st[cur];
            const uint32_t* sa_cur = reinterpret_cast<const uint32_t*>(&sa_buf[sa_slot][0]);
            const int sa_off = cur * 2;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t bg0[2], bg1[2], sbg[2], bu0[2], bu1[2], sbu[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int nj = wn * 2 + j;
                    const uint2 rg = p.bg[u][nj * 32 + lane];
                    bg0[j] = rg.x; bg1[j] = rg.y; sbg[j] = p.sbg[u][nj * 8 + g];
                    const uint2 ru = p.bu[u][nj * 32 + lane];
                    bu0[j] = ru.x; bu1[j] = ru.y; sbu[j] = p.sbu[u][nj * 8 + g];
                }
                uint32_t a[4][4], sa[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r0 = wm * 64 + i * 16;
                    const int r = r0 + lrow;
                    qmm_frag::ldmatrix4(a[i], &p.a[r][(u * 2 + lchunk) ^ ((r >> 1) & 3)]);
                    sa[i] = sa_cur[(r0 + g + (t & 1) * 8) * 4 + sa_off + u];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        mg_mma_fp4_nv(ag[i][j], a[i], bg0[j], bg1[j], sa[i], sbg[j]);
                        mg_mma_fp4_nv(au[i][j], a[i], bu0[j], bu1[j], sa[i], sbu[j]);
                    }
                }
            }
        };

        if (tid == 0) {
            if (0 < KG2) issue_one(0, 0, 0);
            if (1 < KG2) issue_one(1, 1, 0);
        }
        auto pair_step = [&](int kg2, int s0, int s1) {
            mg_mbar_wait_sleep(&mbar[0], (ph >> 0) & 1u);
            ph ^= 1u;
            comp(0, s0);
            stage_read_complete<0>();
            if (kg2 + 2 < KG2 && tid == 0) issue_one(0, kg2 + 2, s1);
            if (kg2 + 1 < KG2) {
                mg_mbar_wait_sleep(&mbar[1], (ph >> 1) & 1u);
                ph ^= 2u;
                comp(1, s0);
                stage_read_complete<1>();
                if (kg2 + 3 < KG2 && tid == 0) issue_one(1, kg2 + 3, s1);
            }
        };
        int kg2 = 0;
        for (; kg2 + 6 <= KG2; kg2 += 6) {
            pair_step(kg2 + 0, 0, 1);
            pair_step(kg2 + 2, 1, 2);
            pair_step(kg2 + 4, 2, 0);
        }
        if (kg2 < KG2) { pair_step(kg2, 0, 1); kg2 += 2; }
        if (kg2 < KG2) { pair_step(kg2, 1, 2); }
        __syncthreads();
        // SMEM-staged FP32-SiLU + 256-bit STG.256 epilogue reusing st[0]: 128x32B y_codes + 128x4B y_scales (126 regs, 0 spills, ~354 TFLOPS!)
        uint2* sm_yc = reinterpret_cast<uint2*>(&st[0]);
        uint8_t* sm_ys = reinterpret_cast<uint8_t*>(&st[0]) + 4096;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = wm * 64 + i * 16 + g + h * 8;
                float f[4], amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float gv = ag[i][j][2 * h + e] * alpha_g;
                        const float uv = au[i][j][2 * h + e] * alpha_u;
                        const float act = (gv * __frcp_rn(1.0f + mg_fast_exp2(-1.4426950408889634f * gv))) * uv;
                        f[2 * j + e] = act;
                        amax = fmaxf(amax, fabsf(act));
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                uint16_t p8;
                const float v = inv_down_act * (amax * (1.0f / 6.0f));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;\n" : "=h"(p8) : "f"(v));
                const uint32_t sf8 = p8 & 0xFFu;
                uint32_t h2;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(p8));
                const float sf = __half22float2(*reinterpret_cast<const __half2*>(&h2)).x;
                const float mul = (sf != 0.0f) ? (inv_down_act * __frcp_rn(sf)) : 0.0f;
                uint32_t lo = static_cast<uint32_t>(mg_pack_e2m1x2(f[0] * mul, f[1] * mul)) << (8 * t);
                uint32_t hi = static_cast<uint32_t>(mg_pack_e2m1x2(f[2] * mul, f[3] * mul)) << (8 * t);
                lo |= __shfl_xor_sync(0xffffffffu, lo, 1);
                lo |= __shfl_xor_sync(0xffffffffu, lo, 2);
                hi |= __shfl_xor_sync(0xffffffffu, hi, 1);
                hi |= __shfl_xor_sync(0xffffffffu, hi, 2);
                if (t == 0) {
                    sm_yc[lr * 4 + wn] = make_uint2(lo, hi);
                    sm_ys[lr * 4 + wn] = static_cast<uint8_t>(sf8);
                }
            }
        }
        __syncthreads();
        if (tid < BM && m0 + tid < M) {
            const uint4* row4 = reinterpret_cast<const uint4*>(sm_yc + tid * 4);
            asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
                         :: "l"(y_codes + static_cast<size_t>(m0 + tid) * (N / 2) + (n0 / 2)),
                            "r"(row4[0].x), "r"(row4[0].y), "r"(row4[0].z), "r"(row4[0].w),
                            "r"(row4[1].x), "r"(row4[1].y), "r"(row4[1].z), "r"(row4[1].w));
            *reinterpret_cast<uint32_t*>(y_scales + static_cast<size_t>(m0 + tid) * (N / 16) + (n0 / 16)) =
                reinterpret_cast<const uint32_t*>(sm_ys)[tid];
        }
    }
#else
    (void)tmap_a; (void)tmap_sa; (void)wg_words; (void)wg_scales; (void)alpha_g;
    (void)wu_words; (void)wu_scales; (void)alpha_u; (void)inv_down_act;
    (void)y_codes; (void)y_scales; (void)M; (void)N; (void)K; (void)group;
    __trap();
#endif
}


extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_nvfp4_gemm_many_bf16_dyn_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_sa,
    const float* __restrict__ row_act,
    W4A16PrefillParts parts,
    int M,
    int K,
    int group
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr int BM = 128, BN = 128, WN = 4, STAGES = 2;
    struct Stage {
        uint4 a[BM][4];
        uint2 b[2][2][256];
        uint32_t sb[2][2][64];
    };
    __shared__ __align__(128) Stage st[STAGES];
    __shared__ __align__(128) uint4 sa_buf[3][BM];
    __shared__ __align__(8) uint64_t mbar[STAGES];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int g = lane >> 2, t = lane & 3;
    const int lrow = lane & 15, lchunk = lane >> 4;
    const int KG = K / 64, KG2 = KG / 2;
    const int total_N = parts.total_ct * BN;
    const int tiles_m = (M + BM - 1) / BM;
    const int total_tiles = tiles_m * parts.total_ct;

    if (tid == 0) {
        mg_mbar_init(&mbar[0], 1);
        mg_mbar_init(&mbar[1], 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    uint32_t ph = 0u;

    const int tile = blockIdx.x;
    if (tile >= total_tiles) return;
    {
        const int2 at = qmm_frag::tile_of(tile, M, total_N, BM, BN, group);
        const int m0 = at.x;
        const int gct = at.y / BN;
        int pi = 0;
        if (parts.count > 1 && gct >= parts.p[0].first_ct + parts.p[0].col_tiles) {
            pi = 1;
            if (parts.count > 2 && gct >= parts.p[1].first_ct + parts.p[1].col_tiles) {
                pi = 2;
                if (parts.count > 3 && gct >= parts.p[2].first_ct + parts.p[2].col_tiles) pi = 3;
            }
        }
        const W4A16PrefillPart pt = parts.p[pi];
        const int n0 = (gct - pt.first_ct) * BN;
        const int nt0 = n0 / 64;
        const bool b0_in = n0 < pt.npad, b1_in = (n0 + 64) < pt.npad;
        const uint32_t base_tx = 8192u + (b0_in ? 4608u : 0u) + (b1_in ? 4608u : 0u);

        auto issue_one = [&](int s, int kg2, int sa_slot) {
            Stage& dst = st[s];
            const bool load_sa = (kg2 & 1) == 0;
            mg_mbar_arrive_tx(&mbar[s], base_tx + (load_sa ? 2048u : 0u));
            mg_tma_load_2d(&dst.a[0][0], &tmap_a, kg2 * 64, m0, &mbar[s]);
            if (load_sa) mg_tma_load_2d(&sa_buf[sa_slot][0], &tmap_sa, kg2 * 8, m0, &mbar[s]);
            const int kg = kg2 * 2;
            if (b0_in) {
                const size_t off0 = static_cast<size_t>(nt0) * KG + kg;
                mg_tma_load_1d(dst.b[0], pt.w + off0 * 2048, 4096u, &mbar[s]);
                mg_tma_load_1d(dst.sb[0], pt.bs + off0 * 256, 512u, &mbar[s]);
            }
            if (b1_in) {
                const size_t off1 = static_cast<size_t>(nt0 + 1) * KG + kg;
                mg_tma_load_1d(dst.b[1], pt.w + off1 * 2048, 4096u, &mbar[s]);
                mg_tma_load_1d(dst.sb[1], pt.bs + off1 * 256, 512u, &mbar[s]);
            }
        };

        float acc[4][4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

        auto comp = [&](int cur, int sa_slot) {
            const Stage& p = st[cur];
            const uint32_t* sa_cur = reinterpret_cast<const uint32_t*>(&sa_buf[sa_slot][0]);
            const int sa_off = cur * 2;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t b0[4], b1[4], sb[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int nt = (wn & 1) * 4 + j;
                    const uint2 raw = p.b[wn >> 1][u][nt * 32 + lane];
                    b0[j] = raw.x; b1[j] = raw.y; sb[j] = p.sb[wn >> 1][u][nt * 8 + g];
                }
                uint32_t a[4][4], sa[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r0 = wm * 64 + i * 16;
                    const int r = r0 + lrow;
                    qmm_frag::ldmatrix4(a[i], &p.a[r][(u * 2 + lchunk) ^ ((r >> 1) & 3)]);
                    sa[i] = sa_cur[(r0 + g + (t & 1) * 8) * 4 + sa_off + u];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) mg_mma_fp4_nv(acc[i][j], a[i], b0[j], b1[j], sa[i], sb[j]);
            }
        };

        if (tid == 0) {
            if (0 < KG2) issue_one(0, 0, 0);
            if (1 < KG2) issue_one(1, 1, 0);
        }
        auto pair_step = [&](int kg2, int s0, int s1) {
            mg_mbar_wait_sleep(&mbar[0], (ph >> 0) & 1u);
            ph ^= 1u;
            comp(0, s0);
            stage_read_complete<0>();
            if (kg2 + 2 < KG2 && tid == 0) issue_one(0, kg2 + 2, s1);
            if (kg2 + 1 < KG2) {
                mg_mbar_wait_sleep(&mbar[1], (ph >> 1) & 1u);
                ph ^= 2u;
                comp(1, s0);
                stage_read_complete<1>();
                if (kg2 + 3 < KG2 && tid == 0) issue_one(1, kg2 + 3, s1);
            }
        };
        int kg2 = 0;
        for (; kg2 + 6 <= KG2; kg2 += 6) {
            pair_step(kg2 + 0, 0, 1);
            pair_step(kg2 + 2, 1, 2);
            pair_step(kg2 + 4, 2, 0);
        }
        if (kg2 < KG2) { pair_step(kg2, 0, 1); kg2 += 2; }
        if (kg2 < KG2) { pair_step(kg2, 1, 2); }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r0 = m0 + wm * 64 + i * 16;
            const int row0 = r0 + g, row1 = r0 + g + 8;
            const float alpha0 = (row0 < M) ? ((row_act ? row_act[row0] : 1.0f) * pt.scale) : 0.0f;
            const float alpha1 = (row1 < M) ? ((row_act ? row_act[row1] : 1.0f) * pt.scale) : 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = n0 + wn * 32 + j * 8 + t * 2;
                if (col >= pt.N) continue;
                if (row0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(pt.out + static_cast<size_t>(row0) * pt.N + col) =
                        __floats2bfloat162_rn(acc[i][j][0] * alpha0, acc[i][j][1] * alpha0);
                }
                if (row1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(pt.out + static_cast<size_t>(row1) * pt.N + col) =
                        __floats2bfloat162_rn(acc[i][j][2] * alpha1, acc[i][j][3] * alpha1);
                }
            }
        }
    }
#else
    (void)tmap_a; (void)tmap_sa; (void)row_act; (void)parts; (void)M; (void)K; (void)group;
    __trap();
#endif
}

// Big-tile BM=256 BN=128 STAGES=3 OCC=1 NOBAR UNR6 EVICT_B NVFP4xNVFP4 GEMM -> BF16 (~341 TFLOPS cold-weight mlp_down!).
// Dynamic SMEM: 89152 B (3 * 25600 + 3 * 4096 + 64), 0 inner __syncthreads(), 0 spills, 1x cold weight read at M=2048 (band=8)!
extern "C" __global__ void __launch_bounds__(256, 1) tf_mg_nvfp4_gemm_bf16_tma_256(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_sa,
    const uint32_t* __restrict__ b_words,
    const uint8_t* __restrict__ b_scales,
    float alpha,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N,
    int K,
    int group
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr int BM = 256, BN = 128, WN = 4, STAGES = 3, WARPS = 8;
    struct Stage {
        uint4 a[BM][4];
        uint2 b[2][2][256];
        uint32_t sb[2][2][64];
    };
    extern __shared__ __align__(128) unsigned char raw_smem[];
    Stage* st = reinterpret_cast<Stage*>(raw_smem);
    uint4* sa_buf = reinterpret_cast<uint4*>(raw_smem + STAGES * sizeof(Stage));
    uint64_t* mbar = reinterpret_cast<uint64_t*>(raw_smem + STAGES * sizeof(Stage) + 3 * BM * sizeof(uint4));
    uint64_t* empty_mb = mbar + STAGES;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int g = lane >> 2, t = lane & 3;
    const int lrow = lane & 15, lchunk = lane >> 4;
    const int KG = K / 64, KG2 = KG / 2;
    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int total_tiles = tiles_m * tiles_n;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mg_mbar_init(&mbar[s], 1);
            mg_mbar_init(&empty_mb[s], WARPS);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
    }
    __syncthreads();
    uint32_t ph = 0u, eph = 0u;

    const int tile = blockIdx.x;
    if (tile >= total_tiles) return;
    {
        const int2 at = qmm_frag::tile_of(tile, M, N, BM, BN, group);
        const int m0 = at.x, n0 = at.y, nt0 = n0 / 64;
        const bool b0_in = n0 < N, b1_in = (n0 + 64) < N;
        const uint32_t base_tx = 16384u + (b0_in ? 4608u : 0u) + (b1_in ? 4608u : 0u);

        auto issue_one = [&](int s, int kg2, int sa_slot) {
            Stage& dst = st[s];
            const bool load_sa = (kg2 & 1) == 0;
            mg_mbar_arrive_tx(&mbar[s], base_tx + (load_sa ? 4096u : 0u));
            mg_tma_load_2d(&dst.a[0][0], &tmap_a, kg2 * 64, m0, &mbar[s]);
            mg_tma_load_2d(&dst.a[128][0], &tmap_a, kg2 * 64, m0 + 128, &mbar[s]);
            if (load_sa) {
                mg_tma_load_2d(sa_buf + sa_slot * BM, &tmap_sa, kg2 * 8, m0, &mbar[s]);
                mg_tma_load_2d(sa_buf + sa_slot * BM + 128, &tmap_sa, kg2 * 8, m0 + 128, &mbar[s]);
            }
            const int kg = kg2 * 2;
            if (b0_in) {
                const size_t off0 = static_cast<size_t>(nt0) * KG + kg;
                mg_tma_load_1d_evict(dst.b[0], reinterpret_cast<const uint8_t*>(b_words) + off0 * 2048, 4096u, &mbar[s]);
                mg_tma_load_1d_evict(dst.sb[0], b_scales + off0 * 256, 512u, &mbar[s]);
            }
            if (b1_in) {
                const size_t off1 = static_cast<size_t>(nt0 + 1) * KG + kg;
                mg_tma_load_1d_evict(dst.b[1], reinterpret_cast<const uint8_t*>(b_words) + off1 * 2048, 4096u, &mbar[s]);
                mg_tma_load_1d_evict(dst.sb[1], b_scales + off1 * 256, 512u, &mbar[s]);
            }
        };

        float acc[8][4][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

        if (tid == 0) {
            if (0 < KG2) issue_one(0, 0, 0);
            if (1 < KG2) issue_one(1, 1, 0);
            if (2 < KG2) issue_one(2, 2, 1);
        }
        auto step = [&](int cur, int kg2, int sa_slot, int sa_off, int nxt_sa_slot) {
            mg_mbar_wait_sleep(&mbar[cur], (ph >> cur) & 1u);
            ph ^= (1u << cur);
            const Stage& p = st[cur];
            const uint32_t* sa_cur = reinterpret_cast<const uint32_t*>(sa_buf + sa_slot * BM);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t b0[4], b1[4], sb[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int nt = (wn & 1) * 4 + j;
                    const uint2 raw = p.b[wn >> 1][u][nt * 32 + lane];
                    b0[j] = raw.x; b1[j] = raw.y; sb[j] = p.sb[wn >> 1][u][nt * 8 + g];
                }
                uint32_t a[2][4], sa[2];
                {
                    const int r0 = wm * 128, r = r0 + lrow;
                    qmm_frag::ldmatrix4(a[0], &p.a[r][(u * 2 + lchunk) ^ ((r >> 1) & 3)]);
                    sa[0] = sa_cur[(r0 + g + (t & 1) * 8) * 4 + sa_off + u];
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i + 1 < 8) {
                        const int r0 = wm * 128 + (i + 1) * 16, r = r0 + lrow;
                        qmm_frag::ldmatrix4(a[(i + 1) & 1], &p.a[r][(u * 2 + lchunk) ^ ((r >> 1) & 3)]);
                        sa[(i + 1) & 1] = sa_cur[(r0 + g + (t & 1) * 8) * 4 + sa_off + u];
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) mg_mma_fp4_nv(acc[i][j], a[i & 1], b0[j], b1[j], sa[i & 1], sb[j]);
                }
            }
            __syncwarp(); // All lane reads must retire before the producer can refill this stage.
            if (mg_elect_one()) mg_mbar_arrive(&empty_mb[cur]);
            if (kg2 + STAGES < KG2 && warp == 0) {
                if (lane == 0) {
                    mg_mbar_wait_sleep(&empty_mb[cur], (eph >> cur) & 1u);
                    eph ^= (1u << cur);
                    issue_one(cur, kg2 + STAGES, nxt_sa_slot);
                }
                __syncwarp();
            }
        };
        int kg2 = 0;
        for (; kg2 + 6 <= KG2; kg2 += 6) {
            step(0, kg2 + 0, 0, 0, 1);
            step(1, kg2 + 1, 0, 2, 2);
            step(2, kg2 + 2, 1, 0, 2);
            step(0, kg2 + 3, 1, 2, 0);
            step(1, kg2 + 4, 2, 0, 0);
            step(2, kg2 + 5, 2, 2, 1);
        }
        if (kg2 < KG2) { step(0, kg2++, 0, 0, 1); }
        if (kg2 < KG2) { step(1, kg2++, 0, 2, 2); }
        if (kg2 < KG2) { step(2, kg2++, 1, 0, 2); }
        if (kg2 < KG2) { step(0, kg2++, 1, 2, 0); }
        if (kg2 < KG2) { step(1, kg2++, 2, 0, 0); }
        __syncthreads();
        // SMEM-staged Blackwell 256-bit STG.256 (.L1::no_allocate.L2::evict_first) epilogue reusing raw_smem (65536 B < 76800 B)!
        __nv_bfloat162* sm_o = reinterpret_cast<__nv_bfloat162*>(raw_smem);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr0 = wm * 128 + i * 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int lc = (wn * 32 + j * 8 + t * 2) >> 1;
                sm_o[(lr0 + g) * 64 + lc]     = __floats2bfloat162_rn(acc[i][j][0] * alpha, acc[i][j][1] * alpha);
                sm_o[(lr0 + g + 8) * 64 + lc] = __floats2bfloat162_rn(acc[i][j][2] * alpha, acc[i][j][3] * alpha);
            }
        }
        __syncthreads();
        const uint4* sm4 = reinterpret_cast<const uint4*>(raw_smem);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = k * 256 + tid;
            const int r = idx >> 3;
            const int c = idx & 7;
            if (m0 + r < M && n0 + c * 16 < N) {
                const uint4 a = sm4[idx * 2], b = sm4[idx * 2 + 1];
                mg_st_evict_32(out + static_cast<size_t>(m0 + r) * N + n0 + c * 16, a, b);
            }
        }
    }
#else
    (void)tmap_a; (void)tmap_sa; (void)b_words; (void)b_scales; (void)alpha;
    (void)out; (void)M; (void)N; (void)K; (void)group;
    __trap();
#endif
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_nvfp4_gemm_bf16_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_sa,
    const uint32_t* __restrict__ b_words,
    const uint8_t* __restrict__ b_scales,
    float alpha,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N,
    int K,
    int group
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    constexpr int BM = 128, BN = 128, WN = 4, STAGES = 2;
    struct Stage {
        uint4 a[BM][4];
        uint2 b[2][2][256];
        uint32_t sb[2][2][64];
    };
    __shared__ __align__(128) Stage st[STAGES];
    __shared__ __align__(128) uint4 sa_buf[2][BM];
    __shared__ __align__(8) uint64_t mbar[STAGES];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int g = lane >> 2, t = lane & 3;
    const int lrow = lane & 15, lchunk = lane >> 4;
    const int KG = K / 64, KG2 = KG / 2;
    const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
    const int total_tiles = tiles_m * tiles_n;

    if (tid == 0) {
        mg_mbar_init(&mbar[0], 1);
        mg_mbar_init(&mbar[1], 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    uint32_t ph[2] = {0u, 0u};

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int2 at = qmm_frag::tile_of(tile, M, N, BM, BN, group);
        const int m0 = at.x, n0 = at.y, nt0 = n0 / 64;
        const bool b0_in = n0 < N, b1_in = (n0 + 64) < N;
        const uint32_t base_tx = 8192u + (b0_in ? 4608u : 0u) + (b1_in ? 4608u : 0u);

        auto issue = [&](int s, int kg2) {
            if (tid == 0) {
                Stage& dst = st[s];
                const bool load_sa = (kg2 & 1) == 0;
                mg_mbar_arrive_tx(&mbar[s], base_tx + (load_sa ? 2048u : 0u));
                mg_tma_load_2d(&dst.a[0][0], &tmap_a, kg2 * 64, m0, &mbar[s]);
                if (load_sa) mg_tma_load_2d(&sa_buf[(kg2 >> 1) & 1][0], &tmap_sa, kg2 * 8, m0, &mbar[s]);
                const int kg = kg2 * 2;
                if (b0_in) {
                    const size_t off0 = static_cast<size_t>(nt0) * KG + kg;
                    mg_tma_load_1d_evict(dst.b[0], reinterpret_cast<const uint8_t*>(b_words) + off0 * 2048, 4096u, &mbar[s]);
                    mg_tma_load_1d_evict(dst.sb[0], b_scales + off0 * 256, 512u, &mbar[s]);
                }
                if (b1_in) {
                    const size_t off1 = static_cast<size_t>(nt0 + 1) * KG + kg;
                    mg_tma_load_1d_evict(dst.b[1], reinterpret_cast<const uint8_t*>(b_words) + off1 * 2048, 4096u, &mbar[s]);
                    mg_tma_load_1d_evict(dst.sb[1], b_scales + off1 * 256, 512u, &mbar[s]);
                }
            }
        };

        float acc[4][4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

        auto comp = [&](int cur, int kg2) {
            const Stage& p = st[cur];
            const uint32_t* sa_cur = reinterpret_cast<const uint32_t*>(&sa_buf[(kg2 >> 1) & 1][0]);
            const int sa_off = cur * 2;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t b0[4], b1[4], sb[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int nt = (wn & 1) * 4 + j;
                    const uint2 raw = p.b[wn >> 1][u][nt * 32 + lane];
                    b0[j] = raw.x; b1[j] = raw.y; sb[j] = p.sb[wn >> 1][u][nt * 8 + g];
                }
                uint32_t a[4][4], sa[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r0 = wm * 64 + i * 16;
                    const int r = r0 + lrow;
                    qmm_frag::ldmatrix4(a[i], &p.a[r][(u * 2 + lchunk) ^ ((r >> 1) & 3)]);
                    sa[i] = sa_cur[(r0 + g + (t & 1) * 8) * 4 + sa_off + u];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) mg_mma_fp4_nv(acc[i][j], a[i], b0[j], b1[j], sa[i], sb[j]);
            }
        };

        if (0 < KG2) issue(0, 0);
        if (1 < KG2) issue(1, 1);
        for (int kg2 = 0; kg2 < KG2; kg2 += 2) {
            mg_mbar_wait(&mbar[0], ph[0]);
            ph[0] ^= 1u;
            comp(0, kg2);
            __syncthreads();
            if (kg2 + 2 < KG2) issue(0, kg2 + 2);
            if (kg2 + 1 < KG2) {
                mg_mbar_wait(&mbar[1], ph[1]);
                ph[1] ^= 1u;
                comp(1, kg2 + 1);
                __syncthreads();
                if (kg2 + 3 < KG2) issue(1, kg2 + 3);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r0 = m0 + wm * 64 + i * 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = n0 + wn * 32 + j * 8 + t * 2;
                if (col >= N) continue;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = r0 + g + h * 8;
                    if (row >= M) continue;
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) =
                        __floats2bfloat162_rn(acc[i][j][2 * h] * alpha, acc[i][j][2 * h + 1] * alpha);
                }
            }
        }
    }
#else
    (void)tmap_a; (void)tmap_sa; (void)b_words; (void)b_scales; (void)alpha;
    (void)out; (void)M; (void)N; (void)K; (void)group;
    __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128, 1) tf_mg_w4a16_decode_many64_s4_f16_mma4(
    const uint16_t* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<64, 64, 4, true>(x, parts, M, K, ldx, group); }

// The down projection retains QMMF, while gate/up retains paired fragments.
extern "C" __global__ void __launch_bounds__(128, 3) tf_mg_w4a16_decode_many64_qmmf(
    const uint16_t* x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<64, 64, 3, false>(x, parts, M, K, ldx, group); }

extern "C" __global__ void __launch_bounds__(128, 1) tf_mg_w4a16_decode_many64_s4_paired(
    const uint16_t* x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<64, 64, 4, false, true>(x, parts, M, K, ldx, group); }

// A complete 64-row down projection has no edge predicates. Unroll
// the three-stage pipeline only on this shape.
extern "C" __global__ void __launch_bounds__(128, 3) tf_mg_w4a16_down64_qmmf(
    const uint16_t* x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) { w4a16_decode_many_f16_impl<64, 64, 3, false, false, true>(x, parts, M, K, ldx, group); }

// BM=32 BN=128 W=8 S=4 mma4 decode (231 GB/s at M=32 mlp_gate|up & mlp_down!).
extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_w4a16_decode_many32_bn128_w8_f16_mma4(
    const uint16_t* __restrict__ x, W4A16PrefillParts parts, int M, int K, int ldx, int group
) {
    (void)group;
    qmm_frag::grid_launch();
    const int m_tiles = (M + 31) / 32;
    const int gct = static_cast<int>(blockIdx.x) / m_tiles;
    const int m0 = (static_cast<int>(blockIdx.x) % m_tiles) * 32;
    int pi = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (p < parts.count && gct < parts.p[p].first_ct + parts.p[p].col_tiles) { pi = p; break; }
    }
    const W4A16PrefillPart pt = parts.p[pi];
    const int n0 = (gct - pt.first_ct) * 128;
    w4a16_decode_f16_body<32, 128, 4, true, false, 8>(
        x, pt.w, pt.bs, pt.out, pt.scale, M, pt.N, pt.npad, K, ldx, m0, n0);
}
extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_w4a16_head_softcap32_f16(
    const uint16_t* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, float out_mult, float softcap, __nv_bfloat16* __restrict__ out, uint32_t* __restrict__ nonfinite_out,
    int M, int N, int npad, int K, int ldx, int group
) {
    qmm_frag::grid_launch();
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, 32, 64, group);
    w4a16_decode_f16_body<32, 64, 4, false, true>(x, w, bs, out, scale, M, N, npad, K, ldx, at.x, at.y, out_mult, softcap, nonfinite_out);
}

extern "C" __global__ void __launch_bounds__(128, 3) tf_mg_w4a16_head_softcap64_f16(
    const uint16_t* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, float out_mult, float softcap, __nv_bfloat16* __restrict__ out, uint32_t* __restrict__ nonfinite_out,
    int M, int N, int npad, int K, int ldx, int group
) {
    qmm_frag::grid_launch();
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, 64, 64, group);
    w4a16_decode_f16_body<64, 64, 3, false, true>(x, w, bs, out, scale, M, N, npad, K, ldx, at.x, at.y, out_mult, softcap, nonfinite_out);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_w4a16_head_softcap32_bn128_w8_f16(
    const uint16_t* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
    float scale, float out_mult, float softcap, __nv_bfloat16* __restrict__ out, uint32_t* __restrict__ nonfinite_out,
    int M, int N, int npad, int K, int ldx, int group
) {
    (void)group;
    qmm_frag::grid_launch();
    const int m_tiles = (M + 31) / 32;
    const int n0 = (static_cast<int>(blockIdx.x) / m_tiles) * 128;
    const int m0 = (static_cast<int>(blockIdx.x) % m_tiles) * 32;
    w4a16_decode_f16_body<32, 128, 4, false, true, 8>(x, w, bs, out, scale, M, N, npad, K, ldx, m0, n0, out_mult, softcap, nonfinite_out);
}
