// SPDX-License-Identifier: Apache-2.0
// TensorFold
// Copyright 2026 TensorFold contributors
// https://github.com/ashhart/TensorFold (6036e7f1)
// Copyright 2026 MiaAI-Lab (GB10 patch, 85b03b3d)
// Hyperpan adaptation of muse_glimmer/vision.cu. The text residual here
// is BF16, so D2D span copies replace the upstream FP32 override kernel.
#pragma once
// Muse Glimmer 1.5 Vision Tower, Projector, and Embedding Override CUDA kernels (sm_80-sm_121, exact FP32).

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/reduce.cuh"
#include "common/qmm_frag.cuh"

namespace mg_vis {

using tf_common::block_sum_serial;
using tf_common::rms_scale;
using tf_common::warp_sum;

constexpr int kWarps256 = 256 / 32;

__device__ __forceinline__ float load_bf16(const uint16_t* p, int64_t idx) {
    return __bfloat162float(__ushort_as_bfloat16(p[idx]));
}

__device__ __forceinline__ uint16_t store_bf16(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float gelu_erf(float x) {
    // Exact FP32 0.5 * x * erfc(-x / sqrt(2)) avoids cancellation in the negative tail.
    const float z = __fmul_rn(x, 0.70710678118654752f);
    return __fmul_rn(__fmul_rn(0.5f, x), erfcf(-z));
}

}  // namespace mg_vis

// Patch projection (f32[N, K] @ bf16[D, K]^T) + bilinear 2D pos embedding -> bf16[N, D].
extern "C" __global__ void __launch_bounds__(128)
tf_mg_vis_patch_embed(const float* __restrict__ pixels, const uint16_t* __restrict__ W,
                      const uint16_t* __restrict__ pos_emb, uint16_t* __restrict__ out,
                      uint32_t N, uint32_t K, uint32_t D, uint32_t gh, uint32_t gw,
                      uint32_t pos_h, uint32_t pos_w, uint32_t use_ij) {
    const uint32_t r = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d = blockIdx.x * 4u + warp;
    if (r >= N || d >= D) return;

    const float* xr = pixels + static_cast<int64_t>(r) * K;
    const uint16_t* wr = W + static_cast<int64_t>(d) * K;
    float acc = 0.0f;
    for (uint32_t i = lane; i < K; i += 32u) {
        acc = __fadd_rn(acc, __fmul_rn(xr[i], mg_vis::load_bf16(wr, i)));
    }
    acc = mg_vis::warp_sum(acc);

    if (lane == 0u) {
        const uint32_t gh_eff = (use_ij != 0u) ? gh : gw;
        const uint32_t gw_eff = (use_ij != 0u) ? gw : gh;
        const uint32_t py = r / gw_eff;
        const uint32_t px = r % gw_eff;
        const float h_pos = __fsub_rn(__fmul_rn(__fadd_rn(static_cast<float>(py), 0.5f),
                                                __fdiv_rn(static_cast<float>(pos_h), static_cast<float>(gh_eff))),
                                      0.5f);
        const float w_pos = __fsub_rn(__fmul_rn(__fadd_rn(static_cast<float>(px), 0.5f),
                                                __fdiv_rn(static_cast<float>(pos_w), static_cast<float>(gw_eff))),
                                      0.5f);
        const int hf = static_cast<int>(floorf(h_pos));
        const int wf = static_cast<int>(floorf(w_pos));
        const int hc = hf + 1;
        const int wc = wf + 1;
        const float h_frac = __fsub_rn(h_pos, static_cast<float>(hf));
        const float w_frac = __fsub_rn(w_pos, static_cast<float>(wf));

        const bool hf_ok = (hf >= 0 && hf < static_cast<int>(pos_h));
        const bool hc_ok = (hc >= 0 && hc < static_cast<int>(pos_h));
        const bool wf_ok = (wf >= 0 && wf < static_cast<int>(pos_w));
        const bool wc_ok = (wc >= 0 && wc < static_cast<int>(pos_w));

        const uint32_t hf_c = static_cast<uint32_t>(max(0, min(hf, static_cast<int>(pos_h) - 1)));
        const uint32_t hc_c = static_cast<uint32_t>(max(0, min(hc, static_cast<int>(pos_h) - 1)));
        const uint32_t wf_c = static_cast<uint32_t>(max(0, min(wf, static_cast<int>(pos_w) - 1)));
        const uint32_t wc_c = static_cast<uint32_t>(max(0, min(wc, static_cast<int>(pos_w) - 1)));

        const float om_h = __fsub_rn(1.0f, h_frac);
        const float om_w = __fsub_rn(1.0f, w_frac);
        const float w00 = (hf_ok && wf_ok) ? __fmul_rn(om_h, om_w) : 0.0f;
        const float w01 = (hf_ok && wc_ok) ? __fmul_rn(om_h, w_frac) : 0.0f;
        const float w10 = (hc_ok && wf_ok) ? __fmul_rn(h_frac, om_w) : 0.0f;
        const float w11 = (hc_ok && wc_ok) ? __fmul_rn(h_frac, w_frac) : 0.0f;

        const int64_t i00 = static_cast<int64_t>(hf_c * pos_w + wf_c) * D + d;
        const int64_t i01 = static_cast<int64_t>(hf_c * pos_w + wc_c) * D + d;
        const int64_t i10 = static_cast<int64_t>(hc_c * pos_w + wf_c) * D + d;
        const int64_t i11 = static_cast<int64_t>(hc_c * pos_w + wc_c) * D + d;

        float pval = __fmul_rn(w00, mg_vis::load_bf16(pos_emb, i00));
        pval = __fadd_rn(pval, __fmul_rn(w01, mg_vis::load_bf16(pos_emb, i01)));
        pval = __fadd_rn(pval, __fmul_rn(w10, mg_vis::load_bf16(pos_emb, i10)));
        pval = __fadd_rn(pval, __fmul_rn(w11, mg_vis::load_bf16(pos_emb, i11)));
        out[static_cast<int64_t>(r) * D + d] = mg_vis::store_bf16(__fadd_rn(acc, pval));
    }
}

// Standard FP32 LayerNorm: y = ((x - mean) * rsqrt(var + eps)) * w + b.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_layer_norm(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                     const uint16_t* __restrict__ B, uint16_t* __restrict__ Y,
                     uint32_t rows, uint32_t D, float eps) {
    __shared__ float scratch[mg_vis::kWarps256];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const int64_t base = static_cast<int64_t>(r) * D;

    float sum = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += 256u) {
        sum = __fadd_rn(sum, mg_vis::load_bf16(X, base + d));
    }
    sum = mg_vis::block_sum_serial(sum, scratch);
    const float mean = __fdiv_rn(sum, static_cast<float>(D));

    float vsum = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += 256u) {
        const float diff = __fsub_rn(mg_vis::load_bf16(X, base + d), mean);
        vsum = __fadd_rn(vsum, __fmul_rn(diff, diff));
    }
    vsum = mg_vis::block_sum_serial(vsum, scratch);
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(vsum, static_cast<float>(D)), eps));

    for (uint32_t d = threadIdx.x; d < D; d += 256u) {
        const float n = __fmul_rn(__fsub_rn(mg_vis::load_bf16(X, base + d), mean), inv);
        const float val = __fadd_rn(__fmul_rn(n, mg_vis::load_bf16(W, d)), mg_vis::load_bf16(B, d));
        Y[base + d] = mg_vis::store_bf16(val);
    }
}

// Weightless FP32 RMSNorm (perception_emb_norm): y = x * rsqrt(mean(x^2) + eps).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_rms_norm_weightless(const uint16_t* __restrict__ X, uint16_t* __restrict__ Y,
                              uint32_t rows, uint32_t D, float eps) {
    __shared__ float scratch[mg_vis::kWarps256];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const int64_t base = static_cast<int64_t>(r) * D;

    float ssq = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += 256u) {
        const float v = mg_vis::load_bf16(X, base + d);
        ssq = __fadd_rn(ssq, __fmul_rn(v, v));
    }
    ssq = mg_vis::block_sum_serial(ssq, scratch);
    const float inv = mg_vis::rms_scale(ssq, static_cast<int>(D), eps);

    for (uint32_t d = threadIdx.x; d < D; d += 256u) {
        Y[base + d] = mg_vis::store_bf16(__fmul_rn(mg_vis::load_bf16(X, base + d), inv));
    }
}

// In-place y[r, d] += b[d]. Grid: (ceilDiv(D, 256), rows, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_add_bias(uint16_t* __restrict__ Y, const uint16_t* __restrict__ B,
                   uint32_t rows, uint32_t D) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || r >= rows) return;
    const int64_t i = static_cast<int64_t>(r) * D + d;
    Y[i] = mg_vis::store_bf16(__fadd_rn(mg_vis::load_bf16(Y, i), mg_vis::load_bf16(B, d)));
}

// In-place y[r, d] = gelu_erf(y[r, d] + b[d]).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_bias_gelu(uint16_t* __restrict__ Y, const uint16_t* __restrict__ B,
                    uint32_t rows, uint32_t D) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || r >= rows) return;
    const int64_t i = static_cast<int64_t>(r) * D + d;
    Y[i] = mg_vis::store_bf16(mg_vis::gelu_erf(__fadd_rn(mg_vis::load_bf16(Y, i), mg_vis::load_bf16(B, d))));
}

// In-place y[r, d] = gelu_erf(y[r, d]).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_gelu(uint16_t* __restrict__ Y, uint32_t rows, uint32_t D) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || r >= rows) return;
    const int64_t i = static_cast<int64_t>(r) * D + d;
    Y[i] = mg_vis::store_bf16(mg_vis::gelu_erf(mg_vis::load_bf16(Y, i)));
}

// Residual update: res[r, d] = res[r, d] + upd[r, d] + b[d].
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_bias_res_add(uint16_t* __restrict__ res, const uint16_t* __restrict__ upd,
                       const uint16_t* __restrict__ B, uint32_t rows, uint32_t D) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || r >= rows) return;
    const int64_t i = static_cast<int64_t>(r) * D + d;
    const float sum = __fadd_rn(__fadd_rn(mg_vis::load_bf16(res, i), mg_vis::load_bf16(upd, i)), mg_vis::load_bf16(B, d));
    res[i] = mg_vis::store_bf16(sum);
}

// Row permutation: dst[r, d] = src[perm[r], d] (D multiple of 4).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_permute(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                  const uint32_t* __restrict__ perm, uint32_t rows, uint32_t D) {
    const uint32_t d4 = D >> 2;
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= d4 || r >= rows) return;
    const uint32_t sr = perm[r];
    const uint2* s2 = reinterpret_cast<const uint2*>(src + static_cast<int64_t>(sr) * D);
    uint2* o2 = reinterpret_cast<uint2*>(dst + static_cast<int64_t>(r) * D);
    o2[x] = s2[x];
}

// In-place NeoX half-split 2D RoPE on Q and K ([rows, n_heads, head_dim]).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_rope2d(uint16_t* __restrict__ Q, uint16_t* __restrict__ K,
                 const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
                 uint32_t rows, uint32_t n_heads, uint32_t head_dim, uint32_t half_dim) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t total = n_heads * half_dim;
    if (x >= total || r >= rows) return;
    const uint32_t h = x / half_dim;
    const uint32_t d = x % half_dim;
    const int64_t row_base = static_cast<int64_t>(r) * (n_heads * head_dim) + static_cast<int64_t>(h) * head_dim;
    const int64_t cs_idx = static_cast<int64_t>(r) * half_dim + d;
    const float c = cos_tbl[cs_idx];
    const float s = sin_tbl[cs_idx];

    const float q0 = mg_vis::load_bf16(Q, row_base + d);
    const float q1 = mg_vis::load_bf16(Q, row_base + d + half_dim);
    Q[row_base + d] = mg_vis::store_bf16(__fsub_rn(__fmul_rn(q0, c), __fmul_rn(q1, s)));
    Q[row_base + d + half_dim] = mg_vis::store_bf16(__fadd_rn(__fmul_rn(q1, c), __fmul_rn(q0, s)));

    const float k0 = mg_vis::load_bf16(K, row_base + d);
    const float k1 = mg_vis::load_bf16(K, row_base + d + half_dim);
    K[row_base + d] = mg_vis::store_bf16(__fsub_rn(__fmul_rn(k0, c), __fmul_rn(k1, s)));
    K[row_base + d + half_dim] = mg_vis::store_bf16(__fadd_rn(__fmul_rn(k1, c), __fmul_rn(k0, s)));
}

namespace mg_vis {
// 64 rows x 96 BF16. A warp copies 8 rows of four 16-byte vectors
// per instruction. XOR the vector index to spread LDSM over all banks.
__device__ __forceinline__ int tile_index(int r, int vec) {
    return r * 12 + (vec ^ ((r >> 1) & 3));
}
__device__ __forceinline__ void stage(uint4* tile, const uint16_t* src, int first, int end, int stride) {
    int v = threadIdx.x % 4;
#pragma unroll
    for (int i = 0; i < 64; i += 32) {
        int r = i + threadIdx.x / 4;
        int row = min(first + r, end - 1);
#pragma unroll
        for (int j = 0; j < 12; j += 4)
            qmm_frag::cp16z(tile + tile_index(r, j + v), src + row * stride + (j + v) * 8, first + r < end);
    }
    qmm_frag::commit();
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
} // namespace mg_vis

// Bidirectional FA2, 64 queries x 64 keys, D=96. Four sliced-Q warps.
// One descriptor per query tile, including each window's short final tile.
// No CTA straddles a window, even when its start is not aligned to 16.
extern "C" __global__ void __launch_bounds__(128)
tf_mg_vis_attn(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K,
               const uint16_t* __restrict__ V, uint16_t* __restrict__ O,
               const uint3* __restrict__ tiles, int rows, int heads, float scale) {
    using namespace mg_vis;
    const int h = blockIdx.x * 96, stride = heads * 96;
    const uint3 tile = tiles ? tiles[blockIdx.y] : make_uint3(blockIdx.y * 64, 0, rows);
    const int first = tile.x, begin = tile.y, end = tile.z;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = lane % 16, col = lane / 16;
    __shared__ uint4 k[64 * 12], v[64 * 12];
    // Stage Q in V's space once. Keep Q and the unnormalized output
    // in registers while alternating asynchronous K and V transfers.
    uint32_t q[6][4];
    stage(v, Q + h, first, end, stride);
    stage(k, K + h, begin, end, stride);
    qmm_frag::wait<1>();
    __syncthreads();
#pragma unroll
    for (int d = 0; d < 6; ++d)
        qmm_frag::ldmatrix4(q[d], v + tile_index(warp * 16 + row, 2 * d + col));

    float out[12][4] = {};
    float maximum[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    const float log2_scale = scale * 1.4426950408889634f;
    for (int base = begin; base < end; base += 64) {
        qmm_frag::wait<0>();
        __syncthreads();
        stage(v, V + h, base, end, stride);
        float scores[8][4] = {};
#pragma unroll
        for (int d = 0; d < 6; ++d) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t f[4];
                qmm_frag::ldmatrix4(f, k + tile_index(j * 16 + row, 2 * d + col));
                qmm_frag::mma(scores[2 * j], q[d], f[0], f[2]);
                qmm_frag::mma(scores[2 * j + 1], q[d], f[1], f[3]);
            }
        }
        __syncthreads();
        if (base + 64 < end)
            stage(k, K + h, base + 64, end, stride);
        if (base + 64 > end) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    if (base + j * 8 + (lane % 4) * 2 + t % 2 >= end)
                        scores[j][t] = -INFINITY;
        }
        // Each quad shares two query rows. Only the max needs a cross-lane
        // reduction per tile. Defer the denominator reduction to the end.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float m = maximum[i];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                m = fmaxf(m, fmaxf(scores[j][2 * i], scores[j][2 * i + 1]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
            const float rescale = ex2((maximum[i] - m) * log2_scale);
            maximum[i] = m;
            sum[i] *= rescale;
#pragma unroll
            for (int j = 0; j < 12; ++j) {
                out[j][2 * i] *= rescale;
                out[j][2 * i + 1] *= rescale;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float a = ex2((scores[j][2 * i] - m) * log2_scale);
                float b = ex2((scores[j][2 * i + 1] - m) * log2_scale);
                scores[j][2 * i] = a;
                scores[j][2 * i + 1] = b;
                sum[i] += a + b;
            }
        }
        if (base + 64 < end)
            qmm_frag::wait<1>();
        else
            qmm_frag::wait<0>();
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // Preserve the low part of FP32 probabilities as a second
            // BF16 term. A single rounding here loses small residuals.
            uint32_t hi[4], lo[4];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                auto* p = &scores[2 * j + l / 2][(l % 2) * 2];
                auto high = __floats2bfloat162_rn(p[0], p[1]);
                float2 f = __bfloat1622float2(high);
                auto low = __floats2bfloat162_rn(p[0] - f.x, p[1] - f.y);
                hi[l] = *reinterpret_cast<uint32_t*>(&high);
                lo[l] = *reinterpret_cast<uint32_t*>(&low);
            }
#pragma unroll
            for (int d = 0; d < 6; ++d) {
                uint32_t f[4];
                qmm_frag::ldmatrix4t(f, v + tile_index(j * 16 + row, 2 * d + col));
                qmm_frag::mma(out[2 * d], hi, f[0], f[1]);
                qmm_frag::mma(out[2 * d + 1], hi, f[2], f[3]);
                qmm_frag::mma(out[2 * d], lo, f[0], f[1]);
                qmm_frag::mma(out[2 * d + 1], lo, f[2], f[3]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        sum[i] += __shfl_xor_sync(0xffffffff, sum[i], 1);
        sum[i] += __shfl_xor_sync(0xffffffff, sum[i], 2);
        float inv = __fdiv_rn(1.f, sum[i]);
        int r = first + warp * 16 + i * 8 + lane / 4;
        if (r < end) {
#pragma unroll
            for (int d = 0; d < 12; ++d) {
                auto* dest = O + r * stride + h + d * 8 + (lane % 4) * 2;
                *reinterpret_cast<__nv_bfloat162*>(dest) =
                    __floats2bfloat162_rn(out[d][2 * i] * inv, out[d][2 * i + 1] * inv);
            }
        }
    }
}

// Video spatial 2x2 average pooling in FP32: [gh * gw, D] -> [(gh/2) * (gw/2), D].
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_video_pool(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                     uint32_t gh, uint32_t gw, uint32_t D) {
    const uint32_t oh = gh >> 1;
    const uint32_t ow = gw >> 1;
    const uint32_t n_out = oh * ow;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= D || y >= n_out) return;
    const uint32_t ry = y / ow;
    const uint32_t rx = y % ow;
    const int64_t r00 = static_cast<int64_t>((ry * 2u) * gw + (rx * 2u)) * D + d;
    const int64_t r01 = static_cast<int64_t>((ry * 2u) * gw + (rx * 2u + 1u)) * D + d;
    const int64_t r10 = static_cast<int64_t>((ry * 2u + 1u) * gw + (rx * 2u)) * D + d;
    const int64_t r11 = static_cast<int64_t>((ry * 2u + 1u) * gw + (rx * 2u + 1u)) * D + d;
    float s = __fadd_rn(mg_vis::load_bf16(src, r00), mg_vis::load_bf16(src, r01));
    s = __fadd_rn(s, mg_vis::load_bf16(src, r10));
    s = __fadd_rn(s, mg_vis::load_bf16(src, r11));
    dst[static_cast<int64_t>(y) * D + d] = mg_vis::store_bf16(__fmul_rn(0.25f, s));
}

// 2x2 channel-major pixel shuffle: [gh * gw, D] -> [(gh/2) * (gw/2), D * 4].
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_pixel_shuffle(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                        uint32_t gh, uint32_t gw, uint32_t D) {
    const uint32_t oh = gh >> 1;
    const uint32_t ow = gw >> 1;
    const uint32_t n_out = oh * ow;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= D || y >= n_out) return;
    const uint32_t ty = y / ow;
    const uint32_t tx = y % ow;
    const uint16_t v0 = src[static_cast<int64_t>((ty * 2u) * gw + (tx * 2u)) * D + c];
    const uint16_t v1 = src[static_cast<int64_t>((ty * 2u) * gw + (tx * 2u + 1u)) * D + c];
    const uint16_t v2 = src[static_cast<int64_t>((ty * 2u + 1u) * gw + (tx * 2u)) * D + c];
    const uint16_t v3 = src[static_cast<int64_t>((ty * 2u + 1u) * gw + (tx * 2u + 1u)) * D + c];
    uint16_t* op = dst + static_cast<int64_t>(y) * (D * 4u) + static_cast<int64_t>(c) * 4u;
    op[0] = v0;
    op[1] = v1;
    op[2] = v2;
    op[3] = v3;
}
