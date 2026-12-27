// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiaAI-Lab and TensorFold contributors.
// Hyperpan adaptation of muse_glimmer.cu. Only the sm_121a text path is included.
#pragma once


// Unpack W4A16_NVFP4 embedding rows for ids[0..rows) -> out [rows, hidden] bf16.
// If apply_norm != 0, applies scaleless RMSNorm in FP32 with eps (target LLM).
// If apply_norm == 0, outputs raw dequantized BF16 embeddings (DFlash-2).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_mg_embed_nvfp4(
    const int* __restrict__ ids,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    float global_scale,
    __nv_bfloat16* __restrict__ out,
    int hidden,
    int apply_norm,
    float eps,
    uint32_t* __restrict__ clear_nonfinite
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (clear_nonfinite != nullptr && r == 0 && tid < 64) clear_nonfinite[tid] = 0u;
    const int64_t tok = static_cast<int64_t>(ids[r]);
    const uint8_t* row_c = codes + tok * (hidden / 2);
    const uint8_t* row_s = scales + tok * (hidden / 16);
    __nv_bfloat16* dst = out + static_cast<int64_t>(r) * hidden;

    float sq = 0.0f;
    for (int j = tid; j < hidden / 2; j += 256) {
        const uint8_t packed = row_c[j];
        const float sc = fp8_e4m3_to_f32(row_s[j >> 3]) * global_scale;
        const float v0 = e2m1_lut(packed & 0x0Fu) * sc;
        const float v1 = e2m1_lut(packed >> 4) * sc;
        const __nv_bfloat16 b0 = __float2bfloat16_rn(v0);
        const __nv_bfloat16 b1 = __float2bfloat16_rn(v1);
        dst[2 * j] = b0;
        dst[2 * j + 1] = b1;
        if (apply_norm) {
            const float f0 = __bfloat162float(b0);
            const float f1 = __bfloat162float(b1);
            sq += f0 * f0 + f1 * f1;
        }
    }
    if (!apply_norm) return;

    const float mean_sq = block_sum256(sq) / static_cast<float>(hidden);
    const float inv = rsqrtf(mean_sq + eps);
    const int vec_n = hidden / 8;
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    for (int i = tid; i < vec_n; i += 256) {
        float f[8];
        unpack_bf16_8(dst4[i], f);
#pragma unroll
        for (int k = 0; k < 8; ++k) f[k] *= inv;
        dst4[i] = pack_bf16_8(f);
    }
}
// Vectorized standard or pre-centered RMSNorm: out[r, c] = bf16(x[r, c] * rsqrt(mean(x^2) + eps) * w[c]).
// hidden must be a multiple of 8 (6656 = 832 * 8).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_mg_rmsnorm(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int hidden,
    float eps,
    int out_f16
) {
    qmm_frag::grid_launch();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int vec_n = hidden / 8;
    const uint4* src4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * hidden);
    uint4* dst4 = reinterpret_cast<uint4*>(out + static_cast<int64_t>(r) * hidden);
    const float4* w4 = reinterpret_cast<const float4*>(w);

    float sq = 0.0f;
    for (int i = tid; i < vec_n; i += 256) {
        float f[8];
        unpack_bf16_8(src4[i], f);
#pragma unroll
        for (int k = 0; k < 8; ++k) sq += f[k] * f[k];
    }
    const float inv = rsqrtf(block_sum256(sq) / static_cast<float>(hidden) + eps);
    for (int i = tid; i < vec_n; i += 256) {
        float f[8];
        unpack_bf16_8(src4[i], f);
        const float4 wa = w4[2 * i];
        const float4 wb = w4[2 * i + 1];
        f[0] *= inv * wa.x; f[1] *= inv * wa.y; f[2] *= inv * wa.z; f[3] *= inv * wa.w;
        f[4] *= inv * wb.x; f[5] *= inv * wb.y; f[6] *= inv * wb.z; f[7] *= inv * wb.w;
        dst4[i] = out_f16 ? pack_f16_8(f) : pack_bf16_8(f);
    }
}
// Fused post-sublayer CenteredRMSNorm + residual add into h, AND next pre-sublayer RMSNorm into out!
// Register-resident 1-read implementation: caches up to 4 uint4s (32 bf16s) per thread across all 3 passes,
// eliminating 2 full DRAM/L2 passes (hidden <= 8192; 6656 = 832 uint4s = 3.25/thread).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_mg_postnorm_add_rmsnorm(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ sub,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    __nv_bfloat16* __restrict__ out,
    int hidden,
    float eps_post,
    float eps_next,
    int out_f16
) {
    qmm_frag::grid_launch();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int vec_n = hidden / 8;
    uint4* hd4 = reinterpret_cast<uint4*>(h + static_cast<int64_t>(r) * hidden);
    const uint4* sd4 = reinterpret_cast<const uint4*>(sub + static_cast<int64_t>(r) * hidden);
    uint4* out4 = reinterpret_cast<uint4*>(out + static_cast<int64_t>(r) * hidden);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_next);

    if (vec_n <= 1024) {
        uint4 s_reg[4];
        uint4 h_reg[4];
        float sq_sub = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 256;
            if (i < vec_n) {
                s_reg[k] = sd4[i];
                float f[8];
                unpack_bf16_8(s_reg[k], f);
#pragma unroll
                for (int e = 0; e < 8; ++e) sq_sub += f[e] * f[e];
            }
        }
        const float inv_post = rsqrtf(block_sum256(sq_sub) / static_cast<float>(hidden) + eps_post);

        float sq_h = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 256;
            if (i < vec_n) {
                float sf[8], hf[8];
                unpack_bf16_8(s_reg[k], sf);
                unpack_bf16_8(hd4[i], hf);
                const float4 wa = wp4[2 * i];
                const float4 wb = wp4[2 * i + 1];
                const float ww[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float normed = __bfloat162float(__float2bfloat16_rn(sf[e] * inv_post * ww[e]));
                    hf[e] = hf[e] + normed;
                }
                const uint4 hpack = pack_bf16_8(hf);
                hd4[i] = hpack;
                h_reg[k] = hpack;
                float hq[8];
                unpack_bf16_8(hpack, hq);
#pragma unroll
                for (int e = 0; e < 8; ++e) sq_h += hq[e] * hq[e];
            }
        }
        const float inv_next = rsqrtf(block_sum256(sq_h) / static_cast<float>(hidden) + eps_next);

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 256;
            if (i < vec_n) {
                float hf[8];
                unpack_bf16_8(h_reg[k], hf);
                const float4 wa = wn4[2 * i];
                const float4 wb = wn4[2 * i + 1];
                hf[0] *= inv_next * wa.x; hf[1] *= inv_next * wa.y; hf[2] *= inv_next * wa.z; hf[3] *= inv_next * wa.w;
                hf[4] *= inv_next * wb.x; hf[5] *= inv_next * wb.y; hf[6] *= inv_next * wb.z; hf[7] *= inv_next * wb.w;
                out4[i] = out_f16 ? pack_f16_8(hf) : pack_bf16_8(hf);
            }
        }
        return;
    }

    float sq_sub = 0.0f;
    for (int i = tid; i < vec_n; i += 256) {
        float f[8];
        unpack_bf16_8(sd4[i], f);
#pragma unroll
        for (int k = 0; k < 8; ++k) sq_sub += f[k] * f[k];
    }
    const float inv_post = rsqrtf(block_sum256(sq_sub) / static_cast<float>(hidden) + eps_post);

    float sq_h = 0.0f;
    for (int i = tid; i < vec_n; i += 256) {
        float sf[8], hf[8];
        unpack_bf16_8(sd4[i], sf);
        unpack_bf16_8(hd4[i], hf);
        const float4 wa = wp4[2 * i];
        const float4 wb = wp4[2 * i + 1];
        const float ww[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float normed = __bfloat162float(__float2bfloat16_rn(sf[k] * inv_post * ww[k]));
            hf[k] = hf[k] + normed;
        }
        const uint4 hpack = pack_bf16_8(hf);
        hd4[i] = hpack;
        float hq[8];
        unpack_bf16_8(hpack, hq);
#pragma unroll
        for (int k = 0; k < 8; ++k) sq_h += hq[k] * hq[k];
    }
    const float inv_next = rsqrtf(block_sum256(sq_h) / static_cast<float>(hidden) + eps_next);

    for (int i = tid; i < vec_n; i += 256) {
        float hf[8];
        unpack_bf16_8(hd4[i], hf);
        const float4 wa = wn4[2 * i];
        const float4 wb = wn4[2 * i + 1];
        hf[0] *= inv_next * wa.x; hf[1] *= inv_next * wa.y; hf[2] *= inv_next * wa.z; hf[3] *= inv_next * wa.w;
        hf[4] *= inv_next * wb.x; hf[5] *= inv_next * wb.y; hf[6] *= inv_next * wb.z; hf[7] *= inv_next * wb.w;
        out4[i] = out_f16 ? pack_f16_8(hf) : pack_bf16_8(hf);
    }
}

// Fused post-attention CenteredRMSNorm + residual add into h, AND pre-FFN RMSNorm + NVFP4 quant4 directly into (a_codes, a_scales)!
// Register-resident 1-read implementation (hidden <= 8192 -> nblks <= 512 -> 2 blocks of 16 elements per thread).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_mg_postnorm_add_rmsnorm_quant4(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ sub,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    uint8_t* __restrict__ a_codes,
    uint8_t* __restrict__ a_scales,
    int hidden,
    float eps_post,
    float eps_next,
    float inv_act
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int vec_n = hidden / 8;
    const int nblks = hidden / 16;
    uint4* hd4 = reinterpret_cast<uint4*>(h + static_cast<int64_t>(r) * hidden);
    const uint4* sd4 = reinterpret_cast<const uint4*>(sub + static_cast<int64_t>(r) * hidden);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_next);
    uint2* dst_c = reinterpret_cast<uint2*>(a_codes + static_cast<size_t>(r) * (hidden / 2));
    uint8_t* dst_s = a_scales + static_cast<size_t>(r) * (hidden / 16);

    if (nblks <= 512) {
        uint4 s0[2], s1[2], h0[2], h1[2];
        float sq_sub = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int blk = tid + k * 256;
            if (blk < nblks) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
                mg_ld_evict_32(&sd4[2 * blk], s0[k], s1[k]);
#else
                s0[k] = sd4[2 * blk];
                s1[k] = sd4[2 * blk + 1];
#endif
                float f0[8], f1[8];
                unpack_bf16_8(s0[k], f0);
                unpack_bf16_8(s1[k], f1);
#pragma unroll
                for (int e = 0; e < 8; ++e) sq_sub += f0[e] * f0[e] + f1[e] * f1[e];
            }
        }
        const float inv_post = rsqrtf(block_sum256(sq_sub) / static_cast<float>(hidden) + eps_post);

        float sq_h = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int blk = tid + k * 256;
            if (blk < nblks) {
                const int i0 = 2 * blk, i1 = 2 * blk + 1;
                uint4 hu0, hu1;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
                mg_ld_evict_32(&hd4[i0], hu0, hu1);
#else
                hu0 = hd4[i0];
                hu1 = hd4[i1];
#endif
                float sf0[8], hf0[8], sf1[8], hf1[8];
                unpack_bf16_8(s0[k], sf0); unpack_bf16_8(hu0, hf0);
                unpack_bf16_8(s1[k], sf1); unpack_bf16_8(hu1, hf1);
                const float4 wa0 = wp4[2 * i0], wb0 = wp4[2 * i0 + 1];
                const float4 wa1 = wp4[2 * i1], wb1 = wp4[2 * i1 + 1];
                const float ww0[8] = {wa0.x, wa0.y, wa0.z, wa0.w, wb0.x, wb0.y, wb0.z, wb0.w};
                const float ww1[8] = {wa1.x, wa1.y, wa1.z, wa1.w, wb1.x, wb1.y, wb1.z, wb1.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    hf0[e] += __bfloat162float(__float2bfloat16_rn(sf0[e] * inv_post * ww0[e]));
                    hf1[e] += __bfloat162float(__float2bfloat16_rn(sf1[e] * inv_post * ww1[e]));
                }
                h0[k] = pack_bf16_8(hf0);
                h1[k] = pack_bf16_8(hf1);
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
                mg_st_evict_32(&hd4[i0], h0[k], h1[k]);
#else
                hd4[i0] = h0[k];
                hd4[i1] = h1[k];
#endif
                float hq0[8], hq1[8];
                unpack_bf16_8(h0[k], hq0); unpack_bf16_8(h1[k], hq1);
#pragma unroll
                for (int e = 0; e < 8; ++e) sq_h += hq0[e] * hq0[e] + hq1[e] * hq1[e];
            }
        }
        const float inv_next = rsqrtf(block_sum256(sq_h) / static_cast<float>(hidden) + eps_next);

#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int blk = tid + k * 256;
            if (blk < nblks) {
                float f0[8], f1[8];
                unpack_bf16_8(h0[k], f0);
                unpack_bf16_8(h1[k], f1);
                const float4 w0 = wn4[4 * blk + 0], w1 = wn4[4 * blk + 1];
                const float4 w2 = wn4[4 * blk + 2], w3 = wn4[4 * blk + 3];
                const float ww0[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const float ww1[8] = {w2.x, w2.y, w2.z, w2.w, w3.x, w3.y, w3.z, w3.w};
                float x[16];
                float amax = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    x[e] = __bfloat162float(__float2bfloat16_rn(f0[e] * inv_next * ww0[e]));
                    amax = fmaxf(amax, fabsf(x[e]));
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    x[8 + e] = __bfloat162float(__float2bfloat16_rn(f1[e] * inv_next * ww1[e]));
                    amax = fmaxf(amax, fabsf(x[8 + e]));
                }
                const nvfp4q::Scale sc = nvfp4q::block_scale(amax, inv_act);
                uint32_t c0 = 0u, c1 = 0u;
#pragma unroll
                for (int e = 0; e < 8; ++e) c0 |= nvfp4q::e2m1(x[e] * sc.mul) << (4 * e);
#pragma unroll
                for (int e = 0; e < 8; ++e) c1 |= nvfp4q::e2m1(x[8 + e] * sc.mul) << (4 * e);
                dst_c[blk] = make_uint2(c0, c1);
                dst_s[blk] = static_cast<uint8_t>(sc.sf8);
            }
        }
        return;
    }

    float sq_sub = 0.0f;
    for (int i = tid; i < vec_n; i += 256) {
        float f[8];
        unpack_bf16_8(sd4[i], f);
#pragma unroll
        for (int k = 0; k < 8; ++k) sq_sub += f[k] * f[k];
    }
    const float inv_post = rsqrtf(block_sum256(sq_sub) / static_cast<float>(hidden) + eps_post);

    float sq_h = 0.0f;
    for (int i = tid; i < vec_n; i += 256) {
        float sf[8], hf[8];
        unpack_bf16_8(sd4[i], sf);
        unpack_bf16_8(hd4[i], hf);
        const float4 wa = wp4[2 * i];
        const float4 wb = wp4[2 * i + 1];
        const float ww[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float normed = __bfloat162float(__float2bfloat16_rn(sf[k] * inv_post * ww[k]));
            hf[k] = hf[k] + normed;
        }
        const uint4 hpack = pack_bf16_8(hf);
        hd4[i] = hpack;
        float hq[8];
        unpack_bf16_8(hpack, hq);
#pragma unroll
        for (int k = 0; k < 8; ++k) sq_h += hq[k] * hq[k];
    }
    const float inv_next = rsqrtf(block_sum256(sq_h) / static_cast<float>(hidden) + eps_next);

    for (int blk = tid; blk < nblks; blk += 256) {
        float f0[8], f1[8];
        unpack_bf16_8(hd4[2 * blk], f0);
        unpack_bf16_8(hd4[2 * blk + 1], f1);
        const float4 w0 = wn4[4 * blk + 0], w1 = wn4[4 * blk + 1];
        const float4 w2 = wn4[4 * blk + 2], w3 = wn4[4 * blk + 3];
        const float ww0[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        const float ww1[8] = {w2.x, w2.y, w2.z, w2.w, w3.x, w3.y, w3.z, w3.w};
        float x[16];
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            x[k] = __bfloat162float(__float2bfloat16_rn(f0[k] * inv_next * ww0[k]));
            amax = fmaxf(amax, fabsf(x[k]));
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            x[8 + k] = __bfloat162float(__float2bfloat16_rn(f1[k] * inv_next * ww1[k]));
            amax = fmaxf(amax, fabsf(x[8 + k]));
        }
        const nvfp4q::Scale sc = nvfp4q::block_scale(amax, inv_act);
        uint32_t c0 = 0u, c1 = 0u;
#pragma unroll
        for (int k = 0; k < 8; ++k) c0 |= nvfp4q::e2m1(x[k] * sc.mul) << (4 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) c1 |= nvfp4q::e2m1(x[8 + k] * sc.mul) << (4 * k);
        dst_c[blk] = make_uint2(c0, c1);
        dst_s[blk] = static_cast<uint8_t>(sc.sf8);
    }
}

// Vectorized separate-buffer SwiGLU: out[i] = (out_f16 ? f16 : bf16)(silu(gate[i]) * up[i]) (n multiple of 8).
extern "C" __global__ void tf_mg_silu_mul2(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t n,
    int out_f16
) {
    qmm_frag::grid_launch();
    const int64_t vn = n >> 3;
    const uint4* g4 = reinterpret_cast<const uint4*>(gate);
    const uint4* u4 = reinterpret_cast<const uint4*>(up);
    uint4* o4 = reinterpret_cast<uint4*>(out);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < vn;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float gf[8], uf[8];
        unpack_bf16_8(g4[i], gf);
        unpack_bf16_8(u4[i], uf);
#pragma unroll
        for (int k = 0; k < 8; ++k) gf[k] = (gf[k] / (1.0f + __expf(-gf[k]))) * uf[k];
        o4[i] = out_f16 ? pack_f16_8(gf) : pack_bf16_8(gf);
    }
}

namespace {

__device__ __forceinline__ float block_max256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    float m = (threadIdx.x < 8) ? sm[threadIdx.x] : 0.0f;
    if (warp == 0) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) sm[0] = m;
    }
    __syncthreads();
    return sm[0];
}

}  // namespace

// RMSNorm + dynamic per-row NVFP4 quant4 (writes row_act[r] = row_amax / (6*448)).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_rmsnorm_quant4_dyn(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    uint8_t* __restrict__ a_codes,
    uint8_t* __restrict__ a_scales,
    float* __restrict__ row_act,
    int hidden,
    float eps
) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const int blks = hidden >> 4;
    const uint4* src4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * hidden);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    uint2* dst_c = reinterpret_cast<uint2*>(a_codes + static_cast<size_t>(r) * (hidden >> 1));
    uint8_t* dst_s = a_scales + static_cast<size_t>(r) * blks;

    float sq = 0.0f;
    for (int i = tid; i < (hidden >> 3); i += 256) {
        float f[8]; unpack_bf16_8(src4[i], f);
#pragma unroll
        for (int e = 0; e < 8; ++e) sq += f[e] * f[e];
    }
    const float inv = rsqrtf(block_sum256(sq) / static_cast<float>(hidden) + eps);

    float rmax = 0.0f;
    for (int i = tid; i < (hidden >> 3); i += 256) {
        float f[8]; unpack_bf16_8(src4[i], f);
        const float4 wa = w4[2 * i], wb = w4[2 * i + 1];
        const float ww[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) rmax = fmaxf(rmax, fabsf(f[e] * inv * ww[e]));
    }
    rmax = block_max256(rmax);
    const float act = (rmax > 0.0f) ? (rmax / (6.0f * 448.0f)) : 1.0f;
    const float inv_act = (rmax > 0.0f) ? ((6.0f * 448.0f) / rmax) : 1.0f;
    if (tid == 0) row_act[r] = act;

    for (int b = tid; b < blks; b += 256) {
        float f0[8], f1[8];
        unpack_bf16_8(src4[2 * b], f0);
        unpack_bf16_8(src4[2 * b + 1], f1);
        const float4 w0 = w4[4 * b], w1 = w4[4 * b + 1], w2 = w4[4 * b + 2], w3 = w4[4 * b + 3];
        const float ww0[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        const float ww1[8] = {w2.x, w2.y, w2.z, w2.w, w3.x, w3.y, w3.z, w3.w};
        float bmax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            f0[e] = __bfloat162float(__float2bfloat16_rn(f0[e] * inv * ww0[e]));
            f1[e] = __bfloat162float(__float2bfloat16_rn(f1[e] * inv * ww1[e]));
            bmax = fmaxf(bmax, fabsf(f0[e]));
            bmax = fmaxf(bmax, fabsf(f1[e]));
        }
        const nvfp4q::Scale s = nvfp4q::block_scale(bmax, inv_act);
        uint32_t lo = 0u, hi = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            lo |= (nvfp4q::e2m1(f0[2 * e] * s.mul) | (nvfp4q::e2m1(f0[2 * e + 1] * s.mul) << 4)) << (8 * e);
            hi |= (nvfp4q::e2m1(f1[2 * e] * s.mul) | (nvfp4q::e2m1(f1[2 * e + 1] * s.mul) << 4)) << (8 * e);
        }
        dst_c[b] = make_uint2(lo, hi);
        dst_s[b] = static_cast<uint8_t>(s.sf8);
    }
}

// Fused post-FFN norm + residual add into h + next pre-attn RMSNorm + dynamic per-row NVFP4 quant4!
// Register-resident 1-read implementation (hidden <= 8192 -> blks <= 512 -> 2 blocks/thread, zero hd4 re-read!).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_postnorm_add_rmsnorm_quant4_dyn(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ sub,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    uint8_t* __restrict__ a_codes,
    uint8_t* __restrict__ a_scales,
    float* __restrict__ row_act,
    int hidden,
    float eps_post,
    float eps_next
) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const int blks = hidden >> 4;
    uint4* hd4 = reinterpret_cast<uint4*>(h + static_cast<int64_t>(r) * hidden);
    const uint4* sd4 = reinterpret_cast<const uint4*>(sub + static_cast<int64_t>(r) * hidden);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_next);
    uint2* dst_c = reinterpret_cast<uint2*>(a_codes + static_cast<size_t>(r) * (hidden >> 1));
    uint8_t* dst_s = a_scales + static_cast<size_t>(r) * blks;

    uint4 s0[2], s1[2], h0[2], h1[2];
    float sq_sub = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int b = tid + k * 256;
        if (b < blks) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
            mg_ld_evict_32(&sd4[2 * b], s0[k], s1[k]);
#else
            s0[k] = sd4[2 * b];
            s1[k] = sd4[2 * b + 1];
#endif
            float f0[8], f1[8];
            unpack_bf16_8(s0[k], f0);
            unpack_bf16_8(s1[k], f1);
#pragma unroll
            for (int e = 0; e < 8; ++e) sq_sub += f0[e] * f0[e] + f1[e] * f1[e];
        }
    }
    const float inv_post = rsqrtf(block_sum256(sq_sub) / static_cast<float>(hidden) + eps_post);

    float sq_h = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int b = tid + k * 256;
        if (b < blks) {
            const int i0 = 2 * b, i1 = 2 * b + 1;
            uint4 hu0, hu1;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
            mg_ld_evict_32(&hd4[i0], hu0, hu1);
#else
            hu0 = hd4[i0];
            hu1 = hd4[i1];
#endif
            float sf0[8], hf0[8], sf1[8], hf1[8];
            unpack_bf16_8(s0[k], sf0); unpack_bf16_8(hu0, hf0);
            unpack_bf16_8(s1[k], sf1); unpack_bf16_8(hu1, hf1);
            const float4 wa0 = wp4[2 * i0], wb0 = wp4[2 * i0 + 1];
            const float4 wa1 = wp4[2 * i1], wb1 = wp4[2 * i1 + 1];
            const float ww0[8] = {wa0.x, wa0.y, wa0.z, wa0.w, wb0.x, wb0.y, wb0.z, wb0.w};
            const float ww1[8] = {wa1.x, wa1.y, wa1.z, wa1.w, wb1.x, wb1.y, wb1.z, wb1.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                hf0[e] += __bfloat162float(__float2bfloat16_rn(sf0[e] * inv_post * ww0[e]));
                hf1[e] += __bfloat162float(__float2bfloat16_rn(sf1[e] * inv_post * ww1[e]));
            }
            h0[k] = pack_bf16_8(hf0);
            h1[k] = pack_bf16_8(hf1);
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
            mg_st_evict_32(&hd4[i0], h0[k], h1[k]);
#else
            hd4[i0] = h0[k];
            hd4[i1] = h1[k];
#endif
            float hq0[8], hq1[8];
            unpack_bf16_8(h0[k], hq0); unpack_bf16_8(h1[k], hq1);
#pragma unroll
            for (int e = 0; e < 8; ++e) sq_h += hq0[e] * hq0[e] + hq1[e] * hq1[e];
        }
    }
    const float inv_next = rsqrtf(block_sum256(sq_h) / static_cast<float>(hidden) + eps_next);

    // Normalize in registers, compute per-block amax & global row amax (zero hd4/wn4 re-read!).
    uint4 n0[2], n1[2];
    float bmax_r[2] = {0.0f, 0.0f};
    float rmax = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int b = tid + k * 256;
        if (b < blks) {
            float f0[8], f1[8];
            unpack_bf16_8(h0[k], f0);
            unpack_bf16_8(h1[k], f1);
            const float4 w0 = wn4[4 * b], w1 = wn4[4 * b + 1], w2 = wn4[4 * b + 2], w3 = wn4[4 * b + 3];
            const float ww0[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float ww1[8] = {w2.x, w2.y, w2.z, w2.w, w3.x, w3.y, w3.z, w3.w};
            float bm = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                f0[e] = __bfloat162float(__float2bfloat16_rn(f0[e] * inv_next * ww0[e]));
                f1[e] = __bfloat162float(__float2bfloat16_rn(f1[e] * inv_next * ww1[e]));
                bm = fmaxf(bm, fabsf(f0[e]));
                bm = fmaxf(bm, fabsf(f1[e]));
            }
            n0[k] = pack_bf16_8(f0);
            n1[k] = pack_bf16_8(f1);
            bmax_r[k] = bm;
            rmax = fmaxf(rmax, bm);
        }
    }
    rmax = block_max256(rmax);
    const float act = (rmax > 0.0f) ? (rmax / (6.0f * 448.0f)) : 1.0f;
    const float inv_act = (rmax > 0.0f) ? ((6.0f * 448.0f) / rmax) : 1.0f;
    if (tid == 0) row_act[r] = act;

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int b = tid + k * 256;
        if (b < blks) {
            float f0[8], f1[8];
            unpack_bf16_8(n0[k], f0);
            unpack_bf16_8(n1[k], f1);
            const nvfp4q::Scale s = nvfp4q::block_scale(bmax_r[k], inv_act);
            uint32_t lo = 0u, hi = 0u;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                lo |= (nvfp4q::e2m1(f0[2 * e] * s.mul) | (nvfp4q::e2m1(f0[2 * e + 1] * s.mul) << 4)) << (8 * e);
                hi |= (nvfp4q::e2m1(f1[2 * e] * s.mul) | (nvfp4q::e2m1(f1[2 * e + 1] * s.mul) << 4)) << (8 * e);
            }
            dst_c[b] = make_uint2(lo, hi);
            dst_s[b] = static_cast<uint8_t>(s.sf8);
        }
    }
}

// Dynamic per-row NVFP4 quant4 of BF16 [rows, K] (for gated attention output -> o_proj W4A4 prefill!).
// Register-resident 1-read + hardware e2m1x2/e4m3x2 on sm_121a for K <= 4096 (blks <= 256).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_quant4_dyn_bf16(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ a_codes,
    uint8_t* __restrict__ a_scales,
    float* __restrict__ row_act,
    int K
) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const int blks = K >> 4;
    const uint4* src4 = reinterpret_cast<const uint4*>(src + static_cast<int64_t>(r) * K);
    uint2* dst_c = reinterpret_cast<uint2*>(a_codes + static_cast<size_t>(r) * (K >> 1));
    uint8_t* dst_s = a_scales + static_cast<size_t>(r) * blks;

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    if (blks <= 256) {
        float f0[8], f1[8], bmax = 0.0f;
        if (tid < blks) {
            unpack_bf16_8(src4[2 * tid], f0);
            unpack_bf16_8(src4[2 * tid + 1], f1);
#pragma unroll
            for (int e = 0; e < 8; ++e) bmax = fmaxf(bmax, fmaxf(fabsf(f0[e]), fabsf(f1[e])));
        }
        const float rmax = block_max256(bmax);
        const float act = (rmax > 0.0f) ? (rmax * (1.0f / (6.0f * 448.0f))) : 1.0f;
        const float inv_act = (rmax > 0.0f) ? ((6.0f * 448.0f) * __frcp_rn(rmax)) : 1.0f;
        if (tid == 0) row_act[r] = act;
        if (tid < blks) {
            uint16_t p8;
            const float v = inv_act * (bmax * (1.0f / 6.0f));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;\n" : "=h"(p8) : "f"(v));
            const uint8_t sf8 = static_cast<uint8_t>(p8 & 0xFFu);
            uint32_t h2;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(p8));
            const float sf = __half22float2(*reinterpret_cast<const __half2*>(&h2)).x;
            const float mul = (sf != 0.0f) ? (inv_act * __frcp_rn(sf)) : 0.0f;
            dst_c[tid] = make_uint2(
                mg_pack_e2m1x8(f0[0]*mul, f0[1]*mul, f0[2]*mul, f0[3]*mul, f0[4]*mul, f0[5]*mul, f0[6]*mul, f0[7]*mul),
                mg_pack_e2m1x8(f1[0]*mul, f1[1]*mul, f1[2]*mul, f1[3]*mul, f1[4]*mul, f1[5]*mul, f1[6]*mul, f1[7]*mul));
            dst_s[tid] = sf8;
        }
        return;
    }
#endif

    float rmax = 0.0f;
    for (int i = tid; i < (K >> 3); i += 256) {
        float f[8]; unpack_bf16_8(src4[i], f);
#pragma unroll
        for (int e = 0; e < 8; ++e) rmax = fmaxf(rmax, fabsf(f[e]));
    }
    rmax = block_max256(rmax);
    const float act = (rmax > 0.0f) ? (rmax / (6.0f * 448.0f)) : 1.0f;
    const float inv_act = (rmax > 0.0f) ? ((6.0f * 448.0f) / rmax) : 1.0f;
    if (tid == 0) row_act[r] = act;

    for (int b = tid; b < blks; b += 256) {
        float f0[8], f1[8];
        unpack_bf16_8(src4[2 * b], f0);
        unpack_bf16_8(src4[2 * b + 1], f1);
        float bmax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { bmax = fmaxf(bmax, fabsf(f0[e])); bmax = fmaxf(bmax, fabsf(f1[e])); }
        const nvfp4q::Scale s = nvfp4q::block_scale(bmax, inv_act);
        uint32_t lo = 0u, hi = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            lo |= (nvfp4q::e2m1(f0[2 * e] * s.mul) | (nvfp4q::e2m1(f0[2 * e + 1] * s.mul) << 4)) << (8 * e);
            hi |= (nvfp4q::e2m1(f1[2 * e] * s.mul) | (nvfp4q::e2m1(f1[2 * e + 1] * s.mul) << 4)) << (8 * e);
        }
        dst_c[b] = make_uint2(lo, hi);
        dst_s[b] = static_cast<uint8_t>(s.sf8);
    }
}
