// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold contributors. Copyright 2026 MiaAI-Lab.
// Hyperpan SM121 row-major vision GEMM using TensorFold's qmm_frag
// primitives. No activation quantization or retained dequantized weights.
#pragma once
#include "common/qmm_frag.cuh"
#include "src/glimmer/vision/vision.h"
#include <cuda_fp4.h>

namespace mg_vis {
using glimmer::Precision;
using glimmer::vision::Matrix;

// One coalesced vector per thread. Each vector belongs to exactly one
// E8M0/32 or E4M3/16 block. Round once to BF16 before FP32 accumulation.
template <Precision type>
__device__ __forceinline__ uint4 weight8(Matrix w, int i) {
    if constexpr (type == Precision::bf16)
        return reinterpret_cast<const uint4*>(w.data)[i / 8];
    if constexpr (type == Precision::fp8) {
        const uint2 code = reinterpret_cast<const uint2*>(w.data)[i / 8];
        const unsigned e = w.scales[i / 32];
        // E8M0 has no zero. 0x00 represents 2^-127.
        const unsigned bits = e ? e << 7 : 0x40;
        const unsigned scale = bits | (bits << 16);
        using namespace tf_common;
        return make_uint4(mul2(fp8pair(code.x), scale), mul2(fp8pair(code.x >> 16), scale),
                          mul2(fp8pair(code.y), scale), mul2(fp8pair(code.y >> 16), scale));
    }
    const unsigned code = reinterpret_cast<const unsigned*>(w.data)[i / 8];
    const float scale = tf_common::e4m3f(w.scales[i / 16]) * w.scale;
    uint4 out;
    auto pairs = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half2 pair = __nv_cvt_fp4x2_to_halfraw2(uint8_t(code >> (8 * j)), __NV_E2M1);
        const float2 f = __half22float2(pair);
        pairs[j] = __floats2bfloat162_rn(f.x * scale, f.y * scale);
    }
    return out;
}

// 128x64 output tile. Each warp computes 32x32 with two 16x16 fragments
// per operand. XOR swizzle the four 16-byte vectors in each shared row.
__device__ __forceinline__ int address(int row, int vec) {
    return row * 4 + (vec ^ ((row >> 1) & 3));
}
template <Precision type>
__device__ __forceinline__ void gemm(const uint16_t* x, Matrix w, uint16_t* y, int rows) {
    __shared__ uint4 a[128 * 4], b[64 * 4];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int m = blockIdx.y * 128, n = blockIdx.x * 64;
    const int wm = (warp / 2) * 32, wn = (warp % 2) * 32;
    const int row = tid / 4, vec = tid % 4;
    float acc[2][4][4] = {};
    for (int k = 0; k < w.k; k += 32) {
        int offset = k + vec * 8;
#pragma unroll
        for (int i = 0; i < 128; i += 64) {
            int r = m + row + i;
            qmm_frag::cp16z(&a[address(row + i, vec)], x + min(r, rows - 1) * w.k + offset, r < rows);
        }
        qmm_frag::commit();
        b[address(row, vec)] = weight8<type>(w, (n + row) * w.k + offset);
        qmm_frag::wait<0>();
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            uint32_t af[2][4], bf[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int r = i * 16 + lane % 16, v = t * 2 + lane / 16;
                qmm_frag::ldmatrix4(af[i], &a[address(wm + r, v)]);
                qmm_frag::ldmatrix4(bf[i], &b[address(wn + r, v)]);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    qmm_frag::mma(acc[i][j], af[i], bf[j / 2][j % 2], bf[j / 2][j % 2 + 2]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = m + wm + i * 8 + lane / 4;
        if (r < rows) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto* f = &acc[i / 2][j][(i % 2) * 2];
                int c = n + wn + j * 8 + (lane % 4) * 2;
                *reinterpret_cast<__nv_bfloat162*>(y + r * w.n + c) = __floats2bfloat162_rn(f[0], f[1]);
            }
        }
    }
}
} // namespace mg_vis

extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_gemm_mxfp8(const uint16_t* x, mg_vis::Matrix w, uint16_t* y, int rows) {
    mg_vis::gemm<glimmer::Precision::fp8>(x, w, y, rows);
}
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_gemm_nvfp4(const uint16_t* x, mg_vis::Matrix w, uint16_t* y, int rows) {
    mg_vis::gemm<glimmer::Precision::nvfp4>(x, w, y, rows);
}
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_gemm_bf16(const uint16_t* x, mg_vis::Matrix w, uint16_t* y, int rows) {
    mg_vis::gemm<glimmer::Precision::bf16>(x, w, y, rows);
}
