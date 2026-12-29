// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold contributors. Copyright 2026 MiaAI-Lab.
// Hyperpan SM121 row-major vision GEMM using TensorFold's qmm_frag
// primitives. No activation quantization or retained dequantized weights.
#pragma once
#include "vision.cuh"
#include "src/glimmer/vision/vision.h"
#include <cuda_fp4.h>

namespace mg_vis {
using glimmer::Precision;
using glimmer::vision::Matrix;

// One coalesced vector per load. Each vector belongs to exactly one
// E8M0/32 or E4M3/16 block. Round once to BF16 before FP32 accumulation.
template <Precision type>
__device__ __forceinline__ uint4 weight8(Matrix w, unsigned i) {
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

// 128x128 output tile, 32x64 per warp.
// XOR swizzle the four 16-byte vectors in each shared row.
__device__ __forceinline__ int address(int row, int vec) {
    return row * 4 + (vec ^ ((row >> 1) & 3));
}
enum class Epilogue { linear, gelu, residual };

template <Precision type>
__device__ __forceinline__ void gemm(const uint16_t* x, Matrix w, uint16_t* y, int rows, Epilogue op) {
    constexpr int BN = 128, NT = BN / 16;
    __shared__ union Storage {
        struct { uint4 a[2][128 * 4], b[2][BN * 4]; } in;
        __nv_bfloat162 out[128][BN / 2];
    } sm;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int2 tile = qmm_frag::tile_of(blockIdx.y * gridDim.x + blockIdx.x, rows, w.n, 128, BN, 8);
    const int m = tile.x, n = tile.y;
    const int wm = (warp / 2) * 32, wn = (warp % 2) * (BN / 2);
    const int row = tid / 4, vec = tid % 4;
    auto load = [&](int k, int stage) {
        int offset = k + vec * 8;
#pragma unroll
        for (int i = 0; i < 128; i += 64) {
            int r = m + row + i;
            qmm_frag::cp16z(&sm.in.a[stage][address(row + i, vec)], x + min(r, rows - 1) * w.k + offset, r < rows);
        }
#pragma unroll
        for (int i = 0; i < BN; i += 64) {
            auto* dest = &sm.in.b[stage][address(row + i, vec)];
            unsigned idx = (n + row + i) * w.k + offset;
            if constexpr (type == Precision::bf16)
                qmm_frag::cp16(dest, w.data + idx * 2);
            else
                *dest = weight8<type>(w, idx);
        }
        qmm_frag::commit();
    };
    float acc[2][NT][4] = {};
    load(0, 0);
#pragma unroll 2
    for (int k = 0; k < w.k; k += 32) {
        int stage = (k / 32) & 1;
        qmm_frag::wait<0>();
        __syncthreads();
        // Keep both stages uniform, including a harmless last prefetch.
        load(min(k + 32, w.k - 32), stage ^ 1);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            uint32_t af[2][4], bf[NT / 2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                qmm_frag::ldmatrix4(af[i], &sm.in.a[stage][address(wm + i * 16 + lane % 16, t * 2 + lane / 16)]);
#pragma unroll
            for (int j = 0; j < NT / 2; ++j) {
                int r = wn + j * 16 + lane % 8 + (lane / 16) * 8, v = t * 2 + (lane / 8) % 2;
                qmm_frag::ldmatrix4(bf[j], &sm.in.b[stage][address(r, v)]);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j)
                    qmm_frag::mma(acc[i][j], af[i], bf[j / 2][j % 2 * 2], bf[j / 2][j % 2 * 2 + 1]);
        }
    }
    // Reuse both stages to transpose the warp fragments to coalesced
    // stores. Rounding here preserves the original projection boundary.
    qmm_frag::wait<0>();
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = wm + i * 8 + lane / 4;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const auto* f = &acc[i / 2][j][(i % 2) * 2];
            int c = wn / 2 + j * 4 + lane % 4;
            sm.out[r][c ^ ((r & 7) * 4)] = __floats2bfloat162_rn(f[0], f[1]);
        }
    }
    __syncthreads();
    // Keep the exact erfc epilogue compact, even on a full output tile.
#pragma unroll 1
    for (int z = tid * 4; z < 128 * BN; z += 256 * 4) {
        int r = z / BN, c = z % BN;
        if (m + r >= rows)
            break;
        auto* dest = reinterpret_cast<uint2*>(y + (m + r) * w.n + n + c);
        auto val = *reinterpret_cast<uint2*>(&sm.out[r][(c / 2) ^ ((r & 7) * 4)]);
        uint2 res = op == Epilogue::residual ? *dest : make_uint2(0, 0);
        uint2 bias = w.bias ? *reinterpret_cast<const uint2*>(w.bias + n + c) : make_uint2(0, 0);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            auto& pair = reinterpret_cast<__nv_bfloat162*>(&val)[i];
            auto f = __bfloat1622float2(pair);
            if (op == Epilogue::residual) {
                auto a = __bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(&res)[i]);
                f.x += a.x;
                f.y += a.y;
            }
            if (w.bias) {
                auto b = __bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(&bias)[i]);
                f.x += b.x;
                f.y += b.y;
            }
            if (op == Epilogue::gelu) {
                f.x = gelu_erf(f.x);
                f.y = gelu_erf(f.y);
            }
            pair = __floats2bfloat162_rn(f.x, f.y);
        }
        *dest = val;
    }
}
} // namespace mg_vis

extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_gemm_mxfp8(const uint16_t* x, mg_vis::Matrix w, uint16_t* y, int rows,
                     mg_vis::Epilogue op = mg_vis::Epilogue::linear) {
    mg_vis::gemm<glimmer::Precision::fp8>(x, w, y, rows, op);
}
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_gemm_nvfp4(const uint16_t* x, mg_vis::Matrix w, uint16_t* y, int rows,
                     mg_vis::Epilogue op = mg_vis::Epilogue::linear) {
    mg_vis::gemm<glimmer::Precision::nvfp4>(x, w, y, rows, op);
}
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_gemm_bf16(const uint16_t* x, mg_vis::Matrix w, uint16_t* y, int rows,
                     mg_vis::Epilogue op = mg_vis::Epilogue::linear) {
    mg_vis::gemm<glimmer::Precision::bf16>(x, w, y, rows, op);
}
