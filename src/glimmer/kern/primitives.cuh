// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiaAI-Lab and TensorFold contributors.
// Hyperpan adaptation of muse_glimmer.cu. Only the sm_121a text path is included.
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <math_constants.h>
#include <stdint.h>

#include "mma4.cuh"
#include "nvfp4q.cuh"
#include "common/qmm_frag.cuh"
#include "prefill_attention.cuh"
#include "paged_attn.cuh"

namespace {

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum32(v);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    float total = (threadIdx.x < 8) ? sm[threadIdx.x] : 0.0f;
    if (warp == 0) total = warp_sum32(total);
    if (threadIdx.x == 0) sm[0] = total;
    __syncthreads();
    return sm[0];
}

__device__ __forceinline__ float e2m1_lut(uint32_t nib) {
    static constexpr float LUT[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return LUT[nib & 15u];
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return static_cast<float>(v);
}

__device__ __forceinline__ void unpack_bf16_8(const uint4& v, float (&f)[8]) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 p = __bfloat1622float2(h[k]);
        f[2 * k] = p.x;
        f[2 * k + 1] = p.y;
    }
}

__device__ __forceinline__ void unpack_f16_8(const uint4& v, float (&f)[8]) {
    const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 p = __half22float2(h[k]);
        f[2 * k] = p.x;
        f[2 * k + 1] = p.y;
    }
}

__device__ __forceinline__ uint32_t pack_f16_2(float a, float b) {
    const float ca = fminf(fmaxf(a, -65504.0f), 65504.0f);
    const float cb = fminf(fmaxf(b, -65504.0f), 65504.0f);
    const __half2 h = __floats2half2_rn(ca, cb);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 pack_bf16_8(const float (&f)[8]) {
    uint4 out;
    __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        h[k] = __floats2bfloat162_rn(f[2 * k], f[2 * k + 1]);
    }
    return out;
}

__device__ __forceinline__ uint4 pack_f16_8(const float (&f)[8]) {
    uint4 out;
    __half2* h = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a = fminf(fmaxf(f[2 * k], -65504.0f), 65504.0f);
        const float b = fminf(fmaxf(f[2 * k + 1], -65504.0f), 65504.0f);
        h[k] = __floats2half2_rn(a, b);
    }
    return out;
}

__device__ __forceinline__ float mg_fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float mg_fast_rowsum4(const float (&c)[4]) {
    float s = (c[0] + c[1]) + (c[2] + c[3]);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    return s;
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
__device__ __forceinline__ void mg_cvt_e2m1x2_pair(uint16_t b01, uint32_t& out0, uint32_t& out1) {
    asm("{\n.reg .b8 r0, r1;\n"
        "mov.b16 {r0, r1}, %2;\n"
        "cvt.rn.f16x2.e2m1x2 %0, r0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, r1;\n}\n"
        : "=r"(out0), "=r"(out1) : "h"(b01));
}

__device__ __forceinline__ void mg_cvt_e2m1x4_qmmf(uint32_t ww, int kt_odd, uint32_t& out0, uint32_t& out1) {
    uint32_t f0, f1;
    if (!kt_odd) {
        asm("{\n.reg .b8 b0, b1, b2, b3;\n"
            "mov.b32 {b0, b1, b2, b3}, %2;\n"
            "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
            "cvt.rn.f16x2.e2m1x2 %1, b2;\n}\n"
            : "=r"(f0), "=r"(f1) : "r"(ww));
    } else {
        asm("{\n.reg .b8 b0, b1, b2, b3;\n"
            "mov.b32 {b0, b1, b2, b3}, %2;\n"
            "cvt.rn.f16x2.e2m1x2 %0, b1;\n"
            "cvt.rn.f16x2.e2m1x2 %1, b3;\n}\n"
            : "=r"(f0), "=r"(f1) : "r"(ww));
    }
    out0 = __byte_perm(f0, f1, 0x5410u);
    out1 = __byte_perm(f0, f1, 0x7632u);
}

__device__ __forceinline__ uint32_t mg_cvt_e4m3x2_f16x2(uint16_t packed_u16) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(packed_u16));
    return out;
}

__device__ __forceinline__ uint32_t mg_mul_f16x2(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint16_t mg_cvt_f32x2_e4m3x2(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint32_t mg_pack_e4m3x4(float a, float b, float c, float d) {
    const uint16_t lo = mg_cvt_f32x2_e4m3x2(a, b);
    const uint16_t hi = mg_cvt_f32x2_e4m3x2(c, d);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t mg_pack_e2m1x8(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7
) {
    uint32_t out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
}

__device__ __forceinline__ uint8_t mg_pack_e2m1x2(float a, float b) {
    uint16_t out;
    asm("{\n.reg .b8 r;\ncvt.rn.satfinite.e2m1x2.f32 r, %2, %1;\nmov.b16 %0, {r, r};\n}\n"
        : "=h"(out) : "f"(a), "f"(b));
    return static_cast<uint8_t>(out & 0xFFu);
}

__device__ __forceinline__ void mg_mma_fp4_nv(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb
) {
    constexpr uint16_t z = 0;
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%13,{%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
}

// Dequantize 8 consecutive FP8 E4M3 elements using their per-32-element __half scale into float[8].
// Uses hardware cvt.rn.f16x2.e4m3x2 + FP32 scale multiply (zero FP16 subnormal loss or overflow).
__device__ __forceinline__ void mg_dequant_fp8_8_to_f32(
    const uint8_t* __restrict__ data8,
    __half hs,
    float (&out)[8]
) {
    const uint2 raw = *reinterpret_cast<const uint2*>(data8);
    const float sf = __half2float(hs);
    const uint32_t h0 = mg_cvt_e4m3x2_f16x2(static_cast<uint16_t>(raw.x & 0xFFFFu));
    const uint32_t h1 = mg_cvt_e4m3x2_f16x2(static_cast<uint16_t>(raw.x >> 16));
    const uint32_t h2 = mg_cvt_e4m3x2_f16x2(static_cast<uint16_t>(raw.y & 0xFFFFu));
    const uint32_t h3 = mg_cvt_e4m3x2_f16x2(static_cast<uint16_t>(raw.y >> 16));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    out[0] = f0.x * sf; out[1] = f0.y * sf;
    out[2] = f1.x * sf; out[3] = f1.y * sf;
    out[4] = f2.x * sf; out[5] = f2.y * sf;
    out[6] = f3.x * sf; out[7] = f3.y * sf;
}

__device__ __forceinline__ uint4 mg_dequant_fp8_8_to_bf16_u4(
    const uint8_t* __restrict__ data8,
    __half hs
) {
    float f[8];
    mg_dequant_fp8_8_to_f32(data8, hs, f);
    uint4 out;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out);
    oh[0] = __floats2bfloat162_rn(f[0], f[1]);
    oh[1] = __floats2bfloat162_rn(f[2], f[3]);
    oh[2] = __floats2bfloat162_rn(f[4], f[5]);
    oh[3] = __floats2bfloat162_rn(f[6], f[7]);
    return out;
}
#else
__device__ __forceinline__ uint16_t mg_cvt_f32x2_e4m3x2(float, float) { __trap(); return 0; }
__device__ __forceinline__ uint32_t mg_cvt_e4m3x2_f16x2(uint16_t) { __trap(); return 0; }
__device__ __forceinline__ uint32_t mg_pack_e4m3x4(float, float, float, float) { __trap(); return 0; }
__device__ __forceinline__ void mg_dequant_fp8_8_to_f32(const uint8_t*, __half, float (&out)[8]) {
    __trap();
    for (int i = 0; i < 8; ++i) out[i] = 0.0f;
}
__device__ __forceinline__ uint4 mg_dequant_fp8_8_to_bf16_u4(const uint8_t*, __half) {
    __trap();
    return make_uint4(0u, 0u, 0u, 0u);
}
#endif

// Pair adjacent K fragments before distributing them to four MMA lanes.
// The wide MLP gate/up decoder consumes this intermediate layout directly.
__device__ __forceinline__ uint32_t qmmf_pairs(uint32_t u) {
    uint32_t p = __byte_perm(u, 0u, 0x3120u);
    uint32_t diff = ((p >> 4) ^ p) & 0x00F000F0u;
    return p ^ diff ^ (diff << 4);
}
__device__ __forceinline__ uint32_t qmmf_to_mma4_b(uint32_t u, int t) {
    uint32_t p = qmmf_pairs(u);
    uint32_t q = __shfl_xor_sync(0xffffffffu, p, 1);
    uint32_t s = (t & 1) ? __byte_perm(q, p, 0x7351u) : __byte_perm(p, q, 0x6240u);
    uint32_t r = __shfl_xor_sync(0xffffffffu, s, 2);
    return (t & 2) ? __byte_perm(r, s, 0x7632u) : __byte_perm(s, r, 0x5410u);
}

// Exact inverse of qmmf_to_mma4_b (self-inverse stages in reverse order):
// restores qmmf-packed FP4 uint32 word from native sm_121a mma_fp4 B layout.
__device__ __forceinline__ uint32_t mma4_to_qmmf_b(uint32_t v, int t) {
    uint32_t r = __shfl_xor_sync(0xffffffffu, v, 2);
    uint32_t s = (t & 2) ? __byte_perm(r, v, 0x7632u) : __byte_perm(v, r, 0x5410u);
    uint32_t q = __shfl_xor_sync(0xffffffffu, s, 1);
    uint32_t p = (t & 1) ? __byte_perm(q, s, 0x7351u) : __byte_perm(s, q, 0x6240u);
    uint32_t diff = ((p >> 4) ^ p) & 0x00F000F0u;
    p ^= diff | (diff << 4);
    return __byte_perm(p, 0u, 0x3120u);
}

__device__ __forceinline__ void cp8z(void* dst, const void* src, bool pred) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    const int n = pred ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(a), "l"(src), "r"(n));
}

__device__ __forceinline__ void mg_mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(b))), "r"(n) : "memory");
}

__device__ __forceinline__ void mg_mbar_arrive(uint64_t* b) {
    asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(b))) : "memory");
}

__device__ __forceinline__ void mg_mbar_copies(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(b))) : "memory");
}

__device__ __forceinline__ void mg_mbar_wait(uint64_t* b, uint32_t phase) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(b));
    asm volatile("{\n.reg .pred p;\nL_MG_W%=:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra L_MG_W%=;\n}\n"
                 :: "r"(a), "r"(phase) : "memory");
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
__device__ __forceinline__ void mg_mbar_wait_sleep(uint64_t* b, uint32_t phase) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(b));
    asm volatile("{\n.reg .pred p;\nL_MG_WS%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x989680;\n@!p bra L_MG_WS%=;\n}\n"
                 :: "r"(a), "r"(phase) : "memory");
}

__device__ __forceinline__ bool mg_elect_one() {
    uint32_t r;
    asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(r));
    return r != 0;
}

__device__ __forceinline__ void mg_mbar_arrive_tx(uint64_t* m, uint32_t tx_bytes) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mg_tma_load_1d(void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t m = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(s), "l"(gmem_src), "r"(bytes), "r"(m) : "memory");
}

__device__ __forceinline__ void mg_tma_load_1d_evict(void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar) {
    constexpr uint64_t kEvictFirst = 0x12F0000000000000ULL;
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t m = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
        :: "r"(s), "l"(gmem_src), "r"(bytes), "r"(m), "l"(kEvictFirst) : "memory");
}

__device__ __forceinline__ void mg_tma_load_2d(void* smem_dst, const CUtensorMap* tmap, int x, int y, uint64_t* mbar) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t m = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(s), "l"(tmap), "r"(x), "r"(y), "r"(m) : "memory");
}

__device__ __forceinline__ void mg_ld_evict_32(const void* p, uint4& a, uint4& b) {
    asm volatile("ld.global.L1::evict_first.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
                   "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                 : "l"(p));
}

__device__ __forceinline__ void mg_st_evict_32(void* p, const uint4& a, const uint4& b) {
    asm volatile("st.global.L1::no_allocate.L2::evict_first.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
                 :: "l"(p), "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
                    "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w));
}
#endif

}  // namespace
