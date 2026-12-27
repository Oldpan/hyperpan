// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiaAI-Lab and TensorFold contributors.
// Hyperpan adaptation of muse_glimmer.cu. Only the sm_121a text path is included.
#pragma once

// Fused vectorized QK-RMSNorm + NEOX RoPE + direct paged KV write for prefill (in-place Q, zero x.kv traffic, zero kvWrite!).
// Computes cos/sin ONCE per row in SMEM (34x fewer __sincosf calls than per-head!).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_qk_norm_rope_paged_prefill(
    __nv_bfloat16* __restrict__ q_io,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ kc,
    __nv_bfloat16* __restrict__ vc,
    const int* __restrict__ PT,
    int64_t PS,
    int p0,
    int H,
    int HK,
    int use_rope,
    float qk_scale,
    float eps,
    int kv_fp8
) {
    constexpr int D = 128;
    constexpr int HALF = 64;
    __shared__ float sm_cos[HALF];
    __shared__ float sm_sin[HALF];

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_stride = kv_fp8 ? (HK * 68) : (HK * D);

    if (use_rope) {
        if (tid < HALF) {
            const float p = static_cast<float>(p0 + r);
            __sincosf(p * inv_freq[tid], &sm_sin[tid], &sm_cos[tid]);
        }
        __syncthreads();
    }

    const int64_t kv_at = key_at(PT, PS, static_cast<int64_t>(p0 + r), kv_stride);
    const int total = H + 2 * HK;

    for (int hidx = warp; hidx < total; hidx += 8) {
        if (hidx >= H + HK) {
            const int vh = hidx - (H + HK);
            if (lane < 16) {
                const uint4 val = reinterpret_cast<const uint4*>(v_in + (static_cast<int64_t>(r) * HK + vh) * D)[lane];
                if (kv_fp8) {
                    const __nv_bfloat162* vh2 = reinterpret_cast<const __nv_bfloat162*>(&val);
                    float f[8];
                    float am = 0.0f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 p = __bfloat1622float2(vh2[e]);
                        f[2 * e] = p.x; f[2 * e + 1] = p.y;
                        am = fmaxf(am, fmaxf(fabsf(p.x), fabsf(p.y)));
                    }
                    am = fmaxf(am, __shfl_xor_sync(0x0000FFFFu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0x0000FFFFu, am, 2));
                    const __half hs = __float2half_rn(fmaxf(am * (1.0f / 448.0f), 1.0e-7f));
                    const float qs = __half2float(hs);
                    const float inv_s = (am > 0.0f && qs > 0.0f) ? __frcp_rn(qs) : 0.0f;
                    uint8_t* vrow = reinterpret_cast<uint8_t*>(vc + kv_at);
                    reinterpret_cast<uint2*>(vrow + vh * D)[lane] = make_uint2(
                        mg_pack_e4m3x4(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s),
                        mg_pack_e4m3x4(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s)
                    );
                    if ((lane & 3) == 0) {
                        reinterpret_cast<__half*>(vrow + HK * D)[vh * 4 + (lane >> 2)] = hs;
                    }
                } else {
                    reinterpret_cast<uint4*>(vc + kv_at + vh * D)[lane] = val;
                }
            }
            continue;
        }
        const bool is_q = (hidx < H);
        const int head = is_q ? hidx : (hidx - H);
        const __nv_bfloat16* src = is_q
            ? (q_io + (static_cast<int64_t>(r) * H + head) * D)
            : (k_in + (static_cast<int64_t>(r) * HK + head) * D);

        const __nv_bfloat162 h_a = reinterpret_cast<const __nv_bfloat162*>(src)[lane];
        const __nv_bfloat162 h_b = reinterpret_cast<const __nv_bfloat162*>(src + HALF)[lane];
        float2 fa = __bfloat1622float2(h_a);
        float2 fb = __bfloat1622float2(h_b);

        const float sq = warp_sum32(fa.x * fa.x + fa.y * fa.y + fb.x * fb.x + fb.y * fb.y);
        const float inv = rsqrtf(sq * (1.0f / static_cast<float>(D)) + eps) * (is_q ? qk_scale : 1.0f);

        float a0 = __bfloat162float(__float2bfloat16_rn(fa.x * inv));
        float a1 = __bfloat162float(__float2bfloat16_rn(fa.y * inv));
        float b0 = __bfloat162float(__float2bfloat16_rn(fb.x * inv));
        float b1 = __bfloat162float(__float2bfloat16_rn(fb.y * inv));

        if (use_rope) {
            const float c0 = sm_cos[2 * lane], s0 = sm_sin[2 * lane];
            const float c1 = sm_cos[2 * lane + 1], s1 = sm_sin[2 * lane + 1];
            const float ra0 = a0 * c0 - b0 * s0;
            const float rb0 = b0 * c0 + a0 * s0;
            const float ra1 = a1 * c1 - b1 * s1;
            const float rb1 = b1 * c1 + a1 * s1;
            a0 = ra0; b0 = rb0; a1 = ra1; b1 = rb1;
        }

        if (is_q) {
            __nv_bfloat16* dst = q_io + (static_cast<int64_t>(r) * H + head) * D;
            reinterpret_cast<__nv_bfloat162*>(dst)[lane] = __floats2bfloat162_rn(a0, a1);
            reinterpret_cast<__nv_bfloat162*>(dst + HALF)[lane] = __floats2bfloat162_rn(b0, b1);
        } else if (kv_fp8) {
            float ama = fmaxf(fabsf(a0), fabsf(a1));
            float amb = fmaxf(fabsf(b0), fabsf(b1));
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                ama = fmaxf(ama, __shfl_xor_sync(0xffffffffu, ama, off));
                amb = fmaxf(amb, __shfl_xor_sync(0xffffffffu, amb, off));
            }
            const __half hsa = __float2half_rn(fmaxf(ama * (1.0f / 448.0f), 1.0e-7f));
            const __half hsb = __float2half_rn(fmaxf(amb * (1.0f / 448.0f), 1.0e-7f));
            const float qsa = __half2float(hsa), qsb = __half2float(hsb);
            const float inva = (ama > 0.0f && qsa > 0.0f) ? __frcp_rn(qsa) : 0.0f;
            const float invb = (amb > 0.0f && qsb > 0.0f) ? __frcp_rn(qsb) : 0.0f;
            uint8_t* krow = reinterpret_cast<uint8_t*>(kc + kv_at);
            reinterpret_cast<uint16_t*>(krow + head * D)[lane] = mg_cvt_f32x2_e4m3x2(a0 * inva, a1 * inva);
            reinterpret_cast<uint16_t*>(krow + head * D + HALF)[lane] = mg_cvt_f32x2_e4m3x2(b0 * invb, b1 * invb);
            if ((lane & 15) == 0) {
                const int g0 = lane >> 4;
                __half* ksc = reinterpret_cast<__half*>(krow + HK * D) + head * 4;
                ksc[g0] = hsa;
                ksc[2 + g0] = hsb;
            }
        } else {
            __nv_bfloat16* dst = kc + kv_at + head * D;
            reinterpret_cast<__nv_bfloat162*>(dst)[lane] = __floats2bfloat162_rn(a0, a1);
            reinterpret_cast<__nv_bfloat162*>(dst + HALF)[lane] = __floats2bfloat162_rn(b0, b1);
        }
    }
}

// Fused QK-RMSNorm + NEOX RoPE + pack x.kv + direct paged KV write for decode/verify (eliminates 52 kvWrite launches/round!).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) tf_mg_qk_norm_rope_paged_decode(
    AttnSegs sg,
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int* __restrict__ pos,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ kv_out,
    int H,
    int HK,
    int use_rope,
    float qk_scale,
    float eps,
    int kv_fp8
) {
    constexpr int D = 128;
    constexpr int HALF = 64;
    __shared__ float sm_cos[HALF];
    __shared__ float sm_sin[HALF];

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kvw = HK * D;
    const int kv_stride = kv_fp8 ? (HK * 68) : kvw;

    if (use_rope) {
        if (tid < HALF) {
            const float p = static_cast<float>(pos[r]);
            __sincosf(p * inv_freq[tid], &sm_sin[tid], &sm_cos[tid]);
        }
        __syncthreads();
    }

    const int seg = seg_of(sg, r);
    const int64_t kv_pos = static_cast<int64_t>(sg.META[seg][0]) + static_cast<int64_t>(r - sg.ROW0[seg]);
    const int64_t kv_at = key_at(sg.PT[seg], sg.PS, kv_pos, kv_stride);
    __nv_bfloat16* kc = sg.KC[seg];
    __nv_bfloat16* vc = sg.VC[seg];
    const int total = H + 2 * HK;

    for (int hidx = warp; hidx < total; hidx += 8) {
        if (hidx >= H + HK) {
            const int vh = hidx - (H + HK);
            if (lane < 16) {
                const uint4 val = reinterpret_cast<const uint4*>(v_in + (static_cast<int64_t>(r) * HK + vh) * D)[lane];
                auto dst = reinterpret_cast<uint4*>(kv_out + static_cast<int64_t>(r) * (2 * kvw) + kvw + vh * D);
                if (kv_fp8) {
                    const __nv_bfloat162* vh2 = reinterpret_cast<const __nv_bfloat162*>(&val);
                    float f[8];
                    float am = 0.0f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 p = __bfloat1622float2(vh2[e]);
                        f[2 * e] = p.x; f[2 * e + 1] = p.y;
                        am = fmaxf(am, fmaxf(fabsf(p.x), fabsf(p.y)));
                    }
                    am = fmaxf(am, __shfl_xor_sync(0x0000FFFFu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0x0000FFFFu, am, 2));
                    const __half hs = __float2half_rn(fmaxf(am * (1.0f / 448.0f), 1.0e-7f));
                    const float qs = __half2float(hs);
                    const float inv_s = (am > 0.0f && qs > 0.0f) ? __frcp_rn(qs) : 0.0f;
                    uint8_t* vrow = reinterpret_cast<uint8_t*>(vc + kv_at);
                    const uint2 packed = make_uint2(
                        mg_pack_e4m3x4(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s),
                        mg_pack_e4m3x4(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s)
                    );
                    reinterpret_cast<uint2*>(vrow + vh * D)[lane] = packed;
                    dst[lane] = mg_dequant_fp8_8_to_bf16_u4(reinterpret_cast<const uint8_t*>(&packed), hs);
                    if ((lane & 3) == 0) {
                        reinterpret_cast<__half*>(vrow + HK * D)[vh * 4 + (lane >> 2)] = hs;
                    }
                } else {
                    dst[lane] = val;
                    reinterpret_cast<uint4*>(vc + kv_at + vh * D)[lane] = val;
                }
            }
            continue;
        }
        const bool is_q = (hidx < H);
        const int head = is_q ? hidx : (hidx - H);
        const __nv_bfloat16* src = is_q
            ? (q_in + (static_cast<int64_t>(r) * H + head) * D)
            : (k_in + (static_cast<int64_t>(r) * HK + head) * D);

        const __nv_bfloat162 h_a = reinterpret_cast<const __nv_bfloat162*>(src)[lane];
        const __nv_bfloat162 h_b = reinterpret_cast<const __nv_bfloat162*>(src + HALF)[lane];
        float2 fa = __bfloat1622float2(h_a);
        float2 fb = __bfloat1622float2(h_b);

        const float sq = warp_sum32(fa.x * fa.x + fa.y * fa.y + fb.x * fb.x + fb.y * fb.y);
        const float inv = rsqrtf(sq * (1.0f / static_cast<float>(D)) + eps) * (is_q ? qk_scale : 1.0f);

        float a0 = __bfloat162float(__float2bfloat16_rn(fa.x * inv));
        float a1 = __bfloat162float(__float2bfloat16_rn(fa.y * inv));
        float b0 = __bfloat162float(__float2bfloat16_rn(fb.x * inv));
        float b1 = __bfloat162float(__float2bfloat16_rn(fb.y * inv));

        if (use_rope) {
            const float c0 = sm_cos[2 * lane], s0 = sm_sin[2 * lane];
            const float c1 = sm_cos[2 * lane + 1], s1 = sm_sin[2 * lane + 1];
            const float ra0 = a0 * c0 - b0 * s0;
            const float rb0 = b0 * c0 + a0 * s0;
            const float ra1 = a1 * c1 - b1 * s1;
            const float rb1 = b1 * c1 + a1 * s1;
            a0 = ra0; b0 = rb0; a1 = ra1; b1 = rb1;
        }

        const __nv_bfloat162 oa = __floats2bfloat162_rn(a0, a1);
        const __nv_bfloat162 ob = __floats2bfloat162_rn(b0, b1);
        if (is_q) {
            __nv_bfloat16* dst = q_out + (static_cast<int64_t>(r) * H + head) * D;
            reinterpret_cast<__nv_bfloat162*>(dst)[lane] = oa;
            reinterpret_cast<__nv_bfloat162*>(dst + HALF)[lane] = ob;
        } else {
            __nv_bfloat16* dst_kv = kv_out + static_cast<int64_t>(r) * (2 * kvw) + head * D;
            if (kv_fp8) {
                float ama = fmaxf(fabsf(a0), fabsf(a1));
                float amb = fmaxf(fabsf(b0), fabsf(b1));
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    ama = fmaxf(ama, __shfl_xor_sync(0xffffffffu, ama, off));
                    amb = fmaxf(amb, __shfl_xor_sync(0xffffffffu, amb, off));
                }
                const __half hsa = __float2half_rn(fmaxf(ama * (1.0f / 448.0f), 1.0e-7f));
                const __half hsb = __float2half_rn(fmaxf(amb * (1.0f / 448.0f), 1.0e-7f));
                const float qsa = __half2float(hsa), qsb = __half2float(hsb);
                const float inva = (ama > 0.0f && qsa > 0.0f) ? __frcp_rn(qsa) : 0.0f;
                const float invb = (amb > 0.0f && qsb > 0.0f) ? __frcp_rn(qsb) : 0.0f;
                uint8_t* krow = reinterpret_cast<uint8_t*>(kc + kv_at);
                // The verifier must see exactly the value that a later round reads from the cache.
                auto store = [&](int offset, uint16_t code, float scale) {
                    reinterpret_cast<uint16_t*>(krow + head * D + offset)[lane] = code;
                    uint32_t halves = mg_cvt_e4m3x2_f16x2(code);
                    float2 f = __half22float2(*reinterpret_cast<__half2*>(&halves));
                    reinterpret_cast<__nv_bfloat162*>(dst_kv + offset)[lane] =
                        __floats2bfloat162_rn(f.x * scale, f.y * scale);
                };
                store(0, mg_cvt_f32x2_e4m3x2(a0 * inva, a1 * inva), qsa);
                store(HALF, mg_cvt_f32x2_e4m3x2(b0 * invb, b1 * invb), qsb);
                if ((lane & 15) == 0) {
                    const int g0 = lane >> 4;
                    __half* ksc = reinterpret_cast<__half*>(krow + HK * D) + head * 4;
                    ksc[g0] = hsa;
                    ksc[2 + g0] = hsb;
                }
            } else {
                reinterpret_cast<__nv_bfloat162*>(dst_kv)[lane] = oa;
                reinterpret_cast<__nv_bfloat162*>(dst_kv + HALF)[lane] = ob;
                __nv_bfloat16* dst_kc = kc + kv_at + head * D;
                reinterpret_cast<__nv_bfloat162*>(dst_kc)[lane] = oa;
                reinterpret_cast<__nv_bfloat162*>(dst_kc + HALF)[lane] = ob;
            }
        }
    }
}

// Paged Sliding Window Attention (GQA=16, head_dim=128) over cuda_dense's AttnSegs.
// Grid: (rows, kv_heads, z_chunks), Block: (512, 1, 1).
extern "C" __global__ void __launch_bounds__(512) tf_mg_swa_chunk(
    AttnSegs sg,
    const __nv_bfloat16* __restrict__ q_buf,
    __nv_bfloat16* __restrict__ out_buf,
    float* __restrict__ po,
    float* __restrict__ pm,
    float* __restrict__ pl,
    int H,
    int HK,
    int window,
    int z_chunks,
    float scale,
    int kv_fp8
) {
    constexpr int D = 128;
    constexpr int TK = 32;
    __shared__ __nv_bfloat16 sm_k[TK * D];
    __shared__ __nv_bfloat16 sm_v[TK * D];

    const int rq = blockIdx.x;
    const int kvh = blockIdx.y;
    const int cid = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = H / HK;
    const int qh = kvh * group + warp;

    const int seg = seg_of(sg, rq);
    const int q_pos = sg.META[seg][0] + (rq - sg.ROW0[seg]);
    const int k_start = (window > 0 && q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
    const int k_end = q_pos + 1;
    const int total_k = k_end - k_start;

    const int per_c = (total_k + z_chunks - 1) / z_chunks;
    const int c_lo = k_start + cid * per_c;
    const int c_hi = (c_lo + per_c < k_end) ? (c_lo + per_c) : k_end;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (warp < group) {
        const __nv_bfloat16* qp = q_buf + (static_cast<int64_t>(rq) * H + qh) * D;
        q0 = __bfloat162float(qp[lane]);
        q1 = __bfloat162float(qp[lane + 32]);
        q2 = __bfloat162float(qp[lane + 64]);
        q3 = __bfloat162float(qp[lane + 96]);
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m = -CUDART_INF_F;
    float l = 0.0f;

    const int kv_stride = kv_fp8 ? (HK * 68) : (HK * D);
    const __nv_bfloat16* KC = sg.KC[seg];
    const __nv_bfloat16* VC = sg.VC[seg];
    const int* PT = sg.PT[seg];
    const int64_t PS = sg.PS;

    const int load_row = threadIdx.x >> 4;
    const int load_col8 = (threadIdx.x & 15) * 8;

    for (int t0 = c_lo; t0 < c_hi; t0 += TK) {
        const int tk = (t0 + TK <= c_hi) ? TK : (c_hi - t0);
        if (load_row < tk) {
            const int64_t k_pos = static_cast<int64_t>(t0 + load_row);
            const int64_t row_off = key_at(PT, PS, k_pos, kv_stride);
            if (kv_fp8) {
                const uint8_t* krow = reinterpret_cast<const uint8_t*>(KC + row_off);
                const uint8_t* vrow = reinterpret_cast<const uint8_t*>(VC + row_off);
                const int sc_idx = kvh * 4 + (load_col8 >> 5);
                *reinterpret_cast<uint4*>(&sm_k[load_row * D + load_col8]) =
                    mg_dequant_fp8_8_to_bf16_u4(krow + kvh * D + load_col8, reinterpret_cast<const __half*>(krow + HK * D)[sc_idx]);
                *reinterpret_cast<uint4*>(&sm_v[load_row * D + load_col8]) =
                    mg_dequant_fp8_8_to_bf16_u4(vrow + kvh * D + load_col8, reinterpret_cast<const __half*>(vrow + HK * D)[sc_idx]);
            } else {
                const int64_t base = row_off + kvh * D + load_col8;
                *reinterpret_cast<uint4*>(&sm_k[load_row * D + load_col8]) =
                    *reinterpret_cast<const uint4*>(KC + base);
                *reinterpret_cast<uint4*>(&sm_v[load_row * D + load_col8]) =
                    *reinterpret_cast<const uint4*>(VC + base);
            }
        }
        __syncthreads();

        if (warp < group) {
            for (int t = 0; t < tk; ++t) {
                const __nv_bfloat16* kp = sm_k + t * D;
                float dot = q0 * __bfloat162float(kp[lane])
                          + q1 * __bfloat162float(kp[lane + 32])
                          + q2 * __bfloat162float(kp[lane + 64])
                          + q3 * __bfloat162float(kp[lane + 96]);
                dot = warp_sum32(dot) * scale;

                const float m_new = fmaxf(m, dot);
                const float alpha = (m == -CUDART_INF_F) ? 0.0f : expf(m - m_new);
                const float beta = expf(dot - m_new);
                l = l * alpha + beta;

                const __nv_bfloat16* vp = sm_v + t * D;
                o0 = o0 * alpha + beta * __bfloat162float(vp[lane]);
                o1 = o1 * alpha + beta * __bfloat162float(vp[lane + 32]);
                o2 = o2 * alpha + beta * __bfloat162float(vp[lane + 64]);
                o3 = o3 * alpha + beta * __bfloat162float(vp[lane + 96]);
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (warp >= group) return;

    if (z_chunks == 1) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        __nv_bfloat16* op = out_buf + (static_cast<int64_t>(rq) * H + qh) * D;
        op[lane]      = __float2bfloat16_rn(o0 * inv_l);
        op[lane + 32] = __float2bfloat16_rn(o1 * inv_l);
        op[lane + 64] = __float2bfloat16_rn(o2 * inv_l);
        op[lane + 96] = __float2bfloat16_rn(o3 * inv_l);
    } else {
        const int64_t pidx = (static_cast<int64_t>(rq) * H + qh) * z_chunks + cid;
        float* op = po + pidx * D;
        op[lane]      = o0;
        op[lane + 32] = o1;
        op[lane + 64] = o2;
        op[lane + 96] = o3;
        if (lane == 0) {
            pm[pidx] = m;
            pl[pidx] = l;
        }
    }
}

// Merge z_chunks partials written by tf_mg_swa_chunk / tf_mg_tree_attn_tc -> out_buf [rows, H, 128] (bf16 or f16),
// with optional fused sigmoid attention output gate (eliminates 52 tf_mg_attn_gate launches/round!).
// Grid: (rows, H, 1), Block: (32, 1, 1).
extern "C" __global__ void tf_mg_swa_merge(
    const float* __restrict__ po,
    const float* __restrict__ pm,
    const float* __restrict__ pl,
    __nv_bfloat16* __restrict__ out_buf,
    const __nv_bfloat16* __restrict__ gate_buf,
    int H,
    int z_chunks,
    int out_f16
) {
    qmm_frag::grid_launch();
    constexpr int D = 128;
    const int rq = blockIdx.x;
    const int qh = blockIdx.y;
    const int lane = threadIdx.x;
    const int64_t base = (static_cast<int64_t>(rq) * H + qh) * z_chunks;

    float m = -CUDART_INF_F;
    for (int c = 0; c < z_chunks; ++c) m = fmaxf(m, pm[base + c]);

    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int c = 0; c < z_chunks; ++c) {
        const float lc = pl[base + c];
        if (lc <= 0.0f) continue;
        const float w = expf(pm[base + c] - m);
        l += lc * w;
        const float* op = po + (base + c) * D;
        o0 += op[lane] * w;
        o1 += op[lane + 32] * w;
        o2 += op[lane + 64] * w;
        o3 += op[lane + 96] * w;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;
    const int64_t off = (static_cast<int64_t>(rq) * H + qh) * D;
    if (gate_buf != nullptr) {
        const __nv_bfloat16* gp = gate_buf + off;
        o0 *= 1.0f / (1.0f + __expf(-__bfloat162float(gp[lane])));
        o1 *= 1.0f / (1.0f + __expf(-__bfloat162float(gp[lane + 32])));
        o2 *= 1.0f / (1.0f + __expf(-__bfloat162float(gp[lane + 64])));
        o3 *= 1.0f / (1.0f + __expf(-__bfloat162float(gp[lane + 96])));
    }
    if (out_f16) {
        __half* dst = reinterpret_cast<__half*>(out_buf + off);
        dst[lane]      = __float2half_rn(fminf(fmaxf(o0, -65504.0f), 65504.0f));
        dst[lane + 32] = __float2half_rn(fminf(fmaxf(o1, -65504.0f), 65504.0f));
        dst[lane + 64] = __float2half_rn(fminf(fmaxf(o2, -65504.0f), 65504.0f));
        dst[lane + 96] = __float2half_rn(fminf(fmaxf(o3, -65504.0f), 65504.0f));
    } else {
        __nv_bfloat16* dst = out_buf + off;
        dst[lane]      = __float2bfloat16_rn(o0);
        dst[lane + 32] = __float2bfloat16_rn(o1);
        dst[lane + 64] = __float2bfloat16_rn(o2);
        dst[lane + 96] = __float2bfloat16_rn(o3);
    }
}

// =================================================================================================
// Lossless BF16 FlashAttention-2 with Pre-Swizzled 16 KiB Blocks + Single Bulk TMA + Zero-Barrier
// Non-Blocking Mbarrier Pipeline (W12 5-stage 1-CTA/SM for Global, W4 2-stage 3-CTA/SM for SWA/tail)
// =================================================================================================
namespace {
struct __align__(128) MgBf16Block32 {
    uint4 k[512]; // 8192 B: 32 rows x 16 uint4, pre-swizzled via tf_prefill_attention::sw<128>(r, c)
    uint4 v[512]; // 8192 B: 32 rows x 16 uint4, pre-swizzled via tf_prefill_attention::sw<128>(r, c)
}; // 16384 B (16 KiB)
} // namespace

// Pack paged KV (FP8 E4M3 or BF16) [blk_start*32 .. limit) into contiguous pre-swizzled MgBf16Block32 [HK, nblocks].
// Grid: (HK, nblocks, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_pack_kv_bf16_sw(
    const __nv_bfloat16* __restrict__ kc,
    const __nv_bfloat16* __restrict__ vc,
    const int* __restrict__ PT,
    int64_t PS,
    void* __restrict__ dst_raw,
    int blk_start,
    int nblocks,
    int limit,
    int HK,
    int kv_fp8
) {
    using namespace tf_prefill_attention;
    constexpr int D = 128;
    const int hk = blockIdx.x;
    const int rel_blk = blockIdx.y;
    const int key0 = (blk_start + rel_blk) * 32;
    const int tid = threadIdx.x;
    const int kv_stride = kv_fp8 ? (HK * 68) : (HK * D);
    const int safe_k0 = (key0 < limit) ? key0 : 0;
    const int64_t pbase_row = PT ? (static_cast<int64_t>(PT[safe_k0 / 512]) * PS + static_cast<int64_t>(safe_k0 % 512) * kv_stride)
                                 : static_cast<int64_t>(safe_k0) * kv_stride;
    MgBf16Block32* out_blk = reinterpret_cast<MgBf16Block32*>(dst_raw) + (static_cast<int64_t>(hk) * nblocks + rel_blk);

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 256;
        const int r = idx >> 4;
        const int c = idx & 15;
        const int swi = sw<128>(r, c);
        if (key0 + r < limit) {
            const int64_t row_off = pbase_row + static_cast<int64_t>(r) * kv_stride;
            if (kv_fp8) {
                const uint8_t* krow = reinterpret_cast<const uint8_t*>(kc + row_off);
                const uint8_t* vrow = reinterpret_cast<const uint8_t*>(vc + row_off);
                const int sc_idx = hk * 4 + (c >> 2);
                out_blk->k[swi] = mg_dequant_fp8_8_to_bf16_u4(krow + hk * D + c * 8, reinterpret_cast<const __half*>(krow + HK * D)[sc_idx]);
                out_blk->v[swi] = mg_dequant_fp8_8_to_bf16_u4(vrow + hk * D + c * 8, reinterpret_cast<const __half*>(vrow + HK * D)[sc_idx]);
            } else {
                const int64_t at = row_off + hk * D + c * 8;
                out_blk->k[swi] = *reinterpret_cast<const uint4*>(kc + at);
                out_blk->v[swi] = *reinterpret_cast<const uint4*>(vc + at);
            }
        } else {
            out_blk->k[swi] = make_uint4(0u, 0u, 0u, 0u);
            out_blk->v[swi] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
template <int WARPS, int STAGES, bool HAS_WINDOW>
__device__ __forceinline__ void mg_attn_bf16_tma_impl(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_blocks_raw,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int p0,
    int W,
    int H,
    int HK,
    int window,
    int buf_blk0,
    int stride_blocks,
    float scale,
    int out_f16,
    int q_start_block,
    int q_units
) {
    using namespace tf_prefill_attention;
    constexpr int D = 128, BN32 = 32, HPC = 4, Q_PER_CTA = WARPS / HPC;
    constexpr int C = D / 8, K16 = D / 16, NB = 2 * K16, CS = 16;
    extern __shared__ __align__(128) unsigned char bf16_tma_smem[];
    MgBf16Block32* st = reinterpret_cast<MgBf16Block32*>(bf16_tma_smem);
    uint64_t* full_mb = reinterpret_cast<uint64_t*>(bf16_tma_smem + STAGES * sizeof(MgBf16Block32));

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, qd = lane & 3, mt = lane >> 3;
    const int G = H / HK, groups = G / HPC;
    const int per_hk = q_units * groups;
    const int hk = blockIdx.x / per_hk;
    const int rem = blockIdx.x - hk * per_hk;
    const int hg = rem % groups; // GQA-swizzled: 4 consecutive CTAs share the exact same KV head & range in L2!
    const int unit_idx = rem / groups;
    const int unit = HAS_WINDOW ? unit_idx : (q_units - 1 - unit_idx);
    const int bx_min = q_start_block + unit * Q_PER_CTA;
    const int bx = bx_min + (warp >> 2);
    // Full tiles use fused scale/subtraction, masked tiles round the
    // scaled score first. Anchor the mask decision to absolute positions
    // so a cached cut cannot move a key between the two arithmetic paths.
    const int lead = p0 % BN32;
    const int row0 = bx * 16 - lead;
    const int head = hk * G + hg * HPC + (warp & 3);

    const int cta_q_min = p0 + bx_min * 16 - lead;
    const int cta_q_max = min(cta_q_min + Q_PER_CTA * 16, p0 + W) - 1;
    const int k_min = (HAS_WINDOW && cta_q_min + 1 > window) ? (cta_q_min + 1 - window) : 0;
    const int t_start = k_min / BN32;
    const int t_end = cta_q_max / BN32 + 1;
    const int ntiles = t_end - t_start;
    const int full_lo_key = HAS_WINDOW ? (cta_q_max + 1 - window) : 0;
    const int t_full_start = (HAS_WINDOW && full_lo_key > 0) ? max(t_start, (full_lo_key + BN32 - 1) / BN32) : t_start;
    const int t_full_end = min(t_end, (cta_q_min + 1) / BN32);
    const int n_left = max(0, min(t_end, t_full_start) - t_start);
    const int n_full = max(0, t_full_end - t_full_start);
    const float scale_log2 = scale * 1.4426950408889634f;

    if (warp == 0 && mg_elect_one()) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mg_mbar_init(&full_mb[s], 1);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
    }

    uint32_t qa[K16][4];
    {
        const unsigned r0 = row0 + g, r1 = r0 + 8;
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + (static_cast<int64_t>(min(r0, unsigned(W - 1))) * H + head) * D);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + (static_cast<int64_t>(min(r1, unsigned(W - 1))) * H + head) * D);
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            qa[k][0] = r0 < unsigned(W) ? q0[8 * k + qd] : 0u;
            qa[k][1] = r1 < unsigned(W) ? q1[8 * k + qd] : 0u;
            qa[k][2] = r0 < unsigned(W) ? q0[8 * k + qd + 4] : 0u;
            qa[k][3] = r1 < unsigned(W) ? q1[8 * k + qd + 4] : 0u;
        }
    }
    __syncthreads();

    const MgBf16Block32* blk_base = reinterpret_cast<const MgBf16Block32*>(kv_blocks_raw)
        + static_cast<int64_t>(hk) * stride_blocks + (t_start - buf_blk0);
    uint32_t ph = 0u;

    auto issue_tma = [&](int s, int rt) {
        if (warp == 0 && mg_elect_one()) {
            mg_mbar_arrive_tx(&full_mb[s], sizeof(MgBf16Block32));
            mg_tma_load_1d(&st[s], blk_base + rt, sizeof(MgBf16Block32), &full_mb[s]);
        }
    };
    auto wait_full = [&](int s) {
        mg_mbar_wait_sleep(&full_mb[s], (ph >> s) & 1u);
        ph ^= (1u << s);
    };
    auto release_stage = [&](int s, int next_rt) {
        if (next_rt >= ntiles) return;
        // Use one named barrier per buffer. Only warp zero must wait
        // before it can refill the just-consumed shared-memory stage.
        auto release = [&]<int id>() {
            if (warp == 0)
                asm volatile("barrier.sync %0, %1;" :: "n"(id), "n"(WARPS * 32) : "memory");
            else
                asm volatile("barrier.arrive %0, %1;" :: "n"(id), "n"(WARPS * 32) : "memory");
        };
        if constexpr (WARPS == 8 && !HAS_WINDOW) {
            switch (s) {
            case 0: release.template operator()<1>(); break;
            case 1: release.template operator()<2>(); break;
            case 2: release.template operator()<3>(); break;
            default: release.template operator()<4>(); break;
            }
        } else if (warp == 0)
            asm volatile("barrier.sync %0, %1;" :: "r"(s + 1), "n"(WARPS * 32) : "memory");
        else
            asm volatile("barrier.arrive %0, %1;" :: "r"(s + 1), "n"(WARPS * 32) : "memory");
        issue_tma(s, next_rt);
    };

#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
        if (s < ntiles) issue_tma(s, s);
    }

    float o[NB][4];
#pragma unroll
    for (int i = 0; i < NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float sc[4][4];
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int pos0 = p0 + row0 + g, pos1 = pos0 + 8;

    auto do_qkt = [&](const uint4* ks) {
#pragma unroll
        for (int k = 0; k < K16; ++k) {
#pragma unroll
            for (int n = 0; n < 4; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw<8 * CS>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                if (k == 0) {
                    mma0(sc[n], qa[k], b[0], b[1]);
                    mma0(sc[n + 1], qa[k], b[2], b[3]);
                } else {
                    mma(sc[n], qa[k], b[0], b[1]);
                    mma(sc[n + 1], qa[k], b[2], b[3]);
                }
            }
        }
    };

    auto do_pv = [&](const uint4* vs) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t pa[4];
            pa[0] = pack(sc[2 * h][0], sc[2 * h][1]);
            pa[1] = pack(sc[2 * h][2], sc[2 * h][3]);
            pa[2] = pack(sc[2 * h + 1][0], sc[2 * h + 1][1]);
            pa[3] = pack(sc[2 * h + 1][2], sc[2 * h + 1][3]);
#pragma unroll
            for (int i = 0; i < NB; i += 2) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw<8 * CS>(16 * h + 8 * (mt % 2) + lane % 8, i + mt / 2));
                mma(o[i], pa, b[0], b[1]);
                mma(o[i + 1], pa, b[2], b[3]);
            }
        }
    };

    auto do_masked = [&](int rt) {
        const int s = rt & (STAGES - 1);
        wait_full(s);
        do_qkt(st[s].k);
        const int key0 = (t_start + rt) * BN32;
        const int kb = key0 + 2 * qd;
        const int lo0 = HAS_WINDOW ? (pos0 + 1 - window) : 0;
        const int lo1 = HAS_WINDOW ? (pos1 + 1 - window) : 0;
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = kb + 8 * n;
            const bool v00 = (c <= pos0) && (!HAS_WINDOW || c >= lo0);
            const bool v01 = (c + 1 <= pos0) && (!HAS_WINDOW || c + 1 >= lo0);
            const bool v10 = (c <= pos1) && (!HAS_WINDOW || c >= lo1);
            const bool v11 = (c + 1 <= pos1) && (!HAS_WINDOW || c + 1 >= lo1);
            sc[n][0] = v00 ? (sc[n][0] * scale_log2) : -INFINITY;
            sc[n][1] = v01 ? (sc[n][1] * scale_log2) : -INFINITY;
            sc[n][2] = v10 ? (sc[n][2] * scale_log2) : -INFINITY;
            sc[n][3] = v11 ? (sc[n][3] * scale_log2) : -INFINITY;
            tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        const bool act0 = tm0 != -INFINITY, act1 = tm1 != -INFINITY;
        const float n0 = act0 ? fmaxf(m0, tm0) : m0;
        const float n1 = act1 ? fmaxf(m1, tm1) : m1;
        const float a0 = (act0 && m0 != -INFINITY) ? mg_fast_exp2(m0 - n0) : (act0 ? 0.0f : 1.0f);
        const float a1 = (act1 && m1 != -INFINITY) ? mg_fast_exp2(m1 - n1) : (act1 ? 0.0f : 1.0f);
        float c0[4], c1[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = kb + 8 * n;
            const bool v00 = act0 && (c <= pos0) && (!HAS_WINDOW || c >= lo0);
            const bool v01 = act0 && (c + 1 <= pos0) && (!HAS_WINDOW || c + 1 >= lo0);
            const bool v10 = act1 && (c <= pos1) && (!HAS_WINDOW || c >= lo1);
            const bool v11 = act1 && (c + 1 <= pos1) && (!HAS_WINDOW || c + 1 >= lo1);
            sc[n][0] = v00 ? mg_fast_exp2(sc[n][0] - n0) : 0.0f;
            sc[n][1] = v01 ? mg_fast_exp2(sc[n][1] - n0) : 0.0f;
            sc[n][2] = v10 ? mg_fast_exp2(sc[n][2] - n1) : 0.0f;
            sc[n][3] = v11 ? mg_fast_exp2(sc[n][3] - n1) : 0.0f;
            c0[n] = sc[n][0] + sc[n][1];
            c1[n] = sc[n][2] + sc[n][3];
        }
        l0 = __fmaf_rn(l0, a0, mg_fast_rowsum4(c0));
        l1 = __fmaf_rn(l1, a1, mg_fast_rowsum4(c1));
        m0 = n0; m1 = n1;
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            o[i][0] *= a0; o[i][1] *= a0;
            o[i][2] *= a1; o[i][3] *= a1;
        }
        do_pv(st[s].v);
        release_stage(s, rt + STAGES);
    };

    // 1. Left SWA partial tiles (if any)
    if constexpr (HAS_WINDOW) {
        for (int rt = 0; rt < n_left; ++rt) do_masked(rt);
    }

    // 2. Specialized steady-state interior tiles (zero bounds/window checks, skips both exp2 & o*=a when max unchanged!)
    const int full_end = n_left + n_full;
    auto full_tile = [&](int rt, int s) {
        wait_full(s);
        do_qkt(st[s].k);
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        tm0 *= scale_log2;
        tm1 *= scale_log2;
        const float n0 = fmaxf(m0, tm0), n1 = fmaxf(m1, tm1);
        const bool chg = (n0 > m0) || (n1 > m1);
        const float neg_n0 = -n0, neg_n1 = -n1;
        float c0[4], c1[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            sc[n][0] = mg_fast_exp2(fmaf(sc[n][0], scale_log2, neg_n0));
            sc[n][1] = mg_fast_exp2(fmaf(sc[n][1], scale_log2, neg_n0));
            sc[n][2] = mg_fast_exp2(fmaf(sc[n][2], scale_log2, neg_n1));
            sc[n][3] = mg_fast_exp2(fmaf(sc[n][3], scale_log2, neg_n1));
            c0[n] = sc[n][0] + sc[n][1];
            c1[n] = sc[n][2] + sc[n][3];
        }
        if (__any_sync(0xffffffffu, chg)) {
            const float a0 = (m0 == -INFINITY) ? 0.0f : mg_fast_exp2(m0 - n0);
            const float a1 = (m1 == -INFINITY) ? 0.0f : mg_fast_exp2(m1 - n1);
            l0 = __fmaf_rn(l0, a0, mg_fast_rowsum4(c0));
            l1 = __fmaf_rn(l1, a1, mg_fast_rowsum4(c1));
            m0 = n0; m1 = n1;
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                o[i][0] *= a0; o[i][1] *= a0;
                o[i][2] *= a1; o[i][3] *= a1;
            }
        } else {
            l0 += mg_fast_rowsum4(c0);
            l1 += mg_fast_rowsum4(c1);
        }
        do_pv(st[s].v);
        release_stage(s, rt + STAGES);
    };
    if constexpr (WARPS == 8 && !HAS_WINDOW) {
        for (int group = 0; group < full_end; group += STAGES) {
#pragma unroll
            for (int stage = 0; stage < STAGES; ++stage)
                if (group + stage < full_end)
                    full_tile(group + stage, stage);
        }
    } else {
        for (int rt = n_left; rt < full_end; ++rt)
            full_tile(rt, rt & (STAGES - 1));
    }

    // 3. Right causal tail tiles
    for (int rt = full_end; rt < ntiles; ++rt) do_masked(rt);

    const int r0 = row0 + g, r1 = r0 + 8;
#pragma unroll
    for (int i = 0; i < C; ++i) {
        const int d = 8 * i + 2 * qd;
        if (unsigned(r0) < unsigned(W)) {
            const int64_t off0 = (static_cast<int64_t>(r0) * H + head) * D + d;
            float v0 = tdiv(o[i][0], l0), v1 = tdiv(o[i][1], l0);
            if (gate != nullptr) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + off0));
                v0 *= 1.0f / (1.0f + __expf(-gf.x));
                v1 *= 1.0f / (1.0f + __expf(-gf.y));
            }
            if (out_f16) {
                const __half2 h2 = __floats2half2_rn(fminf(fmaxf(v0, -65504.0f), 65504.0f), fminf(fmaxf(v1, -65504.0f), 65504.0f));
                *reinterpret_cast<__half2*>(out + off0) = h2;
            } else {
                *reinterpret_cast<uint32_t*>(out + off0) = pack(v0, v1);
            }
        }
        if (unsigned(r1) < unsigned(W)) {
            const int64_t off1 = (static_cast<int64_t>(r1) * H + head) * D + d;
            float v2 = tdiv(o[i][2], l1), v3 = tdiv(o[i][3], l1);
            if (gate != nullptr) {
                const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + off1));
                v2 *= 1.0f / (1.0f + __expf(-gf.x));
                v3 *= 1.0f / (1.0f + __expf(-gf.y));
            }
            if (out_f16) {
                const __half2 h2 = __floats2half2_rn(fminf(fmaxf(v2, -65504.0f), 65504.0f), fminf(fmaxf(v3, -65504.0f), 65504.0f));
                *reinterpret_cast<__half2*>(out + off1) = h2;
            } else {
                *reinterpret_cast<uint32_t*>(out + off1) = pack(v2, v3);
            }
        }
    }
}
#endif

// W8 (8 warps = 2 Q-blocks x 4 Q-heads = 128 Q-tokens/CTA, 4-stage 64 KiB TMA, 1 CTA/SM -> 255 regs, 0 spills, 0 inner __syncthreads!)
extern "C" __global__ void __launch_bounds__(256, 1) tf_mg_attn_bf16_tma_w8_global(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_blocks_raw,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int p0, int W, int H, int HK, int buf_blk0, int stride_blocks,
    float scale, int out_f16, int q_start_block, int q_pairs
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    mg_attn_bf16_tma_impl<8, 4, false>(q, kv_blocks_raw, out, gate, p0, W, H, HK, 0, buf_blk0, stride_blocks, scale, out_f16, q_start_block, q_pairs);
#else
    (void)q; (void)kv_blocks_raw; (void)out; (void)gate; (void)p0; (void)W; (void)H; (void)HK;
    (void)buf_blk0; (void)stride_blocks; (void)scale; (void)out_f16; (void)q_start_block; (void)q_pairs;
    __trap();
#endif
}

// W8 (8 warps = 2 Q-blocks x 4 Q-heads, 4-stage 64 KiB TMA, 1 CTA/SM -> 0 spills, 0 inner __syncthreads!) for SWA
extern "C" __global__ void __launch_bounds__(256, 1) tf_mg_attn_bf16_tma_w8_swa(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_blocks_raw,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int p0, int W, int H, int HK, int window, int buf_blk0, int stride_blocks,
    float scale, int out_f16, int q_start_block, int q_pairs
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    mg_attn_bf16_tma_impl<8, 4, true>(q, kv_blocks_raw, out, gate, p0, W, H, HK, window, buf_blk0, stride_blocks, scale, out_f16, q_start_block, q_pairs);
#else
    (void)q; (void)kv_blocks_raw; (void)out; (void)gate; (void)p0; (void)W; (void)H; (void)HK; (void)window;
    (void)buf_blk0; (void)stride_blocks; (void)scale; (void)out_f16; (void)q_start_block; (void)q_pairs;
    __trap();
#endif
}

// W4 (4 warps = 1 Q-block x 4 Q-heads, 2-stage 32 KiB TMA, 2 CTAs/SM -> 255 regs/thread, 0 spills!) for odd-block tail
extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_attn_bf16_tma_w4_global(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_blocks_raw,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int p0, int W, int H, int HK, int buf_blk0, int stride_blocks,
    float scale, int out_f16, int q_start_block, int q_blocks
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    mg_attn_bf16_tma_impl<4, 2, false>(q, kv_blocks_raw, out, gate, p0, W, H, HK, 0, buf_blk0, stride_blocks, scale, out_f16, q_start_block, q_blocks);
#else
    (void)q; (void)kv_blocks_raw; (void)out; (void)gate; (void)p0; (void)W; (void)H; (void)HK;
    (void)buf_blk0; (void)stride_blocks; (void)scale; (void)out_f16; (void)q_start_block; (void)q_blocks;
    __trap();
#endif
}

// W4 (4 warps, 2-stage 32 KiB TMA, 2 CTAs/SM -> 255 regs/thread, 0 spills!) for SWA odd-block tail
extern "C" __global__ void __launch_bounds__(128, 2) tf_mg_attn_bf16_tma_w4_swa(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_blocks_raw,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    int p0, int W, int H, int HK, int window, int buf_blk0, int stride_blocks,
    float scale, int out_f16, int q_start_block, int q_blocks
) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    mg_attn_bf16_tma_impl<4, 2, true>(q, kv_blocks_raw, out, gate, p0, W, H, HK, window, buf_blk0, stride_blocks, scale, out_f16, q_start_block, q_blocks);
#else
    (void)q; (void)kv_blocks_raw; (void)out; (void)gate; (void)p0; (void)W; (void)H; (void)HK; (void)window;
    (void)buf_blk0; (void)stride_blocks; (void)scale; (void)out_f16; (void)q_start_block; (void)q_blocks;
    __trap();
#endif
}
