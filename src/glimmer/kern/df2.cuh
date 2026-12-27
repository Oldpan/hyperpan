// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiaAI-Lab and TensorFold contributors.
// Adapted for Hyperpan from the GB10 patch's muse_glimmer.cu.
#pragma once

// GPU NEOX RoPE for DFlash-2 (head_dim=128) using precomputed inv_freq[64] on device.
// Eliminates per-round CPU alloc/trig/H2D uploads.
// Grid: (rows, heads, 1), Block: (64, 1, 1).
extern "C" __global__ void __launch_bounds__(64) tf_mg_df2_rope(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ pos,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ y,
    int rows,
    int heads
) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int i = threadIdx.x;
    if (r >= rows || h >= heads) return;
    constexpr int D = 128;
    constexpr int HALF = 64;
    const size_t at = (static_cast<size_t>(r) * heads + h) * D;
    const float lo = __bfloat162float(x[at + i]);
    const float hi = __bfloat162float(x[at + HALF + i]);
    float s, c;
    __sincosf(static_cast<float>(pos[r]) * inv_freq[i], &s, &c);
    y[at + i] = __float2bfloat16_rn(lo * c - hi * s);
    y[at + HALF + i] = __float2bfloat16_rn(hi * c + lo * s);
}

// Vectorized DFlash-2 two-lag dynamic conv (8 elements/thread via uint4, exact BF16 intermediate rounding).
// Supports FP16 input (in_f16) and FP16 output (out_f16) to eliminate bf16->f16 conversion launches on C=2/C=4.
// Grid: ((width/8 + 255) / 256, rows, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_mg_df2_conv(
    const uint16_t* __restrict__ x,
    const __nv_bfloat16* __restrict__ dyn,
    const __nv_bfloat16* __restrict__ base,
    const __nv_bfloat16* __restrict__ res,
    uint16_t* __restrict__ y,
    int rows,
    int width,
    int group,
    int block,
    int branch,
    int has_res,
    int in_f16,
    int out_f16
) {
    qmm_frag::grid_launch();
    const int vidx = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    const int vw = width >> 3;
    if (vidx >= vw || r >= rows) return;

    const int ch = vidx << 3;
    const int groups = width / group;
    const int g = ch / group;

    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* b4 = reinterpret_cast<const uint4*>(base);
    uint4* y4 = reinterpret_cast<uint4*>(y);

    float x0[8], x1[8], b0[8], b1[8];
    const uint4 rx0 = x4[static_cast<size_t>(r) * vw + vidx];
    if (in_f16) unpack_f16_8(rx0, x0); else unpack_bf16_8(rx0, x0);
    unpack_bf16_8(b4[static_cast<size_t>(branch * 2) * vw + vidx], b0);
    const float d0 = __bfloat162float(dyn[static_cast<size_t>(r) * (4 * groups) + (branch * 2) * groups + g]);

    const bool has_lag1 = (r % block) != 0;
    if (has_lag1) {
        const uint4 rx1 = x4[static_cast<size_t>(r - 1) * vw + vidx];
        if (in_f16) unpack_f16_8(rx1, x1); else unpack_bf16_8(rx1, x1);
        unpack_bf16_8(b4[static_cast<size_t>(branch * 2 + 1) * vw + vidx], b1);
    }
    const float d1 = has_lag1 ? __bfloat162float(dyn[static_cast<size_t>(r) * (4 * groups) + (branch * 2 + 1) * groups + g]) : 0.0f;

    float out[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float tot = __bfloat162float(__float2bfloat16_rn(b0[k] * x0[k]));
        tot = __bfloat162float(__float2bfloat16_rn(tot + __bfloat162float(__float2bfloat16_rn(d0 * x0[k]))));
        if (has_lag1) {
            tot = __bfloat162float(__float2bfloat16_rn(tot + __bfloat162float(__float2bfloat16_rn(b1[k] * x1[k]))));
            tot = __bfloat162float(__float2bfloat16_rn(tot + __bfloat162float(__float2bfloat16_rn(d1 * x1[k]))));
        }
        out[k] = tot;
    }

    if (has_res) {
        float rf[8];
        unpack_bf16_8(reinterpret_cast<const uint4*>(res)[static_cast<size_t>(r) * vw + vidx], rf);
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] += rf[k];
    }
    y4[static_cast<size_t>(r) * vw + vidx] = out_f16 ? pack_f16_8(out) : pack_bf16_8(out);
}

// Direct ring-buffer Tensor Core block attention for DFlash-2 (1..4 batched streams in one launch).
// Reads row-major Q [rows, H, 128], row-major KB/VB [rows, HK, 128], and ring KV [cap, HK, 128] directly
// without any head-major gather copy!
// Grid: (streams, HK, 1), Block: (32 * (H / HK), 1, 1), Dynamic shared: 2 * 32 * 16 * 16 bytes.
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_ring_attn(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kb,
    const __nv_bfloat16* __restrict__ vb,
    const long long* __restrict__ table,
    const int* __restrict__ lens,
    const int* __restrict__ begins,
    __nv_bfloat16* __restrict__ out,
    float scale,
    int window,
    int cap,
    int h,
    int hk,
    int L,
    int causal,
    int out_f16
) {
    using namespace attn_fold;
    extern __shared__ uint4 smem[];
    uint4* ks = smem;
    uint4* vs = ks + KT * C;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g8 = lane / 4, qd = lane % 4;
    const int j = blockIdx.x, g = blockIdx.y, G = h / hk;
    const int head = g * G + warp;
    const int s = lens[j];
    const int b0 = begins[j];
    const __nv_bfloat16* kc = reinterpret_cast<const __nv_bfloat16*>(table[2 * j]);
    const __nv_bfloat16* vc = reinterpret_cast<const __nv_bfloat16*>(table[2 * j + 1]);
    const int64_t kvw = static_cast<int64_t>(hk) * D;
    const int64_t qw = static_cast<int64_t>(h) * D;

    uint32_t qa[K16][4];
    {
        const int r0 = g8, r1 = g8 + 8;
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + static_cast<int64_t>(j * L + min(r0, L - 1)) * qw + static_cast<int64_t>(head) * D);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + static_cast<int64_t>(j * L + min(r1, L - 1)) * qw + static_cast<int64_t>(head) * D);
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            qa[k][0] = r0 < L ? q0[8 * k + qd] : 0u;
            qa[k][1] = r1 < L ? q1[8 * k + qd] : 0u;
            qa[k][2] = r0 < L ? q0[8 * k + qd + 4] : 0u;
            qa[k][3] = r1 < L ? q1[8 * k + qd + 4] : 0u;
        }
    }

    Fold f;
    const int lo = max(0, s - window);
    const auto vis = [&](int r, int key) { return r < L && key < s && s + r - key <= window; };
    const int e0 = lo / KT * KT;

    for (int k0 = e0; k0 < s; k0 += KT) {
        for (int i = threadIdx.x; i < KT * C; i += blockDim.x) {
            const int key = k0 + i / C;
            const bool in = key < s;
            int rrow = b0 + (in ? key : 0);
            if (rrow >= cap) rrow -= cap;
            const int64_t at = static_cast<int64_t>(rrow) * kvw + static_cast<int64_t>(g) * D + (i % C) * 8;
            cp16z(ks + sw(i / C, i % C), kc + at, in);
            cp16z(vs + sw(i / C, i % C), vc + at, in);
        }
        commit();
        cp_wait<0>();
        __syncthreads();
        f.tile(qa, ks, vs, scale, lane, k0, vis);
        __syncthreads();
    }

    for (int i = threadIdx.x; i < KT * C; i += blockDim.x) {
        const int c = i / C;
        const bool in = c < L;
        const int64_t at = static_cast<int64_t>(j * L + (in ? c : 0)) * kvw + static_cast<int64_t>(g) * D + (i % C) * 8;
        cp16z(ks + sw(c, i % C), kb + at, in);
        cp16z(vs + sw(c, i % C), vb + at, in);
    }
    commit();
    cp_wait<0>();
    __syncthreads();
    const auto own = [&](int r, int c) { return r < L && c < L && (!causal || c <= r); };
    f.tile(qa, ks, vs, scale, lane, 0, own);

    if (g8 < L)
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const float o0 = __fdiv_rn(f.o[i][0], f.l0);
            const float o1 = __fdiv_rn(f.o[i][1], f.l0);
            *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(j * L + g8) * qw + static_cast<int64_t>(head) * D + 8 * i + 2 * qd) =
                out_f16 ? pack_f16_2(o0, o1) : pack(o0, o1);
        }
    if (g8 + 8 < L)
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const float o2 = __fdiv_rn(f.o[i][2], f.l1);
            const float o3 = __fdiv_rn(f.o[i][3], f.l1);
            *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(j * L + g8 + 8) * qw + static_cast<int64_t>(head) * D + 8 * i + 2 * qd) =
                out_f16 ? pack_f16_2(o2, o3) : pack(o2, o3);
        }
}
// Fast 2-stage split-V exact top-k (k_want <= 64) for DFlash-2 FP32 lm_head logits!
// Stage 1: Single-pass dynamic-threshold shared-buffer exact top-k (zero local memory spills, ~5-9x faster!).
// Grid: (out_rows, n_splits, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_topk_split(
    const __nv_bfloat16* __restrict__ logits,
    int out_rows,
    int vocab,
    int k_want,
    int block_stride,
    float* __restrict__ split_vals,
    uint32_t* __restrict__ split_ids
) {
    __shared__ float bv[512];
    __shared__ uint32_t bi[512];
    __shared__ int bn;
    __shared__ float sm_cut;
    __shared__ uint32_t sm_id_cut;
    __shared__ int nonfinite;

    const int r_out = blockIdx.x;
    const int sp = blockIdx.y;
    const int n_splits = gridDim.y;
    const int t = threadIdx.x;
    if (r_out >= out_rows) return;

    const int r_in = (block_stride > 1)
        ? ((r_out / (block_stride - 1)) * block_stride + 1 + (r_out % (block_stride - 1)))
        : r_out;
    const __nv_bfloat16* x = logits + static_cast<size_t>(r_in) * vocab;

    const int v4_total = vocab >> 2;
    const int v4_per = (v4_total + n_splits - 1) / n_splits;
    const int v4_lo = sp * v4_per;
    const int v4_hi = min(v4_lo + v4_per, v4_total);

    if (t == 0) {
        bn = 0;
        sm_cut = -CUDART_INF_F;
        sm_id_cut = 0x7fffffffu;
        nonfinite = 0;
    }
    __syncthreads();

    auto compact = [&]() {
        int cur = bn;
        if (cur > 512) cur = 512;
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

    const int seed_end = min(v4_lo + 64, v4_hi);
    {
        const int idx = v4_lo * 4 + t;
        const int end = seed_end * 4;
        if (idx < end) {
            const float val = x[idx];
            if (!isfinite(val)) nonfinite = 1;
            bv[t] = val;
            bi[t] = static_cast<uint32_t>(idx);
        } else {
            bv[t] = -CUDART_INF_F;
            bi[t] = 0x7fffffffu;
        }
        if (t == 0) bn = min(256, max(0, end - v4_lo * 4));
        __syncthreads();
        compact();
    }

    float reg_cut = sm_cut;
    uint32_t reg_id_cut = sm_id_cut;

    auto push = [&](float v, uint32_t id) {
        if (!isfinite(v)) { nonfinite = 1; return; }
        if (v > reg_cut || (v == reg_cut && id < reg_id_cut)) {
            const int pos = atomicAdd(&bn, 1);
            if (pos < 512) { bv[pos] = v; bi[pos] = id; }
        }
    };

    // All warps must finish reading bn before the next component's
    // atomic increments. Otherwise a single warp can enter compact alone.
    for (int base = seed_end; base < v4_hi; base += 256) {
        const int i = base + t;
        float4 q;
        const bool valid = (i < v4_hi);
        if (valid) {
            const uint2 pair = reinterpret_cast<const uint2*>(x)[i];
            q = make_float4(lo(pair.x),hi(pair.x),lo(pair.y),hi(pair.y));
        }
        const uint32_t b0 = static_cast<uint32_t>(i << 2);
        bool any = false;
        if (valid) {
            if (!isfinite(q.x) || !isfinite(q.y) || !isfinite(q.z) || !isfinite(q.w)) nonfinite = 1;
            any = (q.x >= reg_cut) || (q.y >= reg_cut) || (q.z >= reg_cut) || (q.w >= reg_cut);
        }
        if (__syncthreads_or(any)) {
            if (valid) push(q.x, b0 + 0);
            __syncthreads(); if (__syncthreads_or(bn >= 256)) { compact(); reg_cut = sm_cut; reg_id_cut = sm_id_cut; }
            if (valid) push(q.y, b0 + 1);
            __syncthreads(); if (__syncthreads_or(bn >= 256)) { compact(); reg_cut = sm_cut; reg_id_cut = sm_id_cut; }
            if (valid) push(q.z, b0 + 2);
            __syncthreads(); if (__syncthreads_or(bn >= 256)) { compact(); reg_cut = sm_cut; reg_id_cut = sm_id_cut; }
            if (valid) push(q.w, b0 + 3);
            __syncthreads(); if (__syncthreads_or(bn >= 256)) { compact(); reg_cut = sm_cut; reg_id_cut = sm_id_cut; }
        }
    }
    if (sp == n_splits - 1) {
        const int tok = (v4_total << 2) + t;
        if (tok < vocab) push(x[tok], static_cast<uint32_t>(tok));
        __syncthreads();
    }
    compact();

    const size_t dst_off = static_cast<size_t>(r_out * n_splits + sp) * k_want;
    if (nonfinite) {
        if (t < k_want) {
            split_vals[dst_off + t] = -CUDART_INF_F;
            split_ids[dst_off + t] = 0xffffffffu;
        }
    } else if (t < k_want) {
        split_vals[dst_off + t] = bv[t];
        split_ids[dst_off + t] = bi[t];
    }
}

// Stage 2: Merge 4 split top-k lists (<= 256 items) into final top-k with out_mult / optional softcap.
// Grid: (out_rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_topk_merge(
    const float* __restrict__ split_vals,
    const uint32_t* __restrict__ split_ids,
    int out_rows,
    int k_want,
    int n_splits,
    float out_mult,
    float softcap,
    float* __restrict__ vals,
    uint32_t* __restrict__ ids
) {
    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    __shared__ int nonfinite;

    const int r_out = blockIdx.x;
    const int t = threadIdx.x;
    if (r_out >= out_rows) return;

    const int total = n_splits * k_want;
    if (t == 0) nonfinite = 0;
    __syncthreads();

    if (t < total) {
        const size_t src = static_cast<size_t>(r_out) * total + t;
        const float v = split_vals[src];
        const uint32_t id = split_ids[src];
        if (id == 0xffffffffu || !isfinite(v)) nonfinite = 1;
        sv[t] = v;
        si[t] = id;
    } else {
        sv[t] = -CUDART_INF_F;
        si[t] = 0x7fffffffu;
    }
    __syncthreads();

    if (nonfinite) {
        if (t < k_want) {
            vals[static_cast<size_t>(r_out) * k_want + t] = -CUDART_INF_F;
            ids[static_cast<size_t>(r_out) * k_want + t] = 0xffffffffu;
        }
        return;
    }

    // Parallel bitonic sort over 256 items (descending score, tie-break ascending token id).
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = t ^ j;
            if (ixj > t) {
                const bool want_desc = ((t & k) == 0);
                const float va = sv[t], vb = sv[ixj];
                const uint32_t ia = si[t], ib = si[ixj];
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                if (want_desc ? !a_better : a_better) {
                    sv[t] = vb; si[t] = ib;
                    sv[ixj] = va; si[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (t < k_want) {
        const float inv_cap = (softcap > 0.0f) ? (out_mult / softcap) : 0.0f;
        const float sc = (softcap > 0.0f) ? (softcap * tanhf(sv[t] * inv_cap)) : (sv[t] * out_mult);
        vals[static_cast<size_t>(r_out) * k_want + t] = sc;
        ids[static_cast<size_t>(r_out) * k_want + t] = si[t];
    }
}

namespace {

__device__ __forceinline__ uint64_t df2_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float df2_race_uniform(uint64_t seed, uint32_t pos, uint32_t id) {
    const uint64_t h = df2_mix64(seed + 0x9E3779B97F4A7C15ULL);
    const uint64_t kb = df2_mix64(h ^ (static_cast<uint64_t>(pos) * 0xD1B54A32D192ED03ULL));
    const uint64_t x = df2_mix64(kb ^ static_cast<uint64_t>(id));
    const float u = (static_cast<float>(static_cast<uint32_t>(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
    const float below_one = __uint_as_float(0x3F7FFFFFu);
    return (u < below_one) ? u : below_one;
}

}  // namespace

// Parallel pre-gather of succ_cb AND pred_cb rows for all (stream, depth, cand) + stream anchor into L2-hot buffers!
// Eliminates 63x serial random DRAM gathers from 103 MiB succ_cb and 103 MiB pred_cb inside tf_mg_df2_select_tree (100% bit-exact!).
// Grid: (depth * 4, n_streams, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_gather_succ(
    const uint32_t* __restrict__ cands_all,
    const __nv_bfloat16* __restrict__ succ_cb,
    const __nv_bfloat16* __restrict__ pred_cb,
    const SelectStreamParam* __restrict__ params,
    __nv_bfloat16* __restrict__ succ_gathered,
    __nv_bfloat16* __restrict__ pred_gathered,
    __nv_bfloat16* __restrict__ pred_anchors,
    int depth,
    int topk,
    int vocab
) {
    constexpr int RANK = 256;
    const int d = blockIdx.x >> 2;
    const int sub = blockIdx.x & 3;
    const int s = blockIdx.y;
    if (d >= depth) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (d == 0 && sub == 0 && warp == 0) {
        const uint32_t anc = params[s].anchor;
        if (anc < static_cast<uint32_t>(vocab)) {
            const uint4* src = reinterpret_cast<const uint4*>(pred_cb + static_cast<size_t>(anc) * RANK);
            uint4* dst = reinterpret_cast<uint4*>(pred_anchors + static_cast<size_t>(s) * RANK);
            dst[lane] = src[lane];
        }
    }
    const int c_lo = sub * 16;
    const int c_hi = min(c_lo + 16, topk);
    const size_t base_row = static_cast<size_t>(s * depth + d) * topk;
    for (int c = c_lo + warp; c < c_hi; c += 8) {
        const uint32_t tok = cands_all[base_row + c];
        if (tok >= static_cast<uint32_t>(vocab)) continue;
        const uint4* ssrc = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(tok) * RANK);
        uint4* sdst = reinterpret_cast<uint4*>(succ_gathered + (base_row + c) * RANK);
        sdst[lane] = ssrc[lane];
        if (d + 1 < depth) {
            const uint4* psrc = reinterpret_cast<const uint4*>(pred_cb + static_cast<size_t>(tok) * RANK);
            uint4* pdst = reinterpret_cast<uint4*>(pred_gathered + (base_row + c) * RANK);
            pdst[lane] = psrc[lane];
        }
    }
}

// GPU-resident DFlash-2 coupled Gumbel-max tree selector!
// Reads L2-hot pre-gathered succ_cb & pred_cb rows + fast 1-barrier warp top-K extraction (100% bit-exact!).
// Grid: (n_streams, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_mg_df2_select_tree(
    const float* __restrict__ unary_all,
    const uint32_t* __restrict__ cands_all,
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ pred_gathered,
    const __nv_bfloat16* __restrict__ pred_anchors,
    const __nv_bfloat16* __restrict__ succ_gathered,
    const SelectStreamParam* __restrict__ params,
    SelectTreeOut* __restrict__ outs,
    int depth,
    int topk,
    int vocab,
    int proj_stride,
    int proj_offset
) {
    constexpr int RANK = 256;
    constexpr int MAX_F = 512;

    __shared__ float sm_pw[RANK];
    __shared__ float sm_raw_z[64];
    __shared__ float sm_gumbel[15 * 64]; // Precomputed [depth x topk] Gumbel noises (computed once across 256 threads!)
    __shared__ uint32_t sm_cands[64];
    __shared__ float sm_sort_v[64];
    __shared__ uint32_t sm_sort_i[64];
    __shared__ uint32_t sm_sort_k[64];
    __shared__ float sm_wred[8];
    __shared__ int sm_widx[8];
    __shared__ int sm_bad;

    __shared__ float f_score[MAX_F];
    __shared__ int16_t f_parent[MAX_F];
    __shared__ uint32_t f_token[MAX_F];
    __shared__ uint8_t f_depth[MAX_F];
    __shared__ uint8_t f_cidx[MAX_F];
    __shared__ int f_len;

    __shared__ int cur_parent_idx;
    __shared__ int cur_parent_cidx;
    __shared__ int cur_depth;
    __shared__ float cur_cum;
    __shared__ int cur_done;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    SelectStreamParam pm = params[s];
    // Rank all 64 draft candidates when a full tree is available.
    // The target still truncates at the requested k in tf_mg_sample.
    if (pm.nodes == 63 && pm.is_sampled)
        pm.top_k = topk;
    SelectTreeOut* dst = outs + s;

    const float* unary_s = unary_all + static_cast<size_t>(s) * depth * topk;
    const uint32_t* cands_s = cands_all + static_cast<size_t>(s) * depth * topk;
    const __nv_bfloat16* proj_s = proj_all + (static_cast<size_t>(s) * proj_stride + proj_offset) * RANK;
    const __nv_bfloat16* pred_s = pred_gathered + static_cast<size_t>(s) * depth * topk * RANK;
    const __nv_bfloat16* pred_anc_s = pred_anchors + static_cast<size_t>(s) * RANK;
    const __nv_bfloat16* succ_s = succ_gathered + static_cast<size_t>(s) * depth * topk * RANK;

    if (tid == 0) {
        sm_bad = 0;
        f_len = 0;
        dst->count = 0;
        cur_done = (pm.nodes == 0 || depth == 0) ? 1 : 0;
        cur_parent_idx = -1;
        cur_parent_cidx = -1;
        cur_depth = 0;
        cur_cum = 0.0f;
    }
    __syncthreads();

    // Quick finite/bounds check + parallel precomputation of all [depth x topk] Gumbel noises!
    const int total_u = depth * topk;
    for (int i = tid; i < total_u; i += 256) {
        const uint32_t cid = cands_s[i];
        if (cid >= static_cast<uint32_t>(vocab) || !isfinite(unary_s[i])) {
            sm_bad = 1;
        } else if (pm.is_sampled != 0 && i < 15 * 64) {
            const int d0 = i / topk;
            const float u = df2_race_uniform(pm.seed, static_cast<uint32_t>(pm.first_pos + d0), cid);
            const float nw_d = fmaxf(0.0f, pm.noise_w + pm.noise_slope * static_cast<float>(d0));
            sm_gumbel[i] = nw_d * (-logf(-logf(u)));
        }
    }
    __syncthreads();
    if (sm_bad) {
        if (tid == 0) dst->count = 0xffffffffu;
        return;
    }
    if (cur_done) return;

    const float temp = (pm.is_sampled != 0) ? fmaxf(pm.temperature, 1e-6f) : 1.0f;
    const float inv_temp = 1.0f / temp;
    const float log_decay = (pm.depth_decay > 0.0f && pm.depth_decay != 1.0f) ? __logf(pm.depth_decay) : 0.0f;
    // Sorting a full shortlist cannot filter anything when p is one.
    const bool do_filter = pm.is_sampled && ((pm.top_k && pm.top_k < unsigned(topk)) ||
                                            (pm.top_p > 0.f && pm.top_p < 1.f) || pm.min_p > 0.f);

    // 2-warp register/shuffle 64-element bitonic sort (descending val, ascending key tie-break): only 2 __syncthreads()!
    auto sort64 = [&](float val, uint32_t idx, uint32_t key) {
        if (tid < 64) {
#pragma unroll
            for (int k = 2; k <= 32; k <<= 1) {
                const bool desc = ((tid & k) == 0);
#pragma unroll
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const float oval = __shfl_xor_sync(0xffffffffu, val, j);
                    const uint32_t oidx = __shfl_xor_sync(0xffffffffu, idx, j);
                    const uint32_t okey = __shfl_xor_sync(0xffffffffu, key, j);
                    const bool i_lo = ((tid & j) == 0);
                    const bool me_better = (val > oval) || (val == oval && key < okey);
                    if ((desc == i_lo) ? !me_better : me_better) {
                        val = oval; idx = oidx; key = okey;
                    }
                }
            }
            sm_sort_v[tid] = val;
            sm_sort_i[tid] = idx;
            sm_sort_k[tid] = key;
        }
        __syncthreads();
        if (tid < 64) {
            const int peer = tid ^ 32;
            const float oval = sm_sort_v[peer];
            const uint32_t oidx = sm_sort_i[peer];
            const uint32_t okey = sm_sort_k[peer];
            const bool i_lo = (tid < 32);
            const bool me_better = (val > oval) || (val == oval && key < okey);
            if (i_lo ? !me_better : me_better) {
                val = oval; idx = oidx; key = okey;
            }
#pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, val, j);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, j);
                const uint32_t ok = __shfl_xor_sync(0xffffffffu, key, j);
                const bool il = ((tid & j) == 0);
                const bool mb = (val > ov) || (val == ov && key < ok);
                if (il ? !mb : mb) {
                    val = ov; idx = oi; key = ok;
                }
            }
            sm_sort_v[tid] = val;
            sm_sort_i[tid] = idx;
        }
        __syncthreads();
    };

    auto expand_cur = [&]() {
        const int d = cur_depth;
        const int pcidx = cur_parent_cidx;
        const float* urow = unary_s + d * topk;
        const uint32_t* crow = cands_s + d * topk;
        const __nv_bfloat16* prow = proj_s + d * RANK;
        const __nv_bfloat16* psrc = (d == 0) ? pred_anc_s : (pred_s + (static_cast<size_t>(d - 1) * topk + pcidx) * RANK);
        const __nv_bfloat16* sbase = succ_s + static_cast<size_t>(d) * topk * RANK;

        // 1. Hoist parent_weights[0..255] from L2-hot pre-gathered pred_cb (zero DRAM miss!).
        sm_pw[tid] = __bfloat162float(psrc[tid]) * __bfloat162float(prow[tid]);
        if (tid < topk) sm_cands[tid] = crow[tid];
        __syncthreads();

        // 2. Parallel edge dot-products across all 8 warps reading L2-hot contiguous succ_s!
        const float ew = (d == 0) ? pm.edge_w0 : pm.edge_w;
        for (int c = warp; c < topk; c += 8) {
            const __nv_bfloat16* srow = sbase + static_cast<size_t>(c) * RANK;
            const uint4 raw = reinterpret_cast<const uint4*>(srow)[lane];
            float vf[8];
            unpack_bf16_8(raw, vf);
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) dot = fmaf(sm_pw[lane * 8 + e], vf[e], dot);
            dot = warp_sum32(dot);
            if (lane == 0) {
                sm_raw_z[c] = (urow[c] + ew * dot) * inv_temp;
            }
        }
        __syncthreads();

        // 3-5. Fused zero-serial-loop nucleus filter + precomputed Gumbel + depth-aware tau + log_softmax!
        const float tau_d = pm.tau + pm.tau_slope * static_cast<float>(d);
        const float inv_tau_d = 1.0f / fmaxf(tau_d, 0.1f);
        const float d_pen = (d > 0) ? log_decay : 0.0f;

        uint32_t orig_idx = static_cast<uint32_t>(tid);
        bool active = (tid < topk);
        float sc = -CUDART_INF_F;

        if (do_filter) {
            const float sv0 = (tid < topk) ? sm_raw_z[tid] : -CUDART_INF_F;
            const uint32_t sk0 = (tid < topk) ? sm_cands[tid] : 0xffffffffu;
            sort64(sv0, static_cast<uint32_t>(tid), sk0);
            const int keep0 = (pm.top_k > 0 && static_cast<int>(pm.top_k) < topk) ? static_cast<int>(pm.top_k) : topk;
            const float eff_top_p = (pm.top_p > 0.0f && pm.top_p < 1.0f) ? fminf(1.0f, pm.top_p + pm.top_p_slack) : pm.top_p;
            const bool do_top_p = (pm.top_p > 0.0f && pm.top_p < 1.0f && keep0 > 1);
            float p = 0.0f, cum_w = 0.0f;
            if (do_top_p) {
                if (tid < 64) {
                    p = (tid < keep0) ? __expf(sm_sort_v[tid] - sm_sort_v[0]) : 0.0f;
                    cum_w = p;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const float up = __shfl_up_sync(0xffffffffu, cum_w, off);
                        if (lane >= off) cum_w += up;
                    }
                    if (lane == 31) sm_wred[warp] = cum_w;
                }
                __syncthreads();
            }
            if (tid < 64) {
                orig_idx = sm_sort_i[tid];
                active = (tid < keep0) && (orig_idx < static_cast<uint32_t>(topk));
                float pen = 0.0f;
                if (do_top_p && active && tid > 0) {
                    const float tot = sm_wred[0] + sm_wred[1];
                    if (tot > 0.0f && isfinite(tot)) {
                        const float cum_prev = ((warp == 1) ? (sm_wred[0] + cum_w) : cum_w) - p;
                        if (pm.soft_p > 0.0f) {
                            const float cp = cum_prev / tot;
                            if (cp > pm.top_p) pen = pm.soft_p * (cp - pm.top_p) / fmaxf(1.0f - pm.top_p, 1e-4f);
                        } else if (eff_top_p < 1.0f) {
                            if (cum_prev >= eff_top_p * tot) active = false;
                        }
                    }
                }
                if (pm.min_p > 0.0f && active && tid > 0) {
                    if (sm_sort_v[tid] < sm_sort_v[0] + __logf(pm.min_p)) active = false;
                }
                if (active) {
                    sc = sm_sort_v[tid] - pen;
                    const int gi = d * topk + static_cast<int>(orig_idx);
                    sc += (gi < 15 * 64) ? sm_gumbel[gi] : (pm.noise_w * (-logf(-logf(df2_race_uniform(pm.seed, static_cast<uint32_t>(pm.first_pos + d), sm_cands[orig_idx])))));
                    sc *= inv_tau_d;
                }
            }
        } else if (tid < 64 && active) {
            sc = sm_raw_z[tid];
            if (pm.is_sampled != 0) {
                const int gi = d * topk + tid;
                sc += (gi < 15 * 64) ? sm_gumbel[gi] : (pm.noise_w * (-logf(-logf(df2_race_uniform(pm.seed, static_cast<uint32_t>(pm.first_pos + d), sm_cands[tid])))));
            }
            sc *= inv_tau_d;
        }

        // Parallel log_softmax across threads 0..63 (only 2 barriers, 0 sm_scores roundtrip!) & sort top-`children`.
        if (tid < 64) {
            float v = active ? sc : -CUDART_INF_F;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
            if (lane == 0) sm_wred[warp] = v;
        }
        __syncthreads();
        float s0 = -CUDART_INF_F;
        if (tid < 64) {
            const float mx = fmaxf(sm_wred[0], sm_wred[1]);
            s0 = active ? (sc - mx) : -CUDART_INF_F;
            const float ex = active ? __expf(s0) : 0.0f;
            float ws = warp_sum32(ex);
            if (lane == 0) sm_wred[warp + 2] = ws;
        }
        __syncthreads();
        float ls = -CUDART_INF_F;
        if (tid < 64 && active) {
            ls = s0 - __logf(sm_wred[2] + sm_wred[3]) + d_pen;
        }
        // Fast 1-barrier 2-warp top-K extraction (replaces 2nd full 64-elem bitonic sort, 100% bit-exact!).
        const int k_ch = min(static_cast<int>(pm.children), min(topk, 16));
        if (tid < 64) {
            float mv = (active && isfinite(ls)) ? ls : -CUDART_INF_F;
            uint32_t mi = active ? orig_idx : 0xffffffffu;
            for (int r = 0; r < k_ch; ++r) {
                float bv = mv;
                uint32_t bi = mi;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    sm_sort_v[warp * 16 + r] = bv;
                    sm_sort_i[warp * 16 + r] = bi;
                }
                if (mi == bi && bv > -CUDART_INF_F) {
                    mv = -CUDART_INF_F;
                    mi = 0xffffffffu;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int i0 = 0, i1 = 0;
            for (int pushed = 0; pushed < k_ch; ++pushed) {
                const float v0 = (i0 < k_ch) ? sm_sort_v[i0] : -CUDART_INF_F;
                const uint32_t id0 = (i0 < k_ch) ? sm_sort_i[i0] : 0xffffffffu;
                const float v1 = (i1 < k_ch) ? sm_sort_v[16 + i1] : -CUDART_INF_F;
                const uint32_t id1 = (i1 < k_ch) ? sm_sort_i[16 + i1] : 0xffffffffu;
                const bool take0 = (v0 > v1) || (v0 == v1 && id0 < id1);
                const float v_j = take0 ? v0 : v1;
                const uint32_t idx = take0 ? id0 : id1;
                if (take0) ++i0; else ++i1;
                if (!isfinite(v_j) || idx >= static_cast<uint32_t>(topk)) break;
                if (f_len < MAX_F) {
                    f_score[f_len] = cur_cum + v_j;
                    f_parent[f_len] = static_cast<int16_t>(cur_parent_idx);
                    f_token[f_len] = sm_cands[idx];
                    f_depth[f_len] = static_cast<uint8_t>(d);
                    f_cidx[f_len] = static_cast<uint8_t>(idx);
                    ++f_len;
                }
            }
        }
        __syncthreads();
    };

    auto f_better = [&](int a, int b) -> bool {
        if (b < 0) return a >= 0;
        if (a < 0) return false;
        const float sa = f_score[a], sb = f_score[b];
        if (sa != sb) return sa > sb;
        if (f_parent[a] != f_parent[b]) return f_parent[a] < f_parent[b];
        return f_token[a] < f_token[b];
    };

    // Single call site to expand_cur() eliminates duplicate inlining & register spills!
    const int max_nodes = min(static_cast<int>(pm.nodes), 63);
    for (int step = 0; step <= max_nodes; ++step) {
        if (cur_done == 0) expand_cur();
        if (step == max_nodes) break;
        const int fl = f_len;
        if (fl == 0) {
            if (tid == 0) cur_done = 1;
            __syncthreads();
            break;
        }
        // Parallel 256-thread frontier argmax (eliminates serial O(f_len) scan on tid==0!).
        int best_i = -1;
        for (int i = tid; i < fl; i += 256) {
            if (f_better(i, best_i)) best_i = i;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int other = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (f_better(other, best_i)) best_i = other;
        }
        if (lane == 0) sm_widx[warp] = best_i;
        __syncthreads();
        if (tid == 0) {
            int best = sm_widx[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (f_better(sm_widx[w], best)) best = sm_widx[w];
            }
            const float sc = f_score[best];
            const int par = static_cast<int>(f_parent[best]);
            const uint32_t tok = f_token[best];
            const int dep = static_cast<int>(f_depth[best]);
            const int cidx = static_cast<int>(f_cidx[best]);
            --f_len;
            if (best != f_len) {
                f_score[best] = f_score[f_len];
                f_parent[best] = f_parent[f_len];
                f_token[best] = f_token[f_len];
                f_depth[best] = f_depth[f_len];
                f_cidx[best] = f_cidx[f_len];
            }
            if (pm.use_tree == 0 && par != step - 1) {
                cur_done = 1;
            } else {
                dst->tokens[step] = tok;
                dst->parents[step] = par;
                const float ch = expf(sc * pm.chance_scale);
                dst->chances[step] = (pm.use_tree != 0) ? fminf(fmaxf(ch, 0.0f), 0.999f) : ch;
                dst->count = static_cast<uint32_t>(step + 1);
                if (dep + 1 < depth && step + 1 < max_nodes) {
                    cur_parent_idx = step;
                    cur_parent_cidx = cidx;
                    cur_depth = dep + 1;
                    cur_cum = sc;
                    cur_done = 0;
                } else {
                    cur_done = 2; // pop next without expanding
                }
            }
        }
        __syncthreads();
        if (cur_done == 1) break;
    }
}
extern "C" __global__ void __launch_bounds__(256) tf_mg_bf16_to_f16(
    const __nv_bfloat16* __restrict__ src,
    __half* __restrict__ dst,
    int64_t total_elems
) {
    const int64_t n8 = total_elems >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n8; i += static_cast<int64_t>(gridDim.x) * 256) {
        float f[8];
        unpack_bf16_8(s4[i], f);
        d4[i] = pack_f16_8(f);
    }
}
extern "C" __global__ void __launch_bounds__(256) tf_mg_bf16_to_nvfp4_raw(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_codes,
    uint8_t* __restrict__ dst_scales,
    float inv_global,
    int N,
    int K
) {
    const int r = blockIdx.x;
    if (r >= N) return;
    const int tid = threadIdx.x;
    const int blks = K >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(r) * K);
    uint2* c2 = reinterpret_cast<uint2*>(dst_codes + static_cast<size_t>(r) * (K >> 1));
    uint8_t* sc = dst_scales + static_cast<size_t>(r) * blks;
    for (int b = tid; b < blks; b += 256) {
        float f0[8], f1[8];
        unpack_bf16_8(s4[2 * b], f0);
        unpack_bf16_8(s4[2 * b + 1], f1);
        float amax = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { amax = fmaxf(amax, fabsf(f0[e])); amax = fmaxf(amax, fabsf(f1[e])); }
        const nvfp4q::Scale s = nvfp4q::block_scale(amax, inv_global);
        uint32_t lo = 0u, hi = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            lo |= (nvfp4q::e2m1(f0[2 * e] * s.mul) | (nvfp4q::e2m1(f0[2 * e + 1] * s.mul) << 4)) << (8 * e);
            hi |= (nvfp4q::e2m1(f1[2 * e] * s.mul) | (nvfp4q::e2m1(f1[2 * e + 1] * s.mul) << 4)) << (8 * e);
        }
        c2[b] = make_uint2(lo, hi);
        sc[b] = static_cast<uint8_t>(s.sf8);
    }
}
