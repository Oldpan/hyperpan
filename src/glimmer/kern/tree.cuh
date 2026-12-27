// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiaAI-Lab and TensorFold contributors.
// Hyperpan adaptation of tf_mg_tree_attn_tc. Use the *stored* KV for both
// ancestors and prefix. Each absolute query position has the same partition
// and reduction order even when the verifier changes width or tree shape.
#pragma once
#include "tensorfold/attn_fold.cuh"

namespace {
__device__ __forceinline__ int tail_begin(int pos) {
    // Branches have at most 16 nodes. Everything before this aligned tile
    // is committed history and can be loaded once for 16 queries.
    return max(0, pos - 15) & ~31;
}
constexpr int tail_rows = 64 + 15 + 31;
constexpr int tree_smem = tail_rows * 2 * 128 * sizeof(__nv_bfloat16);
} // namespace

// cid 0 stages the shared tree and at most 46 preceding keys. Each warp
// folds one query across its 16 GQA heads in absolute key order. The other
// splits fold 16 queries per warp over complete, immutable prefix tiles.
extern "C" __global__ void __launch_bounds__(256)
    tf_mg_tree_attn_tc(AttnSegs sg, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ tree,
                       const int* __restrict__ positions,
                       const uint64_t* __restrict__ masks, float* __restrict__ po, float* __restrict__ pm,
                       float* __restrict__ pl, int width, int window, int splits, float scale, int fp8) {
    using namespace attn_fold;
    extern __shared__ uint4 smem[];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, d = lane % 4;
    const int idx = blockIdx.x, seg = blockIdx.y;
    const int cid = (idx / 4) % splits;
    const bool tail = cid == 0;
    const int row0 = sg.ROW0[seg], base = sg.META[seg][0];
    const int first = idx / (splits * 4) * 16;
    const int kvh = (idx / 2) % 2;
    const int head = kvh * 16 + (tail ? 0 : (idx % 2) * 8 + warp);
    const int len = tail ? 16 : min(width - first, 16);
    const int local = first + (tail ? (idx % 2) * 8 + warp : 0);
    const int row = row0 + min(local, width - 1);
    const int pos0 = positions[tail ? row : row + min(g, len - 1)];
    const int pos1 = positions[tail ? row : row + min(g + 8, len - 1)];
    const int lo0 = window ? max(0, pos0 + 1 - window) : 0;
    const int lo1 = window ? max(0, pos1 + 1 - window) : 0;
    const int hi0 = tail ? pos0 + 1 : tail_begin(pos0);
    const int hi1 = tail ? pos1 + 1 : tail_begin(pos1);
    const int stripes = splits - 1;
    const int tile0 = (window ? max(0, base + 1 - window) : 0) / KT;
    const int start = tail ? tail_begin(base) : (tile0 + (cid - 1 + stripes - tile0 % stripes) % stripes) * KT;
    // In a linear chain, preceding query tiles are already a contiguous
    // prefix. Keep the split index and reduction order of solo decode.
    const int committed = masks ? base : base + first;
    const int end = tail ? base + width : (committed / KT) * KT;
    auto address = [&](int i) {
        return ((tail ? row : row + min(i, len - 1)) * 32 + head + (tail ? i : 0)) * D;
    };
    auto out_idx = [&](int i) { return (address(i) / D) * splits + cid; };
    if (tail && first + (idx % 2) * 8 >= width)
        return;
    if (start >= end) {
        if (d == 0) {
            if (g < len) {
                pm[out_idx(g)] = -CUDART_INF_F;
                pl[out_idx(g)] = 0;
            }
            if (g + 8 < len) {
                pm[out_idx(g + 8)] = -CUDART_INF_F;
                pl[out_idx(g + 8)] = 0;
            }
        }
        return;
    }
    const uint32_t* a = reinterpret_cast<const uint32_t*>(q + address(g));
    const uint32_t* b = reinterpret_cast<const uint32_t*>(q + address(g + 8));
    uint32_t qa[K16][4];
#pragma unroll
    for (int k = 0; k < K16; ++k) {
        qa[k][0] = a[8 * k + d];
        qa[k][1] = b[8 * k + d];
        qa[k][2] = a[8 * k + d + 4];
        qa[k][3] = b[8 * k + d + 4];
    }
    Fold f;
    const int stride = fp8 ? 136 : 256;
    const auto vis = [&](int r, int key) {
        return r < len && (r < 8 ? key >= lo0 && key < hi0 : key >= lo1 && key < hi1);
    };
    uint4* ks = smem;
    uint4* vs = smem + (tail ? tail_rows : KT) * C;
    auto load_prefix = [&](int key, int r, int c) {
        auto at = key_at(sg.PT[seg], sg.PS, key, stride);
        if (fp8) {
            auto read = [&](const __nv_bfloat16* ptr) {
                auto p = reinterpret_cast<const uint8_t*>(ptr + at);
                return mg_dequant_fp8_8_to_bf16_u4(p + kvh * D + c * 8,
                                                    reinterpret_cast<const __half*>(p + 256)[kvh * 4 + c / 4]);
            };
            ks[sw(r, c)] = read(sg.KC[seg]);
            vs[sw(r, c)] = read(sg.VC[seg]);
        } else {
            at += kvh * D + c * 8;
            cp16z(ks + sw(r, c), sg.KC[seg] + at, true);
            cp16z(vs + sw(r, c), sg.VC[seg] + at, true);
        }
    };
    if (tail) {
        __shared__ int path[8][16];
        // Invert the ancestor bitmap once per query instead of walking
        // parents for every vector load. Each rank has exactly one writer.
        uint64_t mask = masks ? masks[row] : 0;
#pragma unroll
        for (int i = lane; i < 64; i += 32)
            if (mask & (1ull << i))
                path[warp][__popcll(mask & ((1ull << i) - 1))] = base - start + i;
        for (int i = tid; i < (end - start) * C; i += 256) {
            int r = i / C, c = i % C, key = start + r;
            if (key < base)
                load_prefix(key, r, c);
            else {
                auto src = tree + (row0 + key - base) * 4 * D + kvh * D + c * 8;
                cp16z(ks + sw(r, c), src, true);
                cp16z(vs + sw(r, c), src + 2 * D, true);
            }
        }
        commit();
        cp_wait<0>();
        __syncthreads();
        if (local >= width)
            return;
        for (int k0 = tail_begin(pos0); k0 < hi0; k0 += KT) {
            auto physical = [&](int r) {
                int key = k0 + r;
                if (key >= hi0)
                    return 0;
                return !masks || key < base ? key - start : path[warp][key - base];
            };
            f.tile(qa, ks, vs, scale, lane, k0, vis, physical);
        }
    } else {
        for (int k0 = start; k0 < end; k0 += KT * stripes) {
#pragma unroll
            for (int i = tid; i < KT * C; i += 256)
                load_prefix(k0 + i / C, i / C, i % C);
            if (!fp8) {
                commit();
                cp_wait<0>();
            }
            __syncthreads();
            f.tile(qa, ks, vs, scale, lane, k0, vis);
            __syncthreads();
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        int r = g + 8 * h;
        if (r >= len)
            continue;
        auto offset = out_idx(r);
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            po[offset * D + 8 * i + 2 * d] = f.o[i][2 * h];
            po[offset * D + 8 * i + 2 * d + 1] = f.o[i][2 * h + 1];
        }
        if (!d) {
            pm[offset] = h ? f.m1 : f.m0;
            pl[offset] = h ? f.l1 : f.l0;
        }
    }
}

// Split merge for tree verification. One warp owns one row and head.
// Consecutive lanes load four adjacent components and keep split order.
extern "C" __global__ void tf_mg_tree_merge(
    const float* __restrict__ po, const float* __restrict__ pm, const float* __restrict__ pl,
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ gate, int splits) {
    qmm_frag::grid_launch();
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    int base = warp * splits;
    float peak = -CUDART_INF_F;
    for (int i = 0; i < splits; ++i)
        peak = fmaxf(peak, pm[base + i]);
    float4 acc = {};
    float total = 0.f;
    for (int i = 0; i < splits; ++i) {
        float len = pl[base + i];
        if (len <= 0.f)
            continue;
        float w = expf(pm[base + i] - peak);
        float4 v = reinterpret_cast<const float4*>(po)[(base + i) * 32 + lane];
        total += len * w;
        acc.x += v.x * w;
        acc.y += v.y * w;
        acc.z += v.z * w;
        acc.w += v.w * w;
    }
    int at = warp * 32 + lane;
    uint2 pair = reinterpret_cast<const uint2*>(gate)[at];
    auto bf = reinterpret_cast<__nv_bfloat16*>(&pair);
    float inv = total > 0 ? 1.f / total : 0.f;
    auto value = [&](float x, int j) { return x * inv * (1.f / (1.f + __expf(-float(bf[j])))); };
    reinterpret_cast<uint2*>(out)[at] = make_uint2(pack_f16_2(value(acc.x, 0), value(acc.y, 1)),
                                                  pack_f16_2(value(acc.z, 2), value(acc.w, 3)));
}
