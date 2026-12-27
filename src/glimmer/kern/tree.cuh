// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiaAI-Lab and TensorFold contributors.
// Hyperpan adaptation of tf_mg_tree_attn_tc. Use the *stored* KV for both
// ancestors and prefix. Each absolute query position has the same partition
// and reduction order even when the verifier changes width or tree shape.
#pragma once
#include "tensorfold/attn_fold.cuh"

namespace {
__device__ __forceinline__ int tail_begin(int pos) {
    // All paths have at most 16 nodes. Everything before this aligned tile
    // is committed history and can be loaded once for 16 queries.
    return max(0, pos - 15) & ~31;
}
__device__ __forceinline__ int physical_key(int key, int base, uint64_t ancestors) {
    if (key < base)
        return key;
    // Parents are topologically ordered. Select the (key-base)-th set bit.
    for (int j = base; j < key; ++j)
        ancestors &= ancestors - 1;
    return base + __ffsll(ancestors) - 1;
}
} // namespace

// Prefix CTAs fold 16 queries for 8 heads. A tail CTA folds all 16 GQA
// heads for a single query, gathering just its path into the final 1-2 tiles.
extern "C" __global__ void __launch_bounds__(256)
    tf_mg_tree_attn_tc(AttnSegs sg, const __nv_bfloat16* __restrict__ q, const int* __restrict__ positions,
                       const uint64_t* __restrict__ masks, float* __restrict__ po, float* __restrict__ pm,
                       float* __restrict__ pl, int width, int window, int splits, float scale, int fp8) {
    using namespace attn_fold;
    extern __shared__ uint4 smem[];
    uint4* ks = smem;
    uint4* vs = smem + KT * C;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, d = lane % 4;
    const int tiles = (width + 15) / 16;
    const int blocks = tiles * 4 * splits;
    int idx = blockIdx.x;
    const bool tail = idx >= blocks;
    int seg = blockIdx.y;
    int row0 = sg.ROW0[seg];
    int base = sg.META[seg][0];
    int cid = tail ? splits : (idx / 4) % splits;
    int first = tail ? (idx - blocks) / 2 : idx / (splits * 4) * 16;
    int kvh = tail ? (idx - blocks) % 2 : (idx / 2) % 2;
    int head = kvh * 16 + (tail ? 0 : (idx % 2) * 8 + warp);
    int len = tail ? 16 : min(width - first, 16);
    int row = row0 + first;
    int r0 = tail ? row : row + min(g, len - 1);
    int r1 = tail ? row : row + min(g + 8, len - 1);
    int pos0 = positions[r0], pos1 = positions[r1];
    int lo0 = window ? max(0, pos0 + 1 - window) : 0;
    int lo1 = window ? max(0, pos1 + 1 - window) : 0;
    int hi0 = tail ? pos0 + 1 : tail_begin(pos0);
    int hi1 = tail ? pos1 + 1 : tail_begin(pos1);
    int start = tail ? tail_begin(pos0) : ((window ? max(0, base + 1 - window) : 0) / KT);
    if (!tail)
        start = (start + (cid + splits - start % splits) % splits) * KT;
    int end = tail ? pos0 + 1 : (base / KT) * KT;
    const uint64_t ancestors = tail ? masks[row] : 0;
    auto address = [&](int i) {
        return (static_cast<int64_t>(tail ? row : row + min(i, len - 1)) * 32 + head + (tail ? i : 0)) * D;
    };
    auto out_idx = [&](int i) { return (address(i) / D) * (splits + 1) + cid; };
    if (start >= end) {
        if (d == 0 && (!tail || !warp)) {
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
    for (int k0 = start; k0 < end; k0 += KT * (tail ? 1 : splits)) {
#pragma unroll
        for (int i = tid; i < KT * C; i += 256) {
            int r = i / C, c = i % C, key = k0 + r;
            bool valid = key < end;
            int physical = valid ? (tail ? physical_key(key, base, ancestors) : key) : 0;
            auto at = key_at(sg.PT[seg], sg.PS, physical, stride);
            if (fp8) {
                auto read = [&](const __nv_bfloat16* ptr) {
                    auto p = reinterpret_cast<const uint8_t*>(ptr + at);
                    return valid
                               ? mg_dequant_fp8_8_to_bf16_u4(p + kvh * D + c * 8, reinterpret_cast<const __half*>(
                                                                                      p + 256)[kvh * 4 + c / 4])
                               : make_uint4(0, 0, 0, 0);
                };
                ks[sw(r, c)] = read(sg.KC[seg]);
                vs[sw(r, c)] = read(sg.VC[seg]);
            } else {
                at += kvh * D + c * 8;
                cp16z(ks + sw(r, c), sg.KC[seg] + at, valid);
                cp16z(vs + sw(r, c), sg.VC[seg] + at, valid);
            }
        }
        if (!fp8) {
            commit();
            cp_wait<0>();
        }
        __syncthreads();
        if (!tail || !warp)
            f.tile(qa, ks, vs, scale, lane, k0, vis);
        __syncthreads();
    }
    if (tail && warp)
        return;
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
