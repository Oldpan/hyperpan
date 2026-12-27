// SPDX-License-Identifier: Apache-2.0
// Hyperpan device-side tree assembly, sampling, verification and commit.
// The race is keyed by absolute output position, never by the candidate row.
#pragma once
namespace glimmer {
extern "C" __global__ void tf_mg_make_tree(DraftWorkspace d, int* positions, int* ids, int width, bool draft) {
    int j = blockIdx.x, i = threadIdx.x;
    auto& p = d.input->params[j];
    auto& t = d.trees[j];
    int row = j * width + i;
    if (i >= width)
        return;
    int base = int(p.first_pos) - 1;
    if (d.input->copy_count) {
        ids[row] = i && i <= d.input->copy_count ? d.input->copy[i - 1] : p.anchor;
        positions[row] = base + i;
        return;
    }
    bool valid = draft && t.count <= 63 && i <= int(t.count);
    ids[row] = i && valid ? t.tokens[i - 1] : p.anchor;
    int node = valid ? i : 0;
    uint64_t mask = 1;
    int depth = 0;
    while (node > 0 && depth < 15) {
        mask |= 1ull << node;
        node = t.parents[node - 1] + 1;
        ++depth;
    }
    d.ancestors[row] = mask;
    positions[row] = base + depth;
}

__device__ __forceinline__ float race(float difference, const SelectStreamParam& p, int pos, int token) {
    return difference / p.temperature - logf(-logf(df2_race_uniform(p.seed, pos, token)));
}

// The top-k list is sorted by descending BF16 value and ascending token ID.
// The target draw has no proposal-dependent correction or residual sampler.
extern "C" __global__ void tf_mg_sample(DraftWorkspace d, const int* positions, const uint32_t* flags, int width) {
    int row = blockIdx.x;
    if (threadIdx.x)
        return;
    const auto& p = d.input->params[row / width];
    int k = int(p.top_k);
    auto v = d.values + row * 64;
    auto ids = d.candidates + row * 64;
    if (flags[row] || ids[0] >= vocab) {
        d.samples[row] = -1;
        return;
    }
    if (!p.is_sampled || k == 1 || p.top_p <= 0) {
        d.samples[row] = ids[0];
        return;
    }
    if (k == 0 || k > 64)
        return;
    double sum = 0;
    if (p.top_p < 1)
        for (int i = 0; i < k; ++i)
            sum += exp(double(v[i] - v[0]) / p.temperature);
    double mass = 0;
    float best = -CUDART_INF_F;
    int answer = -1;
    for (int i = 0; i < k; ++i) {
        float score = race(v[i] - v[0], p, positions[row] + 1, ids[i]);
        if (score > best || (score == best && int(ids[i]) < answer)) {
            best = score;
            answer = ids[i];
        }
        if (p.top_p < 1) {
            mass += exp(double(v[i] - v[0]) / p.temperature);
            if (mass >= sum * p.top_p)
                break;
        }
    }
    d.samples[row] = answer;
}

// BF16 order, with equal zeros sorted by token ID. Use integer additions
// for reproducible parallel histograms. Even vocab * 2^46 fits in 64 bits.
__device__ __forceinline__ unsigned ordered(Bf v) {
    unsigned u = __bfloat16_as_ushort(v);
    if (u == 0x8000)
        u = 0;
    return (u & 32768) ? (u ^ 65535) : (u ^ 32768);
}
struct Cut {
    unsigned key, id;
    __device__ bool includes(unsigned k, unsigned i) const { return k > key || (k == key && i <= id); }
};
using Mass = unsigned long long;
template <bool weighted>
__device__ __forceinline__ Cut threshold(const Bf* v, const SelectStreamParam& p, float vmax, Cut cap) {
    __shared__ Mass bins[256], remaining;
    __shared__ unsigned selected, last;
    const unsigned tid = threadIdx.x;
    // Refine just the winning high byte. A mass is the FP32 probability
    // relative to the maximum, rounded to a common fixed-point scale.
    auto weight = [&](Bf value) -> Mass {
        if constexpr (!weighted)
            return 1;
        return __float2ull_rn(expf((float(value) - vmax) / p.temperature) * 0x1p46f);
    };
    unsigned prefix = 0;
#pragma unroll
    for (int shift = 8; shift >= 0; shift -= 8) {
        bins[tid] = 0;
        __syncthreads();
        for (unsigned i = tid; i < vocab; i += 256) {
            Bf value = v[i];
            unsigned key = ordered(value);
            if ((!shift && (key >> 8) != prefix) || !cap.includes(key, i))
                continue;
            Mass w = weight(value);
            unsigned peers = __match_any_sync(__activemask(), key);
            if (w && int(tid % 32) == __ffs(peers) - 1)
                atomicAdd(&bins[(key >> shift) & 255], w * __popc(peers));
        }
        __syncthreads();
        if (!tid) {
            if (shift) {
                if constexpr (weighted) {
                    Mass total = 0;
                    for (int i = 0; i < 256; ++i)
                        total += bins[i];
                    remaining = __double2ull_ru(double(total) * p.top_p);
                } else
                    remaining = p.top_k;
            }
            Mass need = remaining;
            for (int i = 255; i >= 0; --i) {
                if (bins[i] >= need) {
                    selected = i;
                    remaining = need;
                    break;
                }
                need -= bins[i];
            }
        }
        __syncthreads();
        prefix = (prefix << 8) | selected;
        __syncthreads();
    }
    // Count matches in contiguous token ranges with coalesced warp loads.
    constexpr unsigned tile = 800;
    for (unsigned bin = tid / 32; bin < 256; bin += 8) {
        unsigned count = 0;
        for (unsigned i = bin * tile + tid % 32; i < (bin + 1) * tile; i += 32)
            count += __popc(__ballot_sync(~0u, i < vocab && ordered(v[i]) == prefix && cap.includes(prefix, i)));
        if (!(tid % 32))
            bins[bin] = count;
    }
    __syncthreads();
    if (!tid) {
        unsigned bits = prefix ^ (prefix & 32768 ? 32768 : 65535);
        Mass w = weight(__ushort_as_bfloat16(bits));
        unsigned rank = (remaining + w - 1) / w;
        unsigned bin = 0;
        while (bin < 255 && rank > bins[bin])
            rank -= bins[bin++];
        last = cap.id;
        for (unsigned i = bin * tile; i < min(unsigned(vocab), (bin + 1) * tile); ++i)
            if (ordered(v[i]) == prefix && !--rank) {
                last = i;
                break;
            }
    }
    __syncthreads();
    return {prefix, last};
}
extern "C" __global__ void tf_mg_sample_wide(DraftWorkspace d, const int* positions, const Bf* logits,
                                             const uint32_t* flags, int width) {
    int row = blockIdx.x, tid = threadIdx.x;
    auto& p = d.input->params[row / width];
    if (flags[row] || !p.is_sampled || p.top_p <= 0 || (p.top_k && p.top_k <= 64) ||
        d.candidates[row * 64] >= vocab)
        return;
    auto v = logits + size_t(row) * vocab;
    float vmax = d.values[row * 64];
    Cut cutoff{0, vocab - 1};
    if (p.top_k && p.top_k < vocab)
        cutoff = threshold<false>(v, p, vmax, cutoff);
    if (p.top_p < 1)
        cutoff = threshold<true>(v, p, vmax, cutoff);
    __shared__ float scores[256];
    __shared__ int ids[256];
    float best = -CUDART_INF_F;
    int id = vocab;
    for (int i = tid; i < vocab; i += 256)
        if (cutoff.includes(ordered(v[i]), i)) {
            float score = race(float(v[i]) - vmax, p, positions[row] + 1, i);
            if (score > best) {
                best = score;
                id = i;
            }
        }
    scores[tid] = best;
    ids[tid] = id;
    for (int step = 128; step; step /= 2) {
        __syncthreads();
        if (tid < step && (scores[tid + step] > scores[tid] ||
                           (scores[tid + step] == scores[tid] && ids[tid + step] < ids[tid]))) {
            scores[tid] = scores[tid + step];
            ids[tid] = ids[tid + step];
        }
    }
    if (!tid)
        d.samples[row] = ids[0];
}

extern "C" __global__ void tf_mg_accept(DraftWorkspace d, int width, bool draft) {
    int j = blockIdx.x;
    auto& result = d.output->path[j];
    const auto& t = d.trees[j];
    const int copies = d.input->copy_count;
    int count = copies ? copies : draft ? int(t.count) : 0;
    result.offered = count;
    result.n = 0;
    if (count < 0 || count >= width)
        return;
    int node = 0;
    for (int i = 0; i < (copies ? copies + 1 : block); ++i) {
        int token = d.samples[j * width + node];
        if (token < 0 || token >= vocab) {
            result.n = 0;
            return;
        }
        result.row[i] = node;
        result.token[i] = token;
        result.n = i + 1;
        if (token == 200001 || (token == 200008 && d.input->stop_eot[j]))
            break;
        if (copies) {
            if (i == copies || d.input->copy[i] != token)
                break;
            ++node;
            continue;
        }
        int child = 0;
        for (int k = node; k < count; ++k)
            if (t.parents[k] + 1 == node && int(t.tokens[k]) == token) {
                child = k + 1;
                break;
            }
        if (!child)
            break;
        node = child;
    }
}

// All layers in a class share the same plane stride. One CTA per layer
// and stream. Read before write is safe because the accepted rows increase.
extern "C" __global__ void tf_mg_compact_kv(AttnSegs sg, const RoundOutput* output, int pages, int stride) {
    int j = blockIdx.y, t = threadIdx.x;
    int col = (t % 32) * 8;
    auto plane = (t < 32 ? sg.KC[j] : sg.VC[j]) + int64_t(2 * blockIdx.x) * pages * sg.PS;
    const auto& path = output->path[j];
    int pos = sg.META[j][0];
    for (int i = 1; i < path.n; ++i) {
        if (col < stride && path.row[i] != i) {
            auto src = key_at(sg.PT[j], sg.PS, pos + path.row[i], stride) + col;
            auto dst = key_at(sg.PT[j], sg.PS, pos + i, stride) + col;
            *reinterpret_cast<uint4*>(plane + dst) = *reinterpret_cast<const uint4*>(plane + src);
        }
        __syncthreads();
    }
}
} // namespace glimmer
