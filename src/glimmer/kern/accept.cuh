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
        mass += exp(double(v[i] - v[0]) / p.temperature);
        if (mass >= sum * p.top_p)
            break;
    }
    d.samples[row] = answer;
}

// Unbounded top-k and unusually wide nuclei use a radix search on the
// ordered (BF16 logit, inverted ID) key. No vocabulary transfer or host sort.
__device__ __forceinline__ uint64_t ordered(Bf v, int id) {
    unsigned u = __bfloat16_as_ushort(v);
    unsigned key = (u & 32768) ? (u ^ 65535) : (u ^ 32768);
    return (uint64_t(key) << 18) | (262143 - id);
}
__device__ __forceinline__ double sum256(double value) {
    __shared__ double tmp[8];
    int t = threadIdx.x;
    for (int bit = 16; bit; bit /= 2)
        value += __shfl_xor_sync(~0u, value, bit);
    if (!(t % 32))
        tmp[t / 32] = value;
    __syncthreads();
    value = tmp[t % 8];
    for (int bit = 4; bit; bit /= 2)
        value += __shfl_xor_sync(~0u, value, bit);
    __syncthreads();
    return value;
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
    uint64_t cutoff = 0;
    if (p.top_k && p.top_k < vocab) {
        for (int bit = 33; bit >= 0; --bit) {
            uint64_t probe = cutoff | (1ull << bit);
            int count = 0;
            for (int i = tid; i < vocab; i += 256)
                count += ordered(v[i], i) >= probe;
            if (sum256(count) >= p.top_k)
                cutoff = probe;
        }
    }
    if (p.top_p < 1) {
        double sum = 0;
        for (int i = tid; i < vocab; i += 256)
            if (ordered(v[i], i) >= cutoff)
                sum += exp(double(float(v[i]) - vmax) / p.temperature);
        double limit = sum256(sum) * p.top_p;
        uint64_t nucleus = 0;
        for (int bit = 33; bit >= 0; --bit) {
            uint64_t probe = nucleus | (1ull << bit);
            double mass = 0;
            for (int i = tid; i < vocab; i += 256)
                if (ordered(v[i], i) >= probe)
                    mass += exp(double(float(v[i]) - vmax) / p.temperature);
            if (sum256(mass) >= limit)
                nucleus = probe;
        }
        if (nucleus > cutoff)
            cutoff = nucleus;
    }
    __shared__ float scores[256];
    __shared__ int ids[256];
    float best = -CUDART_INF_F;
    int id = vocab;
    for (int i = tid; i < vocab; i += 256)
        if (ordered(v[i], i) >= cutoff) {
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
    int count = draft ? int(t.count) : 0;
    result.offered = count;
    result.n = 0;
    if (count < 0 || count >= width)
        return;
    int node = 0;
    for (int i = 0; i < block; ++i) {
        int token = d.samples[j * width + node];
        if (token < 0 || token >= vocab) {
            result.n = 0;
            return;
        }
        result.row[i] = node;
        result.token[i] = token;
        result.n = i + 1;
        if (token == 200001 || token == 200008)
            break;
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
