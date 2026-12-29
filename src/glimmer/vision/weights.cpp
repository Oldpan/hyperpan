// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MiaAI-Lab. Copyright 2026 TensorFold contributors.
// Hyperpan adaptation of muse_glimmer_nvfp4/vision.zig. Keep row-major
// checkpoint codes and scales, avoiding a second packed copy of the tower.
#include "vision.h"
#include "src/glimmer/load/checkpoint.h"
#include <algorithm>
#include <chrono>

namespace glimmer::vision {
namespace {
struct Reader {
    const TensorSet& tensors;
    size_t bytes = 0, count = 0;
    std::vector<std::pair<const Tensor*, size_t>> copies;
    uint8_t* base{};

    const uint8_t* take(const string& name, string_view dtype, std::vector<int> shape) {
        const auto& t = tensors.get(name, dtype, std::move(shape));
        ++count;
        size_t offset = (bytes + 255) & ~size_t(255);
        bytes = offset + t.size;
        if (!base)
            return nullptr;
        copies.emplace_back(&t, offset);
        return base + offset;
    }
    const Word* bf(const string& name, std::vector<int> shape) {
        return reinterpret_cast<const Word*>(take(name, "BF16", std::move(shape)));
    }
    Norm norm(const string& name) {
        return {bf(name + ".weight", {width}), bf(name + ".bias", {width})};
    }
    Matrix matrix(const string& name, int n, int k, Precision type, bool bias = true) {
        Matrix w{type, nullptr, nullptr, 1.f, n, k};
        if (type == Precision::nvfp4) {
            w.data = take(name + ".weight", "U8", {n, k / 2});
            w.scales = take(name + ".weight_scale", "F8_E4M3", {n, k / 16});
            tensors.get(name + ".weight_scale_2", "F32", {1});
            w.scale = tensors.scalar(name + ".weight_scale_2");
            ++count;
        } else if (type == Precision::fp8) {
            w.data = take(name + ".weight", "F8_E4M3", {n, k});
            auto key = name + ".weight_scale_inv";
            auto it = tensors.tensors.find(key);
            bool e8 = it != tensors.tensors.end() && it->second.dtype == "F8_E8M0";
            w.scales = take(key, e8 ? "F8_E8M0" : "U8", {n, k / 32});
        } else
            w.data = take(name + ".weight", "BF16", {n, k});
        if (bias)
            w.bias = bf(name + ".bias", {n});
        return w;
    }
    void bind(Tower& t) {
        // A BF16-only export has no per-block or per-tensor scales.
        const bool bf16 = tensors.tensors.size() == 809;
        auto mx = bf16 ? Precision::bf16 : Precision::fp8;
        auto nv = bf16 ? Precision::bf16 : Precision::nvfp4;
        const string root = "model.vision_tower.";
        t.patch_weight = bf(root + "patch_embedder.patch_embedding.weight", {width, patch_values});
        t.position = bf(root + "patch_embedder.position_embedding_table.weight", {side * side, width});
        t.pre = norm(root + "ln_pre");
        t.post = norm(root + "ln_post");
        for (int i = 0; i < depth; ++i) {
            auto prefix = root + "layers." + std::to_string(i) + ".";
            auto& b = t.blocks[i];
            b.first = norm(prefix + "norm1");
            b.second = norm(prefix + "norm2");
            b.q = matrix(prefix + "attn.q_proj", width, width, mx);
            b.k = matrix(prefix + "attn.k_proj", width, width, mx);
            b.v = matrix(prefix + "attn.v_proj", width, width, mx);
            b.proj = matrix(prefix + "attn.proj", width, width, mx);
            b.fc1 = matrix(prefix + "mlp.fc1", intermediate, width, nv);
            b.fc2 = matrix(prefix + "mlp.fc2", width, intermediate, mx);
        }
        t.fc1 = matrix("model.vision_adapter.fc1", adapter, shuffled, Precision::bf16, false);
        t.fc2 = matrix("model.vision_adapter.fc2", adapter, adapter, Precision::bf16, false);
        t.projection = matrix("model.vision_projection", output, adapter, Precision::bf16, false);
        require(count == tensors.tensors.size(), "Unexpected vision tensors");
    }
    void upload(cudaStream_t s) {
        // Stream in file order through one bounded, pinned transfer buffer.
        std::ranges::sort(copies, {}, [](auto& p) { return p.first->offset; });
        constexpr size_t limit = 16u << 20;
        void* buffer;
        GLIMMER_CUDA(cudaMallocHost(&buffer, limit));
        std::unique_ptr<void, decltype(&cudaFreeHost)> guard(buffer, cudaFreeHost);
        for (auto [t, offset] : copies)
            for (size_t i = 0; i < t->size; i += limit) {
                size_t size = std::min(limit, t->size - i);
                t->shard->read(t->offset + i, buffer, size);
                GLIMMER_CUDA(cudaMemcpyAsync(base + offset + i, buffer, size, cudaMemcpyHostToDevice, s));
                GLIMMER_CUDA(cudaStreamSynchronize(s));
                posix_fadvise(t->shard->fd, t->offset + i, size, POSIX_FADV_DONTNEED);
            }
    }
};
} // namespace

void Tower::load(const fs::path& dir, const TensorSet& weights, cudaStream_t stream, bool verify) {
    using Clock = std::chrono::steady_clock;
    auto begin = Clock::now();
    cfg = config(dir);
    Reader layout{weights};
    layout.bind(*this);
    if (!verify) {
        storage.allocate(layout.bytes);
        Reader reader{weights};
        reader.base = storage.take<uint8_t>(layout.bytes);
        reader.bind(*this);
        reader.upload(stream);
    }
    std::fprintf(stderr, "vision tensors=%zu payload=%zu device=%zu load_ms=%.3f\n", layout.count,
                 weights.bytes, storage.used, std::chrono::duration<double, std::milli>(Clock::now() - begin).count());
}
} // namespace glimmer::vision
