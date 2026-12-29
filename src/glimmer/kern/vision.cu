// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold contributors. Copyright 2026 MiaAI-Lab.
// Hyperpan adaptation of the CUDA tower in muse_glimmer_nvfp4/vision.zig.
#include "vision.cuh"
#include "vision_gemm.cuh"
#include <algorithm>
#include <cmath>
#include <vector>

namespace glimmer::vision {
namespace {
using mg_vis::Epilogue;
void project(cudaStream_t s, const Word* x, Matrix w, Word* out, int rows, Epilogue op = Epilogue::linear) {
    dim3 grid(w.n / 128, (rows + 127) / 128);
    if (w.type == Precision::fp8)
        tf_mg_vis_gemm_mxfp8<<<grid, 256, 0, s>>>(x, w, out, rows, op);
    else if (w.type == Precision::nvfp4)
        tf_mg_vis_gemm_nvfp4<<<grid, 256, 0, s>>>(x, w, out, rows, op);
    else
        tf_mg_vis_gemm_bf16<<<grid, 256, 0, s>>>(x, w, out, rows, op);
}

template <typename T> T* upload(Arena& arena, cudaStream_t s, const std::vector<T>& host) {
    auto ptr = arena.take<T>(host.size());
    GLIMMER_CUDA(cudaMemcpyAsync(ptr, host.data(), sizeof(T) * host.size(), cudaMemcpyHostToDevice, s));
    return ptr;
}
} // namespace

void Tower::encode(cudaStream_t s, const Image& image, Bf* out) const {
    auto g = image.grid;
    const int rows = g.rows(), tokens = g.tokens();
    if (!out || image.pixels.size() != size_t(rows) * patch_values || tokens > cfg.image_limit)
        throw std::invalid_argument("Invalid Glimmer vision input");
    // One permutation for the whole tower. Full layers visit all segments
    // together; partial windows at the right and bottom have no padding.
    constexpr int half = head_dim / 2, quarter = half / 2;
    struct Tables {
        std::vector<unsigned> perm, inverse;
        std::vector<uint3> tiles;
        std::vector<float> cosine, sine;
    };
    auto tables = std::make_unique<Tables>();
    auto& [perm, inverse, tiles, cosine, sine] = *tables;
    perm.resize(rows);
    inverse.resize(rows);
    int index = 0;
    for (int y = 0; y < g.gh; y += side)
        for (int x = 0; x < g.gw; x += side) {
            int begin = index;
            for (int i = y; i < std::min(g.gh, y + side); ++i)
                for (int j = x; j < std::min(g.gw, x + side); ++j) {
                    int src = i * g.gw + j;
                    inverse[src] = index;
                    perm[index++] = src;
                }
            for (int i = begin; i < index; i += 64)
                tiles.push_back(make_uint3(i, begin, index));
        }
    int window_tiles = int(tiles.size());
    cosine.resize(rows * half);
    sine.resize(rows * half);
    for (int j = 0; j < half; ++j) {
        double freq = 1. / std::pow(double(cfg.theta), double(j % quarter) / quarter);
        for (int i = 0; i < rows; ++i) {
            double angle = (1 + (j < quarter ? perm[i] % g.gw : perm[i] / g.gw)) * freq;
            cosine[i * half + j] = float(std::cos(angle));
            sine[i * half + j] = float(std::sin(angle));
        }
    }
    // Reuse the MLP area for patch input, shuffle and projector output.
    // q and k also hold the two smaller adapter results. No persistent scratch.
    static_assert(intermediate >= 2 * patch_values && intermediate * 4 >= output && 4 * width >= adapter);
    Arena arena;
    const size_t elements = size_t(rows) * width;
    arena.allocate_async(size_t(rows) * (2 * (5 * width + intermediate) + 8 + 8 * half) +
                             tiles.size() * sizeof(uint3) + 11 * 256, s);
    auto a = arena.take<Word>(elements), b = arena.take<Word>(elements);
    auto q = arena.take<Word>(elements), k = arena.take<Word>(elements), v = arena.take<Word>(elements);
    auto mlp = arena.take<Word>(size_t(rows) * intermediate);
    auto pixels = reinterpret_cast<float*>(mlp);
    GLIMMER_CUDA(cudaMemcpyAsync(pixels, image.pixels.data(), image.pixels.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, s));
    // The last host read can outlive encode(). Retire the temporary
    // tables in stream order without relying on pageable copy staging.
    unsigned *order, *undo;
    uint3* segments;
    float *c, *sn;
    try {
        order = upload(arena, s, perm);
        undo = upload(arena, s, inverse);
        segments = upload(arena, s, tiles);
        c = upload(arena, s, cosine);
        sn = upload(arena, s, sine);
        GLIMMER_CUDA(cudaLaunchHostFunc(s, [](void* p) { delete static_cast<Tables*>(p); }, tables.get()));
        tables.release();
    } catch (...) {
        cudaStreamSynchronize(s);
        throw;
    }
    const dim3 rearrange((width / 4 + 255) / 256, rows);
    auto norm = [&](Norm w, const Word* x, Word* y) {
        tf_mg_vis_layer_norm<<<rows, 256, 0, s>>>(x, w.weight, w.bias, y, rows, width, cfg.eps);
    };
    tf_mg_vis_patch_embed<<<dim3(width / 4, rows), 128, 0, s>>>(
        pixels, patch_weight, position, a, rows, patch_values, width, g.gh, g.gw, side, side, 1);
    norm(pre, a, b);
    tf_mg_vis_permute<<<rearrange, 256, 0, s>>>(b, a, order, rows, width);
    for (int i = 0; i < depth; ++i) {
        const auto& layer = blocks[i];
        norm(layer.first, a, b);
        project(s, b, layer.q, q, rows);
        project(s, b, layer.k, k, rows);
        project(s, b, layer.v, v, rows);
        tf_mg_vis_rope2d<<<dim3(heads * half / 256, rows), 256, 0, s>>>(
            q, k, c, sn, rows, heads, head_dim, half);
        int queries = cfg.full[i] ? (rows + 63) / 64 : window_tiles;
        tf_mg_vis_attn<<<dim3(heads, queries), 128, 0, s>>>(
            q, k, v, b, cfg.full[i] ? nullptr : segments, rows, heads, 1.f / std::sqrt(float(head_dim)));
        project(s, b, layer.proj, a, rows, Epilogue::residual);
        norm(layer.second, a, b);
        project(s, b, layer.fc1, mlp, rows, Epilogue::gelu);
        project(s, mlp, layer.fc2, a, rows, Epilogue::residual);
    }
    tf_mg_vis_permute<<<rearrange, 256, 0, s>>>(a, b, undo, rows, width);
    norm(post, b, a);
    if (g.pool == 2)
        tf_mg_vis_video_pool<<<dim3(width / 256, rows / 4), 256, 0, s>>>(a, b, g.gh, g.gw, width);
    tf_mg_vis_pixel_shuffle<<<dim3(width / 256, tokens), 256, 0, s>>>(
        g.pool == 2 ? b : a, mlp, g.gh / g.pool, g.gw / g.pool, width);
    project(s, mlp, fc1, q, tokens, Epilogue::gelu);
    project(s, q, fc2, k, tokens, Epilogue::gelu);
    project(s, k, projection, mlp, tokens);
    tf_mg_vis_rms_norm_weightless<<<tokens, 256, 0, s>>>(
        mlp, reinterpret_cast<Word*>(out), tokens, output, cfg.perception_eps);
    GLIMMER_CUDA(cudaGetLastError());
}
} // namespace glimmer::vision
