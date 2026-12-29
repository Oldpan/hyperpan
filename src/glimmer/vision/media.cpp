// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold contributors. Copyright 2026 MiaAI-Lab.
// Hyperpan C++ adaptation of muse_glimmer/media.zig. PIL bilinear filtering,
// bounded RGB decoding and SHA-256 replace the Zig resampler and identity.
#include "media.h"
#include "src/media/media.h"
#include "src/engine/sha256_linux.h"
#include "src/glimmer/json.h"
#include <algorithm>
#include <cmath>

namespace glimmer::vision {
int Grid::rows() const {
    require((pool == 1 || pool == 2) && gh > 0 && gw > 0 && gh % (merge * pool) == 0 &&
                gw % (merge * pool) == 0 && int64_t(gh) * gw <= max_tokens * merge * merge,
            "Invalid vision grid");
    return gh * gw;
}

int image_budget(size_t count, int total, int per_image) {
    require(total > 0 && total <= max_total && count > 0 && count <= size_t(total) &&
                per_image > 0 && per_image <= max_tokens, "Invalid image budget");
    return std::min(total / int(count), per_image);
}

Grid grid(int height, int w, int budget) {
    require(height > 0 && w > 0 && budget > 0 && budget <= max_tokens, "Invalid image dimensions or budget");
    double h0 = double(height) / (patch * merge), w0 = double(w) / (patch * merge);
    if (h0 * w0 > budget) {
        double ratio = w0 / h0;
        h0 = std::sqrt(budget / ratio);
        w0 = h0 * ratio;
    }
    double best = INFINITY;
    int nh = 0, nw = 0;
    // TensorFold breaks equal aspect errors in favor of the first (floor, floor) pair.
    for (int y : {int(std::floor(h0)), int(std::ceil(h0))})
        for (int x : {int(std::floor(w0)), int(std::ceil(w0))}) {
            if (!x || !y || int64_t(x) * y > budget)
                continue;
            double error = std::abs(double(y) / x - double(height) / w);
            if (error < best) {
                best = error;
                nh = y;
                nw = x;
            }
        }
    if (!nh) {
        nh = std::clamp(int(std::round(h0)), 1, budget);
        nw = std::clamp(int(std::round(w0)), 1, budget);
    }
    return {nh * merge, nw * merge};
}

namespace {
// Separable triangle filter on pixel centers. Widen support on downsizing.
// RGB8 PIL rounds after EACH pass with 22 fractional bits.
constexpr int one = 1 << 22;
struct Axis {
    struct Range { int first, count, offset; };
    std::vector<Range> ranges;
    std::vector<int> weights;
    Axis(int in, int out) {
        double scale = double(in) / out, radius = std::max(1., scale);
        ranges.reserve(out);
        for (int i = 0; i < out; ++i) {
            double center = (i + .5) * scale;
            int lo = std::max(0, int(center - radius + .5)), hi = std::min(in, int(center + radius + .5));
            ranges.push_back({lo, hi - lo, int(weights.size())});
            auto weight = [&](int j) { return std::max(0., 1. - std::abs((j - center + .5) * (1. / radius))); };
            double sum = 0;
            for (int j = lo; j < hi; ++j)
                sum += weight(j);
            for (int j = lo; j < hi; ++j)
                weights.push_back(int(.5 + (weight(j) / sum) * one));
        }
    }
};
std::vector<uint8_t> resize(const fp4::media::Image& src, int w, int h) {
    Axis x(src.width, w), y(src.height, h);
    std::vector<uint8_t> dst(size_t(w) * h * 3);
    // Only two horizontal rows need to survive a vertical step.
    std::array<std::vector<uint8_t>, 2> lines;
    int saved[] = {-1, -1};
    std::vector<int> sums(w * 3);
    for (int i = 0; i < h; ++i) {
        auto r = y.ranges[i];
        std::ranges::fill(sums, one / 2);
        for (int j = 0; j < r.count; ++j) {
            int row = r.first + j;
            auto& line = lines[row % 2];
            if (saved[row % 2] != row) {
                saved[row % 2] = row;
                line.resize(w * 3);
                const auto* s = src.rgb.data() + size_t(row) * src.width * 3;
                for (int col = 0; col < w; ++col) {
                    auto u = x.ranges[col];
                    for (int c = 0; c < 3; ++c) {
                        int sum = one / 2;
                        for (int k = 0; k < u.count; ++k)
                            sum += s[(u.first + k) * 3 + c] * x.weights[u.offset + k];
                        line[3 * col + c] = std::min(255, sum >> 22);
                    }
                }
            }
            for (int k = 0; k < w * 3; ++k)
                sums[k] += line[k] * y.weights[r.offset + j];
        }
        for (int k = 0; k < w * 3; ++k)
            dst[i * w * 3 + k] = std::min(255, sums[k] >> 22);
    }
    return dst;
}
} // namespace

Image prepare(const fp4::media::Image& rgb, int budget) {
    const fp4::media::DecodeLimits limits;
    require(rgb.width > 0 && rgb.height > 0 && rgb.width <= limits.max_side && rgb.height <= limits.max_side &&
                int64_t(rgb.width) * rgb.height <= limits.max_pixels &&
                rgb.rgb.size() == size_t(rgb.width) * rgb.height * 3, "Invalid RGB input");
    auto g = grid(rgb.height, rgb.width, budget);
    Image image{g, std::vector<float>(size_t(g.rows()) * patch_values)};
    auto pixels = resize(rgb, g.gw * patch, g.gh * patch);
    auto dst = image.pixels.data();
    for (int gy = 0; gy < g.gh; ++gy)
        for (int gx = 0; gx < g.gw; ++gx) {
            auto first = dst;
            for (int c = 0; c < 3; ++c)
                for (int y = 0; y < patch; ++y)
                    for (int x = 0; x < patch; ++x) {
                        int index = (gy * patch + y) * g.gw * patch + gx * patch + x;
                        *dst++ = (pixels[index * 3 + c] / 255.f - .5f) / .5f;
                    }
            dst = std::copy_n(first, patch_values / 2, dst);
        }
    return image;
}

Image decode(std::span<const uint8_t> bytes, int budget) {
    require(!bytes.empty() && bytes.size() <= max_bytes && budget >= 1 && budget <= max_tokens,
            "Invalid image length or budget");
    auto rgb = fp4::media::decode_image(bytes, {.allow_ffmpeg = false});
    if (!rgb)
        throw std::invalid_argument(rgb.error().message);
    auto image = prepare(*rgb, budget);
    fp4::engine::Sha256 hash;
    hash.update(bytes.data(), bytes.size());
    uint8_t digest[32];
    hash.finish(digest);
    image.sha256 = fp4::engine::sha256_hex(digest);
    return image;
}
Image data_url(string_view url, int budget) {
    require(url.size() <= 4 * ((max_bytes + 2) / 3) + 4096, "Oversized data URL");
    auto data = fp4::media::parse_data_url(url);
    require(data && data->mime.starts_with("image/"), "Invalid image URL");
    return decode(data->bytes, budget);
}
} // namespace glimmer::vision
