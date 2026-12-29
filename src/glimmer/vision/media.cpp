// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold contributors. Copyright 2026 MiaAI-Lab.
// Hyperpan C++ adaptation of muse_glimmer/media.zig. Pillow Lanczos filtering,
// bounded RGB decoding and SHA-256 replace the Zig resampler and identity.
#include "media.h"
#include "src/media/media.h"
#include "src/engine/sha256_linux.h"
#include "src/glimmer/json.h"
#include <algorithm>
#include <cmath>
#include <numbers>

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
// Separable Lanczos-3 on pixel centers. Widen support on downsizing.
double sinc(double x) {
    if (x == 0)
        return 1.;
    x *= std::numbers::pi;
    return std::sin(x) / x;
}
uint8_t clamp_rgb(int64_t sum) {
    return uint8_t(std::clamp<int64_t>(sum >> 22, 0, 255));
}
// RGB8 PIL rounds after EACH pass with 22 fractional bits.
constexpr int one = 1 << 22;
struct Axis {
    struct Range { int first, count, offset; };
    std::vector<Range> ranges;
    std::vector<int> weights;
    int taps = 1;
    Axis(int in, int out) {
        if (in == out)
            return;
        double scale = double(in) / out, width = std::max(1., scale), radius = 3 * width;
        ranges.reserve(out);
        for (int i = 0; i < out; ++i) {
            double center = (i + .5) * scale;
            int lo = std::max(0, int(center - radius + .5)), hi = std::min(in, int(center + radius + .5));
            ranges.push_back({lo, hi - lo, int(weights.size())});
            taps = std::max(taps, hi - lo);
            auto weight = [&](int j) {
                double x = (j - center + .5) * (1. / width);
                return x >= -3. && x < 3. ? sinc(x) * sinc(x / 3.) : 0.;
            };
            double sum = 0;
            for (int j = lo; j < hi; ++j)
                sum += weight(j);
            for (int j = lo; j < hi; ++j)
                weights.push_back(int(std::round((weight(j) / sum) * one)));
        }
    }
};
std::vector<uint8_t> resize(const fp4::media::Image& src, int w, int h) {
    Axis x(src.width, w), y(src.height, h);
    std::vector<uint8_t> dst(size_t(w) * h * 3);
    // Consecutive output rows overlap by up to one full vertical filter.
    std::vector<std::vector<uint8_t>> lines(y.taps);
    std::vector<int> saved(y.taps, -1);
    std::vector<int64_t> sums(w * 3);
    for (int i = 0; i < h; ++i) {
        auto r = y.ranges.empty() ? Axis::Range{i, 1, 0} : y.ranges[i];
        std::ranges::fill(sums, one / 2);
        for (int j = 0; j < r.count; ++j) {
            int row = r.first + j;
            auto& line = lines[row % y.taps];
            if (saved[row % y.taps] != row) {
                saved[row % y.taps] = row;
                line.resize(w * 3);
                const auto* s = src.rgb.data() + size_t(row) * src.width * 3;
                if (x.ranges.empty())
                    std::copy_n(s, w * 3, line.data());
                else
                    for (int col = 0; col < w; ++col) {
                        auto u = x.ranges[col];
                        for (int c = 0; c < 3; ++c) {
                            int64_t sum = one / 2;
                            for (int k = 0; k < u.count; ++k)
                                sum += int64_t(s[(u.first + k) * 3 + c]) * x.weights[u.offset + k];
                            line[3 * col + c] = clamp_rgb(sum);
                        }
                    }
            }
            if (y.ranges.empty()) {
                std::copy_n(line.data(), w * 3, dst.data() + i * w * 3);
                continue;
            }
            int weight = y.weights[r.offset + j];
            for (int k = 0; k < w * 3; ++k)
                sums[k] += int64_t(line[k]) * weight;
        }
        if (!y.ranges.empty())
            for (int k = 0; k < w * 3; ++k)
                dst[i * w * 3 + k] = clamp_rgb(sums[k]);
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
    std::vector<uint8_t> resized;
    if (rgb.width != g.gw * patch || rgb.height != g.gh * patch)
        resized = resize(rgb, g.gw * patch, g.gh * patch);
    const auto& pixels = resized.empty() ? rgb.rgb : resized;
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

Image decode(std::span<const uint8_t> bytes, int budget, size_t limit) {
    require(!bytes.empty() && bytes.size() <= limit && limit <= request_bytes && budget >= 1 && budget <= max_tokens,
            "Invalid image length or budget");
    auto rgb = fp4::media::decode_image(bytes, {.allow_ffmpeg = false});
    if (!rgb)
        throw std::invalid_argument(rgb.error().message);
    auto image = prepare(*rgb, budget);
    fp4::engine::Sha256 hash;
    hash.update(bytes.data(), bytes.size());
    uint8_t digest[32];
    hash.finish(digest);
    image.encoded_bytes = bytes.size();
    image.sha256 = fp4::engine::sha256_hex(digest);
    return image;
}
Image data_url(string_view url, int budget, size_t limit) {
    auto comma = url.find(',');
    require(url.starts_with("data:image/") && comma != string_view::npos &&
                url.substr(0, comma).ends_with(";base64"), "Expected a base64 image data URL");
    require(limit <= request_bytes && url.size() <= 4 * ((limit + 2) / 3) + 4096, "Oversized data URL");
    auto data = fp4::media::parse_data_url(url);
    require(data && data->mime.starts_with("image/"), "Invalid image URL");
    return decode(data->bytes, budget, limit);
}
} // namespace glimmer::vision
