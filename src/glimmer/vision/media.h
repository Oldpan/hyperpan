#pragma once
#include "config.h"
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace fp4::media { struct Image; }

namespace glimmer::vision {
constexpr size_t max_bytes = 64u << 20, request_bytes = 128u << 20;
constexpr uint32_t processor_ver = 2; // Lanczos-3 with signed, two-pass RGB8 rounding
constexpr int patch_id = 200092, image_start = 200080, image_end = 200081;
struct Grid {
    int gh, gw, pool = 1;
    int rows() const;
    int tokens() const { return rows() / (merge * merge * pool * pool); }
};
struct Image {
    Grid grid;
    std::vector<float> pixels; // [gh, gw, time, channel, 14, 14], raster order
    std::string sha256;        // encoded file bytes, independent of transport and grid
    size_t encoded_bytes{};
};
int image_budget(size_t count, int total = max_total, int per_image = max_tokens);
Grid grid(int height, int width, int budget);
Image prepare(const fp4::media::Image& rgb, int budget);
Image decode(std::span<const uint8_t> bytes, int budget = max_tokens, size_t limit = max_bytes);
Image data_url(std::string_view url, int budget = max_tokens, size_t limit = max_bytes);
} // namespace glimmer::vision
