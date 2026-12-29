#pragma once
#include "config.h"
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace fp4::media { struct Image; }

namespace glimmer::vision {
constexpr size_t max_bytes = 32u << 20;
struct Grid {
    int gh, gw, pool = 1;
    int rows() const;
    int tokens() const { return rows() / (merge * merge * pool * pool); }
};
struct Image {
    Grid grid;
    std::vector<float> pixels; // [gh, gw, time, channel, 14, 14], raster order
    std::string sha256;        // encoded file bytes, independent of transport and grid
};
int image_budget(size_t count, int total = max_total, int per_image = max_tokens);
Grid grid(int height, int width, int budget);
Image prepare(const fp4::media::Image& rgb, int budget);
Image decode(std::span<const uint8_t> bytes, int budget = max_tokens);
Image data_url(std::string_view url, int budget = max_tokens);
} // namespace glimmer::vision
