#pragma once
#include <array>
#include <filesystem>

namespace glimmer::vision {
// Fixed SM121 tile shapes. Reject incompatible checkpoints before allocating weights.
constexpr int depth = 50, width = 1536, heads = 16, head_dim = 96, intermediate = 8960;
constexpr int patch = 14, temporal = 2, merge = 2, patch_values = temporal * 3 * patch * patch;
constexpr int side = 32, shuffled = width * merge * merge, adapter = 4096, output = 6656;
constexpr int max_tokens = 4096, max_total = 65536;
struct Config {
    int image_id, video_id, image_limit;
    float eps, perception_eps, theta;
    std::array<bool, depth> full;
};
Config config(const std::filesystem::path& dir);
} // namespace glimmer::vision
