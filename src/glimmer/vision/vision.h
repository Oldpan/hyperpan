#pragma once
#include "media.h"
#include "src/glimmer/load/weights.h"

namespace glimmer {
struct TensorSet;
}
namespace glimmer::vision {
using Word = uint16_t;
static_assert(output == H && sizeof(Word) == sizeof(Bf));
struct Norm {
    const Word *weight, *bias;
};
struct Matrix {
    Precision type;
    const uint8_t *data, *scales;
    float scale;
    int n, k;
    const Word* bias;
};
struct Block {
    Norm first, second;
    Matrix q, k, v, proj, fc1, fc2;
};
struct Tower {
    Config cfg;
    Arena storage;
    const Word *patch_weight, *position;
    Norm pre, post;
    std::array<Block, depth> blocks;
    Matrix fc1, fc2, projection;
    // Null stream in validation mode does not initialize CUDA.
    void load(const std::filesystem::path& dir, const TensorSet& weights, cudaStream_t stream, bool verify = false);
    void encode(cudaStream_t stream, const Image& image, Bf* out) const;
};
void verify_checkpoint(const std::filesystem::path& path);
} // namespace glimmer::vision
