#pragma once
#include "api.h"

namespace glimmer {
constexpr int dk = 1024, block = 16, tap_width = H * 5, rank = 256, mask_id = 201818, draft_ring = page * ring;
struct Conv {
    Linear projection;
    Bf* base{};
};
struct DraftLayer {
    Linear q, k, v, o, gate, up, down;
    float *input{}, *post{}, *qn{}, *kn{};
    Conv attention, mlp;
};
struct DraftWeights {
    Linear fc;
    DraftLayer layer[5];
    float *hidden{}, *norm{};
    Bf *projection{}, *pred{}, *succ{};
};
void pack_conv(cudaStream_t s, const Linear& w, Bf* raw, uint8_t* codes, uint8_t* scales);
} // namespace glimmer
