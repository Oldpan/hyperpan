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
// ABI of the MiaAI-Lab device selector, Apache-2.0.
struct SelectStreamParam {
    uint64_t first_pos;
    uint64_t seed;
    uint32_t anchor;
    uint32_t nodes;
    uint32_t children;
    uint32_t top_k;
    uint32_t is_sampled;
    uint32_t use_tree;
    float temperature;
    float top_p;
    float min_p;
    float tau;
    float edge_w;
    float noise_w;
    float top_p_slack;
    float edge_w0;
    float tau_slope;
    float soft_p;
    float depth_decay;
    float noise_slope;
    float chance_scale;
};

struct SelectTreeOut {
    uint32_t count;
    uint32_t tokens[64];
    int32_t parents[64];
    float chances[64];
};

struct RoundInput {
    SelectStreamParam params[4];
    long long rings[5][8];
    int lengths[4], begins[4];
    bool stop_eot[4];
    int copy_count, copy[63];
};
struct ResultPath {
    int n, offered;
    int token[64], row[64];
};
struct RoundOutput {
    ResultPath path[4];
};
static_assert(sizeof(RoundOutput) < 4096);
constexpr int short_limit = 28672;
struct Shortlist {
    uint16_t* signs;
    uint8_t* scales;
    uint32_t *bits, *ids, *count, *maxima, *hist;
    float* logits;
};
void prepare_screen(cudaStream_t s, const Linear& head, Shortlist screen, float* mean);
struct DraftWorkspace {
    Shortlist screen;
    RoundInput* input;
    RoundOutput* output;
    SelectTreeOut* trees;
    Bf *taps, *packed, *k, *v, *key, *query, *dynamic, *projected;
    Bf *pred, *succ, *anchors;
    int *positions, *ids, *samples;
    uint64_t* ancestors;
    float *partial, *values;
    uint32_t *indices, *candidates;
};
struct Batch {
    int streams, width, pages;
    const Slot* slots[4];
    bool draft, wide;
    bool copy;
    cudaEvent_t* events{};
};
void absorb(cudaStream_t s, const DraftWeights& w, const float* freq, Workspace x, DraftWorkspace d, Bf* ring_base,
            int first, int n);
void speculate(cudaStream_t s, const Weights& w, const DraftWeights& a, Workspace x, DraftWorkspace d,
               Batch batch);
void draw_first(cudaStream_t s, Workspace x, DraftWorkspace d, bool wide, int streams = 1);
} // namespace glimmer
