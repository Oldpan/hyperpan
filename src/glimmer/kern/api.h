#pragma once

#include <cuda_runtime_api.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <span>

namespace glimmer {
using Bf = __nv_bfloat16;
constexpr int H = 6656, I = 19968, Q = 4096, KV = 256, vocab = 202048, layers = 52;
constexpr int page = 512, ring = 12, window = 2048, chunk = 2304, max_ctx = 1 << 20;
constexpr int tap_layers[] = {1, 13, 25, 37, 49};
constexpr bool sliding(int i) {
    return i % 4 != 3;
}
static_assert(window - 1 + chunk <= ring * page);

enum class Precision { w4a16, nvfp4, fp8, bf16 };
struct Linear {
    Precision precision{};
    uint8_t *codes{}, *scales{};
    float scale{}, act{};
    int n{}, k{};
    uint8_t* decode_codes{};  // optional QMMF view for wide verification
};
struct Layer {
    Linear q, k, v, gate, o, up, ff_gate, down;
    float *input{}, *post_attn{}, *pre_ff{}, *post_ff{};
};
struct Weights {
    Linear embed, head;
    float *norm{}, *freq{};
    Layer layer[layers];
};
struct Cache {
    Bf *key{}, *value{};
    const int* table{};
    bool fp8{};
    int stride() const { return fp8 ? 136 : KV; } // in 16-bit elements
};
struct Slot {
    Cache kv[layers];
};
struct Workspace {
    int *pos{}, *ids{};
    Bf *h{}, *x{}, *sub{}, *q{}, *k{}, *v{}, *gate{}, *attn{}, *q_norm{}, *kv_out{};
    Bf *up{}, *ff_gate{}, *middle{}, *logits{};
    uint32_t* nonfinite{};
    uint8_t *a{}, *sa{}, *y{}, *sy{};
    float *act{}, *po{}, *pm{}, *pl{};
    void* blocks{};
    // Optional full-layer staging for a single contiguous prefill.
    void* packed_kv{};
    int packed_stride{}, packed_skip{}; // in 32-token blocks
};
// Raw embeddings [rows,H] are optional. The five BF16 residuals are interleaved per token.
struct Taps {
    Bf* raw_embed{};
    Bf* hidden{};
    int skip{};
};
struct Verify {
    int streams, width;
    const Slot* slots[4];
    uint64_t* ancestors;
    cudaEvent_t* events{};
};
struct PromptGroup {
    int count{};
    const Slot* slots[4]{};
    int positions[4]{}, sizes[4]{};
};
// Destination offset is relative to this forward (including grouped slices).
struct VisionOverride {
    int pos, count;
    const Bf* features;
};
void initialize();
void pack(cudaStream_t s, const Linear& w, const uint8_t* codes, const uint8_t* scales, bool mma);
void forward(cudaStream_t s, const Weights& w, const Slot& slot, Workspace x, int pos, int rows, bool head,
             const Taps* taps = nullptr, const Verify* verify = nullptr, bool force_tma = false,
             const PromptGroup* group = nullptr, std::span<const VisionOverride> images = {});
} // namespace glimmer
