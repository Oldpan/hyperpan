#pragma once
#include "src/glimmer/load/weights.h"
#include "src/gpu/stream.h"
#include <span>
#include <functional>
#include <vector>

namespace glimmer {
struct Options {
    int ctx = max_ctx, slots = 1;
    double kv_gib = 0;
    bool bf16 = false, graph = true, w4a16_prefill = false;
    size_t kv_bytes() const;
};

struct RunOptions {
    bool eager = false;
    bool w4a16_prefill = false;
    const Taps* taps = nullptr;
    std::function<bool()> cancelled;
};

// The caller serializes forward calls. Each slot owns an independent cache and graph.
// Positions are absolute. The prefix through pos-1 must still be resident in that slot.
class Engine {
    Options options_;
    fp4::gpu::Stream stream_;
    Arena weights_, cache_, scratch_;
    Weights w_;
    Workspace x_;
    std::vector<Slot> slots_;
    std::vector<fp4::gpu::Graph> graphs_;
    struct Unpin {
        void operator()(void* p) const { cudaFreeHost(p); }
    };
    std::unique_ptr<int, Unpin> input_;
    std::unique_ptr<Bf, Unpin> output_;
    std::vector<float> logits_;
    void prepare();

  public:
    Engine(const std::filesystem::path& dir, Options opts);
    ~Engine();
    const Options& options() const { return options_; }
    size_t graph_nodes(int slot = 0) const { return graphs_.at(slot).nodes(); }
    // The returned view is valid until the next call.
    std::span<const float> run(int slot, int pos, std::span<const int> ids, RunOptions run = {});
};
} // namespace glimmer
