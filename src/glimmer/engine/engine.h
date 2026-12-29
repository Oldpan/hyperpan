#pragma once
#include "src/glimmer/vision/vision.h"
#include "src/gpu/stream.h"
#include "src/gpu/vmm.h"
#include <atomic>
#include <span>
#include <functional>
#include <vector>
#include <array>
#include <list>

namespace glimmer {
struct Options {
    int ctx = max_ctx, slots = 1;
    double kv_gib = 0;
    bool bf16 = false, graph = true, w4a16_prefill = false;
    std::filesystem::path drafter;
    int mempool_warm_mib = 0;
    bool profile = false, kv_on_demand = true;
    int copy_wide = 128, copy_corpus = 0;
    int agent_slice_ms = 650;
    bool read_ahead = true, vision = true;
    size_t static_kv_bytes() const;
    size_t kv_bytes() const;
};

// Absolute positions. A caller may supply already projected host BF16
// features instead of pixels. Only uncached spans require a source.
struct VisionSpan {
    int pos, count;
    const vision::Image* image{};
    std::span<const Bf> projected{};
};
struct RunOptions {
    bool eager = false;
    bool w4a16_prefill = false;
    const Taps* taps = nullptr;
    std::function<bool()> cancelled;
    std::span<const VisionSpan> images;
};

// Cached suffixes use the same projection as their original prompt chunk.
inline bool prefill_tma(int pos, int remaining, bool w4) {
    return !w4 && pos % chunk + remaining > 64;
}
struct Sampling {
    uint64_t seed;
    float temperature, top_p;
    int top_k;
    bool logprobs;
    bool stop_eot = true;
    bool sampled() const { return temperature > 0 && top_k != 1 && top_p > 0; }
    bool wide() const { return sampled() && (!top_k || top_k > 64); }
};
struct Step {
    int slot, position, anchor;
    Sampling sampling;
};
struct PromptSlice {
    Step step;
    std::span<const int> ids;
    bool retain;
};
struct Snapshot {
    std::shared_ptr<void> data;
    size_t bytes{};
    int end{};
};
struct Round {
    RoundOutput output{};
    int width = 0;
    size_t graph_nodes = 0;
};

// The scheduler owns this stream. All target and draft addresses remain
// stable for graph replay, including the segmented page tables and rings.
// Positions are absolute. The prefix through pos-1 must still be resident in that slot.
class Engine {
    Options options_;
    std::shared_ptr<fp4::gpu::Stream> stream_;
    struct Backing {
        std::unique_ptr<fp4::gpu::VirtualRange> range;
        int end = 0;
    };
    std::vector<Backing> backing_;
    std::atomic<size_t> mapped_{}, feature_bytes_{};
    void ensure_kv(int slot, int end, bool reset = false);
    Arena weights_, cache_, scratch_;
    Weights w_;
    std::unique_ptr<vision::Tower> tower_;
    struct Features {
        Arena data;
        std::vector<VisionOverride> spans;
        int next, end;
    };
    std::array<std::unique_ptr<Features>, 64> features_;
    void intersect(std::vector<VisionOverride>& out, int slot, int pos, std::span<const int> ids,
                   int remaining, int dst = 0);
    Workspace x_;
    std::vector<Slot> slots_;
    std::vector<fp4::gpu::Graph> graphs_;
    struct Unpin {
        void operator()(void* p) const { cudaFreeHost(p); }
    };
    std::unique_ptr<int, Unpin> input_, slices_;
    std::array<cudaEvent_t, 2> consumed_{};
    unsigned slice_ = 0;
    struct Packing {
        void* ptr{};
        int slot = -1, next = 0, end = 0;
    } packing_;
    void release_packing(int slot) noexcept;
    void stage_blocks(Workspace& x, int slot, int pos, int m, int remaining);
    std::unique_ptr<Bf, Unpin> output_;
    std::vector<float> logits_;
    Arena assistant_, staging_, rings_;
    DraftWeights a_{};
    DraftWorkspace d_{};
    std::unique_ptr<RoundInput, Unpin> meta_;
    std::unique_ptr<RoundOutput, Unpin> path_;
    std::array<cudaEvent_t, 2 * layers + 8> events_{};
    struct Replay {
        uint64_t key;
        fp4::gpu::Graph graph;
    };
    std::list<Replay> replay_;
    size_t available_memory(bool log = true) const;
    void prepare();
    void prepare_rounds();
    Bf* ring_base(int slot) const;
    void transfer(int slot, Snapshot& snapshot, bool restore);
    void profile(int count, int width, double wall);
    void download(int rows, bool logprobs);
    void upload(std::span<const Step> steps, int width, std::span<const int> copy = {});

  public:
    Engine(const std::filesystem::path& dir, Options opts);
    ~Engine();
    const Options& options() const { return options_; }
    int image_limit() const { return tower_ ? tower_->cfg.image_limit : 0; }
    size_t feature_bytes() const { return feature_bytes_.load(); }
    size_t mapped_bytes() const { return mapped_.load(); }
    size_t graph_nodes(int slot = 0) const { return graphs_.at(slot).nodes(); }
    Snapshot snapshot(int slot, int end);
    void restore(int slot, Snapshot snapshot);
    // Prepare once before the first (possibly cached) slice. The slot
    // owns projected rows until final prefill, cancellation or reset.
    void prepare_vision(int slot, int from_pos, std::span<const int> suffix, std::span<const VisionSpan> images);
    std::span<const VisionOverride> vision_rows(int slot) const;
    // Idle priming fills the same KV and tap rings without drawing a root.
    int prefill(const Step& step, std::span<const int> ids, int remaining, bool retain_context = true,
                const std::function<bool()>& cancelled = {}, bool sample_first = true);
    void release_prefill(int slot) noexcept;
    std::array<int, 4> prefill_group(std::span<const PromptSlice> slices);
    Round round(std::span<const Step> steps, std::span<const int> copy = {});
    std::span<const float> scores(int row);
    // The returned view is valid until the next call.
    std::span<const float> run(int slot, int pos, std::span<const int> ids, RunOptions run = {});
};
} // namespace glimmer
