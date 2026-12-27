#include "engine.h"
#include "src/glimmer/json.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace glimmer {
namespace {
template <class T> T take(fp4::Result<T> result) {
    if (!result)
        throw std::runtime_error(result.error().message);
    return std::move(*result);
}
void ensure(fp4::Result<void> result) {
    if (!result)
        throw std::runtime_error(result.error().message);
}
template <class T> T* pinned(size_t n) {
    void* p = nullptr;
    GLIMMER_CUDA(cudaMallocHost(&p, n * sizeof(T)));
    return static_cast<T*>(p);
}
} // namespace

size_t Options::kv_bytes() const {
    require(ctx >= 1 && ctx <= max_ctx && slots > 0 && slots <= 64, "Invalid context or slot count");
    require(std::isfinite(kv_gib) && kv_gib >= 0, "Invalid KV budget");
    size_t pages = (ctx + page - 1) / page;
    size_t bytes = (39 * ring + 13 * pages) * slots * page * 2 * (bf16 ? 512 : 272);
    require(!kv_gib || bytes <= kv_gib * (1ull << 30), "KV budget cannot hold --ctx for every slot");
    return bytes;
}
Engine::Engine(const fs::path& dir, Options opts) : options_(opts) {
    auto kv = options_.kv_bytes();
    stream_ = take(fp4::gpu::Stream::create());
    size_t free = 0, total = 0;
    GLIMMER_CUDA(cudaMemGetInfo(&free, &total));
    require(kv + (22ull << 30) < free, "Insufficient free memory for weights, KV and scratch");
    initialize();
    w_ = load(dir, weights_, stream_.get());
    prepare();
    std::fprintf(stderr, "weights=%zu kv=%zu workspace=%zu graph_nodes=%zu\n", weights_.used, kv, scratch_.used,
                 graph_nodes());
}
Engine::~Engine() {
    if (stream_.get())
        cudaStreamSynchronize(stream_.get());
}

void Engine::prepare() {
    const auto s = stream_.get();
    const int pages = (options_.ctx + page - 1) / page;
    cache_.allocate(options_.kv_bytes() + size_t(options_.slots) * (2 * pages * sizeof(int) + 512));
    slots_.resize(options_.slots);
    graphs_.resize(options_.slots);
    std::vector<int> tables(pages * 2);
    for (int i = 0; i < pages; ++i) {
        tables[i] = i;
        tables[i + pages] = i % ring;
    }
    for (auto& slot : slots_) {
        auto pt = cache_.take<int>(tables.size());
        GLIMMER_CUDA(cudaMemcpy(pt, tables.data(), tables.size() * sizeof(int), cudaMemcpyHostToDevice));
        for (int i = 0; i < layers; ++i) {
            auto& kv = slot.kv[i];
            kv.fp8 = !options_.bf16;
            kv.table = pt + (sliding(i) ? pages : 0);
            size_t n = size_t(sliding(i) ? ring : pages) * page * kv.stride();
            kv.key = cache_.take<Bf>(n);
            kv.value = cache_.take<Bf>(n);
        }
    }
    auto& x = x_;
    size_t max_rows = pages * page;
    scratch_.allocate((320ull << 20) + max_rows * 1024);
    x.pos = scratch_.take<int>(1 + options_.ctx);
    x.ids = x.pos + 1;
    x.h = scratch_.take<Bf>(chunk * H);
    x.x = scratch_.take<Bf>(chunk * H);
    x.sub = scratch_.take<Bf>(chunk * H);
    x.q = scratch_.take<Bf>(chunk * Q);
    x.k = scratch_.take<Bf>(chunk * KV);
    x.v = scratch_.take<Bf>(chunk * KV);
    x.gate = scratch_.take<Bf>(chunk * Q);
    x.attn = scratch_.take<Bf>(chunk * Q);
    x.q_norm = scratch_.take<Bf>(Q);
    x.kv_out = scratch_.take<Bf>(2 * KV);
    x.up = scratch_.take<Bf>(64 * I);
    x.ff_gate = scratch_.take<Bf>(64 * I);
    x.middle = scratch_.take<Bf>(64 * I);
    x.logits = scratch_.take<Bf>(vocab);
    x.a = scratch_.take<uint8_t>(chunk * H / 2);
    x.sa = scratch_.take<uint8_t>(chunk * H / 16);
    x.y = scratch_.take<uint8_t>(chunk * I / 2);
    x.sy = scratch_.take<uint8_t>(chunk * I / 16);
    x.act = scratch_.take<float>(chunk);
    x.po = scratch_.take<float>(Q * 64);
    x.pm = scratch_.take<float>(32 * 64);
    x.pl = scratch_.take<float>(32 * 64);
    x.blocks = scratch_.take<uint8_t>(max_rows * 1024);
    input_.reset(pinned<int>(options_.ctx + 1));
    output_.reset(pinned<Bf>(vocab));
    logits_.resize(vocab);
    if (options_.graph)
        for (int i = 0; i < options_.slots; ++i) {
            graphs_[i] = take(fp4::gpu::Graph::capture(s, [&]() -> fp4::Result<void> {
                try {
                    forward(s, w_, slots_[i], x, 0, 1, true);
                } catch (const std::exception& e) {
                    return fp4::fail("Glimmer graph capture failed {}", e.what());
                }
                return {};
            }));
        }
    ensure(stream_.sync());
}
std::span<const float> Engine::run(int slot, int pos, std::span<const int> ids, bool eager, const Taps* taps) {
    require(slot >= 0 && slot < options_.slots && pos >= 0 && pos < options_.ctx && !ids.empty() &&
                ids.size() <= size_t(options_.ctx - pos),
            "Input exceeds slot context");
    require(std::ranges::all_of(ids, [](int i) { return i >= 0 && i < vocab; }), "Invalid token");
    require(!taps || ids.size() <= chunk, "Tap outputs require one chunk");
    auto s = stream_.get();
    *input_ = pos;
    std::copy(ids.begin(), ids.end(), input_.get() + 1);
    GLIMMER_CUDA(cudaMemcpyAsync(x_.pos, input_.get(), (1 + ids.size()) * sizeof(int), cudaMemcpyHostToDevice, s));
    if (ids.size() == 1 && options_.graph && !eager && !taps)
        ensure(graphs_[slot].launch(s));
    else {
        // Avoid a one-row tail. Single-row launches take the position from the device mailbox.
        for (int first = 0; first < int(ids.size());) {
            int left = int(ids.size()) - first;
            int rows = left == chunk + 1 ? chunk - 1 : std::min(left, chunk);
            auto x = x_;
            x.ids += first;
            forward(s, w_, slots_[slot], x, pos + first, rows, rows == left, taps);
            first += rows;
        }
    }
    GLIMMER_CUDA(cudaMemcpyAsync(output_.get(), x_.logits, vocab * sizeof(Bf), cudaMemcpyDeviceToHost, s));
    ensure(stream_.sync()); // sole host dependency: the caller samples these logits
    for (int i = 0; i < vocab; ++i)
        logits_[i] = std::bit_cast<float>(uint32_t(std::bit_cast<uint16_t>(output_.get()[i])) << 16);
    return logits_;
}
} // namespace glimmer
