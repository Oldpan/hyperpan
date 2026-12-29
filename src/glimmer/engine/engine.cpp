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
    require(mempool_warm_mib >= 0 && mempool_warm_mib <= 131072, "Invalid mempool size");
    size_t pages = (ctx + page - 1) / page;
    size_t bytes = (39 * ring + 13 * pages) * slots * page * 2 * (bf16 ? 512 : 272);
    require(!kv_gib || bytes <= kv_gib * (1ull << 30), "KV budget cannot hold --ctx for every slot");
    return bytes;
}
size_t Options::static_kv_bytes() const {
    return kv_on_demand ? size_t(slots) * 39 * ring * page * 2 * (bf16 ? 512 : 272) : kv_bytes();
}

// All 26 full K/V planes share one reservation per slot. Plane boundaries
// need not coincide with VMM granules, including for small contexts.
void Engine::ensure_kv(int slot, int end, bool reset) {
    if (!options_.kv_on_demand)
        return;
    auto& b = backing_.at(slot);
    auto& v = *b.range;
    size_t stride = slots_[slot].kv[3].stride() * sizeof(Bf);
    size_t pitch = size_t((options_.ctx + page - 1) / page) * page * stride;
    size_t grain = v.chunk_bytes();
    if (!reset && b.end >= end)
        return;
    // Account for partial progress even when the driver reports an
    // allocation or release error. Failed mappings are retried on demand.
    struct Usage {
        std::atomic<size_t>& bytes;
        const fp4::gpu::VirtualRange& range;
        size_t before;
        ~Usage() {
            size_t after = range.mapped_bytes();
            if (after > before)
                bytes += after - before;
            else if (before > after)
                bytes -= before - after;
        }
    } usage{mapped_, v, v.mapped_bytes()};
    // Evict stale tails only after pending snapshots have finished reading.
    if (reset && b.end > end && size_t(b.end - end) * stride >= grain) {
        ensure(stream_->sync());
        b.end = 0;
        for (size_t c = 0; c < v.chunks(); ++c) {
            size_t lo = c * grain;
            if (lo % pitch >= size_t(end) * stride && pitch - lo % pitch >= grain)
                ensure(v.unmap(c));
        }
    }
    if (b.end >= end)
        return;
    bool checked = false;
    for (size_t i = 0; i < 26; ++i) {
        size_t first = (i * pitch + size_t(b.end) * stride) / grain;
        size_t last = (i * pitch + size_t(end) * stride + grain - 1) / grain;
        for (size_t c = first; c < last; ++c) {
            if (v.mapped(c))
                continue;
            // Bound active allocations independently of the size of the
            // reserved address space. No driver query on an ordinary replay.
            if (!checked) {
                size_t growth = (size_t(end - b.end) * stride + grain) * 26;
                require(available_memory(false) > growth + (8ull << 30), "Insufficient memory for Glimmer KV growth");
                checked = true;
            }
            ensure(v.map(c));
        }
    }
    b.end = end;
}
size_t Engine::available_memory(bool log) const {
    size_t free = 0, total = 0;
    GLIMMER_CUDA(cudaMemGetInfo(&free, &total));
    // GB10 shares LPDDR with Linux. cudaMemGetInfo excludes reclaimable
    // file-cache pages, which can include most of the checkpoint shards.
    cudaDeviceProp device{};
    int id = 0;
    GLIMMER_CUDA(cudaGetDevice(&id));
    GLIMMER_CUDA(cudaGetDeviceProperties(&device, id));
    size_t available = free;
    if (string_view(device.name).find("GB10") != string_view::npos) {
        std::ifstream meminfo("/proc/meminfo");
        string key, units;
        size_t kb;
        while (meminfo >> key >> kb >> units)
            if (key == "MemAvailable:") {
                available = std::min(total, kb * 1024);
                break;
            }
    }
    if (log)
        std::fprintf(stderr, "cuda_free=%zu cuda_total=%zu available=%zu\n", free, total, available);
    return available;
}
Engine::Engine(const fs::path& dir, Options opts) : options_(opts) {
    auto kv = options_.kv_bytes();
    stream_ = std::make_shared<fp4::gpu::Stream>(take(fp4::gpu::Stream::create()));
    size_t free = available_memory();
    require(options_.static_kv_bytes() + (22ull << 30) + (opts.vision ? 4ull << 30 : 0) +
                    (opts.drafter.empty() ? 0 : (3ull << 30) + size_t(opts.slots) * 10 * draft_ring * dk * 2) <
                free,
            "Insufficient free memory for weights, KV and scratch");
    initialize();
    // The extra decode-only MLP layout shares the scale planes. Keep
    // the single-layout path for plain generation and constrained hosts.
    bool mlp_view = !opts.drafter.empty() &&
                    free > options_.static_kv_bytes() + mlp_view_bytes + (42ull << 30);
    if (opts.vision)
        tower_ = std::make_unique<vision::Tower>();
    w_ = load(dir, weights_, stream_->get(), mlp_view, tower_.get());
    if (!opts.drafter.empty())
        a_ = load_drafter(opts.drafter, assistant_, stream_->get());
    prepare();
    prepare_rounds();
    std::fprintf(stderr, "kv_on_demand=%d kv_mapped_bytes=%zu startup_available=%zu\n",
                 options_.kv_on_demand, mapped_bytes(), available_memory());
    std::fprintf(stderr, "weights=%zu kv=%zu workspace=%zu graph_nodes=%zu\n", weights_.used, kv, scratch_.used,
                 graph_nodes());
}
Engine::~Engine() {
    release_prefill(packing_.slot);
    if (stream_->get())
        cudaStreamSynchronize(stream_->get());
    replay_.clear();
    for (auto e : consumed_)
        if (e)
            cudaEventDestroy(e);
    for (auto e : events_)
        if (e)
            cudaEventDestroy(e);
}

void Engine::prepare() {
    const auto s = stream_->get();
    const int pages = (options_.ctx + page - 1) / page;
    mapped_ = options_.static_kv_bytes();
    cache_.allocate(options_.static_kv_bytes() + size_t(options_.slots) * (2 * pages * sizeof(int) + 512));
    slots_.resize(options_.slots);
    graphs_.resize(options_.slots);
    std::vector<int> tables(pages * 2);
    for (int i = 0; i < pages; ++i) {
        tables[i] = i;
        tables[i + pages] = i % ring;
    }
    if (options_.kv_on_demand)
        backing_.resize(options_.slots);
    for (int j = 0; j < options_.slots; ++j) {
        auto& slot = slots_[j];
        Bf* full = nullptr;
        if (options_.kv_on_demand) {
            auto bytes = (options_.kv_bytes() - options_.static_kv_bytes()) / options_.slots;
            auto& range = backing_[j].range;
            range = take(fp4::gpu::VirtualRange::reserve(bytes, 2u << 20));
            full = reinterpret_cast<Bf*>(range->base());
        }
        auto pt = cache_.take<int>(tables.size());
        GLIMMER_CUDA(cudaMemcpy(pt, tables.data(), tables.size() * sizeof(int), cudaMemcpyHostToDevice));
        // Compact all accepted rows in two launches with a constant plane stride per class.
        for (bool swa : {true, false})
            for (int i = 0; i < layers; ++i) {
                if (sliding(i) != swa)
                    continue;
                auto& kv = slot.kv[i];
                kv.fp8 = !options_.bf16;
                kv.table = pt + (sliding(i) ? pages : 0);
                size_t n = size_t(sliding(i) ? ring : pages) * page * kv.stride();
                if (!swa && full) {
                    kv.key = full;
                    kv.value = full + n;
                    full += 2 * n;
                } else {
                    kv.key = cache_.take<Bf>(n);
                    kv.value = cache_.take<Bf>(n);
                }
            }
    }
    auto& x = x_;
    size_t max_rows = pages * page;
    scratch_.allocate((352ull << 20) + max_rows * 1024);
    x.pos = scratch_.take<int>(2 * std::max(64, options_.ctx));
    x.ids = x.pos + 1;
    x.h = scratch_.take<Bf>(chunk * H);
    x.x = scratch_.take<Bf>(chunk * H);
    x.sub = scratch_.take<Bf>(chunk * H);
    x.q = scratch_.take<Bf>(chunk * Q);
    x.k = scratch_.take<Bf>(chunk * KV);
    x.v = scratch_.take<Bf>(chunk * KV);
    x.gate = scratch_.take<Bf>(chunk * Q);
    x.attn = scratch_.take<Bf>(chunk * Q);
    x.q_norm = scratch_.take<Bf>(64 * Q);
    x.kv_out = scratch_.take<Bf>(64 * 2 * KV);
    x.up = scratch_.take<Bf>(64 * I);
    x.ff_gate = scratch_.take<Bf>(64 * I);
    x.middle = scratch_.take<Bf>(64 * I);
    x.logits = scratch_.take<Bf>(64 * vocab);
    x.nonfinite = scratch_.take<uint32_t>(64);
    x.a = scratch_.take<uint8_t>(chunk * H / 2);
    x.sa = scratch_.take<uint8_t>(chunk * H / 16);
    x.y = scratch_.take<uint8_t>(chunk * I / 2);
    x.sy = scratch_.take<uint8_t>(chunk * I / 16);
    x.act = scratch_.take<float>(chunk);
    x.po = scratch_.take<float>(64 * Q * 64);
    x.pm = scratch_.take<float>(64 * 32 * 64);
    x.pl = scratch_.take<float>(64 * 32 * 64);
    x.blocks = scratch_.take<uint8_t>(max_rows * 1024);
    input_.reset(pinned<int>(2 * options_.ctx));
    slices_.reset(pinned<int>(4 * chunk));
    for (auto& e : consumed_)
        GLIMMER_CUDA(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    output_.reset(pinned<Bf>(64 * vocab));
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
    ensure(stream_->sync());
}
std::span<const float> Engine::run(int slot, int pos, std::span<const int> ids, RunOptions run) {
    require(slot >= 0 && slot < options_.slots && pos >= 0 && pos < options_.ctx && !ids.empty() &&
                ids.size() <= size_t(options_.ctx - pos),
            "Input exceeds slot context");
    require(std::ranges::all_of(ids, [](int i) { return i >= 0 && i < vocab; }), "Invalid token");
    prepare_vision(slot, pos, ids, run.images);
    struct Release {
        Engine* engine;
        int slot;
        ~Release() { engine->release_prefill(slot); }
    } release{this, slot};
    ensure_kv(slot, pos + int(ids.size()), !pos);
    const int batch = options_.w4a16_prefill || run.w4a16_prefill ? 64 : chunk;
    auto s = stream_->get();
    // One upload for all chunks. At M=1 these stable offsets match the captured graph.
    std::iota(input_.get(), input_.get() + ids.size(), pos);
    std::copy(ids.begin(), ids.end(), input_.get() + ids.size());
    GLIMMER_CUDA(cudaMemcpyAsync(x_.pos, input_.get(), 2 * ids.size_bytes(), cudaMemcpyHostToDevice, s));
    // A one-token decode uses W4A16 in both eager and graph mode.
    // A tagged suffix may consist of just the last uncached prompt row,
    // even when every image has already been consumed.
    const bool decode = ids.size() == 1 && run.images.empty();
    if (decode && options_.graph && !run.eager && !run.taps)
        ensure(graphs_[slot].launch(s));
    else {
        for (int first = 0; first < int(ids.size());) {
            int left = int(ids.size()) - first;
            int rows = std::min(left, batch - (pos + first) % batch);
            auto x = x_;
            x.pos += first;
            x.ids = x.pos + ids.size();
            const int start = std::max(0, int(ids.size()) - window);
            Taps taps{};
            if (run.taps && first + rows > start) {
                taps = *run.taps;
                taps.skip = std::max(0, start - first);
                int offset = std::max(0, first - start) * H;
                if (taps.hidden)
                    taps.hidden += offset * 5;
                if (taps.raw_embed)
                    taps.raw_embed += offset;
            }
            std::vector<VisionOverride> overrides;
            intersect(overrides, slot, pos + first, ids.subspan(first, rows), left);
            forward(s, w_, slots_[slot], x, pos + first, rows, rows == left, run.taps ? &taps : nullptr, nullptr,
                    !decode && prefill_tma(pos + first, left, batch == 64), nullptr, overrides);
            first += rows;
            if (rows < left && run.cancelled) {
                ensure(stream_->sync());
                if (run.cancelled())
                    return {};
            }
        }
    }
    GLIMMER_CUDA(cudaMemcpyAsync(output_.get(), x_.logits, vocab * sizeof(Bf), cudaMemcpyDeviceToHost, s));
    ensure(stream_->sync()); // sole host dependency: the caller samples these logits
    for (int i = 0; i < vocab; ++i)
        logits_[i] = std::bit_cast<float>(uint32_t(std::bit_cast<uint16_t>(output_.get()[i])) << 16);
    return logits_;
}
} // namespace glimmer
