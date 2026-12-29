#include "engine.h"
#include "src/glimmer/json.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <numeric>
#include <cstdio>
#include <thread>

namespace glimmer {
namespace {
using Clock = std::chrono::steady_clock;
constexpr size_t ring_words = size_t(10) * draft_ring * dk;
constexpr size_t snapshot_limit = 4ull << 30;
void sync_result(fp4::Result<void> r) {
    if (!r)
        throw std::runtime_error(r.error().message);
}
} // namespace
Bf* Engine::ring_base(int slot) const {
    return static_cast<Bf*>(rings_.base.get()) + slot * ring_words;
}
void Engine::prepare_rounds() {
    auto s = stream_->get();
    auto& d = d_;
    bool draft = !options_.drafter.empty();
    if (options_.mempool_warm_mib) {
        size_t free = available_memory();
        uint64_t warm = uint64_t(options_.mempool_warm_mib) << 20;
        size_t reserve = (16ull << 30) + (draft ? options_.slots * ring_words * 2 : 0);
        warm = std::min<uint64_t>(warm, free > reserve ? free - reserve : 0);
        if (warm) {
            cudaMemPool_t pool;
            GLIMMER_CUDA(cudaDeviceGetDefaultMemPool(&pool, 0));
            GLIMMER_CUDA(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &warm));
            void* p;
            GLIMMER_CUDA(cudaMallocAsync(&p, warm, s));
            GLIMMER_CUDA(cudaMemsetAsync(p, 0, warm, s));
            GLIMMER_CUDA(cudaFreeAsync(p, s));
            // Persistent KV and prefill staging are outside the transient pool.
            // Touch them explicitly once, before accepting requests.
            GLIMMER_CUDA(cudaMemsetAsync(scratch_.base.get(), 0, scratch_.used, s));
            for (auto& slot : slots_)
                GLIMMER_CUDA(cudaMemsetAsync(slot.kv[0].key, 0, options_.static_kv_bytes() / options_.slots, s));
            std::fprintf(stderr, "mempool_warm_bytes=%lu kv_pretouch_bytes=%zu\n", warm, options_.static_kv_bytes());
        } else
            std::fprintf(stderr, "mempool warm skipped, free=%zu reserve=%zu\n", free, reserve);
    }
    RoundInput* in;
    RoundOutput* out;
    GLIMMER_CUDA(cudaMallocHost(&in, sizeof(*in)));
    meta_.reset(in);
    GLIMMER_CUDA(cudaMallocHost(&out, sizeof(*out)));
    path_.reset(out);
    if (options_.profile)
        for (auto& e : events_)
            GLIMMER_CUDA(cudaEventCreate(&e));
    staging_.allocate((draft ? 512ull : 1ull) << 20);
    d.input = staging_.take<RoundInput>(1);
    d.output = staging_.take<RoundOutput>(1);
    d.trees = staging_.take<SelectTreeOut>(4);
    d.samples = staging_.take<int>(64);
    d.ancestors = staging_.take<uint64_t>(64);
    d.partial = staging_.take<float>(64 * 256);
    d.indices = staging_.take<uint32_t>(64 * 256);
    d.values = staging_.take<float>(64 * 64);
    d.candidates = staging_.take<uint32_t>(64 * 64);
    if (draft) {
        rings_.allocate(ring_words * options_.slots * sizeof(Bf));
        d.taps = staging_.take<Bf>(window * tap_width);
        d.packed = staging_.take<Bf>(window * tap_width);
        d.k = staging_.take<Bf>(window * dk);
        d.v = staging_.take<Bf>(window * dk);
        d.key = staging_.take<Bf>(window * dk);
        d.query = staging_.take<Bf>(64 * Q);
        d.dynamic = staging_.take<Bf>(64 * H / 4);
        d.projected = staging_.take<Bf>(64 * rank);
        d.pred = staging_.take<Bf>(64 * 64 * rank);
        d.succ = staging_.take<Bf>(64 * 64 * rank);
        d.anchors = staging_.take<Bf>(4 * rank);
        d.positions = staging_.take<int>(window);
        d.ids = staging_.take<int>(64);
        auto& screen = d.screen;
        screen.signs = staging_.take<uint16_t>(size_t(vocab) * H / 16);
        screen.scales = staging_.take<uint8_t>(size_t(vocab) * H / 64);
        screen.bits = staging_.take<uint32_t>((vocab + 31) / 32);
        screen.ids = staging_.take<uint32_t>(short_limit);
        screen.count = staging_.take<uint32_t>(1);
        screen.maxima = staging_.take<uint32_t>(64);
        screen.hist = staging_.take<uint32_t>(64 * 256);
        screen.logits = staging_.take<float>(64 * short_limit);
        prepare_screen(s, w_.head, screen, staging_.take<float>(H));
        std::fprintf(stderr, "drafter_bytes=%zu staging=%zu draft_rings=%zu\n", assistant_.used, staging_.used,
                     rings_.capacity);
    }
    sync_result(stream_->sync());
}

void Engine::upload(std::span<const Step> steps, int width, std::span<const int> copy) {
    auto& m = *meta_;
    m = {};
    m.copy_count = int(copy.size());
    std::ranges::copy(copy, m.copy);
    for (size_t j = 0; j < steps.size(); ++j) {
        auto [slot, base, anchor, opts] = steps[j];
        auto& p = m.params[j];
        m.stop_eot[j] = opts.stop_eot;
        p.first_pos = base + 1;
        p.seed = opts.seed;
        p.anchor = anchor;
        p.top_k = opts.top_k;
        p.is_sampled = opts.sampled();
        p.use_tree = 1;
        p.temperature = p.is_sampled ? opts.temperature : 1.f;
        p.top_p = p.is_sampled ? opts.top_p : 1.f;
        p.children = 6;
        int cap = steps.size() == 1 ? 63 : steps.size() == 4 ? 7 : 15;
        p.nodes = std::min(width - 1, cap);
        p.tau = 1.6f;
        p.edge_w = p.noise_w = p.edge_w0 = p.depth_decay = p.chance_scale = 1;
        // Broaden the sampled root and taper noise deeper in the tree.
        // At most 1 + 63 * (8 - 1) entries fit in the 512-entry frontier.
        // Only the selector sees this policy, never the target sampler.
        if (p.nodes == 63 && p.is_sampled) {
            p.children = 8;
            p.tau = 1.35f;
            p.edge_w0 = .8f;
            p.noise_w = .9f;
            p.noise_slope = -.08f;
        }
        p.top_p_slack = .01f;
        p.soft_p = p.nodes > 15 ? 1.f : 0;
        m.lengths[j] = std::min(base, window - 1);
        m.begins[j] = (base - m.lengths[j]) % draft_ring;
        if (!options_.drafter.empty())
            for (int i = 0; i < 5; ++i)
                for (int v = 0; v < 2; ++v)
                    m.rings[i][2 * j + v] =
                        reinterpret_cast<long long>(ring_base(slot) + (2 * i + v) * draft_ring * dk);
    }
    GLIMMER_CUDA(cudaMemcpyAsync(d_.input, &m, sizeof m, cudaMemcpyHostToDevice, stream_->get()));
}
void Engine::download(int rows, bool logprobs) {
    auto s = stream_->get();
    GLIMMER_CUDA(cudaMemcpyAsync(path_.get(), d_.output, sizeof(RoundOutput), cudaMemcpyDeviceToHost, s));
    if (logprobs)
        GLIMMER_CUDA(cudaMemcpyAsync(output_.get(), x_.logits, size_t(rows) * vocab * sizeof(Bf),
                                     cudaMemcpyDeviceToHost, s));
    sync_result(stream_->sync());
}
std::span<const float> Engine::scores(int row) {
    for (int i = 0; i < vocab; ++i)
        logits_[i] =
            std::bit_cast<float>(uint32_t(std::bit_cast<uint16_t>(output_.get()[size_t(row) * vocab + i])) << 16);
    return logits_;
}

void Engine::release_prefill(int slot) noexcept {
    if (slot >= 0 && slot < options_.slots && features_[slot]) {
        feature_bytes_ -= features_[slot]->data.capacity;
        features_[slot].reset();
    }
    release_packing(slot);
}

void Engine::release_packing(int slot) noexcept {
    if (packing_.ptr && packing_.slot == slot) {
        cudaFreeAsync(packing_.ptr, stream_->get());
        packing_ = {};
    }
}

void Engine::stage_blocks(Workspace& x, int slot, int pos, int m, int remaining) {
    // A single stream owns this staging area. A discontinuity discards
    // the old version. Other slots can keep using full repacks in x.blocks.
    auto& p = packing_;
    if (p.slot == slot && (p.next != pos || p.end != pos + remaining))
        release_packing(slot);
    if (options_.w4a16_prefill || (p.ptr && p.slot != slot))
        return;
    int blocks = (pos + remaining + 31) / 32;
    if (!p.ptr && remaining > chunk && remaining > m) {
        size_t bytes = size_t(blocks) * 32 * 1024 * 13;
        if (available_memory(false) <= bytes + (16ull << 30))
            return;
        // The full repack in x.blocks is always available if the pool
        // cannot supply this optional acceleration buffer.
        auto status = cudaMallocAsync(&p.ptr, bytes, stream_->get());
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            p = {};
            return;
        }
        GLIMMER_CUDA(status);
        p.slot = slot;
        p.end = pos + remaining;
    }
    if (p.ptr) {
        x.packed_kv = p.ptr;
        x.packed_stride = blocks;
        x.packed_skip = p.next / 32;
        p.next = pos + m;
    }
}

int Engine::prefill(const Step& step, std::span<const int> ids, int remaining, bool retain_context,
                    const std::function<bool()>& cancelled, bool sample_first) {
    int pos = step.position, m = int(ids.size());
    require(m > 0 && m <= chunk && remaining >= m && pos >= 0 && pos <= options_.ctx - remaining,
            "Invalid prefill slice");
    auto& slot = slots_.at(step.slot);
    ensure_kv(step.slot, pos + remaining, !pos);
    auto s = stream_->get();
    auto x = x_;
    x.ids = x.pos + m;
    // Keep at most two slices in flight. An event protects each pinned
    // input buffer and bounds work queued after cancellation. All device
    // buffers, including the persistent packed cache, are stream ordered.
    const bool pipeline = remaining > m && bool(cancelled);
    unsigned index = slice_ % 2;
    int* input = input_.get();
    if (pipeline) {
        for (;;) {
            auto status = cudaEventQuery(consumed_[index]);
            if (status != cudaErrorNotReady) {
                GLIMMER_CUDA(status);
                break;
            }
            if (cancelled()) {
                release_prefill(step.slot);
                return -1;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        input = slices_.get() + index * 2 * chunk;
        ++slice_;
    }
    std::vector<VisionOverride> overrides;
    intersect(overrides, step.slot, pos, ids, remaining);
    stage_blocks(x, step.slot, pos, m, remaining);
    std::iota(input, input + m, pos);
    std::copy(ids.begin(), ids.end(), input + m);
    GLIMMER_CUDA(cudaMemcpyAsync(x.pos, input, ids.size_bytes() * 2, cudaMemcpyHostToDevice, s));
    int skip = std::clamp(remaining - window, 0, m);
    Taps taps{nullptr, d_.taps, skip};
    bool capture = retain_context && d_.taps && skip < m;
    forward(s, w_, slot, x, pos, m, m == remaining && sample_first, capture ? &taps : nullptr, nullptr,
            prefill_tma(pos, remaining, options_.w4a16_prefill), nullptr, overrides);
    if (capture)
        absorb(s, a_, w_.freq, x, d_, ring_base(step.slot), pos + skip, m - skip);
    if (m == remaining)
        release_prefill(step.slot);
    if (m != remaining || !sample_first) {
        if (pipeline)
            GLIMMER_CUDA(cudaEventRecord(consumed_[index], s));
        else
            sync_result(stream_->sync());
        return -1;
    }
    Step last = step;
    last.position += m - 1;
    upload({&last, 1}, 1);
    x.pos += m - 1;
    draw_first(s, x, d_, step.sampling.wide());
    download(1, step.sampling.logprobs);
    if (path_->path[0].n != 1)
        throw std::runtime_error("Non-finite prompt logits");
    return path_->path[0].token[0];
}

std::array<int, 4> Engine::prefill_group(std::span<const PromptSlice> slices) {
    require(slices.size() > 1 && slices.size() <= 4, "Invalid prompt batch");
    auto s = stream_->get();
    PromptGroup group{};
    std::array<Step, 4> last{};
    bool tma = false, wide = false, lp = false, capture = false;
    int rows = 0;
    for (auto& part : slices) {
        const Step& step = part.step;
        int n = int(part.ids.size()), pos = step.position;
        bool large = prefill_tma(pos, n, options_.w4a16_prefill);
        require(n > 0 && pos >= 0 && pos + n <= options_.ctx && (!rows || large == tma),
                "Incompatible prompt batch");
        tma = large;
        rows += n;
        require(rows <= std::min(options_.ctx, tma ? window : 64), "Prompt batch too large");
        int j = group.count++;
        group.slots[j] = &slots_.at(step.slot);
        group.positions[j] = pos;
        group.sizes[j] = n;
        last[j] = step;
        last[j].position += n - 1;
        ensure_kv(step.slot, pos + n, pos == 0);
        wide |= step.sampling.wide();
        lp |= step.sampling.logprobs;
        capture |= part.retain && d_.taps;
    }
    int first = 0;
    std::vector<VisionOverride> overrides;
    for (auto& part : slices) {
        intersect(overrides, part.step.slot, part.step.position, part.ids, int(part.ids.size()), first);
        int n = int(part.ids.size());
        std::iota(input_.get() + first, input_.get() + first + n, part.step.position);
        std::copy(part.ids.begin(), part.ids.end(), input_.get() + rows + first);
        first += n;
    }
    auto x = x_;
    x.ids = x.pos + rows;
    GLIMMER_CUDA(cudaMemcpyAsync(x.pos, input_.get(), rows * 2 * sizeof(int), cudaMemcpyHostToDevice, s));
    Taps taps{nullptr, d_.taps};
    forward(s, w_, *group.slots[0], x, 0, rows, true, capture ? &taps : nullptr, nullptr, tma, &group, overrides);
    first = 0;
    for (auto& part : slices) {
        int n = int(part.ids.size());
        if (part.retain && d_.taps) {
            auto d = d_;
            d.taps += first * tap_width;
            absorb(s, a_, w_.freq, x, d, ring_base(part.step.slot), part.step.position, n);
        }
        release_prefill(part.step.slot);
        first += n;
    }
    upload(std::span(last).first(slices.size()), 1);
    draw_first(s, x, d_, wide, group.count);
    download(group.count, lp);
    std::array<int, 4> result{};
    for (int j = 0; j < group.count; ++j) {
        if (path_->path[j].n != 1)
            throw std::runtime_error("Non-finite prompt logits");
        result[j] = path_->path[j].token[0];
    }
    return result;
}

Round Engine::round(std::span<const Step> steps, std::span<const int> copy) {
    auto start = Clock::now();
    int count = int(steps.size());
    require(count >= 1 && count <= 4, "Invalid decode batch");
    int width = count == 1 ? 64 : count <= 3 ? 16 : 8;
    bool lp = false, wide = false;
    int room = options_.ctx;
    for (auto& step : steps) {
        lp |= step.sampling.logprobs;
        wide |= step.sampling.wide();
        room = std::min(room, options_.ctx - step.position);
        require(step.position >= 0 && room > 0 && step.anchor >= 0 && step.anchor < vocab, "Invalid decode row");
    }
    // A copy graph verifies one linear chain. Pad the shape only. The
    // target never samples beyond the last real proposal plus its bonus.
    if (!copy.empty()) {
        require(count == 1 && !options_.drafter.empty() && copy.size() <= 63 && room >= 16 &&
                    std::ranges::all_of(copy, [](int id) { return id >= 0 && id < vocab; }),
                "Invalid copy proposal");
        width = copy.size() < 16 ? 16 : copy.size() < 32 ? 32 : 64;
    }
    if (room < width)
        width = room >= 32 ? 32 : room >= 16 ? 16 : 1;
    if (options_.drafter.empty())
        width = 1;
    auto s = stream_->get();
    require(copy.empty() || copy.size() < size_t(width), "Copy chain exceeds context");
    Batch b{count, width, (options_.ctx + page - 1) / page, {}, width > 1, wide, !copy.empty(),
            options_.profile ? events_.data() : nullptr};
    uint64_t key = width * 2 + wide + (b.copy ? 256 : 0);
    for (int i = 0; i < count; ++i) {
        key = key * 128 + steps[i].slot + 1;
        b.slots[i] = &slots_.at(steps[i].slot);
        release_prefill(steps[i].slot);
        ensure_kv(steps[i].slot, std::min(options_.ctx, steps[i].position + width + 64));
    }
    auto x = x_;
    x.ids = x.pos + 64;
    auto launch = [&] { speculate(s, w_, a_, x, d_, b); };
    size_t nodes = 0;
    if (options_.graph) {
        auto it = std::find_if(replay_.begin(), replay_.end(), [&](auto& r) { return r.key == key; });
        if (it == replay_.end()) {
            auto graph = fp4::gpu::Graph::capture(s, [&]() -> fp4::Result<void> {
                try {
                    launch();
                } catch (const std::exception& e) {
                    return fp4::fail("DFlash graph capture: {}", e.what());
                }
                return {};
            });
            if (!graph)
                throw std::runtime_error(graph.error().message);
            if (replay_.size() == 128)
                replay_.pop_back();
            replay_.push_front({key, std::move(*graph)});
            std::fprintf(stderr, "round_graph streams=%d width=%d nodes=%zu cached=%zu\n", count, width,
                         replay_.front().graph.nodes(), replay_.size());
        } else
            replay_.splice(replay_.begin(), replay_, it);
        upload(steps, width, copy);
        auto& graph = replay_.front().graph;
        nodes = graph.nodes();
        sync_result(graph.launch(s));
    } else {
        upload(steps, width, copy);
        launch();
    }
    download(count * width, lp);
    for (int i = 0; i < count; ++i)
        if (!path_->path[i].n)
            throw std::runtime_error("Invalid draft or target logits");
    if (options_.profile && b.draft)
        profile(count, width, std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    return {*path_, width, nodes};
}

void Engine::profile(int count, int width, double wall) {
    auto ms = [&](int a, int b) {
        float t;
        GLIMMER_CUDA(cudaEventElapsedTime(&t, events_[a], events_[b]));
        return t;
    };
    float attn = 0;
    for (int i = 0; i < layers; ++i)
        attn += ms(7 + 2 * i, 8 + 2 * i);
    int n = 0;
    for (int i = 0; i < count; ++i)
        n += path_->path[i].n;
    std::fprintf(stderr,
                 "{\"streams\":%d,\"width\":%d,\"draft_ms\":%.5f,\"select_ms\":%.5f,\"verify_ms\":%.5f,\"attn_"
                 "ms\":%.5f,\"head_ms\":%.5f,\"sample_ms\":%.5f,\"compact_ms\":%.5f,\"append_ms\":%.5f,\"host_"
                 "ms\":%.5f,\"wall_ms\":%.5f,\"tokens\":%d}\n",
                 count, width, ms(0, 1), ms(1, 2), ms(2, 3), attn, ms(7 + 2 * layers, 3), ms(3, 4), ms(4, 5),
                 ms(5, 6), wall - ms(0, 6), wall, n);
}
} // namespace glimmer

namespace glimmer {
// A snapshot contains only the populated full planes and the live suffix of
// each circular plane. No page-table pointers survive a slot move.
void Engine::transfer(int slot, Snapshot& snap, bool restore) {
    auto s = stream_->get();
    auto& kv = slots_.at(slot).kv;
    int end = snap.end, keep = std::min(end, window);
    size_t row_bytes = kv[0].stride() * sizeof(Bf);
    size_t size = 26ull * end * row_bytes + 78ull * keep * row_bytes;
    if (d_.taps)
        size += 10ull * keep * dk * sizeof(Bf);
    if (!restore) {
        if (size > snapshot_limit)
            return;
        void* data;
        GLIMMER_CUDA(cudaMallocAsync(&data, size, s));
        snap.data = std::shared_ptr<void>(data, [stream = stream_](void* p) {
            cudaFreeAsync(p, stream->get());
        });
        snap.bytes = size;
    }
    auto ptr = static_cast<char*>(snap.data.get());
    auto copy = [&](Bf* base, int capacity, int planes, int rows, size_t stride) {
        size_t packed = size_t(rows) * stride, pitch = size_t(capacity) * stride;
        int start = (end - rows) % capacity;
        for (int r = 0; r < rows;) {
            int n = std::min(capacity - start, rows - r);
            auto src = reinterpret_cast<char*>(base) + start * stride;
            auto dst = ptr + r * stride;
            // cudaMemcpy2DAsync validates the whole pitched allocation,
            // including holes between VMM planes. Copy only mapped spans.
            if (options_.kv_on_demand && planes == 26) {
                for (int plane = 0; plane < planes; ++plane) {
                    auto from = src + size_t(plane) * pitch;
                    auto to = dst + size_t(plane) * packed;
                    GLIMMER_CUDA(cudaMemcpyAsync(restore ? from : to, restore ? to : from,
                                                 n * stride, cudaMemcpyDeviceToDevice, s));
                }
            } else {
                GLIMMER_CUDA(cudaMemcpy2DAsync(restore ? src : dst, restore ? pitch : packed, restore ? dst : src,
                                               restore ? packed : pitch, n * stride, planes, cudaMemcpyDeviceToDevice,
                                               s));
            }
            r += n;
            start = 0;
        }
        ptr += packed * planes;
    };
    copy(kv[3].key, (options_.ctx + page - 1) / page * page, 26, end, row_bytes);
    copy(kv[0].key, ring * page, 78, keep, row_bytes);
    if (d_.taps)
        copy(ring_base(slot), draft_ring, 10, keep, dk * sizeof(Bf));
}
Snapshot Engine::snapshot(int slot, int end) {
    require(end >= 0 && end <= options_.ctx, "Invalid snapshot size");
    require(!options_.kv_on_demand || end <= backing_.at(slot).end, "Snapshot exceeds mapped KV");
    Snapshot snap{.end = end};
    if (end > 0)
        transfer(slot, snap, false);
    return snap;
}
void Engine::restore(int slot, Snapshot snap) {
    if (!snap.data)
        throw std::runtime_error("Missing Glimmer snapshot");
    require(snap.end > 0 && snap.end <= options_.ctx, "Invalid snapshot size");
    release_prefill(slot);
    ensure_kv(slot, snap.end, true);
    transfer(slot, snap, true);
}
} // namespace glimmer
