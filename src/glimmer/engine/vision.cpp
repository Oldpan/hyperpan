#include "engine.h"
#include "src/glimmer/json.h"
#include <algorithm>

namespace glimmer {
std::span<const VisionOverride> Engine::vision_rows(int slot) const {
    const auto& state = features_.at(slot);
    if (!state)
        return {};
    return state->spans;
}

void Engine::prepare_vision(int slot, int from_pos, std::span<const int> suffix, std::span<const VisionSpan> images) {
    require(slot >= 0 && slot < options_.slots, "Invalid vision slot");
    release_prefill(slot);
    if (images.empty())
        return;
    require(tower_ && from_pos >= 0 && from_pos < options_.ctx && !suffix.empty() &&
                suffix.size() <= size_t(options_.ctx - from_pos), "Vision disabled or invalid prompt");
    int end = from_pos + int(suffix.size()), last = 0, total = 0, active = 0, covered = 0;
    auto is_patch = [&](int id) { return id == tower_->cfg.image_id; };
    for (const auto& span : images) {
        require(span.pos >= last && span.count > 0 && span.count <= tower_->cfg.image_limit &&
                    span.pos <= end - span.count, "Invalid or overlapping image span");
        last = span.pos + span.count;
        total += span.count;
        require(total <= vision::max_total, "Too many visual tokens");
        if (last <= from_pos)
            continue;
        auto begin = std::max(span.pos, from_pos);
        require(std::ranges::all_of(suffix.subspan(begin - from_pos, last - begin), is_patch),
                "Image span must cover patch tokens");
        require(span.image ? span.projected.empty() && span.image->grid.tokens() == span.count
                           : span.projected.size() == size_t(span.count) * H, "Invalid image features");
        active += span.count;
        covered += last - begin;
    }
    require(std::ranges::count_if(suffix, is_patch) == covered, "Unbound image token");
    if (!active)
        return;
    const size_t bytes = size_t(active) * H * sizeof(Bf);
    require(available_memory(false) > bytes + (13ull << 30), "Insufficient memory for vision");
    auto state = std::make_unique<Features>();
    state->next = from_pos;
    state->end = end;
    state->data.allocate_async(bytes, stream_->get());
    for (const auto& span : images) {
        if (span.pos + span.count <= from_pos)
            continue;
        size_t count = size_t(span.count) * H;
        Bf* ptr = state->data.take<Bf>(count);
        if (span.image)
            tower_->encode(stream_->get(), *span.image, ptr);
        else
            GLIMMER_CUDA(cudaMemcpyAsync(ptr, span.projected.data(), count * sizeof(Bf),
                                         cudaMemcpyHostToDevice, stream_->get()));
        state->spans.push_back({span.pos, span.count, ptr});
    }
    feature_bytes_ += bytes;
    features_[slot] = std::move(state);
}

void Engine::intersect(std::vector<VisionOverride>& out, int slot, int pos, std::span<const int> ids,
                       int remaining, int dst) {
    auto& state = features_.at(slot);
    if (!state)
        return;
    if (state->next != pos || state->end != pos + remaining) {
        release_prefill(slot);
        throw std::invalid_argument("Discontinuous image prefill");
    }
    state->next += int(ids.size());
    for (auto [at, count, src] : state->spans) {
        int begin = std::max(pos, at), end = std::min(state->next, at + count);
        if (begin >= end)
            continue;
        for (int i = begin; i < end; ++i)
            if (ids[i - pos] != tower_->cfg.image_id) {
                release_prefill(slot);
                throw std::invalid_argument("Image tokens changed after preparation");
            }
        out.push_back({dst + begin - pos, end - begin, src + size_t(begin - at) * H});
    }
}
} // namespace glimmer
