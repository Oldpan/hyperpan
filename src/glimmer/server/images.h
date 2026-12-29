#pragma once
#include "src/glimmer/engine/engine.h"
#include "src/glimmer/json.h"
#include <algorithm>

namespace glimmer {
struct VisionLimits {
    int images = 50, tokens = vision::max_total;
    size_t bytes = vision::max_bytes;
};

// Positions point at the first patch. A cache hit of length pos already
// includes the image opener, so unequal identities cut at pos - 1.
struct ImageTag {
    int pos, count, gh, gw, pool;
    string sha256;
    uint32_t processor_ver;
    bool operator==(const ImageTag&) const = default;
};
inline int image_prefix(int count, std::span<const ImageTag> a, std::span<const ImageTag> b) {
    while (!a.empty() && !b.empty()) {
        int pos = std::min(a.front().pos, b.front().pos);
        if (pos > count)
            return count;
        if (a.front() != b.front())
            return pos - 1;
        a = a.subspan(1);
        b = b.subspan(1);
    }
    if (!a.empty())
        return std::min(count, a.front().pos - 1);
    if (!b.empty())
        return std::min(count, b.front().pos - 1);
    return count;
}

// Only the submitting HTTP request owns pixels. The scheduler borrows
// spans until its last prefill slice. Saved prefixes contain tags alone.
struct ImageInputs {
    std::vector<vision::Image> decoded;
    std::vector<VisionSpan> spans;
    std::vector<ImageTag> tags;

    void expand(std::vector<int>& prompt, std::span<const string_view> urls, VisionLimits limits,
                int image_limit, int ctx) {
        require(urls.size() <= size_t(limits.images), "Too many images");
        require(size_t(std::ranges::count(prompt, vision::patch_id)) == urls.size(),
                "Image placeholder count mismatch");
        if (urls.empty())
            return;
        require(image_limit > 0, "Vision is disabled");
        int budget = vision::image_budget(urls.size(), limits.tokens, image_limit);
        size_t remaining = vision::request_bytes, size = prompt.size();
        decoded.reserve(urls.size());
        for (auto url : urls) {
            auto& image = decoded.emplace_back(vision::data_url(url, budget, std::min(limits.bytes, remaining)));
            remaining -= image.encoded_bytes;
            size += image.grid.tokens() + 1;
            require(size < size_t(ctx), "Image prompt exceeds context");
        }
        std::vector<int> ids;
        ids.reserve(size);
        for (int id : prompt) {
            if (id != vision::patch_id) {
                ids.push_back(id);
                continue;
            }
            auto& image = decoded[spans.size()];
            auto g = image.grid;
            ids.push_back(vision::image_start);
            int pos = int(ids.size()), count = g.tokens();
            tags.push_back({pos, count, g.gh, g.gw, g.pool, image.sha256, vision::processor_ver});
            spans.push_back({pos, count, &image});
            ids.insert(ids.end(), count, vision::patch_id);
            ids.push_back(vision::image_end);
        }
        prompt.swap(ids);
    }
};
} // namespace glimmer
