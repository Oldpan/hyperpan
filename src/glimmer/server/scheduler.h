#pragma once
#include "copy.h"
#include "images.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <list>
#include <mutex>
#include <optional>
#include <thread>

namespace glimmer {
// The activation precision of a prompt row is a property of its original
// chunk, even if an earlier prefix allows us to skip most of the chunk.
inline int tma_end(int n, bool w4) {
    if (w4)
        return 0;
    return n % chunk <= 64 ? n - n % chunk : n;
}
struct Prefix {
    std::vector<int> tokens;
    string salt;
    uint64_t last = 0;
    int high_water_mark = 0, tma = 0, draft_first = 0, ring_first = 0;
    bool primed = false;
    std::vector<ImageTag> images;
    int match(std::span<const int> ids, string_view key, int next_tma,
              std::span<const ImageTag> tags = {}) const {
        if (salt != key || ids.empty())
            return 0;
        auto [a, b] = std::ranges::mismatch(ids.first(ids.size() - 1), tokens);
        int count = image_prefix(int(a - ids.begin()), images, tags);
        if (next_tma != tma)
            count = std::min({count, tma, next_tma});
        // A compact snapshot starts at its oldest retained SWA key.
        // Subsequent in-place hits inherit that limit after restoration.
        if (ring_first > std::max(0, count + 1 - window))
            return 0;
        if (high_water_mark > count + page * ring - window || draft_first > std::max(0, int(ids.size()) - window))
            return 0;
        return count;
    }
};
struct Counters {
    std::atomic<uint64_t> drafts_offered{}, drafts_accepted{}, draft_len{}, rounds{}, graph_launches{},
        cache_reused{};
    std::atomic<bool> active{};
    void reset() {
        drafts_offered = 0;
        drafts_accepted = 0;
        draft_len = 0;
        rounds = 0;
        graph_launches = 0;
        cache_reused = 0;
    }
    void record(int offered, int accepted, bool graph) {
        drafts_offered += offered;
        drafts_accepted += accepted;
        draft_len = offered;
        ++rounds;
        if (graph)
            ++graph_launches;
    }
};
struct RequestState {
    std::vector<int> prompt;
    string salt;
    bool cache;
    Sampler& sampler;
    std::function<bool()> cancelled;
    std::function<bool(Draw)> emit;
    bool retain_context = true;
    std::promise<void> completed;
    int matched = 0, prompt_n = 0, watermark = 0, first = 0, ring_first = 0;
    Step step{};
    uint64_t serial = 0;
    int tma = 0;
    bool stop_eot = true;
    std::unique_ptr<CopyState> copy;
    bool watched = false;
    std::vector<ImageTag> images;
    std::span<const VisionSpan> spans; // borrowed from the submitting HTTP request
    bool prepared = false;
    std::function<void()> release_images;
};

template <class Backend> class Scheduler {
    using Job = RequestState;
    struct Saved {
        Prefix prefix;
        Snapshot snapshot;
    };
    Backend& engine;
    Options options;
    std::vector<Prefix> slots;
    std::unique_ptr<fp4::engine::CopyCorpus> corpus;
    std::list<Saved> snapshots;
    size_t saved_bytes = 0;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<Job*> waiting;
    std::vector<Job*> running;
    size_t turn = 0, decode_cursor = 0, background_turn = 0, background_cursor = 0;
    std::jthread worker;
    struct Ahead {
        std::vector<int> ids;
        string salt;
        uint64_t epoch;
    };
    std::optional<Ahead> ahead;
    std::atomic<uint64_t> epoch{};
    void prime(Ahead task, std::stop_token stop) {
        int slot = 0, match = 0;
        int n = int(task.ids.size()), tma = tma_end(n, options.w4a16_prefill);
        auto cancelled = [&] { return stop.stop_requested() || epoch.load() != task.epoch; };
        if (cancelled()) {
            ++ahead_cancelled;
            return;
        }
        for (int i = 0; i < options.slots; ++i) {
            int common = slots[i].match(task.ids, task.salt, tma);
            if (common > match || (common == match && slots[i].last < slots[slot].last)) {
                slot = i;
                match = common;
            }
        }
        if (match == n - 1)
            return;
        auto& prefix = slots[slot];
        int water = match ? prefix.high_water_mark : 0;
        int first = match ? prefix.draft_first : 0;
        int ring_start = match ? prefix.ring_first : 0;
        prefix.tokens.clear();
        ++ahead_started;
        try {
            // Only one small slice is ever outstanding. An arriving
            // foreground request cancels before the next submission.
            Step step{slot, match, -1, {0, 0, 1, 1, false}};
            while (step.position < n && !cancelled()) {
                int left = n - step.position;
                int rows = std::min({left, chunk - step.position % chunk, options.w4a16_prefill ? 64 : 128});
                engine.prefill(step, std::span(task.ids).subspan(step.position, rows), left, true, {}, false);
                step.position += rows;
                ahead_tokens += rows;
            }
            engine.release_prefill(slot);
            if (cancelled()) {
                ++ahead_cancelled;
                return;
            }
            prefix = {std::move(task.ids),
                      std::move(task.salt),
                      requests.load(),
                      std::max(water, n),
                      tma,
                      std::max(first, n - window),
                      ring_start,
                      true};
            ++ahead_completed;
        } catch (...) {
            engine.release_prefill(slot);
            ++ahead_errors;
        }
    }

    void admit(Job& job) {
        int slot = -1, match = 0;
        int tma = tma_end(job.prompt_n, options.w4a16_prefill);
        for (int i = 0; i < options.slots; ++i) {
            if (stats[i].active)
                continue;
            int n = job.cache ? slots[i].match(job.prompt, job.salt, tma, job.images) : 0;
            if (slot < 0 || n > match || (n == match && slots[i].last < slots[slot].last)) {
                slot = i;
                match = n;
            }
        }
        auto& p = slots.at(slot);
        auto chosen = snapshots.end();
        if (job.cache)
            for (auto it = snapshots.begin(); it != snapshots.end(); ++it) {
                int n = it->prefix.match(job.prompt, job.salt, tma, job.images);
                if (n > match) {
                    match = n;
                    chosen = it;
                }
            }
        if (chosen != snapshots.end()) {
            p.tokens.clear();
            engine.restore(slot, chosen->snapshot);
            p = chosen->prefix;
            snapshots.splice(snapshots.begin(), snapshots, chosen);
            ++restores;
        }
        job.step = {slot, match, -1, job.sampler.options()};
        job.step.sampling.stop_eot = job.stop_eot;
        job.tma = std::min(match, p.tma);
        if (match && p.primed && size_t(match) == p.tokens.size())
            ++ahead_hits;
        job.matched = match;
        job.watermark = match ? p.high_water_mark : 0;
        job.first = match ? p.draft_first : 0;
        job.ring_first = match ? p.ring_first : 0;
        p.tokens.clear();
        auto& c = stats[slot];
        c.reset();
        c.active = true;
        c.cache_reused = match;
        total.cache_reused += match;
    }
    void save(Job& job) {
        if (!job.cache || job.prompt_n < 2 || job.matched == job.prompt_n - 1)
            return;
        int end = job.prompt_n - 1;
        auto snap = engine.snapshot(job.step.slot, end);
        if (!snap.data)
            return;
        while (!snapshots.empty() &&
               (saved_bytes + snap.bytes > (4ull << 30) || snapshots.size() >= size_t(options.slots))) {
            saved_bytes -= snapshots.back().snapshot.bytes;
            snapshots.pop_back();
        }
        Prefix p{{job.prompt.begin(), job.prompt.begin() + end}, job.salt, job.serial, end, job.tma, job.first,
                 std::max(job.ring_first, end - window), false, job.images};
        saved_bytes += snap.bytes;
        snapshots.push_front({std::move(p), std::move(snap)});
        ++saves;
    }
    void finish(Job*& j, std::exception_ptr failure = {}) {
        int slot = j->step.slot;
        if (j->cache && !failure && !j->cancelled()) {
            if (j->copy)
                j->copy->publish(corpus.get(), copy_stats);
            slots[slot] = {std::move(j->prompt), std::move(j->salt), j->serial, j->watermark, j->tma, j->first,
                           j->ring_first, false, std::move(j->images)};
        }
        engine.release_prefill(slot);
        stats[slot].active = false;
        auto* job = std::exchange(j, nullptr);
        if (failure)
            job->completed.set_exception(failure);
        else
            job->completed.set_value();
    }
    bool emit(Job& j, int token, int row) {
        if (j.cancelled())
            return true;
        auto draw = j.sampler.logprobs ? j.sampler.next(engine.scores(row), token) : Draw{token, 0, {}};
        if (j.copy)
            j.copy->push(token);
        ++generated;
        return j.emit(std::move(draw));
    }
    void complete_prompt(Job*& j, int n, int left, int token, int row) {
        auto& s = j->step;
        if (j->cancelled()) {
            finish(j);
            return;
        }
        if (prefill_tma(s.position, left, options.w4a16_prefill))
            j->tma = s.position + n;
        prefilled += n;
        s.position += n;
        j->watermark = std::max(j->watermark, s.position);
        if (left != n)
            return;
        if (j->release_images) {
            j->spans = {};
            j->release_images();
        }
        s.anchor = token;
        if (!options.drafter.empty())
            j->first = std::max(j->first, j->prompt_n - window);
        save(*j);
        if (emit(*j, token, row))
            finish(j);
    }

    // Admission and cross-slot sharing can both restore a snapshot.
    // Delay encoding until the exact first slice (including grouped tails).
    void prepare_images(Job& job) {
        if (job.spans.empty() || job.prepared)
            return;
        if constexpr (requires { engine.vision_rows(0); }) {
            int slot = job.step.slot, pos = job.step.position;
            engine.prepare_vision(slot, pos, std::span(job.prompt).subspan(pos), job.spans);
            auto live = engine.vision_rows(slot);
            vision_encoded += live.size();
            vision_cached += job.spans.size() - live.size();
            for (const auto& span : live)
                vision_tokens += span.count;
            job.prepared = true;
        } else
            throw std::invalid_argument("Backend does not support images");
    }
    void short_prompts() {
        if constexpr (requires { engine.prefill_group(std::span<const PromptSlice>{}); }) {
            for (bool tma : {true, false}) {
                std::array<PromptSlice, 4> slices{};
                std::array<Job**, 4> owners{};
                int count = 0, rows = 0;
                int limit = std::min(options.ctx, tma ? window : 64);
                for (auto& j : running) {
                    if (count == 4)
                        break;
                    if (!j || j->step.anchor >= 0 || j->cancelled())
                        continue;
                    int pos = j->step.position, left = j->prompt_n - pos;
                    if (prefill_tma(pos, left, options.w4a16_prefill) != tma || left > chunk - pos % chunk ||
                        left > limit - rows)
                        continue;
                    slices[count] = {j->step, std::span(j->prompt).subspan(pos), j->retain_context};
                    owners[count++] = &j;
                    rows += left;
                }
                if (count < 2)
                    continue;
                try {
                    for (int i = 0; i < count; ++i)
                        prepare_images(**owners[i]);
                    auto ids = engine.prefill_group(std::span(slices).first(count));
                    ++prefill_batches;
                    batched_prompts += count;
                    for (int i = 0; i < count; ++i) {
                        int n = int(slices[i].ids.size());
                        try {
                            complete_prompt(*owners[i], n, n, ids[i], i);
                        } catch (...) {
                            finish(*owners[i], std::current_exception());
                        }
                    }
                } catch (...) {
                    auto err = std::current_exception();
                    for (int i = 0; i < count; ++i)
                        if (*owners[i])
                            finish(*owners[i], err);
                }
            }
        }
    }

    // Split the last chunk at a complete attention tile when a burst
    // shares a long system prompt. Keep one row for each request's own
    // head. The source must have captured every tap its peers need.
    int shared_end(const Job& source) const {
        int pos = source.step.position, last = source.prompt_n - 1;
        if (!source.cache || running.size() < 2 || options.w4a16_prefill || last - pos < 512)
            return 0;
        int end = 0;
        for (auto other : running) {
            if (!other || other == &source || !other->cache || other->salt != source.salt ||
                other->step.anchor >= 0 || other->prompt_n < source.prompt_n || other->cancelled())
                continue;
            int common =
                int(std::mismatch(source.prompt.begin(), source.prompt.begin() + last, other->prompt.begin())
                        .first -
                    source.prompt.begin());
            common = image_prefix(common, source.images, other->images) / 32 * 32;
            if (common - pos >= 512 && common > other->step.position)
                end = end ? std::min(end, common) : common;
        }
        return end;
    }

    void share_chunk(Job& source) {
        int end = source.step.position;
        if (!source.cache || source.tma != end || running.size() < 2)
            return;
        // At most the last window of source taps has been projected.
        // A peer whose last window starts earlier needs its own prefill.
        int needed = std::min(window, source.prompt_n - end);
        Snapshot snapshot;
        for (auto& other : running) {
            if (!other || other == &source || !other->cache || other->salt != source.salt ||
                other->step.position >= end || other->prompt_n - end < needed || other->cancelled() ||
                tma_end(other->prompt_n, options.w4a16_prefill) < end ||
                !std::equal(source.prompt.begin(), source.prompt.begin() + end, other->prompt.begin()) ||
                image_prefix(end, source.images, other->images) != end)
                continue;
            if (!snapshot.data)
                snapshot = engine.snapshot(source.step.slot, end);
            if (!snapshot.data)
                break;
            engine.restore(other->step.slot, snapshot);
            other->prepared = false;
            int hits = end - other->step.position;
            other->step.position = other->watermark = other->tma = end;
            other->ring_first = std::max(0, end - window);
            other->matched += hits;
            stats[other->step.slot].cache_reused += hits;
            total.cache_reused += hits;
            shared_tokens += hits;
        }
    }

    void prefill(Job*& j, bool watched) {
        auto& s = j->step;
        int left = j->prompt_n - s.position;
        int limit = options.w4a16_prefill ? 64 : chunk;
        int n = std::min(left, limit - s.position % limit);
        int common = !watched && left == n ? shared_end(*j) : 0;
        if (common)
            n = common - s.position;
        if (watched && n > 256)
            n = 256 - s.position % 32;
        prepare_images(*j);
        auto ids = std::span(j->prompt).subspan(s.position, n);
        int token = running.size() == 1 && left > n ? engine.prefill(s, ids, left, j->retain_context, j->cancelled)
                                                    : engine.prefill(s, ids, left, j->retain_context);
        complete_prompt(j, n, left, token, 0);
        if (j && left > n && (common || s.position % chunk == 0)) {
            share_chunk(*j);
            if (common) {
                short_prompts();
                if (running.size() > 4)
                    short_prompts();
            }
        }
    }
    void verify_copy(Job*& j, std::span<const int> proposal) {
        int offered = 0, accepted = 0, emitted = 0;
        auto& step = j->step;
        bool done = false;
        // A matching bonus at position 64 becomes the second pass's
        // anchor. It is sampled once and its KV is written on that pass.
        for (int pass = 0; pass < 2 && int(proposal.size()) - emitted >= 5; ++pass) {
            int room = options.ctx - step.position;
            if (room < 16 || j->cancelled())
                break;
            int width = room >= 64 ? 64 : room >= 32 ? 32 : 16;
            int count = std::min(width - 1, int(proposal.size()) - emitted);
            if (pass)
                ++copy_stats.second_pass;
            auto result = engine.round({&step, 1}, proposal.subspan(emitted, count));
            const auto& path = result.output.path[0];
            j->watermark = std::max(j->watermark, step.position + result.width);
            int n = std::min(result.width, int(proposal.size()) - emitted);
            int kept = 0;
            for (int i = 0; i < path.n && !done; ++i) {
                j->prompt.push_back(step.anchor);
                ++step.position;
                step.anchor = path.token[i];
                if (emitted < int(proposal.size()) && proposal[emitted] == step.anchor)
                    ++kept;
                ++emitted;
                done = emit(*j, step.anchor, path.row[i]);
            }
            stats[step.slot].record(n, kept, result.graph_nodes != 0);
            total.record(n, kept, result.graph_nodes != 0);
            offered += n;
            accepted += kept;
            if (done || kept != result.width || result.width != 64)
                break;
        }
        j->copy->observe(copy_stats, offered, accepted, emitted);
        if (done)
            finish(j);
    }
    void decode() {
        std::array<Step, 4> steps;
        Job** owners[4];
        int count = 0;
        // Admission and verification have different capacities. Give
        // newly prefetched agents a first token while a wave is decoding.
        size_t visited = 0;
        for (; visited < running.size() && count < 4; ++visited) {
            auto& j = running[(decode_cursor + visited) % running.size()];
            if (j && j->step.anchor >= 0 && !j->cancelled()) {
                steps[count] = j->step;
                owners[count++] = &j;
            }
        }
        decode_cursor = running.size() > 4 ? (decode_cursor + visited) % running.size() : 0;
        if (!count)
            return;
        if (count == 1 && (*owners[0])->copy) {
            auto& job = *owners[0];
            auto proposal = job->copy->propose(options.copy_wide, options.ctx - job->step.position, corpus.get());
            if (!proposal.empty()) {
                verify_copy(job, proposal);
                return;
            }
        }
        auto result = engine.round({steps.data(), size_t(count)});
        ++total.rounds;
        if (result.graph_nodes)
            ++total.graph_launches;
        uint64_t len = 0;
        for (int i = 0; i < count; ++i) {
            Job*& j = *owners[i];
            try {
                auto& s = j->step;
                auto& path = result.output.path[i];
                j->watermark = std::max(j->watermark, s.position + result.width);
                int consumed = 0;
                bool done = false;
                for (int n = 0; n < path.n && !done; ++n) {
                    j->prompt.push_back(s.anchor);
                    ++s.position;
                    s.anchor = path.token[n];
                    done = emit(*j, s.anchor, i * result.width + path.row[n]);
                    ++consumed;
                }
                if (j->copy)
                    j->copy->observe(copy_stats, 0, 0, consumed);
                int accepted = std::min(path.n - 1, consumed);
                stats[s.slot].record(path.offered, accepted, result.graph_nodes != 0);
                len += path.offered;
                total.drafts_accepted += accepted;
                if (done)
                    finish(j);
            } catch (...) {
                finish(j, std::current_exception());
            }
        }
        total.draft_len = len;
        total.drafts_offered += len;
    }
    void loop(std::stop_token stop) {
        for (;;) {
            std::erase(running, nullptr);
            while (running.size() < size_t(std::min(8, options.slots))) {
                std::unique_lock lock(mutex);
                if (running.empty()) {
                    ready.wait(lock,
                               [&] { return stop.stop_requested() || !waiting.empty() || ahead.has_value(); });
                    if (waiting.empty() && ahead && !stop.stop_requested()) {
                        auto task = std::move(*ahead);
                        ahead.reset();
                        lock.unlock();
                        prime(std::move(task), stop);
                        continue;
                    }
                    // A short grace interval lets requests from the same
                    // burst share projection reads on their first turn.
                    if (!waiting.empty() && waiting.front()->retain_context) {
                        bool long_prompt = waiting.front()->prompt_n >= chunk;
                        size_t limit = std::min(long_prompt ? 8 : 4, options.slots);
                        if (waiting.size() < limit)
                            ready.wait_for(lock, std::chrono::microseconds(long_prompt ? 3000 : 1200),
                                           [&] { return stop.stop_requested() || waiting.size() >= limit; });
                    }
                }
                if (stop.stop_requested() && waiting.empty() && running.empty())
                    return;
                if (waiting.empty())
                    break;
                auto it = std::ranges::find_if(waiting, [](auto j) { return j->watched; });
                if (it == waiting.end())
                    it = waiting.begin();
                auto j = *it;
                waiting.erase(it);
                lock.unlock();
                if (j->cancelled()) {
                    j->completed.set_value();
                    continue;
                }
                try {
                    admit(*j);
                    running.push_back(j);
                } catch (...) {
                    j->completed.set_exception(std::current_exception());
                }
            }
            for (auto& j : running)
                if (j && j->cancelled())
                    finish(j);
            short_prompts();
            if (running.size() > 4)
                short_prompts();
            bool watched =
                std::ranges::any_of(running, [](auto j) { return j && j->watched && j->step.anchor >= 0; });
            if (!watched)
                background_turn = turn;
            // The 16-turn pacing interval can be a multiple of the
            // active set size. Rotate independently on eligible turns.
            size_t first = watched && turn >= background_turn ? background_cursor : turn;
            bool sliced = false;
            for (size_t k = 0; k < running.size(); ++k) {
                size_t index = (first + k) % running.size();
                auto& j = running[index];
                if (!j || j->step.anchor >= 0)
                    continue;
                bool large = j->prompt_n - j->step.position > (watched ? 256 : chunk);
                if (large && sliced)
                    continue;
                // A 256-row prefill costs about one generation round on
                // GB10. Limit the fraction of interactive rounds stalled
                // by a bulk reader, even under sustained background load.
                if (watched && large && !j->watched) {
                    if (turn < background_turn)
                        continue;
                    background_turn = turn + 16;
                    background_cursor = index + 1;
                }
                sliced |= large;
                try {
                    auto begin = std::chrono::steady_clock::now();
                    do {
                        prefill(j, watched);
                        if (watched || running.size() == 1 || !j || j->step.anchor >= 0 || j->cancelled())
                            break;
                        std::lock_guard lock(mutex);
                        if (!waiting.empty() || std::chrono::steady_clock::now() - begin >=
                                                    std::chrono::milliseconds(options.agent_slice_ms))
                            break;
                    } while (true);
                } catch (...) {
                    if (j)
                        finish(j, std::current_exception());
                }
                if (j && j->watched && j->step.anchor >= 0)
                    watched = true;
            }
            ++turn;
            try {
                decode();
            } catch (...) {
                auto error = std::current_exception();
                for (auto& j : running)
                    if (j)
                        finish(j, error);
            }
        }
    }

  public:
    std::vector<Counters> stats;
    Counters total;
    CopyStats copy_stats;
    std::atomic<uint64_t> prefill_batches{}, batched_prompts{}, shared_tokens{}, ahead_started{},
        ahead_completed{}, ahead_hits{}, ahead_cancelled{}, ahead_errors{}, ahead_tokens{};
    std::atomic<uint64_t> vision_encoded{}, vision_cached{}, vision_tokens{};
    std::atomic<uint64_t> requests{}, prefilled{}, generated{}, saves{}, restores{};
    Scheduler(Backend& backend, Options opts)
        : engine(backend), options(opts), slots(opts.slots), stats(opts.slots) {
        if (opts.copy_corpus && opts.copy_wide && !opts.drafter.empty())
            corpus = std::make_unique<fp4::engine::CopyCorpus>(int64_t(opts.copy_corpus) << 20);
        running.reserve(8);
        worker = std::jthread([this](std::stop_token stop) { loop(stop); });
    }
    ~Scheduler() {
        worker.request_stop();
        ready.notify_one();
        worker.join();
    }
    void interrupt_idle() { ++epoch; }
    void read_ahead(std::vector<int> ids, string salt) {
        if (!options.read_ahead || ids.empty() || int(ids.size()) >= options.ctx)
            return;
        std::lock_guard lock(mutex);
        if (waiting.empty() && std::ranges::none_of(stats, [](const auto& c) { return c.active.load(); })) {
            ahead = Ahead{std::move(ids), std::move(salt), epoch.load()};
            ready.notify_one();
        }
    }
    void submit(Job& j) {
        auto done = j.completed.get_future();
        j.prompt_n = int(j.prompt.size());
        j.serial = ++requests;
        {
            std::lock_guard lock(mutex);
            ++epoch;
            if (ahead) {
                ahead.reset();
                ++ahead_cancelled;
            }
            waiting.push_back(&j);
        }
        ready.notify_one();
        done.get();
    }
};
} // namespace glimmer
