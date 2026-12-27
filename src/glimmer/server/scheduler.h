#pragma once
#include "copy.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <list>
#include <mutex>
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
    int match(std::span<const int> ids, string_view key, int next_tma) const {
        if (salt != key || ids.empty())
            return 0;
        auto [a, b] = std::ranges::mismatch(ids.first(ids.size() - 1), tokens);
        int count = int(a - ids.begin());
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
    size_t turn = 0;
    std::jthread worker;

    void admit(Job& job) {
        int slot = -1, match = 0;
        int tma = tma_end(job.prompt_n, options.w4a16_prefill);
        for (int i = 0; i < options.slots; ++i) {
            if (stats[i].active)
                continue;
            int n = job.cache ? slots[i].match(job.prompt, job.salt, tma) : 0;
            if (slot < 0 || n > match || (n == match && slots[i].last < slots[slot].last)) {
                slot = i;
                match = n;
            }
        }
        auto& p = slots.at(slot);
        auto chosen = snapshots.end();
        if (job.cache)
            for (auto it = snapshots.begin(); it != snapshots.end(); ++it) {
                int n = it->prefix.match(job.prompt, job.salt, tma);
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
        Prefix p{{job.prompt.begin(), job.prompt.begin() + end},
                 job.salt,
                 job.serial,
                 end,
                 job.tma,
                 job.first,
                 std::max(job.ring_first, end - window)};
        saved_bytes += snap.bytes;
        snapshots.push_front({std::move(p), std::move(snap)});
        ++saves;
    }
    void finish(Job*& j, std::exception_ptr failure = {}) {
        int slot = j->step.slot;
        if (j->cache && !failure && !j->cancelled()) {
            if (j->copy)
                j->copy->publish(corpus.get(), copy_stats);
            slots[slot] = {std::move(j->prompt),
                           std::move(j->salt),
                           j->serial,
                           j->watermark,
                           j->tma,
                           j->first,
                           j->ring_first};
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
    void prefill(Job*& j) {
        auto& s = j->step;
        int left = j->prompt_n - s.position;
        int limit = options.w4a16_prefill ? 64 : chunk;
        int n = std::min(left, limit - s.position % limit);
        auto ids = std::span(j->prompt).subspan(s.position, n);
        int token = running.size() == 1 && left > n
                        ? engine.prefill(s, ids, left, j->retain_context, j->cancelled)
                        : engine.prefill(s, ids, left, j->retain_context);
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
        s.anchor = token;
        if (!options.drafter.empty())
            j->first = std::max(j->first, j->prompt_n - window);
        save(*j);
        if (emit(*j, token, 0))
            finish(j);
    }
    void verify_copy(Job*& j, std::span<const int> proposal) {
        int offered = 0, accepted = 0, emitted = 0;
        auto& step = j->step;
        bool done = false;
        // A matching bonus at position 64 becomes the second pass's
        // anchor. It is sampled once and its KV is written on that pass.
        for (int pass = 0; pass < 2 && emitted < int(proposal.size()); ++pass) {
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
        for (auto& j : running)
            if (j && j->step.anchor >= 0 && !j->cancelled()) {
                steps[count] = j->step;
                owners[count++] = &j;
            }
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
            while (running.size() < size_t(std::min(4, options.slots))) {
                std::unique_lock lock(mutex);
                if (running.empty())
                    ready.wait(lock, [&] { return stop.stop_requested() || !waiting.empty(); });
                if (stop.stop_requested() && waiting.empty() && running.empty())
                    return;
                if (waiting.empty())
                    break;
                auto j = waiting.front();
                waiting.pop_front();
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
            // Bound prefill interference to one long slice. Finish short
            // prompts in the same tick to let them join the next verify.
            bool sliced = false;
            for (size_t k = 0; k < running.size(); ++k) {
                auto& j = running[(turn + k) % running.size()];
                if (!j || j->step.anchor >= 0)
                    continue;
                if (j->prompt_n - j->step.position > chunk) {
                    if (sliced)
                        continue;
                    sliced = true;
                }
                try {
                    prefill(j);
                } catch (...) {
                    finish(j, std::current_exception());
                }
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
    std::atomic<uint64_t> requests{}, prefilled{}, generated{}, saves{}, restores{};
    Scheduler(Backend& backend, Options opts)
        : engine(backend), options(opts), slots(opts.slots), stats(opts.slots) {
        if (opts.copy_corpus && opts.copy_wide && !opts.drafter.empty())
            corpus = std::make_unique<fp4::engine::CopyCorpus>(int64_t(opts.copy_corpus) << 20);
        running.reserve(4);
        worker = std::jthread([this](std::stop_token stop) { loop(stop); });
    }
    ~Scheduler() {
        worker.request_stop();
        ready.notify_one();
        worker.join();
    }
    void submit(Job& j) {
        auto done = j.completed.get_future();
        j.prompt_n = int(j.prompt.size());
        j.serial = ++requests;
        {
            std::lock_guard lock(mutex);
            waiting.push_back(&j);
        }
        ready.notify_one();
        done.get();
    }
};
} // namespace glimmer
