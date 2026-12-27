// Raw token comparisons include hidden Spark headers, reasoning and ATEM.
#include "replay.h"
#include "src/glimmer/chat/chat.h"
#include "src/glimmer/text/tokenizer.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <iostream>
using namespace glimmer;
namespace {
using Clock = std::chrono::steady_clock;
using Ids = std::vector<int>;
struct Sequence {
    Step step;
    Ids ids;
    bool done = false;
    int rounds = 0, offered = 0, accepted = 0;
    void add(int token) {
        step.anchor = token;
        ids.push_back(token);
        done = token == eot || token == eos || ids.size() == 64;
    }
};

void run(const fs::path& model, const fs::path& assistant) {
    Tokenizer tok(model);
    Snapshot late;
    Engine e(model, {.ctx = 32768, .slots = 4, .drafter = assistant});
    bool rejected = false;
    try {
        e.snapshot(0, 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Snapshot beyond mapped KV was accepted");
    const std::array<string, 5> queries = {
        R"({"messages":[{"role":"user","content":"Write an essay on how coastal lighthouses influenced seafaring."}],"reasoning_effort":"none"})",
        R"({"messages":[{"role":"user","content":"Implement a Python binary search tree with insert, delete and traversal. Include tests."}],"reasoning_effort":"none"})",
        R"({"messages":[{"role":"user","content":"Compute 357 times 878, and verify it by another method."}],"reasoning_effort":"low"})",
        R"({"messages":[{"role":"user","content":"Use the get_weather tool now to get the current weather in Tokyo, Japan. Call it, do not guess."}],"reasoning_effort":"low","tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]})",
        R"({"messages":[{"role":"user","content":"Describe a clockmaker discovering a mechanical bird in a cathedral."}]})"};
    std::array<Ids, 5> prompts, solo;
    std::array<const char*, 5> names = {"prose", "code", "math", "tool", "sample"};
    for (int i = 0; i < 5; ++i) {
        fp4::json::Document doc;
        require(doc.parse(queries[i]), "test JSON");
        prompts[i] =
            tok.encode(render(doc.root(), Template::spark, true, JsonStyle::huggingface, "2026-12-27").text);
    }
    // Exercise both down-projection tiles and all slot tables. A rare
    // early TMA refill can change a single 16x32 tile before any decoding.
    for (int n : {169, 256, 426, chunk}) {
        std::vector<float> reference;
        auto ids = prompts[0];
        ids.resize(n, 34);
        for (int j = 0; j < 4; ++j) {
            Step step{j, 0, -1, {1, 0, .95f, 1, true}};
            e.prefill(step, ids, n);
            auto v = e.scores(0);
            if (!j)
                reference.assign(v.begin(), v.end());
            require(std::equal(v.begin(), v.end(), reference.begin()), "Prefill differs across slots");
        }
        Step idle{3, 0, -1, {1, 0, .95f, 1, true}};
        require(e.prefill(idle, std::span(ids).first(n - 1), n - 1, true, {}, false) == -1,
                "Idle prefill drew a token");
        idle.position = n - 1;
        e.prefill(idle, std::span(ids).last(1), 1);
        require(std::ranges::equal(reference, e.scores(0)), "Idle prefill changed resumed logits");
        std::cout << "{\"repeat_prefill\":" << n << ",\"idle_resume\":true,\"bit_equal\":true}\n";
    }
    // A cached suffix can start in either half of a query tile. Its
    // mask and rounding must agree with the original, unsliced prompt,
    // including the oldest partial key tile beyond the sliding window.
    for (int base : {0, chunk}) {
        const int n = base + 237;
        Ids ids(n);
        for (int i = 0; i < n; ++i)
            ids[i] = (i * 7919) % 50000;
        auto fill = [&](int slot, int cut) {
            Step step{slot, 0, -1, {42, 0.f, 1.f, 1, true}};
            if (base) {
                e.prefill(step, std::span(ids).first(base), n);
                step.position = base;
            }
            e.prefill(step, std::span(ids).subspan(base, cut - base), n - base);
            step.position = cut;
            return step;
        };
        fill(0, n);
        auto reference = e.scores(0);
        std::vector<float> expected(reference.begin(), reference.end());
        std::array<PromptSlice, 4> parts;
        constexpr int cuts[] = {56, 96, 159, 171};
        for (int j = 0; j < 4; ++j) {
            int cut = base + cuts[j];
            parts[j] = {fill(j, cut), std::span(ids).subspan(cut), true};
        }
        e.prefill_group(parts);
        for (int j = 0; j < 4; ++j)
            require(std::ranges::equal(expected, e.scores(j)), "Cached cut changed prompt logits");
        std::cout << "{\"cached_cuts\":4,\"tokens\":" << n << ",\"bit_equal\":true}\n";
    }
    // Uneven segments must retain their own positions, KV, logprobs
    // and sampling parameters, including the single-row gather case.
    for (bool tma : {false, true}) {
        std::array<Ids, 4> ids;
        std::array<PromptSlice, 4> batch;
        std::array<std::vector<float>, 4> logits;
        std::array<int, 4> expected;
        for (int j = 0; j < 4; ++j) {
            int n = tma ? 65 + j * 43 : 1 + j * 9;
            ids[j] = prompts[j];
            ids[j].resize(n, 19 + j);
            Step step{j, 0, -1, {401, j == 0 ? 0.f : 1.f, .95f, j == 2 ? 0 : 20, true}};
            batch[j] = {step, ids[j], true};
            expected[j] = e.prefill(step, ids[j], n);
            auto score = e.scores(0);
            logits[j].assign(score.begin(), score.end());
        }
        auto tokens = e.prefill_group(batch);
        require(tokens == expected, "Batch changed a prompt draw");
        for (int j = 0; j < 4; ++j)
            require(std::ranges::equal(logits[j], e.scores(j)), "Batch changed prompt logits");
        std::cout << "{\"prompt_batch\":4,\"tma\":" << int(tma) << ",\"bit_equal\":true}\n";
    }
    // Exercise sparse planes wider than one VMM chunk, including an
    // unaligned final block. Engine::run always does full KV repacks.
    if (!assistant.empty()) {
        auto ids = prompts[0];
        ids.resize(13001);
        for (int i = 256; i < int(ids.size()); ++i)
            ids[i] = (i * 7919) % 50000;
        auto full = e.run(0, 0, ids);
        std::vector<float> reference(full.begin(), full.end());
        Step step{1, 0, -1, {401, 1.f, .95f, 0, true}};
        for (int pos = 0; pos < int(ids.size()); pos += chunk) {
            int left = int(ids.size()) - pos;
            step.position = pos;
            step.anchor = e.prefill(step, std::span(ids).subspan(pos, std::min(left, chunk)), left, true,
                                    [] { return false; });
        }
        auto packed = e.scores(0);
        require(!std::memcmp(reference.data(), packed.data(), packed.size_bytes()), "Incremental KV mismatch");
        step.position = int(ids.size());
        auto first = e.round({&step, 1});
        std::ranges::copy(e.scores(0), reference.begin());
        late = e.snapshot(1, step.position);
        e.restore(2, late);
        step.slot = 2;
        auto restored = e.round({&step, 1});
        auto& a = first.output.path[0];
        auto& b = restored.output.path[0];
        require(a.n == b.n && std::equal(a.token, a.token + a.n, b.token), "Snapshot path mismatch");
        require(std::ranges::equal(reference, e.scores(0)), "Restored logits differ");
        std::cout << "{\"incremental_kv\":true,\"snapshot_restore\":true,\"tokens\":13001}\n";
    }
    bool trace = false;
    auto group = [&](int first, int count) {
        Sequence seq[4]{};
        for (int j = 0; j < count; ++j) {
            int index = first + j;
            auto& p = prompts[index];
            auto& q = seq[j];
            q.step = {j, 0, -1, {202, index == 4 ? 1.f : 0.f, .95f, index == 4 ? 20 : 1, false}};
            q.add(e.prefill(q.step, p, int(p.size())));
            q.step.position = p.size();
        }
        auto begin = Clock::now();
        for (;;) {
            std::vector<Step> steps;
            for (int j = 0; j < count; ++j)
                if (!seq[j].done)
                    steps.push_back(seq[j].step);
            if (steps.empty())
                break;
            Round r{};
            if (!trace && first == 4 && seq[0].rounds == 1) {
                ReplayTrace log;
                log.record([&] { r = e.round(steps); });
                trace = true;
            } else
                r = e.round(steps);
            for (size_t j = 0; j < steps.size(); ++j) {
                auto& q = seq[steps[j].slot];
                auto& result = r.output.path[j];
                ++q.rounds;
                q.offered += result.offered;
                q.accepted += std::min<int>(result.n - 1, 64 - int(q.ids.size()));
                q.step.position += result.n;
                for (int i = 0; i < result.n && !q.done; ++i)
                    q.add(result.token[i]);
            }
        }
        double t = std::chrono::duration<double>(Clock::now() - begin).count();
        for (int j = 0; j < count; ++j) {
            auto& q = seq[j];
            std::cout << "{\"case\":" << quote(names[first + j]) << ",\"streams\":" << count
                      << ",\"seconds\":" << t << ",\"rounds\":" << q.rounds << ",\"offered\":" << q.offered
                      << ",\"accepted\":" << q.accepted << ",\"ids\":[";
            for (size_t i = 0; i < q.ids.size(); ++i)
                std::cout << (i ? "," : "") << q.ids[i];
            std::cout << "],\"text\":" << quote(tok.decode(q.ids)) << "}\n";
            if (count == 1)
                solo[first + j] = q.ids;
            else
                require(q.ids == solo[first + j], "Batched greedy mismatch");
        }
    };
    for (int i = 0; i < 5; ++i)
        group(i, 1);
    if (!assistant.empty())
        group(0, 4);
    if (!assistant.empty()) {
        // Force two full copy passes using a genuine target trace. A
        // deliberately wrong continuation must give the same next draw,
        // and returning to the tree must see the same committed context.
        for (int k : {1, 20, 0}) {
            auto& prompt = prompts[4];
            auto start = [&](int slot) {
                Step step{slot, 0, -1, {202, k == 1 ? 0.f : 1.f, .95f, k, false, false}};
                step.anchor = e.prefill(step, prompt, int(prompt.size()));
                step.position = int(prompt.size());
                return step;
            };
            auto target = start(0);
            Ids gold{target.anchor};
            while (gold.size() < 147) {
                auto path = e.round({&target, 1}).output.path[0];
                gold.insert(gold.end(), path.token, path.token + path.n);
                target.position += path.n;
                target.anchor = gold.back();
            }
            auto s = start(1);
            require(s.anchor == gold[0], "Copy prefill differs");
            int emitted = 0;
            auto check = [&](std::span<const int> guesses, int expect) {
                auto path = e.round({&s, 1}, guesses).output.path[0];
                require(!expect || path.n == expect, "Unexpected linear path length");
                for (int i = 0; i < path.n; ++i) {
                    require(guesses.empty() || path.row[i] == i, "Non-linear copy path");
                    require(path.token[i] == gold.at(++emitted), "Copy changed a target token");
                    s.anchor = path.token[i];
                    ++s.position;
                }
            };
            check(std::span(gold).subspan(1, 63), 64);
            check(std::span(gold).subspan(65, 63), 64);
            Ids wrong(31, (gold[129] + 1) % vocab);
            check(wrong, 1);
            check({}, 0);
            std::cout << "{\"copy_k\":" << k << ",\"equal_tokens\":" << emitted << ",\"ids\":[";
            for (int i = 0; i <= emitted; ++i)
                std::cout << (i ? "," : "") << gold[i];
            std::cout << "]}\n";
        }
    }
    require(trace, "Missing replay trace");
}
} // namespace
int main(int argc, char** argv) try {
    std::cout << std::unitbuf;
    require(argc == 3 || argc == 4, "usage: glimmer_spec MODEL --no-draft | --drafter DIR");
    require(argc == 3 ? string_view(argv[2]) == "--no-draft" : string_view(argv[2]) == "--drafter",
            "Invalid mode");
    run(argv[1], argc == 4 ? argv[3] : "");
    GLIMMER_CUDA(cudaDeviceSynchronize());
    GLIMMER_CUDA(cudaGetLastError());
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
