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
        std::cout << "{\"repeat_prefill\":" << n << ",\"bit_equal\":true}\n";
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
