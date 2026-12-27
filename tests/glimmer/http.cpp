// A CPU-only script of token IDs to exercise the real HTTP routes, tokenizer,
// cache lookup, incremental parser, sampler and response writers without CUDA.
#include "src/glimmer/server/service.h"
#include <numeric>

namespace glimmer {
struct Scripted {
    Tokenizer tokenizer;
    int slices = 0;
    std::vector<float> logits = std::vector<float>(vocab, -20.f);
    struct State {
        std::vector<int> ids, reply;
        size_t next = 0;
    };
    std::vector<State> states;
    Scripted(const fs::path& dir, Options opts) : tokenizer(dir), states(opts.slots) {}
    Snapshot snapshot(int, int) { return {}; }
    void restore(int, Snapshot) {}
    std::span<const float> scores(int) { return logits; }
    void release_prefill(int) {}
    int prefill(const Step& step, std::span<const int> ids, int remaining, bool,
                const std::function<bool()>& = {}, bool sample_first = true) {
        ++slices;
        auto& state = states.at(step.slot);
        state.next = state.reply.size();
        run(step.slot, step.position, ids);
        return sample_first && remaining == int(ids.size()) ? state.reply.front() : -1;
    }
    Round round(std::span<const Step> steps, std::span<const int> = {}) {
        Round result{};
        result.width = 1;
        for (size_t i = 0; i < steps.size(); ++i) {
            auto& step = steps[i];
            run(step.slot, step.position, {&step.anchor, 1});
            auto& state = states.at(step.slot);
            auto& path = result.output.path[i];
            path.n = 1;
            path.token[0] = state.reply.at(state.next - 1);
        }
        return result;
    }
    size_t graph_nodes() const { return 0; }
    std::span<const float> run(int slot, int pos, std::span<const int> ids, RunOptions = {}) {
        auto& state = states.at(slot);
        require(size_t(pos) <= state.ids.size(), "Invalid cached prefix");
        state.ids.resize(pos);
        state.ids.insert(state.ids.end(), ids.begin(), ids.end());
        if (ids.size() != 1 || !pos || state.next == state.reply.size()) {
            string prompt = tokenizer.decode(state.ids);
            string reply;
            if (prompt.ends_with(" to=self<|message|>"))
                reply = "Think.<|eom|><|start|>assistant to=user<|message|>";
            reply += "42 ✅<|eot|>";
            if (prompt.contains("weather_fixture")) {
                auto call = [](string city) {
                    return "<atem:function_calls>\n<atem:invoke "
                           "name=\"weather\">\n<atem:parameter "
                           "name=\"city\">" +
                           city + "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
                };
                reply = "Checking.<|eom|><|start|>assistant to=weather<|message|>" + call("Paris") +
                        "<|eom|><|start|>assistant to=weather<|message|>" + call("Tokyo") + "<|eot|>";
            }
            if (prompt.contains("eot_fixture"))
                reply = "hello<|eot|>world<|end_of_text|>";
            if (prompt.contains("shutdown_fixture"))
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
            if (prompt.contains("error_fixture"))
                reply = "ok<|eom|>" + string(4200, 'a');
            if (prompt.contains("schema_fixture"))
                reply = prompt.contains("json schema:") ? "schema<|eot|>" : "missing<|eot|>";
            if (prompt.contains("forced_fixture")) {
                string name = prompt.ends_with(" to=ns.weather<|message|>") ? "ns.weather" : "weather";
                reply = "<atem:function_calls><atem:invoke name=\"" + name +
                        "\"></atem:invoke></atem:function_calls><|eot|>";
            }
            state.reply = tokenizer.encode(reply);
            state.next = 0;
        }
        std::fill(logits.begin(), logits.end(), -20.f);
        logits[state.reply.at(state.next++)] = 20.f;
        return logits;
    }
};
void prompt_copy_cases(const Tokenizer& tok) {
    for (bool sampled : {false, true}) {
        for (int left : {0, 9, 15, 16, 23, 24, 48}) {
            std::vector<int> prompt(12 + left);
            std::iota(prompt.begin(), prompt.end(), 501);
            prompt.insert(prompt.end(), {eot, start, 781, message});
            CopyState echo(tok, prompt, {}, 160, false, false, sampled);
            for (int id : std::span(prompt).first(12))
                echo.push(id);
            auto proposal = echo.propose(128, 256, nullptr);
            int usable = left < (sampled ? 24 : 16) ? 0 : left;
            require(std::ranges::equal(proposal, std::span(prompt).subspan(12, usable)),
                    "Prompt echo displaced DFlash or crossed EOT");
        }
    }
    // Side views with fewer than 16 tokens left are still valuable.
    auto view = [&](string input, string output) {
        auto expected = tok.encode(output);
        require(expected.size() >= 14, "Short view fixture");
        CopyState copy(tok, tok.encode(input), {}, 160, false, false, true);
        for (int id : std::span(expected).first(expected.size() - 8))
            copy.push(id);
        require(std::ranges::equal(copy.propose(128, 256, nullptr), std::span(expected).last(8)),
                "Short edit view suppressed");
    };
    view("1: a = 10\n2: b = 20\n3: c = 30\n4: d = 40\n", "a = 10\nb = 20\nc = 30\nd = 40\n");
    view("patch\na = 10\nb = 20\nc = 30\nd = 40\n", "+patch\n+a = 10\n+b = 20\n+c = 30\n+d = 40\n");
    view("JSON\na = 10\nb = 20\nc = 30\nd = 40\n", "JSON\\na = 10\\nb = 20\\nc = 30\\nd = 40\\n");

    // Learn a rename on a long run. After four resync tokens the
    // replacement must still be carried through the short final tail.
    std::vector<int> source(36);
    std::iota(source.begin(), source.end(), 501);
    source[30] = source[20];
    source.push_back(eot);
    CopyState rename(tok, source, {}, 160, false, false, false);
    CopyStats stats;
    for (int id : std::span(source).first(12))
        rename.push(id);
    auto first = rename.propose(128, 256, nullptr);
    require(first.size() == 24, "File copy lost");
    for (int id : first.first(8))
        rename.push(id);
    rename.push(888);
    rename.observe(stats, 24, 8, 9);
    for (int id : std::span(source).subspan(21, 4))
        rename.push(id);
    rename.observe(stats, 0, 0, 4);
    auto tail = rename.propose(128, 256, nullptr);
    require(tail.size() >= 11 && tail.front() == source[25] && tail[5] == 888, "Lost learned rename");
}
void guard_cases(const char* dir) {
    require(prefill_tma(99, 21, false) && !prefill_tma(chunk, 21, false) &&
                !prefill_tma(99, 21, true), "Cached extension changed projection precision");
    Prefix p;
    p.tokens.assign(1000, 7);
    std::vector<int> ids(1001, 7);
    p.high_water_mark = 5096;
    require(p.match(ids, "", 0) == 1000, "Safe rewind rejected");
    ++p.high_water_mark;
    require(p.match(ids, "", 0) == 0, "Rejected speculative rows overwrote ring");
    p.tokens.assign(6000, 7);
    p.high_water_mark = 6000;
    p.ring_first = 6000 - window;
    ids.assign(5901, 7);
    require(p.match(ids, "", 0) == 0, "Rewind before restored snapshot");
    ids.assign(6001, 7);
    require(p.match(ids, "", 0) == 6000, "Lost restored suffix");
    fp4::json::Document doc;
    require(doc.parse(R"({"top_k":0,"top_p":0.95,"seed":123})"), "Sampler fixture");
    Sampler sample(doc.root());
    for (int i = 0; i < 100; ++i)
        require(sample.next(std::array<float, 4>{-300, 5, 4, 3}).id > 0, "Sampled outside nucleus");
    bool nonfinite = false;
    try {
        sample.next(std::array<float, 1>{INFINITY});
    } catch (const std::runtime_error&) {
        nonfinite = true;
    }
    require(nonfinite, "Non-finite logits were accepted");
    Options opts{.ctx = 8192};
    Scripted backend(dir, opts);
    prompt_copy_cases(backend.tokenizer);
    std::cerr << "Prompt control boundaries, sampled thresholds, file, patch, JSON and rename passed\n";
    // Shared history is opt-in. A private job may use a predicted
    // continuation, but cannot learn from or publish to another tenant.
    require(opts.copy_wide == 128 && opts.copy_corpus == 0 && opts.read_ahead, "Unsafe copy defaults");
    fp4::engine::CopyCorpus corpus(1 << 20);
    CopyStats stats;
    std::vector<int> seq(40);
    std::iota(seq.begin(), seq.end(), 501);
    CopyState first(backend.tokenizer, seq, {}, 160, true, false, false);
    for (int i = 0; i < 128; ++i)
        first.push(601 + i);
    first.publish(&corpus, stats);
    auto added = corpus.added();
    CopyState retry(backend.tokenizer, seq, {}, 160, true, false, false);
    auto chain = retry.propose(128, 256, &corpus);
    require(chain.size() == 127 && chain.front() == 601 && chain.back() == 727, "Retry chain missing");
    CopyState other(backend.tokenizer, seq, {}, 160, false, false, false);
    require(other.propose(128, 256, &corpus).empty(), "Private job read shared history");
    other.publish(&corpus, stats);
    require(added == corpus.added(), "Private job published history");
    CopyState repeated(backend.tokenizer, seq, {}, 256, false, false, false);
    for (int i = 0; i < 80; ++i)
        repeated.push(1001 + i);
    for (int i = 0; i < 16; ++i)
        repeated.push(1001 + i);
    require(repeated.propose(128, 256, nullptr).empty(), "Short output repeat displaced DFlash");
    for (int i = 16; i < 24; ++i)
        repeated.push(1001 + i);
    auto confirmed = repeated.propose(128, 256, nullptr);
    require(confirmed.size() >= 56 && confirmed.front() == 1025, "Confirmed output continuation lost");
    fp4::json::Document prediction;
    require(prediction.parse(R"({"type":"content","content":[{"type":"text","text":"alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega"}]})"),
            "Prediction fixture");
    auto known = backend.tokenizer.encode(prediction.root()["content"][0]["text"].as_string());
    CopyState hinted(backend.tokenizer, seq, prediction.root(), 160, false, false, false);
    for (int id : std::span(known).first(10))
        hinted.push(id);
    auto side = hinted.propose(128, 256, &corpus);
    require(std::ranges::equal(side, std::span(known).subspan(10)), "Prediction lost or changed tokens");
    std::cerr << "Copy defaults, corpus boundary, private lookup and prediction passed\n";
    Scheduler<Scripted> scheduler(backend, opts);
    RequestState job{std::vector<int>(7000, 42),
                     "",
                     false,
                     sample,
                     [&] { return backend.slices > 0; },
                     [](Draw) {
                         throw std::runtime_error("Decode after cancellation");
                         return true;
                     }};
    scheduler.submit(job);
    require(backend.slices == 1, "Second chunk submitted after cancellation");
    std::cerr << "High-water rewind, unbounded top-k, finite check and chunk cancellation passed\n";
}
} // namespace glimmer
int main(int argc, char** argv) try {
    if (argc == 3 && std::string_view(argv[1]) == "--guards") {
        glimmer::guard_cases(argv[2]);
        return 0;
    }
    return glimmer::serve<glimmer::Scripted>(argc, argv);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
