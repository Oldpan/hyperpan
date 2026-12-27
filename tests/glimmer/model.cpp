#include "replay.h"
#include "src/glimmer/engine/engine.h"
#include "src/glimmer/chat/chat.h"
#include "src/glimmer/text/tokenizer.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

namespace glimmer {
using Clock = std::chrono::steady_clock;
using Scores = std::vector<float>;
double seconds(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}
int argmax(std::span<const float> s) {
    return std::max_element(s.begin(), s.end()) - s.begin();
}
void save(const fs::path& file, std::span<const float> s) {
    std::ofstream out(file, std::ios::binary);
    require(bool(out.write(reinterpret_cast<const char*>(s.data()), s.size_bytes())), "Cannot write logits");
}
Scores read(const fs::path& file) {
    Scores s(vocab);
    std::ifstream f(file, std::ios::binary);
    require(bool(f.read(reinterpret_cast<char*>(s.data()), s.size() * sizeof(float))), "Cannot read logits");
    return s;
}
void compare(string name, std::span<const float> a, std::span<const float> b, bool exact = false) {
    int changed = 0;
    double max_abs = 0, sum = 0, dot = 0, aa = 0, bb = 0;
    for (int i = 0; i < vocab; ++i) {
        double x = a[i], y = b[i], d = x - y;
        require(std::isfinite(d), "Non-finite logit");
        changed += x != y;
        sum += d * d;
        max_abs = std::max(max_abs, std::abs(d));
        aa += x * x;
        bb += y * y;
        dot += x * y;
    }
    require(aa > 0 && bb > 0, "Degenerate logits");
    bool equal = std::equal(a.begin(), a.end(), b.begin(), [](float x, float y) {
        return std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(y);
    });
    std::cout << "{\"test\":" << quote(name) << ",\"changed\":" << changed << ",\"max_abs\":" << max_abs
              << ",\"rms\":" << std::sqrt(sum / vocab) << ",\"cosine\":" << dot / std::sqrt(aa * bb)
              << ",\"greedy_a\":" << argmax(a) << ",\"greedy_b\":" << argmax(b)
              << ",\"bit_equal\":" << (equal ? "true" : "false") << "}\n";
    require(!exact || equal, "Eager vs graph mismatch");
}
std::vector<int> sample(const Tokenizer& tok, int n) {
    string corpus;
    for (int i = 0; i < 900; ++i) {
        corpus += "Section " + std::to_string(i) +
                  ". A paged attention cache separates physical addresses from sequence positions. "
                  "The next layer reads only keys and values in the causal window. 测试跨页缓存的正确性。\n"
                  "def add_" +
                  std::to_string(i) + "(x, y):\n    return x + y\n\n";
    }
    auto ids = tok.encode(corpus, true);
    require(int(ids.size()) >= n, "Insufficient corpus");
    ids.resize(n);
    return ids;
}
void bench(Engine& e, const Tokenizer& tok, string_view kind, string_view q) {
    auto text = "{\"reasoning_effort\":\"none\",\"messages\":[{\"role\":\"user\",\"content\":" + quote(q) + "}]}";
    fp4::json::Document doc;
    require(doc.parse(text), "Benchmark prompt");
    auto ids = tok.encode(render(doc.root()).text);
    auto scores = e.run(0, 0, ids);
    int token = argmax(scores), pos = ids.size();
    std::vector<int> answer;
    auto begin = Clock::now();
    while (answer.size() < 128 && token != eos && token != eot) {
        answer.push_back(token);
        scores = e.run(0, pos++, {&token, 1});
        token = argmax(scores);
    }
    double t = seconds(begin);
    std::cout << "{\"decode\":" << quote(kind) << ",\"tokens\":" << answer.size() << ",\"seconds\":" << t
              << ",\"tps\":" << answer.size() / t << ",\"answer\":" << quote(tok.decode(answer)) << "}\n";
    require(answer.size() >= 12, "Unexpectedly short decode");
}
void model_test(fs::path path, fs::path logs, string mode) {
    auto begin = Clock::now();
    bool bf16 = mode == "bf16";
    Tokenizer tok(path);
    Engine engine(path, {.ctx = 32768, .slots = 2, .bf16 = bf16});
    std::cout << "{\"startup_s\":" << seconds(begin) << ",\"kv\":" << quote(bf16 ? "bf16" : "fp8")
              << ",\"graph_nodes\":" << engine.graph_nodes() << "}\n";
    auto ids = sample(tok, 32768);
    if (mode == "sequential") {
        begin = Clock::now();
        for (int i = 0; i < 8192; ++i) {
            auto scores = engine.run(0, i, {&ids[i], 1});
            if ((i + 1) % 512 == 0)
                std::cerr << "teacher forced " << i + 1 << " seconds " << seconds(begin) << "\n";
            if (i + 1 == 4096 || i + 1 == 8192) {
                auto n = std::to_string(i + 1);
                save(logs / ("step-" + n + ".f32"), scores);
                compare("prefill_vs_sequential_" + n, read(logs / ("fp8-" + n + ".f32")), scores);
                compare("w4a16_vs_sequential_" + n, read(logs / ("w4a16-" + n + ".f32")), scores, true);
            }
        }
        return;
    }
    require(bf16 || mode == "fp8", "Expected fp8, bf16 or sequential");
    for (int i = 0; i < 16; ++i) {
        auto eager = engine.run(0, i, {&ids[i], 1}, {.eager = true});
        Scores ref(eager.begin(), eager.end());
        auto graph = engine.run(1, i, {&ids[i], 1});
        compare("eager_vs_graph_" + std::to_string(i), ref, graph, true);
        if (i == 15) {
            if (!bf16)
                save(logs / "fp8-decode.f32", graph);
            else
                compare("fp8_vs_bf16_decode", read(logs / "fp8-decode.f32"), graph);
        }
    }
    // Raw embeddings and all taps must be populated without perturbing logits.
    Arena store;
    store.allocate(6 * H * sizeof(Bf));
    Taps taps;
    taps.raw_embed = store.take<Bf>(H);
    for (auto& p : taps.hidden)
        p = store.take<Bf>(H);
    auto tapped = engine.run(0, 16, {&ids[16], 1}, {.eager = true, .taps = &taps});
    Scores ref(tapped.begin(), tapped.end());
    compare("taps", ref, engine.run(1, 16, {&ids[16], 1}), true);
    std::vector<Bf> rows(6 * H);
    GLIMMER_CUDA(cudaMemcpy(rows.data(), store.base.get(), rows.size() * sizeof(Bf), cudaMemcpyDeviceToHost));
    for (int j = 0; j < 6; ++j) {
        float norm = 0;
        for (int col = 0; col < H; ++col) {
            float v = float(rows[j * H + col]);
            norm += v * v;
        }
        require(std::isfinite(norm) && norm > 0, "Invalid tap output");
        std::cout << "{\"tap\":" << (j ? tap_layers[j - 1] : -1) << ",\"rms\":" << std::sqrt(norm / H) << "}\n";
    }
    for (int n : {4096, 8192, 16384, 32768}) {
        if (bf16 && n > 8192)
            break;
        begin = Clock::now();
        auto scores = engine.run(0, 0, std::span(ids).first(n));
        double t = seconds(begin);
        std::cout << "{\"prefill\":" << n << ",\"seconds\":" << t << ",\"tps\":" << n / t
                  << ",\"greedy\":" << argmax(scores) << "}\n";
        string suffix = std::to_string(n) + ".f32";
        save(logs / ((bf16 ? "bf16-" : "fp8-") + suffix), scores);
        if (bf16)
            compare("fp8_vs_bf16_" + std::to_string(n), read(logs / ("fp8-" + suffix)), scores);
    }
    if (!bf16) {
        for (int n : {4096, 8192}) {
            begin = Clock::now();
            auto scores = engine.run(0, 0, std::span(ids).first(n), {.w4a16_prefill = true});
            double t = seconds(begin);
            std::cout << "{\"w4a16_prefill\":" << n << ",\"seconds\":" << t << ",\"tps\":" << n / t << "}\n";
            save(logs / ("w4a16-" + std::to_string(n) + ".f32"), scores);
        }
        bench(engine, tok, "prose", "In about 300 words explain how a lighthouse helps sailors in heavy fog.");
        bench(engine, tok, "code",
              "Write Python code for a binary search tree with insertion, deletion and in-order "
              "traversal. Include tests.");
        ReplayTrace{}.check_step(engine, ids[0]);
    }
}
} // namespace glimmer
int main(int argc, char** argv) try {
    std::cout << std::unitbuf;
    std::cout.precision(10);
    glimmer::require(argc == 4, "usage: glimmer_model MODEL_DIR LOG_DIR fp8|bf16|sequential");
    glimmer::model_test(argv[1], argv[2], argv[3]);
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
