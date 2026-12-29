// End-to-end diagnostic. Use the production tokenizer, target, KV, tap
// rings and greedy round path. Evidence files are raw BF16 or FP32.
#include "src/glimmer/chat/chat.h"
#include "src/glimmer/engine/engine.h"
#include "src/glimmer/text/tokenizer.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>

namespace {
using namespace glimmer;
using Clock = std::chrono::steady_clock;
using Ids = std::vector<int>;
using Scores = std::vector<float>;
using Words = std::vector<Bf>;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
template <class T> std::vector<T> read(const fs::path& file, size_t max_bytes) {
    std::ifstream f(file, std::ios::binary | std::ios::ate);
    auto bytes = f.tellg();
    require(bytes > 0 && size_t(bytes) <= max_bytes && size_t(bytes) % sizeof(T) == 0, "Invalid " + file.string());
    std::vector<T> data(size_t(bytes) / sizeof(T));
    f.seekg(0);
    require(bool(f.read(reinterpret_cast<char*>(data.data()), bytes)), "Read failed");
    return data;
}
template <class T> void save(const fs::path& file, const std::vector<T>& data) {
    std::ofstream f(file, std::ios::binary);
    require(bool(f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T))), "Write failed");
}
Step step(int pos, int slot = 0) { return {slot, pos, -1, {121, 0, 1, 1, true}}; }
int feed(Engine& e, const Ids& ids, int pos, int end, int slot = 0) {
    int token = -1, n = int(ids.size());
    while (pos < end) {
        int m = std::min(end - pos, chunk - pos % chunk);
        token = e.prefill(step(pos, slot), std::span(ids).subspan(pos, m), n - pos);
        pos += m;
    }
    return token;
}
Scores logits(Engine& e, int row = 0) {
    auto v = e.scores(row);
    return {v.begin(), v.end()};
}
Ids generate(Engine& e, int n, int first, int limit) {
    auto p = step(n);
    p.sampling.logprobs = false;
    p.anchor = first;
    Ids ids{first};
    int offered = 0, accepted = 0;
    while (int(ids.size()) < limit && p.anchor != eot && p.anchor != eos) {
        auto path = e.round({&p, 1}).output.path[0];
        require(path.n > 0, "Empty path");
        offered += path.offered;
        accepted += path.n - 1;
        p.position += path.n;
        for (int i = 0; i < path.n && int(ids.size()) < limit; ++i) {
            p.anchor = path.token[i];
            ids.push_back(p.anchor);
            if (p.anchor == eot || p.anchor == eos)
                break;
        }
    }
    std::cerr << "draft offered=" << offered << " accepted=" << accepted << "\n";
    return ids;
}
void equal(const Scores& a, const Scores& b, int cut) {
    int changes = 0;
    float peak = 0;
    for (int i = 0; i < vocab; ++i) {
        changes += std::bit_cast<unsigned>(a[i]) != std::bit_cast<unsigned>(b[i]);
        peak = std::max(peak, std::abs(a[i] - b[i]));
    }
    std::cerr << "cut=" << cut << " logits=" << vocab << " changed=" << changes << " max_abs=" << peak << "\n";
    require(!changes, "Prompt logits changed across cut");
}
void cuts(Engine& e, const Ids& ids, VisionSpan span, const Words& features, const Scores& expected, const Ids& tokens) {
    // Drop the slot's feature allocation after a non-aligned partial
    // prefill, then rebuild from the cached position with the entire span.
    VisionSpan host{span.pos, span.count, nullptr, features};
    for (int cut : {span.pos + span.count / 2 + 1, span.pos + span.count}) {
        e.prepare_vision(0, 0, ids, {&host, 1});
        feed(e, ids, 0, cut);
        e.release_prefill(0);
        require(e.vision_rows(0).empty(), "Reset retained features");
        bool cached = cut == span.pos + span.count;
        auto resume = cached ? VisionSpan{span.pos, span.count} : span;
        e.prepare_vision(0, cut, std::span(ids).subspan(cut), {&resume, 1});
        require(e.vision_rows(0).empty() == cached, "Wrong cached span allocation");
        auto first = feed(e, ids, cut, int(ids.size()));
        require(e.vision_rows(0).empty(), "Completed prefill retained features");
        equal(expected, logits(e), cut);
        require(tokens == generate(e, ids.size(), first, tokens.size()), "Greedy sequence changed across cut");
    }
}

void boundaries(Engine& e, const Words& features, int patch_id) {
    constexpr int n = chunk + 202, a = window - 47, b = chunk - 73, count = 173;
    if (features.size() < count * H)
        return;
    auto src = std::span(features).first(count * H);
    Ids ids(n, 123);
    std::array<VisionSpan, 2> images{{{a, count, nullptr, src}, {b, count, nullptr, src}}};
    for (auto& im : images)
        std::fill_n(ids.begin() + im.pos, count, patch_id);
    e.prepare_vision(0, 0, ids, images);
    feed(e, ids, 0, n);
    auto ref = logits(e);
    for (int cut : {window + 1, chunk - 39, chunk + 3}) {
        e.prepare_vision(0, 0, ids, images);
        feed(e, ids, 0, cut);
        e.prepare_vision(0, cut, std::span(ids).subspan(cut), images);
        require(e.vision_rows(0).size() == (cut > a + count ? 1 : 2), "Wrong live span count");
        feed(e, ids, cut, n);
        equal(ref, logits(e), cut);
    }
    // Grouped tail across two slots, with an unrelated pure-text prompt.
    const int cut = chunk + 17;
    Ids text(130, 123);
    feed(e, text, 0, text.size(), 1);
    auto plain = logits(e);
    e.prepare_vision(0, 0, ids, images);
    feed(e, ids, 0, cut);
    std::array<PromptSlice, 2> batch{{{step(0, 1), text, true}, {step(cut), std::span(ids).subspan(cut), true}}};
    e.prefill_group(batch);
    equal(ref, logits(e, 1), cut);
    equal(plain, logits(e, 0), 0);
    require(e.vision_rows(0).empty(), "Grouped features leaked");
    bool rejected = false;
    try {
        auto invalid = images;
        invalid[0].pos--;
        e.prepare_vision(0, 0, ids, invalid);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && e.vision_rows(0).empty(), "Accepted image outside patch positions");
    // Raw embedding output is compacted to the last window. Both images
    // must land at the correct relative rows, even after the first skip.
    Arena arena;
    arena.allocate(size_t(window) * H * sizeof(Bf));
    Taps taps{arena.take<Bf>(window * H)};
    auto via_run = e.run(0, 0, ids, {.taps = &taps, .images = images});
    equal(ref, Scores(via_run.begin(), via_run.end()), n);
    Words raw(size_t(window) * H);
    GLIMMER_CUDA(cudaMemcpy(raw.data(), taps.raw_embed, arena.used, cudaMemcpyDeviceToHost));
    for (auto& im : images) {
        auto offset = (im.pos - (n - window)) * H;
        require(std::memcmp(raw.data() + offset, src.data(), src.size_bytes()) == 0, "Raw tap mismatch");
    }
    // Resume run() inside both a patch range and a nonzero chunk.
    for (int pos : {a + 3, chunk + 21, n - 1}) {
        e.prepare_vision(0, 0, ids, images);
        feed(e, ids, 0, pos);
        auto suffix = e.run(0, pos, std::span(ids).subspan(pos), {.images = images});
        equal(ref, Scores(suffix.begin(), suffix.end()), pos);
    }
    std::cerr << "multi-span/window/chunk/group/run/reset checks passed\n";
}

void probe(Engine& e, Tokenizer& tok, const vision::Config& cfg, Value job, const fs::path& dir,
           bool reference, bool test_cuts, bool check_boundaries) {
    string name = str(job["name"]);
    auto begin = Clock::now();
    auto image = vision::decode(read<uint8_t>(str(job["image"]), vision::max_bytes), cfg.image_limit);
    double media_ms = elapsed(begin);
    int n = image.grid.tokens();
    auto prompt = render(job, Template::spark, true, JsonStyle::huggingface, "2026-12-29").text;
    auto ids = tok.encode(prompt);
    auto it = std::ranges::find(ids, cfg.image_id);
    require(it != ids.end() && std::ranges::count(ids, cfg.image_id) == 1, "Expected one image placeholder");
    int at = int(it - ids.begin()) + 1;
    *it = 200080;
    ids.insert(ids.begin() + at, n, cfg.image_id);
    ids.insert(ids.begin() + at + n, 200081);
    require(ids.size() + 128 <= size_t(e.options().ctx), "Probe context too short");
    save(dir / (name + ".prompt.i32"), ids);
    Words features(size_t(n) * H);
    VisionSpan span{at, n, &image};
    if (reference) {
        features = read<Bf>(dir / (name + ".ref.bf16"), features.size() * 2);
        span = {at, n, nullptr, features};
    }
    begin = Clock::now();
    e.prepare_vision(0, 0, ids, {&span, 1});
    GLIMMER_CUDA(cudaDeviceSynchronize()); // Include all queued tower work in this diagnostic.
    double encode_ms = elapsed(begin);
    auto rows = e.vision_rows(0);
    require(rows.size() == 1 && rows[0].count == n, "Missing vision features");
    if (!reference) {
        GLIMMER_CUDA(cudaMemcpy(features.data(), rows[0].features, features.size() * 2, cudaMemcpyDeviceToHost));
        save(dir / (name + ".bf16"), features);
    }
    begin = Clock::now();
    auto first = feed(e, ids, 0, ids.size());
    auto prefill_ms = elapsed(begin);
    require(e.vision_rows(0).empty(), "Features still resident");
    auto scores = logits(e);
    save(dir / (name + ".logits.f32"), scores);
    begin = Clock::now();
    auto tokens = generate(e, ids.size(), first, 96);
    double decode_ms = elapsed(begin);
    save(dir / (name + ".tokens.i32"), tokens);
    std::cout << "{\"name\":" << quote(name) << ",\"sha256\":" << quote(image.sha256)
              << ",\"gh\":" << image.grid.gh << ",\"gw\":" << image.grid.gw << ",\"patch_start\":" << at
              << ",\"tokens\":" << n << ",\"prompt\":" << ids.size() << ",\"first\":" << first
              << ",\"media_ms\":" << media_ms << ",\"encode_ms\":" << encode_ms << ",\"prefill_ms\":" << prefill_ms
              << ",\"decode_ms\":" << decode_ms << ",\"generated\":" << tokens.size()
              << ",\"response\":" << quote(tok.decode(tokens)) << "}\n";
    if (test_cuts)
        cuts(e, ids, span, features, scores, tokens);
    if (check_boundaries)
        boundaries(e, features, cfg.image_id);
}
} // namespace

int main(int argc, char** argv) try {
    require(argc == 6, "usage: glimmer_vision_probe MODEL ASSISTANT|- cases.json DIRECTORY native|cuts|reference");
    fs::path model = argv[1], dir = argv[4];
    string mode = argv[5];
    require(mode == "native" || mode == "reference" || mode == "cuts", "Invalid mode");
    fs::create_directories(dir);
    JsonFile jobs(argv[3]);
    auto cfg = vision::config(model);
    Tokenizer tok(model);
    Options opts{.ctx = 8192, .slots = 2};
    if (string_view(argv[2]) != "-")
        opts.drafter = argv[2];
    auto start = Clock::now();
    Engine engine(model, opts);
    std::cerr << "engine_ms=" << elapsed(start) << "\n";
    std::cout << std::fixed << std::setprecision(4) << std::unitbuf;
    bool first = true;
    for (auto job : jobs.root().items()) {
        probe(engine, tok, cfg, job, dir, mode == "reference", mode == "cuts", mode == "cuts" && first);
        first = false;
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
