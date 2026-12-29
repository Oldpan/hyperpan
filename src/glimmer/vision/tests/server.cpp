// CPU-only tests of the production renderer, reply parser, media binding
// and cache identity rules. No model weights or CUDA context required.
#include "src/glimmer/chat/chat.h"
#include "src/glimmer/server/scheduler.h"
#include "src/server/dialects.h"
#include <iostream>
#include <numeric>

namespace {
using namespace glimmer;
int checks = 0;
void test(bool ok, string_view label) {
    require(ok, label);
    ++checks;
}
template <class F> void reject(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        ++checks;
        return;
    }
    throw std::runtime_error("Accepted invalid image request");
}

void replies() {
    fp4::json::Document doc;
    test(doc.parse(R"([
        {"type":"function","function":{"name":"bash","parameters":{"properties":{"cmd":{"type":"string"}}}}},
        {"name":"foo"},
        {"type":"namespace","name":"foo","tools":[{"name":"foo"},{"name":"read"}]},
        {"type":"namespace","name":"other","tools":[{"name":"only"}]}
    ])"), "Schema fixture");
    auto call = [&](string recipient, string name, string want) {
        std::vector<Piece> pieces;
        Reply reply(doc.root(), recipient, [&](const Piece& p) { pieces.push_back(p); });
        string text = "<atem:function_calls><atem:invoke name=\"" + name +
                      "\"><atem:parameter name=\"cmd\">123</atem:parameter></atem:invoke></atem:function_calls>";
        for (char c : text)
            reply.feed({&c, 1});
        reply.finish();
        test(pieces.size() == 1, "Wrong piece count");
        const auto& p = pieces.front();
        if (want.empty())
            test(p.kind == Kind::content && p.text == text, "Unexpected tool dispatch");
        else {
            test(p.kind == Kind::tool && p.name == want, "Wrong tool name");
            if (want == "bash")
                test(p.text == R"({"cmd": "123"})", "Lost flat-tool schema");
        }
    };
    call("bash", "bash", "bash");
    for (auto to : {"tool", "bash.bash", "bash"})
        call(to, "bash.bash", "bash");
    call("foo.foo", "foo.foo", "foo.foo");
    call("tool", "foo.foo", "foo.foo");
    call("foo", "foo.foo", "");
    call("foo.read", "foo.read", "foo.read");
    call("other", "bash.bash", "");
    for (auto name : {"bash.read", "nope.nope", "only.only", "bash.bash.bash", "bash.", ".bash", "."})
        call("tool", name, "");
}

void images() {
    constexpr string_view red = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    constexpr string_view blue = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC";
    auto block = [](string_view data) {
        return R"({"type":"image","source":{"type":"base64","media_type":"image/png","data":)" + quote(data) + "}}";
    };
    auto raw = R"({"model":"local","max_tokens":1,"messages":[{"role":"user","content":[)" + block(red) +
               R"(,{"type":"text","text":"<|patch|>"}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":[)" +
               block(blue) + "]}]}]}";
    fp4::json::Document doc, chat;
    string translated;
    fp4::server::DialectError err;
    test(doc.parse(raw) && fp4::server::anthropic_to_chat(doc.root(), translated, err) && chat.parse(translated),
         "Nested image translation");
    std::vector<string_view> urls;
    auto rendered = render(chat.root(), Template::spark, true, JsonStyle::huggingface, {}, &urls);
    test(urls.size() == 2 && urls.front().ends_with(red) && urls.back().ends_with(blue), "Image order");
    test(rendered.text.contains("< |patch|>") && rendered.text.contains("<tool_output name=\"t\">\n<|patch|>"),
         "Tool image or escaped literal missing");
    std::vector<int> ids{11, vision::patch_id, 22, vision::patch_id, 33};
    reject([&] { ImageInputs{}.expand(ids, urls, {}, 0, 99); });
    reject([&] { ImageInputs{}.expand(ids, urls, {.images = 1}, 1, 99); });
    reject([&] { ImageInputs{}.expand(ids, urls, {.tokens = 1}, 1, 99); });
    reject([&] { ImageInputs{}.expand(ids, urls, {.bytes = 68}, 1, 99); });
    reject([&] { ImageInputs{}.expand(ids, urls, {}, 1, 9); });
    reject([&] { ImageInputs{}.expand(ids, {}, {}, 1, 99); });
    ImageInputs in;
    in.expand(ids, urls, {.bytes = 69}, 1, 99);
    test(ids == std::vector<int>{11, 200080, 200092, 200081, 22, 200080, 200092, 200081, 33}, "Expansion");
    test(in.spans[0].pos == 2 && in.spans[1].pos == 6 && in.tags[0].sha256 != in.tags[1].sha256, "Image tags");
    test(in.spans[0].image->pixels.front() == 1 && in.spans[1].image->pixels.front() == -1, "Image sources");

    Prefix p;
    p.tokens = ids;
    p.images = in.tags;
    test(p.match(ids, "", 0, in.tags) == 8, "Lost matching image");
    test(p.match(ids, "", 0) == 1, "Untagged prefix reused image");
    test(p.match(ids, "", 0, std::span(in.tags).first(1)) == 5, "Missing second tag");
    for (auto field : {&ImageTag::pos, &ImageTag::count, &ImageTag::gh, &ImageTag::gw, &ImageTag::pool}) {
        auto other = in.tags;
        ++(other[1].*field);
        test(p.match(ids, "", 0, other) == 5, "Grid mismatch");
    }
    ++in.tags[1].processor_ver;
    test(p.match(ids, "", 0, in.tags) == 5, "Processor mismatch");
    in.tags[0].sha256 = in.tags[1].sha256;
    for (int n : {1, 2, 3, 4, 9})
        test(image_prefix(n, p.images, in.tags) == 1, "Invalid partial image reuse");
}
void copy(const fs::path& model) {
    Tokenizer tokenizer(model);
    std::vector<int> ids(40);
    std::iota(ids.begin(), ids.end(), 501);
    ids.push_back(vision::image_start);
    ids.insert(ids.end(), 4096, vision::patch_id);
    ids.push_back(vision::image_end);
    CopyState state(tokenizer, ids, {}, 128, true, false, false, true);
    fp4::engine::CopyCorpus corpus(1 << 20);
    CopyStats stats;
    for (int id : std::span(ids).first(16))
        state.push(id);
    auto proposal = state.propose(128, 256, &corpus);
    test(std::ranges::equal(proposal, std::span(ids).subspan(16, 24)), "Copy crossed the image boundary");
    state.publish(&corpus, stats);
    test(stats.corpus_added == 56, "Media IDs entered the shared corpus");
}
} // namespace
int main(int argc, char** argv) try {
    replies();
    images();
    if (argc == 2)
        copy(argv[1]);
    std::cout << checks << " Glimmer text and multimodal checks passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
