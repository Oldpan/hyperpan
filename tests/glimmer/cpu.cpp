#include "src/glimmer/chat/chat.h"
#include "src/glimmer/text/tokenizer.h"
#include <iostream>
using namespace glimmer;
int main(int argc, char** argv) try {
    require(argc == 2, "usage: glimmer_cpu MODEL_DIR < cases.jsonl");
    Tokenizer tokenizer(argv[1]);
    string line;
    while (std::getline(std::cin, line)) {
        fp4::json::Document doc;
        require(doc.parse(line), "Bad JSON case");
        auto t = doc.root();
        if (t.find("input")) {
            auto tokens = tokenizer.encode(t["input"].as_string(), t["bos"].as_bool());
            std::cout << "{\"tokens\":[";
            for (size_t i = 0; i < tokens.size(); ++i)
                std::cout << (i ? "," : "") << tokens[i];
            std::cout << "],\"decoded\":" << quote(tokenizer.decode(tokens)) << "}\n";
        } else if (t.find("reply")) {
            string r, c, u, calls;
            Reply parser(t["tools"], str(t["initial"]), [&](const Piece& p) {
                if (p.kind == Kind::tool) {
                    if (calls.size())
                        calls += ",";
                    calls += "[" + quote(p.name) + "," + p.text + "]";
                } else
                    (p.kind == Kind::reasoning ? r : p.kind == Kind::commentary ? c : u) += p.text;
            });
            auto bytes = t["reply"].as_string();
            auto n = std::max<int64_t>(1, t["step"].as_int64());
            for (size_t i = 0; i < bytes.size(); i += n)
                parser.feed(bytes.substr(i, n));
            parser.finish();
            std::cout << "[" << quote(r) << "," << quote(c) << "," << quote(u) << ",[" << calls << "]]\n";
        } else {
            auto p =
                render(t["request"], t["spark"].as_bool() ? Template::spark : Template::meta,
                       t["generate"].as_bool(), t["hf"].as_bool() ? JsonStyle::huggingface : JsonStyle::jinja);
            std::cout << quote(p.text) << "\n";
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
