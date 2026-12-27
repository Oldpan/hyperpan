#include "tokenizer.h"
#include "src/glimmer/json.h"
#include "src/text/utf8.h"
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <array>
#include <queue>
#include <unordered_map>
#include <tuple>

namespace glimmer {
namespace {
// Inverse of the GPT byte-to-Unicode alphabet. Only U+0021..U+0143 are used.
string byte_decode(string_view s) {
    static constexpr auto alphabet = [] {
        std::array<int, 324> map{};
        map.fill(-1);
        int next = 256;
        for (int b = 0; b < 256; ++b) {
            int code = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : next++;
            map[code] = b;
        }
        return map;
    }();
    string out;
    for (size_t i = 0; i < s.size();) {
        unsigned c = uint8_t(s[i++]);
        if (c >= 128) {
            require(i < s.size() && c >= 0xc2 && c <= 0xc5, "Invalid ByteLevel alphabet");
            c = ((c & 31) << 6) | (s[i++] & 63);
        }
        require(c < alphabet.size() && alphabet[c] != -1, "Invalid ByteLevel code");
        out.push_back(char(alphabet[c]));
    }
    return out;
}
uint64_t key(int a, int b) {
    return (uint64_t(a) << 32) | uint32_t(b);
}
} // namespace

struct Tokenizer::Data {
    struct Merge {
        int rank, id;
    };
    std::vector<string> pieces = std::vector<string>(202048);
    std::unordered_map<string_view, int> vocab, special;
    std::array<int, 256> singles{};
    std::unordered_map<uint64_t, Merge> merges;
    size_t max_special = 0;
    std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> re{nullptr, pcre2_code_free};

    explicit Data(Value root) {
        auto model = root["model"], parts = root["pre_tokenizer"]["pretokenizers"];
        require(model["type"].as_string() == "BPE" && model["ignore_merges"].as_bool() &&
                    model["vocab"].size() == bos && root["normalizer"].is_null() &&
                    parts[0]["behavior"].as_string() == "Isolated" &&
                    parts[1]["type"].as_string() == "ByteLevel" && !parts[1]["use_regex"].as_bool() &&
                    !parts[1]["add_prefix_space"].as_bool(),
                "Expected Glimmer byte BPE");
        int error;
        size_t offset;
        auto regex = parts[0]["pattern"]["Regex"].as_string();
        re.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(regex.data()), regex.size(), PCRE2_UTF | PCRE2_UCP,
                               &error, &offset, nullptr));
        require(re && !regex.empty(), "Cannot compile pre-tokenizer regex");
        pcre2_jit_compile(re.get(), PCRE2_JIT_COMPLETE);
        vocab.reserve(bos);
        for (auto [token, v] : model["vocab"].members()) {
            auto id = v.as_int64();
            require(id >= 0 && id < bos && pieces[id].empty(), "Invalid vocabulary id");
            pieces[id] = byte_decode(token);
            vocab.emplace(pieces[id], id);
        }
        for (int i = 0; i < 256; ++i)
            singles[i] = vocab.at(string(1, char(i)));
        for (auto item : root["added_tokens"].items()) {
            auto id = item["id"].as_int64();
            auto content = item["content"].as_string();
            require(id >= bos && id < int(pieces.size()) && pieces[id].empty() && content.starts_with("<|") &&
                        content.ends_with("|>") && item["special"].as_bool() && !item["single_word"].as_bool() &&
                        !item["normalized"].as_bool() && !item["lstrip"].as_bool() && !item["rstrip"].as_bool(),
                    "Unexpected special token");
            pieces[id] = content;
            special.emplace(pieces[id], id);
            max_special = std::max(max_special, content.size());
        }
        require(special.size() == 2048 && pieces[bos] == "<|begin_of_text|>" && pieces[eos] == "<|end_of_text|>" &&
                    pieces[eot] == "<|eot|>" && pieces[eom] == "<|eom|>" && pieces[start] == "<|start|>" &&
                    pieces[message] == "<|message|>" && pieces[200092] == "<|patch|>" &&
                    pieces[200091] == "<|video|>",
                "Unexpected special IDs");
        merges.reserve(model["merges"].size());
        int rank = 0;
        for (auto pair : model["merges"].items()) {
            auto a = byte_decode(pair[0].as_string()), b = byte_decode(pair[1].as_string());
            merges.emplace(key(vocab.at(a), vocab.at(b)), Merge{rank++, vocab.at(a + b)});
        }
    }

    // Adjacent merges in rank order. A leftmost tie wins. Stale heap entries fail their pair check.
    void bpe(string_view text, std::vector<int>& out) const {
        if (auto i = vocab.find(text); i != vocab.end()) {
            out.push_back(i->second);
            return;
        }
        struct Node {
            int id, prev, next;
        };
        using Candidate = std::tuple<int, int, int, uint64_t>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> heap;
        std::vector<Node> nodes;
        int n = int(text.size());
        nodes.reserve(n);
        for (int i = 0; i < n; ++i)
            nodes.push_back({singles[uint8_t(text[i])], i - 1, i + 1});
        auto queue = [&](int i) {
            if (i < 0 || nodes[i].next == n)
                return;
            auto pair = key(nodes[i].id, nodes[nodes[i].next].id);
            auto it = merges.find(pair);
            if (it != merges.end())
                heap.emplace(it->second.rank, i, it->second.id, pair);
        };
        for (int i = 0; i < n; ++i)
            queue(i);
        while (!heap.empty()) {
            auto [rank, i, id, pair] = heap.top();
            heap.pop();
            int j = nodes[i].next;
            if (j == n || key(nodes[i].id, nodes[j].id) != pair)
                continue;
            nodes[i].id = id;
            nodes[i].next = nodes[j].next;
            if (nodes[i].next < n)
                nodes[nodes[i].next].prev = i;
            nodes[j].next = n;
            queue(nodes[i].prev);
            queue(i);
        }
        for (int i = 0; i < n; i = nodes[i].next)
            out.push_back(nodes[i].id);
    }
};
Tokenizer::Tokenizer(const fs::path& dir) : d(std::make_unique<Data>(JsonFile(dir / "tokenizer.json").root())) {
}
Tokenizer::~Tokenizer() = default;
std::vector<int> Tokenizer::encode(string_view text, bool add_bos) const {
    require(text.size() < INT32_MAX && fp4::text::utf8_valid(text), "Input must be UTF-8");
    std::vector<int> out;
    if (add_bos)
        out.push_back(bos);
    std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> data(
        pcre2_match_data_create_from_pattern(d->re.get(), nullptr), pcre2_match_data_free);
    require(bool(data), "Cannot allocate tokenizer matcher");
    auto normal = [&](string_view input) {
        for (size_t p = 0; p < input.size();) {
            int rc = pcre2_match(d->re.get(), reinterpret_cast<PCRE2_SPTR>(input.data()), input.size(), p,
                                 PCRE2_NO_UTF_CHECK, data.get(), nullptr);
            auto match = pcre2_get_ovector_pointer(data.get());
            require(rc >= 1 && match[0] == p && match[1] > p, "Pre-tokenizer split failed");
            d->bpe(input.substr(p, match[1] - p), out);
            p = match[1];
        }
    };
    size_t begin = 0;
    for (size_t i = 0; (i = text.find("<|", i)) != string_view::npos;) {
        auto tail = text.substr(i, d->max_special);
        auto end = tail.find("|>");
        if (end != string_view::npos) {
            auto it = d->special.find(tail.substr(0, end + 2));
            if (it != d->special.end()) {
                normal(text.substr(begin, i - begin));
                out.push_back(it->second);
                i += end + 2;
                begin = i;
                continue;
            }
        }
        i += 2;
    }
    normal(text.substr(begin));
    return out;
}
string_view Tokenizer::bytes(int id) const {
    return d->pieces.at(id);
}
string Tokenizer::decode(std::span<const int> ids, bool skip_special) const {
    string buf, out;
    for (int id : ids)
        if (!skip_special || id < bos)
            buf += bytes(id);
    fp4::text::utf8_sanitize(buf, out);
    return out;
}
} // namespace glimmer
