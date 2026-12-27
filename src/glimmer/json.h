#pragma once
#include "src/json/json.h"
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace glimmer {
using fp4::json::Value;
using std::string;
using std::string_view;
namespace fs = std::filesystem;

inline void require(bool ok, string_view why) {
    if (!ok)
        throw std::invalid_argument(string(why));
}
inline string str(Value v, string_view fallback = {}) {
    return string(v.is_string() ? v.as_string() : fallback);
}
inline string dump(Value v, bool ascii = false) {
    string out;
    require(fp4::json::dump(v, out, {.ensure_ascii = ascii}) == fp4::json::Errc::ok, "JSON encoding failed");
    return out;
}
inline string quote(string_view text) {
    return dump(Value::string(text));
}

struct JsonFile {
    string text;
    fp4::json::Document doc;
    explicit JsonFile(const fs::path& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        auto n = f.tellg();
        require(n >= 0 && n < 256 * 1024 * 1024, "Cannot read " + path.string());
        text.resize(n);
        f.seekg(0);
        require(f.read(text.data(), n) && doc.parse(text, {.max_nodes = 4000000}), "Invalid " + path.string());
    }
    const Value& root() const { return doc.root(); }
};
} // namespace glimmer
