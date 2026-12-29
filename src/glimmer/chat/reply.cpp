#include "chat.h"
#include "src/text/utf8.h"
#include <optional>
#include <set>

namespace glimmer {
Value declared_tool(Value tools, string_view name) {
    for (auto t : tools.items()) {
        if (t["type"].as_string() == "namespace") {
            for (auto member : t["tools"].items()) {
                auto fn = function(member);
                if (str(t["name"]) + "." + str(fn["name"]) == name)
                    return fn;
            }
        } else if (function(t)["name"].as_string() == name)
            return function(t);
    }
    return {};
}
namespace {
string_view trim(string_view t) {
    auto i = t.find_first_not_of(" \t\r\n");
    if (i == string_view::npos)
        return {};
    return t.substr(i, t.find_last_not_of(" \t\r\n") - i + 1);
}
bool consume(string_view& s, string_view prefix) {
    if (!s.starts_with(prefix))
        return false;
    s.remove_prefix(prefix.size());
    return true;
}
bool consume_name(string_view& s, string& out) {
    if (!consume(s, " name=\""))
        return false;
    auto p = s.find("\">");
    if (!p || p == string_view::npos)
        return false;
    auto attr = s.substr(0, p);
    s.remove_prefix(p + 2);
    while (!attr.empty()) {
        if (consume(attr, "&lt;"))
            out += '<';
        else if (consume(attr, "&gt;"))
            out += '>';
        else if (consume(attr, "&amp;"))
            out += '&';
        else if (consume(attr, "&quot;"))
            out += '"';
        else if (consume(attr, "&#39;"))
            out += '\'';
        else {
            out += attr.front();
            attr.remove_prefix(1);
        }
    }
    return true;
}
string parameter(string_view raw, Value schema) {
    auto type = schema["type"];
    auto matches = [&](string_view t) {
        if (type.as_string() == t)
            return true;
        for (auto v : type.items())
            if (v.as_string() == t)
                return true;
        for (auto key : {"anyOf", "oneOf"})
            for (auto v : schema[key].items())
                if (v["type"].as_string() == t)
                    return true;
        return false;
    };
    if (type.as_string() == "string")
        return quote(raw);
    fp4::json::Document doc;
    if (!doc.parse(raw))
        return quote(raw);
    auto v = doc.root();
    if ((v.is_null() && matches("null")) || (v.is_object() && matches("object")) ||
        (v.is_array() && matches("array")) || (v.is_number() && matches("number")) ||
        (v.is_integer() && matches("integer")) || (v.is_bool() && matches("boolean")) ||
        (type.is_null() && !schema["anyOf"].size() && !schema["oneOf"].size() && !v.is_string()))
        return dump(v);
    return quote(raw);
}
// ATEM is deliberately not XML. Only attributes use entities. Preserve parameter
// bytes including leading/trailing spaces, raw angle brackets and newlines.
std::optional<Piece> invoke(string_view text, Value tools, string_view recipient) {
    auto s = trim(text);
    if (!consume(s, "<atem:function_calls>"))
        return {};
    s = trim(s);
    string name;
    if (!consume(s, "<atem:invoke") || !consume_name(s, name))
        return {};
    auto fn = declared_tool(tools, name);
    if (fn.is_object()) {
        if (recipient != "tool" && recipient != name)
            return {};
    } else {
        // Some flat-tool calls repeat the name as a namespace. A real
        // declaration above always wins, even for a namespace named X.X.
        auto dot = name.find('.');
        if (!dot || dot == string::npos || name.compare(0, dot, name, dot + 1) != 0)
            return {};
        auto flat = name.substr(0, dot);
        if (recipient != "tool" && recipient != name && recipient != flat)
            return {};
        // A dot-free name can only resolve to a non-namespace function.
        fn = declared_tool(tools, flat);
        if (!fn.is_object())
            return {};
        name = std::move(flat);
    }
    auto properties = fn["parameters"]["properties"];
    string args = "{";
    std::set<string> keys;
    s = trim(s);
    while (consume(s, "<atem:parameter")) {
        string key;
        if (!consume_name(s, key) || !keys.insert(key).second)
            return {};
        auto end = s.find("</atem:parameter>");
        if (end == string_view::npos)
            return {};
        if (args.size() > 1)
            args += ", ";
        args += quote(key) + ": " + parameter(s.substr(0, end), properties[key]);
        s.remove_prefix(end);
        consume(s, "</atem:parameter>");
        s = trim(s);
    }
    if (!consume(s, "</atem:invoke>") || trim(s) != "</atem:function_calls>")
        return {};
    return Piece{Kind::tool, args + "}", name};
}
} // namespace
Reply::Reply(Value schemas, string initial, Emit sink)
    : tools(schemas), recipient(std::move(initial)), emit(std::move(sink)), header(recipient.empty()) {
}
void Reply::flush(bool last) {
    if (recipient != "self" && recipient != "commentary" && recipient != "user")
        return;
    size_t n = 0;
    while (n < body.size()) {
        size_t len = 0;
        auto seq = fp4::text::detail::utf8_sequence(reinterpret_cast<const uint8_t*>(body.data() + n),
                                                    body.size() - n, &len);
        if (seq == fp4::text::detail::Seq::kIncomplete)
            break;
        n += len;
    }
    if (last)
        n = body.size();
    if (!n)
        return;
    string text;
    fp4::text::utf8_sanitize(string_view(body).substr(0, n), text);
    emit({recipient == "self"         ? Kind::reasoning
          : recipient == "commentary" ? Kind::commentary
                                      : Kind::content,
          text,
          {}});
    body.erase(0, n);
}
void Reply::close() {
    flush(true);
    if (!body.empty()) {
        if (auto call = invoke(body, tools, recipient))
            emit(*call);
        else {
            string text;
            fp4::text::utf8_sanitize(body, text);
            emit({Kind::content, text, {}});
        }
    }
    body.clear();
}
void Reply::feed(string_view bytes) {
    if (ended)
        return;
    pending += bytes;
    while (!pending.empty()) {
        if (header) {
            constexpr string_view marker = "<|message|>";
            auto sep = pending.find(marker);
            if (sep == string::npos) {
                if (pending.find("<|eot|>") != string::npos || pending.find("<|end_of_text|>") != string::npos)
                    ended = true;
                if (pending.size() > 4096)
                    throw std::runtime_error("Reply header too long");
                return;
            }
            auto h = trim(string_view(pending).substr(0, sep));
            consume(h, "<|start|>");
            consume(h, "assistant");
            h = trim(h);
            recipient = consume(h, "to=") ? string(trim(h)) : "user";
            pending.erase(0, sep + marker.size());
            header = false;
            continue;
        }
        auto at = pending.find('<');
        if (at) {
            auto n = std::min(at, pending.size());
            body.append(pending, 0, n);
            pending.erase(0, n);
            flush(false);
            continue;
        }
        bool matched = false;
        for (string_view tag : {"<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>"}) {
            if (tag.starts_with(pending) && tag.size() > pending.size())
                return;
            if (!pending.starts_with(tag))
                continue;
            close();
            pending.erase(0, tag.size());
            if (tag == "<|eot|>" || tag == "<|end_of_text|>") {
                ended = true;
                return;
            }
            header = true;
            matched = true;
            break;
        }
        if (!matched) {
            body += '<';
            pending.erase(0, 1);
            flush(false);
        }
    }
}
void Reply::finish() {
    if (ended)
        return;
    if (!header) {
        body += pending;
        close();
    }
    ended = true;
}
} // namespace glimmer
