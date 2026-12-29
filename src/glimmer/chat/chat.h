#pragma once
#include "src/glimmer/json.h"
#include <functional>
#include <vector>

namespace glimmer {
enum class Template { meta, spark };
enum class JsonStyle { huggingface, jinja };
struct Prompt {
    string text, recipient;
};
Prompt render(Value request, Template mode = Template::spark, bool generate = true,
              JsonStyle style = JsonStyle::huggingface, string_view default_date = {},
              std::vector<string_view>* image_urls = nullptr);
Value function(Value tool);
Value declared_tool(Value tools, string_view name);
inline bool tools_disabled(Value choice) {
    return choice.as_string() == "none" || choice["type"].as_string() == "none";
}

enum class Kind { reasoning, commentary, content, tool };
struct Piece {
    Kind kind;
    string text, name;
};
// Canonical assistant history for clients that omit the private thought.
string visible_reply(string text, const std::vector<Piece>& calls);
class Reply {
  public:
    using Emit = std::function<void(const Piece&)>;
    Reply(Value tools, string initial, Emit emit);
    void feed(string_view bytes);
    void finish();
    bool in_reasoning() const { return !header && recipient == "self"; }
    bool visible() const { return !header && (recipient == "user" || recipient == "commentary"); }
    bool done() const { return ended; }

  private:
    void flush(bool last);
    void close();
    Value tools;
    string recipient, pending, body;
    Emit emit;
    bool header = false, ended = false;
};
} // namespace glimmer
