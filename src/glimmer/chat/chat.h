#pragma once
#include "src/glimmer/json.h"
#include <functional>

namespace glimmer {
enum class Template { meta, spark };
enum class JsonStyle { huggingface, jinja };
struct Prompt {
    string text, recipient;
};
Prompt render(Value request, Template mode = Template::spark, bool generate = true,
              JsonStyle style = JsonStyle::huggingface, string_view default_date = {});
Value function(Value tool);

enum class Kind { reasoning, commentary, content, tool };
struct Piece {
    Kind kind;
    string text, name;
};
class Reply {
  public:
    using Emit = std::function<void(const Piece&)>;
    Reply(Value tools, string initial, Emit emit);
    void feed(string_view bytes);
    void finish();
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
