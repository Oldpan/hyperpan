// A CPU-only script of token IDs to exercise the real HTTP routes, tokenizer,
// cache lookup, incremental parser, sampler and response writers without CUDA.
#include "src/glimmer/server/service.h"

namespace glimmer {
struct Scripted {
  Tokenizer tokenizer;
  std::vector<float> logits = std::vector<float>(vocab, -20.f);
  struct State {
    std::vector<int> ids, reply;
    size_t next = 0;
  };
  std::vector<State> states;
  Scripted(const fs::path &dir, Options opts)
      : tokenizer(dir), states(opts.slots) {}
  size_t graph_nodes() const { return 0; }
  std::span<const float> run(int slot, int pos, std::span<const int> ids,
                             RunOptions = {}) {
    auto &state = states.at(slot);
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
                 city +
                 "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        };
        reply = "Checking.<|eom|><|start|>assistant to=weather<|message|>" +
                call("Paris") +
                "<|eom|><|start|>assistant to=weather<|message|>" +
                call("Tokyo") + "<|eot|>";
      }
      if (prompt.contains("error_fixture"))
        reply = "ok<|eom|>" + string(4200, 'a');
      if (prompt.contains("schema_fixture"))
        reply = prompt.contains("json schema:") ? "schema<|eot|>"
                                                : "missing<|eot|>";
      if (prompt.contains("forced_fixture")) {
        string name = prompt.ends_with(" to=ns.weather<|message|>")
                          ? "ns.weather"
                          : "weather";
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
} // namespace glimmer
int main(int argc, char **argv) try {
  return glimmer::serve<glimmer::Scripted>(argc, argv);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
