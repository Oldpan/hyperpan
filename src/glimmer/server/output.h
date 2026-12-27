#pragma once
#include "sample.h"
#include <deque>
#include "src/glimmer/chat/chat.h"
#include "src/server/writers.h"
#include "src/net/http.h"

namespace glimmer {
using fp4::server::Api;
class Output {
    Api api;
    fp4::net::Response& res;
    const Tokenizer& tok;
    std::unique_ptr<fp4::server::Writer> messages;
    bool stream, include_usage, logprobs;
    string model, id, reasoning, content;
    int64_t created;
    std::vector<string> calls;
    std::vector<Draw> draws;
    size_t offset = 0;
    std::deque<Draw> pending;
    std::vector<string> stops;
    string held, stopped;
    void send(const Piece& piece);
    void flush(bool final);
    string lp();
    void event(string_view delta = {}, string_view reason = {}, string_view usage = {});

  public:
    Output(Api api, fp4::net::Response& res, const Tokenizer& tok, Value req, string_view alias, int prompt,
           bool lp);
    void put(const Piece& piece);
    void fail(string_view message);
    bool done() const { return !stopped.empty(); }
    void record(Draw draw);
    void finish(fp4::server::EndInfo info);
    bool has_calls() const { return !calls.empty(); }
};
} // namespace glimmer
