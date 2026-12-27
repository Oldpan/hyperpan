#include "output.h"
#include "src/server/util.h"
#include "src/text/utf8.h"

namespace glimmer {
using fp4::server::JsonOut;
namespace {
string request_id(Api api) {
    return (api == Api::chat ? "chatcmpl-" : "cmpl-") + fp4::server::random_hex(24);
}
string sanitized(string_view bytes) {
    string out;
    fp4::text::utf8_sanitize(bytes, out);
    return out;
}
} // namespace
Output::Output(Api a, fp4::net::Response& r, const Tokenizer& t, Value req, string_view alias, int prompt, bool lp)
    : api(a), res(r), tok(t), stream(req["stream"].as_bool()),
      include_usage(req["stream_options"]["include_usage"].as_bool()), logprobs(lp), model(alias),
      id(request_id(a)), created(int64_t(fp4::server::unix_now())) {
    auto add_stop = [&](Value v) {
        require(v.is_string() && !v.as_string().empty(), "Invalid stop sequence");
        stops.emplace_back(v.as_string());
    };
    for (auto key : {"stop", "stop_sequences"}) {
        auto value = req[key];
        if (value.is_array()) {
            for (auto v : value.items())
                add_stop(v);
        } else if (!value.is_null())
            add_stop(value);
    }
    if (api == Api::messages)
        messages = fp4::server::make_anthropic_writer(model, prompt);
    res.header("X-Request-Id", messages ? messages->id() : id);
    if (stream)
        res.begin_events();
    if (messages) {
        string buf;
        messages->begin(buf);
        if (stream)
            res.write(buf);
    } else if (stream && api == Api::chat)
        event(R"({"role":"assistant","content":""})");
}
void Output::record(Draw draw) {
    if (logprobs && !messages)
        pending.push_back(std::move(draw));
}
string Output::lp() {
    if (!logprobs || draws.empty())
        return "null";
    string text;
    JsonOut j(text);
    j.obj();
    if (api == Api::completions) {
        j.key("tokens").arr();
        for (auto& d : draws)
            j.str(sanitized(tok.bytes(d.id)));
        j.end_arr().key("token_logprobs").arr();
        for (auto& d : draws)
            j.number(d.logp);
        j.end_arr().key("text_offset").arr();
        for (auto& d : draws) {
            j.integer(offset);
            offset += tok.bytes(d.id).size();
        }
        j.end_arr().key("top_logprobs").arr();
        for (auto& d : draws) {
            j.obj();
            for (auto [token, p] : d.top)
                j.kv_num(sanitized(tok.bytes(token)), p);
            j.end_obj();
        }
        j.end_arr();
    } else {
        auto entry = [&](int token, double p) {
            auto bytes = tok.bytes(token);
            j.obj().kv("token", sanitized(bytes)).kv_num("logprob", p).key("bytes").arr();
            for (unsigned char c : bytes)
                j.integer(c);
            j.end_arr();
        };
        j.key("content").arr();
        for (auto& d : draws) {
            entry(d.id, d.logp);
            j.key("top_logprobs").arr();
            for (auto [token, p] : d.top) {
                entry(token, p);
                j.end_obj();
            }
            j.end_arr().end_obj();
        }
        j.end_arr();
    }
    j.end_obj();
    if (stream)
        draws.clear();
    return text;
}

void Output::event(string_view delta, string_view reason, string_view usage) {
    string text;
    JsonOut j(text);
    j.obj()
        .kv("id", id)
        .kv("model", model)
        .kv_int("created", created)
        .kv("object", api == Api::completions ? "text_completion"
                      : stream                ? "chat.completion.chunk"
                                              : "chat.completion")
        .key("choices")
        .arr();
    if (!stream || usage.empty()) {
        j.obj().kv_int("index", 0);
        if (api == Api::completions)
            j.kv("text", stream ? delta : string_view(content));
        else if (stream)
            j.key("delta").raw(delta.empty() ? "{}" : delta);
        else {
            j.key("message").obj().kv("role", "assistant");
            if (content.empty() && !calls.empty())
                j.kv_null("content");
            else
                j.kv("content", content);
            if (!reasoning.empty())
                j.kv("reasoning_content", reasoning);
            if (!calls.empty()) {
                j.key("tool_calls").arr();
                for (auto& call : calls)
                    j.raw(call);
                j.end_arr();
            }
            j.end_obj();
        }
        j.key("logprobs").raw(lp()).key("finish_reason");
        if (reason.empty())
            j.null();
        else
            j.str(reason);
        j.end_obj();
    }
    j.end_arr();
    if (!usage.empty())
        j.key("usage").raw(usage);
    else if (stream && include_usage)
        j.kv_null("usage");
    j.end_obj();
    if (stream)
        res.event(text);
    else
        res.send(200, "application/json", text);
}
void Output::fail(string_view message) {
    if (!stream)
        throw std::runtime_error(string(message));
    string body;
    if (messages) {
        messages->failed(body, message);
        res.write(body);
    } else {
        JsonOut(body)
            .obj()
            .key("error")
            .obj()
            .kv("type", "server_error")
            .kv("message", message)
            .end_obj()
            .end_obj();
        res.event("error", body);
    }
    res.abort();
}
// Hold the shortest suffix that could still complete a stop. Keep the
// corresponding token records until their complete visible bytes are sent.
void Output::flush(bool final) {
    if (held.empty() || done())
        return;
    size_t emit = held.size(), first = string::npos;
    for (auto& stop : stops) {
        auto pos = held.find(stop);
        if (pos < first) {
            first = pos;
            stopped = stop;
        }
        if (!final) {
            for (size_t n = std::min(stop.size() - 1, held.size()); n; --n)
                if (held.ends_with(string_view(stop).substr(0, n))) {
                    emit = std::min(emit, held.size() - n);
                    break;
                }
        }
    }
    if (done())
        emit = first;
    size_t bytes = 0;
    while (!pending.empty()) {
        auto n = tok.bytes(pending.front().id).size();
        if (bytes + n > emit)
            break;
        bytes += n;
        draws.push_back(std::move(pending.front()));
        pending.pop_front();
    }
    if (!pending.empty() && !done() && !final) {
        emit = bytes;
        while (emit && !fp4::text::utf8_valid(string_view(held).substr(0, emit))) {
            emit -= tok.bytes(draws.back().id).size();
            pending.push_front(std::move(draws.back()));
            draws.pop_back();
        }
    }
    if (emit)
        send({Kind::content, held.substr(0, emit), {}});
    held.erase(0, emit);
    if (final || done())
        pending.clear();
}
void Output::put(const Piece& piece) {
    if (done())
        return;
    if (piece.kind == Kind::content || piece.kind == Kind::commentary) {
        held += piece.text;
        flush(false);
    } else {
        flush(true);
        if (!done())
            send(piece);
    }
}
void Output::send(const Piece& piece) {
    string buf;
    bool thought = piece.kind == Kind::reasoning;
    if (piece.kind == Kind::tool) {
        size_t index = calls.size();
        auto call_id = (messages ? "toolu_" : "call_") + fp4::server::random_hex(20);
        if (messages) {
            messages->call_start(buf, index, call_id, piece.name);
            messages->call_args(buf, index, piece.text);
            messages->call_end(buf, index, true, {});
        } else {
            JsonOut j(buf);
            j.obj();
            if (stream)
                j.kv_int("index", index);
            j.kv("id", call_id)
                .kv("type", "function")
                .key("function")
                .obj()
                .kv("name", piece.name)
                .kv("arguments", piece.text)
                .end_obj()
                .end_obj();
            if (stream)
                event("{\"tool_calls\":[" + buf + "]}");
        }
        calls.push_back(buf);
    } else if (messages)
        messages->text(buf, thought, piece.text);
    else {
        (thought ? reasoning : content) += piece.text;
        if (stream) {
            if (api == Api::completions)
                event(piece.text);
            else {
                JsonOut(buf).obj().kv(thought ? "reasoning_content" : "content", piece.text).end_obj();
                event(buf);
            }
        }
    }
    if (stream && messages && !buf.empty())
        res.write(buf);
}
void Output::finish(fp4::server::EndInfo info) {
    flush(true);
    if (done()) {
        info.reason = "stop";
        info.stop_sequence = true;
        info.stop_text = stopped;
    }
    if (has_calls())
        info.reason = "tool_calls";
    if (messages) {
        string buf;
        messages->finish(buf, info);
        if (stream)
            res.write(buf);
        else
            res.send(200, "application/json", messages->body(info));
        return;
    }
    string usage;
    JsonOut(usage)
        .obj()
        .kv_int("prompt_tokens", info.prompt_tokens)
        .kv_int("completion_tokens", info.completion_tokens)
        .kv_int("total_tokens", info.prompt_tokens + info.completion_tokens)
        .key("prompt_tokens_details")
        .obj()
        .kv_int("cached_tokens", info.cached_tokens)
        .end_obj()
        .key("completion_tokens_details")
        .obj()
        .kv_int("reasoning_tokens", info.reasoning_tokens)
        .end_obj()
        .end_obj();
    if (stream) {
        event({}, info.reason);
        if (include_usage)
            event({}, {}, usage);
        res.event("[DONE]");
    } else
        event({}, info.reason, usage);
}
} // namespace glimmer
