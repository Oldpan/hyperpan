#pragma once
#include "output.h"
#include "src/glimmer/engine/engine.h"
#include "src/server/util.h"
#include "src/text/utf8.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <ctime>
#include <iostream>
#include <mutex>
#include <thread>

namespace glimmer {
namespace {
using fp4::net::Method;
using fp4::net::Request;
using fp4::net::Response;
using fp4::server::JsonOut;
volatile std::sig_atomic_t stopping = 0;
void shutdown_signal(int) {
    stopping = 1;
}
string today() {
    char date[16]{};
    auto now = std::time(nullptr);
    std::tm local{};
    localtime_r(&now, &local);
    std::strftime(date, sizeof date, "%Y-%m-%d", &local);
    return date;
}
struct Config {
    fs::path dir = "/ai/models/llm/Muse-Glimmer-1.5-30B-NVFP4";
    string alias = "Muse-Glimmer-1.5";
    fp4::net::Config net{.port = 8888};
    Options options;
};
Config parse(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        string_view opt = argv[i];
        auto value = [&]() {
            require(++i < argc, "Missing value for " + string(opt));
            return string(argv[i]);
        };
        if (opt == "--host")
            cfg.net.address = value();
        else if (opt == "--alias")
            cfg.alias = value();
        else if (opt == "--model" || opt == "--model-dir")
            cfg.dir = value();
        else if (opt == "--port") {
            int port = std::stoi(value());
            require(port > 0 && port <= 65535, "Invalid port");
            cfg.net.port = port;
        } else if (opt == "--ctx")
            cfg.options.ctx = std::stoi(value());
        else if (opt == "--slots")
            cfg.options.slots = std::stoi(value());
        else if (opt == "--kv-gib")
            cfg.options.kv_gib = std::stod(value());
        else if (opt == "--kv-bf16")
            cfg.options.bf16 = true;
        else if (opt == "--prefill-w4a16")
            cfg.options.w4a16_prefill = true;
        else if (opt == "--no-graph")
            cfg.options.graph = false;
        else if (opt == "--help") {
            std::cout << "hyperpan-glimmer [--model-dir DIR] [--host 127.0.0.1] [--port 8888] [--alias "
                         "Muse-Glimmer-1.5] "
                         "[--ctx 1048576] [--slots 1] [--kv-gib GiB] [--kv-bf16] [--prefill-w4a16] [--no-graph]\n";
            std::exit(0);
        } else
            throw std::invalid_argument("Unknown option " + string(opt));
    }
    cfg.options.kv_bytes();
    return cfg;
}
struct Prefix {
    std::vector<int> tokens;
    string salt;
    uint64_t last = 0;
    int high_water_mark = 0;
    int match(std::span<const int> ids, string_view key) const {
        if (salt != key)
            return 0;
        auto [a, b] = std::ranges::mismatch(ids.first(ids.size() - 1), tokens);
        int count = int(a - ids.begin());
        // The earliest key required for continuation must still reside in the sliding ring.
        if (high_water_mark > count + page * ring - window)
            return 0;
        return count;
    }
};
void error(Response& r, int status, string_view what) {
    string body;
    JsonOut(body)
        .obj()
        .key("error")
        .obj()
        .kv("message", what)
        .kv("type", status == 400 ? "invalid_request_error" : "server_error")
        .end_obj()
        .end_obj();
    r.send(status, "application/json", body);
}
string clean(string_view s) {
    string out;
    fp4::text::utf8_sanitize(s, out);
    return out;
}
template <class Backend> struct Service {
    Config config;
    Tokenizer tok;
    Backend engine;
    std::mutex mutex;
    std::vector<Prefix> prefixes;
    std::atomic<int> active{-1};
    std::atomic<uint64_t> requests{0}, prefilled{0}, generated{0}, hits{0};
    explicit Service(Config cfg)
        : config(std::move(cfg)), tok(config.dir), engine(config.dir, config.options),
          prefixes(config.options.slots) {}
    void info(Request& r, Response& res) {
        string body;
        auto& o = config.options;
        JsonOut j(body);
        if (r.path == "/v1/models") {
            j.obj()
                .kv("object", "list")
                .key("data")
                .arr()
                .obj()
                .kv("id", config.alias)
                .kv("object", "model")
                .kv("owned_by", "local")
                .kv_int("max_model_len", o.ctx)
                .end_obj()
                .end_arr()
                .end_obj();
        } else if (r.path == "/slots") {
            j.arr();
            for (int i = 0; i < o.slots; ++i)
                j.obj().kv_int("id", i).kv_int("n_ctx", o.ctx).kv_bool("is_processing", active == i).end_obj();
            j.end_arr();
        } else if (r.path == "/metrics") {
            body = "glimmer_requests_total " + std::to_string(requests.load()) + "\n" +
                   "glimmer_prompt_tokens_total " + std::to_string(prefilled.load()) + "\n" +
                   "glimmer_cached_tokens_total " + std::to_string(hits.load()) + "\n" +
                   "glimmer_completion_tokens_total " + std::to_string(generated.load()) + "\n" +
                   "glimmer_kv_bytes " + std::to_string(o.kv_bytes()) + "\n";
            res.send(200, "text/plain; version=0.0.4", body);
            return;
        } else {
            j.obj()
                .kv("status", "ok")
                .kv("model", config.alias)
                .kv_int("max_context", o.ctx)
                .kv_int("slots", o.slots)
                .kv("kv", o.bf16 ? "bf16" : "fp8")
                .kv_int("graph_nodes", engine.graph_nodes())
                .kv_bool("images", false)
                .kv_bool("loaded", true)
                .end_obj();
        }
        res.send(200, "application/json", body);
    }
    void generate(Request& request, Response& res) {
        fp4::json::Document doc, translated;
        string text;
        require(doc.parse({request.body.data(), request.body.size()}) && doc.root().is_object(),
                "Expected JSON object");
        auto req = doc.root();
        Api api = request.path == "/v1/messages"      ? Api::messages
                  : request.path == "/v1/completions" ? Api::completions
                                                      : Api::chat;
        if (api == Api::messages) {
            fp4::server::DialectError err;
            if (!fp4::server::anthropic_to_chat(req, text, err))
                throw std::invalid_argument(err.message);
            require(translated.parse(text), "Invalid Messages request");
            req = translated.root();
        }
        const bool raw = api == Api::completions;
        string recipient;
        std::vector<int> prompt;
        if (raw) {
            auto input = req["prompt"];
            if (input.is_array()) {
                for (auto v : input.items()) {
                    require(v.is_int64(), "Expected a single token sequence");
                    prompt.push_back(integer(v, 0, 0, vocab - 1));
                }
            } else {
                require(input.is_string(), "Missing completion prompt");
                prompt = tok.encode(input.as_string(), !input.as_string().starts_with("<|begin_of_text|>"));
            }
        } else {
            require(req["messages"].size() > 0, "Missing messages");
            require(req["tools"].is_null() || req["tools"].is_array(), "Invalid tools");
            for (auto msg : req["messages"].items())
                for (auto part : msg["content"].items()) {
                    auto type = part["type"].as_string();
                    require(part["text"].is_string() &&
                                (type == "text" || type == "input_text" || type == "output_text"),
                            "Only text input is supported");
                }
            auto chat = render(req, Template::spark, true, JsonStyle::huggingface, today());
            recipient = chat.recipient;
            auto choice = req["tool_choice"];
            auto forced =
                (choice["type"].as_string() == "tool" ? choice["name"] : choice["function"]["name"]).as_string();
            require(!forced.empty() ||
                        (choice["type"].as_string() != "tool" && choice["type"].as_string() != "function"),
                    "Missing tool name");
            if (!forced.empty()) {
                bool known = declared_tool(req["tools"], forced).is_object() && !tools_disabled(choice);
                require(known && forced.find_first_of("<|\n\r") == string_view::npos, "Unknown tool choice");
                chat.text.resize(chat.text.size() - recipient.size() - string_view("<|message|>").size());
                recipient = forced;
                chat.text += recipient + "<|message|>";
            }
            prompt = tok.encode(chat.text);
        }
        int ctx = config.options.ctx;
        require(!prompt.empty() && prompt.size() < size_t(ctx), "Prompt exceeds context");
        int max_tokens = integer(
            req.find("max_completion_tokens") ? req["max_completion_tokens"] : req["max_tokens"], 512, 1, ctx);
        max_tokens = std::min(max_tokens, ctx - int(prompt.size()));
        Sampler sampler(req);
        require(req["cache_salt"].is_null() || req["cache_salt"].is_string(), "cache_salt must be a string");
        require(req["cache_prompt"].is_null() || req["cache_prompt"].is_bool(), "cache_prompt must be a boolean");
        bool cache = req["cache_prompt"].is_null() || req["cache_prompt"].as_bool();
        auto salt = str(req["cache_salt"]);
        std::unique_lock lock(mutex);
        if (res.cancelled() || stopping)
            return;
        auto serial = ++requests;
        int slot = 0, matched = 0;
        for (int i = 0; i < config.options.slots; ++i) {
            int n = cache ? prefixes[i].match(prompt, salt) : 0;
            if (n > matched || (n == matched && prefixes[i].last < prefixes[slot].last)) {
                slot = i;
                matched = n;
            }
        }
        active = slot;
        struct Active {
            std::atomic<int>& index;
            ~Active() { index = -1; }
        } reset{active};
        auto& prefix = prefixes[slot];
        if (!matched)
            prefix.high_water_mark = 0;
        prefix.tokens.clear(); // a failed or cancelled launch must not advertise a stale prefix
        auto cancelled = [&] { return res.cancelled() || stopping; };
        auto logits = engine.run(slot, matched, std::span(prompt).subspan(matched), {.cancelled = cancelled});
        if (cancelled()) {
            res.abort();
            return;
        }
        hits += matched;
        prefilled += prompt.size() - matched;
        int prompt_n = prompt.size();
        Output out(api, res, tok, req, config.alias, prompt_n, sampler.logprobs);
        try {
            int n = 0, thought = 0;
            Reply parser(tools_disabled(req["tool_choice"]) ? Value{} : req["tools"], recipient,
                         [&](const Piece& piece) { out.put(piece); });
            string buffer;
            bool ended = false;
            for (; n < max_tokens;) {
                if (cancelled()) {
                    if (stopping)
                        out.fail("Server shutting down");
                    else
                        res.abort();
                    return;
                }
                auto draw = sampler.next(logits);
                int token = draw.id;
                ++n;
                ++generated;
                auto bytes = tok.bytes(token);
                ended = (token == eot || token == eos);
                if (token < bos && !raw && parser.in_reasoning())
                    ++thought;
                if (token < bos && (raw || parser.visible()))
                    out.record(std::move(draw));
                if (raw) {
                    if (!ended)
                        buffer += bytes;
                    if (!buffer.empty() && (fp4::text::utf8_valid(buffer) || ended || n == max_tokens)) {
                        out.put({Kind::content, clean(buffer), {}});
                        buffer.clear();
                    }
                } else {
                    parser.feed(bytes);
                    ended |= parser.done();
                }
                if (ended || out.done() || n == max_tokens)
                    break;
                logits = engine.run(slot, prompt.size(), {&token, 1});
                prompt.push_back(token);
            }
            if (!raw)
                parser.finish();
            if (cache) {
                int end = std::max(prefix.high_water_mark, int(prompt.size()));
                prefix = {std::move(prompt), std::move(salt), serial, end};
            }
            out.finish({.reason = ended ? "stop" : "length",
                        .prompt_tokens = prompt_n,
                        .cached_tokens = matched,
                        .completion_tokens = n,
                        .reasoning_tokens = thought});
        } catch (const std::exception& e) {
            out.fail(e.what());
        }
    }
};
} // namespace
template <class Backend> int serve(int argc, char** argv) {
    std::signal(SIGINT, shutdown_signal);
    std::signal(SIGTERM, shutdown_signal);
    auto t0 = fp4::server::mono_ms();
    Service<Backend> service(parse(argc, argv));
    fp4::net::Server server(service.config.net);
    for (auto path : {"/v1/models", "/health", "/props", "/slots", "/metrics"})
        server.route(Method::kGet, path, [&](Request& r, Response& s) { service.info(r, s); });
    for (auto path : {"/v1/completions", "/v1/chat/completions", "/v1/messages"})
        server.route(Method::kPost, path, [&](Request& r, Response& s) {
            try {
                service.generate(r, s);
            } catch (const std::invalid_argument& e) {
                error(s, 400, e.what());
            } catch (const std::exception& e) {
                std::cerr << e.what() << '\n';
                error(s, 500, e.what());
            }
        });
    if (!server.start())
        throw std::runtime_error(server.error());
    std::cerr << "hyperpan-glimmer ready port=" << server.port() << " startup_ms=" << fp4::server::mono_ms() - t0
              << "\n";
    while (!stopping)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    server.stop();
    return 0;
}
} // namespace glimmer
