#pragma once
#include "output.h"
#include "scheduler.h"
#include "src/glimmer/engine/engine.h"
#include "src/server/util.h"
#include "src/text/utf8.h"
#include <algorithm>
#include <atomic>
#include <charconv>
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
    VisionLimits vision;
};
Config parse(int argc, char** argv) {
    Config cfg;
    cfg.options.mempool_warm_mib = 2048;
    for (int i = 1; i < argc; ++i) {
        string_view opt = argv[i];
        auto value = [&]() {
            require(++i < argc, "Missing value for " + string(opt));
            return string(argv[i]);
        };
        auto positive = [&](int max) {
            auto arg = value();
            int n = 0;
            auto [end, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), n);
            require(ec == std::errc{} && end == arg.data() + arg.size() && n > 0 && n <= max,
                    "Invalid value for " + string(opt));
            return n;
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
        else if (opt == "--drafter")
            cfg.options.drafter = value();
        else if (opt == "--vision" || opt == "--no-vision")
            cfg.options.vision = opt == "--vision";
        else if (opt == "--vision-max-images")
            cfg.vision.images = positive(64);
        else if (opt == "--vision-image-tokens")
            cfg.vision.tokens = positive(vision::max_total);
        else if (opt == "--vision-max-image-bytes")
            cfg.vision.bytes = positive(vision::request_bytes);
        else if (opt == "--no-draft")
            cfg.options.drafter.clear();
        else if (opt == "--copy-wide") {
            cfg.options.copy_wide = std::stoi(value());
            require(cfg.options.copy_wide >= 0 && cfg.options.copy_wide <= 128, "Invalid copy width");
        } else if (opt == "--copy-corpus") {
            cfg.options.copy_corpus = std::stoi(value());
            require(cfg.options.copy_corpus >= 0 && cfg.options.copy_corpus <= 4096, "Invalid corpus size");
        } else if (opt == "--read-ahead" || opt == "--no-read-ahead")
            cfg.options.read_ahead = opt == "--read-ahead";
        else if (opt == "--agent-slice-ms") {
            cfg.options.agent_slice_ms = std::stoi(value());
            require(cfg.options.agent_slice_ms >= 0 && cfg.options.agent_slice_ms <= 60000,
                    "Invalid prefill slice");
        } else if (opt == "--profile-rounds")
            cfg.options.profile = true;
        else if (opt == "--mempool-warm-mib")
            cfg.options.mempool_warm_mib = std::stoi(value());
        else if (opt == "--kv-on-demand")
            cfg.options.kv_on_demand = true;
        else if (opt == "--no-kv-on-demand")
            cfg.options.kv_on_demand = false;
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
                         "[--ctx 1048576] [--slots 1] [--kv-on-demand | --no-kv-on-demand] [--kv-gib GiB] "
                         "[--kv-bf16] [--prefill-w4a16] [--no-graph] [--vision | --no-vision] "
                         "[--vision-max-images 50] [--vision-image-tokens 65536] "
                         "[--vision-max-image-bytes 67108864] "
                         "[--drafter PATH | --no-draft] [--copy-wide 128] [--copy-corpus MiB] "
                         "[--read-ahead | --no-read-ahead] [--agent-slice-ms 650] [--mempool-warm-mib 2048] "
                         "[--profile-rounds]\n";
            std::exit(0);
        } else
            throw std::invalid_argument("Unknown option " + string(opt));
    }
    cfg.options.kv_bytes();
    return cfg;
}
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
    Scheduler<Backend> scheduler;
    explicit Service(Config cfg)
        : config(std::move(cfg)), tok(config.dir), engine(config.dir, config.options),
          scheduler(engine, config.options) {}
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
            for (int i = 0; i < o.slots; ++i) {
                auto& a = scheduler.stats[i];
                j.obj()
                    .kv_int("id", i)
                    .kv_int("n_ctx", o.ctx)
                    .kv_bool("is_processing", a.active)
                    .kv_int("drafts_offered", a.drafts_offered)
                    .kv_int("drafts_accepted", a.drafts_accepted)
                    .kv_int("draft_len", a.draft_len)
                    .kv_int("rounds", a.rounds)
                    .kv_int("graph_launches", a.graph_launches)
                    .kv_int("cache_reused", a.cache_reused)
                    .end_obj();
            }
            j.end_arr();
        } else if (r.path == "/metrics") {
            auto metric = [&](string name, uint64_t n) {
                body += "glimmer_" + name + " " + std::to_string(n) + "\n";
            };
            const auto& t = scheduler.total;
            metric("requests_total", scheduler.requests);
            metric("prompt_tokens_total", scheduler.prefilled);
            metric("cached_tokens_total", t.cache_reused);
            metric("completion_tokens_total", scheduler.generated);
            metric("kv_bytes", o.kv_bytes());
            if constexpr (requires { engine.mapped_bytes(); })
                metric("kv_mapped_bytes", engine.mapped_bytes());
            metric("cache_reused", t.cache_reused);
            metric("vision_encoded_images_total", scheduler.vision_encoded);
            metric("vision_cached_images_total", scheduler.vision_cached);
            metric("vision_encoded_tokens_total", scheduler.vision_tokens);
            if constexpr (requires { engine.feature_bytes(); })
                metric("vision_feature_bytes", engine.feature_bytes());
            metric("drafts_offered", t.drafts_offered);
            metric("drafts_accepted", t.drafts_accepted);
            metric("draft_len", t.draft_len);
            metric("rounds", t.rounds);
            metric("graph_launches", t.graph_launches);
            const auto& c = scheduler.copy_stats;
            metric("copy_rounds", c.rounds);
            metric("copy_offered", c.offered);
            metric("copy_accepted", c.accepted);
            metric("copy_second_pass", c.second_pass);
            metric("copy_view_accepted", c.view_accepted);
            metric("prediction_accepted", c.prediction_accepted);
            metric("edit_accepted", c.edit_accepted);
            metric("corpus_added", c.corpus_added);
            metric("corpus_accepted", c.corpus_accepted);
            metric("prefill_batches", scheduler.prefill_batches);
            metric("batched_prompts", scheduler.batched_prompts);
            metric("shared_prompt_tokens", scheduler.shared_tokens);
            metric("read_ahead_started", scheduler.ahead_started);
            metric("read_ahead_completed", scheduler.ahead_completed);
            metric("read_ahead_hits", scheduler.ahead_hits);
            metric("read_ahead_cancelled", scheduler.ahead_cancelled);
            metric("read_ahead_errors", scheduler.ahead_errors);
            metric("read_ahead_tokens", scheduler.ahead_tokens);
            metric("snapshot_saves", scheduler.saves);
            metric("snapshot_restores", scheduler.restores);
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
                .kv_bool("draft", !o.drafter.empty())
                .kv_bool("images", o.vision)
                .kv_bool("loaded", true)
                .end_obj();
        }
        res.send(200, "application/json", body);
    }
    void generate(Request& request, Response& res) {
        scheduler.interrupt_idle();
        fp4::json::Document doc, translated;
        string text;
        require(doc.parse({request.body.data(), request.body.size()}) && doc.root().is_object(),
                "Expected JSON object");
        auto req = doc.root();
        Api api = request.path == "/v1/messages"      ? Api::messages
                  : request.path == "/v1/completions" ? Api::completions
                                                      : Api::chat;
        if (api == Api::messages) {
            // Translation can collapse a billing system header or promote
            // a nested tool_result into its own role. Check the wire role
            // before either transformation can hide an invalid image.
            auto check_role = [](Value content) {
                auto parts = content.is_object() ? std::span<const Value>(&content, 1) : content.items();
                for (auto part : parts) {
                    auto type = part["type"].as_string();
                    require(type != "image" && type != "image_url" && type != "input_image" &&
                                type != "tool_result", "Images and tool results require a user or tool message");
                }
            };
            check_role(req["system"]);
            for (auto msg : req["messages"].items()) {
                auto role = msg["role"].as_string();
                if (role != "user" && role != "tool")
                    check_role(msg["content"]);
            }
            fp4::server::DialectError err;
            if (!fp4::server::anthropic_to_chat(req, text, err))
                throw std::invalid_argument(err.message);
            require(translated.parse(text), "Invalid Messages request");
            req = translated.root();
        }
        const bool raw = api == Api::completions;
        auto stops = req["stop_token_ids"];
        require(stops.is_null() || stops.is_array(), "stop_token_ids must be an array");
        std::vector<int> stop_ids;
        for (auto value : stops.items()) {
            require(value.is_int64(), "Invalid stop token ID");
            stop_ids.push_back(integer(value, 0, 0, vocab - 1));
        }
        auto requested = [&](int id) { return std::ranges::find(stop_ids, id) != stop_ids.end(); };
        const bool stop_eot = !raw || requested(eot);
        string recipient, stripped, visible;
        std::vector<Piece> calls;
        std::vector<int> prompt;
        ImageInputs images;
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
            std::vector<string_view> urls;
            auto chat = render(req, Template::spark, true, JsonStyle::huggingface, today(), &urls);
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
            constexpr string_view thought_header = "<|start|>assistant to=self<|message|>";
            if (urls.empty() && config.options.read_ahead && chat.text.ends_with(thought_header) &&
                req["stop"].is_null() && req["stop_sequences"].is_null() && req["stop_token_ids"].is_null())
                stripped = chat.text.substr(0, chat.text.size() - thought_header.size());
            prompt = tok.encode(chat.text);
            int limit = 0;
            if constexpr (requires { engine.image_limit(); })
                limit = engine.image_limit();
            images.expand(prompt, urls, config.vision, limit, config.options.ctx);
        }
        int ctx = config.options.ctx;
        require(!prompt.empty() && prompt.size() < size_t(ctx), "Prompt exceeds context");
        int max_tokens = integer(
            req.find("max_completion_tokens") ? req["max_completion_tokens"] : req["max_tokens"], 512, 1, ctx);
        max_tokens = std::min(max_tokens, ctx - int(prompt.size()));
        Sampler sampler(req);
        require(doc.root()["cache_salt"].is_null() || doc.root()["cache_salt"].is_string(),
                "cache_salt must be a string");
        require(doc.root()["cache_prompt"].is_null() || doc.root()["cache_prompt"].is_bool(),
                "cache_prompt must be a boolean");
        bool cache = doc.root()["cache_prompt"].is_null() || doc.root()["cache_prompt"].as_bool();
        // Even the empty string is a supplied, private cache key.
        const bool salted = !doc.root()["cache_salt"].is_null();
        auto salt = salted ? "s" + str(doc.root()["cache_salt"]) : string{};
        std::unique_ptr<CopyState> copy;
        if (config.options.copy_wide > 0 && !config.options.drafter.empty() && max_tokens > 1)
            copy = std::make_unique<CopyState>(tok, prompt, req["prediction"], max_tokens, cache && !salted,
                                               !req["response_format"].is_null(), sampler.options().sampled(),
                                               !images.spans.empty());
        int prompt_n = int(prompt.size());
        auto cancelled = [&] { return res.cancelled() || stopping; };
        Output out(api, res, tok, req, config.alias, prompt_n, sampler.logprobs);
        try {
            int n = 0, thought = 0;
            Reply parser(tools_disabled(req["tool_choice"]) ? Value{} : req["tools"], recipient,
                         [&](const Piece& piece) {
                             if (cache && !stripped.empty()) {
                                 if (piece.kind == Kind::content || piece.kind == Kind::commentary)
                                     visible += piece.text;
                                 if (piece.kind == Kind::tool)
                                     calls.push_back(piece);
                             }
                             out.put(piece);
                         });
            string buffer;
            bool ended = false;
            RequestState job{std::move(prompt), std::move(salt), cache, sampler, cancelled, [&](Draw draw) {
                                 int token = draw.id;
                                 ++n;
                                 auto bytes = tok.bytes(token);
                                 ended = token == eos || (stop_eot && token == eot) || requested(token);
                                 if (token < bos && !raw && parser.in_reasoning())
                                     ++thought;
                                 if (token < bos && (raw || parser.visible()))
                                     out.record(std::move(draw));
                                 if (raw) {
                                     if (!ended)
                                         buffer += bytes;
                                     if (!buffer.empty() &&
                                         (fp4::text::utf8_valid(buffer) || ended || n == max_tokens)) {
                                         out.put({Kind::content, clean(buffer), {}});
                                         buffer.clear();
                                     }
                                 } else {
                                     parser.feed(bytes);
                                     ended |= parser.done();
                                 }
                                 return ended || out.done() || n == max_tokens;
                             }};
            // A one-token, uncached request never enters the draft block.
            auto tier = doc.root()["service_tier"].as_string();
            job.watched =
                tier == "priority" || (tier != "flex" && req["stream"].as_bool() && !req["tools"].size());
            job.copy = std::move(copy);
            if (!images.spans.empty()) {
                job.images = std::move(images.tags);
                job.spans = images.spans;
                job.release_images = [&] { images.decoded.clear(); };
            }
            auto private_key = job.salt;
            job.stop_eot = stop_eot;
            job.retain_context = cache || max_tokens > 1;
            scheduler.submit(job);
            if (cancelled()) {
                if (stopping)
                    out.fail("Server shutting down");
                else
                    res.abort();
                return;
            }
            if (!raw)
                parser.finish();
            out.finish({.reason = ended ? "stop" : "length",
                        .prompt_tokens = prompt_n,
                        .cached_tokens = job.matched,
                        .completion_tokens = n,
                        .reasoning_tokens = thought});
            if (cache && thought && !stripped.empty() && (!visible.empty() || !calls.empty()) && !stopping) {
                try {
                    stripped += visible_reply(std::move(visible), calls);
                    scheduler.read_ahead(tok.encode(stripped), std::move(private_key));
                } catch (...) {
                    ++scheduler.ahead_errors;
                }
            }
        } catch (const std::exception& e) {
            std::cerr << "Glimmer generation failed: " << e.what() << '\n';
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
