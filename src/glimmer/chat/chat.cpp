// C++ adaptation of the Muse-Glimmer text chat template with optional MiaAI recipient prefill.
#include "chat.h"
#include "literals.h"
#include <algorithm>
#include <array>
#include <set>
#include <vector>

namespace glimmer {
Value function(Value t) {
    return t.find("function") ? t["function"] : t;
}
namespace {
void replace(string& text, string_view old, string_view next) {
    for (size_t pos = 0; (pos = text.find(old, pos)) != string::npos; pos += next.size())
        text.replace(pos, old.size(), next);
}
string esc(string v) {
    replace(v, "<|", "< |");
    replace(v, "<image>", "< image>");
    replace(v, "<video>", "< video>");
    return v;
}
string header(string v) {
    v = esc(std::move(v));
    replace(v, "\n", " ");
    replace(v, "\r", " ");
    return v;
}
string attr(string v) {
    v = header(std::move(v));
    replace(v, "&", "&amp;");
    replace(v, "\"", "&quot;");
    replace(v, "'", "&#39;");
    replace(v, "<", "&lt;");
    replace(v, ">", "&gt;");
    return v;
}
string content(Value value, string_view role, std::vector<string_view>* image_urls) {
    require(value.is_null() || value.is_string() || value.is_array(), "Invalid message content");
    if (value.is_string())
        return esc(str(value));
    string out;
    for (auto part : value.items()) {
        auto type = part["type"].as_string();
        if (type == "image" || type == "input_image" || type == "image_url") {
            // Collect borrowed URLs in exactly the order in which the
            // server renders markers, including translated tool results.
            if (image_urls) {
                require(role == "user" || role == "tool", "Images require a user or tool message");
                auto url = part["image_url"];
                if (url.is_object())
                    url = url["url"];
                require(url.is_string(), "Missing image_url");
                image_urls->push_back(url.as_string());
            }
            out += "<|patch|>";
        } else if (type == "text" || type == "input_text" || type == "output_text") {
            require(!image_urls || part["text"].is_string(), "Expected a text part");
            out += esc(str(part["text"]));
        } else {
            require(!image_urls, "Unsupported content part");
            if (type == "video" || type == "input_video" || type == "video_url")
                out += "<|video|>";
        }
    }
    return out;
}
// Jinja's default JSON filter sorts keys and escapes HTML. Transformers overrides
// the filter to retain UTF-8 and insertion order. Both use Python's separators.
string sorted_json(Value v) {
    if (!v.is_array() && !v.is_object())
        return dump(v, true);
    string result = v.is_array() ? "[" : "{";
    std::vector<fp4::json::Member> members(v.members().begin(), v.members().end());
    std::ranges::sort(members, {}, &fp4::json::Member::key);
    for (auto [key, item] : members) {
        if (result.size() > 1)
            result += ", ";
        result += dump(Value::string(key), true) + ": " + sorted_json(item);
    }
    for (auto item : v.items()) {
        if (result.size() > 1)
            result += ", ";
        result += sorted_json(item);
    }
    return result + (v.is_array() ? "]" : "}");
}
struct Renderer {
    JsonStyle style;
    bool names_only;
    string json(Value v) const {
        if (style == JsonStyle::huggingface)
            return esc(dump(v));
        auto r = sorted_json(v);
        replace(r, "<", "\\u003c");
        replace(r, ">", "\\u003e");
        replace(r, "&", "\\u0026");
        replace(r, "'", "\\u0027");
        return r;
    }
    string quoted(string_view v) const { return json(Value::string(v)); }
    string fn_line(const string& name, Value fn, bool defer) const {
        auto desc = str(fn["description"]);
        if (defer)
            desc = (names_only ? "" : desc + " ") + "[deferred: use tool_search to load full schema]";
        auto s = "\n{\"name\": " + quoted(name) + ", \"description\": " + quoted(desc);
        if (defer)
            return s + ", \"defer_loading\": true}";
        auto p = fn["parameters"];
        string schema;
        if (!p.size())
            schema = R"({"type": "object", "properties": {}, "additionalProperties": false})";
        else {
            schema = json(p);
            if (p.is_object() && !p.find("additionalProperties")) {
                schema.pop_back();
                schema += ", \"additionalProperties\": false}";
            }
        }
        return s + ", \"parameters\": " + schema + "}";
    }
    string tools(Value list) const {
        string meta, fns;
        bool loose = false;
        for (auto tool : list.items()) {
            if (tool["type"].as_string() != "namespace") {
                auto fn = function(tool);
                if (!loose)
                    meta += "\n{\"name\": \"\", \"description\": \"\"}";
                loose = true;
                fns += fn_line(str(fn["name"]), fn, fn["defer_loading"].as_bool());
                continue;
            }
            auto name = str(tool["name"]), desc = str(tool["description"]);
            bool defer = tool["defer_loading"].as_bool(), has_deferred = false;
            if (defer)
                desc = names_only ? "[deferred: use tool_search to load descriptions and schemas]"
                                  : (desc.empty() ? "" : desc + " ") +
                                        "[deferred: use tool_search to discover functions]";
            meta += "\n{\"name\": " + quoted(name) + ", \"description\": " + quoted(desc) +
                    (defer ? ", \"has_deferred_functions\": true}" : "}");
            for (auto member : tool["tools"].items()) {
                auto flag = function(member)["defer_loading"];
                has_deferred |= !flag.is_bool() || flag.as_bool();
            }
            for (auto member : tool["tools"].items()) {
                auto fn = function(member), flag = fn["defer_loading"];
                bool eager = has_deferred && flag.is_bool() && !flag.as_bool();
                if (!defer || eager || names_only)
                    fns += fn_line(name + "." + str(fn["name"]), fn, defer ? !eager : flag.as_bool());
            }
        }
        return string(prompts::tools) + "// Tool metadata" + meta + "\n// Function schemas" + fns +
               prompts::examples;
    }
    string atem(Value call) const {
        auto fn = call["function"], args = fn["arguments"];
        fp4::json::Document doc;
        if (args.is_string()) {
            require(doc.parse(args.as_string()), "Invalid tool argument JSON");
            args = doc.root();
        }
        require(args.is_object(), "Tool arguments must be an object");
        string text = "<atem:function_calls>\n<atem:invoke name=\"" + attr(str(fn["name"])) + "\">\n";
        for (auto [name, val] : args.members()) {
            text += "<atem:parameter name=\"" + attr(string(name)) + "\">";
            text += val.is_string() ? esc(str(val)) : json(val);
            text += "</atem:parameter>\n";
        }
        return text + "</atem:invoke>\n</atem:function_calls>";
    }
};
string recipients(Value tools) {
    string result = prompts::recipients, names = "\"self\", \"commentary\"";
    if (tools.size()) {
        result += prompts::tool_recipient;
        bool loose = false;
        std::set<string> sorted;
        for (auto tool : tools.items()) {
            if (tool["type"].as_string() == "namespace")
                sorted.insert(str(tool["name"]) + ".*");
            else if (!loose) {
                sorted.insert("[func_name] (e.g., " + str(function(tool)["name"]) + ")");
                loose = true;
            }
        }
        for (auto name : sorted)
            names += ", \"" + header(name) + "\"";
    }
    return result + prompts::user_recipient + "\n# Valid recipients: " + names + ", \"user\".";
}

string tool_name(Value msg, Value messages) {
    auto name = str(msg["name"]);
    if (!name.empty())
        return name;
    auto id = str(msg["tool_call_id"]);
    name = id;
    if (!id.empty())
        for (auto m : messages.items())
            for (auto tc : m["tool_calls"].items())
                if (tc["id"].as_string() == id)
                    name = str(tc["function"]["name"]);
    require(!name.empty(), "Tool message requires a name or tool_call_id");
    return name;
}
} // namespace

string visible_reply(string text, const std::vector<Piece>& calls) {
    string out;
    if (!text.empty())
        out = string("<|start|>assistant to=") + (calls.empty() ? "user" : "commentary") + "<|message|>" +
              esc(std::move(text)) + (calls.empty() ? "<|eot|>" : "<|eom|>");
    Renderer renderer{JsonStyle::huggingface, false};
    for (size_t i = 0; i < calls.size(); ++i) {
        const auto& call = calls[i];
        auto payload = R"({"function":{"name":)" + quote(call.name) + R"(,"arguments":)" + call.text + "}}";
        fp4::json::Document doc;
        require(doc.parse(payload), "Invalid cached tool arguments");
        out += "<|start|>assistant to=" + header(call.name) + "<|message|>" + renderer.atem(doc.root());
        out += i + 1 < calls.size() ? "<|eom|>" : "<|eot|>";
    }
    return out;
}

Prompt render(Value req, Template mode, bool generate, JsonStyle style, string_view default_date,
              std::vector<string_view>* image_urls) {
    Renderer renderer{style, req["deferred_render_mode"].as_string() == "tool_name_only"};
    auto messages = req["messages"], tools = req["tools"];
    require(messages.is_array(), "Missing messages array");
    if (tools_disabled(req["tool_choice"]))
        tools = {};
    require(req["reasoning_effort"].is_null() || req["reasoning_effort"].is_string(), "Invalid reasoning_effort");
    auto effort = str(req["reasoning_effort"]);
    if (effort.empty())
        effort = "xhigh";
    auto enabled = req["enable_thinking"];
    if (enabled.is_null())
        enabled = req["chat_template_kwargs"]["enable_thinking"];
    require(enabled.is_null() || enabled.is_bool(), "enable_thinking must be boolean");
    bool thinking = effort != "none" && (enabled.is_null() || enabled.as_bool());
    if (mode == Template::spark && effort == "none")
        effort = "low";
    int strength = effort == "low"      ? 8
                   : effort == "medium" ? 32
                   : effort == "high"   ? 256
                   : effort == "xhigh"  ? 512
                                        : 0;
    require(strength, "Unsupported reasoning_effort");
    auto cutoff = str(req["cutoff_date"], "2026-02-28");
    auto date = req.find("current_date") ? str(req["current_date"]) : string(default_date);
    string out = "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained "
                 "by Meta Superintelligence Labs\n\nKnowledge cutoff: " +
                 esc(cutoff) + ".";
    if (!date.empty())
        out += "\n\nCurrent date: " + esc(date) + ".";
    size_t first = 0;
    string instructions;
    auto role = messages[0]["role"].as_string();
    if (role == "system" || role == "developer") {
        first = 1;
        instructions = content(messages[0]["content"], role, image_urls);
        replace(instructions, "Reasoning effort", "Reasoning strength");
        replace(instructions, "Reasoning Effort", "Reasoning Strength");
        replace(instructions, "reasoning effort", "reasoning strength");
        replace(instructions, "REASONING EFFORT", "REASONING STRENGTH");
        if (!instructions.empty())
            out += "\n\n" + instructions;
    }
    if (tools.size())
        out += "\n\n" + renderer.tools(tools);
    auto fmt = req["response_format"], schema = fmt["json_schema"]["schema"];
    if (!schema.is_object())
        schema = fmt["schema"];
    if (fmt["type"].as_string() == "json_schema" && schema.is_object())
        out += "\n\nIn your final response to the user's latest message the output must adhere to the following "
               "json schema: " +
               renderer.json(schema);
    for (char& c : instructions)
        if (c >= 'A' && c <= 'Z')
            c += 'a' - 'A';
    if (!instructions.contains("reasoning strength:"))
        out += "\n\nReasoning strength: " + std::to_string(strength) + ".";
    out += "\n\n" + recipients(tools) + "<|eot|>";
    for (size_t i = first; i < messages.size(); ++i) {
        auto msg = messages[i];
        auto who = str(msg["role"]);
        auto body = content(msg["content"], who, image_urls);
        if (who == "system" || who == "developer" || who == "user") {
            out += "<|start|>" + who + "<|message|>";
            if (who == "user" && msg["render_timestamp"].as_bool() && !msg["timestamp"].as_string().empty())
                out += "[" + header(str(msg["timestamp"])) + "] ";
            out += body + "<|eot|>";
        } else if (who == "tool") {
            auto name = tool_name(msg, messages);
            out += "<|start|>tool " + header(name) + "<|message|><tool_output name=\"" + attr(name) + "\">\n" +
                   body + "\n</tool_output><|eot|>";
        } else if (who == "assistant") {
            auto reasoning = str(msg["reasoning_content"]);
            if (reasoning.empty())
                reasoning = str(msg["reasoning"]);
            if (!reasoning.empty())
                out += "<|start|>assistant to=self<|message|>" + esc(reasoning) + "<|eom|>";
            auto calls = msg["tool_calls"];
            if (calls.size()) {
                if (!body.empty())
                    out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                for (size_t j = 0; j < calls.size(); ++j) {
                    auto call = calls[j];
                    out += "<|start|>assistant to=" + header(str(call["function"]["name"])) + "<|message|>" +
                           renderer.atem(call);
                    out += (j + 1 < calls.size() || messages[i + 1]["role"].as_string() == who) ? "<|eom|>"
                                                                                                : "<|eot|>";
                }
            } else if (!body.empty() || reasoning.empty()) {
                auto to = str(msg["recipient"]);
                if (to.empty())
                    to = "user";
                bool end = to == "user" || (to != "commentary" && to != "self" && msg["end_turn"].as_bool());
                out +=
                    "<|start|>assistant to=" + header(to) + "<|message|>" + body + (end ? "<|eot|>" : "<|eom|>");
            }
        }
    }
    string recipient;
    if (generate) {
        out += "<|start|>assistant";
        if (mode == Template::spark) {
            recipient = thinking ? "self" : "user";
            out += " to=" + recipient + "<|message|>";
        }
    }
    return {std::move(out), recipient};
}
} // namespace glimmer
