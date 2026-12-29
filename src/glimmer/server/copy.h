#pragma once
#include "sample.h"
#include "src/engine/corpus.h"
#include "src/engine/edit_copy.h"
#include "src/text/copy_views.h"
#include <algorithm>
#include <atomic>

namespace glimmer {
struct CopyStats {
    std::atomic<uint64_t> rounds{}, offered{}, accepted{}, corpus_accepted{}, corpus_added{}, view_accepted{},
        prediction_accepted{}, edit_accepted{}, second_pass{};
};

// Per-request history and learned replacements never leave this job.
// All views are proposals only. None of these bytes enter the prompt KV.
class CopyState {
    fp4::engine::PromptLookup history;
    fp4::engine::EditCopy edits;
    fp4::engine::PromptLookup::Match match;
    std::array<int, 127> chain{};
    int prompt_size, max_tokens;
    bool shared, sampled, multimodal;
    int cooldown = 0;
    bool continuing = false;

  public:
    CopyState(const Tokenizer& tok, std::span<const int> prompt, Value prediction, int budget, bool share,
              bool json, bool stochastic, bool images = false)
        : prompt_size(int(prompt.size())), max_tokens(budget), shared(share), sampled(stochastic),
          multimodal(images) {
        history.push(prompt);
        std::vector<int> predicted, copies, views;
        if (!prediction.is_null()) {
            require(prediction["type"].as_string() == "content", "Expected prediction of type content");
            auto body = prediction["content"];
            string text;
            if (body.is_string())
                text = body.as_string();
            else {
                require(body.is_array(), "Expected predicted text");
                for (auto part : body.items()) {
                    require(part["type"].as_string() == "text" && part["text"].is_string(),
                            "Expected prediction text part");
                    text += part["text"].as_string();
                }
            }
            predicted = tok.encode(text);
        }
        auto add = [&](std::vector<int>& out, const auto& pieces) {
            for (const auto& part : pieces) {
                auto ids = tok.encode(part);
                out.insert(out.end(), ids.begin(), ids.end());
                out.push_back(fp4::engine::PromptLookup::kPieceEnd);
            }
        };
        // Only the shared view helpers need the other template's
        // message boundaries. Translate them in one pass for long chats.
        string shown;
        auto original = tok.decode(prompt);
        string_view rest = original;
        constexpr string_view marker = "<|start|>";
        for (auto at = rest.find(marker); at != string_view::npos; at = rest.find(marker)) {
            shown.append(rest.substr(0, at));
            shown += "<|im_start|>";
            rest.remove_prefix(at + marker.size());
        }
        shown.append(rest);
        add(copies, fp4::text::strip_line_numbers(shown));
        if (fp4::text::shows_diffs(shown))
            add(views, fp4::text::diff_views(shown));
        if (json || shown.contains("JSON") || shown.contains("json"))
            add(views, fp4::text::json_views(shown));
        history.set_side(predicted, copies, views);
    }
    void push(int token) { history.push(token); }
    void publish(fp4::engine::CopyCorpus* corpus, CopyStats& stats) const {
        if (shared && corpus) {
            auto before = corpus->added();
            // Publish text pieces separately. There is no image identity
            // in the corpus, and a proposal must never contain patch IDs.
            auto ids = std::span(history.tokens());
            if (multimodal) {
                while (!ids.empty()) {
                    auto end = std::ranges::find_if(ids, [](int id) { return id >= bos; });
                    corpus->add(ids.first(end - ids.begin()));
                    if (end == ids.end())
                        break;
                    ids = ids.subspan(end - ids.begin() + 1);
                }
            } else
                corpus->add(ids);
            stats.corpus_added += corpus->added() - before;
        }
    }
    std::span<const int> propose(int wide, int room, fp4::engine::CopyCorpus* corpus) {
        int left = max_tokens - (int(history.tokens().size()) - prompt_size);
        int want = std::min({wide - 1, left - 1, room - 1, int(chain.size())});
        if (room < 16 || want < 5)
            return {};
        if (cooldown) {
            --cooldown;
            return {};
        }
        match = history.find();
        // An identical prompt alone is weak evidence for a sampled retry.
        // Wait for the current draw to confirm a suffix of the response.
        constexpr int confirmed = 2 * fp4::engine::EditCopy::kMinRun;
        if (shared && corpus && (!sampled || int(history.tokens().size()) - prompt_size >= confirmed) &&
            match.length < fp4::engine::PromptLookup::kMaxMatch) {
            int n = corpus->find(history.tokens(), want, &history.built());
            if (n >= (sampled ? confirmed : 12) && n > match.length && !history.built().empty())
                match = {.length = n, .avail = int(history.built().size()), .built = true, .corpus = true};
        }
        // A short repetition in newly generated text is often boilerplate.
        // Require two runs of direct evidence before displacing DFlash.
        // Still let edit tracking observe every match and follow a proven
        // copy across a rename, even if its new suffix is short.
        bool weak_repeat = !match.side && !match.corpus && !continuing &&
                           (match.start >= prompt_size || !match.length) && match.length < confirmed;
        match = edits.propose(history, match, want);
        if (weak_repeat && !match.side && !match.corpus)
            return {};
        int minimum = match.side || edits.edit_class() ? 5 : 12;
        int n = std::min(match.avail, want);
        if (match.length < minimum || n < 5)
            return {};
        auto proposal = history.proposal(match).first(n);
        if (multimodal) {
            auto end = std::ranges::find_if(proposal, [](int id) { return id >= bos; });
            proposal = proposal.first(end - proposal.begin());
            if (proposal.size() < 5)
                return {};
        }
        // A prose echo is only evidence for the rest of that message.
        // History also contains the next header and our own response.
        if (!match.side && !match.corpus && !continuing && !edits.edit_class() && match.start < prompt_size) {
            auto boundary = std::ranges::find_if(proposal, [](int id) { return id >= bos; });
            proposal = proposal.first(boundary - proposal.begin());
            if (proposal.size() < (sampled ? 24u : 16u))
                return {};
        }
        // The lookup may alias history's growing token vector. Keep a
        // stable chain across streaming callbacks and the second pass.
        std::ranges::copy(proposal, chain.begin());
        return {chain.data(), proposal.size()};
    }
    void observe(CopyStats& stats, int offered, int accepted, int emitted) {
        continuing = accepted >= fp4::engine::EditCopy::kMinRun && accepted == offered;
        if (offered) {
            ++stats.rounds;
            stats.offered += offered;
            stats.accepted += accepted;
            if (match.corpus)
                stats.corpus_accepted += accepted;
            else if (match.copy)
                stats.view_accepted += accepted;
            else if (match.side)
                stats.prediction_accepted += accepted;
            if (edits.carried(offered))
                stats.edit_accepted += accepted;
            if (accepted < 3)
                cooldown = 2;
        }
        edits.observe(history, offered != 0, offered, accepted, accepted < offered && emitted > accepted, emitted);
    }
};
} // namespace glimmer
