#include "sample.h"
#include "src/server/util.h"
#include <algorithm>
#include <numeric>
#include <cmath>

namespace glimmer {
int integer(Value v, int fallback, int lo, int hi) {
    if (v.is_null())
        return fallback;
    require(v.is_int64() && v.as_int64() >= lo && v.as_int64() <= hi, "Integer option out of range");
    return v.as_int64();
}
namespace {
double number(Value v, double fallback, double lo, double hi) {
    if (v.is_null())
        return fallback;
    require(v.is_number() && v.as_double() >= lo && v.as_double() <= hi, "Sampling value out of range");
    return v.as_double();
}
} // namespace
Sampler::Sampler(Value req)
    : temp(number(req["temperature"], 1, 0, 100)), p(number(req["top_p"], .95, 0, 1)),
      k(integer(req["top_k"], 64, 0, 202048)), count(integer(req["top_logprobs"], 0, 0, 20)),
      rng(req["seed"].is_int64() ? uint64_t(req["seed"].as_int64()) : fp4::server::random_u64()),
      logprobs(req["logprobs"].as_bool() || req["logprobs"].is_number()) {
    if (req["logprobs"].is_number())
        count = integer(req["logprobs"], 0, 0, 20);
    require(req["seed"].is_null() || req["seed"].is_int64(), "Invalid seed");
    require(temp == 0 || temp >= 1e-6, "Invalid temperature");
}
Draw Sampler::next(std::span<const float> logits) {
    int n = int(logits.size()), keep = k ? k : n;
    int best = 0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i]))
            throw std::runtime_error("Non-finite Glimmer logit");
        if (logits[i] > logits[best])
            best = i;
    }
    if (!temp && !logprobs)
        return {best, 0, {}};
    order.resize(n);
    std::iota(order.begin(), order.end(), 0);
    int sorted = std::max(count, temp ? keep : 1);
    auto cmp = [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };
    std::partial_sort(order.begin(), order.begin() + sorted, order.end(), cmp);
    Draw draw{best, 0, {}};
    if (temp && keep > 1 && p > 0) {
        probs.resize(keep);
        double sum = 0;
        for (int i = 0; i < keep; ++i) {
            sum += std::exp((logits[order[i]] - logits[best]) / temp);
            probs[i] = sum;
        }
        auto cutoff = std::lower_bound(probs.begin(), probs.end(), p * sum);
        auto r = std::generate_canonical<double, 53>(rng) * (*cutoff);
        draw.id = order[std::lower_bound(probs.begin(), cutoff + 1, r) - probs.begin()];
    }
    if (logprobs) {
        double z = 0;
        for (float v : logits)
            z += std::exp(double(v - logits[best]));
        double norm = logits[best] + std::log(z);
        draw.logp = logits[draw.id] - norm;
        for (int i = 0; i < count; ++i)
            draw.top.emplace_back(order[i], logits[order[i]] - norm);
    }
    return draw;
}
} // namespace glimmer
