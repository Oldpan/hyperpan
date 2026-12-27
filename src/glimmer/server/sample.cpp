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
      seed(req["seed"].is_int64() ? uint64_t(req["seed"].as_int64()) : fp4::server::random_u64()), rng(seed),
      logprobs(req["logprobs"].as_bool() || req["logprobs"].is_number()) {
    if (req["logprobs"].is_number())
        count = integer(req["logprobs"], 0, 0, 20);
    require(req["seed"].is_null() || req["seed"].is_int64(), "Invalid seed");
    require(temp == 0 || temp >= 1e-6, "Invalid temperature");
}
Draw Sampler::next(std::span<const float> logits, int chosen) {
    if (logits.empty())
        throw std::runtime_error("No logits");
    int n = int(logits.size()), keep = k ? std::min(k, n) : n;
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
    bool sample = chosen < 0 && temp && p > 0;
    int sorted = std::max(std::min(count, n), sample && k ? keep : 1);
    auto cmp = [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };
    // With no top-k, partition by cumulative mass. A full vocabulary sort
    // is unnecessary even for a nucleus close to 1.
    if (!k && sample && p < 1) {
        auto mass = [&](int id) { return std::exp((logits[id] - logits[best]) / temp); };
        double target = 0;
        for (int id : order)
            target += mass(id);
        target *= p;
        int lo = 0, hi = n;
        while (hi - lo > 1) {
            int mid = lo + (hi - lo) / 2;
            std::nth_element(order.begin() + lo, order.begin() + mid, order.begin() + hi, cmp);
            double left = 0;
            for (int i = lo; i < mid; ++i)
                left += mass(order[i]);
            if (target <= left)
                hi = mid;
            else {
                lo = mid;
                target -= left;
            }
        }
        keep = hi;
    }
    if (k || logprobs)
        std::partial_sort(order.begin(), order.begin() + sorted, order.end(), cmp);
    Draw draw{chosen < 0 ? best : chosen, 0, {}};
    if (sample && keep > 1) {
        probs.resize(keep);
        double sum = 0;
        for (int i = 0; i < keep; ++i) {
            sum += std::exp((logits[order[i]] - logits[best]) / temp);
            probs[i] = sum;
        }
        auto cutoff = std::lower_bound(probs.begin(), probs.end(), (k ? p : 1.) * sum);
        if (cutoff == probs.end())
            --cutoff;
        auto r = std::generate_canonical<double, 53>(rng) * (*cutoff);
        draw.id = order[std::min<int>(keep - 1, std::lower_bound(probs.begin(), cutoff + 1, r) - probs.begin())];
    }
    if (logprobs) {
        double z = 0;
        for (float v : logits)
            z += std::exp(double(v - logits[best]));
        double norm = logits[best] + std::log(z);
        draw.logp = logits[draw.id] - norm;
        for (int i = 0; i < std::min(count, n); ++i)
            draw.top.emplace_back(order[i], logits[order[i]] - norm);
    }
    return draw;
}
} // namespace glimmer
