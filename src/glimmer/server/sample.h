#pragma once
#include "src/glimmer/json.h"
#include "src/glimmer/text/tokenizer.h"
#include <random>
#include <span>

namespace glimmer {
int integer(Value v, int fallback, int lo, int hi);
struct Draw {
    int id;
    double logp;
    std::vector<std::pair<int, double>> top;
};
class Sampler {
    double temp, p;
    int k, count;
    std::mt19937_64 rng;
    std::vector<int> order;
    std::vector<double> probs;

  public:
    bool logprobs;
    explicit Sampler(Value request);
    Draw next(std::span<const float> logits);
};
} // namespace glimmer
