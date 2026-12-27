#pragma once
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace glimmer {
constexpr int bos = 200000, eos = 200001, eom = 200007, eot = 200008, start = 200022, message = 200023;
class Tokenizer {
    struct Data;
    std::unique_ptr<Data> d;

  public:
    explicit Tokenizer(const std::filesystem::path& dir);
    ~Tokenizer();
    std::vector<int> encode(std::string_view text, bool add_bos = false) const;
    std::string_view bytes(int id) const;
    std::string decode(std::span<const int> ids, bool skip_special = false) const;
};
} // namespace glimmer
