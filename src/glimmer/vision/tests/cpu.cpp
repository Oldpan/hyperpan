#include "src/glimmer/vision/vision.h"
#include "src/glimmer/json.h"
#include "src/media/media.h"
#include <iostream>

namespace v = glimmer::vision;
using glimmer::require;
int main(int argc, char** argv) try {
    if (argc == 2) {
        v::verify_checkpoint(argv[1]);
        auto cfg = v::config(argv[1]);
        require(cfg.image_id == 200092 && cfg.video_id == 200091 && cfg.image_limit == 4096 &&
                    cfg.full.back() && !cfg.full.front() && cfg.full[3], "Wrong checkpoint metadata");
        return 0;
    }
    if (argc == 4) {
        std::vector<uint8_t> bytes(std::istreambuf_iterator<char>(std::cin), {});
        int budget = std::stoi(argv[2]);
        auto im = std::string_view(argv[1]) == "url"
                      ? v::data_url(std::string(bytes.begin(), bytes.end()), budget)
                      : v::decode(bytes, budget);
        std::ofstream file(argv[3], std::ios::binary);
        require(bool(file.write(reinterpret_cast<const char*>(im.pixels.data()), im.pixels.size() * 4)),
                "Cannot write patches");
        std::cout << im.grid.gh << ' ' << im.grid.gw << ' ' << im.sha256 << '\n';
        return 0;
    }
    int checks = 0;
    auto test = [&](bool ok) { require(ok, "Vision CPU mismatch"); ++checks; };
    auto reject = [&](auto f) {
        try {
            f();
        } catch (const std::invalid_argument&) {
            ++checks;
            return;
        }
        throw std::runtime_error("Accepted invalid input");
    };
    test(v::image_budget(1) == 4096);
    test(v::image_budget(16) == 4096);
    test(v::image_budget(17) == 3855);
    test(v::image_budget(3, 101) == 33);
    test(v::image_budget(5, 500, 20) == 20);
    test(v::grid(512, 512, 4096).tokens() == 18 * 18);
    test(v::grid(1, 1, 1).tokens() == 1);
    test(v::Grid{8, 12, 2}.tokens() == 6);
    for (int n : {1, 7, 12, 4096})
        for (int h : {1, 14, 27, 800, 32768, INT32_MAX})
            for (int w : {1, 28, 1280, 32768, INT32_MAX}) {
                auto g = v::grid(h, w, n);
                test(g.tokens() >= 1 && g.tokens() <= n && g.gh % 2 == 0 && g.gw % 2 == 0);
            }
    reject([] { v::grid(1, 0, 10); });
    reject([] { v::grid(0, 1, 10); });
    reject([] { v::grid(1, 2, 0); });
    reject([] { v::image_budget(0); });
    reject([] { v::image_budget(4, 3); });
    reject([] { v::image_budget(1, 65537); });
    reject([] { v::Grid{4, 2, 2}.rows(); });
    reject([] { v::Grid{32768, 32768}.rows(); });
    reject([] { v::prepare({1, 2, {1, 2, 3}}, 2); });
    reject([] { v::decode({}); });
    reject([] { v::decode(std::vector<uint8_t>{1, 2, 3}); });
    reject([] { v::decode(std::vector<uint8_t>(v::max_bytes + 1)); });
    reject([] { v::data_url("data:image/png;base64,%%%"); });
    reject([] { v::data_url("data:text/plain;base64,AQID"); });
    std::cout << checks << " CPU checks passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
