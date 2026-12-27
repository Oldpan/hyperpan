#include "src/glimmer/load/weights.h"
#include <cstdio>
int main(int argc, char** argv) try {
    if (argc != 2)
        throw std::invalid_argument("usage: glimmer_verify MODEL_DIR");
    glimmer::verify_checkpoint(argv[1]);
    puts("All Glimmer text tensors validated");
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
