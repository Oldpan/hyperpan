#include "src/glimmer/load/weights.h"
#include <cstdio>
int main(int argc, char **argv) try {
  if (argc != 2 && argc != 3)
    throw std::invalid_argument(
        "usage: glimmer_verify MODEL_DIR [DRAFTER_DIR]");
  glimmer::verify_checkpoint(argv[1]);
  puts("All Glimmer text tensors validated");
  if (argc == 3) {
    glimmer::verify_drafter(argv[2]);
    puts("All 153 DFlash-2 tensors validated");
  }
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
