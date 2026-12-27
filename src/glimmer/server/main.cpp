#include "service.h"

int main(int argc, char** argv) try {
    return glimmer::serve<glimmer::Engine>(argc, argv);
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
