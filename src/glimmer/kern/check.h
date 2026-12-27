#pragma once
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <string>

namespace glimmer {
inline void check(cudaError_t e, const char* op) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(op) + " failed (" + cudaGetErrorString(e) + ")");
}
} // namespace glimmer
#define GLIMMER_CUDA(op) ::glimmer::check((op), #op)
