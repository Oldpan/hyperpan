#pragma once
#include "src/glimmer/kern/draft.h"
#include "src/glimmer/kern/check.h"
#include <filesystem>
#include <memory>
#include <stdexcept>

namespace glimmer {
namespace vision { struct Tower; }
struct FreeDevice {
    cudaStream_t stream{};
    bool ordered = false;
    void operator()(void* p) const noexcept {
        if (ordered)
            cudaFreeAsync(p, stream);
        else
            cudaFree(p);
    }
};
struct Arena {
    std::unique_ptr<void, FreeDevice> base;
    size_t capacity = 0, used = 0;
    void allocate(size_t n) {
        void* p = nullptr;
        GLIMMER_CUDA(cudaMalloc(&p, n));
        base = decltype(base)(p);
        capacity = n;
        used = 0;
    }
    void allocate_async(size_t n, cudaStream_t stream) {
        void* p = nullptr;
        GLIMMER_CUDA(cudaMallocAsync(&p, n, stream));
        base = decltype(base)(p, FreeDevice{stream, true});
        capacity = n;
        used = 0;
    }
    template <class T> T* take(size_t count) {
        size_t start = (used + 255) & ~size_t(255);
        if (start > capacity || count > (capacity - start) / sizeof(T))
            throw std::runtime_error("Glimmer arena capacity exceeded");
        used = start + count * sizeof(T);
        return reinterpret_cast<T*>(static_cast<char*>(base.get()) + start);
    }
};

// Header validation can run without initializing CUDA.
void verify_drafter(const std::filesystem::path& path);
DraftWeights load_drafter(const std::filesystem::path& path, Arena& storage, cudaStream_t stream);
void verify_checkpoint(const std::filesystem::path& path);
constexpr size_t mlp_view_bytes = size_t(layers) * 3 * H * I / 2;
Weights load(const std::filesystem::path& path, Arena& storage, cudaStream_t stream, bool mlp_view = false,
             vision::Tower* tower = nullptr);
} // namespace glimmer
