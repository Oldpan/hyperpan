#pragma once
#include "src/glimmer/json.h"
#include <cmath>
#include <fcntl.h>
#include <map>
#include <unistd.h>
#include <vector>

namespace glimmer {
struct Shard {
    int fd = -1;
    ~Shard() {
        if (fd >= 0)
            close(fd);
    }
    Shard(const Shard&) = delete;
    explicit Shard(const fs::path& path) : fd(open(path.c_str(), O_CLOEXEC | O_RDONLY)) {
        require(fd >= 0, "Missing shard " + path.string());
    }
    void read(size_t offset, void* data, size_t size) const {
        auto dst = static_cast<char*>(data);
        while (size) {
            auto n = pread(fd, dst, size, offset);
            if (n < 0 && errno == EINTR)
                continue;
            require(n > 0, "Truncated safetensors read");
            offset += n;
            dst += n;
            size -= n;
        }
    }
};
struct Tensor {
    const Shard* shard;
    size_t offset, size;
    string dtype;
    std::vector<int> shape;
};

struct TensorSet {
    std::map<string, Tensor> tensors;
    size_t bytes = 0;
    const Tensor& get(const string& name, string_view type, std::vector<int> shape) const {
        auto it = tensors.find(name);
        require(it != tensors.end() && it->second.dtype == type && it->second.shape == shape,
                "Expected " + name + " " + string(type));
        return it->second;
    }
    float scalar(const string& name) const {
        // ModelOpt stores MLP scales as [] and W4A16 tensor scales as [1].
        auto it = tensors.find(name);
        require(it != tensors.end() && it->second.dtype == "F32" && it->second.size == 4 &&
                    it->second.shape.size() <= 1,
                "Expected scalar " + name);
        const auto& t = it->second;
        float value;
        t.shard->read(t.offset, &value, 4);
        require(std::isfinite(value) && value > 0, "Invalid scale " + name);
        return value;
    }
};

} // namespace glimmer
