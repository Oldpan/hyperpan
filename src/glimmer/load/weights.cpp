#include "weights.h"
#include "src/glimmer/json.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <map>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace glimmer {
namespace {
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

struct Checkpoint {
    JsonFile quant;
    std::map<string, Shard> shards;
    std::map<string, Tensor> tensors;
    size_t bytes = 0;
    explicit Checkpoint(const fs::path& dir) : quant(dir / "hf_quant_config.json") {
        JsonFile cfg(dir / "config.json"), index(dir / "model.safetensors.index.json");
        auto c = cfg.root()["text_config"];
        require(
            cfg.root()["model_type"].as_string() == "muse_glimmer" && c["hidden_size"].as_int64() == H &&
                c["intermediate_size"].as_int64() == I && c["vocab_size"].as_int64() == vocab &&
                c["num_hidden_layers"].as_int64() == layers && c["num_key_value_heads"].as_int64() == 2 &&
                c["num_attention_heads"].as_int64() == 32 && c["head_dim"].as_int64() == 128 &&
                c["sliding_window"].as_int64() == window && c["max_position_embeddings"].as_int64() == max_ctx &&
                c["rms_norm_eps"].as_double() == 1e-5 && c["post_norm_eps"].as_double() == 1e-8 &&
                c["qk_scale_factor"].as_double() == 3.87 && c["final_logit_softcapping"].as_double() == 20 &&
                c["output_multiplier"].as_double() == 0.19611613513818404 && !c["tie_word_embeddings"].as_bool(),
            "Unsupported Glimmer architecture");
        for (int i = 0; i < layers; ++i) {
            require(c["layer_types"][i].as_string() == (sliding(i) ? "sliding_attention" : "full_attention") &&
                        c["layer_rope_theta"][i].is_number() &&
                        c["layer_rope_theta"][i].as_double() == (sliding(i) ? 500000 : 0),
                    "Unexpected layer schedule");
        }
        require(quant.root()["quantization"]["quant_algo"].as_string() == "MIXED_PRECISION",
                "Unsupported quantization");
        std::map<string, string> expected;
        for (auto [name, file] : index.root()["weight_map"].members()) {
            auto f = str(file);
            require(f.ends_with(".safetensors") && fs::path(f).filename() == f, "Invalid shard path");
            shards.try_emplace(f, dir / f);
            expected.emplace(name, f);
        }
        require(shards.size() == 5 && expected.size() == 2778, "Wrong shard or tensor count");
        size_t payload = 0, on_disk = 0;
        for (auto& [file, shard] : shards) {
            struct stat st{};
            require(fstat(shard.fd, &st) == 0 && st.st_size > 8, "Invalid shard");
            uint64_t len;
            shard.read(0, &len, 8);
            require(len > 0 && len <= 100000000 && len + 8 <= size_t(st.st_size),
                    "Invalid safetensors header size");
            string text(len, ' ');
            shard.read(8, text.data(), len);
            fp4::json::Document header;
            require(header.parse(text), "Invalid safetensors header");
            std::vector<std::pair<size_t, size_t>> spans;
            for (auto [key, t] : header.root().members()) {
                if (key == "__metadata__")
                    continue;
                string name(key);
                require(expected.contains(name) && expected.at(name) == file, "Index mismatch for " + name);
                const auto offsets = t["data_offsets"];
                auto begin = offsets[0].as_int64(), end = offsets[1].as_int64();
                require(offsets.size() == 2 && offsets[0].is_int64() && offsets[1].is_int64() && begin >= 0 &&
                            end > begin && size_t(end) <= st.st_size - len - 8,
                        "Invalid tensor extent " + name);
                spans.emplace_back(begin, end);
                Tensor rec{&shard, len + 8 + begin, size_t(end - begin), str(t["dtype"]), {}};
                size_t extent = rec.dtype == "F32" ? 4 : rec.dtype == "BF16" ? 2 : 1;
                require(t["shape"].is_array() &&
                            (extent > 1 || rec.dtype == "F8_E4M3" || rec.dtype == "U8" || rec.dtype == "F8_E8M0"),
                        "Unsupported tensor " + name + " " + rec.dtype);
                for (auto dim : t["shape"].items()) {
                    auto n = dim.as_int64();
                    require(n > 0 && n <= INT32_MAX && size_t(n) <= rec.size / extent, "Bad tensor shape " + name);
                    rec.shape.push_back(n);
                    extent *= n;
                }
                require(extent == rec.size, "Bad tensor size " + name);
                if (name.starts_with("model.language_model.") || name.starts_with("lm_head.")) {
                    bytes += rec.size;
                    tensors.emplace(name, std::move(rec));
                }
                expected.erase(name);
            }
            std::sort(spans.begin(), spans.end());
            size_t at = 0;
            for (auto [a, b] : spans) {
                require(a == at, "Non-contiguous safetensors payload");
                at = b;
            }
            require(at + len + 8 == size_t(st.st_size), "Truncated or oversized " + file);
            payload += at;
            on_disk += st.st_size;
            std::fprintf(stderr, "%s tensors=%zu payload=%zu\n", file.c_str(), spans.size(), at);
        }
        // The published ModelOpt index includes header bytes in total_size.
        // Other safetensors writers account for payload bytes alone.
        const auto declared = size_t(index.root()["metadata"]["total_size"].as_int64());
        require(expected.empty() && (declared == on_disk || declared == payload), "Incomplete checkpoint");
        std::fprintf(stderr, "text tensors=%zu bytes=%zu skipped=%zu\n", tensors.size(), bytes, payload - bytes);
    }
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

struct Upload {
    const Checkpoint& c;
    Arena* device;
    cudaStream_t s;
    Arena stage;
    uint8_t *codes{}, *scales{};
    static constexpr size_t buffer = 32u << 20;
    struct HostFree {
        void operator()(void* p) const { cudaFreeHost(p); }
    };
    std::unique_ptr<void, HostFree> host;
    Upload(const Checkpoint& ck, Arena* dev, cudaStream_t stream) : c(ck), device(dev), s(stream) {
        if (!device)
            return;
        device->allocate(c.bytes + (8u << 20));
        stage.allocate(size_t(vocab) * H * 9 / 16);
        codes = stage.take<uint8_t>(vocab * H / 2);
        scales = stage.take<uint8_t>(vocab * H / 16);
        void* p = nullptr;
        GLIMMER_CUDA(cudaMallocHost(&p, buffer));
        host.reset(p);
    }
    void copy(const Tensor& t, uint8_t* dst) {
        for (size_t off = 0; off < t.size; off += buffer) {
            auto n = std::min(t.size - off, buffer);
            t.shard->read(t.offset + off, host.get(), n);
            GLIMMER_CUDA(cudaMemcpyAsync(dst + off, host.get(), n, cudaMemcpyHostToDevice, s));
            GLIMMER_CUDA(cudaStreamSynchronize(s));
            if (posix_fadvise(t.shard->fd, t.offset + off, n, POSIX_FADV_DONTNEED))
                throw std::runtime_error("Failed to release checkpoint pages");
        }
    }
    float* norm(const string& name, bool centered = true) {
        const auto& t = c.get(name + ".weight", "BF16", {H});
        if (!device)
            return nullptr;
        uint16_t raw[H];
        float vals[H];
        t.shard->read(t.offset, raw, sizeof raw);
        for (int i = 0; i < H; ++i)
            vals[i] = std::bit_cast<float>(uint32_t(raw[i]) << 16) + (centered ? 1.f : 0.f);
        auto p = device->take<float>(H);
        GLIMMER_CUDA(cudaMemcpy(p, vals, sizeof vals, cudaMemcpyHostToDevice));
        return p;
    }
    Linear linear(const string& name, int n, int k, bool mlp = false) {
        auto info = c.quant.root()["quantization"]["quantized_layers"][name];
        require(info["group_size"].as_int64() == 16 &&
                    info["quant_algo"].as_string() == (mlp ? "NVFP4" : "W4A16_NVFP4"),
                "Unexpected quantization for " + name);
        const auto& a = c.get(name + ".weight", "U8", {n, k / 2});
        const auto& b = c.get(name + ".weight_scale", "F8_E4M3", {n, k / 16});
        Linear w{mlp ? Precision::nvfp4 : Precision::w4a16, nullptr, nullptr, c.scalar(name + ".weight_scale_2"),
                 mlp ? c.scalar(name + ".input_scale") : 0, n,       k};
        if (!device)
            return w;
        w.codes = device->take<uint8_t>(a.size);
        w.scales = device->take<uint8_t>(b.size);
        if (name.ends_with("embed_tokens")) {
            copy(a, w.codes);
            copy(b, w.scales);
        } else {
            copy(a, codes);
            copy(b, scales);
            pack(s, w, codes, scales, name != "lm_head");
        }
        return w;
    }
    Weights run() {
        Weights w{};
        const string root = "model.language_model.";
        w.embed = linear(root + "embed_tokens", vocab, H);
        w.head = linear("lm_head", vocab, H);
        w.norm = norm(root + "norm", false);
        for (int i = 0; i < layers; ++i) {
            auto& l = w.layer[i];
            auto p = root + "layers." + std::to_string(i) + ".", a = p + "self_attn.", f = p + "mlp.";
            l.input = norm(p + "input_layernorm");
            l.pre_ff = norm(p + "pre_feedforward_layernorm");
            l.post_attn = norm(p + "post_attention_layernorm");
            l.post_ff = norm(p + "post_feedforward_layernorm");
            l.q = linear(a + "q_proj", Q, H);
            l.k = linear(a + "k_proj", KV, H);
            l.v = linear(a + "v_proj", KV, H);
            l.gate = linear(a + "gate_proj", Q, H);
            l.o = linear(a + "o_proj", H, Q);
            l.ff_gate = linear(f + "gate_proj", I, H, true);
            l.up = linear(f + "up_proj", I, H, true);
            l.down = linear(f + "down_proj", H, I, true);
            require(l.ff_gate.act == l.up.act, "Inconsistent SwiGLU input scales");
        }
        if (device) {
            float freq[64];
            for (int i = 0; i < 64; ++i)
                freq[i] = 1.f / float(std::pow(500000., i / 64.));
            w.freq = device->take<float>(64);
            GLIMMER_CUDA(cudaMemcpy(w.freq, freq, sizeof freq, cudaMemcpyHostToDevice));
            GLIMMER_CUDA(cudaStreamSynchronize(s));
            for (auto& [name, shard] : c.shards)
                posix_fadvise(shard.fd, 0, 0, POSIX_FADV_DONTNEED);
        }
        return w;
    }
};
} // namespace
void verify_checkpoint(const fs::path& path) {
    Checkpoint c(path);
    Upload(c, nullptr, nullptr).run();
}
Weights load(const fs::path& path, Arena& storage, cudaStream_t s) {
    Checkpoint c(path);
    return Upload(c, &storage, s).run();
}
} // namespace glimmer
