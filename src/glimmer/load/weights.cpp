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
    bool draft;
    explicit Checkpoint(const fs::path& dir, bool assistant = false)
        : quant(dir / "hf_quant_config.json"), draft(assistant) {
        JsonFile cfg(dir / "config.json"), index(dir / "model.safetensors.index.json");
        if (draft) {
            auto c = cfg.root(), d = c["dflash_config"], q = quant.root()["quantization"];
            require(c["architectures"][0].as_string() == "DFlash2DraftModel" && c["hidden_size"].as_int64() == H &&
                        c["intermediate_size"].as_int64() == I && c["vocab_size"].as_int64() == vocab &&
                        c["num_hidden_layers"].as_int64() == 5 && c["num_target_layers"].as_int64() == layers &&
                        c["num_attention_heads"].as_int64() == 32 && c["num_key_value_heads"].as_int64() == 8 &&
                        c["head_dim"].as_int64() == 128 && c["is_causal"].is_bool() && !c["is_causal"].as_bool() &&
                        c["sliding_window"].as_int64() == window && c["rms_norm_eps"].as_double() == 1e-5 &&
                        c["rope_parameters"]["rope_theta"].as_double() == 500000 &&
                        c["hidden_act"].as_string() == "silu" && c["use_sliding_window"].as_bool() &&
                        d["block_size"].as_int64() == block && d["mask_token_id"].as_int64() == mask_id &&
                        d["conv_kernel_size"].as_int64() == 2 && d["conv_group_size"].as_int64() == 16 &&
                        d["selector_rank"].as_int64() == rank && d["selector_top_k"].as_int64() == 16 &&
                        d["target_layer_ids"].size() == 5 && q["quant_algo"].as_string() == "W4A16_NVFP4" &&
                        q["group_size"].as_int64() == 16,
                    "Unsupported DFlash-2 assistant");
            for (int i = 0; i < 5; ++i)
                require(d["target_layer_ids"][i].as_int64() == tap_layers[i] &&
                            c["layer_types"][i].as_string() == "sliding_attention",
                        "DFlash-2 layer schedule mismatch");
        } else {
            auto c = cfg.root()["text_config"];
            require(cfg.root()["model_type"].as_string() == "muse_glimmer" && c["hidden_size"].as_int64() == H &&
                        c["intermediate_size"].as_int64() == I && c["vocab_size"].as_int64() == vocab &&
                        c["num_hidden_layers"].as_int64() == layers && c["num_key_value_heads"].as_int64() == 2 &&
                        c["num_attention_heads"].as_int64() == 32 && c["head_dim"].as_int64() == 128 &&
                        c["sliding_window"].as_int64() == window &&
                        c["max_position_embeddings"].as_int64() == max_ctx &&
                        c["rms_norm_eps"].as_double() == 1e-5 && c["post_norm_eps"].as_double() == 1e-8 &&
                        c["qk_scale_factor"].as_double() == 3.87 &&
                        c["final_logit_softcapping"].as_double() == 20 &&
                        c["output_multiplier"].as_double() == 0.19611613513818404 &&
                        !c["tie_word_embeddings"].as_bool(),
                    "Unsupported Glimmer architecture");
            for (int i = 0; i < layers; ++i) {
                require(c["layer_types"][i].as_string() == (sliding(i) ? "sliding_attention" : "full_attention") &&
                            c["layer_rope_theta"][i].is_number() &&
                            c["layer_rope_theta"][i].as_double() == (sliding(i) ? 500000 : 0),
                        "Unexpected layer schedule");
            }
            require(quant.root()["quantization"]["quant_algo"].as_string() == "MIXED_PRECISION",
                    "Unsupported quantization");
        }
        std::map<string, string> expected;
        for (auto [name, file] : index.root()["weight_map"].members()) {
            auto f = str(file);
            require(f.ends_with(".safetensors") && fs::path(f).filename() == f, "Invalid shard path");
            shards.try_emplace(f, dir / f);
            expected.emplace(name, f);
        }
        require(shards.size() == (draft ? 1 : 5) && expected.size() == (draft ? 153 : 2778),
                "Wrong shard or tensor count");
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
                if (draft || name.starts_with("model.language_model.") || name.starts_with("lm_head.")) {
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
    bool keep_mlp;
    uint8_t *codes{}, *scales{};
    static constexpr size_t buffer = 32u << 20;
    struct HostFree {
        void operator()(void* p) const { cudaFreeHost(p); }
    };
    std::unique_ptr<void, HostFree> host;
    Upload(const Checkpoint& ck, Arena* dev, cudaStream_t stream, bool keep = false)
        : c(ck), device(dev), s(stream), keep_mlp(keep) {
        if (!device)
            return;
        device->allocate(c.bytes + (8u << 20) + (keep_mlp ? mlp_view_bytes : 0));
        stage.allocate(size_t(vocab) * H * 9 / 16);
        codes = stage.take<uint8_t>(size_t(vocab) * H / 2);
        scales = stage.take<uint8_t>(size_t(vocab) * H / 16);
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
            (void)posix_fadvise(t.shard->fd, t.offset + off, n, POSIX_FADV_DONTNEED);
        }
    }
    float* norm(const string& name, bool centered = true, int width = H) {
        const auto& t = c.get(name + ".weight", "BF16", {width});
        if (!device)
            return nullptr;
        uint16_t raw[H];
        float vals[H];
        t.shard->read(t.offset, raw, width * sizeof(uint16_t));
        for (int i = 0; i < width; ++i)
            vals[i] = std::bit_cast<float>(uint32_t(raw[i]) << 16) + (centered ? 1.f : 0.f);
        auto p = device->take<float>(width);
        GLIMMER_CUDA(cudaMemcpy(p, vals, width * sizeof(float), cudaMemcpyHostToDevice));
        return p;
    }
    Linear linear(const string& name, int n, int k, bool mlp = false) {
        auto info = c.quant.root()["quantization"]["quantized_layers"][name];
        if (!c.draft)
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
            if (mlp && keep_mlp)
                w.decode_codes = device->take<uint8_t>(a.size);
            pack(s, w, codes, scales, name != "lm_head");
        }
        return w;
    }
    Bf* bf16(const string& name, std::vector<int> shape) {
        const auto& t = c.get(name, "BF16", std::move(shape));
        if (!device)
            return nullptr;
        auto ptr = device->take<Bf>(t.size / sizeof(Bf));
        copy(t, reinterpret_cast<uint8_t*>(ptr));
        return ptr;
    }
    Conv convolution(const string& name) {
        constexpr int n = H / 4;
        Conv v;
        v.base = bf16(name + ".base_kernel", {2, 2, H});
        const auto& t = c.get(name + ".kernel_projection.weight", "BF16", {n, H});
        if (!device)
            return v;
        // Like the GB10 implementation, repack only the dynamic convolution
        // projection at load time. The two lag kernels stay BF16.
        t.shard->read(t.offset, host.get(), t.size);
        float peak = 0;
        for (size_t i = 0; i < t.size / 2; ++i) {
            auto val = std::bit_cast<float>(uint32_t(static_cast<uint16_t*>(host.get())[i]) << 16);
            require(std::isfinite(val), "Invalid convolution weight");
            peak = std::max(peak, std::abs(val));
        }
        v.projection = {Precision::w4a16,
                        device->take<uint8_t>(n * H / 2),
                        device->take<uint8_t>(n * H / 16),
                        peak > 0 ? peak / (448 * 6) : 1,
                        0,
                        n,
                        H};
        auto raw = reinterpret_cast<Bf*>(codes + n * H / 2);
        GLIMMER_CUDA(cudaMemcpyAsync(raw, host.get(), t.size, cudaMemcpyHostToDevice, s));
        pack_conv(s, v.projection, raw, codes, scales);
        GLIMMER_CUDA(cudaStreamSynchronize(s));
        return v;
    }
    DraftWeights assistant() {
        DraftWeights w;
        w.fc = linear("fc", H, tap_width);
        w.hidden = norm("hidden_norm", false);
        w.norm = norm("norm", false);
        w.projection = bf16("candidate_selector.hidden_projection.weight", {rank, H});
        w.pred = bf16("candidate_selector.predecessor_codebook", {vocab, rank});
        w.succ = bf16("candidate_selector.successor_codebook", {vocab, rank});
        for (int i = 0; i < 5; ++i) {
            auto& l = w.layer[i];
            string p = "layers." + std::to_string(i) + ".", a = p + "self_attn.", f = p + "mlp.";
            l.input = norm(p + "input_layernorm", false);
            l.post = norm(p + "post_attention_layernorm", false);
            l.qn = norm(a + "q_norm", false, 128);
            l.kn = norm(a + "k_norm", false, 128);
            l.q = linear(a + "q_proj", Q, H);
            l.k = linear(a + "k_proj", dk, H);
            l.v = linear(a + "v_proj", dk, H);
            l.o = linear(a + "o_proj", H, Q);
            l.gate = linear(f + "gate_proj", I, H);
            l.up = linear(f + "up_proj", I, H);
            l.down = linear(f + "down_proj", H, I);
            l.attention = convolution(p + "attention_conv");
            l.mlp = convolution(p + "mlp_conv");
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
void verify_drafter(const fs::path& path) {
    Checkpoint c(path, true);
    Upload(c, nullptr, nullptr).assistant();
}
DraftWeights load_drafter(const fs::path& path, Arena& storage, cudaStream_t s) {
    Checkpoint c(path, true);
    return Upload(c, &storage, s).assistant();
}
void verify_checkpoint(const fs::path& path) {
    Checkpoint c(path);
    Upload(c, nullptr, nullptr).run();
}
Weights load(const fs::path& path, Arena& storage, cudaStream_t s, bool mlp_view) {
    Checkpoint c(path);
    return Upload(c, &storage, s, mlp_view).run();
}
} // namespace glimmer
