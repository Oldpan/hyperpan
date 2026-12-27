// White-box tests use the private launchers in a single TU. Do not link a second copy.
#include "src/glimmer/kern/kernels.cu"
#include <vector>
#include <cstdio>
#include <cmath>

namespace glimmer {
namespace {
struct Buffers {
    std::vector<void*> owners;
    template <class T> T* get(size_t n) {
        T* p{};
        GLIMMER_CUDA(cudaMallocManaged(&p, n * sizeof(T)));
        owners.push_back(p);
        return p;
    }
    ~Buffers() {
        for (auto p : owners)
            cudaFree(p);
    }
};
void sync() {
    GLIMMER_CUDA(cudaGetLastError());
    GLIMMER_CUDA(cudaDeviceSynchronize());
}
struct Test {
    const char* name;
    double err = 0;
    int count = 0;
    void compare(float actual, float expected) {
        ++count;
        err = std::max(err, std::isfinite(actual) ? std::abs(double(actual) - expected) : 1.e30);
    }
    void finish(double bound) {
        std::printf("%s n=%d max_abs=%.8g bound=%.8g %s\n", name, count, err, bound,
                    err <= bound ? "PASS" : "FAIL");
        if (!count || err > bound)
            throw std::runtime_error(name);
    }
};
void norms() {
    Buffers b;
    auto h = b.get<Bf>(H), x = b.get<Bf>(H), y = b.get<Bf>(H);
    auto weights = b.get<float>(H);
    auto codes = b.get<uint8_t>(H / 2), scales = b.get<uint8_t>(H / 16);
    std::fill_n(codes, H / 2, 0x22);
    std::fill_n(scales, H / 16, 0x38);
    std::fill_n(weights, H, 1.5f);
    auto id = b.get<int>(1);
    *id = 0;
    tf_mg_embed_nvfp4<<<1, 256>>>(id, codes, scales, 2.f, h, H, 1, pre, nullptr);
    tf_mg_embed_nvfp4<<<1, 256>>>(id, codes, scales, 2.f, x, H, 0, pre, nullptr);
    tf_mg_rmsnorm<<<1, 256>>>(h, weights, y, H, pre, 0);
    sync();
    Test t{"raw/scaleless embedding and RMSNorm"};
    for (int i = 0; i < H; ++i) {
        t.compare(h[i], 1);
        t.compare(x[i], 2);
        t.compare(y[i], 1.5);
    }
    t.finish(0);
    tf_mg_postnorm_add_rmsnorm<<<1, 256>>>(h, x, weights, weights, y, H, post, pre, 0);
    sync();
    Test p{"postnorm, residual and next RMSNorm"};
    for (int i = 0; i < H; ++i) {
        p.compare(h[i], 2.5);
        p.compare(y[i], 1.5);
    }
    p.finish(0);
}
void matrices() {
    Buffers b;
    constexpr int m = 257, k = 1536, n = 128;
    auto a = b.get<uint8_t>(m * k / 2), sa = b.get<uint8_t>(m * k / 16), c = b.get<uint8_t>(n * k / 2),
         sc = b.get<uint8_t>(n * k / 16);
    auto x = b.get<__half>(m * k);
    auto out = b.get<Bf>(m * n);
    auto act = b.get<float>(m);
    Linear w{Precision::nvfp4, b.get<uint8_t>(n * k / 2), b.get<uint8_t>(n * k / 16), 1.f / 64, 1, n, k};
    auto sign = [](int i, int j) { return ((i * 137 + j * 19 + j / 7) % 13) < 6 ? 1 : -1; };
    for (int i = 0; i < m; ++i) {
        act[i] = 1;
        for (int j = 0; j < k; j += 2) {
            auto byte = [&](int r) {
                return uint8_t((sign(r, j) > 0 ? 2 : 10) | (sign(r, j + 1) > 0 ? 32 : 160));
            };
            a[(i * k + j) / 2] = byte(i);
            if (i < n)
                c[(i * k + j) / 2] = byte(i + 2);
            x[i * k + j] = float(sign(i, j));
            x[i * k + j + 1] = float(sign(i, j + 1));
        }
    }
    std::fill_n(sa, m * k / 16, 0x38);
    std::fill_n(sc, n * k / 16, 0x38);
    std::vector<float> expected(m * n);
    for (int r = 0; r < m; ++r)
        for (int col = 0; col < n; ++col) {
            int sum = 0;
            for (int j = 0; j < k; ++j)
                sum += sign(r, j) * sign(col + 2, j);
            expected[r * n + col] = sum * w.scale;
        }
    pack(nullptr, w, c, sc, true);
    sync();
    Test g{"NVFP4 decode M=1,16,17,32,33,64"};
    for (int rows : {1, 16, 17, 32, 33, 64}) {
        decode(nullptr, reinterpret_cast<Bf*>(x), rows, k, {{w, out}});
        sync();
        for (int i = 0; i < rows * n; ++i)
            g.compare(out[i], float(Bf(expected[i])));
    }
    g.finish(0);
    Maps map(a, sa, k, m);
    prefill(nullptr, map, act, m, k, {{w, out}});
    sync();
    Test q{"TMA dynamic QKVG GEMM"};
    for (int i = 0; i < m * n; ++i)
        q.compare(out[i], float(Bf(expected[i])));
    q.finish(0);
    tf_mg_nvfp4_gemm_bf16_tma_256<<<2, 256, 89152>>>(map.values, map.scales, reinterpret_cast<uint32_t*>(w.codes),
                                                     w.scales, w.scale, out, m, n, k, 2);
    sync();
    Test d{"NOBAR UNR6 TMA down GEMM"};
    for (int i = 0; i < m * n; ++i)
        d.compare(out[i], float(Bf(expected[i])));
    d.finish(0);
    pack(nullptr, w, c, sc, false);
    project(nullptr, n / 64, 17408, tf_mg_w4a16_head_softcap16_f16, reinterpret_cast<const uint16_t*>(x), w.codes,
            w.scales, w.scale, 0.19611613513818404f, 20.f, out, static_cast<uint32_t*>(nullptr), 1, n, n, k, k, 1);
    sync();
    Test cap{"W4A16 head softcap"};
    for (int j = 0; j < n; ++j)
        cap.compare(out[j], 20.f * std::tanh(expected[j] * 0.19611613513818404f / 20.f));
    cap.finish(.02);
}
void attention_case(bool swa, bool fp8) {
    Buffers b;
    constexpr int rows = 35, base = ring * page - 16;
    Workspace x;
    auto table = b.get<int>(16);
    for (int i = 0; i < 16; ++i)
        table[i] = swa ? i % ring : i;
    Cache kv{b.get<Bf>(16 * page * KV), b.get<Bf>(16 * page * KV), table, fp8};
    auto freq = b.get<float>(64);
    for (int i = 0; i < 64; ++i)
        freq[i] = 1 / std::pow(500000., i / 64.);
    x.q = b.get<Bf>(chunk * Q);
    x.k = b.get<Bf>(chunk * KV);
    x.v = b.get<Bf>(chunk * KV);
    x.gate = b.get<Bf>(rows * Q);
    x.attn = b.get<Bf>(rows * Q);
    x.q_norm = b.get<Bf>(Q);
    x.kv_out = b.get<Bf>(2 * KV);
    x.pos = b.get<int>(1);
    x.blocks = b.get<uint8_t>(16 * page * 1024);
    x.po = b.get<float>(Q * 64);
    x.pm = b.get<float>(32 * 64);
    x.pl = b.get<float>(32 * 64);
    std::fill_n(x.q, chunk * Q, Bf(1.f));
    std::fill_n(x.k, chunk * KV, Bf(2.f));
    std::fill_n(x.v, chunk * KV, Bf(1.f));
    std::fill_n(x.gate, rows * Q, Bf(0.f));
    auto write = [&](int pos, int n) {
        tf_mg_qk_norm_rope_paged_prefill<<<n, 256>>>(x.q, x.k, x.v, freq, kv.key, kv.value, table,
                                                     page * kv.stride(), pos, 32, 2, swa, scale_q, pre, fp8);
        sync();
    };
    write(3, 1);
    Test q{swa ? "NEOX QK RMSNorm" : "NoPE QK RMSNorm"};
    auto packed = reinterpret_cast<const uint8_t*>(kv.key + 3 * kv.stride());
    for (int i = 0; i < 128; ++i) {
        auto theta = swa ? 3 * freq[i % 64] : 0;
        auto rot = std::cos(theta) + (i < 64 ? -1 : 1) * std::sin(theta);
        q.compare(x.q[i], rot * float(Bf(scale_q)));
        float kval;
        if (fp8) {
            __nv_fp8_e4m3 code;
            code.__x = packed[i];
            kval = float(code) * float(reinterpret_cast<const __half*>(packed + 256)[i / 32]);
        } else
            kval = float(kv.key[3 * KV + i]);
        q.compare(kval, rot);
    }
    q.finish(fp8 ? .09 : .025);
    // Zero keys give an exact uniform mean. Old rows with different values
    // distinguish the window from a full causal mask after wrapping page 12.
    std::fill_n(x.k, chunk * KV, Bf(0.f));
    for (int p = 0; p < base; p += 2048) {
        std::fill_n(x.v, chunk * KV, Bf(p < 4096 ? 4.f : 1.f));
        write(p, std::min(2048, base - p));
    }
    std::fill_n(x.v, chunk * KV, Bf(3.f));
    std::fill_n(x.q, chunk * Q, Bf(1.f));
    auto average = [&](int end) {
        int first = swa ? end - window : 0;
        int old = std::max(0, 4096 - first);
        return float(old * 4 + base - first - old + (end - base) * 3) / (end - first) * .5f;
    };
    attention(nullptr, x, kv, freq, swa, base, rows, false);
    sync();
    Test a{swa ? (fp8 ? "FA2 SWA FP8 ring wrap" : "FA2 SWA BF16 ring wrap")
               : (fp8 ? "FA2 full FP8" : "FA2 full BF16")};
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < Q; ++j)
            a.compare(x.attn[r * Q + j], average(base + r + 1));
    a.finish(.015);
    *x.pos = base + rows;
    attention(nullptr, x, kv, freq, swa, base + rows, 1, true);
    sync();
    Test z{fp8 ? "FP8 GQA pack/unpack and gate" : "BF16 GQA and gate"};
    for (int j = 0; j < Q; ++j)
        z.compare(float(reinterpret_cast<__half*>(x.attn)[j]), average(base + rows + 1));
    z.finish(.003);
}
} // namespace
} // namespace glimmer
int main() try {
    glimmer::initialize();
    glimmer::norms();
    glimmer::matrices();
    for (bool swa : {true, false})
        for (bool fp8 : {true, false})
            glimmer::attention_case(swa, fp8);
    puts("All Glimmer kernel comparisons passed");
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
