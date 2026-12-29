// CPU oracles for the SM121 vision kernels. Use different arithmetic and
// indexing from the device, including explicit E2M1 and E4M3 decoding.
#include "src/glimmer/kern/vision.cuh"
#include "src/glimmer/kern/vision_gemm.cuh"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {
using namespace glimmer::vision;
using glimmer::Precision;
std::mt19937 random_bits(121);
float rnd() { return std::uniform_real_distribution<float>(-1, 1)(random_bits); }
float value(Word w) { return std::bit_cast<float>(uint32_t(w) << 16); }
Word rounded(float x) {
    unsigned raw = std::bit_cast<uint32_t>(x);
    return (raw + 0x7fff + ((raw >> 16) & 1)) >> 16;
}
double e4(int v) {
    int e = (v >> 3) & 15;
    return std::ldexp(double((e ? 8 : 0) + (v & 7)), std::max(1, e) - 10) * (v & 128 ? -1 : 1);
}
double gelu(double x) { return x * .5 * std::erfc(-x / std::sqrt(2.)); }
struct Memory {
    std::vector<void*> pointers;
    ~Memory() {
        for (auto p : pointers)
            cudaFree(p);
    }
    template <class T = Word> T* get(int n) {
        T* p;
        GLIMMER_CUDA(cudaMallocManaged(&p, size_t(n) * sizeof(T)));
        pointers.push_back(p);
        return p;
    }
    Word* random(int n) {
        auto p = get(n);
        for (int i = 0; i < n; ++i)
            p[i] = rounded(rnd());
        return p;
    }
};
int passed = 0;
template <class F> void check(const char* name, Word* y, int size, F ref, double atol = 0) {
    GLIMMER_CUDA(cudaGetLastError());
    GLIMMER_CUDA(cudaDeviceSynchronize());
    double worst = 0, ratio = 0, err2 = 0;
    for (int i = 0; i < size; ++i) {
        double want = ref(i), have = value(y[i]);
        if (!std::isfinite(have) || !std::isfinite(want))
            throw std::runtime_error(name);
        double err = std::abs(have - want);
        worst = std::max(worst, err);
        err2 += err * err;
        if (err > 0)
            ratio = std::max(ratio, err / (atol > 0 ? (atol + .004 * std::abs(want)) : 1.e-30));
    }
    std::printf("%-23s n=%d max_abs=%.8g rms=%.8g max_error_over_bound=%.6g\n", name, size, worst,
                std::sqrt(err2 / size), ratio);
    if (ratio > 1)
        throw std::runtime_error(name);
    ++passed;
}
void matrices() {
    constexpr int m = 131, n = 256, k = 96;
    Memory mem;
    Word* x = mem.random(m * k), *y = mem.get(m * n);
    auto bytes = mem.get<uint8_t>(n * k), scales = mem.get<uint8_t>(n * k / 16);
    auto weights = mem.random(n * k);
    for (auto type : {Precision::bf16, Precision::fp8, Precision::nvfp4}) {
        for (int i = 0; i < n * k; ++i)
            bytes[i] = type == Precision::fp8 ? (random_bits() % 126) | (random_bits() & 128) : random_bits();
        for (int i = 0; i < n * k / 16; ++i)
            scales[i] = type == Precision::fp8 ? 116 + random_bits() % 5 : 24 + random_bits() % 60;
        Matrix w{type, type == Precision::bf16 ? reinterpret_cast<uint8_t*>(weights) : bytes,
                 scales, .0387f, n, k, nullptr};
        const char* name;
        if (type == Precision::fp8) {
            name = "MXFP8 E8M0/32";
            tf_mg_vis_gemm_mxfp8<<<dim3(n / 128, (m + 127) / 128), 256>>>(x, w, y, m);
        } else if (type == Precision::nvfp4) {
            name = "NVFP4 E4M3/16";
            tf_mg_vis_gemm_nvfp4<<<dim3(n / 128, (m + 127) / 128), 256>>>(x, w, y, m);
        } else {
            name = "BF16";
            tf_mg_vis_gemm_bf16<<<dim3(n / 128, (m + 127) / 128), 256>>>(x, w, y, m);
        }
        check(name, y, m * n, [&](int i) {
            double sum = 0;
            for (int j = 0; j < k; ++j) {
                int idx = (i % n) * k + j;
                double b = value(weights[idx]);
                if (type == Precision::fp8)
                    b = std::ldexp(e4(bytes[idx]), int(scales[idx / 32]) - 127);
                if (type == Precision::nvfp4) {
                    constexpr double table[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
                    int t = (bytes[idx / 2] >> (4 * (idx & 1))) & 15;
                    b = table[t & 7] * (t & 8 ? -1 : 1) * e4(scales[idx / 16]) * w.scale;
                }
                sum += double(value(x[(i / n) * k + j])) * value(rounded(b));
            }
            return sum;
        }, 5.e-5);

        // Compare the fused code to the separate FP64-checked kernels
        // bit-for-bit, including the original projection rounding.
        using mg_vis::Epilogue;
        auto fused = mem.get(m * n), expect = mem.get(m * n), residual = mem.random(m * n);
        auto bias = mem.random(n);
        for (auto op : {Epilogue::linear, Epilogue::gelu, Epilogue::residual}) {
            w.bias = bias;
            std::copy_n(op == Epilogue::residual ? residual : y, m * n, expect);
            std::copy_n(residual, m * n, fused);
            dim3 grid(1, m);
            if (op == Epilogue::residual)
                tf_mg_vis_bias_res_add<<<grid, 256>>>(expect, y, bias, m, n);
            else if (op == Epilogue::gelu)
                tf_mg_vis_bias_gelu<<<grid, 256>>>(expect, bias, m, n);
            else
                tf_mg_vis_add_bias<<<grid, 256>>>(expect, bias, m, n);
            if (type == Precision::fp8)
                tf_mg_vis_gemm_mxfp8<<<dim3(n / 128, (m + 127) / 128), 256>>>(x, w, fused, m, op);
            else if (type == Precision::nvfp4)
                tf_mg_vis_gemm_nvfp4<<<dim3(n / 128, (m + 127) / 128), 256>>>(x, w, fused, m, op);
            else
                tf_mg_vis_gemm_bf16<<<dim3(n / 128, (m + 127) / 128), 256>>>(x, w, fused, m, op);
            check(op == Epilogue::linear ? "fused bias" : op == Epilogue::gelu ? "fused GELU" : "fused residual",
                  fused, m * n, [&](int i) { return value(expect[i]); });
        }
    }
}
void pointwise() {
    constexpr int m = 17, d = 1536, n = m * d;
    Memory mem;
    auto x = mem.random(n), b = mem.random(d), w = mem.random(d), y = mem.get(n);
    dim3 grid(d / 256, m);
    auto copy = [&] { std::copy_n(x, n, y); };
    copy();
    tf_mg_vis_add_bias<<<grid, 256>>>(y, b, m, d);
    check("bias", y, n, [&](int i) { return value(rounded(value(x[i]) + value(b[i % d]))); });
    copy();
    tf_mg_vis_gelu<<<grid, 256>>>(y, m, d);
    check("GELU", y, n, [&](int i) { return gelu(value(x[i])); }, 1.e-6);
    copy();
    tf_mg_vis_bias_gelu<<<grid, 256>>>(y, b, m, d);
    check("bias + GELU", y, n, [&](int i) { return gelu(value(x[i]) + value(b[i % d])); }, 1.e-6);
    copy();
    auto upd = mem.random(n);
    tf_mg_vis_bias_res_add<<<grid, 256>>>(y, upd, b, m, d);
    check("residual + bias", y, n, [&](int i) {
        return value(rounded(value(x[i]) + value(upd[i]) + value(b[i % d])));
    });
    tf_mg_vis_layer_norm<<<m, 256>>>(x, w, b, y, m, d, 1.e-5f);
    check("layer norm", y, n, [&](int i) {
        double sum = 0, ss = 0;
        for (int j = 0; j < d; ++j) {
            double a = value(x[i / d * d + j]);
            sum += a;
            ss += a * a;
        }
        double mean = sum / d;
        return (value(x[i]) - mean) / std::sqrt(ss / d - mean * mean + 1.e-5) * value(w[i % d]) + value(b[i % d]);
    }, 2.e-6);
    auto h = mem.random(output), z = mem.get(output);
    double ss = 0;
    for (int i = 0; i < output; ++i)
        ss += double(value(h[i])) * value(h[i]);
    tf_mg_vis_rms_norm_weightless<<<1, 256>>>(h, z, 1, output, 1.e-5f);
    check("perception_emb_norm", z, output, [&](int i) { return value(h[i]) / std::sqrt(ss / output + 1.e-5); },
          1.e-6);
}
void spatial() {
    Memory mem;
    constexpr int h = 36, w = 10, d = 20, m = h * w, k = patch_values;
    auto x = mem.get<float>(m * k);
    for (int i = 0; i < m * k; ++i)
        x[i] = rnd() * .01f;
    auto weight = mem.random(d * k), table = mem.random(1024 * d), y = mem.get(m * d);
    tf_mg_vis_patch_embed<<<dim3(d / 4, m), 128>>>(x, weight, table, y, m, k, d, h, w, 32, 32, 1);
    check("patch + bilinear pos", y, m * d, [&](int i) {
        int r = i / d, c = i % d;
        double sum = 0;
        for (int j = 0; j < k; ++j)
            sum += double(x[r * k + j]) * value(weight[c * k + j]);
        double py = (r / w + .5) * 32 / h - .5, px = (r % w + .5) * 32 / w - .5;
        for (int a = int(floor(py)); a <= floor(py) + 1; ++a)
            for (int b = int(floor(px)); b <= floor(px) + 1; ++b)
                if (a >= 0 && b >= 0 && a < 32 && b < 32)
                    sum += value(table[(a * 32 + b) * d + c]) * (1 - abs(py - a)) * (1 - abs(px - b));
        return sum;
    }, 1.e-5);
    auto src = mem.random(m * d);
    auto map = mem.get<unsigned>(m);
    for (int i = 0; i < m; ++i)
        map[i] = (i * 7) % m;
    tf_mg_vis_permute<<<dim3(1, m), 256>>>(src, y, map, m, d);
    check("permutation", y, m * d, [&](int i) { return value(src[map[i / d] * d + i % d]); });
    auto at = [&](int i, int j) {
        int r = i / d, row = (r / (w / 2)) * 2 + j / 2, col = (r % (w / 2)) * 2 + j % 2;
        return value(src[(row * w + col) * d + i % d]);
    };
    tf_mg_vis_pixel_shuffle<<<dim3(1, m / 4), 256>>>(src, y, h, w, d);
    check("pixel shuffle", y, m * d, [&](int i) { return at(i / 4, i % 4); });
    tf_mg_vis_video_pool<<<dim3(1, m / 4), 256>>>(src, y, h, w, d);
    check("pool", y, m * d / 4, [&](int i) {
        return value(rounded((at(i, 0) + at(i, 1) + at(i, 2) + at(i, 3)) / 4));
    });
}
void attention() {
    Memory mem;
    constexpr int m = 197, d = head_dim, nh = 2, n = m * d * nh;
    auto q = mem.random(n), k = mem.random(n), v = mem.random(n), o = mem.get(n);
    auto c = mem.get<float>(m * 48), s = mem.get<float>(m * 48);
    auto tiles = mem.get<uint3>(m);
    int count = 0;
    for (auto [lo, hi] : {std::pair{0, 19}, {19, 147}, {147, m}})
        for (int t = lo; t < hi; t += 64)
            tiles[count++] = make_uint3(t, lo, hi);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < 48; ++j) {
            double angle = (1 + (j < 24 ? i % 7 : i / 7)) * std::pow(10000., -(j % 24) / 24.);
            c[48 * i + j] = std::cos(angle);
            s[48 * i + j] = std::sin(angle);
        }
    }
    std::vector<Word> before(q, q + n);
    tf_mg_vis_rope2d<<<dim3(1, m), 256>>>(q, k, c, s, m, nh, d, 48);
    check("2D RoPE", q, n, [&](int i) {
        int j = i / (nh * d) * 48 + i % 48;
        return double(value(before[i])) * c[j] +
               (i % d < 48 ? -value(before[i + 48]) : value(before[i - 48])) * double(s[j]);
    }, 1.e-6);
    for (bool full : {false, true}) {
        std::vector<double> ref(n);
        auto segment = [](int r) { return r < 19 ? 0 : r < 147 ? 1 : 2; };
        for (int r = 0; r < m; ++r)
            for (int h = 0; h < nh; ++h) {
                int dst = (r * nh + h) * d;
                double den = 0;
                for (int j = 0; j < m; ++j) {
                    if (!full && segment(j) != segment(r))
                        continue;
                    int src = (j * nh + h) * d;
                    double dot = 0;
                    for (int b = 0; b < d; ++b)
                        dot += double(value(q[dst + b])) * value(k[src + b]);
                    double a = std::exp(dot / std::sqrt(double(d)));
                    den += a;
                    for (int b = 0; b < d; ++b)
                        ref[dst + b] += a * value(v[src + b]);
                }
                for (int b = 0; b < d; ++b)
                    ref[dst + b] /= den;
            }
        tf_mg_vis_attn<<<dim3(nh, full ? (m + 63) / 64 : count), 128>>>(
            q, k, v, o, full ? nullptr : tiles, m, nh, 1.f / sqrtf(d));
        check(full ? "full attention" : "window attention", o, n, [&](int i) { return ref[i]; }, 1.e-6);
    }
    // Exactly representable oracle: uniform attention over 128 keys,
    // summing two tiles of small integers. Every BF16 bit must agree.
    std::fill_n(q, n, Word{});
    for (int i = 0; i < n; ++i)
        v[i] = rounded(float(int(random_bits() % 9) - 4));
    tf_mg_vis_attn<<<dim3(nh, 2), 128>>>(q, k, v, o, nullptr, 128, nh, 1.f / sqrtf(d));
    check("exact uniform attention", o, 128 * nh * d, [&](int i) {
        double sum = 0;
        for (int j = 0; j < 128; ++j)
            sum += value(v[j * nh * d + i % (nh * d)]);
        return sum / 128;
    });
}
} // namespace
int main() try {
    matrices();
    pointwise();
    spatial();
    attention();
    std::printf("%d vision comparisons passed\n", passed);
} catch (const std::exception& e) {
    std::fprintf(stderr, "Failed: %s\n", e.what());
    return 1;
}
