// White-box tests use the private launchers in a single TU. Do not link a second copy.
#include "src/glimmer/kern/kernels.cu"
#include <vector>
#include <cstdio>
#include <cmath>
#include <cstring>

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
    Test layouts{"Paired and unrolled wide verification projections"};
    auto original = b.get<uint8_t>(n * k / 2);
    auto paired = b.get<uint8_t>(n * k / 2);
    Linear copy = w;
    copy.codes = original;
    pack(nullptr, copy, c, sc, false);
    auto check = [&](auto kernel, int smem) {
        auto params = parts({{copy, out}}, 64);
        project(nullptr, params.total_ct, smem, kernel, reinterpret_cast<const uint16_t*>(x), params, 64, k, k, 1);
        sync();
        for (int i = 0; i < 64 * n; ++i)
            layouts.compare(out[i], float(Bf(expected[i])));
    };
    check(tf_mg_w4a16_down64_qmmf, 31488);
    tf_mg_qmmf_to_mma4_inplace<<<n * k / 4096, 256>>>(reinterpret_cast<uint2*>(original), n * k / 512,
                                                       reinterpret_cast<uint2*>(paired));
    copy.codes = paired;
    check(tf_mg_w4a16_decode_many64_s4_paired, 41984);
    layouts.finish(0);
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
    if (!swa) {
        // Three chunks, including a non-aligned first boundary, with a
        // fixed destination pitch across both heads. Compare every byte.
        const int blocks = (base + rows + 31) / 32;
        auto inc = b.get<MgBf16Block32>(blocks * 2);
        int prior = 0;
        for (int end : {2015, 4096, base + rows}) {
            int skip = prior / 32;
            tf_mg_pack_kv_bf16_sw<<<dim3(2, (end + 31) / 32 - skip), 256>>>(
                kv.key, kv.value, kv.table, page * kv.stride(), inc + skip, skip, blocks, end, 2, fp8);
            prior = end;
        }
        sync();
        Test packed_equal{fp8 ? "Incremental FP8 KV bit parity" : "Incremental BF16 KV bit parity"};
        packed_equal.compare(std::memcmp(inc, x.blocks, blocks * 2 * sizeof(*inc)), 0);
        packed_equal.finish(0);
    }
    *x.pos = base + rows;
    attention(nullptr, x, kv, freq, swa, base + rows, 1, true);
    sync();
    Test z{fp8 ? "FP8 GQA pack/unpack and gate" : "BF16 GQA and gate"};
    for (int j = 0; j < Q; ++j)
        z.compare(float(reinterpret_cast<__half*>(x.attn)[j]), average(base + rows + 1));
    z.finish(.003);
}
void vocabulary_tail() {
    Buffers b;
    constexpr int k = 256, n = vocab, rows = 64;
    auto codes = b.get<uint8_t>(size_t(n) * k / 2), scales = b.get<uint8_t>(size_t(n) * k / 16);
    Linear w{
        Precision::w4a16, b.get<uint8_t>(size_t(n) * k / 2), b.get<uint8_t>(size_t(n) * k / 16), 1.f, 0, n, k};
    std::fill_n(codes, n * k / 2, 0);
    std::fill_n(codes + (n - 64) * k / 2, 64 * k / 2, 0x22);
    std::fill_n(scales, n * k / 16, 0x38);
    auto x = b.get<__half>(rows * k);
    std::fill_n(x, rows * k, __float2half_rn(1.f));
    auto logits = b.get<Bf>(rows * n);
    auto flags = b.get<uint32_t>(rows);
    std::fill_n(flags, rows, 0);
    pack(nullptr, w, codes, scales, false);
    sync();
    DraftWorkspace d{};
    d.input = b.get<RoundInput>(1);
    *d.input = {};
    d.partial = b.get<float>(rows * 256);
    d.indices = b.get<uint32_t>(rows * 256);
    d.values = b.get<float>(rows * 64);
    d.candidates = b.get<uint32_t>(rows * 64);
    d.samples = b.get<int>(rows);
    int* pos = b.get<int>(rows);
    std::fill_n(pos, rows, 120);
    Test test{"Multi-row head and stable top-64 across the partial final vocabulary tile"};
    for (int m : {16, 32, 64}) {
        GLIMMER_CUDA(cudaMemset(logits, 0, size_t(m) * n * sizeof(Bf)));
        lm_head(nullptr, w, reinterpret_cast<Bf*>(x), logits, flags, m);
        top64(nullptr, logits, d, m, 0);
        sync();
        for (int i = 0; i < m; ++i) {
            test.compare(flags[i], 0);
            for (int j = 0; j < 64; ++j)
                test.compare(d.candidates[i * 64 + j], n - 64 + j);
        }
    }
    test.finish(0);
    auto& p = d.input->params[0];
    p.is_sampled = 1;
    p.top_k = 0;
    p.temperature = 1;
    p.top_p = .001;
    flags[1] = 1;
    tf_mg_sample<<<2, 32>>>(d, pos, flags, 2);
    tf_mg_sample_wide<<<2, 256>>>(d, pos, logits, flags, 2);
    sync();
    Test wide{"Unbounded nucleus tie order and nonfinite guard"};
    wide.compare(d.samples[0], n - 64);
    wide.compare(d.samples[1], -1);
    wide.finish(0);
    p.top_p = .95f;
    flags[1] = 0;
    for (int row = 0; row < rows; ++row) {
        pos[row] = row + 910;
        d.values[row * 64] = 0;
        std::fill_n(logits + row * n, n, Bf(0.f));
    }
    cudaEvent_t start, stop;
    GLIMMER_CUDA(cudaEventCreate(&start));
    GLIMMER_CUDA(cudaEventCreate(&stop));
    Test nucleus{"Wide BF16 p=.95 uniform mass and stable ID tie cutoff"};
    for (int top_k : {0, 120}) {
        p.top_k = top_k;
        tf_mg_sample_wide<<<rows, 256>>>(d, pos, logits, flags, rows);
        sync();
        GLIMMER_CUDA(cudaEventRecord(start));
        for (int i = 0; i < 10; ++i)
            tf_mg_sample_wide<<<rows, 256>>>(d, pos, logits, flags, rows);
        GLIMMER_CUDA(cudaEventRecord(stop));
        sync();
        float ms;
        GLIMMER_CUDA(cudaEventElapsedTime(&ms, start, stop));
        std::printf("wide rows=64 top_k=%d top_p=0.95 ms=%.4f\n", top_k, ms / 10);
        int bound = int(std::ceil((top_k ? top_k : n) * double(p.top_p)));
        for (int i = 0; i < rows; ++i)
            nucleus.compare(d.samples[i] >= 0 && d.samples[i] < bound, 1);
    }
    GLIMMER_CUDA(cudaEventDestroy(start));
    GLIMMER_CUDA(cudaEventDestroy(stop));
    nucleus.finish(0);
}
void draft_window() {
    Buffers b;
    auto q = b.get<Bf>(block * Q), out = b.get<Bf>(block * Q);
    auto k = b.get<Bf>(draft_ring * dk), v = b.get<Bf>(draft_ring * dk);
    DraftWorkspace d{};
    d.input = b.get<RoundInput>(1);
    d.query = q;
    d.key = d.v = k;
    auto table = d.input->rings[0];
    auto lens = d.input->lengths, begins = d.input->begins;
    std::fill_n(q, block * Q, Bf(0));
    std::fill_n(k, draft_ring * dk, Bf(0));
    std::fill_n(v, draft_ring * dk, Bf(0));
    *lens = window - 1;
    constexpr int base = draft_ring + 120;
    *begins = (base - *lens) % draft_ring;
    std::fill_n(v + *begins * dk, dk, Bf(2048));
    table[0] = reinterpret_cast<long long>(k);
    table[1] = reinterpret_cast<long long>(v);
    ring_attention(nullptr, d, out, 0, 1);
    sync();
    Test t{"DFlash wrapped ring at base > 2048 excludes distance 2048"};
    for (int i = 0; i < block * Q; ++i)
        t.compare(float(reinterpret_cast<__half*>(out)[i]), i < Q ? 2048.f / (2047 + block) : 0.f);
    t.finish(.002f);
}
void conv_case() {
    Buffers b;
    constexpr int rows = 32, width = 64;
    auto in = b.get<Bf>(rows * width), dyn = b.get<Bf>(rows * width / 4), base = b.get<Bf>(4 * width),
         out = b.get<Bf>(rows * width);
    for (int r = 0; r < rows; ++r)
        std::fill_n(in + r * width, width, Bf(float(r + 1)));
    std::fill_n(base, 4 * width, Bf(1.f));
    std::fill_n(dyn, rows * width / 4, Bf(.5f));
    tf_mg_df2_conv<<<dim3(1, rows), 256>>>(u16(in), dyn, base, nullptr, reinterpret_cast<uint16_t*>(out), rows,
                                           width, 16, 16, 0, 0, 0, 0);
    sync();
    Test t{"DFlash two-lag grouped conv and stream boundaries"};
    for (int i = 0; i < rows * width; ++i) {
        int r = i / width;
        t.compare(out[i], 1.5f * (r + 1 + (r % 16 ? r : 0)));
    }
    t.finish(0);
}
void tree_case() {
    Buffers b;
    DraftWorkspace d{};
    d.input = b.get<RoundInput>(1);
    *d.input = {};
    d.output = b.get<RoundOutput>(1);
    d.trees = b.get<SelectTreeOut>(1);
    d.ancestors = b.get<uint64_t>(64);
    d.samples = b.get<int>(64);
    auto& p = d.input->params[0];
    p.first_pos = 512;
    p.anchor = 12;
    auto& tree = *d.trees;
    tree.count = 3;
    tree.parents[0] = -1;
    tree.parents[1] = -1;
    tree.parents[2] = 1;
    tree.tokens[0] = 21;
    tree.tokens[1] = 22;
    tree.tokens[2] = 33;
    int *pos = b.get<int>(64), *ids = b.get<int>(64);
    d.samples[0] = 22;
    d.samples[1] = 900;
    d.samples[2] = 33;
    d.samples[3] = 44;
    tf_mg_make_tree<<<1, 64>>>(d, pos, ids, 4, true);
    tf_mg_accept<<<1, 1>>>(d, 4, true);
    sync();
    auto& path = d.output->path[0];
    Test t{"Tree parent mask and accepted path plus bonus"};
    t.compare(path.n, 3);
    t.compare(path.row[1], 2);
    t.compare(path.row[2], 3);
    t.compare(path.token[2], 44);
    t.compare(pos[3], 513);
    t.compare(d.ancestors[3], 13);
    t.finish(0);
    tree.tokens[1] = d.samples[0] = 200008;
    Test stop{"EOT terminates chat but permits raw completion continuation"};
    for (bool enabled : {false, true}) {
        d.input->stop_eot[0] = enabled;
        tf_mg_accept<<<1, 1>>>(d, 4, true);
        sync();
        stop.compare(path.n, enabled ? 1 : 3);
    }
    stop.finish(0);
    d.input->stop_eot[0] = false;
    tf_mg_accept<<<1, 1>>>(d, 4, true);
    sync();
    constexpr int n = 4, planes = 4;
    AttnSegs sg{};
    int* pt = b.get<int>(2);
    pt[0] = 0;
    pt[1] = 1;
    sg.META[0] = pos;
    sg.N = 1;
    sg.PT[0] = pt;
    auto q = b.get<Bf>(n * Q);
    std::fill_n(q, n * Q, Bf(0.f));
    auto po = b.get<float>(n * Q * 4), pm = b.get<float>(n * 32 * 4), pl = b.get<float>(n * 32 * 4);
    auto out = b.get<Bf>(n * Q);
    for (int stride : {136, 256}) {
        sg.PS = page * stride;
        auto mem = b.get<Bf>(planes * page * 2 * stride);
        std::fill_n(mem, planes * page * 2 * stride, Bf(0.f));
        sg.KC[0] = mem;
        sg.VC[0] = mem + 2 * sg.PS;
        for (int h = 0; h < planes; ++h)
            for (int j = 0; j < n; ++j)
                std::fill_n(mem + h * page * 2 * stride + (511 + j) * stride, stride, Bf(float(j + 1)));
        if (stride == 256) {
            auto tree_kv = b.get<Bf>(n * 2 * KV);
            for (int row = 0; row < n; ++row)
                std::fill_n(tree_kv + row * 2 * KV, 2 * KV, Bf(float(row + 1)));
            tf_mg_tree_attn_tc<<<12, 256, tree_smem>>>(sg, q, tree_kv, pos, d.ancestors, po, pm, pl, n, 2048, 3,
                                                           scale_attn, 0);
            tf_mg_swa_merge<<<dim3(n, 32), 32>>>(po, pm, pl, out, nullptr, 32, 3, 0);
            sync();
            Test att{"TC prefix and branched GQA, sibling excluded"};
            for (int c = 0; c < Q; ++c) {
                att.compare(out[2 * Q + c], 4.f / 513.f);
                att.compare(out[3 * Q + c], 8.f / 514.f);
            }
            att.finish(.0001);
            auto gate = b.get<Bf>(n * Q), folded = b.get<Bf>(n * Q);
            for (int i = 0; i < n * Q; ++i)
                gate[i] = Bf((i % 17 - 8) * .25f);
            tf_mg_swa_merge<<<dim3(n, 32), 32>>>(po, pm, pl, out, gate, 32, 3, 1);
            tf_mg_tree_merge<<<n * 4, 256>>>(po, pm, pl, folded, gate, 3);
            sync();
            Test merged{"Vectorized split merge versus scalar half output"};
            merged.compare(std::memcmp(out, folded, n * Q * sizeof(Bf)), 0);
            merged.finish(0);
        }
        tf_mg_compact_kv<<<2, 64>>>(sg, d.output, 2, stride);
        sync();
        Test comp{stride == 136 ? "FP8 accepted KV with scales across page" : "BF16 accepted KV across page"};
        for (int h = 0; h < planes; ++h)
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < stride; ++k)
                    comp.compare(mem[h * page * 2 * stride + (511 + j) * stride + k], path.row[j] + 1);
        comp.finish(0);
    }
}
void selector_case() {
    Buffers b;
    constexpr int depth = 15;
    auto p = b.get<SelectStreamParam>(1);
    *p = {};
    p->nodes = 63;
    p->use_tree = 1;
    p->children = 6;
    p->temperature = 1;
    p->tau = 1.6;
    p->depth_decay = 1;
    p->chance_scale = 1;
    auto tree = b.get<SelectTreeOut>(1);
    auto scores = b.get<float>(depth * 64);
    auto ids = b.get<uint32_t>(depth * 64);
    auto hidden = b.get<Bf>(depth * 64 * rank);
    std::fill_n(hidden, depth * 64 * rank, Bf(0.f));
    for (int i = 0; i < depth * 64; ++i) {
        ids[i] = i;
        scores[i] = -float(i % 64);
    }
    tf_mg_df2_select_tree<<<1, 256>>>(scores, ids, hidden, hidden, hidden, hidden, p, tree, depth, 64, vocab, 15,
                                      0);
    sync();
    Test t{"GPU DFlash selector topology and depth"};
    t.compare(tree->count, 63);
    for (int i = 0; i < 63; ++i) {
        int parent = tree->parents[i];
        t.compare(parent < i && parent >= -1, 1);
        int level = parent >= 0 && parent < i ? 1 + tree->tokens[parent] / 64 : 0;
        t.compare(tree->tokens[i] / 64, level);
        t.compare(tree->tokens[i] % 64 < 6, 1);
    }
    t.finish(0);
}
void sampling_case() {
    Buffers b;
    constexpr int trials = 65536;
    DraftWorkspace d{};
    d.input = b.get<RoundInput>(1);
    *d.input = {};
    auto& p = d.input->params[0];
    p.seed = 8721;
    p.temperature = 1;
    p.top_p = .95f;
    p.top_k = 20;
    p.is_sampled = 1;
    d.values = b.get<float>(trials * 64);
    d.candidates = b.get<uint32_t>(trials * 64);
    d.samples = b.get<int>(trials);
    auto pos = b.get<int>(trials);
    auto flags = b.get<uint32_t>(trials);
    double total = 0, mass = 0;
    for (int k = 0; k < 20; ++k)
        total += std::exp(-.25 * k);
    int n = 0;
    while (mass < total * .95) {
        mass += std::exp(-.25 * n);
        ++n;
    }
    for (int i = 0; i < trials; ++i) {
        pos[i] = i;
        flags[i] = 0;
        for (int k = 0; k < 64; ++k) {
            d.values[i * 64 + k] = -.25f * k;
            d.candidates[i * 64 + k] = k;
        }
    }
    tf_mg_sample<<<trials, 32>>>(d, pos, flags, trials);
    sync();
    int bins[64]{};
    for (int i = 0; i < trials; ++i) {
        if (d.samples[i] < 0 || d.samples[i] >= n)
            throw std::runtime_error("Draw outside target nucleus");
        ++bins[d.samples[i]];
    }
    Test t{"Coupled Gumbel T=1 p=.95 k=20 empirical target mass (65536 positions)"};
    for (int i = 0; i < n; ++i)
        t.compare(float(bins[i]) / trials, std::exp(-.25 * i) / mass);
    t.finish(.006);
    // Same position and seed produce the same target draw on every branch.
    std::fill_n(pos, 64, 42);
    tf_mg_sample<<<64, 32>>>(d, pos, flags, 64);
    sync();
    Test replay{"Gumbel key independent of tree row"};
    for (int i = 1; i < 64; ++i)
        replay.compare(d.samples[i], d.samples[0]);
    replay.finish(0);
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
    glimmer::vocabulary_tail();
    glimmer::draft_window();
    glimmer::conv_case();
    glimmer::tree_case();
    glimmer::selector_case();
    glimmer::sampling_case();
    puts("All Glimmer kernel comparisons passed");
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
