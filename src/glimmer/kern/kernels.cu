#include "primitives.cuh"
#include "tensorfold/pack.cuh"
#include "norm.cuh"
#include "attention.cuh"
#include "linear.cuh"
#include "draft.h"
#include "tree.cuh"
using glimmer::SelectStreamParam;
using glimmer::SelectTreeOut;
#include "df2.cuh"
#include "accept.cuh"
#include "shortlist.cuh"
#include "src/gpu/kernels.cuh"
#include "check.h"
#include <algorithm>
#include <initializer_list>
#include <stdexcept>

namespace glimmer {
namespace {
constexpr float pre = 1e-5f, post = 1e-8f, scale_q = 3.87f, scale_attn = 0.08838834764831845f;
constexpr int div_up(int x, int d) {
    return (x + d - 1) / d;
}
inline auto u16(const Bf* x) {
    return reinterpret_cast<const uint16_t*>(x);
}

struct Maps {
    CUtensorMap values, scales;
    static CUtensorMap encode(void* p, int k, int m, bool blocks) {
        CUtensorMap map{};
        cuuint64_t dims[] = {cuuint64_t(k / (blocks ? 16 : 2)), cuuint64_t(m)};
        cuuint32_t box[] = {blocks ? 16u : 64u, 128}, step[] = {1, 1};
        auto result = cuTensorMapEncodeTiled(
            &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, p, dims, dims, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
            blocks ? CU_TENSOR_MAP_SWIZZLE_NONE : CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (result != CUDA_SUCCESS)
            throw std::runtime_error("cuTensorMapEncodeTiled failed");
        return map;
    }
    Maps() = default;
    Maps(uint8_t* a, uint8_t* sa, int k, int m) : values(encode(a, k, m, false)), scales(encode(sa, k, m, true)) {}
};

struct Projection {
    const Linear& w;
    Bf* out;
};
W4A16PrefillParts parts(std::initializer_list<Projection> list, int tile) {
    W4A16PrefillParts p{};
    for (auto [w, out] : list) {
        int tiles = div_up(w.n, tile);
        p.p[p.count++] = {w.codes, w.scales, out, w.scale, w.n, w.n, p.total_ct, tiles};
        p.total_ct += tiles;
    }
    return p;
}

// Only the projections that wait on griddepcontrol are launched with a programmatic edge.
// Their producers can overlap the first weight load with the activation epilogue.
template <class Kernel, class... Args>
void project(cudaStream_t s, int grid, int smem, Kernel kernel, Args... args) {
    GLIMMER_CUDA(fp4::gpu::launch_pdl(kernel, dim3(grid), dim3(128), smem, s, args...));
}

void decode(cudaStream_t s, const Bf* in, int m, int k, std::initializer_list<Projection> list) {
    int total = 0;
    for (auto item : list)
        total += item.w.n;
    bool wide = m > 16 && m <= 32 && (total >= 32768 || k >= 16384);
    auto p = parts(list, wide ? 128 : 64);
    bool qmmf = m > 32 && list.begin()->w.decode_codes;
    if (qmmf) {
        int i = 0;
        for (auto item : list)
            p.p[i++].w = item.w.decode_codes;
    }
    if (wide) {
        GLIMMER_CUDA(fp4::gpu::launch_pdl(tf_mg_w4a16_decode_many32_bn128_w8_f16_mma4, dim3(p.total_ct), dim3(256),
                                          34816, s, u16(in), p, m, k, k, 1));
        return;
    }
    bool paired = qmmf && list.begin()->w.n == I;
    bool deep = paired || (m > 32 && total >= 32768);
    auto kernel = m <= 16   ? tf_mg_w4a16_decode_many16_f16_mma4
                  : m <= 32 ? tf_mg_w4a16_decode_many32_f16_mma4
                  : paired  ? tf_mg_w4a16_decode_many64_s4_paired
                  : qmmf && m == 64 && total == H ? tf_mg_w4a16_down64_qmmf
                  : qmmf    ? tf_mg_w4a16_decode_many64_qmmf
                  : deep    ? tf_mg_w4a16_decode_many64_s4_f16_mma4
                            : tf_mg_w4a16_decode_many64_f16_mma4;
    project(s, p.total_ct * div_up(m, 64),
            m <= 16   ? 17408
            : m <= 32 ? 25600
            : deep    ? 41984
                      : 31488,
            kernel, u16(in), p, m, k, k, 1);
}

void lm_head(cudaStream_t s, const Linear& w, Bf* in, Bf* logits, uint32_t* flags, int m) {
    bool wide = m > 16 && m <= 32;
    auto kernel = m <= 16 ? tf_mg_w4a16_head_softcap16_f16
                  : wide  ? tf_mg_w4a16_head_softcap32_bn128_w8_f16
                          : tf_mg_w4a16_head_softcap64_f16;
    GLIMMER_CUDA(fp4::gpu::launch_pdl(kernel, dim3(div_up(w.n, wide ? 128 : 64)), dim3(wide ? 256 : 128),
                                      m <= 16 ? 17408
                                      : wide  ? 34816
                                              : 31488,
                                      s, u16(in), w.codes, w.scales, w.scale, 0.19611613513818404f, 20.f, logits,
                                      flags, m, w.n, w.n, w.k, w.k, 1));
}

void prefill(cudaStream_t s, const Maps& t, float* act, int m, int k, std::initializer_list<Projection> list) {
    const auto p = parts(list, 128);
    // One band lets every row tile reuse the same columns of weights.
    // Splitting a 2,304-row chunk at 16 tiles leaves a two-tile tail
    // that streams the entire matrix again. The down pass has 9 tiles.
    int tiles = div_up(m, 128);
    tf_mg_nvfp4_gemm_many_bf16_dyn_tma<<<tiles * p.total_ct, 256, 0, s>>>(t.values, t.scales, act, p, m, k, tiles);
}

void attention(cudaStream_t s, Workspace x, const Cache& kv, const float* freq, bool swa, int pos, int m, bool f16,
               const Verify* verify = nullptr, int layer = 0) {
    const int64_t ps = page * kv.stride();
    if (f16) {
        AttnSegs seg{};
        seg.N = verify ? verify->streams : 1;
        for (int j = 0; j < seg.N; ++j) {
            auto& cache = verify ? verify->slots[j]->kv[layer] : kv;
            seg.ROW0[j] = verify ? j * verify->width : 0;
            seg.KC[j] = cache.key;
            seg.VC[j] = cache.value;
            seg.META[j] = x.pos + seg.ROW0[j];
            seg.PT[j] = cache.table;
        }
        seg.PS = ps;
        tf_mg_qk_norm_rope_paged_decode<<<m, 256, 0, s>>>(seg, x.q, x.k, x.v, x.pos, freq, x.q_norm, x.kv_out, 32,
                                                          2, swa, scale_q, pre, kv.fp8);
        if (verify) {
            const int splits = swa ? 3 : 6;
            int width = verify->width;
            int blocks = div_up(width, 16) * 4 * splits;
            tf_mg_tree_attn_tc<<<dim3(blocks, seg.N), 256, tree_smem, s>>>(
                seg, x.q_norm, x.kv_out, x.pos, verify->ancestors, x.po, x.pm, x.pl, width,
                swa ? window : 0, splits, scale_attn, kv.fp8);
            tf_mg_tree_merge<<<m * 4, 256, 0, s>>>(x.po, x.pm, x.pl, x.attn, x.gate, splits);
            return;
        }
        const int splits = swa ? 32 : 64;
        tf_mg_swa_chunk<<<dim3(m, 2, splits), 512, 0, s>>>(seg, x.q_norm, x.attn, x.po, x.pm, x.pl, 32, 2,
                                                           swa ? window : 0, splits, scale_attn, kv.fp8);
        tf_mg_swa_merge<<<dim3(m, 32), 32, 0, s>>>(x.po, x.pm, x.pl, x.attn, x.gate, 32, splits, 1);
        return;
    }
    tf_mg_qk_norm_rope_paged_prefill<<<m, 256, 0, s>>>(x.q, x.k, x.v, freq, kv.key, kv.value, kv.table, ps, pos,
                                                       32, 2, swa, scale_q, pre, kv.fp8);
    // Keep the same query tiles as an uninterrupted prefill. A cached
    // prefix can leave a partial tile at either end of this slice.
    const int first = swa ? std::max(0, (pos & ~31) + 1 - window) / 32 : 0;
    int count = div_up(pos + m, 32) - first;
    // Keep the distance between KV heads constant through the entire
    // prefill. Repack the boundary tile if the last slice was partial.
    int skip = 0;
    if (!swa && x.packed_kv) {
        skip = x.packed_skip;
        x.blocks = static_cast<MgBf16Block32*>(x.packed_kv) + size_t(layer / 4) * 2 * x.packed_stride;
    }
    int added = count - skip;
    if (!swa && x.packed_kv)
        count = x.packed_stride;
    auto dst = static_cast<MgBf16Block32*>(x.blocks) + skip;
    tf_mg_pack_kv_bf16_sw<<<dim3(2, added), 256, 0, s>>>(kv.key, kv.value, kv.table, ps, dst, first + skip,
                                                         count, pos + m, 2, kv.fp8);
    int groups = div_up((pos & 31) + m, 16), pairs = groups / 2;
    if (pairs) {
        if (swa)
            tf_mg_attn_bf16_tma_w8_swa<<<8 * pairs, 256, 65664, s>>>(
                x.q, x.blocks, x.attn, x.gate, pos, m, 32, 2, window, first, count, scale_attn, f16, 0, pairs);
        else
            tf_mg_attn_bf16_tma_w8_global<<<8 * pairs, 256, 65664, s>>>(
                x.q, x.blocks, x.attn, x.gate, pos, m, 32, 2, first, count, scale_attn, f16, 0, pairs);
    }
    if (groups % 2) {
        if (swa)
            tf_mg_attn_bf16_tma_w4_swa<<<8, 128, 32896, s>>>(x.q, x.blocks, x.attn, x.gate, pos, m, 32, 2, window,
                                                             first, count, scale_attn, f16, pairs * 2, 1);
        else
            tf_mg_attn_bf16_tma_w4_global<<<8, 128, 32896, s>>>(x.q, x.blocks, x.attn, x.gate, pos, m, 32, 2,
                                                                first, count, scale_attn, f16, pairs * 2, 1);
    }
}
} // namespace

void initialize() {
    GLIMMER_CUDA(cudaFuncSetAttribute(tf_mg_tree_attn_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, tree_smem));
    GLIMMER_CUDA(
        cudaFuncSetAttribute(tf_mg_nvfp4_gemm_bf16_tma_256, cudaFuncAttributeMaxDynamicSharedMemorySize, 89152));
    GLIMMER_CUDA(
        cudaFuncSetAttribute(tf_mg_attn_bf16_tma_w8_global, cudaFuncAttributeMaxDynamicSharedMemorySize, 65664));
    GLIMMER_CUDA(
        cudaFuncSetAttribute(tf_mg_attn_bf16_tma_w8_swa, cudaFuncAttributeMaxDynamicSharedMemorySize, 65664));
}
void pack(cudaStream_t s, const Linear& w, const uint8_t* c, const uint8_t* b, bool mma) {
    const int64_t elements = int64_t(w.n) * w.k;
    const int words = elements / 8, scales = elements / 16;
    tf_pack_fp4_words<<<div_up(words, 256), 256, 0, s>>>(c, reinterpret_cast<uint32_t*>(w.codes), w.n, w.k, words);
    tf_pack_fp4_scales<<<div_up(scales, 256), 256, 0, s>>>(b, w.scales, w.n, w.k, scales);
    bool paired = w.decode_codes && w.n == I;
    if (w.decode_codes && !paired)
        GLIMMER_CUDA(cudaMemcpyAsync(w.decode_codes, w.codes, elements / 2, cudaMemcpyDeviceToDevice, s));
    if (mma) {
        auto view = paired ? reinterpret_cast<uint2*>(w.decode_codes) : nullptr;
        tf_mg_qmmf_to_mma4_inplace<<<div_up(words, 512), 256, 0, s>>>(reinterpret_cast<uint2*>(w.codes),
                                                                      words / 64, view);
    }
    GLIMMER_CUDA(cudaGetLastError());
}
void pack_conv(cudaStream_t s, const Linear& w, Bf* raw, uint8_t* codes, uint8_t* scales) {
    tf_mg_bf16_to_nvfp4_raw<<<w.n, 256, 0, s>>>(raw, codes, scales, 1.f / w.scale, w.n, w.k);
    pack(s, w, codes, scales, true);
}
void forward(cudaStream_t s, const Weights& w, const Slot& slot, Workspace x, int pos, int m, bool head,
             const Taps* taps, const Verify* verify, bool force_tma, const PromptGroup* group,
             std::span<const VisionOverride> images) {
    const bool large = m > 64 || force_tma;
    Maps hidden, query, intermediate;
    if (large) {
        hidden = Maps(x.a, x.sa, H, m);
        query = Maps(x.a, x.sa, Q, m);
        intermediate = Maps(x.y, x.sy, I, m);
    }
    auto embed = [&](Bf* out, int normalized) {
        int skip = normalized ? 0 : taps->skip;
        tf_mg_embed_nvfp4<<<m - skip, 256, 0, s>>>(x.ids + skip, w.embed.codes, w.embed.scales, w.embed.scale, out,
                                                   H, normalized, pre, x.nonfinite);
        // The projector already applied perception_emb_norm. Replace patch
        // rows after text normalization and before the first norm or tap.
        for (auto [at, count, features] : images) {
            int first = std::max(skip, at);
            if (first < at + count)
                GLIMMER_CUDA(cudaMemcpyAsync(out + size_t(first - skip) * H, features + size_t(first - at) * H,
                                             size_t(at + count - first) * H * sizeof(Bf),
                                             cudaMemcpyDeviceToDevice, s));
        }
    };
    if (taps && taps->raw_embed)
        embed(taps->raw_embed, 0);
    embed(x.h, 1);
    if (large)
        tf_mg_rmsnorm_quant4_dyn<<<m, 256, 0, s>>>(x.h, w.layer[0].input, x.a, x.sa, x.act, H, pre);
    else
        tf_mg_rmsnorm<<<m, 256, 0, s>>>(x.h, w.layer[0].input, x.x, H, pre, 1);
    for (int i = 0; i < layers; ++i) {
        auto& l = w.layer[i];
        std::initializer_list<Projection> qkvg = {{l.q, x.q}, {l.k, x.k}, {l.v, x.v}, {l.gate, x.gate}};
        if (large)
            prefill(s, hidden, x.act, m, H, qkvg);
        else
            decode(s, x.x, m, H, qkvg);
        if (verify && verify->events)
            GLIMMER_CUDA(cudaEventRecordWithFlags(verify->events[2 * i], s, cudaEventRecordExternal));
        if (group) {
            // Projection tiles span requests. Attention is independent for
            // each contiguous segment, with its own positions and KV table.
            int first = 0;
            for (int j = 0; j < group->count; ++j) {
                auto y = x;
                y.q += first * Q;
                y.k += first * KV;
                y.v += first * KV;
                y.attn += first * Q;
                y.gate += first * Q;
                y.pos += first;
                attention(s, y, group->slots[j]->kv[i], w.freq, sliding(i), group->positions[j],
                          group->sizes[j], !large, nullptr, i);
                first += group->sizes[j];
            }
        } else
            attention(s, x, slot.kv[i], w.freq, sliding(i), pos, m, !large, verify, i);
        if (verify && verify->events)
            GLIMMER_CUDA(cudaEventRecordWithFlags(verify->events[2 * i + 1], s, cudaEventRecordExternal));
        if (large) {
            tf_mg_quant4_dyn_bf16<<<m, 256, 0, s>>>(x.attn, x.a, x.sa, x.act, Q);
            prefill(s, query, x.act, m, Q, {{l.o, x.sub}});
            tf_mg_postnorm_add_rmsnorm_quant4<<<m, 256, 0, s>>>(x.h, x.sub, l.post_attn, l.pre_ff, x.a, x.sa, H,
                                                                post, pre, 1 / l.ff_gate.act);
            int tiles = div_up(m, 128);
            tf_mg_nvfp4_swiglu_quant4_tma<<<tiles*(I / 64), 256, 0, s>>>(
                hidden.values, hidden.scales, reinterpret_cast<uint32_t*>(l.ff_gate.codes), l.ff_gate.scales,
                l.ff_gate.scale * l.ff_gate.act, reinterpret_cast<uint32_t*>(l.up.codes), l.up.scales,
                l.up.scale * l.up.act, 1 / l.down.act, x.y, x.sy, m, I, H, tiles);
            if (m < 256)
                tf_mg_nvfp4_gemm_bf16_tma<<<tiles*(H / 128), 256, 0, s>>>(
                    intermediate.values, intermediate.scales, reinterpret_cast<uint32_t*>(l.down.codes),
                    l.down.scales, l.down.scale * l.down.act, x.sub, m, H, I, tiles);
            else {
                tiles = div_up(m, 256);
                tf_mg_nvfp4_gemm_bf16_tma_256<<<tiles*(H / 128), 256, 89152, s>>>(
                    intermediate.values, intermediate.scales, reinterpret_cast<uint32_t*>(l.down.codes),
                    l.down.scales, l.down.scale * l.down.act, x.sub, m, H, I, tiles);
            }
        } else {
            decode(s, x.attn, m, Q, {{l.o, x.sub}});
            tf_mg_postnorm_add_rmsnorm<<<m, 256, 0, s>>>(x.h, x.sub, l.post_attn, l.pre_ff, x.x, H, post, pre, 1);
            decode(s, x.x, m, H, {{l.ff_gate, x.ff_gate}, {l.up, x.up}});
            tf_mg_silu_mul2<<<div_up(m * I, 2048), 256, 0, s>>>(x.ff_gate, x.up, x.middle, m * I, 1);
            decode(s, x.middle, m, I, {{l.down, x.sub}});
        }
        auto next = i + 1 < layers ? w.layer[i + 1].input : w.norm;
        if (large && i + 1 < layers)
            tf_mg_postnorm_add_rmsnorm_quant4_dyn<<<m, 256, 0, s>>>(x.h, x.sub, l.post_ff, next, x.a, x.sa, x.act,
                                                                    H, post, pre);
        else
            tf_mg_postnorm_add_rmsnorm<<<m, 256, 0, s>>>(x.h, x.sub, l.post_ff, next, x.x, H, post, pre, 1);
        if (taps)
            for (int t = 0; t < 5; ++t)
                if (i == tap_layers[t] && taps->hidden)
                    GLIMMER_CUDA(cudaMemcpy2DAsync(taps->hidden + t * H, 5 * H * sizeof(Bf), x.h + taps->skip * H,
                                                   H * sizeof(Bf), H * sizeof(Bf), m - taps->skip,
                                                   cudaMemcpyDeviceToDevice, s));
    }
    if (verify && verify->events)
        GLIMMER_CUDA(cudaEventRecordWithFlags(verify->events[2 * layers], s, cudaEventRecordExternal));
    if (group) {
        // All prompts end here. Reuse the residual scratch for one
        // contiguous head batch and gather the corresponding positions.
        int end = 0;
        for (int j = 0; j < group->count; ++j) {
            end += group->sizes[j];
            GLIMMER_CUDA(cudaMemcpyAsync(x.sub + j * H, x.x + (end - 1) * H, H * sizeof(Bf),
                                         cudaMemcpyDeviceToDevice, s));
            if (end - 1 != j)
                GLIMMER_CUDA(cudaMemcpyAsync(x.pos + j, x.pos + end - 1, sizeof(int),
                                             cudaMemcpyDeviceToDevice, s));
        }
        lm_head(s, w.head, x.sub, x.logits, x.nonfinite, group->count);
    } else if (head)
        lm_head(s, w.head, x.x + (verify ? 0 : m - 1) * H, x.logits, x.nonfinite, verify ? m : 1);
    GLIMMER_CUDA(cudaGetLastError());
}
} // namespace glimmer

#include "round.cuh"
