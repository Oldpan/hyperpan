// SPDX-License-Identifier: Apache-2.0
// Hyperpan port of the TensorFold DFlash-2 append and block pass.
// Only committed taps enter the assistant's ring. Rejected nodes require no rollback.
#pragma once
namespace glimmer {
extern "C" __global__ void tf_mg_draft_inputs(DraftWorkspace d) {
    int j = blockIdx.x, i = threadIdx.x;
    auto& p = d.input->params[j];
    d.ids[j * block + i] = i ? mask_id : p.anchor;
    d.positions[j * block + i] = int(p.first_pos) - 1 + i;
}

extern "C" __global__ void tf_mg_gather_taps(DraftWorkspace d, int width, int first, int group) {
    int r = blockIdx.x, i = r % group, j = r / group;
    int src = r, pos = first + r;
    if (width) {
        const auto& path = d.output->path[j];
        pos = int(d.input->params[j].first_pos) - 1 + i;
        src = j * width + (i < path.n ? path.row[i] : 0);
    }
    if (!threadIdx.x)
        d.positions[r] = pos;
    if (!width && gridDim.x >= 64)
        return;
    for (int v = threadIdx.x; v < tap_width / 8; v += 256) {
        float vals[8];
        unpack_bf16_8(reinterpret_cast<const uint4*>(d.taps + src * tap_width)[v], vals);
        reinterpret_cast<uint4*>(d.packed + r * tap_width)[v] = pack_f16_8(vals);
    }
}

extern "C" __global__ void tf_mg_commit_context(DraftWorkspace d, int layer, Bf* prompt, int group) {
    int r = blockIdx.x, j = r / group;
    if (!prompt && r % group >= d.output->path[j].n)
        return;
    int pos = d.positions[r] % draft_ring;
    Bf* dest = prompt ? prompt + layer * 2 * draft_ring * dk : reinterpret_cast<Bf*>(d.input->rings[layer][2 * j]);
    int col = threadIdx.x;
    reinterpret_cast<uint4*>(dest + pos * dk)[col] = reinterpret_cast<const uint4*>(d.key + r * dk)[col];
    reinterpret_cast<uint4*>(dest + (draft_ring + pos) * dk)[col] =
        reinterpret_cast<const uint4*>(d.v + r * dk)[col];
}

extern "C" __global__ void tf_mg_selector_projection(const Bf* x, const Bf* w, Bf* out) {
    int row = blockIdx.x, col = blockIdx.y * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float sum = 0;
    for (int i = lane; i < H / 8; i += 32) {
        float a[8], b[8];
        unpack_bf16_8(reinterpret_cast<const uint4*>(x + row * H)[i], a);
        unpack_bf16_8(reinterpret_cast<const uint4*>(w + col * H)[i], b);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            sum = fmaf(a[k], b[k], sum);
    }
    sum = warp_sum32(sum);
    if (!lane)
        out[row * rank + col] = __float2bfloat16_rn(sum);
}

void prepare_screen(cudaStream_t s, const Linear& head, Shortlist screen, float* mean) {
    GLIMMER_CUDA(cudaMemsetAsync(screen.bits, 0, ((vocab + 31) / 32) * sizeof(uint32_t), s));
    tf_mg_df2_build_head1bit_mean<<<H / 64, 256, 0, s>>>(head.codes, head.scales, head.scale, vocab, H, mean);
    tf_mg_df2_build_head1bit_pack<<<vocab / 64, 256, 0, s>>>(head.codes, head.scales, head.scale, mean, vocab, H,
                                                             screen.signs, screen.scales);
    GLIMMER_CUDA(cudaGetLastError());
}
namespace {
void draft_head(cudaStream_t s, const Linear& head, Workspace x, DraftWorkspace d, int streams) {
    const int rows = streams * (block - 1);
    auto a = d.screen;
    auto scores = reinterpret_cast<__half*>(x.logits);
    tf_mg_df2_quant_h_nvfp4<<<rows, 256, 0, s>>>(x.x, rows, H, block, x.a, x.sa, x.act, a.maxima, a.hist);
    auto screen = rows <= 16   ? tf_mg_df2_head_screen16
                  : rows <= 32 ? tf_mg_df2_head_screen32
                               : tf_mg_df2_head_screen64;
    screen<<<div_up(vocab, 256), 128, 0, s>>>(x.a, x.sa, x.act, a.signs, a.scales, head.scale, scores, a.maxima,
                                              rows, vocab, vocab, H);
    tf_mg_df2_shortlist_hist<<<dim3(rows, 4), 256, 0, s>>>(scores, a.maxima, a.hist, rows, vocab);
    tf_mg_df2_shortlist_mark<<<dim3(rows, 4), 256, 0, s>>>(scores, a.maxima, a.hist, a.bits, rows, vocab,
                                                           rows <= 16   ? 1024
                                                           : rows <= 32 ? 640
                                                                        : 512);
    tf_mg_df2_shortlist_compact<<<1, 256, 0, s>>>(a.bits, a.ids, a.count, (vocab + 31) / 32, short_limit);
    auto exact = rows <= 16   ? tf_mg_df2_head_exact_shortlist16
                 : rows <= 32 ? tf_mg_df2_head_exact_shortlist32
                              : tf_mg_df2_head_exact_shortlist64;
    exact<<<short_limit / 64, 128, 0, s>>>(x.x, head.codes, head.scales, head.scale, a.ids, a.count, a.logits,
                                           rows, H, block, short_limit);
    tf_mg_df2_topk_shortlist<<<rows, 256, 0, s>>>(a.logits, a.ids, a.count, rows, 64, short_limit, 1.f, 0.f,
                                                  d.values, d.candidates);
}
void norm_rope(cudaStream_t s, int rows, int heads, const float* norm, const float* freq, int* pos, Bf* x, Bf* tmp,
               Bf* out) {
    tf_mg_rmsnorm<<<rows * heads, 256, 0, s>>>(x, norm, tmp, 128, pre, 0);
    tf_mg_df2_rope<<<dim3(rows, heads), 64, 0, s>>>(tmp, pos, freq, out, rows, heads);
}
void append(cudaStream_t s, const DraftWeights& a, const float* freq, Workspace x, DraftWorkspace d, int rows,
            int width, Bf* prompt, int first, int group = block) {
    tf_mg_gather_taps<<<rows, 256, 0, s>>>(d, width, first, group);
    // The trailing prompt can span two target chunks. Project each
    // part once with the same dynamic TMA path used for target prefill.
    bool large = prompt && rows >= 64;
    Maps hidden;
    if (large) {
        auto codes = reinterpret_cast<uint8_t*>(d.packed);
        auto scales = codes + size_t(window) * tap_width / 2;
        tf_mg_quant4_dyn_bf16<<<rows, 256, 0, s>>>(d.taps, codes, scales, x.act, tap_width);
        prefill(s, Maps(codes, scales, tap_width, rows), x.act, rows, tap_width, {{a.fc, x.h}});
        hidden = Maps(x.a, x.sa, H, rows);
        tf_mg_rmsnorm_quant4_dyn<<<rows, 256, 0, s>>>(x.h, a.hidden, x.a, x.sa, x.act, H, pre);
    } else {
        decode(s, d.packed, rows, tap_width, {{a.fc, x.h}});
        tf_mg_rmsnorm<<<rows, 256, 0, s>>>(x.h, a.hidden, x.x, H, pre, 1);
    }
    for (int i = 0; i < 5; ++i) {
        auto& l = a.layer[i];
        if (large)
            prefill(s, hidden, x.act, rows, H, {{l.k, d.k}, {l.v, d.v}});
        else
            decode(s, x.x, rows, H, {{l.k, d.k}, {l.v, d.v}});
        norm_rope(s, rows, 8, l.kn, freq, d.positions, d.k, x.attn, d.key);
        tf_mg_commit_context<<<rows, dk / 8, 0, s>>>(d, i, prompt, group);
    }
}
void ring_attention(cudaStream_t s, DraftWorkspace d, Bf* out, int i, int streams) {
    tf_mg_df2_ring_attn<<<dim3(streams, 8), 128, 16384, s>>>(
        d.query, d.key, d.v, d.input->rings[i], d.input->lengths, d.input->begins, out, scale_attn, window - 1,
        draft_ring, 32, 8, block, 0, 1);
}
void draft_pass(cudaStream_t s, const Weights& w, const DraftWeights& a, Workspace x, DraftWorkspace d,
                int streams) {
    int rows = streams * block;
    tf_mg_draft_inputs<<<streams, block, 0, s>>>(d);
    tf_mg_embed_nvfp4<<<rows, 256, 0, s>>>(d.ids, w.embed.codes, w.embed.scales, w.embed.scale, x.h, H, 0, pre,
                                           nullptr);
    auto conv = [&](const Conv& c, Bf* in, Bf* out, Bf* residual) {
        bool second = residual != nullptr;
        tf_mg_df2_conv<<<dim3(div_up(H, 2048), rows), 256, 0, s>>>(
            u16(in), d.dynamic, c.base, residual, reinterpret_cast<uint16_t*>(out), rows, H, 16, block,
            int(second), int(second), int(!second), int(!second));
    };
    auto input = [&](float* norm, const Conv& c) {
        tf_mg_rmsnorm<<<rows, 256, 0, s>>>(x.h, norm, x.x, H, pre, 1);
        decode(s, x.x, rows, H, {{c.projection, d.dynamic}});
        conv(c, x.x, x.sub, nullptr);
    };
    for (int i = 0; i < 5; ++i) {
        const auto& l = a.layer[i];
        input(l.input, l.attention);
        decode(s, x.sub, rows, H, {{l.q, x.q}, {l.k, d.k}, {l.v, d.v}});
        norm_rope(s, rows, 32, l.qn, w.freq, d.positions, x.q, x.x, d.query);
        norm_rope(s, rows, 8, l.kn, w.freq, d.positions, d.k, x.x, d.key);
        ring_attention(s, d, x.attn, i, streams);
        decode(s, x.attn, rows, Q, {{l.o, x.sub}});
        conv(l.attention, x.sub, x.x, x.h);
        std::swap(x.h, x.x);
        input(l.post, l.mlp);
        decode(s, x.sub, rows, H, {{l.gate, x.ff_gate}, {l.up, x.up}});
        tf_mg_silu_mul2<<<div_up(rows * I, 2048), 256, 0, s>>>(x.ff_gate, x.up, x.middle, rows * I, 1);
        decode(s, x.middle, rows, I, {{l.down, x.sub}});
        conv(l.mlp, x.sub, x.x, x.h);
        std::swap(x.h, x.x);
    }
    tf_mg_rmsnorm<<<rows, 256, 0, s>>>(x.h, a.norm, x.x, H, pre, 0);
    tf_mg_selector_projection<<<dim3(rows, rank / 8), 256, 0, s>>>(x.x, a.projection, d.projected);
    draft_head(s, w.head, x, d, streams);
}
void top64(cudaStream_t s, const Bf* logits, DraftWorkspace d, int rows, int stride) {
    tf_mg_df2_topk_split<<<dim3(rows, 4), 256, 0, s>>>(logits, rows, vocab, 64, stride, d.partial, d.indices);
    tf_mg_df2_topk_merge<<<rows, 256, 0, s>>>(d.partial, d.indices, rows, 64, 4, 1.f, 0.f, d.values, d.candidates);
}
void select(cudaStream_t s, const DraftWeights& a, DraftWorkspace d, int streams) {
    constexpr int depth = block - 1;
    tf_mg_df2_gather_succ<<<dim3(depth * 4, streams), 256, 0, s>>>(d.candidates, a.succ, a.pred, d.input->params,
                                                                   d.succ, d.pred, d.anchors, depth, 64, vocab);
    tf_mg_df2_select_tree<<<streams, 256, 0, s>>>(d.values, d.candidates, d.projected, d.pred, d.anchors, d.succ,
                                                  d.input->params, d.trees, depth, 64, vocab, block, 1);
}
void sample_rows(cudaStream_t s, Workspace x, DraftWorkspace d, int streams, int width, bool wide, bool draft) {
    int rows = streams * width;
    top64(s, x.logits, d, rows, 0);
    tf_mg_sample<<<rows, 32, 0, s>>>(d, x.pos, x.nonfinite, width);
    if (wide)
        tf_mg_sample_wide<<<rows, 256, 0, s>>>(d, x.pos, x.logits, x.nonfinite, width);
    tf_mg_accept<<<streams, 1, 0, s>>>(d, width, draft);
}
void compact(cudaStream_t s, Workspace x, DraftWorkspace d, Batch b) {
    for (bool swa : {true, false}) {
        AttnSegs seg{};
        int stride = 0;
        for (int j = 0; j < b.streams; ++j) {
            auto& cache = b.slots[j]->kv[swa ? 0 : 3];
            stride = cache.stride();
            seg.PS = page * stride;
            seg.META[j] = x.pos + j * b.width;
            seg.KC[j] = cache.key;
            seg.VC[j] = cache.value;
            seg.PT[j] = cache.table;
        }
        tf_mg_compact_kv<<<dim3(swa ? 39 : 13, b.streams), 64, 0, s>>>(seg, d.output, swa ? ring : b.pages,
                                                                       stride);
    }
}
} // namespace
void absorb(cudaStream_t s, const DraftWeights& a, const float* freq, Workspace x, DraftWorkspace d, Bf* ring_base,
            int first, int n) {
    append(s, a, freq, x, d, n, 0, ring_base, first);
    GLIMMER_CUDA(cudaGetLastError());
}
void draw_first(cudaStream_t s, Workspace x, DraftWorkspace d, bool wide, int streams) {
    sample_rows(s, x, d, streams, 1, wide, false);
    GLIMMER_CUDA(cudaGetLastError());
}
void speculate(cudaStream_t s, const Weights& w, const DraftWeights& a, Workspace x, DraftWorkspace d, Batch b) {
    auto mark = [&](int i) {
        if (b.events)
            GLIMMER_CUDA(cudaEventRecordWithFlags(b.events[i], s, cudaEventRecordExternal));
    };
    mark(0);
    if (b.copy)
        mark(1);
    else if (b.draft) {
        draft_pass(s, w, a, x, d, b.streams);
        mark(1);
        select(s, a, d, b.streams);
    }
    tf_mg_make_tree<<<b.streams, 64, 0, s>>>(d, x.pos, x.ids, b.width, b.draft);
    mark(2);
    Verify verify{b.streams, b.width, {}, b.copy ? nullptr : d.ancestors, b.events ? b.events + 7 : nullptr};
    for (int i = 0; i < b.streams; ++i)
        verify.slots[i] = b.slots[i];
    Taps taps{nullptr, d.taps};
    forward(s, w, *b.slots[0], x, 0, b.streams * b.width, true, b.draft ? &taps : nullptr, &verify);
    mark(3);
    sample_rows(s, x, d, b.streams, b.width, b.wide, b.draft);
    mark(4);
    if (b.draft)
        compact(s, x, d, b);
    mark(5);
    if (b.draft)
        append(s, a, w.freq, x, d, b.copy ? b.width : b.streams * block, b.width, nullptr, 0,
               b.copy ? b.width : block);
    mark(6);
    GLIMMER_CUDA(cudaGetLastError());
}
} // namespace glimmer
