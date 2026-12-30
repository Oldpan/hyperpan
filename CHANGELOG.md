# Changelog

All notable changes to **Hyperpan** are documented in this file.

Hyperpan originally branched from `HelgeMagnusKeck/Nibbler` (`v0.4.15`, commit `dec2b58`, MIT; with selective `v0.4.16` Qwen4 improvements merged in `v0.3.1`) and incorporated GB10 optimization ideas from `Aldrise/aldrise-qwen4-spark` (`v8.3.2`, Apache-2.0), starting its own independent Spark-first release line at `v0.1.0`. In `v0.2.0`, Hyperpan added a standalone **Meta Muse-Glimmer-1.5-30B** NVFP4 + DFlash-2 engine (`hyperpan-glimmer`), and in `v0.3.0` adds full native multimodal image vision (`muse_glimmer_vision`) incorporating Apache-2.0 GB10 CUDA kernel work from `MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark` and `ashhart/TensorFold`.

## [0.3.1] - 2026-12-30

### Added & Merged — Qwen4 Engine Upgrades (Selective `Nibbler v0.4.16` Port, Zero `glimmer` Changes)
- **Lossless Core & Drafter Speedup (Default ON)**:
  - **Startup `context=0` race fix** (`src/engine/engine.cpp`, `src/server/main.cpp`): publishes the initial engine status snapshot before resolving the readiness future so early `/health` / `/props` / HTTP startup reads never observe `context=0`.
  - **Full 248K Script-Bucketed Dynamic Hot Vocab & Packed 2-Bit Drafter Screening** (`src/kern/draft/`, `src/kern/prod/`, `src/engine/core.cpp`): organizes 248,064 tokens into 7 script-aligned groups selected dynamically from each slot's last 64 tokens, with packed 2-bit first-pass proposals and chunk-maxima candidate selection while leaving target verification 100% bit-exact.
  - **Unified SM-Count Helper** (`src/gpu/chip.h`, `src/gpu/device.cpp`, `src/kern/hc/chunk.cu`, `src/kern/qsa/qsa.{cu,h}`): centralizes `fp4::gpu::kSMs` (`48` on GB10).
- **Opt-In Precision & Memory Switches (Default OFF)**:
  - **`--ngram-bits 5 | 4`** (`HYPERPAN_NGRAM_BITS`, `src/load/`, `src/kern/ple/`, `src/engine/`): compresses the resident 19.07 GiB FP8 PLE n-gram table at load time to **12.52 GiB** (`5-bit`, saving **6.56 GiB** table / `+6.69 GiB` measured free RAM) or **10.73 GiB** (`4-bit`, saving **8.34 GiB** table / `+8.43 GiB` measured free RAM), with isolated disk-cache fingerprints (unchanged keys for default 8-bit). Incompatible with `--ngram-ssd`.
  - **`--head3` / `--no-head3`** (`HYPERPAN_HEAD3`, `src/kern/head/screen3.cu`, `src/kern/head/head2.{cu,h}`): 3-bit output head coarse screening with exact Top-256 rescoring (saves **79.46 MB** device memory; default remains NVFP4 C=128).
- **Preserved Hyperpan Advantages & Safety Audits**:
  - Preserved all Hyperpan Qwen4 `v0.1.0` kernels untouched (`120/120` `start_kernel`, 40-reg `combine4_kernel`, and `23/23` QSA 1M 12-bit kernels verified **0 SASS / resource diffs**; retained pure 1-term `k4x1` routed MoE prefill path).
  - Verified both `Aldrise v8.3.2` safety topics (`02f86c8` file-backed GPU copy bounce and `8045b3b` slot-0 disconnect beside concurrent 113K prefill) are already covered in Hyperpan, with live slot-disconnect proof.
  - Bumped `fp4::server::kVersion` to `"0.3.1"` (cleanly versioning `.nkv` disk caches). `src/glimmer/` is completely untouched.

### Verified Gates (`Swift-Qwen4-35B-A3B` on DGX Spark GB10 `sm_121a`)
- **Gate 1 (Correctness & Identity)**: **86/86** native C++/CUDA test invocations (including `4,706/4,706` Swift `server_tests`), **17/17** precision-plan checks, `0` warnings in modified/new TUs, **4/4 default + 4/4 Swift** greedy output SHAs bit-identical to `v0.3.0`, **78/78** decode hashes & **60/60** agent replies byte-identical under default mode.
- **Gate 2 (Speed & Memory A/B vs `v0.3.0`)**:
  - **Default lossless (`--ngram-bits 8 --no-head3`)**: Prose c1/c4/c8 **`+2.5% / +3.7% / +2.1%`** (`124.1 / 406.4 / 556.1 tok/s`), Code c1/c4/c8 **`0.0% / +1.4% / +1.3%`** (`171.6 / 319.3 / 464.5 tok/s`), Cold Prefill `12K–381K` **`-0.2% to +0.6%`**, `12×5` Agent wall `34.60 s` vs `34.43 s`, startup free RAM `52.96 GiB` (`VmSwap = 0 kB`).
  - **Opt-in `--head3`**: Prose c1/c4/c8 **`+4.5% / +4.6% / +2.3%`**, Code c1/c4/c8 **`+2.1% / +2.0% / +1.3%`**, Agent `-0.6%`, `-79.5 MB` device memory, **78/78** decode hashes preserved.
  - **Opt-in `--ngram-bits 4` / `5`**: **`+8.43 GiB`** (`61.25 GiB` free) / **`+6.69 GiB`** (`59.50 GiB` free) RAM saved; 4-bit Code `+3.7% to +7.3%`, Agent `-2.8%`.
- **Gate 3 (Accuracy Across 4 Arms — `0` HTTP / Grader Errors)**:
  - **256K–1M Needle**: **`10/10` exact** across all 4 arms (default, `4-bit`, `5-bit`, `--head3`).
  - **`tool-eval-bench` Hardmode (88 tasks)**: default **`157/176` (`89/100`)**, `--head3` **`157/176`** (exact match on all 88 cases), `--ngram-bits 4` `155/176`, `--ngram-bits 5` `151/176`.
  - **110-Problem Paired Reasoning (AIME30 + GPQA40 + LCB40, frozen cohort)**: default **`90/110`**, `--head3` **`91/110`** (`p=1.0`), `--ngram-bits 5` **`91/110`** (`p=1.0`), `--ngram-bits 4` **`89/110`** (`p=1.0`).

## [0.3.0] - 2026-12-29

### Added — Native Multimodal Image Vision for `hyperpan-glimmer` (`Muse-Glimmer-1.5-30B`)
- **50-Layer Mixed-Precision `muse_glimmer_vision` Tower & Projector** (`src/glimmer/vision/`, `src/glimmer/kern/vision*.{cu,cuh}`):
  - Loads all **1,159 vision tensors (`1.61 GiB` device arena, `1.45–1.66 s` load)** from `model-00005-of-00005.safetensors` across all three native precisions — **MXFP8** (`F8_E4M3` + `U8`/`F8_E8M0` block-32 scales on `attn.{q,k,v,proj}` and `mlp.fc2`), **NVFP4** (`U8` + `F8_E4M3` + `F32` global scale on `mlp.fc1`), and **BF16** (`patch_embedder`, `ln_pre/post`, `norm1/2`, `vision_adapter`, `vision_projection`) — plus `DERISKED` all-BF16 schema support and `--no-vision` zero-load bypass (`-1.61 GiB`).
  - **Lossless Zero-Spill BF16 Tensor Core Vision Kernels**: Bidirectional `64×64` (`D=96`) BF16 `HMMA` FlashAttention-2 (`tf_mg_vis_attn`, `167` regs, `144 × HMMA`, `24 × LDGSTS.128`) and 2-stage `cp.async` L2-swizzled `128×128` vision GEMMs (`tf_mg_vis_gemm_{bf16,mxfp8,nvfp4}`, `126–128` regs, `96 × HMMA`) with fused bias / exact `erfc` GELU / residual epilogues (removing `302` launches/image).
  - **Pillow-Exact `LANCZOS` (`resample=1`) Media Pipeline**: Reuses `fp4_media` (`stb_image` PNG/JPEG/BMP/GIF + base64) with Lanczos-3 22-bit signed coefficients (`0 / 32,250,624` unequal pixels vs Pillow `Image.Resampling.LANCZOS`, `RMSE = 0.0`), `temporal_patch_size=2` frame replication, and per-image SHA-256 fingerprinting.
  - **Stream-Ordered Vision Memory & Content-Hashed Prefix Cache**: Lazy `cudaMallocAsync`/`cudaFreeAsync` per-request feature & scratch allocations (released immediately after prefill), content-aware `ImageTag` (`pos, count, gh, gw, pool, sha256, processor_ver`) gating across `Prefix::match`, `shared_end`, `share_chunk`, and snapshot handoff — guaranteeing zero cross-image KV collisions and zero ViT re-encode on cached follow-up turns.
  - **Full OpenAI & Anthropic Multimodal API + `reply.cpp` Flat-Tool Guard**: Supports OpenAI `image_url` / `input_image`, Anthropic `/v1/messages` `image` blocks **including nested `tool_result.content` base64 images** (native Claude Code `Read(PNG)` loop), configurable `--vision-max-images` (`50`), `--vision-image-tokens` (`65536`, up to `4096`/image), and `--vision-max-image-bytes` (`64 MiB` / `128 MiB` request cap). Also adds a safe `reply.cpp` `X.X → X` flat-tool guard (preserving exact declared namespaced tools).

### Verified Gates (`hyperpan-glimmer v0.3.0` on DGX Spark GB10 `sm_121a`)
- **Zero-Spill SASS & Pure-Text Identity**: **86/86** device functions (`84` Glimmer + `2` GPU helpers) verified **0 stack / 0 local / 0 spills / 0 LDL/STL**, `0` compiler warnings, **71/71** baseline text/DFlash-2 kernels byte-for-byte SASS identical to `v0.2.0`; pure-text greedy SHA-256 bit-identical (`-0.45%` to `+0.06%` vs `v0.2.0`); Qwen4 `server_tests` **4,706/4,706** PASS.
- **Vision Encode Speedup (BF16 HMMA FA2 + Fused GEMM vs Scalar Baseline)**:
  - `ocr` (`24×40`, `240` tok): **`93.43 ms`** (**`2.95×`** faster)
  - `1280×800` screenshots (`56×90`, `1,260` tok): **`432.1–432.6 ms`** (**`7.15×–7.19×`** faster)
  - `4,096`-token max single image (`128×128` patches): **`1,915.5 ms`** (**`15.42×`** faster)
- **Multimodal Parity, Stress & Real Claude Code L3 Proof**:
  - `0` bit diffs vs order-controlled PyTorch reference across `18.37M` projected BF16 values (`0.9934–0.9967` vs stock PyTorch SDPA; DFlash-2 ON/OFF bit-exact; `32/32` prefix-cut checks `0/202,048` changed logits).
  - **50-image single-request batch** (`64,800` visual tokens / `65,068` prompt): HTTP 200, live feature gauge returned to `0`, `VmSwap = 0 kB`, `MemAvailable ≥ 73.74 GiB`.
  - Cached-image follow-up TTFT **`110.6 ms`** (`0` ViT re-encodes); same-dimensions different-image collision cut strictly before opener `200080` (`149/149` pre-image tokens reused, `0` contamination); **15/15** negative security/limit rejections HTTP 400.
  - Real native multimodal Claude Code L3 re-test (`01_pelican_3d_max` + `03_mobius_garden_high`, single-stream safe): **56/56** HTTP 200 (`0` errors), **16 PNGs** inspected (`max 8` in context), **`95.0%–95.1%`** KV cache hit, upgrading `03_mobius_garden_high` from blind `PARTIAL` to full-ring `PASS` and fixing stage exposure, throat pouch, eclipse framing & camera azimuth visually on `01_pelican_3d_max`.

## [0.2.0] - 2026-12-29

### Added — Standalone `hyperpan-glimmer` Engine (`Meta Muse-Glimmer-1.5-30B` NVFP4 + DFlash-2)
- **Full 52-Layer Dense NVFP4 Engine & 69 Zero-Spill `sm_121a` Kernels** (`src/glimmer/`):
  - Exact Muse-Glimmer-1.5 architecture (`H=6656`, `I=19968` SwiGLU, `32Q/2KV` `head_dim=128`, `V=202048` untied, 4 Centered RMSNorms/layer, weightless FP32 QK-RMSNorm `q*3.87`, Sigmoid attention gate, `20*tanh` softcap, 3:1 sliding-window `window=2048` NEOX RoPE + NoPE full attention).
  - Split 3:1 KV cache backed by **CUDA VMM (`--kv-on-demand`, default ON)** over the 13 per-32-element dynamic **FP8 E4M3** full-attention planes (`272 B`/plane, 2 MiB sparse chunks with tail unmap) + 39 fixed 12-page SWA rings (`0.971 GiB` physical at startup; **~78.9 GiB** free unified RAM at `1M × 8` slots, `4.19 s` cold start, `VmSwap = 0 kB`).
  - **Lossless 63-Node Coupled Gumbel-Max DFlash-2 Tree Speculation** (`W4A16_NVFP4` 5-layer drafter over interleaved post-layer taps `{1, 13, 25, 37, 49}`, 1-bit draft shortlist + exact rescoring, split-0 folded Tensor Core tree attention, right-sized `64/32/48/32` batch verify widths across `C=1..4`, 2-kernel KV compaction, deterministic 2-pass BF16 histogram wide sampling, `661`-node combined CUDA graph LRU).
  - **Long-Context Prefill Upgrades**: 4-stage unrolled `w8_global` with immediate named barrier IDs `1..4` (`193` regs, 0 spills), cross-chunk persistent incremental `pack_kv_bf16_sw`, async cancellable chunk pipelining, and absolute-position 32-token query-tile anchoring (`eec767b`, `72/72` exact parity across arbitrary prefix cuts).
  - **Hyperpan Home-Turf Surpass Features**: lossless wide-window Copy Draft (`--copy-wide 128`, prompt-boundary guarded) with line-numbered / diff / JSON / learned-rename views, OpenAI `prediction`, opt-in `--copy-corpus` with strict `cache_salt` tenant isolation, shared-tail concurrent short-prompt batching, preemptible idle `--read-ahead`, and `--agent-slice-ms` watched-stream pacing.
  - **Native API & Templates**: OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/models`, Anthropic `/v1/messages`, `/health`, `/props`, `/slots`, `/metrics`, exact HuggingFace BPE tokenizer (`316/316` parity), Meta & Spark Jinja templates (`140/140` & `168/168`), and streaming `<atem:function_calls>` parallel tool parser (`43/43`).

### Verified Gates (`hyperpan-glimmer` on DGX Spark GB10 `sm_121a`, `Muse-Glimmer-1.5-30B-NVFP4`)
- **Zero-Regression & Kernel Hygiene**: **71/71** device functions (`69` Glimmer + `2` GPU helpers) verified **0 stack / 0 local / 0 spills / 0 LDL/STL** via `cuobjdump`, `0` compiler warnings, Qwen4 `server_tests` **4,706/4,706** PASS, `667/667` CPU + `35/35` CUDA + `29/29` raw + `19/19` HTTP + `180/180` visible-history parity checks PASS, **`0 kB` peak `VmSwap`** across `179,369` sprint samples plus the full `16.63 h` L2 sweep.
- **Same-Spark Speed vs Local `TensorFold` (MiaAI GB10 Patch)**: **13/13 PASS** — SparkDash prose `C=1..4` `50.6 / 102.4 / 134.0 / 164.5` vs `45.3 / 98.1 / 125.4 / 151.4 tok/s`, Cold Prefill `4K–256K` `5,260 → 1,797` vs `5,118 → 1,710 tok/s`, file/rename/patch/retry edits **`507–795 tok/s` (`3.82×–8.10×` faster, bit-exact)**, 12×5 fixed-agent wall **`118.9 s` vs `171.1 s`** (`-30.5%`).
- **L1 Capability Gates**: `tool-eval-bench` Hardmode **157/176 (`89/100`)** (`0` transport/parse/leak errors; `22/22` exact parity with warm corpus), `256K–1M` Needle **6/6 exact** (including `3/3` at `1.01M` tokens with `6.65 GiB` VMM reclaim).
- **Full V2 L2 Hard Sweep (`high` effort, 4 workers, `1,141` evaluations, `10.18M` tokens, `0` errors)**:
  - **AIME 24–26** (`90×4`): **`98.34%`** (`354/360`; AIME 2025 **`100.0%`**; `+5.84 pp` vs Qwen4)
  - **GPQA Diamond** (`198×2`): **`89.39%`** (`354/396`; `+5.80 pp` vs Qwen4)
  - **LiveCodeBench v6** (`160×2`): **`89.69%`** (`287/320`; Hard **`81.51%`**; **`+23.44 pp`** vs Qwen4)
  - **SciCode** (`65×1` / `288` substeps): **`9.23%`** full (`6/65`) / **`39.24%`** substeps (`113/288`, `0` truncations; `+6.95 pp` substeps vs Base Qwen4)

## [0.1.0] - 2026-12-27

### Added — Lossless Core & Deep-Context Kernels (Default ON)
- **1,024-row deep-context QSA Key16 reuse tile** and **adaptive 12-bit compact bound packing** with exact FP32 boundary refinement and full-score overflow fallback (`0 / 254,803,968` diffs on GPU replay; `-28.4%` 1M `bound2 + pick` tile time; `+8.8%` end-to-end 1M cold prefill to `6,872–6,939 tok/s`).
- **Vectorized 4-channel MoE combine (`combine4_kernel`)** decoupling `SharedDnT` from rank-ordered FP16 routed reduction (`40` registers, `0` stack, `0 / 33,554,432` byte diffs; `+2.4%` to `+3.3%` cold prefill across 12K–381K).
- **Host & VMM upgrades**: `POSIX_FADV_DONTNEED` weight/vision page-cache release, ARMv9 NEON parallel memoized BPE + hot-prefix cache, unified 9-row compact PLE snapshots, `Batch::joint_room` aggregate KV preflight, VMM unmap handle accounting + `engine_vmm_fault_tests`.
- **Swift-Qwen4-35B-A3B toolchain** (`tools/swift/`): GDN fused repack script, 77-matrix calibrated GPTQ `dense_w4` manifest (`HYPERPAN_W4_SHA256`), and DGX Spark launcher (`serve_hyperpan_swift.sh`) enabling `--copy-corpus 64` (`5.77–6.20×` exact retries with `cache_salt` isolation).
- **Opt-in hardware diagnostic probes** (`-DHYPERPAN_ENABLE_PROBES=ON`, zero overhead when OFF): CUPTI kernel timing, live MoE route & anchor capture, and QSA selection capture (`src/engine/probe.md`).

### Added — Opt-In Acceleration Switches (Default OFF)
- `--prompt-fp4` (`--prompt-fp4-dense` W17 NVFP4×NVFP4 GEMM + `--prompt-fp4-moe` halved-SMEM 1-term `k4x1` routed MoE), `--prompt-gdn-ba-fp8` (FP8 E4M3 GDN gates), and `--prompt-fp4-bf16` (single-pass BF16 GDN QKVZ + fused W17 epilogues + BF16 `cY` across all 78 live producers), with automatic `<4,096`-token lossless fallback (`--prompt-k8-min 4096`) and hybrid disk-cache fingerprinting.
- `--batch-ecap N` (Anchor-Exact Batch-LOD expert budgeting with `if constexpr` zero-overhead `Cap=false` isolation, outer-4-layer protection, and automatic single-slot & forced-thinking bypass; kept strictly opt-in due to multi-client tool-calling regressions).

### Changed — Independent Project Identity
- Established standalone `Oldpan/hyperpan` repository, unified `Hyperpan` / `hyperpan` / `HYPERPAN_*` branding across CMake, CLI, HTTP API (`/v1/models`, `/health`, `/props`, `/dashboard`), scripts, and tests, and started Hyperpan's independent `0.1.0` version line.
- Added bilingual English (default) and Simplified Chinese documentation (`README.md` / `README.zh-CN.md`).

### Verified Gates (DGX Spark GB10 `sm_121a`, `Swift-Qwen4-35B-A3B`)
- **66/66** native unit/kernel/server checks PASS, **4/4** greedy identity SHAs bit-identical, **10/10** 256K–1M Needle exact passkeys, **157/176** (`89/100`) TEB Hardmode parity, **76/110** paired reasoning parity, `VmSwap = 0 kB`, `MemAvailable = 50.4–50.8 GiB` at startup (`9.93–10.02 s` cold start).
