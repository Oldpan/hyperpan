# Changelog

All notable changes to **Hyperpan** are documented in this file.

Hyperpan originally branched from `HelgeMagnusKeck/Nibbler` (`v0.4.15`, `dec2b58`, MIT) and incorporated GB10 optimization ideas from `Aldrise/aldrise-qwen4-spark` (`v8.3.2`, Apache-2.0), starting its own independent Spark-first release line at `v0.1.0`. In `v0.2.0`, Hyperpan adds a standalone **Meta Muse-Glimmer-1.5-30B** NVFP4 + DFlash-2 engine (`hyperpan-glimmer`) incorporating Apache-2.0 GB10 CUDA kernel work from `MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark` and `ashhart/TensorFold`.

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
