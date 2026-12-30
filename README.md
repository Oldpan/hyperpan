# Hyperpan

<p align="center">
  <b>English</b> | <a href="README.zh-CN.md">简体中文</a>
</p>

> **An independently evolving C++/CUDA LLM inference engine dedicated first to extreme single-node optimization on NVIDIA DGX Spark (GB10 `sm_121a`, 128 GB unified memory, ARMv9, CUDA 13.0).**

**Hyperpan** originally branched from [`HelgeMagnusKeck/Nibbler`](https://github.com/HelgeMagnusKeck/Nibbler) (`v0.4.15`, commit `dec2b58`, MIT License; with selective `v0.4.16` Qwen4 drafter and opt-in precision features merged in **`v0.3.1`**) and incorporated GB10 optimization ideas from [`Aldrise/aldrise-qwen4-spark`](https://github.com/Aldrise/aldrise-qwen4-spark) (`v8.3.2`, Apache-2.0 License). In **`v0.2.0–v0.3.0`**, Hyperpan also introduces a standalone multimodal **`hyperpan-glimmer`** engine for **Meta `Muse-Glimmer-1.5-30B`** (NVFP4 + DFlash-2 + native 50-layer ViT image vision), incorporating Apache-2.0 GB10 CUDA kernel work from [`MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark`](https://github.com/MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark) and [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold). It is maintained as an **independent, Spark-first codebase** (see [CHANGELOG.md](CHANGELOG.md)).

---

## Lineage & What Hyperpan Diverges On

We are explicit about codebase heritage (full copyright and license notices live in [LICENSE](LICENSE) and [NOTICE](NOTICE)):
- **Inherited Foundation (`Nibbler v0.4.15`, MIT)**: Core C++23/CUDA server & engine architecture, CUDA VMM on-demand KV pool, DFlash 2 speculative decoding, wide copy / copy corpus, multi-agent scheduler, and baseline kernel/test suites.
- **Adapted Ideas (`aldrise-qwen4-spark v8.3.2`, Apache-2.0)**: W17 NVFP4×NVFP4 prefill GEMM, FP8 E4M3 GDN `BA` gates, 1-term `k4x1` routed MoE, `POSIX_FADV_DONTNEED` page-cache release, ARMv9 NEON parallel memoized BPE, and opt-in Anchor-Exact `--batch-ecap` expert budgeting.

### What Hyperpan Adds Beyond `v0.4.15` (~5,500 LOC of Spark-Specific Additions & Kernels)
1. **1M Deep-Context QSA Acceleration (100% Lossless)**:
   - **1,024-Row Key16 Reuse Tile** + **Adaptive 12-Bit Compact Bounds** with exact FP32 boundary rescoring and native overflow fallback (`0` diffs across `254.8M` replayed GPU positions).
   - Cuts 1M `bound2 + pick` tile latency by **28.4%** (`7.95 ms → 5.69 ms`) and lifts end-to-end 1M cold prefill by **+8.8%** (`6,316 → 6,872–6,939 tok/s`).
2. **Vectorized 4-Channel MoE Combine (`combine4_kernel`, 100% Lossless)**:
   - Decouples `SharedDnT` from rank-ordered FP16 routed output reduction (`40` registers, `0` stack, exact FP32 FMA + single BF16 round, `0` byte diffs across `33.55 MB`), lifting 12K–381K cold prefill by **+2.4% to +3.3%**.
3. **Opt-In Hybrid Prefill Stack (`--prompt-fp4`, `--prompt-gdn-ba-fp8`, `--prompt-fp4-bf16`)**:
   - W17 NVFP4×NVFP4 prefill GEMM (lossless `K3→W17` GPTQ repack + single-pass BF16 output), halved-SMEM `k4x1` routed MoE (`-10 KiB/CTA`), FP8 E4M3 64-row GDN `BA`, fused `wy_norm`/`qsa` W17 packing, and exact BF16 `cY` across all 78 live producers.
   - Automatic short-prompt lossless guard via `--prompt-k8-min 4096` (`<4K` inputs stay 100% bit-exact) + isolated hybrid disk-cache fingerprinting.
4. **Host, Memory & Compile-Time Safety**:
   - `POSIX_FADV_DONTNEED` weight/vision page-cache release, ARMv9 NEON parallel memoized BPE + hot-prefix cache, unified 9-row compact PLE snapshots, `Batch::joint_room` aggregate KV preflight, VMM unmap handle accounting + fault-injection tests, and `if constexpr` zero-overhead compile-time isolation (`STACK = 0`, 60/60 uncapped MoE SASS hashes bit-identical).
5. **`Swift-Qwen4-35B-A3B` Native GPTQ Toolchain & Empirical Quality Gates**:
   - Fused GDN repack & 77-matrix calibrated GPTQ `dense_w4` sidefile workflow ([`tools/swift/`](tools/swift/README.md)), plus opt-in CUPTI/route/QSA diagnostic probes (`-DHYPERPAN_ENABLE_PROBES=ON`, zero overhead when OFF).
   - Strict evidence-gated engineering: every default setting passes 66/66 native checks, 10/10 256K–1M Needle, 88-scenario TEB Hardmode, and 110-task paired reasoning (AIME30 + GPQA40 + LCB40). Experimental switches that degraded reasoning or tool calling (`--ultra-accept`, `--gdn16`, `--batch-ecap`) are kept strictly opt-in / OFF by default.

---

## DGX Spark Benchmarks (`Swift-Qwen4-35B-A3B`)

Hardware: Single-node NVIDIA DGX Spark (GB10 `sm_121a`, 48 SMs, 119.69 GiB LPDDR5x, 20-core ARMv9, CUDA 13.0, R580).  
Model: `Swift-Qwen4-35B-A3B` (77/77 calibrated GPTQ `dense_w4` matrices, 0 RTN).

| Benchmark | Pre-Optimization Baseline (`0.4.12`) | **Hyperpan `v0.1.0` Recommended Preset** | Gain |
|---|---:|---:|---|
| **Cold Prefill 12K / 48K** (`tok/s`) | 7,836 / 7,867 | **9,424 / 9,394** | **+20.3% / +19.4%** |
| **Cold Prefill 113K / 381K** (`tok/s`) | 7,675 / 6,828 | **9,190 / 8,249** | **+19.7% / +20.8%** |
| **Long-Context 256K / 512K / 768K Needle** (`tok/s`) | 6,880 / 6,325 / 5,817 | **8,813 / 8,028 / 7,438** | **+26.9% to +28.1%** |
| **1M Context Needle (median / 50% depth)** | 5,461 | **6,872 / 6,939** | **+25.8% to +27.1%** (**10/10 exact**) |
| **Decode c1 / c4 / c8** (`tok/s`) | 198.8 / 355.1 / 484.9 | **211.9 / 373.9 / 518.9** | **+5.3% to +7.0%** |
| **12×5 Multi-Agent Wall / Exact Retry** | 46.97 s / 1× | **37.47 s / 5.77–6.20×** | **-20.2% wall** (91 → 5 rounds) |
| **Cold Start / Startup Free RAM** | 14.46 s / 23.47 GiB | **9.99 s / 50.44 GiB** | **-30.9% start, +27 GiB free** (`VmSwap=0`) |
| **Quality & Correctness Gates** | 4/4 SHA · `76/110` | **66/66 tests · 4/4 SHA · TEB `157/176` · 110-task `76/110`** | **Zero quality regression** |

---

## Muse-Glimmer-1.5-30B on DGX Spark (`v0.3.0` — `hyperpan-glimmer` + Native Vision)

In `v0.2.0–v0.3.0`, Hyperpan ships a dedicated, standalone multimodal C++23/CUDA engine ([`src/glimmer/`](src/glimmer/README.md) → `hyperpan-glimmer`, default port `8888`) for **Meta `Muse-Glimmer-1.5-30B-NVFP4`** + **`W4A16_NVFP4` DFlash-2** + **50-layer `muse_glimmer_vision` image tower**, combining **84 zero-spill `sm_121a` CUDA kernels** (69 text + 15 vision), BF16 `HMMA` bidirectional vision FlashAttention-2 (`432 ms` on `1280×800` screenshots, `1.92 s` on `4,096`-token max images), Pillow-exact Lanczos-3 (`RMSE = 0.0`), SHA-256 content-hashed multimodal prefix caching (up to 50 images / `65,536` visual tokens per request, including Anthropic `tool_result` base64 images), CUDA VMM `--kv-on-demand`, and lossless Copy Draft.

| Benchmark (Single NVIDIA DGX Spark GB10) | Local `TensorFold` (MiaAI Patch) | **Hyperpan `hyperpan-glimmer` (`v0.3.0`)** | Hyperpan `Qwen4-35B-A3B` (`v0.1.0` MoE) |
|---|---:|---:|---:|
| **SparkDash Prose C=1 / C=2 / C=3 / C=4** (`tok/s`) | 45.3 / 98.1 / 125.4 / 151.4 | **50.6 / 102.4 / 134.0 / 164.5** (`13/13` vs local TF; `71/71` text SASS identical) | c1 `212` / c4 `374` / c8 `519` |
| **Cold Prefill 4K / 64K / 128K / 256K** (`tok/s`) | 5,118 / 3,309 / 2,462 / 1,710 | **5,260 / 3,471 / 2,586 / 1,797** (`+3%–5%` faster) | 9,424 / 9,190 / 8,813 |
| **File / Rename / Patch / Exact Retry** (`tok/s`) | 132 / 132 / 133 / 98 | **667 / 582 / 507 / 795** (**`3.82×–8.10×`**, bit-exact) | Retry `5.8×–6.2×` |
| **Native Vision Encode (`240` / `1,260` / `4,096` tok)** | — | **`93 ms` / `432 ms` / `1,916 ms`** (**`7.19×–15.42×`** via BF16 HMMA FA2 + fused GEMM; Lanczos `RMSE=0`) | Native Qwen4 ViT |
| **Multimodal Cache Follow-up / 50-Image Batch** | — | **`110.6 ms` TTFT (`0` re-encodes) · `50` imgs (`64.8K` vis tok) PASS** (`0` collisions, `VmSwap=0`) | Native prefix cache |
| **Fixed 12×5 Multi-Agent Wall / p50 TTFT** | `171.1 s` / `26.16 s` | **`118.9 s` / `10.01 s`** (`-30.5%` wall) | `39.4 s` / `2.11 s` |
| **Startup Free RAM (`1M × 8`) / `VmSwap`** | `57.9 GiB` | **`77.5 GiB` (vision ON) / `78.9 GiB` (`--no-vision`) · `0 kB` swap** | `51.1 GiB` / `0 kB` |
| **L1 Tool Eval (`TEB` Hardmode 88) & `1M` Needle** | — | **`157/176` (`89/100`) · `6/6` exact (`3/3` at `1.01M`)** | `157/176` (`89/100`) · `10/10` |
| **Full L2 AIME 24–26 (`90×4`, `high`)** | — | **`98.34%`** (`354/360`; AIME 2025 **`100.0%`**) | `92.50%` (`333/360`) |
| **Full L2 GPQA Diamond (`198×2`, `high`)** | — | **`89.39%`** (`354/396`; seed 0 `90.40%`) | `83.59%` (`331/396`) |
| **Full L2 LiveCodeBench v6 (`160×2`, `high`)** | — | **`89.69%`** (`287/320`; Hard **`81.51%`**) | `66.25%` (`212/320`) |
| **Full L2 SciCode (`65×1` / `288` substeps, `high`)** | — | **`9.23%`** full / **`39.24%`** substeps (`0` truncations) | `6.15%` / `32.29%` (Base) |

See [`src/glimmer/README.md`](src/glimmer/README.md) and [`src/glimmer/vision/README.md`](src/glimmer/vision/README.md) for dedicated `hyperpan-glimmer` build, run, multimodal API, and gate reproduction instructions.

---

## Build & Quickstart (DGX Spark)

### Prerequisites
- NVIDIA DGX Spark (GB10 `sm_121a`, aarch64 Linux)
- CUDA Toolkit `13.0+` (`/usr/local/cuda-13.0`)
- GCC `13+` (C++23), CMake `3.28+`, `libcurl4-openssl-dev`

### Build

```bash
# Build all components & tests (binary at build/spark-cu130/bin/hyperpan)
./build.sh spark-cu130

# Or build only the main server binary
./build.sh spark-cu130 all hyperpan
```

### Run (Recommended All-Round Spark Preset)

```bash
export HYPERPAN_W4_SHA256="d9631ed1386c3f7886c8cda09e8931e4bb070e7b31bca56a9b29f63535cb7fb8"

./build/spark-cu130/bin/hyperpan \
  --models /path/to/models-swift-gptq \
  --host 0.0.0.0 \
  --port 8000 \
  --alias Swift-Qwen4-35B-A3B \
  --ctx 1048576 \
  --slots 8 \
  --kv-gib 32 \
  --kv-on-demand \
  --kv8 \
  --copy-wide 128 \
  --copy-corpus 64 \
  --qsa-key16 \
  --prompt-fp4 \
  --prompt-gdn-ba-fp8 \
  --prompt-fp4-bf16 \
  --snapshots 128 \
  --prompt-slice-ms 300
```

> For a **100% bit-exact lossless mode at all prompt lengths**, omit `--prompt-fp4 --prompt-gdn-ba-fp8 --prompt-fp4-bf16`. All lossless upgrades (`--kv-on-demand`, 1,024-row QSA / 12-bit bounds, vectorized MoE combine, `--copy-corpus 64`) remain active.  
> Ready-to-use launcher and Swift repack utilities are provided in [`tools/swift/`](tools/swift/README.md) and [`tools/swift/serve_hyperpan_swift.sh`](tools/swift/serve_hyperpan_swift.sh).

---

## Qwen4 draft and precision options (`v0.3.1`)

In `v0.3.1`, the DFlash drafter dynamically screens 248K vocabulary tokens across 7 script groups selected from each slot’s last 64 tokens (lossless, default ON: **+2.1%–3.7%** prose decode, **0.0%–+1.4%** code decode, **4/4** greedy SHA & **78/78** decode hashes bit-identical to `v0.3.0`). Both compression options below are independent, opt-in (default OFF), and may change generated text:

| Option | Behavior & Spark Verified Impact (`Swift-Qwen4-35B-A3B`) |
| --- | --- |
| `--ngram-bits 8` *(default)* | Keep the exact FP8 PLE table (19.07 GiB; `52.96 GiB` free, TEB `157/176`, Needle `10/10`, Paired110 `90/110`). |
| `--ngram-bits 5` or `--ngram-bits 4` | Convert the resident table at load to 12.52 or 10.73 GiB (**+6.69 / +8.43 GiB** free RAM; Needle `10/10`, TEB `151/176` / `155/176`, Paired110 `91/110` / `89/110`). Works with `--tables-gpu`; requires `--ngram-ssd` off. |
| `--head3` | Screen the output vocabulary in 3 bits and rescore Top-256 exactly (**-79.46 MB**, Prose `+4.5%–4.6%` / Code `+2.0%–2.1%` c1/c4, TEB `157/176`, Needle `10/10`, Paired110 `91/110`). Use `--no-head3` to restore default NVFP4 C=128. |

Explicit switches override `HYPERPAN_NGRAM_BITS` and `HYPERPAN_HEAD3`. The [precision guide](docs/qwen4-precision.md) covers cache compatibility and verification.

## Roadmap

- **Deeper Single-Node DGX Spark (`sm_121a`) Specialization**: Next-phase kernel, memory-hierarchy, and scheduler redesigns targeting unified LPDDR5x bandwidth efficiency, 24 MiB L2 residency, 1M+ hybrid attention, and higher-acceptance speculative decoding.
- **Expanding Beyond the Initial Base**: Incrementally modularizing Spark-specific kernels, multi-model adapters, and automated hardware/quality regression suites as Hyperpan diverges further on its own roadmap.

---

## License

Hyperpan is licensed under the **MIT License** (see [LICENSE](LICENSE)) and preserves all copyright and license notices of upstream and third-party open-source projects (see [NOTICE](NOTICE) and [`third_party/README.md`](third_party/README.md)).
