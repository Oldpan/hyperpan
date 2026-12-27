# Hyperpan

<p align="center">
  <b>English</b> | <a href="README.zh-CN.md">简体中文</a>
</p>

> **A standalone, high-performance C++/CUDA LLM inference engine dedicated first to extreme single-node optimization on NVIDIA DGX Spark (GB10 `sm_121a`, 128 GB unified memory, ARMv9, CUDA 13.0).**

**Hyperpan** is an independently maintained open-source inference engine with no upstream fork dependency. Our primary focus is clear: **push single-node NVIDIA DGX Spark (GB10 `sm_121a`) performance to the hardware limit** — maximizing 48-SM FP4/BF16 compute, 273 GB/s unified LPDDR5x bandwidth, 24 MiB L2 reuse, and 1M-context throughput without sacrificing native weight compatibility or real-world reasoning, coding, and long-context accuracy.

---

## Engineering Principles & References

### Core Principles
1. **Spark-First Hardware Specialization**: Built specifically around single-node GB10 `sm_121a` + 128 GB unified LPDDR5x + 20-core ARMv9; every kernel, memory layout, and scheduler policy targets real measured hardware bottlenecks.
2. **Strictly Lossless Default + Explicit Opt-In Switches**: Every default-on optimization must be **100% bit-exact lossless**. Lightly-lossy prefill accelerations live behind explicit opt-in flags (default OFF), and heavy lossy weight re-quantization that breaks native calibrated checkpoints is strictly avoided.
3. **Evidence-Gated Discipline**: Every change is gated by native unit/kernel tests, live CUPTI hardware profiling, 1M Needle retrieval, Tool-Eval-Bench Hardmode, and paired 110-task reasoning benchmarks (AIME / GPQA / LiveCodeBench). Anything that fails quality or fails to deliver a real hardware speedup is dropped.

### References & Open-Source Acknowledgments
Hyperpan's architecture and CUDA kernel optimizations build upon and draw engineering inspiration from two open-source projects (full copyrights and license terms in [LICENSE](LICENSE) and [NOTICE](NOTICE)):
- **[`HelgeMagnusKeck/Nibbler`](https://github.com/HelgeMagnusKeck/Nibbler)** (MIT License): Core C++/CUDA engine architecture, CUDA VMM on-demand KV cache, DFlash 2 speculative decoding, wide verification, cross-request exact copy corpus, multi-agent scheduler, and native kernel test suites.
- **[`Aldrise/aldrise-qwen4-spark`](https://github.com/Aldrise/aldrise-qwen4-spark)** (Apache-2.0 License): GB10 `sm_121a` optimization ideas adapted for Hyperpan, including W17 NVFP4×NVFP4 prefill GEMM, FP8 E4M3 GDN `BA` gates, 1-term `k4x1` routed MoE, `POSIX_FADV_DONTNEED` weight page-cache release, ARMv9 NEON parallel memoized BPE, and opt-in Anchor-Exact `--batch-ecap` expert budgeting.

---

## Key Features

### 1. Default-On · 100% Strictly Lossless
- **CUDA VMM On-Demand KV Pool (`--kv-on-demand`)**: Maps physical memory in 8 MiB chunks as conversations grow, freeing **~27–32 GiB** of extra host RAM at startup on a 128 GB Spark while running up to 1M context with `VmSwap = 0`.
- **Deep-Context 1,024-Row QSA Tiles + Adaptive 12-Bit Compact Bounds**: Reuses gathered Key16 pages across 1,024 prompt rows and packs deep-context lower bounds into 12-bit brackets with exact FP32 boundary rescoring and full-score overflow fallback (**0 diffs across 254.8M replayed GPU positions**). Cuts 1M `bound2 + pick` tile time by **28.4%** and lifts end-to-end 1M cold prefill by **+8.8%**.
- **Vectorized 4-Channel MoE Combine (`combine4_kernel`)**: Decouples `SharedDnT` from routed FP16 output reduction (40 registers, 0 stack, exact rank-ordered FP32 FMA + single BF16 round, **0 byte diffs across 33.55 MB**), lifting 12K–381K cold prefill by **+2.4% to +3.3%**.
- **Host & Multi-Agent Efficiency**: `POSIX_FADV_DONTNEED` page-cache release, ARMv9 NEON parallel memoized BPE + hot-prefix cache, 9-row compact PLE snapshots, `Batch::joint_room` aggregate KV preflight, and 64 MiB `--copy-corpus` exact cross-request lookup (**5.8–6.2× faster** repeated edits/retries with strict `cache_salt` isolation).
- **Zero-Overhead Compile-Time Isolation**: Disabled experimental kernels are isolated via `if constexpr` template specialization, preserving `STACK = 0` and zero local-memory spills on default paths.

### 2. Opt-In · Lightly-Lossy Prefill Acceleration (Default OFF)
- `--prompt-fp4` (`--prompt-fp4-dense` W17 NVFP4×NVFP4 GEMM + `--prompt-fp4-moe` halved-SMEM 1-term `k4x1` routed MoE)
- `--prompt-gdn-ba-fp8` (FP8 E4M3 64-row GDN gates)
- `--prompt-fp4-bf16` (single-pass BF16 GDN QKVZ + fused `wy_norm`/`qsa` W17 packing + exact BF16 `cY` across all 78 live producers)
- **Automatic Short-Prompt Lossless Guard**: Default `--prompt-k8-min 4096` automatically routes all `< 4,096`-token chats and reasoning prompts through the strictly bit-exact NVFP4 path; only `≥ 4K` long contexts enter the lightly-lossy prefill path.
- **Experimental Throughput Switch (Default OFF)**: `--batch-ecap N` (Anchor-Exact expert budget with outer-4-layer protection and automatic bypass for single-slot & forced-thinking rounds; kept off by default due to multi-client tool-calling regressions).

---

## DGX Spark Benchmarks (`Swift-Qwen4-35B-A3B`)

Hardware: Single-node NVIDIA DGX Spark (GB10 `sm_121a`, 48 SMs, 119.69 GiB LPDDR5x, 20-core ARMv9, CUDA 13.0, R580).  
Model: `Swift-Qwen4-35B-A3B` (77/77 calibrated GPTQ `dense_w4` matrices, 0 RTN).

| Benchmark | Pre-Optimization Baseline | **Hyperpan Recommended Preset** | Gain |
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

> For a **100% bit-exact lossless mode at all prompt lengths**, simply omit `--prompt-fp4 --prompt-gdn-ba-fp8 --prompt-fp4-bf16`. All lossless upgrades (`--kv-on-demand`, 1,024-row QSA / 12-bit bounds, vectorized MoE combine, `--copy-corpus 64`) remain active.  
> Ready-to-use launcher and Swift repack utilities are provided in [`tools/swift/`](tools/swift/README.md) and [`tools/swift/serve_hyperpan_swift.sh`](tools/swift/serve_hyperpan_swift.sh).

---

## Roadmap

- **Deeper Single-Node DGX Spark (`sm_121a`) Optimization**: Further kernel exploration targeting unified LPDDR5x bandwidth efficiency, 24 MiB L2 residency, hybrid linear/sparse attention at 1M+, and higher-acceptance speculative decoding.
- **Rigorous Empirical Benchmarking**: Continuously expand automated real-hardware benchmarks and long-thinking / multi-agent quality gates — only shipping speedups verified by real data.

---

## License

Hyperpan is licensed under the **MIT License** (see [LICENSE](LICENSE)) and complies with all copyright and license notices of referenced and third-party open-source projects (see [NOTICE](NOTICE) and [`third_party/README.md`](third_party/README.md)).
