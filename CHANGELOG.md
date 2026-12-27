# Changelog

All notable changes to **Hyperpan** are documented in this file.

Hyperpan originally branched from `HelgeMagnusKeck/Nibbler` (`v0.4.15`, `dec2b58`, MIT) and incorporated GB10 optimization ideas from `Aldrise/aldrise-qwen4-spark` (`v8.3.2`, Apache-2.0), starting its own independent Spark-first release line at `v0.1.0`.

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
