# Hyperpan

> **面向 NVIDIA DGX Spark（GB10 `sm_121a`）的独立高性能本地大模型推理引擎**  
> **Standalone, extreme single-node LLM inference engine optimized first for NVIDIA DGX Spark (GB10 `sm_121a`, 128 GB unified memory, ARMv9, CUDA 13.0).**

**Hyperpan** 是一个独立维护的本地推理引擎仓库，不再依赖上游 fork 同步。**项目定位非常明确：后续先针对单机 NVIDIA DGX Spark 进行单独的极致优化**，在严格守住原生权重兼容与真实能力门禁的前提下，持续压榨 GB10 算力、统一内存带宽与百万上下文（1M）吞吐。

### 代码来源与开源致谢

本仓库代码在架构与底层 CUDA 内核层面，综合参考并吸收了此前两个优秀开源仓库的核心工程成果（详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)）：

- **[`HelgeMagnusKeck/Nibbler`](https://github.com/HelgeMagnusKeck/Nibbler)**（MIT License，参考基线 `v0.4.15`）：整体 C++/CUDA 引擎骨架、CUDA VMM 按需弹性显存（`--kv-on-demand`）、DFlash 2 投机解码、多路宽验证、跨请求精确查找语料（`--copy-corpus`）、多 Agent 联合调度与完整内核单测体系。
- **[`Aldrise/aldrise-qwen4-spark`](https://github.com/Aldrise/aldrise-qwen4-spark)**（Apache-2.0 License，参考版本 `v8.3.2`）：面向 GB10 `sm_121a` 的 W17 NVFP4×NVFP4 Prefill GEMM、FP8 E4M3 GDN `BA` 门控、1-term `k4x1` 路由 MoE、`POSIX_FADV_DONTNEED` 权重页缓存释放、ARMv9 NEON 多线程记忆化 BPE、以及默认关闭的 Anchor-Exact `--batch-ecap` 专家预算思路。

---

## 核心特性（面向 DGX Spark 单机）

Hyperpan 将所有优化严格拆分为 **默认开启的 100% 严格无损主线** 与 **默认关闭的显式轻量开关**，绝不做破坏原生校准权重的重有损改写（如 2.95-bit QTIP 重压）：

### 1. 默认开启 · 100% 严格无损优化
- **CUDA VMM 按需弹性 KV 池（`--kv-on-demand`）**：按 8 MiB 粒度动态映射物理页，128 GB Spark 上启动即多留 **~27–32 GiB** 可用宿主机内存，支持 `1,048,576`（1M）超长上下文且零 Swap。
- **深上下文 QSA 1,024-row 大瓦片 + 自适应 12-bit 紧凑 Bound**：在 256K–1M 深度下复用已收集的 Key16 页并以 12-bit 紧凑区间打包边界分数，结合精确 FP32 边界重算与原位回退（2.55 亿位置 GPU 回放 **0 误差**），1M 下 `bound2 + pick` 单瓦片耗时下降 **28.4%**，1M 冷 Prefill 端到端提速 **+8.8%**。
- **4 通道向量化 MoE 归约（`combine4_kernel`）**：将 `SharedDnT` 与路由输出归约解耦（40 寄存器、0 栈、精确按 rank 顺序 FP32 FMA + 单次 BF16 舍入，33.55 MB 逐字节一致），推动 12K–381K 全档 Prefill 再提 **+2.4%～+3.3%**。
- **宿主机与调度优化**：`POSIX_FADV_DONTNEED` 释放权重/视觉页缓存、ARMv9 NEON 并行记忆化 BPE + 热前缀缓存、9-row 紧凑 PLE 快照、`Batch::joint_room` 聚合 KV 防护、以及 `--copy-corpus 64` 跨请求精确查找（重复编辑/重试提速 **5.8–6.2×**，支持 `cache_salt` 隔离）。
- **零开销编译期开关隔离**：所有默认关闭的实验核函数均采用 `if constexpr` 模板隔离，确保默认路径 `STACK=0`、无额外局部内存溢出。

### 2. 显式开关 · 轻量有损 Prefill 加速（默认关闭）
- `--prompt-fp4`（细分为 `--prompt-fp4-dense` W17 NVFP4×NVFP4 GEMM + `--prompt-fp4-moe` 1-term `k4x1` 路由 MoE，专配减半 SMEM 省 10 KiB/CTA）
- `--prompt-gdn-ba-fp8`（FP8 E4M3 64 行 GDN 门控）
- `--prompt-fp4-bf16`（单遍 BF16 GDN QKVZ + `wy_norm`/`qsa` 融合直出 W17 打包 + 全 78 处 live producer 精确 BF16 `cY`）
- **短输入自动走无损**：默认 `--prompt-k8-min 4096`，所有 `< 4,096 tokens` 的短输入与常规推理题自动走严格无损 NVFP4 路径（逐比特一致）；仅 `≥ 4K` 长上下文触发轻量 Prefill 加速。
- **独立实验开关（默认关）**：`--batch-ecap N`（Anchor-Exact 专家预算，保护首尾 4 层、单路与强制思考行自动绕过；经严格评测在多路工具调用上有掉分风险，故保持默认关闭，仅用于吞吐实验）。

---

## DGX Spark 实测成绩（`Swift-Qwen4-35B-A3B`）

测试平台：单机 NVIDIA DGX Spark（GB10 `sm_121a`，48 SM，119.69 GiB LPDDR5x 统一内存，20 核 ARMv9，CUDA 13.0，R580）；模型：`Swift-Qwen4-35B-A3B`（77/77 校准 GPTQ `dense_w4` 矩阵，0 RTN）。

| 实测指标 | 基线（Nibbler `0.4.12`） | **Hyperpan 推荐全能档** | 提升幅度 |
|---|---:|---:|---|
| **冷 Prefill 12K / 48K** (`tok/s`) | 7,836 / 7,867 | **9,424 / 9,394** | **+20.3% / +19.4%** |
| **冷 Prefill 113K / 381K** (`tok/s`) | 7,675 / 6,828 | **9,190 / 8,249** | **+19.7% / +20.8%** |
| **超长文 256K / 512K / 768K Needle** (`tok/s`) | 6,880 / 6,325 / 5,817 | **8,813 / 8,028 / 7,438** | **+26.9% ～ +28.1%** |
| **1M 上下文 Needle（中位数 / 50% 深度）** | 5,461 | **6,872 / 6,939** | **+25.8% ～ +27.1%**（**10/10 精确召回**） |
| **单路 c1 / 4 路 c4 / 8 路 c8 生成** (`tok/s`) | 198.8 / 355.1 / 484.9 | **211.9 / 373.9 / 518.9** | **+5.3% ～ +7.0%** |
| **12×5 多 Agent 墙钟 / 精确重试** | 46.97 s / 1× | **37.47 s / 5.77–6.20×** | **墙钟 -20.2%**（重试 91→5 轮） |
| **冷启动耗时 / 启动空闲内存** | 14.46 s / 23.47 GiB | **9.99 s / 50.44 GiB** | **启动快 30.9%，多留 +27 GiB**（`VmSwap=0`） |
| **正确性与能力门禁** | 4/4 SHA · `76/110` | **66/66 单测 · 4/4 SHA · TEB `157/176` · 110 题 `76/110`** | **零精度回退** |

---

## 快速编译与运行（DGX Spark）

### 环境要求
- NVIDIA DGX Spark（GB10 `sm_121a`，aarch64 Linux）
- CUDA Toolkit `13.0+`（`/usr/local/cuda-13.0`）
- GCC `13+`（C++23）、CMake `3.28+`、`libcurl4-openssl-dev`

### 一键编译

```bash
# 编译全部目标（主程序位于 build/spark-cu130/bin/hyperpan，同时生成 nibbler 兼容软链）
./build.sh spark-cu130

# 或仅编译主服务程序（更快）
./build.sh spark-cu130 all hyperpan
```

### 推荐启动（DGX Spark 全能档）

```bash
export NIBBLER_W4_SHA256="d9631ed1386c3f7886c8cda09e8931e4bb070e7b31bca56a9b29f63535cb7fb8"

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

> 如需**全长度 100% 严格逐比特无损档**，去掉 `--prompt-fp4 --prompt-gdn-ba-fp8 --prompt-fp4-bf16` 三项即可，仍完整保留 `--kv-on-demand`、1,024-row QSA / 12-bit 紧凑 bound、向量化 MoE 归约与 `--copy-corpus 64`。  
> 也可直接使用封装脚本 [`tools/swift/serve_hyperpan_swift.sh`](tools/swift/serve_hyperpan_swift.sh) 及 Swift 权重转换工具 [`tools/swift/`](tools/swift/README.md)。

---

## 后续路线（DGX Spark 专精）

1. **深度压榨 GB10 `sm_121a` 内存与算力**：继续围绕单机 128 GB 统一内存的 LPDDR5x 带宽墙、24 MiB L2 复用与 48 SM 调度做针对性内核微调；
2. **多模型与长上下文 Agent 体验**：面向 DGX Spark 生态持续适配新架构（Hybrid Linear/Sparse Attention、MoE、多模态）并保持全链路自动化回归门禁；
3. **坚持实证主义**：每一项优化都以真机 CUPTI 剖面、原生单测、1M Needle、Tool-Eval-Bench 与配对推理门禁说话，实测无效或掉分绝不合入默认路径。

---

## 许可协议

本项目采用 **MIT License**（见 [LICENSE](LICENSE)），并遵守所参考开源项目的版权与许可条款（见 [NOTICE](NOTICE) 与 [`docs/upstream/`](docs/upstream/NIBBLER_README.md)）。
