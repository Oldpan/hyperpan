# Hyperpan

> **面向 NVIDIA DGX Spark（GB10 `sm_121a`）的独立极致优化本地大模型推理引擎**  
> **An independent C++/CUDA LLM inference engine dedicated first to extreme single-node optimization on NVIDIA DGX Spark (GB10 `sm_121a`, 128 GB unified memory, ARMv9, CUDA 13.0).**

**Hyperpan** 是一个完全独立维护的开源推理引擎仓库，不依赖上游 fork 同步。项目当前的核心目标非常聚焦：**先针对单机 NVIDIA DGX Spark（GB10 `sm_121a`）进行单独的极致性能优化**——在不牺牲原生校准权重兼容性与真实推理/代码/长文质量的前提下，持续压榨 GB10 48 SM 算力、273 GB/s 统一内存带宽、24 MiB L2 缓存与百万上下文（1M）处理极限。

---

## 设计原则与参考来源

### 工程原则
1. **硬件专精（Spark-First）**：针对单机 GB10 `sm_121a` + 128 GB 统一 LPDDR5x + 20 核 ARMv9 深度定制，所有内核、显存布局与调度参数均围绕真实硬件瓶颈设计；
2. **无损主线 + 显式开关**：所有默认启用的优化必须保证 **100% 严格无损（逐比特一致）**；轻微有损加速全部做成默认关闭的显式开关，绝不以破坏原生权重或偷降精度换取纸面跑分；
3. **实证门禁驱动**：每一项优化都必须通过原生内核单测、CUPTI 真机剖面、1M Needle、Tool-Eval-Bench Hardmode 与 110 题配对推理门禁，实测掉分或无收益的方案一律淘汰。

### 参考仓库与开源致谢
Hyperpan 的底层框架与部分算子优化思路参考并吸收了此前两个优秀开源仓库的工程实践（完整版权与许可声明见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)）：
- **[`HelgeMagnusKeck/Nibbler`](https://github.com/HelgeMagnusKeck/Nibbler)**（MIT License）：参考其 C++/CUDA 引擎架构、CUDA VMM 按需弹性 KV 池、DFlash 2 投机解码、多路宽验证、跨请求精确查找语料、多 Agent 联合调度与完整内核单测体系；
- **[`Aldrise/aldrise-qwen4-spark`](https://github.com/Aldrise/aldrise-qwen4-spark)**（Apache-2.0 License）：参考其面向 GB10 `sm_121a` 的 W17 NVFP4×NVFP4 Prefill GEMM、FP8 E4M3 GDN `BA` 门控、1-term `k4x1` 路由 MoE、`POSIX_FADV_DONTNEED` 权重页缓存释放、ARMv9 NEON 并行记忆化 BPE 以及默认关闭的 Anchor-Exact `--batch-ecap` 专家预算思路。

---

## 核心技术特性

### 1. 默认启用 · 100% 严格无损优化
- **CUDA VMM 弹性 KV 池（`--kv-on-demand`）**：以 8 MiB 粒度按需映射物理页，单机 128 GB Spark 上空载多留 **~27–32 GiB** 可用宿主机内存，支撑 1M 上下文零 Swap 运行。
- **深上下文 QSA 1,024-row 大瓦片 + 自适应 12-bit 紧凑 Bound**：256K–1M 深度下复用已收集 Key16 页并以 12-bit 紧凑区间打包边界分数，辅以精确 FP32 边界重算与原位溢出回退（2.55 亿位置 GPU 回放 **0 误差**），1M 下 `bound2 + pick` 单瓦片提速 **28.4%**，1M 端到端冷 Prefill 提速 **+8.8%**。
- **4 通道向量化 MoE 归约（`combine4_kernel`）**：将 `SharedDnT` 与路由输出归约解耦（40 寄存器、0 栈、严格按 rank 顺序 FP32 FMA + 单次 BF16 舍入，33.55 MB 逐字节一致），12K–381K 冷 Prefill 全档再提 **+2.4%～+3.3%**。
- **系统级与多 Agent 加速**：`POSIX_FADV_DONTNEED` 释放权重页缓存、ARMv9 NEON 并行记忆化 BPE + 热前缀缓存、9-row 紧凑 PLE 快照、`Batch::joint_room` 聚合 KV 防护、以及 64 MiB `--copy-corpus` 跨请求精确查找（重复编辑/重试提速 **5.8–6.2×**，支持 `cache_salt` 隔离）。
- **零开销编译期开关隔离**：默认关闭的实验核函数统一采用 `if constexpr` 模板隔离，确保默认路径 `STACK=0`、无局部内存溢出。

### 2. 显式开关 · 轻量 Prefill 加速（默认关闭）
- `--prompt-fp4`（`--prompt-fp4-dense` W17 NVFP4×NVFP4 GEMM + `--prompt-fp4-moe` 减半 SMEM 1-term `k4x1` 路由 MoE）
- `--prompt-gdn-ba-fp8`（FP8 E4M3 64 行 GDN 门控）
- `--prompt-fp4-bf16`（单遍 BF16 GDN QKVZ + `wy_norm`/`qsa` 融合直出 W17 打包 + 全 78 处 live producer 精确 BF16 `cY`）
- **短输入自动无损保护**：默认 `--prompt-k8-min 4096`，所有 `< 4,096 tokens` 的对话与常规推理题自动走严格无损 NVFP4 路径（逐比特一致）；仅 `≥ 4K` 长上下文启用轻量加速。
- **独立吞吐实验开关（默认关闭）**：`--batch-ecap N`（Anchor-Exact 专家预算，自动保护首尾 4 层、单路与强制思考行；经 88 场景 TEB 门禁发现多路工具场景存在掉分风险，故保持默认关闭）。

---

## DGX Spark 实测基准（`Swift-Qwen4-35B-A3B`）

测试平台：单机 NVIDIA DGX Spark（GB10 `sm_121a`，48 SM，119.69 GiB LPDDR5x，20 核 ARMv9，CUDA 13.0，R580）；权重：`Swift-Qwen4-35B-A3B`（77/77 校准 GPTQ `dense_w4`，0 RTN）。

| 指标 | 优化前基线 | **Hyperpan 推荐全能档** | 提升 |
|---|---:|---:|---|
| **冷 Prefill 12K / 48K** (`tok/s`) | 7,836 / 7,867 | **9,424 / 9,394** | **+20.3% / +19.4%** |
| **冷 Prefill 113K / 381K** (`tok/s`) | 7,675 / 6,828 | **9,190 / 8,249** | **+19.7% / +20.8%** |
| **超长文 256K / 512K / 768K Needle** (`tok/s`) | 6,880 / 6,325 / 5,817 | **8,813 / 8,028 / 7,438** | **+26.9% ～ +28.1%** |
| **1M 上下文 Needle（中位数 / 50% 深度）** | 5,461 | **6,872 / 6,939** | **+25.8% ～ +27.1%**（**10/10 精确召回**） |
| **单路 c1 / 4 路 c4 / 8 路 c8 生成** (`tok/s`) | 198.8 / 355.1 / 484.9 | **211.9 / 373.9 / 518.9** | **+5.3% ～ +7.0%** |
| **12×5 多 Agent 墙钟 / 精确重试** | 46.97 s / 1× | **37.47 s / 5.77–6.20×** | **墙钟 -20.2%**（91 轮 → 5 轮） |
| **冷启动 / 启动空闲内存** | 14.46 s / 23.47 GiB | **9.99 s / 50.44 GiB** | **启动快 30.9%，多留 +27 GiB**（`VmSwap=0`） |
| **质量门禁** | 4/4 SHA · `76/110` | **66/66 单测 · 4/4 SHA · TEB `157/176` · 110 题 `76/110`** | **零精度回退** |

---

## 编译与快速启动（DGX Spark）

### 环境要求
- NVIDIA DGX Spark（GB10 `sm_121a`，aarch64 Linux）
- CUDA Toolkit `13.0+`（`/usr/local/cuda-13.0`）
- GCC `13+`（C++23）、CMake `3.28+`、`libcurl4-openssl-dev`

### 编译

```bash
# 编译全部组件与测试（产物位于 build/spark-cu130/bin/hyperpan）
./build.sh spark-cu130

# 仅编译主服务程序
./build.sh spark-cu130 all hyperpan
```

### 运行（DGX Spark 推荐全能档）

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

> 如需**全长度 100% 严格逐比特无损模式**，移除 `--prompt-fp4 --prompt-gdn-ba-fp8 --prompt-fp4-bf16` 即可，其余全部无损内核与弹性显存加速均照常生效。  
> 配套脚本与 Swift 权重转换工具见 [`tools/swift/`](tools/swift/README.md) 与 [`tools/swift/serve_hyperpan_swift.sh`](tools/swift/serve_hyperpan_swift.sh)。

---

## 后续规划

- **持续深挖单机 DGX Spark（GB10 `sm_121a`）**：围绕统一内存带宽墙、24 MiB L2 复用、长上下文稀疏/线性混合注意力与投机解码机制推进下一阶段内核探索；
- **严格实证与开放基准**：持续完善自动化真机基准与长思考/多 Agent 回归套件，只合入有硬数据支撑的真实加速。

---

## 许可协议

本项目采用 **MIT License**（见 [LICENSE](LICENSE)），并遵循所有参考及第三方开源代码的版权与许可要求（见 [NOTICE](NOTICE) 与 [`third_party/README.md`](third_party/README.md)）。
