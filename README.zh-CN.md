# Hyperpan

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

> **面向 NVIDIA DGX Spark（GB10 `sm_121a`，128 GB 统一内存，ARMv9，CUDA 13.0）的独立演进 C++/CUDA 大模型推理引擎**

**Hyperpan** 最初基于 [`HelgeMagnusKeck/Nibbler`](https://github.com/HelgeMagnusKeck/Nibbler)（`v0.4.15`，commit `dec2b58`，MIT License）独立分叉起步，并吸收了 [`Aldrise/aldrise-qwen4-spark`](https://github.com/Aldrise/aldrise-qwen4-spark)（`v8.3.2`，Apache-2.0 License）的部分 GB10 优化思路。现已完全脱离上游独立维护，开启专属版本线（从 `v0.1.0` 起步，详见 [CHANGELOG.md](CHANGELOG.md)），**后续将先围绕单机 NVIDIA DGX Spark 进行单独的极致性能优化与架构演进**。

---

## 项目血统与 Hyperpan 独立演进增量

我们透明标注项目来源与边界（完整版权与开源许可见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)）：
- **分叉底座（`Nibbler v0.4.15`，MIT）**：核心 C++23/CUDA 服务与推理框架、CUDA VMM 按需弹性 KV 池、DFlash 2 投机解码、宽验证与跨请求复制语料、多 Agent 调度器及基础算子/测试套件。
- **吸收思路（`aldrise-qwen4-spark v8.3.2`，Apache-2.0）**：W17 NVFP4×NVFP4 Prefill GEMM、FP8 E4M3 GDN `BA` 门控、1-term `k4x1` 路由 MoE、`POSIX_FADV_DONTNEED` 页缓存释放、ARMv9 NEON 并行记忆化 BPE 以及默认关闭的 Anchor-Exact `--batch-ecap` 专家预算思路。

### 相对分叉起点（`v0.4.15`），Hyperpan 的新增与独立演进（~5,500 行 Spark 专属代码）
1. **1M 深上下文 QSA 无损加速（100% 逐比特精确）**：
   - 新增 **1,024-row Key16 复用大瓦片** + **自适应 12-bit 紧凑 Bound 打包**，搭配精确 FP32 边界重算与原位溢出回退（2.55 亿位置 GPU 回放 **0 误差**）。
   - 1M 深度下 `bound2 + pick` 单瓦片耗时下降 **28.4%**（`7.95 ms → 5.69 ms`），端到端 1M 冷 Prefill 提速 **+8.8%**（`6,316 → 6,872–6,939 tok/s`）。
2. **4 通道向量化 MoE 归约核（`combine4_kernel`，100% 逐比特精确）**：
   - 将 `SharedDnT` 与路由输出归约解耦（40 寄存器、0 栈、严格按 rank 顺序 FP32 FMA + 单次 BF16 舍入，33.55 MB **0 字节差异**），推动 12K–381K 冷 Prefill 全档再提 **+2.4%～+3.3%**。
3. **显式轻量混合 Prefill 栈（`--prompt-fp4`、`--prompt-gdn-ba-fp8`、`--prompt-fp4-bf16`，默认关）**：
   - 集成 W17 NVFP4×NVFP4 Prefill GEMM（无损 `K3→W17` GPTQ 重排 + 单遍 BF16 输出）、减半 SMEM 的 `k4x1` 路由 MoE（`-10 KiB/CTA`）、FP8 E4M3 64 行 GDN `BA`、`wy_norm`/`qsa` 融合直出 W17 打包与全 78 处 live producer 精确 BF16 `cY`。
   - 默认 `--prompt-k8-min 4096` 自动保护短输入（`<4K` 走严格无损路径），并附带独立的混合模式磁盘缓存算术指纹隔离。
4. **宿主机内存、稳定性与编译期零开销隔离**：
   - `POSIX_FADV_DONTNEED` 权重/视觉页缓存释放、ARMv9 NEON 并行记忆化 BPE + 热前缀缓存、统一 9-row 紧凑 PLE 快照、`Batch::joint_room` 聚合 KV 防护、VMM 卸载句柄对账与故障注入单测，以及 `if constexpr` 编译期模板隔离（默认路径 `STACK = 0`，60/60 未限流 MoE SASS 指令哈希逐条一致）。
5. **`Swift-Qwen4-35B-A3B` 定制 GPTQ 工具链与严格实证门禁**：
   - 配套融合 GDN 重排与 77 矩阵定制 GPTQ `dense_w4` 校准工作流（[`tools/swift/`](tools/swift/README.md)），以及默认关闭的 CUPTI/路由/QSA 硬件探针（`-DHYPERPAN_ENABLE_PROBES=ON`，关闭时零开销）。
   - 坚持实证门禁：所有默认配置均须通过 66/66 原生单测、10/10 256K–1M Needle、88 场景 TEB Hardmode 与 110 题配对推理门禁（AIME30 + GPQA40 + LCB40）；实测导致推理或工具调用掉分的开关（`--ultra-accept`、`--gdn16`、`--batch-ecap`）严格保持默认关闭。

---

## DGX Spark 实测基准（`Swift-Qwen4-35B-A3B`）

测试平台：单机 NVIDIA DGX Spark（GB10 `sm_121a`，48 SM，119.69 GiB LPDDR5x，20 核 ARMv9，CUDA 13.0，R580）；权重：`Swift-Qwen4-35B-A3B`（77/77 校准 GPTQ `dense_w4`，0 RTN）。

| 指标 | 优化前基线（`0.4.12`） | **Hyperpan `v0.1.0` 推荐全能档** | 提升 |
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
> 配套启动脚本与 Swift 权重重排工具见 [`tools/swift/`](tools/swift/README.md) 与 [`tools/swift/serve_hyperpan_swift.sh`](tools/swift/serve_hyperpan_swift.sh)。

---

## 后续规划

- **持续深挖单机 DGX Spark（GB10 `sm_121a`）**：围绕统一内存 LPDDR5x 带宽墙、24 MiB L2 复用、1M+ 混合稀疏/线性注意力与高接受率投机解码推进下一阶段内核重构；
- **独立模块化演进**：随着项目逐步超越初始分叉底座，持续将 Spark 专属内核、新模型适配与自动化真机基准/质量门禁独立沉淀，走出清晰可控的独立架构路线。

---

## 许可协议

本项目采用 **MIT License**（见 [LICENSE](LICENSE)），并完整保留所分叉底座与第三方开源项目的版权及许可声明（见 [NOTICE](NOTICE) 与 [`third_party/README.md`](third_party/README.md)）。
