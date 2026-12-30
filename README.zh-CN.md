# Hyperpan

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

> **面向 NVIDIA DGX Spark（GB10 `sm_121a`，128 GB 统一内存，ARMv9，CUDA 13.0）的独立演进 C++/CUDA 大模型推理引擎**

**Hyperpan** 最初基于 [`HelgeMagnusKeck/Nibbler`](https://github.com/HelgeMagnusKeck/Nibbler)（`v0.4.15`，commit `dec2b58`，MIT License；并在 **`v0.3.1`** 选择性合入 `v0.4.16` 的 Qwen4 动态热词表草稿提速与可选压缩开关）独立分叉起步，并吸收了 [`Aldrise/aldrise-qwen4-spark`](https://github.com/Aldrise/aldrise-qwen4-spark)（`v8.3.2`，Apache-2.0 License）的部分 GB10 优化思路；在 **`v0.2.0–v0.3.0`** 中，Hyperpan 进一步收编 **Meta `Muse-Glimmer-1.5-30B`**（NVFP4 + DFlash-2 + 原生 50 层多模态图像视觉），新增独立引擎二进制 `hyperpan-glimmer`，并在合规保留 Apache-2.0 署名声明下吸收了 [`MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark`](https://github.com/MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark) 与 [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) 的 GB10 核心算子（详见 [CHANGELOG.md](CHANGELOG.md)）。现已完全脱离上游独立维护，**聚焦单机 NVIDIA DGX Spark 的极致性能优化与多架构演进**。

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

## Muse-Glimmer-1.5-30B 多模态独立引擎（`v0.3.0` — `hyperpan-glimmer` + 原生视觉）

`v0.2.0–v0.3.0` 提供面向 **Meta `Muse-Glimmer-1.5-30B-NVFP4` + `W4A16_NVFP4` DFlash-2 + 50 层 `muse_glimmer_vision` 原生视觉塔** 的独立 C++23/CUDA 引擎（[`src/glimmer/`](src/glimmer/README.md) → `hyperpan-glimmer`，默认 `:8888`），集成 **84 个零溢出 `sm_121a` CUDA 核**（69 文本 + 15 视觉）、BF16 `HMMA` 双向视觉 FlashAttention-2（`1280×800` 截屏编码 `432 ms`，4K 满额图 `1.92 s`）、Pillow 精确 Lanczos-3（`RMSE = 0.0`）、SHA-256 防串图多模态前缀缓存（单请求最高 50 图 / `65,536` 视觉 token，原生支持 Anthropic `tool_result` 嵌图）、CUDA VMM `--kv-on-demand` 与无损宽窗口 Copy Draft。

| 同机实测指标（单机 DGX Spark GB10） | 本机 `TensorFold`（MiaAI 补丁） | **Hyperpan `hyperpan-glimmer`（`v0.3.0`）** | Hyperpan `Qwen4-35B-A3B`（`v0.1.0` MoE） |
|---|---:|---:|---:|
| **SparkDash 散文 C=1 / C=2 / C=3 / C=4** (`tok/s`) | 45.3 / 98.1 / 125.4 / 151.4 | **50.6 / 102.4 / 134.0 / 164.5**（对本机 TF `13/13` 全胜；71/71 文本 SASS 逐字节一致） | c1 `212` / c4 `374` / c8 `519` |
| **冷 Prefill 4K / 64K / 128K / 256K** (`tok/s`) | 5,118 / 3,309 / 2,462 / 1,710 | **5,260 / 3,471 / 2,586 / 1,797**（全档快 `+3%–5%`） | 9,424 / 9,190 / 8,813 |
| **文件编辑 / 改名 / Patch / 精确重试** (`tok/s`) | 132 / 132 / 133 / 98 | **667 / 582 / 507 / 795**（**`3.82×–8.10×`**，逐字无损） | 重试 `5.8×–6.2×` |
| **原生视觉编码（`240` / `1,260` / `4,096` tok）** | — | **`93 ms` / `432 ms` / `1,916 ms`**（BF16 HMMA FA2 + 融合 GEMM 提速 **`7.19×–15.42×`**；Lanczos `RMSE=0`） | 原生 Qwen4 ViT |
| **多模态缓存追问 / 50 图并发压测** | — | **`110.6 ms` TTFT（0 重编码）· 50 图（`64.8K` 视觉 tok）PASS**（0 串图、`VmSwap=0`） | 原生前缀缓存 |
| **12×5 多 Agent 墙钟 / p50 TTFT** | `171.1 s` / `26.16 s` | **`118.9 s` / `10.01 s`**（墙钟 `-30.5%`） | `39.4 s` / `2.11 s` |
| **1M×8 启动空闲内存 / `VmSwap`** | `57.9 GiB` | **`77.5 GiB`（视觉开）/ `78.9 GiB`（`--no-vision`）· `0 kB` swap** | `51.1 GiB` / `0 kB` |
| **L1 工具调用（TEB 88 题）& `1M` Needle** | — | **`157/176`（89/100）· `6/6` 精确命中（含 `3/3` 1.01M）** | `157/176`（89/100）· `10/10` |
| **全量 L2 AIME 24–26（90×4，`high` 档）** | — | **`98.34%`**（`354/360`；AIME 2025 **`100.0%`**） | `92.50%`（`333/360`） |
| **全量 L2 GPQA Diamond（198×2，`high` 档）** | — | **`89.39%`**（`354/396`；seed 0 `90.40%`） | `83.59%`（`331/396`） |
| **全量 L2 LiveCodeBench v6（160×2，`high` 档）** | — | **`89.69%`**（`287/320`；Hard **`81.51%`**） | `66.25%`（`212/320`） |
| **全量 L2 SciCode（65×1 / 288 子步，`high` 档）** | — | **整题 `9.23%` / 子步 `39.24%`**（`0` 截断） | `6.15%` / `32.29%`（Base） |

完整编译、运行、多模态 API 与门禁复现命令详见 [`src/glimmer/README.md`](src/glimmer/README.md) 与 [`src/glimmer/vision/README.md`](src/glimmer/vision/README.md)。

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

## Qwen4 草稿词表与精度开关（`v0.3.1`）

`v0.3.1` 默认开启全 248K 按语种脚本动态热词表与 2-bit 草稿初筛（根据槽位最近 64 个 token 动态选组，主模型验证 100% 无损：Prose 解码 **+2.1%～+3.7%**、Code **0.0%～+1.4%**，贪心 **4/4** 与 Decode **78/78** 哈希与 `v0.3.0` 逐位一致）。以下两项压缩开关相互独立，默认关闭，开启后可能改变生成文本：

| 开关 | 行为与 Spark 实测效果（`Swift-Qwen4-35B-A3B`） |
| --- | --- |
| `--ngram-bits 8` *（默认）* | 保留原始 FP8 PLE 表（19.07 GiB；启动可用 `52.96 GiB`，TEB `157/176`，Needle `10/10`，Paired110 `90/110`）。 |
| `--ngram-bits 5` 或 `--ngram-bits 4` | 加载时将常驻表压缩到 12.52 或 10.73 GiB（**净省 +6.69 / +8.43 GiB 内存**；Needle `10/10`，TEB `151/176` / `155/176`，Paired110 `91/110` / `89/110`），可配合 `--tables-gpu`，不能与 `--ngram-ssd` 同时启用。 |
| `--head3` | 3-bit 输出头初筛 + 精确复算 Top-256（**省 79.46 MB**，Prose c1/c4 `+4.5%–4.6%` / Code `+2.0%–2.1%`，TEB `157/176` 逐题全平，Needle `10/10`，Paired110 `91/110`）。`--no-head3` 恢复默认 NVFP4 C=128。 |

命令行开关优先于环境变量 `HYPERPAN_NGRAM_BITS` 和 `HYPERPAN_HEAD3`。缓存兼容性和验证方法见[精度说明](docs/qwen4-precision.md)。

## 后续规划

- **持续深挖单机 DGX Spark（GB10 `sm_121a`）**：围绕统一内存 LPDDR5x 带宽墙、24 MiB L2 复用、1M+ 混合稀疏/线性注意力与高接受率投机解码推进下一阶段内核重构；
- **独立模块化演进**：随着项目逐步超越初始分叉底座，持续将 Spark 专属内核、新模型适配与自动化真机基准/质量门禁独立沉淀，走出清晰可控的独立架构路线。

---

## 许可协议

本项目采用 **MIT License**（见 [LICENSE](LICENSE)），并完整保留所分叉底座与第三方开源项目的版权及许可声明（见 [NOTICE](NOTICE) 与 [`third_party/README.md`](third_party/README.md)）。
