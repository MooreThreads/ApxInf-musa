# Qwen3-VL-8B BF16 Decode 性能优化方案

## 1. 背景

本方案针对 M1000 上的 Qwen3-VL-8B BF16 推理，重点优化单卡、单请求、单 token Decode 性能。

统一测试条件：

- GPU：M1000 64 GiB
- MUSA：5.3.0-M1000
- Kernel 模式：Compute Only
- 输入：128 tokens
- 输出：16 tokens
- 并发：1
- 解码：Greedy
- Prefill：不计入 Decode 耗时
- 指标：每个 Decode token 的平均耗时

参考 SGLang 环境为 `0.5.18+20261130.torch2.11`，SGLang Kernel 为 `0.4.6.post1+20261130.torch2.11`。同一 M1000 上的 SGLang BF16 Decode 基线为 **175.2 ms/token**。

## 2. 性能演进

| 阶段 | Decode 延迟 | 相对初始 APXInf |
|---|---:|---:|
| 初始 APXInf BF16 | 约 253.5 ms/token | — |
| MUSA Graph Decode | 约 239.5 ms/token | 降低约 5.5% |
| 增加 gate/up NT | 约 206.9 ms/token | 降低约 18.3% |
| 增加 QKV NT 合并 | 约 196.2 ms/token | 降低约 22.6% |
| 增加输出投影 NT | 约 190.0 ms/token | 降低约 25.1% |
| 增加 lm_head NT | 约 184.5 ms/token | 降低约 27.2% |
| 实验性单 warp attention | 约 183.8 ms/token | 降低约 27.5% |
| **SGLang BF16 基线** | **约 175.2 ms/token** | **比最终 APXInf 快约 4.9%** |

最终全开 APXInf 约为 **183.8 ms/token**，与 SGLang 的绝对差距约 **8.6 ms/token**，APXInf 达到 SGLang 性能的约 **95.3%**。

## 3. 优化项说明

### 3.1 MUSA Graph Decode

固定 Decode 阶段的执行结构：batch size 固定为 1、query token 固定为 1，预分配 Decode workspace，并在设备端动态更新 token、RoPE 位置和 KV 写入位置。通过 MUSA Graph replay 重复执行，避免每个 token 重新建立相同的算子执行结构。

Graph 与 eager 路径的生成结果逐 token 一致。实测从约 253.5 降到 239.5 ms/token，提升约 5.5%。

### 3.2 down_proj NT layout

原始 down projection 使用 `[K,N]` 权重和普通 GEMM。NT 路径保留 checkpoint 的 `[N,K]` 行布局，单 token 使用 `X × W^T` 的 muDNN NT GEMV，避免每步转置。实测约节省 14 ms/token。

### 3.3 gate/up NT layout

gate 和 up projection 改为 NT layout，并支持合并权重 `[24576,4096]`。收益主要来自单 token 下使用 NT GEMV，避免原始 `[K,N]` 路径的低效矩阵乘。实测约节省 32.6 ms/token；gate/up 合并本身额外收益约 1–2 ms/token。

### 3.4 QKV 合并 NT projection

原始路径分别计算 Q、K、V。优化后合并为一次 `[Q;K;V]` 投影，Qwen3-VL-8B 的合并输出为 `[6144,4096]`，再以零拷贝视图拆分为 Q、K、V。实测约节省 9.6 ms/token。Q、K、V 最大相对 L2 误差分别约为 0.00034、0.00040、0.00056，16 个 greedy 输出 token 一致。

### 3.5 attention 输出投影 NT

`o_proj` 改为 NT layout 和单 token NT GEMV。实测约节省 6.1 ms/token。

### 3.6 lm_head NT

词表输出投影保留 `[vocab, hidden]` 布局，Decode 使用 NT GEMV。实测约节省 5.5 ms/token。

### 3.7 单 warp attention

针对 head dimension 为 128 的场景，每个 query head 使用一个 warp，减少跨 warp 共享内存同步，同时保留在线 softmax。该路径已通过动态 KV 位置和尾部屏蔽测试，实测仅节省约 0.6 ms/token，目前建议作为实验性开关，不默认启用。

## 4. 优化开关

典型配置：

```bash
export APXINF_QWEN3VL_GRAPH_DOWN_NT=1
export APXINF_QWEN3VL_GRAPH_GATE_UP=merged
export APXINF_QWEN3VL_GRAPH_QKV=merged
export APXINF_QWEN3VL_GRAPH_O_NT=1
export APXINF_QWEN3VL_GRAPH_HEAD_NT=1
```

实验性 attention 路径：

```bash
export APXINF_QWEN3VL_GRAPH_WARP_ATTN=1
```

NT 路径只针对 BF16、单 token Graph Decode；Prefill、eager Decode 和默认路径保持兼容。

## 5. 显存代价

NT 优化需要额外保留部分 checkpoint layout 权重，原始布局仍需供 Prefill 和 eager 路径使用。理论额外权重 payload 约为：

| 模块 | 额外权重 |
|---|---:|
| down_proj NT | 约 3.375 GiB |
| gate/up NT | 约 6.75 GiB |
| QKV NT | 约 1.69 GiB |
| attention 输出投影 NT | 约 1.13 GiB |
| lm_head NT | 约 1.16 GiB |
| **合计** | **约 14.1 GiB** |

以上是权重 payload 计算值，不等于实际峰值显存；实际峰值还受 allocator、Graph workspace 和 KV cache 影响。

## 6. 正确性验证

- Graph 与 eager 逐 token 生成结果一致。
- 16 个 greedy 输出 token 一致。
- QKV 合并前后数值误差处于 BF16 合理范围。
- 36 层真实 checkpoint down projection 数值对照通过。
- gate/up NT 数值对照通过。
- 动态 KV 位置 replay 及 KV cache 尾部屏蔽测试通过。
- 默认 eager 和 Prefill 路径保持不变。
- `apxinf-model`：280 passed，0 failed。
- `apxinf-musa`：86 passed，0 failed。

## 7. 当前结论

当前优化将 APXInf BF16 Decode 从约 253.5 ms/token 降低到约 183.8 ms/token，整体降低约 27.5%。与 SGLang BF16 的差距从约 78.3 ms/token 缩小到约 8.6 ms/token，剩余差距约 4.9%。

剩余差距可能来自 attention/KV 写入、Graph replay 前后的输入更新与同步、MUSA runtime 调度、norm/RoPE/elementwise 等非矩阵乘算子，以及两套端到端计时边界差异。下一步应使用统一 MUSA device trace 逐 kernel 对齐，而不是继续按差额推测。

## 8. 优化汇总表

> 单项收益来自不同阶段的 A/B 测试，不能简单相加；最终结果以完整配置的端到端实测值为准。比例按对应优化前后实测 Decode 延迟计算。

| 优化/基线 | 作用 | 前后延迟 | 单模块实测节省 | 单模块提升比例 | 状态 |
|---|---|---:|---:|---:|---|
| MUSA Graph Decode | 固定 batch=1，动态更新 token、位置和 KV，减少 kernel launch | 253.5 → 239.5 ms/token | 约 14.0 ms | **约 5.5%** | 已提交 `aaed1cf` |
| down_proj NT layout | 单 token 使用 `[N,K]` 权重和 muDNN NT GEMV | 约 253.5 → 239.5 ms/token | 约 14.0 ms | **约 5.5%** | 已验证 |
| gate/up NT layout | gate/up 使用 NT GEMV，支持合并布局 | 239.5 → 206.9 ms/token | 约 32.6 ms | **约 13.6%** | 已验证 |
| gate/up 合并 | 将 gate 和 up 合并为一次投影 | 约 206.9 → 205.4 ms/token | 约 1–2 ms | **约 0.7%** | 已验证 |
| QKV 合并 NT | Q、K、V 从三次投影合并为一次 `[Q;K;V]` 投影 | 205.8 → 196.2 ms/token | 约 9.6 ms | **约 4.7%** | 已验证 |
| attention 输出投影 NT | `o_proj` 使用 NT 单 token GEMV | 196.1 → 190.0 ms/token | 约 6.1 ms | **约 3.1%** | 已验证 |
| lm_head NT | 词表投影使用 NT GEMV | 190.0 → 184.5 ms/token | 约 5.5 ms | **约 2.9%** | 已验证 |
| 单 warp attention | 128 维 head 使用单 warp，减少跨 warp 同步 | 184.5 → 183.8 ms/token | 约 0.6 ms | **约 0.35%** | 实验性 |
| **APXInf 全开配置** | Graph、NT projections、QKV 合并及实验性 attention | **253.5 → 183.8 ms/token** | **约 69.7 ms** | **约 27.5%** | 已验证 |
| **SGLang BF16 基线** | 同一 M1000、128→16、单请求 Decode 参考 | **175.2 ms/token** | — | **比 APXInf 全开快约 4.9%** | 参考基线 |

## 9. 提交信息

- Graph 基础支持：`aaed1cf`
- 完整 Decode 优化：`bbeed56`
- 当前文档随本分支提交。
