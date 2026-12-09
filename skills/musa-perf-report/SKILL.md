---
name: musa-perf-report
description: 运行 PI0.5 / GR00T N1.7 MUSA 性能矩阵并生成/校验自动报告。Use when running run_matrix.sh, generating or checking a performance report, regenerating RESULTS_INDEX.md, or wiring the perf CI chain. 触发词：性能报告、p50、60 Hz、基准矩阵、meta.json、results 索引、CI。
---

# MUSA 性能报告

报告是 `meta.json + bench_*.json` 的纯函数，由 `scripts/perf.py` 生成。agent 只负责运行与排障，不再手写报告。

## 一键流程

```bash
# 跑矩阵 → 生成主轮报告 → 更新索引 → 校验；退出码即 CI 结果
scripts/perf/ci.sh --model pi05 --device musa:0
scripts/perf/ci.sh --model gr00t --device musa:0

# 已有 results，只重生成/校验
scripts/perf/ci.sh --no-run --model pi05 --date 2026-12-09
```

`--model all` 串行跑两个模型；`--configs`、`--layers`、`--date`、`--label`、`--force` 透传给 runner。label 轮（A/B、card-swap、contended）只进索引，不生成报告。

## 直接命令

```bash
# 只跑矩阵：主轮结束自动 report；LABEL 轮不生成报告
MACHINE=S5000_80 DEVICE=musa:0 DATE=2026-12-09 \
  scripts/perf/pi05-perf/scripts/run_matrix.sh

# 手工重生成报告 / 索引 / 校验（通常由 ci.sh 调用）
python3 scripts/perf/perf.py report --results-dir <dir> --baseline auto
python3 scripts/perf/perf.py index --model pi05
python3 scripts/perf/perf.py check --model pi05
```

## 模型差异

| 项目 | PI0.5 | GR00T N1.7 |
|---|---|---|
| 矩阵轴 | 层 l0/l1/l2 × 配置 | 精度 × 执行 × 3 轮重复 |
| 主指标 | 各配置 L0 p50；壳层 L1−L0 / L2−L1 | mp_31：fp8/require-graph 三轮中位；mp_22：bf16/require-graph 三轮中位 |
| 门限 | cosine ≥ 0.999；无 fallback；graph 实际为 graph | parity / noise / repeat；60 Hz ≤ 16.6667 ms（仅 mp_31；mp_22 标不适用） |
| 机器 | E300_64 / S5000_80 | E300_64（BF16）/ S5000_80 |

## 规则

- 严格串行；同一张卡禁止并行。跑前 `perf.py preflight --device musa:N` 必须通过（利用率 0%、显存不超过该机器的空闲上限：E300_64 8192 MiB，其余默认 1024 MiB；`APXINF_IDLE_MEM_MAX_MIB` 可覆盖）。
- JSON 是唯一原始证据；报告、索引、meta 均由脚本生成，禁止手改。
- `meta.json` 记录 commit/dirty、构建 sha256、kernel build id、tactics、calibration、驱动、卡位、时间窗、逐格状态；缺字段由 `check` 报错。
- 基线自动取同一 model+machine 的上一主轮，并持久化到 `meta.baseline`；首次运行写“首轮，无基线”。
- 旧格式历史（8 节报告、旧 results、旧脚本）已归档到 `/workspace/tmp/perf-archive-2026-12-02/`。

## 停止条件

- `preflight` 返回 3（忙卡）；`ALLOW_BUSY=1` 只用于调试，不用于正式测量。
- checkpoint / gold / fixture / tactics / calibration / bench 二进制缺失。
- 任一单元 FAIL/OOM，或 `check` 返回非零。
- 报告/索引与重渲染不一致（有人手改，或 JSON 已变化）。

## 不要

- 不要手改报告或索引；不要绕过 `check`。
- 不要为 label 轮强行生成报告。
- 不要跨 build id / 卡位 / dirty 工作树直接声称回归。
- 不要把某次实验的 p50 写成通用阈值。
