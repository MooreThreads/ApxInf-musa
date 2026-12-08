# GR00T N1.7 MUSA 性能实验

按**机器型号 → 运行日期**归档；报告与索引由 `scripts/perf/perf.py` 自动生成。流程约束见 [`../../../skills/musa-perf-report/SKILL.md`](../../../skills/musa-perf-report/SKILL.md)，所有 results 目录见 [`RESULTS_INDEX.md`](RESULTS_INDEX.md)。

## 机器

| 目录 | 机器 | 架构 | 可用精度 |
|---|---|---|---|
| `E300_64` | M1000（MTT E300，64 GB 统一内存） | `mp_22` | bf16 |
| `S5000_80` | 8× MTT S5000（80 GB/卡） | `mp_31` | bf16 / fp8 |

`MACHINE` 由 `mthreads-gmi` 自动判断；M1000 只有 BF16 通路，S5000 另有 FP8 通路。

## 矩阵

无层轴；打分调用是整个 model core。矩阵为**精度 × 执行 × 重复**：

```text
E300_64:  bf16_eager  bf16_graph                       ×  REPLICATES=3  →  6 格
S5000_80: bf16_eager  bf16_graph  fp8_eager  fp8_graph  ×  REPLICATES=3  →  12 格
```

- 结果命名：`results/<DATE>[-<label>]/bench_<precision>_<execution>_r<N>.json`。
- `graph` 即 `require-graph`；fp8 配置需要 `--calibration`。
- 无 tactics 轴；bf16 仍可能受 PI0.5 tactics 库影响。

## 运行

```bash
# 完整 CI
scripts/perf/ci.sh --model gr00t --device musa:0

# 只跑矩阵（主轮结束自动 report）
MACHINE=S5000_80 DEVICE=musa:0 DATE=2026-12-09 \
  scripts/perf/gr00t-perf/scripts/run_matrix.sh

# 子集 / 只看命令
MACHINE=S5000_80 DEVICE=musa:0 REPLICATES=1 ... run_matrix.sh fp8_graph
DRY_RUN=1 MACHINE=S5000_80 DEVICE=musa:0 ... run_matrix.sh
```

- 严格串行；已有 JSON 默认跳过；`FORCE=1` 才重跑。
- 采样默认 `WARMUP=10`、`ITERATIONS=100`、`REPLICATES=3`。
- `KEEP_LOGS=1` 保留每格日志到 `devlocal/performance/gr00t-perf/logs/`。

## 判据

单元门：

- `parity.passed == true`
- `parity.noise_exact_match == true`
- `repeat_normalized_max_abs == 0`
- `requested_execution == require-graph` 时实际执行为 `musa-graph`

时延门：

- 仅 `mp_31`（S5000_80）：`fp8 / require-graph` 三轮 p50 中位 ≤ `1000/60 = 16.6667 ms`（60 Hz）。
- `mp_22`（M1000）无 FP8 通路，60 Hz 门标为不适用；主指标为 `bf16 / require-graph` 三轮中位。

## 资产

| 资产 | 路径 |
|---|---|
| checkpoint | `devlocal/hf_download/groot/libero_10` |
| backbone | `<checkpoint>/assets/cosmos` |
| fixture | `devlocal/performance/gr00t-perf/fixtures/libero-two-view-orin145` |
| FP8 calibration | `devlocal/performance/gr00t-perf/calibration/gr00t-n1.7-libero10-mp31-fp8.json`（S5000） |
| Orin gold | `devlocal/torch-eager-ref/gr00t-ref/orin/{debug,inputs}.npz` |
| bench 二进制 | `target/release/examples/gr00t_bench_musa` |

## 备注

- BF16 若 tactics 形状覆盖不足会回退 muBLAS，p50 约 46–65 ms，不是代码回归；报告会记录 `kernel_build_id` 与 tactics 条数。
- `fp8/eager` 偶发单轮离群（如 r3 19.8 ms）；报告逐轮列出，不自动剔除，gate 只看 `fp8/require-graph` 中位。
- 整机负载会抬高 p50；必须使用空闲卡串行测量。
