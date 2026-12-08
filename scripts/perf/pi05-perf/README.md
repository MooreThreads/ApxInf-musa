# PI0.5 MUSA 性能实验

按**机器型号 → 运行日期**归档；报告与索引由 `scripts/perf/perf.py` 自动生成。流程约束见 [`../../../skills/musa-perf-report/SKILL.md`](../../../skills/musa-perf-report/SKILL.md)，所有 results 目录见 [`RESULTS_INDEX.md`](RESULTS_INDEX.md)。

## 机器

| 目录 | 机器 | 架构 | 可用变体 | tactics 库 |
|---|---|---|---|---|
| `E300_64` | M1000（MTT E300，64 GB 统一内存） | `mp_22` | bf16 / int8_dynamic | `configs/tuning/musa/m1000-mp22` |
| `S5000_80` | 8× MTT S5000（80 GB/卡） | `mp_31` | bf16 / fp8_static | `configs/tuning/musa/mtt-s5000-mp31` |

- M1000 无 FP8 通路；`int8_dynamic` 需要 `APXINF_INT8_EQUALIZATION`。
- S5000 的 `int8_dynamic` 被架构闸拒绝（`s8mma` tile 固定为 `mp_22`）；FP8 使用 `fp8_static`。

## 矩阵

层：`l0` / `l1` / `l2`。默认配置：

```text
E300_64:  bf16_eager  bf16_graph  bf16_graph_tactics
          int8_dynamic_graph  int8_dynamic_graph_tactics
S5000_80: bf16_eager  bf16_graph  bf16_graph_tactics
          fp8_static_eager  fp8_static_graph
```

结果命名：`results/<DATE>[-<label>]/bench_<layer>_<variant>_<execution>[_tactics].json`。
新 label 用小写 kebab-case：`card-swap`、`ab-<topic>`、`contended-<hhmm>`、`probe-<topic>`。

## 运行

```bash
# 完整 CI：跑矩阵 → 主轮报告 → 索引 → 校验
scripts/perf/ci.sh --model pi05 --device musa:0

# 只跑矩阵（主轮结束自动 report）
MACHINE=S5000_80 DEVICE=musa:0 DATE=2026-12-09 \
  scripts/perf/pi05-perf/scripts/run_matrix.sh

# 子集 / 重跑 / 只看命令
MACHINE=S5000_80 DEVICE=musa:0 LAYERS="l0 l1" \
  scripts/perf/pi05-perf/scripts/run_matrix.sh bf16_graph fp8_static_graph
FORCE=1 MACHINE=S5000_80 DEVICE=musa:0 ... run_matrix.sh
DRY_RUN=1 MACHINE=S5000_80 DEVICE=musa:0 ... run_matrix.sh
```

- 严格串行，同一张卡禁止并行；跑前确认 `mthreads-gmi` 目标卡空闲。
- 已有 JSON 默认跳过；`FORCE=1` 才重跑。
- 采样默认 `WARMUP=5`、`SAMPLES=20`；`CKPT` / `TOKENIZER` / `NORM_STATS` / `TACTICS` / `CALIBRATION` 可用环境变量覆盖。
- 主轮（`LABEL` 为空）结束自动生成报告；label 轮只进 `RESULTS_INDEX.md`。

## 判据

- 单元门：`accuracy.scored` 且 cosine ≥ 0.999；`execution.fallback` 为 false；requested graph 的实际执行必须是 `graph`；`layers_ms` 完整。
- 主指标：各配置 L0 p50；壳层开销 L1−L0 / L2−L1。
- PI0.5 无帧率预算，不适用 60 Hz 门。

## 资产

| 资产 | 路径 |
|---|---|
| checkpoint | `devlocal/hf_download/openpi/openpi-assets/checkpoints/pi05_libero_pytorch` |
| Orin gold | `devlocal/torch-eager-ref/pi05-ref/orin`（`apxinf.pi05.torch-eager-gold.v1`） |
| FP8 calibration | `devlocal/mp31-fp8/pi05/calibration.json`（S5000） |
| int8 equalization | `configs/pi05_int8_equalization_q50_g60_d60.json`（E300） |
| tactics | `configs/tuning/musa/<device>-mp<N>/tactics.json` |

## 备注

- `_tactics` 后缀记录命令行是否显式传 `--tactics`，不等于运行时一定加载：库在 loader 默认路径时会自动加载。
- FP8 GEMM 不参与 BF16 tactics 调优；`graph` 与 `graph+tactics` 可能等价。
- tactics 与 kernel build id 绑定；重建 kernel 后必须重新 autotune 并重绑，否则 BF16 会回退 muBLAS。
