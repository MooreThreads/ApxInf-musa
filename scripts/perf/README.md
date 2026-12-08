# MUSA 性能测试与报告

PI0.5 / GR00T N1.7 在 MUSA 上的性能证据与报告根目录。每个模型一个子目录，按**机器型号 → 运行日期**归档；报告与索引全部由脚本生成。

## 目录

```text
scripts/perf/
├── perf.py                  # meta / brief / report / index / check / regress
├── ci.sh                    # run → report → index → check → regress
├── REPORT_TEMPLATE.md       # 报告结构契约（3 个 H2）
├── README.md                # 本文件
├── pi05-perf/
│   ├── README.md
│   └── scripts/run_matrix.sh
└── gr00t-perf/
    ├── README.md
    ├── calibration/
    ├── fixtures/libero-two-view-orin145/
    └── scripts/run_matrix.sh
```

harness 本身入库；结果与报告默认写到 `devlocal/performance/`
（脚本中的 `<MODEL>-perf/<MACHINE>/results/<DATE>/` 与 `<MACHINE>/<DATE>.md`），
可用 `APXINF_PERF_ROOT` 覆盖（CI/runner 用 `/srv/apxinf-ci/perf`）。
资产根默认 `devlocal`，可用 `APXINF_PERF_ASSETS` 覆盖。


## 快速开始

```bash
# 完整 CI：跑矩阵 → 主轮报告 → 索引 → 校验
scripts/perf/ci.sh --model pi05 --device musa:0
scripts/perf/ci.sh --model gr00t --device musa:0

# 只对已有 results 重生成报告/索引并校验
scripts/perf/ci.sh --no-run --model pi05 --date 2026-12-09
```

## 报告契约

每份报告固定 3 个 H2，由 `perf.py report` 从 `meta.json + bench_*.json` 渲染：

1. `## 1. 结论`：主指标、门限、基线对比、异常与适用范围，全部可计算。
2. `## 2. 结果`：运行元数据、p50 矩阵/逐格明细、统计、壳层开销/聚合、收益、基线对比。
3. `## 3. 复现`：结果路径、运行/生成/校验命令、资产 sha256、软件栈。

报告只为主轮（`LABEL` 为空）生成；label 轮只进 `RESULTS_INDEX.md`。手改报告会被 `check` 的重渲染 diff 拒绝。

## meta.json

每个 results 目录一份，schema `apxinf.perf.meta.v1`。runner 在开跑时写入，逐格更新，结束时 finalize：

- `git`：40 位 HEAD、分支、dirty、porcelain 列表。
- `build.artifacts`：wheel / 安装 `.so` / GR00T 二进制的 sha256。
- `kernel_build_id`、`tactics`（条数、sha256）、`calibration`（sha256）。
- `software`：driver、mthreads-gmi、mcc、MUSA、muBLAS(Lt)。
- `device` / `device_state`：卡位与 preflight 前/后状态。
- `sampling` / `matrix.expected_cells` / `cells.runs`：矩阵与逐格成败、gate。
- `gate`：总体门限与 GR00T 60 Hz 判定。
- `baseline`：自动选择的上一主轮及同设备/同采样/同 build 标记。

缺失字段由 `perf.py check` 报错；报告不写任何 `未记录` 之外的猜测值。

## CI 契约

`ci.sh` 按模型串行执行 `run_matrix.sh → perf.py report → perf.py index → perf.py check`，
`--regress-mode warn|fail` 时再执行 `perf.py regress`，任一步失败立即退出。
退出码：`0` 通过；`1` 门限/校验/回归失败；`2` 用法或前置缺失；`3` 目标卡忙。

- `--check-since <date>`：只校验该日期及之后的 results。CI checkout 会删除仓库内 `target/`，
  历史结果的工件路径可能已不存在；每日设备 CI 用 `--check-since <today>`。
- `--regress-mode`：`off`（默认）、`warn`、`fail`；阈值由 `perf.py regress --warn-pct/--fail-pct`
  控制（默认 3% / 5%），只在基线 `same_condition` 时判定。
- 环境变量：`APXINF_PERF_ROOT`（输出根）、`APXINF_PERF_ASSETS`（资产根）、`PYTHON`（解释器）、
  `ARTIFACT_WHEEL`/`ARTIFACT_SO`/`ARTIFACT_BIN`（runner 显式记录的构建产物）。

## 命名

- results：`results/<YYYY-MM-DD>[-<label>]/`；label 用小写 kebab-case（`card-swap`、`ab-<topic>`、`contended-<hhmm>`）。
- PI0.5：`bench_<layer>_<variant>_<execution>[_tactics].json`。
- GR00T：`bench_<precision>_<execution>_r<N>.json`。
- 报告：`<MACHINE>/<DATE>.md`，与主轮 results 目录一一对应。

## 历史

旧格式（8 节报告、旧 results、`new_report.py` / `check_report.py` / `summarize.py`）已整体归档到 `/workspace/tmp/perf-archive-2026-12-02/`，本目录只保留新格式。
