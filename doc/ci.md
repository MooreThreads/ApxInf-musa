# CI and the M1000 device runner

This guide is the authority for the repository's GitHub Actions layout, the
nightly M1000 performance gate, and the lab runner that executes it.

## Hosted CI

GitHub-hosted jobs never install the MUSA toolkit and never touch a device.
`apxinf-musa` then builds its inert no-device configuration
(`MUSA_AVAILABLE = false`), which type-checks every MUSA code path but compiles
no kernel.

| Workflow | Triggers | What it holds |
| --- | --- | --- |
| `musa-cpu.yml` | every PR, push to `musa-dev`, dispatch, weekly | repository checks, shell syntax, Python byte-compilation, `cargo check` (workspace, `--features musa`, all targets, hip examples), linking build, CPU tests (`kernel_specializations`, `decision_api_compat`, `unified_llm_input`), Python 3.10/3.12 tests, torch-backed tests |
| `musa-wheel.yml` | PRs touching crates/python/Cargo, push, dispatch | inert MUSA wheel build, payload verification, `cargo build -p apxinf --bins`, wheel artifact |
| `workflow-lint.yml` | `.github/**` and shell changes, push, dispatch | actionlint; shellcheck runs advisory (`continue-on-error`) |
| existing backend/model workflows | their own paths, push, dispatch | cuda-new layering, MLX feature isolation, serving/audio/PI0.5/Qwen-Drive contracts |

Every job has `permissions: contents: read`, a `timeout-minutes`, and a
concurrency group that cancels superseded PR runs.

The inert binding cannot be imported without the MUSA toolkit (`musaSetDevice`
is resolved at import), so the wheel job verifies packaging instead; the
device smoke job checks runtime import once a toolkit is present.

Deliberately **not** in hosted CI:

- `cargo test -p apxinf-musa --lib`, `apxinf-model --features musa --lib
  musa_pi05::` and `device_parity --ignored`: their test binaries link
  `musart`/`mublas`; the self-hosted smoke job runs them.
- `tests/audio_serving/`: it starts a real `apxinf-audio-serve` binary and has
  no skip guard; `audio-serving.yml` builds that binary and owns the tests.
- `tests/test_pi05_openpi_websocket.py`: it imports `openpi_client`, which the
  repository does not install.
- workspace-wide `cargo fmt --check` / `clippy -D warnings`: no configuration
  is checked in and the repository formats touched files only.

Run the shared stages locally:

```bash
bash scripts/ci/musa_small_ci.sh --no-toolkit all
bash scripts/ci/musa_small_ci.sh --with-toolkit rust-tests   # toolkit machine
```

## Nightly device gate

`.github/workflows/musa-device.yml` runs on the lab M1000 through a
self-hosted runner. It is triggered **only** by:

- `schedule`: `0 18 * * *` UTC = 02:00 Asia/Shanghai;
- `workflow_dispatch` (write access required).

It must never gain `pull_request` or `pull_request_target`: the repository is
public, and a self-hosted runner executes workflow code on the lab machine.

Dispatch inputs:

| Input | Values | Default |
| --- | --- | --- |
| `model` | `all`, `pi05`, `gr00t` | `all` |
| `mode` | `full`, `smoke`, `report-only` | `full` |
| `device` | `musa:N` | `musa:0` |
| `label` | free text | empty |
| `allow_busy` | boolean | `false` |
| `regression_mode` | `warn`, `fail`, `off` | `warn` |

`mode=full` builds the wheel and `gr00t_bench_musa`, runs the matrix through
`scripts/perf/ci.sh`, renders reports, checks the accuracy/execution gates and
runs the relative regression gate. `mode=smoke` runs the MUSA host tests,
`device_parity` and one PI0.5 cell. `mode=report-only` re-renders today's
existing results without touching the device.

### Exit codes and a busy card

`scripts/ci/musa_device_ci.sh` and `scripts/perf/ci.sh` share this contract:

| Code | Meaning |
| --- | --- |
| 0 | measured and passed |
| 1 | gate, check or regression failure |
| 2 | usage error or missing prerequisite |
| 3 | target device busy (preflight: utilization != 0% or memory above the per-machine idle ceiling: 1024 MiB default, 8192 MiB on E300_64/M1000; `APXINF_IDLE_MEM_MAX_MIB` overrides) |

- A **scheduled** run that hits code 3 stays green but emits a warning and a
  summary that says "not measured"; it writes `status/<date>.json` with
  `"status": "busy"`. It is never reported as a passing measurement.
- A **manual** dispatch treats code 3 as a failure. `allow_busy=true` runs
  anyway, adds a `contended-<hhmm>` label, and keeps that run out of the
  baseline and regression comparison.

## Runner installation

The runner is a dedicated system user with no sudo. All persistent state lives
outside the checkout because `actions/checkout` cleans the workspace.

```text
/srv/apxinf-ci/
├── runner/        actions-runner install, config, .env, credentials
├── _work/         runner workspace (disposable)
├── home/          HOME, rustup, .cargo
├── venv/          python3.10 venv (maturin, numpy, pytest, ...)
├── assets/        read-only checkpoints and gold bundles
├── perf/          APXINF_PERF_ROOT: <model>-perf/, artifacts/<date>/, status/
├── target/        CARGO_TARGET_DIR (release example)
└── target/wheel/  maturin CARGO_TARGET_DIR
```

### Register

Create a one-time registration token (valid about one hour) and install:

```bash
gh api -X POST repos/MooreThreads/ApxInf-musa/actions/runners/registration-token \
  --jq .token > /root/runner-token
sudo scripts/ci/install_m1000_runner.sh \
  --runner-version <pinned-version> --token-file /root/runner-token
sudo rm -f /root/runner-token
```

`install_m1000_runner.sh` verifies the runner archive checksum when the
release publishes one, selects the asset from `uname -m` (`linux-x64` or
`linux-arm64`), creates `apxinf-ci`, writes `/srv/apxinf-ci/runner/.env`,
installs rustup and the venv, registers with labels `musa-mp22,m1000`, and
starts the systemd service
(`actions.runner.MooreThreads-ApxInf-musa.m1000-mp22-01`). Pin the runner
version; never install `latest`.

### Seed assets

The source checkpoints and gold bundles are under the developer home
(`/home/dev`, mode 750), so seeding runs as root:

```bash
sudo scripts/ci/seed_m1000_assets.sh                 # assets only
sudo SEED_HISTORY=1 scripts/ci/seed_m1000_assets.sh  # also copy existing results
```

The script writes `assets/MANIFEST.sha256`, makes `assets/` group-readable by
`apxinf-ci`, and prints the command that re-renders seeded history. The GR00T
fixture is committed under `scripts/perf/gr00t-perf/fixtures/` and is not
seeded.

### Runner environment

`/srv/apxinf-ci/runner/.env` (0600) is read by the runner at start:

```bash
MUSA_PATH=/usr/local/musa
APXINF_MUSA_ARCH=mp_22
LD_LIBRARY_PATH=/usr/local/musa/lib
CARGO_TERM_COLOR=always
CARGO_TARGET_DIR=/srv/apxinf-ci/target
APXINF_PERF_ROOT=/srv/apxinf-ci/perf
APXINF_PERF_ASSETS=/srv/apxinf-ci/assets
PYTHON=/srv/apxinf-ci/venv/bin/python
PATH=/srv/apxinf-ci/venv/bin:/srv/apxinf-ci/home/.cargo/bin:/usr/local/musa/bin:/usr/local/bin:/usr/bin:/bin
HOME=/srv/apxinf-ci/home
```

The venv is python3.10 because the wheel is `cp310`. Do not enable
`musa-mttx`: it is a profiling feature and is not part of the performance
baseline. `/usr/local/musa-5.1.0` is the rollback point for toolkit upgrades;
changing the toolkit changes `kernel_build_id` and invalidates the tactics
database, which the reports record.

### Acceptance

```bash
gh api repos/MooreThreads/ApxInf-musa/actions/runners \
  --jq '.runners[] | {name,status,labels:[.labels[].name]}'
gh workflow run musa-device.yml -f mode=smoke
gh workflow run musa-device.yml -f mode=full -f model=all
```

The smoke run must pass the MUSA host tests, `device_parity` and one PI0.5
cell. The full run takes about 45–60 minutes (30 minutes of measurement plus
an incremental build) and must produce the day's reports, results, artifact
bundle and a job summary with both reports and the regression table.

## Performance harness

The harness is maintained under `scripts/perf/`; the skill is
`skills/musa-perf-report/SKILL.md`. Results default to
`devlocal/performance/` and can be redirected with `APXINF_PERF_ROOT`:

```bash
scripts/perf/ci.sh --model all --device musa:0 --regress-mode warn
scripts/perf/ci.sh --model pi05 --no-run --date 2026-12-07
python3 scripts/perf/perf.py check --model all --since 2026-12-07
python3 scripts/perf/perf.py regress --model all --date 2026-12-07 --mode warn
```

`perf.py check` validates every historical result by default, including build
artifacts. CI uses `--since <today>` because a fresh checkout does not contain
historical `target/` artifacts. The index is still rendered from all results.

### Relative regression gate

`perf.py regress` compares today's main run with its stored baseline. It uses
PI0.5 L0 p50 per config and the GR00T per-precision/execution median. It only
judges when the baseline is `same_condition` (same device, sampling and
`kernel_build_id`); otherwise it reports "cannot judge" and does not fail.

- WARN at +3% (`--warn-pct`), FAIL at +5% (`--fail-pct`), both adjustable.
- `--mode warn` is the daily default for the first 2–4 weeks; switch the
  workflow default to `fail` after the noise floor is confirmed.
- Wheel and binary sha changes are shown but do not by themselves block the
  comparison: `same_build` tracks the kernel build id, not the product wheel.

## Security boundaries

- The repository is public. The device workflow is reachable only through the
  default-branch schedule and `workflow_dispatch`; fork PRs cannot reach the
  runner.
- Protect `musa-dev` with a ruleset requiring review. Put
  `.github/workflows/**`, `scripts/ci/**` and `scripts/perf/**` under
  CODEOWNERS once the owner handles are known.
- Restrict the runner group to this repository and restrict the
  `musa-device` environment to `musa-dev` (create it in Settings →
  Environments; otherwise it is only a label).
- The device job holds no secrets, uses `persist-credentials: false` and
  `permissions: contents: read`.
- Do not run unreviewed pull requests on the lab machine.

## Troubleshooting

| Symptom | Cause | Action |
| --- | --- | --- |
| job stays queued | runner offline or labels mismatch | `systemctl status actions.runner.*`; check `musa-mp22,m1000` |
| preflight returns 3 | card in use, or the idle ceiling is too low for this device | wait for the next night; raise `APXINF_IDLE_MEM_MAX_MIB` when the device has a large idle baseline (M1000 idles near 6.9 GiB); use `allow_busy` only for debugging |
| host check fails on assets | assets not seeded or wrong `APXINF_PERF_ASSETS` | run `scripts/ci/seed_m1000_assets.sh` |
| `check` reports missing artifacts | historical results from a cleaned checkout | use `--since <date>` in CI; do not delete `/srv/apxinf-ci/perf/artifacts` |
| wheel measures the old code | stale wheel | the daily job rebuilds and `--force-reinstall`s every run |
| tactics ignored after toolkit upgrade | `kernel_build_id` changed | point `MUSA_PATH` back to `/usr/local/musa-5.1.0` or re-autotune |
| build cache corrupt | partial target | remove `/srv/apxinf-ci/target` and rerun |
| `git.dirty=true` in meta | untracked files in the checkout | keep venv/target/results outside the workspace |
