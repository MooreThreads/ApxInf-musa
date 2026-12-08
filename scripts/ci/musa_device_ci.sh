#!/usr/bin/env bash
# Build, run and report the M1000 device CI.
#
# Modes:
#   full         build wheel + GR00T binary, run the full matrix, report,
#                check and (optionally) the relative regression gate
#   smoke        host tests + device_parity + one PI0.5 cell
#   report-only  re-render/report/check today's existing results
#
# Exit codes: 0 OK, 1 gate/check/regression failure, 2 usage or missing
# prerequisite, 3 target device busy.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root" || exit 2

missing=()
for var in MUSA_PATH APXINF_MUSA_ARCH APXINF_PERF_ROOT APXINF_PERF_ASSETS PYTHON; do
    [[ -n "${!var:-}" ]] || missing+=("$var")
done
if ((${#missing[@]})); then
    echo "ERROR: missing environment: ${missing[*]}" >&2
    exit 2
fi

MODE=${INPUT_MODE:-full}
MODEL=${INPUT_MODEL:-all}
DEVICE=${INPUT_DEVICE:-musa:0}
LABEL=${INPUT_LABEL:-}
REGRESSION_MODE=${REGRESSION_MODE:-warn}
ALLOW_BUSY=${ALLOW_BUSY:-0}
DATE=${DATE:-$(date +%F)}
CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/srv/apxinf-ci/target}
STATUS_DIR="$APXINF_PERF_ROOT/status"
ART_DIR="$APXINF_PERF_ROOT/artifacts/$DATE"
mkdir -p "$STATUS_DIR" "$ART_DIR"

case "$MODE" in
    full | smoke | report-only) ;;
    *)
        echo "ERROR: INPUT_MODE must be full, smoke or report-only (got '$MODE')" >&2
        exit 2
        ;;
esac
case "$REGRESSION_MODE" in
    off | warn | fail) ;;
    *)
        echo "ERROR: REGRESSION_MODE must be off, warn or fail (got '$REGRESSION_MODE')" >&2
        exit 2
        ;;
esac

mthreads-gmi >"$STATUS_DIR/$DATE.gmi.txt" 2>&1 || true

write_status() {
    local rc=$1
    "$PYTHON" - "$STATUS_DIR/$DATE.json" "$rc" "$MODE" "$MODEL" "$DATE" "$LABEL" \
        "$DEVICE" "$REGRESSION_MODE" <<'PY' || true
import hashlib
import json
import os
import pathlib
import subprocess
import sys

path, rc, mode, model, date, label, device, regress = sys.argv[1:9]
root = pathlib.Path(os.environ.get("APXINF_PERF_ROOT", ""))
art = root / "artifacts" / date
artifacts = {}
if art.is_dir():
    for item in sorted(art.iterdir()):
        if item.is_file():
            artifacts[item.name] = {
                "sha256": hashlib.sha256(item.read_bytes()).hexdigest(),
                "size": item.stat().st_size,
            }


def git(*args):
    try:
        return subprocess.check_output(
            ["git", *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


payload = {
    "schema": "apxinf.ci.m1000.device.v1",
    "status": "busy" if int(rc) == 3 else ("passed" if int(rc) == 0 else "failed"),
    "rc": int(rc),
    "mode": mode,
    "model": model,
    "date": date,
    "label": label or None,
    "device": device,
    "regression_mode": regress,
    "git_head": git("rev-parse", "HEAD"),
    "git_branch": git("branch", "--show-current"),
    "git_dirty": bool(git("status", "--porcelain=v1")),
    "artifacts": artifacts,
}
pathlib.Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
PY
}

finish() {
    local rc=$?
    trap - EXIT
    write_status "$rc"
    exit "$rc"
}
trap finish EXIT

preflight_args=()
if [[ "$ALLOW_BUSY" == "1" ]]; then
    preflight_args+=(--allow-busy)
fi
if [[ "$MODE" != "report-only" ]]; then
    set +e
    "$PYTHON" scripts/perf/perf.py preflight --device "$DEVICE" "${preflight_args[@]}"
    rc=$?
    set -e
    if ((rc == 3)); then
        if [[ "$ALLOW_BUSY" != "1" ]]; then
            echo "device busy; no measurement (see status/$DATE.json)" >&2
            exit 3
        fi
        if [[ -z "$LABEL" ]]; then
            LABEL="contended-$(date +%H%M)"
        fi
    elif ((rc != 0)); then
        exit "$rc"
    fi
fi

if [[ "$MODE" == "full" || "$MODE" == "smoke" ]]; then
    echo "== build wheel"
    CARGO_TARGET_DIR="$CARGO_TARGET_DIR/wheel" \
        "$PYTHON" -m maturin build --release --features musa --auditwheel skip \
        -m crates/apxinf-py/Cargo.toml
    WHEEL=$(ls -t "$CARGO_TARGET_DIR"/wheel/wheels/apxinf_py-*.whl | head -n 1)
    "$PYTHON" -m pip install -e python/apxinf --no-deps >/dev/null
    "$PYTHON" -m pip install --force-reinstall --no-deps "$WHEEL" >/dev/null
    install -m 0644 "$WHEEL" "$ART_DIR/"
    ARTIFACT_WHEEL="$ART_DIR/$(basename "$WHEEL")"
    export ARTIFACT_WHEEL
    SO=$("$PYTHON" - <<'PY'
import pathlib
import apxinf_py
path = pathlib.Path(apxinf_py.__file__).resolve()
print(path if path.suffix == ".so" else next(path.parent.glob("*.so")))
PY
)
    if [[ -n "$SO" && -f "$SO" ]]; then
        install -m 0644 "$SO" "$ART_DIR/"
        ARTIFACT_SO="$ART_DIR/$(basename "$SO")"
        export ARTIFACT_SO
    fi
fi

if [[ "$MODE" == "full" ]]; then
    echo "== build GR00T benchmark"
    CARGO_TARGET_DIR="$CARGO_TARGET_DIR" \
        cargo build --release -p apxinf-model --features musa --example gr00t_bench_musa
    BIN_SRC="$CARGO_TARGET_DIR/release/examples/gr00t_bench_musa"
    install -m 0755 "$BIN_SRC" "$ART_DIR/"
    export BIN="$ART_DIR/gr00t_bench_musa"
    export ARTIFACT_BIN="$BIN"
fi

ci_args=(--device "$DEVICE" --perf-root "$APXINF_PERF_ROOT" --check-since "$DATE")
[[ -n "$LABEL" ]] && ci_args+=(--label "$LABEL")
[[ "$ALLOW_BUSY" == "1" ]] && ci_args+=(--allow-busy)

rc=0
set +e
case "$MODE" in
    full)
        bash scripts/perf/ci.sh --model "$MODEL" "${ci_args[@]}" \
            --regress-mode "$REGRESSION_MODE"
        rc=$?
        ;;
    smoke)
        bash scripts/ci/musa_small_ci.sh --with-toolkit rust-tests || rc=$?
        if ((rc == 0)); then
            cargo test --locked -p apxinf-musa --test device_parity -- \
                --ignored --test-threads=1 || rc=$?
        fi
        if ((rc == 0)); then
            bash scripts/perf/ci.sh --model pi05 --configs bf16_graph --layers "l0 l1" \
                "${ci_args[@]}" --label smoke --regress-mode off || rc=$?
        fi
        ;;
    report-only)
        bash scripts/perf/ci.sh --model "$MODEL" --no-run --date "$DATE" \
            --perf-root "$APXINF_PERF_ROOT" --check-since "$DATE" --regress-mode off
        rc=$?
        ;;
esac
set -e
exit "$rc"
