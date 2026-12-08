#!/usr/bin/env bash
# One CI entry point: run matrix -> report -> index -> check -> regress.
#
# Usage:
#   scripts/perf/ci.sh --model pi05|gr00t|all --device musa:N [options] [config ...]
#   scripts/perf/ci.sh --model pi05 --results-dir <dir> --no-run
#
# Options:
#   --model <name>        pi05, gr00t or all (required)
#   --machine <name>      E300_64 / S5000_80 (default: detect from mthreads-gmi)
#   --device musa:N       target card (default: runner default)
#   --date YYYY-MM-DD     run date (default: today)
#   --label <name>        results label (label runs are indexed, not reported)
#   --configs c1 c2 ...   config subset passed to run_matrix.sh
#   --layers "l0 l1 l2"   PI0.5 layer subset
#   --force               re-run existing cells (FORCE=1)
#   --allow-busy          skip the idle-card refusal (ALLOW_BUSY=1)
#   --no-run              skip the matrix; only report/index/check
#   --results-dir <dir>   existing results dir (implies --no-run)
#   --perf-root <dir>     performance root (default: $APXINF_PERF_ROOT or devlocal/performance)
#   --repo-root <dir>     override repository root (testing only)
#   --check-since <date>  only validate results dated on or after YYYY-MM-DD
#   --regress-mode <m>    off (default), warn or fail
#   --regress-warn-pct N  regression warning threshold (default: 3)
#   --regress-fail-pct N  regression failure threshold (default: 5)
#
# Exit codes: 0 OK, 1 gate/check/regression failure, 2 usage or missing
# prerequisite, 3 target device busy (from perf.py preflight).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 2

HARNESS="$ROOT/scripts/perf"
PERF=${APXINF_PERF_ROOT:-devlocal/performance}
PERF_PY="$HARNESS/perf.py"
PYTHON=${PYTHON:-$ROOT/.venv/bin/python}

MODEL=${MODEL:-}
MACHINE=${MACHINE:-}
DEVICE=${DEVICE:-}
DATE=${DATE:-}
LABEL=${LABEL:-}
LAYERS=${LAYERS:-}
RESULTS_DIR=${RESULTS_DIR:-}
REPO_ROOT_OPT=${REPO_ROOT_OPT:-}
CHECK_SINCE=${CHECK_SINCE:-}
REGRESS_MODE=${REGRESS_MODE:-off}
REGRESS_WARN_PCT=${REGRESS_WARN_PCT:-3}
REGRESS_FAIL_PCT=${REGRESS_FAIL_PCT:-5}
NO_RUN=0
FORCE=${FORCE:-0}
CONFIGS=()
ROOT_ARGS=()

usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"
}

while (($#)); do
    case "$1" in
        --model) MODEL=${2:-}; shift 2 ;;
        --machine) MACHINE=${2:-}; shift 2 ;;
        --device) DEVICE=${2:-}; shift 2 ;;
        --date) DATE=${2:-}; shift 2 ;;
        --label) LABEL=${2:-}; shift 2 ;;
        --results-dir) RESULTS_DIR=${2:-}; NO_RUN=1; shift 2 ;;
        --perf-root) export APXINF_PERF_ROOT=${2:-}; PERF=$APXINF_PERF_ROOT; shift 2 ;;
        --repo-root) REPO_ROOT_OPT=${2:-}; shift 2 ;;
        --configs)
            shift
            while (($#)) && [[ "$1" != --* ]]; do CONFIGS+=("$1"); shift; done
            ;;
        --layers) LAYERS=${2:-}; shift 2 ;;
        --force) FORCE=1; shift ;;
        --allow-busy) export ALLOW_BUSY=1; shift ;;
        --no-run) NO_RUN=1; shift ;;
        --check-since) CHECK_SINCE=${2:-}; shift 2 ;;
        --regress-mode) REGRESS_MODE=${2:-}; shift 2 ;;
        --regress-warn-pct) REGRESS_WARN_PCT=${2:-}; shift 2 ;;
        --regress-fail-pct) REGRESS_FAIL_PCT=${2:-}; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "ERROR: unknown argument '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "$MODEL" ]]; then
    echo "ERROR: --model pi05|gr00t|all is required" >&2
    exit 2
fi
if [[ "$MODEL" != "pi05" && "$MODEL" != "gr00t" && "$MODEL" != "all" ]]; then
    echo "ERROR: --model must be pi05, gr00t or all" >&2
    exit 2
fi
case "$REGRESS_MODE" in
    off|warn|fail) ;;
    *)
        echo "ERROR: --regress-mode must be off, warn or fail" >&2
        exit 2
        ;;
esac

models=()
if [[ "$MODEL" == "all" ]]; then
    models=(pi05 gr00t)
else
    models=("$MODEL")
fi

if [[ -n "$RESULTS_DIR" ]]; then
    case "$RESULTS_DIR" in
        *pi05-perf/*) models=(pi05) ;;
        *gr00t-perf/*) models=(gr00t) ;;
        *)
            echo "ERROR: --results-dir must be under pi05-perf/ or gr00t-perf/" >&2
            exit 2
            ;;
    esac
fi

if [[ -n "$REPO_ROOT_OPT" ]]; then
    ROOT_ARGS+=(--repo-root "$REPO_ROOT_OPT")
fi

detect_machine() {
    if [[ -n "$MACHINE" ]]; then
        return
    fi
    if command -v mthreads-gmi >/dev/null 2>&1 && mthreads-gmi 2>/dev/null | grep -q 'MTT S5000'; then
        MACHINE=S5000_80
    else
        MACHINE=E300_64
    fi
}

is_main_run() {
    [[ "$(basename "$1")" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]
}

run_regress() {
    local model=$1 dir=$2
    local -a args=(--model "$model" --mode "$REGRESS_MODE"
        --warn-pct "$REGRESS_WARN_PCT" --fail-pct "$REGRESS_FAIL_PCT")
    if [[ -n "$dir" ]]; then
        args+=(--results-dir "$dir")
    else
        args+=(--date "${DATE:-$(date +%F)}")
    fi
    "$PYTHON" "$PERF_PY" regress "${args[@]}" ${ROOT_ARGS[@]+"${ROOT_ARGS[@]}"} || return $?
}

for model in "${models[@]}"; do
    detect_machine
    if [[ "$model" == "gr00t" && "$MACHINE" != "S5000_80" && "$MACHINE" != "E300_64" ]]; then
        echo "ERROR: GR00T requires MACHINE=S5000_80 or E300_64 (detected '$MACHINE')" >&2
        exit 2
    fi
    if [[ "$model" == "gr00t" && "$MACHINE" == "E300_64" ]] && ((${#CONFIGS[@]})); then
        for config in "${CONFIGS[@]}"; do
            case "$config" in
                fp8_*)
                    echo "ERROR: config '$config' requires mp_31 (S5000_80); M1000 has no FP8 path" >&2
                    exit 2
                    ;;
            esac
        done
    fi

    if ((NO_RUN)); then
        if [[ -n "$RESULTS_DIR" ]]; then
            dir=$RESULTS_DIR
        else
            [[ -n "$DATE" ]] || DATE=$(date +%F)
            dir="$PERF/$model-perf/$MACHINE/results/${DATE}${LABEL:+-$LABEL}"
        fi
        if [[ ! -d "$dir" ]]; then
            echo "ERROR: results directory not found: $dir" >&2
            exit 2
        fi
        if is_main_run "$dir"; then
            "$PYTHON" "$PERF_PY" report --results-dir "$dir" --baseline auto \
                ${ROOT_ARGS[@]+"${ROOT_ARGS[@]}"} || exit $?
        fi
        "$PYTHON" "$PERF_PY" index --model "$model" ${ROOT_ARGS[@]+"${ROOT_ARGS[@]}"} || exit $?
        check_args=(--model "$model")
        [[ -n "$CHECK_SINCE" ]] && check_args+=(--since "$CHECK_SINCE")
        "$PYTHON" "$PERF_PY" check "${check_args[@]}" ${ROOT_ARGS[@]+"${ROOT_ARGS[@]}"} || exit $?
        if [[ -z "$LABEL" && "$REGRESS_MODE" != "off" ]] && is_main_run "$dir"; then
            run_regress "$model" "$dir" || exit $?
        fi
        continue
    fi

    runner="$HARNESS/$model-perf/scripts/run_matrix.sh"
    env_args=(MACHINE="$MACHINE" REPORT=1 FORCE="$FORCE" APXINF_PERF_ROOT="$PERF")
    [[ -n "$DEVICE" ]] && env_args+=(DEVICE="$DEVICE")
    [[ -n "$DATE" ]] && env_args+=(DATE="$DATE")
    [[ -n "$LABEL" ]] && env_args+=(LABEL="$LABEL")
    [[ -n "$LAYERS" ]] && env_args+=(LAYERS="$LAYERS")

    echo "=== $model: run matrix ==="
    env "${env_args[@]}" "$runner" "${CONFIGS[@]}" || exit $?
    echo
    echo "=== $model: index + check ==="
    "$PYTHON" "$PERF_PY" index --model "$model" ${ROOT_ARGS[@]+"${ROOT_ARGS[@]}"} || exit $?
    check_args=(--model "$model")
    [[ -n "$CHECK_SINCE" ]] && check_args+=(--since "$CHECK_SINCE")
    "$PYTHON" "$PERF_PY" check "${check_args[@]}" ${ROOT_ARGS[@]+"${ROOT_ARGS[@]}"} || exit $?
    if [[ -z "$LABEL" && "$REGRESS_MODE" != "off" ]]; then
        run_regress "$model" "" || exit $?
    fi
done

echo
echo "CI OK"
