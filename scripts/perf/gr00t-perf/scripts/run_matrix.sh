#!/usr/bin/env bash
# GR00T N1.7 MUSA performance matrix -- strictly serial, one process per cell.
#
# Shape mirrors scripts/perf/pi05-perf/scripts/run_matrix.sh: one idle
# card, one process per cell, one JSON per cell, existing cells skipped unless
# FORCE=1, a one-line summary per cell, no log directory, exit 1 on a failed
# cell and 2 on a missing prerequisite. GR00T has no layer axis (the scored
# call is the whole model core), so the matrix is precision x execution x
# replicate.
#
# Usage:
#   scripts/perf/gr00t-perf/scripts/run_matrix.sh [config ...]
#
# Environment:
#   MACHINE=<name>    DATE=$(date +%F)      LABEL=<subdir>
#   CONFIGS="bf16_eager bf16_graph fp8_eager fp8_graph"
#   REPLICATES=3      WARMUP=10            ITERATIONS=100
#   FORCE=0           DRY_RUN=0            KEEP_LOGS=0
#   DEVICE=musa:<N>   (default: musa:0 on M1000, musa:4 on S5000)
#   TACTICS=<dir|file>  PYTHON=<repo>/.venv/bin/python
#   BIN=<gr00t_bench_musa>   CKPT=<checkpoint>   BACKBONE=<cosmos>
#   FIXTURE=<dir>     CALIBRATION=<json>   REF=<debug.npz>   REFN=<inputs.npz>
#
# Machine profiles (auto-detected):
#   E300_64   M1000 / mp_22   -> bf16 only, tactics m1000-mp22,   device musa:0
#   S5000_80  MTT S5000 / mp_31 -> bf16 + fp8, tactics mtt-s5000-mp31, device musa:4
#
# Configs (graph == require-graph; fp8 configs need S5000_80/mp_31 + calibration):
#   bf16_eager  bf16_graph  fp8_eager  fp8_graph
#
# Prerequisite: build the benchmark binary first (not part of this script):
#   cargo build --release --features musa --example gr00t_bench_musa
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT" || exit 2

PERF=${APXINF_PERF_ROOT:-$ROOT/devlocal/performance}/gr00t-perf
HARNESS="$ROOT/scripts/perf/gr00t-perf"
ASSETS=${APXINF_PERF_ASSETS:-$ROOT/devlocal}
BIN=${BIN:-$ROOT/target/release/examples/gr00t_bench_musa}
DEFAULT_CKPT="$ASSETS/groot/libero_10"
[[ -d "$DEFAULT_CKPT" ]] || DEFAULT_CKPT="$ROOT/devlocal/hf_download/groot/libero_10"
CKPT=${CKPT:-$DEFAULT_CKPT}
BACKBONE=${BACKBONE:-$CKPT/assets/cosmos}
FIX=${FIXTURE:-$HARNESS/fixtures/libero-two-view-orin145}
CAL=${CALIBRATION:-}
if [[ -z "${REF:-}" ]]; then
    for candidate in "$ASSETS/gr00t-ref/orin" "$ROOT/devlocal/torch-eager-ref/gr00t-ref/orin"; do
        if [[ -d "$candidate" ]]; then REF=$candidate/debug.npz; REFN=$candidate/inputs.npz; break; fi
    done
fi
REF=${REF:-$ASSETS/gr00t-ref/orin/debug.npz}
REFN=${REFN:-$ASSETS/gr00t-ref/orin/inputs.npz}
PYTHON=${PYTHON:-$ROOT/.venv/bin/python}
PERF_PY="$ROOT/scripts/perf/perf.py"
WRAPPER=scripts/gr00t/bench_apxinf_musa_rust.py

if [[ -z "${MACHINE:-}" ]]; then
    if command -v mthreads-gmi >/dev/null 2>&1; then
        gmi_out=$(mthreads-gmi 2>/dev/null || true)
        if grep -q 'MTT S5000' <<<"$gmi_out"; then
            MACHINE=S5000_80
        elif grep -q 'M1000' <<<"$gmi_out"; then
            MACHINE=E300_64
        else
            MACHINE=unknown
        fi
    else
        MACHINE=unknown
    fi
fi

case "$MACHINE" in
    E300_64)
        DEFAULT_CONFIGS=(bf16_eager bf16_graph)
        DEFAULT_TACTICS=configs/tuning/musa/m1000-mp22
        DEFAULT_CALIBRATION=
        DEFAULT_DEVICE=musa:0
        ;;
    S5000_80)
        DEFAULT_CONFIGS=(bf16_eager bf16_graph fp8_eager fp8_graph)
        DEFAULT_TACTICS=configs/tuning/musa/mtt-s5000-mp31
        DEFAULT_CALIBRATION=$HARNESS/calibration/gr00t-n1.7-libero10-mp31-fp8.json
        DEFAULT_DEVICE=musa:4
        ;;
    *)
        DEFAULT_CONFIGS=()
        DEFAULT_TACTICS=
        DEFAULT_CALIBRATION=
        DEFAULT_DEVICE=musa:0
        ;;
esac
TACTICS=${TACTICS:-$DEFAULT_TACTICS}
if [[ -n "$TACTICS" && -d "$TACTICS" ]]; then
    TACTICS="$TACTICS/tactics.json"
fi
CAL=${CALIBRATION:-$DEFAULT_CALIBRATION}

DATE=${DATE:-$(date +%F)}
LABEL=${LABEL:-}
WARMUP=${WARMUP:-10}
ITERATIONS=${ITERATIONS:-100}
REPLICATES=${REPLICATES:-3}
FORCE=${FORCE:-0}
DRY_RUN=${DRY_RUN:-0}
KEEP_LOGS=${KEEP_LOGS:-0}
DEVICE=${DEVICE:-${BENCH_DEVICE:-$DEFAULT_DEVICE}}
DEVICE=${DEVICE#musa:}

OUT="$PERF/$MACHINE/results/${DATE}${LABEL:+-$LABEL}"
LOG_DIR="$PERF/logs/${DATE}${LABEL:+-$LABEL}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"
    exit 0
fi

if [[ ! "$DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
    echo "ERROR: DATE must be YYYY-MM-DD, got '$DATE'" >&2
    exit 2
fi
if [[ "$MACHINE" == "unknown" ]]; then
    echo "ERROR: cannot detect a known machine; pass MACHINE=S5000_80 or MACHINE=E300_64" >&2
    exit 2
fi
if ! [[ "$DEVICE" =~ ^[0-9]+$ ]]; then
    echo "ERROR: DEVICE must be musa:<N> or <N>, got '$DEVICE'" >&2
    exit 2
fi

if [[ ! "$LABEL" =~ ^[A-Za-z0-9._-]*$ ]]; then
    echo "ERROR: LABEL must be a plain subdirectory name, got '$LABEL'" >&2
    exit 2
fi

if (($#)); then
    CONFIGS=("$@")
else
    CONFIGS=("${DEFAULT_CONFIGS[@]}")
fi

config_spec() {
    case "$1" in
        bf16_eager) echo "bf16 eager 0" ;;
        bf16_graph) echo "bf16 require-graph 0" ;;
        fp8_eager)  echo "fp8 eager 1" ;;
        fp8_graph)  echo "fp8 require-graph 1" ;;
        *) return 1 ;;
    esac
}

for name in "${CONFIGS[@]}"; do
    if ! config_spec "$name" >/dev/null; then
        echo "ERROR: unknown config '$name'" >&2
        echo "valid: ${DEFAULT_CONFIGS[*]}" >&2
        exit 2
    fi
    if [[ "$MACHINE" == "E300_64" && "$name" == fp8_* ]]; then
        echo "ERROR: config '$name' requires mp_31 (S5000_80); M1000 has no FP8 path" >&2
        exit 2
    fi
done

check_required() {
    local path=$1
    if [[ ! -e "$path" ]]; then
        echo "MISSING: $path" >&2
        return 1
    fi
}

prereq_ok=1
needs_calibration=0
for name in "${CONFIGS[@]}"; do
    read -r _precision _execution calibration <<< "$(config_spec "$name")"
    [[ "$calibration" == "1" ]] && needs_calibration=1
done

check_required "$PYTHON" || prereq_ok=0
check_required "$WRAPPER" || prereq_ok=0
check_required "$PERF_PY" || prereq_ok=0
check_required "$BIN" || prereq_ok=0
check_required "$CKPT" || prereq_ok=0
check_required "$BACKBONE" || prereq_ok=0
check_required "$FIX" || prereq_ok=0
check_required "$REF" || prereq_ok=0
check_required "$REFN" || prereq_ok=0
if ((needs_calibration)); then
    check_required "$CAL" || prereq_ok=0
fi
((prereq_ok)) || exit 2

TOTAL=$(( ${#CONFIGS[@]} * REPLICATES ))
INDEX=0
OK=()
FAILED=()
SKIPPED=()

echo "machine $MACHINE   date $DATE   configs: ${CONFIGS[*]}   cells: $TOTAL"
echo "warmup $WARMUP   iterations $ITERATIONS   replicates $REPLICATES   serial   force $FORCE"
echo "device  musa:$DEVICE"
echo "tactics ${TACTICS:-none}   calibration ${CAL:-none}"
echo "out     $OUT"
echo

run_cell() {
    local precision=$1 execution=$2 calibration=$3 replicate=$4
    INDEX=$((INDEX + 1))
    local name="bench_${precision}_${execution}_r${replicate}"
    local json="$OUT/$name.json"
    local log="$LOG_DIR/$name.log"

    if [[ -e "$json" && "$FORCE" != "1" ]]; then
        printf '[%2d/%2d] SKIP  %-28s r%d  (exists)\n' "$INDEX" "$TOTAL" "$name" "$replicate"
        SKIPPED+=("$name")
        "$PYTHON" "$PERF_PY" meta cell --results-dir "$OUT" --json "$(basename "$json")" \
            --status skipped --rc 0 --elapsed 0 >/dev/null 2>&1 || true
        return
    fi

    local -a cmd=("$PYTHON" "$WRAPPER"
        --checkpoint "$CKPT" --backbone "$BACKBONE" --fixture "$FIX"
        --precision "$precision" --execution "$execution"
        --device "$DEVICE" --warmup "$WARMUP" --iterations "$ITERATIONS"
        --reference "$REF" --reference-noise "$REFN"
        --binary "$BIN" --output "$json")
    if [[ "$calibration" == "1" ]]; then
        cmd+=(--calibration "$CAL")
    fi
    if [[ -n "$TACTICS" ]]; then
        cmd+=(--tactics "$TACTICS")
    fi

    if [[ "$DRY_RUN" == "1" ]]; then
        printf '[%2d/%2d] DRY   %-28s r%d\n' "$INDEX" "$TOTAL" "$name" "$replicate"
        printf '       '
        printf '%q ' "${cmd[@]}"
        printf '\n'
        return
    fi

    local tmp
    tmp=$(mktemp "${TMPDIR:-/tmp}/gr00t-perf.XXXXXX")
    local started=$SECONDS
    printf '\n[%2d/%2d] START %-28s r%d -> %s\n' "$INDEX" "$TOTAL" "$name" "$replicate" "$json"
    "${cmd[@]}" >"$tmp" 2>&1
    local rc=$?
    local elapsed=$((SECONDS - started))
    if [[ "$KEEP_LOGS" == "1" ]]; then
        mkdir -p "$LOG_DIR"
        cp "$tmp" "$log"
    fi

    if [[ -f "$json" ]]; then
        local line brief_rc
        line=$("$PYTHON" "$PERF_PY" brief "$json")
        brief_rc=$?
        if ((rc == 0 && brief_rc == 0)); then
            printf '[%2d/%2d] OK    %4ds  %s\n' "$INDEX" "$TOTAL" "$elapsed" "$line"
            OK+=("$name")
            "$PYTHON" "$PERF_PY" meta cell --results-dir "$OUT" --json "$(basename "$json")" \
                --status ok --rc "$rc" --elapsed "$elapsed" >/dev/null 2>&1 || true
        else
            printf '[%2d/%2d] FAIL  %4ds  %s\n' "$INDEX" "$TOTAL" "$elapsed" "$line"
            tail -n 60 "$tmp"
            local suffix=
            [[ "$KEEP_LOGS" == "1" ]] && suffix=", log $log"
            FAILED+=("$name (rc=$rc$suffix)")
            "$PYTHON" "$PERF_PY" meta cell --results-dir "$OUT" --json "$(basename "$json")" \
                --status failed --rc "$rc" --elapsed "$elapsed" \
                --error "bench rc=$rc brief rc=$brief_rc" >/dev/null 2>&1 || true
        fi
    else
        printf '[%2d/%2d] FAIL  %4ds  no report written (rc=%d)\n' \
            "$INDEX" "$TOTAL" "$elapsed" "$rc"
        tail -n 60 "$tmp"
        FAILED+=("$name (rc=$rc, no json)")
        "$PYTHON" "$PERF_PY" meta cell --results-dir "$OUT" --json "$(basename "$json")" \
            --status failed --rc "$rc" --elapsed "$elapsed" \
            --error "no report written (rc=$rc)" >/dev/null 2>&1 || true
    fi
    rm -f "$tmp"
}

if [[ "$DRY_RUN" != "1" ]]; then
    "$PYTHON" "$PERF_PY" preflight --device "musa:$DEVICE" || exit $?
    mkdir -p "$OUT"

    RUN_CMD="MACHINE=$MACHINE DEVICE=musa:$DEVICE DATE=$DATE${LABEL:+ LABEL=$LABEL} $HARNESS/scripts/run_matrix.sh ${CONFIGS[*]}"
    META_ARGS=(--model gr00t --machine "$MACHINE" --results-dir "$OUT"
        --device "musa:$DEVICE" --configs "${CONFIGS[@]}"
        --warmup "$WARMUP" --iterations "$ITERATIONS" --replicates "$REPLICATES"
        --tactics "$TACTICS" --command "$RUN_CMD"
        --binary "$BIN"
        --asset "checkpoint=$CKPT" --asset "backbone=$BACKBONE"
        --asset "fixture=$FIX" --asset "reference=$REF" --asset "reference_noise=$REFN")
    [[ -n "${ARTIFACT_BIN:-}" ]] && META_ARGS+=(--artifact "binary=$ARTIFACT_BIN")
    if ((needs_calibration)); then
        META_ARGS+=(--calibration "$CAL")
    fi
    if [[ "$FORCE" == "1" ]]; then
        META_ARGS+=(--restart)
    else
        META_ARGS+=(--resume)
    fi
    "$PYTHON" "$PERF_PY" meta init "${META_ARGS[@]}" || exit 2
fi

META_FINALIZED=0
finalize_meta() {
    local rc=$?
    if [[ "$DRY_RUN" != "1" && "$META_FINALIZED" -eq 0 && -f "$OUT/meta.json" ]]; then
        "$PYTHON" "$PERF_PY" meta finalize --results-dir "$OUT" >/dev/null 2>&1 || true
        META_FINALIZED=1
    fi
    trap - EXIT
    exit "$rc"
}
trap finalize_meta EXIT

for name in "${CONFIGS[@]}"; do
    read -r precision execution calibration <<< "$(config_spec "$name")"
    for ((r = 1; r <= REPLICATES; r++)); do
        run_cell "$precision" "$execution" "$calibration" "$r"
    done
done

if [[ "$DRY_RUN" == "1" ]]; then
    echo
    echo "dry run: $INDEX commands listed, nothing executed"
    exit 0
fi

echo
"$PYTHON" "$PERF_PY" meta finalize --results-dir "$OUT" >/dev/null 2>&1 || true
META_FINALIZED=1
if [[ -z "$LABEL" && "${REPORT:-1}" == "1" ]]; then
    "$PYTHON" "$PERF_PY" report --results-dir "$OUT" --baseline auto || {
        echo "ERROR: report generation failed" >&2
        exit 1
    }
fi
echo
printf 'OK %d   FAIL %d   SKIP %d\n' "${#OK[@]}" "${#FAILED[@]}" "${#SKIPPED[@]}"
if ((${#FAILED[@]})); then
    printf 'FAILED: %s\n' "${FAILED[*]}"
    exit 1
fi
