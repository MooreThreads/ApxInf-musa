#!/usr/bin/env bash
# PI0.5 MUSA performance matrix -- strictly serial, one process per cell.
#
# Results: devlocal/performance/pi05-perf/<machine>/results/<date>/bench_<layer>_<config>.json
# No logs are written. Every cell prints its own latency table and then a
# one-line summary as soon as its JSON report is on disk.
#
# Usage:
#   scripts/perf/pi05-perf/scripts/run_matrix.sh [config ...]
#
# Environment:
#   MACHINE=<name>    DATE=$(date +%F)   LAYERS="l0 l1 l2"
#   LABEL=<subdir>    (results go to results/<date>/<label>, e.g. card-swap)
#   WARMUP=5          SAMPLES=20          FORCE=0 (1 = overwrite existing JSON)
#   DRY_RUN=0         PYTHON=<repo>/.venv/bin/python
#   DEVICE=musa:<N>   (default: bench script's device; pick an idle card)
#   TACTICS=<dir>     CALIBRATION=<json>
#   CKPT=<checkpoint> TOKENIZER=<model>   NORM_STATS=<json>
#
# Machine profiles (MACHINE auto-detects S5000 from mthreads-gmi, else E300_64):
#   E300_64   M1000 / mp_22  -> bf16 + int8_dynamic, tactics m1000-mp22
#   S5000_80  MTT S5000 / mp_31 -> bf16 + fp8_static, tactics mtt-s5000-mp31
#
# Configs (default: the machine's supported set):
#   bf16_eager  bf16_graph  bf16_graph_tactics
#   fp8_static_eager  fp8_static_graph  fp8_static_graph_tactics
#   int8_dynamic_graph  int8_dynamic_graph_tactics
#
# Prerequisite: the tactics library must already exist (autotune build runs,
# eager only). Building the library is not part of this script and its reports
# are not kept -- autotune output is not performance data.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT" || exit 2

PERF=${APXINF_PERF_ROOT:-$ROOT/devlocal/performance}/pi05-perf
HARNESS="$ROOT/scripts/perf/pi05-perf"
ASSETS=${APXINF_PERF_ASSETS:-$ROOT/devlocal}
if [[ -z "${MACHINE:-}" ]]; then
    if command -v mthreads-gmi >/dev/null 2>&1 && mthreads-gmi 2>/dev/null | grep -q 'MTT S5000'; then
        MACHINE=S5000_80
    else
        MACHINE=E300_64
    fi
fi
DATE=${DATE:-$(date +%F)}
LABEL=${LABEL:-}
LAYERS=${LAYERS:-"l0 l1 l2"}
WARMUP=${WARMUP:-5}
SAMPLES=${SAMPLES:-20}
FORCE=${FORCE:-0}
DRY_RUN=${DRY_RUN:-0}
DEVICE=${DEVICE:-${BENCH_DEVICE:-}}
PYTHON=${PYTHON:-$ROOT/.venv/bin/python}

OUT="$PERF/$MACHINE/results/${DATE}${LABEL:+-$LABEL}"
PERF_PY="$ROOT/scripts/perf/perf.py"

if [[ -z "${REF:-}" ]]; then
    for candidate in "$ASSETS/pi05-ref/orin" "$ASSETS/torch-eager-ref/pi05-ref/orin"; do
        if [[ -d "$candidate" ]]; then REF=$candidate; break; fi
    done
fi
REF=${REF:-$ASSETS/torch-eager-ref/pi05-ref/orin}
EQ=./configs/pi05_int8_equalization_q50_g60_d60.json

case "$MACHINE" in
    E300_64)
        DEFAULT_CONFIGS=(bf16_eager bf16_graph bf16_graph_tactics int8_dynamic_graph int8_dynamic_graph_tactics)
        DEFAULT_TACTICS=configs/tuning/musa/m1000-mp22
        DEFAULT_CALIBRATION=
        ;;
    S5000_80)
        DEFAULT_CONFIGS=(bf16_eager bf16_graph bf16_graph_tactics fp8_static_eager fp8_static_graph)
        DEFAULT_TACTICS=configs/tuning/musa/mtt-s5000-mp31
        DEFAULT_CALIBRATION=devlocal/mp31-fp8/pi05/calibration.json
        ;;
    *)
        echo "ERROR: unknown MACHINE '$MACHINE' (expected E300_64 or S5000_80)" >&2
        exit 2
        ;;
esac
TACTICS=${TACTICS:-$DEFAULT_TACTICS}
CALIBRATION=${CALIBRATION:-$DEFAULT_CALIBRATION}

# Checkpoints differ per host: prefer the user cache, then the repo-local copy,
# then the shared /workspace install used by older S5000 runs.
DEFAULT_CKPT="$ASSETS/pi05/pi05_libero_pytorch"
[[ -d "$DEFAULT_CKPT" ]] || DEFAULT_CKPT="${HOME}/.cache/openpi/openpi-assets/checkpoints/pi05_libero_pytorch"
[[ -d "$DEFAULT_CKPT" ]] || DEFAULT_CKPT="$ROOT/devlocal/hf_download/openpi/openpi-assets/checkpoints/pi05_libero_pytorch"
[[ -d "$DEFAULT_CKPT" ]] || DEFAULT_CKPT=/workspace/openpi/openpi-assets/checkpoints/pi05_libero_pytorch
CKPT=${CKPT:-$DEFAULT_CKPT}
if [[ -z "${TOKENIZER:-}" ]]; then
    for candidate in "$ASSETS/pi05/big_vision/paligemma_tokenizer.model" \
                     "${HOME}/.cache/openpi/big_vision/paligemma_tokenizer.model" \
                     "$ROOT/devlocal/hf_download/openpi/big_vision/paligemma_tokenizer.model" \
                     "${CKPT}/paligemma_tokenizer.model"; do
        if [[ -f "$candidate" ]]; then TOKENIZER=$candidate; break; fi
    done
fi
TOKENIZER=${TOKENIZER:-${HOME}/.cache/openpi/big_vision/paligemma_tokenizer.model}
NORM=${NORM_STATS:-${CKPT}/assets/physical-intelligence/libero/norm_stats.json}
TOK=$TOKENIZER

usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"
}

config_spec() {
    case "$1" in
        bf16_eager)                 echo "bf16 eager 0 0 0" ;;
        bf16_graph)                 echo "bf16 require-graph 0 0 0" ;;
        bf16_graph_tactics)         echo "bf16 require-graph 1 0 0" ;;
        fp8_static_eager)           echo "fp8_static eager 0 0 1" ;;
        fp8_static_graph)           echo "fp8_static require-graph 0 0 1" ;;
        fp8_static_graph_tactics)   echo "fp8_static require-graph 1 0 1" ;;
        int8_dynamic_graph)         echo "int8_dynamic require-graph 0 1 0" ;;
        int8_dynamic_graph_tactics) echo "int8_dynamic require-graph 1 1 0" ;;
        *) return 1 ;;
    esac
}

cell_config() {
    local variant=$1 execution=$2 tactics=$3
    local mode=$execution
    case "$mode" in
        require-graph|prefer-graph) mode=graph ;;
    esac
    local config="${variant}_${mode}"
    [[ "$tactics" == "1" ]] && config+="_tactics"
    echo "$config"
}

check_required() {
    local path=$1
    if [[ ! -e "$path" ]]; then
        echo "MISSING: $path" >&2
        return 1
    fi
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ ! "$DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
    echo "ERROR: DATE must be YYYY-MM-DD, got '$DATE'" >&2
    exit 2
fi
if [[ ! "$LABEL" =~ ^[A-Za-z0-9._-]*$ ]]; then
    echo "ERROR: LABEL must be a plain subdirectory name, got '$LABEL'" >&2
    exit 2
fi

read -r -a LAYER_LIST <<< "$LAYERS"
if ((${#LAYER_LIST[@]} == 0)); then
    echo "ERROR: LAYERS is empty" >&2
    exit 2
fi
for layer in "${LAYER_LIST[@]}"; do
    case "$layer" in
        l0|l1|l2) ;;
        *) echo "ERROR: unknown layer '$layer' (expected l0, l1 or l2)" >&2; exit 2 ;;
    esac
done

if (($#)); then
    CONFIGS=("$@")
else
    CONFIGS=("${DEFAULT_CONFIGS[@]}")
fi
for name in "${CONFIGS[@]}"; do
    if ! config_spec "$name" >/dev/null; then
        echo "ERROR: unknown config '$name'" >&2
        echo "valid: ${DEFAULT_CONFIGS[*]}" >&2
        exit 2
    fi
done

prereq_ok=1
needs_tactics=0
needs_calibration=0
needs_equalization=0
for name in "${CONFIGS[@]}"; do
    read -r _variant _execution tactics equalization calibration <<< "$(config_spec "$name")"
    [[ "$tactics" == "1" ]] && needs_tactics=1
    [[ "$equalization" == "1" ]] && needs_equalization=1
    [[ "$calibration" == "1" ]] && needs_calibration=1
done

check_required "$PYTHON" || prereq_ok=0
check_required scripts/bench_pi05_musa.py || prereq_ok=0
check_required "$PERF_PY" || prereq_ok=0
check_required "$REF" || prereq_ok=0
if ((needs_tactics)); then
    check_required "$TACTICS/tactics.json" || prereq_ok=0
fi
if ((needs_calibration)); then
    if [[ -z "$CALIBRATION" ]]; then
        echo "MISSING: CALIBRATION is required for fp8_static configs" >&2
        prereq_ok=0
    else
        check_required "$CALIBRATION" || prereq_ok=0
    fi
fi
check_required "$CKPT" || prereq_ok=0
check_required "$TOK" || prereq_ok=0
check_required "$NORM" || prereq_ok=0
if ((needs_equalization)); then
    check_required "$EQ" || prereq_ok=0
fi
((prereq_ok)) || exit 2

TOTAL=$(( ${#CONFIGS[@]} * ${#LAYER_LIST[@]} ))
INDEX=0
OK=()
FAILED=()
SKIPPED=()

echo "machine $MACHINE   date $DATE${LABEL:+   label $LABEL}   layers: $LAYERS   cells: $TOTAL"
echo "warmup $WARMUP   samples $SAMPLES   serial   force $FORCE"
echo "device  ${DEVICE:-<bench default>}"
echo "out     $OUT"
echo "tactics $TACTICS"
echo "calib   ${CALIBRATION:-—}"
echo

run_cell() {
    local layer=$1 name=$2 variant=$3 execution=$4 tactics=$5 equalization=$6 calibration=$7
    INDEX=$((INDEX + 1))
    local config json
    config=$(cell_config "$variant" "$execution" "$tactics")
    json="$OUT/bench_${layer}_${config}.json"

    if [[ -e "$json" && "$FORCE" != "1" ]]; then
        printf '[%2d/%2d] SKIP  %-28s %s  (exists)\n' "$INDEX" "$TOTAL" "$name" "$layer"
        SKIPPED+=("$name/$layer")
        "$PYTHON" "$PERF_PY" meta cell --results-dir "$OUT" --json "$(basename "$json")" \
            --status skipped --rc 0 --elapsed 0 >/dev/null 2>&1 || true
        return
    fi

    local -a cmd=("$PYTHON" scripts/bench_pi05_musa.py
        --layer "$layer" --model-variant "$variant" --execution "$execution"
        --checkpoint "$CKPT" --reference "$REF" --warmup "$WARMUP" --samples "$SAMPLES"
        --label "$MACHINE/$DATE" --out "$json")
    if [[ -n "$DEVICE" ]]; then
        cmd+=(--device "$DEVICE")
    fi
    if [[ "$layer" == "l2" ]]; then
        cmd+=(--tokenizer "$TOK" --norm-stats "$NORM")
    fi
    if [[ "$tactics" == "1" ]]; then
        cmd+=(--tactics "$TACTICS")
    fi
    if [[ "$calibration" == "1" ]]; then
        cmd+=(--calibration "$CALIBRATION")
    fi

    if [[ "$DRY_RUN" == "1" ]]; then
        printf '[%2d/%2d] DRY   %-28s %s\n' "$INDEX" "$TOTAL" "$name" "$layer"
        printf '       '
        printf '%q ' "${cmd[@]}"
        printf '\n'
        return
    fi

    local started=$SECONDS
    printf '\n[%2d/%2d] START %-28s %s -> %s\n' "$INDEX" "$TOTAL" "$name" "$layer" "$json"
    if [[ "$equalization" == "1" ]]; then
        env APXINF_INT8_EQUALIZATION="$EQ" "${cmd[@]}"
    else
        "${cmd[@]}"
    fi
    local rc=$?
    local elapsed=$((SECONDS - started))

    if [[ -f "$json" ]]; then
        local line brief_rc
        line=$("$PYTHON" "$PERF_PY" brief "$json")
        brief_rc=$?
        if ((rc == 0 && brief_rc == 0)); then
            printf '[%2d/%2d] OK    %4ds  %s\n' "$INDEX" "$TOTAL" "$elapsed" "$line"
            OK+=("$name/$layer")
            "$PYTHON" "$PERF_PY" meta cell --results-dir "$OUT" --json "$(basename "$json")" \
                --status ok --rc "$rc" --elapsed "$elapsed" >/dev/null 2>&1 || true
        else
            printf '[%2d/%2d] FAIL  %4ds  %s\n' "$INDEX" "$TOTAL" "$elapsed" "$line"
            FAILED+=("$name/$layer (rc=$rc)")
            "$PYTHON" "$PERF_PY" meta cell --results-dir "$OUT" --json "$(basename "$json")" \
                --status failed --rc "$rc" --elapsed "$elapsed" \
                --error "bench rc=$rc brief rc=$brief_rc" >/dev/null 2>&1 || true
        fi
    else
        printf '[%2d/%2d] FAIL  %4ds  no report written (rc=%d)\n' \
            "$INDEX" "$TOTAL" "$elapsed" "$rc"
        FAILED+=("$name/$layer (rc=$rc, no json)")
        "$PYTHON" "$PERF_PY" meta cell --results-dir "$OUT" --json "$(basename "$json")" \
            --status failed --rc "$rc" --elapsed "$elapsed" \
            --error "no report written (rc=$rc)" >/dev/null 2>&1 || true
    fi
}

if [[ "$DRY_RUN" != "1" ]]; then
    "$PYTHON" "$PERF_PY" preflight --device "${DEVICE:-musa:0}" || exit $?
    mkdir -p "$OUT"

    RUN_CMD="MACHINE=$MACHINE DEVICE=${DEVICE:-musa:0} DATE=$DATE${LABEL:+ LABEL=$LABEL} $HARNESS/scripts/run_matrix.sh ${CONFIGS[*]}"
    META_ARGS=(--model pi05 --machine "$MACHINE" --results-dir "$OUT"
        --device "${DEVICE:-musa:0}" --configs "${CONFIGS[@]}" --layers "$LAYERS"
        --warmup "$WARMUP" --samples "$SAMPLES"
        --tactics "$TACTICS" --command "$RUN_CMD"
        --asset "checkpoint=$CKPT" --asset "gold=$REF")
    [[ -n "${ARTIFACT_WHEEL:-}" ]] && META_ARGS+=(--artifact "wheel=$ARTIFACT_WHEEL")
    [[ -n "${ARTIFACT_SO:-}" ]] && META_ARGS+=(--artifact "so=$ARTIFACT_SO")
    [[ -n "$CALIBRATION" ]] && META_ARGS+=(--calibration "$CALIBRATION")
    [[ -f "$TOK" ]] && META_ARGS+=(--asset "tokenizer=$TOK")
    [[ -f "$NORM" ]] && META_ARGS+=(--asset "norm_stats=$NORM")
    for name in "${CONFIGS[@]}"; do
        if [[ "$name" == int8_* ]]; then
            META_ARGS+=(--asset "equalization=$EQ")
            break
        fi
    done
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
    read -r variant execution tactics equalization calibration <<< "$(config_spec "$name")"
    for layer in "${LAYER_LIST[@]}"; do
        run_cell "$layer" "$name" "$variant" "$execution" "$tactics" "$equalization" "$calibration"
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
