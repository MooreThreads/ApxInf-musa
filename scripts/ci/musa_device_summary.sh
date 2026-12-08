#!/usr/bin/env bash
# Render the M1000 device job summary. The workflow appends stdout to
# $GITHUB_STEP_SUMMARY; it is also useful locally after a dispatch.
set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root" || exit 2
PYTHON=${PYTHON:-python3}
PERF_ROOT=${APXINF_PERF_ROOT:-}
DATE=${DATE:-$(date +%F)}
MODE=${INPUT_MODE:-full}
MODEL=${INPUT_MODEL:-all}
STATUS_DIR="$PERF_ROOT/status"

echo "## MUSA M1000 device CI — $DATE"
echo
echo "- mode: \`$MODE\`"
echo "- model: \`$MODEL\`"
echo "- git: \`$(git rev-parse --short HEAD 2>/dev/null || echo unknown)\`"
if [[ -f "$STATUS_DIR/$DATE.gmi.txt" ]]; then
    echo
    echo '```'
    cat "$STATUS_DIR/$DATE.gmi.txt"
    echo '```'
fi
if [[ -f "$STATUS_DIR/$DATE.json" ]]; then
    echo
    echo "### Status"
    echo '```json'
    cat "$STATUS_DIR/$DATE.json"
    echo '```'
fi

for model in pi05 gr00t; do
    report="$PERF_ROOT/$model-perf/E300_64/$DATE.md"
    if [[ -f "$report" ]]; then
        echo
        echo "<details><summary>$model report</summary>"
        echo
        cat "$report"
        echo
        echo "</details>"
    fi
done

if [[ "$MODE" != "smoke" && "$MODE" != "report-only" ]]; then
    echo
    echo "### Regression"
    echo
    "$PYTHON" scripts/perf/perf.py regress --model all --date "$DATE" --mode warn 2>&1 || true
fi
