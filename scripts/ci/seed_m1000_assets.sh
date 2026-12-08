#!/usr/bin/env bash
# Seed the M1000 runner asset tree from the developer checkout.
#
# Run as root (the source lives under /home/dev with 750 permissions):
#   sudo scripts/ci/seed_m1000_assets.sh
#
# Optional: SEED_HISTORY=1 also copies the existing E300_64 results so the
# first daily run has a baseline. The history is re-rendered separately as the
# runner user (the installer prints the exact command).
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

ROOT=${ROOT:-/srv/apxinf-ci}
USER_NAME=${USER_NAME:-apxinf-ci}
SOURCE_HOME=${SOURCE_HOME:-/home/dev}
SOURCE_REPO=${SOURCE_REPO:-$SOURCE_HOME/ly/ApxInf-musa-gh}
SEED_HISTORY=${SEED_HISTORY:-0}

[[ $EUID -eq 0 ]] || {
    echo "ERROR: run as root" >&2
    exit 2
}
for command in rsync sha256sum; do
    command -v "$command" >/dev/null 2>&1 || {
        echo "ERROR: missing command: $command" >&2
        exit 2
    }
done

sources=(
    "$SOURCE_HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero_pytorch"
    "$SOURCE_REPO/devlocal/hf_download/openpi/big_vision/paligemma_tokenizer.model"
    "$SOURCE_REPO/devlocal/torch-eager-ref/pi05-ref/orin"
    "$SOURCE_REPO/devlocal/hf_download/groot/libero_10"
    "$SOURCE_REPO/devlocal/torch-eager-ref/gr00t-ref/orin"
)
for path in "${sources[@]}"; do
    [[ -e "$path" ]] || {
        echo "ERROR: source asset missing: $path" >&2
        exit 2
    }
done

install -d -o "$USER_NAME" -g "$USER_NAME" \
    "$ROOT"/assets/{pi05,pi05/big_vision,pi05-ref,groot,gr00t-ref}
rsync -a "$SOURCE_HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero_pytorch/" \
    "$ROOT/assets/pi05/pi05_libero_pytorch/"
rsync -a "$SOURCE_REPO/devlocal/hf_download/openpi/big_vision/paligemma_tokenizer.model" \
    "$ROOT/assets/pi05/big_vision/"
rsync -a "$SOURCE_REPO/devlocal/torch-eager-ref/pi05-ref/orin/" \
    "$ROOT/assets/pi05-ref/orin/"
rsync -a "$SOURCE_REPO/devlocal/hf_download/groot/libero_10/" \
    "$ROOT/assets/groot/libero_10/"
rsync -a "$SOURCE_REPO/devlocal/torch-eager-ref/gr00t-ref/orin/" \
    "$ROOT/assets/gr00t-ref/orin/"

find "$ROOT/assets" -type f -print0 | sort -z | xargs -0 sha256sum \
    | tee "$ROOT/assets/MANIFEST.sha256" >/dev/null
chown -R root:"$USER_NAME" "$ROOT/assets"
chmod -R g+rX,o-rwx "$ROOT/assets"
echo "assets seeded under $ROOT/assets ($(wc -l <"$ROOT/assets/MANIFEST.sha256") files)"

if [[ "$SEED_HISTORY" == "1" ]]; then
    mkdir -p "$ROOT/perf"
    for model in pi05 gr00t; do
        if [[ -d "$SOURCE_REPO/devlocal/performance/$model-perf" ]]; then
            rsync -a --exclude scripts \
                "$SOURCE_REPO/devlocal/performance/$model-perf" "$ROOT/perf/"
        fi
    done
    chown -R "$USER_NAME":"$USER_NAME" "$ROOT/perf"
    echo "history seeded under $ROOT/perf"
    echo "re-render as $USER_NAME with:"
    echo "  sudo -u $USER_NAME env APXINF_PERF_ROOT=$ROOT/perf PYTHON=$ROOT/venv/bin/python \\"
    echo "    python3 scripts/perf/perf.py report --model all --baseline keep && \\"
    echo "    python3 scripts/perf/perf.py index --model all"
fi
