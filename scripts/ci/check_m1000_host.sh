#!/usr/bin/env bash
# Read-only preflight for the M1000 self-hosted runner.
#
# The workflow runs this before the device job so a misconfigured host fails
# with a readable message instead of a benchmark crash. It never writes.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

fail() {
    echo "ERROR: $*" >&2
    exit 2
}
warn() {
    echo "WARNING: $*" >&2
}

MUSA_PATH=${MUSA_PATH:-/usr/local/musa}
APXINF_MUSA_ARCH=${APXINF_MUSA_ARCH:-}
APXINF_PERF_ROOT=${APXINF_PERF_ROOT:-}
APXINF_PERF_ASSETS=${APXINF_PERF_ASSETS:-}
PYTHON=${PYTHON:-python3}

[[ -n "$APXINF_MUSA_ARCH" ]] || fail "APXINF_MUSA_ARCH is unset (expected mp_22)"
[[ "$APXINF_MUSA_ARCH" == "mp_22" ]] || fail "APXINF_MUSA_ARCH=$APXINF_MUSA_ARCH; the M1000 runner targets mp_22"
[[ -n "$APXINF_PERF_ROOT" ]] || fail "APXINF_PERF_ROOT is unset"
[[ -n "$APXINF_PERF_ASSETS" ]] || fail "APXINF_PERF_ASSETS is unset"
[[ -d "$APXINF_PERF_ROOT" ]] || fail "APXINF_PERF_ROOT does not exist: $APXINF_PERF_ROOT"

[[ -d "$MUSA_PATH/include" ]] || fail "MUSA toolkit include/ missing under $MUSA_PATH"
[[ -x "$MUSA_PATH/bin/mcc" ]] || fail "MUSA mcc missing under $MUSA_PATH/bin"
[[ -d "$MUSA_PATH/lib" || -d "$MUSA_PATH/lib64" ]] || fail "MUSA toolkit lib/lib64 missing under $MUSA_PATH"

command -v mthreads-gmi >/dev/null 2>&1 || fail "mthreads-gmi not found"
gmi=$(mthreads-gmi 2>&1) || fail "mthreads-gmi failed"
grep -q 'M1000' <<<"$gmi" || fail "mthreads-gmi does not report an M1000 device"
echo "== M1000 device"
grep -E 'M1000|Driver Version' <<<"$gmi" | head -4

[[ -x "$PYTHON" ]] || fail "PYTHON is not executable: $PYTHON"
"$PYTHON" -c 'import numpy, pytest' || fail "$PYTHON is missing numpy or pytest"
"$PYTHON" -m maturin --version >/dev/null 2>&1 || fail "$PYTHON has no maturin (pip install -r scripts/ci/requirements-m1000-runner.txt)"
command -v cargo >/dev/null 2>&1 || fail "cargo not found"
cargo --version

free_kb=$(df -Pk "$APXINF_PERF_ROOT" | awk 'NR == 2 { print $4 }')
[[ -n "$free_kb" ]] || fail "cannot read free space for $APXINF_PERF_ROOT"
if ((free_kb < 50 * 1024 * 1024)); then
    fail "less than 50 GiB free under $APXINF_PERF_ROOT (${free_kb} KiB)"
fi

required=(
    "$APXINF_PERF_ASSETS/pi05/pi05_libero_pytorch"
    "$APXINF_PERF_ASSETS/pi05/big_vision/paligemma_tokenizer.model"
    "$APXINF_PERF_ASSETS/pi05-ref/orin"
    "$APXINF_PERF_ASSETS/groot/libero_10"
    "$APXINF_PERF_ASSETS/gr00t-ref/orin"
)
for path in "${required[@]}"; do
    [[ -e "$path" ]] || fail "required asset missing: $path"
done
echo "== assets: ok ($APXINF_PERF_ASSETS)"

if [[ -d "$repo_root/.git" ]]; then
    dirty=$(git -C "$repo_root" status --porcelain=v1 | head -n 1 || true)
    [[ -z "$dirty" ]] || warn "checkout is dirty; meta.git.dirty will be true: $dirty"
fi

echo "== host preflight ok"
