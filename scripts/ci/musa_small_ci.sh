#!/usr/bin/env bash
# Small MUSA CI: the compile and CPU checks every pull request runs.
#
# .github/workflows/musa-cpu.yml invokes this with `--no-toolkit`, which
# reproduces a GitHub-hosted runner: apxinf-musa builds its inert no-device
# configuration (MUSA_AVAILABLE = false) and no MUSA kernel is compiled.
#
# A developer machine with a toolkit installed can run without the flag. The
# build then compiles kernels for the target generation and `rust-tests` also
# runs the MUSA host tests whose test binaries link the MUSA runtime. Test
# binaries for `apxinf-musa --lib` and `apxinf-model --features musa` cannot
# link without the toolkit (the FFI symbols have no no-device stubs), so those
# two commands are deliberately skipped when the toolkit is absent.
#
# Usage:
#   scripts/ci/musa_small_ci.sh [--no-toolkit|--with-toolkit] <command>
#
# Commands:
#   repo-checks    the four repository checks
#   rust-checks    cargo check for the workspace and the MUSA features
#   rust-tests     CPU unit tests and device-free integration tests
#   python-tests   python/apxinf tests and the top-level tests
#   all            run every command above, in order
#
# Environment:
#   PYTHON         interpreter for the Python checks (default: python3)

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root" || exit 2

python_bin="${PYTHON:-python3}"
toolkit_mode="auto" # auto | no | yes

usage() {
    cat <<'EOF'
Usage:
  scripts/ci/musa_small_ci.sh [--no-toolkit|--with-toolkit] <command>

Commands:
  repo-checks    the four repository checks
  rust-checks    cargo check for the workspace and the MUSA features
  rust-tests     CPU unit tests and device-free integration tests
  python-tests   python/apxinf tests and the top-level tests
  all            run every command above, in order

Options:
  --no-toolkit    force the inert no-device build used by GitHub-hosted runners
  --with-toolkit  require a MUSA toolkit and run the runtime host tests

Environment:
  PYTHON          interpreter for the Python checks (default: python3)
EOF
}

while (($#)); do
    case "$1" in
        --no-toolkit) toolkit_mode="no" ;;
        --with-toolkit) toolkit_mode="yes" ;;
        -h | --help)
            usage
            exit 0
            ;;
        *) break ;;
    esac
    shift
done

stage="${1:-all}"
if (($#)); then shift; fi
if (($#)); then
    echo "unexpected argument(s): $*" >&2
    exit 2
fi

if [[ "$toolkit_mode" == "no" ]]; then
    # Nonexistent paths force every backend's build script down its inert
    # branch even on a machine that has the toolkits installed.
    export MUSA_PATH=/nonexistent/apxinf-ci-musa
    export CUDA_PATH=/nonexistent/apxinf-ci-cuda
    export CUDA_HOME=/nonexistent/apxinf-ci-cuda
    export ROCM_PATH=/nonexistent/apxinf-ci-rocm
    export MLX_ROOT=/nonexistent/apxinf-ci-mlx
    unset MUSA_HOME APXINF_MUSA_ARCH APXINF_KERNEL_BUILD_ID \
        APXINF_MTTX_SRC MTTX_SRC
    echo "== toolkits disabled (MUSA/CUDA/ROCm/MLX): inert no-device build"
fi

toolkit_available() {
    local path="${MUSA_PATH:-${MUSA_HOME:-/usr/local/musa}}"
    [[ -d "$path/include" && -x "$path/bin/mcc" ]] || return 1
    [[ -d "$path/lib" || -d "$path/lib64" ]]
}

if [[ "$toolkit_mode" == "yes" ]] && ! toolkit_available; then
    echo "--with-toolkit was given but no toolkit was found under ${MUSA_PATH:-${MUSA_HOME:-/usr/local/musa}}" >&2
    exit 2
fi

# A filtered `cargo test` that matches nothing exits 0. Require at least one
# passing test so a renamed module cannot turn the check green with zero tests.
run_counted_tests() {
    local label="$1"
    shift
    local log status
    log="$(mktemp "${TMPDIR:-/tmp}/apxinf-ci-tests.XXXXXX")"
    echo "== $label"
    set +e
    "$@" 2>&1 | tee "$log"
    status=${PIPESTATUS[0]}
    set -e
    if ((status != 0)); then
        rm -f "$log"
        return "$status"
    fi
    if ! grep -Eq 'test result: .*[1-9][0-9]* passed' "$log"; then
        echo "error: no tests ran for: $label" >&2
        rm -f "$log"
        return 1
    fi
    rm -f "$log"
}

run_repo_checks() {
    echo "== repository checks"
    bash scripts/check_model_family_boundaries.sh
    "$python_bin" scripts/check_cuda_new_architecture.py
    "$python_bin" scripts/check_ops_contract_surface.py
    "$python_bin" scripts/check_musa_fast_math.py

    echo "== shell syntax"
    while IFS= read -r script; do
        bash -n "$script"
    done < <(git ls-files '*.sh')
}

run_rust_checks() {
    echo "== rust compile checks"
    cargo check --locked --workspace --lib --bins --tests
    cargo check --locked --features musa
    if [[ "$toolkit_mode" == "no" ]]; then
        # --all-targets skips examples with required-features; check the hip
        # examples explicitly so they cannot silently rot on toolkit-less hosts.
        cargo check --locked -p apxinf-model --features hip --examples
    fi
}

run_rust_tests() {
    echo "== rust cpu tests (toolkit-independent crates)"
    cargo test --locked -p apxinf-core -p apxinf-cpu -p apxinf-loader -p apxinf-model -p apxinf-tokenizer --lib -- --test-threads=1

    echo "== apxinf-musa device-free integration tests"
    cargo test --locked -p apxinf-musa --test arch_gate --test backend_parity --test vendor_tree --test kernel_specializations -- --test-threads=1

    echo "== apxinf-model CPU integration tests"
    cargo test --locked -p apxinf-model --test decision_api_compat --test unified_llm_input -- --test-threads=1

    if toolkit_available; then
        run_counted_tests "apxinf-musa runtime host tests" \
            cargo test --locked -p apxinf-musa --lib -- --test-threads=1
        run_counted_tests "apxinf-model musa_pi05 tests" \
            cargo test --locked -p apxinf-model --features musa --lib musa_pi05:: -- --test-threads=1
    else
        echo "== skipping MUSA runtime host tests: no toolkit (their test binaries link musart/mublas)"
    fi
}

run_python_tests() {
    if ! "$python_bin" -c 'import pytest' >/dev/null 2>&1; then
        echo "pytest is not importable from $python_bin; install the test extra first" >&2
        exit 2
    fi

    echo "== python/apxinf tests"
    "$python_bin" -m pytest -q -p no:cacheprovider python/apxinf/tests

    # test_pi05_openpi_websocket.py imports openpi_client at module scope; the
    # repository does not install that package, so the file is excluded here.
    # tests/audio_serving runs a real apxinf-audio-serve binary with no skip
    # guard; audio-serving.yml builds that binary and owns those tests.
    echo "== top-level tests (openpi-client and audio-serving binaries excluded)"
    "$python_bin" -m pytest -q -p no:cacheprovider \
        tests --ignore=tests/test_pi05_openpi_websocket.py --ignore=tests/audio_serving

    echo "== reference and GR00T contract tests"
    # Both reference trees ship a top-level `torch_gold` package; one pytest
    # process would let the first one shadow the other. Run them separately.
    "$python_bin" -m pytest -q -p no:cacheprovider scripts/gr00t/tests
    "$python_bin" -m pytest -q -p no:cacheprovider python/apxinf_ref/pi05/tests
    "$python_bin" -m pytest -q -p no:cacheprovider python/apxinf_ref/GR00T-N1.7-LIBERO/tests
}

case "$stage" in
    repo-checks) run_repo_checks ;;
    rust-checks) run_rust_checks ;;
    rust-tests) run_rust_tests ;;
    python-tests) run_python_tests ;;
    all)
        run_repo_checks
        run_rust_checks
        run_rust_tests
        run_python_tests
        ;;
    *)
        echo "unknown command: $stage" >&2
        usage >&2
        exit 2
        ;;
esac
