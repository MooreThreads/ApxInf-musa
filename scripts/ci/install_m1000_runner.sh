#!/usr/bin/env bash
# Install the M1000 GitHub Actions runner as a dedicated system user.
#
# Run as root. The registration token is read from a file and never logged.
# Assets are seeded separately by scripts/ci/seed_m1000_assets.sh.
#
# Usage:
#   scripts/ci/install_m1000_runner.sh \
#     --runner-version 2.334.0 --token-file /root/runner-token
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

USER_NAME=apxinf-ci
ROOT=/srv/apxinf-ci
REPO=${REPO:-MooreThreads/ApxInf-musa}
RUNNER_NAME=m1000-mp22-01
RUNNER_VERSION=${RUNNER_VERSION:-}
TOKEN_FILE=${RUNNER_TOKEN_FILE:-}
RUST_TOOLCHAIN=${RUST_TOOLCHAIN:-1.99.0}

usage() {
    sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while (($#)); do
    case "$1" in
        --user) USER_NAME=${2:-}; shift 2 ;;
        --root) ROOT=${2:-}; shift 2 ;;
        --repo) REPO=${2:-}; shift 2 ;;
        --name) RUNNER_NAME=${2:-}; shift 2 ;;
        --runner-version) RUNNER_VERSION=${2:-}; shift 2 ;;
        --token-file) TOKEN_FILE=${2:-}; shift 2 ;;
        --rust-toolchain) RUST_TOOLCHAIN=${2:-}; shift 2 ;;
        -h | --help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument '$1'" >&2; usage >&2; exit 2 ;;
    esac
done

[[ "$ROOT" == /* && "$ROOT" != "/" ]] || {
    echo "ERROR: --root must be an absolute path other than /" >&2
    exit 2
}
[[ $EUID -eq 0 ]] || {
    echo "ERROR: run as root" >&2
    exit 2
}
[[ -n "$RUNNER_VERSION" ]] || {
    echo "ERROR: --runner-version is required (pin, do not use latest)" >&2
    exit 2
}
[[ -n "$TOKEN_FILE" && -f "$TOKEN_FILE" ]] || {
    echo "ERROR: --token-file is required and must exist" >&2
    exit 2
}

for command in systemctl curl tar sha256sum rsync sudo python3.10; do
    command -v "$command" >/dev/null 2>&1 || {
        echo "ERROR: missing command: $command" >&2
        exit 2
    }
done
command -v mthreads-gmi >/dev/null 2>&1 || {
    echo "ERROR: mthreads-gmi not found" >&2
    exit 2
}
[[ -x /usr/local/musa/bin/mcc ]] || {
    echo "ERROR: /usr/local/musa/bin/mcc not found" >&2
    exit 2
}
curl -fsSI https://github.com >/dev/null || {
    echo "ERROR: cannot reach https://github.com" >&2
    exit 2
}
# Do not probe api.github.com with curl: unauthenticated requests may be
# rate-limited or blocked by a proxy even though `gh` and the runner's
# token-authenticated registration work. The runner connects to github.com.
free_gb=$(df -Pk / | awk 'NR == 2 { print int($4 / 1024 / 1024) }')
((free_gb >= 100)) || {
    echo "ERROR: need at least 100 GiB free on /; found ${free_gb} GiB" >&2
    exit 2
}

if ! id "$USER_NAME" >/dev/null 2>&1; then
    install -d -m 755 "$ROOT"
    useradd --system --create-home --home-dir "$ROOT/home" --shell /bin/bash "$USER_NAME"
fi
for group in video render; do
    if getent group "$group" >/dev/null 2>&1; then
        usermod -aG "$group" "$USER_NAME"
    fi
done

install -d -o "$USER_NAME" -g "$USER_NAME" \
    "$ROOT"/{runner,_work,home,venv,assets,perf,target,target/wheel,tools}
chown "$USER_NAME":"$USER_NAME" "$ROOT"
chmod 750 "$ROOT" "$ROOT/home" "$ROOT/assets"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
case "$(uname -m)" in
    x86_64 | amd64) runner_arch=x64 ;;
    aarch64 | arm64) runner_arch=arm64 ;;
    armv7l | armv6l) runner_arch=arm ;;
    *)
        echo "ERROR: unsupported runner architecture: $(uname -m)" >&2
        exit 2
        ;;
esac
name="actions-runner-linux-$runner_arch-$RUNNER_VERSION.tar.gz"
base="https://github.com/actions/runner/releases/download/v$RUNNER_VERSION"
curl -fsSL -o "$tmp/$name" "$base/$name"
if curl -fsSL -o "$tmp/$name.sha256" "$base/$name.sha256" 2>/dev/null; then
    (cd "$tmp" && sha256sum -c "$name.sha256")
else
    echo "WARNING: no .sha256 asset published for runner $RUNNER_VERSION; computed $(sha256sum "$tmp/$name" | awk '{print $1}')" >&2
fi
TOKEN=$(tr -d '\r\n' <"$TOKEN_FILE")
[[ -n "$TOKEN" ]] || {
    echo "ERROR: registration token is empty" >&2
    exit 2
}

rm -rf "$ROOT/runner"
install -d -o "$USER_NAME" -g "$USER_NAME" "$ROOT/runner"
tar -xzf "$tmp/$name" -C "$ROOT/runner"
chown -R "$USER_NAME":"$USER_NAME" "$ROOT/runner"
sudo -u "$USER_NAME" env HOME="$ROOT/home" \
    "$ROOT/runner/config.sh" --unattended --replace \
    --url "https://github.com/$REPO" --token "$TOKEN" \
    --name "$RUNNER_NAME" --labels musa-mp22,m1000 --work "$ROOT/_work"

cat >"$ROOT/runner/.env" <<EOF
MUSA_PATH=/usr/local/musa
APXINF_MUSA_ARCH=mp_22
LD_LIBRARY_PATH=/usr/local/musa/lib
CARGO_TERM_COLOR=always
CARGO_TARGET_DIR=$ROOT/target
APXINF_PERF_ROOT=$ROOT/perf
APXINF_PERF_ASSETS=$ROOT/assets
PYTHON=$ROOT/venv/bin/python
PATH=$ROOT/venv/bin:$ROOT/home/.cargo/bin:/usr/local/musa/bin:/usr/local/bin:/usr/bin:/bin
HOME=$ROOT/home
EOF
chown "$USER_NAME":"$USER_NAME" "$ROOT/runner/.env"
chmod 600 "$ROOT/runner/.env"

sudo -u "$USER_NAME" env HOME="$ROOT/home" RUSTUP_HOME="$ROOT/home/.rustup" \
    CARGO_HOME="$ROOT/home/.cargo" \
    bash -lc "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain $RUST_TOOLCHAIN"

sudo -u "$USER_NAME" python3.10 -m venv "$ROOT/venv"
sudo -u "$USER_NAME" "$ROOT/venv/bin/python" -m pip install -U pip
sudo -u "$USER_NAME" "$ROOT/venv/bin/python" -m pip install \
    -r "$repo_root/scripts/ci/requirements-m1000-runner.txt"

(
    cd "$ROOT/runner"
    ./svc.sh install "$USER_NAME"
    ./svc.sh start
)

echo
echo "runner registered as $RUNNER_NAME ($USER_NAME), labels musa-mp22,m1000"
echo "next:"
echo "  1. seed assets: sudo scripts/ci/seed_m1000_assets.sh"
echo "  2. check host:  sudo -u $USER_NAME env \$(cat $ROOT/runner/.env) bash scripts/ci/check_m1000_host.sh"
echo "  3. verify:      gh api repos/$REPO/actions/runners --jq '.runners[] | {name,status,labels}'"
echo "  4. dispatch:    gh workflow run musa-device.yml -f mode=smoke"
