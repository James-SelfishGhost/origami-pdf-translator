#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
OS_RELEASE_FILE="${ORIGAMI_PDF_OS_RELEASE_FILE:-/etc/os-release}"
SYSTEM_PACKAGES=(uv fontconfig xdg-utils libglvnd-glx glib2)

fail() {
    printf 'Installer error: %s\n' "$1" >&2
    exit 1
}

step() {
    printf '\n[%s/6] %s\n' "$1" "$2"
}

read_os_id() {
    local key value
    while IFS='=' read -r key value; do
        if [[ "$key" == "ID" ]]; then
            value="${value#\"}"
            value="${value%\"}"
            value="${value#\'}"
            value="${value%\'}"
            printf '%s\n' "$value"
            return 0
        fi
    done < "$OS_RELEASE_FILE"
    return 1
}

on_error() {
    local status=$?
    printf '\nInstallation failed at line %s. Nothing in runs/ or .env was removed.\n' \
        "${BASH_LINENO[0]}" >&2
    exit "$status"
}
trap on_error ERR

step 1 "Checking the extracted project and Fedora host"
[[ "$EUID" -ne 0 ]] || fail "run this as your normal user, not as root. The script uses sudo only for Fedora packages."
[[ -f "$PROJECT_ROOT/pyproject.toml" ]] || fail "pyproject.toml is missing. Keep install.sh in the extracted project folder."
[[ -f "$PROJECT_ROOT/uv.lock" ]] || fail "uv.lock is missing. Use the complete project archive."
[[ -d "$PROJECT_ROOT/src/origami_pdf" ]] || fail "src/origami_pdf is missing. Use the complete project archive."
[[ -r "$OS_RELEASE_FILE" ]] || fail "cannot read $OS_RELEASE_FILE."
[[ "$(uname -s)" == "Linux" ]] || fail "this installer supports Fedora Linux only."
[[ "$(uname -m)" == "x86_64" ]] || fail "this installer supports Fedora x86_64 only."
[[ "$(read_os_id)" == "fedora" ]] || fail "this installer supports Fedora Linux only."

step 2 "Installing minimal Fedora packages"
command -v dnf >/dev/null 2>&1 || fail "dnf is unavailable."
command -v sudo >/dev/null 2>&1 || fail "sudo is unavailable. Install ${SYSTEM_PACKAGES[*]} as root, then rerun this script."
sudo dnf install -y "${SYSTEM_PACKAGES[@]}"
command -v uv >/dev/null 2>&1 || fail "Fedora installed packages, but uv is still unavailable."

step 3 "Installing managed Python 3.12 and the locked core"
cd "$PROJECT_ROOT"
uv python install 3.12
uv sync --frozen --no-dev --python 3.12

step 4 "Recording the CPU host baseline"
mkdir -p "$PROJECT_ROOT/.origami-pdf"
"$PROJECT_ROOT/.venv/bin/origami-pdf" probe-platform \
    --backend cpu \
    --uv-lock "$PROJECT_ROOT/uv.lock" \
    --output "$PROJECT_ROOT/.origami-pdf/platform.cpu.json" \
    >/dev/null

step 5 "Installing YomiToku with Linux CPU-only PyTorch wheels"
printf '%s\n' \
    'License notice: YomiToku and its model weights are separate CC BY-NC-SA 4.0 software.' \
    'Commercial and third-party output use may require an upstream license:' \
    'https://github.com/kotaro-kinoshita/yomitoku/blob/main/docs/commercial_use_guideline.en.md'
uv sync --frozen --no-dev --python 3.12 --extra ocr-yomitoku
"$PROJECT_ROOT/.venv/bin/python" - <<'PY'
from importlib import metadata

import torch
import yomitoku

cuda_packages = sorted(
    distribution.metadata["Name"]
    for distribution in metadata.distributions()
    if (distribution.metadata["Name"] or "").lower().startswith("nvidia-")
)
if cuda_packages:
    raise SystemExit(f"unexpected CUDA packages installed: {', '.join(cuda_packages)}")
if torch.version.cuda is not None:
    raise SystemExit(f"expected CPU-only PyTorch, found CUDA runtime {torch.version.cuda}")
print(f"PyTorch: {torch.__version__} (CPU-only)")
print(f"YomiToku: {metadata.version('yomitoku')}")
PY
"$PROJECT_ROOT/.venv/bin/origami-pdf" --help >/dev/null

step 6 "Finishing local configuration"
chmod u+x "$PROJECT_ROOT/install.sh" "$PROJECT_ROOT/launch.sh"
if [[ ! -f "$PROJECT_ROOT/.env" && -t 0 ]]; then
    printf 'OpenRouter API key (press Enter to configure it later): '
    IFS= read -r -s api_key
    printf '\n'
    if [[ -n "$api_key" ]]; then
        umask 077
        printf 'OPENROUTER_API_KEY=%s\n' "$api_key" > "$PROJECT_ROOT/.env"
        printf 'Saved the key in the private .env file.\n'
    fi
fi

printf '\nInstallation complete.\n'
printf 'Start the application with: %s/launch.sh\n' "$PROJECT_ROOT"
printf 'Host report: %s/.origami-pdf/platform.cpu.json\n' "$PROJECT_ROOT"
printf 'YomiToku model weights download only when OCR first needs them.\n'
