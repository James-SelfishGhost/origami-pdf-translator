#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'

REPOSITORY="James-SelfishGhost/origami-pdf-translator"
UV_INSTALL_VERSION="0.12.5"
INSTALL_ROOT="${ORIGAMI_PDF_INSTALL_ROOT:-${XDG_DATA_HOME:-$HOME/.local/share}/origami-pdf-translator}"
BIN_DIR="${ORIGAMI_PDF_BIN_DIR:-$HOME/.local/bin}"
CONFIG_DIR="${ORIGAMI_PDF_CONFIG_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/origami-pdf-translator}"
DOWNLOAD_DIR="${ORIGAMI_PDF_DOWNLOAD_DIR:-$INSTALL_ROOT/downloads}"
VERSIONS_DIR="$INSTALL_ROOT/versions"
CURRENT_LINK="$INSTALL_ROOT/current"
CURRENT_VERSION_FILE="$INSTALL_ROOT/current-version"
OS_RELEASE_FILE="${ORIGAMI_PDF_OS_RELEASE_FILE:-/etc/os-release}"
FEDORA_PACKAGES=(uv curl tar fontconfig xdg-utils libglvnd-glx glib2)

SCRIPT_SOURCE="${BASH_SOURCE[0]:-}"
PROJECT_ROOT=""
if [[ -n "$SCRIPT_SOURCE" && -f "$SCRIPT_SOURCE" ]]; then
    PROJECT_ROOT="$(cd -- "$(dirname -- "$SCRIPT_SOURCE")" && pwd -P)"
fi

fail() {
    printf 'Installer error: %s\n' "$1" >&2
    exit 1
}

step() {
    printf '\n[%s/6] %s\n' "$1" "$2"
}

on_error() {
    local status=$?
    printf '\nInstallation failed at line %s. Existing runs, configuration, and installed versions were not removed.\n' \
        "${BASH_LINENO[0]}" >&2
    exit "$status"
}
trap on_error ERR

usage() {
    cat <<'EOF'
Usage: install.sh [--check | --update]

With no option, install the latest GitHub release when the script is piped to
Bash, or install the extracted source archive containing this script.

  --check   Check GitHub for a newer stable release without installing it.
  --update  Install the latest stable release when it differs from this install.
  --help    Show this help.
EOF
}

validate_release_tag() {
    [[ "$1" =~ ^v[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]] || \
        fail "GitHub returned an invalid release tag: $1"
}

latest_release_tag() {
    if [[ -n "${ORIGAMI_PDF_RELEASE_TAG:-}" ]]; then
        validate_release_tag "$ORIGAMI_PDF_RELEASE_TAG"
        printf '%s\n' "$ORIGAMI_PDF_RELEASE_TAG"
        return 0
    fi

    command -v curl >/dev/null 2>&1 || fail "curl is required to check GitHub releases."
    local effective_url tag
    effective_url="$(
        curl --proto '=https' --tlsv1.2 -fsSL \
            -o /dev/null \
            -w '%{url_effective}' \
            "https://github.com/$REPOSITORY/releases/latest"
    )"
    tag="${effective_url##*/}"
    validate_release_tag "$tag"
    printf '%s\n' "$tag"
}

require_managed_install() {
    [[ -f "$CURRENT_VERSION_FILE" ]] || \
        fail "no managed install was found at $INSTALL_ROOT. Run the one-command installer first."
}

install_release_from_github() {
    local tag="$1"
    validate_release_tag "$tag"
    command -v curl >/dev/null 2>&1 || fail "curl is required to download the release."
    command -v tar >/dev/null 2>&1 || fail "tar is required to unpack the release."

    local archive release_dir
    archive="$DOWNLOAD_DIR/origami-pdf-translator-$tag.tar.gz"
    release_dir="$VERSIONS_DIR/$tag"
    mkdir -p "$DOWNLOAD_DIR" "$VERSIONS_DIR" "$release_dir"
    chmod 700 "$INSTALL_ROOT" "$DOWNLOAD_DIR" "$VERSIONS_DIR"

    printf 'Downloading %s from GitHub...\n' "$tag"
    curl --proto '=https' --tlsv1.2 -fL --retry 3 \
        -o "$archive.part" \
        "https://github.com/$REPOSITORY/archive/refs/tags/$tag.tar.gz"
    mv "$archive.part" "$archive"
    tar -xzf "$archive" --strip-components=1 -C "$release_dir"

    [[ -f "$release_dir/install.sh" ]] || fail "the release archive has no install.sh."
    [[ -f "$release_dir/pyproject.toml" ]] || fail "the release archive has no pyproject.toml."
    [[ -f "$release_dir/uv.lock" ]] || fail "the release archive has no uv.lock."

    ORIGAMI_PDF_MANAGED_INSTALL=1 \
    ORIGAMI_PDF_RELEASE_TAG="$tag" \
    ORIGAMI_PDF_INSTALL_ROOT="$INSTALL_ROOT" \
    ORIGAMI_PDF_BIN_DIR="$BIN_DIR" \
    ORIGAMI_PDF_CONFIG_DIR="$CONFIG_DIR" \
    ORIGAMI_PDF_DOWNLOAD_DIR="$DOWNLOAD_DIR" \
        bash "$release_dir/install.sh" --install-release
}

check_for_update() {
    require_managed_install
    local current latest
    current="$(<"$CURRENT_VERSION_FILE")"
    validate_release_tag "$current"
    latest="$(latest_release_tag)"
    if [[ "$current" == "$latest" ]]; then
        printf 'Origami PDF Translator is up to date (%s).\n' "$current"
        return 0
    fi
    printf 'Update available: %s -> %s\n' "$current" "$latest"
}

update_install() {
    require_managed_install
    local current latest
    current="$(<"$CURRENT_VERSION_FILE")"
    validate_release_tag "$current"
    latest="$(latest_release_tag)"
    if [[ "$current" == "$latest" ]]; then
        printf 'Origami PDF Translator is already up to date (%s).\n' "$current"
        return 0
    fi
    printf 'Updating Origami PDF Translator from %s to %s.\n' "$current" "$latest"
    install_release_from_github "$latest"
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

validate_source_archive() {
    [[ -n "$PROJECT_ROOT" ]] || fail "the installer source path could not be resolved."
    [[ -f "$PROJECT_ROOT/pyproject.toml" ]] || fail "pyproject.toml is missing. Use the complete project archive."
    [[ -f "$PROJECT_ROOT/uv.lock" ]] || fail "uv.lock is missing. Use the complete project archive."
    [[ -d "$PROJECT_ROOT/src/origami_pdf" ]] || fail "src/origami_pdf is missing. Use the complete project archive."
}

install_uv_on_macos() {
    if command -v uv >/dev/null 2>&1; then
        return 0
    fi

    command -v curl >/dev/null 2>&1 || fail "curl is required to install uv."
    mkdir -p "$DOWNLOAD_DIR"
    local uv_installer="$DOWNLOAD_DIR/uv-$UV_INSTALL_VERSION-install.sh"
    curl --proto '=https' --tlsv1.2 -fsSL \
        -o "$uv_installer" \
        "https://astral.sh/uv/$UV_INSTALL_VERSION/install.sh"
    UV_NO_MODIFY_PATH=1 sh "$uv_installer"
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    command -v uv >/dev/null 2>&1 || \
        fail "uv $UV_INSTALL_VERSION was installed, but its executable was not found."
}

write_managed_wrappers() {
    local run_root="$INSTALL_ROOT/data/runs"
    mkdir -p "$BIN_DIR" "$CONFIG_DIR" "$run_root"
    chmod 700 "$INSTALL_ROOT" "$CONFIG_DIR" "$INSTALL_ROOT/data" "$run_root"

    {
        printf '#!/usr/bin/env bash\nset -Eeuo pipefail\n'
        printf 'export ORIGAMI_PDF_RUN_ROOT=%q\n' "$run_root"
        printf 'exec %q "$@"\n' "$CURRENT_LINK/launch.sh"
    } > "$BIN_DIR/origami-pdf-translator"
    {
        printf '#!/usr/bin/env bash\nset -Eeuo pipefail\n'
        printf 'exec %q "$@"\n' "$CURRENT_LINK/.venv/bin/origami-pdf"
    } > "$BIN_DIR/origami-pdf"
    {
        printf '#!/usr/bin/env bash\nset -Eeuo pipefail\n'
        printf 'export ORIGAMI_PDF_INSTALL_ROOT=%q\n' "$INSTALL_ROOT"
        printf 'export ORIGAMI_PDF_BIN_DIR=%q\n' "$BIN_DIR"
        printf 'export ORIGAMI_PDF_CONFIG_DIR=%q\n' "$CONFIG_DIR"
        printf 'export ORIGAMI_PDF_DOWNLOAD_DIR=%q\n' "$DOWNLOAD_DIR"
        printf 'if [[ $# -eq 0 ]]; then\n    set -- --update\nfi\n'
        printf 'exec %q "$@"\n' "$CURRENT_LINK/install.sh"
    } > "$BIN_DIR/origami-pdf-update"
    chmod u+x \
        "$BIN_DIR/origami-pdf-translator" \
        "$BIN_DIR/origami-pdf" \
        "$BIN_DIR/origami-pdf-update"
}

install_source_archive() {
    local managed_install="$1"
    validate_source_archive
    [[ "$EUID" -ne 0 ]] || fail "run this as your normal user, not as root."

    local system machine platform_name
    system="$(uname -s)"
    machine="$(uname -m)"
    if [[ "$system" == "Linux" ]]; then
        [[ "$machine" == "x86_64" ]] || fail "the Fedora installer supports x86_64 only."
        [[ -r "$OS_RELEASE_FILE" ]] || fail "cannot read $OS_RELEASE_FILE."
        [[ "$(read_os_id)" == "fedora" ]] || fail "Linux installation currently supports Fedora only."
        platform_name="Fedora Linux x86_64"
    elif [[ "$system" == "Darwin" ]]; then
        [[ "$machine" == "arm64" ]] || fail "the macOS installer supports Apple Silicon only."
        platform_name="macOS Apple Silicon"
    else
        fail "supported installers are Fedora x86_64 and macOS Apple Silicon."
    fi

    step 1 "Checking the project archive and $platform_name host"

    step 2 "Installing platform requirements"
    if [[ "$system" == "Linux" ]]; then
        command -v dnf >/dev/null 2>&1 || fail "dnf is unavailable."
        command -v sudo >/dev/null 2>&1 || \
            fail "sudo is unavailable. Install ${FEDORA_PACKAGES[*]} as root, then rerun this script."
        sudo dnf install -y "${FEDORA_PACKAGES[@]}"
        command -v uv >/dev/null 2>&1 || fail "Fedora installed packages, but uv is still unavailable."
    else
        install_uv_on_macos
    fi

    step 3 "Installing managed Python 3.12 and the locked core"
    cd "$PROJECT_ROOT"
    uv python install 3.12
    uv sync --frozen --no-dev --python 3.12

    local report_root run_root config_file
    if [[ "$managed_install" == "1" ]]; then
        report_root="$INSTALL_ROOT/data/.origami-pdf"
        run_root="$INSTALL_ROOT/data/runs"
        config_file="$CONFIG_DIR/.env"
    else
        report_root="$PROJECT_ROOT/.origami-pdf"
        run_root="$PROJECT_ROOT/runs"
        config_file="$PROJECT_ROOT/.env"
    fi

    step 4 "Recording the CPU host baseline"
    mkdir -p "$report_root" "$run_root"
    "$PROJECT_ROOT/.venv/bin/origami-pdf" probe-platform \
        --backend cpu \
        --uv-lock "$PROJECT_ROOT/uv.lock" \
        --output "$report_root/platform.cpu.json" \
        >/dev/null

    step 5 "Installing YomiToku for the locked CPU path"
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
    raise SystemExit(f"expected a non-CUDA PyTorch build, found CUDA runtime {torch.version.cuda}")
print(f"PyTorch: {torch.__version__} (no CUDA runtime)")
print(f"YomiToku: {metadata.version('yomitoku')}")
PY
    "$PROJECT_ROOT/.venv/bin/origami-pdf" --help >/dev/null

    step 6 "Finishing local configuration"
    chmod u+x "$PROJECT_ROOT/install.sh" "$PROJECT_ROOT/launch.sh"
    if [[ "$managed_install" == "1" ]]; then
        mkdir -p "$CONFIG_DIR"
        if [[ ! -e "$PROJECT_ROOT/.env" && ! -L "$PROJECT_ROOT/.env" ]]; then
            ln -s "$config_file" "$PROJECT_ROOT/.env"
        fi
    fi
    if [[ ! -f "$config_file" && -t 0 ]]; then
        printf 'OpenRouter API key (press Enter to configure it later): '
        IFS= read -r -s api_key
        printf '\n'
        if [[ -n "$api_key" ]]; then
            umask 077
            printf 'OPENROUTER_API_KEY=%s\n' "$api_key" > "$config_file"
            printf 'Saved the key in %s.\n' "$config_file"
        fi
    fi

    if [[ "$managed_install" == "1" ]]; then
        local release_tag="${ORIGAMI_PDF_RELEASE_TAG:-}"
        validate_release_tag "$release_tag"
        printf '%s\n' "$release_tag" > "$PROJECT_ROOT/.origami-pdf-release"
        ln -sfn "$PROJECT_ROOT" "$CURRENT_LINK"
        write_managed_wrappers
        printf '%s\n' "$release_tag" > "$CURRENT_VERSION_FILE.part"
        mv "$CURRENT_VERSION_FILE.part" "$CURRENT_VERSION_FILE"
    fi

    printf '\nInstallation complete.\n'
    if [[ "$managed_install" == "1" ]]; then
        printf 'Start the application with: %s/origami-pdf-translator\n' "$BIN_DIR"
        printf 'Check for and install updates with: %s/origami-pdf-update\n' "$BIN_DIR"
        if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
            printf 'Add %s to PATH, or use the full commands shown above.\n' "$BIN_DIR"
        fi
    else
        printf 'Start the application with: %s/launch.sh\n' "$PROJECT_ROOT"
    fi
    printf 'Host report: %s/platform.cpu.json\n' "$report_root"
    printf 'YomiToku model weights download only when OCR first needs them.\n'
}

mode="install"
case "${1:-}" in
    "") ;;
    --check) mode="check" ;;
    --update) mode="update" ;;
    --install-release)
        [[ "${ORIGAMI_PDF_MANAGED_INSTALL:-0}" == "1" ]] || fail "--install-release is an internal managed-install option."
        mode="install-release"
        ;;
    --help|-h)
        usage
        exit 0
        ;;
    *)
        usage >&2
        fail "unknown option: $1"
        ;;
esac
[[ $# -le 1 ]] || fail "too many arguments."

case "$mode" in
    check)
        check_for_update
        ;;
    update)
        update_install
        ;;
    install-release)
        install_source_archive 1
        ;;
    install)
        if [[ -n "$PROJECT_ROOT" && -f "$PROJECT_ROOT/pyproject.toml" ]]; then
            install_source_archive 0
        else
            install_release_from_github "$(latest_release_tag)"
        fi
        ;;
esac
