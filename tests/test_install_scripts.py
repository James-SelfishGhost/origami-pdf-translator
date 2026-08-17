from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _copy_script(name: str, destination: Path) -> Path:
    path = destination / name
    shutil.copy2(PROJECT_ROOT / name, path)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _prepare_source_tree(destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    _copy_script("install.sh", destination)
    _copy_script("launch.sh", destination)
    shutil.copy2(PROJECT_ROOT / "pyproject.toml", destination / "pyproject.toml")
    shutil.copy2(PROJECT_ROOT / "uv.lock", destination / "uv.lock")
    (destination / "src" / "origami_pdf").mkdir(parents=True)
    return destination


def _write_fake_uv(fake_bin: Path) -> None:
    _write_executable(
        fake_bin / "uv",
        """#!/usr/bin/env bash
set -euo pipefail
printf 'uv' >> "$COMMAND_LOG"
printf ' <%s>' "$@" >> "$COMMAND_LOG"
printf '\n' >> "$COMMAND_LOG"
if [[ "${1:-}" == "sync" ]]; then
  mkdir -p "$PWD/.venv/bin"
  cat > "$PWD/.venv/bin/origami-pdf" <<'APP'
#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "probe-platform" ]]; then
  output=""
  while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--output" ]]; then
      output="$2"
      shift 2
    else
      shift
    fi
  done
  printf '{}\n' > "$output"
fi
APP
  cat > "$PWD/.venv/bin/python" <<'PYTHON'
#!/usr/bin/env bash
cat >/dev/null
printf 'PyTorch: 2.9.1 (no CUDA runtime)\n'
printf 'YomiToku: 0.14.0\n'
PYTHON
  chmod u+x "$PWD/.venv/bin/origami-pdf" "$PWD/.venv/bin/python"
fi
""",
    )


def _base_environment(
    *,
    fake_bin: Path,
    command_log: Path,
    os_release: Path | None = None,
) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "COMMAND_LOG": str(command_log),
            "PATH": f"{fake_bin}:/usr/bin:/bin",
        }
    )
    if os_release is not None:
        environment["ORIGAMI_PDF_OS_RELEASE_FILE"] = str(os_release)
    return environment


def _write_fake_uname(fake_bin: Path, *, system: str, machine: str) -> None:
    _write_executable(
        fake_bin / "uname",
        f"""#!/usr/bin/env bash
case "${{1:-}}" in
  -s) printf '{system}\n' ;;
  -m) printf '{machine}\n' ;;
  *) exit 2 ;;
esac
""",
    )


def test_shell_script_syntax() -> None:
    for name in (Path("install.sh"), Path("launch.sh")):
        result = subprocess.run(
            ["bash", "-n", str(PROJECT_ROOT / name)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"{name}: {result.stderr}"


def test_installer_help_lists_update_modes() -> None:
    result = subprocess.run(
        ["bash", str(PROJECT_ROOT / "install.sh"), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "--check" in result.stdout
    assert "--update" in result.stdout


def test_launch_requires_completed_install(tmp_path: Path) -> None:
    launch = _copy_script("launch.sh", tmp_path)

    result = subprocess.run(
        [str(launch)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "Run ./install.sh first" in result.stderr


def test_launch_opens_workbench_for_configured_run_root(tmp_path: Path) -> None:
    launch = _copy_script("launch.sh", tmp_path)
    app = tmp_path / ".venv" / "bin" / "origami-pdf"
    app.parent.mkdir(parents=True)
    capture = tmp_path / "capture.txt"
    managed_runs = tmp_path / "shared data" / "runs"
    _write_executable(
        app,
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$PWD" > "$CAPTURE"
printf '<%s>\n' "$@" >> "$CAPTURE"
""",
    )
    environment = os.environ.copy()
    environment.update(
        {
            "CAPTURE": str(capture),
            "OPENROUTER_API_KEY": "test-only",
            "ORIGAMI_PDF_PORT": "8123",
            "ORIGAMI_PDF_RUN_ROOT": str(managed_runs),
        }
    )

    result = subprocess.run(
        [str(launch)],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.returncode == 0, result.stderr
    assert capture.read_text(encoding="utf-8").splitlines() == [
        str(tmp_path),
        "<serve>",
        "<--run-root>",
        f"<{managed_runs}>",
        "<--port>",
        "<8123>",
        "<--open>",
    ]


def test_fedora_installer_sets_up_locked_cpu_environment(tmp_path: Path) -> None:
    source = _prepare_source_tree(tmp_path / "source")
    os_release = tmp_path / "os-release"
    os_release.write_text('ID="fedora"\nVERSION_ID="44"\n', encoding="utf-8")
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    command_log = tmp_path / "commands.log"
    _write_fake_uname(fake_bin, system="Linux", machine="x86_64")
    _write_executable(fake_bin / "sudo", "#!/usr/bin/env bash\nexec \"$@\"\n")
    _write_executable(
        fake_bin / "dnf",
        """#!/usr/bin/env bash
printf 'dnf' >> "$COMMAND_LOG"
printf ' <%s>' "$@" >> "$COMMAND_LOG"
printf '\n' >> "$COMMAND_LOG"
""",
    )
    _write_fake_uv(fake_bin)
    environment = _base_environment(
        fake_bin=fake_bin,
        command_log=command_log,
        os_release=os_release,
    )

    result = subprocess.run(
        [str(source / "install.sh")],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.returncode == 0, result.stderr
    commands = command_log.read_text(encoding="utf-8")
    assert "dnf <install> <-y> <uv> <curl> <tar> <fontconfig>" in commands
    assert "<xdg-utils> <libglvnd-glx> <glib2>" in commands
    assert "uv <python> <install> <3.12>" in commands
    assert "uv <sync> <--frozen> <--no-dev> <--python> <3.12>" in commands
    assert (
        "uv <sync> <--frozen> <--no-dev> <--python> <3.12> <--extra> <ocr-yomitoku>"
    ) in commands
    assert (source / ".origami-pdf" / "platform.cpu.json").is_file()
    assert "Installation complete" in result.stdout
    assert "no CUDA runtime" in result.stdout


def test_macos_apple_silicon_installer_uses_locked_native_wheels(
    tmp_path: Path,
) -> None:
    source = _prepare_source_tree(tmp_path / "source")
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    command_log = tmp_path / "commands.log"
    _write_fake_uname(fake_bin, system="Darwin", machine="arm64")
    _write_fake_uv(fake_bin)
    environment = _base_environment(fake_bin=fake_bin, command_log=command_log)

    result = subprocess.run(
        [str(source / "install.sh")],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.returncode == 0, result.stderr
    commands = command_log.read_text(encoding="utf-8")
    assert "uv <python> <install> <3.12>" in commands
    assert (
        "uv <sync> <--frozen> <--no-dev> <--python> <3.12> <--extra> <ocr-yomitoku>"
    ) in commands
    assert "dnf" not in commands
    assert "macOS Apple Silicon" in result.stdout
    assert (source / ".origami-pdf" / "platform.cpu.json").is_file()


def test_managed_stdin_install_and_explicit_update_check(tmp_path: Path) -> None:
    archive_source = _prepare_source_tree(
        tmp_path / "archive" / "origami-pdf-translator-0.1.0"
    )
    archive = tmp_path / "origami-pdf-translator-v0.1.0.tar.gz"
    with tarfile.open(archive, "w:gz") as output:
        output.add(archive_source, arcname=archive_source.name)

    os_release = tmp_path / "os-release"
    os_release.write_text("ID=fedora\n", encoding="utf-8")
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    command_log = tmp_path / "commands.log"
    _write_fake_uname(fake_bin, system="Linux", machine="x86_64")
    _write_executable(fake_bin / "sudo", "#!/usr/bin/env bash\nexec \"$@\"\n")
    _write_executable(fake_bin / "dnf", "#!/usr/bin/env bash\nexit 0\n")
    _write_fake_uv(fake_bin)
    _write_executable(
        fake_bin / "curl",
        """#!/usr/bin/env bash
set -euo pipefail
url="${!#}"
case "$url" in
  */releases/latest)
    printf 'https://github.com/James-SelfishGhost/origami-pdf-translator/releases/tag/v0.1.0'
    ;;
  */archive/refs/tags/*.tar.gz)
    output=""
    while [[ $# -gt 0 ]]; do
      if [[ "$1" == "-o" ]]; then
        output="$2"
        shift 2
      else
        shift
      fi
    done
    cp "$FAKE_ARCHIVE" "$output"
    ;;
  *)
    printf 'unexpected curl request\n' >&2
    exit 2
    ;;
esac
""",
    )

    install_root = tmp_path / "managed install"
    bin_dir = tmp_path / "bin"
    config_dir = tmp_path / "config"
    environment = _base_environment(
        fake_bin=fake_bin,
        command_log=command_log,
        os_release=os_release,
    )
    environment.update(
        {
            "FAKE_ARCHIVE": str(archive),
            "ORIGAMI_PDF_INSTALL_ROOT": str(install_root),
            "ORIGAMI_PDF_BIN_DIR": str(bin_dir),
            "ORIGAMI_PDF_CONFIG_DIR": str(config_dir),
        }
    )

    result = subprocess.run(
        ["bash"],
        input=(PROJECT_ROOT / "install.sh").read_text(encoding="utf-8"),
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.returncode == 0, result.stderr
    assert (install_root / "current-version").read_text(encoding="utf-8") == "v0.1.0\n"
    assert (install_root / "current").resolve() == install_root / "versions" / "v0.1.0"
    assert (install_root / "data" / ".origami-pdf" / "platform.cpu.json").is_file()
    assert (install_root / "current" / ".env").is_symlink()
    for command in ("origami-pdf-translator", "origami-pdf", "origami-pdf-update"):
        assert os.access(bin_dir / command, os.X_OK)

    check = subprocess.run(
        [str(bin_dir / "origami-pdf-update"), "--check"],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert check.returncode == 0, check.stderr
    assert "up to date (v0.1.0)" in check.stdout

    newer_environment = environment | {"ORIGAMI_PDF_RELEASE_TAG": "v0.2.0"}
    newer = subprocess.run(
        [str(bin_dir / "origami-pdf-update"), "--check"],
        check=False,
        capture_output=True,
        text=True,
        env=newer_environment,
    )
    assert newer.returncode == 0, newer.stderr
    assert "Update available: v0.1.0 -> v0.2.0" in newer.stdout


def test_installer_rejects_unsupported_linux_distribution(tmp_path: Path) -> None:
    source = _prepare_source_tree(tmp_path / "source")
    os_release = tmp_path / "os-release"
    os_release.write_text("ID=ubuntu\n", encoding="utf-8")
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    command_log = tmp_path / "commands.log"
    _write_fake_uname(fake_bin, system="Linux", machine="x86_64")
    environment = _base_environment(
        fake_bin=fake_bin,
        command_log=command_log,
        os_release=os_release,
    )

    result = subprocess.run(
        [str(source / "install.sh")],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.returncode == 1
    assert "Linux installation currently supports Fedora only" in result.stderr
