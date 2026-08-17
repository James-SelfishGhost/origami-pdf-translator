from __future__ import annotations

import os
import shutil
import stat
import subprocess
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


def test_shell_script_syntax() -> None:
    for name in (Path("install.sh"), Path("launch.sh")):
        result = subprocess.run(
            ["bash", "-n", str(PROJECT_ROOT / name)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"{name}: {result.stderr}"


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


def test_launch_opens_workbench_for_local_runs(tmp_path: Path) -> None:
    launch = _copy_script("launch.sh", tmp_path)
    app = tmp_path / ".venv" / "bin" / "origami-pdf"
    app.parent.mkdir(parents=True)
    capture = tmp_path / "capture.txt"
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
        f"<{tmp_path / 'runs'}>",
        "<--port>",
        "<8123>",
        "<--open>",
    ]


def test_installer_sets_up_locked_cpu_environment(tmp_path: Path) -> None:
    install = _copy_script("install.sh", tmp_path)
    _copy_script("launch.sh", tmp_path)
    shutil.copy2(PROJECT_ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    shutil.copy2(PROJECT_ROOT / "uv.lock", tmp_path / "uv.lock")
    (tmp_path / "src" / "origami_pdf").mkdir(parents=True)
    os_release = tmp_path / "os-release"
    os_release.write_text('ID="fedora"\nVERSION_ID="44"\n', encoding="utf-8")

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    command_log = tmp_path / "commands.log"
    _write_executable(
        fake_bin / "uname",
        """#!/usr/bin/env bash
case "${1:-}" in
  -s) printf 'Linux\n' ;;
  -m) printf 'x86_64\n' ;;
  *) exit 2 ;;
esac
""",
    )
    _write_executable(
        fake_bin / "sudo",
        """#!/usr/bin/env bash
exec "$@"
""",
    )
    _write_executable(
        fake_bin / "dnf",
        """#!/usr/bin/env bash
printf 'dnf' >> "$COMMAND_LOG"
printf ' <%s>' "$@" >> "$COMMAND_LOG"
printf '\n' >> "$COMMAND_LOG"
""",
    )
    _write_executable(
        fake_bin / "uv",
        """#!/usr/bin/env bash
set -euo pipefail
printf 'uv' >> "$COMMAND_LOG"
printf ' <%s>' "$@" >> "$COMMAND_LOG"
printf '\n' >> "$COMMAND_LOG"
if [[ "${1:-}" == "sync" ]]; then
  mkdir -p "$PROJECT_UNDER_TEST/.venv/bin"
  cat > "$PROJECT_UNDER_TEST/.venv/bin/origami-pdf" <<'APP'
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
  cat > "$PROJECT_UNDER_TEST/.venv/bin/python" <<'PYTHON'
#!/usr/bin/env bash
cat >/dev/null
printf 'PyTorch: 2.9.1+cpu (CPU-only)\n'
printf 'YomiToku: 0.14.0\n'
PYTHON
  chmod u+x \
    "$PROJECT_UNDER_TEST/.venv/bin/origami-pdf" \
    "$PROJECT_UNDER_TEST/.venv/bin/python"
fi
""",
    )
    environment = os.environ.copy()
    environment.update(
        {
            "COMMAND_LOG": str(command_log),
            "ORIGAMI_PDF_OS_RELEASE_FILE": str(os_release),
            "PATH": f"{fake_bin}:/usr/bin:/bin",
            "PROJECT_UNDER_TEST": str(tmp_path),
        }
    )

    result = subprocess.run(
        [str(install)],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.returncode == 0, result.stderr
    commands = command_log.read_text(encoding="utf-8")
    assert "dnf <install> <-y> <uv> <fontconfig> <xdg-utils>" in commands
    assert "<libglvnd-glx> <glib2>" in commands
    assert "uv <python> <install> <3.12>" in commands
    assert "uv <sync> <--frozen> <--no-dev> <--python> <3.12>" in commands
    assert (
        "uv <sync> <--frozen> <--no-dev> <--python> <3.12> <--extra> <ocr-yomitoku>"
    ) in commands
    assert (tmp_path / ".origami-pdf" / "platform.cpu.json").is_file()
    assert os.access(tmp_path / "launch.sh", os.X_OK)
    assert "Installation complete" in result.stdout
    assert "CPU-only" in result.stdout


def test_installer_rejects_non_fedora_archive_host(tmp_path: Path) -> None:
    install = _copy_script("install.sh", tmp_path)
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "uv.lock").touch()
    (tmp_path / "src" / "origami_pdf").mkdir(parents=True)
    os_release = tmp_path / "os-release"
    os_release.write_text("ID=ubuntu\n", encoding="utf-8")
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    _write_executable(
        fake_bin / "uname",
        """#!/usr/bin/env bash
[[ "${1:-}" == "-s" ]] && printf 'Linux\n' || printf 'x86_64\n'
""",
    )
    environment = os.environ.copy()
    environment.update(
        {
            "ORIGAMI_PDF_OS_RELEASE_FILE": str(os_release),
            "PATH": f"{fake_bin}:/usr/bin:/bin",
        }
    )

    result = subprocess.run(
        [str(install)],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.returncode == 1
    assert "supports Fedora Linux only" in result.stderr
