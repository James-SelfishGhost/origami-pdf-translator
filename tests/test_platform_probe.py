from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from typer.testing import CliRunner

import origami_pdf.cli as cli_module
import origami_pdf.platform_probe as probe_module
from origami_pdf.platform_probe import (
    AcceleratorProbe,
    AcceleratorProbeState,
    CommandResult,
    PlatformReport,
    collect_platform_report,
)


def _linux_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    proc_root = tmp_path / "proc"
    proc_root.mkdir()
    (proc_root / "cpuinfo").write_text(
        "processor : 0\nmodel name : AMD Ryzen 9 Test CPU\n", encoding="utf-8"
    )
    (proc_root / "meminfo").write_text(
        "MemTotal:       65792000 kB\n", encoding="utf-8"
    )

    drm_root = tmp_path / "sys" / "class" / "drm"
    device = drm_root / "card0" / "device"
    device.mkdir(parents=True)
    (device / "vendor").write_text("0x1002\n", encoding="utf-8")
    (device / "device").write_text("0x7550\n", encoding="utf-8")
    (device / "uevent").write_text(
        "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n", encoding="utf-8"
    )
    (device / "mem_info_vram_total").write_text(str(16 * 1024**3), encoding="utf-8")
    driver = tmp_path / "drivers" / "amdgpu"
    driver.mkdir(parents=True)
    (device / "driver").symlink_to(driver, target_is_directory=True)

    rocm_root = tmp_path / "opt" / "rocm"
    (rocm_root / ".info").mkdir(parents=True)
    (rocm_root / ".info" / "version").write_text("7.14.0\n", encoding="utf-8")
    return proc_root, drm_root, rocm_root


def _patch_linux(monkeypatch) -> None:
    monkeypatch.setattr(probe_module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(probe_module.platform, "release", lambda: "6.15.0-test")
    monkeypatch.setattr(probe_module.platform, "version", lambda: "#1 SMP test")
    monkeypatch.setattr(probe_module.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(probe_module.platform, "python_version", lambda: "3.12.11")
    monkeypatch.setattr(
        probe_module.platform,
        "freedesktop_os_release",
        lambda: {
            "ID": "fedora",
            "VERSION_ID": "42",
            "PRETTY_NAME": "Fedora Linux 42",
        },
    )


def test_collect_platform_report_records_fedora_rx_9070_xt_rocm_probe(
    tmp_path: Path, monkeypatch
) -> None:
    proc_root, drm_root, rocm_root = _linux_fixture(tmp_path)
    _patch_linux(monkeypatch)
    uv_lock = tmp_path / "uv.lock"
    uv_lock.write_text("version = 1\n", encoding="utf-8")

    tools = {
        "lspci": "/usr/bin/lspci",
        "rocminfo": "/opt/rocm/bin/rocminfo",
        "uv": "/usr/bin/uv",
    }
    monkeypatch.setattr(probe_module.shutil, "which", tools.get)

    def command_runner(arguments: tuple[str, ...], timeout: float) -> CommandResult:
        assert timeout > 0
        if arguments[0] == "/usr/bin/lspci":
            return CommandResult(
                0,
                "0000:03:00.0 VGA compatible controller [0300]: "
                "AMD Radeon RX 9070 XT [1002:7550]\n",
                "",
            )
        if arguments[0] == "/opt/rocm/bin/rocminfo":
            return CommandResult(0, "Name: gfx1201\n", "")
        if arguments == ("/usr/bin/uv", "--version"):
            return CommandResult(0, "uv 0.8.11\n", "")
        raise AssertionError(f"unexpected command: {arguments}")

    report = collect_platform_report(
        requested_backend="rocm",
        uv_lock_path=uv_lock,
        observed_at=datetime(2026, 8, 17, 12, 0, tzinfo=UTC),
        proc_root=proc_root,
        sysfs_drm_root=drm_root,
        rocm_root=rocm_root,
        command_runner=command_runner,
    )

    assert report.distribution_id == "fedora"
    assert report.distribution_version == "42"
    assert report.cpu_model == "AMD Ryzen 9 Test CPU"
    assert report.memory_total_bytes == 65792000 * 1024
    assert report.uv_version == "uv 0.8.11"
    assert report.uv_lock_sha256 is not None
    assert len(report.gpus) == 1
    assert report.gpus[0].description is not None
    assert "RX 9070 XT" in report.gpus[0].description
    assert report.gpus[0].driver == "amdgpu"
    assert report.gpus[0].vram_bytes == 16 * 1024**3
    assert report.accelerator_probe.state is AcceleratorProbeState.PROBE_SUCCEEDED
    assert report.accelerator_probe.runtime_version == "7.14.0"
    assert report.accelerator_probe.architectures == ("gfx1201",)


def test_cpu_request_does_not_execute_rocminfo(tmp_path: Path, monkeypatch) -> None:
    proc_root, drm_root, rocm_root = _linux_fixture(tmp_path)
    _patch_linux(monkeypatch)
    requested_tools: list[str] = []

    def fake_which(name: str) -> str | None:
        requested_tools.append(name)
        return None

    monkeypatch.setattr(probe_module.shutil, "which", fake_which)
    report = collect_platform_report(
        requested_backend="cpu",
        observed_at=datetime(2026, 8, 17, 12, 0, tzinfo=UTC),
        proc_root=proc_root,
        sysfs_drm_root=drm_root,
        rocm_root=rocm_root,
        command_runner=lambda arguments, timeout: CommandResult(127, "", "missing"),
    )

    assert report.accelerator_probe.state is AcceleratorProbeState.NOT_REQUESTED
    assert "rocminfo" not in requested_tools


def test_rocm_request_reports_missing_runtime(tmp_path: Path, monkeypatch) -> None:
    proc_root, drm_root, rocm_root = _linux_fixture(tmp_path)
    _patch_linux(monkeypatch)
    monkeypatch.setattr(probe_module.shutil, "which", lambda name: None)

    report = collect_platform_report(
        requested_backend="rocm",
        observed_at=datetime(2026, 8, 17, 12, 0, tzinfo=UTC),
        proc_root=proc_root,
        sysfs_drm_root=drm_root,
        rocm_root=rocm_root,
    )

    assert report.accelerator_probe.state is AcceleratorProbeState.NOT_DETECTED
    assert "rocminfo" in report.accelerator_probe.message


def test_probe_platform_cli_persists_exact_report(tmp_path: Path, monkeypatch) -> None:
    report = PlatformReport(
        observed_at=datetime(2026, 8, 17, 12, 0, tzinfo=UTC),
        os_family="Darwin",
        kernel_release="25.5.0",
        kernel_version="Darwin Kernel Version 25.5.0",
        architecture="arm64",
        python_version="3.12.11",
        python_executable="/test/python",
        cpu_model="Apple M5 Pro",
        logical_cpu_count=14,
        memory_total_bytes=64 * 1024**3,
        accelerator_probe=AcceleratorProbe(
            requested_backend="cpu",
            state=AcceleratorProbeState.NOT_REQUESTED,
            message="ROCm was not requested.",
        ),
    )
    monkeypatch.setattr(
        cli_module,
        "collect_platform_report",
        lambda **kwargs: report,
    )
    output = tmp_path / "platform.json"

    result = CliRunner().invoke(
        cli_module.app,
        ["probe-platform", "--backend", "cpu", "--output", str(output)],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == report.model_dump(mode="json")
    assert PlatformReport.model_validate_json(output.read_bytes()) == report
