"""Observational host and optional ROCm capability reporting."""

from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import Field, model_validator

from .manifest import Sha256, StrictModel, atomic_write_json

_MAX_COMMAND_TEXT = 512
_GFX_PATTERN = re.compile(r"\bgfx[0-9a-f]+\b", re.IGNORECASE)


class AcceleratorProbeState(StrEnum):
    """Observable outcome of the requested accelerator probe."""

    NOT_REQUESTED = "not_requested"
    NOT_DETECTED = "not_detected"
    UNSUPPORTED = "unsupported"
    PROBE_FAILED = "probe_failed"
    PROBE_SUCCEEDED = "probe_succeeded"


class GPUDevice(StrictModel):
    """One DRM GPU observed through Linux sysfs."""

    card: str = Field(min_length=1, max_length=64)
    vendor_id: str = Field(pattern=r"^0x[0-9a-f]{4}$")
    device_id: str = Field(pattern=r"^0x[0-9a-f]{4}$")
    pci_slot: str | None = Field(default=None, max_length=64)
    description: str | None = Field(default=None, max_length=_MAX_COMMAND_TEXT)
    driver: str | None = Field(default=None, max_length=128)
    vram_bytes: int | None = Field(default=None, ge=0)


class AcceleratorProbe(StrictModel):
    """Result of one explicitly requested execution-backend probe."""

    requested_backend: str = Field(pattern=r"^(cpu|rocm)$")
    state: AcceleratorProbeState
    tool: str | None = Field(default=None, max_length=255)
    return_code: int | None = None
    runtime_version: str | None = Field(default=None, max_length=128)
    architectures: tuple[str, ...] = ()
    message: str = Field(min_length=1, max_length=_MAX_COMMAND_TEXT)

    @model_validator(mode="after")
    def validate_probe(self) -> AcceleratorProbe:
        if self.requested_backend == "cpu":
            if self.state is not AcceleratorProbeState.NOT_REQUESTED:
                raise ValueError(
                    "a CPU request must leave the ROCm probe not_requested"
                )
            if (
                self.tool is not None
                or self.return_code is not None
                or self.architectures
            ):
                raise ValueError("a CPU request may not record ROCm execution evidence")
        if self.state is AcceleratorProbeState.PROBE_SUCCEEDED and (
            self.return_code != 0 or not self.architectures
        ):
            raise ValueError(
                "a successful ROCm probe requires return code 0 and an architecture"
            )
        return self


class PlatformReport(StrictModel):
    """Versioned, machine-readable observation of one verification host."""

    schema_version: int = Field(default=1, ge=1)
    observed_at: datetime
    os_family: str = Field(min_length=1, max_length=128)
    distribution_id: str | None = Field(default=None, max_length=128)
    distribution_version: str | None = Field(default=None, max_length=128)
    distribution_pretty_name: str | None = Field(default=None, max_length=255)
    kernel_release: str = Field(min_length=1, max_length=255)
    kernel_version: str = Field(min_length=1, max_length=512)
    architecture: str = Field(min_length=1, max_length=128)
    python_version: str = Field(min_length=1, max_length=128)
    python_executable: str = Field(min_length=1, max_length=4096)
    uv_version: str | None = Field(default=None, max_length=128)
    uv_lock_sha256: Sha256 | None = None
    cpu_model: str | None = Field(default=None, max_length=255)
    logical_cpu_count: int | None = Field(default=None, ge=1)
    memory_total_bytes: int | None = Field(default=None, ge=1)
    gpus: tuple[GPUDevice, ...] = ()
    amdgpu_module_version: str | None = Field(default=None, max_length=128)
    accelerator_probe: AcceleratorProbe

    @model_validator(mode="after")
    def validate_report(self) -> PlatformReport:
        if self.observed_at.tzinfo is None or self.observed_at.utcoffset() is None:
            raise ValueError("observed_at must be timezone-aware")
        return self


@dataclass(frozen=True, slots=True)
class CommandResult:
    return_code: int
    stdout: str
    stderr: str


CommandRunner = Callable[[tuple[str, ...], float], CommandResult]


def _run_command(arguments: tuple[str, ...], timeout_seconds: float) -> CommandResult:
    try:
        completed = subprocess.run(
            arguments,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
    except FileNotFoundError as error:
        return CommandResult(return_code=127, stdout="", stderr=str(error))
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout if isinstance(error.stdout, str) else ""
        stderr = error.stderr if isinstance(error.stderr, str) else ""
        return CommandResult(return_code=124, stdout=stdout, stderr=stderr or "timeout")
    return CommandResult(
        return_code=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bounded_message(value: str, fallback: str) -> str:
    compact = " ".join(value.split())
    return (compact or fallback)[:_MAX_COMMAND_TEXT]


def _linux_distribution() -> tuple[str | None, str | None, str | None]:
    try:
        details = platform.freedesktop_os_release()
    except OSError:
        return None, None, None
    return details.get("ID"), details.get("VERSION_ID"), details.get("PRETTY_NAME")


def _linux_cpu_model(proc_root: Path) -> str | None:
    content = _read_text(proc_root / "cpuinfo")
    if content is None:
        return None
    preferred = ("model name", "hardware", "processor")
    fields: dict[str, str] = {}
    for line in content.splitlines():
        key, separator, value = line.partition(":")
        if separator and value.strip():
            fields.setdefault(key.strip().lower(), value.strip())
    return next((fields[key] for key in preferred if key in fields), None)


def _linux_memory_bytes(proc_root: Path) -> int | None:
    content = _read_text(proc_root / "meminfo")
    if content is None:
        return None
    for line in content.splitlines():
        key, separator, value = line.partition(":")
        if key == "MemTotal" and separator:
            parts = value.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].lower() == "kb":
                return int(parts[0]) * 1024
    return None


def _sysctl_value(name: str, *, command_runner: CommandRunner) -> str | None:
    executable = shutil.which("sysctl")
    if executable is None:
        return None
    result = command_runner((executable, "-n", name), 5.0)
    if result.return_code != 0:
        return None
    value = result.stdout.strip()
    return value or None


def _parse_uevent(path: Path) -> dict[str, str]:
    content = _read_text(path)
    if content is None:
        return {}
    fields: dict[str, str] = {}
    for line in content.splitlines():
        key, separator, value = line.partition("=")
        if separator:
            fields[key] = value
    return fields


def _linux_gpu_devices(
    sysfs_drm_root: Path, *, command_runner: CommandRunner
) -> tuple[GPUDevice, ...]:
    devices: list[GPUDevice] = []
    lspci = shutil.which("lspci")
    try:
        cards = sorted(
            path
            for path in sysfs_drm_root.glob("card[0-9]*")
            if path.name.removeprefix("card").isdigit()
        )
    except OSError:
        return ()

    for card in cards:
        device = card / "device"
        vendor_id = (_read_text(device / "vendor") or "").lower()
        device_id = (_read_text(device / "device") or "").lower()
        if not re.fullmatch(r"0x[0-9a-f]{4}", vendor_id) or not re.fullmatch(
            r"0x[0-9a-f]{4}", device_id
        ):
            continue
        uevent = _parse_uevent(device / "uevent")
        pci_slot = uevent.get("PCI_SLOT_NAME")
        description = _read_text(device / "product_name")
        if description is None and pci_slot is not None and lspci is not None:
            result = command_runner((lspci, "-Dnn", "-s", pci_slot), 5.0)
            if result.return_code == 0:
                description = _bounded_message(result.stdout, "PCI display device")
        driver_link = device / "driver"
        try:
            driver = driver_link.resolve(strict=True).name
        except OSError:
            driver = None
        vram_text = _read_text(device / "mem_info_vram_total")
        vram_bytes = int(vram_text) if vram_text and vram_text.isdigit() else None
        devices.append(
            GPUDevice(
                card=card.name,
                vendor_id=vendor_id,
                device_id=device_id,
                pci_slot=pci_slot,
                description=description,
                driver=driver,
                vram_bytes=vram_bytes,
            )
        )
    return tuple(devices)


def _rocm_runtime_version(rocm_root: Path) -> str | None:
    for relative_path in (Path(".info/version"), Path(".info/version-dev")):
        value = _read_text(rocm_root / relative_path)
        if value:
            return value.splitlines()[0][:_MAX_COMMAND_TEXT]
    return None


def _probe_accelerator(
    requested_backend: str,
    *,
    gpus: tuple[GPUDevice, ...],
    rocm_root: Path,
    command_runner: CommandRunner,
) -> AcceleratorProbe:
    runtime_version = _rocm_runtime_version(rocm_root)
    if requested_backend == "cpu":
        return AcceleratorProbe(
            requested_backend="cpu",
            state=AcceleratorProbeState.NOT_REQUESTED,
            runtime_version=runtime_version,
            message="ROCm was not requested; the portable CPU path remains selected.",
        )

    amd_gpus = tuple(gpu for gpu in gpus if gpu.vendor_id == "0x1002")
    if not amd_gpus:
        return AcceleratorProbe(
            requested_backend="rocm",
            state=AcceleratorProbeState.NOT_DETECTED,
            runtime_version=runtime_version,
            message="No AMD DRM GPU was detected through Linux sysfs.",
        )

    executable = shutil.which("rocminfo")
    if executable is None:
        return AcceleratorProbe(
            requested_backend="rocm",
            state=AcceleratorProbeState.NOT_DETECTED,
            runtime_version=runtime_version,
            message="An AMD GPU was detected, but rocminfo is not installed or not on PATH.",
        )

    result = command_runner((executable,), 20.0)
    architectures = tuple(
        sorted({match.lower() for match in _GFX_PATTERN.findall(result.stdout)})
    )
    if result.return_code == 0 and architectures:
        return AcceleratorProbe(
            requested_backend="rocm",
            state=AcceleratorProbeState.PROBE_SUCCEEDED,
            tool=executable,
            return_code=0,
            runtime_version=runtime_version,
            architectures=architectures,
            message=(
                "rocminfo completed and reported at least one GPU architecture; "
                "adapter and distribution support remain separate gates."
            ),
        )
    return AcceleratorProbe(
        requested_backend="rocm",
        state=AcceleratorProbeState.PROBE_FAILED,
        tool=executable,
        return_code=result.return_code,
        runtime_version=runtime_version,
        architectures=architectures,
        message=_bounded_message(
            result.stderr or result.stdout,
            "rocminfo returned no usable GPU architecture.",
        ),
    )


def collect_platform_report(
    *,
    requested_backend: str = "cpu",
    uv_lock_path: Path | None = None,
    observed_at: datetime | None = None,
    proc_root: Path = Path("/proc"),
    sysfs_drm_root: Path = Path("/sys/class/drm"),
    rocm_root: Path = Path("/opt/rocm"),
    command_runner: CommandRunner = _run_command,
) -> PlatformReport:
    """Observe the current host without modifying packages, drivers, or weights."""

    if requested_backend not in {"cpu", "rocm"}:
        raise ValueError("requested_backend must be 'cpu' or 'rocm'")
    lock_hash = None
    if uv_lock_path is not None:
        lock_path = Path(uv_lock_path)
        if not lock_path.is_file():
            raise ValueError(f"uv lock file does not exist: {lock_path}")
        lock_hash = _sha256_path(lock_path)

    system = platform.system()
    distribution_id = distribution_version = distribution_pretty_name = None
    cpu_model = None
    memory_total_bytes = None
    gpus: tuple[GPUDevice, ...] = ()
    amdgpu_module_version = None
    if system == "Linux":
        distribution_id, distribution_version, distribution_pretty_name = (
            _linux_distribution()
        )
        cpu_model = _linux_cpu_model(proc_root)
        memory_total_bytes = _linux_memory_bytes(proc_root)
        gpus = _linux_gpu_devices(sysfs_drm_root, command_runner=command_runner)
        amdgpu_module_version = _read_text(Path("/sys/module/amdgpu/version"))
    elif system == "Darwin":
        cpu_model = _sysctl_value(
            "machdep.cpu.brand_string", command_runner=command_runner
        )
        memory_text = _sysctl_value("hw.memsize", command_runner=command_runner)
        if memory_text and memory_text.isdigit():
            memory_total_bytes = int(memory_text)

    uv_version = None
    uv_executable = shutil.which("uv")
    if uv_executable is not None:
        uv_result = command_runner((uv_executable, "--version"), 5.0)
        if uv_result.return_code == 0:
            uv_version = _bounded_message(uv_result.stdout, "uv version unavailable")

    accelerator_probe = _probe_accelerator(
        requested_backend,
        gpus=gpus,
        rocm_root=rocm_root,
        command_runner=command_runner,
    )
    return PlatformReport(
        observed_at=observed_at or datetime.now(UTC),
        os_family=system,
        distribution_id=distribution_id,
        distribution_version=distribution_version,
        distribution_pretty_name=distribution_pretty_name,
        kernel_release=platform.release(),
        kernel_version=platform.version(),
        architecture=platform.machine(),
        python_version=platform.python_version(),
        python_executable=sys.executable,
        uv_version=uv_version,
        uv_lock_sha256=lock_hash,
        cpu_model=cpu_model,
        logical_cpu_count=os.cpu_count(),
        memory_total_bytes=memory_total_bytes,
        gpus=gpus,
        amdgpu_module_version=amdgpu_module_version,
        accelerator_probe=accelerator_probe,
    )


def write_platform_report(destination: Path, report: PlatformReport) -> bool:
    """Persist one strict platform report atomically."""

    return atomic_write_json(Path(destination), report)
