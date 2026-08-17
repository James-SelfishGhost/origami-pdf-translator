"""One exclusive canonical mutation boundary per persisted run."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import stat
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

RUN_MUTATION_LOCK_RELATIVE_PATH = PurePosixPath("full-book/rerun/.rerun.lock")

_REGISTRY_GUARD = threading.Lock()
_RUN_LOCKS: dict[Path, threading.Lock] = {}


class RunMutationLockError(RuntimeError):
    """The canonical per-run mutation lock could not be used safely."""


class RunMutationBusy(RunMutationLockError):
    """Another process or thread owns the run's canonical mutation boundary."""

    def __init__(self, *, lock_path: str) -> None:
        self.lock_path = lock_path
        super().__init__("another canonical mutation is already active for this run")


def _run_root(run_dir: str | Path) -> Path:
    try:
        root = Path(run_dir).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise RunMutationLockError("run directory is unavailable") from error
    if not root.is_dir():
        raise RunMutationLockError("run directory is not a directory")
    return root


def _thread_lock(root: Path) -> threading.Lock:
    with _REGISTRY_GUARD:
        return _RUN_LOCKS.setdefault(root, threading.Lock())


def _lock_path(root: Path) -> Path:
    requested = root.joinpath(*RUN_MUTATION_LOCK_RELATIVE_PATH.parts)
    try:
        requested.parent.mkdir(parents=True, exist_ok=True)
        parent = requested.parent.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise RunMutationLockError(
            "run mutation lock directory is unavailable"
        ) from error
    if not parent.is_relative_to(root):
        raise RunMutationLockError("run mutation lock is not confined to the run")
    return parent / requested.name


def _open_lock(path: Path) -> int:
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        return os.open(path, flags, 0o600)
    except OSError as error:
        raise RunMutationLockError("run mutation lock file is unavailable") from error


def _same_file(descriptor: int, path: Path) -> bool:
    try:
        opened = os.fstat(descriptor)
        current = os.stat(path, follow_symlinks=False)
    except OSError:
        return False
    return (
        stat.S_ISREG(opened.st_mode)
        and stat.S_ISREG(current.st_mode)
        and opened.st_dev == current.st_dev
        and opened.st_ino == current.st_ino
    )


def _acquire_file_lock(path: Path, *, operation: str, relative: str) -> tuple[int, str]:
    while True:
        descriptor = _open_lock(path)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            os.close(descriptor)
            if error.errno in {errno.EACCES, errno.EAGAIN}:
                raise RunMutationBusy(lock_path=relative) from error
            raise RunMutationLockError(
                "run mutation lock could not be acquired"
            ) from error

        # An owner may unlink its file after this process opened it. Never enter
        # through that detached inode while a newer owner holds the visible path.
        if not _same_file(descriptor, path):
            with suppress(OSError):
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)
            continue

        token = uuid.uuid4().hex
        payload = json.dumps(
            {
                "acquired_at": datetime.now(UTC).isoformat(),
                "operation": operation,
                "pid": os.getpid(),
                "thread": threading.get_ident(),
                "token": token,
            },
            sort_keys=True,
        ).encode("utf-8")
        try:
            os.ftruncate(descriptor, 0)
            os.lseek(descriptor, 0, os.SEEK_SET)
            os.write(descriptor, payload)
            os.fsync(descriptor)
        except OSError as error:
            with suppress(OSError):
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)
            raise RunMutationLockError(
                "run mutation ownership could not be recorded"
            ) from error
        return descriptor, token


def _owns_visible_lock(descriptor: int, path: Path, token: str) -> bool:
    if not _same_file(descriptor, path):
        return False
    try:
        os.lseek(descriptor, 0, os.SEEK_SET)
        payload = os.read(descriptor, 4096)
        owner = json.loads(payload)
    except (OSError, UnicodeError, ValueError):
        return False
    return isinstance(owner, dict) and owner.get("token") == token


def _release_file_lock(descriptor: int, path: Path, token: str) -> None:
    try:
        if _owns_visible_lock(descriptor, path, token):
            with suppress(OSError):
                path.unlink()
    finally:
        with suppress(OSError):
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        with suppress(OSError):
            os.close(descriptor)


@contextmanager
def run_mutation_lock(run_dir: str | Path, *, operation: str) -> Iterator[None]:
    """Own one run's canonical mutation boundary without waiting.

    The process-local lock prevents threads from relying on process-wide advisory
    lock behavior. The file lock makes the same boundary exclusive across server
    processes and is released by the kernel after a crash or restart. Normal
    cleanup unlinks only the inode and ownership token this context acquired.
    """

    root = _run_root(run_dir)
    relative = RUN_MUTATION_LOCK_RELATIVE_PATH.as_posix()
    lock = _thread_lock(root)
    if not lock.acquire(blocking=False):
        raise RunMutationBusy(lock_path=relative)
    descriptor: int | None = None
    try:
        path = _lock_path(root)
        descriptor, token = _acquire_file_lock(
            path, operation=operation, relative=relative
        )
        try:
            yield
        finally:
            _release_file_lock(descriptor, path, token)
            descriptor = None
    finally:
        if descriptor is not None:
            with suppress(OSError):
                os.close(descriptor)
        lock.release()
