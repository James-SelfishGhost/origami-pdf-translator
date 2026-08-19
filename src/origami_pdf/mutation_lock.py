"""One exclusive canonical mutation boundary per persisted run."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import stat
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Never

RUN_MUTATION_LOCK_RELATIVE_PATH = PurePosixPath("full-book/rerun/.rerun.lock")
ACCEPTANCE_MUTATION_OPERATION = "approve-run"
_WHOLE_ACCEPTANCE_LATEST = PurePosixPath("full-book/acceptance/v1/latest.json")
_SUBSET_ROOT = PurePosixPath("full-book/subsets")
_SUBSET_ACCEPTANCE_LATEST = PurePosixPath("acceptance/v1/latest.json")
_MAX_ACCEPTANCE_POINTER_BYTES = 1024 * 1024

_REGISTRY_GUARD = threading.Lock()
_RUN_LOCKS: dict[Path, threading.Lock] = {}


class RunMutationLockError(RuntimeError):
    """The canonical per-run mutation lock could not be used safely."""


class RunMutationBusy(RunMutationLockError):
    """Another process or thread owns the run's canonical mutation boundary."""

    def __init__(self, *, lock_path: str) -> None:
        self.lock_path = lock_path
        super().__init__("another canonical mutation is already active for this run")


class RunAcceptedMutationError(RunMutationLockError):
    """A persisted acceptance freezes every upstream canonical mutation."""

    def __init__(self, *, operation: str, acceptance_path: str) -> None:
        self.operation = operation
        self.acceptance_path = acceptance_path
        super().__init__(
            f"run is accepted at {acceptance_path}; create a new working run "
            f"instead of performing {operation}"
        )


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


def _raise_accepted(operation: str, pointer: Path, root: Path) -> Never:
    raise RunAcceptedMutationError(
        operation=operation,
        acceptance_path=pointer.relative_to(root).as_posix(),
    )


def _regular_confined_file(root: Path, path: Path, *, label: str) -> None:
    current = root
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise RunMutationLockError(f"{label} escapes the run") from error
    mode = 0
    for part in relative.parts:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except OSError as error:
            raise RunMutationLockError(f"{label} is unavailable") from error
        if stat.S_ISLNK(mode):
            raise RunMutationLockError(f"{label} cannot use a symlink")
    if not stat.S_ISREG(mode):
        raise RunMutationLockError(f"{label} is not a regular file")
    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise RunMutationLockError(f"{label} is unavailable") from error
    if not resolved.is_relative_to(root):
        raise RunMutationLockError(f"{label} escapes the run")


def _read_acceptance_pointer(root: Path, path: Path) -> None:
    _regular_confined_file(root, path, label="acceptance latest pointer")
    try:
        with path.open("rb") as stream:
            payload = stream.read(_MAX_ACCEPTANCE_POINTER_BYTES + 1)
    except OSError as error:
        raise RunMutationLockError("acceptance latest pointer is unreadable") from error
    if len(payload) > _MAX_ACCEPTANCE_POINTER_BYTES:
        raise RunMutationLockError("acceptance latest pointer is too large")
    try:
        value = json.loads(payload)
    except (UnicodeError, ValueError) as error:
        raise RunMutationLockError(
            "acceptance latest pointer is invalid JSON"
        ) from error
    if not isinstance(value, dict):
        raise RunMutationLockError("acceptance latest pointer must be an object")
    transaction = value.get("transaction")
    digest = value.get("transaction_sha256")
    if (
        not isinstance(transaction, str)
        or not transaction
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise RunMutationLockError(
            "acceptance latest pointer lacks a valid transaction binding"
        )
    relative = PurePosixPath(transaction)
    if relative.is_absolute() or any(
        part in ("", ".", "..") for part in relative.parts
    ):
        raise RunMutationLockError(
            "acceptance latest pointer transaction path is not run-relative"
        )
    transaction_path = root.joinpath(*relative.parts)
    _regular_confined_file(root, transaction_path, label="acceptance transaction")
    digest_value = hashlib.sha256()
    try:
        with transaction_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest_value.update(chunk)
    except OSError as error:
        raise RunMutationLockError("acceptance transaction is unreadable") from error
    if digest_value.hexdigest() != digest:
        raise RunMutationLockError(
            "acceptance latest pointer transaction SHA-256 is stale"
        )


def _acceptance_latest_pointers(root: Path) -> tuple[Path, ...]:
    pointers: list[Path] = []
    whole = root.joinpath(*_WHOLE_ACCEPTANCE_LATEST.parts)
    try:
        whole.lstat()
    except FileNotFoundError:
        pass
    except OSError as error:
        raise RunMutationLockError(
            "whole-book acceptance pointer is unavailable"
        ) from error
    else:
        pointers.append(whole)
    subset_root = root.joinpath(*_SUBSET_ROOT.parts)
    try:
        subset_mode = subset_root.lstat().st_mode
    except FileNotFoundError:
        return tuple(pointers)
    except OSError as error:
        raise RunMutationLockError("subset output root is unavailable") from error
    if stat.S_ISLNK(subset_mode) or not stat.S_ISDIR(subset_mode):
        raise RunMutationLockError("subset output root is not a regular directory")
    try:
        scopes = tuple(subset_root.iterdir())
    except OSError as error:
        raise RunMutationLockError("subset output root is unreadable") from error
    for scope in scopes:
        if len(scope.name) != 64 or any(
            character not in "0123456789abcdef" for character in scope.name
        ):
            continue
        try:
            scope_mode = scope.lstat().st_mode
        except OSError as error:
            raise RunMutationLockError("subset scope is unavailable") from error
        if stat.S_ISLNK(scope_mode) or not stat.S_ISDIR(scope_mode):
            raise RunMutationLockError("subset scope is not a regular directory")
        pointer = scope.joinpath(*_SUBSET_ACCEPTANCE_LATEST.parts)
        try:
            pointer.lstat()
        except FileNotFoundError:
            continue
        except OSError as error:
            raise RunMutationLockError(
                "subset acceptance pointer is unavailable"
            ) from error
        pointers.append(pointer)
    return tuple(sorted(pointers))


def _refuse_accepted_mutation(root: Path, *, operation: str) -> None:
    if operation == ACCEPTANCE_MUTATION_OPERATION:
        return
    pointers = _acceptance_latest_pointers(root)
    for pointer in pointers:
        _read_acceptance_pointer(root, pointer)
        _raise_accepted(operation, pointer, root)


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
            _refuse_accepted_mutation(root, operation=operation)
            yield
        finally:
            _release_file_lock(descriptor, path, token)
            descriptor = None
    finally:
        if descriptor is not None:
            with suppress(OSError):
                os.close(descriptor)
        lock.release()
