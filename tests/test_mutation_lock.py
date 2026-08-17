from __future__ import annotations

import fcntl
import os
import threading
from pathlib import Path

import pytest

from origami_pdf.mutation_lock import (
    RUN_MUTATION_LOCK_RELATIVE_PATH,
    RunMutationBusy,
    run_mutation_lock,
)


def _run_root(tmp_path: Path, name: str) -> Path:
    root = tmp_path / name
    root.mkdir()
    return root


def test_unrelated_run_roots_can_mutate_concurrently(tmp_path: Path) -> None:
    first = _run_root(tmp_path, "first")
    second = _run_root(tmp_path, "second")
    entered = threading.Event()
    release = threading.Event()

    def mutate_second() -> None:
        with run_mutation_lock(second, operation="second-run"):
            entered.set()
            release.wait(timeout=5)

    with run_mutation_lock(first, operation="first-run"):
        worker = threading.Thread(target=mutate_second)
        worker.start()
        try:
            assert entered.wait(timeout=5)
        finally:
            release.set()
            worker.join(timeout=5)

    assert not worker.is_alive()


def test_exception_releases_ownership_and_stale_restart_file_is_reusable(
    tmp_path: Path,
) -> None:
    root = _run_root(tmp_path, "run")
    lock_path = root.joinpath(*RUN_MUTATION_LOCK_RELATIVE_PATH.parts)

    with (
        pytest.raises(RuntimeError, match="injected failure"),
        run_mutation_lock(root, operation="failing-mutation"),
    ):
        raise RuntimeError("injected failure")

    with run_mutation_lock(root, operation="after-exception"):
        assert lock_path.is_file()
    assert not lock_path.exists()

    # A crash can leave metadata behind, but the kernel-owned lock is gone.
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text('{"pid": 1, "token": "stale"}', encoding="utf-8")
    with run_mutation_lock(root, operation="after-restart"):
        assert lock_path.is_file()
    assert not lock_path.exists()


def test_cleanup_never_deletes_another_live_owner(tmp_path: Path) -> None:
    root = _run_root(tmp_path, "run")
    lock_path = root.joinpath(*RUN_MUTATION_LOCK_RELATIVE_PATH.parts)
    replacement: int | None = None

    try:
        with (
            pytest.raises(RuntimeError, match="owner replaced"),
            run_mutation_lock(root, operation="original-owner"),
        ):
            lock_path.unlink()
            replacement = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(replacement, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.write(replacement, b'{"token":"replacement-owner"}')
            raise RuntimeError("owner replaced")

        assert lock_path.is_file()
        with (
            pytest.raises(RunMutationBusy),
            run_mutation_lock(root, operation="competing-owner"),
        ):
            raise AssertionError("a live replacement lock was ignored")
    finally:
        if replacement is not None:
            fcntl.flock(replacement, fcntl.LOCK_UN)
            os.close(replacement)
        lock_path.unlink(missing_ok=True)
