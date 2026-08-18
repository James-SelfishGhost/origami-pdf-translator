"""Immutable source snapshots and content-addressed run directories."""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .manifest import DocumentManifest, atomic_write_json
from .pdf import PDFPreflight, preflight_pdf


class SourceChangedError(RuntimeError):
    """Raised when a source changes while it is being snapshotted."""


@dataclass(frozen=True, slots=True)
class RunContext:
    source_path: Path
    source_sha256: str
    document_id: str
    run_dir: Path
    source_copy: Path


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 digest of a file without modifying it."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _same_source(before: os.stat_result, after: os.stat_result) -> bool:
    return (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    ) == (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    )


def create_run(source: Path, run_root: Path) -> RunContext:
    """Snapshot a source PDF once and return its stable content-addressed run."""

    source_path = Path(source).expanduser().resolve(strict=True)
    if not source_path.is_file():
        raise ValueError(f"source is not a regular file: {source_path}")

    root = Path(run_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, 0o700)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=root, prefix=".source-", suffix=".pdf"
    )
    temporary_path = Path(temporary_name)
    digest = hashlib.sha256()
    try:
        with os.fdopen(descriptor, "wb") as target_stream:
            with source_path.open("rb") as source_stream:
                before = os.fstat(source_stream.fileno())
                for chunk in iter(lambda: source_stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                    target_stream.write(chunk)
                after = os.fstat(source_stream.fileno())
            target_stream.flush()
            os.fsync(target_stream.fileno())
        try:
            current = source_path.stat()
        except FileNotFoundError as error:
            raise SourceChangedError(
                f"source disappeared while reading: {source_path}"
            ) from error
        if not _same_source(before, after) or not _same_source(before, current):
            raise SourceChangedError(f"source changed while reading: {source_path}")

        source_sha256 = digest.hexdigest()
        document_id = source_sha256
        run_dir = root / document_id
        run_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(run_dir, 0o700)
        source_copy = run_dir / "source.pdf"

        if source_copy.is_symlink():
            raise RuntimeError(
                f"run source snapshot may not be a symlink: {source_copy}"
            )
        if source_copy.exists():
            if not source_copy.is_file() or sha256_file(source_copy) != source_sha256:
                raise RuntimeError(
                    f"immutable run source does not match its document ID: {source_copy}"
                )
            os.chmod(source_copy, 0o400)
        else:
            os.chmod(temporary_path, 0o400)
            os.replace(temporary_path, source_copy)
            directory_descriptor = os.open(run_dir, os.O_RDONLY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
        return RunContext(
            source_path=source_path,
            source_sha256=source_sha256,
            document_id=document_id,
            run_dir=run_dir,
            source_copy=source_copy,
        )
    finally:
        temporary_path.unlink(missing_ok=True)


def import_source_pdf(
    source: Path, run_root: Path, *, source_label: str | None = None
) -> tuple[RunContext, PDFPreflight, DocumentManifest]:
    """Adopt one source PDF into its run, preflight it, and persist its manifest.

    ``source_label`` records the operator-visible document name when the adopted
    file is a private staging copy whose own name carries no meaning.

    """
    from .translation.glossary import seed_default_glossary

    context = create_run(source, run_root)
    preflight = preflight_pdf(context.source_copy)
    manifest = DocumentManifest(
        document_id=context.document_id,
        source_label=source_label or context.source_path.name,
        source_sha256=context.source_sha256,
        page_count=preflight.page_count,
        pages=preflight.pages,
    )
    atomic_write_json(context.run_dir / "manifest.json", manifest)
    seed_default_glossary(
        context.run_dir / "glossary" / "accepted.json",
        document_id=context.document_id,
    )
    return context, preflight, manifest
