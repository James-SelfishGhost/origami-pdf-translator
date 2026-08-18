"""Persisted receipts for provider responses that were billed but rejected.

A strict schema failure still costs money. Without a persisted record the spend
is invisible: the deterministic chunk artifact only exists for a response whose
content validated. These artifacts sit beside that chunk and carry identity,
provenance, metering, and a sanitized reason -- never model content, prompt
text, or raw response bytes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from origami_pdf.manifest import Sha256, atomic_write_json

from .models import FailedModelResponse, StrictModel

#: Deterministic suffix for one billed-but-invalid provider response.
FAILED_CALL_SUFFIX = ".failed-call.json"
#: Matches every failed-call artifact one chunk directory can hold.
FAILED_CALL_GLOB = f"c[0-9][0-9][0-9][0-9].a[0-9][0-9][0-9][0-9]{FAILED_CALL_SUFFIX}"
#: One chunk cannot record more billed invalid responses than this.
MAX_FAILED_CALLS_PER_CHUNK = 9_999
_MAX_FAILED_CALL_BYTES = 256 * 1024


class FailedCallArtifact(StrictModel):
    """One billed provider response whose model content failed strict schema.

    `kind` is the dispatch shape the adapter actually knows. The pipeline stage
    is the receipt root this artifact was found under, because one review
    dispatch serves both the review stage and corrective vision's per-page
    semantic review.

    `attempt` is a persisted ordinal, not a retry count: it exists so two
    billed responses to the same request digest stay distinct when the provider
    reported no response ID.
    """

    schema_version: Literal[1] = 1
    kind: Literal["translation", "review"]
    document_id: Sha256
    page_index: Annotated[int, Field(ge=0)]
    chunk_index: Annotated[int, Field(ge=0)]
    chunk_count: Annotated[int, Field(ge=1)]
    request_sha256: Sha256
    attempt: Annotated[int, Field(ge=1, le=MAX_FAILED_CALLS_PER_CHUNK)]
    failure: FailedModelResponse

    @model_validator(mode="after")
    def chunk_belongs_to_its_count(self) -> FailedCallArtifact:
        if self.chunk_index >= self.chunk_count:
            raise ValueError("a failed call chunk index must be below its chunk count")
        return self


def failed_call_path(chunk_dir: Path, *, chunk_index: int, attempt: int) -> Path:
    """Return the deterministic path for one chunk's nth failed call."""

    if attempt < 1 or attempt > MAX_FAILED_CALLS_PER_CHUNK:
        raise ValueError(
            f"failed call attempt must be between 1 and {MAX_FAILED_CALLS_PER_CHUNK}"
        )
    return Path(chunk_dir) / (
        f"c{chunk_index + 1:04d}.a{attempt:04d}{FAILED_CALL_SUFFIX}"
    )


def read_failed_call_artifact(path: Path) -> FailedCallArtifact:
    """Read one bounded, strictly validated failed-call receipt."""

    artifact_path = Path(path)
    with artifact_path.open("rb") as stream:
        payload = stream.read(_MAX_FAILED_CALL_BYTES + 1)
    if len(payload) > _MAX_FAILED_CALL_BYTES:
        raise ValueError(
            f"failed call artifact exceeds {_MAX_FAILED_CALL_BYTES} bytes: {path}"
        )
    return FailedCallArtifact.model_validate_json(payload)


def persist_failed_calls(
    chunk_path: Path,
    *,
    kind: Literal["translation", "review"],
    document_id: str,
    page_index: int,
    chunk_index: int,
    chunk_count: int,
    request_sha256: str,
    failures: tuple[FailedModelResponse, ...],
) -> tuple[Path, ...]:
    """Atomically file one receipt per billed invalid response for one chunk.

    Each receipt is written whole or not at all, beside the deterministic chunk
    artifact it was dispatched for, under the next free attempt ordinal. An
    existing receipt is never overwritten, so a resumed run adds to the record
    instead of replacing it.
    """

    if not failures:
        return ()
    directory = Path(chunk_path).parent
    directory.mkdir(parents=True, exist_ok=True)
    attempt = _next_attempt(directory, chunk_index)
    written: list[Path] = []
    for failure in failures:
        if attempt > MAX_FAILED_CALLS_PER_CHUNK:
            raise ValueError(
                f"chunk {chunk_index + 1} of page {page_index + 1} exceeded the "
                f"{MAX_FAILED_CALLS_PER_CHUNK} failed-call limit"
            )
        path = failed_call_path(directory, chunk_index=chunk_index, attempt=attempt)
        atomic_write_json(
            path,
            FailedCallArtifact(
                kind=kind,
                document_id=document_id,
                page_index=page_index,
                chunk_index=chunk_index,
                chunk_count=chunk_count,
                request_sha256=request_sha256,
                attempt=attempt,
                failure=failure,
            ),
        )
        written.append(path)
        attempt += 1
    return tuple(written)


def _next_attempt(directory: Path, chunk_index: int) -> int:
    """Return the first ordinal this chunk has not already filed a receipt at."""

    prefix = f"c{chunk_index + 1:04d}.a"
    highest = 0
    for path in directory.glob(f"{prefix}[0-9][0-9][0-9][0-9]{FAILED_CALL_SUFFIX}"):
        digits = path.name[len(prefix) : len(prefix) + 4]
        if digits.isdigit():
            highest = max(highest, int(digits))
    return highest + 1
