"""Strict, atomic progress artifacts for long-running local workflows."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from .manifest import NonEmptyString, Sha256, StrictModel, atomic_write_json

PROGRESS_ARTIFACT_NAME = "progress.json"
_MAX_PROGRESS_BYTES = 4 * 1024 * 1024

Clock = Callable[[], datetime]
RelativePath = Annotated[str, Field(min_length=1)]


class PageProgressState(StrEnum):
    """One page's observable workflow state."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


class RunProgressState(StrEnum):
    """Aggregate state for the selected run.

    ``INCOMPLETE`` describes a run whose selected work is unsettled but
    resumable: it is a legitimate report state and is deliberately never a
    persisted progress state, because a progress artifact is either running or
    finalized.
    """

    RUNNING = "running"
    INCOMPLETE = "incomplete"
    COMPLETE = "complete"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


class PageProgress(StrictModel):
    """Persisted progress and safe artifact references for one source page."""

    page_index: Annotated[int, Field(ge=0)]
    state: PageProgressState
    stage: NonEmptyString
    updated_at: datetime
    source_artifact: RelativePath | None = None
    output_artifact: RelativePath | None = None
    audit_artifact: RelativePath | None = None
    error: NonEmptyString | None = None

    @field_validator("updated_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @field_validator("source_artifact", "output_artifact", "audit_artifact")
    @classmethod
    def artifact_is_relative(cls, value: str | None) -> str | None:
        return None if value is None else normalize_relative_path(value)

    @model_validator(mode="after")
    def error_matches_state(self) -> PageProgress:
        if self.state is PageProgressState.FAILED and self.error is None:
            raise ValueError("a failed page requires an error")
        if self.state is not PageProgressState.FAILED and self.error is not None:
            raise ValueError("only a failed page may record an error")
        return self


class RunProgress(StrictModel):
    """Generic persisted state for an ordered full or partial document run."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    status: RunProgressState
    stage: NonEmptyString
    started_at: datetime
    updated_at: datetime
    pages: Annotated[tuple[PageProgress, ...], Field(min_length=1)]
    result_artifact: RelativePath | None = None
    report_artifact: RelativePath | None = None

    @field_validator("started_at", "updated_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @field_validator("result_artifact", "report_artifact")
    @classmethod
    def artifact_is_relative(cls, value: str | None) -> str | None:
        return None if value is None else normalize_relative_path(value)

    @model_validator(mode="after")
    def progression_is_consistent(self) -> RunProgress:
        indexes = [page.page_index for page in self.pages]
        if indexes != sorted(set(indexes)):
            raise ValueError("progress pages must be unique and in source order")
        if self.updated_at < self.started_at:
            raise ValueError("updated_at cannot precede started_at")
        if any(
            page.updated_at < self.started_at or page.updated_at > self.updated_at
            for page in self.pages
        ):
            raise ValueError("page timestamps must fall within the run timestamps")
        if self.status is RunProgressState.INCOMPLETE:
            raise ValueError(
                "progress records a running or finalized run, never an incomplete one"
            )
        if self.status is not RunProgressState.RUNNING and {
            page.state for page in self.pages
        } & {PageProgressState.PENDING, PageProgressState.RUNNING}:
            raise ValueError(
                "a finalized progress artifact cannot contain unfinished pages"
            )
        if self.status is RunProgressState.COMPLETE and any(
            page.state is not PageProgressState.COMPLETE for page in self.pages
        ):
            raise ValueError("completed progress requires every page to be complete")
        return self


def utc_now() -> datetime:
    """Return the default timezone-aware progress clock."""

    return datetime.now(UTC)


def normalize_relative_path(value: str | Path) -> str:
    """Return one normalized POSIX artifact path, rejecting escape syntax."""

    raw = str(value)
    if not raw or "\\" in raw:
        raise ValueError("artifact paths must be non-empty POSIX relative paths")
    path = PurePosixPath(raw)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError("artifact paths must be normalized relative paths")
    normalized = path.as_posix()
    if normalized != raw:
        raise ValueError("artifact paths must already be normalized")
    return normalized


def relative_artifact_path(path: str | Path, root: str | Path) -> str:
    """Confine an artifact path to root and return its normalized relative form."""

    root_path = Path(root).expanduser().resolve()
    candidate = Path(path).expanduser().resolve()
    try:
        relative = candidate.relative_to(root_path)
    except ValueError as error:
        raise ValueError(f"artifact resolves outside progress root: {path}") from error
    return normalize_relative_path(relative.as_posix())


def create_progress(
    document_id: str,
    page_indexes: Sequence[int],
    *,
    clock: Clock = utc_now,
    stage: str = "preparing run",
) -> RunProgress:
    """Create pending ordered pages before any page work begins."""

    indexes = tuple(page_indexes)
    if not indexes:
        raise ValueError("progress requires at least one page")
    now = _clock_value(clock)
    return RunProgress(
        document_id=document_id,
        status=RunProgressState.RUNNING,
        stage=stage,
        started_at=now,
        updated_at=now,
        pages=tuple(
            PageProgress(
                page_index=index,
                state=PageProgressState.PENDING,
                stage="queued",
                updated_at=now,
            )
            for index in indexes
        ),
    )


def update_page_progress(
    progress: RunProgress,
    page_index: int,
    state: PageProgressState,
    *,
    stage: str,
    clock: Clock = utc_now,
    source_artifact: str | None = None,
    output_artifact: str | None = None,
    audit_artifact: str | None = None,
    error: str | None = None,
) -> RunProgress:
    """Advance exactly one page through the supported monotonic state machine."""

    if progress.status is not RunProgressState.RUNNING:
        raise ValueError("cannot update a finalized progress artifact")
    pages = list(progress.pages)
    try:
        position = next(
            position
            for position, page in enumerate(pages)
            if page.page_index == page_index
        )
    except StopIteration as exception:
        raise KeyError(page_index) from exception
    current = pages[position]
    allowed = {
        PageProgressState.PENDING: {PageProgressState.RUNNING},
        PageProgressState.RUNNING: {
            PageProgressState.RUNNING,
            PageProgressState.COMPLETE,
            PageProgressState.NEEDS_REVIEW,
            PageProgressState.FAILED,
        },
        PageProgressState.NEEDS_REVIEW: {PageProgressState.RUNNING},
    }
    if state not in allowed.get(current.state, set()):
        raise ValueError(f"invalid page progress transition {current.state} -> {state}")
    now = _clock_value(clock)
    if now < progress.updated_at:
        raise ValueError("progress clock moved backwards")
    pages[position] = PageProgress(
        page_index=page_index,
        state=state,
        stage=stage,
        updated_at=now,
        source_artifact=source_artifact,
        output_artifact=output_artifact,
        audit_artifact=audit_artifact,
        error=error,
    )
    return RunProgress(
        document_id=progress.document_id,
        status=progress.status,
        stage=stage,
        started_at=progress.started_at,
        updated_at=now,
        pages=tuple(pages),
        result_artifact=progress.result_artifact,
        report_artifact=progress.report_artifact,
    )


def finalize_progress(
    progress: RunProgress,
    *,
    result_artifact: str | None,
    report_artifact: str | None,
    stage: str | None = None,
    final_status: RunProgressState | None = None,
    clock: Clock = utc_now,
) -> RunProgress:
    """Finalize aggregate state after result and report persistence."""

    if any(
        page.state in {PageProgressState.PENDING, PageProgressState.RUNNING}
        for page in progress.pages
    ):
        raise ValueError("cannot finalize progress while pages are unfinished")
    states = {page.state for page in progress.pages}
    if final_status in {RunProgressState.RUNNING, RunProgressState.INCOMPLETE}:
        raise ValueError(f"final progress status cannot be {final_status}")
    if final_status is not None:
        status = final_status
    elif PageProgressState.FAILED in states:
        status = RunProgressState.FAILED
    elif PageProgressState.NEEDS_REVIEW in states:
        status = RunProgressState.NEEDS_REVIEW
    else:
        status = RunProgressState.COMPLETE
    now = _clock_value(clock)
    if now < progress.updated_at:
        raise ValueError("progress clock moved backwards")
    pages = progress.pages
    if status is RunProgressState.COMPLETE:
        pages = tuple(
            page
            if page.state is PageProgressState.COMPLETE
            else PageProgress(
                page_index=page.page_index,
                state=PageProgressState.COMPLETE,
                stage="accepted by final run audit",
                updated_at=now,
                source_artifact=page.source_artifact,
                output_artifact=page.output_artifact,
                audit_artifact=page.audit_artifact,
            )
            for page in progress.pages
        )
    return RunProgress(
        document_id=progress.document_id,
        status=status,
        stage=stage
        or {
            RunProgressState.COMPLETE: "run complete",
            RunProgressState.NEEDS_REVIEW: "review required",
            RunProgressState.FAILED: "run failed",
        }[status],
        started_at=progress.started_at,
        updated_at=now,
        pages=pages,
        result_artifact=result_artifact,
        report_artifact=report_artifact,
    )


def write_progress(path: str | Path, progress: RunProgress) -> bool:
    """Atomically persist progress with deterministic JSON encoding."""

    return atomic_write_json(Path(path), progress)


def read_progress(path: str | Path) -> RunProgress:
    """Read one bounded, strictly validated progress artifact."""

    artifact = Path(path)
    with artifact.open("rb") as stream:
        payload = stream.read(_MAX_PROGRESS_BYTES + 1)
    if len(payload) > _MAX_PROGRESS_BYTES:
        raise ValueError(f"progress artifact exceeds {_MAX_PROGRESS_BYTES} bytes")
    return RunProgress.model_validate_json(payload)


def _clock_value(clock: Clock) -> datetime:
    return aware_timestamp(clock())


def aware_timestamp(value: datetime) -> datetime:
    """Return one timezone-aware persisted timestamp, rejecting naive values."""

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("progress timestamps must be timezone-aware")
    return value
