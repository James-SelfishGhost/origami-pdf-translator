"""The in-process background coordinator for one run root.

The browser may start, stop, resume, and retry work, but nothing it remembers
decides what happened. Three rules shape this module:

* **Persisted artifacts are authoritative.** Job state lives in
  ``full-book/run.job.json``, retry decisions in ``full-book/run.retry.json``,
  and visible counts and usage are read back from the ledger, run report, batch
  manifests, and audit artifacts. Only active elapsed wall time advances from a
  persisted start timestamp using the coordinator clock.
* **Interrupted work is never complete.** A persisted ``running`` job with no
  live worker is reconciled down to ``stopped``, and the report itself reports
  ``incomplete`` whenever a selected page still owes unsettled work.
* **An absent prerequisite is not a failure.** Missing credentials, an
  unavailable route, or an unsettled glossary are persisted as one blocked
  document job with an actionable next step, while the affected page-stage
  ledger entries stay ``pending``.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator, model_validator

from .book_repair_coordinator import (
    RepairCoordinatorRecord,
    read_repair_coordinator_record,
    repair_coordinator_path,
)
from .book_service import (
    API_CREDENTIAL_ENV_VAR,
    BookServiceError,
    RunReadiness,
    build_run_spec,
    execute_book_run,
    probe_run_readiness,
    read_book_batch_manifest,
    resolve_run_binding,
    resolve_run_dir,
)
from .book_workflow import (
    BOOK_REVIEW_MANIFEST_NAME,
    BOOK_TRANSLATION_MANIFEST_NAME,
    BookBatchManifest,
    BookCallReceipt,
    BookStageReceiptTotals,
    ReceiptTotals,
    book_review_dir,
    book_run_receipts,
    book_translation_dir,
)
from .full_book import (
    LEDGER_ARTIFACT_NAME,
    MAX_BOOK_PAGES,
    MAX_STAGE_ATTEMPTS,
    REPORT_ARTIFACT_NAME,
    BookStage,
    FullBookCancelled,
    FullBookLedger,
    FullBookRunReport,
    FullBookRunSpec,
    PageLedger,
    StageEntry,
    StageState,
    ledger_stage_input,
    read_ledger,
    read_report,
    stage_config_identity,
    write_ledger,
)
from .manifest import NonEmptyString, Sha256, StrictModel, atomic_write_json
from .mutation_lock import RunMutationBusy, RunMutationLockError, run_mutation_lock
from .progress import (
    PROGRESS_ARTIFACT_NAME,
    Clock,
    RunProgressState,
    aware_timestamp,
    read_progress,
    utc_now,
)
from .rendering import BOOK_ARTIFACT_NAME, BOOK_ROOT_DIR, BookAuditArtifact
from .rendering.audit import AuditStatus
from .run_request import (
    RunRequest,
    read_run_request,
    run_request_path,
    write_run_request,
)

JOB_ARTIFACT_NAME = "full-book/run.job.json"
RETRY_ARTIFACT_NAME = "full-book/run.retry.json"

DOCUMENT_MANIFEST_NAME = "manifest.json"
SOURCE_PDF_NAME = "source.pdf"

_MAX_JOB_BYTES = 4 * 1024 * 1024
_MAX_RETRY_BYTES = 16 * 1024 * 1024
_MAX_AUDIT_BYTES = 64 * 1024 * 1024

RelativePath = Annotated[str, Field(min_length=1)]

#: The plain pipeline rail, in dispatch order. `vision_correct` is optional and
#: is projected as `not_configured` when a run does not configure it.
STAGE_LABELS: tuple[tuple[BookStage, str], ...] = (
    (BookStage.RENDER, "Render"),
    (BookStage.OCR, "Read Japanese"),
    (BookStage.TRANSLATE, "Translate"),
    (BookStage.REVISE, "Review"),
    (BookStage.VISION_CORRECT, "Correct"),
    (BookStage.PROOF, "Build pages"),
)

DOCUMENT_STAGE_LABELS: tuple[tuple[str, str], ...] = (
    ("prepare", "Prepare"),
    ("audit", "Audit"),
    ("finish", "Finish"),
)

_REGISTRY_GUARD = threading.Lock()
_JOB_LOCKS: dict[Path, threading.RLock] = {}


# --------------------------------------------------------------------------- #
# Cooperative cancellation
# --------------------------------------------------------------------------- #


class ActiveProviderCall(StrictModel):
    """One provider request currently awaiting a response in this process."""

    stage: BookStage
    page_index: Annotated[int, Field(ge=0)]
    chunk_index: Annotated[int, Field(ge=0)]
    chunk_count: Annotated[int, Field(ge=1)]
    model: NonEmptyString
    region_count: Annotated[int, Field(ge=1)]
    started_at: datetime

    @field_validator("started_at")
    @classmethod
    def started_at_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @model_validator(mode="after")
    def chunk_is_inside_batch(self) -> ActiveProviderCall:
        if self.chunk_index >= self.chunk_count:
            raise ValueError("chunk_index must be smaller than chunk_count")
        return self


class CancellationToken:
    """One thread-safe stop signal plus live provider-call observability."""

    __slots__ = ("_active", "_clock", "_event", "_guard", "_next_call_id")

    def __init__(self, *, clock: Clock = utc_now) -> None:
        self._event = threading.Event()
        self._clock = clock
        self._guard = threading.Lock()
        self._active: dict[int, ActiveProviderCall] = {}
        self._next_call_id = 0

    def cancel(self) -> None:
        """Request that both scheduler layers stop submitting new work."""

        self._event.set()

    def is_cancelled(self) -> bool:
        """Report whether a stop has been requested."""

        return self._event.is_set()

    @property
    def cancelled(self) -> bool:
        """Report whether a stop has been requested."""

        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        """Stop the caller when a stop has already been requested."""

        if self._event.is_set():
            raise RunCancelled("the run was stopped after its current work")

    @contextmanager
    def provider_call(
        self,
        *,
        stage: BookStage,
        page_index: int,
        chunk_index: int,
        chunk_count: int,
        model: str,
        region_count: int,
    ) -> Generator[None]:
        """Track one already-submitted provider request until it returns."""

        call = ActiveProviderCall(
            stage=stage,
            page_index=page_index,
            chunk_index=chunk_index,
            chunk_count=chunk_count,
            model=model,
            region_count=region_count,
            started_at=aware_timestamp(self._clock()),
        )
        with self._guard:
            call_id = self._next_call_id
            self._next_call_id += 1
            self._active[call_id] = call
        try:
            yield
        finally:
            with self._guard:
                self._active.pop(call_id, None)

    def active_provider_calls(self) -> tuple[ActiveProviderCall, ...]:
        """Return a stable oldest-first snapshot for one dashboard poll."""

        with self._guard:
            return tuple(
                sorted(
                    self._active.values(),
                    key=lambda call: (
                        call.started_at,
                        call.stage.value,
                        call.page_index,
                        call.chunk_index,
                    ),
                )
            )


class RunCancelled(FullBookCancelled):
    """Raised when the coordinator stops one run's remaining work."""


def credentials_available() -> bool:
    """Report whether an API credential exists, without reading its value.

    The dotenv file is loaded into the process environment first so a locally
    configured key is not misreported as missing. The secret itself is never
    returned, persisted, or logged.
    """

    load_dotenv(override=False)
    return bool((os.environ.get(API_CREDENTIAL_ENV_VAR) or "").strip())


# --------------------------------------------------------------------------- #
# Coordinator errors
# --------------------------------------------------------------------------- #


class CoordinatorError(RuntimeError):
    """Raised when a coordinator operation cannot be honoured as requested."""


class JobAlreadyRunning(CoordinatorError):
    """The run already has a live worker in this process."""


class JobNotRunning(CoordinatorError):
    """The run has no live worker to stop."""


class JobStateConflict(CoordinatorError):
    """The persisted job state does not allow the requested operation."""


class JobBusy(CoordinatorError):
    """Another canonical mutation owns this run right now."""


# --------------------------------------------------------------------------- #
# Persisted job state
# --------------------------------------------------------------------------- #


class JobState(StrEnum):
    """One run's persisted document-level job state."""

    READY = "ready"
    RUNNING = "running"
    REPAIRING = "repairing"
    STOPPING = "stopping"
    STOPPED = "stopped"
    BLOCKED_CREDENTIALS = "blocked_credentials"
    BLOCKED_ROUTE = "blocked_route"
    BLOCKED_GLOSSARY = "blocked_glossary"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"
    COMPLETE = "complete"


BLOCKED_JOB_STATES = frozenset(
    {
        JobState.BLOCKED_CREDENTIALS,
        JobState.BLOCKED_ROUTE,
        JobState.BLOCKED_GLOSSARY,
    }
)
ACTIVE_JOB_STATES = frozenset({JobState.RUNNING, JobState.REPAIRING, JobState.STOPPING})
#: The states that have not finished an invocation, so they record no finish.
_UNFINISHED_JOB_STATES = ACTIVE_JOB_STATES | {JobState.READY}
_SETTLED_JOB_STATES = frozenset(
    {JobState.NEEDS_REVIEW, JobState.FAILED, JobState.COMPLETE}
)
#: The states a resume or retry may start from. `complete` has nothing to run.
RESUMABLE_JOB_STATES = frozenset(
    {JobState.READY, JobState.STOPPED, JobState.NEEDS_REVIEW, JobState.FAILED}
    | BLOCKED_JOB_STATES
)

_READINESS_JOB_STATES: dict[str, JobState] = {
    "blocked_glossary": JobState.BLOCKED_GLOSSARY,
    "blocked_credentials": JobState.BLOCKED_CREDENTIALS,
    "blocked_route": JobState.BLOCKED_ROUTE,
}


class JobBlock(StrictModel):
    """Why one document job cannot dispatch its remaining network stages."""

    kind: JobState
    message: NonEmptyString
    #: One actionable next step a reviewer can take.
    action: NonEmptyString
    #: The configured stages deliberately left pending in the ledger.
    pending_stages: tuple[BookStage, ...] = ()

    @model_validator(mode="after")
    def kind_is_blocked(self) -> JobBlock:
        if self.kind not in BLOCKED_JOB_STATES:
            raise ValueError(f"{self.kind.value} is not a blocked job state")
        return self


class JobCutoff(StrictModel):
    """Exactly where one invocation stopped, as its report recorded it."""

    observed_at: datetime
    report_status: RunProgressState
    dispatched_stages: Annotated[tuple[BookStage, ...], Field(min_length=1)]
    settled_pages: tuple[Annotated[int, Field(ge=0)], ...] = ()
    unsettled_pages: tuple[Annotated[int, Field(ge=0)], ...] = ()
    cancelled: bool = False

    @field_validator("observed_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @model_validator(mode="after")
    def cutoff_is_consistent(self) -> JobCutoff:
        if set(self.settled_pages) & set(self.unsettled_pages):
            raise ValueError("a page cannot be both settled and unsettled")
        if (self.report_status is RunProgressState.INCOMPLETE) != bool(
            self.unsettled_pages
        ):
            raise ValueError("unsettled pages must match an incomplete report")
        return self


class RunJob(StrictModel):
    """One run's persisted, authoritative document-level job state."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    state: JobState
    request_sha256: Sha256
    page_count: Annotated[int, Field(ge=1, le=MAX_BOOK_PAGES)]
    #: The pages a reviewer asked for, zero-based and always explicit.
    requested_pages: Annotated[
        tuple[Annotated[int, Field(ge=0)], ...], Field(min_length=1)
    ]
    #: The reference pages this selection needs but nobody requested.
    prerequisite_pages: tuple[Annotated[int, Field(ge=0)], ...] = ()
    whole_book: bool
    #: One monotonic counter per start, resume, or retry of this run.
    generation: Annotated[int, Field(ge=0)] = 0
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    stop_requested: bool = False
    owner_pid: Annotated[int, Field(ge=1)] | None = None
    message: NonEmptyString | None = None
    blocked: JobBlock | None = None
    cutoff: JobCutoff | None = None
    report_artifact: RelativePath | None = None
    retry_artifact: RelativePath | None = None

    @field_validator("created_at", "updated_at", "started_at", "finished_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime | None) -> datetime | None:
        return None if value is None else aware_timestamp(value)

    @model_validator(mode="after")
    def job_is_consistent(self) -> RunJob:
        _require_page_subset(self.requested_pages, self.page_count, "requested_pages")
        _require_page_subset(
            self.prerequisite_pages, self.page_count, "prerequisite_pages"
        )
        if set(self.requested_pages) & set(self.prerequisite_pages):
            raise ValueError("a page is either requested or a prerequisite, not both")
        if self.whole_book and (
            self.prerequisite_pages
            or self.requested_pages != tuple(range(self.page_count))
        ):
            raise ValueError("a whole-book job requests every page and no prerequisite")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot precede created_at")
        if self.state is JobState.READY:
            if self.generation != 0 or self.started_at is not None:
                raise ValueError("a ready job has not started an invocation")
        elif self.generation < 1 or self.started_at is None:
            raise ValueError("a started job records its generation and start time")
        if (self.state in _UNFINISHED_JOB_STATES) == (self.finished_at is not None):
            raise ValueError(
                "only a job that finished an invocation records finished_at"
            )
        if self.stop_requested and self.state not in {
            JobState.STOPPING,
            JobState.STOPPED,
        }:
            raise ValueError("only a stopping or stopped job requests a stop")
        # A blocked probe may already be recorded while the local stages it does
        # allow are running, so `blocked` may accompany `running`. It can never
        # disagree with a blocked state and never accompany a settled one.
        if (
            self.blocked is not None
            and self.blocked.kind is not self.state
            and self.state in BLOCKED_JOB_STATES | _SETTLED_JOB_STATES
        ):
            raise ValueError("a recorded block must match the job state")
        if self.state in BLOCKED_JOB_STATES and self.blocked is None:
            raise ValueError("a blocked job records why it is blocked")
        if self.state is JobState.COMPLETE:
            if self.blocked is not None:
                raise ValueError("a blocked job is never complete")
            if self.cutoff is None or self.cutoff.unsettled_pages:
                raise ValueError("a complete job settles every selected page")
            if self.cutoff.report_status is not RunProgressState.COMPLETE:
                raise ValueError("a complete job requires a complete run report")
        return self

    @property
    def selected_pages(self) -> tuple[int, ...]:
        """Return every scheduled page, requested and prerequisite alike."""

        return tuple(sorted({*self.requested_pages, *self.prerequisite_pages}))

    def labels_page(self, page_index: int) -> Literal["requested", "prerequisite"]:
        """Report how one scheduled page must be reported to a reviewer."""

        if page_index in self.requested_pages:
            return "requested"
        if page_index in self.prerequisite_pages:
            return "prerequisite"
        raise KeyError(page_index)


def run_job_path(run_dir: str | Path) -> Path:
    """Return the persisted job artifact path for one run."""

    return Path(run_dir).joinpath(*PurePosixPath(JOB_ARTIFACT_NAME).parts)


def write_run_job(path: str | Path, job: RunJob) -> bool:
    """Atomically persist one run's job state with deterministic encoding."""

    return atomic_write_json(Path(path), job)


def read_run_job(path: str | Path) -> RunJob:
    """Read one bounded, strictly validated job artifact."""

    artifact = Path(path)
    with artifact.open("rb") as stream:
        payload = stream.read(_MAX_JOB_BYTES + 1)
    if len(payload) > _MAX_JOB_BYTES:
        raise ValueError(f"job artifact exceeds {_MAX_JOB_BYTES} bytes")
    return RunJob.model_validate_json(payload)


def initial_run_job(
    request: RunRequest,
    *,
    clock: Clock = utc_now,
    latest_identity: bool = False,
) -> RunJob:
    """Return the ready job one persisted request describes before it runs."""

    now = aware_timestamp(clock())
    requested = (
        tuple(range(request.page_count))
        if request.requested_pages is None
        else request.requested_pages
    )
    return RunJob(
        document_id=request.document_id,
        state=JobState.READY,
        request_sha256=(
            request.latest_request_sha256()
            if latest_identity
            else request.request_sha256()
        ),
        page_count=request.page_count,
        requested_pages=requested,
        prerequisite_pages=request.prerequisite_pages,
        whole_book=request.is_whole_book,
        created_at=now,
        updated_at=now,
    )


def _reconstructed_run_job(
    root: Path,
    request: RunRequest,
    report: FullBookRunReport | None,
    *,
    clock: Clock,
) -> RunJob:
    """Recover a pre-coordinator invocation only when its exact spec still matches."""

    initial = initial_run_job(request, clock=clock)
    if report is None or report.selected_pages != initial.selected_pages:
        return initial
    ledger = _read_optional_ledger(root / LEDGER_ARTIFACT_NAME)
    if ledger is None:
        return initial
    try:
        expected = build_run_spec(request, resolve_run_binding(root, request))
    except (BookServiceError, OSError, ValueError):
        return initial
    if ledger.spec != expected:
        return initial
    state, message = _settled_state(report)
    return RunJob(
        document_id=initial.document_id,
        state=state,
        request_sha256=initial.request_sha256,
        page_count=initial.page_count,
        requested_pages=initial.requested_pages,
        prerequisite_pages=initial.prerequisite_pages,
        whole_book=initial.whole_book,
        generation=1,
        created_at=report.started_at,
        updated_at=report.updated_at,
        started_at=report.started_at,
        finished_at=report.updated_at,
        stop_requested=state is JobState.STOPPED and report.cancelled,
        message=message,
        cutoff=_cutoff(report, cancelled=report.cancelled, clock=clock),
        report_artifact=REPORT_ARTIFACT_NAME,
    )


# --------------------------------------------------------------------------- #
# Retry decisions
# --------------------------------------------------------------------------- #

RetryClassification = Literal[
    "retryable",
    "invalidated_upstream",
    "invalidated_config",
    "final_invariant",
]

_RESETTABLE_CLASSIFICATIONS = frozenset(
    {"retryable", "invalidated_upstream", "invalidated_config"}
)


class RetryEntry(StrictModel):
    """One exact failed page-stage a retry decision classified."""

    page_index: Annotated[int, Field(ge=0)]
    stage: BookStage
    classification: RetryClassification
    prior_attempts: Annotated[int, Field(ge=1)]
    detail: NonEmptyString
    #: The identities the failure was recorded against.
    recorded_input_identity: Sha256 | None = None
    recorded_config_identity: Sha256 | None = None
    #: The identities this configuration would attempt now.
    current_input_identity: Sha256 | None = None
    current_config_identity: Sha256
    reset: bool

    @model_validator(mode="after")
    def reset_matches_classification(self) -> RetryEntry:
        if self.reset != (self.classification in _RESETTABLE_CLASSIFICATIONS):
            raise ValueError("only a retryable or invalidated entry may be reset")
        return self


class RetryDecision(StrictModel):
    """The atomic record of exactly one `Retry eligible failures` decision."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    decided_at: datetime
    #: One monotonic counter per recorded decision for this run.
    decision_index: Annotated[int, Field(ge=1)]
    request_sha256: Sha256
    reviewer_reason: NonEmptyString
    #: The bounded attempts each reset entry may now spend.
    attempt_allowance: Annotated[int, Field(ge=1, le=MAX_STAGE_ATTEMPTS)]
    entries: tuple[RetryEntry, ...] = ()
    previous_decision_sha256: Sha256 | None = None

    @field_validator("decided_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @model_validator(mode="after")
    def entries_are_exact(self) -> RetryDecision:
        keys = [(entry.page_index, entry.stage.value) for entry in self.entries]
        if keys != sorted(set(keys)):
            raise ValueError("retry entries must be unique and in page-stage order")
        return self

    @property
    def reset_entries(self) -> tuple[RetryEntry, ...]:
        """Return only the entries this decision gave a fresh allowance."""

        return tuple(entry for entry in self.entries if entry.reset)


def run_retry_path(run_dir: str | Path) -> Path:
    """Return the persisted retry-decision artifact path for one run."""

    return Path(run_dir).joinpath(*PurePosixPath(RETRY_ARTIFACT_NAME).parts)


def write_retry_decision(path: str | Path, decision: RetryDecision) -> bool:
    """Atomically persist one retry decision with deterministic encoding."""

    return atomic_write_json(Path(path), decision)


def read_retry_decision(path: str | Path) -> RetryDecision:
    """Read one bounded, strictly validated retry-decision artifact."""

    artifact = Path(path)
    with artifact.open("rb") as stream:
        payload = stream.read(_MAX_RETRY_BYTES + 1)
    if len(payload) > _MAX_RETRY_BYTES:
        raise ValueError(f"retry artifact exceeds {_MAX_RETRY_BYTES} bytes")
    return RetryDecision.model_validate_json(payload)


def classify_retry(
    ledger: FullBookLedger,
    spec: FullBookRunSpec,
    *,
    reviewer_reason: str,
    request_sha256: str,
    decision_index: int,
    previous_decision_sha256: str | None = None,
    clock: Clock = utc_now,
) -> RetryDecision:
    """Classify every failed page-stage this configuration may attempt again.

    Only a failure the adapter declared retryable, or an entry whose recorded
    upstream or configuration identity no longer matches what this request would
    send, receives a fresh bounded allowance. A final invariant failure stays a
    review item, so repeatedly asking for a retry cannot replay it.
    """

    pages = {page.page_index: page for page in ledger.pages}
    entries: list[RetryEntry] = []
    for page_index in spec.selected_pages:
        page = pages[page_index]
        for entry in page.stages:
            if entry.state is not StageState.FAILED:
                continue
            config_identity = stage_config_identity(spec, entry.stage)
            resolved = ledger_stage_input(ledger, page_index, entry.stage)
            current_input = None if resolved is None else resolved.identity
            if entry.retryable:
                classification: RetryClassification = "retryable"
            elif entry.config_identity != config_identity:
                classification = "invalidated_config"
            elif entry.input_identity != current_input:
                classification = "invalidated_upstream"
            else:
                classification = "final_invariant"
            entries.append(
                RetryEntry(
                    page_index=page_index,
                    stage=entry.stage,
                    classification=classification,
                    prior_attempts=entry.attempts,
                    detail=entry.detail or f"{entry.stage.value} failed",
                    recorded_input_identity=entry.input_identity,
                    recorded_config_identity=entry.config_identity,
                    current_input_identity=current_input,
                    current_config_identity=config_identity,
                    reset=classification in _RESETTABLE_CLASSIFICATIONS,
                )
            )
    return RetryDecision(
        document_id=spec.document_id,
        decided_at=aware_timestamp(clock()),
        decision_index=decision_index,
        request_sha256=request_sha256,
        reviewer_reason=reviewer_reason,
        attempt_allowance=spec.max_attempts,
        entries=tuple(entries),
        previous_decision_sha256=previous_decision_sha256,
    )


def apply_retry_decision(
    ledger: FullBookLedger, decision: RetryDecision, *, clock: Clock = utc_now
) -> FullBookLedger:
    """Return the ledger with exactly this decision's reset entries pending.

    Accepted work is untouched: only the classified failed entries lose their
    exhausted attempts, and their recorded evidence survives inside the
    persisted decision artifact.
    """

    reset = {(entry.page_index, entry.stage) for entry in decision.reset_entries}
    if not reset:
        return ledger
    now = max(aware_timestamp(clock()), ledger.updated_at)
    pages = tuple(
        PageLedger(
            page_index=page.page_index,
            stages=tuple(
                StageEntry(
                    stage=entry.stage,
                    state=StageState.PENDING,
                    attempts=0,
                    updated_at=now,
                )
                if (page.page_index, entry.stage) in reset
                else entry
                for entry in page.stages
            ),
        )
        for page in ledger.pages
    )
    return FullBookLedger(
        spec=ledger.spec,
        started_at=ledger.started_at,
        updated_at=now,
        pages=pages,
    )


# --------------------------------------------------------------------------- #
# Progress projection
# --------------------------------------------------------------------------- #


class StageCounts(StrictModel):
    """Exact page counts by persisted ledger state."""

    pending: Annotated[int, Field(ge=0)] = 0
    running: Annotated[int, Field(ge=0)] = 0
    complete: Annotated[int, Field(ge=0)] = 0
    needs_review: Annotated[int, Field(ge=0)] = 0
    failed: Annotated[int, Field(ge=0)] = 0

    @property
    def total(self) -> int:
        """Return every counted page."""

        return (
            self.pending
            + self.running
            + self.complete
            + self.needs_review
            + self.failed
        )


class StageRail(StrictModel):
    """One page-scoped stage of the fold-line rail."""

    stage: BookStage
    label: NonEmptyString
    configured: bool
    state: Literal[
        "not_configured", "pending", "running", "complete", "needs_review", "failed"
    ]
    counts: StageCounts
    #: The same counts restricted to the pages a reviewer asked for.
    requested: StageCounts
    #: The same counts restricted to auto-included reference prerequisites.
    prerequisite: StageCounts

    @model_validator(mode="after")
    def configuration_matches_state(self) -> StageRail:
        if self.configured == (self.state == "not_configured"):
            raise ValueError("an unconfigured stage is the only not_configured one")
        return self


class DocumentStageProjection(StrictModel):
    """One document-scoped state read from its own persisted artifact."""

    name: Literal["prepare", "audit", "finish"]
    label: NonEmptyString
    state: Literal["pending", "running", "blocked", "complete", "failed"]
    detail: NonEmptyString | None = None
    artifact: RelativePath | None = None


class PageState(StrictModel):
    """One scheduled page's projected state and its reviewer label."""

    page_index: Annotated[int, Field(ge=0)]
    label: Literal["requested", "prerequisite"]
    state: Literal["pending", "running", "complete", "needs_review", "failed"]
    #: The stage that currently owns this page, or None once it is accepted.
    stage: BookStage | None = None
    detail: NonEmptyString | None = None
    output_artifact: RelativePath | None = None


class RunUsage(StrictModel):
    """Receipt-backed usage evidence plus wall time for the selected run.

    Every request, token, and cost total is summed over the canonical
    deduplicated receipt set reconstructed from persisted chunk evidence, so a
    partial, stopped, or resumed run reports each paid response exactly once and
    never an estimated one. `receipts` is a bounded, dearest-first sample of the
    same set; `totals.receipts` always counts every receipt behind the sums.
    Only an actively running or stopping job advances elapsed wall time from its
    persisted start using the projection's clock.
    """

    reused_stages: Annotated[int, Field(ge=0)] = 0
    executed_attempts: Annotated[int, Field(ge=0)] = 0
    #: Attempts beyond the first. Current manifest-backed whole-book translation
    #: and review batches project their maximum page high-water mark once;
    #: independent or unmatched ledger entries retain their per-page sum.
    retries: Annotated[int, Field(ge=0)] = 0
    cache_hits: Annotated[int, Field(ge=0)] | None = None
    #: The pre-dispatch estimate the persisted batch manifests recorded.
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    #: Cumulative receipt-backed accounting for every network stage.
    totals: ReceiptTotals = ReceiptTotals()
    #: The same accounting, split by the stage that paid for it.
    stage_totals: tuple[BookStageReceiptTotals, ...] = ()
    #: Bounded per-call evidence, most expensive first, then document order.
    receipts: tuple[BookCallReceipt, ...] = ()
    started_at: datetime | None = None
    updated_at: datetime | None = None
    elapsed_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None

    @field_validator("started_at", "updated_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime | None) -> datetime | None:
        return None if value is None else aware_timestamp(value)


class RunProgressProjection(StrictModel):
    """The deterministic, JSON-ready projection the browser polls."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    job: RunJob
    blocked: JobBlock | None = None
    stages: Annotated[tuple[StageRail, ...], Field(min_length=1)]
    document: Annotated[tuple[DocumentStageProjection, ...], Field(min_length=1)]
    pages: tuple[PageState, ...] = ()
    active_provider_calls: tuple[ActiveProviderCall, ...] = ()
    usage: RunUsage
    #: Present once an invocation has written its report.
    report_status: RunProgressState | None = None
    ledger_artifact: RelativePath | None = None
    report_artifact: RelativePath | None = None
    progress_artifact: RelativePath | None = None
    retry_artifact: RelativePath | None = None
    repair: RepairCoordinatorRecord | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


def project_progress(
    run_dir: str | Path,
    job: RunJob,
    *,
    clock: Clock = utc_now,
    active_provider_calls: Sequence[ActiveProviderCall] = (),
) -> RunProgressProjection:
    """Project one run's persisted evidence into the browser's progress view.

    Every count comes from the persisted ledger, every cost from a persisted
    batch manifest, and every document-level state from its own artifact. When an
    artifact does not exist yet, the projection reports `pending` rather than
    inventing a number. Active elapsed wall time advances from persisted start
    evidence using ``clock``; settled jobs remain fixed to persisted timestamps.
    """

    root = Path(run_dir)
    ledger = _read_optional_ledger(root / LEDGER_ARTIFACT_NAME)
    report = _read_optional_report(root / REPORT_ARTIFACT_NAME)
    request = _read_optional_request(root)
    repair_path = repair_coordinator_path(root)
    repair = (
        read_repair_coordinator_record(repair_path) if repair_path.is_file() else None
    )
    configured = _configured_stages(ledger, request)
    selected = job.selected_pages
    return RunProgressProjection(
        document_id=job.document_id,
        job=job,
        blocked=job.blocked,
        repair=repair,
        active_provider_calls=tuple(active_provider_calls),
        stages=_stage_rails(ledger, job, configured=configured, selected=selected),
        document=_document_rails(root, job),
        pages=_page_states(ledger, job, selected=selected),
        usage=_usage(root, ledger, report, job=job, clock=clock),
        report_status=None if report is None else report.status,
        ledger_artifact=(
            LEDGER_ARTIFACT_NAME if (root / LEDGER_ARTIFACT_NAME).is_file() else None
        ),
        report_artifact=(
            REPORT_ARTIFACT_NAME if (root / REPORT_ARTIFACT_NAME).is_file() else None
        ),
        progress_artifact=(
            PROGRESS_ARTIFACT_NAME
            if (root / PROGRESS_ARTIFACT_NAME).is_file()
            else None
        ),
        retry_artifact=(
            RETRY_ARTIFACT_NAME if run_retry_path(root).is_file() else None
        ),
    )


def _configured_stages(
    ledger: FullBookLedger | None, request: RunRequest | None
) -> tuple[BookStage, ...]:
    """Return the stages this run configures, preferring persisted evidence."""

    if ledger is not None:
        return ledger.spec.stages
    if request is not None and request.workflow.vision_corrective is None:
        return tuple(
            stage for stage, _ in STAGE_LABELS if stage is not BookStage.VISION_CORRECT
        )
    return tuple(stage for stage, _ in STAGE_LABELS)


def _stage_rails(
    ledger: FullBookLedger | None,
    job: RunJob,
    *,
    configured: tuple[BookStage, ...],
    selected: tuple[int, ...],
) -> tuple[StageRail, ...]:
    pages = {} if ledger is None else {page.page_index: page for page in ledger.pages}
    rails: list[StageRail] = []
    for stage, label in STAGE_LABELS:
        if stage not in configured:
            rails.append(
                StageRail(
                    stage=stage,
                    label=label,
                    configured=False,
                    state="not_configured",
                    counts=StageCounts(),
                    requested=StageCounts(),
                    prerequisite=StageCounts(),
                )
            )
            continue
        overall: dict[str, int] = {}
        requested: dict[str, int] = {}
        prerequisite: dict[str, int] = {}
        for page_index in selected:
            page = pages.get(page_index)
            entry = None if page is None else _entry_for(page, stage)
            state = StageState.PENDING if entry is None else entry.state
            bucket = (
                requested
                if job.labels_page(page_index) == "requested"
                else prerequisite
            )
            overall[state.value] = overall.get(state.value, 0) + 1
            bucket[state.value] = bucket.get(state.value, 0) + 1
        counts = StageCounts(**overall)
        rails.append(
            StageRail(
                stage=stage,
                label=label,
                configured=True,
                state=_rail_state(counts),
                counts=counts,
                requested=StageCounts(**requested),
                prerequisite=StageCounts(**prerequisite),
            )
        )
    return tuple(rails)


def _rail_state(
    counts: StageCounts,
) -> Literal["pending", "running", "complete", "needs_review", "failed"]:
    if counts.failed:
        return "failed"
    if counts.needs_review:
        return "needs_review"
    if counts.running:
        return "running"
    if counts.complete and counts.complete == counts.total:
        return "complete"
    if counts.complete:
        return "running"
    return "pending"


def _entry_for(page: PageLedger, stage: BookStage) -> StageEntry | None:
    for entry in page.stages:
        if entry.stage is stage:
            return entry
    return None


def _page_states(
    ledger: FullBookLedger | None, job: RunJob, *, selected: tuple[int, ...]
) -> tuple[PageState, ...]:
    if ledger is None:
        return tuple(
            PageState(
                page_index=page_index,
                label=job.labels_page(page_index),
                state="pending",
                stage=None,
            )
            for page_index in selected
        )
    pages = {page.page_index: page for page in ledger.pages}
    states: list[PageState] = []
    for page_index in selected:
        page = pages[page_index]
        corrective = _entry_for(page, BookStage.VISION_CORRECT)
        states.append(
            _page_state(
                page,
                label=job.labels_page(page_index),
                corrective_owned=(
                    corrective is not None
                    and corrective.state is not StageState.PENDING
                ),
            )
        )
    return tuple(states)


#: A page reports the most severe outcome it still owes, so a failed later stage
#: is never projected as a milder earlier review.
_UNSETTLED_SEVERITY: dict[StageState, int] = {
    StageState.PENDING: 0,
    StageState.RUNNING: 1,
    StageState.NEEDS_REVIEW: 2,
    StageState.FAILED: 3,
}

_PAGE_STATE_NAMES: dict[StageState, str] = {
    StageState.PENDING: "pending",
    StageState.RUNNING: "running",
    StageState.NEEDS_REVIEW: "needs_review",
    StageState.FAILED: "failed",
}


def _page_state(
    page: PageLedger,
    *,
    label: Literal["requested", "prerequisite"],
    corrective_owned: bool,
) -> PageState:
    """Project one page as the most severe outcome it still owes.

    Corrective vision is dispatched to settle exactly the review the revise
    stage could not, so once it has run, its own outcome — a completion, a
    failure, or a degraded review — is the reason a reviewer must read, and the
    revise review it replaced is no longer the page's state. Among the remaining
    unsettled stages the most severe outcome wins, so a corrective failure is
    never reported as the milder earlier review that provoked it. Equally severe
    outcomes keep canonical pipeline order.
    """

    unsettled = [
        entry
        for entry in page.stages
        if entry.state is not StageState.COMPLETE
        and not (
            corrective_owned
            and entry.stage is BookStage.REVISE
            and entry.state is StageState.NEEDS_REVIEW
        )
    ]
    if not unsettled:
        return PageState(
            page_index=page.page_index,
            label=label,
            state="complete",
            stage=None,
            output_artifact=page.stages[-1].output_artifact,
        )
    entry = max(unsettled, key=lambda candidate: _UNSETTLED_SEVERITY[candidate.state])
    return PageState(
        page_index=page.page_index,
        label=label,
        state=_PAGE_STATE_NAMES[entry.state],  # type: ignore[arg-type]
        stage=entry.stage,
        detail=entry.detail,
        output_artifact=entry.output_artifact,
    )


def _run_relative_existing_file(root: Path, value: str | None) -> str | None:
    """Confine an artifact recorded by legacy audits to this run."""

    if value is None:
        return None
    raw = Path(value)
    candidate = raw if raw.is_absolute() else root.joinpath(*PurePosixPath(value).parts)
    try:
        resolved_root = root.resolve(strict=True)
        resolved = candidate.resolve(strict=True)
        relative = resolved.relative_to(resolved_root)
    except (OSError, ValueError):
        return None
    if not resolved.is_file():
        return None
    return PurePosixPath(relative).as_posix()


def _document_rails(root: Path, job: RunJob) -> tuple[DocumentStageProjection, ...]:
    labels = dict(DOCUMENT_STAGE_LABELS)
    audit_relative = f"{BOOK_ROOT_DIR}/{BOOK_ARTIFACT_NAME}"
    audit = _read_optional_audit(root / BOOK_ROOT_DIR / BOOK_ARTIFACT_NAME)
    prepare = _prepare_projection(root, labels["prepare"])
    if audit is None:
        audit_state: Literal["pending", "running", "blocked", "complete", "failed"] = (
            "blocked" if job.blocked is not None else "pending"
        )
        audit_detail = (
            job.blocked.message
            if job.blocked is not None
            else "the whole-book audit has not run for this run yet"
        )
        audit_artifact = None
        finish = DocumentStageProjection(
            name="finish",
            label=labels["finish"],
            state="blocked" if job.blocked is not None else "pending",
            detail=(
                "an accepted PDF is offered only after the production finalizer passes"
            ),
        )
    else:
        passed = audit.status is AuditStatus.PASS
        audit_state = "complete" if passed else "failed"
        audit_detail = _audit_detail(audit)
        audit_artifact = audit_relative
        book_pdf = _run_relative_existing_file(root, audit.book_pdf)
        accepted = passed and book_pdf is not None
        finish = DocumentStageProjection(
            name="finish",
            label=labels["finish"],
            state="complete" if accepted else "failed" if not passed else "pending",
            detail=(
                None
                if accepted
                else "the audited book PDF is not on disk"
                if passed
                else "the production finalizer did not accept this book"
            ),
            artifact=book_pdf if accepted else None,
        )
    return (
        prepare,
        DocumentStageProjection(
            name="audit",
            label=labels["audit"],
            state=audit_state,
            detail=audit_detail,
            artifact=audit_artifact,
        ),
        finish,
    )


def _audit_detail(audit: BookAuditArtifact) -> str:
    blocking = [
        check.message
        for check in audit.checks
        if check.blocking and check.status is not AuditStatus.PASS
    ]
    if not blocking:
        return f"{len(audit.pages)} audited pages"
    return "; ".join(blocking)


def _prepare_projection(root: Path, label: str) -> DocumentStageProjection:
    missing = [
        name
        for name, path in (
            ("immutable source snapshot", root / SOURCE_PDF_NAME),
            ("document manifest", root / DOCUMENT_MANIFEST_NAME),
            ("run request", run_request_path(root)),
        )
        if not path.is_file()
    ]
    if not missing:
        return DocumentStageProjection(
            name="prepare",
            label=label,
            state="complete",
            detail=None,
            artifact=DOCUMENT_MANIFEST_NAME,
        )
    return DocumentStageProjection(
        name="prepare",
        label=label,
        state="running" if len(missing) < 3 else "pending",
        detail="missing " + ", ".join(missing),
    )


def _batch_manifests(
    root: Path,
) -> tuple[BookBatchManifest | None, BookBatchManifest | None]:
    return (
        read_book_batch_manifest(
            book_translation_dir(root) / BOOK_TRANSLATION_MANIFEST_NAME
        ),
        read_book_batch_manifest(book_review_dir(root) / BOOK_REVIEW_MANIFEST_NAME),
    )


def _projected_retries(
    ledger: FullBookLedger,
    manifests: tuple[BookBatchManifest | None, BookBatchManifest | None],
) -> int:
    """Project shared batch retry epochs without changing persisted attempts."""

    shared: dict[BookStage, int] = {}
    for stage, manifest in zip(
        (BookStage.TRANSLATE, BookStage.REVISE), manifests, strict=True
    ):
        if manifest is None or manifest.stage is not stage:
            continue
        try:
            configuration = ledger.spec.stage_configuration(stage)
        except ValueError:
            continue
        current_identity = stage_config_identity(ledger.spec, stage)
        entries = [
            entry
            for page in ledger.pages
            for entry in page.stages
            if entry.stage is stage
        ]
        if (
            manifest.document_id != ledger.spec.document_id
            or manifest.config_sha256 != configuration.config_sha256
            or any(
                entry.attempts > 0 and entry.config_identity != current_identity
                for entry in entries
            )
        ):
            continue
        shared[stage] = max(
            (max(entry.attempts - 1, 0) for entry in entries), default=0
        )

    return sum(shared.values()) + sum(
        max(entry.attempts - 1, 0)
        for page in ledger.pages
        for entry in page.stages
        if entry.stage not in shared
    )


def _usage(
    root: Path,
    ledger: FullBookLedger | None,
    report: FullBookRunReport | None,
    *,
    job: RunJob,
    clock: Clock,
) -> RunUsage:
    manifests = _batch_manifests(root)
    cache_hits: int | None = None
    estimated: float | None = None
    for manifest in manifests:
        if manifest is None:
            continue
        cache_hits = (cache_hits or 0) + manifest.cache_hits
        if manifest.estimated_cost is not None:
            estimated = (estimated or 0.0) + manifest.estimated_cost
    # One canonical receipt set answers every count: a page that settled
    # contributes its own chunk evidence, a partial or stopped page contributes
    # its standalone chunks, and no request digest is ever counted twice.
    receipts = book_run_receipts(root, document_id=job.document_id, manifests=manifests)
    retries = 0 if ledger is None else _projected_retries(ledger, manifests)
    started_at = None
    updated_at = None
    elapsed = None
    progress_path = root / PROGRESS_ARTIFACT_NAME
    if progress_path.is_file():
        try:
            progress = read_progress(progress_path)
        except (OSError, ValueError):
            progress = None
        if progress is not None:
            started_at = progress.started_at
            updated_at = progress.updated_at
    if job.state in ACTIVE_JOB_STATES:
        if job.started_at is not None:
            started_at = (
                job.started_at
                if started_at is None
                else max(started_at, job.started_at)
            )
        if started_at is not None:
            updated_at = max(
                aware_timestamp(clock()),
                started_at,
                updated_at or started_at,
            )
    if started_at is not None and updated_at is not None:
        elapsed = max((updated_at - started_at).total_seconds(), 0.0)
    return RunUsage(
        reused_stages=0 if report is None else report.reused_stages,
        executed_attempts=0 if report is None else report.executed_attempts,
        retries=retries,
        cache_hits=cache_hits,
        totals=receipts.totals(),
        stage_totals=receipts.stage_totals(),
        receipts=receipts.most_expensive_first(),
        estimated_cost=None if estimated is None else round(estimated, 12),
        started_at=started_at,
        updated_at=updated_at,
        elapsed_seconds=elapsed,
    )


# --------------------------------------------------------------------------- #
# The coordinator
# --------------------------------------------------------------------------- #


class _LiveRun:
    """One in-process invocation of exactly one run."""

    __slots__ = ("generation", "thread", "token")

    def __init__(
        self, thread: threading.Thread, token: CancellationToken, generation: int
    ) -> None:
        self.thread = thread
        self.token = token
        self.generation = generation


class RunCoordinator:
    """Runs whole-book work in the background for one local run root.

    Every mutating method holds the run's coordinator lock, so request saves,
    starts, stops, resumes, and retries cannot interleave. Request persistence
    and dispatch handoff also hold the canonical mutation boundary used by
    `execute_book_run`, so review edits, page reruns, and another process cannot
    race the authoritative request/job transition.
    """

    def __init__(self, run_root: str | Path, *, clock: Clock = utc_now) -> None:
        self._run_root = Path(run_root).expanduser()
        self._clock = clock
        self._guard = threading.Lock()
        self._live: dict[Path, _LiveRun] = {}

    # -- inspection -------------------------------------------------------- #

    @property
    def run_root(self) -> Path:
        """Return the run root this coordinator serves."""

        return self._run_root

    def job(self, run_dir: str | Path) -> RunJob:
        """Return one run's authoritative job state, reconciled with reality.

        A persisted `running` or `stopping` job whose worker no longer exists is
        rewritten as `stopped`, so a restarted server never shows work that is
        not happening and never shows interrupted work as complete.
        """

        root = resolve_run_dir(run_dir)
        with _job_lock(root):
            return self._reconciled(root, self._require_job(root))

    def progress(self, run_dir: str | Path) -> RunProgressProjection:
        """Project persisted progress plus this process's live provider calls."""

        root = resolve_run_dir(run_dir)
        with _job_lock(root):
            job = self._reconciled(root, self._require_job(root))
            live = self._live_run(root)
            active_provider_calls = (
                live.token.active_provider_calls()
                if live is not None and live.generation == job.generation
                else ()
            )
            return project_progress(
                root,
                job,
                clock=self._clock,
                active_provider_calls=active_provider_calls,
            )

    def save_request(self, run_dir: str | Path, request: RunRequest) -> RunJob:
        """Persist one request and its matching ready job as one transition.

        The per-run coordinator lock excludes starts in this process. The
        canonical mutation boundary excludes execution and review mutations in
        every process. An active persisted job is never rewritten by a settings
        save, even if its worker belongs to another coordinator.
        """

        root = resolve_run_dir(run_dir)
        with _job_lock(root):
            current = self._read_job(root)
            if self._live_run(root) is not None or (
                current is not None and current.state in ACTIVE_JOB_STATES
            ):
                state = "running" if current is None else current.state.value
                raise JobAlreadyRunning(
                    f"settings cannot be saved while this run is {state}"
                )
            try:
                with run_mutation_lock(root, operation="run-request-save"):
                    # Re-read after taking the cross-process boundary. A second
                    # coordinator may have started this run while we waited.
                    current = self._read_job(root)
                    if current is not None and current.state in ACTIVE_JOB_STATES:
                        raise JobAlreadyRunning(
                            "settings cannot be saved while this run is "
                            f"{current.state.value}"
                        )
                    ready = initial_run_job(
                        request, clock=self._clock, latest_identity=True
                    )
                    write_run_request(run_request_path(root), request)
                    write_run_job(run_job_path(root), ready)
            except RunMutationBusy as error:
                raise JobBusy(str(error)) from error
            except RunMutationLockError as error:
                raise CoordinatorError(str(error)) from error
            return ready

    # -- lifecycle --------------------------------------------------------- #

    def start(self, run_dir: str | Path, request: RunRequest) -> RunJob:
        """Reset classified eligible failures, then dispatch in the background."""

        return self._launch(run_dir, request, operation="start")

    def resume(self, run_dir: str | Path, request: RunRequest) -> RunJob:
        """Re-probe prerequisites and reset only classified eligible failures."""

        return self._launch(run_dir, request, operation="resume")

    def retry(
        self,
        run_dir: str | Path,
        request: RunRequest,
        *,
        reviewer_reason: str = "reviewer requested a retry of eligible failures",
    ) -> RunJob:
        """Record one atomic retry decision, then continue the run.

        Only failures classified retryable, or entries invalidated by a changed
        upstream artifact or configuration, receive a fresh bounded allowance.
        """

        root = resolve_run_dir(run_dir)
        with _job_lock(root):
            job = self._reconciled(root, self._require_job(root))
            if job.request_sha256 != request.request_sha256():
                raise JobStateConflict(
                    "the persisted run request changed; reload it before retrying"
                )
            self._require_startable(root, job, operation="retry")
            return self._dispatch(
                root,
                request,
                job,
                operation="retry",
                reviewer_reason=reviewer_reason,
            )

    def stop(self, run_dir: str | Path) -> RunJob:
        """Ask both scheduler layers to stop after their current work."""

        root = resolve_run_dir(run_dir)
        with _job_lock(root):
            job = self._reconciled(root, self._require_job(root))
            live = self._live_run(root)
            if live is None:
                if job.state in ACTIVE_JOB_STATES:  # pragma: no cover - reconciled
                    raise JobStateConflict("the job state was already reconciled")
                raise JobNotRunning("this run has no live worker in this process")
            live.token.cancel()
            return self._persist(
                root,
                job,
                state=JobState.STOPPING,
                message=(
                    "stopping after the work already submitted settles and persists"
                ),
                stop_requested=True,
            )

    def reconcile_finalization(
        self, run_dir: str | Path, result: Mapping[str, object]
    ) -> RunJob:
        """Persist the same job disposition used after automatic finalization."""

        root = resolve_run_dir(run_dir)
        with _job_lock(root):
            job = self._reconciled(root, self._require_job(root))
            request_sha256 = result.get("request_sha256")
            if request_sha256 != job.request_sha256:
                raise JobStateConflict(
                    "manual finalization belongs to another persisted run request"
                )
            disposition = _finalization_state_from_summary(
                {"finalization_result": dict(result)}
            )
            if disposition is None:
                raise JobStateConflict(
                    "manual finalization returned no recognized disposition"
                )
            state, message = disposition
            return self._persist(
                root,
                job,
                state=state,
                message=message,
                cutoff=job.cutoff,
                blocked=None,
            )

    def shutdown(self, *, timeout: float | None = None) -> None:
        """Stop every live run cooperatively and wait for it to persist."""

        with self._guard:
            live = list(self._live.values())
        for run in live:
            run.token.cancel()
        for run in live:
            run.thread.join(timeout)

    # -- internals --------------------------------------------------------- #

    def _launch(
        self, run_dir: str | Path, request: RunRequest, *, operation: str
    ) -> RunJob:
        root = resolve_run_dir(run_dir)
        with _job_lock(root):
            job = self._read_job(root)
            if job is None:
                job = initial_run_job(request, clock=self._clock)
                write_run_job(run_job_path(root), job)
            else:
                job = self._reconciled(root, job)
            if job.request_sha256 != request.request_sha256():
                raise JobStateConflict(
                    f"the persisted run request changed; reload it before {operation}"
                )
            self._require_startable(root, job, operation=operation)
            return self._dispatch(root, request, job, operation=operation)

    def _require_startable(self, root: Path, job: RunJob, *, operation: str) -> None:
        if self._live_run(root) is not None:
            raise JobAlreadyRunning(f"this run is already {job.state.value}")
        if job.state in ACTIVE_JOB_STATES:  # pragma: no cover - reconciled above
            raise JobStateConflict(f"this run is {job.state.value}")
        if job.state is JobState.COMPLETE:
            raise JobStateConflict(
                f"this run is complete; there is nothing to {operation}"
            )
        if operation != "start" and job.state not in RESUMABLE_JOB_STATES:
            raise JobStateConflict(f"a {job.state.value} run cannot {operation}")

    def _dispatch(
        self,
        root: Path,
        request: RunRequest,
        job: RunJob,
        *,
        operation: str,
        reviewer_reason: str | None = None,
    ) -> RunJob:
        try:
            with run_mutation_lock(root, operation=f"run-{operation}-dispatch"):
                current = self._read_job(root) or job
                if (
                    current.generation != job.generation
                    or current.request_sha256 != request.request_sha256()
                ):
                    raise JobStateConflict(
                        "the persisted run request changed; reload it before "
                        f"{operation}"
                    )
                persisted_request = _read_optional_request(root)
                if persisted_request is not None and persisted_request != request:
                    raise JobStateConflict(
                        "the persisted run request changed; reload it before "
                        f"{operation}"
                    )
                self._require_startable(root, current, operation=operation)
                job = current
                decision = self._record_retry_locked(
                    root,
                    request,
                    reviewer_reason=reviewer_reason
                    or f"{operation} classified eligible failures before dispatch",
                )
                readiness = self._probe(root, request)
                blocked = _block_for(readiness)
                now = aware_timestamp(self._clock())
                started = RunJob(
                    document_id=request.document_id,
                    state=JobState.RUNNING,
                    request_sha256=request.request_sha256(),
                    page_count=request.page_count,
                    requested_pages=(
                        tuple(range(request.page_count))
                        if request.requested_pages is None
                        else request.requested_pages
                    ),
                    prerequisite_pages=request.prerequisite_pages,
                    whole_book=request.is_whole_book,
                    generation=job.generation + 1,
                    created_at=job.created_at,
                    updated_at=now,
                    started_at=now,
                    message=(
                        blocked.message
                        if blocked is not None
                        else f"{operation} dispatched in the background"
                    ),
                    owner_pid=os.getpid(),
                    blocked=blocked,
                    report_artifact=job.report_artifact,
                    retry_artifact=(
                        RETRY_ARTIFACT_NAME
                        if decision is not None
                        else job.retry_artifact
                    ),
                )
                write_run_job(run_job_path(root), started)
                token = CancellationToken(clock=self._clock)
                thread = threading.Thread(
                    target=self._execute,
                    args=(root, request, started, token),
                    name=f"origami-run-{root.name[:12]}",
                )
                with self._guard:
                    self._live[root] = _LiveRun(thread, token, started.generation)
        except RunMutationBusy as error:
            raise JobBusy(str(error)) from error
        except RunMutationLockError as error:  # pragma: no cover - filesystem policy
            raise CoordinatorError(str(error)) from error
        thread.start()
        return started

    def _probe(self, root: Path, request: RunRequest) -> RunReadiness:
        # Loading the local environment first keeps a configured key from being
        # misreported as an absent credential.
        credentials_available()
        return probe_run_readiness(root, request)

    def _execute(
        self,
        root: Path,
        request: RunRequest,
        job: RunJob,
        token: CancellationToken,
    ) -> None:
        summary: dict[str, Any] | None = None
        failure: str | None = None
        try:
            repair = request.workflow.repair
            if repair is not None and repair.enabled:
                summary = execute_book_run(
                    root,
                    request,
                    cancellation=token,
                    phase_observer=lambda phase: self._observe_phase(root, job, phase),
                )
            else:
                summary = execute_book_run(
                    root,
                    request,
                    cancellation=token,
                )
        except RunMutationBusy as error:
            failure = f"busy: {error}"
        except FullBookCancelled as error:  # pragma: no cover - defensive
            failure = f"stopped: {error}"
        except (
            BookServiceError,
            OSError,
            ValueError,
            RuntimeError,
        ) as error:
            failure = f"{type(error).__name__}: {error}"
        with _job_lock(root):
            self._settle(
                root,
                job,
                summary=summary,
                failure=failure,
                cancelled=token.is_cancelled(),
            )
            # Keep the generation registered until its authoritative job write
            # is complete. Progress and resume share this lock, so neither can
            # mistake the narrow execution/settlement gap for an orphaned run.
            with self._guard:
                live = self._live.get(root)
                if live is not None and live.generation == job.generation:
                    del self._live[root]

    def _observe_phase(
        self,
        root: Path,
        job: RunJob,
        phase: Literal["repairing"],
    ) -> None:
        """Persist the enabled-repair phase only after initial stages settle."""

        with _job_lock(root):
            current = self._read_job(root)
            if current is None or (
                current.generation != job.generation
                or current.request_sha256 != job.request_sha256
            ):
                return
            if phase == "repairing" and current.state is JobState.RUNNING:
                self._persist(
                    root,
                    current,
                    state=JobState.REPAIRING,
                    message="initial stages settled; bounded repair is running",
                    blocked=None,
                )

    def _settle(
        self,
        root: Path,
        job: RunJob,
        *,
        summary: dict[str, Any] | None,
        failure: str | None,
        cancelled: bool,
    ) -> RunJob:
        current = self._read_job(root)
        if current is None:
            raise CoordinatorError(
                "the run job disappeared before its generation could settle"
            )
        if (
            current.generation != job.generation
            or current.request_sha256 != job.request_sha256
        ):
            # Another transition won this run. This invocation's late
            # settlement must never overwrite that newer generation/request.
            return current
        job = current
        report = _read_optional_report(root / REPORT_ARTIFACT_NAME)
        cutoff = _cutoff(report, cancelled=cancelled, clock=self._clock)
        if failure is not None:
            state = (
                JobState.STOPPED
                if failure.startswith(("busy:", "stopped:"))
                else JobState.FAILED
            )
            return self._persist(
                root,
                job,
                state=state,
                message=failure,
                cutoff=cutoff,
                blocked=None if state is JobState.FAILED else job.blocked,
            )
        blocked = _block_from_summary(summary)
        if cancelled:
            return self._persist(
                root,
                job,
                state=JobState.STOPPED,
                message=(
                    "stopped after the submitted work settled; resume continues "
                    "from the persisted ledger"
                ),
                cutoff=cutoff,
                blocked=blocked,
                stop_requested=True,
            )
        finalization = _finalization_state_from_summary(summary)
        if finalization is not None:
            state, message = finalization
            return self._persist(
                root,
                job,
                state=state,
                message=message,
                cutoff=cutoff,
                blocked=None,
            )
        if blocked is not None:
            return self._persist(
                root,
                job,
                state=blocked.kind,
                message=blocked.message,
                cutoff=cutoff,
                blocked=blocked,
            )
        state, message = _settled_state(report)
        return self._persist(
            root, job, state=state, message=message, cutoff=cutoff, blocked=None
        )

    def _record_retry_locked(
        self, root: Path, request: RunRequest, *, reviewer_reason: str
    ) -> RetryDecision | None:
        """Classify and reset eligible failures inside the dispatch boundary."""

        ledger_path = root / LEDGER_ARTIFACT_NAME
        if not ledger_path.is_file():
            return None
        binding = resolve_run_binding(root, request)
        spec = build_run_spec(request, binding)
        retry_path = run_retry_path(root)
        previous = read_retry_decision(retry_path) if retry_path.is_file() else None
        ledger = read_ledger(ledger_path)
        decision = classify_retry(
            ledger,
            spec,
            reviewer_reason=reviewer_reason,
            request_sha256=request.request_sha256(),
            decision_index=1 if previous is None else previous.decision_index + 1,
            previous_decision_sha256=(
                None if previous is None else _digest_of(retry_path)
            ),
            clock=self._clock,
        )
        # The decision is the evidence for the reset, so it is persisted before
        # the ledger loses the exhausted attempts it describes.
        write_retry_decision(retry_path, decision)
        write_ledger(
            ledger_path,
            apply_retry_decision(ledger, decision, clock=self._clock),
        )
        return decision

    def _persist(
        self,
        root: Path,
        job: RunJob,
        *,
        state: JobState,
        message: str | None,
        blocked: JobBlock | None = None,
        cutoff: JobCutoff | None = None,
        stop_requested: bool | None = None,
    ) -> RunJob:
        now = max(aware_timestamp(self._clock()), job.updated_at)
        settled = state not in _UNFINISHED_JOB_STATES
        updated = RunJob(
            document_id=job.document_id,
            state=state,
            request_sha256=job.request_sha256,
            page_count=job.page_count,
            requested_pages=job.requested_pages,
            prerequisite_pages=job.prerequisite_pages,
            whole_book=job.whole_book,
            generation=job.generation,
            created_at=job.created_at,
            updated_at=now,
            started_at=job.started_at,
            finished_at=now if settled else None,
            stop_requested=(
                job.stop_requested if stop_requested is None else stop_requested
            ),
            owner_pid=job.owner_pid,
            message=message,
            blocked=blocked,
            cutoff=cutoff if cutoff is not None else job.cutoff,
            report_artifact=(
                REPORT_ARTIFACT_NAME
                if (root / REPORT_ARTIFACT_NAME).is_file()
                else job.report_artifact
            ),
            retry_artifact=job.retry_artifact,
        )
        write_run_job(run_job_path(root), updated)
        return updated

    def _reconciled(self, root: Path, job: RunJob) -> RunJob:
        """Return the job state persisted evidence can still justify."""

        if job.state is JobState.READY:
            request = _read_optional_request(root)
            report = _read_optional_report(root / REPORT_ARTIFACT_NAME)
            if request is not None:
                reconstructed = _reconstructed_run_job(
                    root, request, report, clock=self._clock
                )
                if reconstructed.state is not JobState.READY:
                    write_run_job(run_job_path(root), reconstructed)
                    return reconstructed
            return job
        if job.state not in ACTIVE_JOB_STATES:
            return job
        if self._live_run(root) is not None:
            return job
        if job.owner_pid != os.getpid() and _run_is_locked(root):
            # Another process still owns this run's canonical mutation boundary.
            return job
        report = _read_optional_report(root / REPORT_ARTIFACT_NAME)
        return self._persist(
            root,
            job,
            state=JobState.STOPPED,
            message=(
                "interrupted before completion; nothing recorded this invocation "
                "as finished, so resume continues from the persisted ledger"
            ),
            blocked=job.blocked,
            cutoff=_cutoff(report, cancelled=False, clock=self._clock),
        )

    def _live_run(self, root: Path) -> _LiveRun | None:
        with self._guard:
            return self._live.get(root)

    def _read_job(self, root: Path) -> RunJob | None:
        path = run_job_path(root)
        if not path.is_file():
            return None
        try:
            return read_run_job(path)
        except (OSError, ValueError) as error:
            raise CoordinatorError(f"unreadable run job artifact: {path}") from error

    def _require_job(self, root: Path) -> RunJob:
        job = self._read_job(root)
        if job is None:
            request = _read_optional_request(root)
            if request is None:
                raise JobStateConflict(
                    "this run has no persisted request; save a run request first"
                )
            report = _read_optional_report(root / REPORT_ARTIFACT_NAME)
            job = _reconstructed_run_job(root, request, report, clock=self._clock)
            write_run_job(run_job_path(root), job)
        return job


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def _job_lock(root: Path) -> threading.RLock:
    with _REGISTRY_GUARD:
        return _JOB_LOCKS.setdefault(root, threading.RLock())


def _run_is_locked(root: Path) -> bool:
    """Report whether any process owns this run's canonical mutation lock."""

    try:
        with run_mutation_lock(root, operation="run-status"):
            return False
    except RunMutationBusy:
        return True
    except RunMutationLockError:
        return False


def _block_for(readiness: RunReadiness) -> JobBlock | None:
    """Project the shared execution-readiness result into the persisted job."""

    if not readiness.blocked:
        return None
    kind = _READINESS_JOB_STATES[readiness.state]
    return JobBlock(
        kind=kind,
        message=readiness.message or f"the run is {readiness.state}",
        action=readiness.remedy or "resolve the prerequisite, then resume this run",
        pending_stages=readiness.pending_stages,
    )


def _block_from_summary(summary: dict[str, Any] | None) -> JobBlock | None:
    if summary is None:
        return None
    payload = summary.get("blocked")
    if not isinstance(payload, dict):
        return None
    kind = _READINESS_JOB_STATES.get(str(payload.get("kind")))
    if kind is None:
        return None
    return JobBlock(
        kind=kind,
        message=str(payload.get("message") or f"the run is {kind.value}"),
        action=str(
            payload.get("remedy") or "resolve the prerequisite, then resume this run"
        ),
        pending_stages=tuple(
            BookStage(stage) for stage in payload.get("pending_stages", ())
        ),
    )


def _finalization_state_from_summary(
    summary: dict[str, Any] | None,
) -> tuple[JobState, str] | None:
    """Project the authoritative typed finalization service disposition."""

    if summary is None:
        return None
    payload = summary.get("finalization_result")
    if not isinstance(payload, dict):
        return None
    status = payload.get("status")
    if status == "pass":
        return JobState.COMPLETE, "strict finalization passed"
    if status == "blocked":
        count = sum(
            len(payload.get(field, ()))
            for field in (
                "stage_blockers",
                "blocking_findings",
                "blocking_checks",
            )
            if isinstance(payload.get(field, ()), (list, tuple))
        )
        return (
            JobState.NEEDS_REVIEW,
            f"strict finalization has {count} blocking outcome(s)",
        )
    if status == "failed":
        detail = str(payload.get("error") or "strict finalization service failed")
        return JobState.FAILED, detail
    return None


def _settled_state(report: FullBookRunReport | None) -> tuple[JobState, str]:
    if report is None:
        return (
            JobState.STOPPED,
            "the invocation wrote no run report, so nothing settled",
        )
    if report.status is RunProgressState.COMPLETE:
        return JobState.COMPLETE, "every selected page stage settled complete"
    if report.status is RunProgressState.NEEDS_REVIEW:
        return (
            JobState.NEEDS_REVIEW,
            f"{len(report.reviews)} stage outcome(s) need review",
        )
    if report.status is RunProgressState.FAILED:
        return JobState.FAILED, f"{len(report.failures)} stage outcome(s) failed"
    return (
        JobState.STOPPED,
        f"{len(report.incomplete_pages)} selected page(s) still owe unsettled work",
    )


def _cutoff(
    report: FullBookRunReport | None, *, cancelled: bool, clock: Clock
) -> JobCutoff | None:
    if report is None:
        return None
    return JobCutoff(
        observed_at=aware_timestamp(clock()),
        report_status=report.status,
        dispatched_stages=(
            report.dispatched_stages
            if report.dispatched_stages is not None
            else tuple(stage for stage, _ in STAGE_LABELS)
        ),
        settled_pages=report.completed_pages,
        unsettled_pages=report.incomplete_pages,
        cancelled=cancelled or report.cancelled,
    )


def _digest_of(path: Path) -> str:
    from .run import sha256_file

    return sha256_file(path)


def _read_optional_ledger(path: Path) -> FullBookLedger | None:
    if not path.is_file():
        return None
    try:
        return read_ledger(path)
    except (OSError, ValueError) as error:
        raise CoordinatorError(f"unreadable full-book ledger: {path}") from error


def _read_optional_report(path: Path) -> FullBookRunReport | None:
    if not path.is_file():
        return None
    try:
        return read_report(path)
    except (OSError, ValueError) as error:
        raise CoordinatorError(f"unreadable full-book report: {path}") from error


def _read_optional_request(root: Path) -> RunRequest | None:
    path = run_request_path(root)
    if not path.is_file():
        return None
    try:
        return read_run_request(path)
    except (OSError, ValueError) as error:
        raise CoordinatorError(f"unreadable run request: {path}") from error


def _read_optional_audit(path: Path) -> BookAuditArtifact | None:
    if not path.is_file():
        return None
    try:
        with path.open("rb") as stream:
            payload = stream.read(_MAX_AUDIT_BYTES + 1)
    except OSError as error:
        raise CoordinatorError(f"unreadable book audit: {path}") from error
    if len(payload) > _MAX_AUDIT_BYTES:
        raise CoordinatorError(f"book audit exceeds {_MAX_AUDIT_BYTES} bytes: {path}")
    try:
        return BookAuditArtifact.model_validate_json(payload)
    except ValueError as error:
        raise CoordinatorError(f"unreadable book audit: {path}") from error


def _require_page_subset(pages: Sequence[int], page_count: int, field: str) -> None:
    ordered = list(pages)
    if ordered != sorted(set(ordered)):
        raise ValueError(f"{field} must be unique and ascending")
    if any(not 0 <= page < page_count for page in ordered):
        raise ValueError(f"{field} must reference pages inside the document")


__all__ = [
    "ACTIVE_JOB_STATES",
    "BLOCKED_JOB_STATES",
    "JOB_ARTIFACT_NAME",
    "RESUMABLE_JOB_STATES",
    "RETRY_ARTIFACT_NAME",
    "STAGE_LABELS",
    "ActiveProviderCall",
    "CancellationToken",
    "CoordinatorError",
    "DocumentStageProjection",
    "JobAlreadyRunning",
    "JobBlock",
    "JobBusy",
    "JobCutoff",
    "JobNotRunning",
    "JobState",
    "JobStateConflict",
    "PageState",
    "RetryDecision",
    "RetryEntry",
    "RunCancelled",
    "RunCoordinator",
    "RunJob",
    "RunProgressProjection",
    "RunUsage",
    "StageCounts",
    "StageRail",
    "apply_retry_decision",
    "classify_retry",
    "credentials_available",
    "initial_run_job",
    "project_progress",
    "read_retry_decision",
    "read_run_job",
    "run_job_path",
    "run_retry_path",
    "write_retry_decision",
    "write_run_job",
]
