"""Explicit, evidence-bound rerun of exactly one reviewed source page.

The whole-book scheduler in :mod:`origami_pdf.full_book` re-executes stages for
every selected page. A reviewer working one page at a time needs something much
narrower: replay one page's settled work against artifacts they have just
edited, without touching a sibling page's bytes and without ever inferring a
network model or provider configuration.

Three properties shape this module:

* **Pinned before mutation.** A request declares the queue digest, the ledger
  digest, and the exact digest of every artifact the requested actions read.
  Every one of those is compared against the run before anything is written, so
  a stale reviewer view conflicts instead of overwriting newer work.
* **Explicit configuration only.** The semantic review action runs exactly one
  persisted, strict text-review configuration. When that artifact is absent the
  request is answered as unavailable *before* the run is touched; no model,
  provider, price policy, or prompt version is ever invented here.
* **Evidence before completion.** One versioned rerun record is persisted as
  running before the first action starts, updated at every legal transition,
  and left on disk describing exactly which artifact digests changed. A failing
  proof audit settles as ``needs_review`` and never as ``complete``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import Field, ValidationError, field_validator, model_validator

from .book_workflow import (
    BookPagePaths,
    BookVisionCorrectiveStageArtifact,
    RenderBookPageProof,
    RepairConfig,
    book_page_paths,
)
from .full_book import (
    LEDGER_ARTIFACT_NAME,
    BookStage,
    FullBookLedger,
    PageLedger,
    StageEntry,
    StageOutcome,
    StageOutcomeStatus,
    StageState,
    finished_stage_entry,
    ledger_stage_input,
    read_ledger,
    stage_config_identity,
    write_ledger,
)
from .manifest import (
    NonEmptyString,
    Sha256,
    StrictModel,
    atomic_write_bytes,
    atomic_write_json,
)
from .mutation_lock import RunMutationBusy, run_mutation_lock
from .ocr import OCRBackend
from .progress import Clock, aware_timestamp, normalize_relative_path, utc_now
from .rendering.audit import AuditStatus
from .rendering.book import BookDecisionFile, read_book_decision_file
from .rendering.packet import PacketPageInput
from .review_queue import (
    ReviewQueue,
    ReviewQueueError,
    build_review_queue,
    read_review_queue,
    review_queue_path,
    write_review_queue,
)
from .run import sha256_file
from .run_request import RunRequestError, read_run_request, run_request_path
from .translation.corrective_vision import (
    VISION_CORRECTIVE_QUEUE_NAME,
    VisionCorrectiveConfig,
    VisionCorrectiveReport,
    read_vision_corrective_queue,
    run_vision_corrective_stage,
)
from .translation.glossary import GlossaryArtifact
from .translation.openrouter import (
    MAX_OUTPUT_TOKENS,
    MAX_REQUEST_ITEMS,
    ModelPricePolicy,
)
from .translation.revisions import apply_translation_revisions
from .translation.workflow import MAX_API_CONCURRENCY, TranslationArtifact

RERUN_DIRNAME = "rerun"
BOOK_ROOT_DIRNAME = "full-book"
TEXT_REVIEW_CONFIG_RELATIVE_PATH = "full-book/review/text-review.config.json"
BOOK_DECISION_RELATIVE_PATH = "full-book/book.decision.json"
GLOSSARY_RELATIVE_PATH = "glossary/accepted.json"
SOURCE_PDF_NAME = "source.pdf"

#: Rerun identity v2 includes initiator and repair provenance, so a legacy human
#: request can never collide with an automated repair transition.
RERUN_ID_VERSION = "origami-page-rerun:v2"

MAX_RERUN_REQUEST_BYTES = 256 * 1024
MAX_RERUN_RECORD_BYTES = 4 * 1024 * 1024
MAX_TEXT_REVIEW_CONFIG_BYTES = 64 * 1024
MAX_GLOSSARY_BYTES = 16 * 1024 * 1024
MAX_DECLARED_INPUTS = 64
MAX_PROMOTED_ARTIFACT_BYTES = 64 * 1024 * 1024
MAX_VISION_OBSERVATIONS = 64

RelativePath = Annotated[str, Field(min_length=1)]


class ReviewRerunError(RuntimeError):
    """Base error for the one-page rerun boundary."""


class ReviewRerunValidationError(ReviewRerunError):
    """A request or the run violates the strict one-page rerun contract."""


class ReviewRerunUnavailable(ReviewRerunError):
    """A requested action has no explicit persisted configuration to run under.

    Raised strictly before any artifact is mutated. Nothing here ever invents a
    model, provider, prompt version, or price policy to make the action run.
    """

    def __init__(self, message: str, *, missing: str) -> None:
        super().__init__(message)
        self.missing = missing


class ReviewRerunConflict(ReviewRerunError):
    """A pinned queue, ledger, or input digest no longer matches the run."""

    def __init__(
        self,
        current: Mapping[str, str | None],
        *,
        required: Sequence[ReviewRerunArtifact] = (),
    ) -> None:
        super().__init__(
            "the rerun request was pinned to artifacts that have changed: "
            + ", ".join(sorted(current))
        )
        self.current = dict(current)
        self.required = tuple(required)


class ReviewRerunBusy(ReviewRerunError):
    """Another rerun already owns this run."""

    def __init__(self, message: str, *, lock_path: str) -> None:
        super().__init__(message)
        self.lock_path = lock_path


class ReviewRerunAction(StrEnum):
    """One explicitly requested unit of one-page rerun work."""

    APPLY_REVISION = "apply_revision"
    REVIEW = "review"
    VISION_CORRECT = "vision_correct"
    APPLY_BOOK_DECISION = "apply_book_decision"
    PROOF = "proof"


type ReviewRerunInitiator = Literal["human", "repair_session"]
type ReviewRerunVisionKind = Literal["crop", "full_page"]


class ReviewRerunState(StrEnum):
    """The state one rerun action, and the rerun itself, may report."""

    RUNNING = "running"
    COMPLETE = "complete"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


# Human requests retain every v1 sequence. Automated repair is deliberately a
# closed allowlist: its provenance does not grant an arbitrary stage scheduler.
HUMAN_ACTION_SEQUENCES = frozenset(
    {
        (ReviewRerunAction.APPLY_REVISION,),
        (ReviewRerunAction.REVIEW,),
        (ReviewRerunAction.PROOF,),
        (ReviewRerunAction.APPLY_REVISION, ReviewRerunAction.PROOF),
        (ReviewRerunAction.REVIEW, ReviewRerunAction.PROOF),
    }
)
REPAIR_ACTION_SEQUENCES = frozenset(
    {
        (
            ReviewRerunAction.APPLY_REVISION,
            ReviewRerunAction.REVIEW,
            ReviewRerunAction.PROOF,
        ),
        (ReviewRerunAction.APPLY_BOOK_DECISION, ReviewRerunAction.PROOF),
        (
            ReviewRerunAction.VISION_CORRECT,
            ReviewRerunAction.REVIEW,
            ReviewRerunAction.PROOF,
        ),
        (
            ReviewRerunAction.VISION_CORRECT,
            ReviewRerunAction.REVIEW,
            ReviewRerunAction.APPLY_REVISION,
            ReviewRerunAction.PROOF,
        ),
    }
)
ACTION_ORDER: tuple[ReviewRerunAction, ...] = tuple(ReviewRerunAction)
_SETTLED_STATES: Mapping[StageState, ReviewRerunState] = {
    StageState.COMPLETE: ReviewRerunState.COMPLETE,
    StageState.NEEDS_REVIEW: ReviewRerunState.NEEDS_REVIEW,
    StageState.FAILED: ReviewRerunState.FAILED,
}
_TERMINAL_STATES = frozenset(
    {
        ReviewRerunState.COMPLETE,
        ReviewRerunState.NEEDS_REVIEW,
        ReviewRerunState.FAILED,
    }
)


# --------------------------------------------------------------------------- #
# Persisted schemas
# --------------------------------------------------------------------------- #


class TextReviewConfig(StrictModel):
    """The one explicit configuration a semantic text review may run under.

    Every routing setting is required: a rerun must never fall back to a build
    default and quietly spend on a model the reviewer did not name.
    """

    schema_version: Literal[1] = 1
    document_id: Sha256
    review_model: NonEmptyString
    review_prompt_version: NonEmptyString
    zdr: bool
    max_output_tokens: Annotated[int, Field(ge=1, le=MAX_OUTPUT_TOKENS)]
    max_regions_per_review_request: Annotated[int, Field(ge=1, le=MAX_REQUEST_ITEMS)]
    allow_unpriced_model: bool = False
    review_price_policy: ModelPricePolicy | None = None
    max_api_concurrency: Annotated[int, Field(ge=1, le=MAX_API_CONCURRENCY)] = 1


class ReviewRerunArtifact(StrictModel):
    """One run-relative artifact and its observed digest, including absence."""

    artifact: RelativePath
    sha256: Sha256 | None = None

    @field_validator("artifact")
    @classmethod
    def artifact_is_relative(cls, value: str) -> str:
        return normalize_relative_path(value)


class ReviewRerunPinnedArtifact(StrictModel):
    """One existing run-relative artifact bound to its exact bytes."""

    artifact: RelativePath
    sha256: Sha256

    @field_validator("artifact")
    @classmethod
    def artifact_is_relative(cls, value: str) -> str:
        return normalize_relative_path(value)


class ReviewRerunVisionObservation(StrictModel):
    """A crop or full-page input and the exact observation produced from it."""

    kind: ReviewRerunVisionKind
    input: ReviewRerunPinnedArtifact
    output: ReviewRerunPinnedArtifact

    @model_validator(mode="after")
    def artifacts_are_distinct(self) -> ReviewRerunVisionObservation:
        if self.input.artifact == self.output.artifact:
            raise ValueError("vision input and observation output must be distinct")
        return self


class ReviewRerunVisionExecution(StrictModel):
    """Generic adapter result for crop or full-page observation producers."""

    status: StageOutcomeStatus
    output_artifact: ReviewRerunPinnedArtifact
    observations: Annotated[
        tuple[ReviewRerunVisionObservation, ...],
        Field(min_length=1, max_length=MAX_VISION_OBSERVATIONS),
    ]
    detail: NonEmptyString | None = None

    @model_validator(mode="after")
    def detail_matches_status(self) -> ReviewRerunVisionExecution:
        if self.status is StageOutcomeStatus.COMPLETE and self.detail is not None:
            raise ValueError("complete vision execution cannot carry failure detail")
        if self.status is not StageOutcomeStatus.COMPLETE and self.detail is None:
            raise ValueError("unsettled vision execution requires exact detail")
        return self


class ReviewRerunInvalidation(StrictModel):
    """One superseded downstream artifact preserved outside its canonical path."""

    action: ReviewRerunAction
    stage: BookStage
    artifact: ReviewRerunPinnedArtifact
    preserved_as: ReviewRerunPinnedArtifact
    reason: NonEmptyString

    @model_validator(mode="after")
    def preserved_bytes_match(self) -> ReviewRerunInvalidation:
        if self.artifact.artifact == self.preserved_as.artifact:
            raise ValueError(
                "an invalidated artifact must move out of its canonical path"
            )
        if self.artifact.sha256 != self.preserved_as.sha256:
            raise ValueError("an invalidated artifact must preserve its exact bytes")
        return self


class _ReviewRerunRequestV1(StrictModel):
    """The exact legacy request shape, accepted only by the migration reader."""

    schema_version: Literal[1] = 1
    page_index: Annotated[int, Field(ge=0)]
    reviewer: NonEmptyString
    reason: NonEmptyString
    requested_at: datetime
    actions: Annotated[
        tuple[ReviewRerunAction, ...],
        Field(min_length=1, max_length=3),
    ]
    expected_queue_sha256: Sha256
    expected_ledger_sha256: Sha256
    expected_inputs: Annotated[
        tuple[ReviewRerunArtifact, ...],
        Field(min_length=1, max_length=32),
    ]

    @field_validator("requested_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @model_validator(mode="after")
    def legacy_request_is_exact(self) -> _ReviewRerunRequestV1:
        if not self.reviewer.strip() or not self.reason.strip():
            raise ValueError("reviewer and reason must not be blank")
        if self.actions not in HUMAN_ACTION_SEQUENCES:
            raise ValueError("v1 supports only the original human rerun sequences")
        artifacts = [entry.artifact for entry in self.expected_inputs]
        if len(artifacts) != len(set(artifacts)):
            raise ValueError("expected_inputs must name each artifact exactly once")
        return self


class ReviewRerunRequest(StrictModel):
    """A v2 digest-pinned request to rerun exactly one page."""

    schema_version: Literal[2] = 2
    initiator: ReviewRerunInitiator
    repair_session: ReviewRerunPinnedArtifact | None = None
    proposal: ReviewRerunPinnedArtifact | None = None
    page_index: Annotated[int, Field(ge=0)]
    reviewer: NonEmptyString
    reason: NonEmptyString
    requested_at: datetime
    actions: Annotated[
        tuple[ReviewRerunAction, ...],
        Field(min_length=1, max_length=5),
    ]
    expected_queue_sha256: Sha256
    expected_ledger_sha256: Sha256
    expected_inputs: Annotated[
        tuple[ReviewRerunArtifact, ...],
        Field(min_length=1, max_length=MAX_DECLARED_INPUTS),
    ]

    @field_validator("requested_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @model_validator(mode="after")
    def request_is_exact(self) -> ReviewRerunRequest:
        if not self.reviewer.strip() or not self.reason.strip():
            raise ValueError("reviewer and reason must not be blank")
        actions = tuple(self.actions)
        if self.initiator == "human":
            if self.repair_session is not None or self.proposal is not None:
                raise ValueError("human reruns cannot claim repair provenance")
            if actions not in HUMAN_ACTION_SEQUENCES:
                raise ValueError(
                    "human reruns support only the original action sequences"
                )
        else:
            if self.repair_session is None or self.proposal is None:
                raise ValueError(
                    "repair-session reruns require exact session and proposal artifacts"
                )
            if self.repair_session.artifact == self.proposal.artifact:
                raise ValueError(
                    "repair session and proposal artifacts must be distinct"
                )
            if actions not in REPAIR_ACTION_SEQUENCES:
                raise ValueError(
                    "repair-session rerun actions are not an allowed sequence"
                )
        artifacts = [entry.artifact for entry in self.expected_inputs]
        if len(artifacts) != len(set(artifacts)):
            raise ValueError("expected_inputs must name each artifact exactly once")
        return self


class ReviewRerunActionRecord(StrictModel):
    """One requested action's persisted transition and artifact evidence."""

    action: ReviewRerunAction
    stage: BookStage
    state: ReviewRerunState
    started_at: datetime
    updated_at: datetime
    attempts: Annotated[int, Field(ge=1)]
    before: tuple[ReviewRerunArtifact, ...]
    after: tuple[ReviewRerunArtifact, ...] = ()
    invalidations: tuple[ReviewRerunInvalidation, ...] = ()
    vision_observations: Annotated[
        tuple[ReviewRerunVisionObservation, ...],
        Field(max_length=MAX_VISION_OBSERVATIONS),
    ] = ()
    detail: NonEmptyString | None = None

    @field_validator("started_at", "updated_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @model_validator(mode="after")
    def transition_is_legal(self) -> ReviewRerunActionRecord:
        if self.updated_at < self.started_at:
            raise ValueError("an action cannot settle before it started")
        settled = self.state is not ReviewRerunState.RUNNING
        if settled != bool(self.after):
            raise ValueError("only a settled action records its resulting digests")
        needs_detail = self.state in {
            ReviewRerunState.NEEDS_REVIEW,
            ReviewRerunState.FAILED,
        }
        if needs_detail != (self.detail is not None):
            raise ValueError(
                "only a reviewed or failed action may record error evidence"
            )
        if settled and [entry.artifact for entry in self.before] != [
            entry.artifact for entry in self.after
        ]:
            raise ValueError("before and after evidence must describe one artifact set")
        if self.vision_observations and self.action is not (
            ReviewRerunAction.VISION_CORRECT
        ):
            raise ValueError("only vision_correct may produce vision observations")
        invalidated = [item.artifact.artifact for item in self.invalidations]
        if len(invalidated) != len(set(invalidated)):
            raise ValueError("an action may invalidate each downstream artifact once")
        return self


def _stage_for_action(
    initiator: ReviewRerunInitiator,
    actions: Sequence[ReviewRerunAction],
    position: int,
) -> BookStage:
    action = actions[position]
    if action is ReviewRerunAction.PROOF:
        return BookStage.PROOF
    if action is ReviewRerunAction.APPLY_BOOK_DECISION:
        return BookStage.PROOF
    if action is ReviewRerunAction.VISION_CORRECT:
        return BookStage.VISION_CORRECT
    if initiator == "repair_session" and actions[0] is (
        ReviewRerunAction.VISION_CORRECT
    ):
        return BookStage.VISION_CORRECT
    return BookStage.REVISE


class ReviewRerunRecord(StrictModel):
    """The v2, restart-visible record of exactly one page rerun."""

    schema_version: Literal[2] = 2
    rerun_id: Sha256
    document_id: Sha256
    initiator: ReviewRerunInitiator = "human"
    repair_session: ReviewRerunPinnedArtifact | None = None
    proposal: ReviewRerunPinnedArtifact | None = None
    page_index: Annotated[int, Field(ge=0)]
    reviewer: NonEmptyString
    reason: NonEmptyString
    requested_at: datetime
    started_at: datetime
    updated_at: datetime
    expected_queue_sha256: Sha256
    expected_ledger_sha256: Sha256
    inputs: Annotated[
        tuple[ReviewRerunArtifact, ...],
        Field(min_length=1, max_length=MAX_DECLARED_INPUTS),
    ]
    requested_actions: Annotated[
        tuple[ReviewRerunAction, ...],
        Field(min_length=1, max_length=5),
    ]
    state: ReviewRerunState
    actions: tuple[ReviewRerunActionRecord, ...] = ()
    invalidations: tuple[ReviewRerunInvalidation, ...] = ()
    queue_sha256: Sha256 | None = None
    queue_error: NonEmptyString | None = None
    detail: NonEmptyString | None = None

    @field_validator("requested_at", "started_at", "updated_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @model_validator(mode="after")
    def record_is_consistent(self) -> ReviewRerunRecord:
        if not self.reviewer.strip() or not self.reason.strip():
            raise ValueError("reviewer and reason must not be blank")
        if self.initiator == "human":
            if self.repair_session is not None or self.proposal is not None:
                raise ValueError("human rerun records cannot claim repair provenance")
            if tuple(self.requested_actions) not in HUMAN_ACTION_SEQUENCES:
                raise ValueError("human rerun record has a repair-only sequence")
        else:
            if self.repair_session is None or self.proposal is None:
                raise ValueError("repair rerun record lacks exact provenance")
            if tuple(self.requested_actions) not in REPAIR_ACTION_SEQUENCES:
                raise ValueError("repair rerun record has an unsupported sequence")
        if self.updated_at < self.started_at:
            raise ValueError("a rerun cannot settle before it started")
        performed = [record.action for record in self.actions]
        if performed != list(self.requested_actions[: len(performed)]):
            raise ValueError("recorded actions must follow the requested action order")
        for position, record in enumerate(self.actions):
            expected_stage = _stage_for_action(
                self.initiator, self.requested_actions, position
            )
            if expected_stage is not record.stage:
                raise ValueError(
                    f"action {record.action.value} does not settle stage "
                    f"{record.stage.value}"
                )
            if not self.started_at <= record.started_at <= record.updated_at:
                raise ValueError("action timestamps must start inside the rerun")
            if record.updated_at > self.updated_at:
                raise ValueError("action timestamps must settle inside the rerun")
        states = [record.state for record in self.actions]
        for state in states[:-1]:
            if state is ReviewRerunState.FAILED:
                raise ValueError("a failed action ends the rerun")
            if state is ReviewRerunState.RUNNING:
                raise ValueError("only the newest action may still be running")
        if self.state is not _aggregate_state(
            self.requested_actions,
            tuple(self.actions),
            initiator=self.initiator,
        ):
            raise ValueError("the rerun state must follow its recorded actions")
        flattened = tuple(
            invalidation
            for action in self.actions
            for invalidation in action.invalidations
        )
        if self.invalidations != flattened:
            raise ValueError(
                "record invalidations must exactly flatten action evidence"
            )
        needs_detail = self.state in {
            ReviewRerunState.NEEDS_REVIEW,
            ReviewRerunState.FAILED,
        }
        if needs_detail != (self.detail is not None):
            raise ValueError("only a reviewed or failed rerun may record a detail")
        if self.queue_sha256 is not None and self.queue_error is not None:
            raise ValueError("a rebuilt queue cannot also report a rebuild failure")
        return self


class _ReviewRerunActionRecordV1(StrictModel):
    action: ReviewRerunAction
    stage: BookStage
    state: ReviewRerunState
    started_at: datetime
    updated_at: datetime
    attempts: Annotated[int, Field(ge=1)]
    before: tuple[ReviewRerunArtifact, ...]
    after: tuple[ReviewRerunArtifact, ...] = ()
    detail: NonEmptyString | None = None


class _ReviewRerunRecordV1(StrictModel):
    """The exact v1 record shape, read only for equivalent human projection."""

    schema_version: Literal[1] = 1
    rerun_id: Sha256
    document_id: Sha256
    page_index: Annotated[int, Field(ge=0)]
    reviewer: NonEmptyString
    reason: NonEmptyString
    requested_at: datetime
    started_at: datetime
    updated_at: datetime
    expected_queue_sha256: Sha256
    expected_ledger_sha256: Sha256
    inputs: Annotated[
        tuple[ReviewRerunArtifact, ...],
        Field(min_length=1, max_length=32),
    ]
    requested_actions: Annotated[
        tuple[ReviewRerunAction, ...],
        Field(min_length=1, max_length=3),
    ]
    state: ReviewRerunState
    actions: tuple[_ReviewRerunActionRecordV1, ...] = ()
    queue_sha256: Sha256 | None = None
    queue_error: NonEmptyString | None = None
    detail: NonEmptyString | None = None

    @model_validator(mode="after")
    def legacy_record_is_human(self) -> _ReviewRerunRecordV1:
        if tuple(self.requested_actions) not in HUMAN_ACTION_SEQUENCES:
            raise ValueError("v1 records support only original human sequences")
        return self


def _aggregate_state(
    requested: Sequence[ReviewRerunAction],
    performed: Sequence[ReviewRerunActionRecord],
    *,
    initiator: ReviewRerunInitiator = "human",
) -> ReviewRerunState:
    states = [record.state for record in performed]
    if ReviewRerunState.FAILED in states:
        return ReviewRerunState.FAILED
    if ReviewRerunState.RUNNING in states or len(performed) < len(requested):
        return ReviewRerunState.RUNNING
    if initiator == "repair_session":
        return performed[-1].state
    if ReviewRerunState.NEEDS_REVIEW in states:
        return ReviewRerunState.NEEDS_REVIEW
    return ReviewRerunState.COMPLETE


# --------------------------------------------------------------------------- #
# Canonical locations
# --------------------------------------------------------------------------- #


def review_rerun_dir(run_root: str | Path) -> Path:
    """Return the canonical directory holding every rerun record for one run."""

    return Path(run_root) / BOOK_ROOT_DIRNAME / RERUN_DIRNAME


def review_rerun_record_path(run_root: str | Path, page_index: int) -> Path:
    """Return the canonical rerun record path for exactly one source page."""

    if page_index < 0:
        raise ValueError(f"page index must be zero-based: {page_index}")
    return review_rerun_dir(run_root) / f"p{page_index + 1:04d}.rerun.json"


def review_rerun_staging_dir(run_root: str | Path, page_index: int) -> Path:
    """Return the isolated directory one page's semantic rerun writes into."""

    if page_index < 0:
        raise ValueError(f"page index must be zero-based: {page_index}")
    return review_rerun_dir(run_root) / f"p{page_index + 1:04d}" / "semantic-review"


def _decode_json_object(payload: bytes, *, label: str) -> Mapping[str, object]:
    try:
        document = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} must be one JSON object: {error}") from error
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be one JSON object")
    return document


def _migrate_request_document(document: Mapping[str, object]) -> ReviewRerunRequest:
    version = document.get("schema_version", 1)
    if version == 2:
        return ReviewRerunRequest.model_validate_json(json.dumps(document))
    if version != 1:
        return ReviewRerunRequest.model_validate_json(json.dumps(document))
    legacy = _ReviewRerunRequestV1.model_validate_json(json.dumps(document))
    migrated = legacy.model_dump(mode="json")
    migrated.update(
        {
            "schema_version": 2,
            "initiator": "human",
            "repair_session": None,
            "proposal": None,
        }
    )
    return ReviewRerunRequest.model_validate_json(json.dumps(migrated))


def _migrate_record_document(document: Mapping[str, object]) -> ReviewRerunRecord:
    version = document.get("schema_version", 1)
    if version == 2:
        return ReviewRerunRecord.model_validate_json(json.dumps(document))
    if version != 1:
        return ReviewRerunRecord.model_validate_json(json.dumps(document))
    legacy = _ReviewRerunRecordV1.model_validate_json(json.dumps(document))
    migrated = legacy.model_dump(mode="json")
    migrated.update(
        {
            "schema_version": 2,
            "initiator": "human",
            "repair_session": None,
            "proposal": None,
            "invalidations": [],
            "actions": [
                {
                    **action.model_dump(mode="json"),
                    "invalidations": [],
                    "vision_observations": [],
                }
                for action in legacy.actions
            ],
        }
    )
    return ReviewRerunRecord.model_validate_json(json.dumps(migrated))


def read_review_rerun_request(path: str | Path) -> ReviewRerunRequest:
    """Read and explicitly migrate one bounded v1 or v2 rerun request."""

    artifact = Path(path)
    with artifact.open("rb") as stream:
        payload = stream.read(MAX_RERUN_REQUEST_BYTES + 1)
    if len(payload) > MAX_RERUN_REQUEST_BYTES:
        raise ValueError(f"rerun request exceeds {MAX_RERUN_REQUEST_BYTES} bytes")
    return _migrate_request_document(
        _decode_json_object(payload, label="rerun request")
    )


def read_review_rerun_record(path: str | Path) -> ReviewRerunRecord:
    """Read and explicitly migrate one bounded v1 or v2 rerun record."""

    artifact = Path(path)
    with artifact.open("rb") as stream:
        payload = stream.read(MAX_RERUN_RECORD_BYTES + 1)
    if len(payload) > MAX_RERUN_RECORD_BYTES:
        raise ValueError(f"rerun record exceeds {MAX_RERUN_RECORD_BYTES} bytes")
    return _migrate_record_document(_decode_json_object(payload, label="rerun record"))


# --------------------------------------------------------------------------- #
# Declared inputs
# --------------------------------------------------------------------------- #


def _run_root(run_dir: str | Path) -> Path:
    try:
        root = Path(run_dir).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise ReviewRerunValidationError(
            f"run directory is unavailable: {run_dir}"
        ) from error
    if not root.is_dir():
        raise ReviewRerunValidationError(f"run directory is not a directory: {run_dir}")
    return root


def _relative(root: Path, path: Path) -> str:
    try:
        return normalize_relative_path(path.relative_to(root).as_posix())
    except ValueError as error:
        raise ReviewRerunValidationError(
            f"canonical rerun artifact escaped the run: {path}"
        ) from error


def _digest(root: Path, path: Path) -> str | None:
    """Return one confined regular file's digest, or None when it is absent."""

    if not path.exists():
        return None
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ReviewRerunValidationError(
            f"canonical rerun artifact is not a confined regular file: {path}"
        )
    return sha256_file(resolved)


def _observed(root: Path, path: Path) -> ReviewRerunArtifact:
    return ReviewRerunArtifact(
        artifact=_relative(root, path), sha256=_digest(root, path)
    )


def _source_image_path(paths: BookPagePaths) -> Path:
    """Return the page image, naming the canonical rendered file when absent."""

    image = paths.source_image()
    if image is not None:
        return image
    return paths.page_dir / f"source-{paths.dpi}dpi.png"


def _neighbor_ocr_paths(root: Path, page_index: int, page_count: int) -> list[Path]:
    """Return the halo OCR pages a semantic review reads but never writes."""

    return [
        book_page_paths(root, neighbor).ocr_json
        for neighbor in (page_index - 1, page_index + 1)
        if 0 <= neighbor < page_count
    ]


def _action_input_paths(
    root: Path,
    paths: BookPagePaths,
    actions: Sequence[ReviewRerunAction],
    position: int,
    page_count: int,
    *,
    initiator: ReviewRerunInitiator,
) -> list[Path]:
    action = actions[position]
    if action is ReviewRerunAction.APPLY_REVISION:
        return [paths.translation_json, paths.revision_json]
    if action is ReviewRerunAction.APPLY_BOOK_DECISION:
        return [root / PurePosixPath(BOOK_DECISION_RELATIVE_PATH)]
    if action is ReviewRerunAction.REVIEW:
        translation = (
            paths.reviewed_translation_json
            if initiator == "repair_session"
            else paths.translation_json
        )
        evidence = (
            [paths.vision_corrective_report_json]
            if initiator == "repair_session"
            and actions[0] is ReviewRerunAction.VISION_CORRECT
            else []
        )
        return [
            paths.ocr_json,
            translation,
            *evidence,
            *_neighbor_ocr_paths(root, paths.page_index, page_count),
            root / PurePosixPath(GLOSSARY_RELATIVE_PATH),
            root / PurePosixPath(TEXT_REVIEW_CONFIG_RELATIVE_PATH),
        ]
    if action is ReviewRerunAction.VISION_CORRECT:
        return [
            run_request_path(root),
            _source_image_path(paths),
            paths.ocr_json,
            paths.reviewed_translation_json,
            paths.scorecard_json,
            paths.vision_corrective_dir / VISION_CORRECTIVE_QUEUE_NAME,
            paths.vision_corrective_report_json,
            paths.vision_corrective_stage_json,
        ]
    return [
        root / SOURCE_PDF_NAME,
        _source_image_path(paths),
        paths.ocr_json,
        paths.reviewed_translation_json,
        paths.revision_json,
        paths.scorecard_json,
        root / PurePosixPath(BOOK_DECISION_RELATIVE_PATH),
    ]


def _action_output_paths(
    paths: BookPagePaths,
    action: ReviewRerunAction,
    *,
    bind_vision_stage: bool = False,
) -> list[Path]:
    if action is ReviewRerunAction.APPLY_REVISION:
        outputs = [paths.reviewed_translation_json]
        if bind_vision_stage:
            outputs.append(paths.vision_corrective_stage_json)
        return outputs
    if action is ReviewRerunAction.REVIEW:
        outputs = [
            paths.review_json,
            paths.revision_json,
            paths.reviewed_translation_json,
            paths.scorecard_json,
        ]
        if bind_vision_stage:
            outputs.append(paths.vision_corrective_stage_json)
        return outputs
    if action is ReviewRerunAction.VISION_CORRECT:
        return [
            paths.vision_corrective_dir / VISION_CORRECTIVE_QUEUE_NAME,
            paths.vision_corrective_report_json,
            paths.vision_corrective_stage_json,
        ]
    if action is ReviewRerunAction.APPLY_BOOK_DECISION:
        return [paths.run_root / PurePosixPath(BOOK_DECISION_RELATIVE_PATH)]
    return [paths.proof_evidence_json, paths.proof_artifact_json, paths.proof_pdf]


def _required_inputs(
    root: Path,
    page_index: int,
    actions: Sequence[ReviewRerunAction],
    page_count: int,
    *,
    initiator: ReviewRerunInitiator,
) -> tuple[ReviewRerunArtifact, ...]:
    paths = book_page_paths(root, page_index)
    ordered: dict[str, Path] = {}
    for position in range(len(actions)):
        for path in _action_input_paths(
            root,
            paths,
            actions,
            position,
            page_count,
            initiator=initiator,
        ):
            ordered.setdefault(_relative(root, path), path)
    return tuple(
        ReviewRerunArtifact(artifact=relative, sha256=_digest(root, path))
        for relative, path in sorted(ordered.items())
    )


def page_rerun_inputs(
    run_dir: str | Path,
    page_index: int,
    actions: Sequence[ReviewRerunAction | str],
    *,
    initiator: ReviewRerunInitiator = "human",
) -> tuple[ReviewRerunArtifact, ...]:
    """Return the exact artifact set a v1-human or v2 rerun must pin."""

    root = _run_root(run_dir)
    ledger = _read_ledger(root)
    _require_page(ledger, page_index)
    requested = tuple(ReviewRerunAction(action) for action in actions)
    allowed = (
        HUMAN_ACTION_SEQUENCES if initiator == "human" else REPAIR_ACTION_SEQUENCES
    )
    if requested not in allowed:
        raise ReviewRerunValidationError(
            f"{initiator} rerun actions are not an allowed sequence"
        )
    return _required_inputs(
        root,
        page_index,
        requested,
        ledger.spec.page_count,
        initiator=initiator,
    )


# --------------------------------------------------------------------------- #
# Strict reads
# --------------------------------------------------------------------------- #


def _read_ledger(root: Path) -> FullBookLedger:
    path = root / LEDGER_ARTIFACT_NAME
    if not path.is_file():
        raise ReviewRerunValidationError(
            f"a one-page rerun requires the full-book ledger: {LEDGER_ARTIFACT_NAME}"
        )
    try:
        return read_ledger(path)
    except (OSError, ValueError, ValidationError) as error:
        raise ReviewRerunValidationError(
            f"the full-book ledger cannot be read: {error}"
        ) from error


def _read_queue(root: Path) -> tuple[ReviewQueue, Path]:
    path = review_queue_path(root)
    if not path.is_file():
        raise ReviewRerunValidationError(
            "a one-page rerun requires the derived review queue"
        )
    try:
        return read_review_queue(path), path
    except (OSError, ValueError, ValidationError) as error:
        raise ReviewRerunValidationError(
            f"the review queue cannot be read: {error}"
        ) from error


def _require_page(ledger: FullBookLedger, page_index: int) -> None:
    if not 0 <= page_index < ledger.spec.page_count:
        raise IndexError("review page is outside the source document")


def _read_text_review_config(root: Path, document_id: str) -> TextReviewConfig:
    """Read the one explicit review configuration, or refuse to guess one."""

    path = root / PurePosixPath(TEXT_REVIEW_CONFIG_RELATIVE_PATH)
    if not path.is_file():
        raise ReviewRerunUnavailable(
            "a semantic review rerun requires the explicit strict configuration "
            f"{TEXT_REVIEW_CONFIG_RELATIVE_PATH}; no model, provider, or price "
            "policy is ever inferred",
            missing=TEXT_REVIEW_CONFIG_RELATIVE_PATH,
        )
    with path.open("rb") as stream:
        payload = stream.read(MAX_TEXT_REVIEW_CONFIG_BYTES + 1)
    if len(payload) > MAX_TEXT_REVIEW_CONFIG_BYTES:
        raise ReviewRerunValidationError(
            f"the text review config exceeds {MAX_TEXT_REVIEW_CONFIG_BYTES} bytes"
        )
    try:
        config = TextReviewConfig.model_validate_json(payload)
    except (ValueError, ValidationError) as error:
        raise ReviewRerunValidationError(
            f"the text review config failed strict validation: {error}"
        ) from error
    if config.document_id != document_id:
        raise ReviewRerunValidationError(
            "the text review config belongs to another document"
        )
    return config


def _read_glossary(root: Path, document_id: str) -> GlossaryArtifact:
    path = root / PurePosixPath(GLOSSARY_RELATIVE_PATH)
    if not path.is_file():
        raise ReviewRerunUnavailable(
            "a semantic review rerun requires the accepted glossary "
            f"{GLOSSARY_RELATIVE_PATH}",
            missing=GLOSSARY_RELATIVE_PATH,
        )
    with path.open("rb") as stream:
        payload = stream.read(MAX_GLOSSARY_BYTES + 1)
    if len(payload) > MAX_GLOSSARY_BYTES:
        raise ReviewRerunValidationError(
            f"the accepted glossary exceeds {MAX_GLOSSARY_BYTES} bytes"
        )
    try:
        glossary = GlossaryArtifact.model_validate_json(payload)
    except (ValueError, ValidationError) as error:
        raise ReviewRerunValidationError(
            f"the accepted glossary failed strict validation: {error}"
        ) from error
    if glossary.document_id != document_id:
        raise ReviewRerunValidationError(
            "the accepted glossary belongs to another document"
        )
    return glossary


def _read_book_decision(root: Path, document_id: str) -> BookDecisionFile | None:
    path = root / PurePosixPath(BOOK_DECISION_RELATIVE_PATH)
    if not path.is_file():
        return None
    try:
        decision = read_book_decision_file(path)
    except (OSError, ValueError, ValidationError) as error:
        raise ReviewRerunValidationError(
            f"the book decision cannot be read: {error}"
        ) from error
    if decision.document_id != document_id:
        raise ReviewRerunValidationError(
            "the book decision belongs to another document"
        )
    return decision


def _read_vision_config(
    root: Path,
    document_id: str,
    *,
    repair_adapter: bool = False,
) -> tuple[VisionCorrectiveConfig | RepairConfig, bool]:
    """Read the persisted run's exact vision route and document privacy choice."""

    path = run_request_path(root)
    if not path.is_file():
        raise ReviewRerunUnavailable(
            "vision_correct requires the persisted run request; no provider, model, "
            "privacy, or price setting is inferred",
            missing=_relative(root, path),
        )
    try:
        request = read_run_request(path)
    except (OSError, ValueError, ValidationError, RunRequestError) as error:
        raise ReviewRerunValidationError(
            f"the persisted run request cannot configure vision safely: {error}"
        ) from error
    if request.document_id != document_id:
        raise ReviewRerunValidationError(
            "the persisted run request belongs to another document"
        )
    repair = request.workflow.repair
    if repair_adapter and repair is not None and repair.enabled:
        config: VisionCorrectiveConfig | RepairConfig = repair
    else:
        corrective = request.workflow.vision_corrective
        if corrective is None:
            raise ReviewRerunUnavailable(
                "vision_correct is not explicitly configured in the persisted run request",
                missing=_relative(root, path),
            )
        config = corrective
    if not request.privacy.allows_crops:
        raise ReviewRerunUnavailable(
            "the persisted run request does not permit crop vision uploads",
            missing=_relative(root, path),
        )
    return config, request.privacy.allows_full_pages


# --------------------------------------------------------------------------- #
# Request validation
# --------------------------------------------------------------------------- #


def _parse_request(request: Mapping[str, object]) -> ReviewRerunRequest:
    if not isinstance(request, Mapping):
        raise ReviewRerunValidationError("a rerun request must be a JSON object")
    try:
        encoded = json.dumps(request, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError) as error:
        raise ReviewRerunValidationError(
            "a rerun request must be JSON-encodable"
        ) from error
    if len(encoded.encode("utf-8")) > MAX_RERUN_REQUEST_BYTES:
        raise ReviewRerunValidationError(
            f"the rerun request exceeds {MAX_RERUN_REQUEST_BYTES} bytes"
        )
    try:
        document = _decode_json_object(encoded.encode("utf-8"), label="rerun request")
        return _migrate_request_document(document)
    except (ValueError, ValidationError) as error:
        raise ReviewRerunValidationError(
            f"the rerun request failed strict schema validation: {error}"
        ) from error


def _rerun_id(document_id: str, request: ReviewRerunRequest) -> str:
    payload = {
        "actions": [action.value for action in request.actions],
        "document_id": document_id,
        "expected_inputs": [
            [entry.artifact, entry.sha256] for entry in request.expected_inputs
        ],
        "expected_ledger_sha256": request.expected_ledger_sha256,
        "expected_queue_sha256": request.expected_queue_sha256,
        "identity_version": RERUN_ID_VERSION,
        "initiator": request.initiator,
        "page_index": request.page_index,
        "proposal": (
            None
            if request.proposal is None
            else [request.proposal.artifact, request.proposal.sha256]
        ),
        "reason": request.reason,
        "repair_session": (
            None
            if request.repair_session is None
            else [request.repair_session.artifact, request.repair_session.sha256]
        ),
        "requested_at": request.requested_at.isoformat(),
        "reviewer": request.reviewer,
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _require_supported_run(ledger: FullBookLedger, request: ReviewRerunRequest) -> None:
    for position, action in enumerate(request.actions):
        stage = _stage_for_action(request.initiator, request.actions, position)
        if stage not in ledger.spec.stages:
            raise ReviewRerunValidationError(
                f"action {action.value} settles stage {stage.value}, which this run "
                "does not configure"
            )


def _bound_artifact_conflict(
    root: Path, binding: ReviewRerunPinnedArtifact
) -> str | None:
    path = root.joinpath(*PurePosixPath(binding.artifact).parts)
    observed = _digest(root, path)
    return None if observed == binding.sha256 else observed


def _require_pinned_state(
    root: Path,
    ledger_path: Path,
    queue_path: Path,
    request: ReviewRerunRequest,
    required: Sequence[ReviewRerunArtifact],
) -> None:
    declared = {entry.artifact: entry.sha256 for entry in request.expected_inputs}
    expected = {entry.artifact for entry in required}
    if set(declared) != expected:
        missing = sorted(expected - set(declared))
        extra = sorted(set(declared) - expected)
        raise ReviewRerunValidationError(
            "expected_inputs must pin exactly the artifacts these actions read: "
            f"missing={missing}, unexpected={extra}"
        )
    conflicts: dict[str, str | None] = {}
    observed_ledger = sha256_file(ledger_path)
    if observed_ledger != request.expected_ledger_sha256:
        conflicts[_relative(root, ledger_path)] = observed_ledger
    observed_queue = sha256_file(queue_path)
    if observed_queue != request.expected_queue_sha256:
        conflicts[_relative(root, queue_path)] = observed_queue
    for entry in required:
        if declared[entry.artifact] != entry.sha256:
            conflicts[entry.artifact] = entry.sha256
    for binding in (request.repair_session, request.proposal):
        if binding is None:
            continue
        observed = _bound_artifact_conflict(root, binding)
        if observed is not None:
            conflicts[binding.artifact] = observed
    if conflicts:
        raise ReviewRerunConflict(conflicts, required=required)


def _require_semantic_promotion_state(
    root: Path,
    ledger_path: Path,
    queue_path: Path,
    request: ReviewRerunRequest,
    required: Sequence[ReviewRerunArtifact],
    outputs_before: Sequence[ReviewRerunArtifact],
    *,
    expected_ledger_sha256: str,
) -> None:
    """Revalidate every caller pin and canonical output before promotion."""

    conflicts: dict[str, str | None] = {}
    observed_ledger = _digest(root, ledger_path)
    if observed_ledger != expected_ledger_sha256:
        conflicts[_relative(root, ledger_path)] = observed_ledger
    observed_queue = _digest(root, queue_path)
    if observed_queue != request.expected_queue_sha256:
        conflicts[_relative(root, queue_path)] = observed_queue
    for entry in (*required, *outputs_before):
        path = root.joinpath(*PurePosixPath(entry.artifact).parts)
        observed = _digest(root, path)
        if observed != entry.sha256:
            conflicts[entry.artifact] = observed
    if conflicts:
        raise ReviewRerunConflict(conflicts, required=required)


# --------------------------------------------------------------------------- #
# Ledger transitions
# --------------------------------------------------------------------------- #


def _entry(ledger: FullBookLedger, page_index: int, stage: BookStage) -> StageEntry:
    for page in ledger.pages:
        if page.page_index != page_index:
            continue
        for entry in page.stages:
            if entry.stage is stage:
                return entry
    raise ReviewRerunValidationError(
        f"the ledger has no {stage.value} entry for page {page_index + 1}"
    )


def _with_entry(
    ledger: FullBookLedger, page_index: int, entry: StageEntry, now: datetime
) -> FullBookLedger:
    """Return the ledger with exactly one page-stage entry replaced."""

    return FullBookLedger(
        spec=ledger.spec,
        started_at=ledger.started_at,
        updated_at=max(ledger.updated_at, now),
        pages=tuple(
            PageLedger(
                page_index=page.page_index,
                stages=tuple(
                    entry if current.stage is entry.stage else current
                    for current in page.stages
                ),
            )
            if page.page_index == page_index
            else page
            for page in ledger.pages
        ),
    )


@dataclass(slots=True)
class _StageTransition:
    """One page-stage the rerun has moved into `running` on disk."""

    stage: BookStage
    attempts: int
    input_identity: str
    config_identity: str


def _begin_stage(
    root: Path,
    ledger: FullBookLedger,
    page_index: int,
    stage: BookStage,
    now: datetime,
) -> tuple[FullBookLedger, _StageTransition] | None:
    """Move one page-stage into `running`, or report an unsettled upstream."""

    resolved = ledger_stage_input(ledger, page_index, stage)
    if resolved is None:
        return None
    current = _entry(ledger, page_index, stage)
    transition = _StageTransition(
        stage=stage,
        attempts=current.attempts + 1,
        input_identity=resolved.identity,
        config_identity=stage_config_identity(ledger.spec, stage),
    )
    recorded = max(now, ledger.started_at)
    running = StageEntry(
        stage=stage,
        state=StageState.RUNNING,
        attempts=transition.attempts,
        updated_at=recorded,
        input_identity=transition.input_identity,
        config_identity=transition.config_identity,
    )
    updated = _with_entry(ledger, page_index, running, recorded)
    write_ledger(root / LEDGER_ARTIFACT_NAME, updated)
    return updated, transition


def _settle_stage(
    root: Path,
    ledger: FullBookLedger,
    page_index: int,
    transition: _StageTransition,
    outcome: StageOutcome,
    now: datetime,
) -> tuple[FullBookLedger, StageEntry]:
    recorded = max(now, ledger.started_at)
    entry = finished_stage_entry(
        transition.stage,
        transition.attempts,
        outcome,
        root,
        input_identity=transition.input_identity,
        config_identity=transition.config_identity,
        updated_at=recorded,
    )
    updated = _with_entry(ledger, page_index, entry, recorded)
    write_ledger(root / LEDGER_ARTIFACT_NAME, updated)
    return updated, entry


def _files_under(path: Path) -> tuple[Path, ...]:
    if path.is_file():
        return (path,)
    if not path.is_dir():
        return ()
    return tuple(
        sorted(candidate for candidate in path.rglob("*") if candidate.is_file())
    )


def _invalidation_sources(
    paths: BookPagePaths,
    stage: BookStage,
) -> tuple[Path, ...]:
    if stage is BookStage.VISION_CORRECT:
        return _files_under(paths.vision_corrective_dir)
    if stage is BookStage.PROOF:
        return _files_under(paths.proof_dir)
    return ()


def _stages_to_invalidate(
    ledger: FullBookLedger,
    stage: BookStage,
    action: ReviewRerunAction,
) -> tuple[BookStage, ...]:
    configured = tuple(ledger.spec.stages)
    if action in {ReviewRerunAction.APPLY_BOOK_DECISION, ReviewRerunAction.PROOF}:
        return (BookStage.PROOF,)
    position = configured.index(stage)
    return tuple(
        candidate
        for candidate in configured[position + 1 :]
        if candidate in {BookStage.VISION_CORRECT, BookStage.PROOF}
    )


def _planned_invalidations(
    root: Path,
    paths: BookPagePaths,
    *,
    rerun_id: str,
    action: ReviewRerunAction,
    stage: BookStage,
    action_position: int,
    stages: Sequence[BookStage],
) -> tuple[tuple[ReviewRerunInvalidation, Path, Path], ...]:
    planned: list[tuple[ReviewRerunInvalidation, Path, Path]] = []
    invalidation_root = (
        review_rerun_dir(root)
        / f"p{paths.page_index + 1:04d}"
        / "invalidated"
        / rerun_id
        / f"{action_position + 1:02d}-{action.value}"
    )
    for downstream in stages:
        for source in _invalidation_sources(paths, downstream):
            relative = _relative(root, source)
            digest = sha256_file(source)
            destination = invalidation_root.joinpath(*PurePosixPath(relative).parts)
            preserved = ReviewRerunPinnedArtifact(
                artifact=_relative(root, destination),
                sha256=digest,
            )
            planned.append(
                (
                    ReviewRerunInvalidation(
                        action=action,
                        stage=downstream,
                        artifact=ReviewRerunPinnedArtifact(
                            artifact=relative,
                            sha256=digest,
                        ),
                        preserved_as=preserved,
                        reason=(
                            f"{action.value} superseded downstream "
                            f"{downstream.value} evidence"
                        ),
                    ),
                    source,
                    destination,
                )
            )
    return tuple(planned)


def _apply_invalidations(
    planned: Sequence[tuple[ReviewRerunInvalidation, Path, Path]],
) -> None:
    for invalidation, source, destination in planned:
        if destination.exists():
            raise ReviewRerunError(
                "invalidation destination already exists: "
                f"{invalidation.preserved_as.artifact}"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.replace(destination)
        if sha256_file(destination) != invalidation.preserved_as.sha256:
            raise ReviewRerunError(
                "invalidated artifact changed while being preserved: "
                f"{invalidation.artifact.artifact}"
            )


def _reset_invalidated_stages(
    root: Path,
    ledger: FullBookLedger,
    page_index: int,
    stages: Sequence[BookStage],
    now: datetime,
) -> FullBookLedger:
    updated = ledger
    for stage in stages:
        pending = StageEntry(
            stage=stage,
            state=StageState.PENDING,
            attempts=0,
            updated_at=max(now, updated.started_at),
        )
        updated = _with_entry(updated, page_index, pending, now)
    if stages:
        write_ledger(root / LEDGER_ARTIFACT_NAME, updated)
    return updated


# --------------------------------------------------------------------------- #
# Action adapters
# --------------------------------------------------------------------------- #


def _pinned_artifact(
    root: Path, path: Path, *, expected_sha256: str | None = None
) -> ReviewRerunPinnedArtifact:
    observed = _digest(root, path)
    if observed is None:
        raise ReviewRerunError(
            f"required rerun artifact is absent: {_relative(root, path)}"
        )
    if expected_sha256 is not None and observed != expected_sha256:
        raise ReviewRerunConflict(
            {_relative(root, path): observed},
            required=(_observed(root, path),),
        )
    return ReviewRerunPinnedArtifact(
        artifact=_relative(root, path),
        sha256=observed,
    )


def _confined_child(root: Path, parent: Path, relative: str) -> Path:
    normalized = normalize_relative_path(relative)
    candidate = parent.joinpath(*PurePosixPath(normalized).parts).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_relative_to(
        parent.resolve()
    ):
        raise ReviewRerunValidationError(
            f"vision evidence escaped its persisted output directory: {relative}"
        )
    return candidate


def _write_vision_stage_evidence(root: Path, paths: BookPagePaths) -> Path:
    """Bind the fresh report to the exact semantic artifacts proof may consume."""

    report = _pinned_artifact(root, paths.vision_corrective_report_json)
    semantic = _pinned_artifact(root, paths.review_json)
    revision = _pinned_artifact(root, paths.revision_json)
    reviewed = _pinned_artifact(root, paths.reviewed_translation_json)
    scorecard = _pinned_artifact(root, paths.scorecard_json)
    stage = BookVisionCorrectiveStageArtifact(
        document_id=TranslationArtifact.model_validate_json(
            paths.reviewed_translation_json.read_text(encoding="utf-8")
        ).document_id,
        page_index=paths.page_index,
        vision_report=report.artifact,
        vision_report_sha256=report.sha256,
        semantic_review=semantic.artifact,
        semantic_review_sha256=semantic.sha256,
        revision=revision.artifact,
        revision_sha256=revision.sha256,
        reviewed_translation=reviewed.artifact,
        reviewed_translation_sha256=reviewed.sha256,
        scorecard=scorecard.artifact,
        scorecard_sha256=scorecard.sha256,
        needs_review=sum(
            result.needs_review
            for result in TranslationArtifact.model_validate_json(
                paths.reviewed_translation_json.read_text(encoding="utf-8")
            ).result.results
        ),
    )
    atomic_write_json(paths.vision_corrective_stage_json, stage)
    return paths.vision_corrective_stage_json


def _validate_generic_vision_execution(
    root: Path,
    execution: ReviewRerunVisionExecution,
    *,
    allow_full_pages: bool,
) -> None:
    if (
        any(observation.kind == "full_page" for observation in execution.observations)
        and not allow_full_pages
    ):
        raise ReviewRerunUnavailable(
            "full-page observation requires persisted full-page upload permission",
            missing=_relative(root, run_request_path(root)),
        )
    for binding in (
        execution.output_artifact,
        *(
            artifact
            for observation in execution.observations
            for artifact in (observation.input, observation.output)
        ),
    ):
        observed = _bound_artifact_conflict(root, binding)
        if observed is not None:
            raise ReviewRerunConflict({binding.artifact: observed})


def _validate_crop_vision_report(
    root: Path,
    paths: BookPagePaths,
    report: VisionCorrectiveReport,
    config: VisionCorrectiveConfig,
) -> tuple[ReviewRerunVisionObservation, ...]:
    report_path = paths.vision_corrective_report_json
    persisted = VisionCorrectiveReport.model_validate_json(
        report_path.read_text(encoding="utf-8")
    )
    if persisted != report:
        raise ReviewRerunError(
            "the vision adapter result differs from its persisted report"
        )
    queue_path = _confined_child(root, paths.vision_corrective_dir, report.queue_path)
    queue = read_vision_corrective_queue(queue_path)
    _pinned_artifact(root, queue_path, expected_sha256=report.queue_sha256)
    current = {
        "source_ocr_sha256": sha256_file(paths.ocr_json),
        "source_image_sha256": sha256_file(_source_image_path(paths)),
        "reviewed_translation_sha256": sha256_file(paths.reviewed_translation_json),
        "scorecard_sha256": sha256_file(paths.scorecard_json),
    }
    mismatches = {
        name: value for name, value in current.items() if getattr(queue, name) != value
    }
    if (
        queue.document_id
        != TranslationArtifact.model_validate_json(
            paths.reviewed_translation_json.read_text(encoding="utf-8")
        ).document_id
        or queue.page_index != paths.page_index
        or queue.request_sha256 != report.request_sha256
        or queue.candidate != config.candidate
        or queue.fallback_candidate != config.fallback_candidate
        or queue.zdr != config.zdr
        or queue.max_output_tokens != config.max_output_tokens
        or queue.prompt_version != config.prompt_version
    ):
        mismatches["vision_config_or_identity"] = report.request_sha256
    if mismatches:
        raise ReviewRerunConflict(
            {
                _relative(root, queue_path): sha256_file(queue_path),
                **{name: value for name, value in mismatches.items()},
            }
        )
    if not report.requested_region_ids:
        return ()
    if (
        report.crop_manifest_path is None
        or report.crop_manifest_sha256 is None
        or report.benchmark_report_path is None
        or report.benchmark_report_sha256 is None
    ):
        raise ReviewRerunError("non-empty crop vision lacks strict artifacts")
    manifest_path = _confined_child(
        root, paths.vision_corrective_dir, report.crop_manifest_path
    )
    benchmark_path = _confined_child(
        root, paths.vision_corrective_dir, report.benchmark_report_path
    )
    _pinned_artifact(root, manifest_path, expected_sha256=report.crop_manifest_sha256)
    output = _pinned_artifact(
        root, benchmark_path, expected_sha256=report.benchmark_report_sha256
    )
    observations: list[ReviewRerunVisionObservation] = []
    seen: set[str] = set()
    for entry in queue.entries:
        for relative, expected in (
            (entry.confined_region_crop_path, entry.confined_region_crop_sha256),
            (entry.adjacent_diagram_crop_path, entry.adjacent_diagram_crop_sha256),
        ):
            crop_path = _confined_child(root, paths.vision_corrective_dir, relative)
            input_artifact = _pinned_artifact(root, crop_path, expected_sha256=expected)
            if input_artifact.artifact in seen:
                continue
            seen.add(input_artifact.artifact)
            observations.append(
                ReviewRerunVisionObservation(
                    kind="crop",
                    input=input_artifact,
                    output=output,
                )
            )
    return tuple(observations)


def _vision_correct(
    root: Path,
    paths: BookPagePaths,
    *,
    config: VisionCorrectiveConfig | RepairConfig,
    allow_full_pages: bool,
    correct_vision: Callable[..., object],
) -> tuple[StageOutcome, tuple[ReviewRerunVisionObservation, ...]]:
    report = correct_vision(
        paths.ocr_json,
        _source_image_path(paths),
        paths.reviewed_translation_json,
        paths.scorecard_json,
        paths.vision_corrective_dir,
        config=config,
    )
    if isinstance(report, ReviewRerunVisionExecution):
        _validate_generic_vision_execution(
            root,
            report,
            allow_full_pages=allow_full_pages,
        )
        stage_path = _write_vision_stage_evidence(root, paths)
        return (
            StageOutcome(
                status=report.status,
                output_artifact=_relative(root, stage_path),
                detail=report.detail,
            ),
            report.observations,
        )
    if not isinstance(report, VisionCorrectiveReport):
        raise ReviewRerunError("vision adapter returned an unsupported result")
    if not isinstance(config, VisionCorrectiveConfig):
        raise ReviewRerunError(
            "repair vision adapters must return generic digest-bound execution evidence"
        )
    observations = _validate_crop_vision_report(root, paths, report, config)
    stage_path = _write_vision_stage_evidence(root, paths)
    if report.needs_review:
        return (
            StageOutcome(
                status=StageOutcomeStatus.NEEDS_REVIEW,
                output_artifact=_relative(root, stage_path),
                detail=(f"{report.needs_review} vision decision(s) remain unresolved"),
            ),
            observations,
        )
    return (
        StageOutcome(
            status=StageOutcomeStatus.COMPLETE,
            output_artifact=_relative(root, stage_path),
        ),
        observations,
    )


def _apply_book_decision(root: Path, decision: BookDecisionFile | None) -> StageOutcome:
    if decision is None:
        return StageOutcome(
            status=StageOutcomeStatus.FAILED,
            detail="layout repair has no persisted strict book decision to apply",
        )
    path = root / PurePosixPath(BOOK_DECISION_RELATIVE_PATH)
    return StageOutcome(
        status=StageOutcomeStatus.COMPLETE,
        output_artifact=_relative(root, path),
    )


def _apply_revision(root: Path, paths: BookPagePaths) -> StageOutcome:
    """Apply one persisted revision file deterministically, mutating nothing else."""

    for label, path in (
        ("draft translation", paths.translation_json),
        ("revision", paths.revision_json),
    ):
        if not path.is_file():
            return StageOutcome(
                status=StageOutcomeStatus.FAILED,
                detail=(
                    f"page {paths.page_index + 1} has no {label} artifact to apply"
                ),
            )
    reviewed = apply_translation_revisions(
        paths.translation_json, paths.revision_json, paths.reviewed_translation_json
    )
    return _translation_outcome(root, paths.reviewed_translation_json, reviewed)


def _translation_outcome(
    root: Path, artifact_path: Path, artifact: TranslationArtifact
) -> StageOutcome:
    unresolved = sum(result.needs_review for result in artifact.result.results)
    relative = _relative(root, artifact_path)
    if unresolved:
        return StageOutcome(
            status=StageOutcomeStatus.NEEDS_REVIEW,
            output_artifact=relative,
            detail=(
                f"{unresolved} region(s) remain unresolved in the reviewed translation"
            ),
        )
    return StageOutcome(status=StageOutcomeStatus.COMPLETE, output_artifact=relative)


def _promote(staged: Path, destination: Path, expected_sha256: str) -> None:
    """Copy one produced artifact onto its canonical destination, digest first."""

    with staged.open("rb") as stream:
        payload = stream.read(MAX_PROMOTED_ARTIFACT_BYTES + 1)
    if len(payload) > MAX_PROMOTED_ARTIFACT_BYTES:
        raise ReviewRerunError(f"reviewed artifact is implausibly large: {staged}")
    observed = hashlib.sha256(payload).hexdigest()
    if observed != expected_sha256:
        raise ReviewRerunError(
            f"reviewed artifact {staged.name} does not match the digest its "
            "review manifest recorded"
        )
    atomic_write_bytes(destination, payload)


def _review(
    root: Path,
    paths: BookPagePaths,
    *,
    config: TextReviewConfig,
    glossary: GlossaryArtifact,
    review_packet: Callable[..., object],
    page_count: int,
    translation_input: Path,
    vision_evidence_path: Path | None,
    promote_guard: Callable[[], None],
) -> StageOutcome:
    """Re-review one page into an isolated directory, then promote its outputs.

    The whole-book packet manifest and every sibling page's review artifact stay
    untouched: the model writes into this page's own staging directory and only
    the four canonical page artifacts are promoted.
    """

    for label, path in (
        ("OCR", paths.ocr_json),
        ("translation", translation_input),
    ):
        if not path.is_file():
            return StageOutcome(
                status=StageOutcomeStatus.FAILED,
                detail=f"page {paths.page_index + 1} has no {label} artifact to review",
            )
    staging = review_rerun_staging_dir(root, paths.page_index)
    context = [
        path
        for path in _neighbor_ocr_paths(root, paths.page_index, page_count)
        if path.is_file()
    ]
    review_kwargs: dict[str, object] = {}
    if vision_evidence_path is not None:
        review_kwargs["vision_evidence_paths"] = {
            paths.page_index: vision_evidence_path
        }
    manifest = review_packet(
        [paths.ocr_json],
        [translation_input],
        output_dir=staging,
        glossary=glossary,
        model=config.review_model,
        context_ocr_paths=context,
        prompt_version=config.review_prompt_version,
        zdr=config.zdr,
        max_output_tokens=config.max_output_tokens,
        max_api_concurrency=config.max_api_concurrency,
        max_regions_per_review_request=config.max_regions_per_review_request,
        allow_unpriced_model=config.allow_unpriced_model,
        price_policy=config.review_price_policy,
        **review_kwargs,
    )
    page = next(
        (
            item
            for item in getattr(manifest, "pages", ())
            if item.page_index == paths.page_index
        ),
        None,
    )
    if page is None:
        raise ReviewRerunError(
            f"the semantic review produced no artifact for page {paths.page_index + 1}"
        )
    promote_guard()
    for staged_name, staged_sha256, destination in (
        (page.review_path, page.review_sha256, paths.review_json),
        (page.revision_path, page.revision_sha256, paths.revision_json),
        (
            page.reviewed_translation_path,
            page.reviewed_translation_sha256,
            paths.reviewed_translation_json,
        ),
        (page.scorecard_path, page.scorecard_sha256, paths.scorecard_json),
    ):
        _promote(staging / staged_name, destination, staged_sha256)
    output_path = paths.reviewed_translation_json
    if vision_evidence_path is not None:
        output_path = _write_vision_stage_evidence(root, paths)
    relative = _relative(root, output_path)
    if page.needs_review:
        return StageOutcome(
            status=StageOutcomeStatus.NEEDS_REVIEW,
            output_artifact=relative,
            detail=(
                f"{page.needs_review} region(s) remain unresolved after semantic review"
            ),
        )
    return StageOutcome(status=StageOutcomeStatus.COMPLETE, output_artifact=relative)


def _proof(
    root: Path,
    paths: BookPagePaths,
    *,
    decision: BookDecisionFile | None,
    render_proof: RenderBookPageProof,
    ocr_backend: OCRBackend | None,
) -> StageOutcome:
    """Re-run cleanup, typesetting, the page proof, and its audit for one page."""

    source_pdf = root / SOURCE_PDF_NAME
    if not source_pdf.is_file():
        return StageOutcome(
            status=StageOutcomeStatus.FAILED,
            detail="the run has no immutable source PDF snapshot to proof against",
        )
    source_image = paths.source_image()
    if source_image is None:
        return StageOutcome(
            status=StageOutcomeStatus.FAILED,
            detail=f"page {paths.page_index + 1} has no canonical rendered image",
        )
    required = {
        "OCR": paths.ocr_json,
        "reviewed translation": paths.reviewed_translation_json,
        "revision": paths.revision_json,
        "scorecard": paths.scorecard_json,
    }
    missing = sorted(name for name, path in required.items() if not path.is_file())
    if missing:
        return StageOutcome(
            status=StageOutcomeStatus.FAILED,
            detail=(
                f"page {paths.page_index + 1} is missing its "
                + ", ".join(missing)
                + " artifact"
            ),
        )
    page_input = PacketPageInput(
        page_index=paths.page_index,
        source_image=Path(_relative(root, source_image)),
        ocr_json=Path(_relative(root, paths.ocr_json)),
        translation_json=Path(_relative(root, paths.reviewed_translation_json)),
        revision_json=Path(_relative(root, paths.revision_json)),
        scorecard_json=Path(_relative(root, paths.scorecard_json)),
    )
    request_path = run_request_path(root)
    request = read_run_request(request_path) if request_path.is_file() else None
    proof = render_proof(
        source_pdf,
        page_input,
        root,
        decision=decision,
        typeset_config=None if request is None else request.proof.typeset_config(),
        cleanup_config=None if request is None else request.proof.cleanup_config(),
        audit_tolerances=(
            None if request is None else request.finalizer.audit_tolerances()
        ),
        ocr_backend=ocr_backend,
        input_root=root,
    )
    if proof.status is AuditStatus.PASS:
        return StageOutcome(
            status=StageOutcomeStatus.COMPLETE, output_artifact=proof.evidence_json
        )
    # A failing audit is never completion: the persisted evidence stays on disk
    # and the page returns to review.
    return StageOutcome(
        status=StageOutcomeStatus.NEEDS_REVIEW,
        output_artifact=proof.evidence_json,
        detail=proof.detail
        or f"page proof did not pass: {AuditStatus(proof.status).value}",
    )


def _default_review_packet() -> Callable[..., object]:
    from .translation.review import review_translation_packet

    return review_translation_packet


def _default_render_proof() -> RenderBookPageProof:
    from .rendering.book import render_book_page_proof

    return render_book_page_proof


# --------------------------------------------------------------------------- #
# The rerun
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class _RecordBuilder:
    """Accumulates one rerun's transitions, revalidating on every persist."""

    path: Path
    rerun_id: str
    document_id: str
    initiator: ReviewRerunInitiator
    repair_session: ReviewRerunPinnedArtifact | None
    proposal: ReviewRerunPinnedArtifact | None
    page_index: int
    reviewer: str
    reason: str
    requested_at: datetime
    started_at: datetime
    expected_queue_sha256: str
    expected_ledger_sha256: str
    inputs: tuple[ReviewRerunArtifact, ...]
    requested_actions: tuple[ReviewRerunAction, ...]
    updated_at: datetime
    actions: list[ReviewRerunActionRecord] = field(default_factory=list)
    queue_sha256: str | None = None
    queue_error: str | None = None

    def build(self) -> ReviewRerunRecord:
        state = _aggregate_state(
            self.requested_actions,
            tuple(self.actions),
            initiator=self.initiator,
        )
        detail = None
        if state in {ReviewRerunState.NEEDS_REVIEW, ReviewRerunState.FAILED}:
            detail = next(
                (
                    record.detail
                    for record in reversed(self.actions)
                    if record.detail is not None
                ),
                f"the rerun settled as {state.value}",
            )
        return ReviewRerunRecord(
            rerun_id=self.rerun_id,
            document_id=self.document_id,
            initiator=self.initiator,
            repair_session=self.repair_session,
            proposal=self.proposal,
            page_index=self.page_index,
            reviewer=self.reviewer,
            reason=self.reason,
            requested_at=self.requested_at,
            started_at=self.started_at,
            updated_at=self.updated_at,
            expected_queue_sha256=self.expected_queue_sha256,
            expected_ledger_sha256=self.expected_ledger_sha256,
            inputs=self.inputs,
            requested_actions=self.requested_actions,
            state=state,
            actions=tuple(self.actions),
            invalidations=tuple(
                invalidation
                for action in self.actions
                for invalidation in action.invalidations
            ),
            queue_sha256=self.queue_sha256,
            queue_error=self.queue_error,
            detail=detail,
        )

    def persist(self, now: datetime) -> ReviewRerunRecord:
        self.updated_at = max(self.updated_at, now)
        record = self.build()
        atomic_write_json(self.path, record)
        return record


def run_page_rerun(
    run_dir: str | Path,
    page_index: int,
    request: Mapping[str, object],
    *,
    review_packet: Callable[..., object] | None = None,
    correct_vision: Callable[..., object] | None = None,
    render_proof: RenderBookPageProof | None = None,
    ocr_backend: OCRBackend | None = None,
    clock: Clock = utc_now,
) -> dict[str, object]:
    """Rerun the explicitly requested actions for exactly one reviewed page.

    Every declared digest is compared before the run is touched, the shared
    per-run mutation boundary excludes editor writes as well as duplicate reruns,
    and the versioned record names every output's before and after digest.
    """

    root = _run_root(run_dir)
    try:
        with run_mutation_lock(root, operation="review-rerun"):
            return _run_page_rerun(
                root,
                page_index,
                request,
                review_packet=review_packet,
                correct_vision=correct_vision,
                render_proof=render_proof,
                ocr_backend=ocr_backend,
                clock=clock,
            )
    except RunMutationBusy as error:
        raise ReviewRerunBusy(
            "another rerun or review edit already owns this run",
            lock_path=error.lock_path,
        ) from error


def _run_page_rerun(
    root: Path,
    page_index: int,
    request: Mapping[str, object],
    *,
    review_packet: Callable[..., object] | None,
    render_proof: RenderBookPageProof | None,
    correct_vision: Callable[..., object] | None,
    ocr_backend: OCRBackend | None,
    clock: Clock,
) -> dict[str, object]:
    ledger = _read_ledger(root)
    _require_page(ledger, page_index)
    parsed = _parse_request(request)
    if parsed.page_index != page_index:
        raise ReviewRerunValidationError(
            "the rerun request names another page than the one it was sent to"
        )
    _require_supported_run(ledger, parsed)

    document_id = ledger.spec.document_id
    queue, queue_path = _read_queue(root)
    if queue.document_id != document_id:
        raise ReviewRerunValidationError(
            "the derived review queue belongs to another document"
        )
    required = _required_inputs(
        root,
        page_index,
        parsed.actions,
        ledger.spec.page_count,
        initiator=parsed.initiator,
    )
    _require_pinned_state(
        root, root / LEDGER_ARTIFACT_NAME, queue_path, parsed, required
    )

    # Every remote setting is loaded from a caller-pinned persisted artifact
    # before the running record or any canonical page output is written.
    config: TextReviewConfig | None = None
    glossary: GlossaryArtifact | None = None
    if ReviewRerunAction.REVIEW in parsed.actions:
        config = _read_text_review_config(root, document_id)
        glossary = _read_glossary(root, document_id)
    vision_config: VisionCorrectiveConfig | RepairConfig | None = None
    allow_full_pages = False
    if ReviewRerunAction.VISION_CORRECT in parsed.actions:
        vision_config, allow_full_pages = _read_vision_config(
            root,
            document_id,
            repair_adapter=parsed.initiator == "repair_session"
            and correct_vision is not None,
        )
    decision: BookDecisionFile | None = None
    if (
        ReviewRerunAction.PROOF in parsed.actions
        or ReviewRerunAction.APPLY_BOOK_DECISION in parsed.actions
    ):
        decision = _read_book_decision(root, document_id)

    paths = book_page_paths(root, page_index)
    started_at = aware_timestamp(clock())
    rerun_id = _rerun_id(document_id, parsed)
    builder = _RecordBuilder(
        path=review_rerun_record_path(root, page_index),
        rerun_id=rerun_id,
        document_id=document_id,
        initiator=parsed.initiator,
        repair_session=parsed.repair_session,
        proposal=parsed.proposal,
        page_index=page_index,
        reviewer=parsed.reviewer,
        reason=parsed.reason,
        requested_at=parsed.requested_at,
        started_at=started_at,
        expected_queue_sha256=parsed.expected_queue_sha256,
        expected_ledger_sha256=parsed.expected_ledger_sha256,
        inputs=required,
        requested_actions=parsed.actions,
        updated_at=started_at,
    )
    builder.persist(started_at)

    ledger_changed = False
    for position, action in enumerate(parsed.actions):
        stage = _stage_for_action(parsed.initiator, parsed.actions, position)
        outputs = _action_output_paths(
            paths,
            action,
            bind_vision_stage=stage is BookStage.VISION_CORRECT,
        )
        before = tuple(_observed(root, path) for path in outputs)
        action_inputs = tuple(
            _observed(root, path)
            for path in _action_input_paths(
                root,
                paths,
                parsed.actions,
                position,
                ledger.spec.page_count,
                initiator=parsed.initiator,
            )
        )
        if (
            action is ReviewRerunAction.REVIEW
            and parsed.initiator == "repair_session"
            and parsed.actions[0] is ReviewRerunAction.VISION_CORRECT
            and builder.actions
        ):
            action_inputs += tuple(
                ReviewRerunArtifact(
                    artifact=binding.artifact,
                    sha256=binding.sha256,
                )
                for observation in builder.actions[-1].vision_observations
                for binding in (observation.input, observation.output)
            )
        action_started = _tick(builder, clock)
        invalidated_stages = _stages_to_invalidate(ledger, stage, action)
        planned = _planned_invalidations(
            root,
            paths,
            rerun_id=rerun_id,
            action=action,
            stage=stage,
            action_position=position,
            stages=invalidated_stages,
        )
        invalidations = tuple(item[0] for item in planned)
        attempts = _entry(ledger, page_index, stage).attempts + 1
        builder.actions.append(
            ReviewRerunActionRecord(
                action=action,
                stage=stage,
                state=ReviewRerunState.RUNNING,
                started_at=action_started,
                updated_at=action_started,
                attempts=attempts,
                before=before,
                invalidations=invalidations,
            )
        )
        ledger_changed = ledger_changed or bool(planned) or bool(invalidated_stages)
        builder.persist(action_started)
        try:
            _apply_invalidations(planned)
            ledger = _reset_invalidated_stages(
                root,
                ledger,
                page_index,
                invalidated_stages,
                action_started,
            )
            ledger_changed = ledger_changed or bool(invalidated_stages)
            begun = _begin_stage(root, ledger, page_index, stage, action_started)
        except Exception as error:  # noqa: BLE001 - persisted transition evidence
            detail = f"{type(error).__name__}: {error}".strip()
            builder.actions[-1] = ReviewRerunActionRecord(
                action=action,
                stage=stage,
                state=ReviewRerunState.FAILED,
                started_at=action_started,
                updated_at=action_started,
                attempts=attempts,
                before=before,
                after=tuple(_observed(root, path) for path in outputs),
                invalidations=invalidations,
                detail=detail,
            )
            builder.persist(action_started)
            break
        if begun is None:
            builder.actions[-1] = ReviewRerunActionRecord(
                action=action,
                stage=stage,
                state=ReviewRerunState.FAILED,
                started_at=action_started,
                updated_at=action_started,
                attempts=attempts,
                before=before,
                after=tuple(_observed(root, path) for path in outputs),
                invalidations=invalidations,
                detail=(
                    f"page {page_index + 1} cannot rerun {stage.value} while an "
                    "earlier stage is unsettled"
                ),
            )
            builder.persist(action_started)
            break
        ledger, transition = begun
        ledger_changed = True
        expected_promotion_ledger_sha256 = sha256_file(root / LEDGER_ARTIFACT_NAME)

        outcome, vision_observations = _invoke(
            action,
            root,
            paths,
            config=config,
            vision_config=vision_config,
            allow_full_pages=allow_full_pages,
            glossary=glossary,
            decision=decision,
            review_packet=review_packet,
            correct_vision=correct_vision,
            render_proof=render_proof,
            ocr_backend=ocr_backend,
            page_count=ledger.spec.page_count,
            initiator=parsed.initiator,
            actions=parsed.actions,
            position=position,
            prior_actions=tuple(builder.actions[:-1]),
            promote_guard=lambda action_inputs=action_inputs, before=before, expected_promotion_ledger_sha256=expected_promotion_ledger_sha256: (
                _require_semantic_promotion_state(
                    root,
                    root / LEDGER_ARTIFACT_NAME,
                    queue_path,
                    parsed,
                    action_inputs,
                    before,
                    expected_ledger_sha256=expected_promotion_ledger_sha256,
                )
            ),
        )
        settled_at = _tick(builder, clock)
        ledger, entry = _settle_stage(
            root, ledger, page_index, transition, outcome, settled_at
        )
        after = tuple(_observed(root, path) for path in outputs)
        builder.actions[-1] = ReviewRerunActionRecord(
            action=action,
            stage=stage,
            state=_SETTLED_STATES[entry.state],
            started_at=action_started,
            updated_at=settled_at,
            attempts=transition.attempts,
            before=before,
            after=after,
            invalidations=invalidations,
            vision_observations=vision_observations,
            detail=entry.detail,
        )
        builder.persist(settled_at)
        if entry.state is StageState.FAILED:
            break

    # Any settled action moved the ledger, so the derived queue is rebuilt from
    # the artifacts that now exist rather than left describing the old run.
    if ledger_changed:
        _rebuild_queue(root, queue, builder)
    return _projection(root, builder.persist(_tick(builder, clock)), builder.path)


def _tick(builder: _RecordBuilder, clock: Clock) -> datetime:
    """Return a timestamp that never moves a persisted record backwards."""

    return max(aware_timestamp(clock()), builder.updated_at)


def _invoke(
    action: ReviewRerunAction,
    root: Path,
    paths: BookPagePaths,
    *,
    config: TextReviewConfig | None,
    vision_config: VisionCorrectiveConfig | RepairConfig | None,
    allow_full_pages: bool,
    glossary: GlossaryArtifact | None,
    decision: BookDecisionFile | None,
    review_packet: Callable[..., object] | None,
    correct_vision: Callable[..., object] | None,
    render_proof: RenderBookPageProof | None,
    ocr_backend: OCRBackend | None,
    page_count: int,
    initiator: ReviewRerunInitiator,
    actions: Sequence[ReviewRerunAction],
    position: int,
    prior_actions: Sequence[ReviewRerunActionRecord],
    promote_guard: Callable[[], None],
) -> tuple[StageOutcome, tuple[ReviewRerunVisionObservation, ...]]:
    # One action's failure is this page's evidence, never an unhandled crash
    # that would leave the ledger stuck in `running`.
    try:
        if action is ReviewRerunAction.APPLY_REVISION:
            outcome = _apply_revision(root, paths)
            if (
                initiator == "repair_session"
                and actions[0] is ReviewRerunAction.VISION_CORRECT
                and outcome.status is not StageOutcomeStatus.FAILED
            ):
                stage_path = _write_vision_stage_evidence(root, paths)
                outcome = StageOutcome(
                    status=outcome.status,
                    output_artifact=_relative(root, stage_path),
                    detail=outcome.detail,
                )
            return outcome, ()
        if action is ReviewRerunAction.APPLY_BOOK_DECISION:
            return _apply_book_decision(root, decision), ()
        if action is ReviewRerunAction.VISION_CORRECT:
            if vision_config is None:  # pragma: no cover - proven before mutation
                raise ReviewRerunUnavailable(
                    "vision_correct requires explicit persisted configuration",
                    missing=_relative(root, run_request_path(root)),
                )
            return _vision_correct(
                root,
                paths,
                config=vision_config,
                allow_full_pages=allow_full_pages,
                correct_vision=correct_vision or run_vision_corrective_stage,
            )
        if action is ReviewRerunAction.REVIEW:
            if config is None or glossary is None:  # pragma: no cover - proven above
                raise ReviewRerunUnavailable(
                    "a semantic review rerun requires explicit configuration",
                    missing=TEXT_REVIEW_CONFIG_RELATIVE_PATH,
                )
            vision_flow = (
                initiator == "repair_session"
                and actions[0] is ReviewRerunAction.VISION_CORRECT
            )
            vision_evidence_path: Path | None = None
            if vision_flow:
                if (
                    position == 0
                    or not prior_actions
                    or prior_actions[-1].action is not ReviewRerunAction.VISION_CORRECT
                    or not prior_actions[-1].vision_observations
                ):
                    raise ReviewRerunConflict(
                        {
                            _relative(
                                root, paths.vision_corrective_report_json
                            ): _digest(root, paths.vision_corrective_report_json)
                        }
                    )
                for observation in prior_actions[-1].vision_observations:
                    for binding in (observation.input, observation.output):
                        observed = _bound_artifact_conflict(root, binding)
                        if observed is not None:
                            raise ReviewRerunConflict({binding.artifact: observed})
                vision_evidence_path = paths.vision_corrective_report_json
            translation_input = (
                paths.reviewed_translation_json
                if initiator == "repair_session"
                else paths.translation_json
            )
            return (
                _review(
                    root,
                    paths,
                    config=config,
                    glossary=glossary,
                    review_packet=review_packet or _default_review_packet(),
                    page_count=page_count,
                    translation_input=translation_input,
                    vision_evidence_path=vision_evidence_path,
                    promote_guard=promote_guard,
                ),
                (),
            )
        return (
            _proof(
                root,
                paths,
                decision=decision,
                render_proof=render_proof or _default_render_proof(),
                ocr_backend=ocr_backend,
            ),
            (),
        )
    except Exception as error:  # noqa: BLE001 - the failure is persisted evidence
        return (
            StageOutcome(
                status=StageOutcomeStatus.FAILED,
                detail=(
                    f"{type(error).__name__}: {error}".strip() or type(error).__name__
                ),
            ),
            (),
        )


def _rebuild_queue(root: Path, previous: ReviewQueue, builder: _RecordBuilder) -> None:
    """Derive and persist the queue again from the artifacts the rerun settled."""

    try:
        queue = build_review_queue(
            root, include_informational=previous.include_informational
        )
        path = review_queue_path(root)
        write_review_queue(path, queue)
        builder.queue_sha256 = sha256_file(path)
    except (ReviewQueueError, OSError, ValueError, ValidationError) as error:
        builder.queue_error = f"{type(error).__name__}: {error}".strip()


def _projection(root: Path, record: ReviewRerunRecord, path: Path) -> dict[str, object]:
    return {
        "record": record.model_dump(mode="json"),
        "record_sha256": sha256_file(path),
        "path": _relative(root, path),
    }
