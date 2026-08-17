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

from .book_workflow import BookPagePaths, RenderBookPageProof, book_page_paths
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
from .run_request import read_run_request, run_request_path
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

#: A rerun record identity is versioned so a future identity rule can never
#: silently reinterpret a record written under this one.
RERUN_ID_VERSION = "origami-page-rerun:v1"

MAX_RERUN_REQUEST_BYTES = 256 * 1024
MAX_RERUN_RECORD_BYTES = 4 * 1024 * 1024
MAX_TEXT_REVIEW_CONFIG_BYTES = 64 * 1024
MAX_GLOSSARY_BYTES = 16 * 1024 * 1024
MAX_DECLARED_INPUTS = 32
MAX_PROMOTED_ARTIFACT_BYTES = 64 * 1024 * 1024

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

    #: Apply the persisted human `TranslationRevisionFile` deterministically.
    APPLY_REVISION = "apply_revision"
    #: Re-run semantic model review, revisions, and the scorecard.
    REVIEW = "review"
    #: Re-run cleanup, typesetting, the page proof, and its audit.
    PROOF = "proof"


class ReviewRerunState(StrEnum):
    """The state one rerun action, and the rerun itself, may report."""

    RUNNING = "running"
    COMPLETE = "complete"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


#: The one order requested actions may run in. A request lists a subset of this
#: sequence, in this order, so a rerun can never chain work backwards.
ACTION_ORDER: tuple[ReviewRerunAction, ...] = (
    ReviewRerunAction.APPLY_REVISION,
    ReviewRerunAction.REVIEW,
    ReviewRerunAction.PROOF,
)
_ACTION_POSITION = {action: index for index, action in enumerate(ACTION_ORDER)}
#: Both of these settle the same reviewed translation, so requesting them
#: together would make one silently discard the other's output.
_EXCLUSIVE_ACTIONS = frozenset(
    {ReviewRerunAction.APPLY_REVISION, ReviewRerunAction.REVIEW}
)
_ACTION_STAGE: Mapping[ReviewRerunAction, BookStage] = {
    ReviewRerunAction.APPLY_REVISION: BookStage.REVISE,
    ReviewRerunAction.REVIEW: BookStage.REVISE,
    ReviewRerunAction.PROOF: BookStage.PROOF,
}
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
    """One run-relative artifact and the digest it carried, or None when absent."""

    artifact: RelativePath
    sha256: Sha256 | None = None

    @field_validator("artifact")
    @classmethod
    def artifact_is_relative(cls, value: str) -> str:
        return normalize_relative_path(value)


class ReviewRerunRequest(StrictModel):
    """One reviewer's bounded, digest-pinned request to rerun exactly one page."""

    schema_version: Literal[1] = 1
    page_index: Annotated[int, Field(ge=0)]
    reviewer: NonEmptyString
    reason: NonEmptyString
    requested_at: datetime
    actions: Annotated[
        tuple[ReviewRerunAction, ...],
        Field(min_length=1, max_length=len(ACTION_ORDER)),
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
        if not self.reviewer.strip():
            raise ValueError("reviewer must not be blank")
        if not self.reason.strip():
            raise ValueError("reason must not be blank")
        positions = [_ACTION_POSITION[action] for action in self.actions]
        if positions != sorted(set(positions)):
            raise ValueError(
                "actions must be unique and listed in canonical rerun order: "
                + ", ".join(action.value for action in ACTION_ORDER)
            )
        if _EXCLUSIVE_ACTIONS.issubset(self.actions):
            raise ValueError(
                "apply_revision and review both settle the reviewed translation; "
                "request exactly one of them"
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
        return self


class ReviewRerunRecord(StrictModel):
    """The versioned, restart-visible record of exactly one page rerun."""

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
        Field(min_length=1, max_length=MAX_DECLARED_INPUTS),
    ]
    requested_actions: Annotated[
        tuple[ReviewRerunAction, ...],
        Field(min_length=1, max_length=len(ACTION_ORDER)),
    ]
    state: ReviewRerunState
    actions: tuple[ReviewRerunActionRecord, ...] = ()
    queue_sha256: Sha256 | None = None
    queue_error: NonEmptyString | None = None
    detail: NonEmptyString | None = None

    @field_validator("requested_at", "started_at", "updated_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @model_validator(mode="after")
    def record_is_consistent(self) -> ReviewRerunRecord:
        if not self.reviewer.strip():
            raise ValueError("reviewer must not be blank")
        if not self.reason.strip():
            raise ValueError("reason must not be blank")
        if self.updated_at < self.started_at:
            raise ValueError("a rerun cannot settle before it started")
        performed = [record.action for record in self.actions]
        if performed != list(self.requested_actions[: len(performed)]):
            raise ValueError("recorded actions must follow the requested action order")
        for record in self.actions:
            if _ACTION_STAGE[record.action] is not record.stage:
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
            self.requested_actions, tuple(self.actions)
        ):
            raise ValueError("the rerun state must follow its recorded actions")
        needs_detail = self.state in {
            ReviewRerunState.NEEDS_REVIEW,
            ReviewRerunState.FAILED,
        }
        if needs_detail != (self.detail is not None):
            raise ValueError("only a reviewed or failed rerun may record a detail")
        if self.queue_sha256 is not None and self.queue_error is not None:
            raise ValueError("a rebuilt queue cannot also report a rebuild failure")
        return self


def _aggregate_state(
    requested: Sequence[ReviewRerunAction],
    performed: Sequence[ReviewRerunActionRecord],
) -> ReviewRerunState:
    """Return the one rerun state a settled action sequence implies."""

    states = [record.state for record in performed]
    if ReviewRerunState.FAILED in states:
        return ReviewRerunState.FAILED
    if ReviewRerunState.RUNNING in states or len(performed) < len(requested):
        return ReviewRerunState.RUNNING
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


def read_review_rerun_record(path: str | Path) -> ReviewRerunRecord:
    """Read one bounded, strictly validated persisted rerun record."""

    artifact = Path(path)
    with artifact.open("rb") as stream:
        payload = stream.read(MAX_RERUN_RECORD_BYTES + 1)
    if len(payload) > MAX_RERUN_RECORD_BYTES:
        raise ValueError(f"rerun record exceeds {MAX_RERUN_RECORD_BYTES} bytes")
    return ReviewRerunRecord.model_validate_json(payload)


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
    root: Path, paths: BookPagePaths, action: ReviewRerunAction, page_count: int
) -> list[Path]:
    if action is ReviewRerunAction.APPLY_REVISION:
        return [paths.translation_json, paths.revision_json]
    if action is ReviewRerunAction.REVIEW:
        return [
            paths.ocr_json,
            paths.translation_json,
            *_neighbor_ocr_paths(root, paths.page_index, page_count),
            root / PurePosixPath(GLOSSARY_RELATIVE_PATH),
            root / PurePosixPath(TEXT_REVIEW_CONFIG_RELATIVE_PATH),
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


def _action_output_paths(paths: BookPagePaths, action: ReviewRerunAction) -> list[Path]:
    if action is ReviewRerunAction.APPLY_REVISION:
        return [paths.reviewed_translation_json]
    if action is ReviewRerunAction.REVIEW:
        return [
            paths.review_json,
            paths.revision_json,
            paths.reviewed_translation_json,
            paths.scorecard_json,
        ]
    return [paths.proof_evidence_json, paths.proof_artifact_json, paths.proof_pdf]


def _required_inputs(
    root: Path,
    page_index: int,
    actions: Sequence[ReviewRerunAction],
    page_count: int,
) -> tuple[ReviewRerunArtifact, ...]:
    paths = book_page_paths(root, page_index)
    ordered: dict[str, Path] = {}
    for action in actions:
        for path in _action_input_paths(root, paths, action, page_count):
            ordered.setdefault(_relative(root, path), path)
    return tuple(
        ReviewRerunArtifact(artifact=relative, sha256=_digest(root, path))
        for relative, path in sorted(ordered.items())
    )


def page_rerun_inputs(
    run_dir: str | Path,
    page_index: int,
    actions: Sequence[ReviewRerunAction | str],
) -> tuple[ReviewRerunArtifact, ...]:
    """Return the exact artifact set a rerun request must pin, with its digests.

    The set is derived only from the page index, the document page count, and
    the requested actions, so a reviewer can compute it before asking. An
    artifact that does not exist yet is reported with a null digest and must be
    declared that way.
    """

    root = _run_root(run_dir)
    ledger = _read_ledger(root)
    _require_page(ledger, page_index)
    requested = tuple(ReviewRerunAction(action) for action in actions)
    if not requested:
        raise ReviewRerunValidationError("at least one rerun action is required")
    return _required_inputs(root, page_index, requested, ledger.spec.page_count)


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
        return ReviewRerunRequest.model_validate_json(encoded)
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
        "page_index": request.page_index,
        "reason": request.reason,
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
    if BookStage.VISION_CORRECT in ledger.spec.stages:
        raise ReviewRerunValidationError(
            "this run configures the crop-vision corrective stage, whose semantic "
            "outputs supersede the canonical review artifacts; one-page rerun does "
            "not support it"
        )
    for action in request.actions:
        stage = _ACTION_STAGE[action]
        if stage not in ledger.spec.stages:
            raise ReviewRerunValidationError(
                f"action {action.value} settles stage {stage.value}, which this run "
                "does not configure"
            )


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


# --------------------------------------------------------------------------- #
# Action adapters
# --------------------------------------------------------------------------- #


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
    promote_guard: Callable[[], None],
) -> StageOutcome:
    """Re-review one page into an isolated directory, then promote its outputs.

    The whole-book packet manifest and every sibling page's review artifact stay
    untouched: the model writes into this page's own staging directory and only
    the four canonical page artifacts are promoted.
    """

    for label, path in (
        ("OCR", paths.ocr_json),
        ("draft translation", paths.translation_json),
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
    manifest = review_packet(
        [paths.ocr_json],
        [paths.translation_json],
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
    relative = _relative(root, paths.reviewed_translation_json)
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
        state = _aggregate_state(self.requested_actions, tuple(self.actions))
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
        root, page_index, parsed.actions, ledger.spec.page_count
    )
    _require_pinned_state(
        root, root / LEDGER_ARTIFACT_NAME, queue_path, parsed, required
    )

    # Explicit configuration is proven before the first byte is written, so an
    # unconfigured semantic review can never leave a half-mutated page behind.
    config: TextReviewConfig | None = None
    glossary: GlossaryArtifact | None = None
    if ReviewRerunAction.REVIEW in parsed.actions:
        config = _read_text_review_config(root, document_id)
        glossary = _read_glossary(root, document_id)
    decision: BookDecisionFile | None = None
    if ReviewRerunAction.PROOF in parsed.actions:
        decision = _read_book_decision(root, document_id)

    paths = book_page_paths(root, page_index)
    started_at = aware_timestamp(clock())
    builder = _RecordBuilder(
        path=review_rerun_record_path(root, page_index),
        rerun_id=_rerun_id(document_id, parsed),
        document_id=document_id,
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
    for action in parsed.actions:
        stage = _ACTION_STAGE[action]
        outputs = _action_output_paths(paths, action)
        before = tuple(_observed(root, path) for path in outputs)
        action_started = _tick(builder, clock)
        begun = _begin_stage(root, ledger, page_index, stage, action_started)
        if begun is None:
            # An unsettled upstream stage is this page's evidence, not a crash:
            # nothing was written, and the record says exactly why.
            builder.actions.append(
                ReviewRerunActionRecord(
                    action=action,
                    stage=stage,
                    state=ReviewRerunState.FAILED,
                    started_at=action_started,
                    updated_at=action_started,
                    attempts=_entry(ledger, page_index, stage).attempts + 1,
                    before=before,
                    after=before,
                    detail=(
                        f"page {page_index + 1} cannot rerun {stage.value} while an "
                        "earlier stage is unsettled"
                    ),
                )
            )
            builder.persist(action_started)
            break
        ledger, transition = begun
        ledger_changed = True
        builder.actions.append(
            ReviewRerunActionRecord(
                action=action,
                stage=stage,
                state=ReviewRerunState.RUNNING,
                started_at=action_started,
                updated_at=action_started,
                attempts=transition.attempts,
                before=before,
            )
        )
        builder.persist(action_started)
        expected_promotion_ledger_sha256 = sha256_file(root / LEDGER_ARTIFACT_NAME)

        outcome = _invoke(
            action,
            root,
            paths,
            config=config,
            glossary=glossary,
            decision=decision,
            review_packet=review_packet,
            render_proof=render_proof,
            ocr_backend=ocr_backend,
            page_count=ledger.spec.page_count,
            promote_guard=lambda before=before, expected_promotion_ledger_sha256=expected_promotion_ledger_sha256: (
                _require_semantic_promotion_state(
                    root,
                    root / LEDGER_ARTIFACT_NAME,
                    queue_path,
                    parsed,
                    required,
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
    glossary: GlossaryArtifact | None,
    decision: BookDecisionFile | None,
    review_packet: Callable[..., object] | None,
    render_proof: RenderBookPageProof | None,
    ocr_backend: OCRBackend | None,
    page_count: int,
    promote_guard: Callable[[], None],
) -> StageOutcome:
    # One action's failure is this page's evidence, never an unhandled crash
    # that would leave the ledger stuck in `running`.
    try:
        if action is ReviewRerunAction.APPLY_REVISION:
            return _apply_revision(root, paths)
        if action is ReviewRerunAction.REVIEW:
            if config is None or glossary is None:  # pragma: no cover - proven above
                raise ReviewRerunUnavailable(
                    "a semantic review rerun requires explicit configuration",
                    missing=TEXT_REVIEW_CONFIG_RELATIVE_PATH,
                )
            return _review(
                root,
                paths,
                config=config,
                glossary=glossary,
                review_packet=review_packet or _default_review_packet(),
                page_count=page_count,
                promote_guard=promote_guard,
            )
        return _proof(
            root,
            paths,
            decision=decision,
            render_proof=render_proof or _default_render_proof(),
            ocr_backend=ocr_backend,
        )
    except Exception as error:  # noqa: BLE001 - the failure is persisted evidence
        return StageOutcome(
            status=StageOutcomeStatus.FAILED,
            detail=f"{type(error).__name__}: {error}".strip() or type(error).__name__,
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
