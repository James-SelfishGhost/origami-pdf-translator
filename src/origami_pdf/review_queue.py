"""Deterministic, evidence-backed review queue derived from persisted artifacts.

The queue is a read-only projection: it discovers the book's pages from the
full-book ledger, loads each page's persisted OCR, translation, revision,
scorecard, and proof evidence from canonical book paths, and turns the fields
those artifacts already carry into prioritized review work. Nothing here writes
or repairs a source artifact, and nothing here judges: a finding exists only
because a persisted field says so, and every finding names the artifact and
digest it came from.

Priority is a fixed property of a finding's category, never inferred:

* ``P0`` blocks the book. Integrity, identity, or coverage failures, a critical
  semantic error, a failed scorecard criterion, a preserve-token violation, an
  unsettled or failed stage, and a required artifact that is missing.
* ``P1`` blocks its page. A persisted ``needs_review`` disposition, a
  low-confidence translation, a blocking ambiguity, Japanese residue, and a
  failed proof audit.
* ``P2`` is noncritical: unadjudicated secondary-OCR comparison evidence, an
  applied revision's terminology, layout, or general warning, and a
  non-blocking proof-audit check that did not pass.
* ``P3`` is the informational accepted/revised audit trail, emitted only when
  the caller explicitly asks for it.

A missing producer therefore stays visible as a blocker instead of silently
shrinking the queue, and one page's malformed artifact is confined to that page.

The one thing that can shorten the derived queue is an exact human decision
persisted in ``full-book/review-decisions.json``: see ``review_decisions``. Such
a decision is bound to a finding's identity and to the exact artifact digests it
was derived from, it can never close a ``P0`` book blocker, and it never changes
a proof audit or finalizer outcome.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal, TypeVar

from pydantic import Field, ValidationError, field_validator, model_validator

from .book_workflow import (
    BOOK_VISION_CORRECTIVE_STAGE_NAME,
    BookVisionCorrectiveStageArtifact,
)
from .full_book import (
    LEDGER_ARTIFACT_NAME,
    REPORT_ARTIFACT_NAME,
    BookStage,
    FullBookLedger,
    PageLedger,
    StageState,
    read_ledger,
)
from .manifest import NonEmptyString, Sha256, StrictModel, atomic_write_json
from .ocr.artifacts import read_ocr_page
from .ocr.models import OCRPage
from .ocr.workflow import find_disagreements
from .progress import (
    Clock,
    aware_timestamp,
    normalize_relative_path,
    relative_artifact_path,
    utc_now,
)
from .rendering.audit import AuditStatus
from .rendering.workflow import PageProofArtifact
from .run import sha256_file
from .translation.corrective_vision import (
    VisionCorrectiveQueue,
    VisionCorrectiveReport,
    read_vision_corrective_queue,
    read_vision_corrective_report,
)
from .translation.models import TranslationResult
from .translation.revisions import TranslationRevisionFile
from .translation.scorecard import (
    RegionTranslationScore,
    TranslationCriterion,
    TranslationDisposition,
    TranslationScorecard,
    audit_translation_scorecard,
    read_translation_scorecard,
)
from .translation.workflow import TranslationArtifact

BOOK_DIRECTORY_NAME = "full-book"
REVIEW_QUEUE_ARTIFACT_NAME = "review-queue.json"
REVIEW_QUEUE_RELATIVE_PATH = f"{BOOK_DIRECTORY_NAME}/{REVIEW_QUEUE_ARTIFACT_NAME}"
DEFAULT_PRIMARY_OCR_BACKEND = "yomitoku"
DEFAULT_SECONDARY_OCR_BACKEND = "paddle"

_MAX_QUEUE_BYTES = 64 * 1024 * 1024
_MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
_MAX_DETAIL_CHARS = 512
# Region items sort by their source reading order; a region only a secondary OCR
# backend saw has none, so it sorts after every ordered region on its page.
_UNKNOWN_READING_ORDER = 1 << 31
_SETTLED_STATES = frozenset({StageState.COMPLETE, StageState.NEEDS_REVIEW})
_RESOLVED_DISPOSITIONS = frozenset({"accepted", "revised"})
_RESIDUE_CHECKS = frozenset({"japanese_residue", "raster_japanese_residue"})
_TERMINOLOGY_CATEGORIES = frozenset(
    {"terminology", "terminology_consistency", "glossary", "glossary_conflict"}
)
_LAYOUT_CATEGORIES = frozenset(
    {"layout", "typesetting", "placement", "region_length", "safe_region_length"}
)

RelativePath = Annotated[str, Field(min_length=1)]
_Model = TypeVar("_Model")


class ReviewQueueError(RuntimeError):
    """Raised when no review queue can be derived for a run at all."""


class ReviewPriority(StrEnum):
    """One finding's fixed blocking band."""

    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"


class ReviewQueueStatus(StrEnum):
    """Whether the derived queue blocks the book, holds work, or is clear."""

    BLOCKED = "blocked"
    OPEN = "open"
    CLEAR = "clear"


class ReviewCategory(StrEnum):
    """The exact persisted condition one queue item reports."""

    STAGE_INCOMPLETE = "stage_incomplete"
    STAGE_FAILED = "stage_failed"
    MISSING_ARTIFACT = "missing_artifact"
    ARTIFACT_INTEGRITY = "artifact_integrity"
    ARTIFACT_IDENTITY = "artifact_identity"
    REGION_COVERAGE = "region_coverage"
    DISPOSITION_CONFLICT = "disposition_conflict"
    CRITICAL_SEMANTIC_ERROR = "critical_semantic_error"
    FAILED_CRITERION = "failed_criterion"
    PRESERVED_TOKEN = "preserved_token"
    STAGE_REVIEW = "stage_review"
    TRANSLATION_REVIEW = "translation_review"
    TRANSLATION_CONFIDENCE = "translation_confidence"
    TRANSLATION_AMBIGUITY = "translation_ambiguity"
    OCR_DISAGREEMENT = "ocr_disagreement"
    JAPANESE_RESIDUE = "japanese_residue"
    PROOF_AUDIT = "proof_audit"
    TERMINOLOGY = "terminology"
    LAYOUT = "layout"
    REVISION_NOTE = "revision_note"
    PROOF_WARNING = "proof_warning"
    VISION_CORRECTIVE_EVIDENCE = "vision_corrective_evidence"
    AUDIT_TRAIL = "audit_trail"


class ReviewAction(StrEnum):
    """The one disposition a reviewer must reach for a queue item."""

    RUN_STAGE = "run_stage"
    RERUN_STAGE = "rerun_stage"
    PRODUCE_ARTIFACT = "produce_artifact"
    REPRODUCE_ARTIFACT = "reproduce_artifact"
    RECONCILE_IDENTITY = "reconcile_identity"
    RECONCILE_COVERAGE = "reconcile_coverage"
    RECONCILE_DISPOSITION = "reconcile_disposition"
    CORRECT_TRANSLATION = "correct_translation"
    ADJUDICATE_STAGE = "adjudicate_stage"
    ADJUDICATE_TRANSLATION = "adjudicate_translation"
    RESOLVE_AMBIGUITY = "resolve_ambiguity"
    ADJUDICATE_OCR = "adjudicate_ocr"
    REPAIR_RENDER = "repair_render"
    CONFIRM_TERMINOLOGY = "confirm_terminology"
    CONFIRM_LAYOUT = "confirm_layout"
    CONFIRM_REVISION = "confirm_revision"
    CONFIRM_RENDER = "confirm_render"
    RECORD_ONLY = "record_only"


# One category means exactly one priority and one required action, so no queue
# item can carry a severity or a disposition the rules did not fix in advance.
_CATEGORY_RULES: Mapping[ReviewCategory, tuple[ReviewPriority, ReviewAction]] = {
    ReviewCategory.STAGE_INCOMPLETE: (ReviewPriority.P0, ReviewAction.RUN_STAGE),
    ReviewCategory.STAGE_FAILED: (ReviewPriority.P0, ReviewAction.RERUN_STAGE),
    ReviewCategory.MISSING_ARTIFACT: (ReviewPriority.P0, ReviewAction.PRODUCE_ARTIFACT),
    ReviewCategory.ARTIFACT_INTEGRITY: (
        ReviewPriority.P0,
        ReviewAction.REPRODUCE_ARTIFACT,
    ),
    ReviewCategory.ARTIFACT_IDENTITY: (
        ReviewPriority.P0,
        ReviewAction.RECONCILE_IDENTITY,
    ),
    ReviewCategory.REGION_COVERAGE: (
        ReviewPriority.P0,
        ReviewAction.RECONCILE_COVERAGE,
    ),
    ReviewCategory.DISPOSITION_CONFLICT: (
        ReviewPriority.P0,
        ReviewAction.RECONCILE_DISPOSITION,
    ),
    ReviewCategory.CRITICAL_SEMANTIC_ERROR: (
        ReviewPriority.P0,
        ReviewAction.CORRECT_TRANSLATION,
    ),
    ReviewCategory.FAILED_CRITERION: (
        ReviewPriority.P0,
        ReviewAction.CORRECT_TRANSLATION,
    ),
    ReviewCategory.PRESERVED_TOKEN: (
        ReviewPriority.P0,
        ReviewAction.CORRECT_TRANSLATION,
    ),
    ReviewCategory.STAGE_REVIEW: (ReviewPriority.P1, ReviewAction.ADJUDICATE_STAGE),
    ReviewCategory.TRANSLATION_REVIEW: (
        ReviewPriority.P1,
        ReviewAction.ADJUDICATE_TRANSLATION,
    ),
    ReviewCategory.TRANSLATION_CONFIDENCE: (
        ReviewPriority.P1,
        ReviewAction.ADJUDICATE_TRANSLATION,
    ),
    ReviewCategory.TRANSLATION_AMBIGUITY: (
        ReviewPriority.P1,
        ReviewAction.RESOLVE_AMBIGUITY,
    ),
    ReviewCategory.OCR_DISAGREEMENT: (ReviewPriority.P2, ReviewAction.ADJUDICATE_OCR),
    ReviewCategory.JAPANESE_RESIDUE: (ReviewPriority.P1, ReviewAction.REPAIR_RENDER),
    ReviewCategory.PROOF_AUDIT: (ReviewPriority.P1, ReviewAction.REPAIR_RENDER),
    ReviewCategory.TERMINOLOGY: (ReviewPriority.P2, ReviewAction.CONFIRM_TERMINOLOGY),
    ReviewCategory.LAYOUT: (ReviewPriority.P2, ReviewAction.CONFIRM_LAYOUT),
    ReviewCategory.REVISION_NOTE: (ReviewPriority.P2, ReviewAction.CONFIRM_REVISION),
    ReviewCategory.PROOF_WARNING: (ReviewPriority.P2, ReviewAction.CONFIRM_RENDER),
    ReviewCategory.VISION_CORRECTIVE_EVIDENCE: (
        ReviewPriority.P3,
        ReviewAction.RECORD_ONLY,
    ),
    ReviewCategory.AUDIT_TRAIL: (ReviewPriority.P3, ReviewAction.RECORD_ONLY),
}
_PRIORITY_ORDER: Mapping[ReviewPriority, int] = {
    priority: position for position, priority in enumerate(ReviewPriority)
}
# `BookStage` is declared in canonical pipeline order, so its position is the
# stage rank a queue item sorts on.
_STAGE_RANK: Mapping[BookStage, int] = {
    stage: position for position, stage in enumerate(BookStage)
}
_BLOCKING_PRIORITIES = frozenset({ReviewPriority.P0, ReviewPriority.P1})
# A backstop item for the scorecard auditor is redundant once one of these
# precise findings already exists for the same page.
_AUDIT_BACKSTOP_CATEGORIES = frozenset(
    {
        ReviewCategory.ARTIFACT_IDENTITY,
        ReviewCategory.REGION_COVERAGE,
        ReviewCategory.PRESERVED_TOKEN,
        ReviewCategory.DISPOSITION_CONFLICT,
    }
)


@dataclass(frozen=True, slots=True)
class BookPageArtifacts:
    """The canonical persisted artifact paths for exactly one book page."""

    page_index: int
    page_dir: Path
    ocr_json: Path
    translation_json: Path
    revision_json: Path
    reviewed_translation_json: Path
    scorecard_json: Path
    vision_corrective_queue_json: Path
    vision_corrective_report_json: Path
    vision_corrective_stage_json: Path
    vision_revision_json: Path
    vision_reviewed_translation_json: Path
    vision_scorecard_json: Path
    proof_dir: Path
    proof_artifact_json: Path

    def source_image(self) -> Path | None:
        """Return the canonical rendered page image, or None when absent."""

        rendered = self.page_dir / "source-300dpi.png"
        if rendered.is_file():
            return rendered
        native = sorted(
            candidate
            for candidate in self.page_dir.glob("source-native.*")
            if candidate.is_file()
        )
        return native[0] if native else None


def book_page_artifacts(
    run_root: str | Path,
    page_index: int,
    *,
    ocr_backend: str = DEFAULT_PRIMARY_OCR_BACKEND,
) -> BookPageArtifacts:
    """Return one page's canonical book artifact paths under a run root."""

    if page_index < 0:
        raise ValueError("page_index must be zero or greater")
    if not ocr_backend:
        raise ValueError("ocr_backend must be a non-empty backend label")
    root = Path(run_root)
    label = f"p{page_index + 1:04d}"
    page_dir = root / "pages" / label
    book_dir = root / BOOK_DIRECTORY_NAME
    review_dir = book_dir / "review"
    proof_dir = book_dir / "pages" / f"page-{page_index + 1:04d}"
    vision_dir = book_dir / "vision-corrective" / f"page-{page_index + 1:04d}"
    vision_semantic_dir = vision_dir / "semantic-review"
    return BookPageArtifacts(
        page_index=page_index,
        page_dir=page_dir,
        ocr_json=page_dir / "ocr" / f"{ocr_backend}.json",
        translation_json=book_dir / "translation" / f"{label}.translation.json",
        revision_json=review_dir / f"{label}.revisions.json",
        reviewed_translation_json=review_dir / f"{label}.reviewed.json",
        scorecard_json=review_dir / f"{label}.scorecard.json",
        vision_corrective_queue_json=vision_dir / "vision-corrective.queue.json",
        vision_corrective_report_json=vision_dir / "vision-corrective.report.json",
        vision_corrective_stage_json=(vision_dir / BOOK_VISION_CORRECTIVE_STAGE_NAME),
        vision_revision_json=vision_semantic_dir / f"{label}.revisions.json",
        vision_reviewed_translation_json=(
            vision_semantic_dir / f"{label}.reviewed.json"
        ),
        vision_scorecard_json=vision_semantic_dir / f"{label}.scorecard.json",
        proof_dir=proof_dir,
        proof_artifact_json=proof_dir / "audit.json",
    )


def review_queue_path(run_root: str | Path) -> Path:
    """Return the canonical review-queue artifact path for one run root."""

    return Path(run_root) / BOOK_DIRECTORY_NAME / REVIEW_QUEUE_ARTIFACT_NAME


def category_priority(category: ReviewCategory) -> ReviewPriority:
    """Return the fixed blocking band exactly one queue category carries."""

    return _CATEGORY_RULES[category][0]


class ReviewEvidence(StrictModel):
    """One artifact a queue item was derived from, with its observed digest."""

    artifact: RelativePath
    detail: NonEmptyString
    sha256: Sha256 | None = None

    @field_validator("artifact")
    @classmethod
    def artifact_is_relative(cls, value: str) -> str:
        return normalize_relative_path(value)


class ReviewQueueSource(StrictModel):
    """One run-level input the whole queue was derived from."""

    artifact: RelativePath
    sha256: Sha256

    @field_validator("artifact")
    @classmethod
    def artifact_is_relative(cls, value: str) -> str:
        return normalize_relative_path(value)


class ReviewQueueItem(StrictModel):
    """One prioritized, evidence-backed unit of review work."""

    priority: ReviewPriority
    category: ReviewCategory
    action: ReviewAction
    page_index: Annotated[int, Field(ge=0)]
    stage: BookStage | None = None
    region_id: NonEmptyString | None = None
    reading_order: Annotated[int, Field(ge=0)] | None = None
    observed_disposition: TranslationDisposition | None = None
    observed_severity: Literal["info", "warning", "error", "critical"] | None = None
    rationale: NonEmptyString
    evidence: Annotated[tuple[ReviewEvidence, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def rules_are_fixed(self) -> ReviewQueueItem:
        priority, action = _CATEGORY_RULES[self.category]
        if self.priority is not priority or self.action is not action:
            raise ValueError(
                f"category {self.category.value} requires priority "
                f"{priority.value} and action {action.value}"
            )
        if self.region_id is None and self.reading_order is not None:
            raise ValueError("only a region item may record a reading order")
        undigested = [
            evidence.artifact for evidence in self.evidence if evidence.sha256 is None
        ]
        if undigested and self.category is not ReviewCategory.MISSING_ARTIFACT:
            raise ValueError(
                "only a missing-artifact item may cite an unhashed artifact: "
                + ", ".join(undigested)
            )
        artifacts = [(item.artifact, item.detail) for item in self.evidence]
        if len(artifacts) != len(set(artifacts)):
            raise ValueError("queue item evidence must be unique")
        return self

    @property
    def sort_key(self) -> tuple[int, int, int, int, str, str, int]:
        """Return the deterministic queue order of exactly one item.

        Priority, then source page, then the region's source reading order and
        ID, then the fixed category; the pipeline stage only breaks a remaining
        tie between two page-level findings of one category.
        """

        page_level = self.region_id is None
        if page_level:
            reading_order = -1
        elif self.reading_order is None:
            reading_order = _UNKNOWN_READING_ORDER
        else:
            reading_order = self.reading_order
        return (
            _PRIORITY_ORDER[self.priority],
            self.page_index,
            0 if page_level else 1,
            reading_order,
            "" if page_level else self.region_id or "",
            self.category.value,
            -1 if self.stage is None else _STAGE_RANK[self.stage],
        )


class ReviewQueueCounts(StrictModel):
    """Deterministic tallies over the queue and over the pages it inspected."""

    by_priority: dict[ReviewPriority, Annotated[int, Field(ge=0)]]
    by_category: dict[ReviewCategory, Annotated[int, Field(ge=0)]]
    by_region_disposition: dict[TranslationDisposition, Annotated[int, Field(ge=0)]]
    # Suppression must never be invisible: a shorter queue always states how
    # many findings a persisted human decision closed.
    suppressed_by_decision: Annotated[int, Field(ge=0)] = 0

    @model_validator(mode="after")
    def tallies_are_complete(self) -> ReviewQueueCounts:
        if set(self.by_priority) != set(ReviewPriority):
            raise ValueError("by_priority must count every priority band")
        if any(count == 0 for count in self.by_category.values()):
            raise ValueError("by_category must omit categories with no items")
        return self


class ReviewQueue(StrictModel):
    """The whole derived review queue for exactly one full-book run root."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    generated_at: datetime
    status: ReviewQueueStatus
    include_informational: bool
    page_count: Annotated[int, Field(ge=1)]
    reviewed_pages: Annotated[tuple[int, ...], Field(min_length=1)]
    ledger: ReviewQueueSource
    report: ReviewQueueSource | None = None
    decisions: ReviewQueueSource | None = None
    counts: ReviewQueueCounts
    items: tuple[ReviewQueueItem, ...] = ()

    @field_validator("generated_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @model_validator(mode="after")
    def queue_is_deterministic(self) -> ReviewQueue:
        pages = self.reviewed_pages
        if list(pages) != sorted(set(pages)):
            raise ValueError("reviewed_pages must be unique and in source order")
        if any(page >= self.page_count for page in pages):
            raise ValueError("reviewed_pages must reference pages inside the document")
        reviewed = set(pages)
        keys = [item.sort_key for item in self.items]
        if any(key >= following for key, following in pairwise(keys)):
            raise ValueError("queue items must be unique and in deterministic order")
        for item in self.items:
            if item.page_index not in reviewed:
                raise ValueError(
                    f"queue item references unreviewed page {item.page_index}"
                )
        priorities = Counter(item.priority for item in self.items)
        expected_priorities = {
            priority: priorities.get(priority, 0) for priority in ReviewPriority
        }
        if self.counts.by_priority != expected_priorities:
            raise ValueError("by_priority must tally the queue items exactly")
        if self.counts.by_category != dict(
            Counter(item.category for item in self.items)
        ):
            raise ValueError("by_category must tally the queue items exactly")
        if not self.include_informational and priorities.get(ReviewPriority.P3, 0):
            raise ValueError("informational items require include_informational")
        if self.counts.suppressed_by_decision and self.decisions is None:
            raise ValueError(
                "suppressed findings require the decision artifact they came from"
            )
        if self.status is not queue_status(self.items):
            raise ValueError("queue status must follow its items")
        return self


def queue_status(items: Sequence[ReviewQueueItem]) -> ReviewQueueStatus:
    """Return the status one item sequence implies.

    Every item a queue reports is open: deriving it again requires the persisted
    field that produced it, and the only other way it leaves the queue is an
    exact human decision that closed it. A blocking band therefore blocks the
    book, a noncritical warning leaves the queue open, and an informational
    audit trail alone is clear.
    """

    priorities = {item.priority for item in items}
    if priorities & _BLOCKING_PRIORITIES:
        return ReviewQueueStatus.BLOCKED
    if ReviewPriority.P2 in priorities:
        return ReviewQueueStatus.OPEN
    return ReviewQueueStatus.CLEAR


def write_review_queue(path: str | Path, queue: ReviewQueue) -> bool:
    """Atomically persist the queue, returning False when it is unchanged."""

    return atomic_write_json(Path(path), queue)


def read_review_queue(path: str | Path) -> ReviewQueue:
    """Read one bounded, strictly validated review-queue artifact."""

    queue_path = Path(path)
    with queue_path.open("rb") as stream:
        payload = stream.read(_MAX_QUEUE_BYTES + 1)
    if len(payload) > _MAX_QUEUE_BYTES:
        raise ValueError(
            f"review queue exceeds {_MAX_QUEUE_BYTES} byte input limit: {queue_path}"
        )
    return ReviewQueue.model_validate_json(payload)


def build_review_queue(
    run_root: str | Path,
    *,
    include_informational: bool = False,
    primary_ocr_backend: str = DEFAULT_PRIMARY_OCR_BACKEND,
    secondary_ocr_backend: str = DEFAULT_SECONDARY_OCR_BACKEND,
    clock: Clock = utc_now,
) -> ReviewQueue:
    """Derive one prioritized review queue from a run's persisted artifacts.

    The full-book ledger supplies the document identity and source page order.
    Canonical stage inputs are used until vision correction settles; its stage
    evidence then names and hashes the authoritative semantic outputs, including
    exact upstream pass-throughs. Missing, unreadable, or inconsistent artifacts
    contribute blockers without suppressing findings from another page.

    When ``full-book/review-decisions.json`` exists it is applied last: it is
    hashed into the queue's sources, and the exact evidence-bound findings a
    reviewer rejected, waived, or adjudicated are removed. A malformed or
    foreign decision artifact is a hard failure, never a silent skip.
    """

    root = Path(run_root).expanduser().resolve()
    ledger_path = root / LEDGER_ARTIFACT_NAME
    if not ledger_path.is_file():
        raise ReviewQueueError(f"full-book ledger is required: {ledger_path}")
    try:
        ledger = read_ledger(ledger_path)
    except (OSError, ValueError, ValidationError) as error:
        raise ReviewQueueError(
            f"full-book ledger cannot be read: {ledger_path}: {error}"
        ) from error
    builder = _QueueBuilder(
        root=root,
        ledger=ledger,
        include_informational=include_informational,
        primary_ocr_backend=primary_ocr_backend,
        secondary_ocr_backend=secondary_ocr_backend,
    )
    return builder.build(clock=clock)


@dataclass(slots=True)
class _Finding:
    """One accumulating item; repeated evidence for one region folds into it."""

    category: ReviewCategory
    page_index: int
    stage: BookStage | None
    region_id: str | None
    reading_order: int | None
    rationales: list[str] = field(default_factory=list)
    evidence: list[ReviewEvidence] = field(default_factory=list)
    observed_disposition: str | None = None
    observed_severity: str | None = None

    def item(self) -> ReviewQueueItem:
        priority, action = _CATEGORY_RULES[self.category]
        return ReviewQueueItem(
            priority=priority,
            category=self.category,
            action=action,
            page_index=self.page_index,
            stage=self.stage,
            region_id=self.region_id,
            reading_order=self.reading_order,
            observed_disposition=self.observed_disposition,  # type: ignore[arg-type]
            observed_severity=self.observed_severity,  # type: ignore[arg-type]
            rationale="; ".join(self.rationales),
            evidence=tuple(self.evidence),
        )


@dataclass(slots=True)
class _PageArtifacts:
    """One page's successfully loaded artifacts, each optional."""

    ocr: OCRPage | None = None
    draft: TranslationArtifact | None = None
    reviewed: TranslationArtifact | None = None
    revision: TranslationRevisionFile | None = None
    scorecard: TranslationScorecard | None = None
    vision_corrective_queue: VisionCorrectiveQueue | None = None
    vision_corrective_report: VisionCorrectiveReport | None = None
    vision_corrective_queue_path: Path | None = None
    vision_corrective_report_path: Path | None = None
    reviewed_path: Path | None = None
    revision_path: Path | None = None
    vision_informed: bool = False
    scorecard_path: Path | None = None

    @property
    def effective(self) -> TranslationArtifact | None:
        """Return the reviewed translation when it exists, else the draft."""

        return self.reviewed if self.reviewed is not None else self.draft


class _QueueBuilder:
    """Derives one queue from one run root, mutating nothing it reads."""

    def __init__(
        self,
        *,
        root: Path,
        ledger: FullBookLedger,
        include_informational: bool,
        primary_ocr_backend: str,
        secondary_ocr_backend: str,
    ) -> None:
        self._root = root
        self._ledger = ledger
        self._include_informational = include_informational
        self._primary_backend = primary_ocr_backend
        self._secondary_backend = secondary_ocr_backend
        self._findings: dict[tuple[int, str, str, str], _Finding] = {}
        self._digests: dict[Path, str | None] = {}
        self._dispositions: Counter[str] = Counter()

    # ---------------------------------------------------------------- helpers

    def _digest(self, path: Path) -> str | None:
        """Return one artifact's digest, or None when it cannot be hashed."""

        if path not in self._digests:
            try:
                self._digests[path] = sha256_file(path)
            except OSError:
                self._digests[path] = None
        return self._digests[path]

    def _relative(self, path: Path) -> str:
        return relative_artifact_path(path, self._root)

    def _evidence(self, path: Path, detail: str) -> ReviewEvidence:
        return ReviewEvidence(
            artifact=self._relative(path),
            detail=_one_line(detail),
            sha256=self._digest(path),
        )

    def _ledger_evidence(self, detail: str) -> ReviewEvidence:
        return self._evidence(self._root / LEDGER_ARTIFACT_NAME, detail)

    def _add(
        self,
        category: ReviewCategory,
        page_index: int,
        *,
        rationale: str,
        evidence: Sequence[ReviewEvidence],
        stage: BookStage | None = None,
        region_id: str | None = None,
        reading_order: int | None = None,
        disposition: str | None = None,
        severity: str | None = None,
    ) -> None:
        """Record one finding, folding repeats for one region and category.

        A region's findings fold across stages, so one region's translation and
        scorecard evidence for the same condition become one unit of work. A
        page-level finding stays separate per stage, because the stage names
        which producer must be revisited.
        """

        key = (
            page_index,
            region_id or "",
            category.value,
            "" if region_id is not None or stage is None else stage.value,
        )
        finding = self._findings.get(key)
        if finding is None:
            finding = _Finding(
                category=category,
                page_index=page_index,
                stage=stage,
                region_id=region_id,
                reading_order=reading_order,
            )
            self._findings[key] = finding
        text = _one_line(rationale)
        if text not in finding.rationales:
            finding.rationales.append(text)
        known = {(item.artifact, item.detail) for item in finding.evidence}
        for item in evidence:
            if (item.artifact, item.detail) not in known:
                finding.evidence.append(item)
                known.add((item.artifact, item.detail))
        if finding.reading_order is None and reading_order is not None:
            finding.reading_order = reading_order
        if finding.observed_disposition is None:
            finding.observed_disposition = disposition
        if finding.observed_severity is None:
            finding.observed_severity = severity

    def _has_finding(
        self, page_index: int, categories: frozenset[ReviewCategory]
    ) -> bool:
        return any(
            key[0] == page_index and finding.category in categories
            for key, finding in self._findings.items()
        )

    def _load(
        self,
        path: Path,
        reader: Callable[[Path], _Model],
        *,
        page_index: int,
        stage: BookStage,
        label: str,
        required: bool,
    ) -> _Model | None:
        """Load one artifact, turning absence or invalidity into a blocker."""

        if not path.is_file():
            if required:
                self._add(
                    ReviewCategory.MISSING_ARTIFACT,
                    page_index,
                    stage=stage,
                    rationale=(
                        f"{label} is missing although the {stage.value} stage is "
                        "settled"
                    ),
                    evidence=(
                        ReviewEvidence(
                            artifact=self._relative(path),
                            detail=f"{label} does not exist",
                        ),
                        self._ledger_evidence(
                            f"{stage.value} stage is settled for page {page_index}"
                        ),
                    ),
                )
            return None
        try:
            return reader(path)
        except (OSError, ValueError, ValidationError) as error:
            self._add(
                ReviewCategory.ARTIFACT_INTEGRITY,
                page_index,
                stage=stage,
                rationale=f"{label} is not valid: {error}",
                evidence=(self._evidence(path, f"{label} failed strict validation"),),
            )
            return None

    def _load_recorded(
        self,
        path: Path,
        expected_sha256: str,
        reader: Callable[[Path], _Model] | None,
        *,
        page_index: int,
        label: str,
        stage_path: Path,
    ) -> _Model | None:
        """Verify and optionally read one artifact named by stage evidence."""

        if not path.is_file():
            self._add(
                ReviewCategory.MISSING_ARTIFACT,
                page_index,
                stage=BookStage.VISION_CORRECT,
                rationale=f"{label} recorded by vision stage evidence is missing",
                evidence=(
                    ReviewEvidence(
                        artifact=self._relative(path),
                        detail=f"{label} does not exist",
                    ),
                    self._evidence(
                        stage_path,
                        f"vision stage recorded {self._relative(path)}",
                    ),
                ),
            )
            return None
        observed = self._digest(path)
        if observed is None:
            self._add(
                ReviewCategory.MISSING_ARTIFACT,
                page_index,
                stage=BookStage.VISION_CORRECT,
                rationale=f"{label} recorded by vision stage evidence cannot be read",
                evidence=(
                    ReviewEvidence(
                        artifact=self._relative(path),
                        detail=f"{label} cannot be hashed",
                    ),
                    self._evidence(stage_path, f"recorded {label} digest"),
                ),
            )
            return None
        if observed != expected_sha256:
            self._add(
                ReviewCategory.ARTIFACT_INTEGRITY,
                page_index,
                stage=BookStage.VISION_CORRECT,
                rationale=(
                    f"{label} digest changed since vision stage evidence recorded it: "
                    f"expected {expected_sha256}, observed {observed}"
                ),
                evidence=(
                    self._evidence(path, f"observed {label} digest"),
                    self._evidence(stage_path, f"recorded {label} digest"),
                ),
            )
        if reader is None:
            return None
        return self._load(
            path,
            reader,
            page_index=page_index,
            stage=BookStage.VISION_CORRECT,
            label=label,
            required=False,
        )

    def _vision_stage_artifacts(
        self,
        page_index: int,
        paths: BookPageArtifacts,
        loaded: _PageArtifacts,
        stage: BookVisionCorrectiveStageArtifact,
    ) -> None:
        """Load the exact semantic artifacts bound by vision stage evidence."""

        stage_path = paths.vision_corrective_stage_json
        if (
            stage.document_id != self._ledger.spec.document_id
            or stage.page_index != page_index
        ):
            self._add(
                ReviewCategory.ARTIFACT_IDENTITY,
                page_index,
                stage=BookStage.VISION_CORRECT,
                rationale=(
                    "vision corrective stage evidence belongs to another source page"
                ),
                evidence=(self._evidence(stage_path, "vision stage identity"),),
            )
            return

        report_path = self._root / stage.vision_report
        loaded.vision_corrective_report_path = report_path
        loaded.vision_corrective_report = self._load_recorded(
            report_path,
            stage.vision_report_sha256,
            read_vision_corrective_report,
            page_index=page_index,
            label="vision corrective report",
            stage_path=stage_path,
        )
        report = loaded.vision_corrective_report
        if report is not None:
            try:
                queue_relative = normalize_relative_path(report.queue_path)
            except ValueError as error:
                self._add(
                    ReviewCategory.ARTIFACT_INTEGRITY,
                    page_index,
                    stage=BookStage.VISION_CORRECT,
                    rationale=f"vision corrective queue path is not valid: {error}",
                    evidence=(
                        self._evidence(
                            report_path, "vision corrective report queue path"
                        ),
                    ),
                )
            else:
                queue_path = report_path.parent / queue_relative
                loaded.vision_corrective_queue_path = queue_path
                loaded.vision_corrective_queue = self._load_recorded(
                    queue_path,
                    report.queue_sha256,
                    read_vision_corrective_queue,
                    page_index=page_index,
                    label="vision corrective queue",
                    stage_path=stage_path,
                )

        semantic_review_path = self._root / stage.semantic_review
        self._load_recorded(
            semantic_review_path,
            stage.semantic_review_sha256,
            None,
            page_index=page_index,
            label="semantic review",
            stage_path=stage_path,
        )

        loaded.reviewed_path = self._root / stage.reviewed_translation
        loaded.revision_path = self._root / stage.revision
        loaded.scorecard_path = self._root / stage.scorecard
        loaded.vision_informed = (
            loaded.reviewed_path != paths.reviewed_translation_json
            or loaded.revision_path != paths.revision_json
            or loaded.scorecard_path != paths.scorecard_json
        )
        loaded.reviewed = self._load_recorded(
            loaded.reviewed_path,
            stage.reviewed_translation_sha256,
            _read_translation_artifact,
            page_index=page_index,
            label="reviewed translation",
            stage_path=stage_path,
        )
        loaded.revision = self._load_recorded(
            loaded.revision_path,
            stage.revision_sha256,
            _read_translation_revisions,
            page_index=page_index,
            label="revision file",
            stage_path=stage_path,
        )
        loaded.scorecard = self._load_recorded(
            loaded.scorecard_path,
            stage.scorecard_sha256,
            read_translation_scorecard,
            page_index=page_index,
            label="semantic scorecard",
            stage_path=stage_path,
        )

    def _upstream_review_artifacts(
        self,
        page_index: int,
        paths: BookPageArtifacts,
        loaded: _PageArtifacts,
    ) -> None:
        loaded.reviewed_path = paths.reviewed_translation_json
        loaded.revision_path = paths.revision_json
        loaded.scorecard_path = paths.scorecard_json
        loaded.reviewed = self._load(
            paths.reviewed_translation_json,
            _read_translation_artifact,
            page_index=page_index,
            stage=BookStage.REVISE,
            label="reviewed translation",
            required=True,
        )
        loaded.revision = self._load(
            paths.revision_json,
            _read_translation_revisions,
            page_index=page_index,
            stage=BookStage.REVISE,
            label="revision file",
            required=True,
        )
        loaded.scorecard = self._load(
            paths.scorecard_json,
            read_translation_scorecard,
            page_index=page_index,
            stage=BookStage.REVISE,
            label="semantic scorecard",
            required=True,
        )

    # ------------------------------------------------------------------ build

    def build(self, *, clock: Clock) -> ReviewQueue:
        spec = self._ledger.spec
        pages = {page.page_index: page for page in self._ledger.pages}
        reviewed_pages = tuple(sorted(pages))
        for page_index in reviewed_pages:
            self._page(pages[page_index])
        built = [
            finding.item()
            for finding in self._findings.values()
            if self._include_informational
            or _CATEGORY_RULES[finding.category][0] is not ReviewPriority.P3
        ]
        retained, suppressed, decisions = self._decisions(built, spec.document_id)
        items = tuple(sorted(retained, key=lambda item: item.sort_key))
        counts = ReviewQueueCounts(
            by_priority={
                priority: sum(1 for item in items if item.priority is priority)
                for priority in ReviewPriority
            },
            by_category=dict(Counter(item.category for item in items)),
            by_region_disposition={
                disposition: self._dispositions.get(disposition, 0)
                for disposition in (
                    "accepted",
                    "revised",
                    "needs_review",
                    "false_positive",
                )
            },
            suppressed_by_decision=suppressed,
        )
        report_path = self._root / REPORT_ARTIFACT_NAME
        report_digest = self._digest(report_path) if report_path.is_file() else None
        return ReviewQueue(
            document_id=spec.document_id,
            generated_at=aware_timestamp(clock()),
            status=queue_status(items),
            include_informational=self._include_informational,
            page_count=spec.page_count,
            reviewed_pages=reviewed_pages,
            ledger=ReviewQueueSource(
                artifact=self._relative(self._root / LEDGER_ARTIFACT_NAME),
                sha256=_require_digest(
                    self._digest(self._root / LEDGER_ARTIFACT_NAME),
                    self._root / LEDGER_ARTIFACT_NAME,
                ),
            ),
            report=(
                None
                if report_digest is None
                else ReviewQueueSource(
                    artifact=self._relative(report_path), sha256=report_digest
                )
            ),
            decisions=decisions,
            counts=counts,
            items=items,
        )

    def _decisions(
        self, items: Sequence[ReviewQueueItem], document_id: str
    ) -> tuple[Sequence[ReviewQueueItem], int, ReviewQueueSource | None]:
        """Close exactly the findings the persisted decision artifact may close.

        Imported lazily: a decision names the queue findings it closes, so the
        decision schema depends on this module and cannot be imported while this
        module is still initializing.
        """

        from .review_decisions import (
            REVIEW_DECISIONS_ARTIFACT_NAME,
            ReviewDecisionError,
            apply_review_decisions,
            read_review_decisions,
        )

        path = self._root / BOOK_DIRECTORY_NAME / REVIEW_DECISIONS_ARTIFACT_NAME
        if not path.is_file():
            return items, 0, None
        digest = self._digest(path)
        if digest is None:
            raise ReviewQueueError(f"review decisions cannot be hashed: {path}")
        try:
            applied = apply_review_decisions(
                items, read_review_decisions(path), document_id=document_id
            )
        except (OSError, ValueError, ValidationError, ReviewDecisionError) as error:
            raise ReviewQueueError(
                f"review decisions cannot be applied: {path}: {error}"
            ) from error
        return (
            applied.items,
            len(applied.suppressed),
            ReviewQueueSource(artifact=self._relative(path), sha256=digest),
        )

    # ------------------------------------------------------------------- page

    def _page(self, page: PageLedger) -> None:
        page_index = page.page_index
        settled = self._stages(page)
        paths = book_page_artifacts(
            self._root, page_index, ocr_backend=self._primary_backend
        )
        loaded = _PageArtifacts()

        if BookStage.RENDER in settled and paths.source_image() is None:
            self._add(
                ReviewCategory.MISSING_ARTIFACT,
                page_index,
                stage=BookStage.RENDER,
                rationale=(
                    "no canonical rendered page image exists although the render "
                    "stage is settled"
                ),
                evidence=(
                    ReviewEvidence(
                        artifact=self._relative(paths.page_dir / "source-300dpi.png"),
                        detail="canonical rendered page image does not exist",
                    ),
                    self._ledger_evidence(
                        f"render stage is settled for page {page_index}"
                    ),
                ),
            )
        if BookStage.OCR in settled:
            loaded.ocr = self._load(
                paths.ocr_json,
                read_ocr_page,
                page_index=page_index,
                stage=BookStage.OCR,
                label="normalized OCR",
                required=True,
            )
            if loaded.ocr is not None:
                self._ocr_identity(page_index, paths, loaded.ocr)
        if BookStage.TRANSLATE in settled:
            loaded.draft = self._load(
                paths.translation_json,
                _read_translation_artifact,
                page_index=page_index,
                stage=BookStage.TRANSLATE,
                label="draft translation",
                required=True,
            )
        if BookStage.REVISE in settled and BookStage.VISION_CORRECT not in settled:
            self._upstream_review_artifacts(page_index, paths, loaded)
        if BookStage.VISION_CORRECT in settled:
            vision_stage = next(
                entry
                for entry in page.stages
                if entry.stage is BookStage.VISION_CORRECT
            )
            stage = self._load(
                paths.vision_corrective_stage_json,
                _read_book_vision_corrective_stage,
                page_index=page_index,
                stage=BookStage.VISION_CORRECT,
                label="vision corrective stage evidence",
                required=vision_stage.state is StageState.COMPLETE,
            )
            if stage is not None:
                self._vision_stage_artifacts(page_index, paths, loaded, stage)
            elif BookStage.REVISE in settled:
                self._upstream_review_artifacts(page_index, paths, loaded)

        self._translation_identity(page_index, paths, loaded)
        self._translation_regions(page_index, paths, loaded)
        self._scorecard(page_index, paths, loaded)
        self._vision_corrective(page_index, paths, loaded)
        self._revisions(page_index, paths, loaded)
        if BookStage.PROOF in settled:
            proof_stage = next(
                entry for entry in page.stages if entry.stage is BookStage.PROOF
            )
            self._proof(
                page_index,
                paths,
                loaded,
                required=proof_stage.state is StageState.COMPLETE,
            )
        self._disagreements(page_index, paths, loaded)

    def _stages(self, page: PageLedger) -> frozenset[BookStage]:
        """Report root stage blockers without repeating downstream fallout."""

        settled: set[BookStage] = set()
        upstream_blocked = False
        vision_completed = any(
            entry.stage is BookStage.VISION_CORRECT
            and entry.state is StageState.COMPLETE
            for entry in page.stages
        )
        for entry in page.stages:
            page_index = page.page_index
            if entry.state in (StageState.PENDING, StageState.RUNNING):
                if upstream_blocked:
                    continue
                self._add(
                    ReviewCategory.STAGE_INCOMPLETE,
                    page_index,
                    stage=entry.stage,
                    rationale=(
                        f"{entry.stage.value} stage is {entry.state.value} after "
                        f"{entry.attempts} attempt(s)"
                    ),
                    evidence=(
                        self._ledger_evidence(
                            f"page {page_index} {entry.stage.value} is "
                            f"{entry.state.value}"
                        ),
                    ),
                )
                upstream_blocked = True
                continue
            if entry.state is StageState.FAILED:
                self._add(
                    ReviewCategory.STAGE_FAILED,
                    page_index,
                    stage=entry.stage,
                    rationale=f"{entry.stage.value} stage failed: {entry.detail}",
                    evidence=(
                        self._ledger_evidence(
                            f"page {page_index} {entry.stage.value} exhausted "
                            f"{entry.attempts} attempt(s)"
                        ),
                    ),
                )
                upstream_blocked = True
                continue
            settled.add(entry.stage)
            artifact, digest = entry.verified_output
            output_path = self._root / artifact
            observed = self._digest(output_path)
            if observed is None:
                self._add(
                    ReviewCategory.MISSING_ARTIFACT,
                    page_index,
                    stage=entry.stage,
                    rationale=(
                        f"{entry.stage.value} output recorded in the ledger is absent"
                    ),
                    evidence=(
                        ReviewEvidence(
                            artifact=normalize_relative_path(artifact),
                            detail="recorded stage output does not exist",
                        ),
                        self._ledger_evidence(
                            f"page {page_index} {entry.stage.value} recorded {artifact}"
                        ),
                    ),
                )
                upstream_blocked = True
            elif observed != digest:
                self._add(
                    ReviewCategory.ARTIFACT_INTEGRITY,
                    page_index,
                    stage=entry.stage,
                    rationale=(
                        f"{entry.stage.value} output digest changed since the ledger "
                        f"recorded it: expected {digest}, observed {observed}"
                    ),
                    evidence=(
                        self._evidence(output_path, "observed stage output digest"),
                        self._ledger_evidence(
                            f"page {page_index} {entry.stage.value} recorded {digest}"
                        ),
                    ),
                )
                upstream_blocked = True
            review_blocked = entry.state is StageState.NEEDS_REVIEW and not (
                entry.stage is BookStage.REVISE and vision_completed
            )
            if review_blocked:
                self._add(
                    ReviewCategory.STAGE_REVIEW,
                    page_index,
                    stage=entry.stage,
                    rationale=f"{entry.stage.value} stage needs review: {entry.detail}",
                    evidence=(
                        self._evidence(output_path, "reviewed stage output"),
                        self._ledger_evidence(
                            f"page {page_index} {entry.stage.value} state is "
                            "needs_review"
                        ),
                    ),
                )
                upstream_blocked = True
        return frozenset(settled)

    # -------------------------------------------------------------- identity

    def _ocr_identity(
        self, page_index: int, paths: BookPageArtifacts, ocr: OCRPage
    ) -> None:
        evidence = (self._evidence(paths.ocr_json, "normalized OCR identity"),)
        expected = self._ledger.spec.document_id
        if ocr.document_id != expected:
            self._add(
                ReviewCategory.ARTIFACT_IDENTITY,
                page_index,
                stage=BookStage.OCR,
                rationale=(
                    f"normalized OCR document_id {ocr.document_id} does not match the "
                    f"run document {expected}"
                ),
                evidence=evidence,
            )
        if ocr.page_index != page_index:
            self._add(
                ReviewCategory.ARTIFACT_IDENTITY,
                page_index,
                stage=BookStage.OCR,
                rationale=(
                    f"normalized OCR records page {ocr.page_index} at the canonical "
                    f"path for page {page_index}"
                ),
                evidence=evidence,
            )
        image = paths.source_image()
        if image is None:
            return
        digest = self._digest(image)
        if digest is not None and digest != ocr.source_image_sha256:
            self._add(
                ReviewCategory.ARTIFACT_IDENTITY,
                page_index,
                stage=BookStage.OCR,
                rationale=(
                    "normalized OCR source_image_sha256 does not match the rendered "
                    f"page image: expected {digest}, recorded {ocr.source_image_sha256}"
                ),
                evidence=(*evidence, self._evidence(image, "rendered page image")),
            )

    def _translation_identity(
        self, page_index: int, paths: BookPageArtifacts, loaded: _PageArtifacts
    ) -> None:
        expected = self._ledger.spec.document_id
        draft = loaded.draft
        if draft is not None:
            evidence = (self._evidence(paths.translation_json, "draft translation"),)
            self._artifact_identity(
                page_index,
                BookStage.TRANSLATE,
                "draft translation",
                draft,
                expected_document_id=expected,
                evidence=evidence,
            )
            if loaded.ocr is not None:
                if draft.source_image_sha256 != loaded.ocr.source_image_sha256:
                    self._add(
                        ReviewCategory.ARTIFACT_IDENTITY,
                        page_index,
                        stage=BookStage.TRANSLATE,
                        rationale=(
                            "draft translation source_image_sha256 does not match the "
                            "normalized OCR page"
                        ),
                        evidence=(
                            *evidence,
                            self._evidence(paths.ocr_json, "normalized OCR"),
                        ),
                    )
                unknown = sorted(
                    set(draft.source_region_ids)
                    - {region.region_id for region in loaded.ocr.regions}
                )
                if unknown:
                    self._add(
                        ReviewCategory.REGION_COVERAGE,
                        page_index,
                        stage=BookStage.TRANSLATE,
                        rationale=(
                            "draft translation references regions absent from the "
                            f"normalized OCR page: {unknown}"
                        ),
                        evidence=(
                            *evidence,
                            self._evidence(paths.ocr_json, "normalized OCR"),
                        ),
                    )
        reviewed = loaded.reviewed
        if reviewed is not None:
            reviewed_path = loaded.reviewed_path or paths.reviewed_translation_json
            evidence = (self._evidence(reviewed_path, "reviewed translation"),)
            self._artifact_identity(
                page_index,
                BookStage.REVISE,
                "reviewed translation",
                reviewed,
                expected_document_id=expected,
                evidence=evidence,
            )
            if draft is not None:
                if reviewed.request_sha256 != draft.request_sha256:
                    self._add(
                        ReviewCategory.ARTIFACT_IDENTITY,
                        page_index,
                        stage=BookStage.REVISE,
                        rationale=(
                            "reviewed translation request_sha256 does not match the "
                            "draft translation it revises"
                        ),
                        evidence=(
                            *evidence,
                            self._evidence(paths.translation_json, "draft translation"),
                        ),
                    )
                if reviewed.source_region_ids != draft.source_region_ids:
                    self._add(
                        ReviewCategory.REGION_COVERAGE,
                        page_index,
                        stage=BookStage.REVISE,
                        rationale=(
                            "reviewed translation does not cover the draft regions "
                            "exactly once"
                        ),
                        evidence=(
                            *evidence,
                            self._evidence(paths.translation_json, "draft translation"),
                        ),
                    )
        revision = loaded.revision
        if revision is not None and draft is not None:
            revision_path = loaded.revision_path or paths.revision_json
            evidence = (
                self._evidence(revision_path, "revision file"),
                self._evidence(paths.translation_json, "draft translation"),
            )
            if revision.source_request_sha256 != draft.request_sha256:
                self._add(
                    ReviewCategory.ARTIFACT_IDENTITY,
                    page_index,
                    stage=BookStage.REVISE,
                    rationale=(
                        "revision source_request_sha256 does not match the draft "
                        "translation it reviews"
                    ),
                    evidence=evidence,
                )
            reviewed_ids = set(revision.accepted_region_ids) | {
                entry.region_id for entry in revision.revisions
            }
            requested = set(draft.source_region_ids)
            missing = sorted(requested - reviewed_ids)
            extra = sorted(reviewed_ids - requested)
            if missing or extra:
                self._add(
                    ReviewCategory.REGION_COVERAGE,
                    page_index,
                    stage=BookStage.REVISE,
                    rationale=(
                        "revision file does not review every draft region exactly "
                        f"once: missing={missing}, extra={extra}"
                    ),
                    evidence=evidence,
                )

    def _artifact_identity(
        self,
        page_index: int,
        stage: BookStage,
        label: str,
        artifact: TranslationArtifact,
        *,
        expected_document_id: str,
        evidence: Sequence[ReviewEvidence],
    ) -> None:
        if artifact.document_id != expected_document_id:
            self._add(
                ReviewCategory.ARTIFACT_IDENTITY,
                page_index,
                stage=stage,
                rationale=(
                    f"{label} document_id {artifact.document_id} does not match the "
                    f"run document {expected_document_id}"
                ),
                evidence=evidence,
            )
        if artifact.page_index != page_index:
            self._add(
                ReviewCategory.ARTIFACT_IDENTITY,
                page_index,
                stage=stage,
                rationale=(
                    f"{label} records page {artifact.page_index} at the canonical "
                    f"path for page {page_index}"
                ),
                evidence=evidence,
            )

    # ----------------------------------------------------------- translation

    def _translation_regions(
        self, page_index: int, paths: BookPageArtifacts, loaded: _PageArtifacts
    ) -> None:
        artifact = loaded.effective
        if artifact is None:
            return
        path = (
            loaded.reviewed_path
            if loaded.reviewed is not None and loaded.reviewed_path is not None
            else paths.translation_json
        )
        label = (
            "reviewed translation"
            if loaded.reviewed is not None
            else ("draft translation")
        )
        stage = (
            BookStage.VISION_CORRECT
            if loaded.vision_informed
            else (
                BookStage.REVISE if loaded.reviewed is not None else BookStage.TRANSLATE
            )
        )
        orders = _reading_orders(loaded.ocr)
        for result in artifact.result.results:
            region_id = result.region_id
            reading_order = orders.get(region_id)
            evidence = (self._evidence(path, f"{label} region {region_id}"),)
            if result.needs_review:
                self._add(
                    ReviewCategory.TRANSLATION_REVIEW,
                    page_index,
                    stage=stage,
                    region_id=region_id,
                    reading_order=reading_order,
                    rationale=f"translation needs review: {result.review_reason}",
                    evidence=evidence,
                    disposition=(
                        result.review.status if result.review is not None else None
                    ),
                )
            if result.confidence == "low":
                self._add(
                    ReviewCategory.TRANSLATION_CONFIDENCE,
                    page_index,
                    stage=stage,
                    region_id=region_id,
                    reading_order=reading_order,
                    rationale="translation confidence is low",
                    evidence=evidence,
                )
            blocking = [
                ambiguity.description
                for ambiguity in result.ambiguities
                if ambiguity.blocking
            ]
            if blocking:
                self._add(
                    ReviewCategory.TRANSLATION_AMBIGUITY,
                    page_index,
                    stage=stage,
                    region_id=region_id,
                    reading_order=reading_order,
                    rationale="blocking ambiguity: " + "; ".join(blocking),
                    evidence=evidence,
                )

    def _scorecard(
        self, page_index: int, paths: BookPageArtifacts, loaded: _PageArtifacts
    ) -> None:
        scorecard = loaded.scorecard
        if scorecard is None:
            return
        evidence_path = loaded.scorecard_path or paths.scorecard_json
        artifact = loaded.effective
        results: Mapping[str, TranslationResult] = (
            {}
            if artifact is None
            else {result.region_id: result for result in artifact.result.results}
        )
        translation_path = (
            loaded.reviewed_path
            if loaded.reviewed is not None and loaded.reviewed_path is not None
            else paths.translation_json
        )
        if scorecard.page_index != page_index:
            self._add(
                ReviewCategory.ARTIFACT_IDENTITY,
                page_index,
                stage=BookStage.REVISE,
                rationale=(
                    f"semantic scorecard records page {scorecard.page_index} at the "
                    f"canonical path for page {page_index}"
                ),
                evidence=(self._evidence(evidence_path, "semantic scorecard"),),
            )
        if scorecard.document_id != self._ledger.spec.document_id:
            self._add(
                ReviewCategory.ARTIFACT_IDENTITY,
                page_index,
                stage=BookStage.REVISE,
                rationale=(
                    f"semantic scorecard document_id {scorecard.document_id} does not "
                    f"match the run document {self._ledger.spec.document_id}"
                ),
                evidence=(self._evidence(evidence_path, "semantic scorecard"),),
            )
        orders = _reading_orders(loaded.ocr)
        for score in scorecard.regions:
            region_id = score.region_id
            reading_order = orders.get(region_id)
            evidence = (self._evidence(evidence_path, f"scorecard region {region_id}"),)
            self._dispositions[score.disposition] += 1
            if score.critical_errors:
                self._add(
                    ReviewCategory.CRITICAL_SEMANTIC_ERROR,
                    page_index,
                    stage=BookStage.REVISE,
                    region_id=region_id,
                    reading_order=reading_order,
                    rationale="critical semantic errors: "
                    + "; ".join(
                        f"{error.category}: {error.description}"
                        for error in score.critical_errors
                    ),
                    evidence=evidence,
                    disposition=score.disposition,
                )
            failed = [
                name
                for name, criterion in _criteria(score)
                if criterion.status == "fail"
            ]
            blocking_failed = [
                name
                for name in failed
                if name
                not in {
                    "terminology_consistency",
                    "natural_concise_english",
                    "safe_region_length",
                }
            ]
            if blocking_failed:
                self._add(
                    ReviewCategory.FAILED_CRITERION,
                    page_index,
                    stage=BookStage.REVISE,
                    region_id=region_id,
                    reading_order=reading_order,
                    rationale=(
                        "failed scorecard criteria: " + ", ".join(blocking_failed)
                    ),
                    evidence=evidence,
                    disposition=score.disposition,
                )
            for criterion, category in (
                ("terminology_consistency", ReviewCategory.TERMINOLOGY),
                ("natural_concise_english", ReviewCategory.REVISION_NOTE),
                ("safe_region_length", ReviewCategory.LAYOUT),
            ):
                if criterion in failed:
                    self._add(
                        category,
                        page_index,
                        stage=BookStage.REVISE,
                        region_id=region_id,
                        reading_order=reading_order,
                        rationale=f"failed scorecard criterion: {criterion}",
                        evidence=evidence,
                        disposition=score.disposition,
                    )
            if score.disposition == "needs_review":
                self._add(
                    ReviewCategory.TRANSLATION_REVIEW,
                    page_index,
                    stage=BookStage.REVISE,
                    region_id=region_id,
                    reading_order=reading_order,
                    rationale="scorecard disposition is needs_review",
                    evidence=evidence,
                    disposition=score.disposition,
                )
            elif score.disposition in _RESOLVED_DISPOSITIONS:
                self._preserved_tokens(
                    page_index,
                    region_id,
                    reading_order,
                    score.disposition,
                    results.get(region_id),
                    evidence=(
                        *evidence,
                        self._evidence(
                            translation_path, f"reviewed English for {region_id}"
                        ),
                    ),
                )
                self._add(
                    ReviewCategory.AUDIT_TRAIL,
                    page_index,
                    stage=BookStage.REVISE,
                    region_id=region_id,
                    reading_order=reading_order,
                    rationale=f"scorecard disposition is {score.disposition}",
                    evidence=evidence,
                    disposition=score.disposition,
                )
            if region_id not in results and artifact is not None:
                self._add(
                    ReviewCategory.REGION_COVERAGE,
                    page_index,
                    stage=BookStage.REVISE,
                    region_id=region_id,
                    reading_order=reading_order,
                    rationale=(
                        "scorecard scores a region the translation artifact does not "
                        "contain"
                    ),
                    evidence=(
                        *evidence,
                        self._evidence(translation_path, "translation regions"),
                    ),
                )
        if artifact is None:
            return
        try:
            audit_translation_scorecard(artifact, scorecard)
        except (KeyError, ValueError) as error:
            if not self._has_finding(page_index, _AUDIT_BACKSTOP_CATEGORIES):
                self._add(
                    ReviewCategory.DISPOSITION_CONFLICT,
                    page_index,
                    stage=BookStage.REVISE,
                    rationale=f"scorecard audit rejected the page: {error}",
                    evidence=(
                        self._evidence(evidence_path, "semantic scorecard"),
                        self._evidence(translation_path, "audited translation"),
                    ),
                )

    def _vision_corrective(
        self, page_index: int, paths: BookPageArtifacts, loaded: _PageArtifacts
    ) -> None:
        queue = loaded.vision_corrective_queue
        report = loaded.vision_corrective_report
        if queue is None or report is None:
            return
        queue_path = (
            loaded.vision_corrective_queue_path or paths.vision_corrective_queue_json
        )
        report_path = (
            loaded.vision_corrective_report_path or paths.vision_corrective_report_json
        )
        evidence = (
            self._evidence(
                queue_path,
                "eligible crop-vision corrective queue",
            ),
            self._evidence(
                report_path,
                "strict crop-vision findings and provenance",
            ),
        )
        identity_problems: list[str] = []
        if queue.document_id != self._ledger.spec.document_id:
            identity_problems.append("document_id")
        if queue.page_index != page_index:
            identity_problems.append("page_index")
        if loaded.ocr is not None and (
            queue.source_image_sha256 != loaded.ocr.source_image_sha256
        ):
            identity_problems.append("source_image_sha256")
        if report.request_sha256 != queue.request_sha256:
            identity_problems.append("request_sha256")
        queue_digest = self._digest(queue_path)
        if report.queue_sha256 != queue_digest:
            identity_problems.append("queue_sha256")
        if identity_problems:
            self._add(
                ReviewCategory.ARTIFACT_IDENTITY,
                page_index,
                stage=BookStage.VISION_CORRECT,
                rationale=(
                    "vision corrective evidence identity mismatch: "
                    + ", ".join(identity_problems)
                ),
                evidence=evidence,
            )
            return
        if report.requested_region_ids != queue.requested_region_ids:
            self._add(
                ReviewCategory.REGION_COVERAGE,
                page_index,
                stage=BookStage.VISION_CORRECT,
                rationale=("vision corrective report does not exactly cover its queue"),
                evidence=evidence,
            )
            return
        scores = (
            {}
            if loaded.scorecard is None
            else {
                score.region_id: score.disposition for score in loaded.scorecard.regions
            }
        )
        orders = _reading_orders(loaded.ocr)
        for decision in report.decisions:
            final_disposition = scores.get(decision.region_id)
            item_evidence = evidence
            if loaded.scorecard is not None:
                item_evidence = (
                    *evidence,
                    self._evidence(
                        loaded.scorecard_path or paths.scorecard_json,
                        f"vision-informed semantic disposition for {decision.region_id}",
                    ),
                )
            self._add(
                ReviewCategory.VISION_CORRECTIVE_EVIDENCE,
                page_index,
                stage=BookStage.VISION_CORRECT,
                region_id=decision.region_id,
                reading_order=orders.get(decision.region_id),
                rationale=(
                    f"vision disposition {decision.disposition}; semantic "
                    f"disposition {final_disposition or 'unavailable'}"
                ),
                evidence=item_evidence,
                disposition=final_disposition,
            )

    def _preserved_tokens(
        self,
        page_index: int,
        region_id: str,
        reading_order: int | None,
        disposition: str,
        result: TranslationResult | None,
        *,
        evidence: Sequence[ReviewEvidence],
    ) -> None:
        if result is None:
            return
        if result.english is None:
            self._add(
                ReviewCategory.DISPOSITION_CONFLICT,
                page_index,
                stage=BookStage.REVISE,
                region_id=region_id,
                reading_order=reading_order,
                rationale=(
                    f"scorecard disposition is {disposition} but the region carries "
                    "no English"
                ),
                evidence=evidence,
                disposition=disposition,
            )
            return
        absent = [
            token for token in result.preserve_tokens if token not in result.english
        ]
        if absent:
            self._add(
                ReviewCategory.PRESERVED_TOKEN,
                page_index,
                stage=BookStage.REVISE,
                region_id=region_id,
                reading_order=reading_order,
                rationale=f"reviewed English omits preserved tokens: {absent}",
                evidence=evidence,
                disposition=disposition,
            )

    def _revisions(
        self, page_index: int, paths: BookPageArtifacts, loaded: _PageArtifacts
    ) -> None:
        revision = loaded.revision
        if revision is None:
            return
        orders = _reading_orders(loaded.ocr)
        for entry in revision.revisions:
            if entry.disposition != "revised":
                continue
            category = _revision_category(entry.category)
            self._add(
                category,
                page_index,
                stage=BookStage.REVISE,
                region_id=entry.region_id,
                reading_order=orders.get(entry.region_id),
                rationale=(
                    f"applied {entry.severity} {entry.category} revision: "
                    f"{entry.rationale}"
                ),
                evidence=(
                    self._evidence(
                        loaded.revision_path or paths.revision_json,
                        f"revision entry {entry.region_id}",
                    ),
                ),
                disposition=entry.disposition,
                severity=entry.severity,
            )

    # ------------------------------------------------------------------ proof

    def _proof(
        self,
        page_index: int,
        paths: BookPageArtifacts,
        loaded: _PageArtifacts,
        *,
        required: bool,
    ) -> None:
        proof = self._load(
            paths.proof_artifact_json,
            _read_page_proof,
            page_index=page_index,
            stage=BookStage.PROOF,
            label="page proof evidence",
            required=required,
        )
        if proof is None:
            return
        evidence = (self._evidence(paths.proof_artifact_json, "page proof evidence"),)
        if proof.page_index != page_index:
            self._add(
                ReviewCategory.ARTIFACT_IDENTITY,
                page_index,
                stage=BookStage.PROOF,
                rationale=(
                    f"page proof records page {proof.page_index} at the canonical "
                    f"path for page {page_index}"
                ),
                evidence=evidence,
            )
        if proof.document_id != self._ledger.spec.document_id:
            self._add(
                ReviewCategory.ARTIFACT_IDENTITY,
                page_index,
                stage=BookStage.PROOF,
                rationale=(
                    f"page proof document_id {proof.document_id} does not match the "
                    f"run document {self._ledger.spec.document_id}"
                ),
                evidence=evidence,
            )
        image = paths.source_image()
        if image is not None:
            digest = self._digest(image)
            if digest is not None and digest != proof.source_image_sha256:
                self._add(
                    ReviewCategory.ARTIFACT_IDENTITY,
                    page_index,
                    stage=BookStage.PROOF,
                    rationale=(
                        "page proof source_image_sha256 does not match the rendered "
                        f"page image: expected {digest}, recorded "
                        f"{proof.source_image_sha256}"
                    ),
                    evidence=(*evidence, self._evidence(image, "rendered page image")),
                )
        orders = _reading_orders(loaded.ocr)
        for check in proof.audit.checks:
            if check.status is AuditStatus.PASS:
                continue
            if not check.blocking:
                category = ReviewCategory.PROOF_WARNING
            elif check.name in _RESIDUE_CHECKS:
                category = ReviewCategory.JAPANESE_RESIDUE
            else:
                category = ReviewCategory.PROOF_AUDIT
            self._add(
                category,
                page_index,
                stage=BookStage.PROOF,
                rationale=(
                    f"proof check {check.name} is {check.status.value}: {check.message}"
                ),
                evidence=evidence,
            )
        if proof.audit.status is not AuditStatus.PASS and not any(
            check.status is not AuditStatus.PASS for check in proof.audit.checks
        ):
            self._add(
                ReviewCategory.PROOF_AUDIT,
                page_index,
                stage=BookStage.PROOF,
                rationale=f"proof audit status is {proof.audit.status.value}",
                evidence=evidence,
            )
        for disposition in proof.dispositions:
            if disposition.region_id in orders or loaded.ocr is None:
                continue
            self._add(
                ReviewCategory.REGION_COVERAGE,
                page_index,
                stage=BookStage.PROOF,
                region_id=disposition.region_id,
                rationale=(
                    "page proof records a region absent from the normalized OCR page"
                ),
                evidence=(
                    *evidence,
                    self._evidence(paths.ocr_json, "normalized OCR"),
                ),
            )

    # ------------------------------------------------------------------- OCR

    def _disagreements(
        self, page_index: int, paths: BookPageArtifacts, loaded: _PageArtifacts
    ) -> None:
        """Add secondary-backend OCR disagreements when that OCR exists.

        A second backend is optional evidence, so its absence is never a
        blocker; a second backend that exists but cannot be validated is.
        """

        if loaded.ocr is None or self._secondary_backend == self._primary_backend:
            return
        secondary_paths = book_page_artifacts(
            self._root, page_index, ocr_backend=self._secondary_backend
        )
        secondary_path = secondary_paths.ocr_json
        if not secondary_path.is_file():
            return
        secondary = self._load(
            secondary_path,
            read_ocr_page,
            page_index=page_index,
            stage=BookStage.OCR,
            label=f"secondary {self._secondary_backend} OCR",
            required=False,
        )
        if secondary is None:
            return
        evidence = (
            self._evidence(paths.ocr_json, f"primary {self._primary_backend} OCR"),
            self._evidence(secondary_path, f"secondary {self._secondary_backend} OCR"),
        )
        if (
            secondary.document_id != loaded.ocr.document_id
            or secondary.page_index != page_index
            or secondary.source_image_sha256 != loaded.ocr.source_image_sha256
        ):
            self._add(
                ReviewCategory.ARTIFACT_IDENTITY,
                page_index,
                stage=BookStage.OCR,
                rationale=(
                    f"secondary {self._secondary_backend} OCR does not describe the "
                    "same page image as the primary backend"
                ),
                evidence=evidence,
            )
            return
        try:
            disagreements = find_disagreements(
                {
                    self._primary_backend: (loaded.ocr,),
                    self._secondary_backend: (secondary,),
                },
                document_id=loaded.ocr.document_id,
            )
        except (ValidationError, ValueError) as error:
            self._add(
                ReviewCategory.ARTIFACT_INTEGRITY,
                page_index,
                stage=BookStage.OCR,
                rationale=f"OCR backends cannot be compared: {error}",
                evidence=evidence,
            )
            return
        orders = _reading_orders(loaded.ocr)
        for entry in disagreements.disagreements:
            region_id = entry.region.region_id
            if entry.kind == "backend_only":
                rationale = (
                    f"{entry.backend} detected region {region_id} with no "
                    f"{entry.other_backend} counterpart"
                )
            else:
                rationale = (
                    f"{entry.backend} and {entry.other_backend} read region "
                    f"{region_id} differently at IoU {entry.iou:.3f}"
                )
            self._add(
                ReviewCategory.OCR_DISAGREEMENT,
                page_index,
                stage=BookStage.OCR,
                region_id=region_id,
                reading_order=(
                    orders.get(region_id)
                    if entry.backend == self._primary_backend
                    else None
                ),
                rationale=rationale,
                evidence=evidence,
            )


def _criteria(
    score: RegionTranslationScore,
) -> tuple[tuple[str, TranslationCriterion], ...]:
    """Return one region score's eight named criteria in a fixed order."""

    return (
        ("source_meaning_preserved", score.source_meaning_preserved),
        ("fold_type_and_direction", score.fold_type_and_direction),
        ("reference_point_or_edge", score.reference_point_or_edge),
        ("layer_repetition_and_symmetry", score.layer_repetition_and_symmetry),
        (
            "measurements_and_labels_preserved",
            score.measurements_and_labels_preserved,
        ),
        ("terminology_consistency", score.terminology_consistency),
        ("natural_concise_english", score.natural_concise_english),
        ("safe_region_length", score.safe_region_length),
    )


def _revision_category(category: str) -> ReviewCategory:
    """Map one persisted revision category onto its fixed queue category."""

    normalized = category.strip().lower()
    if normalized in _TERMINOLOGY_CATEGORIES:
        return ReviewCategory.TERMINOLOGY
    if normalized in _LAYOUT_CATEGORIES:
        return ReviewCategory.LAYOUT
    return ReviewCategory.REVISION_NOTE


def _reading_orders(ocr: OCRPage | None) -> Mapping[str, int]:
    if ocr is None:
        return {}
    return {region.region_id: region.reading_order for region in ocr.regions}


def _one_line(value: object) -> str:
    """Collapse one persisted message into a bounded single-line detail."""

    text = " ".join(str(value).split())
    if not text:
        return "no detail was persisted"
    if len(text) > _MAX_DETAIL_CHARS:
        return text[: _MAX_DETAIL_CHARS - 1] + "\u2026"
    return text


def _require_digest(digest: str | None, path: Path) -> str:
    if digest is None:
        raise ReviewQueueError(f"artifact cannot be hashed: {path}")
    return digest


def _read_bounded(path: Path) -> bytes:
    with path.open("rb") as stream:
        payload = stream.read(_MAX_ARTIFACT_BYTES + 1)
    if len(payload) > _MAX_ARTIFACT_BYTES:
        raise ValueError(
            f"artifact exceeds {_MAX_ARTIFACT_BYTES} byte input limit: {path}"
        )
    return payload


def _read_book_vision_corrective_stage(
    path: Path,
) -> BookVisionCorrectiveStageArtifact:
    return BookVisionCorrectiveStageArtifact.model_validate_json(_read_bounded(path))


def _read_translation_artifact(path: Path) -> TranslationArtifact:
    return TranslationArtifact.model_validate_json(_read_bounded(path))


def _read_translation_revisions(path: Path) -> TranslationRevisionFile:
    return TranslationRevisionFile.model_validate_json(_read_bounded(path))


def _read_page_proof(path: Path) -> PageProofArtifact:
    return PageProofArtifact.model_validate_json(_read_bounded(path))
