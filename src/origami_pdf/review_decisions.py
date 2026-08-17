"""Exact human decisions about the findings a derived review queue reports.

The review queue is a read-only projection of persisted evidence, so a reviewer
cannot close a finding by editing the queue. This module is the only place a
human judgement about one queue finding is persisted, and it is deliberately
narrow:

* A decision names exactly one finding by its canonical identity digest, which
  is recomputed from the decision's own page, category, region, and stage. A
  caller cannot invent an identity, and a decision cannot drift away from the
  finding it describes.
* A decision snapshots the exact artifact paths and digests the finding was
  derived from. When any of that evidence changes, the decision is stale: the
  finding reopens instead of staying silently closed against a newer artifact.
* Only ``rejected`` and ``waived`` findings, and an OCR disagreement whose
  adjudication actually chose a reading, may leave the derived queue. A
  ``confirmed`` finding stays open, because confirming it is agreeing that the
  work is real.
* A ``P0`` book-blocking finding can only be confirmed. Integrity, identity,
  coverage, and stage failures are cleared by fixing the producer, never by
  review, so the production queue and finalizer gates stay strict.
* An OCR adjudication records the reading a reviewer adopted. It never rewrites
  OCR: the persisted OCR artifacts remain exactly what the backends produced.

Nothing here mutates source, OCR, model output, proof, audit, ledger, progress,
or final PDF artifacts. The canonical destination is
``full-book/review-decisions.json``, written atomically as deterministic JSON.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from .full_book import BookStage
from .manifest import NonEmptyString, Sha256, StrictModel, atomic_write_json
from .progress import aware_timestamp, normalize_relative_path
from .review_queue import (
    BOOK_DIRECTORY_NAME,
    ReviewCategory,
    ReviewPriority,
    ReviewQueueItem,
    category_priority,
)

REVIEW_DECISIONS_ARTIFACT_NAME = "review-decisions.json"
REVIEW_DECISIONS_RELATIVE_PATH = (
    f"{BOOK_DIRECTORY_NAME}/{REVIEW_DECISIONS_ARTIFACT_NAME}"
)
# One decision is a few hundred bytes of identity, evidence, and prose, and one
# book cannot hold more findings than this, so the artifact stays inspectable.
MAX_REVIEW_DECISIONS = 10_000
MAX_REVIEW_DECISION_EVIDENCE = 32
MAX_REVIEW_DECISIONS_BYTES = 8 * 1024 * 1024
# The identity digest is versioned so a future identity rule cannot silently
# reinterpret decisions written under this one.
FINDING_ID_VERSION = "origami-review-finding:v1"

RelativePath = Annotated[str, Field(min_length=1)]


class ReviewDecisionError(RuntimeError):
    """Raised when persisted decisions cannot be applied to a queue at all."""


class ReviewDecisionAction(StrEnum):
    """The one judgement a reviewer reached about exactly one finding."""

    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    WAIVED = "waived"
    ADJUDICATED = "adjudicated"


class OCRTextResolution(StrEnum):
    """Which reading a reviewer adopted for one disputed OCR region."""

    PRIMARY = "primary"
    SECONDARY = "secondary"
    EQUIVALENT = "equivalent"
    UNRESOLVED = "unresolved"


class ReviewDecisionEvidence(StrictModel):
    """One artifact path and digest a decision is exactly bound to."""

    artifact: RelativePath
    sha256: Sha256

    @field_validator("artifact")
    @classmethod
    def artifact_is_relative(cls, value: str) -> str:
        return normalize_relative_path(value)

    @property
    def key(self) -> tuple[str, str]:
        return (self.artifact, self.sha256)


class OCRTextAdjudication(StrictModel):
    """One reviewer's chosen reading for one region two OCR backends dispute.

    Both backend readings are snapshotted so the record explains itself, and the
    adopted text is stated explicitly rather than derived, so a UI cannot show
    one choice while persisting another. ``unresolved`` records that the dispute
    was inspected and still needs work, which keeps the finding open.
    """

    resolution: OCRTextResolution
    primary_backend: NonEmptyString
    secondary_backend: NonEmptyString
    primary_text: NonEmptyString | None = None
    secondary_text: NonEmptyString | None = None
    selected_text: NonEmptyString | None = None

    @model_validator(mode="after")
    def adjudication_selects_one_reading(self) -> OCRTextAdjudication:
        if self.primary_backend == self.secondary_backend:
            raise ValueError("an OCR adjudication must name two different backends")
        if self.primary_text is None and self.secondary_text is None:
            raise ValueError("an OCR adjudication must snapshot a backend reading")
        if self.resolution is OCRTextResolution.UNRESOLVED:
            if self.selected_text is not None:
                raise ValueError("an unresolved OCR adjudication selects no text")
            return self
        if self.selected_text is None:
            raise ValueError(
                f"a {self.resolution.value} OCR adjudication must record the "
                "selected text"
            )
        if self.resolution is OCRTextResolution.PRIMARY:
            if self.selected_text != self.primary_text:
                raise ValueError(
                    "a primary OCR adjudication must select the primary backend text"
                )
            return self
        if self.resolution is OCRTextResolution.SECONDARY:
            if self.selected_text != self.secondary_text:
                raise ValueError(
                    "a secondary OCR adjudication must select the secondary "
                    "backend text"
                )
            return self
        if self.primary_text is None or self.secondary_text is None:
            raise ValueError(
                "an equivalent OCR adjudication must snapshot both backend readings"
            )
        if self.selected_text not in (self.primary_text, self.secondary_text):
            raise ValueError(
                "an equivalent OCR adjudication must select one of the two readings"
            )
        return self

    @property
    def resolved(self) -> bool:
        """Whether this adjudication actually chose a reading."""

        return self.resolution is not OCRTextResolution.UNRESOLVED


class ReviewFindingDecision(StrictModel):
    """One exact human decision about exactly one derived queue finding."""

    finding_id: Sha256
    page_index: Annotated[int, Field(ge=0)]
    category: ReviewCategory
    stage: BookStage | None = None
    region_id: NonEmptyString | None = None
    action: ReviewDecisionAction
    reviewer: NonEmptyString
    decided_at: datetime
    reason: NonEmptyString
    evidence: Annotated[
        tuple[ReviewDecisionEvidence, ...],
        Field(min_length=1, max_length=MAX_REVIEW_DECISION_EVIDENCE),
    ]
    ocr_adjudication: OCRTextAdjudication | None = None

    @field_validator("decided_at")
    @classmethod
    def decision_timestamp_has_timezone(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @model_validator(mode="after")
    def decision_is_exact(self) -> ReviewFindingDecision:
        if not self.reviewer.strip():
            raise ValueError("reviewer must not be blank")
        if not self.reason.strip():
            raise ValueError("decision reason must not be blank")
        expected = canonical_finding_id(
            page_index=self.page_index,
            category=self.category,
            region_id=self.region_id,
            stage=self.stage,
        )
        if self.finding_id != expected:
            raise ValueError(
                "finding_id must be the canonical identity digest of page "
                f"{self.page_index} {self.category.value} finding: expected "
                f"{expected}"
            )
        keys = [item.key for item in self.evidence]
        if len(keys) != len(set(keys)):
            raise ValueError("decision evidence must be unique")
        if keys != sorted(keys):
            raise ValueError(
                "decision evidence must be in ascending artifact and digest order"
            )
        if (
            category_priority(self.category) is ReviewPriority.P0
            and self.action is not ReviewDecisionAction.CONFIRMED
        ):
            raise ValueError(
                f"a book-blocking {self.category.value} finding can only be "
                "confirmed; it is cleared by fixing its producer"
            )
        if self.action is ReviewDecisionAction.ADJUDICATED:
            if self.category is not ReviewCategory.OCR_DISAGREEMENT:
                raise ValueError(
                    "only an ocr_disagreement finding can be adjudicated; "
                    f"{self.category.value} is confirmed, rejected, or waived"
                )
            if self.region_id is None:
                raise ValueError("an adjudicated OCR disagreement must name its region")
            if self.ocr_adjudication is None:
                raise ValueError(
                    "an adjudicated OCR disagreement must carry its adjudication"
                )
        elif self.ocr_adjudication is not None:
            raise ValueError(
                "only an adjudicated OCR disagreement may carry an OCR adjudication"
            )
        return self

    @property
    def order_key(self) -> tuple[int, str, str, str]:
        """Return this decision's fixed position in the persisted artifact."""

        return (
            self.page_index,
            self.region_id or "",
            self.category.value,
            self.finding_id,
        )

    @property
    def suppresses(self) -> bool:
        """Whether this decision may remove its finding from the derived queue.

        Confirming a finding agrees the work is real, and an OCR dispute a
        reviewer could not settle is still work, so neither closes anything.
        """

        if self.action is ReviewDecisionAction.CONFIRMED:
            return False
        if self.action is ReviewDecisionAction.ADJUDICATED:
            return self.ocr_adjudication is not None and self.ocr_adjudication.resolved
        return True


class ReviewDecisionFile(StrictModel):
    """Every exact human decision recorded for exactly one identified book."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    updated_at: datetime
    decisions: Annotated[
        tuple[ReviewFindingDecision, ...], Field(max_length=MAX_REVIEW_DECISIONS)
    ] = ()

    @field_validator("updated_at")
    @classmethod
    def update_timestamp_has_timezone(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @model_validator(mode="after")
    def decisions_are_unique_and_ordered(self) -> ReviewDecisionFile:
        identities = [decision.finding_id for decision in self.decisions]
        if len(identities) != len(set(identities)):
            raise ValueError("one finding may carry at most one decision")
        keys = [decision.order_key for decision in self.decisions]
        if keys != sorted(keys):
            raise ValueError(
                "decisions must be in ascending page, region, and category order"
            )
        newest = max((decision.decided_at for decision in self.decisions), default=None)
        if newest is not None and newest > self.updated_at:
            raise ValueError("updated_at must not precede the newest decision")
        return self

    def by_finding(self) -> dict[str, ReviewFindingDecision]:
        """Return every decision keyed by the finding identity it closes."""

        return {decision.finding_id: decision for decision in self.decisions}


def canonical_finding_id(
    *,
    page_index: int,
    category: ReviewCategory,
    region_id: str | None,
    stage: BookStage | None,
) -> str:
    """Return the stable identity digest of one canonical finding identity.

    The identity is exactly what makes one queue item unique: its source page,
    its fixed category, its region when the finding is region-scoped, and the
    stage a page-level finding is attributed to. Rationale wording, priority,
    reading order, and evidence digests are deliberately excluded, so a decision
    survives a rebuild that only rephrases a finding, while an evidence change
    is caught by the decision's evidence snapshot instead.
    """

    if page_index < 0:
        raise ValueError("page_index must be zero or greater")
    payload = "\n".join(
        (
            FINDING_ID_VERSION,
            str(page_index),
            category.value,
            region_id or "",
            "" if stage is None else stage.value,
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def review_finding_id(item: ReviewQueueItem) -> str:
    """Return the stable identity digest of exactly one queue item."""

    return canonical_finding_id(
        page_index=item.page_index,
        category=item.category,
        region_id=item.region_id,
        stage=item.stage,
    )


def review_finding_evidence(
    item: ReviewQueueItem,
) -> tuple[ReviewDecisionEvidence, ...] | None:
    """Return one item's exact evidence snapshot, or None when it has none.

    A finding whose evidence could not be hashed - a missing artifact - is not
    exactly evidence-bound, so no decision can ever close it.
    """

    snapshot: list[ReviewDecisionEvidence] = []
    for evidence in item.evidence:
        if evidence.sha256 is None:
            return None
        snapshot.append(
            ReviewDecisionEvidence(artifact=evidence.artifact, sha256=evidence.sha256)
        )
    return tuple(sorted(snapshot, key=lambda evidence: evidence.key))


@dataclass(frozen=True, slots=True)
class AppliedReviewDecisions:
    """What one decision file left open, closed, and could not bind to."""

    items: tuple[ReviewQueueItem, ...]
    suppressed: tuple[str, ...]
    stale: tuple[str, ...]
    unmatched: tuple[str, ...]


def apply_review_decisions(
    items: Sequence[ReviewQueueItem],
    decisions: ReviewDecisionFile | None,
    *,
    document_id: str,
) -> AppliedReviewDecisions:
    """Remove exactly the findings persisted decisions are entitled to close.

    A decision closes its finding only when it suppresses at all and its
    evidence snapshot equals the evidence the finding was just derived from.
    Every other decision - confirmed, unresolved, stale, or bound to a finding
    this queue no longer reports - leaves the queue exactly as derived.
    """

    if decisions is None:
        return AppliedReviewDecisions(
            items=tuple(items), suppressed=(), stale=(), unmatched=()
        )
    if decisions.document_id != document_id:
        raise ReviewDecisionError(
            f"review decisions describe document {decisions.document_id}, not "
            f"{document_id}"
        )
    recorded = decisions.by_finding()
    retained: list[ReviewQueueItem] = []
    suppressed: list[str] = []
    stale: list[str] = []
    matched: set[str] = set()
    for item in items:
        identity = review_finding_id(item)
        decision = recorded.get(identity)
        if decision is None:
            retained.append(item)
            continue
        matched.add(identity)
        if not decision.suppresses:
            retained.append(item)
            continue
        snapshot = review_finding_evidence(item)
        if snapshot is None or snapshot != tuple(decision.evidence):
            stale.append(identity)
            retained.append(item)
            continue
        suppressed.append(identity)
    return AppliedReviewDecisions(
        items=tuple(retained),
        suppressed=tuple(suppressed),
        stale=tuple(stale),
        unmatched=tuple(sorted(set(recorded) - matched)),
    )


def review_decisions_path(run_root: str | Path) -> Path:
    """Return the canonical review-decision artifact path for one run root."""

    return Path(run_root) / BOOK_DIRECTORY_NAME / REVIEW_DECISIONS_ARTIFACT_NAME


def read_review_decisions(path: str | Path) -> ReviewDecisionFile:
    """Read one bounded, strictly validated review-decision artifact."""

    decisions_path = Path(path)
    with decisions_path.open("rb") as stream:
        payload = stream.read(MAX_REVIEW_DECISIONS_BYTES + 1)
    if len(payload) > MAX_REVIEW_DECISIONS_BYTES:
        raise ValueError(
            f"review decisions exceed {MAX_REVIEW_DECISIONS_BYTES} byte input "
            f"limit: {decisions_path}"
        )
    return ReviewDecisionFile.model_validate_json(payload)


def write_review_decisions(path: str | Path, decisions: ReviewDecisionFile) -> bool:
    """Atomically persist the decisions, returning False when unchanged."""

    return atomic_write_json(Path(path), decisions)
