from __future__ import annotations

import hashlib
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from origami_pdf.full_book import (
    LEDGER_ARTIFACT_NAME,
    BookStage,
    FullBookLedger,
    FullBookRunSpec,
    PageLedger,
    StageConfiguration,
    StageEntry,
    StageState,
)
from origami_pdf.manifest import atomic_write_json
from origami_pdf.ocr.artifacts import read_ocr_page, write_ocr_page
from origami_pdf.ocr.models import BackendMetadata, OCRPage, OCRRegion
from origami_pdf.review_decisions import (
    OCRTextAdjudication,
    OCRTextResolution,
    ReviewDecisionAction,
    ReviewDecisionError,
    ReviewDecisionEvidence,
    ReviewDecisionFile,
    ReviewFindingDecision,
    apply_review_decisions,
    canonical_finding_id,
    read_review_decisions,
    review_decisions_path,
    review_finding_evidence,
    review_finding_id,
    write_review_decisions,
)
from origami_pdf.review_queue import (
    ReviewAction,
    ReviewCategory,
    ReviewEvidence,
    ReviewPriority,
    ReviewQueue,
    ReviewQueueError,
    ReviewQueueItem,
    ReviewQueueStatus,
    build_review_queue,
    review_queue_path,
    write_review_queue,
)
from origami_pdf.run import sha256_file

DOCUMENT_ID = hashlib.sha256(b"review-decision-document").hexdigest()
SOURCE_IMAGE_SHA256 = hashlib.sha256(b"review-decision-page-image").hexdigest()
CONFIG_SHA256 = hashlib.sha256(b"review-decision-config").hexdigest()
INPUT_SHA256 = hashlib.sha256(b"review-decision-input").hexdigest()
NOW = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
REGION_ID = "p0001-r0001"
PRIMARY_BACKEND = "yomitoku"
SECONDARY_BACKEND = "paddle"
PRIMARY_TEXT = "山折り"
SECONDARY_TEXT = "山析り"
AUDIT_RELATIVE_PATH = "full-book/book.audit.json"


def _backend(name: str) -> BackendMetadata:
    return BackendMetadata(name=name, version="fixture-1", device="cpu")


def _ocr_page(*, backend: str, disputed_text: str) -> OCRPage:
    metadata = _backend(backend)
    return OCRPage(
        document_id=DOCUMENT_ID,
        source_image_sha256=SOURCE_IMAGE_SHA256,
        page_index=0,
        width_px=1000,
        height_px=1400,
        regions=(
            OCRRegion(
                region_id=REGION_ID,
                page_index=0,
                polygon=((0.1, 0.1), (0.9, 0.1), (0.9, 0.2), (0.1, 0.2)),
                text=disputed_text,
                confidence=0.9,
                reading_order=0,
                kind="paragraph",
                backend=metadata,
            ),
            OCRRegion(
                region_id="p0001-r0002",
                page_index=0,
                polygon=((0.1, 0.5), (0.9, 0.5), (0.9, 0.6), (0.1, 0.6)),
                text="谷折り",
                confidence=0.9,
                reading_order=1,
                kind="paragraph",
                backend=metadata,
            ),
        ),
        backend=metadata,
    )


def _run_root(root: Path, *, secondary_text: str = SECONDARY_TEXT) -> Path:
    """Write one run whose queue holds one P1 OCR dispute and one P0 blocker.

    Page 0 has a settled OCR stage whose two backends read one region
    differently. Page 1 has never run, so it contributes a book-blocking
    ``stage_incomplete`` finding that no decision may ever close.
    """

    ocr_dir = root / "pages" / "p0001" / "ocr"
    primary_path = ocr_dir / f"{PRIMARY_BACKEND}.json"
    write_ocr_page(
        primary_path, _ocr_page(backend=PRIMARY_BACKEND, disputed_text=PRIMARY_TEXT)
    )
    write_ocr_page(
        ocr_dir / f"{SECONDARY_BACKEND}.json",
        _ocr_page(backend=SECONDARY_BACKEND, disputed_text=secondary_text),
    )
    atomic_write_json(
        root / AUDIT_RELATIVE_PATH,
        {"schema_version": 1, "document_id": DOCUMENT_ID, "status": "fail"},
    )
    ledger = FullBookLedger(
        spec=FullBookRunSpec(
            document_id=DOCUMENT_ID,
            source_sha256=DOCUMENT_ID,
            page_count=2,
            stages=(BookStage.OCR,),
            stage_configs=(
                StageConfiguration(
                    stage=BookStage.OCR,
                    adapter_id="fixture.ocr",
                    config_sha256=CONFIG_SHA256,
                ),
            ),
        ),
        started_at=NOW,
        updated_at=NOW,
        pages=(
            PageLedger(
                page_index=0,
                stages=(
                    StageEntry(
                        stage=BookStage.OCR,
                        state=StageState.COMPLETE,
                        attempts=1,
                        updated_at=NOW,
                        input_identity=INPUT_SHA256,
                        config_identity=CONFIG_SHA256,
                        output_artifact=primary_path.relative_to(root).as_posix(),
                        output_sha256=sha256_file(primary_path),
                    ),
                ),
            ),
            PageLedger(
                page_index=1,
                stages=(
                    StageEntry(
                        stage=BookStage.OCR,
                        state=StageState.PENDING,
                        attempts=0,
                        updated_at=NOW,
                    ),
                ),
            ),
        ),
    )
    atomic_write_json(root / LEDGER_ARTIFACT_NAME, ledger)
    return root


def _queue(root: Path) -> ReviewQueue:
    return build_review_queue(root, clock=lambda: NOW)


def _find(queue: ReviewQueue, category: ReviewCategory) -> ReviewQueueItem:
    return next(item for item in queue.items if item.category is category)


def _item(
    *,
    category: ReviewCategory = ReviewCategory.OCR_DISAGREEMENT,
    page_index: int = 0,
    region_id: str | None = REGION_ID,
    stage: BookStage | None = BookStage.OCR,
    rationale: str = "persisted evidence",
    reading_order: int | None = 0,
    digest: str = "a" * 64,
) -> ReviewQueueItem:
    priority, action = {
        ReviewCategory.OCR_DISAGREEMENT: (
            ReviewPriority.P2,
            ReviewAction.ADJUDICATE_OCR,
        ),
        ReviewCategory.TRANSLATION_REVIEW: (
            ReviewPriority.P1,
            ReviewAction.ADJUDICATE_TRANSLATION,
        ),
        ReviewCategory.LAYOUT: (ReviewPriority.P2, ReviewAction.CONFIRM_LAYOUT),
        ReviewCategory.STAGE_INCOMPLETE: (ReviewPriority.P0, ReviewAction.RUN_STAGE),
    }[category]
    return ReviewQueueItem(
        priority=priority,
        category=category,
        action=action,
        page_index=page_index,
        stage=stage,
        region_id=region_id,
        reading_order=None if region_id is None else reading_order,
        rationale=rationale,
        evidence=(
            ReviewEvidence(
                artifact="pages/p0001/ocr/yomitoku.json",
                detail="primary OCR",
                sha256=digest,
            ),
        ),
    )


def _decision(
    item: ReviewQueueItem,
    *,
    action: ReviewDecisionAction,
    reason: str = "the reviewer inspected the source crop",
    adjudication: OCRTextAdjudication | None = None,
    evidence: tuple[ReviewDecisionEvidence, ...] | None = None,
    decided_at: datetime = NOW,
) -> ReviewFindingDecision:
    snapshot = review_finding_evidence(item) if evidence is None else evidence
    assert snapshot is not None
    return ReviewFindingDecision(
        finding_id=review_finding_id(item),
        page_index=item.page_index,
        category=item.category,
        stage=item.stage,
        region_id=item.region_id,
        action=action,
        reviewer="matthew",
        decided_at=decided_at,
        reason=reason,
        evidence=snapshot,
        ocr_adjudication=adjudication,
    )


def _decision_file(*decisions: ReviewFindingDecision) -> ReviewDecisionFile:
    return ReviewDecisionFile(
        document_id=DOCUMENT_ID,
        updated_at=NOW,
        decisions=tuple(sorted(decisions, key=lambda entry: entry.order_key)),
    )


def _adjudication(
    resolution: OCRTextResolution, *, selected: str | None = PRIMARY_TEXT
) -> OCRTextAdjudication:
    return OCRTextAdjudication(
        resolution=resolution,
        primary_backend=PRIMARY_BACKEND,
        secondary_backend=SECONDARY_BACKEND,
        primary_text=PRIMARY_TEXT,
        secondary_text=SECONDARY_TEXT,
        selected_text=selected,
    )


def _persist(root: Path, decisions: ReviewDecisionFile) -> Path:
    path = review_decisions_path(root)
    write_review_decisions(path, decisions)
    return path


def _run_digests(root: Path) -> dict[str, str]:
    """Digest every persisted run artifact except the review projections."""

    derived = {review_queue_path(root), review_decisions_path(root)}
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path not in derived
    }


def _categories(items: Iterable[ReviewQueueItem]) -> list[ReviewCategory]:
    return [item.category for item in items]


# ---------------------------------------------------------------- identity


def test_finding_id_is_stable_across_rewording_and_evidence() -> None:
    first = _item(rationale="backends read the region differently at IoU 0.910")
    second = _item(rationale="reworded rationale", digest="b" * 64, reading_order=7)
    assert review_finding_id(first) == review_finding_id(second)
    assert review_finding_id(first) == canonical_finding_id(
        page_index=0,
        category=ReviewCategory.OCR_DISAGREEMENT,
        region_id=REGION_ID,
        stage=BookStage.OCR,
    )


def test_finding_id_separates_page_region_category_and_stage() -> None:
    baseline = review_finding_id(_item())
    variants = {
        review_finding_id(_item(page_index=1)),
        review_finding_id(_item(region_id="p0001-r0002")),
        review_finding_id(_item(region_id=None)),
        review_finding_id(_item(category=ReviewCategory.TRANSLATION_REVIEW)),
        review_finding_id(_item(stage=BookStage.TRANSLATE)),
        review_finding_id(_item(stage=None)),
    }
    assert baseline not in variants
    assert len(variants) == 6


def test_unhashed_evidence_has_no_snapshot() -> None:
    missing = ReviewQueueItem(
        priority=ReviewPriority.P0,
        category=ReviewCategory.MISSING_ARTIFACT,
        action=ReviewAction.PRODUCE_ARTIFACT,
        page_index=0,
        stage=BookStage.OCR,
        rationale="normalized OCR is missing although the ocr stage is settled",
        evidence=(
            ReviewEvidence(
                artifact="pages/p0001/ocr/yomitoku.json", detail="does not exist"
            ),
        ),
    )
    assert review_finding_evidence(missing) is None


# ------------------------------------------------------------------ schema


def test_decision_requires_timezone_aware_timestamps() -> None:
    naive_timestamp = datetime(2026, 8, 16, 12, 0, tzinfo=UTC).replace(tzinfo=None)
    with pytest.raises(ValidationError, match="timezone-aware"):
        _decision(
            _item(),
            action=ReviewDecisionAction.REJECTED,
            decided_at=naive_timestamp,
        )
    with pytest.raises(ValidationError, match="timezone-aware"):
        ReviewDecisionFile(document_id=DOCUMENT_ID, updated_at=naive_timestamp)


def test_decision_requires_nonblank_reviewer_and_reason() -> None:
    item = _item()
    fields = {
        "finding_id": review_finding_id(item),
        "page_index": item.page_index,
        "category": item.category,
        "stage": item.stage,
        "region_id": item.region_id,
        "action": ReviewDecisionAction.REJECTED,
        "decided_at": NOW,
        "evidence": review_finding_evidence(item),
    }
    with pytest.raises(ValidationError, match="reviewer must not be blank"):
        ReviewFindingDecision(reviewer="   ", reason="a real reason", **fields)
    with pytest.raises(ValidationError, match="reason must not be blank"):
        ReviewFindingDecision(reviewer="matthew", reason="  ", **fields)


def test_decision_identity_must_match_its_own_fields() -> None:
    item = _item()
    with pytest.raises(ValidationError, match="canonical identity digest"):
        ReviewFindingDecision(
            finding_id=review_finding_id(_item(page_index=1)),
            page_index=0,
            category=item.category,
            stage=item.stage,
            region_id=item.region_id,
            action=ReviewDecisionAction.REJECTED,
            reviewer="matthew",
            decided_at=NOW,
            reason="a real reason",
            evidence=review_finding_evidence(item),
        )


def test_decision_evidence_must_be_digest_bound_unique_and_ordered() -> None:
    item = _item()
    fields = {
        "finding_id": review_finding_id(item),
        "page_index": item.page_index,
        "category": item.category,
        "stage": item.stage,
        "region_id": item.region_id,
        "action": ReviewDecisionAction.REJECTED,
        "reviewer": "matthew",
        "decided_at": NOW,
        "reason": "a real reason",
    }
    first = ReviewDecisionEvidence(
        artifact="pages/p0001/ocr/paddle.json", sha256="b" * 64
    )
    second = ReviewDecisionEvidence(
        artifact="pages/p0001/ocr/yomitoku.json", sha256="a" * 64
    )
    with pytest.raises(ValidationError, match="unique"):
        ReviewFindingDecision(evidence=(first, first), **fields)
    with pytest.raises(ValidationError, match="ascending"):
        ReviewFindingDecision(evidence=(second, first), **fields)
    with pytest.raises(ValidationError):
        ReviewDecisionEvidence(artifact="pages/p0001/ocr/paddle.json", sha256=None)
    with pytest.raises(ValidationError, match="relative"):
        ReviewDecisionEvidence(artifact="/etc/passwd", sha256="b" * 64)


def test_book_blocking_finding_can_only_be_confirmed() -> None:
    blocker = _item(
        category=ReviewCategory.STAGE_INCOMPLETE, region_id=None, stage=BookStage.OCR
    )
    for action in (ReviewDecisionAction.REJECTED, ReviewDecisionAction.WAIVED):
        with pytest.raises(ValidationError, match="can only be confirmed"):
            _decision(blocker, action=action)
    assert _decision(blocker, action=ReviewDecisionAction.CONFIRMED).suppresses is False


def test_only_an_ocr_disagreement_can_be_adjudicated() -> None:
    with pytest.raises(ValidationError, match="only an ocr_disagreement"):
        _decision(
            _item(category=ReviewCategory.TRANSLATION_REVIEW),
            action=ReviewDecisionAction.ADJUDICATED,
            adjudication=_adjudication(OCRTextResolution.PRIMARY),
        )
    with pytest.raises(ValidationError, match="must carry its adjudication"):
        _decision(_item(), action=ReviewDecisionAction.ADJUDICATED)
    with pytest.raises(ValidationError, match="only an adjudicated"):
        _decision(
            _item(),
            action=ReviewDecisionAction.REJECTED,
            adjudication=_adjudication(OCRTextResolution.PRIMARY),
        )
    with pytest.raises(ValidationError, match="must name its region"):
        _decision(
            _item(region_id=None),
            action=ReviewDecisionAction.ADJUDICATED,
            adjudication=_adjudication(OCRTextResolution.PRIMARY),
        )


def test_ocr_adjudication_must_select_the_reading_it_names() -> None:
    with pytest.raises(ValidationError, match="must select the primary backend text"):
        _adjudication(OCRTextResolution.PRIMARY, selected=SECONDARY_TEXT)
    with pytest.raises(ValidationError, match="must select the secondary"):
        _adjudication(OCRTextResolution.SECONDARY, selected=PRIMARY_TEXT)
    with pytest.raises(ValidationError, match="one of the two readings"):
        _adjudication(OCRTextResolution.EQUIVALENT, selected="まったく別の読み")
    with pytest.raises(ValidationError, match="selects no text"):
        _adjudication(OCRTextResolution.UNRESOLVED, selected=PRIMARY_TEXT)
    with pytest.raises(ValidationError, match="must record the selected text"):
        _adjudication(OCRTextResolution.SECONDARY, selected=None)
    with pytest.raises(ValidationError, match="two different backends"):
        OCRTextAdjudication(
            resolution=OCRTextResolution.UNRESOLVED,
            primary_backend=PRIMARY_BACKEND,
            secondary_backend=PRIMARY_BACKEND,
            primary_text=PRIMARY_TEXT,
        )
    with pytest.raises(ValidationError, match="snapshot a backend reading"):
        OCRTextAdjudication(
            resolution=OCRTextResolution.UNRESOLVED,
            primary_backend=PRIMARY_BACKEND,
            secondary_backend=SECONDARY_BACKEND,
        )
    assert _adjudication(OCRTextResolution.UNRESOLVED, selected=None).resolved is False
    assert _adjudication(OCRTextResolution.EQUIVALENT).resolved is True


def test_decision_file_is_unique_ordered_and_not_backdated() -> None:
    first = _decision(_item(), action=ReviewDecisionAction.REJECTED)
    later = _decision(
        _item(region_id="p0001-r0002"), action=ReviewDecisionAction.WAIVED
    )
    with pytest.raises(ValidationError, match="at most one decision"):
        ReviewDecisionFile(
            document_id=DOCUMENT_ID, updated_at=NOW, decisions=(first, first)
        )
    with pytest.raises(ValidationError, match="ascending page, region"):
        ReviewDecisionFile(
            document_id=DOCUMENT_ID, updated_at=NOW, decisions=(later, first)
        )
    with pytest.raises(ValidationError, match="must not precede the newest decision"):
        ReviewDecisionFile(
            document_id=DOCUMENT_ID,
            updated_at=NOW,
            decisions=(
                _decision(
                    _item(),
                    action=ReviewDecisionAction.REJECTED,
                    decided_at=datetime(2026, 8, 16, 12, 1, tzinfo=UTC),
                ),
            ),
        )


def test_decision_roundtrip_is_atomic_and_idempotent(tmp_path: Path) -> None:
    decisions = _decision_file(_decision(_item(), action=ReviewDecisionAction.WAIVED))
    path = tmp_path / "review-decisions.json"
    assert write_review_decisions(path, decisions) is True
    assert write_review_decisions(path, decisions) is False
    assert read_review_decisions(path) == decisions


def test_decisions_from_another_document_are_rejected() -> None:
    foreign = ReviewDecisionFile(
        document_id="c" * 64,
        updated_at=NOW,
        decisions=(_decision(_item(), action=ReviewDecisionAction.REJECTED),),
    )
    with pytest.raises(ReviewDecisionError, match="describe document"):
        apply_review_decisions([_item()], foreign, document_id=DOCUMENT_ID)


def test_apply_reports_stale_and_unmatched_decisions() -> None:
    item = _item()
    stale = _decision(
        item,
        action=ReviewDecisionAction.REJECTED,
        evidence=(
            ReviewDecisionEvidence(
                artifact="pages/p0001/ocr/yomitoku.json", sha256="f" * 64
            ),
        ),
    )
    unmatched = _decision(_item(page_index=1), action=ReviewDecisionAction.WAIVED)
    applied = apply_review_decisions(
        [item], _decision_file(stale, unmatched), document_id=DOCUMENT_ID
    )
    assert applied.items == (item,)
    assert applied.suppressed == ()
    assert applied.stale == (review_finding_id(item),)
    assert applied.unmatched == (review_finding_id(_item(page_index=1)),)


# -------------------------------------------------------------- derivation


def test_derived_queue_reports_one_dispute_and_one_blocker(tmp_path: Path) -> None:
    queue = _queue(_run_root(tmp_path))
    assert _categories(queue.items) == [
        ReviewCategory.STAGE_INCOMPLETE,
        ReviewCategory.OCR_DISAGREEMENT,
    ]
    assert queue.status is ReviewQueueStatus.BLOCKED
    assert queue.decisions is None
    assert queue.counts.suppressed_by_decision == 0
    dispute = _find(queue, ReviewCategory.OCR_DISAGREEMENT)
    assert dispute.region_id == REGION_ID
    assert dispute.priority is ReviewPriority.P2
    assert sorted(evidence.artifact for evidence in dispute.evidence) == [
        f"pages/p0001/ocr/{SECONDARY_BACKEND}.json",
        f"pages/p0001/ocr/{PRIMARY_BACKEND}.json",
    ]


@pytest.mark.parametrize(
    "action", [ReviewDecisionAction.REJECTED, ReviewDecisionAction.WAIVED]
)
def test_exact_decision_closes_only_its_own_finding(
    tmp_path: Path, action: ReviewDecisionAction
) -> None:
    root = _run_root(tmp_path)
    derived = _queue(root)
    path = _persist(
        root,
        _decision_file(
            _decision(_find(derived, ReviewCategory.OCR_DISAGREEMENT), action=action),
            _decision(
                _find(derived, ReviewCategory.STAGE_INCOMPLETE),
                action=ReviewDecisionAction.CONFIRMED,
            ),
        ),
    )

    queue = _queue(root)
    assert _categories(queue.items) == [ReviewCategory.STAGE_INCOMPLETE]
    assert queue.counts.suppressed_by_decision == 1
    assert queue.counts.by_category == {ReviewCategory.STAGE_INCOMPLETE: 1}
    assert queue.counts.by_priority[ReviewPriority.P1] == 0
    assert queue.status is ReviewQueueStatus.BLOCKED
    assert queue.decisions is not None
    assert queue.decisions.artifact == "full-book/review-decisions.json"
    assert queue.decisions.sha256 == sha256_file(path)


def test_confirmed_decision_leaves_its_finding_open(tmp_path: Path) -> None:
    root = _run_root(tmp_path)
    derived = _queue(root)
    _persist(
        root,
        _decision_file(
            *(
                _decision(item, action=ReviewDecisionAction.CONFIRMED)
                for item in derived.items
            )
        ),
    )

    queue = _queue(root)
    assert queue.items == derived.items
    assert queue.counts.suppressed_by_decision == 0
    assert queue.decisions is not None


def test_stale_evidence_cannot_close_a_finding(tmp_path: Path) -> None:
    root = _run_root(tmp_path)
    dispute = _find(_queue(root), ReviewCategory.OCR_DISAGREEMENT)
    _persist(
        root, _decision_file(_decision(dispute, action=ReviewDecisionAction.WAIVED))
    )
    assert _categories(_queue(root).items) == [ReviewCategory.STAGE_INCOMPLETE]

    secondary_path = root / "pages" / "p0001" / "ocr" / f"{SECONDARY_BACKEND}.json"
    before = sha256_file(secondary_path)
    write_ocr_page(
        secondary_path, _ocr_page(backend=SECONDARY_BACKEND, disputed_text="山析り。")
    )
    assert sha256_file(secondary_path) != before

    queue = _queue(root)
    assert ReviewCategory.OCR_DISAGREEMENT in _categories(queue.items)
    assert queue.counts.suppressed_by_decision == 0


@pytest.mark.parametrize(
    ("resolution", "selected", "closed"),
    [
        (OCRTextResolution.PRIMARY, PRIMARY_TEXT, True),
        (OCRTextResolution.SECONDARY, SECONDARY_TEXT, True),
        (OCRTextResolution.EQUIVALENT, PRIMARY_TEXT, True),
        (OCRTextResolution.UNRESOLVED, None, False),
    ],
)
def test_ocr_adjudication_closes_only_a_resolved_dispute(
    tmp_path: Path,
    resolution: OCRTextResolution,
    selected: str | None,
    closed: bool,
) -> None:
    root = _run_root(tmp_path)
    dispute = _find(_queue(root), ReviewCategory.OCR_DISAGREEMENT)
    ocr_path = root / "pages" / "p0001" / "ocr" / f"{PRIMARY_BACKEND}.json"
    before = sha256_file(ocr_path)
    _persist(
        root,
        _decision_file(
            _decision(
                dispute,
                action=ReviewDecisionAction.ADJUDICATED,
                adjudication=_adjudication(resolution, selected=selected),
            )
        ),
    )

    queue = _queue(root)
    assert (ReviewCategory.OCR_DISAGREEMENT in _categories(queue.items)) is not closed
    assert queue.counts.suppressed_by_decision == int(closed)
    assert sha256_file(ocr_path) == before
    assert read_ocr_page(ocr_path).regions[0].text == PRIMARY_TEXT


def test_absent_decision_file_preserves_queue_bytes(tmp_path: Path) -> None:
    root = _run_root(tmp_path)
    queue_path = review_queue_path(root)
    write_review_queue(queue_path, _queue(root))
    derived_bytes = queue_path.read_bytes()

    decisions_path = _persist(
        root,
        _decision_file(
            _decision(
                _find(_queue(root), ReviewCategory.OCR_DISAGREEMENT),
                action=ReviewDecisionAction.REJECTED,
            )
        ),
    )
    assert write_review_queue(queue_path, _queue(root)) is True
    assert queue_path.read_bytes() != derived_bytes

    decisions_path.unlink()
    assert write_review_queue(queue_path, _queue(root)) is True
    assert queue_path.read_bytes() == derived_bytes


def test_queue_sources_track_every_decision_edit(tmp_path: Path) -> None:
    root = _run_root(tmp_path)
    dispute = _find(_queue(root), ReviewCategory.OCR_DISAGREEMENT)
    _persist(
        root, _decision_file(_decision(dispute, action=ReviewDecisionAction.WAIVED))
    )
    first = _queue(root).decisions
    _persist(
        root,
        _decision_file(
            _decision(
                dispute,
                action=ReviewDecisionAction.WAIVED,
                reason="a second reviewer restated the waiver",
            )
        ),
    )
    second = _queue(root).decisions
    assert first is not None and second is not None
    assert first.artifact == second.artifact
    assert first.sha256 != second.sha256


def test_malformed_decision_artifact_fails_the_queue(tmp_path: Path) -> None:
    root = _run_root(tmp_path)
    path = review_decisions_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"schema_version": 1}\n', encoding="utf-8")
    with pytest.raises(ReviewQueueError, match="review decisions cannot be applied"):
        _queue(root)

    _persist(root, ReviewDecisionFile(document_id="d" * 64, updated_at=NOW))
    with pytest.raises(ReviewQueueError, match="describe document"):
        _queue(root)


def test_decisions_never_mutate_source_ocr_or_audit_artifacts(tmp_path: Path) -> None:
    root = _run_root(tmp_path)
    dispute = _find(_queue(root), ReviewCategory.OCR_DISAGREEMENT)
    before = _run_digests(root)
    assert AUDIT_RELATIVE_PATH in before

    _persist(
        root,
        _decision_file(
            _decision(
                dispute,
                action=ReviewDecisionAction.ADJUDICATED,
                adjudication=_adjudication(
                    OCRTextResolution.SECONDARY, selected=SECONDARY_TEXT
                ),
            )
        ),
    )
    write_review_queue(review_queue_path(root), _queue(root))

    assert _run_digests(root) == before
