from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from origami_pdf.book_workflow import BookVisionCorrectiveStageArtifact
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
from origami_pdf.review_queue import (
    ReviewAction,
    ReviewCategory,
    ReviewEvidence,
    ReviewPriority,
    ReviewQueue,
    ReviewQueueCounts,
    ReviewQueueItem,
    ReviewQueueSource,
    ReviewQueueStatus,
    build_review_queue,
    queue_status,
    read_review_queue,
    write_review_queue,
)
from origami_pdf.run import sha256_file
from origami_pdf.translation.corrective_vision import (
    VISION_CORRECTIVE_QUEUE_NAME,
    VISION_CORRECTIVE_REPORT_NAME,
    VisionCorrectiveQueue,
    VisionCorrectiveReport,
)
from origami_pdf.translation.models import (
    TranslationBatchResult,
    TranslationResult,
    TranslatorProvenance,
)
from origami_pdf.translation.revisions import (
    TranslationRevisionEntry,
    TranslationRevisionFile,
)
from origami_pdf.translation.scorecard import (
    RegionTranslationScore,
    TranslationCriterion,
    TranslationScorecard,
)
from origami_pdf.translation.vision import VisionCandidate
from origami_pdf.translation.workflow import TranslationArtifact

DOCUMENT_ID = "a" * 64
ARTIFACT_SHA256 = "b" * 64

NOW = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
REGION_ID = "p0001-r0001"
SemanticPaths = tuple[Path, Path, Path, Path]


def _semantic_artifacts(
    directory: Path,
    *,
    disposition: str,
) -> SemanticPaths:
    directory.mkdir(parents=True, exist_ok=True)
    label = "p0001"
    review_path = directory / f"{label}.review.json"
    revision_path = directory / f"{label}.revisions.json"
    reviewed_path = directory / f"{label}.reviewed.json"
    scorecard_path = directory / f"{label}.scorecard.json"
    request_sha256 = hashlib.sha256(
        f"{directory.as_posix()}-review".encode()
    ).hexdigest()
    source_image_sha256 = hashlib.sha256(b"source-image").hexdigest()
    unresolved = disposition == "needs_review"
    provenance = TranslatorProvenance(
        requested_model="fixture/model",
        resolved_model="fixture/model",
        provider="fixture",
        prompt_version="fixture-v1",
    )
    reviewed = TranslationArtifact(
        document_id=DOCUMENT_ID,
        source_image_sha256=source_image_sha256,
        request_sha256=request_sha256,
        zdr=True,
        model="fixture/model",
        prompt_version="fixture-v1",
        page_index=0,
        source_region_ids=[REGION_ID],
        result=TranslationBatchResult(
            requested_region_ids=[REGION_ID],
            results=[
                TranslationResult(
                    region_id=REGION_ID,
                    source_text="山折り",
                    english="Mountain-fold.",
                    glossary_terms=[],
                    preserve_tokens=[],
                    confidence="high",
                    ambiguities=[],
                    needs_review=unresolved,
                    review_reason=(
                        "Editorial review is still required." if unresolved else None
                    ),
                    translator=provenance,
                )
            ],
            provenance=provenance,
            cost=0.0,
        ),
    )
    revision = TranslationRevisionFile(
        source_request_sha256=request_sha256,
        reviewer_model="fixture-reviewer",
        accepted_region_ids=[] if unresolved else [REGION_ID],
        revisions=(
            [
                TranslationRevisionEntry(
                    region_id=REGION_ID,
                    disposition="needs_review",
                    severity="error",
                    rationale="Editorial review is still required.",
                )
            ]
            if unresolved
            else []
        ),
    )
    passed = TranslationCriterion(status="pass")
    scorecard = TranslationScorecard(
        document_id=DOCUMENT_ID,
        source_image_sha256=source_image_sha256,
        source_request_sha256=request_sha256,
        page_index=0,
        requested_region_ids=[REGION_ID],
        regions=[
            RegionTranslationScore(
                region_id=REGION_ID,
                source_meaning_preserved=passed,
                fold_type_and_direction=passed,
                reference_point_or_edge=passed,
                layer_repetition_and_symmetry=passed,
                measurements_and_labels_preserved=passed,
                terminology_consistency=passed,
                natural_concise_english=passed,
                safe_region_length=passed,
                disposition=disposition,
                notes=("Editorial review is still required." if unresolved else None),
            )
        ],
        reviewer="fixture-reviewer",
        reviewed_at=NOW,
    )
    atomic_write_json(review_path, {"page_index": 0, "status": disposition})
    atomic_write_json(revision_path, revision)
    atomic_write_json(reviewed_path, reviewed)
    atomic_write_json(scorecard_path, scorecard)
    return review_path, revision_path, reviewed_path, scorecard_path


def _build_vision_queue_run(
    root: Path,
    *,
    vision_informed: bool,
    disposition: str = "accepted",
    state: StageState = StageState.COMPLETE,
    missing_reviewed: bool = False,
) -> tuple[ReviewQueue, SemanticPaths]:
    upstream = _semantic_artifacts(
        root / "full-book" / "review",
        disposition=disposition,
    )
    vision_dir = root / "full-book" / "vision-corrective" / "page-0001"
    selected = (
        _semantic_artifacts(
            vision_dir / "semantic-review",
            disposition=disposition,
        )
        if vision_informed
        else upstream
    )
    queue = VisionCorrectiveQueue(
        request_sha256=hashlib.sha256(b"vision-request").hexdigest(),
        document_id=DOCUMENT_ID,
        page_index=0,
        source_ocr_sha256="1" * 64,
        source_image_sha256=hashlib.sha256(b"source-image").hexdigest(),
        reviewed_translation_sha256=sha256_file(upstream[2]),
        scorecard_sha256=sha256_file(upstream[3]),
        crop_manifest_path=None,
        crop_manifest_sha256=None,
        candidate=VisionCandidate(
            model="fixture/vision",
            provider="fixture",
            endpoint_tag="fixture:vision",
            pricing_snapshot_utc="2026-08-16T00:00:00Z",
            input_usd_per_million_tokens=0.1,
            output_usd_per_million_tokens=0.2,
            internal_reasoning_usd_per_million_tokens=0.2,
            image_token_model="gemini3_fixed",
        ),
        zdr=True,
        max_output_tokens=1000,
        prompt_version="fixture-vision-v1",
        requested_region_ids=[],
        entries=[],
    )
    queue_path = vision_dir / VISION_CORRECTIVE_QUEUE_NAME
    atomic_write_json(queue_path, queue)
    report = VisionCorrectiveReport(
        queue_path=VISION_CORRECTIVE_QUEUE_NAME,
        queue_sha256=sha256_file(queue_path),
        request_sha256=queue.request_sha256,
        crop_manifest_path=None,
        crop_manifest_sha256=None,
        benchmark_report_path=None,
        benchmark_report_sha256=None,
        requested_region_ids=[],
        decisions=[],
        network_requests=0,
        cache_hits=0,
        estimated_network_cost=0.0,
        actual_network_cost=0.0,
        needs_review=0,
    )
    report_path = vision_dir / VISION_CORRECTIVE_REPORT_NAME
    atomic_write_json(report_path, report)
    stage_path = vision_dir / "stage.json"
    stage = BookVisionCorrectiveStageArtifact(
        document_id=DOCUMENT_ID,
        page_index=0,
        vision_report=report_path.relative_to(root).as_posix(),
        vision_report_sha256=sha256_file(report_path),
        semantic_review=selected[0].relative_to(root).as_posix(),
        semantic_review_sha256=sha256_file(selected[0]),
        revision=selected[1].relative_to(root).as_posix(),
        revision_sha256=sha256_file(selected[1]),
        reviewed_translation=selected[2].relative_to(root).as_posix(),
        reviewed_translation_sha256=sha256_file(selected[2]),
        scorecard=selected[3].relative_to(root).as_posix(),
        scorecard_sha256=sha256_file(selected[3]),
        needs_review=int(disposition == "needs_review"),
    )
    atomic_write_json(stage_path, stage)
    config_sha256 = hashlib.sha256(b"vision-config").hexdigest()
    ledger = FullBookLedger(
        spec=FullBookRunSpec(
            document_id=DOCUMENT_ID,
            source_sha256=DOCUMENT_ID,
            page_count=1,
            stages=(BookStage.VISION_CORRECT,),
            stage_configs=(
                StageConfiguration(
                    stage=BookStage.VISION_CORRECT,
                    adapter_id="fixture.vision",
                    config_sha256=config_sha256,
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
                        stage=BookStage.VISION_CORRECT,
                        state=state,
                        attempts=1,
                        updated_at=NOW,
                        input_identity=hashlib.sha256(b"vision-input").hexdigest(),
                        config_identity=config_sha256,
                        output_artifact=stage_path.relative_to(root).as_posix(),
                        output_sha256=sha256_file(stage_path),
                        detail=(
                            "Nonvisual ambiguity remains."
                            if state is StageState.NEEDS_REVIEW
                            else None
                        ),
                    ),
                ),
            ),
        ),
    )
    atomic_write_json(root / LEDGER_ARTIFACT_NAME, ledger)
    if missing_reviewed:
        selected[2].unlink()
    built = build_review_queue(
        root,
        include_informational=True,
        clock=lambda: NOW,
    )
    return built, selected


def _queue_with_needs_review_stage(
    tmp_path: Path,
    *,
    stage: BookStage,
    downstream: BookStage | None = None,
) -> ReviewQueue:
    root = tmp_path / "run"
    output = root / "full-book/pages/page-0001/page.evidence.json"
    atomic_write_json(output, {"detail": f"{stage.value} needs review"})
    stages = (stage,) if downstream is None else (stage, downstream)
    stage_configs = tuple(
        StageConfiguration(
            stage=item,
            adapter_id=f"fixture.{item.value}",
            config_sha256=hashlib.sha256(f"{item.value}-config".encode()).hexdigest(),
        )
        for item in stages
    )
    entries = [
        StageEntry(
            stage=stage,
            state=StageState.NEEDS_REVIEW,
            attempts=1,
            updated_at=NOW,
            input_identity=hashlib.sha256(f"{stage.value}-input".encode()).hexdigest(),
            config_identity=stage_configs[0].config_sha256,
            output_artifact=output.relative_to(root).as_posix(),
            output_sha256=sha256_file(output),
            detail=f"{stage.value} needs review",
        )
    ]
    if downstream is not None:
        entries.append(
            StageEntry(
                stage=downstream,
                state=StageState.PENDING,
                attempts=0,
                updated_at=NOW,
            )
        )
    ledger = FullBookLedger(
        spec=FullBookRunSpec(
            document_id=DOCUMENT_ID,
            source_sha256=DOCUMENT_ID,
            page_count=1,
            stages=stages,
            stage_configs=stage_configs,
        ),
        started_at=NOW,
        updated_at=NOW,
        pages=(PageLedger(page_index=0, stages=tuple(entries)),),
    )
    atomic_write_json(root / LEDGER_ARTIFACT_NAME, ledger)
    return build_review_queue(root, clock=lambda: NOW)


def test_needs_review_proof_does_not_require_unwritten_legacy_audit(
    tmp_path: Path,
) -> None:
    queue = _queue_with_needs_review_stage(tmp_path, stage=BookStage.PROOF)

    assert any(
        item.category is ReviewCategory.STAGE_REVIEW and item.stage is BookStage.PROOF
        for item in queue.items
    )
    assert not any(
        item.category is ReviewCategory.MISSING_ARTIFACT
        and item.stage is BookStage.PROOF
        for item in queue.items
    )


def test_needs_review_stage_suppresses_pending_downstream_fallout(
    tmp_path: Path,
) -> None:
    queue = _queue_with_needs_review_stage(
        tmp_path,
        stage=BookStage.VISION_CORRECT,
        downstream=BookStage.PROOF,
    )

    assert not any(
        item.category is ReviewCategory.MISSING_ARTIFACT
        and item.stage is BookStage.VISION_CORRECT
        for item in queue.items
    )
    assert not any(
        item.category is ReviewCategory.STAGE_INCOMPLETE
        and item.stage is BookStage.PROOF
        for item in queue.items
    )


def _item(
    *,
    priority: ReviewPriority,
    category: ReviewCategory,
    action: ReviewAction,
    page_index: int,
    region_id: str | None = None,
    reading_order: int | None = None,
) -> ReviewQueueItem:
    return ReviewQueueItem(
        priority=priority,
        category=category,
        action=action,
        page_index=page_index,
        region_id=region_id,
        reading_order=reading_order,
        rationale=f"persisted {category.value} evidence",
        evidence=(
            ReviewEvidence(
                artifact=f"full-book/page-{page_index + 1:04d}.json",
                detail=category.value,
                sha256=ARTIFACT_SHA256,
            ),
        ),
    )


def _queue(items: tuple[ReviewQueueItem, ...]) -> ReviewQueue:
    priorities = {priority: 0 for priority in ReviewPriority}
    categories: dict[ReviewCategory, int] = {}
    for item in items:
        priorities[item.priority] += 1
        categories[item.category] = categories.get(item.category, 0) + 1
    return ReviewQueue(
        document_id=DOCUMENT_ID,
        generated_at=datetime(2026, 8, 16, tzinfo=UTC),
        status=queue_status(items),
        include_informational=False,
        page_count=3,
        reviewed_pages=(0, 1, 2),
        ledger=ReviewQueueSource(
            artifact="full_book.ledger.json", sha256=ARTIFACT_SHA256
        ),
        counts=ReviewQueueCounts(
            by_priority=priorities,
            by_category=categories,
            by_region_disposition={},
        ),
        items=items,
    )


def test_queue_status_distinguishes_blocking_warning_and_clear() -> None:
    blocking = _item(
        priority=ReviewPriority.P0,
        category=ReviewCategory.FAILED_CRITERION,
        action=ReviewAction.CORRECT_TRANSLATION,
        page_index=0,
        region_id="p0001-r0001",
        reading_order=0,
    )
    warning = _item(
        priority=ReviewPriority.P2,
        category=ReviewCategory.LAYOUT,
        action=ReviewAction.CONFIRM_LAYOUT,
        page_index=1,
    )

    assert queue_status((blocking,)) is ReviewQueueStatus.BLOCKED
    assert queue_status((warning,)) is ReviewQueueStatus.OPEN
    assert queue_status(()) is ReviewQueueStatus.CLEAR


def test_queue_requires_priority_page_and_reading_order_sort() -> None:
    first = _item(
        priority=ReviewPriority.P0,
        category=ReviewCategory.MISSING_ARTIFACT,
        action=ReviewAction.PRODUCE_ARTIFACT,
        page_index=0,
    )
    second = _item(
        priority=ReviewPriority.P1,
        category=ReviewCategory.TRANSLATION_REVIEW,
        action=ReviewAction.ADJUDICATE_TRANSLATION,
        page_index=2,
        region_id="p0003-r0002",
        reading_order=1,
    )

    assert _queue((first, second)).items == (first, second)
    with pytest.raises(ValidationError, match="deterministic order"):
        _queue((second, first))


def test_queue_roundtrip_is_atomic_and_idempotent(tmp_path) -> None:
    item = _item(
        priority=ReviewPriority.P2,
        category=ReviewCategory.TERMINOLOGY,
        action=ReviewAction.CONFIRM_TERMINOLOGY,
        page_index=1,
        region_id="p0002-r0001",
        reading_order=0,
    )
    queue = _queue((item,))
    path = tmp_path / "full-book" / "review-queue.json"

    assert write_review_queue(path, queue) is True
    assert write_review_queue(path, queue) is False
    assert read_review_queue(path) == queue


def test_queue_evidence_paths_are_confined() -> None:
    with pytest.raises(ValidationError, match="relative"):
        ReviewEvidence(
            artifact="../outside.json",
            detail="escape",
            sha256=ARTIFACT_SHA256,
        )


def test_clear_vision_passthrough_cites_hashed_upstream_review(
    tmp_path: Path,
) -> None:
    queue, selected = _build_vision_queue_run(
        tmp_path,
        vision_informed=False,
    )

    audit = next(
        item for item in queue.items if item.category is ReviewCategory.AUDIT_TRAIL
    )
    expected = selected[3].relative_to(tmp_path).as_posix()
    assert queue.status is ReviewQueueStatus.CLEAR
    assert [(item.artifact, item.sha256) for item in audit.evidence] == [
        (expected, sha256_file(selected[3]))
    ]
    assert all(
        evidence.sha256 is not None
        for item in queue.items
        for evidence in item.evidence
    )


def test_unresolved_nonvisual_passthrough_keeps_hashed_upstream_evidence(
    tmp_path: Path,
) -> None:
    queue, selected = _build_vision_queue_run(
        tmp_path,
        vision_informed=False,
        disposition="needs_review",
        state=StageState.NEEDS_REVIEW,
    )

    finding = next(
        item
        for item in queue.items
        if item.category is ReviewCategory.TRANSLATION_REVIEW
    )
    observed = {evidence.artifact for evidence in finding.evidence}
    assert queue.status is ReviewQueueStatus.BLOCKED
    assert observed == {
        selected[2].relative_to(tmp_path).as_posix(),
        selected[3].relative_to(tmp_path).as_posix(),
    }
    assert all(evidence.sha256 is not None for evidence in finding.evidence)


def test_successful_vision_correction_cites_recorded_semantic_artifacts(
    tmp_path: Path,
) -> None:
    queue, selected = _build_vision_queue_run(
        tmp_path,
        vision_informed=True,
    )

    audit = next(
        item for item in queue.items if item.category is ReviewCategory.AUDIT_TRAIL
    )
    scorecard = selected[3].relative_to(tmp_path).as_posix()
    assert queue.status is ReviewQueueStatus.CLEAR
    assert [(item.artifact, item.sha256) for item in audit.evidence] == [
        (scorecard, sha256_file(selected[3]))
    ]
    assert scorecard.startswith(
        "full-book/vision-corrective/page-0001/semantic-review/"
    )


def test_missing_corrective_artifact_is_the_only_unhashed_evidence(
    tmp_path: Path,
) -> None:
    queue, selected = _build_vision_queue_run(
        tmp_path,
        vision_informed=True,
        missing_reviewed=True,
    )

    missing = next(
        item for item in queue.items if item.category is ReviewCategory.MISSING_ARTIFACT
    )
    missing_path = selected[2].relative_to(tmp_path).as_posix()
    assert queue.status is ReviewQueueStatus.BLOCKED
    assert any(
        evidence.artifact == missing_path and evidence.sha256 is None
        for evidence in missing.evidence
    )
    assert all(
        evidence.sha256 is not None
        for item in queue.items
        if item.category is not ReviewCategory.MISSING_ARTIFACT
        for evidence in item.evidence
    )
