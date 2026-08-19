from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from origami_pdf.book_repair import RepairProposalDecisionRequest
from origami_pdf.book_workflow import (
    BookVisionCorrectiveStageArtifact,
    book_page_paths,
)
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
from origami_pdf.manifest import PageBox, atomic_write_json
from origami_pdf.ocr.models import BackendMetadata, OCRPage, OCRRegion
from origami_pdf.rendering.audit import AuditStatus
from origami_pdf.rendering.book import BookDecisionFile, BookPageEvidence
from origami_pdf.rendering.models import NormalizedBox
from origami_pdf.rendering.packet import (
    PacketLayoutRevision,
    PacketPageResult,
    PacketResidueEvidence,
    PacketResidueWaiver,
)
from origami_pdf.rendering.review_draft import (
    REVIEW_DRAFT_MANIFEST_NAME,
    ReviewDraftDisposition,
    ReviewDraftManifest,
    ReviewDraftPage,
)
from origami_pdf.review_decisions import (
    OCRTextAdjudication,
    OCRTextResolution,
    ReviewDecisionAction,
    ReviewDecisionFile,
    ReviewFindingDecision,
    read_review_decisions,
    review_finding_evidence,
    review_finding_id,
)
from origami_pdf.review_editor import (
    ReviewEditorConflict,
    ReviewEditorValidationError,
    build_review_state,
    put_book_decision,
    put_glossary,
    put_review_decisions,
    put_translation_revision,
)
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
    read_review_queue,
    review_queue_path,
    write_review_queue,
)
from origami_pdf.review_rerun import (
    TEXT_REVIEW_CONFIG_RELATIVE_PATH,
    ReviewRerunAction,
    ReviewRerunActionRecord,
    ReviewRerunArtifact,
    ReviewRerunPinnedArtifact,
    ReviewRerunRecord,
    ReviewRerunState,
    TextReviewConfig,
    page_rerun_inputs,
    review_rerun_record_path,
)
from origami_pdf.run import sha256_file
from origami_pdf.translation.glossary import (
    GlossaryApplicabilityOverride,
    GlossaryArtifact,
)
from origami_pdf.translation.models import (
    GlossaryEntry,
    GlossarySource,
    TranslationBatchResult,
    TranslationResult,
    TranslatorProvenance,
)
from origami_pdf.translation.revisions import TranslationRevisionFile
from origami_pdf.translation.scorecard import (
    RegionTranslationScore,
    TranslationCriterion,
    TranslationScorecard,
)
from origami_pdf.translation.workflow import TranslationArtifact

NOW = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
SOURCE_BYTES = b"immutable source PDF bytes"
DOCUMENT_ID = hashlib.sha256(SOURCE_BYTES).hexdigest()
REGION_ID = "p0058-r0001"
PRIMARY_TEXT = "山折り"
SECONDARY_TEXT = "山析り"
BACKEND = BackendMetadata(name="fixture", version="1", device="cpu")
PROVENANCE = TranslatorProvenance(
    requested_model="fixture/model",
    resolved_model="fixture/model",
    provider="fixture",
    prompt_version="fixture-v1",
)


def _ocr_page(
    page_index: int,
    *,
    image_sha256: str,
    text: str,
    region_id: str | None = None,
) -> OCRPage:
    resolved_region_id = region_id or f"p{page_index + 1:04d}-r0001"
    return OCRPage(
        document_id=DOCUMENT_ID,
        source_image_sha256=image_sha256,
        page_index=page_index,
        width_px=100,
        height_px=100,
        regions=(
            OCRRegion(
                region_id=resolved_region_id,
                page_index=page_index,
                polygon=((0.1, 0.2), (0.8, 0.2), (0.8, 0.4), (0.1, 0.4)),
                text=text,
                confidence=0.98,
                orientation="horizontal",
                reading_order=0,
                backend=BACKEND,
            ),
        ),
        backend=BACKEND,
    )


def _translation(page_index: int, image_sha256: str) -> TranslationArtifact:
    request_sha256 = hashlib.sha256(f"request-{page_index}".encode()).hexdigest()
    return TranslationArtifact(
        document_id=DOCUMENT_ID,
        source_image_sha256=image_sha256,
        request_sha256=request_sha256,
        zdr=True,
        model="fixture/model",
        prompt_version="fixture-v1",
        page_index=page_index,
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
                    needs_review=False,
                    review_reason=None,
                    translator=PROVENANCE,
                )
            ],
            provenance=PROVENANCE,
            cost=0.0,
        ),
    )


def _scorecard(translation: TranslationArtifact) -> TranslationScorecard:
    passed = TranslationCriterion(status="pass")
    return TranslationScorecard(
        document_id=translation.document_id,
        source_image_sha256=translation.source_image_sha256,
        source_request_sha256=translation.request_sha256,
        page_index=translation.page_index,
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
                disposition="accepted",
            )
        ],
        reviewer="reviewer@example.test",
        reviewed_at=NOW,
    )


def _review_draft(
    root: Path,
    *,
    page_count: int,
    selected_page: int,
    queue_sha256: str,
    selected_image_sha256: str,
) -> None:
    def geometry(index: int) -> PageBox:
        return PageBox(
            page_index=index,
            media_box=(0.0, 0.0, 100.0, 100.0),
            crop_box=(0.0, 0.0, 100.0, 100.0),
            user_unit=1.0,
            width_pt=100.0,
            height_pt=100.0,
        )

    pages = tuple(
        ReviewDraftPage(
            page_index=index,
            disposition=(
                ReviewDraftDisposition.SOURCE_REVIEW_BLOCKED
                if index == selected_page
                else ReviewDraftDisposition.TRANSLATED_PROOF
            ),
            selected_artifact=(
                f"pages/p{index + 1:04d}/source-300dpi.png"
                if index == selected_page
                else f"full-book/pages/page-{index + 1:04d}/proof.pdf"
            ),
            selected_sha256=(
                selected_image_sha256 if index == selected_page else "f" * 64
            ),
            blocked_region_ids=((REGION_ID,) if index == selected_page else ()),
            blocked_categories=(("terminology",) if index == selected_page else ()),
            geometry=geometry(index),
        )
        for index in range(page_count)
    )
    manifest = ReviewDraftManifest(
        document_id=DOCUMENT_ID,
        source_artifact="source.pdf",
        source_sha256=DOCUMENT_ID,
        document_manifest="manifest.json",
        document_manifest_sha256="1" * 64,
        render_manifest="render-300dpi.json",
        render_manifest_sha256="2" * 64,
        review_queue="full-book/review-queue.json",
        review_queue_sha256=queue_sha256,
        page_count=page_count,
        pages=pages,
        review_draft_pdf=("full-book/review-draft/book.REVIEW-DRAFT.NOT-ACCEPTED.pdf"),
        review_draft_pdf_sha256="3" * 64,
    )
    atomic_write_json(
        root / "full-book" / "review-draft" / REVIEW_DRAFT_MANIFEST_NAME,
        manifest,
    )


def _run(
    tmp_path: Path,
    *,
    page_count: int = 114,
    selected_page: int = 57,
    evidence: bool = True,
    draft: bool = True,
) -> tuple[Path, ReviewQueue, ReviewQueueItem, TranslationArtifact | None]:
    root = tmp_path / "run"
    root.mkdir()
    (root / "source.pdf").write_bytes(SOURCE_BYTES)
    selected_label = f"p{selected_page + 1:04d}"
    image_path = root / "pages" / selected_label / "source-300dpi.png"
    image_sha256 = hashlib.sha256(b"selected source image").hexdigest()
    translation: TranslationArtifact | None = None
    ocr_path = root / "pages" / selected_label / "ocr" / "yomitoku.json"
    if evidence:
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(b"selected source image")
        image_sha256 = sha256_file(image_path)
        atomic_write_json(
            ocr_path,
            _ocr_page(
                selected_page,
                image_sha256=image_sha256,
                text="山折り",
                region_id=REGION_ID,
            ),
        )
        translation = _translation(selected_page, image_sha256)
        atomic_write_json(
            root / "full-book" / "translation" / f"{selected_label}.translation.json",
            translation,
        )
        atomic_write_json(
            root / "full-book" / "review" / f"{selected_label}.scorecard.json",
            _scorecard(translation),
        )
        for neighbor in (selected_page - 1, selected_page + 1):
            if 0 <= neighbor < page_count:
                atomic_write_json(
                    root / "pages" / f"p{neighbor + 1:04d}" / "ocr" / "yomitoku.json",
                    _ocr_page(
                        neighbor,
                        image_sha256=f"{neighbor + 1:064x}",
                        text=f"neighbor page {neighbor + 1}",
                    ),
                )
    evidence_sha256 = sha256_file(ocr_path) if evidence else "4" * 64
    item = ReviewQueueItem(
        priority=ReviewPriority.P2,
        category=ReviewCategory.TERMINOLOGY,
        action=ReviewAction.CONFIRM_TERMINOLOGY,
        page_index=selected_page,
        region_id=REGION_ID,
        reading_order=0,
        rationale="Confirm the fold term.",
        evidence=(
            ReviewEvidence(
                artifact=f"pages/{selected_label}/ocr/yomitoku.json",
                detail="canonical primary OCR",
                sha256=evidence_sha256,
            ),
        ),
    )
    counts = ReviewQueueCounts(
        by_priority={
            ReviewPriority.P0: 0,
            ReviewPriority.P1: 0,
            ReviewPriority.P2: 1,
            ReviewPriority.P3: 0,
        },
        by_category={ReviewCategory.TERMINOLOGY: 1},
        by_region_disposition={},
    )
    queue = ReviewQueue(
        document_id=DOCUMENT_ID,
        generated_at=NOW,
        status=ReviewQueueStatus.OPEN,
        include_informational=False,
        page_count=page_count,
        reviewed_pages=tuple(range(page_count)),
        ledger=ReviewQueueSource(artifact="full_book.ledger.json", sha256="5" * 64),
        counts=counts,
        items=(item,),
    )
    queue_path = root / "full-book" / "review-queue.json"
    atomic_write_json(queue_path, queue)
    if evidence and draft:
        _review_draft(
            root,
            page_count=page_count,
            selected_page=selected_page,
            queue_sha256=sha256_file(queue_path),
            selected_image_sha256=image_sha256,
        )
    return root, queue, item, translation


def _revision(translation: TranslationArtifact) -> TranslationRevisionFile:
    return TranslationRevisionFile(
        source_request_sha256=translation.request_sha256,
        reviewer_model="human-editor",
        reviewer_provider=None,
        reviewer="reviewer@example.test",
        reviewed_at=NOW,
        accepted_region_ids=[REGION_ID],
        revisions=[],
    )


def _book_decision(page_count: int, **updates: object) -> BookDecisionFile:
    values: dict[str, object] = {
        "document_id": DOCUMENT_ID,
        "reviewer": "reviewer@example.test",
        "reviewed_at": NOW,
        "page_indexes": tuple(range(page_count)),
        "layout_revisions": (),
        "residue_waivers": (),
        "notes": "Complete source-page review.",
    }
    values.update(updates)
    return BookDecisionFile(**values)


def _glossary(document_id: str = DOCUMENT_ID) -> GlossaryArtifact:
    return GlossaryArtifact(
        document_id=document_id,
        glossary_version="reviewed-v1",
        reviewer="reviewer@example.test",
        reviewed_at=NOW,
        entries=[],
    )


def _envelope(artifact: BaseModel, expected: str | None = None) -> dict[str, object]:
    return {
        "expected_sha256": expected,
        "artifact": artifact.model_dump(mode="json"),
    }


def test_build_review_state_projects_114_pages_region_and_explicit_fallback(
    tmp_path: Path,
) -> None:
    root, _, item, _ = _run(tmp_path)

    state = build_review_state(root, 57)

    assert state["schema_version"] == 1
    assert state["document_id"] == DOCUMENT_ID
    assert state["page_count"] == 114
    assert len(state["pages"]) == 114
    assert state["queue"]["items"][0]["finding_id"] == review_finding_id(item)
    selected = state["selected_page"]
    assert selected["page_index"] == 57
    assert selected["source_fallback"]["status"] == "source_fallback"
    assert selected["source_fallback"]["active"] is True
    assert selected["source_fallback"]["explicit"] is True
    assert selected["source_fallback"]["selected_artifact"]["exists"] is True
    assert selected["evidence"]["ocr"]["status"] == "available"
    assert selected["evidence"]["translation"]["status"] == "available"
    assert selected["evidence"]["review"]["status"] == "missing"
    assert selected["evidence"]["proof_audit"]["status"] == "missing"
    assert [neighbor["text"] for neighbor in selected["neighboring_ocr"]] == [
        "neighbor page 57",
        "neighbor page 59",
    ]
    region = selected["regions"][0]
    assert region["region_id"] == REGION_ID
    assert region["ocr"] == "山折り"
    assert region["source"] == "山折り"
    assert region["english"] == "Mountain-fold."
    assert region["box"] == {"left": 0.1, "top": 0.2, "right": 0.8, "bottom": 0.4}
    assert region["scorecard"]["disposition"] == "accepted"
    assert region["queue_items"][0]["decision_evidence"] == [
        entry.model_dump(mode="json") for entry in review_finding_evidence(item) or ()
    ]
    assert str(root) not in json.dumps(state)


def test_review_state_follows_verification_artifacts_bound_by_vision_stage(
    tmp_path: Path,
) -> None:
    root, _, _, translation = _run(
        tmp_path,
        page_count=1,
        selected_page=0,
        draft=False,
    )
    assert translation is not None
    paths = book_page_paths(root, 0)
    verification_dir = paths.vision_semantic_dir / "verification-1"
    review_path = verification_dir / "p0001.review.json"
    revision_path = verification_dir / "p0001.revisions.json"
    reviewed_path = verification_dir / "p0001.reviewed.json"
    scorecard_path = verification_dir / "p0001.scorecard.json"
    vision_report_path = paths.vision_corrective_report_json
    atomic_write_json(review_path, {"status": "verification"})
    atomic_write_json(revision_path, {"status": "verification"})
    verified_result = translation.result.model_copy(
        update={
            "results": [
                translation.result.results[0].model_copy(
                    update={"english": "Verified mountain fold."}
                )
            ]
        }
    )
    verified_translation = translation.model_copy(update={"result": verified_result})
    atomic_write_json(reviewed_path, verified_translation)
    atomic_write_json(scorecard_path, _scorecard(verified_translation))
    atomic_write_json(vision_report_path, {"status": "verification"})
    atomic_write_json(
        paths.vision_corrective_stage_json,
        BookVisionCorrectiveStageArtifact(
            document_id=DOCUMENT_ID,
            page_index=0,
            vision_report=vision_report_path.relative_to(root).as_posix(),
            vision_report_sha256=sha256_file(vision_report_path),
            semantic_review=review_path.relative_to(root).as_posix(),
            semantic_review_sha256=sha256_file(review_path),
            revision=revision_path.relative_to(root).as_posix(),
            revision_sha256=sha256_file(revision_path),
            reviewed_translation=reviewed_path.relative_to(root).as_posix(),
            reviewed_translation_sha256=sha256_file(reviewed_path),
            scorecard=scorecard_path.relative_to(root).as_posix(),
            scorecard_sha256=sha256_file(scorecard_path),
            needs_review=0,
        ),
    )

    state = build_review_state(root, page_index=0)

    assert state["selected_page"]["regions"][0]["english"] == (
        "Verified mountain fold."
    )
    artifacts = state["selected_page"]["artifacts"]
    assert artifacts["vision_reviewed_translation"]["path"].endswith(
        "/semantic-review/verification-1/p0001.reviewed.json"
    )


def test_projection_reports_missing_optional_evidence_without_inventing_fallback(
    tmp_path: Path,
) -> None:
    root, _, _, _ = _run(
        tmp_path, page_count=1, selected_page=0, evidence=False, draft=False
    )

    state = build_review_state(root)

    selected = state["selected_page"]
    assert selected["regions"] == []
    assert selected["neighboring_ocr"] == []
    assert selected["source_fallback"] == {
        "status": "manifest_missing",
        "active": None,
        "explicit": False,
        "disposition": None,
        "selected_artifact": None,
        "selected_sha256": None,
        "blocked_region_ids": [],
        "blocked_categories": [],
    }
    for name in ("ocr", "translation", "review", "proof_audit", "page_evidence"):
        assert selected["evidence"][name]["status"] == "missing"
        assert selected["evidence"][name]["data"] is None


def test_canonical_writes_read_back_and_leave_non_decision_bytes_unchanged(
    tmp_path: Path,
) -> None:
    root, queue, item, translation = _run(
        tmp_path, page_count=3, selected_page=1, draft=False
    )
    assert translation is not None
    protected = [
        root / "source.pdf",
        root / "full-book" / "review-queue.json",
        root / "pages" / "p0002" / "ocr" / "yomitoku.json",
        root / "full-book" / "translation" / "p0002.translation.json",
    ]
    before = {path: path.read_bytes() for path in protected}

    revision = _revision(translation)
    revision_result = put_translation_revision(root, 1, _envelope(revision))
    book = _book_decision(queue.page_count)
    book_result = put_book_decision(root, _envelope(book))
    glossary = _glossary()
    glossary_result = put_glossary(root, _envelope(glossary))
    evidence = review_finding_evidence(item)
    assert evidence is not None
    review_decision = ReviewDecisionFile(
        document_id=DOCUMENT_ID,
        updated_at=NOW,
        decisions=(
            ReviewFindingDecision(
                finding_id=review_finding_id(item),
                page_index=item.page_index,
                category=item.category,
                stage=item.stage,
                region_id=item.region_id,
                action=ReviewDecisionAction.REJECTED,
                reviewer="reviewer@example.test",
                decided_at=NOW,
                reason="The persisted translation already uses the accepted term.",
                evidence=evidence,
            ),
        ),
    )
    decisions_result = put_review_decisions(root, _envelope(review_decision))

    assert revision_result["path"] == "full-book/review/p0002.revisions.json"
    assert book_result["path"] == "full-book/book.decision.json"
    assert glossary_result["path"] == "glossary/accepted.json"
    assert decisions_result["path"] == "full-book/review-decisions.json"
    for result in (
        revision_result,
        book_result,
        glossary_result,
        decisions_result,
    ):
        persisted = root / result["path"]
        assert result["artifact_sha256"] == sha256_file(persisted)
        assert result["artifact"] == json.loads(persisted.read_text(encoding="utf-8"))
    assert (
        TranslationRevisionFile.model_validate_json(
            (root / revision_result["path"]).read_bytes()
        )
        == revision
    )
    assert (
        BookDecisionFile.model_validate_json((root / book_result["path"]).read_bytes())
        == book
    )
    assert (
        GlossaryArtifact.model_validate_json(
            (root / glossary_result["path"]).read_bytes()
        )
        == glossary
    )
    assert read_review_decisions(root / decisions_result["path"]) == review_decision
    assert {path: path.read_bytes() for path in protected} == before


def test_null_absent_precondition_and_stale_digest_conflict(tmp_path: Path) -> None:
    root, _, _, _ = _run(tmp_path, page_count=1, selected_page=0, draft=False)
    glossary = _glossary()

    first = put_glossary(root, _envelope(glossary, None))
    with pytest.raises(ReviewEditorConflict) as absent_conflict:
        put_glossary(root, _envelope(glossary, None))
    assert absent_conflict.value.current_sha256 == first["artifact_sha256"]

    with pytest.raises(ReviewEditorConflict) as stale_conflict:
        put_glossary(root, _envelope(glossary, "0" * 64))
    assert stale_conflict.value.current_sha256 == first["artifact_sha256"]


def test_unknown_fields_and_identity_request_coverage_region_evidence_are_rejected(
    tmp_path: Path,
) -> None:
    root, queue, _, translation = _run(
        tmp_path, page_count=2, selected_page=0, draft=False
    )
    assert translation is not None

    unknown_glossary = _glossary().model_dump(mode="json")
    unknown_glossary["caller_path"] = "/tmp/escape.json"
    with pytest.raises(ReviewEditorValidationError):
        put_glossary(
            root,
            {"expected_sha256": None, "artifact": unknown_glossary},
        )
    with pytest.raises(ReviewEditorValidationError, match="document identity"):
        put_glossary(root, _envelope(_glossary("9" * 64)))

    wrong_request = _revision(translation).model_copy(
        update={"source_request_sha256": "8" * 64}
    )
    with pytest.raises(ReviewEditorValidationError, match="source request"):
        put_translation_revision(root, 0, _envelope(wrong_request))
    incomplete = _revision(translation).model_copy(
        update={"accepted_region_ids": [], "revisions": []}
    )
    with pytest.raises(ReviewEditorValidationError, match="coverage"):
        put_translation_revision(root, 0, _envelope(incomplete))

    unknown_region = PacketLayoutRevision(
        page_index=0,
        region_id="unknown-region",
        replacement_box=NormalizedBox(left=0.1, top=0.1, right=0.5, bottom=0.3),
        reason="Move this translated label.",
    )
    with pytest.raises(ReviewEditorValidationError, match="unknown OCR region"):
        put_book_decision(
            root,
            _envelope(
                _book_decision(queue.page_count, layout_revisions=(unknown_region,))
            ),
        )
    waiver = PacketResidueWaiver(
        page_index=0,
        region_id=REGION_ID,
        evidence_path="full-book/post-clean/page-0001/yomitoku.json",
        evidence_sha256="7" * 64,
        reason="Reviewed source label is intentional.",
    )
    with pytest.raises(ReviewEditorValidationError, match="page evidence"):
        put_book_decision(
            root,
            _envelope(_book_decision(queue.page_count, residue_waivers=(waiver,))),
        )

    wrong_page = translation.model_copy(update={"page_index": 1})
    atomic_write_json(
        root / "full-book" / "translation" / "p0001.translation.json",
        wrong_page,
    )
    with pytest.raises(ReviewEditorValidationError, match="wrong identity"):
        put_translation_revision(root, 0, _envelope(_revision(wrong_page)))
    assert not (root / "full-book" / "review" / "p0001.revisions.json").exists()
    assert not (root / "full-book" / "book.decision.json").exists()
    assert not (root / "glossary" / "accepted.json").exists()


def test_review_decision_requires_exact_current_evidence(tmp_path: Path) -> None:
    root, _, item, _ = _run(tmp_path, page_count=1, selected_page=0, draft=False)
    evidence = review_finding_evidence(item)
    assert evidence is not None
    stale_evidence = tuple(
        entry.model_copy(update={"sha256": "0" * 64}) for entry in evidence
    )
    artifact = ReviewDecisionFile(
        document_id=DOCUMENT_ID,
        updated_at=NOW,
        decisions=(
            ReviewFindingDecision(
                finding_id=review_finding_id(item),
                page_index=item.page_index,
                category=item.category,
                stage=item.stage,
                region_id=item.region_id,
                action=ReviewDecisionAction.REJECTED,
                reviewer="reviewer@example.test",
                decided_at=NOW,
                reason="Reviewed against this exact finding.",
                evidence=stale_evidence,
            ),
        ),
    )

    with pytest.raises(ReviewEditorValidationError, match="evidence"):
        put_review_decisions(root, _envelope(artifact))
    assert not (root / "full-book" / "review-decisions.json").exists()


def test_projection_rejects_malformed_authoritative_decision(tmp_path: Path) -> None:
    root, _, _, _ = _run(tmp_path, page_count=1, selected_page=0, draft=False)
    destination = root / "full-book" / "book.decision.json"
    destination.write_text(
        json.dumps(
            {
                **_book_decision(1).model_dump(mode="json"),
                "unknown": True,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ReviewEditorValidationError, match="book decision"):
        build_review_state(root)


def _ledger_run(root: Path) -> tuple[Path, ReviewQueue]:
    """Write one derivable two-page run: one OCR dispute and one P0 blocker."""

    root.mkdir()
    (root / "source.pdf").write_bytes(SOURCE_BYTES)
    image = root / "pages" / "p0001" / "source-300dpi.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"page one image")
    image_sha256 = sha256_file(image)
    ocr_dir = root / "pages" / "p0001" / "ocr"
    primary_path = ocr_dir / "yomitoku.json"
    atomic_write_json(
        primary_path,
        _ocr_page(
            0, image_sha256=image_sha256, text=PRIMARY_TEXT, region_id="p0001-r0001"
        ),
    )
    atomic_write_json(
        ocr_dir / "paddle.json",
        _ocr_page(
            0, image_sha256=image_sha256, text=SECONDARY_TEXT, region_id="p0001-r0001"
        ),
    )
    config_sha256 = hashlib.sha256(b"ocr-config").hexdigest()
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
                        stage=BookStage.OCR,
                        state=StageState.COMPLETE,
                        attempts=1,
                        updated_at=NOW,
                        input_identity=hashlib.sha256(b"ocr-input").hexdigest(),
                        config_identity=config_sha256,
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
    queue = build_review_queue(root, clock=lambda: NOW)
    write_review_queue(review_queue_path(root), queue)
    return root, queue


def _adjudication_decision(
    item: ReviewQueueItem, binding: dict[str, object], **updates: object
) -> ReviewDecisionFile:
    adjudication = {
        "resolution": OCRTextResolution.PRIMARY,
        "primary_backend": binding["primary_backend"],
        "secondary_backend": binding["secondary_backend"],
        "primary_text": binding["primary_text"],
        "secondary_text": binding["secondary_text"],
        "selected_text": binding["primary_text"],
    }
    adjudication.update(updates)
    evidence = review_finding_evidence(item)
    assert evidence is not None
    return ReviewDecisionFile(
        document_id=DOCUMENT_ID,
        updated_at=NOW,
        decisions=(
            ReviewFindingDecision(
                finding_id=review_finding_id(item),
                page_index=item.page_index,
                category=item.category,
                stage=item.stage,
                region_id=item.region_id,
                action=ReviewDecisionAction.ADJUDICATED,
                reviewer="reviewer@example.test",
                decided_at=NOW,
                reason="Adopted the primary backend reading against the source crop.",
                evidence=evidence,
                ocr_adjudication=OCRTextAdjudication(**adjudication),
            ),
        ),
    )


def test_absent_decision_template_writes_and_rebuilds_the_queue_immediately(
    tmp_path: Path,
) -> None:
    root, queue = _ledger_run(tmp_path / "run")
    dispute = next(
        item for item in queue.items if item.category is ReviewCategory.OCR_DISAGREEMENT
    )
    blocker = next(item for item in queue.items if item.priority is ReviewPriority.P0)
    queue_path = review_queue_path(root)
    protected = {
        path: path.read_bytes()
        for path in (
            root / "source.pdf",
            root / "pages" / "p0001" / "ocr" / "yomitoku.json",
            root / "pages" / "p0001" / "ocr" / "paddle.json",
            root / LEDGER_ARTIFACT_NAME,
        )
    }

    state = build_review_state(root, 0)
    editable = state["editable"]["review_decisions"]
    assert editable["sha256"] is None
    assert editable["artifact"] is None
    template = editable["template"]
    assert ReviewDecisionFile.model_validate_json(json.dumps(template)).decisions == ()
    binding = next(
        item["ocr_adjudication"]
        for item in state["selected_page"]["queue_items"]
        if item["finding_id"] == review_finding_id(dispute)
    )
    assert binding["supported"] is True
    assert binding["primary_backend"] == "yomitoku"
    assert binding["primary_text"] == PRIMARY_TEXT
    assert binding["secondary_text"] == SECONDARY_TEXT

    result = put_review_decisions(root, {"expected_sha256": None, "artifact": template})
    assert result["queue"]["rebuilt"] is True
    assert result["queue"]["counts"]["suppressed_by_decision"] == 0

    decided = _adjudication_decision(dispute, binding)
    result = put_review_decisions(root, _envelope(decided, result["artifact_sha256"]))
    assert result["queue"]["rebuilt"] is True
    assert result["queue"]["sha256"] == sha256_file(queue_path)
    assert result["queue"]["counts"]["suppressed_by_decision"] == 1
    rebuilt = read_review_queue(queue_path)
    assert [item.category for item in rebuilt.items] == [blocker.category]
    assert build_review_state(root, 0)["queue_counts"]["by_category"] == {
        blocker.category.value: 1
    }
    assert {path: path.read_bytes() for path in protected} == protected


def test_p0_and_inexact_ocr_adjudications_cannot_persist(tmp_path: Path) -> None:
    root, queue = _ledger_run(tmp_path / "run")
    dispute = next(
        item for item in queue.items if item.category is ReviewCategory.OCR_DISAGREEMENT
    )
    blocker = next(item for item in queue.items if item.priority is ReviewPriority.P0)
    binding = next(
        item["ocr_adjudication"]
        for item in build_review_state(root, 0)["selected_page"]["queue_items"]
        if item["finding_id"] == review_finding_id(dispute)
    )
    blocker_evidence = review_finding_evidence(blocker)
    assert blocker_evidence is not None

    with pytest.raises(ValidationError, match="can only be confirmed"):
        ReviewFindingDecision(
            finding_id=review_finding_id(blocker),
            page_index=blocker.page_index,
            category=blocker.category,
            stage=blocker.stage,
            region_id=blocker.region_id,
            action=ReviewDecisionAction.WAIVED,
            reviewer="reviewer@example.test",
            decided_at=NOW,
            reason="Trying to waive a book blocker.",
            evidence=blocker_evidence,
        )

    invented = _adjudication_decision(
        dispute,
        binding,
        primary_text="発明された読み",
        selected_text="発明された読み",
    )
    with pytest.raises(ReviewEditorValidationError, match="exact disputed backend"):
        put_review_decisions(root, _envelope(invented))
    assert not (root / "full-book" / "review-decisions.json").exists()

    exact = _adjudication_decision(dispute, binding)
    closed = put_review_decisions(root, _envelope(exact))
    assert closed["queue"]["counts"]["suppressed_by_decision"] == 1
    secondary = root / "pages" / "p0001" / "ocr" / "paddle.json"
    secondary.write_text(
        secondary.read_text(encoding="utf-8").replace(SECONDARY_TEXT, "山谷り"),
        encoding="utf-8",
    )

    # The decision is now stale, not malformed: the review surface stays readable
    # and the next rebuild reopens the finding instead of closing it silently.
    assert build_review_state(root, 0)["selected_page"]["page_index"] == 0
    reopened = build_review_queue(root, clock=lambda: NOW)
    assert reopened.counts.suppressed_by_decision == 0
    assert {item.category for item in reopened.items} == {
        dispute.category,
        blocker.category,
    }


def test_historical_review_decision_is_immutable_but_not_suppression_evidence(
    tmp_path: Path,
) -> None:
    root, queue = _ledger_run(tmp_path / "run")
    dispute = next(
        item for item in queue.items if item.category is ReviewCategory.OCR_DISAGREEMENT
    )
    blocker = next(item for item in queue.items if item.priority is ReviewPriority.P0)
    dispute_evidence = review_finding_evidence(dispute)
    assert dispute_evidence is not None
    historical = ReviewFindingDecision(
        finding_id=review_finding_id(dispute),
        page_index=dispute.page_index,
        category=dispute.category,
        stage=dispute.stage,
        region_id=dispute.region_id,
        action=ReviewDecisionAction.REJECTED,
        reviewer="reviewer@example.test",
        decided_at=NOW,
        reason="The secondary reading is an OCR error.",
        evidence=dispute_evidence,
    )
    original = ReviewDecisionFile(
        document_id=DOCUMENT_ID,
        updated_at=NOW,
        decisions=(historical,),
    )

    closed = put_review_decisions(root, _envelope(original))
    assert closed["queue"]["counts"]["suppressed_by_decision"] == 1
    current = read_review_queue(review_queue_path(root))
    assert review_finding_id(dispute) not in {
        review_finding_id(item) for item in current.items
    }

    secondary = root / "pages" / "p0001" / "ocr" / "paddle.json"
    secondary.write_text(
        secondary.read_text(encoding="utf-8").replace(SECONDARY_TEXT, "山谷り"),
        encoding="utf-8",
    )
    changed_digest = sha256_file(secondary)
    rebound_evidence = tuple(
        entry.model_copy(update={"sha256": changed_digest})
        if entry.artifact.endswith("/paddle.json")
        else entry
        for entry in historical.evidence
    )
    later_at = NOW.replace(hour=13)
    altered_history = (
        historical.model_copy(update={"reason": "Changed after the finding closed."}),
        historical.model_copy(update={"action": ReviewDecisionAction.WAIVED}),
        historical.model_copy(update={"evidence": rebound_evidence}),
    )
    for altered in altered_history:
        candidate = ReviewDecisionFile(
            document_id=DOCUMENT_ID,
            updated_at=later_at,
            decisions=(altered,),
        )
        with pytest.raises(ReviewEditorValidationError, match="prior finding"):
            put_review_decisions(
                root,
                _envelope(candidate, closed["artifact_sha256"]),
            )

    blocker_evidence = review_finding_evidence(blocker)
    assert blocker_evidence is not None
    inexact_blocker = ReviewFindingDecision(
        finding_id=review_finding_id(blocker),
        page_index=blocker.page_index,
        category=blocker.category,
        stage=blocker.stage,
        region_id=blocker.region_id,
        action=ReviewDecisionAction.CONFIRMED,
        reviewer="reviewer@example.test",
        decided_at=later_at,
        reason="The producer blocker is still current.",
        evidence=tuple(
            entry.model_copy(update={"sha256": "0" * 64}) for entry in blocker_evidence
        ),
    )
    with pytest.raises(ReviewEditorValidationError, match="queue finding"):
        put_review_decisions(
            root,
            _envelope(
                ReviewDecisionFile(
                    document_id=DOCUMENT_ID,
                    updated_at=later_at,
                    decisions=tuple(
                        sorted(
                            (historical, inexact_blocker),
                            key=lambda decision: decision.order_key,
                        )
                    ),
                ),
                closed["artifact_sha256"],
            ),
        )

    later = original.model_copy(update={"updated_at": later_at})
    saved = put_review_decisions(
        root,
        _envelope(later, closed["artifact_sha256"]),
    )
    persisted = read_review_decisions(root / saved["path"])
    assert persisted.updated_at == later_at
    assert persisted.decisions == (historical,)
    assert saved["queue"]["counts"]["suppressed_by_decision"] == 0
    reopened = read_review_queue(review_queue_path(root))
    reopened_dispute = next(
        item
        for item in reopened.items
        if review_finding_id(item) == historical.finding_id
    )
    assert review_finding_evidence(reopened_dispute) != historical.evidence

    # Once the changed finding is current again, the historical snapshot no longer
    # receives the unmatched-history exception.
    with pytest.raises(ReviewEditorValidationError, match="queue finding"):
        put_review_decisions(
            root,
            _envelope(later, saved["artifact_sha256"]),
        )


def test_glossary_occurrence_and_human_revision_provenance_are_required(
    tmp_path: Path,
) -> None:
    root, _queue, _, translation = _run(
        tmp_path, page_count=2, selected_page=0, draft=False
    )
    assert translation is not None
    source = GlossarySource(page_index=0, region_id=REGION_ID, evidence_text="山折り")
    accepted = GlossaryEntry(
        source_term="山折り",
        english="Mountain fold",
        sources=[source],
        status="accepted",
    )
    unrelated = GlossaryEntry(
        source_term="谷折り", english="Valley fold", status="candidate"
    )
    override = GlossaryApplicabilityOverride(
        page_index=0,
        region_id=REGION_ID,
        source_term="山折り",
        decision="exclude",
        reviewer="reviewer@example.test",
        reviewed_at=NOW,
        reason="This step names a brand, not the fold.",
    )
    glossary = _glossary().model_copy(
        update={"entries": [accepted, unrelated], "applicability_overrides": [override]}
    )

    first = put_glossary(root, _envelope(glossary))
    assert first["artifact"]["entries"][1]["source_term"] == "谷折り"

    absent_term = accepted.model_copy(
        update={
            "source_term": "存在しない語",
            "sources": [source.model_copy(update={"evidence_text": "存在しない語"})],
        }
    )
    with pytest.raises(ReviewEditorValidationError, match="does not occur"):
        put_glossary(
            root,
            _envelope(
                glossary.model_copy(
                    update={
                        "entries": [accepted, absent_term],
                        "applicability_overrides": [override],
                    }
                ),
                first["artifact_sha256"],
            ),
        )
    wrong_region_override = override.model_copy(update={"region_id": "p0001-r9999"})
    with pytest.raises(ReviewEditorValidationError, match="unknown OCR region"):
        put_glossary(
            root,
            _envelope(
                glossary.model_copy(
                    update={"applicability_overrides": [wrong_region_override]}
                ),
                first["artifact_sha256"],
            ),
        )
    assert (
        GlossaryArtifact.model_validate_json(
            (root / "glossary" / "accepted.json").read_bytes()
        )
        == glossary
    )

    revision = _revision(translation)
    with pytest.raises(ReviewEditorValidationError, match="reviewer"):
        put_translation_revision(
            root,
            0,
            _envelope(
                revision.model_copy(update={"reviewer": None, "reviewed_at": None})
            ),
        )
    persisted = put_translation_revision(root, 0, _envelope(revision))
    with pytest.raises(ReviewEditorValidationError, match="model provenance"):
        put_translation_revision(
            root,
            0,
            _envelope(
                revision.model_copy(update={"reviewer_model": "another/model"}),
                persisted["artifact_sha256"],
            ),
        )


def test_residue_waiver_requires_the_exact_current_residue_evidence(
    tmp_path: Path,
) -> None:
    root, queue, _, _ = _run(tmp_path, page_count=1, selected_page=0, draft=False)
    post_clean = root / "full-book" / "post-clean" / "page-0001" / "yomitoku.json"
    post_clean.parent.mkdir(parents=True, exist_ok=True)
    post_clean.write_text('{"residue": "reviewed"}', encoding="utf-8")
    residue = PacketResidueEvidence(
        page_index=0,
        evidence_path=post_clean.relative_to(root).as_posix(),
        evidence_sha256=sha256_file(post_clean),
        residue_region_ids=(REGION_ID,),
    )
    atomic_write_json(
        root / "full-book" / "pages" / "page-0001" / "page.evidence.json",
        BookPageEvidence(
            document_id=DOCUMENT_ID,
            page_index=0,
            status=AuditStatus.FAIL,
            result=PacketPageResult(
                page_index=0,
                status=AuditStatus.FAIL,
                source_image="pages/p0001/source-300dpi.png",
                error="Japanese residue remains on the proof.",
            ),
            residue_evidence=residue,
            detail="Japanese residue remains on the proof.",
        ),
    )

    binding = build_review_state(root, 0)["selected_page"]["residue_waiver"]
    assert binding == {
        "supported": True,
        "page_index": 0,
        "evidence_path": residue.evidence_path,
        "evidence_sha256": residue.evidence_sha256,
        "region_ids": [REGION_ID],
        "error": None,
    }

    waiver = PacketResidueWaiver(
        page_index=0,
        region_id=REGION_ID,
        evidence_path=residue.evidence_path,
        evidence_sha256=residue.evidence_sha256,
        reason="Reviewed source label is intentional.",
    )
    persisted = put_book_decision(
        root,
        _envelope(_book_decision(queue.page_count, residue_waivers=(waiver,))),
    )
    assert persisted["artifact"]["residue_waivers"][0]["region_id"] == REGION_ID
    assert "queue" not in persisted

    post_clean.write_text('{"residue": "changed"}', encoding="utf-8")
    with pytest.raises(ReviewEditorValidationError, match="missing or stale"):
        put_book_decision(
            root,
            _envelope(
                _book_decision(queue.page_count, residue_waivers=(waiver,)),
                persisted["artifact_sha256"],
            ),
        )


def test_page_rerun_projection_uses_exact_fixed_pins_and_explicit_config(
    tmp_path: Path,
) -> None:
    root, _ = _ledger_run(tmp_path / "run")
    queue_digest = sha256_file(review_queue_path(root))
    ledger_digest = sha256_file(root / LEDGER_ARTIFACT_NAME)
    before_projection = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }

    state = build_review_state(root, 0)
    assert {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    } == before_projection
    rerun = state["selected_page"]["rerun"]
    plans = rerun["plans"]
    assert [plan["id"] for plan in plans] == [
        "apply_revision",
        "review",
        "proof",
        "apply_revision+proof",
        "review+proof",
    ]
    assert [plan["network_review"] for plan in plans] == [
        False,
        True,
        False,
        False,
        True,
    ]
    expected_actions = (
        (ReviewRerunAction.APPLY_REVISION,),
        (ReviewRerunAction.REVIEW,),
        (ReviewRerunAction.PROOF,),
        (ReviewRerunAction.APPLY_REVISION, ReviewRerunAction.PROOF),
        (ReviewRerunAction.REVIEW, ReviewRerunAction.PROOF),
    )
    for plan, actions in zip(plans, expected_actions, strict=True):
        assert plan["actions"] == [action.value for action in actions]
        assert plan["expected_queue_sha256"] == queue_digest
        assert plan["expected_ledger_sha256"] == ledger_digest
        assert plan["expected_inputs"] == [
            entry.model_dump(mode="json")
            for entry in page_rerun_inputs(root, 0, actions)
        ]
        assert plan["configured_inputs"] == [
            entry for entry in plan["expected_inputs"] if entry["sha256"] is not None
        ]
        assert plan["unavailable_inputs"] == [
            entry for entry in plan["expected_inputs"] if entry["sha256"] is None
        ]

    assert rerun["review_config"]["status"] == "unavailable"
    assert rerun["review_config"]["configured"] is False
    assert TEXT_REVIEW_CONFIG_RELATIVE_PATH in json.dumps(rerun)
    assert [plan["available"] for plan in plans] == [
        True,
        False,
        True,
        True,
        False,
    ]
    assert TEXT_REVIEW_CONFIG_RELATIVE_PATH in {
        entry["artifact"] for entry in plans[1]["unavailable_inputs"]
    }
    assert rerun["last_record"]["status"] == "absent"
    assert rerun["last_record"]["state"] is None

    atomic_write_json(
        root / TEXT_REVIEW_CONFIG_RELATIVE_PATH,
        TextReviewConfig(
            document_id=DOCUMENT_ID,
            review_model="fixture/network-review",
            review_prompt_version="review-v1",
            zdr=True,
            max_output_tokens=1024,
            max_regions_per_review_request=4,
            allow_unpriced_model=True,
            max_api_concurrency=1,
        ),
    )
    configured = build_review_state(root, 0)["selected_page"]["rerun"]
    assert configured["review_config"]["status"] == "configured"
    assert configured["review_config"]["configured"] is True
    assert configured["review_config"]["config"]["review_model"] == (
        "fixture/network-review"
    )
    assert all(plan["available"] for plan in configured["plans"])


def test_page_rerun_projection_reads_the_last_strict_persisted_record(
    tmp_path: Path,
) -> None:
    root, _ = _ledger_run(tmp_path / "run")
    input_artifact = ReviewRerunArtifact(
        artifact="full-book/review/p0001.revisions.json",
        sha256=None,
    )
    action = ReviewRerunActionRecord(
        action=ReviewRerunAction.APPLY_REVISION,
        stage=BookStage.REVISE,
        state=ReviewRerunState.NEEDS_REVIEW,
        started_at=NOW,
        updated_at=NOW,
        attempts=1,
        before=(input_artifact,),
        after=(input_artifact,),
        detail="The applied revision still contains unresolved regions.",
    )
    record = ReviewRerunRecord(
        rerun_id="9" * 64,
        document_id=DOCUMENT_ID,
        page_index=0,
        reviewer="Fixture reviewer",
        reason="Re-evaluate the persisted human revision.",
        requested_at=NOW,
        started_at=NOW,
        updated_at=NOW,
        expected_queue_sha256=sha256_file(review_queue_path(root)),
        expected_ledger_sha256=sha256_file(root / LEDGER_ARTIFACT_NAME),
        inputs=(input_artifact,),
        requested_actions=(ReviewRerunAction.APPLY_REVISION,),
        state=ReviewRerunState.NEEDS_REVIEW,
        actions=(action,),
        detail=action.detail,
    )
    record_path = review_rerun_record_path(root, 0)
    atomic_write_json(record_path, record)

    projected = build_review_state(root, 0)["selected_page"]["rerun"]["last_record"]
    assert projected["status"] == "persisted"
    assert projected["state"] == "needs_review"
    assert projected["artifact"]["path"] == record_path.relative_to(root).as_posix()
    assert projected["artifact"]["sha256"] == sha256_file(record_path)
    assert projected["record"] == record.model_dump(mode="json")


def test_interactive_repair_decision_requires_nonempty_feedback_and_exact_scope() -> (
    None
):
    binding = ReviewRerunPinnedArtifact(
        artifact="full-book/repair/session.json",
        sha256="a" * 64,
    )
    with pytest.raises(ValidationError):
        RepairProposalDecisionRequest(
            proposal=binding,
            session=binding,
            disposition="reject",
            reviewer="reviewer",
            feedback="",
            requested_at=datetime.now(UTC),
        )
    with pytest.raises(ValidationError):
        RepairProposalDecisionRequest(
            proposal=binding,
            session=binding,
            disposition="reject",
            approval_scope="independent_piece",
            approved_piece="translation_revision",
            reviewer="reviewer",
            feedback="preserve the IN marker",
            requested_at=datetime.now(UTC),
        )
