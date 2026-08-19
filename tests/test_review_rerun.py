from __future__ import annotations

import hashlib
import http.client
import io
import json
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pypdf import PdfWriter

from origami_pdf.book_workflow import BookWorkflowConfig, book_page_paths
from origami_pdf.dashboard import create_run_server
from origami_pdf.full_book import (
    LEDGER_ARTIFACT_NAME,
    BookStage,
    FullBookLedger,
    FullBookRunSpec,
    PageLedger,
    StageConfiguration,
    StageEntry,
    StageOutcomeStatus,
    StageState,
    page_input_identity,
    read_ledger,
    stage_config_identity,
    write_ledger,
)
from origami_pdf.manifest import atomic_write_json
from origami_pdf.ocr.models import BackendMetadata, OCRPage, OCRRegion
from origami_pdf.rendering.audit import AuditCheck, AuditReport, AuditStatus
from origami_pdf.rendering.book import (
    BookDecisionFile,
    BookError,
    BookPageEvidence,
    finalize_book,
)
from origami_pdf.rendering.packet import PacketPageResult
from origami_pdf.review_editor import ReviewEditorBusy, put_translation_revision
from origami_pdf.review_queue import (
    build_review_queue,
    read_review_queue,
    review_queue_path,
    write_review_queue,
)
from origami_pdf.review_rerun import (
    REPAIR_ACTION_SEQUENCES,
    ReviewRerunAction,
    ReviewRerunBusy,
    ReviewRerunConflict,
    ReviewRerunPinnedArtifact,
    ReviewRerunRecord,
    ReviewRerunRequest,
    ReviewRerunState,
    ReviewRerunUnavailable,
    ReviewRerunValidationError,
    ReviewRerunVisionExecution,
    ReviewRerunVisionObservation,
    TextReviewConfig,
    page_rerun_inputs,
    read_review_rerun_record,
    read_review_rerun_request,
    review_rerun_record_path,
    review_rerun_staging_dir,
    run_page_rerun,
)
from origami_pdf.run import sha256_file
from origami_pdf.run_request import PrivacySettings, RunRequest, run_request_path
from origami_pdf.translation.corrective_vision import VisionCorrectiveConfig
from origami_pdf.translation.glossary import GlossaryArtifact
from origami_pdf.translation.models import (
    TranslationBatchResult,
    TranslationResult,
    TranslatorProvenance,
)
from origami_pdf.translation.revisions import (
    TranslationRevisionEntry,
    TranslationRevisionFile,
    apply_translation_revisions,
)
from origami_pdf.translation.scorecard import (
    RegionTranslationScore,
    TranslationCriterion,
    TranslationScorecard,
)
from origami_pdf.translation.vision import VisionCandidate
from origami_pdf.translation.workflow import TranslationArtifact

PAGE_COUNT = 2


def _source_pdf_bytes() -> bytes:
    output = io.BytesIO()
    writer = PdfWriter()
    for _ in range(PAGE_COUNT):
        writer.add_blank_page(width=612, height=792)
    writer.write(output)
    return output.getvalue()


SOURCE_BYTES = _source_pdf_bytes()
DOCUMENT_ID = hashlib.sha256(SOURCE_BYTES).hexdigest()
STARTED_AT = datetime(2026, 8, 15, 9, 0, tzinfo=UTC)
NOW = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
LATER = NOW + timedelta(hours=1)
REVIEWER = "reviewer@example.test"
BACKEND = BackendMetadata(name="fixture", version="1", device="cpu")
PROVENANCE = TranslatorProvenance(
    requested_model="fixture/model",
    resolved_model="fixture/model",
    provider="fixture",
    prompt_version="fixture-v1",
)
STAGES: tuple[BookStage, ...] = (
    BookStage.RENDER,
    BookStage.OCR,
    BookStage.TRANSLATE,
    BookStage.REVISE,
    BookStage.PROOF,
)


def region_id(page_index: int) -> str:
    return f"p{page_index + 1:04d}-r0001"


def _spec(stages: tuple[BookStage, ...] = STAGES) -> FullBookRunSpec:
    return FullBookRunSpec(
        document_id=DOCUMENT_ID,
        source_sha256=DOCUMENT_ID,
        page_count=PAGE_COUNT,
        stages=stages,
        stage_configs=tuple(
            StageConfiguration(
                stage=stage,
                adapter_id=f"fixture.{stage.value}",
                config_sha256=hashlib.sha256(stage.value.encode()).hexdigest(),
            )
            for stage in stages
        ),
        reference_pages=(0,),
    )


def _ocr_page(page_index: int, image_sha256: str) -> OCRPage:
    return OCRPage(
        document_id=DOCUMENT_ID,
        source_image_sha256=image_sha256,
        page_index=page_index,
        width_px=100,
        height_px=100,
        regions=(
            OCRRegion(
                region_id=region_id(page_index),
                page_index=page_index,
                polygon=((0.1, 0.2), (0.8, 0.2), (0.8, 0.4), (0.1, 0.4)),
                text="山折り",
                confidence=0.98,
                orientation="horizontal",
                reading_order=0,
                backend=BACKEND,
            ),
        ),
        backend=BACKEND,
    )


def _translation(page_index: int, image_sha256: str) -> TranslationArtifact:
    return TranslationArtifact(
        document_id=DOCUMENT_ID,
        source_image_sha256=image_sha256,
        request_sha256=hashlib.sha256(f"request-{page_index}".encode()).hexdigest(),
        zdr=True,
        model="fixture/model",
        prompt_version="fixture-v1",
        page_index=page_index,
        source_region_ids=[region_id(page_index)],
        result=TranslationBatchResult(
            requested_region_ids=[region_id(page_index)],
            results=[
                TranslationResult(
                    region_id=region_id(page_index),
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


def _accepted_revision(translation: TranslationArtifact) -> TranslationRevisionFile:
    return TranslationRevisionFile(
        source_request_sha256=translation.request_sha256,
        reviewer_model="human-editor",
        reviewer_provider=None,
        reviewer=REVIEWER,
        reviewed_at=NOW,
        accepted_region_ids=[region_id(translation.page_index)],
        revisions=[],
    )


def _revised_revision(
    translation: TranslationArtifact,
    *,
    english: str | None = "Valley-fold the paper.",
    disposition: str = "revised",
) -> TranslationRevisionFile:
    return TranslationRevisionFile(
        source_request_sha256=translation.request_sha256,
        reviewer_model="human-editor",
        reviewer_provider=None,
        reviewer=REVIEWER,
        reviewed_at=NOW,
        accepted_region_ids=[],
        revisions=[
            TranslationRevisionEntry(
                region_id=region_id(translation.page_index),
                english=english,
                disposition=disposition,
                severity="warning",
                category="translation",
                rationale="The reviewer corrected the fold direction.",
            )
        ],
    )


def _scorecard(translation: TranslationArtifact) -> TranslationScorecard:
    passed = TranslationCriterion(status="pass")
    return TranslationScorecard(
        document_id=translation.document_id,
        source_image_sha256=translation.source_image_sha256,
        source_request_sha256=translation.request_sha256,
        page_index=translation.page_index,
        requested_region_ids=[region_id(translation.page_index)],
        regions=[
            RegionTranslationScore(
                region_id=region_id(translation.page_index),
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
        reviewer=REVIEWER,
        reviewed_at=NOW,
    )


def _page_evidence(
    root: Path, page_index: int, *, status: AuditStatus
) -> BookPageEvidence:
    """Persist one page proof bundle exactly as `render_book_page_proof` would."""

    bundle = root / "full-book" / "pages" / f"page-{page_index + 1:04d}"
    bundle.mkdir(parents=True, exist_ok=True)
    proof_pdf = bundle / "proof.pdf"
    proof_pdf.write_bytes(f"%PDF-1.7 proof {page_index} {status.value}".encode())
    reference_pdf = bundle / "proof.source.pdf"
    reference_pdf.write_bytes(f"%PDF-1.7 reference {page_index}".encode())
    cleaned = bundle / "proof.cleaned.png"
    cleaned.write_bytes(f"cleaned {page_index}".encode())
    passing = status is AuditStatus.PASS
    report = AuditReport(
        status=status,
        checks=(
            AuditCheck(
                name="japanese_residue",
                status=status,
                blocking=True,
                message=(
                    "no Japanese residue remains"
                    if passing
                    else "Japanese residue remains in the proof"
                ),
            ),
        ),
    )
    artifact_path = bundle / "audit.json"
    atomic_write_json(artifact_path, report)
    paths = _page_paths(root, page_index)
    result = PacketPageResult(
        page_index=page_index,
        status=status,
        source_image=f"pages/p{page_index + 1:04d}/source-300dpi.png",
        source_image_sha256=sha256_file(paths["image"]),
        ocr_sha256=sha256_file(paths["ocr"]),
        translation_sha256=sha256_file(paths["reviewed"]),
        revision_sha256=sha256_file(paths["revision"]),
        scorecard_sha256=sha256_file(paths["scorecard"]),
        proof_artifact_json=str(artifact_path),
        output_pdf=str(proof_pdf) if passing else None,
        output_pdf_sha256=sha256_file(proof_pdf) if passing else None,
        source_reference_pdf=str(reference_pdf) if passing else None,
        cleaned_image=str(cleaned),
        audit=report,
        error=None if passing else "the page proof audit did not pass",
    )
    evidence = BookPageEvidence(
        document_id=DOCUMENT_ID,
        page_index=page_index,
        status=status,
        result=result,
        detected_region_ids=(region_id(page_index),),
        reviewed_translation=True,
        proof_pdf_sha256=sha256_file(proof_pdf),
        detail=None if passing else "the page proof audit did not pass",
    )
    atomic_write_json(bundle / "page.evidence.json", evidence)
    return evidence


def _page_paths(root: Path, page_index: int) -> dict[str, Path]:
    label = f"p{page_index + 1:04d}"
    book = root / "full-book"
    return {
        "image": root / "pages" / label / "source-300dpi.png",
        "ocr": root / "pages" / label / "ocr" / "yomitoku.json",
        "translation": book / "translation" / f"{label}.translation.json",
        "revision": book / "review" / f"{label}.revisions.json",
        "reviewed": book / "review" / f"{label}.reviewed.json",
        "scorecard": book / "review" / f"{label}.scorecard.json",
        "review": book / "review" / f"{label}.review.json",
        "evidence": book
        / "pages"
        / f"page-{page_index + 1:04d}"
        / "page.evidence.json",
    }


def _write_ledger(
    root: Path,
    *,
    stages: tuple[BookStage, ...] = STAGES,
    proof_state: StageState = StageState.PENDING,
) -> FullBookLedger:
    spec = _spec(stages)
    pages: list[PageLedger] = []
    for page_index in range(PAGE_COUNT):
        paths = _page_paths(root, page_index)
        outputs = {
            BookStage.RENDER: paths["image"],
            BookStage.OCR: paths["ocr"],
            BookStage.TRANSLATE: paths["translation"],
            BookStage.REVISE: paths["reviewed"],
            BookStage.PROOF: paths["evidence"],
        }
        identity = page_input_identity(spec, page_index)
        entries: list[StageEntry] = []
        for stage in stages:
            settled = stage is not BookStage.PROOF or proof_state is not (
                StageState.PENDING
            )
            if not settled:
                entries.append(
                    StageEntry(
                        stage=stage,
                        state=StageState.PENDING,
                        attempts=0,
                        updated_at=NOW,
                    )
                )
                continue
            output = outputs[stage]
            digest = sha256_file(output)
            state = proof_state if stage is BookStage.PROOF else StageState.COMPLETE
            entries.append(
                StageEntry(
                    stage=stage,
                    state=state,
                    attempts=1,
                    updated_at=NOW,
                    input_identity=identity,
                    config_identity=stage_config_identity(spec, stage),
                    output_artifact=output.relative_to(root).as_posix(),
                    output_sha256=digest,
                    detail=(
                        "the page proof audit did not pass"
                        if state is StageState.NEEDS_REVIEW
                        else None
                    ),
                )
            )
            identity = digest
        pages.append(PageLedger(page_index=page_index, stages=tuple(entries)))
    ledger = FullBookLedger(
        spec=spec, started_at=STARTED_AT, updated_at=NOW, pages=tuple(pages)
    )
    write_ledger(root / LEDGER_ARTIFACT_NAME, ledger)
    return ledger


def build_run(
    tmp_path: Path,
    *,
    stages: tuple[BookStage, ...] = STAGES,
    proof_state: StageState = StageState.PENDING,
    text_review_config: bool = False,
    glossary: bool = True,
    book_decision: bool = True,
) -> Path:
    """Write one complete two-page run whose ledger matches its artifacts."""

    root = tmp_path / "run"
    root.mkdir()
    (root / "source.pdf").write_bytes(SOURCE_BYTES)
    for page_index in range(PAGE_COUNT):
        paths = _page_paths(root, page_index)
        paths["image"].parent.mkdir(parents=True, exist_ok=True)
        paths["image"].write_bytes(f"page {page_index} image".encode())
        image_sha256 = sha256_file(paths["image"])
        atomic_write_json(paths["ocr"], _ocr_page(page_index, image_sha256))
        translation = _translation(page_index, image_sha256)
        atomic_write_json(paths["translation"], translation)
        atomic_write_json(paths["revision"], _accepted_revision(translation))
        apply_translation_revisions(
            paths["translation"], paths["revision"], paths["reviewed"]
        )
        atomic_write_json(paths["scorecard"], _scorecard(translation))
        if proof_state is not StageState.PENDING:
            _page_evidence(
                root,
                page_index,
                status=(
                    AuditStatus.PASS
                    if proof_state is StageState.COMPLETE
                    else AuditStatus.FAIL
                ),
            )
    if glossary:
        atomic_write_json(
            root / "glossary" / "accepted.json",
            GlossaryArtifact(
                document_id=DOCUMENT_ID,
                glossary_version="reviewed-v1",
                reviewer=REVIEWER,
                reviewed_at=NOW,
                entries=[],
            ),
        )
    if book_decision:
        atomic_write_json(
            root / "full-book" / "book.decision.json",
            BookDecisionFile(
                document_id=DOCUMENT_ID,
                reviewer=REVIEWER,
                reviewed_at=NOW,
                page_indexes=tuple(range(PAGE_COUNT)),
                notes="Complete source-page review.",
            ),
        )
    if text_review_config:
        write_text_review_config(root)
    _write_ledger(root, stages=stages, proof_state=proof_state)
    write_review_queue(
        review_queue_path(root), build_review_queue(root, clock=_at(NOW))
    )
    return root


def write_text_review_config(root: Path) -> None:
    atomic_write_json(
        root / "full-book" / "review" / "text-review.config.json",
        TextReviewConfig(
            document_id=DOCUMENT_ID,
            review_model="fixture/reviewer",
            review_prompt_version="review-v1",
            zdr=True,
            max_output_tokens=4096,
            max_regions_per_review_request=8,
        ),
    )


def _at(moment: datetime):
    return lambda: moment


def digests(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def sibling_digests(root: Path) -> dict[str, str]:
    """Every persisted byte that belongs to source page two."""

    return {
        name: digest
        for name, digest in digests(root).items()
        if "p0002" in name or "page-0002" in name
    }


def rerun_request(
    root: Path,
    page_index: int,
    actions: tuple[ReviewRerunAction, ...],
    **overrides: Any,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "page_index": page_index,
        "reviewer": REVIEWER,
        "reason": "Rerun page after editing its persisted revision.",
        "requested_at": NOW.isoformat(),
        "actions": [action.value for action in actions],
        "expected_queue_sha256": sha256_file(review_queue_path(root)),
        "expected_ledger_sha256": sha256_file(root / LEDGER_ARTIFACT_NAME),
        "expected_inputs": [
            entry.model_dump(mode="json")
            for entry in page_rerun_inputs(root, page_index, actions)
        ],
    }
    body.update(overrides)
    return body


def enable_vision_run(root: Path) -> None:
    stages = (
        BookStage.RENDER,
        BookStage.OCR,
        BookStage.TRANSLATE,
        BookStage.REVISE,
        BookStage.VISION_CORRECT,
        BookStage.PROOF,
    )
    ledger = read_ledger(root / LEDGER_ARTIFACT_NAME)
    pages = tuple(
        PageLedger(
            page_index=page.page_index,
            stages=tuple(
                StageEntry(
                    stage=BookStage.VISION_CORRECT,
                    state=StageState.PENDING,
                    attempts=0,
                    updated_at=NOW,
                )
                if stage is BookStage.VISION_CORRECT
                else next(entry for entry in page.stages if entry.stage is stage)
                for stage in stages
            ),
        )
        for page in ledger.pages
    )
    write_ledger(
        root / LEDGER_ARTIFACT_NAME,
        FullBookLedger(
            spec=_spec(stages),
            started_at=STARTED_AT,
            updated_at=NOW,
            pages=pages,
        ),
    )
    config = VisionCorrectiveConfig(
        candidate=VisionCandidate(
            model="fixture/vision",
            provider="fixture",
            endpoint_tag="fixture:vision",
            pricing_snapshot_utc="2026-08-18T00:00:00Z",
            input_usd_per_million_tokens=0.1,
            output_usd_per_million_tokens=0.2,
            internal_reasoning_usd_per_million_tokens=0.2,
            image_token_model="gemini3_fixed",
        ),
        zdr=True,
    )
    atomic_write_json(
        run_request_path(root),
        RunRequest(
            document_id=DOCUMENT_ID,
            source_sha256=DOCUMENT_ID,
            page_count=PAGE_COUNT,
            workflow=BookWorkflowConfig(
                reference_pages=(0,),
                vision_corrective=config,
            ),
            privacy=PrivacySettings(vision_upload_scope="crops"),
        ),
    )
    for page_index in range(PAGE_COUNT):
        review_path = book_page_paths(root, page_index).review_json
        if not review_path.is_file():
            atomic_write_json(
                review_path,
                {"page_index": page_index, "status": "fixture-reviewed"},
            )
    write_review_queue(
        review_queue_path(root), build_review_queue(root, clock=_at(NOW))
    )


def repair_rerun_request(
    root: Path,
    page_index: int,
    actions: tuple[ReviewRerunAction, ...],
) -> dict[str, Any]:
    session_path = root / "full-book" / "repair" / "session.json"
    proposal_path = (
        root
        / "full-book"
        / "repair"
        / "proposals"
        / f"p{page_index + 1:04d}.proposal.json"
    )
    atomic_write_json(session_path, {"schema_version": 1, "state": "running"})
    atomic_write_json(
        proposal_path,
        {"schema_version": 1, "page_index": page_index, "state": "applied"},
    )
    session = ReviewRerunPinnedArtifact(
        artifact=session_path.relative_to(root).as_posix(),
        sha256=sha256_file(session_path),
    )
    proposal = ReviewRerunPinnedArtifact(
        artifact=proposal_path.relative_to(root).as_posix(),
        sha256=sha256_file(proposal_path),
    )
    return {
        "schema_version": 2,
        "initiator": "repair_session",
        "repair_session": session.model_dump(mode="json"),
        "proposal": proposal.model_dump(mode="json"),
        "page_index": page_index,
        "reviewer": "repair-session",
        "reason": "Apply one strict repair proposal.",
        "requested_at": NOW.isoformat(),
        "actions": [action.value for action in actions],
        "expected_queue_sha256": sha256_file(review_queue_path(root)),
        "expected_ledger_sha256": sha256_file(root / LEDGER_ARTIFACT_NAME),
        "expected_inputs": [
            entry.model_dump(mode="json")
            for entry in page_rerun_inputs(
                root,
                page_index,
                actions,
                initiator="repair_session",
            )
        ],
    }


def fake_fresh_vision():
    def correct(
        ocr_json: Path,
        source_image: Path,
        reviewed_translation_json: Path,
        scorecard_json: Path,
        output_dir: Path,
        **kwargs: Any,
    ) -> ReviewRerunVisionExecution:
        run_root = output_dir.parents[2]
        assert kwargs["config"].candidate.model == "fixture/vision"
        assert all(
            path.is_file()
            for path in (
                ocr_json,
                source_image,
                reviewed_translation_json,
                scorecard_json,
            )
        )
        crop = output_dir / "crops" / "p0001-r0001.png"
        crop.parent.mkdir(parents=True, exist_ok=True)
        crop.write_bytes(b"fresh exact crop")
        observation = output_dir / "observations" / "p0001-r0001.json"
        atomic_write_json(
            observation,
            {"page_index": 0, "finding": "mountain fold confirmed"},
        )
        report = output_dir / "vision-corrective.report.json"
        atomic_write_json(
            report,
            {
                "page_index": 0,
                "input_sha256": sha256_file(crop),
                "observation_sha256": sha256_file(observation),
            },
        )
        input_binding = ReviewRerunPinnedArtifact(
            artifact=crop.relative_to(run_root).as_posix(),
            sha256=sha256_file(crop),
        )
        output_binding = ReviewRerunPinnedArtifact(
            artifact=observation.relative_to(run_root).as_posix(),
            sha256=sha256_file(observation),
        )
        return ReviewRerunVisionExecution(
            status=StageOutcomeStatus.COMPLETE,
            output_artifact=ReviewRerunPinnedArtifact(
                artifact=report.relative_to(run_root).as_posix(),
                sha256=sha256_file(report),
            ),
            observations=(
                ReviewRerunVisionObservation(
                    kind="crop",
                    input=input_binding,
                    output=output_binding,
                ),
            ),
        )

    return correct


def entry_for(root: Path, page_index: int, stage: BookStage) -> StageEntry:
    ledger = read_ledger(root / LEDGER_ARTIFACT_NAME)
    page = next(item for item in ledger.pages if item.page_index == page_index)
    return next(item for item in page.stages if item.stage is stage)


# --------------------------------------------------------------------------- #
# Injected adapters
# --------------------------------------------------------------------------- #


def fake_review_packet(needs_review: int = 0):
    """Return a review adapter that writes only into the directory it is given."""

    def review_packet(ocr_paths, translation_paths, *, output_dir: Path, **kwargs: Any):
        page_index = int(Path(ocr_paths[0]).parent.parent.name[1:]) - 1
        stem = f"p{page_index + 1:04d}"
        translation = TranslationArtifact.model_validate_json(
            Path(translation_paths[0]).read_text(encoding="utf-8")
        )
        revision = _revised_revision(translation, english="Model-reviewed fold.")
        atomic_write_json(output_dir / f"{stem}.revisions.json", revision)
        atomic_write_json(
            output_dir / f"{stem}.review.json", {"model": kwargs["model"]}
        )
        reviewed = apply_translation_revisions(
            Path(translation_paths[0]),
            output_dir / f"{stem}.revisions.json",
            output_dir / f"{stem}.reviewed.json",
        )
        atomic_write_json(
            output_dir / f"{stem}.scorecard.json", _scorecard(translation)
        )
        # A whole-book packet manifest is written beside the pages it reviewed;
        # a one-page rerun must keep that inside its own staging directory.
        atomic_write_json(
            output_dir / "packet.review-manifest.json", {"pages": [page_index]}
        )
        assert reviewed.page_index == page_index
        return SimpleNamespace(
            pages=[
                SimpleNamespace(
                    page_index=page_index,
                    review_path=f"{stem}.review.json",
                    review_sha256=sha256_file(output_dir / f"{stem}.review.json"),
                    revision_path=f"{stem}.revisions.json",
                    revision_sha256=sha256_file(output_dir / f"{stem}.revisions.json"),
                    reviewed_translation_path=f"{stem}.reviewed.json",
                    reviewed_translation_sha256=sha256_file(
                        output_dir / f"{stem}.reviewed.json"
                    ),
                    scorecard_path=f"{stem}.scorecard.json",
                    scorecard_sha256=sha256_file(output_dir / f"{stem}.scorecard.json"),
                    needs_review=needs_review,
                )
            ]
        )

    return review_packet


def fake_render_proof(status: AuditStatus):
    """Return a proof adapter that persists real page evidence, then reports it."""

    def render_proof(source_pdf, page, run_root, **kwargs: Any):
        root = Path(run_root)
        evidence = _page_evidence(root, page.page_index, status=status)
        bundle = f"full-book/pages/page-{page.page_index + 1:04d}"
        return SimpleNamespace(
            page_index=page.page_index,
            status=status,
            evidence=evidence,
            evidence_json=f"{bundle}/page.evidence.json",
            proof_artifact_json=f"{bundle}/audit.json",
            output_pdf=f"{bundle}/proof.pdf",
            post_clean_ocr_json=None,
            detail=None if status is AuditStatus.PASS else "raster residue remains",
        )

    return render_proof


def forbidden(label: str):
    def adapter(*args: Any, **kwargs: Any):
        raise AssertionError(f"{label} must not run")

    return adapter


# --------------------------------------------------------------------------- #
# apply_revision
# --------------------------------------------------------------------------- #


def test_apply_revision_is_deterministic_and_never_touches_a_sibling_page(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path)
    paths = _page_paths(root, 0)
    translation = TranslationArtifact.model_validate_json(
        paths["translation"].read_text(encoding="utf-8")
    )
    atomic_write_json(paths["revision"], _revised_revision(translation))
    sibling = sibling_digests(root)
    actions = (ReviewRerunAction.APPLY_REVISION,)

    first = run_page_rerun(
        root,
        0,
        rerun_request(root, 0, actions),
        review_packet=forbidden("semantic review"),
        render_proof=forbidden("page proof"),
        clock=_at(LATER),
    )
    reviewed_once = sha256_file(paths["reviewed"])
    second = run_page_rerun(
        root,
        0,
        rerun_request(root, 0, actions),
        review_packet=forbidden("semantic review"),
        render_proof=forbidden("page proof"),
        clock=_at(LATER),
    )

    assert first["record"]["state"] == ReviewRerunState.COMPLETE.value
    assert second["record"]["state"] == ReviewRerunState.COMPLETE.value
    # Applying the same persisted revision twice is byte-for-byte identical.
    assert sha256_file(paths["reviewed"]) == reviewed_once
    applied = TranslationArtifact.model_validate_json(
        paths["reviewed"].read_text(encoding="utf-8")
    )
    assert applied.result.results[0].english == "Valley-fold the paper."
    assert sibling_digests(root) == sibling


def test_apply_revision_settles_only_its_own_page_stage_and_refreshes_the_queue(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path)
    paths = _page_paths(root, 0)
    translation = TranslationArtifact.model_validate_json(
        paths["translation"].read_text(encoding="utf-8")
    )
    atomic_write_json(paths["revision"], _revised_revision(translation))
    before_queue = sha256_file(review_queue_path(root))
    sibling_before = entry_for(root, 1, BookStage.REVISE)

    result = run_page_rerun(
        root,
        0,
        rerun_request(root, 0, (ReviewRerunAction.APPLY_REVISION,)),
        clock=_at(LATER),
    )

    entry = entry_for(root, 0, BookStage.REVISE)
    assert entry.state is StageState.COMPLETE
    assert entry.attempts == 2
    assert entry.output_sha256 == sha256_file(paths["reviewed"])
    assert entry_for(root, 1, BookStage.REVISE) == sibling_before
    assert sha256_file(review_queue_path(root)) != before_queue
    assert result["record"]["queue_sha256"] == sha256_file(review_queue_path(root))
    assert read_review_queue(review_queue_path(root)).document_id == DOCUMENT_ID


def test_apply_revision_that_still_needs_review_never_reports_complete(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path)
    paths = _page_paths(root, 0)
    translation = TranslationArtifact.model_validate_json(
        paths["translation"].read_text(encoding="utf-8")
    )
    atomic_write_json(
        paths["revision"],
        _revised_revision(translation, english=None, disposition="needs_review"),
    )

    result = run_page_rerun(
        root,
        0,
        rerun_request(root, 0, (ReviewRerunAction.APPLY_REVISION,)),
        clock=_at(LATER),
    )

    assert result["record"]["state"] == ReviewRerunState.NEEDS_REVIEW.value
    assert entry_for(root, 0, BookStage.REVISE).state is StageState.NEEDS_REVIEW


# --------------------------------------------------------------------------- #
# review
# --------------------------------------------------------------------------- #


def test_missing_text_review_config_is_unavailable_before_any_mutation(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path, text_review_config=False)
    before = digests(root)
    request = rerun_request(root, 0, (ReviewRerunAction.REVIEW,))

    with pytest.raises(ReviewRerunUnavailable) as failure:
        run_page_rerun(
            root,
            0,
            request,
            review_packet=forbidden("semantic review"),
            clock=_at(LATER),
        )

    assert failure.value.missing == "full-book/review/text-review.config.json"
    assert digests(root) == before
    assert not review_rerun_record_path(root, 0).exists()


def test_missing_glossary_is_unavailable_before_any_mutation(tmp_path: Path) -> None:
    root = build_run(tmp_path, text_review_config=True, glossary=False)
    before = digests(root)

    with pytest.raises(ReviewRerunUnavailable) as failure:
        run_page_rerun(
            root,
            0,
            rerun_request(root, 0, (ReviewRerunAction.REVIEW,)),
            review_packet=forbidden("semantic review"),
            clock=_at(LATER),
        )

    assert failure.value.missing == "glossary/accepted.json"
    assert digests(root) == before


def test_review_promotes_only_this_page_and_isolates_the_packet_manifest(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path, text_review_config=True)
    before = digests(root)
    paths = _page_paths(root, 0)

    result = run_page_rerun(
        root,
        0,
        rerun_request(root, 0, (ReviewRerunAction.REVIEW,)),
        review_packet=fake_review_packet(),
        render_proof=forbidden("page proof"),
        clock=_at(LATER),
    )

    assert result["record"]["state"] == ReviewRerunState.COMPLETE.value
    reviewed = TranslationArtifact.model_validate_json(
        paths["reviewed"].read_text(encoding="utf-8")
    )
    assert reviewed.result.results[0].english == "Model-reviewed fold."
    staging = review_rerun_staging_dir(root, 0)
    assert (staging / "packet.review-manifest.json").is_file()
    # The whole-book review directory never receives a packet manifest, and no
    # sibling page artifact moved.
    assert not (root / "full-book" / "review" / "packet.review-manifest.json").exists()
    changed = {
        name for name, digest in digests(root).items() if before.get(name) != digest
    }
    assert not any("p0002" in name or "page-0002" in name for name in changed)


def test_editor_put_cannot_interleave_with_semantic_promotion(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path, text_review_config=True)
    paths = _page_paths(root, 0)
    translation = TranslationArtifact.model_validate_json(
        paths["translation"].read_text(encoding="utf-8")
    )
    human_revision = _revised_revision(
        translation, english="Human revision must not interleave."
    )
    expected_revision_sha256 = sha256_file(paths["revision"])
    entered = threading.Event()
    release = threading.Event()
    delegate = fake_review_packet()
    outcome: dict[str, Any] = {}

    def slow_review_packet(*args: Any, **kwargs: Any):
        entered.set()
        release.wait(timeout=5)
        return delegate(*args, **kwargs)

    def rerun() -> None:
        outcome["result"] = run_page_rerun(
            root,
            0,
            rerun_request(root, 0, (ReviewRerunAction.REVIEW,)),
            review_packet=slow_review_packet,
            clock=_at(LATER),
        )

    worker = threading.Thread(target=rerun)
    worker.start()
    try:
        assert entered.wait(timeout=5)
        with pytest.raises(ReviewEditorBusy):
            put_translation_revision(
                root,
                0,
                {
                    "expected_sha256": expected_revision_sha256,
                    "artifact": human_revision.model_dump(mode="json"),
                },
            )
    finally:
        release.set()
        worker.join(timeout=10)

    assert not worker.is_alive()
    assert outcome["result"]["record"]["state"] == ReviewRerunState.COMPLETE.value
    persisted = TranslationRevisionFile.model_validate_json(
        paths["revision"].read_text(encoding="utf-8")
    )
    assert persisted.revisions[0].english == "Model-reviewed fold."


def test_stale_semantic_promotion_preserves_a_human_revision_and_failure_record(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path, text_review_config=True)
    paths = _page_paths(root, 0)
    translation = TranslationArtifact.model_validate_json(
        paths["translation"].read_text(encoding="utf-8")
    )
    human_revision = _revised_revision(
        translation, english="Human edit landed during the network call."
    )
    artifact_names = ("review", "reviewed", "scorecard")
    untouched = {
        name: paths[name].read_bytes()
        for name in artifact_names
        if paths[name].exists()
    }
    initially_absent = tuple(
        name for name in artifact_names if not paths[name].exists()
    )
    delegate = fake_review_packet()

    def stale_review_packet(*args: Any, **kwargs: Any):
        manifest = delegate(*args, **kwargs)
        atomic_write_json(paths["revision"], human_revision)
        return manifest

    result = run_page_rerun(
        root,
        0,
        rerun_request(root, 0, (ReviewRerunAction.REVIEW,)),
        review_packet=stale_review_packet,
        clock=_at(LATER),
    )

    assert result["record"]["state"] == ReviewRerunState.FAILED.value
    action = result["record"]["actions"][0]
    assert action["state"] == ReviewRerunState.FAILED.value
    assert "ReviewRerunConflict" in action["detail"]
    assert (
        read_review_rerun_record(review_rerun_record_path(root, 0)).actions[0].detail
        == action["detail"]
    )
    persisted = TranslationRevisionFile.model_validate_json(
        paths["revision"].read_text(encoding="utf-8")
    )
    assert persisted.revisions[0].english == (
        "Human edit landed during the network call."
    )
    assert all(
        paths[name].read_bytes() == payload for name, payload in untouched.items()
    )
    assert all(not paths[name].exists() for name in initially_absent)


# --------------------------------------------------------------------------- #
# proof
# --------------------------------------------------------------------------- #


def test_proof_audit_failure_settles_needs_review_with_inspectable_evidence(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path)

    result = run_page_rerun(
        root,
        0,
        rerun_request(root, 0, (ReviewRerunAction.PROOF,)),
        render_proof=fake_render_proof(AuditStatus.FAIL),
        review_packet=forbidden("semantic review"),
        clock=_at(LATER),
    )

    record = result["record"]
    assert record["state"] == ReviewRerunState.NEEDS_REVIEW.value
    action = record["actions"][0]
    assert action["state"] == ReviewRerunState.NEEDS_REVIEW.value
    assert action["detail"]
    assert entry_for(root, 0, BookStage.PROOF).state is StageState.NEEDS_REVIEW
    bundle = root / "full-book" / "pages" / "page-0001"
    assert (bundle / "page.evidence.json").is_file()
    assert (bundle / "audit.json").is_file()
    assert (bundle / "proof.pdf").is_file()
    assert [entry["artifact"] for entry in action["after"]] == [
        "full-book/pages/page-0001/page.evidence.json",
        "full-book/pages/page-0001/audit.json",
        "full-book/pages/page-0001/proof.pdf",
    ]
    assert all(entry["sha256"] is None for entry in action["before"])
    assert all(entry["sha256"] is not None for entry in action["after"])


def test_successful_proof_settles_only_page_one_through_legal_transitions(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path)
    sibling_before = entry_for(root, 1, BookStage.PROOF)
    sibling_artifacts = sibling_digests(root)

    result = run_page_rerun(
        root,
        0,
        rerun_request(root, 0, (ReviewRerunAction.PROOF,)),
        render_proof=fake_render_proof(AuditStatus.PASS),
        review_packet=forbidden("semantic review"),
        clock=_at(LATER),
    )

    assert result["record"]["state"] == ReviewRerunState.COMPLETE.value
    entry = entry_for(root, 0, BookStage.PROOF)
    assert entry.state is StageState.COMPLETE
    assert entry.attempts == 1
    assert entry.output_artifact == "full-book/pages/page-0001/page.evidence.json"
    assert entry.output_sha256 == sha256_file(
        root / "full-book" / "pages" / "page-0001" / "page.evidence.json"
    )
    assert entry.input_identity == entry_for(root, 0, BookStage.REVISE).output_sha256
    assert entry_for(root, 1, BookStage.PROOF) == sibling_before
    assert sibling_digests(root) == sibling_artifacts


def test_proof_after_an_unsettled_revision_fails_without_rendering(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path)
    paths = _page_paths(root, 0)
    translation = TranslationArtifact.model_validate_json(
        paths["translation"].read_text(encoding="utf-8")
    )
    atomic_write_json(
        paths["revision"],
        _revised_revision(translation, english=None, disposition="needs_review"),
    )

    result = run_page_rerun(
        root,
        0,
        rerun_request(
            root,
            0,
            (ReviewRerunAction.APPLY_REVISION, ReviewRerunAction.PROOF),
        ),
        render_proof=forbidden("page proof"),
        clock=_at(LATER),
    )

    record = result["record"]
    assert record["state"] == ReviewRerunState.FAILED.value
    assert [action["action"] for action in record["actions"]] == [
        "apply_revision",
        "proof",
    ]
    assert record["actions"][0]["state"] == ReviewRerunState.NEEDS_REVIEW.value
    assert record["actions"][1]["state"] == ReviewRerunState.FAILED.value
    assert "unsettled" in record["actions"][1]["detail"]
    assert entry_for(root, 0, BookStage.PROOF).state is StageState.PENDING


# --------------------------------------------------------------------------- #
# Pinned state
# --------------------------------------------------------------------------- #


def test_stale_queue_digest_conflicts_without_mutating(tmp_path: Path) -> None:
    root = build_run(tmp_path)
    before = digests(root)

    with pytest.raises(ReviewRerunConflict) as failure:
        run_page_rerun(
            root,
            0,
            rerun_request(
                root,
                0,
                (ReviewRerunAction.APPLY_REVISION,),
                expected_queue_sha256="0" * 64,
            ),
            clock=_at(LATER),
        )

    assert "full-book/review-queue.json" in failure.value.current
    assert digests(root) == before


def test_stale_input_digest_conflicts_and_reports_the_required_set(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path)
    request = rerun_request(root, 0, (ReviewRerunAction.APPLY_REVISION,))
    paths = _page_paths(root, 0)
    translation = TranslationArtifact.model_validate_json(
        paths["translation"].read_text(encoding="utf-8")
    )
    # A concurrent reviewer saved a new revision after this request was built.
    atomic_write_json(paths["revision"], _revised_revision(translation))
    before = digests(root)

    with pytest.raises(ReviewRerunConflict) as failure:
        run_page_rerun(root, 0, request, clock=_at(LATER))

    assert failure.value.current["full-book/review/p0001.revisions.json"] == (
        sha256_file(paths["revision"])
    )
    assert {entry.artifact for entry in failure.value.required} == {
        "full-book/translation/p0001.translation.json",
        "full-book/review/p0001.revisions.json",
    }
    assert digests(root) == before


def test_expected_inputs_must_pin_exactly_the_artifacts_the_actions_read(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path)
    request = rerun_request(root, 0, (ReviewRerunAction.APPLY_REVISION,))
    request["expected_inputs"] = request["expected_inputs"][:1]
    before = digests(root)

    with pytest.raises(ReviewRerunValidationError, match="expected_inputs"):
        run_page_rerun(root, 0, request, clock=_at(LATER))

    assert digests(root) == before


def test_absent_book_decision_must_be_pinned_as_a_null_digest(tmp_path: Path) -> None:
    root = build_run(tmp_path, book_decision=False)

    declared = page_rerun_inputs(root, 0, (ReviewRerunAction.PROOF,))

    absent = {entry.artifact: entry.sha256 for entry in declared}
    assert absent["full-book/book.decision.json"] is None
    assert absent["source.pdf"] == DOCUMENT_ID


# --------------------------------------------------------------------------- #
# Serialization, restart, and unsupported runs
# --------------------------------------------------------------------------- #


def test_a_concurrent_duplicate_rerun_is_rejected(tmp_path: Path) -> None:
    root = build_run(tmp_path)
    entered = threading.Event()
    release = threading.Event()

    def slow_render_proof(*args: Any, **kwargs: Any):
        entered.set()
        release.wait(timeout=5)
        return fake_render_proof(AuditStatus.PASS)(*args, **kwargs)

    outcome: dict[str, Any] = {}

    def first() -> None:
        outcome["first"] = run_page_rerun(
            root,
            0,
            rerun_request(root, 0, (ReviewRerunAction.PROOF,)),
            render_proof=slow_render_proof,
            clock=_at(LATER),
        )

    worker = threading.Thread(target=first)
    worker.start()
    try:
        assert entered.wait(timeout=5)
        with pytest.raises(ReviewRerunBusy) as failure:
            run_page_rerun(
                root,
                1,
                rerun_request(root, 1, (ReviewRerunAction.PROOF,)),
                render_proof=forbidden("page proof"),
                clock=_at(LATER),
            )
        assert failure.value.lock_path == "full-book/rerun/.rerun.lock"
    finally:
        release.set()
        worker.join(timeout=10)

    assert outcome["first"]["record"]["state"] == ReviewRerunState.COMPLETE.value
    # The lock is released for the next reviewer, never left behind.
    assert not (root / "full-book" / "rerun" / ".rerun.lock").exists()


def test_the_rerun_record_survives_restart(tmp_path: Path) -> None:
    root = build_run(tmp_path)

    result = run_page_rerun(
        root,
        0,
        rerun_request(root, 0, (ReviewRerunAction.PROOF,)),
        render_proof=fake_render_proof(AuditStatus.FAIL),
        clock=_at(LATER),
    )

    path = review_rerun_record_path(root, 0)
    assert path == root / "full-book" / "rerun" / "p0001.rerun.json"
    reloaded = read_review_rerun_record(path)
    assert isinstance(reloaded, ReviewRerunRecord)
    assert reloaded.model_dump(mode="json") == result["record"]
    assert reloaded.schema_version == 2
    assert reloaded.reviewer == REVIEWER
    assert reloaded.requested_at == NOW
    assert reloaded.state is ReviewRerunState.NEEDS_REVIEW
    assert reloaded.rerun_id == result["record"]["rerun_id"]
    assert result["record_sha256"] == sha256_file(path)
    assert result["path"] == "full-book/rerun/p0001.rerun.json"


def test_v1_request_and_record_read_as_equivalent_human_v2(tmp_path: Path) -> None:
    root = build_run(tmp_path)
    request_path = tmp_path / "legacy.request.json"
    atomic_write_json(
        request_path,
        rerun_request(root, 0, (ReviewRerunAction.APPLY_REVISION,)),
    )

    migrated_request = read_review_rerun_request(request_path)

    assert migrated_request.schema_version == 2
    assert migrated_request.initiator == "human"
    assert migrated_request.repair_session is None
    assert migrated_request.actions == (ReviewRerunAction.APPLY_REVISION,)

    result = run_page_rerun(
        root,
        0,
        rerun_request(root, 0, (ReviewRerunAction.APPLY_REVISION,)),
        clock=_at(LATER),
    )
    legacy_record = dict(result["record"])
    legacy_record["schema_version"] = 1
    for field in ("initiator", "repair_session", "proposal", "invalidations"):
        legacy_record.pop(field)
    legacy_record["actions"] = [
        {
            key: value
            for key, value in action.items()
            if key not in {"invalidations", "vision_observations"}
        }
        for action in legacy_record["actions"]
    ]
    record_path = tmp_path / "legacy.rerun.json"
    atomic_write_json(record_path, legacy_record)

    migrated_record = read_review_rerun_record(record_path)

    assert migrated_record.schema_version == 2
    assert migrated_record.initiator == "human"
    assert migrated_record.rerun_id == result["record"]["rerun_id"]
    assert migrated_record.requested_actions == (ReviewRerunAction.APPLY_REVISION,)


def test_v2_repair_sequences_round_trip_and_reject_human_provenance(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path)
    for actions in REPAIR_ACTION_SEQUENCES:
        parsed = ReviewRerunRequest.model_validate_json(
            json.dumps(repair_rerun_request(root, 0, actions))
        )
        assert parsed.schema_version == 2
        assert parsed.initiator == "repair_session"
        assert parsed.actions == actions
        assert (
            ReviewRerunRequest.model_validate_json(parsed.model_dump_json()) == parsed
        )

    repair = repair_rerun_request(
        root,
        0,
        (ReviewRerunAction.APPLY_BOOK_DECISION, ReviewRerunAction.PROOF),
    )
    repair["initiator"] = "human"
    with pytest.raises(ValueError, match="cannot claim repair provenance"):
        ReviewRerunRequest.model_validate_json(json.dumps(repair))
    repair["initiator"] = "repair_session"
    repair.pop("proposal")
    with pytest.raises(ValueError, match="require exact session and proposal"):
        ReviewRerunRequest.model_validate_json(json.dumps(repair))


def test_repair_text_sequence_runs_in_exact_order(tmp_path: Path) -> None:
    root = build_run(tmp_path, text_review_config=True)
    actions = (
        ReviewRerunAction.APPLY_REVISION,
        ReviewRerunAction.REVIEW,
        ReviewRerunAction.PROOF,
    )

    result = run_page_rerun(
        root,
        0,
        repair_rerun_request(root, 0, actions),
        review_packet=fake_review_packet(),
        correct_vision=forbidden("vision"),
        render_proof=fake_render_proof(AuditStatus.PASS),
        clock=_at(LATER),
    )

    assert result["record"]["state"] == "complete"
    assert [item["action"] for item in result["record"]["actions"]] == [
        action.value for action in actions
    ]


def test_repair_layout_sequence_applies_decision_then_proofs(tmp_path: Path) -> None:
    root = build_run(tmp_path)
    actions = (
        ReviewRerunAction.APPLY_BOOK_DECISION,
        ReviewRerunAction.PROOF,
    )

    result = run_page_rerun(
        root,
        0,
        repair_rerun_request(root, 0, actions),
        render_proof=fake_render_proof(AuditStatus.PASS),
        clock=_at(LATER),
    )

    assert result["record"]["state"] == "complete"
    assert [item["action"] for item in result["record"]["actions"]] == [
        "apply_book_decision",
        "proof",
    ]


@pytest.mark.parametrize("apply_revision", [False, True])
def test_fresh_vision_evidence_runs_one_page_and_is_consumed_by_review(
    tmp_path: Path,
    apply_revision: bool,
) -> None:
    root = build_run(tmp_path, text_review_config=True)
    enable_vision_run(root)
    actions = (
        ReviewRerunAction.VISION_CORRECT,
        ReviewRerunAction.REVIEW,
        *((ReviewRerunAction.APPLY_REVISION,) if apply_revision else ()),
        ReviewRerunAction.PROOF,
    )
    request = repair_rerun_request(root, 0, actions)
    review = fake_review_packet()
    seen_evidence: list[dict[int, Path]] = []

    def review_with_fresh_evidence(*args: Any, **kwargs: Any):
        seen_evidence.append(kwargs["vision_evidence_paths"])
        return review(*args, **kwargs)

    result = run_page_rerun(
        root,
        0,
        request,
        correct_vision=fake_fresh_vision(),
        review_packet=review_with_fresh_evidence,
        render_proof=fake_render_proof(AuditStatus.PASS),
        clock=_at(LATER),
    )

    assert result["record"]["schema_version"] == 2
    assert result["record"]["initiator"] == "repair_session"
    assert [action["action"] for action in result["record"]["actions"]] == [
        action.value for action in actions
    ]
    assert result["record"]["actions"][0]["vision_observations"][0]["kind"] == "crop"
    assert seen_evidence == [
        {0: book_page_paths(root, 0).vision_corrective_report_json}
    ]
    assert entry_for(root, 0, BookStage.PROOF).state is StageState.COMPLETE


@pytest.mark.parametrize("changed", ["upstream", "vision"])
def test_changed_upstream_or_vision_digest_is_rejected(
    tmp_path: Path, changed: str
) -> None:
    root = build_run(tmp_path, text_review_config=True)
    enable_vision_run(root)
    actions = (
        ReviewRerunAction.VISION_CORRECT,
        ReviewRerunAction.REVIEW,
        ReviewRerunAction.PROOF,
    )
    request = repair_rerun_request(root, 0, actions)
    paths = book_page_paths(root, 0)
    if changed == "upstream":
        paths.reviewed_translation_json.write_bytes(b"changed upstream English")
    else:
        atomic_write_json(paths.vision_corrective_report_json, {"changed": True})

    with pytest.raises(ReviewRerunConflict):
        run_page_rerun(
            root,
            0,
            request,
            correct_vision=forbidden("vision"),
            clock=_at(LATER),
        )

    assert not review_rerun_record_path(root, 0).exists()


def test_changed_fresh_observation_persists_failure_without_review_writes(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path, text_review_config=True)
    enable_vision_run(root)
    actions = (
        ReviewRerunAction.VISION_CORRECT,
        ReviewRerunAction.REVIEW,
        ReviewRerunAction.PROOF,
    )
    request = repair_rerun_request(root, 0, actions)
    reviewed_before = sha256_file(_page_paths(root, 0)["reviewed"])
    fresh = fake_fresh_vision()

    def changed_observation(*args: Any, **kwargs: Any):
        execution = fresh(*args, **kwargs)
        run_root = Path(args[4]).parents[2]
        binding = execution.observations[0].output
        run_root.joinpath(binding.artifact).write_bytes(b"changed after observation")
        return execution

    result = run_page_rerun(
        root,
        0,
        request,
        correct_vision=changed_observation,
        review_packet=forbidden("semantic review"),
        render_proof=forbidden("proof"),
        clock=_at(LATER),
    )

    assert result["record"]["state"] == "failed"
    assert result["record"]["actions"][0]["state"] == "failed"
    assert "ReviewRerunConflict" in result["record"]["actions"][0]["detail"]
    assert sha256_file(_page_paths(root, 0)["reviewed"]) == reviewed_before
    assert (
        read_review_rerun_record(review_rerun_record_path(root, 0)).state
        is ReviewRerunState.FAILED
    )


def test_superseded_proof_is_explicitly_invalidated_before_reuse(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path, proof_state=StageState.COMPLETE)
    old_proof = book_page_paths(root, 0).proof_pdf
    old_sha = sha256_file(old_proof)

    result = run_page_rerun(
        root,
        0,
        rerun_request(root, 0, (ReviewRerunAction.APPLY_REVISION,)),
        clock=_at(LATER),
    )

    invalidations = result["record"]["invalidations"]
    assert any(
        item["artifact"]["artifact"].endswith("/proof.pdf")
        and item["artifact"]["sha256"] == old_sha
        for item in invalidations
    )
    assert not old_proof.exists()
    assert entry_for(root, 0, BookStage.PROOF).state is StageState.PENDING


@pytest.mark.parametrize(
    "actions",
    [
        ["proof", "apply_revision"],
        ["apply_revision", "apply_revision"],
        ["apply_revision", "review"],
        [],
    ],
)
def test_the_action_allowlist_is_strict(tmp_path: Path, actions: list[str]) -> None:
    root = build_run(tmp_path, text_review_config=True)
    request = rerun_request(root, 0, (ReviewRerunAction.APPLY_REVISION,))
    request["actions"] = actions
    before = digests(root)

    with pytest.raises(ReviewRerunValidationError):
        run_page_rerun(root, 0, request, clock=_at(LATER))

    assert digests(root) == before


# --------------------------------------------------------------------------- #
# The finalizer gate stays strict
# --------------------------------------------------------------------------- #


def test_the_finalizer_still_rejects_a_failed_audit_after_a_rerun(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path)

    run_page_rerun(
        root,
        0,
        rerun_request(root, 0, (ReviewRerunAction.PROOF,)),
        render_proof=fake_render_proof(AuditStatus.FAIL),
        clock=_at(LATER),
    )

    with pytest.raises(BookError) as failure:
        finalize_book(
            root / "source.pdf",
            root,
            decision_json=root / "full-book" / "book.decision.json",
        )

    artifact = failure.value.artifact
    assert artifact.status is not AuditStatus.PASS
    # Page two never ran, so an incomplete book is still refused.
    assert artifact.missing_pages == (1,)


# --------------------------------------------------------------------------- #
# HTTP route
# --------------------------------------------------------------------------- #

JSON_HEADERS = {"Content-Type": "application/json; charset=utf-8"}


def request_json(
    server: Any,
    path: str,
    *,
    method: str = "POST",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    payload = response.read()
    response_headers = {name.lower(): value for name, value in response.getheaders()}
    connection.close()
    return response.status, response_headers, payload


def test_post_rerun_route_runs_applies_and_reports_strict_failures(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path)
    paths = _page_paths(root, 0)
    translation = TranslationArtifact.model_validate_json(
        paths["translation"].read_text(encoding="utf-8")
    )
    atomic_write_json(paths["revision"], _revised_revision(translation))
    accepted = json.dumps(
        rerun_request(root, 0, (ReviewRerunAction.APPLY_REVISION,))
    ).encode("utf-8")
    server = create_run_server(root, 0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        status, headers, body = request_json(
            server, "/api/review/pages/0/rerun", body=accepted, headers=JSON_HEADERS
        )
        assert status == 200
        assert headers["cache-control"] == "no-store, no-cache, must-revalidate"
        payload = json.loads(body)
        assert payload["record"]["state"] == ReviewRerunState.COMPLETE.value
        assert payload["path"] == "full-book/rerun/p0001.rerun.json"

        # The same body is now pinned to digests the first rerun replaced.
        stale_status, _, stale_body = request_json(
            server, "/api/review/pages/0/rerun", body=accepted, headers=JSON_HEADERS
        )
        assert stale_status == 409
        assert json.loads(stale_body)["current"]

        missing_status, _, _ = request_json(
            server, "/api/review/pages/9/rerun", body=accepted, headers=JSON_HEADERS
        )
        assert missing_status == 404

        get_status, get_headers, _ = request_json(
            server, "/api/review/pages/0/rerun", method="GET"
        )
        assert get_status == 405
        assert get_headers["allow"] == "POST"

        put_status, put_headers, _ = request_json(
            server,
            "/api/review/pages/0/rerun",
            method="PUT",
            body=accepted,
            headers=JSON_HEADERS,
        )
        assert put_status == 405
        assert put_headers["allow"] == "POST"

        bad_status, _, _ = request_json(
            server,
            "/api/review/pages/0/rerun",
            body=b"{not json",
            headers=JSON_HEADERS,
        )
        assert bad_status == 400
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


def test_post_rerun_route_reports_missing_review_config_as_unavailable(
    tmp_path: Path,
) -> None:
    root = build_run(tmp_path, text_review_config=False)
    body = json.dumps(rerun_request(root, 0, (ReviewRerunAction.REVIEW,))).encode(
        "utf-8"
    )
    before = digests(root)
    server = create_run_server(root, 0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        status, _, payload = request_json(
            server, "/api/review/pages/0/rerun", body=body, headers=JSON_HEADERS
        )
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)

    assert status == 422
    assert json.loads(payload)["unavailable"] == (
        "full-book/review/text-review.config.json"
    )
    assert digests(root) == before
