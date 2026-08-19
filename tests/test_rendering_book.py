from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas

import origami_pdf.rendering.book as book_module
from origami_pdf.dashboard import build_run_state
from origami_pdf.full_book import (
    LEDGER_ARTIFACT_NAME,
    BookStage,
    ConsumedArtifactDependency,
    FullBookRunSpec,
    PageLedger,
    StageConfiguration,
    StageEntry,
    StageState,
    create_ledger,
    read_ledger,
    write_ledger,
)
from origami_pdf.manifest import (
    DocumentManifest,
    PageArtifact,
    PageBox,
    RenderManifest,
    atomic_write_json,
)
from origami_pdf.ocr import BackendMetadata, OCRPage, OCRRegion, write_ocr_page
from origami_pdf.rendering import (
    BOOK_ARTIFACT_NAME,
    BOOK_PAGE_EVIDENCE_NAME,
    BOOK_PDF_NAME,
    BOOK_REPORT_NAME,
    BOOK_SOURCE_PDF_NAME,
    REVIEW_DRAFT_LABEL,
    REVIEW_DRAFT_MANIFEST_NAME,
    REVIEW_DRAFT_PDF_NAME,
    AuditCheck,
    AuditReport,
    AuditStatus,
    BookDecisionFile,
    BookError,
    BookPageEvidence,
    BookPageInputArtifact,
    Disposition,
    NormalizedPoint,
    NormalizedPolygon,
    PacketLayoutRevision,
    PacketPageInput,
    PacketPageResult,
    PacketResidueEvidence,
    PacketResidueWaiver,
    PageProofArtifact,
    ProofAuditError,
    RegionDisposition,
    ReviewDraftDisposition,
    ReviewDraftError,
    ScopedArtifactDependency,
    book_page_dir,
    book_proof_config_sha256,
    build_review_draft,
    build_subset_proof_artifact,
    build_subset_scope,
    finalize_book,
    finalize_subset,
    read_book_audit_artifact,
    read_book_page_evidence,
    read_review_draft_manifest,
    render_book_page_proof,
    subset_artifact_paths,
    subset_scope_id,
)
from origami_pdf.rendering.models import NormalizedBox, ResolvedTextPlacement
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
    review_queue_path,
    write_review_queue,
)
from origami_pdf.translation import (
    TranslationArtifact,
    TranslationBatchResult,
    TranslationResult,
    TranslationReview,
    TranslationScorecard,
    TranslatorProvenance,
    write_translation_scorecard,
)
from origami_pdf.translation.revisions import TranslationRevisionFile

PAGE_SIZE = (200.0, 120.0)
IMAGE_SIZE = (200, 120)
BOOK_PAGES = 114
REVIEWER_MODEL = "reviewer/model"
REVIEWED_AT = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
PROVENANCE = TranslatorProvenance(
    requested_model="provider/model",
    resolved_model="provider/model-version",
    provider="provider",
    prompt_version="v1",
)


def english_for(page_index: int) -> str:
    return f"Valley fold page marker {page_index + 1}"


def request_sha256(page_index: int) -> str:
    return hashlib.sha256(f"request-{page_index}".encode()).hexdigest()


def deterministic_pdf_bytes(text: str | None = None) -> bytes:
    """One byte-stable single page PDF, so a rerender can be compared exactly."""

    if text is None:
        writer = PdfWriter()
        writer.add_blank_page(width=PAGE_SIZE[0], height=PAGE_SIZE[1])
        stream = io.BytesIO()
        writer.write(stream)
        return stream.getvalue()
    stream = io.BytesIO()
    document = canvas.Canvas(stream, pagesize=PAGE_SIZE, invariant=1)
    document.setFont("Helvetica", 11)
    document.drawString(12, 60, text)
    document.showPage()
    document.save()
    return stream.getvalue()


def write_pdf(path: Path, text: str | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = deterministic_pdf_bytes(text)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def make_source_pdf(path: Path, pages: int) -> str:
    document = canvas.Canvas(str(path), pagesize=PAGE_SIZE)
    for index in range(pages):
        document.setFont("Helvetica", 11)
        document.drawString(12, 60, f"source {index}")
        document.showPage()
    document.save()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_source_image(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", IMAGE_SIZE, (250, 248, 240)).save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_ocr_page(
    path: Path,
    *,
    page_index: int,
    document_id: str,
    image_sha256: str,
    region_ids: tuple[str, ...] = ("r1",),
) -> None:
    backend = BackendMetadata(name="fixture", version="1", device="cpu")
    write_ocr_page(
        path,
        OCRPage(
            document_id=document_id,
            source_image_sha256=image_sha256,
            page_index=page_index,
            width_px=IMAGE_SIZE[0],
            height_px=IMAGE_SIZE[1],
            regions=tuple(
                OCRRegion(
                    region_id=region_id,
                    page_index=page_index,
                    polygon=((0.1, 0.2), (0.9, 0.2), (0.9, 0.4), (0.1, 0.4)),
                    text="谷折りする",
                    orientation="horizontal",
                    reading_order=order,
                    backend=backend,
                )
                for order, region_id in enumerate(region_ids)
            ),
            backend=backend,
        ),
    )


def make_translation(
    *,
    page_index: int,
    document_id: str,
    image_sha256: str,
    review_status: str = "accepted",
) -> TranslationArtifact:
    review = TranslationReview(
        status=review_status,  # type: ignore[arg-type]
        model=REVIEWER_MODEL,
        provider="provider",
        findings=[],
    )
    return TranslationArtifact(
        document_id=document_id,
        source_image_sha256=image_sha256,
        request_sha256=request_sha256(page_index),
        zdr=True,
        model="provider/model",
        prompt_version="v1",
        page_index=page_index,
        source_region_ids=["r1"],
        result=TranslationBatchResult(
            requested_region_ids=["r1"],
            results=[
                TranslationResult(
                    region_id="r1",
                    source_text="谷折りする",
                    english=english_for(page_index),
                    glossary_terms=[],
                    preserve_tokens=[],
                    confidence="high",
                    ambiguities=[],
                    needs_review=False,
                    review_reason=None,
                    translator=PROVENANCE,
                    review=review,
                )
            ],
            provenance=PROVENANCE,
        ),
    )


def criterion() -> dict[str, Any]:
    return {"status": "pass", "notes": None}


def make_scorecard(
    *, page_index: int, document_id: str, image_sha256: str
) -> TranslationScorecard:
    return TranslationScorecard(
        document_id=document_id,
        source_image_sha256=image_sha256,
        source_request_sha256=request_sha256(page_index),
        page_index=page_index,
        requested_region_ids=["r1"],
        regions=[
            {  # type: ignore[list-item]
                "region_id": "r1",
                "source_meaning_preserved": criterion(),
                "fold_type_and_direction": criterion(),
                "reference_point_or_edge": criterion(),
                "layer_repetition_and_symmetry": criterion(),
                "measurements_and_labels_preserved": criterion(),
                "terminology_consistency": criterion(),
                "natural_concise_english": criterion(),
                "safe_region_length": criterion(),
                "critical_errors": [],
                "disposition": "accepted",
                "notes": None,
            }
        ],
        reviewer="reviewer@example.com",
        reviewed_at=REVIEWED_AT,
    )


class StubOCRBackend:
    """A CPU-free stand-in that OCRs whatever raster it is handed."""

    def __init__(self, *, residue_region_ids: tuple[str, ...] = ()) -> None:
        self._metadata = BackendMetadata(name="stub", version="1", device="cpu")
        self.calls: list[tuple[Path, str]] = []
        self._residue = residue_region_ids

    @property
    def metadata(self) -> BackendMetadata:
        return self._metadata

    def recognize(self, image: Path, page_index: int, *, document_id: str) -> OCRPage:
        with Image.open(image) as opened:
            width, height = opened.size
        self.calls.append((Path(image), document_id))
        return OCRPage(
            document_id=document_id,
            source_image_sha256=hashlib.sha256(Path(image).read_bytes()).hexdigest(),
            page_index=page_index,
            width_px=width,
            height_px=height,
            regions=tuple(
                OCRRegion(
                    region_id=region_id,
                    page_index=page_index,
                    polygon=((0.1, 0.2), (0.9, 0.2), (0.9, 0.4), (0.1, 0.4)),
                    text="谷折り",
                    orientation="horizontal",
                    reading_order=order,
                    backend=self._metadata,
                )
                for order, region_id in enumerate(self._residue)
            ),
            backend=self._metadata,
        )


def build_page_inputs(
    root: Path,
    *,
    page_index: int,
    document_id: str,
    review_status: str = "accepted",
) -> PacketPageInput:
    """Write one page's identity-consistent proof inputs under ``root``."""

    root.mkdir(parents=True, exist_ok=True)
    image = root / f"p{page_index:04d}.png"
    image_sha256 = write_source_image(image)
    ocr_json = root / f"p{page_index:04d}.ocr.json"
    make_ocr_page(
        ocr_json,
        page_index=page_index,
        document_id=document_id,
        image_sha256=image_sha256,
    )
    translation_json = root / f"p{page_index:04d}.translation.json"
    translation_json.write_text(
        make_translation(
            page_index=page_index,
            document_id=document_id,
            image_sha256=image_sha256,
            review_status=review_status,
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    revision_json = root / f"p{page_index:04d}.revision.json"
    revision_json.write_text(
        TranslationRevisionFile(
            source_request_sha256=request_sha256(page_index),
            reviewer_model=REVIEWER_MODEL,
            reviewer_provider="provider",
            accepted_region_ids=["r1"] if review_status == "accepted" else [],
            revisions=[],
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    scorecard_json = root / f"p{page_index:04d}.scorecard.json"
    write_translation_scorecard(
        scorecard_json,
        make_scorecard(
            page_index=page_index,
            document_id=document_id,
            image_sha256=image_sha256,
        ),
    )
    return PacketPageInput(
        page_index=page_index,
        source_image=image,
        ocr_json=ocr_json,
        translation_json=translation_json,
        revision_json=revision_json,
        scorecard_json=scorecard_json,
    )


def stub_render_page_proof(
    monkeypatch: pytest.MonkeyPatch,
    *,
    drifting_rerender: bool = False,
    failing: bool = False,
    raising: bool = False,
) -> list[Path | None]:
    """Replace page rendering with a byte-stable single page proof bundle."""

    passes: list[Path | None] = []

    def fake(
        source_pdf: Path,
        source_image: Path,
        ocr_json: Path,
        translation_json: Path,
        output_pdf: Path,
        *,
        artifact_json: Path,
        bundle_dir: Path,
        post_clean_ocr_json: Path | None = None,
        typeset_config: Any = None,
        cleanup_config: Any = None,
        audit_tolerances: Any = None,
        placement_overrides: Any = None,
        placement_orientation_overrides: Any = None,
        cleanup_overrides: Any = None,
        cleanup_exclusions: Any = None,
        marker_cleanup_overrides: Any = None,
        supplemental_cleanup_overrides: Any = None,
    ) -> PageProofArtifact:
        passes.append(post_clean_ocr_json)
        if raising:
            raise ValueError("typesetting could not place region r1")
        page = json.loads(Path(ocr_json).read_text(encoding="utf-8"))
        page_index = int(page["page_index"])
        output = Path(output_pdf)
        marker = (
            f"{english_for(page_index)} rerender"
            if drifting_rerender and post_clean_ocr_json is not None
            else english_for(page_index)
        )
        output_sha256 = write_pdf(output, marker)
        reference = Path(bundle_dir) / f"{output.stem}.source.pdf"
        write_pdf(reference, f"source {page_index}")
        cleaned = Path(bundle_dir) / f"{output.stem}.cleaned.png"
        Image.new("RGB", IMAGE_SIZE, (250, 248, 240)).save(cleaned)
        residue_status = AuditStatus.NOT_RUN
        if post_clean_ocr_json is not None:
            residue = json.loads(Path(post_clean_ocr_json).read_text(encoding="utf-8"))
            residue_status = (
                AuditStatus.FAIL if residue["regions"] else AuditStatus.PASS
            )
        checks = (
            AuditCheck(
                name="page_boxes",
                status=AuditStatus.FAIL if failing else AuditStatus.PASS,
                blocking=True,
                message="fixture geometry check",
            ),
            AuditCheck(
                name="visual_integrity_outside_masks",
                status=AuditStatus.PASS,
                blocking=True,
                message="fixture visual check",
            ),
            AuditCheck(
                name="raster_japanese_residue",
                status=residue_status,
                blocking=True,
                message=(
                    "raster OCR found Japanese residue: '谷折'"
                    if residue_status is AuditStatus.FAIL
                    else "fixture residue check"
                ),
            ),
        )
        status = (
            AuditStatus.PASS
            if all(check.status is AuditStatus.PASS for check in checks)
            else AuditStatus.FAIL
            if any(check.status is AuditStatus.FAIL for check in checks)
            else AuditStatus.BLOCKED
        )
        artifact = PageProofArtifact(
            document_id=hashlib.sha256(Path(source_pdf).read_bytes()).hexdigest(),
            source_image_sha256=hashlib.sha256(
                Path(source_image).read_bytes()
            ).hexdigest(),
            output_pdf_sha256=output_sha256,
            page_index=page_index,
            cleaned_image=str(cleaned),
            output_pdf=str(output),
            source_reference_pdf=str(reference),
            placements=(
                ResolvedTextPlacement(
                    region_id="r1",
                    polygon=NormalizedPolygon(
                        points=(
                            NormalizedPoint(x=0.1, y=0.2),
                            NormalizedPoint(x=0.9, y=0.2),
                            NormalizedPoint(x=0.9, y=0.4),
                            NormalizedPoint(x=0.1, y=0.4),
                        )
                    ),
                    english=english_for(page_index),
                    font_size_pt=11.0,
                    alignment="left",
                    orientation="horizontal",
                    rotation_degrees=0,
                    replacement_box=NormalizedBox(
                        left=0.1, top=0.2, right=0.9, bottom=0.4
                    ),
                    text_rgb=(0, 0, 0),
                    background_rgb=(250, 248, 240),
                    source_height_font_cap_pt=11.0,
                ),
            ),
            dispositions=(
                RegionDisposition(
                    region_id="r1",
                    page_index=page_index,
                    disposition=Disposition.TRANSLATED,
                    english=english_for(page_index),
                ),
            ),
            audit=AuditReport(status=status, checks=checks),
        )
        Path(artifact_json).parent.mkdir(parents=True, exist_ok=True)
        Path(artifact_json).write_text(
            artifact.model_dump_json(indent=2), encoding="utf-8"
        )
        if status is not AuditStatus.PASS:
            raise ProofAuditError(artifact, Path(artifact_json))
        return artifact

    monkeypatch.setattr(book_module, "render_page_proof", fake)
    return passes


def decision(
    document_id: str,
    page_indexes: tuple[int, ...],
    *,
    layout_revisions: tuple[PacketLayoutRevision, ...] = (),
    residue_waivers: tuple[PacketResidueWaiver, ...] = (),
) -> BookDecisionFile:
    return BookDecisionFile(
        document_id=document_id,
        reviewer="reviewer@example.com",
        reviewed_at=REVIEWED_AT,
        page_indexes=page_indexes,
        layout_revisions=layout_revisions,
        residue_waivers=residue_waivers,
    )


def test_book_decision_bounds_and_source_order() -> None:
    document_id = "a" * 64
    assert len(decision(document_id, tuple(range(BOOK_PAGES))).page_indexes) == 114
    with pytest.raises(ValidationError):
        decision(document_id, ())
    with pytest.raises(ValidationError):
        decision(document_id, tuple(range(10_001)))
    with pytest.raises(ValidationError):
        decision(document_id, (0, 2, 1))
    with pytest.raises(ValidationError):
        decision(document_id, (0, 1, 1))
    with pytest.raises(ValidationError):
        BookDecisionFile(
            document_id=document_id,
            reviewer="reviewer@example.com",
            reviewed_at=datetime(2026, 8, 16, 12, 0),  # noqa: DTZ001 -- naive is rejected
            page_indexes=(0,),
        )
    with pytest.raises(ValidationError):
        decision(
            document_id,
            (0, 1),
            residue_waivers=(
                PacketResidueWaiver(
                    page_index=7,
                    region_id="r1",
                    evidence_path="pages/p0008/ocr/yomitoku.json",
                    evidence_sha256="b" * 64,
                    reason="Publisher seal is artwork.",
                ),
            ),
        )


def test_book_proof_config_identity_tracks_reviewed_decisions() -> None:
    document_id = "a" * 64
    base = decision(document_id, (0, 1))
    revised = decision(
        document_id,
        (0, 1),
        layout_revisions=(
            PacketLayoutRevision(
                page_index=1,
                region_id="r1",
                replacement_box=NormalizedBox(left=0.1, top=0.2, right=0.8, bottom=0.4),
                reason="Reviewer moved the English out of the diagram.",
            ),
        ),
    )
    renamed_reviewer = BookDecisionFile(
        document_id=document_id,
        reviewer="other@example.com",
        reviewed_at=datetime(2026, 8, 17, 9, 30, tzinfo=UTC),
        page_indexes=(0, 1),
    )
    assert book_proof_config_sha256(base) == book_proof_config_sha256(base)
    assert book_proof_config_sha256(base) == book_proof_config_sha256(renamed_reviewer)
    assert book_proof_config_sha256(base) != book_proof_config_sha256(revised)
    assert len(book_proof_config_sha256()) == 64


def test_book_page_proof_runs_two_passes_over_a_byte_stable_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=2)
    inputs = tmp_path / "inputs"
    page = build_page_inputs(inputs, page_index=1, document_id=document_id)
    run_root = tmp_path / "run"
    run_root.mkdir()
    passes = stub_render_page_proof(monkeypatch)
    backend = StubOCRBackend()

    proof = render_book_page_proof(
        source_pdf,
        page,
        run_root,
        decision=decision(document_id, (0, 1)),
        ocr_backend=backend,
    )

    assert [item is None for item in passes] == [True, False]
    assert proof.status is AuditStatus.PASS
    assert proof.detail is None
    assert proof.evidence_json == "full-book/pages/page-0002/page.evidence.json"
    assert proof.output_pdf == "full-book/pages/page-0002/proof.pdf"
    assert proof.proof_artifact_json == "full-book/pages/page-0002/audit.json"
    proof_pdf = run_root / "full-book" / "pages" / "page-0002" / "proof.pdf"
    proof_sha256 = hashlib.sha256(proof_pdf.read_bytes()).hexdigest()
    assert proof.evidence.proof_pdf_sha256 == proof_sha256
    assert proof.evidence.result.output_pdf_sha256 == proof_sha256

    # The post-clean OCR lives in a nested run addressed by the proof's own bytes.
    nested = run_root / "full-book" / "post-clean" / "page-0002" / proof_sha256
    assert (nested / "source.pdf").is_file()
    assert hashlib.sha256((nested / "source.pdf").read_bytes()).hexdigest() == (
        proof_sha256
    )
    assert json.loads((nested / "manifest.json").read_text())["page_count"] == 1
    assert proof.post_clean_ocr_json == (
        f"full-book/post-clean/page-0002/{proof_sha256}/pages/p0001/ocr/yomitoku.json"
    )
    post_clean = json.loads((run_root / proof.post_clean_ocr_json).read_text())
    assert post_clean["document_id"] == proof_sha256
    assert post_clean["page_index"] == 0
    assert (post_clean["width_px"], post_clean["height_px"]) == IMAGE_SIZE
    assert [call[1] for call in backend.calls] == [proof_sha256]

    evidence = read_book_page_evidence(run_root / proof.evidence_json)
    assert evidence.status is AuditStatus.PASS
    assert evidence.detected_region_ids == ("r1",)
    assert evidence.residue_evidence is not None
    assert evidence.residue_evidence.residue_region_ids == ()
    assert [item.label for item in evidence.input_artifacts] == [
        "source image",
        "OCR",
        "translation",
        "revision",
        "scorecard",
    ]
    assert (
        evidence.result.post_clean_ocr_sha256
        == hashlib.sha256(
            (run_root / proof.post_clean_ocr_json).read_bytes()
        ).hexdigest()
    )


def test_book_page_proof_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=1)
    page = build_page_inputs(tmp_path / "inputs", page_index=0, document_id=document_id)
    run_root = tmp_path / "run"
    run_root.mkdir()
    stub_render_page_proof(monkeypatch)

    first = render_book_page_proof(
        source_pdf, page, run_root, ocr_backend=StubOCRBackend()
    )
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(run_root.rglob("*"))
        if path.is_file()
    }
    second = render_book_page_proof(
        source_pdf, page, run_root, ocr_backend=StubOCRBackend()
    )
    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(run_root.rglob("*"))
        if path.is_file()
    }

    assert first == second
    assert before == after


def test_book_page_proof_records_observed_residue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=1)
    page = build_page_inputs(tmp_path / "inputs", page_index=0, document_id=document_id)
    run_root = tmp_path / "run"
    run_root.mkdir()
    stub_render_page_proof(monkeypatch)

    proof = render_book_page_proof(
        source_pdf,
        page,
        run_root,
        ocr_backend=StubOCRBackend(residue_region_ids=("seal",)),
    )

    assert proof.status is AuditStatus.FAIL
    assert proof.detail is not None
    assert proof.evidence.result.residue_region_ids == ("seal",)
    assert proof.evidence.residue_evidence is not None
    assert proof.evidence.residue_evidence.residue_region_ids == ("seal",)
    assert read_book_page_evidence(run_root / proof.evidence_json).status is (
        AuditStatus.FAIL
    )


def test_book_page_proof_fails_a_rerender_that_is_not_byte_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=1)
    page = build_page_inputs(tmp_path / "inputs", page_index=0, document_id=document_id)
    run_root = tmp_path / "run"
    run_root.mkdir()
    stub_render_page_proof(monkeypatch, drifting_rerender=True)

    proof = render_book_page_proof(
        source_pdf, page, run_root, ocr_backend=StubOCRBackend()
    )

    assert proof.status is AuditStatus.FAIL
    assert "byte-identical" in (proof.detail or "")
    assert (
        read_book_page_evidence(run_root / proof.evidence_json).detail == proof.detail
    )


def test_book_page_proof_persists_evidence_for_unusable_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=1)
    page = build_page_inputs(tmp_path / "inputs", page_index=0, document_id=document_id)
    Path(page.scorecard_json).unlink()
    run_root = tmp_path / "run"
    run_root.mkdir()
    passes = stub_render_page_proof(monkeypatch)

    proof = render_book_page_proof(
        source_pdf, page, run_root, ocr_backend=StubOCRBackend()
    )

    assert passes == []
    assert proof.status is AuditStatus.FAIL
    assert proof.output_pdf is None
    assert "scorecard" in (proof.detail or "")
    persisted = read_book_page_evidence(run_root / proof.evidence_json)
    assert persisted.input_problems
    assert persisted.result.scorecard_sha256 is None


def test_needs_review_translation_is_never_proved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=1)
    page = build_page_inputs(
        tmp_path / "inputs",
        page_index=0,
        document_id=document_id,
        review_status="needs_review",
    )
    run_root = tmp_path / "run"
    run_root.mkdir()
    passes = stub_render_page_proof(monkeypatch)

    proof = render_book_page_proof(
        source_pdf, page, run_root, ocr_backend=StubOCRBackend()
    )

    assert passes == []
    assert proof.status is AuditStatus.FAIL
    assert "needs_review" in (proof.detail or "")
    assert not (book_page_dir(run_root, 0) / "proof.pdf").exists()
    assert read_book_page_evidence(run_root / proof.evidence_json).provenance_problems


def test_book_page_proof_rejects_a_declared_post_clean_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=1)
    page = build_page_inputs(tmp_path / "inputs", page_index=0, document_id=document_id)
    declared = page.model_copy(
        update={"post_clean_ocr_json": tmp_path / "inputs" / "stale.postclean.json"}
    )
    run_root = tmp_path / "run"
    run_root.mkdir()
    stub_render_page_proof(monkeypatch)

    with pytest.raises(ValueError, match="produces its own post-clean OCR"):
        render_book_page_proof(
            source_pdf, declared, run_root, ocr_backend=StubOCRBackend()
        )


def build_book_evidence(
    run_root: Path,
    document_id: str,
    page_indexes: tuple[int, ...],
    *,
    failing_pages: frozenset[int] = frozenset(),
    residue_pages: Mapping[int, tuple[str, ...]] | None = None,
    missing_disposition_pages: frozenset[int] = frozenset(),
    outside_run_pages: frozenset[int] = frozenset(),
    outside_root: Path | None = None,
) -> None:
    """Persist tiny but complete page evidence for every declared source page."""

    residue = dict(residue_pages or {})
    for page_index in page_indexes:
        bundle = book_page_dir(run_root, page_index)
        proof_pdf = bundle / "proof.pdf"
        if page_index in outside_run_pages and outside_root is not None:
            proof_pdf = outside_root / f"page-{page_index + 1:04d}.pdf"
        proof_sha256 = write_pdf(proof_pdf, english_for(page_index))
        reference_pdf = bundle / "proof.source.pdf"
        write_pdf(reference_pdf, f"source {page_index}")
        audit_json = bundle / "audit.json"
        audit_json.parent.mkdir(parents=True, exist_ok=True)
        audit_json.write_text("{}", encoding="utf-8")
        source_image = bundle / "source.png"
        image_sha256 = write_source_image(source_image)
        post_clean = bundle / "post-clean.ocr.json"
        make_ocr_page(
            post_clean,
            page_index=0,
            document_id=proof_sha256,
            image_sha256=image_sha256,
            region_ids=residue.get(page_index, ()),
        )
        post_clean_sha256 = hashlib.sha256(post_clean.read_bytes()).hexdigest()
        observed = residue.get(page_index, ())
        residue_status = AuditStatus.FAIL if observed else AuditStatus.PASS
        checks = (
            AuditCheck(
                name="page_boxes",
                status=(
                    AuditStatus.FAIL
                    if page_index in failing_pages
                    else AuditStatus.PASS
                ),
                blocking=True,
                message="fixture geometry check",
            ),
            AuditCheck(
                name="visual_integrity_outside_masks",
                status=AuditStatus.PASS,
                blocking=True,
                message="fixture visual check",
            ),
            AuditCheck(
                name="raster_japanese_residue",
                status=residue_status,
                blocking=True,
                message=(
                    "raster OCR found Japanese residue: '谷折'"
                    if observed
                    else "fixture residue check"
                ),
            ),
        )
        status = (
            AuditStatus.PASS
            if all(check.status is AuditStatus.PASS for check in checks)
            else AuditStatus.FAIL
        )
        result = PacketPageResult(
            page_index=page_index,
            status=status,
            source_image=str(source_image),
            source_image_sha256=image_sha256,
            ocr_sha256="1" * 64,
            translation_sha256="2" * 64,
            revision_sha256="3" * 64,
            scorecard_sha256="4" * 64,
            post_clean_ocr_sha256=post_clean_sha256,
            residue_region_ids=observed,
            proof_artifact_json=str(audit_json),
            output_pdf=str(proof_pdf),
            output_pdf_sha256=proof_sha256,
            source_reference_pdf=str(reference_pdf),
            cleaned_image=str(source_image),
            dispositions=(
                ()
                if page_index in missing_disposition_pages
                else (
                    RegionDisposition(
                        region_id="r1",
                        page_index=page_index,
                        disposition=Disposition.TRANSLATED,
                        english=english_for(page_index),
                    ),
                )
            ),
            audit=AuditReport(status=status, checks=checks),
            error=(
                None
                if status is AuditStatus.PASS
                else "page proof audit recorded a blocking failure"
            ),
        )
        evidence = BookPageEvidence(
            document_id=document_id,
            page_index=page_index,
            status=status,
            result=result,
            detected_region_ids=("r1",),
            residue_evidence=PacketResidueEvidence(
                page_index=page_index,
                evidence_path=str(post_clean.relative_to(run_root).as_posix()),
                evidence_sha256=post_clean_sha256,
                residue_region_ids=observed,
            ),
            input_artifacts=(
                BookPageInputArtifact(
                    label="source image",
                    path=str(source_image),
                    sha256=image_sha256,
                ),
            ),
            reviewed_translation=True,
            corrections=0,
            proof_pdf_sha256=proof_sha256,
            post_clean_ocr_json=str(post_clean.relative_to(run_root).as_posix()),
            detail=(
                None
                if status is AuditStatus.PASS
                else "page proof audit recorded a blocking failure"
            ),
        )
        (bundle / BOOK_PAGE_EVIDENCE_NAME).write_text(
            evidence.model_dump_json(indent=2), encoding="utf-8"
        )


def test_finalize_book_assembles_every_page_in_source_order(tmp_path: Path) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=BOOK_PAGES)
    run_root = tmp_path / "run"
    run_root.mkdir()
    pages = tuple(range(BOOK_PAGES))
    build_book_evidence(run_root, document_id, pages)

    artifact = finalize_book(
        source_pdf, run_root, decision=decision(document_id, pages)
    )

    assert artifact.status is AuditStatus.PASS
    assert artifact.missing_pages == ()
    assert [page.page_index for page in artifact.pages] == list(pages)
    assert [check.name for check in artifact.checks] == [
        "book_page_set",
        "book_inputs",
        "book_correction_provenance",
        "book_residue_waivers",
        "book_page_proofs",
        "book_region_coverage",
        "book_page_geometry",
        "book_visual_integrity",
        "book_raster_residue",
        "book_readability",
        "book_page_boxes",
        "book_page_order",
        "book_searchability",
        "book_unicode_residue",
        "book_reproducibility",
    ]
    assert all(check.blocking for check in artifact.checks)
    book_pdf = run_root / "full-book" / BOOK_PDF_NAME
    reader = PdfReader(book_pdf, strict=True)
    assert len(reader.pages) == BOOK_PAGES
    assert english_for(0) in (reader.pages[0].extract_text() or "")
    assert english_for(BOOK_PAGES - 1) in (reader.pages[-1].extract_text() or "")
    assert (run_root / "full-book" / BOOK_SOURCE_PDF_NAME).is_file()
    persisted = read_book_audit_artifact(run_root / "full-book" / BOOK_ARTIFACT_NAME)
    assert (
        persisted.book_pdf_sha256 == hashlib.sha256(book_pdf.read_bytes()).hexdigest()
    )
    assert (run_root / "full-book" / BOOK_REPORT_NAME).is_file()


def test_finalize_book_is_resumable_and_idempotent(tmp_path: Path) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=8)
    run_root = tmp_path / "run"
    run_root.mkdir()
    pages = tuple(range(8))
    build_book_evidence(run_root, document_id, pages)
    book_decision = decision(document_id, pages)

    first = finalize_book(source_pdf, run_root, decision=book_decision)
    second = finalize_book(source_pdf, run_root, decision=book_decision)

    assert first.book_pdf_sha256 == second.book_pdf_sha256
    assert first.model_dump_json() == second.model_dump_json()


def test_finalize_book_requires_every_declared_page_before_it_fails(
    tmp_path: Path,
) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=6)
    run_root = tmp_path / "run"
    run_root.mkdir()
    pages = tuple(range(6))
    build_book_evidence(run_root, document_id, pages)
    (book_page_dir(run_root, 3) / BOOK_PAGE_EVIDENCE_NAME).unlink()

    with pytest.raises(BookError) as failure:
        finalize_book(source_pdf, run_root, decision=decision(document_id, pages))

    artifact = read_book_audit_artifact(run_root / "full-book" / BOOK_ARTIFACT_NAME)
    assert failure.value.artifact.model_dump_json() == artifact.model_dump_json()
    assert artifact.status is AuditStatus.FAIL
    assert artifact.missing_pages == (3,)
    assert artifact.check("book_page_set").status is AuditStatus.FAIL
    assert "4" in artifact.check("book_page_set").message
    assert artifact.check("book_page_order").status is AuditStatus.NOT_RUN
    assert not (run_root / "full-book" / BOOK_PDF_NAME).exists()
    assert (run_root / "full-book" / BOOK_REPORT_NAME).is_file()


def test_finalize_book_aggregates_every_blocking_family(tmp_path: Path) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=6)
    run_root = tmp_path / "run"
    run_root.mkdir()
    pages = tuple(range(6))
    build_book_evidence(
        run_root,
        document_id,
        pages,
        failing_pages=frozenset({1}),
        residue_pages={2: ("seal",)},
        missing_disposition_pages=frozenset({4}),
    )

    with pytest.raises(BookError):
        finalize_book(source_pdf, run_root, decision=decision(document_id, pages))

    artifact = read_book_audit_artifact(run_root / "full-book" / BOOK_ARTIFACT_NAME)
    assert artifact.check("book_page_geometry").status is AuditStatus.FAIL
    assert "page 2" in artifact.check("book_page_geometry").message
    assert artifact.check("book_raster_residue").status is AuditStatus.FAIL
    assert "page 3" in artifact.check("book_raster_residue").message
    assert artifact.check("book_region_coverage").status is AuditStatus.FAIL
    assert artifact.check("book_visual_integrity").status is AuditStatus.PASS
    assert artifact.check("book_page_proofs").status is AuditStatus.FAIL


def test_finalize_book_passes_a_page_only_through_an_exact_waiver(
    tmp_path: Path,
) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=4)
    run_root = tmp_path / "run"
    run_root.mkdir()
    pages = tuple(range(4))
    build_book_evidence(run_root, document_id, pages, residue_pages={2: ("seal",)})
    evidence = read_book_page_evidence(
        book_page_dir(run_root, 2) / BOOK_PAGE_EVIDENCE_NAME
    )
    assert evidence.residue_evidence is not None
    waiver = PacketResidueWaiver(
        page_index=2,
        region_id="seal",
        evidence_path=evidence.residue_evidence.evidence_path,
        evidence_sha256=evidence.residue_evidence.evidence_sha256,
        reason="Publisher seal is artwork, not instruction text.",
    )

    artifact = finalize_book(
        source_pdf,
        run_root,
        decision=decision(document_id, pages, residue_waivers=(waiver,)),
    )
    assert artifact.status is AuditStatus.PASS
    assert artifact.check("book_residue_waivers").status is AuditStatus.PASS
    assert "page 3" in artifact.check("book_raster_residue").message

    stale = PacketResidueWaiver(
        page_index=2,
        region_id="seal",
        evidence_path=evidence.residue_evidence.evidence_path,
        evidence_sha256="0" * 64,
        reason="Publisher seal is artwork, not instruction text.",
    )
    with pytest.raises(BookError):
        finalize_book(
            source_pdf,
            run_root,
            decision=decision(document_id, pages, residue_waivers=(stale,)),
        )
    failed = read_book_audit_artifact(run_root / "full-book" / BOOK_ARTIFACT_NAME)
    assert failed.check("book_residue_waivers").status is AuditStatus.FAIL
    assert "stale evidence hash" in failed.check("book_residue_waivers").message


def test_finalize_book_rejects_a_proof_outside_its_run_root(tmp_path: Path) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=3)
    run_root = tmp_path / "run"
    run_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    pages = tuple(range(3))
    build_book_evidence(
        run_root,
        document_id,
        pages,
        outside_run_pages=frozenset({1}),
        outside_root=outside,
    )

    with pytest.raises(BookError):
        finalize_book(source_pdf, run_root, decision=decision(document_id, pages))

    artifact = read_book_audit_artifact(run_root / "full-book" / BOOK_ARTIFACT_NAME)
    inputs = artifact.check("book_inputs")
    assert inputs.status is AuditStatus.FAIL
    assert "outside the run root" in inputs.message


def test_finalize_book_rejects_a_decision_for_another_document(tmp_path: Path) -> None:
    source_pdf = tmp_path / "source.pdf"
    make_source_pdf(source_pdf, pages=2)
    run_root = tmp_path / "run"
    run_root.mkdir()

    with pytest.raises(ValueError, match="does not match the source PDF"):
        finalize_book(source_pdf, run_root, decision=decision("f" * 64, (0, 1)))


def test_dashboard_discovers_the_finalized_book(tmp_path: Path) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=4)
    run_root = tmp_path / "run"
    run_root.mkdir()
    pages = tuple(range(4))
    build_book_evidence(run_root, document_id, pages)
    decision_path = run_root / "full-book" / "book.decision.json"
    decision_path.write_text(
        decision(document_id, pages).model_dump_json(), encoding="utf-8"
    )
    finalize_book(source_pdf, run_root, decision_json=decision_path)

    ledger_path = run_root / "full_book.ledger.json"
    assert not ledger_path.exists()
    state = build_run_state(run_root)
    assert not ledger_path.exists()

    assert state["mode"] == "historical"
    assert state["status"] == "complete"
    assert state["document_id"] == document_id
    assert state["checks"]["total"] == 15
    assert state["checks"]["passed"] == 15
    assert state["progress"] == {"complete": 4, "total": 4}
    assert [page["page_number"] for page in state["pages"]] == [1, 2, 3, 4]
    assert state["warnings"] == []
    first = state["pages"][0]
    assert first["artifacts"]["output"]["path"].endswith("proof.pdf")
    assert first["disposition_counts"] == {"translated": 1}


def prepare_review_draft_run(
    tmp_path: Path,
    *,
    blocked_page: int | None,
    proof_fails: bool = True,
) -> tuple[Path, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    original = tmp_path / "original.pdf"
    document_id = make_source_pdf(original, pages=2)
    run_root = tmp_path / document_id
    run_root.mkdir()
    source = run_root / "source.pdf"
    source.write_bytes(original.read_bytes())
    pages = tuple(range(2))
    build_book_evidence(
        run_root,
        document_id,
        pages,
        failing_pages=(
            frozenset({blocked_page})
            if blocked_page is not None and proof_fails
            else frozenset()
        ),
    )
    boxes = [
        PageBox(
            page_index=page_index,
            media_box=(0.0, 0.0, PAGE_SIZE[0], PAGE_SIZE[1]),
            crop_box=(0.0, 0.0, PAGE_SIZE[0], PAGE_SIZE[1]),
            user_unit=1.0,
            width_pt=PAGE_SIZE[0],
            height_pt=PAGE_SIZE[1],
            rotation=0,
        )
        for page_index in pages
    ]
    atomic_write_json(
        run_root / "manifest.json",
        DocumentManifest(
            document_id=document_id,
            source_label=original.name,
            source_sha256=document_id,
            page_count=2,
            pages=boxes,
        ),
    )
    rendered_pages = []
    for page_index in pages:
        source_image = (
            run_root / "pages" / f"p{page_index + 1:04d}" / "source-300dpi.png"
        )
        image_sha256 = write_source_image(source_image)
        rendered_pages.append(
            PageArtifact(
                page_index=page_index,
                width_px=IMAGE_SIZE[0],
                height_px=IMAGE_SIZE[1],
                source_image=source_image.relative_to(run_root).as_posix(),
                sha256=image_sha256,
            )
        )
    atomic_write_json(
        run_root / "render-300dpi.json",
        RenderManifest(
            document_id=document_id,
            source_sha256=document_id,
            dpi=300,
            pages=rendered_pages,
        ),
    )
    ledger = run_root / "full_book.ledger.json"
    ledger.write_text("review queue source", encoding="utf-8")
    ledger_sha256 = hashlib.sha256(ledger.read_bytes()).hexdigest()
    items = ()
    if blocked_page is not None:
        selected = rendered_pages[blocked_page]
        items = (
            ReviewQueueItem(
                priority=ReviewPriority.P1,
                category=ReviewCategory.TRANSLATION_REVIEW,
                action=ReviewAction.ADJUDICATE_TRANSLATION,
                page_index=blocked_page,
                region_id="r1",
                reading_order=0,
                rationale="semantic review remains unresolved",
                evidence=(
                    ReviewEvidence(
                        artifact=selected.source_image,
                        detail="source render retained pending semantic review",
                        sha256=selected.sha256,
                    ),
                ),
            ),
        )
    counts = ReviewQueueCounts(
        by_priority={
            priority: int(priority is ReviewPriority.P1 and bool(items))
            for priority in ReviewPriority
        },
        by_category=({ReviewCategory.TRANSLATION_REVIEW: 1} if items else {}),
        by_region_disposition={},
    )
    queue = ReviewQueue(
        document_id=document_id,
        generated_at=REVIEWED_AT,
        status=ReviewQueueStatus.BLOCKED if items else ReviewQueueStatus.CLEAR,
        include_informational=False,
        page_count=2,
        reviewed_pages=pages,
        ledger=ReviewQueueSource(
            artifact=ledger.relative_to(run_root).as_posix(),
            sha256=ledger_sha256,
        ),
        counts=counts,
        items=items,
    )
    write_review_queue(review_queue_path(run_root), queue)
    return run_root, document_id


def test_review_draft_mixes_searchable_proof_and_source_fallback_exactly(
    tmp_path: Path,
) -> None:
    run_root, document_id = prepare_review_draft_run(tmp_path, blocked_page=1)

    artifact = build_review_draft(run_root / "source.pdf", run_root)

    assert artifact.accepted is False
    assert artifact.artifact_label == REVIEW_DRAFT_LABEL
    assert artifact.document_id == document_id
    assert [page.disposition for page in artifact.pages] == [
        ReviewDraftDisposition.TRANSLATED_PROOF,
        ReviewDraftDisposition.SOURCE_REVIEW_BLOCKED,
    ]
    assert artifact.pages[0].blocked_categories == ()
    assert artifact.pages[1].blocked_region_ids == ("r1",)
    assert artifact.pages[1].blocked_categories == ("translation_review",)
    assert artifact.pages[1].selected_artifact == ("pages/p0002/source-300dpi.png")
    output = run_root / artifact.review_draft_pdf
    reader = PdfReader(output)
    assert len(reader.pages) == 2
    assert english_for(0) in (reader.pages[0].extract_text() or "")
    for page in artifact.pages:
        assert (
            page.selected_sha256
            == hashlib.sha256(
                (run_root / page.selected_artifact).read_bytes()
            ).hexdigest()
        )
    assert (
        artifact.source_sha256
        == hashlib.sha256(
            (run_root / artifact.source_artifact).read_bytes()
        ).hexdigest()
    )
    assert (
        artifact.document_manifest_sha256
        == hashlib.sha256(
            (run_root / artifact.document_manifest).read_bytes()
        ).hexdigest()
    )
    assert (
        artifact.render_manifest_sha256
        == hashlib.sha256(
            (run_root / artifact.render_manifest).read_bytes()
        ).hexdigest()
    )
    assert (
        artifact.review_queue_sha256
        == hashlib.sha256((run_root / artifact.review_queue).read_bytes()).hexdigest()
    )
    assert reader.pages[1].extract_text() in ("", None)
    assert [
        tuple(float(value) for value in page.mediabox) for page in reader.pages
    ] == [
        (0.0, 0.0, PAGE_SIZE[0], PAGE_SIZE[1]),
        (0.0, 0.0, PAGE_SIZE[0], PAGE_SIZE[1]),
    ]
    assert reader.metadata["/Title"] == REVIEW_DRAFT_LABEL
    assert reader.metadata["/OrigamiPDFAccepted"] == "false"
    assert reader.metadata["/OrigamiPDFArtifact"] == REVIEW_DRAFT_LABEL
    manifest_path = run_root / "full-book" / "review-draft" / REVIEW_DRAFT_MANIFEST_NAME
    persisted = read_review_draft_manifest(manifest_path)
    assert persisted == artifact
    assert persisted.review_draft_pdf.endswith(REVIEW_DRAFT_PDF_NAME)
    assert (
        persisted.review_draft_pdf_sha256
        == hashlib.sha256(output.read_bytes()).hexdigest()
    )
    assert set(persisted.model_dump()) == {
        "schema_version",
        "artifact_label",
        "accepted",
        "document_id",
        "source_artifact",
        "source_sha256",
        "document_manifest",
        "document_manifest_sha256",
        "render_manifest",
        "render_manifest_sha256",
        "review_queue",
        "review_queue_sha256",
        "page_count",
        "pages",
        "review_draft_pdf",
        "review_draft_pdf_sha256",
    }


def test_review_draft_prefers_passing_proof_over_advisory_queue(
    tmp_path: Path,
) -> None:
    run_root, _ = prepare_review_draft_run(
        tmp_path,
        blocked_page=1,
        proof_fails=False,
    )

    artifact = build_review_draft(run_root / "source.pdf", run_root)

    assert all(
        page.disposition is ReviewDraftDisposition.TRANSLATED_PROOF
        for page in artifact.pages
    )
    assert artifact.pages[1].selected_artifact.endswith("/proof.pdf")


def test_review_draft_rejects_tampered_selected_proof_and_source(
    tmp_path: Path,
) -> None:
    clear_root, _ = prepare_review_draft_run(tmp_path / "clear", blocked_page=None)
    clear_evidence = read_book_page_evidence(
        book_page_dir(clear_root, 0) / BOOK_PAGE_EVIDENCE_NAME
    )
    proof = Path(clear_evidence.result.output_pdf or "")
    proof.write_bytes(proof.read_bytes() + b"tampered")
    with pytest.raises(ReviewDraftError, match="translated proof page 1 was tampered"):
        build_review_draft(clear_root / "source.pdf", clear_root)

    blocked_root, _ = prepare_review_draft_run(tmp_path / "blocked", blocked_page=1)
    source_render = blocked_root / "pages/p0002/source-300dpi.png"
    source_render.write_bytes(source_render.read_bytes() + b"tampered")
    with pytest.raises(ReviewDraftError, match="source-render page 2 was tampered"):
        build_review_draft(blocked_root / "source.pdf", blocked_root)


def test_review_draft_rejects_geometry_mismatch_and_missing_source_fallback(
    tmp_path: Path,
) -> None:
    clear_root, _ = prepare_review_draft_run(tmp_path / "geometry", blocked_page=None)
    evidence_path = book_page_dir(clear_root, 0) / BOOK_PAGE_EVIDENCE_NAME
    evidence = read_book_page_evidence(evidence_path)
    proof = Path(evidence.result.output_pdf or "")
    writer = PdfWriter()
    writer.add_blank_page(width=PAGE_SIZE[0] + 1, height=PAGE_SIZE[1])
    with proof.open("wb") as stream:
        writer.write(stream)
    writer.close()
    proof_sha256 = hashlib.sha256(proof.read_bytes()).hexdigest()
    changed = evidence.model_copy(
        update={
            "result": evidence.result.model_copy(
                update={"output_pdf_sha256": proof_sha256}
            ),
            "proof_pdf_sha256": proof_sha256,
        }
    )
    evidence_path.write_text(changed.model_dump_json(indent=2), encoding="utf-8")
    with pytest.raises(ReviewDraftError, match="media box does not match"):
        build_review_draft(clear_root / "source.pdf", clear_root)

    blocked_root, _ = prepare_review_draft_run(
        tmp_path / "missing-source", blocked_page=1
    )
    (blocked_root / "pages/p0002/source-300dpi.png").unlink()
    with pytest.raises(ReviewDraftError, match="must be an existing run artifact"):
        build_review_draft(blocked_root / "source.pdf", blocked_root)


def test_review_draft_cannot_be_accepted_and_does_not_open_finalizer_gate(
    tmp_path: Path,
) -> None:
    run_root, document_id = prepare_review_draft_run(tmp_path, blocked_page=1)

    with pytest.raises(ReviewDraftError, match="can never be marked accepted"):
        build_review_draft(
            run_root / "source.pdf",
            run_root,
            accepted=True,  # type: ignore[arg-type]
        )

    artifact = build_review_draft(run_root / "source.pdf", run_root)
    assert artifact.accepted is False
    with pytest.raises(BookError):
        finalize_book(
            run_root / "source.pdf",
            run_root,
            decision=decision(document_id, (0, 1)),
        )


def test_whole_book_finalizer_rejects_partial_and_reordered_boundaries(
    tmp_path: Path,
) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=3)
    run_root = tmp_path / "run"
    run_root.mkdir()

    with pytest.raises(ValueError, match="requires page indexes exactly"):
        finalize_book(
            source_pdf,
            run_root,
            decision=decision(document_id, (0, 1)),
        )
    reordered = BookDecisionFile.model_construct(
        schema_version=1,
        document_id=document_id,
        reviewer="reviewer@example.test",
        reviewed_at=REVIEWED_AT,
        page_indexes=(1, 0, 2),
        layout_revisions=(),
        residue_waivers=(),
        notes=None,
    )
    with pytest.raises(ValueError, match="requires page indexes exactly"):
        finalize_book(source_pdf, run_root, decision=reordered)


def test_subset_scope_identity_and_outputs_are_strict_and_deterministic(
    tmp_path: Path,
) -> None:
    source_pdf = tmp_path / "source.pdf"
    document_id = make_source_pdf(source_pdf, pages=5)
    run_root = tmp_path / "run"
    run_root.mkdir()
    selected = (1, 3)
    build_book_evidence(run_root, document_id, selected)
    spec = FullBookRunSpec(
        document_id=document_id,
        source_sha256=document_id,
        page_count=5,
        stages=(BookStage.PROOF,),
        stage_configs=(
            StageConfiguration(
                stage=BookStage.PROOF,
                adapter_id="fixture-proof",
                config_sha256="a" * 64,
            ),
        ),
    )
    write_ledger(
        run_root / LEDGER_ARTIFACT_NAME,
        create_ledger(spec, clock=lambda: REVIEWED_AT),
    )
    proofs = tuple(
        build_subset_proof_artifact(run_root, page_index) for page_index in selected
    )
    context = run_root / "context" / "p0001.ocr.json"
    context.parent.mkdir(parents=True)
    context.write_text('{"context":"v1"}', encoding="utf-8")
    dependency = ScopedArtifactDependency(
        consumer_page_index=1,
        consumer_stage=BookStage.TRANSLATE,
        dependency=ConsumedArtifactDependency(
            prerequisite_page_index=0,
            required_stage=BookStage.OCR,
            artifact_path=context.relative_to(run_root).as_posix(),
            artifact_sha256=hashlib.sha256(context.read_bytes()).hexdigest(),
        ),
    )
    scope = build_subset_scope(
        document_id=document_id,
        page_indexes=selected,
        finalizer_config_sha256="f" * 64,
        proofs=proofs,
        consumed_dependencies=(),
    )
    same = build_subset_scope(
        document_id=document_id,
        page_indexes=selected,
        finalizer_config_sha256="f" * 64,
        proofs=proofs,
        consumed_dependencies=(),
    )

    assert subset_scope_id(scope) == subset_scope_id(same)
    changed_evidence_proof = proofs[0].model_copy(
        update={"page_evidence_sha256": "d" * 64}
    )
    changed_evidence_scope = build_subset_scope(
        document_id=document_id,
        page_indexes=selected,
        finalizer_config_sha256="f" * 64,
        proofs=(changed_evidence_proof, proofs[1]),
    )
    changed_reference_proof = proofs[0].model_copy(
        update={"source_reference_pdf_sha256": "c" * 64}
    )
    changed_reference_scope = build_subset_scope(
        document_id=document_id,
        page_indexes=selected,
        finalizer_config_sha256="f" * 64,
        proofs=(changed_reference_proof, proofs[1]),
    )
    assert subset_scope_id(changed_evidence_scope) != subset_scope_id(scope)
    assert subset_scope_id(changed_reference_scope) != subset_scope_id(scope)
    artifact = finalize_subset(
        source_pdf,
        run_root,
        scope=scope,
        decision=decision(document_id, selected),
    )
    assert artifact.status == "pass"
    paths = subset_artifact_paths(run_root, scope)
    assert len(PdfReader(paths.translated_pdf, strict=True).pages) == 2
    assert paths.manifest_json.is_file()
    assert paths.audit_json.is_file()
    assert paths.report_json.is_file()
    changed_dependency = dependency.model_copy(
        update={
            "dependency": dependency.dependency.model_copy(
                update={"artifact_sha256": "e" * 64}
            )
        }
    )
    changed_scope = build_subset_scope(
        document_id=document_id,
        page_indexes=selected,
        finalizer_config_sha256="f" * 64,
        proofs=proofs,
        consumed_dependencies=(changed_dependency,),
    )
    assert subset_scope_id(changed_scope) != subset_scope_id(scope)
    ledger = read_ledger(run_root / LEDGER_ARTIFACT_NAME)
    pages = list(ledger.pages)
    proof_path = book_page_dir(run_root, 1) / "proof.pdf"
    consumed_entry = StageEntry(
        stage=BookStage.PROOF,
        state=StageState.COMPLETE,
        attempts=1,
        updated_at=ledger.updated_at,
        input_identity="b" * 64,
        config_identity="c" * 64,
        output_artifact=proof_path.relative_to(run_root).as_posix(),
        output_sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest(),
        consumed_dependencies=(dependency.dependency,),
    )
    pages[1] = PageLedger(page_index=1, stages=(consumed_entry,))
    write_ledger(
        run_root / LEDGER_ARTIFACT_NAME,
        ledger.model_copy(update={"pages": tuple(pages)}),
    )
    with pytest.raises(ValueError, match="every exact persisted"):
        finalize_subset(
            source_pdf,
            run_root,
            scope=scope,
            decision=decision(document_id, selected),
        )
