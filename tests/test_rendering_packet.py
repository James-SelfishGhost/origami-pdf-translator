from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError
from pypdf import PdfReader
from reportlab.pdfgen import canvas
from typer.testing import CliRunner

import origami_pdf.cli as cli_module
import origami_pdf.rendering.packet as packet_module
from origami_pdf.ocr import BackendMetadata, OCRPage, OCRRegion, write_ocr_page
from origami_pdf.rendering import (
    AuditCheck,
    AuditReport,
    AuditStatus,
    Disposition,
    NormalizedPoint,
    NormalizedPolygon,
    PacketArtifact,
    PacketBuildSpec,
    PacketDecisionFile,
    PacketError,
    PacketLayoutRevision,
    PacketPageResult,
    PacketPageText,
    PacketResidueEvidence,
    PacketResidueWaiver,
    PageProofArtifact,
    ProofAuditError,
    RegionDisposition,
    assemble_pdf,
    audit_packet_correction_provenance,
    audit_packet_page_order,
    audit_packet_region_coverage,
    audit_packet_residue_waivers,
    audit_packet_searchability,
    audit_page_boxes,
    packet_status,
    read_packet_artifact,
    render_packet,
    render_packet_report,
)
from origami_pdf.rendering.models import NormalizedBox, ResolvedTextPlacement
from origami_pdf.translation import (
    TranslationArtifact,
    TranslationBatchResult,
    TranslationResult,
    TranslationReview,
    TranslationScorecard,
    TranslatorProvenance,
    write_translation_scorecard,
)
from origami_pdf.translation.revisions import (
    TranslationRevisionEntry,
    TranslationRevisionFile,
)

PAGE_SIZE = (200.0, 120.0)
IMAGE_SIZE = (200, 120)
PACKET_PAGES = (0, 1, 2, 3, 4, 5)
REVIEWER_MODEL = "reviewer/model"
PROVENANCE = TranslatorProvenance(
    requested_model="provider/model",
    resolved_model="provider/model-version",
    provider="provider",
    prompt_version="v1",
)


def english_for(page_index: int) -> str:
    return f"Valley fold page marker {page_index + 1}"


def read_packet_build_spec_payload(payload: dict[str, Any]) -> PacketBuildSpec:
    """Validate a spec exactly as the strict on-disk JSON reader does."""

    return PacketBuildSpec.model_validate_json(json.dumps(payload))


def read_packet_decision_payload(payload: dict[str, Any]) -> PacketDecisionFile:
    """Validate a decision exactly as the strict on-disk JSON reader does."""

    return PacketDecisionFile.model_validate_json(json.dumps(payload))


def request_sha256(page_index: int) -> str:
    return hashlib.sha256(f"request-{page_index}".encode()).hexdigest()


def write_single_page_pdf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = canvas.Canvas(str(path), pagesize=PAGE_SIZE)
    document.setFont("Helvetica", 11)
    document.drawString(12, 60, text)
    document.showPage()
    document.save()


def make_source_pdf(path: Path, pages: int = 6) -> None:
    document = canvas.Canvas(str(path), pagesize=PAGE_SIZE)
    for index in range(pages):
        document.setFont("Helvetica", 11)
        document.drawString(12, 60, f"source {index}")
        document.showPage()
    document.save()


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
    regions = tuple(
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
    )
    write_ocr_page(
        path,
        OCRPage(
            document_id=document_id,
            source_image_sha256=image_sha256,
            page_index=page_index,
            width_px=IMAGE_SIZE[0],
            height_px=IMAGE_SIZE[1],
            regions=regions,
            backend=backend,
        ),
    )


def make_translation(
    *,
    page_index: int,
    document_id: str,
    image_sha256: str,
    review_status: str = "accepted",
    english: str | None = None,
) -> TranslationArtifact:
    text = english if english is not None else english_for(page_index)
    review = TranslationReview(
        status=review_status,  # type: ignore[arg-type]
        model=REVIEWER_MODEL,
        provider="provider",
        findings=[],
    )
    result = TranslationResult(
        region_id="r1",
        source_text="谷折りする",
        english=text,
        glossary_terms=[],
        preserve_tokens=[],
        confidence="high",
        ambiguities=[],
        needs_review=False,
        review_reason=None,
        translator=PROVENANCE,
        review=review,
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
            results=[result],
            provenance=PROVENANCE,
        ),
    )


def make_revision_file(
    *,
    page_index: int,
    accepted: bool = True,
    english: str | None = None,
    source_request: str | None = None,
) -> TranslationRevisionFile:
    return TranslationRevisionFile(
        source_request_sha256=source_request or request_sha256(page_index),
        reviewer_model=REVIEWER_MODEL,
        reviewer_provider="provider",
        accepted_region_ids=["r1"] if accepted else [],
        revisions=(
            []
            if accepted
            else [
                TranslationRevisionEntry(
                    region_id="r1",
                    english=english or english_for(page_index),
                    disposition="revised",
                    severity="warning",
                    category="translation",
                    rationale="Reviewer replaced the machine wording.",
                )
            ]
        ),
    )


def criterion() -> dict[str, Any]:
    return {"status": "pass", "notes": None}


def make_scorecard(
    *,
    page_index: int,
    document_id: str,
    image_sha256: str,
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
        reviewed_at=datetime(2026, 8, 16, 12, 0, tzinfo=UTC),
    )


def build_packet_inputs(
    tmp_path: Path,
    *,
    page_indexes: tuple[int, ...] = PACKET_PAGES,
    accepted_pages: tuple[int, ...] | None = None,
    layout_revisions: tuple[PacketLayoutRevision, ...] = (),
    residue_waivers: tuple[PacketResidueWaiver, ...] = (),
    post_clean_region_ids: dict[int, tuple[str, ...]] | None = None,
    reviewer: str = "reviewer@example.com",
) -> tuple[Path, Path]:
    """Write a complete, identity-consistent packet spec and decision file."""

    root = tmp_path / "inputs"
    root.mkdir(parents=True, exist_ok=True)
    source_pdf = tmp_path / "source.pdf"
    make_source_pdf(source_pdf, pages=max(page_indexes) + 1)
    document_id = hashlib.sha256(source_pdf.read_bytes()).hexdigest()
    accepted = page_indexes if accepted_pages is None else accepted_pages
    residue = post_clean_region_ids or {}

    pages: list[dict[str, Any]] = []
    for page_index in page_indexes:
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
                review_status="accepted" if page_index in accepted else "revised",
            ).model_dump_json(indent=2),
            encoding="utf-8",
        )
        revision_json = root / f"p{page_index:04d}.revision.json"
        revision_json.write_text(
            make_revision_file(
                page_index=page_index, accepted=page_index in accepted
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
        post_clean_json = root / f"p{page_index:04d}.postclean.json"
        make_ocr_page(
            post_clean_json,
            page_index=0,
            document_id="0" * 64,
            image_sha256="0" * 64,
            region_ids=residue.get(page_index, ()),
        )
        pages.append(
            {
                "page_index": page_index,
                "source_image": image.name,
                "ocr_json": ocr_json.name,
                "translation_json": translation_json.name,
                "revision_json": revision_json.name,
                "scorecard_json": scorecard_json.name,
                "post_clean_ocr_json": post_clean_json.name,
            }
        )

    decision_path = root / "packet.decision.json"
    decision_path.write_text(
        PacketDecisionFile(
            document_id=document_id,
            reviewer=reviewer,
            reviewed_at=datetime(2026, 8, 16, 12, 0, tzinfo=UTC),
            page_indexes=page_indexes,
            layout_revisions=layout_revisions,
            residue_waivers=residue_waivers,
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    spec_path = root / "packet.spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "document_id": document_id,
                "decision_json": decision_path.name,
                "pages": pages,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return source_pdf, spec_path


def declare_residue_waivers(
    spec_path: Path,
    requested: dict[int, tuple[str, ...]],
    *,
    evidence_path: str | None = None,
    evidence_sha256: str | None = None,
) -> None:
    """Bind residue waivers to the packet's own declared post-clean OCR evidence."""

    root = spec_path.parent
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    declared = {
        int(page["page_index"]): str(page["post_clean_ocr_json"])
        for page in spec["pages"]
    }
    waivers: list[dict[str, Any]] = []
    for page_index, region_ids in requested.items():
        evidence = declared[page_index]
        digest = hashlib.sha256((root / evidence).read_bytes()).hexdigest()
        waivers.extend(
            {
                "page_index": page_index,
                "region_id": region_id,
                "evidence_path": evidence_path or evidence,
                "evidence_sha256": evidence_sha256 or digest,
                "reason": "Publisher seal is artwork, not instruction text.",
            }
            for region_id in region_ids
        )
    decision_path = root / "packet.decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision["residue_waivers"] = waivers
    decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")


def stub_render_page_proof(
    monkeypatch: pytest.MonkeyPatch,
    *,
    failing_pages: frozenset[int] = frozenset(),
    unproven_residue_pages: frozenset[int] = frozenset(),
    residue_failure_pages: frozenset[int] = frozenset(),
    geometry_failure_pages: frozenset[int] = frozenset(),
) -> dict[int, dict[str, Any]]:
    """Replace page rendering with deterministic single-page proof bundles."""

    seen: dict[int, dict[str, Any]] = {}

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
        placement_overrides: Any = None,
        placement_orientation_overrides: Any = None,
        cleanup_overrides: Any = None,
        cleanup_exclusions: Any = None,
        marker_cleanup_overrides: Any = None,
        supplemental_cleanup_overrides: Any = None,
    ) -> PageProofArtifact:
        page = json.loads(Path(ocr_json).read_text(encoding="utf-8"))
        page_index = int(page["page_index"])
        seen[page_index] = {
            "placement_overrides": placement_overrides,
            "placement_orientation_overrides": placement_orientation_overrides,
            "cleanup_overrides": cleanup_overrides,
            "cleanup_exclusions": cleanup_exclusions,
            "marker_cleanup_overrides": marker_cleanup_overrides,
            "supplemental_cleanup_overrides": supplemental_cleanup_overrides,
        }
        output = Path(output_pdf)
        reference = Path(bundle_dir) / f"{output.stem}.source.pdf"
        cleaned = Path(bundle_dir) / f"{output.stem}.cleaned.png"
        write_single_page_pdf(output, english_for(page_index))
        write_single_page_pdf(reference, f"source {page_index}")
        Image.new("RGB", IMAGE_SIZE, (250, 248, 240)).save(cleaned)
        failed = page_index in failing_pages
        unproven = page_index in unproven_residue_pages
        residue_finding = page_index in residue_failure_pages
        geometry_failure = page_index in geometry_failure_pages

        def status_for(name: str) -> AuditStatus:
            if name == "page_boxes" and geometry_failure:
                return AuditStatus.FAIL
            if name != "raster_japanese_residue":
                return AuditStatus.PASS
            if failed or residue_finding:
                return AuditStatus.FAIL
            return AuditStatus.NOT_RUN if unproven else AuditStatus.PASS

        def message_for(name: str) -> str:
            if name == "raster_japanese_residue" and residue_finding:
                return "raster OCR found Japanese residue: '谷折'"
            return "fixture check"

        checks = tuple(
            AuditCheck(
                name=name,
                status=status_for(name),
                blocking=True,
                message=message_for(name),
            )
            for name in (
                "page_boxes",
                "visual_integrity_outside_masks",
                "raster_japanese_residue",
            )
        )
        artifact = PageProofArtifact(
            document_id=hashlib.sha256(Path(source_pdf).read_bytes()).hexdigest(),
            source_image_sha256=hashlib.sha256(
                Path(source_image).read_bytes()
            ).hexdigest(),
            output_pdf_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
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
            audit=AuditReport(
                status=(
                    AuditStatus.FAIL
                    if failed or residue_finding or geometry_failure
                    else AuditStatus.BLOCKED
                    if unproven
                    else AuditStatus.PASS
                ),
                checks=checks,
            ),
        )
        Path(artifact_json).parent.mkdir(parents=True, exist_ok=True)
        Path(artifact_json).write_text(
            artifact.model_dump_json(indent=2), encoding="utf-8"
        )
        if failed or unproven or residue_finding or geometry_failure:
            raise ProofAuditError(artifact, Path(artifact_json))
        return artifact

    monkeypatch.setattr(packet_module, "render_page_proof", fake)
    return seen


def test_packet_spec_requires_six_to_ten_unique_ordered_pages() -> None:
    def page(index: int) -> dict[str, Any]:
        return {
            "page_index": index,
            "source_image": f"p{index}.png",
            "ocr_json": f"p{index}.ocr.json",
            "translation_json": f"p{index}.translation.json",
            "revision_json": f"p{index}.revision.json",
            "scorecard_json": f"p{index}.scorecard.json",
        }

    def spec(pages: list[dict[str, Any]]) -> PacketBuildSpec:
        return read_packet_build_spec_payload(
            {
                "schema_version": 1,
                "document_id": "a" * 64,
                "decision_json": "decision.json",
                "pages": pages,
            }
        )

    with pytest.raises(ValidationError, match="at least 6 item"):
        spec([page(index) for index in range(5)])

    with pytest.raises(ValidationError, match="at most 10 item"):
        spec([page(index) for index in range(11)])

    with pytest.raises(ValidationError, match="ascending source document order"):
        spec([page(1), page(0), page(2), page(3), page(4), page(5)])

    with pytest.raises(ValidationError, match="page indexes must be unique"):
        spec([page(0), page(0), page(2), page(3), page(4), page(5)])

    assert [item.page_index for item in spec([page(i) for i in range(6)]).pages] == [
        0,
        1,
        2,
        3,
        4,
        5,
    ]


def test_packet_decision_requires_timezone_aware_provenance_inside_the_packet() -> None:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "document_id": "a" * 64,
        "reviewer": "reviewer@example.com",
        "reviewed_at": "2026-08-16T12:00:00",
        "page_indexes": [0, 1, 2, 3, 4, 5],
    }

    with pytest.raises(ValidationError, match="timezone-aware"):
        read_packet_decision_payload(payload)

    payload["reviewed_at"] = "2026-08-16T12:00:00+00:00"
    decision = read_packet_decision_payload(payload)
    assert decision.reviewed_at.utcoffset() is not None

    with pytest.raises(ValidationError, match="outside the packet"):
        read_packet_decision_payload(
            payload
            | {
                "residue_waivers": [
                    {
                        "page_index": 99,
                        "region_id": "r1",
                        "evidence_path": "postclean/p99.json",
                        "evidence_sha256": "b" * 64,
                        "reason": "Ink stamp is not translatable text.",
                    }
                ]
            }
        )

    with pytest.raises(ValidationError, match="relative path without"):
        read_packet_decision_payload(
            payload
            | {
                "residue_waivers": [
                    {
                        "page_index": 0,
                        "region_id": "r1",
                        "evidence_path": "../secrets/p1.json",
                        "evidence_sha256": "b" * 64,
                        "reason": "Ink stamp is not translatable text.",
                    }
                ]
            }
        )


def test_page_failure_persists_inspectable_packet_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, spec_path = build_packet_inputs(tmp_path)
    stub_render_page_proof(monkeypatch, failing_pages=frozenset({2}))
    output_dir = tmp_path / "packet"

    with pytest.raises(PacketError) as raised:
        render_packet(source_pdf, spec_path, output_dir)

    artifact_path = output_dir / "packet.audit.json"
    artifact = read_packet_artifact(artifact_path)
    assert raised.value.artifact_path == artifact_path
    assert artifact.status is AuditStatus.FAIL
    assert [page.page_index for page in artifact.pages] == list(PACKET_PAGES)
    assert artifact.check("packet_page_proofs").status is AuditStatus.FAIL
    assert "source pages [3]" in artifact.check("packet_page_proofs").message
    assert artifact.check("packet_raster_residue").status is AuditStatus.FAIL
    failed = next(page for page in artifact.pages if page.page_index == 2)
    assert failed.status is AuditStatus.FAIL
    assert failed.error is not None and "evidence persisted" in failed.error
    # Every page is still rendered so the reviewer sees complete evidence.
    assert all(page.output_pdf is not None for page in artifact.pages)
    assert artifact.packet_pdf is not None
    assert Path(artifact.report_html or "").is_file()


def test_render_packet_persists_page_progress_before_and_after_each_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from origami_pdf.progress import RunProgressState
    from origami_pdf.progress import write_progress as atomic_progress_write

    source_pdf, spec_path = build_packet_inputs(tmp_path)
    stub_render_page_proof(monkeypatch)
    snapshots: list[dict[str, Any]] = []

    def capture(path: Path, progress: Any) -> bool:
        snapshots.append(progress.model_dump(mode="json"))
        return atomic_progress_write(path, progress)

    monkeypatch.setattr(packet_module, "write_progress", capture)
    artifact = render_packet(source_pdf, spec_path, tmp_path / "packet")

    assert artifact.status is AuditStatus.PASS
    assert [page["state"] for page in snapshots[0]["pages"]] == ["pending"] * len(
        PACKET_PAGES
    )
    assert [snapshot["pages"][0]["state"] for snapshot in snapshots[:3]] == [
        "pending",
        "running",
        "complete",
    ]
    for page_index in PACKET_PAGES:
        observed = [snapshot["pages"][page_index]["state"] for snapshot in snapshots]
        assert "running" in observed
        assert observed[-1] == "complete"
    assert snapshots[-1]["status"] == RunProgressState.COMPLETE.value
    assert snapshots[-1]["result_artifact"] == "packet.audit.json"
    assert snapshots[-1]["report_artifact"] == "packet.report.html"


def test_failed_packet_retains_audit_when_final_progress_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from origami_pdf.progress import RunProgressState
    from origami_pdf.progress import write_progress as atomic_progress_write

    source_pdf, spec_path = build_packet_inputs(tmp_path)
    stub_render_page_proof(monkeypatch, failing_pages=frozenset({2}))
    output_dir = tmp_path / "packet"

    def fail_final(path: Path, progress: Any) -> bool:
        if progress.status is not RunProgressState.RUNNING:
            raise OSError("progress disk unavailable")
        return atomic_progress_write(path, progress)

    monkeypatch.setattr(packet_module, "write_progress", fail_final)
    with pytest.raises(PacketError) as raised:
        render_packet(source_pdf, spec_path, output_dir)

    assert isinstance(raised.value.progress_error, OSError)
    assert "final progress update failed" in str(raised.value)
    assert raised.value.artifact_path.is_file()
    assert Path(raised.value.artifact.report_html or "").is_file()


def test_missing_page_source_image_still_persists_ordered_packet_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = (0, 1, 2, 3, 4, 5, 6)
    source_pdf, spec_path = build_packet_inputs(tmp_path, page_indexes=pages)
    stub_render_page_proof(monkeypatch)
    (spec_path.parent / "p0003.png").unlink()
    output_dir = tmp_path / "packet"

    with pytest.raises(PacketError) as raised:
        render_packet(source_pdf, spec_path, output_dir)

    artifact_path = output_dir / "packet.audit.json"
    assert raised.value.artifact_path == artifact_path
    assert output_dir.is_dir()
    assert artifact_path.is_file()
    artifact = read_packet_artifact(artifact_path)
    assert artifact.status is AuditStatus.FAIL
    assert Path(artifact.report_html or "").is_file()
    assert [page.page_index for page in artifact.pages] == list(pages)
    inputs = artifact.check("packet_inputs")
    assert inputs.status is AuditStatus.FAIL
    assert "page 4:" in inputs.message
    assert "p0003.png" in inputs.message
    assert "page 3:" not in inputs.message
    failed = next(page for page in artifact.pages if page.page_index == 3)
    assert failed.status is AuditStatus.FAIL
    assert failed.error is not None and "p0003.png" in failed.error
    assert failed.source_image_sha256 is None
    assert failed.ocr_sha256 is None
    assert failed.output_pdf is None
    # Every other page is still rendered so the reviewer sees complete evidence.
    assert all(
        page.output_pdf is not None for page in artifact.pages if page.page_index != 3
    )
    assert all(
        page.status is AuditStatus.PASS
        for page in artifact.pages
        if page.page_index != 3
    )
    assert artifact.packet_pdf is None
    report = Path(artifact.report_html or "").read_text(encoding="utf-8")
    assert "p0003.png" in report


def test_directory_and_unhashable_page_inputs_fail_only_their_own_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = (0, 1, 2, 3, 4, 5, 6)
    source_pdf, spec_path = build_packet_inputs(tmp_path, page_indexes=pages)
    stub_render_page_proof(monkeypatch)
    scorecard = spec_path.parent / "p0002.scorecard.json"
    scorecard.unlink()
    scorecard.mkdir()
    real_sha256_file = packet_module.sha256_file

    def refuse_one_hash(path: Path) -> str:
        if Path(path).name == "p0005.ocr.json":
            raise PermissionError(13, "Permission denied", str(path))
        return real_sha256_file(path)

    monkeypatch.setattr(packet_module, "sha256_file", refuse_one_hash)
    output_dir = tmp_path / "packet"

    with pytest.raises(PacketError):
        render_packet(source_pdf, spec_path, output_dir)

    artifact = read_packet_artifact(output_dir / "packet.audit.json")
    assert artifact.status is AuditStatus.FAIL
    assert Path(artifact.report_html or "").is_file()
    assert [page.page_index for page in artifact.pages] == list(pages)
    inputs = artifact.check("packet_inputs")
    assert inputs.status is AuditStatus.FAIL
    assert "page 3: scorecard" in inputs.message
    assert "is not a regular file" in inputs.message
    assert "page 6: OCR" in inputs.message
    assert "cannot be hashed" in inputs.message
    for page_index in (2, 5):
        failed = next(page for page in artifact.pages if page.page_index == page_index)
        assert failed.status is AuditStatus.FAIL
        assert failed.error is not None
        assert failed.scorecard_sha256 is None
        assert failed.output_pdf is None
    assert all(
        page.status is AuditStatus.PASS and page.output_pdf is not None
        for page in artifact.pages
        if page.page_index not in {2, 5}
    )
    assert artifact.packet_pdf is None
    assert artifact.check("packet_page_proofs").status is AuditStatus.FAIL


def test_unresolved_page_input_paths_are_never_overwritten_by_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, spec_path = build_packet_inputs(tmp_path)
    stub_render_page_proof(monkeypatch)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec["pages"][3]["post_clean_ocr_json"] = "../packet/packet.audit.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    output_dir = tmp_path / "packet"

    with pytest.raises(ValueError, match="would overwrite inputs"):
        render_packet(source_pdf, spec_path, output_dir)

    assert not output_dir.exists()


def test_missing_residue_proof_blocks_the_packet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, spec_path = build_packet_inputs(tmp_path)
    stub_render_page_proof(monkeypatch, unproven_residue_pages=frozenset({4}))
    output_dir = tmp_path / "packet"

    with pytest.raises(PacketError) as raised:
        render_packet(source_pdf, spec_path, output_dir)

    artifact = read_packet_artifact(output_dir / "packet.audit.json")
    assert artifact.status is AuditStatus.BLOCKED
    residue = artifact.check("packet_raster_residue")
    assert residue.status is AuditStatus.BLOCKED
    assert "page 5" in residue.message
    assert artifact.check("packet_page_proofs").status is AuditStatus.BLOCKED
    assert "packet_raster_residue" in str(raised.value)
    unproven = next(page for page in artifact.pages if page.page_index == 4)
    assert unproven.status is AuditStatus.BLOCKED
    assert unproven.audit is not None


def test_passing_packet_assembles_ordered_boxes_and_applies_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    override = PacketLayoutRevision(
        page_index=3,
        region_id="r1",
        replacement_box=NormalizedBox(left=0.1, top=0.5, right=0.6, bottom=0.6),
        orientation="horizontal",
        reason="Vertical title must be relocated horizontally.",
    )
    source_pdf, spec_path = build_packet_inputs(tmp_path, layout_revisions=(override,))
    seen = stub_render_page_proof(monkeypatch)
    output_dir = tmp_path / "packet"

    artifact = render_packet(source_pdf, spec_path, output_dir)

    assert artifact.status is AuditStatus.PASS
    assert artifact.check("packet_page_order").status is AuditStatus.PASS
    assert artifact.check("packet_page_boxes").status is AuditStatus.PASS
    assert artifact.check("packet_searchability").status is AuditStatus.PASS
    assert artifact.check("packet_unicode_residue").status is AuditStatus.PASS
    assert artifact.check("packet_region_coverage").status is AuditStatus.PASS
    assert artifact.check("packet_correction_provenance").status is AuditStatus.PASS
    assert artifact.check("packet_reproducibility").status is AuditStatus.PASS
    assert seen[3]["placement_overrides"] == {"r1": override.replacement_box}
    assert seen[3]["placement_orientation_overrides"] == {"r1": "horizontal"}
    assert seen[0]["placement_overrides"] is None
    assert seen[0]["placement_orientation_overrides"] is None
    assert seen[3]["cleanup_overrides"] is None
    assert seen[0]["cleanup_overrides"] is None

    packet_pdf = Path(artifact.packet_pdf or "")

    reader = PdfReader(packet_pdf, strict=True)
    metadata = reader.metadata
    assert metadata is not None
    assert metadata["/Title"] == "Private Machine-Assisted English Translation"
    assert metadata["/Subject"] == "Private machine-assisted English translation"
    assert metadata["/Creator"] == "origami-pdf"
    assert metadata["/Producer"] == "origami-pdf"
    assert metadata["/OrigamiPDFSourceSHA256"] == artifact.document_id
    metadata_text = "\n".join(str(value) for value in metadata.values())
    assert str(source_pdf) not in metadata_text
    assert source_pdf.name not in metadata_text
    assert artifact.reviewer not in metadata_text
    reference_metadata = PdfReader(
        Path(artifact.source_reference_pdf or ""), strict=True
    ).metadata
    assert (
        reference_metadata is None
        or "/OrigamiPDFSourceSHA256" not in reference_metadata
    )
    assert len(reader.pages) == len(PACKET_PAGES)
    for position, page in enumerate(reader.pages):
        assert english_for(position) in (page.extract_text() or "")
        assert (float(page.mediabox.width), float(page.mediabox.height)) == PAGE_SIZE


def test_reviewed_cleanup_box_is_passed_as_cleanup_geometry_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cleanup_box = NormalizedBox(
        left=0.15731462925851702,
        top=0.9099368560983716,
        right=0.2755511022044088,
        bottom=0.939514788966434,
    )
    override = PacketLayoutRevision(
        page_index=3,
        region_id="r1",
        cleanup_box=cleanup_box,
        reason="OCR clipped the trailing glyph out of its own polygon.",
    )
    source_pdf, spec_path = build_packet_inputs(tmp_path, layout_revisions=(override,))
    seen = stub_render_page_proof(monkeypatch)

    artifact = render_packet(source_pdf, spec_path, tmp_path / "packet")

    assert artifact.status is AuditStatus.PASS
    assert seen[3]["cleanup_overrides"] == {"r1": cleanup_box}
    assert seen[3]["placement_overrides"] is None
    assert seen[3]["placement_orientation_overrides"] is None
    assert seen[0]["cleanup_overrides"] is None
    reviewed_page = next(page for page in artifact.pages if page.page_index == 3)
    assert reviewed_page.cleanup_override_region_ids == ("r1",)
    assert reviewed_page.layout_revision_region_ids == ()
    provenance = artifact.check("packet_correction_provenance")
    assert provenance.status is AuditStatus.PASS
    assert "page 4 region r1" in provenance.message
    report = Path(artifact.report_html or "").read_text(encoding="utf-8")
    assert "Cleanup mask box" in report
    assert "Reviewed cleanup mask overrides: r1" in report
    assert seen[3]["cleanup_exclusions"] is None
    assert reviewed_page.cleanup_exclusion_region_ids == ()
    assert "reviewed protected cleanup exclusions: none" in provenance.message


def test_reviewed_supplemental_cleanup_is_passed_and_audited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cleanup_box = NormalizedBox(left=0.3, top=0.7, right=0.34, bottom=0.72)
    override = PacketLayoutRevision(
        page_index=3,
        region_id="r1",
        supplemental_cleanup_boxes=(cleanup_box,),
        reason=(
            "The OCR polygon stitched this caption into r1's translated English "
            "but omitted its separate source pixels."
        ),
    )
    source_pdf, spec_path = build_packet_inputs(tmp_path, layout_revisions=(override,))
    seen = stub_render_page_proof(monkeypatch)

    artifact = render_packet(source_pdf, spec_path, tmp_path / "packet")

    assert artifact.status is AuditStatus.PASS
    assert seen[3]["supplemental_cleanup_overrides"] == {"r1": (cleanup_box,)}
    assert seen[0]["supplemental_cleanup_overrides"] is None
    provenance = artifact.check("packet_correction_provenance")
    assert provenance.status is AuditStatus.PASS
    assert "reviewed supplemental cleanup boxes: page 4 region r1" in (
        provenance.message
    )
    report = Path(artifact.report_html or "").read_text(encoding="utf-8")
    assert "Supplemental cleanup boxes" in report


def test_reviewed_cleanup_exclusion_is_passed_as_protected_geometry_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    symbol_box = NormalizedBox(left=0.49, top=0.26, right=0.715, bottom=0.71)
    leader_box = NormalizedBox(left=0.14, top=0.58, right=0.365, bottom=0.63)
    exclusion = PacketLayoutRevision(
        page_index=3,
        region_id="r1",
        cleanup_excluded_boxes=(symbol_box, leader_box),
        reason="The fold symbol and its leader line are source diagram ink.",
    )
    source_pdf, spec_path = build_packet_inputs(tmp_path, layout_revisions=(exclusion,))
    seen = stub_render_page_proof(monkeypatch)

    artifact = render_packet(source_pdf, spec_path, tmp_path / "packet")

    assert artifact.status is AuditStatus.PASS
    assert seen[3]["cleanup_exclusions"] == {"r1": (symbol_box, leader_box)}
    assert seen[3]["cleanup_overrides"] is None
    assert seen[3]["placement_overrides"] is None
    assert seen[3]["placement_orientation_overrides"] is None
    assert seen[0]["cleanup_exclusions"] is None
    reviewed_page = next(page for page in artifact.pages if page.page_index == 3)
    assert reviewed_page.cleanup_exclusion_region_ids == ("r1",)
    assert reviewed_page.cleanup_override_region_ids == ()
    assert reviewed_page.layout_revision_region_ids == ()
    provenance = artifact.check("packet_correction_provenance")
    assert provenance.status is AuditStatus.PASS
    assert "reviewed cleanup mask overrides: none" in provenance.message
    assert "reviewed protected cleanup exclusions: page 4 region r1" in (
        provenance.message
    )
    assert "[0.490000 0.260000 0.715000 0.710000]" in provenance.message
    assert "[0.140000 0.580000 0.365000 0.630000]" in provenance.message
    decision_path = Path(spec_path).parent / "packet.decision.json"
    assert (
        artifact.decision_sha256
        == hashlib.sha256(decision_path.read_bytes()).hexdigest()
    )
    report = Path(artifact.report_html or "").read_text(encoding="utf-8")
    assert "Protected exclusions" in report
    assert "Reviewed protected cleanup exclusions: r1" in report


def test_cleanup_exclusion_is_its_own_reviewed_decision() -> None:
    box = NormalizedBox(left=0.2, top=0.3, right=0.4, bottom=0.5)
    exclusion_only = read_packet_decision_payload(
        {
            "schema_version": 1,
            "document_id": "a" * 64,
            "reviewer": "reviewer@example.com",
            "reviewed_at": "2026-08-16T12:00:00+00:00",
            "page_indexes": [0, 1, 2, 3, 4, 5],
            "layout_revisions": [
                {
                    "page_index": 0,
                    "region_id": "r1",
                    "cleanup_excluded_boxes": [
                        {"left": 0.2, "top": 0.3, "right": 0.4, "bottom": 0.5}
                    ],
                    "reason": "Preserve the printed fold symbol.",
                }
            ],
        }
    )
    revision = exclusion_only.layout_revisions[0]
    assert revision.cleanup_excluded_boxes == (box,)
    assert revision.replacement_box is None
    assert revision.cleanup_box is None

    replacement_only = PacketLayoutRevision(
        page_index=0,
        region_id="r1",
        replacement_box=box,
        reason="Move the English clear of the banner edge.",
    )
    assert replacement_only.cleanup_excluded_boxes == ()
    cleanup_only = PacketLayoutRevision(
        page_index=0,
        region_id="r1",
        cleanup_box=box,
        reason="Widen the erased mask to the clipped glyph.",
    )
    assert cleanup_only.cleanup_excluded_boxes == ()
    supplemental_only = PacketLayoutRevision(
        page_index=0,
        region_id="r1",
        supplemental_cleanup_boxes=(box,),
        reason="Erase a nearby OCR fragment already represented by r1's English.",
    )
    assert supplemental_only.supplemental_cleanup_boxes == (box,)

    with pytest.raises(
        ValidationError, match="supplemental cleanup boxes must be distinct"
    ):
        PacketLayoutRevision(
            page_index=0,
            region_id="r1",
            supplemental_cleanup_boxes=(box, box),
            reason="Duplicate supplemental cleanup.",
        )


    with pytest.raises(ValidationError, match="cleanup exclusion boxes must be"):
        PacketLayoutRevision(
            page_index=0,
            region_id="r1",
            cleanup_excluded_boxes=(box, box),
            reason="Duplicate exclusion.",
        )


def test_reviewed_marker_cleanup_window_is_passed_as_reinclude_geometry_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The measured page-10 window: pixels [319, 2662, 330, 2664] of a 2026x2992
    # raster, inside the padding that protects a detected marker and strictly
    # outside that marker's exact component box.
    window = NormalizedBox(
        left=0.15745310957551825,
        top=0.8897058823529411,
        right=0.16288252714708787,
        bottom=0.8903743315508021,
    )
    revision = PacketLayoutRevision(
        page_index=3,
        region_id="r1",
        marker_cleanup_boxes=(window,),
        reason="A 21-pixel tip of the final す is trapped by the marker padding.",
    )
    source_pdf, spec_path = build_packet_inputs(tmp_path, layout_revisions=(revision,))
    seen = stub_render_page_proof(monkeypatch)

    artifact = render_packet(source_pdf, spec_path, tmp_path / "packet")

    assert artifact.status is AuditStatus.PASS
    assert seen[3]["marker_cleanup_overrides"] == {"r1": (window,)}
    assert seen[3]["cleanup_overrides"] is None
    assert seen[3]["cleanup_exclusions"] is None
    assert seen[3]["placement_overrides"] is None
    assert seen[3]["placement_orientation_overrides"] is None
    assert seen[0]["marker_cleanup_overrides"] is None
    reviewed_page = next(page for page in artifact.pages if page.page_index == 3)
    assert reviewed_page.marker_cleanup_region_ids == ("r1",)
    assert reviewed_page.cleanup_override_region_ids == ()
    assert reviewed_page.cleanup_exclusion_region_ids == ()
    assert reviewed_page.layout_revision_region_ids == ()
    provenance = artifact.check("packet_correction_provenance")
    assert provenance.status is AuditStatus.PASS
    assert "reviewed cleanup mask overrides: none" in provenance.message
    assert "reviewed protected cleanup exclusions: none" in provenance.message
    assert "reviewed marker cleanup windows: page 4 region r1" in provenance.message
    assert "[0.157453 0.889706 0.162883 0.890374]" in provenance.message
    decision_path = Path(spec_path).parent / "packet.decision.json"
    assert (
        artifact.decision_sha256
        == hashlib.sha256(decision_path.read_bytes()).hexdigest()
    )
    report = Path(artifact.report_html or "").read_text(encoding="utf-8")
    assert "Marker cleanup windows" in report
    assert "Reviewed marker cleanup windows: r1" in report


def test_replacement_cleanup_and_exclusion_boxes_never_imply_a_marker_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = NormalizedBox(left=0.14, top=0.58, right=0.365, bottom=0.63)
    revision = PacketLayoutRevision(
        page_index=3,
        region_id="r1",
        replacement_box=NormalizedBox(left=0.1, top=0.2, right=0.9, bottom=0.4),
        cleanup_box=NormalizedBox(left=0.11, top=0.19, right=0.91, bottom=0.41),
        cleanup_excluded_boxes=(box,),
        orientation="horizontal",
        reason="Move the English, widen the mask, and keep the leader line.",
    )
    source_pdf, spec_path = build_packet_inputs(tmp_path, layout_revisions=(revision,))
    seen = stub_render_page_proof(monkeypatch)

    artifact = render_packet(source_pdf, spec_path, tmp_path / "packet")

    assert artifact.status is AuditStatus.PASS
    assert seen[3]["marker_cleanup_overrides"] is None
    reviewed_page = next(page for page in artifact.pages if page.page_index == 3)
    assert reviewed_page.marker_cleanup_region_ids == ()
    provenance = artifact.check("packet_correction_provenance")
    assert "reviewed marker cleanup windows: none" in provenance.message


def test_marker_cleanup_window_is_its_own_reviewed_decision() -> None:
    box = NormalizedBox(left=0.2, top=0.3, right=0.4, bottom=0.5)
    window_only = read_packet_decision_payload(
        {
            "schema_version": 1,
            "document_id": "a" * 64,
            "reviewer": "reviewer@example.com",
            "reviewed_at": "2026-08-16T12:00:00+00:00",
            "page_indexes": [0, 1, 2, 3, 4, 5],
            "layout_revisions": [
                {
                    "page_index": 0,
                    "region_id": "r1",
                    "marker_cleanup_boxes": [
                        {"left": 0.2, "top": 0.3, "right": 0.4, "bottom": 0.5}
                    ],
                    "reason": "Erase the glyph tip trapped by the marker padding.",
                }
            ],
        }
    )
    revision = window_only.layout_revisions[0]
    assert revision.marker_cleanup_boxes == (box,)
    assert revision.replacement_box is None
    assert revision.cleanup_box is None
    assert revision.cleanup_excluded_boxes == ()

    for other in (
        PacketLayoutRevision(
            page_index=0,
            region_id="r1",
            replacement_box=box,
            reason="Move the English clear of the banner edge.",
        ),
        PacketLayoutRevision(
            page_index=0,
            region_id="r1",
            cleanup_box=box,
            reason="Widen the erased mask to the clipped glyph.",
        ),
        PacketLayoutRevision(
            page_index=0,
            region_id="r1",
            cleanup_excluded_boxes=(box,),
            reason="Preserve the printed fold symbol.",
        ),
    ):
        assert other.marker_cleanup_boxes == ()

    with pytest.raises(ValidationError, match="marker cleanup windows must be"):
        PacketLayoutRevision(
            page_index=0,
            region_id="r1",
            marker_cleanup_boxes=(box, box),
            reason="Duplicate window.",
        )

    with pytest.raises(
        ValidationError, match=r"window #1 overlaps cleanup exclusions \[1\]"
    ):
        PacketLayoutRevision(
            page_index=0,
            region_id="r1",
            cleanup_excluded_boxes=(box,),
            marker_cleanup_boxes=(
                NormalizedBox(left=0.3, top=0.4, right=0.5, bottom=0.6),
            ),
            reason="Contradictory window.",
        )


def test_assembled_packet_order_and_boxes_are_audited(tmp_path: Path) -> None:
    expected = tuple(
        PacketPageText(page_index=index, english=(english_for(index),))
        for index in range(3)
    )
    page_pdfs = []
    for index in range(3):
        path = tmp_path / f"page-{index}.pdf"
        write_single_page_pdf(path, english_for(index))
        page_pdfs.append(path)

    ordered = assemble_pdf(page_pdfs, tmp_path / "ordered.pdf")
    assert audit_packet_page_order(ordered, expected).status is AuditStatus.PASS
    assert audit_packet_searchability(ordered, expected).status is AuditStatus.PASS

    swapped = assemble_pdf(
        [page_pdfs[1], page_pdfs[0], page_pdfs[2]], tmp_path / "swapped.pdf"
    )
    wrong_order = audit_packet_page_order(swapped, expected)
    assert wrong_order.status is AuditStatus.FAIL
    assert "assembled packet order is wrong" in wrong_order.message

    short = assemble_pdf(page_pdfs[:2], tmp_path / "short.pdf")
    assert audit_packet_page_order(short, expected).status is AuditStatus.FAIL

    tall = tmp_path / "tall.pdf"
    document = canvas.Canvas(str(tall), pagesize=(PAGE_SIZE[0], PAGE_SIZE[1] + 50))
    document.drawString(12, 60, english_for(0))
    document.showPage()
    document.save()
    mismatched = assemble_pdf(
        [tall, page_pdfs[1], page_pdfs[2]], tmp_path / "boxes.pdf"
    )
    box_check = audit_page_boxes(ordered, mismatched)
    assert box_check.status is AuditStatus.FAIL
    assert "mediabox differs" in box_check.message


def test_residue_waiver_must_name_hashed_observed_residue(tmp_path: Path) -> None:
    evidence = (
        PacketResidueEvidence(
            page_index=1,
            evidence_path="postclean/p0002.json",
            evidence_sha256="b" * 64,
            residue_region_ids=("stamp",),
        ),
    )

    def waiver(**overrides: Any) -> PacketResidueWaiver:
        values: dict[str, Any] = {
            "page_index": 1,
            "region_id": "stamp",
            "evidence_path": "postclean/p0002.json",
            "evidence_sha256": "b" * 64,
            "reason": "Publisher seal is artwork, not instruction text.",
        }
        values.update(overrides)
        return PacketResidueWaiver(**values)

    exact = audit_packet_residue_waivers((waiver(),), evidence, PACKET_PAGES)
    assert exact.status is AuditStatus.PASS

    stale = audit_packet_residue_waivers(
        (waiver(evidence_sha256="c" * 64),), evidence, PACKET_PAGES
    )
    assert stale.status is AuditStatus.FAIL
    assert "stale evidence hash" in stale.message

    unobserved = audit_packet_residue_waivers(
        (waiver(region_id="not-in-evidence"),), evidence, PACKET_PAGES
    )
    assert unobserved.status is AuditStatus.FAIL
    assert "does not show" in unobserved.message

    wrong_file = audit_packet_residue_waivers(
        (waiver(evidence_path="postclean/other.json"),), evidence, PACKET_PAGES
    )
    assert wrong_file.status is AuditStatus.FAIL
    assert "names evidence" in wrong_file.message

    unproven_page = audit_packet_residue_waivers(
        (waiver(page_index=4),), evidence, PACKET_PAGES
    )
    assert unproven_page.status is AuditStatus.FAIL
    assert "no post-clean OCR evidence" in unproven_page.message

    assert (
        audit_packet_residue_waivers((), evidence, PACKET_PAGES).status
        is AuditStatus.PASS
    )


def test_correction_provenance_rejects_stale_and_uncovered_revisions() -> None:
    document_id = "a" * 64
    image_sha256 = "b" * 64
    revised = make_translation(
        page_index=0,
        document_id=document_id,
        image_sha256=image_sha256,
        review_status="revised",
        english="Reviewer wording",
    )
    covered = make_revision_file(
        page_index=0, accepted=False, english="Reviewer wording"
    )
    assert (
        audit_packet_correction_provenance({0: (revised, covered)}).status
        is AuditStatus.PASS
    )

    stale = make_revision_file(
        page_index=0,
        accepted=False,
        english="Reviewer wording",
        source_request="d" * 64,
    )
    stale_check = audit_packet_correction_provenance({0: (revised, stale)})
    assert stale_check.status is AuditStatus.FAIL
    assert "provenance is stale" in stale_check.message

    uncovered = make_revision_file(page_index=0, accepted=True)
    uncovered_check = audit_packet_correction_provenance({0: (revised, uncovered)})
    assert uncovered_check.status is AuditStatus.FAIL
    assert "revised with no revision entry" in uncovered_check.message

    drifted = make_revision_file(
        page_index=0, accepted=False, english="Different wording"
    )
    drift_check = audit_packet_correction_provenance({0: (revised, drifted)})
    assert drift_check.status is AuditStatus.FAIL
    assert "does not match its revision entry" in drift_check.message

    accepted = make_translation(
        page_index=0, document_id=document_id, image_sha256=image_sha256
    )
    mislabelled = audit_packet_correction_provenance({0: (accepted, covered)})
    assert mislabelled.status is AuditStatus.FAIL
    assert "not recorded as accepted" in mislabelled.message


def test_correction_provenance_accepts_explicit_mixed_page_reviewers() -> None:
    translation = make_translation(
        page_index=0,
        document_id="a" * 64,
        image_sha256="b" * 64,
    )
    first = translation.result.results[0]
    assert first.review is not None
    second = first.model_copy(
        update={
            "region_id": "r2",
            "review": first.review.model_copy(update={"model": "reviewer/two"}),
        }
    )
    mixed_translation = translation.model_copy(
        update={
            "source_region_ids": ["r1", "r2"],
            "result": translation.result.model_copy(
                update={
                    "requested_region_ids": ["r1", "r2"],
                    "results": [first, second],
                }
            ),
        }
    )
    mixed_revision = make_revision_file(page_index=0).model_copy(
        update={
            "reviewer_model": "mixed[reviewer/model,reviewer/two]",
            "accepted_region_ids": ["r1", "r2"],
        }
    )

    assert (
        audit_packet_correction_provenance(
            {0: (mixed_translation, mixed_revision)}
        ).status
        is AuditStatus.PASS
    )

    assert audit_packet_correction_provenance({}).status is AuditStatus.BLOCKED


def test_region_coverage_requires_exactly_one_disposition() -> None:
    expected = {0: ["r1", "r2"]}
    translated = RegionDisposition(
        region_id="r1",
        page_index=0,
        disposition=Disposition.TRANSLATED,
        english="Valley fold",
    )
    preserved = RegionDisposition(
        region_id="r2", page_index=0, disposition=Disposition.PRESERVED
    )

    assert (
        audit_packet_region_coverage(expected, [translated, preserved]).status
        is AuditStatus.PASS
    )

    missing = audit_packet_region_coverage(expected, [translated])
    assert missing.status is AuditStatus.FAIL
    assert "missing dispositions" in missing.message

    duplicated = audit_packet_region_coverage(
        expected, [translated, translated, preserved]
    )
    assert duplicated.status is AuditStatus.FAIL
    assert "duplicate dispositions" in duplicated.message

    unknown = audit_packet_region_coverage(
        expected,
        [
            translated,
            preserved,
            RegionDisposition(
                region_id="ghost", page_index=0, disposition=Disposition.PRESERVED
            ),
        ],
    )
    assert unknown.status is AuditStatus.FAIL
    assert "unknown regions" in unknown.message


def test_packet_report_escapes_reviewer_and_model_text(tmp_path: Path) -> None:
    injected = '<script>alert("x")</script>'
    checks = (
        AuditCheck(
            name="packet_page_proofs",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"page 1 failed: {injected}",
        ),
    )
    page = PacketPageResult(
        page_index=0,
        status=AuditStatus.FAIL,
        source_image=str(tmp_path / "packet" / "pages" / "p1.png"),
        source_image_sha256="a" * 64,
        ocr_sha256="a" * 64,
        translation_sha256="a" * 64,
        revision_sha256="a" * 64,
        scorecard_sha256="a" * 64,
        error=f"proof audit status is fail {injected}",
        dispositions=(
            RegionDisposition(
                region_id="r1",
                page_index=0,
                disposition=Disposition.TRANSLATED,
                english=f"Fold {injected}",
            ),
        ),
    )
    artifact = PacketArtifact(
        document_id="a" * 64,
        spec_sha256="b" * 64,
        decision_sha256="c" * 64,
        reviewer=f"reviewer {injected}",
        reviewed_at=datetime(2026, 8, 16, 12, 0, tzinfo=UTC),
        status=packet_status(checks),
        pages=(page,),
        residue_waivers=(
            PacketResidueWaiver(
                page_index=0,
                region_id="stamp",
                evidence_path="postclean/p0001.json",
                evidence_sha256="d" * 64,
                reason=f"seal {injected}",
            ),
        ),
        layout_revisions=(
            PacketLayoutRevision(
                page_index=0,
                region_id="r1",
                replacement_box=NormalizedBox(left=0.1, top=0.1, right=0.5, bottom=0.2),
                reason=f"relocate {injected}",
            ),
        ),
        checks=checks,
    )
    report_path = tmp_path / "packet" / "packet.report.html"

    report = render_packet_report(artifact, report_path)

    assert "<script>" not in report
    assert report.count("&lt;script&gt;") >= 5
    assert "&quot;x&quot;" in report
    assert "data:" not in report
    assert "base64" not in report
    assert 'src="' not in report
    assert '<a href="pages/p1.png">' in report


def test_packet_cli_rejects_external_output_without_acknowledgement(
    tmp_path: Path,
) -> None:
    source_pdf = tmp_path / "source.pdf"
    make_source_pdf(source_pdf)
    spec_json = tmp_path / "packet.spec.json"
    spec_json.write_text("{}", encoding="utf-8")

    result = CliRunner().invoke(
        cli_module.app,
        [
            "render-packet",
            str(source_pdf),
            str(spec_json),
            "--run-root",
            str(tmp_path / "runs"),
            "--output-dir",
            str(tmp_path / "outside"),
        ],
    )

    assert result.exit_code != 0
    assert "--allow-external-output" in result.output


def test_packet_cli_reports_failed_checks_and_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, spec_path = build_packet_inputs(tmp_path)
    stub_render_page_proof(monkeypatch, failing_pages=frozenset({0}))

    result = CliRunner().invoke(
        cli_module.app,
        [
            "render-packet",
            str(source_pdf),
            str(spec_path),
            "--run-root",
            str(tmp_path / "runs"),
        ],
    )

    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["packet_status"] == "fail"
    names = {check["name"]: check["status"] for check in payload["checks"]}
    assert names["packet_page_proofs"] == "fail"
    assert Path(payload["artifact"]).is_file()
    assert Path(payload["report"]).is_file()


def test_packet_cli_reports_unusable_page_inputs_and_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = (0, 1, 2, 3, 4, 5, 6)
    source_pdf, spec_path = build_packet_inputs(tmp_path, page_indexes=pages)
    stub_render_page_proof(monkeypatch)
    (spec_path.parent / "p0003.png").unlink()

    result = CliRunner().invoke(
        cli_module.app,
        [
            "render-packet",
            str(source_pdf),
            str(spec_path),
            "--run-root",
            str(tmp_path / "runs"),
        ],
    )

    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["packet_status"] == "fail"
    names = {check["name"]: check["status"] for check in payload["checks"]}
    assert names["packet_inputs"] == "fail"
    assert [page["page"] for page in payload["pages"]] == [index + 1 for index in pages]
    failed = next(page for page in payload["pages"] if page["page"] == 4)
    assert failed["status"] == "fail"
    assert failed["output"] is None
    assert "p0003.png" in failed["error"]
    assert Path(payload["artifact"]).is_file()
    assert Path(payload["report"]).is_file()


def test_exact_residue_waivers_pass_the_packet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, spec_path = build_packet_inputs(
        tmp_path, post_clean_region_ids={2: ("stamp",)}
    )
    declare_residue_waivers(spec_path, {2: ("stamp",)})
    stub_render_page_proof(monkeypatch, residue_failure_pages=frozenset({2}))
    output_dir = tmp_path / "packet"

    artifact = render_packet(source_pdf, spec_path, output_dir)

    assert artifact.status is AuditStatus.PASS
    assert artifact.check("packet_residue_waivers").status is AuditStatus.PASS
    residue = artifact.check("packet_raster_residue")
    assert residue.status is AuditStatus.PASS
    assert "1 exact residue waivers" in residue.message
    assert "page 3 regions ['stamp']" in residue.message
    proofs = artifact.check("packet_page_proofs")
    assert proofs.status is AuditStatus.PASS
    assert "source pages [3]" in proofs.message
    # Nothing else is relaxed by a residue waiver.
    assert artifact.check("packet_unicode_residue").status is AuditStatus.PASS
    assert artifact.check("packet_page_geometry").status is AuditStatus.PASS
    assert artifact.check("packet_visual_integrity").status is AuditStatus.PASS

    waived = next(page for page in artifact.pages if page.page_index == 2)
    assert waived.residue_region_ids == ("stamp",)
    # The page's own audit stays exactly as it failed.
    assert waived.status is AuditStatus.FAIL
    assert waived.audit is not None
    assert waived.audit.status is AuditStatus.FAIL
    assert waived.audit.check("raster_japanese_residue").status is AuditStatus.FAIL
    assert read_packet_artifact(output_dir / "packet.audit.json").status is (
        AuditStatus.PASS
    )
    report = Path(artifact.report_html or "").read_text(encoding="utf-8")
    assert "exact residue waivers: page 3 regions stamp" in report
    assert "Observed raster Japanese residue: stamp" in report


def test_partial_residue_waivers_leave_the_packet_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, spec_path = build_packet_inputs(
        tmp_path, post_clean_region_ids={2: ("stamp", "margin-note")}
    )
    declare_residue_waivers(spec_path, {2: ("stamp",)})
    stub_render_page_proof(monkeypatch, residue_failure_pages=frozenset({2}))
    output_dir = tmp_path / "packet"

    with pytest.raises(PacketError):
        render_packet(source_pdf, spec_path, output_dir)

    artifact = read_packet_artifact(output_dir / "packet.audit.json")
    assert artifact.status is AuditStatus.FAIL
    # The single waiver is exact, but it does not cover every observed region.
    assert artifact.check("packet_residue_waivers").status is AuditStatus.PASS
    residue = artifact.check("packet_raster_residue")
    assert residue.status is AuditStatus.FAIL
    assert "page 3: raster OCR found Japanese residue" in residue.message
    assert artifact.check("packet_page_proofs").status is AuditStatus.FAIL
    page = next(item for item in artifact.pages if item.page_index == 2)
    assert page.residue_region_ids == ("stamp", "margin-note")


def test_residue_waivers_never_excuse_another_page_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, spec_path = build_packet_inputs(
        tmp_path, post_clean_region_ids={2: ("stamp",)}
    )
    declare_residue_waivers(spec_path, {2: ("stamp",)})
    stub_render_page_proof(
        monkeypatch,
        residue_failure_pages=frozenset({2}),
        geometry_failure_pages=frozenset({2}),
    )
    output_dir = tmp_path / "packet"

    with pytest.raises(PacketError):
        render_packet(source_pdf, spec_path, output_dir)

    artifact = read_packet_artifact(output_dir / "packet.audit.json")
    assert artifact.status is AuditStatus.FAIL
    assert artifact.check("packet_residue_waivers").status is AuditStatus.PASS
    assert artifact.check("packet_page_geometry").status is AuditStatus.FAIL
    assert artifact.check("packet_page_proofs").status is AuditStatus.FAIL
    assert "source pages [3]" in artifact.check("packet_page_proofs").message
    # A page with a second blocking failure keeps failing residue too.
    assert artifact.check("packet_raster_residue").status is AuditStatus.FAIL


def test_stale_or_misnamed_residue_waivers_waive_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, spec_path = build_packet_inputs(
        tmp_path, post_clean_region_ids={2: ("stamp",)}
    )
    stub_render_page_proof(monkeypatch, residue_failure_pages=frozenset({2}))

    declare_residue_waivers(spec_path, {2: ("stamp",)}, evidence_sha256="c" * 64)
    with pytest.raises(PacketError):
        render_packet(source_pdf, spec_path, tmp_path / "stale")

    stale = read_packet_artifact(tmp_path / "stale" / "packet.audit.json")
    assert stale.status is AuditStatus.FAIL
    stale_waivers = stale.check("packet_residue_waivers")
    assert stale_waivers.status is AuditStatus.FAIL
    assert "stale evidence hash" in stale_waivers.message
    assert stale.check("packet_raster_residue").status is AuditStatus.FAIL
    assert stale.check("packet_page_proofs").status is AuditStatus.FAIL

    declare_residue_waivers(
        spec_path, {2: ("stamp",)}, evidence_path="postclean/other.json"
    )
    with pytest.raises(PacketError):
        render_packet(source_pdf, spec_path, tmp_path / "misnamed")

    misnamed = read_packet_artifact(tmp_path / "misnamed" / "packet.audit.json")
    assert misnamed.status is AuditStatus.FAIL
    misnamed_waivers = misnamed.check("packet_residue_waivers")
    assert misnamed_waivers.status is AuditStatus.FAIL
    assert "names evidence" in misnamed_waivers.message
    assert misnamed.check("packet_raster_residue").status is AuditStatus.FAIL
    assert misnamed.check("packet_page_proofs").status is AuditStatus.FAIL


def test_zero_residue_waivers_leave_residue_failure_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, spec_path = build_packet_inputs(
        tmp_path, post_clean_region_ids={2: ("stamp",)}
    )
    stub_render_page_proof(monkeypatch, residue_failure_pages=frozenset({2}))
    output_dir = tmp_path / "packet"

    with pytest.raises(PacketError):
        render_packet(source_pdf, spec_path, output_dir)

    artifact = read_packet_artifact(output_dir / "packet.audit.json")
    assert artifact.residue_waivers == ()
    assert artifact.status is AuditStatus.FAIL
    waivers = artifact.check("packet_residue_waivers")
    assert waivers.status is AuditStatus.PASS
    assert waivers.message == "no residue waivers were declared"
    residue = artifact.check("packet_raster_residue")
    assert residue.status is AuditStatus.FAIL
    assert "page 3: raster OCR found Japanese residue" in residue.message
    proofs = artifact.check("packet_page_proofs")
    assert proofs.status is AuditStatus.FAIL
    assert proofs.message == "page proofs failed on source pages [3]"
    page = next(item for item in artifact.pages if item.page_index == 2)
    assert page.residue_region_ids == ("stamp",)
    report = Path(artifact.report_html or "").read_text(encoding="utf-8")
    assert "No Japanese residue was waived." in report
    assert "Observed raster Japanese residue: stamp" in report
