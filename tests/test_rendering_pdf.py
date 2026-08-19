import hashlib
import json
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Literal, TypedDict

import numpy as np
import pytest
from PIL import Image, ImageChops, ImageDraw
from pypdf import PdfReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas
from typer.testing import CliRunner

import origami_pdf.cli as cli_module
import origami_pdf.rendering.assembly as assembly_module
import origami_pdf.rendering.audit as rendering_audit
import origami_pdf.rendering.workflow as rendering_workflow
from origami_pdf.rendering import (
    AssemblyError,
    AssemblyWriteError,
    AuditCheck,
    AuditReport,
    AuditStatus,
    CleanupConfig,
    Disposition,
    FontUnavailableError,
    NormalizedPoint,
    NormalizedPolygon,
    PageProofArtifact,
    PlacementGeometryError,
    PlacementOverlapError,
    ProofAuditError,
    RegionDisposition,
    SourcePolygon,
    TextFitError,
    TextPlacement,
    TypesetConfig,
    assemble_pdf,
    audit_japanese_residue,
    audit_pdf,
    audit_raster_japanese_residue,
    audit_visual_integrity,
    clean_page,
    render_page_proof,
    typeset_page,
)
from origami_pdf.rendering.audit import (
    audit_minimum_font_size,
    audit_protected_overlap,
    audit_text_contrast,
)
from origami_pdf.rendering.models import (
    CleanupRegion,
    NormalizedBox,
    ProtectedMarker,
    ResolvedTextPlacement,
    TypesetResult,
    normalized_box_pixel_bounds,
    normalized_box_polygon,
)
from origami_pdf.rendering.workflow import (
    _detect_protected_marker,
    _validate_cleanup_exclusions,
    _validate_cleanup_override,
    _validate_marker_cleanup_windows,
)


class MarkerCleanupValidationKwargs(TypedDict):
    cleanup_polygon: NormalizedPolygon
    reviewed_exclusions: tuple[NormalizedBox, ...]
    image_size: tuple[int, int]


def rectangle(
    left: float, top: float, right: float, bottom: float
) -> NormalizedPolygon:
    return NormalizedPolygon(
        points=(
            NormalizedPoint(x=left, y=top),
            NormalizedPoint(x=right, y=top),
            NormalizedPoint(x=right, y=bottom),
            NormalizedPoint(x=left, y=bottom),
        )
    )


def make_background(path: Path, width: int, height: int) -> None:
    image = Image.new("RGB", (width, height), (244, 241, 229))
    ImageDraw.Draw(image).rectangle(
        (width // 5, height // 4, width * 4 // 5, height * 3 // 4),
        fill=(60, 60, 60),
    )
    image.save(path)


def write_raster_ocr(path: Path, text: str | None = None) -> None:
    regions = []
    if text is not None:
        regions.append(
            {
                "region_id": "residue",
                "page_index": 0,
                "polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.2], [0.1, 0.2]],
                "text": text,
                "confidence": 0.9,
                "orientation": "horizontal",
                "reading_order": 0,
                "kind": "text",
                "backend": {
                    "name": "fixture",
                    "version": "1",
                    "device": "cpu",
                    "details": {},
                },
            }
        )
    path.write_text(
        json.dumps(
            {
                "document_id": "0" * 64,
                "source_image_sha256": "0" * 64,
                "page_index": 0,
                "width_px": 240,
                "height_px": 120,
                "regions": regions,
                "backend": {
                    "name": "fixture",
                    "version": "1",
                    "device": "cpu",
                    "details": {},
                },
            }
        ),
        encoding="utf-8",
    )


def write_empty_raster_ocr(path: Path) -> None:
    write_raster_ocr(path)


def write_stub_typeset_result(output: Path, placements: object) -> TypesetResult:
    placement_tuple = tuple(placements)  # type: ignore[arg-type]
    output.write_bytes(b"final")
    return TypesetResult(
        output_pdf=output,
        placements=tuple(
            ResolvedTextPlacement(
                region_id=placement.region_id,
                polygon=placement.polygon,
                english=placement.english,
                font_size_pt=12.0,
                alignment=placement.alignment,
                text_rgb=(0, 0, 0),
                background_rgb=(255, 255, 255),
                source_height_font_cap_pt=12.0,
                orientation=placement.orientation,
                rotation_degrees=(-90 if placement.orientation == "vertical" else 0),
                replacement_box=NormalizedBox(
                    left=placement.polygon.bounds[0],
                    top=placement.polygon.bounds[1],
                    right=placement.polygon.bounds[2],
                    bottom=placement.polygon.bounds[3],
                ),
            )
            for placement in placement_tuple
        ),
    )


def stub_proof_models(
    monkeypatch: pytest.MonkeyPatch,
    *,
    document_id: str,
    image_sha256: str,
    ocr_document_id: str | None = None,
    review_status: str = "accepted",
    needs_review: bool = False,
) -> None:
    region = SimpleNamespace(
        region_id="r1",
        page_index=0,
        polygon=((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)),
        text="折る",
    )
    ocr_page = SimpleNamespace(
        document_id=ocr_document_id or document_id,
        source_image_sha256=image_sha256,
        page_index=0,
        width_px=100,
        height_px=100,
        regions=(region,),
    )
    result = SimpleNamespace(
        region_id="r1",
        english="Fold",
        needs_review=needs_review,
        review=SimpleNamespace(status=review_status),
    )
    translation = SimpleNamespace(
        document_id=document_id,
        source_image_sha256=image_sha256,
        page_index=0,
        result=SimpleNamespace(results=(result,)),
    )
    monkeypatch.setattr(rendering_workflow, "read_ocr_page", lambda _: ocr_page)
    monkeypatch.setattr(
        rendering_workflow.TranslationArtifact,
        "model_validate_json",
        classmethod(lambda cls, _: translation),
    )


def test_clean_typeset_assemble_reopen_and_audit(tmp_path: Path) -> None:
    source_image = tmp_path / "source.png"
    cleaned_image = tmp_path / "cleaned.png"
    page_pdf = tmp_path / "page.pdf"
    assembled_pdf = tmp_path / "assembled.pdf"
    raster_ocr = tmp_path / "post-clean-ocr.json"
    write_empty_raster_ocr(raster_ocr)
    make_background(source_image, 240, 120)
    source_region = SourcePolygon(
        region_id="region-1",
        page_index=0,
        polygon=rectangle(0.2, 0.25, 0.8, 0.75),
    )
    placement = TextPlacement(
        region_id="region-1",
        polygon=source_region.polygon,
        english="Fold the upper corner",
        alignment="center",
    )

    clean_page(
        source_image,
        [source_region],
        cleaned_image,
        config=CleanupConfig(feather_margin_px=2, sample_margin_px=10),
    )
    result = typeset_page(source_image, cleaned_image, [placement], page_pdf, 240, 120)
    assemble_pdf([page_pdf], assembled_pdf)

    reopened = PdfReader(assembled_pdf, strict=True)
    assert len(reopened.pages) == 1
    assert " ".join((reopened.pages[0].extract_text() or "").split()) == (
        "Fold the upper corner"
    )
    report = audit_pdf(
        assembled_pdf,
        assembled_pdf,
        [
            RegionDisposition(
                region_id="region-1",
                page_index=0,
                disposition=Disposition.TRANSLATED,
                english="Fold the upper corner",
            )
        ],
        result.placements,
        source_regions=[source_region],
        source_image=source_image,
        cleanup_regions=[source_region],
        replacement_boxes=[
            placement.replacement_box for placement in result.placements
        ],
        protected_regions=[],
        raster_ocr_json=raster_ocr,
    )
    assert report.check("readability").status is AuditStatus.PASS
    assert report.check("page_boxes").status is AuditStatus.PASS
    assert report.check("extractable_english").status is AuditStatus.PASS
    assert report.check("region_dispositions").status is AuditStatus.PASS
    assert report.check("raster_japanese_residue").status is AuditStatus.PASS
    assert report.check("minimum_resolved_font_size").status is AuditStatus.PASS
    assert report.check("protected_region_overlap").status is AuditStatus.PASS
    assert report.check("visual_integrity_outside_masks").status is AuditStatus.PASS
    assert report.status is AuditStatus.PASS


def test_typeset_pdf_is_deterministic_for_post_clean_ocr_identity(
    tmp_path: Path,
) -> None:
    source_image = tmp_path / "source.png"
    first_pdf = tmp_path / "first.pdf"
    second_pdf = tmp_path / "second.pdf"
    Image.new("RGB", (200, 100), "white").save(source_image)
    placement = TextPlacement(
        region_id="r1",
        polygon=rectangle(0.1, 0.1, 0.9, 0.9),
        english="Fold",
    )

    typeset_page(source_image, source_image, [placement], first_pdf, 200, 100)
    typeset_page(source_image, source_image, [placement], second_pdf, 200, 100)

    assert first_pdf.read_bytes() == second_pdf.read_bytes()


def test_sparse_cleaning_overlay_reuses_compressed_source_page(
    tmp_path: Path,
) -> None:
    source_jpeg = tmp_path / "source.jpg"
    source_reference = tmp_path / "source-reference.pdf"
    source_image = tmp_path / "source.png"
    cleaned_image = tmp_path / "cleaned.png"
    full_frame_pdf = tmp_path / "full-frame.pdf"
    sparse_pdf = tmp_path / "sparse.pdf"
    width_px, height_px = 480, 640
    width_pt, height_pt = 240.0, 320.0

    random = np.random.default_rng(20260817)
    photograph = random.integers(0, 256, size=(height_px, width_px, 3), dtype=np.uint8)
    Image.fromarray(photograph, mode="RGB").save(source_jpeg, format="JPEG", quality=72)
    document = canvas.Canvas(
        str(source_reference),
        pagesize=(width_pt, height_pt),
        invariant=1,
    )
    document.drawImage(
        str(source_jpeg),
        0,
        0,
        width=width_pt,
        height=height_pt,
        preserveAspectRatio=False,
    )
    document.showPage()
    document.save()

    canonical = rendering_audit._rasterize_single_page_pdf_unchecked(
        source_reference,
        (width_px, height_px),
    )
    canonical.save(source_image)
    cleaned = np.asarray(canonical, dtype=np.uint8).copy()
    cleaned[192:320, 120:360] = (244, 241, 229)
    Image.fromarray(cleaned, mode="RGB").save(cleaned_image)
    placement = TextPlacement(
        region_id="r1",
        polygon=rectangle(0.25, 0.3, 0.75, 0.5),
        english="Fold the upper corner",
        alignment="center",
    )

    typeset_page(
        source_image,
        cleaned_image,
        [placement],
        full_frame_pdf,
        width_pt,
        height_pt,
    )
    typeset_page(
        source_image,
        cleaned_image,
        [placement],
        sparse_pdf,
        width_pt,
        height_pt,
        source_reference_pdf=source_reference,
        cleanup_regions=(
            CleanupRegion.from_source(
                SourcePolygon(
                    region_id="r1",
                    page_index=0,
                    polygon=placement.polygon,
                )
            ),
        ),
    )

    full_frame_render = rendering_audit._rasterize_single_page_pdf_unchecked(
        full_frame_pdf,
        (width_px, height_px),
    )
    sparse_render = rendering_audit._rasterize_single_page_pdf_unchecked(
        sparse_pdf,
        (width_px, height_px),
    )
    assert np.array_equal(
        np.asarray(sparse_render, dtype=np.uint8),
        np.asarray(full_frame_render, dtype=np.uint8),
    )
    assert sparse_pdf.stat().st_size < full_frame_pdf.stat().st_size * 0.4
    assert (
        " ".join((PdfReader(sparse_pdf).pages[0].extract_text() or "").split())
        == "Fold the upper corner"
    )
    image_filters = [
        str(image.get_object().get("/Filter"))
        for image in (
            PdfReader(sparse_pdf)
            .pages[0]["/Resources"]["/XObject"]
            .get_object()
            .values()
        )
        if image.get_object().get("/Subtype") == "/Image"
    ]
    assert any("/DCTDecode" in filter_name for filter_name in image_filters)


def test_assembly_preserves_input_order_and_page_boxes(tmp_path: Path) -> None:
    first_image = tmp_path / "first.png"
    second_image = tmp_path / "second.png"
    first_pdf = tmp_path / "first.pdf"
    second_pdf = tmp_path / "second.pdf"
    output = tmp_path / "ordered.pdf"
    Image.new("RGB", (200, 100), "white").save(first_image)
    Image.new("RGB", (120, 120), "white").save(second_image)
    large_region = rectangle(0.1, 0.1, 0.9, 0.9)
    typeset_page(
        first_image,
        first_image,
        [TextPlacement(region_id="first", polygon=large_region, english="First page")],
        first_pdf,
        200,
        100,
    )
    typeset_page(
        second_image,
        second_image,
        [
            TextPlacement(
                region_id="second", polygon=large_region, english="Second page"
            )
        ],
        second_pdf,
        120,
        120,
    )

    assemble_pdf([second_pdf, first_pdf], output)

    reader = PdfReader(output, strict=True)
    assert ["Second page", "First page"] == [
        " ".join((page.extract_text() or "").split()) for page in reader.pages
    ]
    assert (
        float(reader.pages[0].mediabox.width),
        float(reader.pages[0].mediabox.height),
    ) == (
        120.0,
        120.0,
    )
    assert (
        float(reader.pages[1].mediabox.width),
        float(reader.pages[1].mediabox.height),
    ) == (
        200.0,
        100.0,
    )


def test_assembly_normalizes_read_only_metadata_without_changing_pages(
    tmp_path: Path,
) -> None:
    page_pdf = tmp_path / "page.pdf"
    output = tmp_path / "metadata.pdf"
    document = canvas.Canvas(str(page_pdf), pagesize=(200, 100))
    document.drawString(20, 50, "Metadata page")
    document.showPage()
    document.save()
    metadata = MappingProxyType(
        {
            "Title": "Private Machine-Assisted English Translation",
            "/OrigamiPDFSourceSHA256": "a" * 64,
        }
    )

    assemble_pdf([page_pdf], output, metadata=metadata)

    reader = PdfReader(output, strict=True)
    result_metadata = reader.metadata
    assert result_metadata is not None
    assert result_metadata["/Title"] == "Private Machine-Assisted English Translation"
    assert result_metadata["/OrigamiPDFSourceSHA256"] == "a" * 64
    assert len(reader.pages) == 1
    assert "Metadata page" in (reader.pages[0].extract_text() or "")
    assert (
        float(reader.pages[0].mediabox.width),
        float(reader.pages[0].mediabox.height),
    ) == (200.0, 100.0)


@pytest.mark.parametrize(
    "metadata",
    [
        {"": "value"},
        {"///": "value"},
        {"Ti\x00tle": "value"},
        {"Title": "value\x00"},
        {"Title": 1},
        {"SourcePath": "/private/source.pdf"},
        {"Title": "../private/source.pdf"},
    ],
)
def test_assembly_rejects_unsafe_metadata(
    tmp_path: Path, metadata: dict[str, object]
) -> None:
    page_pdf = tmp_path / "page.pdf"
    document = canvas.Canvas(str(page_pdf), pagesize=(200, 100))
    document.showPage()
    document.save()

    with pytest.raises(AssemblyError):
        assemble_pdf(
            [page_pdf],
            tmp_path / "unsafe-metadata.pdf",
            metadata=metadata,  # type: ignore[arg-type]
        )


def test_assembly_classifies_output_write_failures_as_service_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page_pdf = tmp_path / "page.pdf"
    document = canvas.Canvas(str(page_pdf), pagesize=(200, 100))
    document.showPage()
    document.save()

    def refuse_replace(source: Path, destination: Path) -> None:
        raise PermissionError("read-only output")

    monkeypatch.setattr(assembly_module.os, "replace", refuse_replace)
    with pytest.raises(AssemblyWriteError, match="cannot write assembled PDF"):
        assemble_pdf([page_pdf], tmp_path / "unwritable.pdf")


def test_japanese_unicode_residue_is_detected_in_generated_pdf(tmp_path: Path) -> None:
    output = tmp_path / "japanese.pdf"
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    document = canvas.Canvas(str(output), pagesize=(200, 100))
    document.setFont("HeiseiMin-W3", 14)
    document.drawString(20, 50, "折り紙")
    document.save()

    result = audit_japanese_residue(output)

    assert result.status is AuditStatus.FAIL
    assert "Japanese Unicode remains" in result.message


def test_raster_japanese_residue_is_blocking_without_post_clean_ocr() -> None:
    result = audit_raster_japanese_residue()
    assert result.status is AuditStatus.NOT_RUN
    assert result.blocking is True


def test_raster_japanese_residue_blocks_visible_text(
    tmp_path: Path,
) -> None:
    evidence = tmp_path / "post-clean-ocr.json"
    write_raster_ocr(evidence, "残り")

    result = audit_raster_japanese_residue(evidence)

    assert result.status is AuditStatus.FAIL
    assert result.blocking is True
    assert "Japanese residue" in result.message


def test_raster_japanese_residue_ignores_reviewed_false_positive(
    tmp_path: Path,
) -> None:
    evidence = tmp_path / "post-clean-ocr.json"
    write_raster_ocr(evidence, "ネットコミナー")
    reviewed = SourcePolygon(
        region_id="photographed-label",
        page_index=13,
        polygon=rectangle(0.09, 0.09, 0.91, 0.21),
    )

    result = audit_raster_japanese_residue(
        evidence,
        reviewed_false_positive_regions=(reviewed,),
    )

    assert result.status is AuditStatus.PASS
    assert "ignored 1 detection" in result.message


def test_raster_japanese_residue_blocks_partial_false_positive_overlap(
    tmp_path: Path,
) -> None:
    evidence = tmp_path / "post-clean-ocr.json"
    write_raster_ocr(evidence, "残り")
    reviewed = SourcePolygon(
        region_id="unrelated-label",
        page_index=0,
        polygon=rectangle(0.1, 0.1, 0.3, 0.2),
    )

    result = audit_raster_japanese_residue(
        evidence,
        reviewed_false_positive_regions=(reviewed,),
    )

    assert result.status is AuditStatus.FAIL


def test_raster_japanese_residue_ignores_isolated_middle_dot(
    tmp_path: Path,
) -> None:
    evidence = tmp_path / "post-clean-ocr.json"
    write_raster_ocr(evidence, "Paper used ・ 23cm × 23cm")

    result = audit_raster_japanese_residue(evidence)

    assert result.status is AuditStatus.PASS
    assert result.blocking is True


def test_visual_integrity_rasterizes_to_quantized_source_dimensions(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.png"
    output_pdf = tmp_path / "final.pdf"
    Image.new("RGB", (2034, 3059), "white").save(source)
    typeset_page(source, source, (), output_pdf, 488.0, 734.0)

    result = audit_visual_integrity(source, output_pdf, [], [])

    assert result.status is AuditStatus.PASS


def test_visual_integrity_uses_original_page_for_compact_background(
    tmp_path: Path,
) -> None:
    source_jpeg = tmp_path / "source.jpg"
    source_reference = tmp_path / "source-reference.pdf"
    source_image = tmp_path / "source.png"
    random = np.random.default_rng(20260817)
    Image.fromarray(
        random.integers(0, 256, size=(1400, 902, 3), dtype=np.uint8),
        mode="RGB",
    ).save(source_jpeg, format="JPEG", quality=72)
    document = canvas.Canvas(
        str(source_reference),
        pagesize=(474.0, 736.0),
        invariant=1,
    )
    document.drawImage(
        str(source_jpeg),
        0,
        0,
        width=474.0,
        height=736.0,
        preserveAspectRatio=False,
    )
    document.showPage()
    document.save()
    canonical = rendering_audit._rasterize_single_page_pdf_unchecked(
        source_reference,
        (1976, 3067),
    )
    canonical.save(source_image)

    synthetic_reference = audit_visual_integrity(
        source_image,
        source_reference,
        [],
        [],
    )
    original_reference = audit_visual_integrity(
        source_image,
        source_reference,
        [],
        [],
        source_reference_pdf=source_reference,
    )

    assert synthetic_reference.status is AuditStatus.FAIL
    assert original_reference.status is AuditStatus.PASS


def test_visual_integrity_tolerates_one_pixel_width_rounding(
    tmp_path: Path,
) -> None:
    # Accepted packet page 81: a 1996x3009 canonical source on the measured
    # 479x722 pt page rasterizes to 1997x3009 under PDFium's canvas rounding.
    source = tmp_path / "source-width-drift.png"
    output_pdf = tmp_path / "output-width-drift.pdf"
    Image.new("RGB", (1996, 3009), "white").save(source)
    typeset_page(source, source, (), output_pdf, 479.0, 722.0)

    result = audit_visual_integrity(source, output_pdf, [], [])

    assert result.status is AuditStatus.PASS


def test_visual_integrity_tolerates_one_pixel_height_rounding(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source-height-drift.png"
    output_pdf = tmp_path / "output-height-drift.pdf"
    Image.new("RGB", (1996, 3009), "white").save(source)
    typeset_page(source, source, (), output_pdf, 439.0, 662.0)

    result = audit_visual_integrity(source, output_pdf, [], [])

    assert result.status is AuditStatus.PASS


def test_visual_integrity_blocks_multi_pixel_canonical_drift(
    tmp_path: Path,
) -> None:
    # 488x734 pt is inside the typesetting aspect tolerance for a 1996x3009
    # source, yet letterboxes the raster to 1996x3003 -- six pixels of lost
    # page content, not canvas rounding.
    source = tmp_path / "source-letterboxed.png"
    output_pdf = tmp_path / "output-letterboxed.pdf"
    Image.new("RGB", (1996, 3009), "white").save(source)
    typeset_page(source, source, (), output_pdf, 488.0, 734.0)

    result = audit_visual_integrity(source, output_pdf, [], [])

    assert result.status is AuditStatus.FAIL
    assert result.blocking is True
    assert "raster geometry differs from canonical source" in result.message
    assert "1996x3003 != 1996x3009" in result.message


def test_visual_integrity_blocks_extreme_aspect_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "source-square.png"
    output_pdf = tmp_path / "output-wide.pdf"
    Image.new("RGB", (400, 400), "white").save(source)
    document = canvas.Canvas(str(output_pdf), pagesize=(400, 100))
    document.drawImage(str(source), 0, 0, width=400, height=100)
    document.showPage()
    document.save()

    result = audit_visual_integrity(source, output_pdf, [], [])

    assert result.status is AuditStatus.FAIL
    assert result.blocking is True
    assert "400x100 != 400x400" in result.message


def test_visual_integrity_audit_detects_final_pdf_only_corruption(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.png"
    cleaned = tmp_path / "cleaned.png"
    corrupted = tmp_path / "corrupted.png"
    output_pdf = tmp_path / "final.pdf"
    Image.new("RGB", (100, 100), "white").save(source)
    Image.open(source).save(cleaned)
    corrupted_image = Image.new("RGB", (100, 100), "white")
    corrupted_image.putpixel((5, 5), (0, 0, 0))
    corrupted_image.save(corrupted)
    document = canvas.Canvas(str(output_pdf), pagesize=(100, 100))
    document.drawImage(str(corrupted), 0, 0, width=100, height=100)
    document.showPage()
    document.save()
    approved = SourcePolygon(
        region_id="approved",
        page_index=0,
        polygon=rectangle(0.4, 0.4, 0.6, 0.6),
    )

    difference = ImageChops.difference(Image.open(source), Image.open(cleaned))
    assert difference.getbbox() is None
    result = audit_visual_integrity(source, output_pdf, [approved], [])

    assert result.status is AuditStatus.FAIL
    assert "final PDF raster changed outside approved masks" in result.message


@pytest.mark.parametrize(
    ("status", "accepted"),
    (
        ("accepted", True),
        ("revised", True),
        ("needs_review", False),
        ("false_positive", False),
        (None, False),
    ),
)
def test_text_placement_uses_nested_review_status(
    status: str | None, accepted: bool
) -> None:
    region = SimpleNamespace(
        region_id="r1",
        polygon=((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)),
    )
    result = SimpleNamespace(
        region_id="r1",
        english="Fold",
        review=None if status is None else SimpleNamespace(status=status),
    )
    if accepted:
        assert TextPlacement.from_models(region, result).english == "Fold"
    else:
        with pytest.raises(ValueError, match="review"):
            TextPlacement.from_models(region, result)


def test_false_positive_disposition_requires_evidence_and_forbids_english() -> None:
    with pytest.raises(ValueError, match="require evidence"):
        RegionDisposition(
            region_id="marker",
            page_index=0,
            disposition=Disposition.FALSE_POSITIVE,
        )

    with pytest.raises(ValueError, match="only translated regions"):
        RegionDisposition(
            region_id="marker",
            page_index=0,
            disposition=Disposition.FALSE_POSITIVE,
            english="Circle.",
            evidence="The crop shows a diagram marker.",
        )


def test_mixed_page_preserves_false_positive_pixels_and_excludes_its_mask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_pdf = tmp_path / "source.pdf"
    source_pdf.write_bytes(b"immutable source")
    source_image = tmp_path / "page.png"
    image = Image.new("RGB", (100, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 10, 35, 35), fill="black")
    draw.rectangle((65, 65, 90, 90), fill=(17, 71, 133))
    image.save(source_image)
    translation_json = tmp_path / "translation.json"
    translation_json.write_text("{}", encoding="utf-8")
    document_id = hashlib.sha256(source_pdf.read_bytes()).hexdigest()
    image_sha256 = hashlib.sha256(source_image.read_bytes()).hexdigest()
    text_region = SimpleNamespace(
        region_id="text",
        page_index=0,
        polygon=((0.1, 0.1), (0.35, 0.1), (0.35, 0.35), (0.1, 0.35)),
        text="折る",
    )
    marker_region = SimpleNamespace(
        region_id="marker",
        page_index=0,
        polygon=((0.65, 0.65), (0.9, 0.65), (0.9, 0.9), (0.65, 0.9)),
        text="○",
    )
    ocr_page = SimpleNamespace(
        document_id=document_id,
        source_image_sha256=image_sha256,
        page_index=0,
        width_px=100,
        height_px=100,
        regions=(text_region, marker_region),
    )
    translated_result = SimpleNamespace(
        region_id="text",
        english="Fold.",
        needs_review=False,
        review=SimpleNamespace(status="accepted"),
    )
    marker_result = SimpleNamespace(
        region_id="marker",
        english=None,
        needs_review=False,
        review=SimpleNamespace(
            status="false_positive",
            findings=(SimpleNamespace(message="The crop shows a diagram marker."),),
        ),
    )
    translation = SimpleNamespace(
        document_id=document_id,
        source_image_sha256=image_sha256,
        page_index=0,
        result=SimpleNamespace(results=(translated_result, marker_result)),
    )
    monkeypatch.setattr(rendering_workflow, "read_ocr_page", lambda _: ocr_page)
    monkeypatch.setattr(
        rendering_workflow.TranslationArtifact,
        "model_validate_json",
        classmethod(lambda cls, _: translation),
    )
    page_box = SimpleNamespace(
        rotation=0,
        user_unit=1.0,
        media_box=(0.0, 0.0, 100.0, 100.0),
        crop_box=(0.0, 0.0, 100.0, 100.0),
        width_pt=100.0,
        height_pt=100.0,
    )
    monkeypatch.setattr(
        rendering_workflow,
        "preflight_pdf",
        lambda _: SimpleNamespace(page_count=1, pages=[page_box]),
    )
    cleaned_region_ids: list[str] = []
    placement_region_ids: list[str] = []
    approved_region_ids: list[str] = []
    protected_region_ids: list[str] = []
    audited_dispositions: list[RegionDisposition] = []
    typeset_cleanup_region_ids: list[str] = []
    audited_minimum_contrast: list[float] = []
    typeset_reference_paths: list[Path] = []
    real_clean_page = rendering_workflow.clean_page

    def capture_clean_page(
        source: Path, regions: object, output: Path, *, config: object = None
    ) -> Path:
        region_tuple = tuple(regions)  # type: ignore[arg-type]
        cleaned_region_ids.extend(region.region_id for region in region_tuple)
        return real_clean_page(source, region_tuple, output)

    def capture_typeset(
        source_path: Path,
        image_path: Path,
        placements: object,
        output: Path,
        width: float,
        height: float,
        *,
        source_reference_pdf: Path,
        cleanup_regions: object,
        protected_regions: object,
        config: TypesetConfig | None = None,
    ) -> TypesetResult:
        del source_path, image_path, width, height, config
        typeset_reference_paths.append(source_reference_pdf)
        typeset_cleanup_region_ids.extend(
            region.region_id
            for region in cleanup_regions  # type: ignore[union-attr]
        )
        placement_tuple = tuple(placements)  # type: ignore[arg-type]
        placement_region_ids.extend(
            placement.region_id for placement in placement_tuple
        )
        protected_region_ids.extend(
            region.region_id
            for region in protected_regions  # type: ignore[union-attr]
        )
        return write_stub_typeset_result(Path(output), placement_tuple)

    def capture_audit(
        reference: Path,
        output: Path,
        dispositions: tuple[RegionDisposition, ...],
        resolved_placements: tuple[ResolvedTextPlacement, ...],
        **kwargs: object,
    ) -> AuditReport:
        del reference, output
        del resolved_placements
        audited_dispositions.extend(dispositions)
        audited_minimum_contrast.append(float(kwargs["minimum_text_contrast_ratio"]))
        approved_region_ids.extend(
            region.region_id
            for region in kwargs["cleanup_regions"]  # type: ignore[union-attr]
        )
        return AuditReport(status=AuditStatus.PASS, checks=())

    monkeypatch.setattr(rendering_workflow, "clean_page", capture_clean_page)
    monkeypatch.setattr(rendering_workflow, "typeset_page", capture_typeset)
    monkeypatch.setattr(rendering_workflow, "audit_pdf", capture_audit)
    monkeypatch.setattr(
        rendering_workflow,
        "_write_single_page_reference",
        lambda source, page_index, output: Path(output).write_bytes(b"reference"),
    )

    artifact = render_page_proof(
        source_pdf,
        source_image,
        tmp_path / "ocr.json",
        translation_json,
        tmp_path / "proof.pdf",
        audit_tolerances={"minimum_text_contrast_ratio": 7.0},
    )

    assert cleaned_region_ids == ["text"]
    assert placement_region_ids == ["text"]
    assert approved_region_ids == ["text"]
    assert audited_minimum_contrast == [7.0]
    assert protected_region_ids == ["marker"]
    assert typeset_reference_paths == [tmp_path / "proof.source.pdf"]
    assert typeset_cleanup_region_ids == ["text"]
    assert artifact.schema_version == 5
    assert artifact.placements[0].orientation == "horizontal"
    assert artifact.placements[0].rotation_degrees == 0
    assert artifact.placements[0].font_size_pt == 12.0
    assert artifact.placements[0].alignment == "left"
    assert artifact.placements[0].replacement_box == NormalizedBox(
        left=0.1, top=0.1, right=0.35, bottom=0.35
    )
    assert [item.region_id for item in audited_dispositions] == ["text", "marker"]
    assert [item.disposition for item in audited_dispositions] == [
        Disposition.TRANSLATED,
        Disposition.FALSE_POSITIVE,
    ]
    with (
        Image.open(source_image) as source,
        Image.open(artifact.cleaned_image) as cleaned,
    ):
        false_positive_box = (65, 65, 91, 91)
        assert (
            source.crop(false_positive_box).tobytes()
            == cleaned.crop(false_positive_box).tobytes()
        )


# The detector clips its polygon at pixel 90, leaving the trailing glyph's four
# columns outside. Repairing it costs 4/199 normalized, the same magnitude as the
# widest reviewed override the packet has accepted.
CLIPPED_GLYPH_BOX = (91, 44, 95, 55)
CLIPPED_REGION_BOUNDS = (40 / 199, 38 / 99, 90 / 199, 60 / 99)


def build_clipped_glyph_page(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    extra_region: SimpleNamespace | None = None,
    extra_result: SimpleNamespace | None = None,
) -> tuple[Path, Path, Path, dict[str, list]]:
    """One page whose OCR polygon clips the right edge of its own Japanese text."""

    source_pdf = tmp_path / "source.pdf"
    source_pdf.write_bytes(b"immutable source")
    source_image = tmp_path / "page.png"
    image = Image.new("RGB", (200, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 88, 58), fill=(30, 30, 30))
    draw.rectangle(
        (
            CLIPPED_GLYPH_BOX[0],
            CLIPPED_GLYPH_BOX[1],
            CLIPPED_GLYPH_BOX[2] - 1,
            CLIPPED_GLYPH_BOX[3] - 1,
        ),
        fill=(30, 30, 30),
    )
    image.save(source_image)
    translation_json = tmp_path / "translation.json"
    translation_json.write_text("{}", encoding="utf-8")
    document_id = hashlib.sha256(source_pdf.read_bytes()).hexdigest()
    image_sha256 = hashlib.sha256(source_image.read_bytes()).hexdigest()
    left, top, right, bottom = CLIPPED_REGION_BOUNDS
    clipped_region = SimpleNamespace(
        region_id="clipped",
        page_index=0,
        polygon=((left, top), (right, top), (right, bottom), (left, bottom)),
        text="折る",
    )
    clipped_result = SimpleNamespace(
        region_id="clipped",
        english="Fold.",
        needs_review=False,
        review=SimpleNamespace(status="accepted"),
    )
    regions = (
        (clipped_region,)
        if extra_region is None
        else (
            clipped_region,
            extra_region,
        )
    )
    results = (
        (clipped_result,)
        if extra_result is None
        else (
            clipped_result,
            extra_result,
        )
    )
    ocr_page = SimpleNamespace(
        document_id=document_id,
        source_image_sha256=image_sha256,
        page_index=0,
        width_px=200,
        height_px=100,
        regions=regions,
    )
    translation = SimpleNamespace(
        document_id=document_id,
        source_image_sha256=image_sha256,
        page_index=0,
        result=SimpleNamespace(results=results),
    )
    monkeypatch.setattr(rendering_workflow, "read_ocr_page", lambda _: ocr_page)
    monkeypatch.setattr(
        rendering_workflow.TranslationArtifact,
        "model_validate_json",
        classmethod(lambda cls, _: translation),
    )
    monkeypatch.setattr(
        rendering_workflow,
        "preflight_pdf",
        lambda _: SimpleNamespace(
            page_count=1,
            pages=[
                SimpleNamespace(
                    rotation=0,
                    user_unit=1.0,
                    media_box=(0.0, 0.0, 200.0, 100.0),
                    crop_box=(0.0, 0.0, 200.0, 100.0),
                    width_pt=200.0,
                    height_pt=100.0,
                )
            ],
        ),
    )
    captured: dict[str, list] = {"cleanup": [], "placements": [], "audited": []}
    real_clean_page = rendering_workflow.clean_page

    def capture_clean_page(
        source: Path, regions: object, output: Path, *, config: object = None
    ) -> Path:
        region_tuple = tuple(regions)  # type: ignore[arg-type]
        captured["cleanup"].extend(region_tuple)
        return real_clean_page(source, region_tuple, output)

    def capture_typeset(
        source_path: Path,
        image_path: Path,
        placements: object,
        output: Path,
        width: float,
        height: float,
        *,
        source_reference_pdf: Path,
        cleanup_regions: object,
        protected_regions: object,
        config: TypesetConfig | None = None,
    ) -> TypesetResult:
        del (
            source_path,
            image_path,
            width,
            height,
            source_reference_pdf,
            cleanup_regions,
            config,
            protected_regions,
        )
        placement_tuple = tuple(placements)  # type: ignore[arg-type]
        captured["placements"].extend(placement_tuple)
        return write_stub_typeset_result(Path(output), placement_tuple)

    def capture_audit(
        reference: Path,
        output: Path,
        dispositions: object,
        resolved_placements: object,
        **kwargs: object,
    ) -> AuditReport:
        del reference, output, dispositions, resolved_placements
        captured["audited"].extend(kwargs["cleanup_regions"])  # type: ignore[arg-type]
        return AuditReport(status=AuditStatus.PASS, checks=())

    monkeypatch.setattr(rendering_workflow, "clean_page", capture_clean_page)
    monkeypatch.setattr(rendering_workflow, "typeset_page", capture_typeset)
    monkeypatch.setattr(rendering_workflow, "audit_pdf", capture_audit)
    monkeypatch.setattr(
        rendering_workflow,
        "_write_single_page_reference",
        lambda source, page_index, output: Path(output).write_bytes(b"reference"),
    )
    return source_pdf, source_image, translation_json, captured


def test_reviewed_cleanup_override_erases_only_the_clipped_source_glyph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, source_image, translation_json, captured = build_clipped_glyph_page(
        tmp_path, monkeypatch
    )

    without_override = render_page_proof(
        source_pdf,
        source_image,
        tmp_path / "ocr.json",
        translation_json,
        tmp_path / "before" / "proof.pdf",
    )

    with Image.open(without_override.cleaned_image) as cleaned:
        residue = cleaned.convert("RGB").crop(CLIPPED_GLYPH_BOX)
    assert int(np.asarray(residue)[:, :, 0].min()) < 100

    cleanup_box = NormalizedBox(
        left=CLIPPED_REGION_BOUNDS[0],
        top=CLIPPED_REGION_BOUNDS[1],
        right=94 / 199,
        bottom=CLIPPED_REGION_BOUNDS[3],
    )
    captured["cleanup"].clear()
    captured["placements"].clear()
    captured["audited"].clear()

    with_override = render_page_proof(
        source_pdf,
        source_image,
        tmp_path / "ocr.json",
        translation_json,
        tmp_path / "after" / "proof.pdf",
        cleanup_overrides={"clipped": cleanup_box},
    )

    with Image.open(with_override.cleaned_image) as cleaned:
        erased = cleaned.convert("RGB").crop(CLIPPED_GLYPH_BOX)
    assert int(np.asarray(erased)[:, :, 0].min()) >= 150

    with (
        Image.open(source_image) as source,
        Image.open(with_override.cleaned_image) as cleaned,
    ):
        untouched = (100, 0, 200, 100)
        assert source.crop(untouched).tobytes() == cleaned.crop(untouched).tobytes()

    cleanup_region = captured["cleanup"][0]
    assert cleanup_region.region_id == "clipped"
    assert cleanup_region.polygon.bounds == (
        cleanup_box.left,
        cleanup_box.top,
        cleanup_box.right,
        cleanup_box.bottom,
    )
    assert captured["audited"][0].polygon.bounds == cleanup_region.polygon.bounds

    placement = captured["placements"][0]
    assert placement.polygon.bounds == CLIPPED_REGION_BOUNDS
    assert placement.replacement_box_override is None
    assert with_override.placements[0].polygon.bounds == CLIPPED_REGION_BOUNDS
    assert (
        with_override.placements[0].replacement_box
        == without_override.placements[0].replacement_box
    )


def test_supplemental_cleanup_erases_reviewed_merged_caption_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fragment_box = NormalizedBox(left=0.55, top=0.3, right=0.58, bottom=0.35)
    fragment_region = SimpleNamespace(
        region_id="fragment",
        page_index=0,
        polygon=(
            (fragment_box.left, fragment_box.top),
            (fragment_box.right, fragment_box.top),
            (fragment_box.right, fragment_box.bottom),
            (fragment_box.left, fragment_box.bottom),
        ),
        text="を",
    )
    fragment_result = SimpleNamespace(
        region_id="fragment",
        english=None,
        needs_review=False,
        review=SimpleNamespace(
            status="false_positive",
            findings=(
                SimpleNamespace(
                    message=(
                        "The particle belongs to the neighboring translated caption."
                    )
                ),
            ),
        ),
    )
    source_pdf, source_image, translation_json, captured = build_clipped_glyph_page(
        tmp_path,
        monkeypatch,
        extra_region=fragment_region,
        extra_result=fragment_result,
    )

    render_page_proof(
        source_pdf,
        source_image,
        tmp_path / "ocr.json",
        translation_json,
        tmp_path / "supplemental" / "proof.pdf",
        supplemental_cleanup_overrides={"clipped": (fragment_box,)},
    )

    supplemental = next(
        region
        for region in captured["cleanup"]
        if region.region_id == "clipped#supplemental-cleanup-1"
    )
    assert supplemental.polygon.bounds == (
        fragment_box.left,
        fragment_box.top,
        fragment_box.right,
        fragment_box.bottom,
    )
    assert any(
        region.region_id == supplemental.region_id for region in captured["audited"]
    )

    with pytest.raises(
        ValueError,
        match="supplemental cleanup overrides require translated Japanese owner regions",
    ):
        render_page_proof(
            source_pdf,
            source_image,
            tmp_path / "ocr.json",
            translation_json,
            tmp_path / "false-owner" / "proof.pdf",
            supplemental_cleanup_overrides={"fragment": (fragment_box,)},
        )


def test_cleanup_override_must_name_a_translated_japanese_region(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker_region = SimpleNamespace(
        region_id="marker",
        page_index=0,
        polygon=((0.7, 0.75), (0.9, 0.75), (0.9, 0.95), (0.7, 0.95)),
        text="○",
    )
    marker_result = SimpleNamespace(
        region_id="marker",
        english=None,
        needs_review=False,
        review=SimpleNamespace(
            status="false_positive",
            findings=(SimpleNamespace(message="The crop shows a diagram marker."),),
        ),
    )
    source_pdf, source_image, translation_json, _ = build_clipped_glyph_page(
        tmp_path, monkeypatch, extra_region=marker_region, extra_result=marker_result
    )
    box = NormalizedBox(left=0.7, top=0.75, right=0.9, bottom=0.95)

    with pytest.raises(ValueError, match="cleanup overrides reference unknown regions"):
        render_page_proof(
            source_pdf,
            source_image,
            tmp_path / "ocr.json",
            translation_json,
            tmp_path / "unknown" / "proof.pdf",
            cleanup_overrides={"absent": box},
        )

    with pytest.raises(
        ValueError, match="cleanup overrides require translated Japanese regions"
    ):
        render_page_proof(
            source_pdf,
            source_image,
            tmp_path / "ocr.json",
            translation_json,
            tmp_path / "false-positive" / "proof.pdf",
            cleanup_overrides={"marker": box},
        )


def test_cleanup_override_rejects_geometry_it_does_not_own() -> None:
    region = SourcePolygon(
        region_id="clipped",
        page_index=0,
        polygon=rectangle(0.2, 0.3, 0.5, 0.7),
    )

    with pytest.raises(ValueError, match="does not contain its original OCR polygon"):
        _validate_cleanup_override(
            region,
            NormalizedBox(left=0.25, top=0.3, right=0.52, bottom=0.7),
            other_bounds={},
            marker=None,
        )

    with pytest.raises(ValueError, match="expands the original OCR polygon"):
        _validate_cleanup_override(
            region,
            NormalizedBox(left=0.2, top=0.3, right=0.56, bottom=0.7),
            other_bounds={},
            marker=None,
        )

    with pytest.raises(
        ValueError, match=r"overlaps other OCR regions: \['neighbour'\]"
    ):
        _validate_cleanup_override(
            region,
            NormalizedBox(left=0.2, top=0.3, right=0.52, bottom=0.7),
            other_bounds={"neighbour": (0.51, 0.3, 0.8, 0.7)},
            marker=None,
        )

    accepted = NormalizedBox(left=0.2, top=0.3, right=0.52, bottom=0.7)
    _validate_cleanup_override(
        region,
        accepted,
        other_bounds={"neighbour": (0.52, 0.3, 0.8, 0.7)},
        marker=None,
    )


# The reviewed page 81 override: it preserves three edges of its OCR polygon and
# reaches 0.0205 normalized past the fourth to cover one clipped trailing glyph
# plus a four-pixel antialias margin. This is the widest human-accepted repair.
PAGE81_OVERRIDE_REGION_BOUNDS = (
    0.15731462925851702,
    0.9099368560983716,
    0.25501002004008017,
    0.939514788966434,
)
PAGE81_OVERRIDE_CLEANUP_RIGHT = 0.2755511022044088


def test_cleanup_override_admits_the_widest_reviewed_repair() -> None:
    left, top, right, bottom = PAGE81_OVERRIDE_REGION_BOUNDS
    region = SourcePolygon(
        region_id="p0080-r0021",
        page_index=80,
        polygon=rectangle(left, top, right, bottom),
    )

    assert PAGE81_OVERRIDE_CLEANUP_RIGHT - right == pytest.approx(0.0205, abs=5e-5)

    _validate_cleanup_override(
        region,
        NormalizedBox(
            left=left,
            top=top,
            right=PAGE81_OVERRIDE_CLEANUP_RIGHT,
            bottom=bottom,
        ),
        other_bounds={},
        marker=None,
    )

    # The cap itself is reachable, so the accepted repair keeps headroom rather
    # than sitting on a cliff edge.
    _validate_cleanup_override(
        region,
        NormalizedBox(left=left, top=top, right=right + 0.025, bottom=bottom),
        other_bounds={},
        marker=None,
    )


def test_cleanup_override_rejects_expansion_past_the_cap_on_every_edge() -> None:
    left, top, right, bottom = PAGE81_OVERRIDE_REGION_BOUNDS
    region = SourcePolygon(
        region_id="p0080-r0021",
        page_index=80,
        polygon=rectangle(left, top, right, bottom),
    )
    beyond_cap = {
        "left": NormalizedBox(left=left - 0.03, top=top, right=right, bottom=bottom),
        "top": NormalizedBox(left=left, top=top - 0.03, right=right, bottom=bottom),
        "right": NormalizedBox(left=left, top=top, right=right + 0.03, bottom=bottom),
        "bottom": NormalizedBox(left=left, top=top, right=right, bottom=bottom + 0.03),
    }

    for edge, box in beyond_cap.items():
        with pytest.raises(ValueError) as failure:
            _validate_cleanup_override(region, box, other_bounds={}, marker=None)
        message = str(failure.value)
        assert "expands the original OCR polygon by more than 0.025 normalized" in (
            message
        )
        assert f"{edge} by 0.0300" in message


def test_cleanup_override_never_reaches_a_detected_protected_marker() -> None:
    image = Image.new("RGB", (200, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((50, 35, 150, 60), fill="black")
    draw.polygon(((160, 48), (151, 40), (151, 56)), fill=(105, 35, 45))
    region = SourcePolygon(
        region_id="marked",
        page_index=0,
        polygon=rectangle(0.2, 0.3, 0.8, 0.7),
    )
    marker = _detect_protected_marker(
        np.asarray(image),
        region,
        source_text="折る",
        english="Fold",
    )
    assert marker is not None

    with pytest.raises(ValueError, match="detected protected marker"):
        _validate_cleanup_override(
            region,
            NormalizedBox(left=0.2, top=0.3, right=0.8, bottom=0.7),
            other_bounds={},
            marker=marker,
        )


FOLD_SYMBOL_CROP = (98, 26, 143, 71)
LEADER_LINE_CROP = (19, 58, 73, 63)
JAPANESE_INK_CROP = (32, 32, 68, 48)
DIAGRAM_REGION_BOUNDS = (20 / 199, 20 / 99, 180 / 199, 80 / 99)
FOLD_SYMBOL_EXCLUSION = NormalizedBox(left=0.49, top=0.26, right=0.715, bottom=0.71)
# The leader line runs to the polygon's own left edge, so its reviewed exclusion
# reaches one antialiasing pixel (0.0045 normalized) past that edge.
LEADER_LINE_EXCLUSION = NormalizedBox(left=0.096, top=0.58, right=0.365, bottom=0.63)


def build_diagram_symbol_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path, dict[str, list]]:
    """One page whose OCR polygon holds Japanese ink, a fold symbol, and a leader."""

    source_pdf = tmp_path / "source.pdf"
    source_pdf.write_bytes(b"immutable source")
    source_image = tmp_path / "page.png"
    image = Image.new("RGB", (200, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 30, 70, 50), fill=(25, 25, 25))
    draw.polygon(
        ((100, 68), (140, 68), (120, 28)),
        outline=(0, 0, 0),
        width=2,
    )
    draw.line((20, 60, 70, 60), fill=(0, 0, 0), width=1)
    image.save(source_image)
    translation_json = tmp_path / "translation.json"
    translation_json.write_text("{}", encoding="utf-8")
    document_id = hashlib.sha256(source_pdf.read_bytes()).hexdigest()
    image_sha256 = hashlib.sha256(source_image.read_bytes()).hexdigest()
    left, top, right, bottom = DIAGRAM_REGION_BOUNDS
    diagram_region = SimpleNamespace(
        region_id="fold",
        page_index=0,
        polygon=((left, top), (right, top), (right, bottom), (left, bottom)),
        text="谷折り",
    )
    diagram_result = SimpleNamespace(
        region_id="fold",
        english="Valley fold.",
        needs_review=False,
        review=SimpleNamespace(status="accepted"),
    )
    ocr_page = SimpleNamespace(
        document_id=document_id,
        source_image_sha256=image_sha256,
        page_index=0,
        width_px=200,
        height_px=100,
        regions=(diagram_region,),
    )
    translation = SimpleNamespace(
        document_id=document_id,
        source_image_sha256=image_sha256,
        page_index=0,
        result=SimpleNamespace(results=(diagram_result,)),
    )
    monkeypatch.setattr(rendering_workflow, "read_ocr_page", lambda _: ocr_page)
    monkeypatch.setattr(
        rendering_workflow.TranslationArtifact,
        "model_validate_json",
        classmethod(lambda cls, _: translation),
    )
    monkeypatch.setattr(
        rendering_workflow,
        "preflight_pdf",
        lambda _: SimpleNamespace(
            page_count=1,
            pages=[
                SimpleNamespace(
                    rotation=0,
                    user_unit=1.0,
                    media_box=(0.0, 0.0, 200.0, 100.0),
                    crop_box=(0.0, 0.0, 200.0, 100.0),
                    width_pt=200.0,
                    height_pt=100.0,
                )
            ],
        ),
    )
    captured: dict[str, list] = {
        "cleanup": [],
        "placements": [],
        "protected": [],
        "audited_protected": [],
    }
    real_clean_page = rendering_workflow.clean_page

    def capture_clean_page(
        source: Path, regions: object, output: Path, *, config: object = None
    ) -> Path:
        region_tuple = tuple(regions)  # type: ignore[arg-type]
        captured["cleanup"].extend(region_tuple)
        return real_clean_page(source, region_tuple, output)

    def capture_typeset(
        source_path: Path,
        image_path: Path,
        placements: object,
        output: Path,
        width: float,
        height: float,
        *,
        source_reference_pdf: Path,
        cleanup_regions: object,
        protected_regions: object,
        config: TypesetConfig | None = None,
    ) -> TypesetResult:
        del (
            source_path,
            image_path,
            width,
            height,
            source_reference_pdf,
            cleanup_regions,
            config,
        )
        placement_tuple = tuple(placements)  # type: ignore[arg-type]
        captured["placements"].extend(placement_tuple)
        captured["protected"].extend(tuple(protected_regions))  # type: ignore[arg-type]
        return write_stub_typeset_result(Path(output), placement_tuple)

    def capture_audit(
        reference: Path,
        output: Path,
        dispositions: object,
        resolved_placements: object,
        **kwargs: object,
    ) -> AuditReport:
        del reference, output, dispositions, resolved_placements
        captured["audited_protected"].extend(
            kwargs["protected_regions"]  # type: ignore[arg-type]
        )
        return AuditReport(status=AuditStatus.PASS, checks=())

    monkeypatch.setattr(rendering_workflow, "clean_page", capture_clean_page)
    monkeypatch.setattr(rendering_workflow, "typeset_page", capture_typeset)
    monkeypatch.setattr(rendering_workflow, "audit_pdf", capture_audit)
    monkeypatch.setattr(
        rendering_workflow,
        "_write_single_page_reference",
        lambda source, page_index, output: Path(output).write_bytes(b"reference"),
    )
    return source_pdf, source_image, translation_json, captured


def test_reviewed_exclusions_preserve_a_fold_symbol_and_a_leader_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, source_image, translation_json, captured = build_diagram_symbol_page(
        tmp_path, monkeypatch
    )

    erased = render_page_proof(
        source_pdf,
        source_image,
        tmp_path / "ocr.json",
        translation_json,
        tmp_path / "erased" / "proof.pdf",
    )

    with Image.open(erased.cleaned_image) as cleaned:
        cleaned_rgb = cleaned.convert("RGB")
        symbol_after = np.asarray(cleaned_rgb.crop(FOLD_SYMBOL_CROP))
        leader_after = np.asarray(cleaned_rgb.crop(LEADER_LINE_CROP))
    assert int(symbol_after.min()) >= 150
    assert int(leader_after.min()) >= 140
    assert captured["cleanup"][0].excluded_boxes == ()

    captured["cleanup"].clear()
    captured["placements"].clear()
    captured["protected"].clear()
    captured["audited_protected"].clear()

    preserved = render_page_proof(
        source_pdf,
        source_image,
        tmp_path / "ocr.json",
        translation_json,
        tmp_path / "preserved" / "proof.pdf",
        cleanup_exclusions={
            "fold": (FOLD_SYMBOL_EXCLUSION, LEADER_LINE_EXCLUSION),
        },
    )

    with (
        Image.open(source_image) as source,
        Image.open(preserved.cleaned_image) as cleaned,
    ):
        source_rgb = source.convert("RGB")
        cleaned_rgb = cleaned.convert("RGB")
        assert (
            source_rgb.crop(FOLD_SYMBOL_CROP).tobytes()
            == cleaned_rgb.crop(FOLD_SYMBOL_CROP).tobytes()
        )
        assert (
            source_rgb.crop(LEADER_LINE_CROP).tobytes()
            == cleaned_rgb.crop(LEADER_LINE_CROP).tobytes()
        )
        japanese_after = np.asarray(cleaned_rgb.crop(JAPANESE_INK_CROP))
    assert int(np.asarray(source_rgb.crop(FOLD_SYMBOL_CROP)).min()) == 0
    assert int(np.asarray(source_rgb.crop(LEADER_LINE_CROP)).min()) == 0
    assert int(japanese_after.min()) >= 150

    cleanup_region = captured["cleanup"][0]
    assert cleanup_region.region_id == "fold"
    assert cleanup_region.polygon.bounds == DIAGRAM_REGION_BOUNDS
    assert cleanup_region.excluded_boxes == (
        FOLD_SYMBOL_EXCLUSION,
        LEADER_LINE_EXCLUSION,
    )

    protected_ids = [region.region_id for region in captured["protected"]]
    assert protected_ids == [
        "fold#cleanup-exclusion-1",
        "fold#cleanup-exclusion-2",
    ]
    assert captured["protected"][0].polygon.bounds == (
        FOLD_SYMBOL_EXCLUSION.left,
        FOLD_SYMBOL_EXCLUSION.top,
        FOLD_SYMBOL_EXCLUSION.right,
        FOLD_SYMBOL_EXCLUSION.bottom,
    )
    assert captured["protected"][1].polygon.bounds == (
        LEADER_LINE_EXCLUSION.left,
        LEADER_LINE_EXCLUSION.top,
        LEADER_LINE_EXCLUSION.right,
        LEADER_LINE_EXCLUSION.bottom,
    )
    assert [region.region_id for region in captured["audited_protected"]] == (
        protected_ids
    )

    placement = captured["placements"][0]
    assert placement.polygon.bounds == DIAGRAM_REGION_BOUNDS
    assert placement.replacement_box_override is None
    assert preserved.placements[0].polygon.bounds == DIAGRAM_REGION_BOUNDS
    assert (
        preserved.placements[0].replacement_box == erased.placements[0].replacement_box
    )


def test_replacement_and_cleanup_boxes_never_imply_a_cleanup_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, source_image, translation_json, captured = build_diagram_symbol_page(
        tmp_path, monkeypatch
    )
    left, top, right, bottom = DIAGRAM_REGION_BOUNDS

    artifact = render_page_proof(
        source_pdf,
        source_image,
        tmp_path / "ocr.json",
        translation_json,
        tmp_path / "widened" / "proof.pdf",
        placement_overrides={
            "fold": NormalizedBox(left=0.11, top=0.22, right=0.45, bottom=0.55)
        },
        cleanup_overrides={
            "fold": NormalizedBox(left=left, top=top, right=right + 0.01, bottom=bottom)
        },
    )

    cleanup_region = captured["cleanup"][0]
    assert cleanup_region.excluded_boxes == ()
    assert [region.region_id for region in captured["protected"]] == []
    with Image.open(artifact.cleaned_image) as cleaned:
        cleaned_rgb = cleaned.convert("RGB")
        symbol_after = np.asarray(cleaned_rgb.crop(FOLD_SYMBOL_CROP))
        leader_after = np.asarray(cleaned_rgb.crop(LEADER_LINE_CROP))
    assert int(symbol_after.min()) >= 150
    assert int(leader_after.min()) >= 140


def test_cleanup_exclusions_must_name_an_applied_translated_region(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, source_image, translation_json, _ = build_diagram_symbol_page(
        tmp_path, monkeypatch
    )

    with pytest.raises(
        ValueError, match="cleanup exclusions reference unknown regions"
    ):
        render_page_proof(
            source_pdf,
            source_image,
            tmp_path / "ocr.json",
            translation_json,
            tmp_path / "unknown" / "proof.pdf",
            cleanup_exclusions={"absent": (FOLD_SYMBOL_EXCLUSION,)},
        )

    with pytest.raises(
        ValueError, match="cleanup exclusions must name at least one box"
    ):
        render_page_proof(
            source_pdf,
            source_image,
            tmp_path / "ocr.json",
            translation_json,
            tmp_path / "empty" / "proof.pdf",
            cleanup_exclusions={"fold": ()},
        )


def test_cleanup_exclusion_rejects_geometry_its_region_does_not_own() -> None:
    region = SourcePolygon(
        region_id="fold",
        page_index=0,
        polygon=rectangle(0.2, 0.3, 0.5, 0.7),
    )

    with pytest.raises(
        ValueError, match="#1 does not intersect its effective cleanup polygon"
    ):
        _validate_cleanup_exclusions(
            region,
            (NormalizedBox(left=0.55, top=0.35, right=0.6, bottom=0.5),),
            cleanup_polygon=region.polygon,
            other_bounds={},
        )

    with pytest.raises(
        ValueError,
        match=(
            r"#1 extends more than 0\.005 normalized beyond its effective cleanup "
            r"polygon: right by 0\.0500"
        ),
    ):
        _validate_cleanup_exclusions(
            region,
            (NormalizedBox(left=0.45, top=0.35, right=0.55, bottom=0.5),),
            cleanup_polygon=region.polygon,
            other_bounds={},
        )

    with pytest.raises(
        ValueError, match=r"#1 overlaps other OCR regions: \['neighbour'\]"
    ):
        _validate_cleanup_exclusions(
            region,
            (NormalizedBox(left=0.3, top=0.35, right=0.45, bottom=0.5),),
            cleanup_polygon=region.polygon,
            other_bounds={"neighbour": (0.4, 0.3, 0.8, 0.7)},
        )

    with pytest.raises(ValueError, match="#1 overlaps exclusion #2"):
        _validate_cleanup_exclusions(
            region,
            (
                NormalizedBox(left=0.25, top=0.35, right=0.4, bottom=0.5),
                NormalizedBox(left=0.35, top=0.4, right=0.45, bottom=0.6),
            ),
            cleanup_polygon=region.polygon,
            other_bounds={},
        )

    # An antialiasing margin of at most 0.005 normalized on any edge is reviewed
    # geometry, not an escape hatch: it keeps the cleanup feather off the ink.
    _validate_cleanup_exclusions(
        region,
        (
            NormalizedBox(left=0.196, top=0.297, right=0.3, bottom=0.5),
            NormalizedBox(left=0.35, top=0.4, right=0.45, bottom=0.6),
        ),
        cleanup_polygon=region.polygon,
        other_bounds={"neighbour": (0.5, 0.3, 0.8, 0.7)},
    )


def test_a_reviewed_exclusion_keeps_replacement_text_off_its_pixels(
    tmp_path: Path,
) -> None:
    source = tmp_path / "exclusion-source.png"
    cleaned = tmp_path / "exclusion-cleaned.png"
    image = Image.new("RGB", (200, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((45, 35, 120, 60), fill="black")
    draw.polygon(((150, 55), (170, 55), (160, 38)), outline=(0, 0, 0), width=2)
    image.save(source)
    region = SourcePolygon(
        region_id="fold",
        page_index=0,
        polygon=rectangle(0.2, 0.3, 0.9, 0.7),
    )
    exclusion_box = NormalizedBox(left=0.735, top=0.35, right=0.865, bottom=0.6)
    exclusion = SourcePolygon(
        region_id="fold#cleanup-exclusion-1",
        page_index=0,
        polygon=normalized_box_polygon(exclusion_box),
    )
    cleanup_region = CleanupRegion.from_source(region, excluded_boxes=(exclusion_box,))
    clean_page(source, [cleanup_region], cleaned)

    unprotected = typeset_page(
        source,
        cleaned,
        [
            TextPlacement(
                region_id="fold",
                polygon=region.polygon,
                english="Valley fold",
            )
        ],
        tmp_path / "unprotected.pdf",
        200,
        100,
    )
    assert unprotected.placements[0].replacement_box.right > exclusion_box.left

    with pytest.raises(PlacementOverlapError):
        typeset_page(
            source,
            cleaned,
            [
                TextPlacement(
                    region_id="fold",
                    polygon=region.polygon,
                    english="Valley fold",
                )
            ],
            tmp_path / "excluded.pdf",
            200,
            100,
            protected_regions=[exclusion],
        )

    with pytest.raises(PlacementGeometryError, match="crosses protected content"):
        typeset_page(
            source,
            cleaned,
            [
                TextPlacement(
                    region_id="fold",
                    polygon=region.polygon,
                    english="Valley fold",
                    replacement_box_override=NormalizedBox(
                        left=0.70, top=0.35, right=0.88, bottom=0.60
                    ),
                )
            ],
            tmp_path / "excluded-override.pdf",
            200,
            100,
            protected_regions=[exclusion],
        )

    result = typeset_page(
        source,
        cleaned,
        [
            TextPlacement(
                region_id="fold",
                polygon=region.polygon,
                english="Valley fold",
                replacement_box_override=NormalizedBox(
                    left=0.22, top=0.02, right=0.60, bottom=0.28
                ),
            )
        ],
        tmp_path / "reviewed.pdf",
        200,
        100,
        protected_regions=[exclusion],
    )
    resolved = result.placements[0]
    assert resolved.replacement_box.right <= exclusion_box.left
    assert (
        audit_protected_overlap(result.placements, [exclusion]).status
        is AuditStatus.PASS
    )

    leaking = resolved.model_copy(
        update={
            "replacement_box": resolved.replacement_box.model_copy(
                update={
                    "right": exclusion_box.left + 0.01,
                    "bottom": exclusion_box.top + 0.01,
                }
            )
        }
    )
    overlap = audit_protected_overlap([leaking], [exclusion])
    assert overlap.status is AuditStatus.FAIL
    assert "fold#cleanup-exclusion-1" in overlap.message


def test_render_page_proof_still_refuses_needs_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_pdf = tmp_path / "source.pdf"
    source_pdf.write_bytes(b"immutable source")
    source_image = tmp_path / "page.png"
    Image.new("RGB", (100, 100), "white").save(source_image)
    translation_json = tmp_path / "translation.json"
    translation_json.write_text("{}", encoding="utf-8")
    document_id = hashlib.sha256(source_pdf.read_bytes()).hexdigest()
    image_sha256 = hashlib.sha256(source_image.read_bytes()).hexdigest()
    stub_proof_models(
        monkeypatch,
        document_id=document_id,
        image_sha256=image_sha256,
        review_status="needs_review",
        needs_review=True,
    )

    with pytest.raises(ValueError, match="needs review"):
        render_page_proof(
            source_pdf,
            source_image,
            tmp_path / "ocr.json",
            translation_json,
            tmp_path / "proof.pdf",
        )


def test_render_page_proof_rejects_mixed_identities_before_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf = tmp_path / "source.pdf"
    source_pdf.write_bytes(b"immutable source")
    source_image = tmp_path / "page.png"
    Image.new("RGB", (100, 100), "white").save(source_image)
    translation_json = tmp_path / "translation.json"
    translation_json.write_text("{}", encoding="utf-8")
    document_id = hashlib.sha256(source_pdf.read_bytes()).hexdigest()
    image_sha256 = hashlib.sha256(source_image.read_bytes()).hexdigest()
    stub_proof_models(
        monkeypatch,
        document_id=document_id,
        image_sha256=image_sha256,
        ocr_document_id="f" * 64,
    )

    with pytest.raises(ValueError, match="identity mismatch"):
        render_page_proof(
            source_pdf,
            source_image,
            tmp_path / "ocr.json",
            translation_json,
            tmp_path / "proof.pdf",
        )


@pytest.mark.parametrize(
    ("page_box", "message"),
    (
        (
            SimpleNamespace(
                rotation=90,
                user_unit=1.0,
                media_box=(0.0, 0.0, 100.0, 100.0),
                crop_box=(0.0, 0.0, 100.0, 100.0),
                width_pt=100.0,
                height_pt=100.0,
            ),
            "rotation",
        ),
        (
            SimpleNamespace(
                rotation=0,
                user_unit=2.0,
                media_box=(0.0, 0.0, 100.0, 100.0),
                crop_box=(0.0, 0.0, 100.0, 100.0),
                width_pt=200.0,
                height_pt=200.0,
            ),
            "UserUnit",
        ),
        (
            SimpleNamespace(
                rotation=0,
                user_unit=1.0,
                media_box=(0.0, 0.0, 100.0, 100.0),
                crop_box=(0.0, 0.0, 90.0, 100.0),
                width_pt=90.0,
                height_pt=100.0,
            ),
            "differing media and crop boxes",
        ),
        (
            SimpleNamespace(
                rotation=0,
                user_unit=1.0,
                media_box=(10.0, 5.0, 110.0, 105.0),
                crop_box=(10.0, 5.0, 110.0, 105.0),
                width_pt=100.0,
                height_pt=100.0,
            ),
            "nonzero media/crop box origins",
        ),
    ),
)
def test_render_page_proof_rejects_unsupported_geometry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    page_box: SimpleNamespace,
    message: str,
) -> None:
    source_pdf = tmp_path / "source.pdf"
    source_pdf.write_bytes(b"immutable source")
    source_image = tmp_path / "page.png"
    Image.new("RGB", (100, 100), "white").save(source_image)
    translation_json = tmp_path / "translation.json"
    translation_json.write_text("{}", encoding="utf-8")
    document_id = hashlib.sha256(source_pdf.read_bytes()).hexdigest()
    image_sha256 = hashlib.sha256(source_image.read_bytes()).hexdigest()
    stub_proof_models(monkeypatch, document_id=document_id, image_sha256=image_sha256)
    monkeypatch.setattr(
        rendering_workflow,
        "preflight_pdf",
        lambda _: SimpleNamespace(page_count=1, pages=[page_box]),
    )

    with pytest.raises(ValueError, match=message):
        render_page_proof(
            source_pdf,
            source_image,
            tmp_path / "ocr.json",
            translation_json,
            tmp_path / "proof.pdf",
        )


def test_nonpassing_proof_persists_evidence_before_dedicated_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf = tmp_path / "source.pdf"
    source_pdf.write_bytes(b"immutable source")
    source_image = tmp_path / "page.png"
    Image.new("RGB", (100, 100), "white").save(source_image)
    translation_json = tmp_path / "translation.json"
    translation_json.write_text("{}", encoding="utf-8")
    document_id = hashlib.sha256(source_pdf.read_bytes()).hexdigest()
    image_sha256 = hashlib.sha256(source_image.read_bytes()).hexdigest()
    stub_proof_models(monkeypatch, document_id=document_id, image_sha256=image_sha256)
    supported_box = SimpleNamespace(
        rotation=0,
        user_unit=1.0,
        media_box=(0.0, 0.0, 100.0, 100.0),
        crop_box=(0.0, 0.0, 100.0, 100.0),
        width_pt=100.0,
        height_pt=100.0,
    )
    monkeypatch.setattr(
        rendering_workflow,
        "preflight_pdf",
        lambda _: SimpleNamespace(page_count=1, pages=[supported_box]),
    )
    monkeypatch.setattr(
        rendering_workflow,
        "clean_page",
        lambda source, regions, output, *, config=None: Image.open(source).save(output),
    )
    monkeypatch.setattr(
        rendering_workflow,
        "typeset_page",
        lambda source, image, placements, output, width, height, **kwargs: (
            write_stub_typeset_result(Path(output), placements)
        ),
    )
    monkeypatch.setattr(
        rendering_workflow,
        "_write_single_page_reference",
        lambda source, page_index, output: Path(output).write_bytes(b"reference"),
    )
    blocked = AuditReport(
        status=AuditStatus.BLOCKED,
        checks=(
            AuditCheck(
                name="raster_japanese_residue",
                status=AuditStatus.NOT_RUN,
                blocking=True,
                message="evidence absent",
            ),
        ),
    )
    monkeypatch.setattr(
        rendering_workflow, "audit_pdf", lambda *args, **kwargs: blocked
    )
    artifact_path = tmp_path / "bundle" / "audit.json"

    with pytest.raises(ProofAuditError) as raised:
        render_page_proof(
            source_pdf,
            source_image,
            tmp_path / "ocr.json",
            translation_json,
            tmp_path / "proof.pdf",
            artifact_json=artifact_path,
            bundle_dir=tmp_path / "bundle",
        )

    assert raised.value.artifact.audit.status is AuditStatus.BLOCKED
    persisted = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert persisted["audit"]["status"] == "blocked"


def test_proof_cli_rejects_external_output_without_acknowledgement(
    tmp_path: Path,
) -> None:
    source_pdf = tmp_path / "source.pdf"
    source_pdf.write_bytes(b"immutable source")
    source_image = tmp_path / "page.png"
    Image.new("RGB", (240, 120), "white").save(source_image)
    ocr_json = tmp_path / "ocr.json"
    write_empty_raster_ocr(ocr_json)
    translation_json = tmp_path / "translation.json"
    translation_json.write_text("{}", encoding="utf-8")

    result = CliRunner().invoke(
        cli_module.app,
        [
            "render-page-proof",
            str(source_pdf),
            str(source_image),
            str(ocr_json),
            str(translation_json),
            "--run-root",
            str(tmp_path / "runs"),
            "--output",
            str(tmp_path / "outside.pdf"),
        ],
    )

    assert result.exit_code != 0
    assert "--allow-external-output" in result.output


def test_missing_font_and_unfittable_text_fail_explicitly(tmp_path: Path) -> None:
    image_path = tmp_path / "background.png"
    Image.new("RGB", (200, 100), "white").save(image_path)
    placement = TextPlacement(
        region_id="r1",
        polygon=rectangle(0.1, 0.1, 0.9, 0.9),
        english="Searchable English",
    )
    with pytest.raises(FontUnavailableError, match="no readable TrueType font"):
        typeset_page(
            image_path,
            image_path,
            [placement],
            tmp_path / "missing-font.pdf",
            200,
            100,
            config=TypesetConfig(
                font_candidates=(tmp_path / "does-not-exist.ttf",),
                use_discovered_fonts=False,
            ),
        )

    tiny = TextPlacement(
        region_id="tiny",
        polygon=rectangle(0.45, 0.45, 0.55, 0.55),
        english="This cannot fit in the approved box",
        font_size_pt=12,
    )
    with pytest.raises(TextFitError, match="does not fit"):
        typeset_page(
            image_path,
            image_path,
            [tiny],
            tmp_path / "unfittable.pdf",
            200,
            100,
            config=TypesetConfig(
                minimum_font_size_pt=10,
                maximum_horizontal_expansion_pt=0,
                maximum_vertical_expansion_pt=0,
                maximum_relocation_distance_pt=0,
            ),
        )


def test_fit_retry_config_requires_stricter_geometry() -> None:
    with pytest.raises(ValueError, match="fit_retry_padding_pt must be non-negative"):
        TypesetConfig(fit_retry_padding_pt=-0.01)
    with pytest.raises(ValueError, match="must not exceed padding_pt"):
        TypesetConfig(padding_pt=1.0, fit_retry_padding_pt=1.01)
    with pytest.raises(
        ValueError, match="fit_retry_leading_ratio must be at least 0.8"
    ):
        TypesetConfig(fit_retry_leading_ratio=0.79)
    with pytest.raises(ValueError, match="must not exceed leading_ratio"):
        TypesetConfig(leading_ratio=1.1, fit_retry_leading_ratio=1.11)
    with pytest.raises(ValueError, match="maximum_relocation_distance_pt"):
        TypesetConfig(maximum_relocation_distance_pt=-0.01)


def test_successful_baseline_fit_is_byte_and_geometry_compatible(
    tmp_path: Path,
) -> None:
    source = tmp_path / "baseline.png"
    first_output = tmp_path / "baseline-default.pdf"
    second_output = tmp_path / "baseline-neutral-retries.pdf"
    Image.new("RGB", (100, 100), "white").save(source)
    placement = TextPlacement(
        region_id="baseline",
        polygon=rectangle(0.2, 0.2, 0.8, 0.8),
        english="Baseline",
        font_size_pt=12.0,
    )

    first = typeset_page(source, source, [placement], first_output, 100, 100)
    second = typeset_page(
        source,
        source,
        [placement],
        second_output,
        100,
        100,
        config=TypesetConfig(
            fit_retry_padding_pt=1.5,
            fit_retry_leading_ratio=1.2,
        ),
    )

    assert first.placements == second.placements
    assert first_output.read_bytes() == second_output.read_bytes()
    box = first.placements[0].replacement_box
    assert (box.left, box.top, box.right, box.bottom) == pytest.approx(
        (0.215, 0.215, 0.785, 0.785)
    )


def test_zero_padding_retry_fits_exact_source_rectangle_at_six_points(
    tmp_path: Path,
) -> None:
    source = tmp_path / "zero-padding.png"
    output = tmp_path / "zero-padding.pdf"
    Image.new("RGB", (100, 100), "white").save(source)
    polygon = rectangle(0.2, 0.475, 0.8, 0.525)
    placement = TextPlacement(
        region_id="zero-padding",
        polygon=polygon,
        english="Fit",
        font_size_pt=6.0,
    )
    with pytest.raises(TextFitError, match="does not fit"):
        typeset_page(
            source,
            source,
            [placement],
            tmp_path / "zero-padding-disabled.pdf",
            100,
            100,
            config=TypesetConfig(
                fit_retry_padding_pt=1.5,
                fit_retry_leading_ratio=1.2,
                maximum_horizontal_expansion_pt=0,
                maximum_vertical_expansion_pt=0,
                maximum_relocation_distance_pt=0,
            ),
        )

    result = typeset_page(
        source,
        source,
        [placement],
        output,
        100,
        100,
        config=TypesetConfig(
            maximum_horizontal_expansion_pt=0,
            maximum_vertical_expansion_pt=0,
        ),
    )

    resolved = result.placements[0]
    box = resolved.replacement_box
    assert resolved.font_size_pt == 6.0
    assert (box.left, box.top, box.right, box.bottom) == pytest.approx(polygon.bounds)
    assert audit_minimum_font_size(result.placements).status is AuditStatus.PASS
    assert "Fit" in (PdfReader(output).pages[0].extract_text() or "")


def test_compact_leading_retry_fits_without_expansion(
    tmp_path: Path,
) -> None:
    source = tmp_path / "compact-leading.png"
    output = tmp_path / "compact-leading.pdf"
    Image.new("RGB", (100, 100), "white").save(source)
    polygon = rectangle(0.43, 0.4, 0.57, 0.6)
    placement = TextPlacement(
        region_id="compact-leading",
        polygon=polygon,
        english="Fold here now",
        font_size_pt=6.0,
    )
    with pytest.raises(TextFitError, match="does not fit"):
        typeset_page(
            source,
            source,
            [placement],
            tmp_path / "compact-leading-disabled.pdf",
            100,
            100,
            config=TypesetConfig(
                padding_pt=0,
                leading_ratio=2.0,
                fit_retry_leading_ratio=2.0,
                maximum_horizontal_expansion_pt=0,
                maximum_vertical_expansion_pt=0,
                maximum_relocation_distance_pt=0,
            ),
        )

    result = typeset_page(
        source,
        source,
        [placement],
        output,
        100,
        100,
        config=TypesetConfig(
            padding_pt=0,
            leading_ratio=2.0,
            maximum_horizontal_expansion_pt=0,
            maximum_vertical_expansion_pt=0,
        ),
    )

    resolved = result.placements[0]
    box = resolved.replacement_box
    assert resolved.font_size_pt == 6.0
    assert (box.left, box.top, box.right, box.bottom) == pytest.approx(polygon.bounds)
    assert (
        " ".join((PdfReader(output).pages[0].extract_text() or "").split())
        == "Fold here now"
    )


def test_horizontal_scale_retry_preserves_six_point_text(
    tmp_path: Path,
) -> None:
    source = tmp_path / "horizontal-scale-source.png"
    output = tmp_path / "horizontal-scale-proof.pdf"
    Image.new("RGB", (100, 100), "white").save(source)
    polygon = rectangle(0.3, 0.45, 0.7, 0.55)
    placement = TextPlacement(
        region_id="horizontal-scale",
        polygon=polygon,
        english="Counterclockwise",
        font_size_pt=6.0,
    )

    with pytest.raises(TextFitError):
        typeset_page(
            source,
            source,
            [placement],
            output,
            100,
            100,
            config=TypesetConfig(
                padding_pt=0,
                fit_retry_padding_pt=0,
                minimum_horizontal_scale_percent=100,
                maximum_horizontal_expansion_pt=0,
                maximum_vertical_expansion_pt=0,
                maximum_relocation_distance_pt=0,
            ),
        )

    result = typeset_page(
        source,
        source,
        [placement],
        output,
        100,
        100,
        config=TypesetConfig(
            padding_pt=0,
            fit_retry_padding_pt=0,
            maximum_horizontal_expansion_pt=0,
            maximum_vertical_expansion_pt=0,
            maximum_relocation_distance_pt=0,
        ),
    )

    resolved = result.placements[0]
    assert resolved.font_size_pt == 6.0
    assert resolved.placement_strategy == "anchored"
    assert 75.0 <= resolved.horizontal_scale_percent < 100.0
    assert "Counterclockwise" in (PdfReader(output).pages[0].extract_text() or "")


def test_nearby_background_relocation_is_recorded(
    tmp_path: Path,
) -> None:
    source = tmp_path / "relocation-source.png"
    output = tmp_path / "relocation-proof.pdf"
    Image.new("RGB", (100, 100), "white").save(source)
    polygon = rectangle(0.4, 0.49, 0.6, 0.51)
    placement = TextPlacement(
        region_id="relocated",
        polygon=polygon,
        english="Fold",
        font_size_pt=6.0,
    )

    with pytest.raises(TextFitError):
        typeset_page(
            source,
            source,
            [placement],
            output,
            100,
            100,
            config=TypesetConfig(
                padding_pt=0,
                fit_retry_padding_pt=0,
                maximum_horizontal_expansion_pt=0,
                maximum_vertical_expansion_pt=0,
                maximum_relocation_distance_pt=0,
            ),
        )

    result = typeset_page(
        source,
        source,
        [placement],
        output,
        100,
        100,
        config=TypesetConfig(
            padding_pt=0,
            fit_retry_padding_pt=0,
            maximum_horizontal_expansion_pt=0,
            maximum_vertical_expansion_pt=0,
        ),
    )

    resolved = result.placements[0]
    assert resolved.font_size_pt >= 6.0
    assert resolved.placement_strategy == "relocated"
    assert "Fold" in (PdfReader(output).pages[0].extract_text() or "")


def test_vertical_text_expands_on_physical_vertical_axis_and_stays_selectable(
    tmp_path: Path,
) -> None:
    source = tmp_path / "vertical-safe-expansion.png"
    output = tmp_path / "vertical-safe-expansion.pdf"
    Image.new("RGB", (100, 100), "white").save(source)
    polygon = rectangle(0.45, 0.45, 0.55, 0.55)
    placement = TextPlacement(
        region_id="vertical-safe-expansion",
        polygon=polygon,
        english="Rabbit",
        font_size_pt=6.0,
        orientation="vertical",
    )

    result = typeset_page(
        source,
        source,
        [placement],
        output,
        100,
        100,
        config=TypesetConfig(
            padding_pt=0,
            maximum_horizontal_expansion_pt=0,
            maximum_vertical_expansion_pt=20,
        ),
    )

    resolved = result.placements[0]
    box = resolved.replacement_box
    assert resolved.rotation_degrees == -90
    assert resolved.font_size_pt == 6.0
    assert (box.left, box.right) == pytest.approx(
        (polygon.bounds[0], polygon.bounds[2])
    )
    assert box.top < polygon.bounds[1]
    assert box.bottom > polygon.bounds[3]
    physical_vertical_expansion_pt = (
        polygon.bounds[1] - box.top + box.bottom - polygon.bounds[3]
    ) * 100
    assert physical_vertical_expansion_pt <= 20 + 1e-7
    assert "Rabbit" in (PdfReader(output).pages[0].extract_text() or "")


def test_vertical_retry_recovers_when_primary_padding_erases_short_axis(
    tmp_path: Path,
) -> None:
    source = tmp_path / "vertical-padding-retry.png"
    output = tmp_path / "vertical-padding-retry.pdf"
    Image.new("RGB", (100, 100), "white").save(source)
    polygon = rectangle(0.49, 0.45, 0.51, 0.55)

    result = typeset_page(
        source,
        source,
        [
            TextPlacement(
                region_id="vertical-padding-retry",
                polygon=polygon,
                english="A",
                font_size_pt=6.0,
                orientation="vertical",
            )
        ],
        output,
        100,
        100,
        config=TypesetConfig(
            maximum_horizontal_expansion_pt=20,
            maximum_vertical_expansion_pt=0,
        ),
    )

    box = result.placements[0].replacement_box
    assert result.placements[0].rotation_degrees == -90
    assert box.left < polygon.bounds[0]
    assert box.right > polygon.bounds[2]
    assert "A" in (PdfReader(output).pages[0].extract_text() or "")


def test_vertical_expansion_stops_before_diagram_pixels(tmp_path: Path) -> None:
    source = tmp_path / "vertical-diagram-blocked.png"
    image = Image.new("RGB", (100, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.line((0, 43, 99, 43), fill="black")
    draw.line((0, 56, 99, 56), fill="black")
    image.save(source)
    placement = TextPlacement(
        region_id="vertical-diagram-blocked",
        polygon=rectangle(0.45, 0.45, 0.55, 0.55),
        english="Rabbit",
        font_size_pt=6.0,
        orientation="vertical",
    )
    output = tmp_path / "vertical-diagram-blocked.pdf"

    with pytest.raises(TextFitError, match="vertical region.*does not fit"):
        typeset_page(
            source,
            source,
            [placement],
            output,
            100,
            100,
            config=TypesetConfig(
                padding_pt=0,
                maximum_horizontal_expansion_pt=0,
                maximum_vertical_expansion_pt=20,
                maximum_relocation_distance_pt=0,
            ),
        )

    assert not output.exists()


def test_vertical_expansion_does_not_cross_protected_pixels(
    tmp_path: Path,
) -> None:
    source = tmp_path / "vertical-protected-blocked.png"
    Image.new("RGB", (100, 100), "white").save(source)
    placement = TextPlacement(
        region_id="vertical-protected-blocked",
        polygon=rectangle(0.45, 0.45, 0.55, 0.55),
        english="Rabbit",
        font_size_pt=6.0,
        orientation="vertical",
    )
    protected_regions = (
        SourcePolygon(
            region_id="diagram-above",
            page_index=0,
            polygon=rectangle(0.0, 0.42, 1.0, 0.44),
        ),
        SourcePolygon(
            region_id="diagram-below",
            page_index=0,
            polygon=rectangle(0.0, 0.56, 1.0, 0.58),
        ),
    )
    output = tmp_path / "vertical-protected-blocked.pdf"

    with pytest.raises(TextFitError, match="vertical region.*does not fit"):
        typeset_page(
            source,
            source,
            [placement],
            output,
            100,
            100,
            protected_regions=protected_regions,
            config=TypesetConfig(
                padding_pt=0,
                maximum_horizontal_expansion_pt=0,
                maximum_vertical_expansion_pt=20,
                maximum_relocation_distance_pt=0,
            ),
        )

    assert not output.exists()


def test_overlapping_source_boxes_allow_disjoint_final_replacements(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "background.png"
    output_path = tmp_path / "disjoint-overlap.pdf"
    Image.new("RGB", (200, 100), "white").save(image_path)
    placements = [
        TextPlacement(
            region_id="first",
            polygon=rectangle(0.4, 0.4, 0.52, 0.6),
            english="First",
            replacement_box_override=NormalizedBox(
                left=0.15, top=0.4, right=0.35, bottom=0.6
            ),
        ),
        TextPlacement(
            region_id="second",
            polygon=rectangle(0.48, 0.4, 0.6, 0.6),
            english="Second",
            replacement_box_override=NormalizedBox(
                left=0.65, top=0.4, right=0.9, bottom=0.6
            ),
        ),
    ]

    result = typeset_page(
        image_path,
        image_path,
        placements,
        output_path,
        200,
        100,
    )

    assert result.output_pdf == output_path
    assert result.placements[0].replacement_box.right < (
        result.placements[1].replacement_box.left
    )


def test_overlapping_source_boxes_reject_colliding_final_replacements(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "background.png"
    output_path = tmp_path / "colliding-overlap.pdf"
    Image.new("RGB", (200, 100), "white").save(image_path)
    placements = [
        TextPlacement(
            region_id="first",
            polygon=rectangle(0.4, 0.4, 0.52, 0.6),
            english="First",
            replacement_box_override=NormalizedBox(
                left=0.25, top=0.4, right=0.55, bottom=0.6
            ),
        ),
        TextPlacement(
            region_id="second",
            polygon=rectangle(0.48, 0.4, 0.6, 0.6),
            english="Second",
            replacement_box_override=NormalizedBox(
                left=0.45, top=0.4, right=0.75, bottom=0.6
            ),
        ),
    ]

    with pytest.raises(
        PlacementOverlapError, match="resolved replacement boxes overlap"
    ):
        typeset_page(
            image_path,
            image_path,
            placements,
            output_path,
            200,
            100,
        )
    assert not output_path.exists()


def test_dense_horizontal_text_expands_only_into_verified_blank_space(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.png"
    cleaned = tmp_path / "cleaned.png"
    output = tmp_path / "expanded.pdf"
    image = Image.new("RGB", (300, 120), "white")
    source_polygon = rectangle(0.45, 0.35, 0.50, 0.65)
    source_region = SourcePolygon(
        region_id="dense", page_index=0, polygon=source_polygon
    )
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).polygon(
        [
            (round(point.x * 299), round(point.y * 119))
            for point in source_polygon.points
        ],
        fill=255,
    )
    image.paste("black", mask=mask)
    image.save(source)
    clean_page(source, [source_region], cleaned)
    before_cleanup = Image.open(source).convert("RGB")
    after_cleanup = Image.open(cleaned).convert("RGB")
    outside_difference = Image.composite(
        ImageChops.difference(before_cleanup, after_cleanup),
        Image.new("RGB", image.size, 0),
        ImageChops.invert(mask),
    )
    assert outside_difference.getbbox() is None

    placement = TextPlacement(
        region_id="dense",
        polygon=source_polygon,
        english="mountain",
        font_size_pt=10.0,
        alignment="right",
    )
    result = typeset_page(
        source,
        cleaned,
        [placement],
        output,
        300,
        120,
        config=TypesetConfig(maximum_horizontal_expansion_pt=60),
    )

    resolved = result.placements[0]
    assert resolved.font_size_pt == 10.0
    assert resolved.alignment == "right"
    assert resolved.replacement_box.left < source_polygon.bounds[0]
    assert resolved.replacement_box.right > source_polygon.bounds[2]
    assert "mountain" in (PdfReader(output).pages[0].extract_text() or "")


def test_reviewed_replacement_box_relocates_text_only_over_verified_background(
    tmp_path: Path,
) -> None:
    source = tmp_path / "reviewed-source.png"
    cleaned = tmp_path / "reviewed-cleaned.png"
    source_polygon = rectangle(0.45, 0.35, 0.50, 0.65)
    image = Image.new("RGB", (300, 120), "white")
    ImageDraw.Draw(image).rectangle((135, 42, 149, 77), fill="black")
    image.save(source)
    clean_page(
        source,
        [SourcePolygon(region_id="dense", page_index=0, polygon=source_polygon)],
        cleaned,
    )
    reviewed_box = NormalizedBox(
        left=0.57,
        top=0.35,
        right=0.82,
        bottom=0.65,
    )
    placement = TextPlacement(
        region_id="dense",
        polygon=source_polygon,
        english="mountain",
        font_size_pt=10.0,
        replacement_box_override=reviewed_box,
    )

    result = typeset_page(
        source,
        cleaned,
        [placement],
        tmp_path / "reviewed.pdf",
        300,
        120,
    )

    assert result.placements[0].replacement_box == reviewed_box
    assert "mountain" in (PdfReader(result.output_pdf).pages[0].extract_text() or "")

    unsafe = image.copy()
    ImageDraw.Draw(unsafe).line((180, 42, 180, 77), fill="black", width=2)
    unsafe_source = tmp_path / "reviewed-unsafe.png"
    unsafe.save(unsafe_source)
    with pytest.raises(PlacementGeometryError, match="non-background pixels"):
        typeset_page(
            unsafe_source,
            unsafe_source,
            [placement],
            tmp_path / "reviewed-unsafe.pdf",
            300,
            120,
        )

    exact_tight_box = placement.model_copy(
        update={
            "replacement_box_override": NormalizedBox(
                left=0.57,
                top=0.35,
                right=0.62,
                bottom=0.65,
            )
        }
    )
    with pytest.raises(TextFitError, match="exact reviewed replacement box"):
        typeset_page(
            source,
            cleaned,
            [exact_tight_box],
            tmp_path / "reviewed-tight.pdf",
            300,
            120,
        )


def test_reviewed_replacement_uses_target_background_for_contrast(
    tmp_path: Path,
) -> None:
    source = tmp_path / "reviewed-contrast-source.png"
    cleaned = tmp_path / "reviewed-contrast-cleaned.png"
    image = Image.new("RGB", (300, 120), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 25, 125, 95), fill=(30, 90, 65))
    draw.rectangle((50, 48, 95, 70), fill="white")
    image.save(source)
    source_polygon = rectangle(0.15, 0.35, 0.35, 0.65)
    clean_page(
        source,
        [SourcePolygon(region_id="contrast", page_index=0, polygon=source_polygon)],
        cleaned,
    )
    reviewed_box = NormalizedBox(
        left=0.35,
        top=0.35,
        right=0.63,
        bottom=0.65,
    )

    result = typeset_page(
        source,
        cleaned,
        [
            TextPlacement(
                region_id="contrast",
                polygon=source_polygon,
                english="Readable",
                replacement_box_override=reviewed_box,
            )
        ],
        tmp_path / "reviewed-contrast.pdf",
        300,
        120,
    )

    resolved = result.placements[0]
    assert all(channel >= 245 for channel in resolved.background_rgb)
    assert all(channel < 160 for channel in resolved.text_rgb)
    assert audit_text_contrast(result.placements).status is AuditStatus.PASS


def test_diagram_ink_blocks_horizontal_expansion(tmp_path: Path) -> None:
    source = tmp_path / "diagram.png"
    image = Image.new("RGB", (300, 120), "white")
    draw = ImageDraw.Draw(image)
    draw.line((130, 35, 130, 85), fill="black", width=2)
    draw.line((155, 35, 155, 85), fill="black", width=2)
    image.save(source)
    placement = TextPlacement(
        region_id="dense",
        polygon=rectangle(0.45, 0.35, 0.50, 0.65),
        english="mountain",
        font_size_pt=10.0,
    )

    with pytest.raises(TextFitError, match="does not fit"):
        typeset_page(
            source,
            source,
            [placement],
            tmp_path / "blocked.pdf",
            300,
            120,
            config=TypesetConfig(
                maximum_horizontal_expansion_pt=60,
                maximum_relocation_distance_pt=0,
            ),
        )


def test_preserved_and_false_positive_polygons_block_expansion(
    tmp_path: Path,
) -> None:
    source = tmp_path / "protected.png"
    Image.new("RGB", (300, 120), "white").save(source)
    placement = TextPlacement(
        region_id="dense",
        polygon=rectangle(0.45, 0.35, 0.50, 0.65),
        english="mountain",
        font_size_pt=10.0,
    )
    protected = [
        SourcePolygon(
            region_id="preserved",
            page_index=0,
            polygon=rectangle(0.40, 0.34, 0.45, 0.66),
        ),
        SourcePolygon(
            region_id="false-positive",
            page_index=0,
            polygon=rectangle(0.50, 0.34, 0.55, 0.66),
        ),
    ]

    with pytest.raises(TextFitError, match="does not fit"):
        typeset_page(
            source,
            source,
            [placement],
            tmp_path / "protected.pdf",
            300,
            120,
            protected_regions=protected,
            config=TypesetConfig(maximum_horizontal_expansion_pt=60),
        )


def test_pdf_audit_enforces_configured_contrast_and_the_fixed_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    passing = AuditCheck(
        name="fixture",
        status=AuditStatus.PASS,
        blocking=True,
        message="fixture pass",
    )

    def pass_check(*_: object, **__: object) -> AuditCheck:
        return passing

    for name in (
        "audit_readability",
        "audit_page_boxes",
        "audit_extractable_english",
        "audit_japanese_residue",
        "audit_raster_japanese_residue",
        "audit_region_dispositions",
        "audit_minimum_font_size",
        "audit_protected_overlap",
        "audit_visual_integrity",
    ):
        monkeypatch.setattr(rendering_audit, name, pass_check)

    placement = ResolvedTextPlacement(
        region_id="contrast",
        polygon=rectangle(0.1, 0.1, 0.2, 0.2),
        english="Fold",
        font_size_pt=8.0,
        alignment="left",
        orientation="horizontal",
        rotation_degrees=0,
        text_rgb=(0, 0, 0),
        background_rgb=(128, 128, 128),
        source_height_font_cap_pt=8.0,
        replacement_box=NormalizedBox(left=0.1, top=0.1, right=0.2, bottom=0.2),
    )
    strict = audit_pdf(
        "unused-source.pdf",
        "unused-output.pdf",
        (),
        (placement,),
        minimum_text_contrast_ratio=7.0,
    )
    contrast = next(check for check in strict.checks if check.name == "text_contrast")
    assert contrast.status is AuditStatus.FAIL

    below_floor = placement.model_copy(update={"background_rgb": (90, 90, 90)})
    fixed_floor = audit_pdf(
        "unused-source.pdf",
        "unused-output.pdf",
        (),
        (below_floor,),
        minimum_text_contrast_ratio=2.0,
    )
    contrast = next(
        check for check in fixed_floor.checks if check.name == "text_contrast"
    )
    assert contrast.status is AuditStatus.FAIL


def test_resolved_layout_audits_minimum_size_and_protected_overlap() -> None:
    polygon = rectangle(0.1, 0.1, 0.2, 0.2)
    undersized = ResolvedTextPlacement(
        region_id="small",
        polygon=polygon,
        english="Fold",
        font_size_pt=5.75,
        alignment="left",
        orientation="horizontal",
        rotation_degrees=0,
        text_rgb=(0, 0, 0),
        background_rgb=(255, 255, 255),
        source_height_font_cap_pt=6.0,
        replacement_box=NormalizedBox(left=0.1, top=0.1, right=0.2, bottom=0.2),
    )
    assert audit_minimum_font_size([undersized]).status is AuditStatus.FAIL
    protected = SourcePolygon(
        region_id="landmark",
        page_index=0,
        polygon=rectangle(0.15, 0.15, 0.25, 0.25),
    )
    assert audit_protected_overlap([undersized], [protected]).status is AuditStatus.FAIL
    separate = protected.model_copy(update={"polygon": rectangle(0.3, 0.3, 0.4, 0.4)})
    assert audit_protected_overlap([undersized], [separate]).status is AuditStatus.PASS


def test_visual_integrity_uses_only_cleanup_and_replacement_mask_classes(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.png"
    approved_raster = tmp_path / "approved.png"
    corrupted_raster = tmp_path / "corrupted.png"
    approved_pdf = tmp_path / "approved.pdf"
    corrupted_pdf = tmp_path / "corrupted.pdf"
    Image.new("RGB", (100, 100), "white").save(source)
    approved = Image.new("RGB", (100, 100), "white")
    approved.putpixel((20, 20), (0, 0, 0))
    approved.putpixel((70, 70), (0, 0, 0))
    approved.save(approved_raster)
    corrupted = approved.copy()
    corrupted.putpixel((5, 5), (0, 0, 0))
    corrupted.save(corrupted_raster)
    for raster, pdf in (
        (approved_raster, approved_pdf),
        (corrupted_raster, corrupted_pdf),
    ):
        document = canvas.Canvas(str(pdf), pagesize=(100, 100), invariant=1)
        document.drawImage(str(raster), 0, 0, width=100, height=100)
        document.showPage()
        document.save()
    cleanup_region = SourcePolygon(
        region_id="cleanup",
        page_index=0,
        polygon=rectangle(0.15, 0.15, 0.25, 0.25),
    )
    replacement_box = NormalizedBox(left=0.65, top=0.65, right=0.75, bottom=0.75)

    assert (
        audit_visual_integrity(
            source, approved_pdf, [cleanup_region], [replacement_box]
        ).status
        is AuditStatus.PASS
    )
    assert (
        audit_visual_integrity(
            source, corrupted_pdf, [cleanup_region], [replacement_box]
        ).status
        is AuditStatus.FAIL
    )


def test_typeset_clip_contains_antialiasing_and_two_pixel_leak_still_fails(
    tmp_path: Path,
) -> None:
    source = tmp_path / "clip-source.png"
    output = tmp_path / "clip-proof.pdf"
    Image.new("RGB", (100, 100), "white").save(source)
    placement = TextPlacement(
        region_id="edge",
        polygon=rectangle(0.2, 0.2, 0.8, 0.8),
        english="Align",
        font_size_pt=12.0,
    )
    result = typeset_page(
        source,
        source,
        [placement],
        output,
        100,
        100,
        config=TypesetConfig(padding_pt=0),
    )
    replacement_boxes = [resolved.replacement_box for resolved in result.placements]
    assert (
        audit_visual_integrity(source, output, [], replacement_boxes).status
        is AuditStatus.PASS
    )

    corrupted_raster = tmp_path / "clip-corrupted.png"
    corrupted_pdf = tmp_path / "clip-corrupted.pdf"
    corrupted = Image.new("RGB", (100, 100), "white")
    corrupted.putpixel((18, 50), (0, 0, 0))
    corrupted.save(corrupted_raster)
    document = canvas.Canvas(str(corrupted_pdf), pagesize=(100, 100), invariant=1)
    document.drawImage(str(corrupted_raster), 0, 0, width=100, height=100)
    document.showPage()
    document.save()
    failed = audit_visual_integrity(
        source,
        corrupted_pdf,
        [],
        [NormalizedBox(left=0.2, top=0.2, right=0.8, bottom=0.8)],
    )
    assert failed.status is AuditStatus.FAIL
    assert "(18, 50, 19, 51)" in failed.message


def test_horizontal_text_wraps_via_verified_vertical_growth(
    tmp_path: Path,
) -> None:
    source = tmp_path / "vertical-growth-source.png"
    cleaned = tmp_path / "vertical-growth-cleaned.png"
    output = tmp_path / "vertical-growth.pdf"
    image = Image.new("RGB", (300, 200), "white")
    draw = ImageDraw.Draw(image)
    draw.line((80, 70, 220, 70), fill="black", width=2)
    draw.line((80, 130, 220, 130), fill="black", width=2)
    draw.rectangle((173, 98, 176, 102), fill="black")
    polygon = rectangle(0.44, 0.45, 0.56, 0.55)
    region = SourcePolygon(region_id="wrapped", page_index=0, polygon=polygon)
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).polygon(
        [(round(point.x * 299), round(point.y * 199)) for point in polygon.points],
        fill=255,
    )
    image.paste("black", mask=mask)
    image.save(source)
    clean_page(source, [region], cleaned)
    placement = TextPlacement(
        region_id="wrapped",
        polygon=polygon,
        english="hidden valley fold line",
        font_size_pt=6.0,
    )

    result = typeset_page(
        source,
        cleaned,
        [placement],
        output,
        300,
        200,
        config=TypesetConfig(
            fit_retry_padding_pt=1.5,
            fit_retry_leading_ratio=1.2,
            maximum_horizontal_expansion_pt=0,
            maximum_vertical_expansion_pt=20,
        ),
    )

    resolved = result.placements[0]
    assert resolved.font_size_pt == 6.0
    assert resolved.replacement_box.left >= polygon.bounds[0]
    assert resolved.replacement_box.right <= polygon.bounds[2]
    padding_y = 1.5 / 200
    assert resolved.replacement_box.top < polygon.bounds[1] + padding_y
    assert resolved.replacement_box.bottom > polygon.bounds[3] - padding_y
    assert resolved.replacement_box.top > 0.35
    assert resolved.replacement_box.bottom < 0.65
    assert (
        " ".join((PdfReader(output).pages[0].extract_text() or "").split())
        == "hidden valley fold line"
    )


def test_vertical_growth_stops_at_diagram_ink(tmp_path: Path) -> None:
    source = tmp_path / "vertical-growth-blocked.png"
    cleaned = tmp_path / "vertical-growth-blocked-cleaned.png"
    image = Image.new("RGB", (300, 200), "white")
    draw = ImageDraw.Draw(image)
    draw.line((100, 89, 200, 89), fill="black", width=2)
    draw.line((100, 110, 200, 110), fill="black", width=2)
    polygon = rectangle(0.44, 0.475, 0.56, 0.525)
    region = SourcePolygon(region_id="blocked", page_index=0, polygon=polygon)
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).polygon(
        [(round(point.x * 299), round(point.y * 199)) for point in polygon.points],
        fill=255,
    )
    image.paste("black", mask=mask)
    image.save(source)
    clean_page(source, [region], cleaned)

    with pytest.raises(TextFitError, match="does not fit"):
        typeset_page(
            source,
            cleaned,
            [
                TextPlacement(
                    region_id="blocked",
                    polygon=polygon,
                    english="hidden valley fold line along the center crease",
                    font_size_pt=6.0,
                )
            ],
            tmp_path / "vertical-growth-blocked.pdf",
            300,
            200,
            config=TypesetConfig(
                fit_retry_padding_pt=1.5,
                fit_retry_leading_ratio=1.2,
                maximum_horizontal_expansion_pt=0,
                maximum_vertical_expansion_pt=20,
                maximum_relocation_distance_pt=0,
            ),
        )


def test_vertical_text_is_clockwise_selectable_and_persisted(
    tmp_path: Path,
) -> None:
    source = tmp_path / "vertical.png"
    output = tmp_path / "vertical.pdf"
    Image.new("RGB", (200, 200), "white").save(source)
    polygon = rectangle(0.45, 0.1, 0.50, 0.9)
    placement = TextPlacement(
        region_id="vertical",
        polygon=polygon,
        english="Selectable vertical English",
        font_size_pt=6.0,
        alignment="center",
        orientation="vertical",
    )

    result = typeset_page(source, source, [placement], output, 200, 200)

    resolved = result.placements[0]
    assert resolved.orientation == "vertical"
    assert resolved.rotation_degrees == -90
    assert resolved.font_size_pt == 6.0
    assert resolved.alignment == "center"
    assert resolved.replacement_box.left >= polygon.bounds[0]
    assert resolved.replacement_box.right <= polygon.bounds[2]
    page = PdfReader(output).pages[0]
    matrices: list[tuple[float, ...]] = []

    def capture_matrix(
        text: str,
        current_matrix: list[float],
        text_matrix: list[float],
        font: object,
        font_size: float,
    ) -> None:
        del text_matrix, font, font_size
        if "Selectable" in text:
            matrices.append(tuple(current_matrix))

    assert "Selectable vertical English" in (
        page.extract_text(visitor_text=capture_matrix) or ""
    )
    assert matrices
    assert matrices[0][:4] == pytest.approx((0.0, -1.0, 1.0, 0.0))

    artifact = PageProofArtifact(
        document_id="0" * 64,
        source_image_sha256="1" * 64,
        output_pdf_sha256="2" * 64,
        page_index=0,
        cleaned_image=str(source),
        output_pdf=str(output),
        source_reference_pdf=str(output),
        placements=result.placements,
        dispositions=(
            RegionDisposition(
                region_id="vertical",
                page_index=0,
                disposition=Disposition.TRANSLATED,
                english="Selectable vertical English",
            ),
        ),
        audit=AuditReport(status=AuditStatus.PASS, checks=()),
    )
    persisted = json.loads(artifact.model_dump_json())
    assert persisted["placements"][0]["orientation"] == "vertical"
    assert persisted["placements"][0]["rotation_degrees"] == -90


def test_vertical_text_clipping_and_under_minimum_are_rejected(
    tmp_path: Path,
) -> None:
    source = tmp_path / "vertical-limits.png"
    Image.new("RGB", (200, 200), "white").save(source)
    polygon = rectangle(0.4, 0.35, 0.5, 0.65)
    clipped = TextPlacement(
        region_id="clipped",
        polygon=polygon,
        english="This vertical instruction cannot fit",
        font_size_pt=12.0,
        orientation="vertical",
    )
    with pytest.raises(TextFitError, match="vertical region.*does not fit"):
        typeset_page(
            source,
            source,
            [clipped],
            tmp_path / "clipped.pdf",
            200,
            200,
            config=TypesetConfig(
                maximum_horizontal_expansion_pt=0,
                maximum_vertical_expansion_pt=0,
                maximum_relocation_distance_pt=0,
            ),
        )

    undersized = clipped.model_copy(
        update={
            "region_id": "undersized",
            "english": "Small",
            "font_size_pt": 5.75,
        }
    )
    with pytest.raises(TextFitError, match="below the 6 pt minimum"):
        typeset_page(
            source,
            source,
            [undersized],
            tmp_path / "undersized.pdf",
            200,
            200,
        )


def test_source_ink_color_and_contrast_persist_on_light_and_dark_bars(
    tmp_path: Path,
) -> None:
    source = tmp_path / "contrast-source.png"
    cleaned = tmp_path / "contrast-cleaned.png"
    output = tmp_path / "contrast.pdf"
    image = Image.new("RGB", (240, 120), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 239, 58), fill=(54, 38, 30))
    draw.rectangle((40, 20, 80, 30), fill=(245, 245, 240))
    draw.rectangle((40, 84, 80, 94), fill=(15, 18, 20))
    image.save(source)
    dark = SourcePolygon(
        region_id="dark", page_index=0, polygon=rectangle(0.1, 0.1, 0.9, 0.4)
    )
    light = SourcePolygon(
        region_id="light", page_index=0, polygon=rectangle(0.1, 0.65, 0.9, 0.9)
    )
    clean_page(source, [dark, light], cleaned)
    result = typeset_page(
        source,
        cleaned,
        [
            TextPlacement(
                region_id="dark", polygon=dark.polygon, english="White title"
            ),
            TextPlacement(
                region_id="light", polygon=light.polygon, english="Black caption"
            ),
        ],
        output,
        240,
        120,
    )
    by_region = {item.region_id: item for item in result.placements}
    assert min(by_region["dark"].text_rgb) >= 230
    assert max(by_region["dark"].background_rgb) <= 60
    assert max(by_region["light"].text_rgb) <= 25
    assert min(by_region["light"].background_rgb) >= 245
    assert audit_text_contrast(result.placements).status is AuditStatus.PASS

    low_contrast = by_region["light"].model_copy(
        update={"text_rgb": (120, 120, 120), "background_rgb": (150, 150, 150)}
    )
    assert audit_text_contrast([low_contrast]).status is AuditStatus.FAIL


def test_low_contrast_source_color_is_minimally_adjusted_to_readable(
    tmp_path: Path,
) -> None:
    source = tmp_path / "low-contrast-source.png"
    cleaned = tmp_path / "low-contrast-cleaned.png"
    image = Image.new("RGB", (240, 120), (230, 230, 230))
    ImageDraw.Draw(image).rectangle((50, 45, 190, 70), fill=(205, 110, 110))
    image.save(source)
    source_region = SourcePolygon(
        region_id="red",
        page_index=0,
        polygon=rectangle(0.2, 0.35, 0.8, 0.65),
    )
    clean_page(source, [source_region], cleaned)

    result = typeset_page(
        source,
        cleaned,
        [
            TextPlacement(
                region_id="red",
                polygon=source_region.polygon,
                english="Readable red",
            )
        ],
        tmp_path / "low-contrast.pdf",
        240,
        120,
    )

    resolved = result.placements[0]
    assert resolved.text_rgb != (205, 110, 110)
    assert resolved.text_rgb[0] >= resolved.text_rgb[1]
    assert resolved.text_rgb[0] >= resolved.text_rgb[2]
    assert audit_text_contrast(result.placements).status is AuditStatus.PASS


def test_marker_component_is_excluded_from_cleanup_and_evidence_persists(
    tmp_path: Path,
) -> None:
    source = tmp_path / "marker-source.png"
    cleaned = tmp_path / "marker-cleaned.png"
    image = Image.new("RGB", (200, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.polygon(((37, 48), (51, 38), (51, 58)), fill=(190, 170, 172))
    draw.rectangle((51, 35, 150, 60), fill="black")
    draw.polygon(((39, 48), (48, 40), (48, 56)), fill=(105, 35, 45))
    image.save(source)
    region = SourcePolygon(
        region_id="mixed",
        page_index=0,
        polygon=rectangle(0.2, 0.3, 0.8, 0.7),
    )
    marker = _detect_protected_marker(
        np.asarray(image),
        region,
        source_text="◀折る",
        english="◀ Fold",
    )
    assert marker is not None
    assert marker.token == "◀"
    assert marker.edge == "leading"
    assert marker.evidence == "matched_token"
    assert marker.component_bbox_px[0] <= 37
    assert marker.component_bbox_px[2] <= 51
    assert marker.component_pixel_count > marker.saturated_pixel_count
    cleanup_region = CleanupRegion.from_source(region, excluded_boxes=(marker.box,))
    clean_page(source, [cleanup_region], cleaned)
    marker_bounds = marker.component_bbox_px
    with Image.open(source) as before, Image.open(cleaned) as after:
        assert (
            before.crop(marker_bounds).tobytes() == after.crop(marker_bounds).tobytes()
        )

    inferred_image = Image.new("RGB", (200, 100), "white")
    inferred_draw = ImageDraw.Draw(inferred_image)
    inferred_draw.rectangle((50, 35, 150, 60), fill="black")
    inferred_draw.polygon(((160, 48), (151, 40), (151, 56)), fill=(105, 35, 45))
    inferred = _detect_protected_marker(
        np.asarray(inferred_image),
        region,
        source_text="折る",
        english="Fold",
    )
    assert inferred is not None
    assert inferred.token is None
    assert inferred.edge == "trailing"
    assert inferred.evidence == "image_inferred"

    off_row_image = inferred_image.copy()
    off_row_draw = ImageDraw.Draw(off_row_image)
    off_row_draw.rectangle((145, 30, 175, 65), fill="white")
    off_row_draw.polygon(
        ((160, 88), (151, 80), (151, 96)),
        fill=(105, 35, 45),
    )
    assert (
        _detect_protected_marker(
            np.asarray(off_row_image),
            region,
            source_text="折る",
            english="Fold",
        )
        is None
    )

    decorative_image = Image.new("RGB", (200, 100), "white")
    decorative_draw = ImageDraw.Draw(decorative_image)
    decorative_draw.polygon(
        ((35, 49), (43, 40), (43, 58)),
        fill=(105, 35, 45),
    )
    decorative_draw.polygon(
        ((165, 49), (157, 40), (157, 58)),
        fill=(105, 35, 45),
    )
    assert (
        _detect_protected_marker(
            np.asarray(decorative_image),
            region,
            source_text="題名",
            english="Title",
        )
        is None
    )

    with pytest.raises(ValueError, match="missing saturated component"):
        _detect_protected_marker(
            np.asarray(Image.new("RGB", (200, 100), "white")),
            region,
            source_text="◀折る",
            english="◀ Fold",
        )


def test_matched_marker_search_contains_component_outside_ocr_polygon() -> None:
    image = Image.new("RGB", (200, 100), "white")
    ImageDraw.Draw(image).polygon(
        ((72, 48), (55, 39), (55, 57)),
        fill=(138, 83, 67),
    )
    region = SourcePolygon(
        region_id="outside-ocr-marker",
        page_index=0,
        polygon=rectangle(0.4, 0.3, 0.9, 0.7),
    )

    marker = _detect_protected_marker(
        np.asarray(image),
        region,
        source_text="▶折る",
        english="▶ Fold",
    )

    assert marker is not None
    assert marker.edge == "leading"
    assert marker.shape == "right_triangle"
    assert marker.component_bbox_px[2] <= 80
    assert marker.saturated_pixel_count > 0


def test_matched_grayscale_right_marker_uses_in_region_contrast_fallback() -> None:
    image = Image.new("RGB", (200, 100), "white")
    ImageDraw.Draw(image).polygon(
        ((54, 48), (42, 40), (42, 56)),
        fill=(112, 112, 112),
    )
    region = SourcePolygon(
        region_id="grayscale-marker",
        page_index=0,
        polygon=rectangle(0.2, 0.3, 0.8, 0.7),
    )

    marker = _detect_protected_marker(
        np.asarray(image),
        region,
        source_text="▶折る",
        english="▶ Fold",
    )

    assert marker is not None
    assert marker.token == "▶"
    assert marker.edge == "leading"
    assert marker.evidence == "matched_token"
    assert marker.shape == "right_triangle"
    assert marker.component_bbox_px == (42, 40, 55, 57)
    assert marker.saturated_pixel_count == 0
    assert marker.box == NormalizedBox(
        left=40 / 200,
        top=38 / 100,
        right=57 / 200,
        bottom=59 / 100,
    )
    assert (
        _detect_protected_marker(
            np.asarray(image),
            region,
            source_text="折る",
            english="Fold",
        )
        is None
    )


def test_below_region_saturated_component_does_not_poison_matched_fallback() -> None:
    image = Image.new("RGB", (200, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.polygon(
        ((54, 48), (42, 40), (42, 56)),
        fill=(112, 112, 112),
    )
    draw.polygon(
        ((54, 80), (42, 72), (42, 88)),
        fill=(160, 20, 20),
    )
    region = SourcePolygon(
        region_id="bounded-marker",
        page_index=0,
        polygon=rectangle(0.2, 0.3, 0.8, 0.7),
    )

    marker = _detect_protected_marker(
        np.asarray(image),
        region,
        source_text="▶折る",
        english="▶ Fold",
    )

    assert marker is not None
    assert marker.component_bbox_px == (42, 40, 55, 57)
    assert marker.component_bbox_px[3] <= 70
    assert marker.saturated_pixel_count == 0


def test_bounded_saturated_growth_defers_to_unique_in_region_fallback() -> None:
    image = Image.new("RGB", (200, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.polygon(
        ((54, 48), (42, 40), (42, 56)),
        fill=(112, 112, 112),
    )
    draw.line((22, 48, 32, 48), fill=(245, 235, 235))
    draw.rectangle((32, 46, 35, 50), fill=(180, 80, 80))
    region = SourcePolygon(
        region_id="bounded-growth-marker",
        page_index=0,
        polygon=rectangle(0.2, 0.3, 0.8, 0.7),
    )

    marker = _detect_protected_marker(
        np.asarray(image),
        region,
        source_text="▶折る",
        english="▶ Fold",
    )

    assert marker is not None
    assert marker.component_bbox_px == (42, 40, 55, 57)
    assert marker.saturated_pixel_count == 0


def test_matched_marker_fallback_rejects_blank_edge_strip() -> None:
    region = SourcePolygon(
        region_id="blank-marker",
        page_index=0,
        polygon=rectangle(0.2, 0.3, 0.8, 0.7),
    )

    with pytest.raises(ValueError, match="no unique dark/local-contrast fallback"):
        _detect_protected_marker(
            np.asarray(Image.new("RGB", (200, 100), "white")),
            region,
            source_text="▶折る",
            english="▶ Fold",
        )


def test_matched_marker_fallback_rejects_two_compatible_edge_components() -> None:
    image = Image.new("RGB", (200, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.polygon(
        ((53, 48), (42, 40), (42, 56)),
        fill=(112, 112, 112),
    )
    draw.polygon(
        ((63, 48), (55, 40), (55, 56)),
        fill=(112, 112, 112),
    )
    region = SourcePolygon(
        region_id="ambiguous-marker",
        page_index=0,
        polygon=rectangle(0.2, 0.3, 0.8, 0.7),
    )

    with pytest.raises(ValueError, match="no unique dark/local-contrast fallback"):
        _detect_protected_marker(
            np.asarray(image),
            region,
            source_text="▶折る",
            english="▶ Fold",
        )


@pytest.mark.parametrize("marker_x", (67, 101, 137, 163))
def test_exact_half_open_marker_edge_allows_adjacency_but_not_one_pixel_overlap(
    tmp_path: Path, marker_x: int
) -> None:
    source = tmp_path / "marker-edge-source.png"
    cleaned = tmp_path / "marker-edge-cleaned.png"
    image = Image.new("RGB", (200, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((45, 35, marker_x - 10, 60), fill="black")
    draw.polygon(
        ((marker_x, 48), (marker_x + 9, 40), (marker_x + 9, 56)),
        fill=(105, 35, 45),
    )
    image.save(source)
    region = SourcePolygon(
        region_id="edge-marker",
        page_index=0,
        polygon=rectangle(0.2, 0.3, (marker_x + 10) / 200, 0.7),
    )
    marker = ProtectedMarker(
        token=None,
        edge="trailing",
        box=NormalizedBox(
            left=marker_x / 200,
            top=0.38,
            right=(marker_x + 10) / 200,
            bottom=0.58,
        ),
        component_bbox_px=(marker_x, 40, marker_x + 10, 58),
        component_rgb=(105, 35, 45),
        saturated_pixel_count=80,
        shape="unclassified",
        component_pixel_count=80,
        evidence="image_inferred",
    )
    cleanup_region = CleanupRegion.from_source(region, excluded_boxes=(marker.box,))
    clean_page(source, [cleanup_region], cleaned)
    result = typeset_page(
        source,
        cleaned,
        [
            TextPlacement(
                region_id="edge-marker",
                polygon=region.polygon,
                english="Fit",
                protected_marker=marker,
            )
        ],
        tmp_path / "marker-edge.pdf",
        200,
        100,
    )
    resolved = result.placements[0]
    assert resolved.replacement_box.right <= marker.box.left
    assert audit_protected_overlap(result.placements, []).status is AuditStatus.PASS

    leaking = resolved.model_copy(
        update={
            "replacement_box": resolved.replacement_box.model_copy(
                update={"right": (marker_x + 1) / 200}
            )
        }
    )
    assert audit_protected_overlap([leaking], []).status is AuditStatus.FAIL


def test_reviewed_relocation_preserves_an_inferred_source_marker(
    tmp_path: Path,
) -> None:
    source = tmp_path / "relocated-marker-source.png"
    cleaned = tmp_path / "relocated-marker-cleaned.png"
    image = Image.new("RGB", (200, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 35, 75, 60), fill="black")
    draw.polygon(((80, 48), (89, 40), (89, 56)), fill=(105, 35, 45))
    image.save(source)
    region = SourcePolygon(
        region_id="relocated-marker",
        page_index=0,
        polygon=rectangle(0.2, 0.3, 0.45, 0.7),
    )
    marker = ProtectedMarker(
        token=None,
        edge="trailing",
        box=NormalizedBox(left=0.4, top=0.38, right=0.45, bottom=0.58),
        component_bbox_px=(80, 40, 90, 58),
        component_rgb=(105, 35, 45),
        saturated_pixel_count=80,
        shape="right_triangle",
        component_pixel_count=80,
        evidence="image_inferred",
    )
    clean_page(
        source,
        [
            CleanupRegion.from_source(
                region,
                excluded_boxes=(marker.box,),
            )
        ],
        cleaned,
    )

    result = typeset_page(
        source,
        cleaned,
        [
            TextPlacement(
                region_id=region.region_id,
                polygon=region.polygon,
                english="Fit",
                protected_marker=marker,
                replacement_box_override=NormalizedBox(
                    left=0.55,
                    top=0.35,
                    right=0.8,
                    bottom=0.65,
                ),
            )
        ],
        tmp_path / "relocated-marker.pdf",
        200,
        100,
    )

    assert Image.open(cleaned).getpixel((84, 48)) == (105, 35, 45)
    assert result.placements[0].protected_marker == marker
    assert audit_protected_overlap(result.placements, []).status is AuditStatus.PASS


@pytest.mark.parametrize("marker_right", (24, 33))
def test_marker_edge_round_trip_is_exact_at_non_unit_pdf_scale(
    tmp_path: Path, marker_right: int
) -> None:
    size = (1240, 1754)
    page_size = (595.276, 841.89)
    source = tmp_path / f"scaled-marker-{marker_right}.png"
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.polygon(
        (
            (marker_right - 10, 205),
            (marker_right - 1, 190),
            (marker_right - 1, 220),
        ),
        fill=(105, 35, 45),
    )
    draw.rectangle((marker_right + 5, 190, 180, 220), fill="black")
    image.save(source)
    marker = ProtectedMarker(
        token="◀",
        edge="leading",
        box=NormalizedBox(
            left=(marker_right - 10) / size[0],
            top=185 / size[1],
            right=marker_right / size[0],
            bottom=225 / size[1],
        ),
        component_bbox_px=(marker_right - 10, 190, marker_right, 221),
        component_rgb=(105, 35, 45),
        saturated_pixel_count=100,
        component_pixel_count=100,
        shape="left_triangle",
        evidence="matched_token",
    )
    placement = TextPlacement(
        region_id="scaled-edge",
        polygon=rectangle(
            (marker_right - 10) / size[0],
            175 / size[1],
            0.25,
            240 / size[1],
        ),
        english="Fit",
        protected_marker=marker,
    )
    result = typeset_page(
        source,
        source,
        [placement],
        tmp_path / f"scaled-marker-{marker_right}.pdf",
        *page_size,
    )
    resolved = result.placements[0]
    replacement_bounds = normalized_box_pixel_bounds(size, resolved.replacement_box)
    assert replacement_bounds[0] == marker_right
    assert audit_protected_overlap([resolved], []).status is AuditStatus.PASS

    leaking = resolved.model_copy(
        update={
            "replacement_box": resolved.replacement_box.model_copy(
                update={"left": (marker_right - 1) / size[0]}
            )
        }
    )
    assert audit_protected_overlap([leaking], []).status is AuditStatus.FAIL


def test_expansion_cannot_raise_font_above_source_height_cap(
    tmp_path: Path,
) -> None:
    source = tmp_path / "font-cap-source.png"
    cleaned = tmp_path / "font-cap-cleaned.png"
    image = Image.new("RGB", (400, 200), "white")
    polygon = rectangle(0.2, 0.4, 0.6, 0.46)
    region = SourcePolygon(region_id="caption", page_index=0, polygon=polygon)
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).polygon(
        [(round(point.x * 399), round(point.y * 199)) for point in polygon.points],
        fill=255,
    )
    image.paste("black", mask=mask)
    image.save(source)
    clean_page(source, [region], cleaned)
    result = typeset_page(
        source,
        cleaned,
        [
            TextPlacement(
                region_id="caption",
                polygon=polygon,
                english="Model made without glue application",
            )
        ],
        tmp_path / "font-cap.pdf",
        400,
        200,
    )
    resolved = result.placements[0]
    assert 6.0 <= resolved.font_size_pt <= resolved.source_height_font_cap_pt
    assert resolved.source_height_font_cap_pt < 12.5


@pytest.mark.parametrize("orientation", ["unknown"])
def test_unsupported_text_orientation_is_rejected(
    tmp_path: Path, orientation: Literal["unknown"]
) -> None:
    source = tmp_path / f"{orientation}.png"
    Image.new("RGB", (200, 100), "white").save(source)
    placement = TextPlacement(
        region_id="rotated",
        polygon=rectangle(0.2, 0.2, 0.8, 0.8),
        english="Unsupported",
        orientation=orientation,
    )
    with pytest.raises(PlacementGeometryError, match="unsupported"):
        typeset_page(
            source,
            source,
            [placement],
            tmp_path / f"{orientation}.pdf",
            200,
            100,
        )


# Measured source page 10, region p0009-r0022 ("紙を引き出す") at the canonical
# 2026x2992 raster. `_detect_protected_marker` infers a trailing left_triangle from
# the source pixels alone; its exact component box is [321, 2649, 339, 2662] and the
# padded protected box it publishes is [319, 2647, 341, 2664]. That padding also
# traps a 21-pixel tip of the final す at [319, 2662, 330, 2664].
SLIVER_PAGE_SIZE = (2026, 2992)
SLIVER_REGION_BOUNDS = (
    0.05873642645607108,
    0.8856951871657754,
    0.16337611056268508,
    0.9004010695187166,
)
SLIVER_MARKER = ProtectedMarker(
    token=None,
    edge="trailing",
    box=NormalizedBox(
        left=0.15745310957551825,
        top=0.8846925133689839,
        right=0.16831194471865746,
        bottom=0.8903743315508021,
    ),
    component_bbox_px=(321, 2649, 339, 2662),
    component_rgb=(111, 86, 69),
    saturated_pixel_count=35,
    component_pixel_count=128,
    shape="left_triangle",
    evidence="image_inferred",
)
SLIVER_WINDOW = NormalizedBox(
    left=0.15745310957551825,
    top=0.8897058823529411,
    right=0.16288252714708787,
    bottom=0.8903743315508021,
)
SLIVER_PIXELS = tuple(
    [(column, 2662) for column in range(319, 330)]
    + [(column, 2663) for column in range(319, 329)]
)
SLIVER_BODY_ROWS = (2652, 2693)
SLIVER_BODY_COLUMNS = (119, 319)
SLIVER_PAGE_WHITE = (250, 248, 240)
SLIVER_INK = (24, 22, 20)
SLIVER_MARKER_RGB = (150, 80, 60)


def sliver_region() -> SourcePolygon:
    return SourcePolygon(
        region_id="p0009-r0022",
        page_index=0,
        polygon=rectangle(*SLIVER_REGION_BOUNDS),
    )


def build_marker_sliver_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path, dict[str, list]]:
    """Page 10's measured geometry: Japanese body, marker triangle, trapped tip."""

    source_pdf = tmp_path / "sliver-source.pdf"
    source_pdf.write_bytes(b"immutable page 10")
    source_image = tmp_path / "page10.png"
    pixels = np.full(
        (SLIVER_PAGE_SIZE[1], SLIVER_PAGE_SIZE[0], 3),
        SLIVER_PAGE_WHITE,
        dtype=np.uint8,
    )
    pixels[
        SLIVER_BODY_ROWS[0] : SLIVER_BODY_ROWS[1],
        SLIVER_BODY_COLUMNS[0] : SLIVER_BODY_COLUMNS[1],
    ] = SLIVER_INK
    for row in range(2649, 2662):
        distance = abs(row - 2655)
        pixels[row, 321 + (17 * distance) // 6 : 339] = SLIVER_MARKER_RGB
    for column, row in SLIVER_PIXELS:
        pixels[row, column] = SLIVER_INK
    Image.fromarray(pixels, mode="RGB").save(source_image)
    translation_json = tmp_path / "translation.json"
    translation_json.write_text("{}", encoding="utf-8")
    document_id = hashlib.sha256(source_pdf.read_bytes()).hexdigest()
    image_sha256 = hashlib.sha256(source_image.read_bytes()).hexdigest()
    left, top, right, bottom = SLIVER_REGION_BOUNDS
    region = SimpleNamespace(
        region_id="p0009-r0022",
        page_index=0,
        polygon=((left, top), (right, top), (right, bottom), (left, bottom)),
        text="紙を引き出す",
    )
    result = SimpleNamespace(
        region_id="p0009-r0022",
        english="Pull the paper out.",
        needs_review=False,
        review=SimpleNamespace(status="accepted"),
    )
    ocr_page = SimpleNamespace(
        document_id=document_id,
        source_image_sha256=image_sha256,
        page_index=0,
        width_px=SLIVER_PAGE_SIZE[0],
        height_px=SLIVER_PAGE_SIZE[1],
        regions=(region,),
    )
    translation = SimpleNamespace(
        document_id=document_id,
        source_image_sha256=image_sha256,
        page_index=0,
        result=SimpleNamespace(results=(result,)),
    )
    monkeypatch.setattr(rendering_workflow, "read_ocr_page", lambda _: ocr_page)
    monkeypatch.setattr(
        rendering_workflow.TranslationArtifact,
        "model_validate_json",
        classmethod(lambda cls, _: translation),
    )
    monkeypatch.setattr(
        rendering_workflow,
        "preflight_pdf",
        lambda _: SimpleNamespace(
            page_count=1,
            pages=[
                SimpleNamespace(
                    rotation=0,
                    user_unit=1.0,
                    media_box=(0.0, 0.0, 506.5, 748.0),
                    crop_box=(0.0, 0.0, 506.5, 748.0),
                    width_pt=506.5,
                    height_pt=748.0,
                )
            ],
        ),
    )
    # Detection itself is proven by the marker-detection tests; pinning the measured
    # result keeps this fixture about what a reviewed window is allowed to erase.
    monkeypatch.setattr(
        rendering_workflow,
        "_detect_protected_marker",
        lambda *args, **kwargs: SLIVER_MARKER,
    )
    captured: dict[str, list] = {
        "cleanup": [],
        "placements": [],
        "audited_cleanup": [],
    }
    real_clean_page = rendering_workflow.clean_page

    def capture_clean_page(
        source: Path, regions: object, output: Path, *, config: object = None
    ) -> Path:
        region_tuple = tuple(regions)  # type: ignore[arg-type]
        captured["cleanup"].extend(region_tuple)
        # A tight sampling ring keeps this six-megapixel fixture cheap; the mask
        # construction under test does not depend on the sampling radius.
        return real_clean_page(
            source,
            region_tuple,
            output,
            config=CleanupConfig(feather_margin_px=0, sample_margin_px=2),
        )

    def capture_typeset(
        source_path: Path,
        image_path: Path,
        placements: object,
        output: Path,
        width: float,
        height: float,
        *,
        source_reference_pdf: Path,
        cleanup_regions: object,
        protected_regions: object,
        config: TypesetConfig | None = None,
    ) -> TypesetResult:
        del (
            source_path,
            image_path,
            width,
            height,
            source_reference_pdf,
            cleanup_regions,
            protected_regions,
            config,
        )
        placement_tuple = tuple(placements)  # type: ignore[arg-type]
        captured["placements"].extend(placement_tuple)
        return write_stub_typeset_result(Path(output), placement_tuple)

    def capture_audit(
        reference: Path,
        output: Path,
        dispositions: object,
        resolved_placements: object,
        **kwargs: object,
    ) -> AuditReport:
        del reference, output, dispositions, resolved_placements
        captured["audited_cleanup"].extend(
            kwargs["cleanup_regions"]  # type: ignore[arg-type]
        )
        return AuditReport(status=AuditStatus.PASS, checks=())

    monkeypatch.setattr(rendering_workflow, "clean_page", capture_clean_page)
    monkeypatch.setattr(rendering_workflow, "typeset_page", capture_typeset)
    monkeypatch.setattr(rendering_workflow, "audit_pdf", capture_audit)
    monkeypatch.setattr(
        rendering_workflow,
        "_write_single_page_reference",
        lambda source, page_index, output: Path(output).write_bytes(b"reference"),
    )
    return source_pdf, source_image, translation_json, captured


def test_reviewed_marker_cleanup_window_erases_only_the_trapped_glyph_sliver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, source_image, translation_json, captured = build_marker_sliver_page(
        tmp_path, monkeypatch
    )

    trapped = render_page_proof(
        source_pdf,
        source_image,
        tmp_path / "ocr.json",
        translation_json,
        tmp_path / "trapped" / "proof.pdf",
    )

    assert captured["cleanup"][0].excluded_boxes == (SLIVER_MARKER.box,)
    assert captured["cleanup"][0].reinclude_boxes == ()
    with Image.open(trapped.cleaned_image) as cleaned:
        trapped_pixels = np.asarray(cleaned.convert("RGB"))
    # Automatic protection alone leaves every one of the 21 glyph pixels behind.
    assert all(
        tuple(trapped_pixels[row, column]) == SLIVER_INK
        for column, row in SLIVER_PIXELS
    )

    captured["cleanup"].clear()
    captured["placements"].clear()
    captured["audited_cleanup"].clear()

    reopened = render_page_proof(
        source_pdf,
        source_image,
        tmp_path / "ocr.json",
        translation_json,
        tmp_path / "reopened" / "proof.pdf",
        marker_cleanup_overrides={"p0009-r0022": (SLIVER_WINDOW,)},
    )

    cleanup_region = captured["cleanup"][0]
    assert cleanup_region.region_id == "p0009-r0022"
    assert cleanup_region.excluded_boxes == (SLIVER_MARKER.box,)
    assert cleanup_region.reinclude_boxes == (SLIVER_WINDOW,)
    # The audit compares decoded pixels against these same masks, so the reviewed
    # window is the only newly authorized geometry inside the protected padding.
    assert captured["audited_cleanup"][0].reinclude_boxes == (SLIVER_WINDOW,)
    # The marker keeps the protection that holds English off its pixels: typeset
    # still receives it, and the trailing marker still drives right alignment.
    assert captured["placements"][0].protected_marker == SLIVER_MARKER
    assert captured["placements"][0].alignment == "right"
    assert reopened.dispositions[0].disposition is Disposition.TRANSLATED

    with (
        Image.open(source_image) as source,
        Image.open(reopened.cleaned_image) as cleaned,
    ):
        source_rgb = source.convert("RGB")
        cleaned_rgb = cleaned.convert("RGB")
        component = SLIVER_MARKER.component_bbox_px
        assert (
            cleaned_rgb.crop(component).tobytes()
            == source_rgb.crop(component).tobytes()
        )
        before = np.asarray(source_rgb)
        after = np.asarray(cleaned_rgb)

    padding = normalized_box_pixel_bounds(SLIVER_PAGE_SIZE, SLIVER_MARKER.box)
    changed = np.any(before != after, axis=2)
    changed_in_padding = {
        (int(column) + padding[0], int(row) + padding[1])
        for row, column in np.argwhere(
            changed[padding[1] : padding[3], padding[0] : padding[2]]
        )
    }
    assert changed_in_padding == set(SLIVER_PIXELS)
    assert len(changed_in_padding) == 21
    body = after[
        SLIVER_BODY_ROWS[0] : SLIVER_BODY_ROWS[1],
        SLIVER_BODY_COLUMNS[0] : SLIVER_BODY_COLUMNS[1],
    ]
    assert np.array_equal(body, np.full(body.shape, SLIVER_PAGE_WHITE, dtype=np.uint8))
    assert int(changed.sum()) == body.shape[0] * body.shape[1] + 21


def test_marker_cleanup_window_rejects_geometry_it_does_not_own() -> None:
    region = sliver_region()
    common: MarkerCleanupValidationKwargs = {
        "cleanup_polygon": region.polygon,
        "reviewed_exclusions": (),
        "image_size": SLIVER_PAGE_SIZE,
    }

    # The measured window is accepted exactly as reviewed.
    _validate_marker_cleanup_windows(
        region, (SLIVER_WINDOW,), marker=SLIVER_MARKER, **common
    )

    with pytest.raises(ValueError, match="inferred from its own source pixels"):
        _validate_marker_cleanup_windows(
            region, (SLIVER_WINDOW,), marker=None, **common
        )
    with pytest.raises(ValueError, match="inferred from its own source pixels"):
        _validate_marker_cleanup_windows(
            region,
            (SLIVER_WINDOW,),
            marker=SLIVER_MARKER.model_copy(
                update={"token": "◀", "evidence": "matched_token"}
            ),
            **common,
        )
    with pytest.raises(ValueError, match="overlaps the exact marker component"):
        _validate_marker_cleanup_windows(
            region,
            (SLIVER_WINDOW.model_copy(update={"top": 2661 / SLIVER_PAGE_SIZE[1]}),),
            marker=SLIVER_MARKER,
            **common,
        )
    with pytest.raises(ValueError, match="reaches outside its effective cleanup"):
        _validate_marker_cleanup_windows(
            region,
            (SLIVER_WINDOW.model_copy(update={"right": 341 / SLIVER_PAGE_SIZE[0]}),),
            marker=SLIVER_MARKER,
            **common,
        )
    with pytest.raises(
        ValueError, match="restores pixels the protected marker never removed"
    ):
        _validate_marker_cleanup_windows(
            region,
            (SLIVER_WINDOW.model_copy(update={"left": 300 / SLIVER_PAGE_SIZE[0]}),),
            marker=SLIVER_MARKER,
            **common,
        )
    with pytest.raises(
        ValueError, match="does not reach its region's detected protected marker"
    ):
        _validate_marker_cleanup_windows(
            region,
            (
                NormalizedBox(
                    left=200 / SLIVER_PAGE_SIZE[0],
                    top=2662 / SLIVER_PAGE_SIZE[1],
                    right=260 / SLIVER_PAGE_SIZE[0],
                    bottom=2664 / SLIVER_PAGE_SIZE[1],
                ),
            ),
            marker=SLIVER_MARKER,
            **common,
        )
    with pytest.raises(ValueError, match="overlaps reviewed cleanup exclusion #1"):
        _validate_marker_cleanup_windows(
            region,
            (SLIVER_WINDOW,),
            marker=SLIVER_MARKER,
            cleanup_polygon=region.polygon,
            reviewed_exclusions=(
                NormalizedBox(
                    left=315 / SLIVER_PAGE_SIZE[0],
                    top=2660 / SLIVER_PAGE_SIZE[1],
                    right=326 / SLIVER_PAGE_SIZE[0],
                    bottom=2670 / SLIVER_PAGE_SIZE[1],
                ),
            ),
            image_size=SLIVER_PAGE_SIZE,
        )
    with pytest.raises(ValueError, match="overlaps window #1"):
        _validate_marker_cleanup_windows(
            region,
            (
                SLIVER_WINDOW,
                NormalizedBox(
                    left=325 / SLIVER_PAGE_SIZE[0],
                    top=2662 / SLIVER_PAGE_SIZE[1],
                    right=330 / SLIVER_PAGE_SIZE[0],
                    bottom=2664 / SLIVER_PAGE_SIZE[1],
                ),
            ),
            marker=SLIVER_MARKER,
            **common,
        )


def test_marker_cleanup_overrides_must_name_an_applied_translated_region(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_pdf, source_image, translation_json, _ = build_marker_sliver_page(
        tmp_path, monkeypatch
    )

    with pytest.raises(
        ValueError, match="marker cleanup overrides reference unknown regions"
    ):
        render_page_proof(
            source_pdf,
            source_image,
            tmp_path / "ocr.json",
            translation_json,
            tmp_path / "unknown" / "proof.pdf",
            marker_cleanup_overrides={"absent": (SLIVER_WINDOW,)},
        )

    with pytest.raises(
        ValueError, match="marker cleanup overrides must name at least one box"
    ):
        render_page_proof(
            source_pdf,
            source_image,
            tmp_path / "ocr.json",
            translation_json,
            tmp_path / "empty" / "proof.pdf",
            marker_cleanup_overrides={"p0009-r0022": ()},
        )
