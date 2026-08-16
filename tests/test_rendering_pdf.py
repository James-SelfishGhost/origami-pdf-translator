import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageChops, ImageDraw
from pypdf import PdfReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas
from typer.testing import CliRunner

import origami_pdf.cli as cli_module
import origami_pdf.rendering.workflow as rendering_workflow
from origami_pdf.rendering import (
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
)
from origami_pdf.rendering.workflow import _detect_protected_marker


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


def write_empty_raster_ocr(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "document_id": "0" * 64,
                "source_image_sha256": "0" * 64,
                "page_index": 0,
                "width_px": 240,
                "height_px": 120,
                "regions": [],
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


def write_stub_typeset_result(
    output: Path, placements: object
) -> TypesetResult:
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
                rotation_degrees=(
                    -90 if placement.orientation == "vertical" else 0
                ),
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
    result = typeset_page(
        source_image, cleaned_image, [placement], page_pdf, 240, 120
    )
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
    payload = {
        "document_id": "0" * 64,
        "source_image_sha256": "0" * 64,
        "page_index": 0,
        "width_px": 100,
        "height_px": 100,
        "regions": [
            {
                "region_id": "residue",
                "page_index": 0,
                "polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.2], [0.1, 0.2]],
                "text": "残り",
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
        ],
        "backend": {
            "name": "fixture",
            "version": "1",
            "device": "cpu",
            "details": {},
        },
    }
    evidence.write_text(json.dumps(payload), encoding="utf-8")

    result = audit_raster_japanese_residue(evidence)

    assert result.status is AuditStatus.FAIL
    assert result.blocking is True
    assert "Japanese residue" in result.message


def test_visual_integrity_rasterizes_to_quantized_source_dimensions(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.png"
    output_pdf = tmp_path / "final.pdf"
    Image.new("RGB", (2034, 3059), "white").save(source)
    typeset_page(source, source, (), output_pdf, 488.0, 734.0)

    result = audit_visual_integrity(source, output_pdf, [], [])

    assert result.status is AuditStatus.PASS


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
            findings=(
                SimpleNamespace(message="The crop shows a diagram marker."),
            ),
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
    real_clean_page = rendering_workflow.clean_page

    def capture_clean_page(source: Path, regions: object, output: Path) -> Path:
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
        protected_regions: object,
        config: TypesetConfig | None = None,
    ) -> TypesetResult:
        del source_path, image_path, width, height, config
        placement_tuple = tuple(placements)  # type: ignore[arg-type]
        placement_region_ids.extend(
            placement.region_id for placement in placement_tuple
        )
        protected_region_ids.extend(
            region.region_id for region in protected_regions  # type: ignore[union-attr]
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
    )

    assert cleaned_region_ids == ["text"]
    assert placement_region_ids == ["text"]
    assert approved_region_ids == ["text"]
    assert protected_region_ids == ["marker"]
    assert artifact.schema_version == 4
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
    with Image.open(source_image) as source, Image.open(
        artifact.cleaned_image
    ) as cleaned:
        false_positive_box = (65, 65, 91, 91)
        assert source.crop(false_positive_box).tobytes() == cleaned.crop(
            false_positive_box
        ).tobytes()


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
        lambda source, regions, output: Image.open(source).save(output),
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
            ),
        )


def test_overlapping_placements_fail_before_drawing(tmp_path: Path) -> None:
    image_path = tmp_path / "background.png"
    Image.new("RGB", (200, 100), "white").save(image_path)
    placements = [
        TextPlacement(
            region_id="first",
            polygon=rectangle(0.1, 0.1, 0.6, 0.8),
            english="First",
        ),
        TextPlacement(
            region_id="second",
            polygon=rectangle(0.5, 0.2, 0.9, 0.9),
            english="Second",
        ),
    ]
    with pytest.raises(PlacementOverlapError, match="overlap"):
        typeset_page(
            image_path,
            image_path,
            placements,
            tmp_path / "overlap.pdf",
            200,
            100,
        )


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
            config=TypesetConfig(maximum_horizontal_expansion_pt=60),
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
        replacement_box=NormalizedBox(
            left=0.1, top=0.1, right=0.2, bottom=0.2
        ),
    )
    assert (
        audit_minimum_font_size([undersized]).status is AuditStatus.FAIL
    )
    protected = SourcePolygon(
        region_id="landmark",
        page_index=0,
        polygon=rectangle(0.15, 0.15, 0.25, 0.25),
    )
    assert (
        audit_protected_overlap([undersized], [protected]).status
        is AuditStatus.FAIL
    )
    separate = protected.model_copy(
        update={"polygon": rectangle(0.3, 0.3, 0.4, 0.4)}
    )
    assert (
        audit_protected_overlap([undersized], [separate]).status
        is AuditStatus.PASS
    )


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
    replacement_box = NormalizedBox(
        left=0.65, top=0.65, right=0.75, bottom=0.75
    )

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
    replacement_boxes = [
        resolved.replacement_box for resolved in result.placements
    ]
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
        [
            (round(point.x * 299), round(point.y * 199))
            for point in polygon.points
        ],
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
            maximum_horizontal_expansion_pt=0,
            maximum_vertical_expansion_pt=20,
        ),
    )

    resolved = result.placements[0]
    assert resolved.font_size_pt == 6.0
    assert resolved.replacement_box.left >= polygon.bounds[0]
    assert resolved.replacement_box.right <= polygon.bounds[2]
    assert resolved.replacement_box.top < polygon.bounds[1]
    assert resolved.replacement_box.bottom > polygon.bounds[3]
    assert resolved.replacement_box.top > 0.35
    assert resolved.replacement_box.bottom < 0.65
    assert " ".join(
        (PdfReader(output).pages[0].extract_text() or "").split()
    ) == "hidden valley fold line"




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
        [
            (round(point.x * 299), round(point.y * 199))
            for point in polygon.points
        ],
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
                    english="hidden valley fold line",
                    font_size_pt=6.0,
                )
            ],
            tmp_path / "vertical-growth-blocked.pdf",
            300,
            200,
            config=TypesetConfig(
                maximum_horizontal_expansion_pt=0,
                maximum_vertical_expansion_pt=20,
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
    cleanup_region = CleanupRegion.from_source(
        region, excluded_boxes=(marker.box,)
    )
    clean_page(source, [cleanup_region], cleaned)
    marker_bounds = marker.component_bbox_px
    with Image.open(source) as before, Image.open(cleaned) as after:
        assert before.crop(marker_bounds).tobytes() == after.crop(
            marker_bounds
        ).tobytes()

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

    with pytest.raises(ValueError, match="missing saturated component"):
        _detect_protected_marker(
            np.asarray(Image.new("RGB", (200, 100), "white")),
            region,
            source_text="◀折る",
            english="◀ Fold",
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
    cleanup_region = CleanupRegion.from_source(
        region, excluded_boxes=(marker.box,)
    )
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
    assert (
        audit_protected_overlap(result.placements, []).status
        is AuditStatus.PASS
    )

    leaking = resolved.model_copy(
        update={
            "replacement_box": resolved.replacement_box.model_copy(
                update={"right": (marker_x + 1) / 200}
            )
        }
    )
    assert audit_protected_overlap([leaking], []).status is AuditStatus.FAIL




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
    replacement_bounds = normalized_box_pixel_bounds(
        size, resolved.replacement_box
    )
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
    tmp_path: Path, orientation: str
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
