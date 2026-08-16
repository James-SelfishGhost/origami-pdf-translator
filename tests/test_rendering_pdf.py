import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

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


def stub_proof_models(
    monkeypatch: pytest.MonkeyPatch,
    *,
    document_id: str,
    image_sha256: str,
    ocr_document_id: str | None = None,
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
        review=SimpleNamespace(status="accepted"),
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
    typeset_page(cleaned_image, [placement], page_pdf, 240, 120)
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
        source_regions=[source_region],
        source_image=source_image,
        approved_regions=[source_region],
        raster_ocr_json=raster_ocr,
    )
    assert report.check("readability").status is AuditStatus.PASS
    assert report.check("page_boxes").status is AuditStatus.PASS
    assert report.check("extractable_english").status is AuditStatus.PASS
    assert report.check("region_dispositions").status is AuditStatus.PASS
    assert report.check("raster_japanese_residue").status is AuditStatus.PASS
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

    typeset_page(source_image, [placement], first_pdf, 200, 100)
    typeset_page(source_image, [placement], second_pdf, 200, 100)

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
        [TextPlacement(region_id="first", polygon=large_region, english="First page")],
        first_pdf,
        200,
        100,
    )
    typeset_page(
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
    typeset_page(source, (), output_pdf, 488.0, 734.0)

    result = audit_visual_integrity(source, output_pdf, [])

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
    result = audit_visual_integrity(source, output_pdf, [approved])

    assert result.status is AuditStatus.FAIL
    assert "final PDF raster changed outside approved masks" in result.message


@pytest.mark.parametrize(
    ("status", "accepted"),
    (("accepted", True), ("revised", True), ("needs_review", False), (None, False)),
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
        lambda image, placements, output, width, height, config=None: Path(
            output
        ).write_bytes(b"final"),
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
            [tiny],
            tmp_path / "unfittable.pdf",
            200,
            100,
            config=TypesetConfig(minimum_font_size_pt=10),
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
        typeset_page(image_path, placements, tmp_path / "overlap.pdf", 200, 100)
