from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import FloatObject, NameObject, RectangleObject
from reportlab.pdfgen.canvas import Canvas
from typer.testing import CliRunner

from origami_pdf.cli import app
from origami_pdf.manifest import PageBox
from origami_pdf.pdf import (
    MAX_DPI,
    MAX_PAGE_COUNT,
    MAX_SOURCE_BYTES,
    PDFError,
    _validate_raster_limits,
    parse_page_selection,
    preflight_pdf,
    render_pdf_pages,
)


@pytest.fixture
def two_page_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "two-pages.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=300)
    second = writer.add_blank_page(width=400, height=250)
    second.rotate(90)
    with path.open("wb") as stream:
        writer.write(stream)
    return path


@pytest.fixture
def full_page_image_pdf(tmp_path: Path) -> Path:
    image_path = tmp_path / "full-page.png"
    Image.new("RGB", (16, 12), (12, 34, 56)).save(image_path)
    pdf_path = tmp_path / "full-page.pdf"
    canvas = Canvas(str(pdf_path), pagesize=(16, 12))
    canvas.drawImage(str(image_path), 0, 0, width=16, height=12)
    canvas.showPage()
    canvas.save()
    return pdf_path


@pytest.fixture
def non_default_user_unit_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "user-unit-2.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=300)
    page[NameObject("/UserUnit")] = FloatObject(2)
    with path.open("wb") as stream:
        writer.write(stream)
    return path


@pytest.fixture
def offset_page_boxes_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "offset-boxes.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=300)
    page.mediabox = RectangleObject((10, 20, 210, 320))
    page.cropbox = RectangleObject((30, 50, 180, 250))
    with path.open("wb") as stream:
        writer.write(stream)
    return path


def _page_box(page_index: int, width_pt: float, height_pt: float) -> PageBox:
    rectangle = (0.0, 0.0, width_pt, height_pt)
    return PageBox(
        page_index=page_index,
        media_box=rectangle,
        crop_box=rectangle,
        user_unit=1.0,
        width_pt=width_pt,
        height_pt=height_pt,
    )


def test_generated_two_page_pdf_preflight(two_page_pdf: Path) -> None:
    preflight = preflight_pdf(two_page_pdf)

    assert preflight.page_count == 2
    assert [
        (page.width_pt, page.height_pt, page.rotation) for page in preflight.pages
    ] == [
        (200.0, 300.0, 0),
        (400.0, 250.0, 90),
    ]
    assert preflight.pages[0].media_box == (0.0, 0.0, 200.0, 300.0)
    assert preflight.pages[0].crop_box == (0.0, 0.0, 200.0, 300.0)
    assert preflight.pages[0].user_unit == 1.0
    assert [profile.image_count for profile in preflight.profiles] == [0, 0]
    assert [profile.has_usable_text for profile in preflight.profiles] == [False, False]
    assert [profile.content_type for profile in preflight.profiles] == [
        "empty",
        "empty",
    ]


def test_parse_page_selection_is_one_based_and_ordered() -> None:
    assert parse_page_selection(None, 5) == [0, 1, 2, 3, 4]
    assert parse_page_selection("1, 3-5", 5) == [0, 2, 3, 4]
    assert parse_page_selection("2", 5) == [1]


@pytest.mark.parametrize(
    "selection",
    ["", "0", "1-", "-2", "2-1", "1,,2", "1,1", "1-2,2", "3", "all"],
)
def test_parse_page_selection_rejects_malformed_or_out_of_range(selection: str) -> None:
    with pytest.raises(ValueError):
        parse_page_selection(selection, 2)


def test_pdfium_renders_selected_pages_deterministically(
    two_page_pdf: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "render-run"

    first = render_pdf_pages(two_page_pdf, run_dir, [0, 1], dpi=72)
    second = render_pdf_pages(two_page_pdf, run_dir, [0, 1], dpi=72)

    assert first == second
    assert [artifact.page_index for artifact in first] == [0, 1]
    for artifact in first:
        image_path = run_dir / artifact.source_image
        assert image_path.is_file()
        assert hashlib.sha256(image_path.read_bytes()).hexdigest() == artifact.sha256
        assert artifact.width_px > 0
        assert artifact.height_px > 0
    assert [(artifact.width_px, artifact.height_px) for artifact in first] == [
        (200, 300),
        (250, 400),
    ]


def test_pdfium_fractional_scale_rounding_allows_one_pixel(
    tmp_path: Path,
) -> None:
    source = tmp_path / "fractional-scale.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=486, height=718)
    with source.open("wb") as stream:
        writer.write(stream)

    artifact = render_pdf_pages(
        source,
        tmp_path / "fractional-run",
        [0],
        dpi=300,
    )[0]

    assert abs(artifact.width_px - 2025) <= 1
    assert abs(artifact.height_px - 2992) <= 1


def test_user_unit_scales_physical_pixels(
    non_default_user_unit_pdf: Path, tmp_path: Path
) -> None:
    page = preflight_pdf(non_default_user_unit_pdf).pages[0]

    assert page.media_box == (0.0, 0.0, 200.0, 300.0)
    assert page.crop_box == (0.0, 0.0, 200.0, 300.0)
    assert page.user_unit == 2.0
    assert (page.width_pt, page.height_pt) == (400.0, 600.0)

    artifacts = render_pdf_pages(
        non_default_user_unit_pdf, tmp_path / "user-unit-run", [0], dpi=72
    )
    assert (artifacts[0].width_px, artifacts[0].height_px) == (400, 600)


def test_nonzero_media_and_crop_origins_are_preserved(
    offset_page_boxes_pdf: Path, tmp_path: Path
) -> None:
    page = preflight_pdf(offset_page_boxes_pdf).pages[0]

    assert page.media_box == (10.0, 20.0, 210.0, 320.0)
    assert page.crop_box == (30.0, 50.0, 180.0, 250.0)
    assert page.user_unit == 1.0
    assert (page.width_pt, page.height_pt) == (150.0, 200.0)

    artifacts = render_pdf_pages(
        offset_page_boxes_pdf, tmp_path / "offset-run", [0], dpi=72
    )
    assert (artifacts[0].width_px, artifacts[0].height_px) == (150, 200)


def test_full_page_image_is_extracted_only_after_pixel_verification(
    full_page_image_pdf: Path, tmp_path: Path
) -> None:
    assert preflight_pdf(full_page_image_pdf).profiles[0].content_type == "image-only"
    artifacts = render_pdf_pages(
        full_page_image_pdf, tmp_path / "image-run", [0], dpi=144
    )

    assert artifacts[0].source_image.endswith("/source-native.png")
    assert (artifacts[0].width_px, artifacts[0].height_px) == (16, 12)


def test_direct_extraction_rejects_pixels_with_wrong_physical_aspect(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "wrong-aspect.png"
    Image.new("RGB", (16, 12), (12, 34, 56)).save(image_path)
    pdf_path = tmp_path / "stretched-image.pdf"
    canvas = Canvas(str(pdf_path), pagesize=(16, 10))
    canvas.drawImage(str(image_path), 0, 0, width=16, height=10)
    canvas.showPage()
    canvas.save()

    artifacts = render_pdf_pages(pdf_path, tmp_path / "stretched-run", [0], dpi=144)

    assert artifacts[0].source_image.endswith("/source-144dpi.png")
    assert (artifacts[0].width_px, artifacts[0].height_px) == (32, 20)


def test_invalid_user_unit_fails_explicitly(tmp_path: Path) -> None:
    path = tmp_path / "invalid-user-unit.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=300)
    page[NameObject("/UserUnit")] = FloatObject(0)
    with path.open("wb") as stream:
        writer.write(stream)

    with pytest.raises(PDFError, match="page 1 has invalid geometry"):
        preflight_pdf(path)


def test_pdf_resource_limits_are_enforced_before_rendering(tmp_path: Path) -> None:
    oversized_source = tmp_path / "oversized.pdf"
    with oversized_source.open("wb") as stream:
        stream.truncate(MAX_SOURCE_BYTES + 1)
    with pytest.raises(
        PDFError,
        match=rf"source size {MAX_SOURCE_BYTES + 1} bytes exceeds limit {MAX_SOURCE_BYTES}",
    ):
        preflight_pdf(oversized_source)

    with pytest.raises(ValueError, match=rf"dpi {MAX_DPI + 1} exceeds limit {MAX_DPI}"):
        render_pdf_pages(
            tmp_path / "does-not-exist.pdf",
            tmp_path / "unused-run",
            [0],
            dpi=MAX_DPI + 1,
        )


def test_page_count_ceiling_is_enforced(tmp_path: Path) -> None:
    path = tmp_path / "too-many-pages.pdf"
    writer = PdfWriter()
    for _ in range(MAX_PAGE_COUNT + 1):
        writer.add_blank_page(width=1, height=1)
    with path.open("wb") as stream:
        writer.write(stream)

    with pytest.raises(
        PDFError,
        match=rf"page count {MAX_PAGE_COUNT + 1} exceeds limit {MAX_PAGE_COUNT}",
    ):
        preflight_pdf(path)


def test_raster_pixel_ceilings_allow_boundary_and_reject_overage() -> None:
    boundary = [_page_box(index, 10_000.0, 10_000.0) for index in range(20)]
    dimensions = _validate_raster_limits(boundary, dpi=72)
    assert sum(width * height for width, height in dimensions) == 2_000_000_000

    with pytest.raises(PDFError, match="selected raster size 2100000000 pixels"):
        _validate_raster_limits([*boundary, _page_box(20, 10_000.0, 10_000.0)], dpi=72)

    with pytest.raises(PDFError, match="page 1 raster size 100000001 pixels"):
        _validate_raster_limits([_page_box(0, 100_000_001.0, 1.0)], dpi=72)


def test_representative_114_page_workload_is_within_pixel_ceiling() -> None:
    pages = [_page_box(index, 595.2756, 841.8898) for index in range(114)]

    dimensions = _validate_raster_limits(pages, dpi=300)

    assert len(dimensions) == 114
    assert sum(width * height for width, height in dimensions) < 2_000_000_000


def test_inspect_and_render_commands_do_not_mutate_source(
    two_page_pdf: Path, tmp_path: Path
) -> None:
    runner = CliRunner()
    run_root = tmp_path / "runs"
    before = two_page_pdf.read_bytes()

    inspect_result = runner.invoke(
        app,
        ["inspect", str(two_page_pdf), "--run-root", str(run_root), "--json"],
    )
    assert inspect_result.exit_code == 0, inspect_result.output
    inspection = json.loads(inspect_result.stdout)
    assert inspection["manifest"]["page_count"] == 2

    render_result = runner.invoke(
        app,
        [
            "render",
            str(two_page_pdf),
            "--run-root",
            str(run_root),
            "--pages",
            "2",
            "--dpi",
            "72",
            "--json",
        ],
    )
    assert render_result.exit_code == 0, render_result.output
    rendering = json.loads(render_result.stdout)
    assert [page["page_index"] for page in rendering["render_manifest"]["pages"]] == [1]
    assert two_page_pdf.read_bytes() == before
