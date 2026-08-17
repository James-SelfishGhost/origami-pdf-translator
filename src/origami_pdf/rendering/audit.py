from __future__ import annotations

import re
import tempfile
from collections.abc import Iterable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

import pypdfium2 as pdfium
from PIL import Image, ImageChops, ImageDraw
from pydantic import Field
from pypdf import PdfReader
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from origami_pdf.ocr import read_ocr_page

from ._mask_filter import max_filter_l_mask
from .cleanup import _cleanup_mask
from .models import (
    CleanupRegion,
    Disposition,
    NormalizedBox,
    NormalizedPolygon,
    RegionDisposition,
    RenderingModel,
    ResolvedTextPlacement,
    SourcePolygon,
    coerce_source_polygon,
    normalized_box_pixel_bounds,
)


class AuditStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    NOT_RUN = "not_run"
    BLOCKED = "blocked"


class AuditCheck(RenderingModel):
    name: str = Field(min_length=1)
    status: AuditStatus
    blocking: bool
    message: str = Field(min_length=1)


class AuditReport(RenderingModel):
    status: AuditStatus
    checks: tuple[AuditCheck, ...]

    def check(self, name: str) -> AuditCheck:
        for item in self.checks:
            if item.name == name:
                return item
        raise KeyError(name)


_JAPANESE_PATTERN = re.compile(
    "["
    "\u3040-\u309f"  # Hiragana
    "\u30a0-\u30fa"  # Katakana before the middle dot
    "\u30fc-\u30ff"  # Katakana after the middle dot
    "\u31f0-\u31ff"  # Katakana phonetic extensions
    "\u3400-\u4dbf"  # CJK extension A
    "\u4e00-\u9fff"  # CJK unified ideographs
    "\uf900-\ufaff"  # CJK compatibility ideographs
    "\U00020000-\U0002fa1f"  # Supplementary CJK extensions
    "]"
)


def audit_pdf(
    source_pdf: str | Path,
    output_pdf: str | Path,
    changed_regions: Iterable[RegionDisposition],
    resolved_placements: Iterable[ResolvedTextPlacement],
    *,
    source_regions: Iterable[SourcePolygon | object] | None = None,
    source_image: str | Path | None = None,
    cleanup_regions: Iterable[CleanupRegion | SourcePolygon | object] | None = None,
    replacement_boxes: Iterable[NormalizedBox] | None = None,
    protected_regions: Iterable[SourcePolygon | object] | None = None,
    raster_ocr_json: str | Path | None = None,
    raster_document_id: str | None = None,
    raster_page_index: int | None = None,
    raster_width_px: int | None = None,
    raster_height_px: int | None = None,
    box_tolerance_pt: float = 0.01,
    minimum_font_size_pt: float = 6.0,
    minimum_text_contrast_ratio: float = 4.5,
) -> AuditReport:
    dispositions = tuple(changed_regions)
    placements = tuple(resolved_placements)
    expected_regions = (
        None
        if source_regions is None
        else tuple(coerce_source_polygon(region) for region in source_regions)
    )
    protected = (
        None
        if protected_regions is None
        else tuple(coerce_source_polygon(region) for region in protected_regions)
    )
    boxes = None if replacement_boxes is None else tuple(replacement_boxes)
    false_positive_region_ids = {
        item.region_id
        for item in dispositions
        if item.disposition is Disposition.FALSE_POSITIVE
    }
    reviewed_false_positives = tuple(
        region
        for region in protected or ()
        if region.region_id in false_positive_region_ids
    )
    checks = (
        audit_readability(output_pdf),
        audit_page_boxes(source_pdf, output_pdf, tolerance_pt=box_tolerance_pt),
        audit_extractable_english(output_pdf, dispositions),
        audit_japanese_residue(output_pdf),
        audit_raster_japanese_residue(
            raster_ocr_json,
            expected_document_id=raster_document_id,
            expected_page_index=raster_page_index,
            expected_width_px=raster_width_px,
            expected_height_px=raster_height_px,
            reviewed_false_positive_regions=reviewed_false_positives,
        ),
        audit_region_dispositions(dispositions, expected_regions),
        audit_minimum_font_size(placements, minimum_font_size_pt),
        audit_text_contrast(placements, minimum_text_contrast_ratio),
        audit_protected_overlap(placements, protected),
        audit_visual_integrity(
            source_image,
            output_pdf,
            cleanup_regions,
            boxes,
            source_reference_pdf=source_pdf,
        ),
    )
    return AuditReport(status=_overall_status(checks), checks=checks)


def audit_readability(output_pdf: str | Path) -> AuditCheck:
    try:
        reader = PdfReader(Path(output_pdf), strict=True)
        for page in reader.pages:
            page.get_contents()
    except Exception as error:  # noqa: BLE001 -- parser failures are audit results
        return AuditCheck(
            name="readability",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"output PDF cannot be read completely: {error}",
        )
    return AuditCheck(
        name="readability",
        status=AuditStatus.PASS,
        blocking=True,
        message=f"output PDF is readable ({len(reader.pages)} pages)",
    )


def audit_page_boxes(
    source_pdf: str | Path,
    output_pdf: str | Path,
    *,
    tolerance_pt: float = 0.01,
) -> AuditCheck:
    if tolerance_pt < 0:
        raise ValueError("tolerance_pt must be non-negative")
    try:
        source = PdfReader(Path(source_pdf), strict=True)
        output = PdfReader(Path(output_pdf), strict=True)
    except Exception as error:  # noqa: BLE001 -- parser failures are audit results
        return AuditCheck(
            name="page_boxes",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"cannot compare page boxes: {error}",
        )
    if len(source.pages) != len(output.pages):
        return AuditCheck(
            name="page_boxes",
            status=AuditStatus.FAIL,
            blocking=True,
            message=(
                f"page count differs: source {len(source.pages)}, output {len(output.pages)}"
            ),
        )
    for index, (source_page, output_page) in enumerate(
        zip(source.pages, output.pages, strict=True)
    ):
        source_boxes = _page_boxes(source_page)
        output_boxes = _page_boxes(output_page)
        for box_name, source_box in source_boxes.items():
            output_box = output_boxes[box_name]
            if any(
                abs(source_value - output_value) > tolerance_pt
                for source_value, output_value in zip(
                    source_box, output_box, strict=True
                )
            ):
                return AuditCheck(
                    name="page_boxes",
                    status=AuditStatus.FAIL,
                    blocking=True,
                    message=(
                        f"page {index} {box_name} differs: source {source_box}, "
                        f"output {output_box}"
                    ),
                )
    return AuditCheck(
        name="page_boxes",
        status=AuditStatus.PASS,
        blocking=True,
        message=f"page count and boxes match across {len(source.pages)} pages",
    )


def audit_extractable_english(
    output_pdf: str | Path, dispositions: Sequence[RegionDisposition]
) -> AuditCheck:
    try:
        extracted = _extract_text(output_pdf)
    except Exception as error:  # noqa: BLE001 -- extraction failures are audit results
        return AuditCheck(
            name="extractable_english",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"cannot extract output text: {error}",
        )
    normalized_output = _normalize_whitespace(extracted)
    missing: list[str] = []
    for disposition in dispositions:
        if disposition.disposition.value != "translated":
            continue
        expected = _normalize_whitespace(disposition.english or "")
        if expected not in normalized_output:
            missing.append(disposition.region_id)
    if missing:
        return AuditCheck(
            name="extractable_english",
            status=AuditStatus.FAIL,
            blocking=True,
            message="translated English is not extractable for regions: "
            + ", ".join(sorted(missing)),
        )
    return AuditCheck(
        name="extractable_english",
        status=AuditStatus.PASS,
        blocking=True,
        message="all translated English is extractable",
    )


def audit_japanese_residue(output_pdf: str | Path) -> AuditCheck:
    try:
        extracted = _extract_text(output_pdf)
    except Exception as error:  # noqa: BLE001 -- extraction failures are audit results
        return AuditCheck(
            name="japanese_residue",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"cannot inspect output text for Japanese Unicode: {error}",
        )
    matches = sorted(set(_JAPANESE_PATTERN.findall(extracted)))
    if matches:
        preview = "".join(matches[:20])
        return AuditCheck(
            name="japanese_residue",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"extractable Japanese Unicode remains: {preview!r}",
        )
    return AuditCheck(
        name="japanese_residue",
        status=AuditStatus.PASS,
        blocking=True,
        message="no extractable Japanese Unicode ranges remain",
    )


def audit_raster_japanese_residue(
    normalized_ocr_json: str | Path | None = None,
    *,
    expected_document_id: str | None = None,
    expected_page_index: int | None = None,
    expected_width_px: int | None = None,
    expected_height_px: int | None = None,
    reviewed_false_positive_regions: Sequence[SourcePolygon] = (),
) -> AuditCheck:
    if normalized_ocr_json is None:
        return AuditCheck(
            name="raster_japanese_residue",
            status=AuditStatus.NOT_RUN,
            blocking=True,
            message="normalized OCR of the rendered final PDF was not supplied",
        )
    try:
        page = read_ocr_page(Path(normalized_ocr_json))
    except Exception as error:  # noqa: BLE001 -- invalid evidence is an audit result
        return AuditCheck(
            name="raster_japanese_residue",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"cannot inspect normalized post-clean OCR: {error}",
        )
    japanese_regions = [
        region for region in page.regions if _JAPANESE_PATTERN.search(region.text)
    ]
    unreviewed_regions = [
        region
        for region in japanese_regions
        if not _overlaps_reviewed_false_positive(
            region.polygon,
            reviewed_false_positive_regions,
        )
    ]
    matches = sorted(
        {
            character
            for region in unreviewed_regions
            for character in _JAPANESE_PATTERN.findall(region.text)
        }
    )
    identity_errors: list[str] = []
    if expected_document_id is not None and page.document_id != expected_document_id:
        identity_errors.append("document_id")
    if expected_page_index is not None and page.page_index != expected_page_index:
        identity_errors.append("page_index")
    if expected_width_px is not None and page.width_px != expected_width_px:
        identity_errors.append("width_px")
    if expected_height_px is not None and page.height_px != expected_height_px:
        identity_errors.append("height_px")
    if identity_errors:
        return AuditCheck(
            name="raster_japanese_residue",
            status=AuditStatus.FAIL,
            blocking=True,
            message=(
                "normalized post-clean OCR identity mismatch: "
                + ", ".join(identity_errors)
            ),
        )
    if matches:
        preview = "".join(matches[:20])
        return AuditCheck(
            name="raster_japanese_residue",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"raster OCR found Japanese residue: {preview!r}",
        )
    ignored_count = len(japanese_regions) - len(unreviewed_regions)
    message = "raster OCR found no Japanese Unicode ranges"
    if ignored_count:
        message += (
            f"; ignored {ignored_count} detection(s) confined to reviewed "
            "false-positive source regions"
        )
    return AuditCheck(
        name="raster_japanese_residue",
        status=AuditStatus.PASS,
        blocking=True,
        message=message,
    )


def audit_region_dispositions(
    dispositions: Sequence[RegionDisposition],
    source_regions: Sequence[SourcePolygon] | None,
) -> AuditCheck:
    disposition_keys = [
        (disposition.page_index, disposition.region_id) for disposition in dispositions
    ]
    duplicate_keys = sorted(
        key for key in set(disposition_keys) if disposition_keys.count(key) > 1
    )
    if duplicate_keys:
        return AuditCheck(
            name="region_dispositions",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"source regions have multiple dispositions: {duplicate_keys}",
        )
    if source_regions is None:
        return AuditCheck(
            name="region_dispositions",
            status=AuditStatus.NOT_RUN,
            blocking=True,
            message=(
                "source region inventory was not supplied; disposition completeness "
                "cannot be established"
            ),
        )
    source_keys = [(region.page_index, region.region_id) for region in source_regions]
    duplicate_sources = sorted(
        key for key in set(source_keys) if source_keys.count(key) > 1
    )
    if duplicate_sources:
        return AuditCheck(
            name="region_dispositions",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"source region inventory contains duplicates: {duplicate_sources}",
        )
    missing = sorted(set(source_keys) - set(disposition_keys))
    unexpected = sorted(set(disposition_keys) - set(source_keys))
    if missing or unexpected:
        return AuditCheck(
            name="region_dispositions",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"disposition mismatch; missing={missing}, unexpected={unexpected}",
        )
    return AuditCheck(
        name="region_dispositions",
        status=AuditStatus.PASS,
        blocking=True,
        message=f"exactly one disposition exists for each of {len(source_keys)} regions",
    )


def audit_text_contrast(
    placements: Sequence[ResolvedTextPlacement],
    minimum_ratio: float = 4.5,
) -> AuditCheck:
    if minimum_ratio <= 1:
        raise ValueError("minimum text contrast ratio must be above 1")
    minimum_ratio = max(4.5, minimum_ratio)
    failing = sorted(
        (
            placement.region_id,
            round(_contrast_ratio(placement.text_rgb, placement.background_rgb), 2),
        )
        for placement in placements
        if _contrast_ratio(placement.text_rgb, placement.background_rgb) < minimum_ratio
    )
    if failing:
        return AuditCheck(
            name="text_contrast",
            status=AuditStatus.FAIL,
            blocking=True,
            message=(
                f"resolved text/background contrast below {minimum_ratio:g}: {failing}"
            ),
        )
    return AuditCheck(
        name="text_contrast",
        status=AuditStatus.PASS,
        blocking=True,
        message=(f"all {len(placements)} placements meet {minimum_ratio:g}:1 contrast"),
    )


def _contrast_ratio(first: tuple[int, int, int], second: tuple[int, int, int]) -> float:
    def luminance(color: tuple[int, int, int]) -> float:
        channels = [
            channel / 255 / 12.92
            if channel / 255 <= 0.04045
            else ((channel / 255 + 0.055) / 1.055) ** 2.4
            for channel in color
        ]
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]

    lighter, darker = sorted((luminance(first), luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def audit_minimum_font_size(
    placements: Sequence[ResolvedTextPlacement], minimum_font_size_pt: float = 6.0
) -> AuditCheck:
    if minimum_font_size_pt < 6.0:
        raise ValueError("minimum font-size audit cannot be configured below 6 pt")
    undersized = sorted(
        (placement.region_id, placement.font_size_pt)
        for placement in placements
        if placement.font_size_pt < minimum_font_size_pt
    )
    if undersized:
        return AuditCheck(
            name="minimum_resolved_font_size",
            status=AuditStatus.FAIL,
            blocking=True,
            message=(
                f"resolved placements below {minimum_font_size_pt:g} pt: {undersized}"
            ),
        )
    return AuditCheck(
        name="minimum_resolved_font_size",
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"all {len(placements)} resolved placements are at least "
            f"{minimum_font_size_pt:g} pt"
        ),
    )


def audit_protected_overlap(
    placements: Sequence[ResolvedTextPlacement],
    protected_regions: Sequence[SourcePolygon] | None,
) -> AuditCheck:
    if protected_regions is None:
        return AuditCheck(
            name="protected_region_overlap",
            status=AuditStatus.NOT_RUN,
            blocking=True,
            message="protected OCR polygons are required for overlap auditing",
        )
    overlaps = [
        (placement.region_id, protected.region_id)
        for placement in placements
        for protected in protected_regions
        if _box_polygon_overlap_area(
            placement.replacement_box,
            tuple((point.x, point.y) for point in protected.polygon.points),
        )
        > 1e-12
    ]
    marker_count = 0
    for placement in placements:
        marker = placement.protected_marker
        if marker is None:
            continue
        marker_count += 1
        if _box_box_overlap_area(placement.replacement_box, marker.box) > 1e-12:
            overlaps.append(
                (placement.region_id, f"{placement.region_id}#protected-marker")
            )
    overlaps.sort()
    if overlaps:
        return AuditCheck(
            name="protected_region_overlap",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"replacement boxes overlap protected OCR polygons: {overlaps}",
        )
    return AuditCheck(
        name="protected_region_overlap",
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"zero overlaps across {len(placements)} replacement boxes, "
            f"{len(protected_regions)} protected OCR polygons, and "
            f"{marker_count} exact marker boxes"
        ),
    )


def audit_visual_integrity(
    source_image: str | Path | None = None,
    output_pdf: str | Path | None = None,
    cleanup_regions: Iterable[CleanupRegion | SourcePolygon | object] | None = None,
    replacement_boxes: Sequence[NormalizedBox] | None = None,
    *,
    source_reference_pdf: str | Path | None = None,
) -> AuditCheck:
    if (
        source_image is None
        or output_pdf is None
        or cleanup_regions is None
        or replacement_boxes is None
    ):
        return AuditCheck(
            name="visual_integrity_outside_masks",
            status=AuditStatus.NOT_RUN,
            blocking=True,
            message=(
                "source image, final PDF, cleanup masks, and replacement boxes are "
                "required for a decoded-pixel visual-integrity comparison"
            ),
        )
    regions = tuple(_coerce_cleanup_region(region) for region in cleanup_regions)
    boxes = tuple(replacement_boxes)
    try:
        with Image.open(source_image) as source_opened:
            source_opened.load()
            canonical_size = source_opened.size
        source = (
            _rasterize_image_reference(
                Path(source_image),
                Path(output_pdf),
                canonical_size,
            )
            if source_reference_pdf is None
            else _rasterize_single_page_pdf_unchecked(
                Path(source_reference_pdf),
                canonical_size,
            )
        )
        _assert_canonical_raster_size("source reference", source.size, canonical_size)
        output = _rasterize_single_page_pdf_unchecked(Path(output_pdf), canonical_size)
        _assert_canonical_raster_size("final PDF", output.size, canonical_size)
        if source.size != output.size:
            raise ValueError(
                "source-image reference and output PDF raster geometry differs: "
                f"{source.size} != {output.size}"
            )
    except Exception as error:  # noqa: BLE001 -- image/PDF failures are audit results
        return AuditCheck(
            name="visual_integrity_outside_masks",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"cannot compare source image and final PDF raster: {error}",
        )

    approved_union = Image.new("L", source.size, 0)
    for region in regions:
        approved_union = ImageChops.lighter(
            approved_union, _cleanup_mask(source.size, region)
        )
    for box in boxes:
        approved_union = ImageChops.lighter(
            approved_union, _replacement_box_mask(source.size, box)
        )
    difference = ImageChops.difference(source, output)
    outside_mask = ImageChops.invert(approved_union)
    outside_difference = Image.composite(
        difference,
        Image.new(difference.mode, difference.size, 0),
        outside_mask,
    )
    changed_bounds = outside_difference.getbbox()
    tolerated_raster_fringe = False
    if changed_bounds is not None:
        # PDFium can antialias a geometrically clipped vector edge into the
        # immediately adjacent raster pixel. Only that fixed one-pixel fringe
        # is tolerated; geometry and protected-overlap audits remain exact.
        raster_fringe_union = max_filter_l_mask(approved_union, 3)
        beyond_fringe = Image.composite(
            difference,
            Image.new(difference.mode, difference.size, 0),
            ImageChops.invert(raster_fringe_union),
        )
        changed_bounds = beyond_fringe.getbbox()
        tolerated_raster_fringe = changed_bounds is None
    if changed_bounds is not None:
        return AuditCheck(
            name="visual_integrity_outside_masks",
            status=AuditStatus.FAIL,
            blocking=True,
            message=(
                f"final PDF raster changed outside approved masks at {changed_bounds}"
            ),
        )
    fringe_message = (
        " (including only the fixed one-pixel PDF rasterization fringe)"
        if tolerated_raster_fringe
        else ""
    )
    return AuditCheck(
        name="visual_integrity_outside_masks",
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            "final PDF raster is identical outside "
            f"{len(regions)} cleanup masks and {len(boxes)} replacement boxes"
            f"{fringe_message}"
        ),
    )


def _coerce_cleanup_region(
    region: CleanupRegion | SourcePolygon | object,
) -> CleanupRegion:
    if isinstance(region, CleanupRegion):
        return region
    return CleanupRegion.from_source(coerce_source_polygon(region))


def _replacement_box_mask(size: tuple[int, int], box: NormalizedBox) -> Image.Image:
    mask = Image.new("L", size, 0)
    left, top, right, bottom = normalized_box_pixel_bounds(size, box)
    ImageDraw.Draw(mask).rectangle(
        (left, top, right - 1, bottom - 1),
        fill=255,
    )
    return mask


def _box_box_overlap_area(first: NormalizedBox, second: NormalizedBox) -> float:
    width = min(first.right, second.right) - max(first.left, second.left)
    height = min(first.bottom, second.bottom) - max(first.top, second.top)
    if width <= 0 or height <= 0:
        return 0.0
    return width * height



def _overlaps_reviewed_false_positive(
    polygon: object,
    reviewed_regions: Sequence[SourcePolygon],
) -> bool:
    bounds = NormalizedPolygon.from_value(polygon).bounds
    candidate = NormalizedBox(
        left=bounds[0],
        top=bounds[1],
        right=bounds[2],
        bottom=bounds[3],
    )
    candidate_area = (candidate.right - candidate.left) * (
        candidate.bottom - candidate.top
    )
    return any(
        _box_polygon_overlap_area(
            candidate,
            tuple((point.x, point.y) for point in reviewed.polygon.points),
        )
        / candidate_area
        >= 0.8
        for reviewed in reviewed_regions
    )


def _box_polygon_overlap_area(
    box: NormalizedBox, polygon: tuple[tuple[float, float], ...]
) -> float:
    clipped = list(polygon)
    boundaries = (
        ("left", box.left),
        ("right", box.right),
        ("top", box.top),
        ("bottom", box.bottom),
    )
    for boundary, value in boundaries:
        clipped = _clip_polygon(clipped, boundary, value)
        if len(clipped) < 3:
            return 0.0
    return (
        abs(
            sum(
                first[0] * second[1] - second[0] * first[1]
                for first, second in zip(
                    clipped, (*clipped[1:], clipped[0]), strict=True
                )
            )
        )
        / 2
    )


def _clip_polygon(
    polygon: list[tuple[float, float]], boundary: str, value: float
) -> list[tuple[float, float]]:
    if not polygon:
        return []

    def inside(point: tuple[float, float]) -> bool:
        if boundary == "left":
            return point[0] >= value
        if boundary == "right":
            return point[0] <= value
        if boundary == "top":
            return point[1] >= value
        return point[1] <= value

    def intersection(
        first: tuple[float, float], second: tuple[float, float]
    ) -> tuple[float, float]:
        if boundary in {"left", "right"}:
            ratio = (value - first[0]) / (second[0] - first[0])
            return value, first[1] + ratio * (second[1] - first[1])
        ratio = (value - first[1]) / (second[1] - first[1])
        return first[0] + ratio * (second[0] - first[0]), value

    result: list[tuple[float, float]] = []
    previous = polygon[-1]
    previous_inside = inside(previous)
    for current in polygon:
        current_inside = inside(current)
        if current_inside:
            if not previous_inside:
                result.append(intersection(previous, current))
            result.append(current)
        elif previous_inside:
            result.append(intersection(previous, current))
        previous = current
        previous_inside = current_inside
    return result


# PDFium resolves a fractional render scale to whole canvas pixels, so a
# faithful raster may land one pixel away from the canonical source on each
# axis. Anything larger is a real geometry change, not rounding.
_CANONICAL_RASTER_TOLERANCE_PX = 1


def _assert_canonical_raster_size(
    label: str,
    raster_size: tuple[int, int],
    canonical_size: tuple[int, int],
) -> None:
    width, height = raster_size
    canonical_width, canonical_height = canonical_size
    if (
        abs(width - canonical_width) > _CANONICAL_RASTER_TOLERANCE_PX
        or abs(height - canonical_height) > _CANONICAL_RASTER_TOLERANCE_PX
    ):
        raise ValueError(
            f"{label} raster geometry differs from canonical source by more than "
            f"{_CANONICAL_RASTER_TOLERANCE_PX} px per axis: "
            f"{width}x{height} != {canonical_width}x{canonical_height}"
        )


def _rasterize_image_reference(
    source_image: Path,
    output_pdf: Path,
    expected_size: tuple[int, int],
) -> Image.Image:
    output_document = PdfReader(output_pdf)
    if len(output_document.pages) != 1:
        raise ValueError(
            f"expected one output page, found {len(output_document.pages)}"
        )
    page = output_document.pages[0]
    page_width = float(page.mediabox.width)
    page_height = float(page.mediabox.height)
    with tempfile.TemporaryDirectory(prefix="origami-pdf-audit-") as directory:
        reference_pdf = Path(directory) / "source-image-reference.pdf"
        document = canvas.Canvas(
            str(reference_pdf),
            pagesize=(page_width, page_height),
            invariant=1,
        )
        document.drawImage(
            ImageReader(str(source_image)),
            0,
            0,
            width=page_width,
            height=page_height,
            preserveAspectRatio=False,
            mask="auto",
        )
        document.showPage()
        document.save()
        return _rasterize_single_page_pdf_unchecked(
            reference_pdf,
            expected_size,
        )


def _rasterize_single_page_pdf_unchecked(
    output_pdf: Path, expected_size: tuple[int, int]
) -> Image.Image:
    document = pdfium.PdfDocument(output_pdf)
    try:
        if len(document) != 1:
            raise ValueError(f"expected one output page, found {len(document)}")
        page = document[0]
        try:
            width_px, height_px = expected_size
            scale = min(
                width_px / float(page.get_width()),
                height_px / float(page.get_height()),
            )
            bitmap = cast(Any, page).render(scale=scale, rotation=0)
            try:
                return bitmap.to_pil().convert("RGB").copy()
            finally:
                bitmap.close()
        finally:
            page.close()
    finally:
        document.close()


def _overall_status(checks: Sequence[AuditCheck]) -> AuditStatus:
    if any(check.blocking and check.status is AuditStatus.FAIL for check in checks):
        return AuditStatus.FAIL
    if any(check.blocking and check.status is not AuditStatus.PASS for check in checks):
        return AuditStatus.BLOCKED
    return AuditStatus.PASS


def _extract_text(path: str | Path) -> str:
    reader = PdfReader(Path(path), strict=True)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _normalize_whitespace(value: str) -> str:
    return " ".join(value.split())


def _page_boxes(page: object) -> dict[str, tuple[float, float, float, float]]:
    boxes: dict[str, tuple[float, float, float, float]] = {}
    for name in ("mediabox", "cropbox"):
        box = getattr(page, name)
        boxes[name] = (
            float(box.left),
            float(box.bottom),
            float(box.right),
            float(box.top),
        )
    return boxes
