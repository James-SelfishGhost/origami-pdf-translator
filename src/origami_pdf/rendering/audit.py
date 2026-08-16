from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

import pypdfium2 as pdfium
from PIL import Image, ImageChops
from pydantic import Field
from pypdf import PdfReader

from origami_pdf.ocr import read_ocr_page

from .cleanup import _polygon_mask
from .models import (
    RegionDisposition,
    RenderingModel,
    SourcePolygon,
    coerce_source_polygon,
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
    "\u30a0-\u30ff"  # Katakana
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
    *,
    source_regions: Iterable[SourcePolygon | object] | None = None,
    source_image: str | Path | None = None,
    approved_regions: Iterable[SourcePolygon | object] | None = None,
    raster_ocr_json: str | Path | None = None,
    raster_document_id: str | None = None,
    raster_page_index: int | None = None,
    raster_width_px: int | None = None,
    raster_height_px: int | None = None,
    box_tolerance_pt: float = 0.01,
) -> AuditReport:
    dispositions = tuple(changed_regions)
    expected_regions = (
        None
        if source_regions is None
        else tuple(coerce_source_polygon(region) for region in source_regions)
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
        ),
        audit_region_dispositions(dispositions, expected_regions),
        audit_visual_integrity(source_image, output_pdf, approved_regions),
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
    matches = sorted(
        {
            character
            for region in page.regions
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
    return AuditCheck(
        name="raster_japanese_residue",
        status=AuditStatus.PASS,
        blocking=True,
        message="raster OCR found no Japanese Unicode ranges",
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


def audit_visual_integrity(
    source_image: str | Path | None = None,
    output_pdf: str | Path | None = None,
    approved_regions: Iterable[SourcePolygon | object] | None = None,
) -> AuditCheck:
    if source_image is None or output_pdf is None or approved_regions is None:
        return AuditCheck(
            name="visual_integrity_outside_masks",
            status=AuditStatus.NOT_RUN,
            blocking=True,
            message=(
                "source image, final PDF, and approved masks are required for "
                "a decoded-pixel visual-integrity comparison"
            ),
        )
    regions = tuple(coerce_source_polygon(region) for region in approved_regions)
    try:
        with Image.open(source_image) as source_opened:
            source_opened.load()
            source = source_opened.convert("RGB")
        output = _rasterize_single_page_pdf(Path(output_pdf), source.size)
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
            approved_union, _polygon_mask(source.size, region)
        )
    difference = ImageChops.difference(source, output)
    outside_mask = ImageChops.invert(approved_union)
    outside_difference = Image.composite(
        difference,
        Image.new(difference.mode, difference.size, 0),
        outside_mask,
    )
    changed_bounds = outside_difference.getbbox()
    if changed_bounds is not None:
        return AuditCheck(
            name="visual_integrity_outside_masks",
            status=AuditStatus.FAIL,
            blocking=True,
            message=(
                f"final PDF raster changed outside approved masks at {changed_bounds}"
            ),
        )
    return AuditCheck(
        name="visual_integrity_outside_masks",
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"final PDF raster is identical outside {len(regions)} approved masks"
        ),
    )


def _rasterize_single_page_pdf(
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
                raster = bitmap.to_pil().convert("RGB").copy()
            finally:
                bitmap.close()
        finally:
            page.close()
    finally:
        document.close()
    if raster.size != (width_px, height_px):
        raise ValueError(
            "final PDF raster geometry differs from canonical source: "
            f"{raster.size} != {(width_px, height_px)}"
        )
    return raster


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
