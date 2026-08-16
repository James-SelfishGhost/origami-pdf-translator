"""PDF preflight, page selection, and canonical raster production."""

from __future__ import annotations

import hashlib
import io
import math
import re
from pathlib import Path
from typing import Any, Literal, cast

import pypdfium2 as pdfium
from PIL import Image, ImageChops
from pydantic import Field, ValidationError
from pypdf import PdfReader

from .manifest import PageArtifact, PageBox, StrictModel, atomic_write_bytes

_PAGE_TERM = re.compile(r"([0-9]+)(?:-([0-9]+))?")

MAX_SOURCE_BYTES = 1024**3
MAX_PAGE_COUNT = 1_000
MAX_DPI = 600
MAX_PAGE_PIXELS = 100_000_000
MAX_TOTAL_PIXELS = 2_000_000_000


class PDFError(RuntimeError):
    """Raised when a PDF cannot be safely inspected or rendered."""


class PageProfile(StrictModel):
    page_index: int = Field(ge=0)
    text_character_count: int = Field(ge=0)
    image_count: int = Field(ge=0)
    has_usable_text: bool
    content_type: Literal["empty", "image-only", "text-only", "mixed"]


class PDFPreflight(StrictModel):
    page_count: int = Field(ge=1)
    pages: list[PageBox]
    profiles: list[PageProfile]


def parse_page_selection(specification: str | None, page_count: int) -> list[int]:
    """Parse a 1-based CLI selection into unique zero-based page indexes."""

    if page_count < 1:
        raise ValueError("page_count must be at least 1")
    if specification is None:
        return list(range(page_count))
    if not specification.strip():
        raise ValueError("page selection may not be empty")

    selected: set[int] = set()
    for raw_term in specification.split(","):
        term = raw_term.strip()
        match = _PAGE_TERM.fullmatch(term)
        if match is None:
            raise ValueError(f"malformed page selection term: {raw_term!r}")
        first = int(match.group(1))
        last = int(match.group(2) or first)
        if first < 1 or last < 1:
            raise ValueError("page numbers are 1-based and must be positive")
        if first > last:
            raise ValueError(f"page range is reversed: {term}")
        if last > page_count:
            raise ValueError(
                f"page {last} is out of range for a {page_count}-page document"
            )
        for page_number in range(first, last + 1):
            page_index = page_number - 1
            if page_index in selected:
                raise ValueError(f"page {page_number} is selected more than once")
            selected.add(page_index)
    return sorted(selected)


def _reader(path: Path) -> PdfReader:
    try:
        source_size = path.stat().st_size
    except OSError as error:
        raise PDFError(f"could not inspect PDF source: {path}") from error
    if source_size > MAX_SOURCE_BYTES:
        raise PDFError(
            f"PDF source size {source_size} bytes exceeds limit {MAX_SOURCE_BYTES}"
        )
    try:
        reader = PdfReader(path, strict=False)
    except Exception as error:
        raise PDFError(f"could not open PDF: {path}") from error
    if reader.is_encrypted:
        raise PDFError("encrypted PDFs are not supported")
    page_count = len(reader.pages)
    if page_count < 1:
        raise PDFError("PDF contains no pages")
    if page_count > MAX_PAGE_COUNT:
        raise PDFError(f"PDF page count {page_count} exceeds limit {MAX_PAGE_COUNT}")
    return reader


def _rectangle_coordinates(rectangle: Any) -> tuple[float, float, float, float]:
    return (
        float(rectangle[0]),
        float(rectangle[1]),
        float(rectangle[2]),
        float(rectangle[3]),
    )


def _page_box(page: object, page_index: int) -> PageBox:
    try:
        rotation = int(page.rotation or 0) % 360  # type: ignore[attr-defined]
        if rotation not in (0, 90, 180, 270):
            raise ValueError(f"unsupported rotation {rotation}")
        media_box = _rectangle_coordinates(page.mediabox)  # type: ignore[attr-defined]
        crop_box = _rectangle_coordinates(page.cropbox)  # type: ignore[attr-defined]
        user_unit = float(page.user_unit)  # type: ignore[attr-defined]
        width_pt = (crop_box[2] - crop_box[0]) * user_unit
        height_pt = (crop_box[3] - crop_box[1]) * user_unit
        return PageBox(
            page_index=page_index,
            media_box=media_box,
            crop_box=crop_box,
            user_unit=user_unit,
            width_pt=width_pt,
            height_pt=height_pt,
            rotation=rotation,
        )
    except (
        AttributeError,
        IndexError,
        TypeError,
        ValueError,
        ValidationError,
    ) as error:
        raise PDFError(
            f"page {page_index + 1} has invalid geometry: {error}"
        ) from error


def preflight_pdf(path: Path) -> PDFPreflight:
    """Read stable page geometry and a lightweight text/image profile."""

    reader = _reader(Path(path))
    boxes: list[PageBox] = []
    profiles: list[PageProfile] = []
    for page_index, page in enumerate(reader.pages):
        box = _page_box(page, page_index)
        try:
            text = page.extract_text() or ""
            image_count = len(page.images)
        except Exception as error:
            raise PDFError(f"could not inspect page {page_index + 1}") from error
        boxes.append(box)
        stripped_text = text.strip()
        has_usable_text = bool(stripped_text)
        if image_count and has_usable_text:
            content_type = "mixed"
        elif image_count:
            content_type = "image-only"
        elif has_usable_text:
            content_type = "text-only"
        else:
            content_type = "empty"
        profiles.append(
            PageProfile(
                page_index=page_index,
                text_character_count=len(stripped_text),
                image_count=image_count,
                has_usable_text=has_usable_text,
                content_type=content_type,
            )
        )
    return PDFPreflight(page_count=len(boxes), pages=boxes, profiles=profiles)


def _oriented_physical_size(page_box: PageBox) -> tuple[float, float]:
    if page_box.rotation in (90, 270):
        return page_box.height_pt, page_box.width_pt
    return page_box.width_pt, page_box.height_pt


def _raster_dimensions(page_box: PageBox, dpi: int) -> tuple[int, int]:
    width_pt, height_pt = _oriented_physical_size(page_box)
    return math.ceil(width_pt * dpi / 72.0), math.ceil(height_pt * dpi / 72.0)


def _validate_raster_limits(
    page_boxes: list[PageBox], dpi: int
) -> list[tuple[int, int]]:
    dimensions: list[tuple[int, int]] = []
    total_pixels = 0
    for page_box in page_boxes:
        width_px, height_px = _raster_dimensions(page_box, dpi)
        page_pixels = width_px * height_px
        if page_pixels > MAX_PAGE_PIXELS:
            raise PDFError(
                f"page {page_box.page_index + 1} raster size {page_pixels} pixels "
                f"exceeds limit {MAX_PAGE_PIXELS}"
            )
        total_pixels += page_pixels
        if total_pixels > MAX_TOTAL_PIXELS:
            raise PDFError(
                f"selected raster size {total_pixels} pixels exceeds limit "
                f"{MAX_TOTAL_PIXELS}"
            )
        dimensions.append((width_px, height_px))
    return dimensions


def _validate_pdfium_geometry(
    pdfium_page: pdfium.PdfPage, page_box: PageBox
) -> tuple[float, float]:
    try:
        actual_width, actual_height = pdfium_page.get_size()
    except Exception as error:
        raise PDFError(
            f"PDFium could not inspect page {page_box.page_index + 1} geometry"
        ) from error
    physical_width, physical_height = _oriented_physical_size(page_box)
    expected_width = physical_width / page_box.user_unit
    expected_height = physical_height / page_box.user_unit
    if not (
        math.isfinite(actual_width)
        and math.isfinite(actual_height)
        and math.isclose(actual_width, expected_width, rel_tol=1e-6, abs_tol=1e-4)
        and math.isclose(actual_height, expected_height, rel_tol=1e-6, abs_tol=1e-4)
    ):
        raise PDFError(
            f"PDF backends disagree on page {page_box.page_index + 1} dimensions: "
            f"PDFium reports {actual_width:g} x {actual_height:g}, expected "
            f"{expected_width:g} x {expected_height:g}"
        )
    return actual_width, actual_height


def _render_at_scale(page: pdfium.PdfPage, scale: float) -> Image.Image:
    try:
        # pypdfium2 documents float scale factors but its untyped default is inferred as int.
        bitmap = cast(Any, page).render(scale=scale, rotation=0)
        try:
            return bitmap.to_pil().convert("RGB").copy()
        finally:
            bitmap.close()
    except Exception as error:
        raise PDFError("PDFium could not render the page") from error


def _render_reference(page: pdfium.PdfPage, dpi: int, user_unit: float) -> Image.Image:
    return _render_at_scale(page, dpi * user_unit / 72.0)


def _raw_image_dimensions(
    page: Any, image_id: str | list[str]
) -> tuple[int, int] | None:
    path = [image_id] if isinstance(image_id, str) else image_id
    if not path or any(name.startswith("~") for name in path):
        return None
    current = page
    for name in path:
        resources = current["/Resources"].get_object()
        xobjects = resources["/XObject"].get_object()
        current = xobjects[name].get_object()
    if current.get("/Subtype") != "/Image":
        return None
    width = int(current["/Width"])
    height = int(current["/Height"])
    if width < 1 or height < 1:
        return None
    return width, height


def _single_image(page: Any) -> object | None:
    images = page.images
    image_ids = images.keys()
    if len(image_ids) != 1:
        return None
    image_id = image_ids[0]
    dimensions = _raw_image_dimensions(page, image_id)
    if dimensions is None or dimensions[0] * dimensions[1] > MAX_PAGE_PIXELS:
        return None
    return images[image_id]


def _on_white(image: Image.Image) -> Image.Image:
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        return Image.alpha_composite(white, rgba).convert("RGB")
    return image.convert("RGB")


def _verified_image_bytes(
    page: object, pdfium_page: pdfium.PdfPage, page_box: PageBox
) -> tuple[bytes, str, int, int] | None:
    """Return source bytes only when native pixels satisfy the physical page."""

    try:
        image_file = _single_image(page)
        if image_file is None:
            return None
        data = image_file.data  # type: ignore[attr-defined]
        with Image.open(io.BytesIO(data)) as candidate:
            extension = {
                "JPEG": ".jpg",
                "PNG": ".png",
                "TIFF": ".tiff",
                "JPEG2000": ".jp2",
            }.get(candidate.format or "")
            if (
                extension is None
                or candidate.width * candidate.height > MAX_PAGE_PIXELS
            ):
                return None
            page_width, page_height = _validate_pdfium_geometry(pdfium_page, page_box)
            physical_width, physical_height = _oriented_physical_size(page_box)
            candidate.load()
            candidate_rgb = _on_white(candidate)
            try:
                scales = (
                    candidate.width / page_width,
                    candidate.height / page_height,
                )
                for scale in dict.fromkeys(scales):
                    physical_size = (
                        math.ceil(physical_width * scale / page_box.user_unit),
                        math.ceil(physical_height * scale / page_box.user_unit),
                    )
                    if physical_size != candidate.size:
                        continue
                    reference = _render_at_scale(pdfium_page, scale)
                    try:
                        if reference.size != candidate.size:
                            continue
                        difference = ImageChops.difference(candidate_rgb, reference)
                        if difference.getbbox() is None:
                            return data, extension, candidate.width, candidate.height
                    finally:
                        reference.close()
            finally:
                candidate_rgb.close()
        return None
    except Exception:  # noqa: BLE001 -- any extraction failure safely falls back to PDFium
        return None


def _png_bytes(image: Image.Image) -> bytes:
    encoded = io.BytesIO()
    image.save(encoded, format="PNG", optimize=False, compress_level=9)
    return encoded.getvalue()


def render_pdf_pages(
    path: Path,
    run_dir: Path,
    page_indexes: list[int],
    dpi: int,
) -> list[PageArtifact]:
    """Render selected pages, using direct extraction only after pixel verification."""

    if dpi < 1:
        raise ValueError("dpi must be positive")
    if dpi > MAX_DPI:
        raise ValueError(f"dpi {dpi} exceeds limit {MAX_DPI}")
    if page_indexes != sorted(set(page_indexes)):
        raise ValueError("page indexes must be unique and in document order")

    source_path = Path(path)
    reader = _reader(source_path)
    for page_index in page_indexes:
        if page_index < 0 or page_index >= len(reader.pages):
            raise ValueError(f"page index {page_index} is out of range")
    page_boxes = [_page_box(reader.pages[index], index) for index in page_indexes]
    expected_dimensions = _validate_raster_limits(page_boxes, dpi)
    remaining_expected_pixels = sum(
        width * height for width, height in expected_dimensions
    )

    try:
        document = pdfium.PdfDocument(str(source_path))
    except Exception as error:
        raise PDFError(f"PDFium could not open PDF: {source_path}") from error
    artifacts: list[PageArtifact] = []
    actual_total_pixels = 0
    try:
        if len(document) != len(reader.pages):
            raise PDFError("PDF backends disagree on page count")
        for page_index, page_box, expected_size in zip(
            page_indexes, page_boxes, expected_dimensions, strict=True
        ):
            expected_pixels = expected_size[0] * expected_size[1]
            remaining_expected_pixels -= expected_pixels
            pdfium_page = document[page_index]
            try:
                _validate_pdfium_geometry(pdfium_page, page_box)
                extracted = _verified_image_bytes(
                    reader.pages[page_index], pdfium_page, page_box
                )
                if extracted is not None:
                    native_pixels = extracted[2] * extracted[3]
                    if (
                        actual_total_pixels + native_pixels + remaining_expected_pixels
                        > MAX_TOTAL_PIXELS
                    ):
                        extracted = None
                if extracted is None:
                    reference = _render_reference(pdfium_page, dpi, page_box.user_unit)
                    try:
                        width_delta = abs(reference.width - expected_size[0])
                        height_delta = abs(reference.height - expected_size[1])
                        if width_delta > 1 or height_delta > 1:
                            raise PDFError(
                                f"page {page_index + 1} rendered at "
                                f"{reference.width} x {reference.height} pixels; "
                                f"expected within one pixel of "
                                f"{expected_size[0]} x {expected_size[1]}"
                            )
                        rendered_pixels = reference.width * reference.height
                        if rendered_pixels > MAX_PAGE_PIXELS:
                            raise PDFError(
                                f"page {page_index + 1} rendered size "
                                f"{rendered_pixels} pixels exceeds limit "
                                f"{MAX_PAGE_PIXELS}"
                            )
                        if (
                            actual_total_pixels
                            + rendered_pixels
                            + remaining_expected_pixels
                            > MAX_TOTAL_PIXELS
                        ):
                            raise PDFError(
                                "render selection exceeds decoded pixel limit "
                                f"{MAX_TOTAL_PIXELS}"
                            )
                        data = _png_bytes(reference)
                        width_px, height_px = reference.size
                    finally:
                        reference.close()
                    extension = ".png"
                    image_name = f"source-{dpi}dpi{extension}"
                else:
                    data, extension, width_px, height_px = extracted
                    image_name = f"source-native{extension}"
            finally:
                pdfium_page.close()

            actual_total_pixels += width_px * height_px
            page_directory = Path(run_dir) / "pages" / f"p{page_index + 1:04d}"
            destination = page_directory / image_name
            atomic_write_bytes(destination, data)
            artifacts.append(
                PageArtifact(
                    page_index=page_index,
                    width_px=width_px,
                    height_px=height_px,
                    source_image=destination.relative_to(run_dir).as_posix(),
                    sha256=hashlib.sha256(data).hexdigest(),
                )
            )
    finally:
        document.close()
    return artifacts
