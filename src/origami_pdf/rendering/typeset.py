from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, cast

from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from .models import NormalizedPoint, TextPlacement, coerce_text_placement


class TypesettingError(ValueError):
    pass


class FontUnavailableError(TypesettingError):
    pass


class TextFitError(TypesettingError):
    pass


class PlacementGeometryError(TypesettingError):
    pass


class PlacementOverlapError(TypesettingError):
    pass


@dataclass(frozen=True, slots=True)
class TypesetConfig:
    font_candidates: tuple[Path, ...] = ()
    use_discovered_fonts: bool = True
    minimum_font_size_pt: float = 6.0
    maximum_font_size_pt: float = 72.0
    font_size_step_pt: float = 0.25
    leading_ratio: float = 1.2
    padding_pt: float = 1.5
    image_aspect_tolerance: float = 0.01

    def __post_init__(self) -> None:
        if self.minimum_font_size_pt <= 0:
            raise ValueError("minimum_font_size_pt must be positive")
        if self.maximum_font_size_pt < self.minimum_font_size_pt:
            raise ValueError("maximum_font_size_pt must not be below the minimum")
        if self.font_size_step_pt <= 0:
            raise ValueError("font_size_step_pt must be positive")
        if self.leading_ratio < 1:
            raise ValueError("leading_ratio must be at least 1")
        if self.padding_pt < 0:
            raise ValueError("padding_pt must be non-negative")
        if self.image_aspect_tolerance < 0:
            raise ValueError("image_aspect_tolerance must be non-negative")


def typeset_page(
    cleaned_image: str | Path,
    placements: Iterable[TextPlacement | Any],
    output_pdf: str | Path,
    page_width_pt: float,
    page_height_pt: float,
    *,
    config: TypesetConfig | None = None,
) -> Path:
    if page_width_pt <= 0 or page_height_pt <= 0:
        raise PlacementGeometryError("page dimensions must be positive")
    image_path = Path(cleaned_image)
    output_path = Path(output_pdf)
    typeset_config = config or TypesetConfig()
    normalized_placements = [
        coerce_text_placement(placement) for placement in placements
    ]
    _validate_placement_set(normalized_placements)
    _validate_image_aspect(
        image_path,
        page_width_pt,
        page_height_pt,
        typeset_config.image_aspect_tolerance,
    )

    required_text = "".join(placement.english for placement in normalized_placements)
    font_name = resolve_font(required_text, typeset_config)
    layout = [
        _layout_placement(
            placement,
            page_width_pt,
            page_height_pt,
            font_name,
            typeset_config,
        )
        for placement in normalized_placements
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{output_path.name}.",
            suffix=".pdf",
            dir=output_path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        document = canvas.Canvas(
            str(temporary_path),
            pagesize=(page_width_pt, page_height_pt),
            invariant=1,
        )
        document.drawImage(
            ImageReader(str(image_path)),
            0,
            0,
            width=page_width_pt,
            height=page_height_pt,
            preserveAspectRatio=False,
            mask="auto",
        )
        document.setFillColorRGB(0, 0, 0)
        for placement_layout in layout:
            _draw_layout(document, placement_layout, font_name)
        document.showPage()
        document.save()
        os.replace(temporary_path, output_path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return output_path


def resolve_font(required_text: str, config: TypesetConfig) -> str:
    candidates = list(config.font_candidates)
    if config.use_discovered_fonts:
        candidates.extend(_discovered_font_candidates())
    attempted: list[str] = []
    missing_glyphs: dict[str, str] = {}
    seen: set[Path] = set()
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path in seen:
            continue
        seen.add(path)
        attempted.append(str(path))
        if not path.is_file():
            continue
        font_name = (
            "OrigamiPDF_"
            + hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:16]
        )
        try:
            if font_name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(font_name, str(path)))
            registered = cast(Any, pdfmetrics.getFont(font_name))
            missing = sorted(
                {
                    character
                    for character in required_text
                    if not character.isspace()
                    and ord(character) not in registered.face.charToGlyph
                }
            )
            if missing:
                missing_glyphs[str(path)] = "".join(missing[:12])
                continue
            return font_name
        except Exception as error:  # noqa: BLE001 -- invalid font files are skipped
            missing_glyphs[str(path)] = f"unreadable: {error}"
    details = "; ".join(f"{path}: {reason}" for path, reason in missing_glyphs.items())
    attempted_text = ", ".join(attempted) or "no candidate paths"
    raise FontUnavailableError(
        f"no readable TrueType font covers all placement text; attempted {attempted_text}"
        + (f" ({details})" if details else "")
    )


@dataclass(frozen=True, slots=True)
class _PlacementLayout:
    region_id: str
    lines: tuple[str, ...]
    font_size: float
    leading: float
    rectangle: tuple[float, float, float, float]
    alignment: str


def _layout_placement(
    placement: TextPlacement,
    page_width: float,
    page_height: float,
    font_name: str,
    config: TypesetConfig,
) -> _PlacementLayout:
    polygon = tuple(
        NormalizedPoint(x=point.x, y=1.0 - point.y)
        for point in placement.polygon.points
    )
    rectangle = _safe_rectangle(polygon, page_width, page_height, config.padding_pt)
    left, bottom, right, top = rectangle
    available_width = right - left
    available_height = top - bottom
    if available_width <= 0 or available_height <= 0:
        raise PlacementGeometryError(
            f"region {placement.region_id!r} has no usable interior after padding"
        )

    if placement.font_size_pt is not None:
        if placement.font_size_pt < config.minimum_font_size_pt:
            raise TextFitError(
                f"region {placement.region_id!r} requests {placement.font_size_pt:g} pt, "
                f"below the {config.minimum_font_size_pt:g} pt minimum"
            )
        sizes: Sequence[float] = (placement.font_size_pt,)
    else:
        count = int(
            (config.maximum_font_size_pt - config.minimum_font_size_pt)
            / config.font_size_step_pt
        )
        sizes = tuple(
            config.maximum_font_size_pt - index * config.font_size_step_pt
            for index in range(count + 1)
        ) + (config.minimum_font_size_pt,)

    for font_size in sizes:
        lines = _wrap_text(placement.english, available_width, font_name, font_size)
        if lines is None:
            continue
        ascent, descent = pdfmetrics.getAscentDescent(font_name, font_size)
        leading = font_size * config.leading_ratio
        text_height = ascent - descent + leading * (len(lines) - 1)
        if text_height <= available_height + 1e-7:
            return _PlacementLayout(
                region_id=placement.region_id,
                lines=lines,
                font_size=font_size,
                leading=leading,
                rectangle=rectangle,
                alignment=placement.alignment,
            )
    raise TextFitError(
        f"English text for region {placement.region_id!r} does not fit at or above "
        f"{config.minimum_font_size_pt:g} pt"
    )


def _wrap_text(
    text: str, available_width: float, font_name: str, font_size: float
) -> tuple[str, ...] | None:
    lines: list[str] = []
    for paragraph in text.splitlines() or [text]:
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = words[0]
        if pdfmetrics.stringWidth(current, font_name, font_size) > available_width:
            return None
        for word in words[1:]:
            if pdfmetrics.stringWidth(word, font_name, font_size) > available_width:
                return None
            candidate = f"{current} {word}"
            if (
                pdfmetrics.stringWidth(candidate, font_name, font_size)
                <= available_width
            ):
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return tuple(lines)


def _draw_layout(
    document: canvas.Canvas, layout: _PlacementLayout, font_name: str
) -> None:
    left, _bottom, right, top = layout.rectangle
    ascent, _descent = pdfmetrics.getAscentDescent(font_name, layout.font_size)
    baseline = top - ascent
    document.setFont(font_name, layout.font_size)
    for line in layout.lines:
        width = pdfmetrics.stringWidth(line, font_name, layout.font_size)
        if layout.alignment == "center":
            x = left + (right - left - width) / 2
        elif layout.alignment == "right":
            x = right - width
        else:
            x = left
        if x < left - 1e-7 or x + width > right + 1e-7:
            raise TextFitError(
                f"layout for region {layout.region_id!r} would be clipped"
            )
        document.drawString(x, baseline, line)
        baseline -= layout.leading


def _safe_rectangle(
    polygon: tuple[NormalizedPoint, ...],
    page_width: float,
    page_height: float,
    padding: float,
) -> tuple[float, float, float, float]:
    points = tuple((point.x * page_width, point.y * page_height) for point in polygon)
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    bounds = (
        min(xs) + padding,
        min(ys) + padding,
        max(xs) - padding,
        max(ys) - padding,
    )
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        raise PlacementGeometryError("placement polygon is smaller than its padding")
    center = ((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
    if not _point_in_polygon(center, points, include_boundary=True):
        raise PlacementGeometryError(
            "placement polygon has no supported central interior"
        )
    if _rectangle_inside_polygon(bounds, points):
        return bounds

    low = 0.0
    high = 1.0
    for _ in range(48):
        scale = (low + high) / 2
        candidate = _scale_rectangle(bounds, center, scale)
        if _rectangle_inside_polygon(candidate, points):
            low = scale
        else:
            high = scale
    if low <= 1e-6:
        raise PlacementGeometryError("placement polygon has no safe text rectangle")
    return _scale_rectangle(bounds, center, low)


def _scale_rectangle(
    rectangle: tuple[float, float, float, float],
    center: tuple[float, float],
    scale: float,
) -> tuple[float, float, float, float]:
    left, bottom, right, top = rectangle
    center_x, center_y = center
    half_width = (right - left) * scale / 2
    half_height = (top - bottom) * scale / 2
    return (
        center_x - half_width,
        center_y - half_height,
        center_x + half_width,
        center_y + half_height,
    )


def _rectangle_inside_polygon(
    rectangle: tuple[float, float, float, float],
    polygon: tuple[tuple[float, float], ...],
) -> bool:
    left, bottom, right, top = rectangle
    corners = ((left, bottom), (right, bottom), (right, top), (left, top))
    if not all(
        _point_in_polygon(corner, polygon, include_boundary=True) for corner in corners
    ):
        return False
    rectangle_edges = tuple(zip(corners, (*corners[1:], corners[0]), strict=True))
    polygon_edges = tuple(zip(polygon, (*polygon[1:], polygon[0]), strict=True))
    for rectangle_edge in rectangle_edges:
        for polygon_edge in polygon_edges:
            if _proper_segments_intersect(*rectangle_edge, *polygon_edge):
                return False
    return True


def _point_in_polygon(
    point: tuple[float, float],
    polygon: tuple[tuple[float, float], ...],
    *,
    include_boundary: bool,
) -> bool:
    x, y = point
    inside = False
    for first, second in zip(polygon, (*polygon[1:], polygon[0]), strict=True):
        if _point_on_segment(point, first, second):
            return include_boundary
        if (first[1] > y) != (second[1] > y):
            crossing_x = (second[0] - first[0]) * (y - first[1]) / (
                second[1] - first[1]
            ) + first[0]
            if x < crossing_x:
                inside = not inside
    return inside


def _point_on_segment(
    point: tuple[float, float],
    first: tuple[float, float],
    second: tuple[float, float],
) -> bool:
    cross = (second[0] - first[0]) * (point[1] - first[1]) - (second[1] - first[1]) * (
        point[0] - first[0]
    )
    if abs(cross) > 1e-8:
        return False
    return (
        min(first[0], second[0]) - 1e-8 <= point[0] <= max(first[0], second[0]) + 1e-8
        and min(first[1], second[1]) - 1e-8
        <= point[1]
        <= max(first[1], second[1]) + 1e-8
    )


def _proper_segments_intersect(
    first: tuple[float, float],
    second: tuple[float, float],
    third: tuple[float, float],
    fourth: tuple[float, float],
) -> bool:
    def orientation(
        start: tuple[float, float], end: tuple[float, float], point: tuple[float, float]
    ) -> float:
        return (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (
            point[0] - start[0]
        )

    first_side = orientation(first, second, third)
    second_side = orientation(first, second, fourth)
    third_side = orientation(third, fourth, first)
    fourth_side = orientation(third, fourth, second)
    return (
        (first_side > 1e-8 and second_side < -1e-8)
        or (first_side < -1e-8 and second_side > 1e-8)
    ) and (
        (third_side > 1e-8 and fourth_side < -1e-8)
        or (third_side < -1e-8 and fourth_side > 1e-8)
    )


def _validate_placement_set(placements: list[TextPlacement]) -> None:
    identifiers: set[str] = set()
    for placement in placements:
        if placement.region_id in identifiers:
            raise PlacementGeometryError(
                f"duplicate placement region ID {placement.region_id!r}"
            )
        identifiers.add(placement.region_id)
    for first_index, first in enumerate(placements):
        first_bounds = first.polygon.bounds
        for second in placements[first_index + 1 :]:
            second_bounds = second.polygon.bounds
            overlap_width = min(first_bounds[2], second_bounds[2]) - max(
                first_bounds[0], second_bounds[0]
            )
            overlap_height = min(first_bounds[3], second_bounds[3]) - max(
                first_bounds[1], second_bounds[1]
            )
            if overlap_width > 1e-12 and overlap_height > 1e-12:
                raise PlacementOverlapError(
                    f"placement bounding boxes overlap: {first.region_id!r} and "
                    f"{second.region_id!r}"
                )


def _validate_image_aspect(
    image_path: Path,
    page_width: float,
    page_height: float,
    tolerance: float,
) -> None:
    try:
        with Image.open(image_path) as image:
            image_ratio = image.width / image.height
    except Exception as error:
        raise TypesettingError(
            f"cannot read cleaned image {image_path}: {error}"
        ) from error
    page_ratio = page_width / page_height
    relative_difference = abs(image_ratio - page_ratio) / page_ratio
    if relative_difference > tolerance:
        raise PlacementGeometryError(
            f"image aspect ratio {image_ratio:.6f} does not match page ratio "
            f"{page_ratio:.6f} within tolerance {tolerance:.6f}"
        )


def _discovered_font_candidates() -> tuple[Path, ...]:
    configured = tuple(
        Path(item)
        for item in os.environ.get("ORIGAMI_PDF_FONT_PATHS", "").split(os.pathsep)
        if item
    )
    platform_candidates = (
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/Library/Fonts/Arial Unicode.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSans-Regular.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    )
    bundled: tuple[Path, ...] = ()
    reportlab_spec = find_spec("reportlab")
    if reportlab_spec is not None and reportlab_spec.origin is not None:
        bundled = (Path(reportlab_spec.origin).parent / "fonts" / "Vera.ttf",)
    return configured + platform_candidates + bundled
