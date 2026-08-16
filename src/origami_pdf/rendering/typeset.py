from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from PIL import Image, ImageDraw
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from ._mask_filter import max_filter_l_mask
from .models import (
    NormalizedBox,
    NormalizedPoint,
    NormalizedPolygon,
    ProtectedMarker,
    ResolvedTextPlacement,
    SourcePolygon,
    TextPlacement,
    TypesetResult,
    coerce_source_polygon,
    coerce_text_placement,
    normalized_box_pixel_bounds,
)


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
    maximum_horizontal_expansion_pt: float = 72.0
    maximum_vertical_expansion_pt: float = 36.0
    background_sample_margin_px: int = 12
    minimum_background_sample_pixels: int = 16
    background_color_tolerance: int = 12
    source_ink_minimum_delta: int = 24
    source_ink_extreme_percentile: float = 99.0
    maximum_foreground_fraction: float = 0.0
    maximum_reviewed_background_outlier_fraction: float = 0.015

    def __post_init__(self) -> None:
        if self.minimum_font_size_pt < 6.0:
            raise ValueError("minimum_font_size_pt must be at least the hard 6 pt default")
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
        if self.maximum_horizontal_expansion_pt < 0:
            raise ValueError("maximum_horizontal_expansion_pt must be non-negative")
        if self.maximum_vertical_expansion_pt < 0:
            raise ValueError("maximum_vertical_expansion_pt must be non-negative")
        if self.background_sample_margin_px < 1:
            raise ValueError("background_sample_margin_px must be at least 1")
        if self.minimum_background_sample_pixels < 1:
            raise ValueError("minimum_background_sample_pixels must be at least 1")
        if not 0 <= self.background_color_tolerance <= 255:
            raise ValueError("background_color_tolerance must be in [0, 255]")
        if not 0.0 <= self.maximum_foreground_fraction <= 1.0:
            raise ValueError("maximum_foreground_fraction must be in [0, 1]")
        if not 0 <= self.maximum_reviewed_background_outlier_fraction <= 0.05:
            raise ValueError(
                "maximum_reviewed_background_outlier_fraction must be in [0, 0.05]"
            )
        if not 1 <= self.source_ink_minimum_delta <= 255:
            raise ValueError("source_ink_minimum_delta must be in [1, 255]")
        if not 50 <= self.source_ink_extreme_percentile <= 100:
            raise ValueError("source_ink_extreme_percentile must be in [50, 100]")


def typeset_page(
    source_image: str | Path,
    cleaned_image: str | Path,
    placements: Iterable[TextPlacement | Any],
    output_pdf: str | Path,
    page_width_pt: float,
    page_height_pt: float,
    *,
    protected_regions: Iterable[SourcePolygon | Any] = (),
    config: TypesetConfig | None = None,
) -> TypesetResult:
    if page_width_pt <= 0 or page_height_pt <= 0:
        raise PlacementGeometryError("page dimensions must be positive")
    source_path = Path(source_image)
    image_path = Path(cleaned_image)
    output_path = Path(output_pdf)
    typeset_config = config or TypesetConfig()
    normalized_placements = [
        coerce_text_placement(placement) for placement in placements
    ]
    normalized_protected = [
        coerce_source_polygon(region) for region in protected_regions
    ]
    _validate_placement_set(normalized_placements)
    _validate_image_aspect(
        image_path,
        page_width_pt,
        page_height_pt,
        typeset_config.image_aspect_tolerance,
    )
    source_pixels, image_size = _load_source_pixels(source_path, image_path)
    marker_masks = {
        placement.region_id: _marker_pixel_mask(image_size, placement.protected_marker)
        for placement in normalized_placements
        if placement.protected_marker is not None
    }
    placement_masks: dict[str, np.ndarray[Any, np.dtype[np.bool_]]] = {}
    for placement in normalized_placements:
        mask = _polygon_pixel_mask(image_size, placement.polygon)
        marker_mask = marker_masks.get(placement.region_id)
        if marker_mask is not None:
            mask &= ~marker_mask
        placement_masks[placement.region_id] = mask
    protected_masks = [
        _polygon_pixel_mask(image_size, region.polygon)
        for region in normalized_protected
    ] + list(marker_masks.values())
    all_source_mask = np.zeros((image_size[1], image_size[0]), dtype=bool)
    for mask in (*placement_masks.values(), *protected_masks):
        all_source_mask |= mask

    required_text = "".join(placement.english for placement in normalized_placements)
    font_name = resolve_font(required_text, typeset_config)
    layouts: list[_PlacementLayout] = []
    replacement_masks: list[np.ndarray[Any, np.dtype[np.bool_]]] = []
    for placement in normalized_placements:
        blocked_mask = np.zeros_like(all_source_mask)
        for region_id, mask in placement_masks.items():
            if region_id != placement.region_id:
                blocked_mask |= mask
        for mask in protected_masks:
            blocked_mask |= mask
        for mask in replacement_masks:
            blocked_mask |= mask
        text_rgb, background_rgb = _derive_source_colors(
            source_pixels,
            placement_masks[placement.region_id],
            all_source_mask,
            typeset_config,
            placement.region_id,
        )
        layout = _layout_placement(
            placement,
            page_width_pt,
            page_height_pt,
            font_name,
            typeset_config,
            source_pixels=source_pixels,
            own_source_mask=placement_masks[placement.region_id],
            blocked_mask=blocked_mask,
            all_source_mask=all_source_mask,
            text_rgb=text_rgb,
            background_rgb=background_rgb,
        )
        layouts.append(layout)
        replacement_mask = _rectangle_pixel_mask(
            image_size,
            _normalized_box(layout.rectangle, page_width_pt, page_height_pt),
        )
        if np.logical_and(replacement_mask, blocked_mask).any():
            raise PlacementOverlapError(
                f"replacement box for region {placement.region_id!r} intersects "
                "protected or reserved source pixels"
            )
        replacement_masks.append(replacement_mask)
    _validate_layout_set(layouts)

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
        for placement_layout in layouts:
            _draw_layout(document, placement_layout, font_name)
        document.showPage()
        document.save()
        os.replace(temporary_path, output_path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise

    resolved_items: list[ResolvedTextPlacement] = []
    for placement, layout in zip(normalized_placements, layouts, strict=True):
        if placement.orientation == "unknown":
            raise PlacementGeometryError(
                f"region {placement.region_id!r} has unsupported orientation"
            )
        orientation: Literal["horizontal", "vertical"] = placement.orientation
        rotation_degrees: Literal[0, -90]
        if layout.rotation_degrees == 0:
            rotation_degrees = 0
        elif layout.rotation_degrees == -90:
            rotation_degrees = -90
        else:
            raise PlacementGeometryError(
                f"region {placement.region_id!r} has invalid resolved rotation"
            )
        resolved_items.append(
            ResolvedTextPlacement(
                region_id=placement.region_id,
                polygon=placement.polygon,
                english=placement.english,
                disposition=placement.disposition,
                font_size_pt=layout.font_size,
                text_rgb=layout.text_rgb,
                background_rgb=layout.background_rgb,
                source_height_font_cap_pt=layout.source_height_font_cap_pt,
                protected_marker=placement.protected_marker,
                alignment=placement.alignment,
                orientation=orientation,
                rotation_degrees=rotation_degrees,
                replacement_box=_normalized_box(
                    layout.rectangle, page_width_pt, page_height_pt
                ),
            )
        )
    resolved = tuple(resolved_items)
    return TypesetResult(output_pdf=output_path, placements=resolved)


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
    text_rgb: tuple[int, int, int]
    background_rgb: tuple[int, int, int]
    source_height_font_cap_pt: float
    rectangle: tuple[float, float, float, float]
    alignment: str
    rotation_degrees: int


def _layout_placement(
    placement: TextPlacement,
    page_width: float,
    page_height: float,
    font_name: str,
    config: TypesetConfig,
    *,
    source_pixels: np.ndarray[Any, np.dtype[np.uint8]],
    own_source_mask: np.ndarray[Any, np.dtype[np.bool_]],
    blocked_mask: np.ndarray[Any, np.dtype[np.bool_]],
    all_source_mask: np.ndarray[Any, np.dtype[np.bool_]],
    text_rgb: tuple[int, int, int],
    background_rgb: tuple[int, int, int],
) -> _PlacementLayout:
    if placement.orientation == "unknown":
        raise PlacementGeometryError(
            f"region {placement.region_id!r} has unsupported "
            f"{placement.orientation!r} orientation"
        )
    polygon = tuple(
        NormalizedPoint(x=point.x, y=1.0 - point.y)
        for point in placement.polygon.points
    )
    source_rectangle = _safe_rectangle(
        polygon, page_width, page_height, config.padding_pt
    )
    rectangle = source_rectangle
    if placement.replacement_box_override is not None:
        rectangle = _reviewed_replacement_rectangle(
            placement,
            source_rectangle,
            page_width,
            page_height,
            source_pixels,
            own_source_mask,
            blocked_mask,
            all_source_mask,
            config,
        )
        background_rgb = _reviewed_replacement_background(
            placement,
            source_pixels,
            own_source_mask,
            blocked_mask,
            config,
        )
    elif placement.protected_marker is not None:
        marker = placement.protected_marker
        if marker.edge == "leading":
            rectangle = (
                max(rectangle[0], marker.box.right * page_width),
                rectangle[1],
                rectangle[2],
                rectangle[3],
            )
        else:
            rectangle = (
                rectangle[0],
                rectangle[1],
                min(rectangle[2], marker.box.left * page_width),
                rectangle[3],
            )
    text_rgb = _adjust_text_contrast(text_rgb, background_rgb)
    source_height_font_cap_pt = _source_height_font_cap(
        source_rectangle, placement.orientation, font_name, config
    )
    if placement.font_size_pt is not None:
        if placement.font_size_pt < config.minimum_font_size_pt:
            raise TextFitError(
                f"region {placement.region_id!r} requests {placement.font_size_pt:g} pt, "
                f"below the {config.minimum_font_size_pt:g} pt minimum"
            )
        sizes: Sequence[float] = (
            min(placement.font_size_pt, source_height_font_cap_pt),
        )
    else:
        maximum_size = min(
            config.maximum_font_size_pt, source_height_font_cap_pt
        )
        count = int(
            (maximum_size - config.minimum_font_size_pt)
            / config.font_size_step_pt
        )
        sizes = tuple(
            maximum_size - index * config.font_size_step_pt
            for index in range(count + 1)
        )
        if not sizes or sizes[-1] > config.minimum_font_size_pt + 1e-7:
            sizes += (config.minimum_font_size_pt,)

    layout = _fit_layout(
        placement,
        rectangle,
        font_name,
        config,
        sizes,
        text_rgb,
        background_rgb,
        source_height_font_cap_pt,
    )
    if layout is not None:
        return layout
    if placement.replacement_box_override is not None:
        raise TextFitError(
            f"English text for region {placement.region_id!r} does not fit "
            f"its exact reviewed replacement box at or above "
            f"{config.minimum_font_size_pt:g} pt"
        )
    if placement.orientation == "vertical":
        raise TextFitError(
            f"English text for vertical region {placement.region_id!r} does not fit "
            f"at or above {config.minimum_font_size_pt:g} pt"
        )
    expanded = _expanded_horizontal_layout(
        rectangle,
        page_width,
        page_height,
        source_pixels,
        own_source_mask,
        blocked_mask,
        all_source_mask,
        placement,
        font_name,
        config,
        sizes,
        text_rgb,
        background_rgb,
        source_height_font_cap_pt,
    )
    if expanded is not None:
        return expanded
    raise TextFitError(
        f"English text for region {placement.region_id!r} does not fit at or above "
        f"{config.minimum_font_size_pt:g} pt; no background-safe expansion avoids "
        "protected regions and foreground/diagram ink"
    )


def _reviewed_replacement_rectangle(
    placement: TextPlacement,
    source_rectangle: tuple[float, float, float, float],
    page_width: float,
    page_height: float,
    source_pixels: np.ndarray[Any, np.dtype[np.uint8]],
    own_source_mask: np.ndarray[Any, np.dtype[np.bool_]],
    blocked_mask: np.ndarray[Any, np.dtype[np.bool_]],
    all_source_mask: np.ndarray[Any, np.dtype[np.bool_]],
    config: TypesetConfig,
) -> tuple[float, float, float, float]:
    override = placement.replacement_box_override
    if override is None:
        raise PlacementGeometryError("reviewed replacement box is missing")
    rectangle = (
        override.left * page_width,
        (1.0 - override.bottom) * page_height,
        override.right * page_width,
        (1.0 - override.top) * page_height,
    )
    source_center = (
        (source_rectangle[0] + source_rectangle[2]) / 2,
        (source_rectangle[1] + source_rectangle[3]) / 2,
    )
    target_center = (
        (rectangle[0] + rectangle[2]) / 2,
        (rectangle[1] + rectangle[3]) / 2,
    )
    if (
        abs(target_center[0] - source_center[0])
        > config.maximum_horizontal_expansion_pt
        or abs(target_center[1] - source_center[1])
        > config.maximum_vertical_expansion_pt
    ):
        raise PlacementGeometryError(
            f"reviewed replacement box for region {placement.region_id!r} "
            "is too far from its source anchor"
        )

    sample_mask_image = max_filter_l_mask(
        Image.fromarray(own_source_mask.astype(np.uint8) * 255, mode="L"),
        config.background_sample_margin_px * 2 + 1,
    )
    sample_mask = np.asarray(sample_mask_image, dtype=np.uint8) > 0
    sample_mask &= ~all_source_mask
    sample_mask &= ~blocked_mask
    samples = source_pixels[sample_mask]
    if len(samples) < config.minimum_background_sample_pixels:
        raise PlacementGeometryError(
            f"region {placement.region_id!r} lacks background evidence "
            "for its reviewed replacement box"
        )
    width_px = own_source_mask.shape[1]
    height_px = own_source_mask.shape[0]
    left_px, top_px, right_px, bottom_px = normalized_box_pixel_bounds(
        (width_px, height_px), override
    )
    if not _reviewed_replacement_safe(
        left_px,
        top_px,
        right_px,
        bottom_px,
        source_pixels,
        own_source_mask,
        blocked_mask,
        samples,
        config,
    ):
        raise PlacementGeometryError(
            f"reviewed replacement box for region {placement.region_id!r} "
            "crosses protected content or non-background pixels"
        )
    return rectangle


def _reviewed_replacement_background(
    placement: TextPlacement,
    source_pixels: np.ndarray[Any, np.dtype[np.uint8]],
    own_source_mask: np.ndarray[Any, np.dtype[np.bool_]],
    blocked_mask: np.ndarray[Any, np.dtype[np.bool_]],
    config: TypesetConfig,
) -> tuple[int, int, int]:
    override = placement.replacement_box_override
    if override is None:
        raise PlacementGeometryError("reviewed replacement box is missing")
    left, top, right, bottom = normalized_box_pixel_bounds(
        (own_source_mask.shape[1], own_source_mask.shape[0]),
        override,
    )
    candidate_mask = ~(own_source_mask | blocked_mask)[top:bottom, left:right]
    candidate_pixels = source_pixels[top:bottom, left:right][candidate_mask]
    if len(candidate_pixels) < config.minimum_background_sample_pixels:
        raise PlacementGeometryError(
            f"region {placement.region_id!r} lacks target background evidence "
            "inside its reviewed replacement box"
        )
    background = np.median(candidate_pixels.astype(np.int16), axis=0)
    return cast(
        tuple[int, int, int],
        tuple(round(channel) for channel in background),
    )


def _reviewed_replacement_safe(
    left: int,
    top: int,
    right: int,
    bottom: int,
    source_pixels: np.ndarray[Any, np.dtype[np.uint8]],
    own_source_mask: np.ndarray[Any, np.dtype[np.bool_]],
    blocked_mask: np.ndarray[Any, np.dtype[np.bool_]],
    background_samples: np.ndarray[Any, np.dtype[np.uint8]],
    config: TypesetConfig,
) -> bool:
    blocked = blocked_mask[top:bottom, left:right]
    if blocked.any():
        return False
    own = own_source_mask[top:bottom, left:right]
    candidate = source_pixels[top:bottom, left:right].astype(np.int16)
    sample_values = background_samples.astype(np.int16)
    lower_background = np.percentile(sample_values, 0.5, axis=0)
    upper_background = np.percentile(sample_values, 99.5, axis=0)
    background_consistent = np.all(
        (
            candidate
            >= lower_background - config.background_color_tolerance
        )
        & (
            candidate
            <= upper_background + config.background_color_tolerance
        ),
        axis=2,
    )
    chroma = np.max(candidate, axis=2) - np.min(candidate, axis=2)
    ruled_background_texture = (
        (np.min(candidate, axis=2) >= 180) & (chroma <= 8)
    )
    unsafe = (
        ~background_consistent
        & ~ruled_background_texture
        & ~own
    )
    return (
        np.count_nonzero(unsafe) / unsafe.size
        <= config.maximum_reviewed_background_outlier_fraction
    )


def _source_height_font_cap(
    rectangle: tuple[float, float, float, float],
    orientation: str,
    font_name: str,
    config: TypesetConfig,
) -> float:
    left, bottom, right, top = rectangle
    usable_height = (
        right - left if orientation == "vertical" else top - bottom
    )
    ascent, descent = pdfmetrics.getAscentDescent(font_name, 1.0)
    raw_cap = usable_height / (ascent - descent)
    stepped_cap = (
        int(raw_cap / config.font_size_step_pt) * config.font_size_step_pt
    )
    return max(config.minimum_font_size_pt, stepped_cap)


def _fit_layout(
    placement: TextPlacement,
    rectangle: tuple[float, float, float, float],
    font_name: str,
    config: TypesetConfig,
    sizes: Sequence[float],
    text_rgb: tuple[int, int, int],
    background_rgb: tuple[int, int, int],
    source_height_font_cap_pt: float,
) -> _PlacementLayout | None:
    left, bottom, right, top = rectangle
    if placement.orientation == "vertical":
        available_width = top - bottom
        available_height = right - left
    else:
        available_width = right - left
        available_height = top - bottom
    if available_width <= 0 or available_height <= 0:
        raise PlacementGeometryError(
            f"region {placement.region_id!r} has no usable interior after padding"
        )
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
                text_rgb=text_rgb,
                background_rgb=background_rgb,
                source_height_font_cap_pt=source_height_font_cap_pt,
                rectangle=rectangle,
                alignment=placement.alignment,
                rotation_degrees=(
                    -90 if placement.orientation == "vertical" else 0
                ),
            )
    return None


def _floor_pixel_edge(value: float) -> int:
    nearest = round(value)
    if abs(value - nearest) <= 1e-7:
        return nearest
    return int(np.floor(value))


def _ceil_pixel_edge(value: float) -> int:
    nearest = round(value)
    if abs(value - nearest) <= 1e-7:
        return nearest
    return int(np.ceil(value))


def _expanded_horizontal_layout(
    rectangle: tuple[float, float, float, float],
    page_width: float,
    page_height: float,
    source_pixels: np.ndarray[Any, np.dtype[np.uint8]],
    own_source_mask: np.ndarray[Any, np.dtype[np.bool_]],
    blocked_mask: np.ndarray[Any, np.dtype[np.bool_]],
    all_source_mask: np.ndarray[Any, np.dtype[np.bool_]],
    placement: TextPlacement,
    font_name: str,
    config: TypesetConfig,
    sizes: Sequence[float],
    text_rgb: tuple[int, int, int],
    background_rgb: tuple[int, int, int],
    source_height_font_cap_pt: float,
) -> _PlacementLayout | None:
    if (
        config.maximum_horizontal_expansion_pt == 0
        and config.maximum_vertical_expansion_pt == 0
    ):
        return None
    height_px, width_px = own_source_mask.shape
    left, bottom, right, top = rectangle
    left_px = max(
        0, _floor_pixel_edge(left / page_width * width_px)
    )
    right_px = min(
        width_px, _ceil_pixel_edge(right / page_width * width_px)
    )
    top_px = max(
        0, _floor_pixel_edge((1.0 - top / page_height) * height_px)
    )
    bottom_px = min(
        height_px,
        _ceil_pixel_edge((1.0 - bottom / page_height) * height_px),
    )
    if left_px >= right_px or top_px >= bottom_px:
        return None

    sample_mask_image = max_filter_l_mask(
        Image.fromarray(own_source_mask.astype(np.uint8) * 255, mode="L"),
        config.background_sample_margin_px * 2 + 1,
    )
    sample_mask = np.asarray(sample_mask_image, dtype=np.uint8) > 0
    sample_mask &= ~all_source_mask
    sample_mask &= ~blocked_mask
    samples = source_pixels[sample_mask]
    if len(samples) < config.minimum_background_sample_pixels:
        return None
    local_background = np.median(samples.astype(np.int16), axis=0)

    maximum_horizontal_px = int(
        np.ceil(config.maximum_horizontal_expansion_pt / page_width * width_px)
    )
    left_capacity = _background_capacity(
        start=left_px - 1,
        step=-1,
        limit=maximum_horizontal_px,
        top=top_px,
        bottom=bottom_px,
        source_pixels=source_pixels,
        own_source_mask=own_source_mask,
        blocked_mask=blocked_mask,
        local_background=local_background,
        config=config,
    )
    right_capacity = _background_capacity(
        start=right_px,
        step=1,
        limit=maximum_horizontal_px,
        top=top_px,
        bottom=bottom_px,
        source_pixels=source_pixels,
        own_source_mask=own_source_mask,
        blocked_mask=blocked_mask,
        local_background=local_background,
        config=config,
    )
    maximum_vertical_px = int(
        np.ceil(config.maximum_vertical_expansion_pt / page_height * height_px)
    )
    top_capacity = _background_row_capacity(
        start=top_px - 1,
        step=-1,
        limit=maximum_vertical_px,
        left=left_px,
        right=right_px,
        source_pixels=source_pixels,
        own_source_mask=own_source_mask,
        blocked_mask=blocked_mask,
        local_background=local_background,
        config=config,
    )
    bottom_capacity = _background_row_capacity(
        start=bottom_px,
        step=1,
        limit=maximum_vertical_px,
        left=left_px,
        right=right_px,
        source_pixels=source_pixels,
        own_source_mask=own_source_mask,
        blocked_mask=blocked_mask,
        local_background=local_background,
        config=config,
    )
    maximum_horizontal_added = min(
        maximum_horizontal_px, left_capacity + right_capacity
    )
    maximum_vertical_added = min(
        maximum_vertical_px, top_capacity + bottom_capacity
    )
    base_height_pt = top - bottom
    for font_size in sizes:
        ascent, descent = pdfmetrics.getAscentDescent(font_name, font_size)
        leading = font_size * config.leading_ratio
        for horizontal_added in range(maximum_horizontal_added + 1):
            left_added, right_added = _balanced_allocation(
                horizontal_added, left_capacity, right_capacity
            )
            candidate_left_px = left_px - left_added
            candidate_right_px = right_px + right_added
            available_width = (
                candidate_right_px - candidate_left_px
            ) / width_px * page_width
            lines = _wrap_text(
                placement.english, available_width, font_name, font_size
            )
            if lines is None:
                continue
            text_height = ascent - descent + leading * (len(lines) - 1)
            required_vertical_px = max(
                0,
                int(
                    np.ceil(
                        (text_height - base_height_pt)
                        / page_height
                        * height_px
                    )
                ),
            )
            for vertical_added in range(
                required_vertical_px, maximum_vertical_added + 1
            ):
                if horizontal_added == 0 and vertical_added == 0:
                    continue
                top_added, bottom_added = _balanced_allocation(
                    vertical_added, top_capacity, bottom_capacity
                )
                candidate_top_px = top_px - top_added
                candidate_bottom_px = bottom_px + bottom_added
                if not _candidate_expansion_safe(
                    candidate_left_px,
                    candidate_top_px,
                    candidate_right_px,
                    candidate_bottom_px,
                    source_pixels,
                    own_source_mask,
                    blocked_mask,
                    local_background,
                    config,
                ):
                    continue
                return _PlacementLayout(
                    region_id=placement.region_id,
                    lines=lines,
                    font_size=font_size,
                    leading=leading,
                    rectangle=(
                        candidate_left_px / width_px * page_width,
                        (1.0 - candidate_bottom_px / height_px) * page_height,
                        candidate_right_px / width_px * page_width,
                        (1.0 - candidate_top_px / height_px) * page_height,
                    ),
                    alignment=placement.alignment,
                    rotation_degrees=0,
                    text_rgb=text_rgb,
                    background_rgb=background_rgb,
                    source_height_font_cap_pt=source_height_font_cap_pt,
                )
    return None


def _background_capacity(
    *,
    start: int,
    step: int,
    limit: int,
    top: int,
    bottom: int,
    source_pixels: np.ndarray[Any, np.dtype[np.uint8]],
    own_source_mask: np.ndarray[Any, np.dtype[np.bool_]],
    blocked_mask: np.ndarray[Any, np.dtype[np.bool_]],
    local_background: np.ndarray[Any, np.dtype[np.float64]],
    config: TypesetConfig,
) -> int:
    width = own_source_mask.shape[1]
    capacity = 0
    for offset in range(limit):
        x = start + offset * step
        if x < 0 or x >= width:
            break
        if blocked_mask[top:bottom, x].any():
            break
        outside_source = ~own_source_mask[top:bottom, x]
        pixels = source_pixels[top:bottom, x][outside_source]
        if len(pixels):
            differences = np.max(
                np.abs(pixels.astype(np.int16) - local_background), axis=1
            )
            foreground_fraction = float(
                np.count_nonzero(differences > config.background_color_tolerance)
            ) / len(differences)
            if foreground_fraction > config.maximum_foreground_fraction:
                break
        capacity += 1
    return capacity


def _background_row_capacity(
    *,
    start: int,
    step: int,
    limit: int,
    left: int,
    right: int,
    source_pixels: np.ndarray[Any, np.dtype[np.uint8]],
    own_source_mask: np.ndarray[Any, np.dtype[np.bool_]],
    blocked_mask: np.ndarray[Any, np.dtype[np.bool_]],
    local_background: np.ndarray[Any, np.dtype[np.float64]],
    config: TypesetConfig,
) -> int:
    height = own_source_mask.shape[0]
    capacity = 0
    for offset in range(limit):
        y = start + offset * step
        if y < 0 or y >= height:
            break
        if blocked_mask[y, left:right].any():
            break
        outside_source = ~own_source_mask[y, left:right]
        pixels = source_pixels[y, left:right][outside_source]
        if len(pixels):
            differences = np.max(
                np.abs(pixels.astype(np.int16) - local_background), axis=1
            )
            foreground_fraction = float(
                np.count_nonzero(differences > config.background_color_tolerance)
            ) / len(differences)
            if foreground_fraction > config.maximum_foreground_fraction:
                break
        capacity += 1
    return capacity


def _balanced_allocation(
    total: int, first_capacity: int, second_capacity: int
) -> tuple[int, int]:
    minimum_first = max(0, total - second_capacity)
    maximum_first = min(first_capacity, total)
    first = min(maximum_first, max(minimum_first, (total + 1) // 2))
    return first, total - first


def _candidate_expansion_safe(
    left: int,
    top: int,
    right: int,
    bottom: int,
    source_pixels: np.ndarray[Any, np.dtype[np.uint8]],
    own_source_mask: np.ndarray[Any, np.dtype[np.bool_]],
    blocked_mask: np.ndarray[Any, np.dtype[np.bool_]],
    local_background: np.ndarray[Any, np.dtype[np.float64]],
    config: TypesetConfig,
) -> bool:
    height, width = own_source_mask.shape
    if left < 0 or top < 0 or right > width or bottom > height:
        return False
    if left >= right or top >= bottom:
        return False
    if blocked_mask[top:bottom, left:right].any():
        return False
    outside_source = ~own_source_mask[top:bottom, left:right]
    pixels = source_pixels[top:bottom, left:right][outside_source]
    if not len(pixels):
        return True
    differences = np.max(
        np.abs(pixels.astype(np.int16) - local_background), axis=1
    )
    foreground_fraction = float(
        np.count_nonzero(differences > config.background_color_tolerance)
    ) / len(differences)
    return foreground_fraction <= config.maximum_foreground_fraction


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
    left, bottom, right, top = layout.rectangle
    document.setFillColorRGB(*(channel / 255 for channel in layout.text_rgb))
    document.saveState()
    try:
        clip_path = document.beginPath()
        clip_path.rect(left, bottom, right - left, top - bottom)
        document.clipPath(clip_path, stroke=0, fill=0)
        if layout.rotation_degrees == -90:
            document.translate(left, top)
            document.rotate(-90)
            _draw_lines(
                document,
                layout,
                font_name,
                (0.0, 0.0, top - bottom, right - left),
            )
        else:
            _draw_lines(document, layout, font_name, layout.rectangle)
    finally:
        document.restoreState()


def _draw_lines(
    document: canvas.Canvas,
    layout: _PlacementLayout,
    font_name: str,
    rectangle: tuple[float, float, float, float],
) -> None:
    left, _bottom, right, top = rectangle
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


def _load_source_pixels(
    source_path: Path, cleaned_path: Path
) -> tuple[np.ndarray[Any, np.dtype[np.uint8]], tuple[int, int]]:
    try:
        with Image.open(source_path) as source_opened:
            source_opened.load()
            source = source_opened.convert("RGB")
        with Image.open(cleaned_path) as cleaned_opened:
            cleaned_opened.load()
            cleaned_size = cleaned_opened.size
    except Exception as error:
        raise TypesettingError(f"cannot read source or cleaned image: {error}") from error
    if source.size != cleaned_size:
        raise PlacementGeometryError(
            "source and cleaned images must have identical pixel dimensions"
        )
    return np.asarray(source, dtype=np.uint8), source.size


def _derive_source_colors(
    source_pixels: np.ndarray[Any, np.dtype[np.uint8]],
    own_source_mask: np.ndarray[Any, np.dtype[np.bool_]],
    all_source_mask: np.ndarray[Any, np.dtype[np.bool_]],
    config: TypesetConfig,
    region_id: str,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    mask_image = Image.fromarray(
        own_source_mask.astype(np.uint8) * 255, mode="L"
    )
    ring_image = max_filter_l_mask(
        mask_image, config.background_sample_margin_px * 2 + 1
    )
    ring = np.asarray(ring_image, dtype=np.uint8) > 0
    ring &= ~all_source_mask
    samples = source_pixels[ring]
    if len(samples) < config.minimum_background_sample_pixels:
        raise TextFitError(
            f"region {region_id!r} has insufficient source background samples"
        )
    background = np.median(samples.astype(np.int16), axis=0)
    region_pixels = source_pixels[own_source_mask]
    differences = np.max(
        np.abs(region_pixels.astype(np.int16) - background), axis=1
    )
    cutoff = max(
        config.source_ink_minimum_delta,
        float(np.percentile(differences, config.source_ink_extreme_percentile)),
    )
    foreground = region_pixels[differences >= cutoff]
    if not len(foreground):
        text = (
            np.array((0, 0, 0), dtype=np.int16)
            if float(np.mean(background)) >= 128
            else np.array((255, 255, 255), dtype=np.int16)
        )
    else:
        text = np.median(foreground.astype(np.int16), axis=0)
    return (
        cast(
            tuple[int, int, int],
            tuple(round(channel) for channel in text),
        ),
        cast(
            tuple[int, int, int],
            tuple(round(channel) for channel in background),
        ),
    )

def _adjust_text_contrast(
    text_rgb: tuple[int, int, int],
    background_rgb: tuple[int, int, int],
    minimum_ratio: float = 4.5,
) -> tuple[int, int, int]:
    if _contrast_ratio(text_rgb, background_rgb) >= minimum_ratio:
        return text_rgb
    black = (0, 0, 0)
    white = (255, 255, 255)
    target = (
        black
        if _contrast_ratio(black, background_rgb)
        >= _contrast_ratio(white, background_rgb)
        else white
    )
    for step in range(1, 256):
        candidate = cast(
            tuple[int, int, int],
            tuple(
                round(
                    source_channel
                    + (target_channel - source_channel) * step / 255
                )
                for source_channel, target_channel in zip(
                    text_rgb, target, strict=True
                )
            ),
        )
        if _contrast_ratio(candidate, background_rgb) >= minimum_ratio:
            return candidate
    return target


def _contrast_ratio(
    first: tuple[int, int, int],
    second: tuple[int, int, int],
) -> float:
    def luminance(color: tuple[int, int, int]) -> float:
        channels = [
            channel / 255 / 12.92
            if channel / 255 <= 0.04045
            else ((channel / 255 + 0.055) / 1.055) ** 2.4
            for channel in color
        ]
        return (
            0.2126 * channels[0]
            + 0.7152 * channels[1]
            + 0.0722 * channels[2]
        )

    lighter, darker = sorted(
        (luminance(first), luminance(second)),
        reverse=True,
    )
    return (lighter + 0.05) / (darker + 0.05)



def _marker_pixel_mask(
    size: tuple[int, int], marker: ProtectedMarker | None
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    if marker is None:
        return np.zeros((size[1], size[0]), dtype=bool)
    return _rectangle_pixel_mask(size, marker.box)


def _polygon_pixel_mask(
    size: tuple[int, int], polygon: NormalizedPolygon
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    width, height = size
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon(
        [
            (round(point.x * (width - 1)), round(point.y * (height - 1)))
            for point in polygon.points
        ],
        fill=255,
    )
    return np.asarray(mask, dtype=np.uint8) > 0


def _rectangle_pixel_mask(
    size: tuple[int, int], box: NormalizedBox
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    mask = Image.new("L", size, 0)
    left, top, right, bottom = normalized_box_pixel_bounds(size, box)
    ImageDraw.Draw(mask).rectangle(
        (left, top, right - 1, bottom - 1),
        fill=255,
    )
    return np.asarray(mask, dtype=np.uint8) > 0


def _normalized_box(
    rectangle: tuple[float, float, float, float],
    page_width: float,
    page_height: float,
) -> NormalizedBox:
    left, bottom, right, top = rectangle
    return NormalizedBox(
        left=max(0.0, min(1.0, left / page_width)),
        top=max(0.0, min(1.0, 1.0 - top / page_height)),
        right=max(0.0, min(1.0, right / page_width)),
        bottom=max(0.0, min(1.0, 1.0 - bottom / page_height)),
    )


def _validate_layout_set(layouts: Sequence[_PlacementLayout]) -> None:
    for first_index, first in enumerate(layouts):
        for second in layouts[first_index + 1 :]:
            overlap_width = min(first.rectangle[2], second.rectangle[2]) - max(
                first.rectangle[0], second.rectangle[0]
            )
            overlap_height = min(first.rectangle[3], second.rectangle[3]) - max(
                first.rectangle[1], second.rectangle[1]
            )
            if overlap_width > 1e-7 and overlap_height > 1e-7:
                raise PlacementOverlapError(
                    f"resolved replacement boxes overlap: {first.region_id!r} and "
                    f"{second.region_id!r}"
                )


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
