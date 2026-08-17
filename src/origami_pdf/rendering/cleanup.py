from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from ._mask_filter import max_filter_l_mask
from .models import (
    CleanupRegion,
    NormalizedBox,
    NormalizedPolygon,
    SourcePolygon,
    coerce_source_polygon,
    normalized_box_pixel_bounds,
)


class CleanupError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class CleanupConfig:
    feather_margin_px: int = 3
    sample_margin_px: int = 12

    def __post_init__(self) -> None:
        if self.feather_margin_px < 0:
            raise ValueError("feather_margin_px must be non-negative")
        if self.sample_margin_px < 1:
            raise ValueError("sample_margin_px must be at least 1")


def clean_page(
    source: str | Path,
    regions: Iterable[CleanupRegion | SourcePolygon | Any],
    output: str | Path,
    *,
    config: CleanupConfig | None = None,
) -> Path:
    """Replace approved polygons with deterministic colors sampled from nearby pixels.

    Feathering is constrained to the inside of each hard polygon. Consequently every
    decoded pixel outside the union of the approved polygon masks is copied unchanged.
    PNG is required so the cleanup stage cannot silently invalidate that guarantee.
    """

    source_path = Path(source)
    output_path = Path(output)
    if source_path.resolve() == output_path.resolve():
        raise CleanupError("cleanup output must not overwrite the source image")
    if output_path.suffix.lower() != ".png":
        raise CleanupError("cleanup output must be PNG to preserve untouched pixels")
    cleanup_config = config or CleanupConfig()
    normalized_regions = [_coerce_cleanup_region(region) for region in regions]
    _validate_region_ids(normalized_regions)

    try:
        with Image.open(source_path) as opened:
            opened.load()
            if opened.mode not in {"L", "RGB", "RGBA"}:
                raise CleanupError(
                    f"unsupported source image mode {opened.mode!r}; expected L, RGB, or RGBA"
                )
            image = opened.copy()
    except CleanupError:
        raise
    except Exception as error:
        raise CleanupError(
            f"cannot read source image {source_path}: {error}"
        ) from error

    masks = [_cleanup_mask(image.size, region) for region in normalized_regions]
    exclusion_masks = [
        _excluded_boxes_mask(image.size, region) for region in normalized_regions
    ]
    components = _merge_overlapping_cleanup_masks(
        masks, exclusion_masks, normalized_regions
    )
    approved_union = Image.new("L", image.size, 0)
    for _, component_mask, _ in components:
        approved_union = ImageChops.lighter(approved_union, component_mask)

    result = image.copy()
    source_pixels = np.asarray(image)
    for region_ids, hard_mask, exclusion_mask in components:
        region_label = (
            region_ids[0]
            if len(region_ids) == 1
            else ", ".join(repr(region_id) for region_id in region_ids)
        )
        sampled_color = _sample_background(
            source_pixels,
            hard_mask,
            approved_union,
            exclusion_mask,
            cleanup_config.sample_margin_px,
            region_label,
        )
        fill = Image.new(image.mode, image.size, sampled_color)
        blend_mask = _inside_feathered_mask(hard_mask, cleanup_config.feather_margin_px)
        result = Image.composite(fill, result, blend_mask)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _save_png_atomic(result, output_path)
    return output_path


def cleanup_polygon_mask(
    size: tuple[int, int], polygon: NormalizedPolygon
) -> Image.Image:
    """Rasterize one cleanup polygon exactly as the cleanup stage erases it."""

    width, height = size
    coordinates = [
        (
            min(width - 1, max(0, round(point.x * width))),
            min(height - 1, max(0, round(point.y * height))),
        )
        for point in polygon.points
    ]
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon(coordinates, fill=255)
    return mask


def _polygon_mask(
    size: tuple[int, int], region: CleanupRegion | SourcePolygon
) -> Image.Image:
    mask = cleanup_polygon_mask(size, region.polygon)
    bounds = mask.getbbox()
    if bounds is None or bounds[2] - bounds[0] < 2 or bounds[3] - bounds[1] < 2:
        raise CleanupError(
            f"region {region.region_id!r} collapses below two pixels at this resolution"
        )
    return mask


def _cleanup_mask(size: tuple[int, int], region: CleanupRegion) -> Image.Image:
    base = _polygon_mask(size, region)
    mask = base
    for box in region.excluded_boxes:
        mask = ImageChops.subtract(mask, _normalized_box_mask(size, box))
    for index, box in enumerate(region.reinclude_boxes, start=1):
        # A reviewed window only re-enables the base polygon mask, so cleanup can
        # never reach a pixel the approved polygon did not already own.
        restored = ImageChops.multiply(base, _normalized_box_mask(size, box))
        if restored.getbbox() is None:
            raise CleanupError(
                f"region {region.region_id!r} reinclude box #{index} restores no "
                "cleanup pixels"
            )
        mask = ImageChops.lighter(mask, restored)
    if mask.getbbox() is None:
        raise CleanupError(
            f"region {region.region_id!r} has no cleanup pixels after exclusions"
        )
    return mask


def _normalized_box_mask(size: tuple[int, int], box: NormalizedBox) -> Image.Image:
    mask = Image.new("L", size, 0)
    left, top, right, bottom = normalized_box_pixel_bounds(size, box)
    ImageDraw.Draw(mask).rectangle(
        (left, top, right - 1, bottom - 1),
        fill=255,
    )
    return mask


def _excluded_boxes_mask(size: tuple[int, int], region: CleanupRegion) -> Image.Image:
    excluded = Image.new("L", size, 0)
    for box in region.excluded_boxes:
        excluded = ImageChops.lighter(excluded, _normalized_box_mask(size, box))
    return excluded


def _coerce_cleanup_region(
    region: CleanupRegion | SourcePolygon | Any,
) -> CleanupRegion:
    if isinstance(region, CleanupRegion):
        return region
    return CleanupRegion.from_source(coerce_source_polygon(region))


def _merge_overlapping_cleanup_masks(
    masks: list[Image.Image],
    exclusion_masks: list[Image.Image],
    regions: list[CleanupRegion],
) -> list[tuple[tuple[str, ...], Image.Image, Image.Image]]:
    pending = sorted(
        zip(regions, masks, exclusion_masks, strict=True),
        key=lambda item: item[0].region_id,
    )
    components: list[tuple[tuple[str, ...], Image.Image, Image.Image]] = []
    while pending:
        region, component_mask, component_exclusions = pending.pop(0)
        region_ids = [region.region_id]
        index = 0
        while index < len(pending):
            candidate_region, candidate_mask, candidate_exclusions = pending[index]
            overlap = ImageChops.multiply(component_mask, candidate_mask)
            if overlap.getbbox() is None:
                index += 1
                continue
            pending.pop(index)
            region_ids.append(candidate_region.region_id)
            component_mask = ImageChops.lighter(component_mask, candidate_mask)
            component_exclusions = ImageChops.lighter(
                component_exclusions, candidate_exclusions
            )
            index = 0
        components.append(
            (tuple(sorted(region_ids)), component_mask, component_exclusions)
        )
    return components


def _sample_background(
    source_pixels: np.ndarray,
    hard_mask: Image.Image,
    approved_union: Image.Image,
    exclusion_mask: Image.Image,
    sample_margin_px: int,
    region_id: str,
) -> int | tuple[int, ...]:
    filter_size = sample_margin_px * 2 + 1
    expanded = max_filter_l_mask(hard_mask, filter_size)
    sampling_mask = ImageChops.subtract(
        ImageChops.subtract(expanded, approved_union), exclusion_mask
    )
    selected = np.asarray(sampling_mask, dtype=np.uint8) > 0
    samples = source_pixels[selected]
    if samples.size == 0:
        raise CleanupError(
            f"region {region_id!r} has no unmasked neighboring pixels to sample"
        )
    median = np.median(samples, axis=0)
    if np.ndim(median) == 0:
        return round(float(median))
    return tuple(round(float(channel)) for channel in median)


def _inside_feathered_mask(hard_mask: Image.Image, margin_px: int) -> Image.Image:
    if margin_px == 0:
        return hard_mask
    blurred = hard_mask.filter(ImageFilter.GaussianBlur(radius=margin_px))
    return ImageChops.multiply(blurred, hard_mask)


def _save_png_atomic(image: Image.Image, output_path: Path) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            dir=output_path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        image.save(temporary_path, format="PNG")
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _validate_region_ids(regions: list[CleanupRegion]) -> None:
    seen: set[tuple[int, str]] = set()
    for region in regions:
        key = (region.page_index, region.region_id)
        if key in seen:
            raise CleanupError(
                f"duplicate cleanup region {region.region_id!r} on page {region.page_index}"
            )
        seen.add(key)
