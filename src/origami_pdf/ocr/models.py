from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..manifest import Sha256

Point = tuple[float, float]
Polygon = tuple[Point, ...]
Orientation = Literal["horizontal", "vertical", "unknown"]
MetadataValue = str | int | float | bool | None


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class ModelWeightFile(_StrictModel):
    """One file inside a model-weight cache, with exact size and digest."""

    relpath: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    sha256: Sha256


class ModelWeight(_StrictModel):
    """Post-load model-cache or concrete runtime-file provenance."""

    name: str = Field(min_length=1)
    repo_id: str | None = None
    revision: str | None = None
    source: str = Field(min_length=1)
    license: str | None = None
    cache_path: str = Field(min_length=1)
    files: tuple[ModelWeightFile, ...] = Field(min_length=1)


class BackendMetadata(_StrictModel):
    """Identifies the implementation that produced an OCR artifact."""

    name: str = Field(min_length=1)
    version: str | None = None
    device: str = Field(default="cpu", min_length=1)
    details: dict[str, MetadataValue] = Field(default_factory=dict)
    weights: tuple[ModelWeight, ...] = ()


def _signed_area(polygon: Polygon) -> float:
    return 0.5 * sum(
        x1 * y2 - x2 * y1
        for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1], strict=True)
    )


def canonicalize_polygon(points: Polygon) -> Polygon:
    """Return a deterministic clockwise polygon beginning at its top-left point.

    Coordinates use the image convention: x grows rightward and y grows downward.
    Consequently, a visually clockwise polygon has a positive signed area.
    """

    if len(points) < 3:
        raise ValueError("polygon must contain at least three points")
    if any(not math.isfinite(value) for point in points for value in point):
        raise ValueError("polygon coordinates must be finite")
    if any(value < 0.0 or value > 1.0 for point in points for value in point):
        raise ValueError(
            "polygon coordinates must be normalized to the inclusive range [0, 1]"
        )
    if len(set(points)) < 3:
        raise ValueError("polygon must contain at least three distinct points")

    center_x = sum(point[0] for point in points) / len(points)
    center_y = sum(point[1] for point in points) / len(points)
    ordered = tuple(
        sorted(
            points,
            key=lambda point: math.atan2(point[1] - center_y, point[0] - center_x),
        )
    )
    if _signed_area(ordered) < 0:
        ordered = tuple(reversed(ordered))
    start = min(
        range(len(ordered)), key=lambda index: (ordered[index][1], ordered[index][0])
    )
    ordered = ordered[start:] + ordered[:start]
    if abs(_signed_area(ordered)) <= 1e-12:
        raise ValueError("polygon must enclose a non-zero area")
    return ordered


def normalize_polygon(
    points: list[list[float]]
    | list[tuple[float, float]]
    | tuple[tuple[float, float], ...],
    *,
    width_px: int,
    height_px: int,
) -> Polygon:
    """Convert pixel-space points to normalized top-left image coordinates."""

    if width_px <= 0 or height_px <= 0:
        raise ValueError("image width and height must be positive")
    try:
        if any(len(point) != 2 for point in points):
            raise ValueError
        normalized = tuple(
            (float(point[0]) / width_px, float(point[1]) / height_px)
            for point in points
        )
    except (IndexError, TypeError, ValueError) as error:
        raise ValueError("polygon points must be numeric [x, y] pairs") from error
    return canonicalize_polygon(normalized)


def normalize_box(
    box: list[float] | tuple[float, float, float, float],
    *,
    width_px: int,
    height_px: int,
) -> Polygon:
    """Convert [x1, y1, x2, y2] pixels to a normalized rectangle."""

    if len(box) != 4:
        raise ValueError("bounding box must contain [x1, y1, x2, y2]")
    x1, y1, x2, y2 = (float(value) for value in box)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bounding box must have x2 > x1 and y2 > y1")
    return normalize_polygon(
        [(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
        width_px=width_px,
        height_px=height_px,
    )


class OCRRegion(_StrictModel):
    region_id: str = Field(min_length=1)
    page_index: int = Field(ge=0)
    polygon: Polygon
    text: str = Field(max_length=20_000)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    orientation: Orientation = "unknown"
    reading_order: int = Field(ge=0)
    kind: str = Field(default="text", min_length=1, max_length=128)
    backend: BackendMetadata

    @field_validator("polygon")
    @classmethod
    def validate_polygon(cls, polygon: Polygon) -> Polygon:
        if len(polygon) > 64:
            raise ValueError("polygon may contain at most 64 points")
        return canonicalize_polygon(polygon)


class OCRPage(_StrictModel):
    document_id: Sha256
    source_image_sha256: Sha256
    page_index: int = Field(ge=0)
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    regions: tuple[OCRRegion, ...] = Field(default=(), max_length=1_024)
    backend: BackendMetadata

    @model_validator(mode="after")
    def validate_regions(self) -> OCRPage:
        if any(region.page_index != self.page_index for region in self.regions):
            raise ValueError("every region page_index must match its OCR page")
        region_ids = [region.region_id for region in self.regions]
        if len(region_ids) != len(set(region_ids)):
            raise ValueError("region_id values must be unique within a page")
        reading_orders = [region.reading_order for region in self.regions]
        if len(reading_orders) != len(set(reading_orders)):
            raise ValueError("reading_order values must be unique within a page")
        if reading_orders != sorted(reading_orders):
            raise ValueError("regions must be stored in reading order")
        return self
