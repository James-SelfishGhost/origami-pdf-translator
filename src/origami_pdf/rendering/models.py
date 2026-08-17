from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from math import ceil, floor, isfinite
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RenderingModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class NormalizedPoint(RenderingModel):
    x: float
    y: float

    @model_validator(mode="after")
    def validate_coordinates(self) -> NormalizedPoint:
        if not isfinite(self.x) or not isfinite(self.y):
            raise ValueError("polygon coordinates must be finite")
        if not 0.0 <= self.x <= 1.0 or not 0.0 <= self.y <= 1.0:
            raise ValueError("polygon coordinates must be normalized to [0, 1]")
        return self


class NormalizedPolygon(RenderingModel):
    points: tuple[NormalizedPoint, ...]

    @model_validator(mode="after")
    def validate_polygon(self) -> NormalizedPolygon:
        if len(self.points) < 3:
            raise ValueError("a polygon requires at least three points")
        if len({(point.x, point.y) for point in self.points}) < 3:
            raise ValueError("a polygon requires at least three distinct points")
        if abs(_signed_area(self.points)) <= 1e-12:
            raise ValueError("polygon area must be non-zero")
        if _has_self_intersection(self.points):
            raise ValueError("polygon must not self-intersect")
        return self

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        xs = [point.x for point in self.points]
        ys = [point.y for point in self.points]
        return min(xs), min(ys), max(xs), max(ys)

    @classmethod
    def from_value(cls, value: Any) -> NormalizedPolygon:
        if isinstance(value, cls):
            return value
        raw = getattr(value, "points", value)
        points: list[NormalizedPoint] = []
        for point in raw:
            if isinstance(point, NormalizedPoint):
                points.append(point)
            elif isinstance(point, dict):
                points.append(NormalizedPoint.model_validate(point))
            elif hasattr(point, "x") and hasattr(point, "y"):
                points.append(NormalizedPoint(x=float(point.x), y=float(point.y)))
            else:
                x, y = point
                points.append(NormalizedPoint(x=float(x), y=float(y)))
        return cls(points=tuple(points))


class NormalizedBox(RenderingModel):
    left: float
    top: float
    right: float
    bottom: float

    @model_validator(mode="after")
    def validate_box(self) -> NormalizedBox:
        coordinates = (self.left, self.top, self.right, self.bottom)
        if not all(isfinite(value) for value in coordinates):
            raise ValueError("replacement box coordinates must be finite")
        if not all(0.0 <= value <= 1.0 for value in coordinates):
            raise ValueError("replacement box coordinates must be normalized to [0, 1]")
        if self.left >= self.right or self.top >= self.bottom:
            raise ValueError("replacement box must have positive width and height")
        return self


class SourcePolygon(RenderingModel):
    region_id: str = Field(min_length=1)
    page_index: int = Field(ge=0)
    polygon: NormalizedPolygon

    @classmethod
    def from_region(cls, region: Any) -> SourcePolygon:
        return cls(
            region_id=str(region.region_id),
            page_index=int(region.page_index),
            polygon=NormalizedPolygon.from_value(region.polygon),
        )


class ProtectedMarker(RenderingModel):
    token: Literal["◀", "▶"] | None = None
    edge: Literal["leading", "trailing"]
    box: NormalizedBox
    component_bbox_px: tuple[int, int, int, int]
    component_rgb: tuple[int, int, int]
    saturated_pixel_count: int = Field(ge=0)
    component_pixel_count: int = Field(ge=1)
    shape: Literal["left_triangle", "right_triangle", "unclassified"]
    evidence: Literal["matched_token", "image_inferred"]

    @model_validator(mode="after")
    def validate_evidence(self) -> ProtectedMarker:
        if self.evidence == "matched_token" and self.token is None:
            raise ValueError("matched marker evidence requires an arrow token")
        if self.evidence == "image_inferred" and self.token is not None:
            raise ValueError("image-inferred marker evidence cannot infer a token")
        if self.evidence == "image_inferred" and self.saturated_pixel_count == 0:
            raise ValueError("image-inferred marker evidence requires saturated pixels")
        if any(not 0 <= channel <= 255 for channel in self.component_rgb):
            raise ValueError("marker RGB channels must be in [0, 255]")
        return self


class CleanupRegion(RenderingModel):
    """One approved cleanup polygon, the ink it must spare, and the ink it must not.

    ``excluded_boxes`` removes geometry from the polygon mask so its pixels survive
    cleanup. ``reinclude_boxes`` re-enables the *base* polygon mask inside one
    reviewed window of an excluded box, so a glyph sliver trapped by padding can be
    erased while every pixel the exclusion was drawn for stays untouched. A window
    only ever restores pixels the base polygon already owned, so it never widens the
    erased mask.
    """

    region_id: str = Field(min_length=1)
    page_index: int = Field(ge=0)
    polygon: NormalizedPolygon
    excluded_boxes: tuple[NormalizedBox, ...] = ()
    reinclude_boxes: tuple[NormalizedBox, ...] = ()

    @model_validator(mode="after")
    def validate_reinclude_boxes(self) -> CleanupRegion:
        if not self.reinclude_boxes:
            return self
        if not self.excluded_boxes:
            raise ValueError(
                "a cleanup reinclude box requires an excluded box to reopen"
            )
        distinct = {
            (box.left, box.top, box.right, box.bottom) for box in self.reinclude_boxes
        }
        if len(distinct) != len(self.reinclude_boxes):
            raise ValueError("cleanup reinclude boxes must be distinct")
        for index, box in enumerate(self.reinclude_boxes, start=1):
            if not any(
                boxes_overlap(box, excluded) for excluded in self.excluded_boxes
            ):
                raise ValueError(
                    f"cleanup reinclude box #{index} reopens no excluded box"
                )
        return self

    @classmethod
    def from_source(
        cls,
        region: SourcePolygon,
        *,
        excluded_boxes: tuple[NormalizedBox, ...] = (),
        reinclude_boxes: tuple[NormalizedBox, ...] = (),
    ) -> CleanupRegion:
        return cls(
            region_id=region.region_id,
            page_index=region.page_index,
            polygon=region.polygon,
            excluded_boxes=excluded_boxes,
            reinclude_boxes=reinclude_boxes,
        )


class TextPlacement(RenderingModel):
    region_id: str = Field(min_length=1)
    polygon: NormalizedPolygon
    english: str = Field(min_length=1)
    disposition: Literal["translated"] = "translated"
    font_size_pt: float | None = Field(default=None, gt=0)
    alignment: Literal["left", "center", "right"] = "left"
    orientation: Literal["horizontal", "vertical", "unknown"] = "horizontal"
    protected_marker: ProtectedMarker | None = None
    replacement_box_override: NormalizedBox | None = None

    @model_validator(mode="after")
    def validate_english(self) -> TextPlacement:
        if not self.english.strip():
            raise ValueError("placement English text must not be blank")
        return self

    @classmethod
    def from_models(cls, region: Any, result: Any) -> TextPlacement:
        region_id = str(region.region_id)
        result_region_id = str(result.region_id)
        if region_id != result_region_id:
            raise ValueError(
                f"region ID mismatch: source {region_id!r}, translation {result_region_id!r}"
            )
        review = getattr(result, "review", None)
        review_status = getattr(review, "status", None)
        if review_status not in {"accepted", "revised"}:
            if review_status == "needs_review":
                raise ValueError(f"translation for region {region_id!r} needs review")
            raise ValueError(f"translation for region {region_id!r} is not reviewed")
        english = getattr(result, "english", None)
        if english is None:
            raise ValueError("translation result has no English text")
        return cls(
            region_id=region_id,
            polygon=NormalizedPolygon.from_value(region.polygon),
            english=str(english),
            orientation=getattr(region, "orientation", "horizontal"),
        )


class ResolvedTextPlacement(RenderingModel):
    region_id: str = Field(min_length=1)
    polygon: NormalizedPolygon
    english: str = Field(min_length=1)
    disposition: Literal["translated"] = "translated"
    font_size_pt: float = Field(gt=0)
    horizontal_scale_percent: float = Field(default=100.0, ge=50.0, le=100.0)
    placement_strategy: Literal["anchored", "relocated"] = "anchored"
    alignment: Literal["left", "center", "right"]
    orientation: Literal["horizontal", "vertical"]
    rotation_degrees: Literal[0, -90]
    replacement_box: NormalizedBox
    text_rgb: tuple[int, int, int]
    background_rgb: tuple[int, int, int]
    source_height_font_cap_pt: float = Field(ge=6)
    protected_marker: ProtectedMarker | None = None

    @model_validator(mode="after")
    def validate_layout(self) -> ResolvedTextPlacement:
        if not self.english.strip():
            raise ValueError("resolved placement English text must not be blank")
        expected_rotation = -90 if self.orientation == "vertical" else 0
        if self.rotation_degrees != expected_rotation:
            raise ValueError(
                "resolved placement rotation does not match its orientation"
            )
        if any(
            not 0 <= channel <= 255
            for color in (self.text_rgb, self.background_rgb)
            for channel in color
        ):
            raise ValueError("resolved RGB channels must be in [0, 255]")
        return self


class TypesetResult(RenderingModel):
    output_pdf: Path
    placements: tuple[ResolvedTextPlacement, ...]


class Disposition(StrEnum):
    TRANSLATED = "translated"
    PRESERVED = "preserved"
    FALSE_POSITIVE = "false_positive"
    REMOVED = "removed"


class RegionDisposition(RenderingModel):
    region_id: str = Field(min_length=1)
    page_index: int = Field(ge=0)
    disposition: Disposition
    english: str | None = None
    evidence: str | None = None

    @model_validator(mode="after")
    def validate_content(self) -> RegionDisposition:
        if self.disposition is Disposition.TRANSLATED:
            if self.english is None or not self.english.strip():
                raise ValueError("translated regions require non-blank English text")
            if self.evidence is not None:
                raise ValueError(
                    "translated regions cannot carry false-positive evidence"
                )
        elif self.english is not None:
            raise ValueError("only translated regions may carry English text")
        if self.disposition is Disposition.FALSE_POSITIVE:
            if self.evidence is None or not self.evidence.strip():
                raise ValueError("false-positive regions require evidence")
        elif self.evidence is not None:
            raise ValueError("only false-positive regions may carry evidence")
        return self

    @classmethod
    def from_placement(
        cls, placement: TextPlacement, *, page_index: int
    ) -> RegionDisposition:
        return cls(
            region_id=placement.region_id,
            page_index=page_index,
            disposition=Disposition.TRANSLATED,
            english=placement.english,
        )


def coerce_source_polygon(region: SourcePolygon | Any) -> SourcePolygon:
    if isinstance(region, SourcePolygon):
        return region
    return SourcePolygon.from_region(region)


def coerce_text_placement(placement: TextPlacement | Any) -> TextPlacement:
    if isinstance(placement, TextPlacement):
        return placement
    return TextPlacement(
        region_id=str(placement.region_id),
        polygon=NormalizedPolygon.from_value(placement.polygon),
        english=str(placement.english),
        disposition=getattr(placement, "disposition", "translated"),
        font_size_pt=getattr(placement, "font_size_pt", None),
        alignment=getattr(placement, "alignment", "left"),
        orientation=getattr(placement, "orientation", "horizontal"),
        protected_marker=getattr(placement, "protected_marker", None),
        replacement_box_override=getattr(placement, "replacement_box_override", None),
    )


def _signed_area(points: Sequence[NormalizedPoint]) -> float:
    return 0.5 * sum(
        first.x * second.y - second.x * first.y
        for first, second in zip(points, (*points[1:], points[0]), strict=True)
    )


def boxes_overlap(first: NormalizedBox, second: NormalizedBox) -> bool:
    """Report whether two normalized boxes share area; touching edges do not."""

    return (
        first.left < second.right
        and second.left < first.right
        and first.top < second.bottom
        and second.top < first.bottom
    )


def normalized_box_polygon(box: NormalizedBox) -> NormalizedPolygon:
    """Trace one normalized box as its equivalent clockwise rectangle polygon."""

    return NormalizedPolygon(
        points=(
            NormalizedPoint(x=box.left, y=box.top),
            NormalizedPoint(x=box.right, y=box.top),
            NormalizedPoint(x=box.right, y=box.bottom),
            NormalizedPoint(x=box.left, y=box.bottom),
        )
    )


def normalized_box_pixel_bounds(
    size: tuple[int, int], box: NormalizedBox
) -> tuple[int, int, int, int]:
    width, height = size

    def floor_edge(value: float) -> int:
        nearest = round(value)
        return nearest if abs(value - nearest) <= 1e-7 else floor(value)

    def ceil_edge(value: float) -> int:
        nearest = round(value)
        return nearest if abs(value - nearest) <= 1e-7 else ceil(value)

    return (
        max(0, floor_edge(box.left * width)),
        max(0, floor_edge(box.top * height)),
        min(width, ceil_edge(box.right * width)),
        min(height, ceil_edge(box.bottom * height)),
    )


def _orientation(
    first: NormalizedPoint, second: NormalizedPoint, third: NormalizedPoint
) -> float:
    return (second.x - first.x) * (third.y - first.y) - (second.y - first.y) * (
        third.x - first.x
    )


def _on_segment(
    first: NormalizedPoint, point: NormalizedPoint, second: NormalizedPoint
) -> bool:
    epsilon = 1e-12
    return (
        min(first.x, second.x) - epsilon <= point.x <= max(first.x, second.x) + epsilon
        and min(first.y, second.y) - epsilon
        <= point.y
        <= max(first.y, second.y) + epsilon
        and abs(_orientation(first, second, point)) <= epsilon
    )


def _segments_intersect(
    first: NormalizedPoint,
    second: NormalizedPoint,
    third: NormalizedPoint,
    fourth: NormalizedPoint,
) -> bool:
    o1 = _orientation(first, second, third)
    o2 = _orientation(first, second, fourth)
    o3 = _orientation(third, fourth, first)
    o4 = _orientation(third, fourth, second)
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    return (
        (abs(o1) <= 1e-12 and _on_segment(first, third, second))
        or (abs(o2) <= 1e-12 and _on_segment(first, fourth, second))
        or (abs(o3) <= 1e-12 and _on_segment(third, first, fourth))
        or (abs(o4) <= 1e-12 and _on_segment(third, second, fourth))
    )


def _has_self_intersection(points: Sequence[NormalizedPoint]) -> bool:
    edge_count = len(points)
    for first_index in range(edge_count):
        first_next = (first_index + 1) % edge_count
        for second_index in range(first_index + 1, edge_count):
            second_next = (second_index + 1) % edge_count
            if first_index in (second_index, second_next) or first_next in (
                second_index,
                second_next,
            ):
                continue
            if _segments_intersect(
                points[first_index],
                points[first_next],
                points[second_index],
                points[second_next],
            ):
                return True
    return False
