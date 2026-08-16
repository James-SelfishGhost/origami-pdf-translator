from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from math import isfinite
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


class TextPlacement(RenderingModel):
    region_id: str = Field(min_length=1)
    polygon: NormalizedPolygon
    english: str = Field(min_length=1)
    disposition: Literal["translated"] = "translated"
    font_size_pt: float | None = Field(default=None, gt=0)
    alignment: Literal["left", "center", "right"] = "left"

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
        )


class Disposition(StrEnum):
    TRANSLATED = "translated"
    PRESERVED = "preserved"
    REMOVED = "removed"


class RegionDisposition(RenderingModel):
    region_id: str = Field(min_length=1)
    page_index: int = Field(ge=0)
    disposition: Disposition
    english: str | None = None

    @model_validator(mode="after")
    def validate_english(self) -> RegionDisposition:
        if self.disposition is Disposition.TRANSLATED:
            if self.english is None or not self.english.strip():
                raise ValueError("translated regions require non-blank English text")
        elif self.english is not None:
            raise ValueError("only translated regions may carry English text")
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
    )


def _signed_area(points: Sequence[NormalizedPoint]) -> float:
    return 0.5 * sum(
        first.x * second.y - second.x * first.y
        for first, second in zip(points, (*points[1:], points[0]), strict=True)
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
