from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .models import BackendMetadata, OCRPage, OCRRegion, Orientation, Polygon


@runtime_checkable
class _FloatLike(Protocol):
    def __float__(self) -> float: ...


@dataclass(frozen=True, slots=True)
class RawRegion:
    polygon: Polygon
    text: str
    confidence: float | None = None
    orientation: Orientation = "unknown"
    provider_order: int | None = None
    provider_suborder: int = 0
    kind: str = "text"


def value(record: object, name: str, default: Any = None) -> Any:
    """Read a documented result field from either an object or JSON mapping."""

    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


def orientation(value_: object) -> Orientation:
    if not isinstance(value_, str):
        return "unknown"
    normalized = value_.strip().lower().replace("-", "_")
    if normalized in {"horizontal", "horizontal_text", "ltr"}:
        return "horizontal"
    if normalized in {"vertical", "vertical_text", "ttb"}:
        return "vertical"
    return "unknown"


def confidence(value_: object) -> float | None:
    if isinstance(value_, bool) or not isinstance(value_, (int, float, _FloatLike)):
        return None
    try:
        parsed = float(value_)
    except (TypeError, ValueError):
        return None
    if 0.0 <= parsed <= 1.0:
        return parsed
    return None


def _bounds(polygon: Polygon) -> tuple[float, float, float, float]:
    xs = tuple(point[0] for point in polygon)
    ys = tuple(point[1] for point in polygon)
    return min(xs), min(ys), max(xs), max(ys)


def _spatial_key(region: RawRegion) -> tuple[float, float, float]:
    left, top, right, bottom = _bounds(region.polygon)
    if region.orientation == "vertical":
        return (-right, top, left)
    return (top, left, bottom)


def build_page(
    *,
    page_index: int,
    document_id: str,
    source_image_sha256: str,
    width_px: int,
    height_px: int,
    raw_regions: list[RawRegion],
    backend: BackendMetadata,
) -> OCRPage:
    """Apply deterministic provider-order/spatial-order normalization."""

    if raw_regions and all(region.provider_order is not None for region in raw_regions):
        ordered = sorted(
            enumerate(raw_regions),
            key=lambda item: (
                item[1].provider_order,
                item[1].provider_suborder,
                *_spatial_key(item[1]),
                item[0],
            ),
        )
    else:
        ordered = sorted(
            enumerate(raw_regions),
            key=lambda item: (*_spatial_key(item[1]), item[0]),
        )

    regions = tuple(
        OCRRegion(
            region_id=f"p{page_index:04d}-r{reading_order:04d}",
            page_index=page_index,
            polygon=region.polygon,
            text=region.text,
            confidence=region.confidence,
            orientation=region.orientation,
            reading_order=reading_order,
            kind=region.kind,
            backend=backend,
        )
        for reading_order, (_, region) in enumerate(ordered)
    )
    return OCRPage(
        document_id=document_id,
        source_image_sha256=source_image_sha256,
        page_index=page_index,
        width_px=width_px,
        height_px=height_px,
        regions=regions,
        backend=backend,
    )
