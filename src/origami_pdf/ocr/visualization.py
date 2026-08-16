"""Deterministic per-page comparison overlays for OCR bakeoffs."""

from __future__ import annotations

import io
from collections.abc import Mapping
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ..manifest import atomic_write_bytes
from .models import OCRPage

_HEADER_HEIGHT = 28
_PANEL_GAP = 4
_POLYGON_WIDTH = 3
_HEADER_BACKGROUND = (17, 17, 17)
_HEADER_TEXT = (255, 255, 255)
_GAP_COLOR = (200, 200, 200)
_BACKEND_COLORS: tuple[tuple[int, int, int], ...] = (
    (214, 40, 40),
    (0, 95, 190),
    (0, 135, 62),
    (170, 51, 190),
    (200, 120, 0),
    (0, 150, 160),
)


def backend_color(position: int) -> tuple[int, int, int]:
    """Return the stable overlay color for the backend at a given position."""

    if position < 0:
        raise ValueError("backend position must be 0 or greater")
    return _BACKEND_COLORS[position % len(_BACKEND_COLORS)]


def _backend_panel(
    original: Image.Image,
    page: OCRPage,
    color: tuple[int, int, int],
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> Image.Image:
    panel = original.copy()
    draw = ImageDraw.Draw(panel)
    for region in page.regions:
        points = [
            (x * panel.width, y * panel.height) for x, y in region.polygon
        ]
        draw.polygon(points, outline=color, width=_POLYGON_WIDTH)
        left = min(x for x, _ in points)
        top = min(y for _, y in points)
        draw.text((left + 2.0, top + 2.0), region.region_id, fill=color, font=font)
    return panel


def render_page_comparison(
    image: Path,
    pages: Mapping[str, OCRPage],
    output: Path,
) -> None:
    """Compose the original page beside one overlay panel per backend.

    The first panel keeps every original pixel untouched; each subsequent
    panel copies the original and draws that backend's normalized region
    polygons and region IDs in a stable per-position color. The composition
    is deterministic for identical inputs.
    """

    if not pages:
        raise ValueError("at least one backend page is required for a comparison")
    with Image.open(Path(image)) as source:
        original = source.convert("RGB")
    font = ImageFont.load_default()
    panels: list[tuple[str, Image.Image]] = [("original", original)]
    for position, (label, page) in enumerate(pages.items()):
        panels.append(
            (label, _backend_panel(original, page, backend_color(position), font))
        )

    width = original.width * len(panels) + _PANEL_GAP * (len(panels) - 1)
    height = _HEADER_HEIGHT + original.height
    canvas = Image.new("RGB", (width, height), _GAP_COLOR)
    draw = ImageDraw.Draw(canvas)
    for position, (label, panel) in enumerate(panels):
        left = position * (original.width + _PANEL_GAP)
        draw.rectangle(
            (left, 0, left + original.width - 1, _HEADER_HEIGHT - 1),
            fill=_HEADER_BACKGROUND,
        )
        draw.text((left + 8, 7), label, fill=_HEADER_TEXT, font=font)
        canvas.paste(panel, (left, _HEADER_HEIGHT))

    encoded = io.BytesIO()
    canvas.save(encoded, format="PNG", optimize=False, compress_level=9)
    atomic_write_bytes(Path(output), encoded.getvalue())
