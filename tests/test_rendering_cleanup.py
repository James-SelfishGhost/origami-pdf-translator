from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from origami_pdf.rendering import (
    CleanupConfig,
    NormalizedPoint,
    NormalizedPolygon,
    SourcePolygon,
    clean_page,
)


def rectangle(
    left: float, top: float, right: float, bottom: float
) -> NormalizedPolygon:
    return NormalizedPolygon(
        points=(
            NormalizedPoint(x=left, y=top),
            NormalizedPoint(x=right, y=top),
            NormalizedPoint(x=right, y=bottom),
            NormalizedPoint(x=left, y=bottom),
        )
    )


def test_clean_page_preserves_every_pixel_outside_polygon(tmp_path: Path) -> None:
    source_path = tmp_path / "source.png"
    output_path = tmp_path / "cleaned.png"
    source = np.zeros((60, 80, 3), dtype=np.uint8)
    source[:, :, 0] = np.arange(80, dtype=np.uint8)
    source[:, :, 1] = np.arange(60, dtype=np.uint8)[:, None]
    source[:, :, 2] = 180
    source_image = Image.fromarray(source, mode="RGB")
    ImageDraw.Draw(source_image).rectangle((24, 18, 55, 41), fill=(10, 10, 10))
    source_image.save(source_path)
    region = SourcePolygon(
        region_id="r1", page_index=0, polygon=rectangle(0.30, 0.30, 0.70, 0.70)
    )

    clean_page(
        source_path,
        [region],
        output_path,
        config=CleanupConfig(feather_margin_px=4, sample_margin_px=8),
    )

    before = np.asarray(Image.open(source_path))
    after = np.asarray(Image.open(output_path))
    hard_mask = Image.new("1", (80, 60), 0)
    points = [
        (round(point.x * 79), round(point.y * 59)) for point in region.polygon.points
    ]
    ImageDraw.Draw(hard_mask).polygon(points, fill=1)
    outside = np.asarray(hard_mask) == 0
    assert np.array_equal(before[outside], after[outside])
    assert np.any(before[~outside] != after[~outside])


def test_out_of_bounds_and_degenerate_regions_are_rejected() -> None:
    with pytest.raises(ValidationError, match="normalized"):
        NormalizedPoint(x=1.01, y=0.5)
    with pytest.raises(ValidationError, match="area"):
        NormalizedPolygon(
            points=(
                NormalizedPoint(x=0.1, y=0.1),
                NormalizedPoint(x=0.2, y=0.2),
                NormalizedPoint(x=0.3, y=0.3),
            )
        )
