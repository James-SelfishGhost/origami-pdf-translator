from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from origami_pdf.rendering import (
    CleanupConfig,
    CleanupError,
    NormalizedPoint,
    NormalizedPolygon,
    SourcePolygon,
    clean_page,
)
from origami_pdf.rendering.models import CleanupRegion, NormalizedBox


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


def test_excluded_marker_pixels_do_not_bias_cleanup_background(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "marker-source.png"
    output_path = tmp_path / "marker-cleaned.png"
    background = (230, 232, 234)
    source = Image.new("RGB", (40, 20), background)
    draw = ImageDraw.Draw(source)
    draw.rectangle((10, 8, 14, 11), fill=(5, 5, 5))
    draw.rectangle((15, 3, 20, 16), fill=(130, 25, 40))
    source.save(source_path)
    source_region = SourcePolygon(
        region_id="mixed",
        page_index=0,
        polygon=rectangle(10 / 39, 8 / 19, 14 / 39, 11 / 19),
    )
    marker_box = NormalizedBox(
        left=15 / 40,
        top=3 / 20,
        right=21 / 40,
        bottom=17 / 20,
    )
    cleanup_region = CleanupRegion.from_source(
        source_region, excluded_boxes=(marker_box,)
    )

    clean_page(
        source_path,
        [cleanup_region],
        output_path,
        config=CleanupConfig(feather_margin_px=0, sample_margin_px=5),
    )

    cleaned = Image.open(output_path).convert("RGB")
    assert cleaned.getpixel((12, 9)) == background
    assert cleaned.crop((15, 3, 21, 17)).tobytes() == source.crop(
        (15, 3, 21, 17)
    ).tobytes()


def test_exclusions_covering_entire_sampling_ring_raise_existing_error(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "no-sample-source.png"
    output_path = tmp_path / "no-sample-cleaned.png"
    Image.new("RGB", (20, 20), "white").save(source_path)
    source_region = SourcePolygon(
        region_id="enclosed",
        page_index=0,
        polygon=rectangle(0.4, 0.4, 0.6, 0.6),
    )
    exclusions = (
        NormalizedBox(left=0.0, top=0.0, right=1.0, bottom=0.4),
        NormalizedBox(left=0.0, top=0.6, right=1.0, bottom=1.0),
        NormalizedBox(left=0.0, top=0.4, right=0.4, bottom=0.6),
        NormalizedBox(left=0.6, top=0.4, right=1.0, bottom=0.6),
    )

    with pytest.raises(CleanupError, match="no unmasked neighboring pixels"):
        clean_page(
            source_path,
            [CleanupRegion.from_source(source_region, excluded_boxes=exclusions)],
            output_path,
            config=CleanupConfig(feather_margin_px=0, sample_margin_px=2),
        )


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
