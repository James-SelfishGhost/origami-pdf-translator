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
from origami_pdf.rendering.cleanup import _cleanup_mask, cleanup_polygon_mask
from origami_pdf.rendering.models import (
    CleanupRegion,
    NormalizedBox,
    normalized_box_pixel_bounds,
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


def test_cleanup_polygon_mask_uses_normalized_image_boundaries() -> None:
    mask = cleanup_polygon_mask((10, 10), rectangle(0.2, 0.3, 0.5, 0.6))

    assert mask.getbbox() == (2, 3, 6, 7)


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
    hard_mask = cleanup_polygon_mask((80, 60), region.polygon)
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
    assert (
        cleaned.crop((15, 3, 21, 17)).tobytes()
        == source.crop((15, 3, 21, 17)).tobytes()
    )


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


@pytest.mark.parametrize(
    "second_top",
    (10 / 19, 7 / 19),
    ids=("one-row-overlap", "substantial-overlap"),
)
def test_overlapping_cleanup_masks_merge_deterministically(
    tmp_path: Path, second_top: float
) -> None:
    source_path = tmp_path / "overlap-source.png"
    forward_path = tmp_path / "overlap-forward.png"
    reversed_path = tmp_path / "overlap-reversed.png"
    source_pixels = np.empty((20, 40, 3), dtype=np.uint8)
    source_pixels[:, :, 0] = np.arange(40, dtype=np.uint8)
    source_pixels[:, :, 1] = np.arange(20, dtype=np.uint8)[:, None]
    source_pixels[:, :, 2] = 200
    source_image = Image.fromarray(source_pixels, mode="RGB")
    first = CleanupRegion.from_source(
        SourcePolygon(
            region_id="first",
            page_index=0,
            polygon=rectangle(8 / 39, 4 / 19, 22 / 39, 10 / 19),
        )
    )
    second = CleanupRegion.from_source(
        SourcePolygon(
            region_id="second",
            page_index=0,
            polygon=rectangle(15 / 39, second_top, 29 / 39, 15 / 19),
        )
    )
    source_image.save(source_path)
    config = CleanupConfig(feather_margin_px=0, sample_margin_px=3)

    clean_page(source_path, [first, second], forward_path, config=config)
    clean_page(source_path, [second, first], reversed_path, config=config)

    assert forward_path.read_bytes() == reversed_path.read_bytes()
    cleaned_pixels = np.asarray(Image.open(forward_path))
    effective_union = np.logical_or(
        np.asarray(_cleanup_mask(source_image.size, first), dtype=np.uint8) > 0,
        np.asarray(_cleanup_mask(source_image.size, second), dtype=np.uint8) > 0,
    )
    assert np.array_equal(
        source_pixels[~effective_union], cleaned_pixels[~effective_union]
    )
    assert np.unique(cleaned_pixels[effective_union], axis=0).shape == (1, 3)


def test_overlapping_cleanup_component_preserves_exclusion(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "excluded-overlap-source.png"
    output_path = tmp_path / "excluded-overlap-cleaned.png"
    source = Image.new("RGB", (60, 30), (240, 240, 240))
    first_source = SourcePolygon(
        region_id="first",
        page_index=0,
        polygon=rectangle(5 / 59, 5 / 29, 35 / 59, 24 / 29),
    )
    second = CleanupRegion.from_source(
        SourcePolygon(
            region_id="second",
            page_index=0,
            polygon=rectangle(25 / 59, 8 / 29, 50 / 59, 21 / 29),
        )
    )
    exclusion = NormalizedBox(
        left=8 / 60,
        top=8 / 30,
        right=23 / 60,
        bottom=21 / 30,
    )
    first = CleanupRegion.from_source(
        first_source,
        excluded_boxes=(exclusion,),
    )
    for region in (first, second):
        source.paste((20, 20, 20), mask=_cleanup_mask(source.size, region))
    ImageDraw.Draw(source).rectangle((8, 8, 22, 20), fill=(180, 20, 40))
    source.save(source_path)

    clean_page(
        source_path,
        [first, second],
        output_path,
        config=CleanupConfig(feather_margin_px=0, sample_margin_px=3),
    )

    cleaned = Image.open(output_path).convert("RGB")
    assert (
        cleaned.crop((8, 8, 23, 21)).tobytes() == source.crop((8, 8, 23, 21)).tobytes()
    )
    assert cleaned.getpixel((30, 10)) == (240, 240, 240)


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


# Measured source page 10, region p0009-r0022 ("紙を引き出す"), canonical 2026x2992
# raster. Automatic detection protects the trailing left_triangle marker with a
# padded box [319, 2647, 341, 2664] around its exact component pixels
# [321, 2649, 339, 2662]. That padding also traps a 21-pixel tip of the final す at
# [319, 2662, 330, 2664]: inside the padding, strictly outside the component.
PAGE10_SIZE = (2026, 2992)
PAGE10_REGION_POLYGON = (
    0.05873642645607108,
    0.8856951871657754,
    0.16337611056268508,
    0.9004010695187166,
)
PAGE10_MARKER_BOX = NormalizedBox(
    left=0.15745310957551825,
    top=0.8846925133689839,
    right=0.16831194471865746,
    bottom=0.8903743315508021,
)
PAGE10_COMPONENT_PX = (321, 2649, 339, 2662)
PAGE10_WINDOW = NormalizedBox(
    left=0.15745310957551825,
    top=0.8897058823529411,
    right=0.16288252714708787,
    bottom=0.8903743315508021,
)
PAGE10_WINDOW_PX = (319, 2662, 330, 2664)
PAGE10_SLIVER_PIXELS = tuple(
    [(column, 2662) for column in range(319, 330)]
    + [(column, 2663) for column in range(319, 329)]
)
PAGE10_BODY_ROWS = (2652, 2693)
PAGE10_BODY_COLUMNS = (119, 319)
PAGE_WHITE = (250, 248, 240)
PAGE_INK = (24, 22, 20)
MARKER_RGB = (150, 80, 60)


def build_page10_marker_source(path: Path) -> Image.Image:
    """Draw the measured page-10 geometry: body ink, marker triangle, glyph tip."""

    pixels = np.full((PAGE10_SIZE[1], PAGE10_SIZE[0], 3), PAGE_WHITE, dtype=np.uint8)
    pixels[
        PAGE10_BODY_ROWS[0] : PAGE10_BODY_ROWS[1],
        PAGE10_BODY_COLUMNS[0] : PAGE10_BODY_COLUMNS[1],
    ] = PAGE_INK
    for row in range(PAGE10_COMPONENT_PX[1], PAGE10_COMPONENT_PX[3]):
        distance = abs(row - 2655)
        pixels[row, 321 + (17 * distance) // 6 : PAGE10_COMPONENT_PX[2]] = MARKER_RGB
    for column, row in PAGE10_SLIVER_PIXELS:
        pixels[row, column] = PAGE_INK
    image = Image.fromarray(pixels, mode="RGB")
    image.save(path)
    return image


def page10_region() -> SourcePolygon:
    return SourcePolygon(
        region_id="p0009-r0022",
        page_index=0,
        polygon=rectangle(*PAGE10_REGION_POLYGON),
    )


def test_reviewed_reinclude_window_erases_only_the_trapped_glyph_sliver(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "page10-source.png"
    source = build_page10_marker_source(source_path)
    region = page10_region()
    config = CleanupConfig(feather_margin_px=0, sample_margin_px=2)

    trapped_path = tmp_path / "page10-trapped.png"
    clean_page(
        source_path,
        [CleanupRegion.from_source(region, excluded_boxes=(PAGE10_MARKER_BOX,))],
        trapped_path,
        config=config,
    )
    before = np.asarray(source)
    with Image.open(trapped_path) as opened:
        trapped = np.asarray(opened.convert("RGB"))
    # Padding alone traps the glyph tip: all 21 pixels survive the cleanup pass.
    assert all(
        tuple(trapped[row, column]) == PAGE_INK for column, row in PAGE10_SLIVER_PIXELS
    )

    reopened_path = tmp_path / "page10-reopened.png"
    clean_page(
        source_path,
        [
            CleanupRegion.from_source(
                region,
                excluded_boxes=(PAGE10_MARKER_BOX,),
                reinclude_boxes=(PAGE10_WINDOW,),
            )
        ],
        reopened_path,
        config=config,
    )
    with Image.open(reopened_path) as opened:
        reopened_rgb = opened.convert("RGB")
        reopened = np.asarray(reopened_rgb)
        # Every marker component pixel is byte-identical to the source scan.
        assert (
            reopened_rgb.crop(PAGE10_COMPONENT_PX).tobytes()
            == source.crop(PAGE10_COMPONENT_PX).tobytes()
        )

    changed = np.any(before != reopened, axis=2)
    padding = normalized_box_pixel_bounds(PAGE10_SIZE, PAGE10_MARKER_BOX)
    changed_in_padding = {
        (int(column) + padding[0], int(row) + padding[1])
        for row, column in np.argwhere(
            changed[padding[1] : padding[3], padding[0] : padding[2]]
        )
    }
    assert changed_in_padding == set(PAGE10_SLIVER_PIXELS)
    assert len(changed_in_padding) == 21
    assert all(
        tuple(reopened[row, column]) == PAGE_WHITE
        for column, row in PAGE10_SLIVER_PIXELS
    )
    body = reopened[
        PAGE10_BODY_ROWS[0] : PAGE10_BODY_ROWS[1],
        PAGE10_BODY_COLUMNS[0] : PAGE10_BODY_COLUMNS[1],
    ]
    assert np.array_equal(body, np.full(body.shape, PAGE_WHITE, dtype=np.uint8))
    assert int(changed.sum()) == body.shape[0] * body.shape[1] + 21


def test_reinclude_window_authorizes_only_its_own_pixels_in_the_cleanup_mask() -> None:
    authorized = (
        np.asarray(
            _cleanup_mask(
                PAGE10_SIZE,
                CleanupRegion.from_source(
                    page10_region(),
                    excluded_boxes=(PAGE10_MARKER_BOX,),
                    reinclude_boxes=(PAGE10_WINDOW,),
                ),
            )
        )
        > 0
    )
    left, top, right, bottom = PAGE10_WINDOW_PX
    assert authorized[top:bottom, left:right].all()
    padding = normalized_box_pixel_bounds(PAGE10_SIZE, PAGE10_MARKER_BOX)
    inside_padding = authorized[padding[1] : padding[3], padding[0] : padding[2]].copy()
    inside_padding[
        top - padding[1] : bottom - padding[1], left - padding[0] : right - padding[0]
    ] = False
    assert not inside_padding.any()
    assert not authorized[
        PAGE10_COMPONENT_PX[1] : PAGE10_COMPONENT_PX[3],
        PAGE10_COMPONENT_PX[0] : PAGE10_COMPONENT_PX[2],
    ].any()
    assert authorized[
        PAGE10_BODY_ROWS[0] : PAGE10_BODY_ROWS[1],
        PAGE10_BODY_COLUMNS[0] : PAGE10_BODY_COLUMNS[1],
    ].all()


def test_reinclude_boxes_are_rejected_when_they_reopen_nothing(tmp_path: Path) -> None:
    region = page10_region()
    with pytest.raises(ValidationError, match="requires an excluded box"):
        CleanupRegion.from_source(region, reinclude_boxes=(PAGE10_WINDOW,))
    with pytest.raises(ValidationError, match="reopens no excluded box"):
        CleanupRegion.from_source(
            region,
            excluded_boxes=(
                NormalizedBox(left=0.06, top=0.886, right=0.08, bottom=0.9),
            ),
            reinclude_boxes=(PAGE10_WINDOW,),
        )
    with pytest.raises(ValidationError, match="reinclude boxes must be distinct"):
        CleanupRegion.from_source(
            region,
            excluded_boxes=(PAGE10_MARKER_BOX,),
            reinclude_boxes=(PAGE10_WINDOW, PAGE10_WINDOW),
        )

    source_path = tmp_path / "page10-source.png"
    build_page10_marker_source(source_path)
    # This window reopens only padding the cleanup polygon never owned.
    outside_polygon = NormalizedBox(
        left=332 / PAGE10_SIZE[0],
        top=2662 / PAGE10_SIZE[1],
        right=341 / PAGE10_SIZE[0],
        bottom=2664 / PAGE10_SIZE[1],
    )
    with pytest.raises(CleanupError, match="restores no cleanup pixels"):
        clean_page(
            source_path,
            [
                CleanupRegion.from_source(
                    region,
                    excluded_boxes=(PAGE10_MARKER_BOX,),
                    reinclude_boxes=(outside_polygon,),
                )
            ],
            tmp_path / "page10-nothing.png",
            config=CleanupConfig(feather_margin_px=0, sample_margin_px=2),
        )
