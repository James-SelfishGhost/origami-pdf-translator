from itertools import product
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageOps

import origami_pdf.rendering.audit as audit_module
import origami_pdf.rendering.typeset as typeset_module
from origami_pdf.rendering._mask_filter import max_filter_l_mask
from origami_pdf.rendering.cleanup import _cleanup_mask, _sample_background
from origami_pdf.rendering.models import (
    CleanupRegion,
    NormalizedBox,
    NormalizedPoint,
    NormalizedPolygon,
    TextPlacement,
)
from origami_pdf.rendering.typeset import TypesetConfig


def _full_frame_max_filter(mask: Image.Image, size: int) -> Image.Image:
    width, height = mask.size
    rank_filter = ImageFilter.MaxFilter(size)
    if width >= size and height >= size:
        return mask.filter(rank_filter)

    radius = size // 2
    padded = ImageOps.expand(mask, border=radius, fill=0)
    return padded.filter(rank_filter).crop(
        (radius, radius, radius + width, radius + height)
    )


def _assert_matches_full_frame(mask: Image.Image, size: int) -> None:
    expected = _full_frame_max_filter(mask, size)
    actual = max_filter_l_mask(mask, size)
    assert actual.mode == expected.mode == "L"
    assert actual.size == expected.size
    assert actual.tobytes() == expected.tobytes()


def _rectangle(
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


def test_roi_max_filter_exhaustively_matches_small_binary_images() -> None:
    for width, height in product(range(1, 4), repeat=2):
        pixel_count = width * height
        for bits in range(1 << pixel_count):
            pixels = bytes(
                255 if bits & (1 << index) else 0 for index in range(pixel_count)
            )
            mask = Image.frombytes("L", (width, height), pixels)
            for size in (1, 3, 5, 7):
                _assert_matches_full_frame(mask, size)


def test_roi_max_filter_matches_deterministic_random_masks() -> None:
    random = np.random.default_rng(0xD11A7E)
    for width, height in ((1, 1), (1, 19), (23, 1), (17, 13), (61, 37)):
        for _ in range(4):
            grayscale = random.integers(0, 256, (height, width), dtype=np.uint8)
            binary = (random.random((height, width)) < 0.08).astype(np.uint8) * 255
            for pixels in (grayscale, binary):
                mask = Image.fromarray(pixels, mode="L")
                for size in (1, 3, 5, 9, 25):
                    _assert_matches_full_frame(mask, size)


def test_roi_max_filter_preserves_halo_at_edges_corners_and_between_components() -> (
    None
):
    _assert_matches_full_frame(Image.new("L", (31, 23), 0), 25)

    mask = Image.new("L", (31, 23), 0)
    for coordinate, value in (
        ((0, 0), 17),
        ((30, 0), 63),
        ((0, 22), 129),
        ((30, 22), 255),
        ((15, 0), 91),
        ((0, 11), 33),
        ((7, 8), 201),
        ((23, 14), 117),
    ):
        mask.putpixel(coordinate, value)

    for size in (3, 7, 25, 35):
        _assert_matches_full_frame(mask, size)

    isolated = Image.new("L", (11, 9), 0)
    isolated.putpixel((5, 4), 255)
    dilated = max_filter_l_mask(isolated, 5)
    assert dilated.getbbox() == (3, 2, 8, 7)
    assert dilated.getpixel((3, 2)) == 255
    assert dilated.getpixel((2, 2)) == 0


def test_roi_max_filter_matches_production_polygons_exclusions_and_reincludes() -> None:
    cleanup_region = CleanupRegion(
        region_id="production-shape",
        page_index=0,
        polygon=NormalizedPolygon(
            points=(
                NormalizedPoint(x=0.00, y=0.12),
                NormalizedPoint(x=0.73, y=0.03),
                NormalizedPoint(x=0.91, y=0.56),
                NormalizedPoint(x=0.66, y=0.94),
                NormalizedPoint(x=0.04, y=0.82),
            )
        ),
        excluded_boxes=(
            NormalizedBox(left=0.31, top=0.0, right=0.36, bottom=1.0),
            NormalizedBox(left=0.67, top=0.42, right=0.78, bottom=0.61),
        ),
        reinclude_boxes=(NormalizedBox(left=0.32, top=0.47, right=0.35, bottom=0.53),),
    )
    cleanup_mask = _cleanup_mask((180, 120), cleanup_region)

    polygon_mask = Image.new("L", (180, 120), 0)
    draw = ImageDraw.Draw(polygon_mask)
    draw.polygon(((0, 0), (28, 3), (19, 31), (0, 22)), fill=255)
    draw.polygon(((91, 47), (118, 35), (139, 64), (103, 76)), fill=255)
    draw.polygon(((154, 92), (179, 83), (179, 119), (147, 119)), fill=255)

    for mask in (cleanup_mask, polygon_mask):
        for size in (3, 25):
            _assert_matches_full_frame(mask, size)


@pytest.mark.parametrize("size", [0, 2, 4, -3])
def test_roi_max_filter_rejects_invalid_sizes(size: int) -> None:
    with pytest.raises(ValueError, match="positive odd"):
        max_filter_l_mask(Image.new("L", (3, 3), 0), size)


def test_cleanup_background_sampling_matches_full_frame_reference(monkeypatch) -> None:
    rows, columns = np.indices((17, 21))
    source_pixels = np.stack(
        (
            (columns * 7 + rows * 3) % 256,
            (columns * 2 + rows * 11) % 256,
            (columns * 13 + rows * 5) % 256,
        ),
        axis=2,
    ).astype(np.uint8)
    hard_mask = Image.new("L", (21, 17), 0)
    ImageDraw.Draw(hard_mask).polygon(((0, 2), (7, 4), (6, 13), (0, 15)), fill=255)
    exclusion_mask = Image.new("L", hard_mask.size, 0)
    ImageDraw.Draw(exclusion_mask).rectangle((0, 0, 2, 16), fill=255)

    actual = _sample_background(
        source_pixels,
        hard_mask,
        hard_mask,
        exclusion_mask,
        4,
        "edge-region",
    )
    monkeypatch.setattr(
        "origami_pdf.rendering.cleanup.max_filter_l_mask", _full_frame_max_filter
    )
    expected = _sample_background(
        source_pixels,
        hard_mask,
        hard_mask,
        exclusion_mask,
        4,
        "edge-region",
    )

    assert actual == expected


def test_typeset_source_colors_and_expanded_layout_match_full_frame_reference(
    monkeypatch,
) -> None:
    source_pixels = np.full((100, 100, 3), 230, dtype=np.uint8)
    own_source_mask = np.zeros((100, 100), dtype=np.bool_)
    own_source_mask[40:60, 47:53] = True
    source_pixels[own_source_mask] = (20, 20, 20)
    all_source_mask = own_source_mask.copy()
    blocked_mask = np.zeros_like(own_source_mask)
    config = TypesetConfig(
        background_sample_margin_px=4,
        minimum_background_sample_pixels=1,
        maximum_horizontal_expansion_pt=30,
        maximum_vertical_expansion_pt=20,
    )
    placement = TextPlacement(
        region_id="layout",
        polygon=_rectangle(0.47, 0.40, 0.53, 0.60),
        english="Fold",
    )

    actual_colors = typeset_module._derive_source_colors(
        source_pixels, own_source_mask, all_source_mask, config, placement.region_id
    )
    actual_layout = typeset_module._expanded_horizontal_layout(
        (47.0, 40.0, 53.0, 60.0),
        100.0,
        100.0,
        source_pixels,
        own_source_mask,
        blocked_mask,
        all_source_mask,
        placement,
        "Helvetica",
        config,
        (8.0,),
        actual_colors[0],
        actual_colors[1],
        8.0,
    )

    monkeypatch.setattr(typeset_module, "max_filter_l_mask", _full_frame_max_filter)
    expected_colors = typeset_module._derive_source_colors(
        source_pixels, own_source_mask, all_source_mask, config, placement.region_id
    )
    expected_layout = typeset_module._expanded_horizontal_layout(
        (47.0, 40.0, 53.0, 60.0),
        100.0,
        100.0,
        source_pixels,
        own_source_mask,
        blocked_mask,
        all_source_mask,
        placement,
        "Helvetica",
        config,
        (8.0,),
        expected_colors[0],
        expected_colors[1],
        8.0,
    )

    assert actual_colors == expected_colors == ((20, 20, 20), (230, 230, 230))
    assert actual_layout == expected_layout
    assert actual_layout is not None
    assert actual_layout.rectangle != (47.0, 40.0, 53.0, 60.0)


def test_visual_integrity_fringe_matches_full_frame_reference(
    tmp_path: Path, monkeypatch
) -> None:
    source_path = tmp_path / "source.png"
    Image.new("RGB", (20, 20), "white").save(source_path)
    reference = Image.new("RGB", (20, 20), "white")
    one_pixel_fringe = reference.copy()
    one_pixel_fringe.putpixel((10, 7), (0, 0, 0))
    two_pixels_outside = reference.copy()
    two_pixels_outside.putpixel((11, 7), (0, 0, 0))
    current_output = {"image": one_pixel_fringe}

    def rasterize_reference(*args, **kwargs):
        return reference.copy()

    def rasterize_output(*args, **kwargs):
        return current_output["image"].copy()

    monkeypatch.setattr(audit_module, "_rasterize_image_reference", rasterize_reference)
    monkeypatch.setattr(
        audit_module, "_rasterize_single_page_pdf_unchecked", rasterize_output
    )
    replacement = NormalizedBox(left=0.25, top=0.25, right=0.5, bottom=0.5)

    optimized_fringe = audit_module.audit_visual_integrity(
        source_path, tmp_path / "unused.pdf", [], [replacement]
    )
    current_output["image"] = two_pixels_outside
    optimized_outside = audit_module.audit_visual_integrity(
        source_path, tmp_path / "unused.pdf", [], [replacement]
    )

    monkeypatch.setattr(audit_module, "max_filter_l_mask", _full_frame_max_filter)
    current_output["image"] = one_pixel_fringe
    reference_fringe = audit_module.audit_visual_integrity(
        source_path, tmp_path / "unused.pdf", [], [replacement]
    )
    current_output["image"] = two_pixels_outside
    reference_outside = audit_module.audit_visual_integrity(
        source_path, tmp_path / "unused.pdf", [], [replacement]
    )

    assert optimized_fringe == reference_fringe
    assert optimized_outside == reference_outside
    assert optimized_fringe.status is audit_module.AuditStatus.PASS
    assert optimized_outside.status is audit_module.AuditStatus.FAIL
