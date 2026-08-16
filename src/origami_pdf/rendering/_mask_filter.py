from __future__ import annotations

from PIL import Image, ImageFilter


def max_filter_l_mask(mask: Image.Image, size: int) -> Image.Image:
    """Apply Pillow's max filter to the smallest exact region of an L mask."""

    if mask.mode != "L":
        raise ValueError("mask must use mode 'L'")
    if size < 1 or size % 2 == 0:
        raise ValueError("filter size must be a positive odd integer")

    width, height = mask.size
    if width == 0 or height == 0:
        return mask.filter(ImageFilter.MaxFilter(size))

    support = mask.getbbox()
    if support is None:
        return Image.new("L", mask.size, 0)

    radius = size // 2
    # Outside the support halo every input is zero. At an interior crop edge
    # Pillow therefore extends the same neutral zero that the full image contains;
    # a crop edge on the page boundary retains Pillow's original boundary behavior.
    crop_box = (
        max(0, support[0] - radius),
        max(0, support[1] - radius),
        min(width, support[2] + radius),
        min(height, support[3] + radius),
    )
    rank_filter = ImageFilter.MaxFilter(size)
    if crop_box == (0, 0, width, height):
        return mask.filter(rank_filter)

    filtered_crop = mask.crop(crop_box).filter(rank_filter)
    result = Image.new("L", mask.size, 0)
    result.paste(filtered_crop, crop_box)
    return result
