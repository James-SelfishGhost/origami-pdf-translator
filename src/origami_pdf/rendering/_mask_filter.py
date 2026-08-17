from __future__ import annotations

from PIL import Image, ImageFilter, ImageOps


def _apply_max_filter(mask: Image.Image, size: int) -> Image.Image:
    rank_filter = ImageFilter.MaxFilter(size)
    width, height = mask.size
    if width >= size and height >= size:
        return mask.filter(rank_filter)

    # Pillow 12.3.0 can raise SIGFPE on Linux when a rank-filter kernel is
    # larger than either image dimension. Zero is neutral for an L-mode max
    # filter, so padding by the radius preserves the full-frame result.
    radius = size // 2
    padded = ImageOps.expand(mask, border=radius, fill=0)
    filtered = padded.filter(rank_filter)
    return filtered.crop((radius, radius, radius + width, radius + height))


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
    if crop_box == (0, 0, width, height):
        return _apply_max_filter(mask, size)

    filtered_crop = _apply_max_filter(mask.crop(crop_box), size)
    result = Image.new("L", mask.size, 0)
    result.paste(filtered_crop, crop_box)
    return result
