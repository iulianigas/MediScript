"""Split a simple synthetic prescription into horizontal text lines.

TrOCR reads one line at a time, so a page is cut into line images before
recognition. The split uses a horizontal projection: each row is scored by
how many text pixels it contains, and tall runs of those rows become lines.

Intervals are half-open. A region (top, bottom) includes row top and excludes
row bottom, matching NumPy slices such as image[top:bottom]. Bounding boxes
use the same rule on both axes: (left, top, right, bottom) selects
image[top:bottom, left:right].

This is for upright, separated lines on a simple page. It does not deskew
and it does not analyze columns or tables.

Limitations:
- Rotated or skewed writing is not horizontal, so its pixels spread across
  many rows and the projection no longer shows clean line bands.
- Lines that touch or overlap vertically become one region.
- Uneven illumination can defeat the single global Otsu threshold.
- Columns, stamps, printed labels, and other complex layouts are not separated.
"""

import cv2
import numpy as np


def create_text_mask(image):
    """Build a binary mask in which text is white and the page is black.

    The RGB image is converted to grayscale and split with inverted Otsu
    thresholding. Dark strokes become 255 and the light background becomes 0.
    A page with no grayscale contrast produces an empty mask.

    Args:
        image: RGB uint8 NumPy array of shape (height, width, 3).

    Returns:
        uint8 mask of shape (height, width). Text pixels are 255 and
        background pixels are 0.
    """
    _validate_rgb_image(image)
    grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if int(grayscale.min()) == int(grayscale.max()):
        return np.zeros_like(grayscale)
    _threshold, mask = cv2.threshold(
        grayscale,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    return mask


def horizontal_projection(mask):
    """Count foreground pixels in each row.

    Args:
        mask: 2D array. Any nonzero value counts as foreground.

    Returns:
        1D integer array of length height. Entry i is the number of
        foreground pixels in row i.
    """
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ValueError("mask must be a 2D NumPy array")
    return np.count_nonzero(mask, axis=1)


def find_line_regions(projection, min_pixels=3, min_height=10, merge_gap=5):
    """Find text-line row spans in a horizontal projection.

    A row is active when its foreground count is at least min_pixels.
    Consecutive active rows form a region. Two regions are merged when the
    inactive gap between them is at most merge_gap rows, so a broken stroke
    can still be one line. After merging, a region shorter than min_height
    is discarded as noise.

    Args:
        projection: 1D array of foreground counts, one value per row.
        min_pixels: Minimum foreground pixels for a row to count as text.
        min_height: Minimum region height in rows. Height is bottom - top.
        merge_gap: Maximum number of inactive rows that still join two regions.

    Returns:
        (top, bottom) pairs in top-to-bottom order. top is inclusive and
        bottom is exclusive.
    """
    if not isinstance(projection, np.ndarray) or projection.ndim != 1:
        raise ValueError("projection must be a 1D NumPy array")
    _validate_non_negative_int(min_pixels, "min_pixels")
    _validate_non_negative_int(min_height, "min_height")
    _validate_non_negative_int(merge_gap, "merge_gap")

    active_rows = projection >= min_pixels
    raw_regions = _runs_of_active_rows(active_rows)
    merged_regions = _merge_nearby_regions(raw_regions, merge_gap)
    return [
        (top, bottom)
        for top, bottom in merged_regions
        if bottom - top >= min_height
    ]


def crop_roi(image, left, top, right, bottom):
    """Return a copy of a half-open rectangle from an RGB image.

    The input array is not modified. Coordinates follow the same rule as
    line boxes: left and top are included, right and bottom are excluded.

    Args:
        image: RGB uint8 array of shape (height, width, 3).
        left: First included column.
        top: First included row.
        right: First excluded column.
        bottom: First excluded row.

    Returns:
        A new RGB uint8 array of shape (bottom - top, right - left, 3).
    """
    _validate_rgb_image(image)
    for name, value in (
        ("left", left),
        ("top", top),
        ("right", right),
        ("bottom", bottom),
    ):
        if type(value) is not int:
            raise ValueError(f"{name} must be an integer, got {value!r}")
    height, width = image.shape[:2]
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(
            "ROI must be a non-empty rectangle inside the image, "
            f"got left={left}, top={top}, right={right}, bottom={bottom} "
            f"for an image of width {width} and height {height}"
        )
    return image[top:bottom, left:right].copy()


def create_blue_ink_mask(
    image,
    hue_min=90,
    hue_max=140,
    saturation_min=40,
    value_min=30,
):
    """Mark blue pixels in an RGB image.

    OpenCV hue runs from 0 through 179. Pixels whose hue, saturation, and
    value all fall inside the bounds become 255. Other pixels become 0.
    The mask is only a detector for line finding. Recognition still receives
    a crop of the original RGB image.

    Black ink has low saturation, so it is left out of a blue range. A
    background, shadow, or watermark whose color falls inside the same HSV
    bounds is marked as ink. Lighting can also push a blue stroke outside
    the bounds. Otsu remains the default text mask for that reason.

    Args:
        image: RGB uint8 array of shape (height, width, 3).
        hue_min: Lowest included hue, from 0 through 179.
        hue_max: Highest included hue, from 0 through 179.
        saturation_min: Lowest included saturation, from 0 through 255.
        value_min: Lowest included value, from 0 through 255.

    Returns:
        uint8 mask of shape (height, width).
    """
    _validate_rgb_image(image)
    _validate_hue(hue_min, "hue_min")
    _validate_hue(hue_max, "hue_max")
    _validate_channel_bound(saturation_min, "saturation_min")
    _validate_channel_bound(value_min, "value_min")
    if hue_min > hue_max:
        raise ValueError(
            f"hue_min must be less than or equal to hue_max, got {hue_min} and {hue_max}"
        )
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    lower = np.array([hue_min, saturation_min, value_min], dtype=np.uint8)
    upper = np.array([hue_max, 255, 255], dtype=np.uint8)
    return cv2.inRange(hsv, lower, upper)


def segment_lines(
    image,
    min_pixels=3,
    min_height=10,
    merge_gap=5,
    padding=8,
    mask=None,
):
    """Crop each detected text line from the original RGB image.

    Padding is added around the ink on every side and then clipped to the
    image borders. The crop is taken from the original image, not from the
    binary mask. Boxes use the padded window.

    When mask is omitted, the mask is the inverted Otsu mask from
    create_text_mask. Pass a mask from create_blue_ink_mask to search only
    for pixels in that mask. The returned crops are still RGB.

    Args:
        image: RGB uint8 NumPy array of shape (height, width, 3).
        min_pixels: Minimum foreground pixels for a row to count as text.
        min_height: Minimum line height in rows after small gaps are merged.
        merge_gap: Maximum inactive gap, in rows, that is still one line.
        padding: Pixels added around each line before cropping.
        mask: Optional uint8 mask of shape (height, width). Nonzero pixels
            are foreground. None uses Otsu.

    Returns:
        A list of {"image", "box"} dictionaries in top-to-bottom order.
        "image" is the cropped RGB uint8 array. "box" is the half-open
        rectangle (left, top, right, bottom) in the original image.
        The list is empty when no line is found.
    """
    _validate_rgb_image(image)
    _validate_non_negative_int(padding, "padding")
    if mask is None:
        mask = create_text_mask(image)
    else:
        _validate_mask(mask, image)
    projection = horizontal_projection(mask)
    row_regions = find_line_regions(
        projection,
        min_pixels=min_pixels,
        min_height=min_height,
        merge_gap=merge_gap,
    )
    image_height, image_width = image.shape[:2]
    lines = []
    for top, bottom in row_regions:
        foreground_columns = np.flatnonzero(np.count_nonzero(mask[top:bottom], axis=0))
        if foreground_columns.size == 0:
            continue
        left = int(foreground_columns[0])
        right = int(foreground_columns[-1]) + 1
        box = (
            max(0, left - padding),
            max(0, top - padding),
            min(image_width, right + padding),
            min(image_height, bottom + padding),
        )
        crop = image[box[1] : box[3], box[0] : box[2]].copy()
        lines.append({"image": crop, "box": box})
    return lines


def draw_line_boxes(image, regions):
    """Draw line rectangles and numbers on a copy of the image.

    Args:
        image: RGB uint8 NumPy array of shape (height, width, 3).
        regions: Line records from segment_lines, or half-open boxes
            (left, top, right, bottom).

    Returns:
        A new RGB image. The input array is not changed.
    """
    _validate_rgb_image(image)
    annotated = image.copy()
    image_height, image_width = annotated.shape[:2]
    box_color = (200, 40, 40)
    for line_number, region in enumerate(regions, start=1):
        left, top, right, bottom = _box_from_region(region)
        if right <= left or bottom <= top:
            continue
        cv2.rectangle(
            annotated,
            (left, top),
            (right - 1, bottom - 1),
            box_color,
            2,
        )
        label_x = left - 22 if left > 24 else left + 4
        label_x = min(max(label_x, 0), max(image_width - 1, 0))
        label_y = top + 18 if top < 16 else top - 6
        label_y = min(max(label_y, 12), max(image_height - 2, 0))
        cv2.putText(
            annotated,
            str(line_number),
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            box_color,
            2,
            cv2.LINE_AA,
        )
    return annotated


def _runs_of_active_rows(active_rows):
    """Return half-open spans of consecutive active rows."""
    regions = []
    start = None
    for index, is_active in enumerate(active_rows):
        if is_active and start is None:
            start = index
        elif not is_active and start is not None:
            regions.append((start, index))
            start = None
    if start is not None:
        regions.append((start, len(active_rows)))
    return regions


def _merge_nearby_regions(regions, merge_gap):
    """Join spans whose inactive gap is at most merge_gap rows."""
    if not regions:
        return []
    merged = [regions[0]]
    for top, bottom in regions[1:]:
        previous_top, previous_bottom = merged[-1]
        gap = top - previous_bottom
        if gap <= merge_gap:
            merged[-1] = (previous_top, bottom)
        else:
            merged.append((top, bottom))
    return merged


def _box_from_region(region):
    """Read a half-open box from a segment_lines record or a bare tuple."""
    if isinstance(region, dict):
        return region["box"]
    return region


def _validate_rgb_image(image):
    """Check that an image is a uint8 RGB array of shape (height, width, 3)."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an RGB array with shape (height, width, 3)")


def _validate_non_negative_int(value, name):
    """Require a parameter that counts pixels or rows to be a whole number."""
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _validate_hue(value, name):
    """Require an OpenCV hue bound from 0 through 179."""
    if type(value) is not int or value < 0 or value > 179:
        raise ValueError(f"{name} must be an integer from 0 through 179, got {value!r}")


def _validate_channel_bound(value, name):
    """Require a saturation or value bound from 0 through 255."""
    if type(value) is not int or value < 0 or value > 255:
        raise ValueError(f"{name} must be an integer from 0 through 255, got {value!r}")


def _validate_mask(mask, image):
    """Require a single-channel mask with the same height and width as image."""
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("mask must be a uint8 array of shape (height, width)")
    if mask.shape != image.shape[:2]:
        raise ValueError(
            "mask shape must match the image height and width, "
            f"got mask {mask.shape} and image {image.shape[:2]}"
        )
