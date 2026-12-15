"""Tests for horizontal text-line segmentation on synthetic images."""

import numpy as np
import pytest

from segmentation import (
    create_blue_ink_mask,
    create_text_mask,
    crop_roi,
    draw_line_boxes,
    find_line_regions,
    horizontal_projection,
    segment_lines,
)


def white_page(height, width):
    """Return a blank white RGB page."""
    return np.full((height, width, 3), 255, dtype=np.uint8)


def paint_bar(image, top, bottom, left, right, color=(0, 0, 0)):
    """Fill a rectangle. top and left are inclusive; bottom and right are exclusive."""
    image[top:bottom, left:right] = color


def test_create_text_mask_marks_text_white_and_background_black():
    """Inverted Otsu keeps dark strokes as 255 and the page as 0."""
    image = white_page(40, 60)
    paint_bar(image, 10, 25, 8, 40)

    mask = create_text_mask(image)

    assert mask.shape == (40, 60)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask).tolist()) <= {0, 255}
    assert np.all(mask[10:25, 8:40] == 255)
    assert mask[0, 0] == 0
    assert np.count_nonzero(mask[:10]) == 0


def test_horizontal_projection_counts_foreground_pixels():
    """Each entry is the number of nonzero pixels in that row."""
    mask = np.zeros((4, 5), dtype=np.uint8)
    mask[0, :3] = 255
    mask[2, :] = 255

    projection = horizontal_projection(mask)

    assert projection.tolist() == [3, 0, 5, 0]


def test_segment_lines_finds_separated_lines_in_order():
    """Separated horizontal strokes become separate crops from top to bottom."""
    image = white_page(120, 80)
    paint_bar(image, 10, 25, 8, 50, color=(180, 20, 20))
    paint_bar(image, 50, 66, 12, 60, color=(20, 20, 180))
    paint_bar(image, 90, 108, 6, 40, color=(20, 140, 20))

    lines = segment_lines(image, padding=0)

    boxes = [line["box"] for line in lines]
    assert boxes == [(8, 10, 50, 25), (12, 50, 60, 66), (6, 90, 40, 108)]
    assert [box[1] for box in boxes] == sorted(box[1] for box in boxes)
    for line in lines:
        left, top, right, bottom = line["box"]
        assert line["image"].shape == (bottom - top, right - left, 3)
        assert np.array_equal(line["image"], image[top:bottom, left:right])


def test_find_line_regions_merges_small_gaps_and_keeps_large_gaps():
    """A gap of merge_gap rows joins two bands. A wider gap keeps them apart."""
    projection = np.zeros(60, dtype=int)
    projection[5:17] = 12
    projection[20:34] = 12
    projection[45:58] = 12

    regions = find_line_regions(projection, min_pixels=3, min_height=10, merge_gap=5)

    assert regions == [(5, 34), (45, 58)]


def test_small_noise_regions_are_ignored():
    """A short speck is dropped, and a band of exactly min_height is kept."""
    projection = np.zeros(40, dtype=int)
    projection[0:4] = 30
    projection[8:17] = 30
    projection[25:35] = 30

    regions = find_line_regions(projection, min_pixels=3, min_height=10, merge_gap=2)

    assert regions == [(25, 35)]


def test_padding_is_clipped_at_image_boundaries():
    """Padding expands a line and stops at the image border."""
    image = white_page(36, 40)
    paint_bar(image, 0, 12, 0, 6)
    paint_bar(image, 24, 36, 34, 40)

    lines = segment_lines(image, padding=8, min_height=10, merge_gap=5)

    assert [line["box"] for line in lines] == [(0, 0, 14, 20), (26, 16, 40, 36)]
    for line in lines:
        left, top, right, bottom = line["box"]
        assert 0 <= left < right <= 40
        assert 0 <= top < bottom <= 36
        assert np.array_equal(line["image"], image[top:bottom, left:right])


def test_empty_white_image_returns_no_lines():
    """A blank page has no text lines."""
    image = white_page(32, 32)

    assert segment_lines(image) == []
    assert np.count_nonzero(create_text_mask(image)) == 0


def test_single_line_image_returns_one_crop():
    """One stroke produces one line."""
    image = white_page(40, 50)
    paint_bar(image, 14, 28, 10, 35)

    lines = segment_lines(image, padding=2)

    assert len(lines) == 1
    assert lines[0]["box"] == (8, 12, 37, 30)


def test_draw_line_boxes_preserves_the_original_image():
    """Annotation is drawn on a copy, and crops do not write back to the page."""
    image = white_page(80, 70)
    paint_bar(image, 10, 24, 8, 40)
    paint_bar(image, 48, 64, 8, 40)
    before = image.copy()

    lines = segment_lines(image, padding=2)
    lines[0]["image"][0, 0] = (1, 2, 3)
    annotated = draw_line_boxes(image, lines)

    assert np.array_equal(image, before)
    assert annotated is not image
    assert not np.array_equal(annotated, image)
    assert annotated[lines[0]["box"][1], lines[0]["box"][0], 0] == 200


def test_crop_roi_returns_the_requested_rectangle_without_changing_the_page():
    """A valid ROI is a copy of that half-open slice."""
    image = white_page(30, 40)
    image[4:12, 6:18] = (10, 20, 30)
    before = image.copy()

    cropped = crop_roi(image, 6, 4, 18, 12)

    assert cropped.shape == (8, 12, 3)
    assert np.array_equal(cropped, image[4:12, 6:18])
    assert np.array_equal(image, before)
    cropped[0, 0] = (1, 2, 3)
    assert np.array_equal(image, before)


@pytest.mark.parametrize(
    ("box",),
    [
        ((10, 4, 10, 12),),
        ((18, 4, 6, 12),),
        ((-1, 4, 10, 12),),
        ((0, 0, 41, 10),),
        ((0, 20, 10, 10),),
        ((0, 0, 10, 31),),
    ],
)
def test_crop_roi_rejects_invalid_coordinates(box):
    """Empty, reversed, and out-of-range rectangles are rejected."""
    image = white_page(30, 40)

    with pytest.raises(ValueError, match="ROI"):
        crop_roi(image, *box)


def test_crop_roi_rejects_non_integers():
    """Boolean and floating coordinates are not pixel indexes."""
    image = white_page(20, 20)

    with pytest.raises(ValueError, match="left"):
        crop_roi(image, True, 0, 10, 10)
    with pytest.raises(ValueError, match="top"):
        crop_roi(image, 0, 1.5, 10, 10)


def test_blue_ink_mask_keeps_blue_and_drops_black_and_red():
    """The default HSV range marks blue pixels and leaves other ink at zero."""
    image = white_page(12, 12)
    image[1:4, 1:4] = (0, 0, 255)
    image[5:8, 1:4] = (0, 0, 0)
    image[5:8, 6:9] = (255, 0, 0)

    mask = create_blue_ink_mask(image)

    assert mask.shape == image.shape[:2]
    assert mask.dtype == np.uint8
    assert mask[2, 2] == 255
    assert mask[6, 2] == 0
    assert mask[6, 7] == 0
    assert set(np.unique(mask)).issubset({0, 255})


def test_blue_ink_mask_rejects_inverted_hue_bounds():
    """A minimum hue above the maximum is not a valid range."""
    image = white_page(8, 8)

    with pytest.raises(ValueError, match="hue_min"):
        create_blue_ink_mask(image, hue_min=150, hue_max=90)


def test_blue_ink_mask_limits_line_detection_to_blue_strokes():
    """Black text stays in the RGB crop only when it is not the detection mask."""
    image = white_page(80, 60)
    paint_bar(image, 8, 24, 6, 40, color=(0, 0, 0))
    paint_bar(image, 48, 66, 6, 40, color=(0, 0, 255))
    mask = create_blue_ink_mask(image)

    lines = segment_lines(image, padding=0, min_height=8, mask=mask)

    assert len(lines) == 1
    assert lines[0]["box"][1] >= 40
    assert lines[0]["image"][5, 5].tolist() == [0, 0, 255]
