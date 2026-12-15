"""Tests for preprocessing synthetic prescription images."""

import numpy as np
import pytest

from preprocessing import (
    binarize_image,
    convert_to_grayscale,
    preprocess_image,
    reduce_noise,
)


def synthetic_rgb_image(height=48, width=48):
    """Build a small RGB image with a smooth background and a dark stroke."""
    row_values = np.linspace(40, 220, height, dtype=np.uint8)
    column_values = np.linspace(30, 200, width, dtype=np.uint8)
    column_grid, row_grid = np.meshgrid(column_values, row_values)
    image = np.dstack((column_grid, row_grid, column_grid // 2))
    image[16:22, 8:40] = (15, 15, 15)
    return image


def test_convert_to_grayscale():
    """White becomes 255, black becomes 0, and green outweighs red."""
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[0, 0] = (255, 255, 255)
    image[0, 1] = (0, 0, 0)
    image[1, 0] = (255, 0, 0)
    image[1, 1] = (0, 255, 0)

    grayscale = convert_to_grayscale(image)

    assert grayscale[0, 0] == 255
    assert grayscale[0, 1] == 0
    assert grayscale[1, 1] > grayscale[1, 0]


def test_output_dimensions_and_dtype():
    """Processing keeps height and width and returns a uint8 array."""
    image = synthetic_rgb_image()
    height, width = image.shape[:2]

    grayscale = convert_to_grayscale(image)
    blurred = reduce_noise(grayscale, kernel_size=3)
    processed = preprocess_image(image)

    assert grayscale.shape == (height, width)
    assert blurred.shape == (height, width)
    assert processed.shape == (height, width)
    assert grayscale.dtype == np.uint8
    assert blurred.dtype == np.uint8
    assert processed.dtype == np.uint8


@pytest.mark.parametrize("kernel_size", [0, -1, 2, 4, 3.0, True])
def test_reduce_noise_rejects_invalid_kernel_size(kernel_size):
    """Kernel size must be a positive odd integer."""
    grayscale = convert_to_grayscale(synthetic_rgb_image())

    with pytest.raises(ValueError):
        reduce_noise(grayscale, kernel_size=kernel_size)


def test_binarize_image_uses_only_binary_pixel_values():
    """Adaptive thresholding writes only 0 and 255."""
    grayscale = convert_to_grayscale(synthetic_rgb_image())

    binary = binarize_image(grayscale, block_size=11, c=10)

    assert binary.shape == grayscale.shape
    assert binary.dtype == np.uint8
    pixel_values = set(np.unique(binary).tolist())
    assert pixel_values == {0, 255}


@pytest.mark.parametrize("block_size", [0, 1, 2, 30, -5, 11.0])
def test_binarize_image_rejects_invalid_block_size(block_size):
    """Block size must be an odd integer greater than 1."""
    grayscale = convert_to_grayscale(synthetic_rgb_image())

    with pytest.raises(ValueError):
        binarize_image(grayscale, block_size=block_size)


def test_preprocess_image_with_optional_steps_disabled():
    """Each optional step can be turned off without changing the other steps."""
    image = synthetic_rgb_image()
    grayscale = convert_to_grayscale(image)

    gray_only = preprocess_image(
        image,
        use_blur=False,
        use_contrast=False,
        use_threshold=False,
    )
    without_blur = preprocess_image(
        image,
        use_blur=False,
        use_contrast=True,
        use_threshold=False,
    )
    with_blur = preprocess_image(
        image,
        use_blur=True,
        use_contrast=True,
        use_threshold=False,
    )
    without_threshold = preprocess_image(
        image,
        use_blur=False,
        use_contrast=False,
        use_threshold=False,
    )
    with_threshold = preprocess_image(
        image,
        use_blur=False,
        use_contrast=False,
        use_threshold=True,
    )

    assert np.array_equal(gray_only, grayscale)
    assert not np.array_equal(without_blur, with_blur)
    assert set(np.unique(with_threshold).tolist()) == {0, 255}
    assert not np.array_equal(without_threshold, with_threshold)
