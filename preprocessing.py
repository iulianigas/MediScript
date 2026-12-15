"""Image preprocessing for synthetic prescription images.

Input images for the pipeline are RGB NumPy arrays with shape
(height, width, 3) and dtype uint8. Channel order is red, green, blue.

Grayscale results have shape (height, width) and dtype uint8. Adaptive
thresholding keeps that shape and uses only the pixel values 0 and 255.

These steps prepare an image before handwriting recognition. They do not
by themselves show that preprocessing improves OCR accuracy.
"""

import cv2
import numpy as np


def convert_to_grayscale(image):
    """Convert an RGB image to a single-channel grayscale image.

    Args:
        image: RGB image as a uint8 NumPy array of shape (height, width, 3).

    Returns:
        Grayscale uint8 NumPy array of shape (height, width).
    """
    _validate_rgb_image(image)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def reduce_noise(image, kernel_size=3):
    """Smooth an image with a Gaussian blur to reduce noise.

    OpenCV chooses the Gaussian standard deviation from the kernel size.

    Args:
        image: uint8 NumPy array, either grayscale of shape (height, width)
            or RGB of shape (height, width, 3).
        kernel_size: Side length of the square kernel. Must be a positive
            odd integer.

    Returns:
        Blurred image with the same shape and dtype as the input.
    """
    _validate_image_array(image)
    if type(kernel_size) is not int or kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(
            "kernel_size must be a positive odd integer, "
            f"got {kernel_size!r}"
        )
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def enhance_contrast(image):
    """Improve local contrast with CLAHE.

    CLAHE (Contrast Limited Adaptive Histogram Equalization) adjusts contrast
    in small tiles so faint strokes stay visible on a bright page.

    Args:
        image: Grayscale uint8 NumPy array of shape (height, width).

    Returns:
        Contrast-adjusted grayscale uint8 array of the same shape.
    """
    _validate_grayscale_image(image)
    clip_limit = 2.0
    tile_grid_size = (8, 8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(image)


def binarize_image(image, block_size=31, c=10):
    """Turn a grayscale image into black and white with adaptive thresholding.

    The threshold at each pixel is a Gaussian-weighted average of its
    neighborhood, minus the constant c.

    Args:
        image: Grayscale uint8 NumPy array of shape (height, width).
        block_size: Neighborhood size. Must be an odd integer greater than 1.
        c: Constant subtracted from the local threshold.

    Returns:
        uint8 array of the same shape whose pixels are only 0 or 255.
    """
    _validate_grayscale_image(image)
    if type(block_size) is not int or block_size <= 1 or block_size % 2 == 0:
        raise ValueError(
            "block_size must be an odd integer greater than 1, "
            f"got {block_size!r}"
        )
    return cv2.adaptiveThreshold(
        image,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=block_size,
        C=c,
    )


def preprocess_image(image, use_blur=True, use_contrast=True, use_threshold=False):
    """Run grayscale conversion and the selected preprocessing steps.

    The image is always converted from RGB to grayscale. Gaussian blur and
    CLAHE then run when requested. Adaptive thresholding is off by default
    because forcing every pixel to black or white can remove faint strokes.

    Args:
        image: RGB uint8 NumPy array of shape (height, width, 3).
        use_blur: Apply Gaussian blur after grayscale conversion.
        use_contrast: Apply CLAHE after the optional blur.
        use_threshold: Apply adaptive thresholding as the last step.

    Returns:
        Processed uint8 NumPy array of shape (height, width).
    """
    processed = convert_to_grayscale(image)
    if use_blur:
        processed = reduce_noise(processed)
    if use_contrast:
        processed = enhance_contrast(processed)
    if use_threshold:
        processed = binarize_image(processed)
    return processed


def _validate_image_array(image):
    """Check that an image is a uint8 NumPy array in RGB or grayscale form."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8")
    is_grayscale = image.ndim == 2
    is_rgb = image.ndim == 3 and image.shape[2] == 3
    if not is_grayscale and not is_rgb:
        raise ValueError(
            "image must have shape (height, width) or (height, width, 3)"
        )


def _validate_rgb_image(image):
    """Check that an image is a uint8 RGB array of shape (height, width, 3)."""
    _validate_image_array(image)
    if image.ndim != 3:
        raise ValueError("image must be an RGB array with shape (height, width, 3)")


def _validate_grayscale_image(image):
    """Check that an image is a uint8 grayscale array of shape (height, width)."""
    _validate_image_array(image)
    if image.ndim != 2:
        raise ValueError("image must be a grayscale array with shape (height, width)")
