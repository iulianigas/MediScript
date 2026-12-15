"""Lightweight tests for the Streamlit application helpers.

These tests do not download TrOCR weights and do not start a server.
"""

import importlib
import io

import numpy as np
import pytest

import app
import recognition
from app import (
    MODE_MULTI,
    MODE_SINGLE,
    SAMPLE_IMAGE_PATH,
    build_export_text,
    medication_name_tokens,
    prepare_recognition_inputs,
    processing_signature,
    read_rgb_image,
)


def _segmentation_defaults():
    return {
        "min_pixels": 3,
        "min_height": 10,
        "merge_gap": 5,
        "padding": 8,
    }


def test_read_rgb_image_loads_the_synthetic_sample():
    """The bundled sample is an RGB uint8 page."""
    image = read_rgb_image(SAMPLE_IMAGE_PATH)

    assert image.dtype == np.uint8
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.shape[0] > 0 and image.shape[1] > 0


def test_read_rgb_image_rejects_a_non_image(tmp_path):
    """Text and empty bytes are reported as invalid images."""
    notes = tmp_path / "notes.txt"
    notes.write_text("this is not an image", encoding="utf-8")

    with pytest.raises(ValueError, match="not a readable"):
        read_rgb_image(notes)
    with pytest.raises(ValueError, match="not a readable"):
        read_rgb_image(io.BytesIO(b"not-a-png"))


def test_multi_line_preparation_crops_the_original_page(monkeypatch):
    """Three sample lines are cropped from the page, not from a boxed drawing."""
    image = read_rgb_image(SAMPLE_IMAGE_PATH)
    settings = _segmentation_defaults()

    def fail_recognition(*args, **kwargs):
        raise AssertionError("recognition must not run while preparing lines")

    monkeypatch.setattr(app, "recognize_text", fail_recognition)
    monkeypatch.setattr(app, "load_model", fail_recognition)

    records = prepare_recognition_inputs(
        image,
        MODE_MULTI,
        use_preprocessing=False,
        use_blur=True,
        use_contrast=True,
        use_threshold=False,
        **settings,
    )

    assert len(records) == 3
    tops = []
    for record in records:
        left, top, right, bottom = record["box"]
        tops.append(top)
        assert np.array_equal(record["original_crop"], image[top:bottom, left:right])
        assert np.array_equal(record["recognition_image"], record["original_crop"])
        assert record["recognition_image"].shape[0] < image.shape[0]
    assert tops == sorted(tops)


def test_single_line_mode_does_not_segment(monkeypatch):
    """Single-line mode sends the whole page and does not search for lines."""
    image = read_rgb_image(SAMPLE_IMAGE_PATH)

    def fail_segment(*args, **kwargs):
        raise AssertionError("segment_lines should not run in single-line mode")

    monkeypatch.setattr(app, "segment_lines", fail_segment)

    records = prepare_recognition_inputs(
        image,
        MODE_SINGLE,
        use_preprocessing=False,
        use_blur=False,
        use_contrast=False,
        use_threshold=False,
        **_segmentation_defaults(),
    )

    height, width = image.shape[:2]
    assert len(records) == 1
    assert records[0]["box"] == (0, 0, width, height)
    assert np.array_equal(records[0]["recognition_image"], image)


def test_enabled_preprocessing_uses_the_existing_function(monkeypatch):
    """Enabled preprocessing calls preprocess_image and returns grayscale."""
    image = read_rgb_image(SAMPLE_IMAGE_PATH)
    observed = {}
    real_preprocess = app.preprocess_image

    def spy(crop, use_blur, use_contrast, use_threshold):
        observed["flags"] = (use_blur, use_contrast, use_threshold)
        return real_preprocess(
            crop,
            use_blur=use_blur,
            use_contrast=use_contrast,
            use_threshold=use_threshold,
        )

    monkeypatch.setattr(app, "preprocess_image", spy)
    records = prepare_recognition_inputs(
        image,
        MODE_MULTI,
        use_preprocessing=True,
        use_blur=True,
        use_contrast=False,
        use_threshold=False,
        **_segmentation_defaults(),
    )

    assert observed["flags"] == (True, False, False)
    assert records[0]["recognition_image"].ndim == 2
    assert records[0]["recognition_image"].shape == records[0]["original_crop"].shape[:2]


def test_blank_page_returns_no_lines():
    """A white page produces no recognition inputs in multi-line mode."""
    blank = np.full((48, 48, 3), 255, dtype=np.uint8)

    records = prepare_recognition_inputs(
        blank,
        MODE_MULTI,
        use_preprocessing=False,
        use_blur=False,
        use_contrast=False,
        use_threshold=False,
        **_segmentation_defaults(),
    )

    assert records == []


def test_processing_signature_ignores_reviewed_text():
    """The same page and settings stay stable, and a setting change does not."""
    image = read_rgb_image(SAMPLE_IMAGE_PATH)
    settings = {
        "use_preprocessing": True,
        "use_blur": True,
        "use_contrast": True,
        "use_threshold": False,
        **_segmentation_defaults(),
    }

    first = processing_signature(image, MODE_MULTI, settings)
    second = processing_signature(image, MODE_MULTI, settings)
    changed = dict(settings)
    changed["padding"] = 3

    assert first == second
    assert processing_signature(image, MODE_MULTI, changed) != first
    assert processing_signature(image, MODE_SINGLE, settings) != first


def test_medication_name_tokens_ignore_trailing_punctuation():
    """A period after one name is not treated as a second word."""
    assert medication_name_tokens("amoxicillin .") == ["amoxicillin"]
    assert medication_name_tokens("1 buprofen .") == ["1", "buprofen"]
    assert medication_name_tokens("   ") == []


def test_export_distinguishes_original_ocr_from_reviewed_text():
    """The download body keeps both strings and does not merge them."""
    document = build_export_text(
        [
            {
                "line_number": 1,
                "original_text": "amoxicillin .",
                "reviewed_text": "Amoxicillin",
            }
        ]
    )

    assert "Original OCR: amoxicillin ." in document
    assert "Reviewed text: Amoxicillin" in document
    assert "Not for clinical use." in document


def test_import_does_not_load_the_recognition_model(monkeypatch):
    """Importing the app must not download or construct TrOCR."""
    calls = []

    def reject_load(device):
        calls.append(device)
        raise AssertionError("model weights must not load on import")

    monkeypatch.setattr(recognition, "load_model", reject_load)
    importlib.reload(app)

    assert calls == []
