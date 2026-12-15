"""Tests for handwritten text recognition.

These tests mock the processor and model. They do not download TrOCR weights.
"""

import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

import recognition
from recognition import get_device, load_model, recognize_text


def _processor_that_records(recorded, decoded_text):
    """Build a processor mock that stores the PIL image it receives."""

    def process_image(image, return_tensors="pt"):
        recorded["mode"] = image.mode
        recorded["size"] = image.size
        recorded["pixel"] = image.getpixel((2, 1))
        recorded["return_tensors"] = return_tensors
        return SimpleNamespace(pixel_values=torch.zeros(1, 3, 8, 8))

    processor = MagicMock(side_effect=process_image)
    processor.batch_decode.return_value = [decoded_text]
    return processor


def _model_that_records(recorded, token_ids):
    """Build a model mock that checks inference mode and the input device."""

    def generate(pixel_values, max_new_tokens):
        recorded["inference_mode"] = torch.is_inference_mode_enabled()
        recorded["pixel_device"] = pixel_values.device
        recorded["max_new_tokens"] = max_new_tokens
        return token_ids

    model = MagicMock()
    model.generate.side_effect = generate
    return model


def test_get_device_uses_mps_when_available(monkeypatch):
    """Apple Silicon selects the MPS device when PyTorch can use it."""
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    device = get_device()

    assert device.type == "mps"


def test_get_device_uses_cpu_when_mps_is_unavailable(monkeypatch):
    """Recognition stays on the CPU when MPS is unavailable."""
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    device = get_device()

    assert device.type == "cpu"


def test_load_model_prepares_pretrained_weights(monkeypatch):
    """Loading fetches the handwritten checkpoint, then moves it and sets eval."""
    processor = object()
    model = MagicMock()
    requested_names = []

    def fake_processor(name):
        requested_names.append(name)
        return processor

    def fake_model(name):
        requested_names.append(name)
        return model

    monkeypatch.setattr(recognition.TrOCRProcessor, "from_pretrained", fake_processor)
    monkeypatch.setattr(recognition.VisionEncoderDecoderModel, "from_pretrained", fake_model)
    device = torch.device("cpu")

    loaded_processor, loaded_model = load_model(device)

    assert loaded_processor is processor
    assert loaded_model is model
    assert requested_names == [recognition.MODEL_NAME, recognition.MODEL_NAME]
    model.to.assert_called_once_with(device)
    model.eval.assert_called_once_with()


def test_import_does_not_load_model(monkeypatch):
    """Importing the module must not download or construct the checkpoint."""
    calls = []

    def reject_load(name):
        calls.append(name)
        raise AssertionError("model weights must not load on import")

    monkeypatch.setattr(recognition.TrOCRProcessor, "from_pretrained", reject_load)
    monkeypatch.setattr(
        recognition.VisionEncoderDecoderModel, "from_pretrained", reject_load
    )

    importlib.reload(recognition)

    assert calls == []


def test_recognize_text_converts_grayscale_to_rgb():
    """A grayscale line becomes a three-channel RGB image before recognition."""
    grayscale = np.full((12, 40), 255, dtype=np.uint8)
    grayscale[1, 2] = 25
    recorded = {}
    token_ids = torch.tensor([[3, 4, 5]])
    processor = _processor_that_records(recorded, "tablet")
    model = _model_that_records(recorded, token_ids)

    text = recognize_text(grayscale, processor, model, torch.device("cpu"))

    assert text == "tablet"
    assert recorded["mode"] == "RGB"
    assert recorded["size"] == (40, 12)
    assert recorded["pixel"] == (25, 25, 25)
    assert recorded["return_tensors"] == "pt"
    assert recorded["inference_mode"] is True
    assert recorded["pixel_device"].type == "cpu"
    assert recorded["max_new_tokens"] == 64
    processor.batch_decode.assert_called_once_with(token_ids, skip_special_tokens=True)


def test_recognize_text_keeps_rgb_channel_order():
    """An RGB image stays red, green, blue when it is handed to the processor."""
    image = np.zeros((8, 10, 3), dtype=np.uint8)
    image[1, 2] = (180, 20, 40)
    recorded = {}
    processor = _processor_that_records(recorded, "daily")
    model = _model_that_records(recorded, torch.tensor([[1]]))

    text = recognize_text(image, processor, model, torch.device("cpu"))

    assert text == "daily"
    assert recorded["mode"] == "RGB"
    assert recorded["pixel"] == (180, 20, 40)
    assert recorded["max_new_tokens"] == 64


@pytest.mark.parametrize(
    ("image", "error_type"),
    [
        (np.ones((8, 8), dtype=np.float32), ValueError),
        (np.ones((8, 8, 4), dtype=np.uint8), ValueError),
        (np.ones((8,), dtype=np.uint8), ValueError),
        ([[0, 0], [0, 0]], TypeError),
    ],
)
def test_recognize_text_rejects_invalid_images(image, error_type):
    """Only uint8 grayscale or RGB arrays are accepted."""
    processor = MagicMock()
    model = MagicMock()

    with pytest.raises(error_type):
        recognize_text(image, processor, model, torch.device("cpu"))

    model.generate.assert_not_called()
