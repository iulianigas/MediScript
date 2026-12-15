"""Handwritten text recognition with a pre-trained TrOCR model.

The checkpoint is microsoft/trocr-base-handwritten. It is built for one line
of handwriting at a time, so it is not treated here as a reader of a full
prescription page. Importing this module does not download or load weights.
Call load_model once, then pass that processor and model to recognize_text
for each image.

The model is used as published. This prototype does not train or fine-tune it.
"""

import numpy as np
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

MODEL_NAME = "microsoft/trocr-base-handwritten"


def get_device():
    """Return the PyTorch device used for recognition.

    Apple Silicon uses the Metal Performance Shaders (MPS) device when it is
    available. Otherwise recognition runs on the CPU.

    Returns:
        A torch.device of type "mps" or "cpu".
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(device):
    """Load the pre-trained TrOCR processor and model onto a device.

    Args:
        device: torch.device returned by get_device, or another device such
            as torch.device("cpu").

    Returns:
        A tuple of (processor, model). The model is in evaluation mode and
        already moved to device.
    """
    processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()
    return processor, model


def recognize_text(image, processor, model, device):
    """Recognize one line of handwritten text in an image.

    Args:
        image: uint8 NumPy array, either grayscale of shape (height, width)
            or RGB of shape (height, width, 3). Channel order is red, green,
            blue.
        processor: TrOCRProcessor returned by load_model.
        model: VisionEncoderDecoderModel returned by load_model. It must
            already sit on device.
        device: Device that holds the model.

    Returns:
        The recognized text as a string. Generation is limited to 64 new
        tokens so a line is not cut off at the library default of 21.
        TrOCR reads a single line; this string is not a reliable
        transcription of a whole prescription.
    """
    rgb_image = _to_rgb_uint8(image)
    pil_image = Image.fromarray(rgb_image, mode="RGB")
    pixel_values = processor(pil_image, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)
    with torch.inference_mode():
        generated_ids = model.generate(pixel_values, max_new_tokens=64)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text


def _to_rgb_uint8(image):
    """Return a contiguous uint8 RGB array for the TrOCR processor.

    A grayscale image is stacked into three equal channels. An RGB image is
    kept in red, green, blue order.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8")
    if image.ndim == 2:
        rgb_image = np.stack((image, image, image), axis=-1)
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb_image = image
    else:
        raise ValueError(
            "image must be grayscale with shape (height, width) "
            "or RGB with shape (height, width, 3)"
        )
    return np.ascontiguousarray(rgb_image)
