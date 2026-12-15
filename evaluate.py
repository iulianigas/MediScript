"""Measure how classical preprocessing changes TrOCR line recognition.

The research question is: how does classical image preprocessing affect the
accuracy of transformer-based handwritten prescription recognition?

Two configurations are scored with the same recognize_text call, so generation
settings stay identical:

- original: the RGB line, with no preprocessing
- preprocessed: grayscale conversion, Gaussian blur, and CLAHE, with adaptive
  thresholding left off

Samples labeled synthetic_font are computer fonts drawn to look like
handwriting. They are not pen samples. Rows labeled handwritten are reserved
for images supplied by the project owner. This module does not invent
handwriting, ground truth, or scores. It does not train the model, and it does
not replace a prediction with a medicine-list match.

Normalization
-------------
Strict metrics keep the strings as recognized and as written in the manifest.
Case, punctuation, and whitespace all count. Character error uses every
character, including spaces. Word error splits on each single space and keeps
the empty tokens that repeated spaces produce, so a doubled space is an edit.

Normalized metrics apply these steps and nothing else:

1. Lowercase the text.
2. Replace punctuation and underscores with spaces.
3. Collapse whitespace and strip the ends.

Digits stay. Medicine names are not corrected. A reference that becomes empty
after these steps is rejected, because a normalized error rate would have no
reference length.

Aggregate character and word error rates sum the edit counts over the whole
corpus and divide by the total reference length. They are not the mean of the
per-image rates.
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

import jiwer
import numpy as np
import torch
from jiwer import transforms as tr
from PIL import Image

from preprocessing import preprocess_image
from recognition import MODEL_NAME, get_device, load_model, recognize_text


MANIFEST_COLUMNS = ("image_path", "ground_truth", "category")
DETAIL_COLUMNS = (
    "image_path",
    "category",
    "ground_truth",
    "prediction_original",
    "prediction_preprocessed",
    "strict_cer_original",
    "strict_cer_preprocessed",
    "strict_wer_original",
    "strict_wer_preprocessed",
    "normalized_cer_original",
    "normalized_cer_preprocessed",
    "normalized_wer_original",
    "normalized_wer_preprocessed",
    "inference_time_original_seconds",
    "inference_time_preprocessed_seconds",
    "preprocessing_time_seconds",
)

DEFAULT_MANIFEST = Path("data/evaluation/ground_truth.csv")
DEFAULT_DETAILS = Path("results/evaluation_details.csv")
DEFAULT_SUMMARY = Path("results/evaluation_summary.json")

_STRICT_CHARACTERS = tr.Compose([tr.ReduceToListOfListOfChars()])
_PUNCTUATION = re.compile(r"[^\w\s]|_", re.UNICODE)

_NORMALIZATION_RULES = {
    "strict": (
        "Case, punctuation, and whitespace are preserved. "
        "Characters include spaces. Words are split on single spaces, "
        "and empty tokens from repeated spaces are kept."
    ),
    "normalized": (
        "Lowercase the text, replace punctuation and underscores with "
        "spaces, then collapse whitespace. Digits are kept. Medicine "
        "names are not corrected."
    ),
}


class _SplitOnSingleSpaces(tr.AbstractTransform):
    """Split on each space and keep empty tokens from repeated spaces.

    jiwer's word transform drops empty pieces, which hides a difference such
    as two spaces versus one. Strict word error needs those pieces.
    """

    def process_string(self, sentence):
        return [sentence.split(" ")]

    def process_list(self, sentences):
        if len(sentences) == 0:
            return [[]]
        return [sentence.split(" ") for sentence in sentences]


_STRICT_WORDS = tr.Compose([_SplitOnSingleSpaces()])


def normalize_for_metrics(text):
    """Return text for the normalized error rates.

    Args:
        text: Reference or prediction string.

    Returns:
        Lowercased text with punctuation turned into spaces and whitespace
        collapsed. Digits are kept.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    separated = _PUNCTUATION.sub(" ", text.lower())
    return " ".join(separated.split())


def character_edits(reference, hypothesis):
    """Count strict character edits from reference to hypothesis.

    Args:
        reference: Ground-truth string.
        hypothesis: Predicted string.

    Returns:
        Dict with hits, substitutions, insertions, and deletions.
    """
    output = jiwer.process_characters(
        reference,
        hypothesis,
        _STRICT_CHARACTERS,
        _STRICT_CHARACTERS,
    )
    return {
        "hits": output.hits,
        "substitutions": output.substitutions,
        "insertions": output.insertions,
        "deletions": output.deletions,
    }


def sentence_error_rates(reference, hypothesis):
    """Return strict and normalized CER and WER for one pair of strings."""
    return corpus_error_rates([reference], [hypothesis])


def corpus_error_rates(references, hypotheses):
    """Return corpus CER and WER for paired reference and hypothesis lists.

    The rate is the total number of substitutions, insertions, and deletions
    divided by the total number of reference characters or words. A mean of
    the per-sentence rates would give a different number when sentences have
    different lengths.
    """
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same length")
    if len(references) == 0:
        raise ValueError("at least one sentence is required")
    strict = _rates(references, hypotheses)
    normalized = _rates(
        [normalize_for_metrics(reference) for reference in references],
        [normalize_for_metrics(hypothesis) for hypothesis in hypotheses],
    )
    return {
        "strict_cer": strict["cer"],
        "strict_wer": strict["wer"],
        "normalized_cer": normalized["cer"],
        "normalized_wer": normalized["wer"],
    }


def load_manifest(manifest_path):
    """Load evaluation rows and check that each image and reference exist.

    image_path is resolved relative to the manifest file when it is not
    absolute. Ground truth is kept exactly as written, including case and
    spaces. A blank reference, or one that disappears after normalization,
    is rejected. An empty manifest is rejected so the summary cannot report
    a perfect score for zero samples.

    Args:
        manifest_path: CSV with columns image_path, ground_truth, and category.

    Returns:
        List of dicts with image_path, resolved_path, ground_truth, and
        category.
    """
    manifest_path = Path(manifest_path)
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [name for name in MANIFEST_COLUMNS if name not in fieldnames]
        if missing:
            raise ValueError(
                "Evaluation manifest is missing columns: " + ", ".join(missing)
            )
        samples = []
        for line_number, row in enumerate(reader, start=2):
            samples.append(_sample_from_row(row, line_number, manifest_path))
    if not samples:
        raise ValueError("The evaluation manifest has no samples")
    return samples


def evaluate_dataset(
    manifest_path,
    details_path,
    summary_path,
    processor=None,
    model=None,
    device=None,
):
    """Score every manifest row with and without preprocessing.

    The model is loaded once when processor and model are omitted. A caller
    can pass both, which is how the unit tests avoid downloading weights.
    One unmeasured recognition call warms the model before any timed call.

    Args:
        manifest_path: Ground-truth CSV.
        details_path: Destination for the per-image CSV.
        summary_path: Destination for the corpus JSON summary.
        processor: Optional processor already loaded by recognition.load_model.
        model: Optional model already loaded by recognition.load_model.
        device: Device that holds the model. Required when a model is passed.

    Returns:
        Tuple of the detail rows and the summary dict.
    """
    samples = load_manifest(manifest_path)
    images = [read_rgb_image(sample["resolved_path"]) for sample in samples]
    if processor is None or model is None:
        if device is None:
            device = get_device()
        processor, model = load_model(device)
    elif device is None:
        raise ValueError("device is required when processor and model are supplied")

    _warm_up(images[0], processor, model, device)
    details = [
        _evaluate_sample(sample, image, processor, model, device)
        for sample, image in zip(samples, images)
    ]
    summary = _build_summary(details, device)
    _write_details(details_path, details)
    _write_summary(summary_path, summary)
    return details, summary


def read_rgb_image(path):
    """Read an evaluation image as a contiguous uint8 RGB array."""
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"))
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected a uint8 RGB image, got {path}")
    return np.ascontiguousarray(array)


def main(argv=None):
    """Score the manifest and write the detail CSV and summary JSON."""
    parser = argparse.ArgumentParser(
        description=(
            "Compare TrOCR on original lines and on lines preprocessed with "
            "grayscale conversion, Gaussian blur, and CLAHE."
        )
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--details", type=Path, default=DEFAULT_DETAILS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args(argv)
    evaluate_dataset(args.manifest, args.details, args.summary)


def _rates(references, hypotheses):
    """Return corpus CER and WER without changing case or whitespace."""
    characters = jiwer.process_characters(
        references,
        hypotheses,
        _STRICT_CHARACTERS,
        _STRICT_CHARACTERS,
    )
    words = jiwer.process_words(
        references,
        hypotheses,
        _STRICT_WORDS,
        _STRICT_WORDS,
    )
    return {"cer": characters.cer, "wer": words.wer}


def _sample_from_row(row, line_number, manifest_path):
    """Validate one manifest row and resolve its image path."""
    image_path = (row.get("image_path") or "").strip()
    ground_truth = row.get("ground_truth")
    category = (row.get("category") or "").strip()
    if image_path == "":
        raise ValueError(f"Missing image_path on line {line_number}")
    if ground_truth is None or ground_truth.strip() == "":
        raise ValueError(f"Empty ground truth on line {line_number}")
    if normalize_for_metrics(ground_truth) == "":
        raise ValueError(
            f"Ground truth on line {line_number} is empty after normalization"
        )
    if category == "":
        raise ValueError(f"Empty category on line {line_number}")
    path = Path(image_path)
    resolved = path if path.is_absolute() else manifest_path.parent / path
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing evaluation image: {image_path}")
    return {
        "image_path": image_path,
        "resolved_path": resolved,
        "ground_truth": ground_truth,
        "category": category,
    }


def _warm_up(image, processor, model, device):
    """Run one recognition call whose time is not recorded."""
    recognize_text(image, processor, model, device)
    _synchronize(device)


def _evaluate_sample(sample, image, processor, model, device):
    """Score one line in both configurations and time each step."""
    original, original_seconds = _timed_recognition(image, processor, model, device)
    started = time.perf_counter()
    preprocessed_image = preprocess_image(
        image,
        use_blur=True,
        use_contrast=True,
        use_threshold=False,
    )
    preprocessing_seconds = time.perf_counter() - started
    preprocessed, preprocessed_seconds = _timed_recognition(
        preprocessed_image,
        processor,
        model,
        device,
    )
    original_rates = sentence_error_rates(sample["ground_truth"], original)
    preprocessed_rates = sentence_error_rates(sample["ground_truth"], preprocessed)
    return {
        "image_path": sample["image_path"],
        "category": sample["category"],
        "ground_truth": sample["ground_truth"],
        "prediction_original": original,
        "prediction_preprocessed": preprocessed,
        "strict_cer_original": original_rates["strict_cer"],
        "strict_cer_preprocessed": preprocessed_rates["strict_cer"],
        "strict_wer_original": original_rates["strict_wer"],
        "strict_wer_preprocessed": preprocessed_rates["strict_wer"],
        "normalized_cer_original": original_rates["normalized_cer"],
        "normalized_cer_preprocessed": preprocessed_rates["normalized_cer"],
        "normalized_wer_original": original_rates["normalized_wer"],
        "normalized_wer_preprocessed": preprocessed_rates["normalized_wer"],
        "inference_time_original_seconds": original_seconds,
        "inference_time_preprocessed_seconds": preprocessed_seconds,
        "preprocessing_time_seconds": preprocessing_seconds,
    }


def _timed_recognition(image, processor, model, device):
    """Return a prediction and the seconds spent inside recognition."""
    _synchronize(device)
    started = time.perf_counter()
    prediction = recognize_text(image, processor, model, device)
    _synchronize(device)
    if not isinstance(prediction, str):
        raise TypeError("recognize_text must return a string")
    return prediction, time.perf_counter() - started


def _synchronize(device):
    """Wait for queued Metal work so the timer covers the inference."""
    if device.type == "mps":
        torch.mps.synchronize()


def _build_summary(details, device):
    """Build corpus scores, mean times, and normalized-CER change counts."""
    categories = sorted({row["category"] for row in details})
    return {
        "research_question": (
            "How does classical image preprocessing affect the accuracy of "
            "transformer-based handwritten prescription recognition?"
        ),
        "scope": (
            "Scores describe only the samples in this manifest. "
            "synthetic_font rows are computer-font smoke tests, not "
            "handwritten evaluation."
        ),
        "model": MODEL_NAME,
        "device": device.type,
        "num_samples": len(details),
        "categories": categories,
        "preprocessing": {
            "original": "RGB image without preprocessing",
            "preprocessed": {
                "grayscale": True,
                "gaussian_blur": True,
                "clahe": True,
                "adaptive_thresholding": False,
            },
        },
        "generation": (
            "Both configurations call recognition.recognize_text. "
            "Only the image differs."
        ),
        "normalization": _NORMALIZATION_RULES,
        "aggregate_method": (
            "Total substitutions, insertions, and deletions divided by "
            "total reference length. Not the mean of per-image rates."
        ),
        "aggregate": {
            "original": _configuration_rates(details, "prediction_original"),
            "preprocessed": _configuration_rates(details, "prediction_preprocessed"),
        },
        "by_category": {
            category: _category_summary(details, category) for category in categories
        },
        "average_inference_time_seconds": {
            "original": _mean(details, "inference_time_original_seconds"),
            "preprocessed": _mean(details, "inference_time_preprocessed_seconds"),
            "note": "Arithmetic mean of per-image durations. Warm-up is excluded.",
        },
        "average_preprocessing_time_seconds": _mean(
            details, "preprocessing_time_seconds"
        ),
        "normalized_cer_changes": _change_counts(details),
    }


def _configuration_rates(details, prediction_key):
    """Return corpus rates for one recognition configuration."""
    return corpus_error_rates(
        [row["ground_truth"] for row in details],
        [row[prediction_key] for row in details],
    )


def _category_summary(details, category):
    """Return corpus rates and change counts for one category."""
    rows = [row for row in details if row["category"] == category]
    return {
        "num_samples": len(rows),
        "original": _configuration_rates(rows, "prediction_original"),
        "preprocessed": _configuration_rates(rows, "prediction_preprocessed"),
        "normalized_cer_changes": _change_counts(rows),
    }


def _change_counts(details):
    """Count samples whose normalized CER fell, stayed, or rose."""
    improved = 0
    unchanged = 0
    worsened = 0
    for row in details:
        original = row["normalized_cer_original"]
        preprocessed = row["normalized_cer_preprocessed"]
        if preprocessed < original:
            improved += 1
        elif preprocessed > original:
            worsened += 1
        else:
            unchanged += 1
    return {
        "improved": improved,
        "unchanged": unchanged,
        "worsened": worsened,
        "rule": (
            "Compared on normalized CER. Improved means the preprocessed "
            "rate is lower than the original rate."
        ),
    }


def _mean(details, key):
    """Return the arithmetic mean of one numeric detail field."""
    return sum(row[key] for row in details) / len(details)


def _write_details(path, details):
    """Write one CSV row per evaluated image."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_COLUMNS)
        writer.writeheader()
        for row in details:
            writer.writerow(
                {
                    column: _csv_value(row[column])
                    for column in DETAIL_COLUMNS
                }
            )


def _csv_value(value):
    """Format floats without changing their value class for text fields."""
    if isinstance(value, float):
        return f"{value:.10g}"
    return value


def _write_summary(path, summary):
    """Write the corpus summary as UTF-8 JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
