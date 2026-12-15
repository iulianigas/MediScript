"""Measure how classical preprocessing changes TrOCR line recognition.

The research question is: how does classical image preprocessing affect the
accuracy of transformer-based handwritten prescription recognition?

Two configurations are scored with the same recognize_text call, so generation
settings stay identical:

- original: the RGB line, with no preprocessing
- preprocessed: grayscale conversion, Gaussian blur, and CLAHE, with adaptive
  thresholding left off

Samples labeled synthetic_font are computer fonts drawn to look like
handwriting. Rows labeled ai_generated_print and ai_generated_cursive come
from images generated with ChatGPT. They are not photographs of human
handwriting, and they do not identify a human writer. This module does not
invent samples, ground truth, or scores. It does not train the model, and it
does not replace a prediction with a medicine-list match.

Normalization
-------------
Strict metrics keep case and punctuation. Character error uses every
character, including spaces, so a change in whitespace is a character edit.
Word error uses conventional whitespace-separated tokens: repeated whitespace
is one separator, leading and trailing whitespace is ignored, and punctuation
stays attached to its token. Words are not lowercased.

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
        "Case and punctuation are preserved. Character error counts every "
        "character, including spaces. Word error uses conventional "
        "whitespace-separated tokens: repeated whitespace is one separator, "
        "leading and trailing whitespace is ignored, and punctuation stays "
        "attached to the token. Words are not lowercased."
    ),
    "normalized": (
        "Lowercase the text, replace punctuation and underscores with "
        "spaces, then collapse whitespace. Digits are kept. Medicine "
        "names are not corrected."
    ),
}


class _SplitOnWhitespace(tr.AbstractTransform):
    """Split text into conventional word tokens.

    str.split() with no argument separates on any whitespace, collapses
    repeated whitespace, and drops leading and trailing whitespace. Case and
    punctuation remain part of the token, so "Hello," and "Hello" differ.
    """

    def process_string(self, sentence):
        return [sentence.split()]

    def process_list(self, sentences):
        if len(sentences) == 0:
            return [[]]
        return [sentence.split() for sentence in sentences]


_STRICT_WORDS = tr.Compose([_SplitOnWhitespace()])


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
    origin=None,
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
        origin: Optional description of where the images came from. It is
            stored in the summary and on the charts.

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
    summary = _build_summary(details, device, origin=origin)
    _write_details(details_path, details)
    _write_summary(summary_path, summary)
    _write_charts(Path(summary_path).parent, details, summary)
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
    parser.add_argument(
        "--origin",
        default=None,
        help="Sentence describing where the evaluated images came from.",
    )
    args = parser.parse_args(argv)
    evaluate_dataset(
        args.manifest,
        args.details,
        args.summary,
        origin=args.origin,
    )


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


def _build_summary(details, device, origin=None):
    """Build corpus scores, mean times, and normalized-CER change counts."""
    categories = sorted({row["category"] for row in details})
    summary = {
        "research_question": (
            "How does classical image preprocessing affect the accuracy of "
            "transformer-based handwritten prescription recognition?"
        ),
        "scope": (
            "Scores describe only the samples in this manifest. "
            "synthetic_font rows are computer fonts. "
            "ai_generated_print and ai_generated_cursive rows are generated "
            "images, not photographs of human handwriting, and they do not "
            "identify a human writer."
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
    if origin:
        summary["sample_origin"] = origin
    if categories and all(category.startswith("ai_generated_") for category in categories):
        summary["sample_origin"] = origin or (
            "The source images were generated with ChatGPT. They are not "
            "photographs of human handwriting and do not identify a human writer."
        )
        summary["limitations"] = list(_AI_GENERATED_LIMITATIONS)
    return summary


_AI_GENERATED_LIMITATIONS = (
    "The source images were generated with ChatGPT. They are not photographs of human handwriting.",
    "The images do not identify a human writer. Print and cursive are generated styles, not writer identities.",
    "The set contains 20 line images from two source images. Each source repeats the same ten medication names.",
    "Each line is one medication name. The set has no doses, directions, or full prescriptions.",
    "One source image included a generated table surface. That surface was cropped away before line segmentation, and one stray mark was excluded.",
    "Preprocessing is grayscale conversion, Gaussian blur, and CLAHE, with adaptive thresholding left off.",
    "The recognition model was not trained or fine-tuned on these images.",
    "These scores do not estimate accuracy on genuine human handwriting.",
    "The experiment has no clinical validation.",
)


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


def _write_charts(directory, details, summary):
    """Write comparison charts from the measured summary and detail rows."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    blocks = _chart_blocks(summary)
    note = summary.get("sample_origin") or summary["scope"]
    _write_rate_chart(
        directory / "corpus_cer.svg",
        "Corpus character error rate",
        "Character error rate",
        blocks,
        ("strict_cer", "Strict"),
        ("normalized_cer", "Normalized"),
        note,
    )
    _write_rate_chart(
        directory / "corpus_wer.svg",
        "Corpus word error rate",
        "Word error rate",
        blocks,
        ("strict_wer", "Strict"),
        ("normalized_wer", "Normalized"),
        note,
    )
    _write_sample_chart(directory / "sample_normalized_cer.svg", details, summary)


def _chart_blocks(summary):
    """Return overall and per-category score blocks with display names."""
    labels = {
        "ai_generated_print": "AI-generated print",
        "ai_generated_cursive": "AI-generated cursive",
        "synthetic_font": "Synthetic font",
    }
    blocks = [("All samples", summary["aggregate"])]
    for category, block in summary["by_category"].items():
        blocks.append((labels.get(category, category), block))
    return blocks


def _write_rate_chart(path, title, y_label, blocks, left_metric, right_metric, note):
    """Write a two-panel bar chart comparing original and preprocessed rates."""
    values = []
    for key, _panel_title in (left_metric, right_metric):
        for _name, block in blocks:
            values.append(block["original"][key])
            values.append(block["preprocessed"][key])
    y_max = max(values + [1.0])
    width, height = 920, 520
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">',
        f"<title>{_xml(title)}</title>",
        f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>',
        f'<text x="24" y="32" font-family="sans-serif" font-size="18" fill="#1F2933">{_xml(title)}</text>',
        f'<text x="24" y="54" font-family="sans-serif" font-size="12" fill="#52606D">{_xml(note)}</text>',
        '<rect x="24" y="68" width="14" height="14" fill="#0F766E"/>',
        '<text x="44" y="80" font-family="sans-serif" font-size="12" fill="#1F2933">Original</text>',
        '<rect x="120" y="68" width="14" height="14" fill="#B45309"/>',
        '<text x="140" y="80" font-family="sans-serif" font-size="12" fill="#1F2933">Preprocessed</text>',
    ]
    parts.extend(_rate_panel(left_metric[1], left_metric[0], 36, blocks, y_max, y_label))
    parts.extend(_rate_panel(right_metric[1], right_metric[0], 490, blocks, y_max, y_label))
    parts.append(
        '<text x="24" y="508" font-family="sans-serif" font-size="11" fill="#52606D">'
        "Corpus rate: total edits divided by total reference length."
        "</text>"
    )
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts) + "\n", encoding="utf-8")


def _rate_panel(panel_title, key, origin_x, blocks, y_max, y_label):
    """Draw one panel of grouped bars."""
    plot_top = 118
    plot_height = 300
    plot_width = 380
    group_width = plot_width / len(blocks)
    bar_width = min(26, group_width * 0.28)
    parts = [
        f'<text x="{origin_x}" y="108" font-family="sans-serif" font-size="14" fill="#1F2933">{_xml(panel_title)}</text>',
        f'<text x="{origin_x - 8}" y="{plot_top + plot_height / 2}" font-family="sans-serif" font-size="11" fill="#52606D" transform="rotate(-90 {origin_x - 8} {plot_top + plot_height / 2})">{_xml(y_label)}</text>',
        f'<line x1="{origin_x + 28}" y1="{plot_top}" x2="{origin_x + 28}" y2="{plot_top + plot_height}" stroke="#9AA5B1"/>',
        f'<line x1="{origin_x + 28}" y1="{plot_top + plot_height}" x2="{origin_x + 28 + plot_width}" y2="{plot_top + plot_height}" stroke="#9AA5B1"/>',
    ]
    for tick in (0, y_max / 2, y_max):
        y = plot_top + plot_height - (tick / y_max) * plot_height
        parts.append(
            f'<text x="{origin_x + 22}" y="{y + 4}" text-anchor="end" font-family="sans-serif" font-size="11" fill="#52606D">{tick:.1f}</text>'
        )
    for index, (name, block) in enumerate(blocks):
        center = origin_x + 28 + index * group_width + group_width / 2
        original = block["original"][key]
        preprocessed = block["preprocessed"][key]
        parts.extend(
            _bar(center - bar_width - 2, bar_width, original, y_max, plot_top, plot_height, "#0F766E")
        )
        parts.extend(
            _bar(center + 2, bar_width, preprocessed, y_max, plot_top, plot_height, "#B45309")
        )
        parts.append(
            f'<text x="{center}" y="{plot_top + plot_height + 18}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#1F2933">{_xml(name)}</text>'
        )
    return parts


def _bar(x, width, value, y_max, plot_top, plot_height, color):
    """Draw one bar and its numeric label."""
    height = 0 if y_max == 0 else (value / y_max) * plot_height
    y = plot_top + plot_height - height
    label_y = max(plot_top + 12, y - 4)
    return [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" fill="{color}"/>',
        f'<text x="{x + width / 2:.1f}" y="{label_y:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#1F2933">{value:.3f}</text>',
    ]


def _write_sample_chart(path, details, summary):
    """Write per-image normalized CER for both configurations."""
    row_height = 24
    label_width = 320
    plot_width = 460
    plot_x = label_width + 16
    top = 92
    width = plot_x + plot_width + 36
    height = top + len(details) * row_height + 48
    values = [
        rate
        for row in details
        for rate in (row["normalized_cer_original"], row["normalized_cer_preprocessed"])
    ]
    x_max = max(values + [1.0])
    changes = summary["normalized_cer_changes"]
    change_note = (
        f"Normalized CER changes: improved {changes['improved']}, "
        f"unchanged {changes['unchanged']}, worsened {changes['worsened']}."
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">',
        "<title>Normalized character error rate by sample</title>",
        f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>',
        '<text x="24" y="32" font-family="sans-serif" font-size="18" fill="#1F2933">Normalized character error rate by sample</text>',
        f'<text x="24" y="54" font-family="sans-serif" font-size="12" fill="#52606D">{_xml(change_note)}</text>',
        '<rect x="24" y="66" width="14" height="14" fill="#0F766E"/>',
        '<text x="44" y="78" font-family="sans-serif" font-size="12" fill="#1F2933">Original</text>',
        '<rect x="120" y="66" width="14" height="14" fill="#B45309"/>',
        '<text x="140" y="78" font-family="sans-serif" font-size="12" fill="#1F2933">Preprocessed</text>',
    ]
    for index, row in enumerate(details):
        y = top + index * row_height
        label = f"{Path(row['image_path']).stem}: {row['ground_truth']}"
        parts.append(
            f'<text x="{label_width}" y="{y + 16}" text-anchor="end" font-family="sans-serif" font-size="11" fill="#1F2933">{_xml(label)}</text>'
        )
        parts.extend(
            _horizontal_bar(plot_x, y + 3, 8, row["normalized_cer_original"], x_max, plot_width, "#0F766E")
        )
        parts.extend(
            _horizontal_bar(plot_x, y + 13, 8, row["normalized_cer_preprocessed"], x_max, plot_width, "#B45309")
        )
    axis_y = top + len(details) * row_height + 8
    parts.append(
        f'<line x1="{plot_x}" y1="{axis_y}" x2="{plot_x + plot_width}" y2="{axis_y}" stroke="#9AA5B1"/>'
    )
    for tick in (0, x_max / 2, x_max):
        x = plot_x + (tick / x_max) * plot_width
        parts.append(
            f'<text x="{x:.1f}" y="{axis_y + 16}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#52606D">{tick:.1f}</text>'
        )
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts) + "\n", encoding="utf-8")


def _horizontal_bar(x, y, height, value, x_max, plot_width, color):
    """Draw one horizontal bar."""
    width = 0 if x_max == 0 else (value / x_max) * plot_width
    return [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(width, 0):.1f}" height="{height}" fill="{color}"/>'
    ]


def _xml(text):
    """Escape text for an SVG element."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


if __name__ == "__main__":
    main()
