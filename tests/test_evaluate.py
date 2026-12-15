"""Tests for the preprocessing evaluation metrics.

Model calls are mocked. These tests do not download TrOCR weights and do not
record handwritten results.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import evaluate
from evaluate import (
    character_edits,
    corpus_error_rates,
    evaluate_dataset,
    load_manifest,
    normalize_for_metrics,
    sentence_error_rates,
)


def _write_image(path):
    """Save a small RGB image that the real preprocessor can accept."""
    image = np.full((32, 64, 3), 255, dtype=np.uint8)
    image[10:22, 8:56] = 20
    Image.fromarray(image).save(path)


def _write_manifest(directory, rows):
    """Write a ground-truth CSV and return its path."""
    path = Path(directory) / "ground_truth.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "ground_truth", "category"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_perfect_prediction_has_zero_error():
    rates = sentence_error_rates("Amoxicillin", "Amoxicillin")
    assert rates == {
        "strict_cer": 0.0,
        "strict_wer": 0.0,
        "normalized_cer": 0.0,
        "normalized_wer": 0.0,
    }


def test_character_substitution_insertion_and_deletion():
    substitution = character_edits("cat", "car")
    insertion = character_edits("cat", "cart")
    deletion = character_edits("cat", "ca")
    assert substitution["substitutions"] == 1
    assert substitution["insertions"] == 0
    assert substitution["deletions"] == 0
    assert insertion["substitutions"] == 0
    assert insertion["insertions"] == 1
    assert insertion["deletions"] == 0
    assert deletion["substitutions"] == 0
    assert deletion["insertions"] == 0
    assert deletion["deletions"] == 1
    assert sentence_error_rates("cat", "car")["strict_cer"] == pytest.approx(1 / 3)
    assert sentence_error_rates("cat", "cart")["strict_cer"] == pytest.approx(1 / 3)
    assert sentence_error_rates("cat", "ca")["strict_cer"] == pytest.approx(1 / 3)


def test_normalization_rules():
    assert normalize_for_metrics("Amoxicillin.") == "amoxicillin"
    assert normalize_for_metrics("A1, B2") == "a1 b2"
    assert normalize_for_metrics("Hello   World") == "hello world"
    assert normalize_for_metrics("Dose 1.") == "dose 1"
    rates = sentence_error_rates("Hello,", "hello")
    assert rates["strict_cer"] > 0
    assert rates["strict_wer"] == 1.0
    assert rates["normalized_cer"] == 0.0
    assert rates["normalized_wer"] == 0.0
    spaced = sentence_error_rates("a  b", "a b")
    assert spaced["strict_cer"] > 0
    assert spaced["strict_wer"] == 0.0
    assert sentence_error_rates("Hello", "hello")["strict_wer"] == 1.0
    assert sentence_error_rates("Hello,", "Hello")["strict_wer"] == 1.0
    assert sentence_error_rates("Hello  World", "Hello World")["strict_wer"] == 0.0


def test_corpus_rates_are_not_the_mean_of_image_rates():
    references = ["a", "aaaa"]
    hypotheses = ["b", "aaaa"]
    rates = corpus_error_rates(references, hypotheses)
    per_image = [
        sentence_error_rates(reference, hypothesis)["strict_cer"]
        for reference, hypothesis in zip(references, hypotheses)
    ]
    assert per_image == pytest.approx([1.0, 0.0])
    assert sum(per_image) / len(per_image) == pytest.approx(0.5)
    assert rates["strict_cer"] == pytest.approx(0.2)
    assert rates["normalized_cer"] == pytest.approx(0.2)

    word_rates = corpus_error_rates(["a", "b c"], ["x", "b c"])
    assert word_rates["strict_wer"] == pytest.approx(1 / 3)


def test_load_manifest_reads_rows_relative_to_the_csv(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    _write_image(image_dir / "line.png")
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "image_path": "images/line.png",
                "ground_truth": "Amoxicillin",
                "category": "synthetic_font",
            }
        ],
    )
    samples = load_manifest(manifest)
    assert len(samples) == 1
    assert samples[0]["image_path"] == "images/line.png"
    assert samples[0]["ground_truth"] == "Amoxicillin"
    assert samples[0]["category"] == "synthetic_font"
    assert samples[0]["resolved_path"].is_file()


def test_missing_image_is_rejected(tmp_path):
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "image_path": "images/absent.png",
                "ground_truth": "Amoxicillin",
                "category": "synthetic_font",
            }
        ],
    )
    with pytest.raises(FileNotFoundError, match="images/absent.png"):
        load_manifest(manifest)


def test_empty_ground_truth_is_rejected(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    _write_image(image_dir / "line.png")
    blank = _write_manifest(
        tmp_path,
        [
            {
                "image_path": "images/line.png",
                "ground_truth": "   ",
                "category": "synthetic_font",
            }
        ],
    )
    with pytest.raises(ValueError, match="Empty ground truth"):
        load_manifest(blank)

    punctuation = _write_manifest(
        tmp_path,
        [
            {
                "image_path": "images/line.png",
                "ground_truth": "...",
                "category": "synthetic_font",
            }
        ],
    )
    with pytest.raises(ValueError, match="empty after normalization"):
        load_manifest(punctuation)

    empty_file = tmp_path / "empty.csv"
    empty_file.write_text(
        "image_path,ground_truth,category\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no samples"):
        load_manifest(empty_file)


def test_output_files_and_corpus_summary(tmp_path, monkeypatch):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    _write_image(image_dir / "short.png")
    _write_image(image_dir / "long.png")
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "image_path": "images/short.png",
                "ground_truth": "a",
                "category": "synthetic_font",
            },
            {
                "image_path": "images/long.png",
                "ground_truth": "aaaa",
                "category": "synthetic_font",
            },
        ],
    )
    script = iter(["WARMUP", "b", "a", "aaaa", "bbbb"])
    shapes = []

    def fake_recognize(image, processor, model, device):
        shapes.append(image.ndim)
        return next(script)

    def fail_if_called(device):
        raise AssertionError("model should not load")

    monkeypatch.setattr(evaluate, "recognize_text", fake_recognize)
    monkeypatch.setattr(evaluate, "load_model", fail_if_called)

    details_path = tmp_path / "results" / "evaluation_details.csv"
    summary_path = tmp_path / "results" / "evaluation_summary.json"
    details, summary = evaluate_dataset(
        manifest,
        details_path,
        summary_path,
        processor=object(),
        model=object(),
        device=torch.device("cpu"),
        origin="unit-test origin",
    )

    assert shapes == [3, 3, 2, 3, 2]
    assert [row["prediction_original"] for row in details] == ["b", "aaaa"]
    assert [row["prediction_preprocessed"] for row in details] == ["a", "bbbb"]
    assert "WARMUP" not in details_path.read_text(encoding="utf-8")
    assert summary["model"] == "microsoft/trocr-base-handwritten"
    assert summary["device"] == "cpu"
    assert summary["num_samples"] == 2
    assert summary["aggregate"]["original"]["strict_cer"] == pytest.approx(0.2)
    assert summary["aggregate"]["preprocessed"]["strict_cer"] == pytest.approx(0.8)
    assert summary["normalized_cer_changes"] == {
        "improved": 1,
        "unchanged": 0,
        "worsened": 1,
        "rule": summary["normalized_cer_changes"]["rule"],
    }
    assert summary["preprocessing"]["preprocessed"]["adaptive_thresholding"] is False

    with details_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0].keys()) == list(evaluate.DETAIL_COLUMNS)
    assert rows[0]["prediction_original"] == "b"
    assert rows[1]["prediction_preprocessed"] == "bbbb"
    assert float(rows[0]["strict_cer_original"]) == pytest.approx(1.0)
    assert float(rows[1]["strict_cer_original"]) == pytest.approx(0.0)

    written = json.loads(summary_path.read_text(encoding="utf-8"))
    assert written["num_samples"] == 2
    assert written["by_category"]["synthetic_font"]["num_samples"] == 2
    assert written["average_inference_time_seconds"]["original"] >= 0
    assert written["average_preprocessing_time_seconds"] >= 0
    assert written["sample_origin"] == "unit-test origin"
    assert "limitations" not in written
    assert (summary_path.parent / "corpus_cer.svg").is_file()
    assert (summary_path.parent / "corpus_wer.svg").is_file()
    assert (summary_path.parent / "sample_normalized_cer.svg").is_file()
