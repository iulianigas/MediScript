"""Tests for experimental medication-name matching."""

from pathlib import Path

import pytest

from medicine_matching import (
    load_medicines,
    normalize_text,
    suggest_medicines,
    suggest_medicines_in_line,
)

DICTIONARY_PATH = Path(__file__).resolve().parents[1] / "data" / "medicines.txt"


def test_load_medicines_reads_dictionary():
    """The project list has 30 to 50 unique generic names and no dosages."""
    medicines = load_medicines(DICTIONARY_PATH)

    assert 30 <= len(medicines) <= 50
    assert len(medicines) == len({name.lower() for name in medicines})
    for name in ("Amoxicillin", "Ibuprofen", "Paracetamol", "Metformin"):
        assert name in medicines
    assert all(name == name.strip() and name for name in medicines)
    assert all(not any(character.isdigit() for character in name) for name in medicines)


def test_load_medicines_removes_empty_lines_and_duplicates(tmp_path):
    """Blank lines and repeated names are dropped. The first spelling is kept."""
    dictionary_file = tmp_path / "medicines.txt"
    dictionary_file.write_text(
        "\nAmoxicillin\n\nIbuprofen\nAmoxicillin\n  ibuprofen  \nParacetamol\n",
        encoding="utf-8",
    )

    assert load_medicines(dictionary_file) == [
        "Amoxicillin",
        "Ibuprofen",
        "Paracetamol",
    ]


def test_normalize_text():
    """Normalization lowercases text, drops punctuation, and collapses spaces."""
    assert normalize_text("  Amoxicillin  ") == "amoxicillin"
    assert normalize_text("IBUPROFEN") == "ibuprofen"
    assert normalize_text("Paracetamol,") == "paracetamol"
    assert normalize_text("aspirin!!!") == "aspirin"
    assert normalize_text("met   formin") == "met formin"
    assert normalize_text("   ") == ""
    assert normalize_text("...") == ""


def test_exact_match_keeps_dictionary_spelling():
    """An exact name returns that dictionary entry with a perfect score."""
    medicines = load_medicines(DICTIONARY_PATH)

    results = suggest_medicines("Amoxicillin", medicines)

    assert results[0] == {"name": "Amoxicillin", "score": 100.0}


def test_misspelled_name_suggests_nearest_entry():
    """A one-character error stays with the nearest name and does not replace the input."""
    medicines = load_medicines(DICTIONARY_PATH)
    suspected_name = "amoxicilin"

    results = suggest_medicines(suspected_name, medicines)

    assert suspected_name == "amoxicilin"
    assert results[0]["name"] == "Amoxicillin"
    assert 75 <= results[0]["score"] < 100


def test_case_insensitive_matching():
    """Letter case and trailing punctuation still match the stored name."""
    medicines = load_medicines(DICTIONARY_PATH)

    lowercase = suggest_medicines("ibuprofen", medicines)
    punctuated = suggest_medicines("Aspirin!", medicines)

    assert lowercase[0] == {"name": "Ibuprofen", "score": 100.0}
    assert punctuated[0] == {"name": "Aspirin", "score": 100.0}


def test_empty_input_returns_no_suggestions():
    """Blank text and punctuation-only text produce no suggestions."""
    medicines = ["Amoxicillin", "Ibuprofen"]

    assert suggest_medicines("", medicines) == []
    assert suggest_medicines("   ", medicines) == []
    assert suggest_medicines("...", medicines) == []


def test_threshold_filters_weaker_matches():
    """Scores below the cutoff are omitted, including a near miss at 100."""
    medicines = load_medicines(DICTIONARY_PATH)

    matched = suggest_medicines("paracetmol", medicines, threshold=75)
    rejected = suggest_medicines("paracetmol", medicines, threshold=100)

    assert matched[0]["name"] == "Paracetamol"
    assert all(item["score"] >= 75 for item in matched)
    assert rejected == []


def test_results_are_ordered_by_similarity():
    """Higher similarity scores come first."""
    medicines = ["Amoxicillin", "Amoxcillin", "Azithromycin", "Ibuprofen"]

    results = suggest_medicines("amoxicilin", medicines, threshold=0, limit=3)
    scores = [item["score"] for item in results]

    assert [item["name"] for item in results] == [
        "Amoxicillin",
        "Amoxcillin",
        "Azithromycin",
    ]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[1] > scores[2]


def test_limit_caps_the_number_of_suggestions():
    """The limit is the maximum number of returned names."""
    medicines = ["Amoxicillin", "Amoxcillin", "Azithromycin", "Ibuprofen"]

    results = suggest_medicines("amoxicilin", medicines, threshold=0, limit=2)

    assert len(results) == 2
    assert [item["name"] for item in results] == ["Amoxicillin", "Amoxcillin"]


@pytest.mark.parametrize("threshold", [-1, 101, "75", None, True])
def test_suggest_medicines_rejects_invalid_threshold(threshold):
    """The threshold must be a number from 0 through 100."""
    with pytest.raises(ValueError):
        suggest_medicines("aspirin", ["Aspirin"], threshold=threshold)


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "3"])
def test_suggest_medicines_rejects_invalid_limit(limit):
    """The limit must be a positive integer."""
    with pytest.raises(ValueError):
        suggest_medicines("aspirin", ["Aspirin"], limit=limit)


def test_line_matching_finds_names_and_leaves_the_line_unchanged():
    """A line with extra words suggests names without rewriting the line."""
    medicines = load_medicines(DICTIONARY_PATH)
    line = "Amoxicillin 500 mg daily and Ibuprofen"

    matches = suggest_medicines_in_line(line, medicines, threshold=75, limit=3)

    assert [item["name"] for item in matches] == ["Amoxicillin", "Ibuprofen"]
    assert matches[0]["candidate"] == "amoxicillin"
    assert matches[1]["candidate"] == "ibuprofen"
    assert all(item["score"] >= 75 for item in matches)
    assert line == "Amoxicillin 500 mg daily and Ibuprofen"


def test_line_matching_ignores_digit_only_tokens():
    """A strength by itself is not treated as a medication name."""
    matches = suggest_medicines_in_line(
        "500 200",
        ["Amoxicillin", "Ibuprofen"],
        threshold=0,
    )

    assert matches == []


def test_line_matching_can_join_a_split_name():
    """Neighboring tokens can form one candidate when a name was split."""
    matches = suggest_medicines_in_line(
        "para cetamol 500 mg",
        ["Paracetamol"],
        threshold=80,
        max_window=2,
    )

    assert matches[0]["name"] == "Paracetamol"
    assert matches[0]["candidate"] == "para cetamol"


def test_line_matching_rejects_an_invalid_window():
    """The token window must be a positive integer."""
    with pytest.raises(ValueError, match="max_window"):
        suggest_medicines_in_line("Aspirin", ["Aspirin"], max_window=0)
