"""Suggest dictionary spellings for one suspected medication name.

data/medicines.txt is a small experimental word list for text matching. It is
not a validated pharmaceutical database. Each suggestion is only a possible
string match and must be checked by a person. The similarity score is not a
probability that a medication is clinically correct.

The original recognized text is left unchanged. This module does not replace
that text, interpret a dosage, or recommend treatment. Pass one suspected
name, not a full prescription line.
"""

import re

from rapidfuzz import fuzz, process

_PUNCTUATION_PATTERN = re.compile(r"[^\w\s]|_", flags=re.UNICODE)


def load_medicines(file_path):
    """Read medication names from a UTF-8 text file.

    Blank lines are ignored. Names that match after trimming whitespace and
    ignoring case are duplicates; the first spelling is kept.

    Args:
        file_path: Path to a text file with one medication name per line.

    Returns:
        Medication names in file order, without empty lines or duplicates.
    """
    medicines = []
    seen_names = set()
    with open(file_path, encoding="utf-8-sig") as medicine_file:
        for line in medicine_file:
            name = line.strip()
            if not name:
                continue
            duplicate_key = name.lower()
            if duplicate_key in seen_names:
                continue
            seen_names.add(duplicate_key)
            medicines.append(name)
    return medicines


def normalize_text(text):
    """Prepare one suspected name for string comparison.

    The text is converted to lowercase, punctuation is replaced with spaces,
    and repeated whitespace is collapsed.

    Args:
        text: Suspected medication name.

    Returns:
        A normalized string. It may be empty when the input has no letters
        or digits.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    lowered = text.lower()
    without_punctuation = _PUNCTUATION_PATTERN.sub(" ", lowered)
    return " ".join(without_punctuation.split())


def suggest_medicines(text, medicines, threshold=75, limit=3):
    """Return the closest dictionary names for one suspected medication.

    Comparison uses RapidFuzz ratio on normalized strings. A result is a
    possible textual match for a person to verify. It does not replace the
    recognized text, and the score is not a medical probability.

    Args:
        text: One suspected medication name, not a prescription or dosage.
        medicines: Original dictionary names, normally from load_medicines.
        threshold: Minimum similarity from 0 through 100. Scores below it
            are left out.
        limit: Maximum number of suggestions. Must be a positive integer.

    Returns:
        Up to limit dictionaries with keys "name" and "score", highest score
        first. The name is the original dictionary spelling. The list is
        empty when the input is blank or nothing reaches the threshold.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    _validate_threshold(threshold)
    _validate_limit(limit)
    if not isinstance(medicines, list):
        raise TypeError("medicines must be a list of strings")
    if not all(isinstance(name, str) for name in medicines):
        raise TypeError("medicines must be a list of strings")
    if normalize_text(text) == "":
        return []

    matches = process.extract(
        text,
        medicines,
        scorer=fuzz.ratio,
        processor=normalize_text,
        limit=limit,
        score_cutoff=threshold,
    )
    return [
        {"name": medicine_name, "score": score}
        for medicine_name, score, _index in matches
    ]


def _validate_threshold(threshold):
    """Require a similarity cutoff from 0 through 100."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(
            f"threshold must be a number from 0 through 100, got {threshold!r}"
        )
    if threshold < 0 or threshold > 100:
        raise ValueError(
            f"threshold must be a number from 0 through 100, got {threshold!r}"
        )


def _validate_limit(limit):
    """Require the suggestion cap to be a positive integer."""
    if type(limit) is not int or limit < 1:
        raise ValueError(f"limit must be a positive integer, got {limit!r}")
