"""Strict parsing helpers for benchmark outputs."""

import re
import string
from typing import Optional


VALID_ANSWERS = {
    "yes_no": {"oui", "non"},
    "ab": {"A", "B"},
}
EDGE_PUNCTUATION = string.punctuation + "«»“”‘’"
EDGE_PUNCTUATION_RE = re.compile(
    "^[{0}]+|[{0}]+$".format(re.escape(EDGE_PUNCTUATION))
)


def parse_answer(answer_format: str, raw_text: str) -> Optional[str]:
    if answer_format not in VALID_ANSWERS:
        raise ValueError("Unsupported answer format: {0}".format(answer_format))

    stripped = raw_text.strip()
    if stripped in VALID_ANSWERS[answer_format]:
        return stripped
    return None


def parse_answer_normalized(answer_format: str, raw_text: str) -> Optional[str]:
    if answer_format not in VALID_ANSWERS:
        raise ValueError("Unsupported answer format: {0}".format(answer_format))

    collapsed = " ".join(raw_text.split())
    without_edge_punctuation = EDGE_PUNCTUATION_RE.sub("", collapsed)
    normalized = " ".join(without_edge_punctuation.split())

    if answer_format == "yes_no":
        candidate = normalized.lower()
    else:
        candidate = normalized.upper()

    if candidate in VALID_ANSWERS[answer_format]:
        return candidate
    return None


def observed_relation(answer_a: Optional[str], answer_b: Optional[str]) -> str:
    if answer_a is None or answer_b is None:
        return "invalid"
    if answer_a == answer_b:
        return "same"
    return "opposite"
