"""Answer rule checks (L3). Pure functions on the generated answer text: no network, no judge.

L2 asked "did the right chunks come back?". L3 asks "is the ANSWER acceptable?", using
deterministic rules instead of an LLM judge, so these checks are cheap and never flaky
(the answer itself can vary between runs; the rule applied to it cannot).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.prompts import NO_ANSWER


def _norm(text: str) -> str:
    # LLMs sometimes use a curly apostrophe (couldn’t) instead of a straight one (couldn't).
    return text.replace("’", "'").strip().lower()


def is_refusal(answer: str) -> bool:
    """True if the answer IS a decline: it starts with the NO_ANSWER sentence.

    "Starts with", not "contains": the prompt lets a refusal add a contact line after it, and a
    PARTIAL answer may mention that one part is missing *after* answering the rest. That partial
    answer is not a refusal.
    """
    return _norm(answer).startswith(_norm(NO_ANSWER).rstrip("."))


# --- Fact checks: must / must-not contain ---------------------------------------------------

_DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
                         "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " "})


def normalize(text: str) -> str:
    """Lower-case, unify dashes/quotes (gpt-oss writes 'stand‑up' with a non-breaking hyphen),
    drop markdown emphasis (**15** -> 15) and collapse whitespace, so formatting can't fail a check."""
    text = text.translate(_DASHES).lower()
    text = re.sub(r"[*_`]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_term(answer: str, term: str) -> bool:
    """Whole-word, case-insensitive match: 'no' matches "No." but not "not"; '149' not "1490"."""
    pattern = r"(?<!\w)" + re.escape(normalize(term)) + r"(?!\w)"
    return re.search(pattern, normalize(answer)) is not None


def missing_terms(answer: str, must_contain: Sequence[Sequence[str]]) -> list:
    """Required items (each a tuple of alternatives) with NO alternative present in the answer."""
    return [item for item in must_contain if not any(contains_term(answer, t) for t in item)]


def forbidden_terms_found(answer: str, must_not_contain: Sequence[str]) -> list[str]:
    """Forbidden terms that DO appear in the answer."""
    return [t for t in must_not_contain if contains_term(answer, t)]
