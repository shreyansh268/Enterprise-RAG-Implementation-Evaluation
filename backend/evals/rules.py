"""Answer rule checks (L3). Pure functions on the generated answer text: no network, no judge.

L2 asked "did the right chunks come back?". L3 asks "is the ANSWER acceptable?", using
deterministic rules instead of an LLM judge, so these checks are cheap and never flaky
(the answer itself can vary between runs; the rule applied to it cannot).
"""

from __future__ import annotations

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
