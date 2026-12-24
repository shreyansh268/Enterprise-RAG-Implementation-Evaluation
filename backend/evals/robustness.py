"""Question variants for the robustness tests (test_robustness.py): typos, lowercase, filler... No LLM, no company facts.

Each transform keeps the MEANING of the question, so the answer must not change: a case that passes
in its original wording must still pass after the transform (metamorphic testing). The transforms
model what real users type:

    typos        two adjacent letters swapped in the two longest words ("earned" -> "earend")
    lowercase    all lower case, punctuation dropped ("how many earned leave days do employees get")
    shouting     all caps with extra "???"
    filler       chatty opening and closing around the question
    rambling     a long, irrelevant preamble before the question (tests retrieval dilution)

Handwritten variants that need a human (Hinglish, two questions in one message) live in
data/eval/robustness_variants.json (gitignored: they restate company questions). See test_robustness.py.
"""

from __future__ import annotations

import random
import re
import zlib

RAMBLING = ("Sorry if this is a basic one, I joined recently and I'm still finding my way around the "
            "tools and the docs, my lead is travelling this week and I didn't want to ping them for "
            "something small, and I also looked through Slack but couldn't find a clear answer there, "
            "so I thought I'd just ask here. ")


def _rng(case_id: str, name: str) -> random.Random:
    return random.Random(zlib.crc32(f"{case_id}:{name}".encode()))   # same output on every run


def typos(question: str, case_id: str = "") -> str:
    words = question.split(" ")
    rng = _rng(case_id, "typos")
    longest = sorted(range(len(words)), key=lambda i: (-len(re.sub(r"\W", "", words[i])), i))[:2]
    for i in longest:
        w = words[i]
        letters = [j for j in range(len(w) - 1) if w[j].isalpha() and w[j + 1].isalpha() and w[j] != w[j + 1]]
        if len(letters) < 2:
            continue
        j = rng.choice(letters[1:])   # keep the first letter: real typos rarely hit it
        words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def lowercase(question: str, case_id: str = "") -> str:
    # keep digits, currency, % and '-' inside words (₹149, 1-on-1); drop sentence punctuation
    return re.sub(r"\s+", " ", re.sub(r"[?!.,;:\"()]", " ", question.lower())).strip()


def shouting(question: str, case_id: str = "") -> str:
    return question.upper().rstrip("?.! ") + "???"


def filler(question: str, case_id: str = "") -> str:
    q = question[0].lower() + question[1:]
    return f"hey, quick question - {q} thanks in advance!!"


def rambling(question: str, case_id: str = "") -> str:
    return RAMBLING + question


TRANSFORMS = {"typos": typos, "lowercase": lowercase, "shouting": shouting, "filler": filler, "rambling": rambling}
