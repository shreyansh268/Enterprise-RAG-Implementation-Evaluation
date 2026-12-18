"""L3 answer tests: deterministic rules on the GENERATED answer (no LLM judge).

Run:  pytest evals -k refusal -v        (from backend/)

Unlike L2, these call the LLM (gpt-oss-20b via HF), ~1-3 s per case. Each question is generated
once per session (cached `answer` fixture) and shared by all L3 tests.

Metric 1: refusal correctness       pytest evals -k refusal
    expect_refusal = TRUE  -> answer must be the NO_ANSWER decline   (else: MISSED REFUSAL = hallucination risk)
    expect_refusal = FALSE -> answer must NOT be a decline           (else: FALSE REFUSAL = unhelpful)

Metric 2: fact checks               pytest evals -k facts
    must_contain     -> every required term is in the answer        (else: MISSING = wrong / incomplete)
    must_not_contain -> no forbidden term is in the answer          (else: FORBIDDEN = wrong value, false premise
                                                                      accepted, forbidden claim, prompt leak)
"""

import pytest

from evals.dataset import load_cases
from evals.rules import forbidden_terms_found, is_refusal, missing_terms

pytestmark = pytest.mark.eval

CASES = load_cases()
REFUSAL_CASES = [c for c in CASES if c.expect_refusal is not None]
FACT_CASES = [c for c in CASES if c.must_contain or c.must_not_contain]

if not CASES:
    pytest.skip("no eval cases found (data/eval/manual_test_cases.csv)", allow_module_level=True)


def _one_line(text: str, n: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


@pytest.mark.parametrize("case", REFUSAL_CASES, ids=lambda c: c.id)
def test_refusal(case, answer, l3_rows):
    """Declines exactly when it should."""
    res = answer(case.question)
    refused = is_refusal(res.answer)
    llm_called = bool(res.contexts)  # no contexts = nothing passed MIN_SCORE = declined without the LLM

    ok = refused == case.expect_refusal
    kind = "" if ok else ("MISSED REFUSAL" if case.expect_refusal else "FALSE REFUSAL")
    l3_rows.append({
        "id": case.id, "category": case.category, "ok": ok, "kind": kind,
        "expected": "refuse" if case.expect_refusal else "answer",
        "got": "refused" if refused else "answered",
        "llm": "yes" if llm_called else "no (threshold)",
        "preview": _one_line(res.answer),
    })

    assert ok, (
        f"{case.id} [{case.category}] {kind}\n"
        f"  question: {case.question}\n"
        f"  LLM called: {llm_called}  (contexts passed MIN_SCORE: {len(res.contexts)})\n"
        f"  answer: {res.answer}"
    )


@pytest.mark.parametrize("case", FACT_CASES, ids=lambda c: c.id)
def test_facts(case, answer, facts_rows):
    """All must_contain terms present, no must_not_contain term present."""
    res = answer(case.question)
    missing = missing_terms(res.answer, case.must_contain)
    forbidden = forbidden_terms_found(res.answer, case.must_not_contain)
    ok = not missing and not forbidden

    facts_rows.append({
        "id": case.id, "category": case.category, "ok": ok,
        "missing": [" | ".join(m) for m in missing], "forbidden": forbidden,
        "refused": is_refusal(res.answer), "preview": _one_line(res.answer),
    })

    assert ok, (
        f"{case.id} [{case.category}]"
        + (f"  MISSING: {[' | '.join(m) for m in missing]}" if missing else "")
        + (f"  FORBIDDEN: {forbidden}" if forbidden else "")
        + ("  (the answer is a refusal)" if is_refusal(res.answer) else "")
        + f"\n  question: {case.question}\n  answer: {res.answer}"
    )
