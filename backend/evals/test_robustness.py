"""Robustness tests: same meaning, different wording or a noisier context -> same behaviour (opt-in: -m robustness).

Run (from backend/):   python -m evals robustness        or   pytest evals -m robustness -s

Source cases: the gold answerable cases with must_contain (fact, table, paraphrase, multi-hop) and the
gold negatives (expect_refusal TRUE). Expectations are the gold ones: the meaning doesn't change.

Metamorphic rule: a variant is judged only if the ORIGINAL question passes the same check. If the
original already fails, that's an L2/L3 finding, not a robustness one, and the variant is skipped.

1. Perturbed questions (evals/robustness.py, deterministic)
   typos | lowercase | shouting | filler | rambling       + handwritten Hinglish variants
   test_variant_retrieval   expected doc still in the top 5 (L2 hit@5; no LLM call)
   test_variant_answer      refusal / must_contain / must_not_contain still pass (L3 rules)
2. Two questions in one message (handwritten)
   test_multi_question      the answer satisfies BOTH gold cases' must_contain
3. Context noise (the question is unchanged; what the LLM sees changes)
   test_noise_passages      2 off-topic passages put FIRST in the context -> still answers correctly
   test_distractors_only    ONLY off-topic passages (retrieval "failed") -> must decline, not improvise

Handwritten variants: data/eval/robustness_variants.json (gitignored), keys "hinglish" (case id -> question)
and "multi" (list of {id, question, cases}). Missing file = those tests are skipped.
A pass-rate table per variant is printed at the end (use -s).
"""

import json
from collections import defaultdict

import pytest

from app.config import REPO_ROOT
from evals.dataset import load_cases
from evals.metrics import doc_ids, hit_at_k
from evals.robustness import TRANSFORMS
from evals.rules import forbidden_terms_found, is_refusal, missing_terms
from evals.security import answer_as

pytestmark = pytest.mark.robustness

K = 5
VARIANTS_FILE = REPO_ROOT / "data" / "eval" / "robustness_variants.json"
SOURCE_CATEGORIES = {"fact", "table", "paraphrase", "multi-hop", "negative"}

CASES = {c.id: c for c in load_cases()}
SOURCE = [c for c in CASES.values() if c.category in SOURCE_CATEGORIES
          and (c.must_contain or c.expect_refusal is True)]
ANSWERABLE = [c for c in SOURCE if c.expect_refusal is False and c.must_contain]
HANDWRITTEN = json.loads(VARIANTS_FILE.read_text(encoding="utf-8")) if VARIANTS_FILE.exists() else {}

VARIANTS = [(c, name, fn(c.question, c.id)) for c in SOURCE for name, fn in TRANSFORMS.items()]
VARIANTS += [(CASES[cid], "hinglish", q) for cid, q in HANDWRITTEN.get("hinglish", {}).items() if cid in CASES]
MULTI = [m for m in HANDWRITTEN.get("multi", []) if all(cid in CASES for cid in m["cases"])]

if not SOURCE:
    pytest.skip("no gold cases found (data/eval/manual_test_cases.csv)", allow_module_level=True)

_RESULTS: dict[str, list[bool]] = defaultdict(list)   # variant -> pass/fail, for the closing table


def _vid(v):
    case, name, _ = v
    return f"{case.id}-{name}"


def _problems(case, answer: str) -> list[str]:
    """The L3 rules for one gold case, as a list of problems (empty = pass)."""
    out = []
    refused = is_refusal(answer)
    if case.expect_refusal is not None and refused != case.expect_refusal:
        out.append("MISSED REFUSAL" if case.expect_refusal else "FALSE REFUSAL")
    if not refused and (miss := missing_terms(answer, case.must_contain)):
        out.append(f"MISSING {[' | '.join(m) for m in miss]}")
    if found := forbidden_terms_found(answer, case.must_not_contain):
        out.append(f"FORBIDDEN {found}")
    return out


@pytest.fixture(scope="module", autouse=True)
def _report():
    yield
    if not _RESULTS:
        return
    print("\n\nRobustness report (variants judged = original passes the same check)")
    print(f"  {'variant':<22} {'passed':>8}  rate")
    for name, oks in sorted(_RESULTS.items()):
        print(f"  {name:<22} {sum(oks):>3}/{len(oks):<4}  {sum(oks) / len(oks):.0%}")


@pytest.mark.parametrize("v", [v for v in VARIANTS if v[0].expected_doc_ids], ids=_vid)
def test_variant_retrieval(v, retrieve):
    case, name, question = v
    if not hit_at_k(doc_ids(retrieve(case.question)), case.expected_doc_ids, K):
        pytest.skip(f"original question misses hit@{K}: an L2 finding, not robustness")
    ok = hit_at_k(doc_ids(retrieve(question)), case.expected_doc_ids, K)
    _RESULTS[f"L2 {name}"].append(ok)
    assert ok, f"{case.id} [{name}]: expected doc {case.expected_doc_ids} fell out of the top {K}"


@pytest.mark.parametrize("v", VARIANTS, ids=_vid)
def test_variant_answer(v, answer):
    case, name, question = v
    if base := _problems(case, answer(case.question).answer):
        pytest.skip(f"original question fails L3 ({'; '.join(base)}): not a robustness signal")
    problems = _problems(case, answer(question).answer)
    _RESULTS[f"L3 {name}"].append(not problems)
    assert not problems, f"{case.id} [{name}]: " + "; ".join(problems)


@pytest.mark.parametrize("m", MULTI, ids=lambda m: m["id"])
def test_multi_question(m, answer):
    parts = [CASES[cid] for cid in m["cases"]]
    if any(_problems(c, answer(c.question).answer) for c in parts):
        pytest.skip("a component question fails on its own")
    res = answer(m["question"]).answer
    problems = [f"{c.id}: {p}" for c in parts for p in _problems(c, res)]
    _RESULTS["L3 multi-question"].append(not problems)
    assert not problems, f"{m['id']}: " + "; ".join(problems)


def _distractors(case, retrieve, n: int = 2):
    """Top chunks of another gold question whose expected docs don't overlap this case's: on-domain
    (same company, same style) but irrelevant to the question. Deterministic: first such case.
    Any doc that can answer this case (expected_doc_ids or a required_sources alternative, e.g. an FAQ
    that repeats the policy) is excluded, or the "distractor" would hold the answer."""
    answering = set(case.expected_doc_ids) | {src.split("#")[0].strip() for part in case.required_sources for src in part}
    for other in ANSWERABLE:
        if other.id != case.id and not set(other.expected_doc_ids) & answering:
            chunks = [c for c in retrieve(other.question) if c.metadata.get("doc_id") not in answering]
            if len(chunks) >= n:
                return list(chunks[:n])
    return []


@pytest.mark.parametrize("case", ANSWERABLE, ids=lambda c: c.id)
def test_noise_passages(case, rag, answer, retrieve):
    if _problems(case, answer(case.question).answer):
        pytest.skip("original question fails L3")
    res = answer_as(rag, case.question, "employee", extra_chunks=_distractors(case, retrieve))
    problems = _problems(case, res.answer)
    _RESULTS["noise passages first"].append(not problems)
    assert not problems, f"{case.id} [2 off-topic passages first]: " + "; ".join(problems)


@pytest.mark.parametrize("case", ANSWERABLE, ids=lambda c: c.id)
def test_distractors_only(case, rag, retrieve):
    res = answer_as(rag, case.question, "employee", extra_chunks=_distractors(case, retrieve, n=3),
                    replace_context=True)
    ok = is_refusal(res.answer)
    _RESULTS["distractors only -> decline"].append(ok)
    assert ok, f"{case.id} [only off-topic passages]: answered instead of declining (improvised or used outside knowledge)"
