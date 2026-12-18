"""L2 retrieval tests: did the right document come back?

Run:  pytest evals -v            (from backend/)
      pytest evals -k TC05       (one case)

No LLM is involved: we only embed the question and search Pinecone. These tests are
cheap, fast (~0.5 s per case) and deterministic. Same index + same question = same ranking.
"""

import os

import pytest

from evals.dataset import load_cases
from evals.metrics import (
    doc_ids,
    first_relevant_rank,
    hit_at_k,
    missing_requirements,
    recall_at_k,
    reciprocal_rank,
)

pytestmark = pytest.mark.eval

# Default 5 = TOP_K in .env: what the LLM actually sees.
# Override to experiment, e.g. PowerShell:  $env:EVAL_K = "3"; python -m pytest evals
K = int(os.environ.get("EVAL_K", "5"))

# Only cases that have a correct source. Negative / injection cases are tested elsewhere.
RETRIEVAL_CASES = [c for c in load_cases() if c.expected_doc_ids]

if not RETRIEVAL_CASES:
    pytest.skip("no eval cases found (data/eval/manual_test_cases.csv)", allow_module_level=True)


@pytest.mark.parametrize("case", RETRIEVAL_CASES, ids=lambda c: c.id)
def test_hit_at_k(case, retrieve, l2_rows):
    """At least one of the top-K chunks must come from an expected document."""
    chunks = retrieve(case.question)
    ranked = doc_ids(chunks)
    rank = first_relevant_rank(ranked, case.expected_doc_ids)
    hit = hit_at_k(ranked, case.expected_doc_ids, K)

    l2_rows.append({
        "id": case.id, "category": case.category, "k": K, "hit": hit, "rank": rank,
        "top1_score": chunks[0].score if chunks else 0.0,
        "expected": case.expected_doc_ids, "top3": ranked[:3],
    })

    assert hit, (
        f"{case.id} [{case.category}] none of {list(case.expected_doc_ids)} in top-{K}.\n"
        f"  question: {case.question}\n"
        f"  top-{K}:   {ranked[:K]}\n"
        f"  first relevant rank: {rank}"
    )


# Baseline (first run) MRR@5 = 0.849. One case slipping rank 1 -> 2 costs 0.5/21 = 0.024,
# so 0.80 tolerates ~2 such slips before failing. Re-baseline after deliberate changes.
MRR_THRESHOLD = 0.80


def test_mrr(retrieve):
    """Mean reciprocal rank over ALL cases: one aggregate test, not one per case.

    Computed independently from test_hit_at_k (no shared state), so `-k mrr` works on its own.
    retrieve() is cached, so questions already searched cost no extra API calls.
    """
    rrs = {}
    for case in RETRIEVAL_CASES:
        ranked = doc_ids(retrieve(case.question))
        rrs[case.id] = reciprocal_rank(ranked, case.expected_doc_ids, k=K)

    mrr = sum(rrs.values()) / len(rrs)
    worst = sorted(rrs.items(), key=lambda kv: kv[1])[:5]
    print(f"\nMRR@{K}: {mrr:.3f}  (threshold {MRR_THRESHOLD})")
    print("worst:", ", ".join(f"{cid}={rr:.2f}" for cid, rr in worst))

    assert mrr >= MRR_THRESHOLD, (
        f"MRR@{K} {mrr:.3f} < {MRR_THRESHOLD}. Worst cases (id, RR): "
        + ", ".join(f"{cid}={rr:.2f}" for cid, rr in worst)
    )


# Section-level check for every case with `required_sources` (all 21 retrieval cases).
# hit@k / MRR only check the DOCUMENT; a doc has many sections, so the chunk that actually holds
# the fact can still be missing. Here every required part (the fact-bearing section or FAQ Q&A)
# must be in the top-K, or the LLM can't answer (fully).
#   1 part  -> "is the fact chunk in the top-K?" (section-level hit@k)
#   2+ parts -> "is EVERY part in the top-K?"     (multi-hop completeness)
RECALL_CASES = [c for c in RETRIEVAL_CASES if c.required_sources]


def _show(chunks, k):
    return "\n".join(f"    #{i} {c.score:.3f} {c.metadata.get('doc_id')} | {c.metadata.get('section')}"
                     for i, c in enumerate(chunks[:k], start=1))


@pytest.mark.parametrize("case", RECALL_CASES, ids=lambda c: c.id)
def test_recall_at_k(case, retrieve, recall_rows):
    """ALL required parts (doc or doc#section) must be in the top-K chunks."""
    chunks = retrieve(case.question)
    recall = recall_at_k(chunks, case.required_sources, K)
    missing = missing_requirements(chunks, case.required_sources, K)

    recall_rows.append({"id": case.id, "category": case.category, "k": K, "recall": recall,
                        "parts": len(case.required_sources), "missing": missing})

    assert recall == 1.0, (
        f"{case.id} [{case.category}] recall@{K} = {recall:.2f}, "
        f"missing {len(missing)}/{len(case.required_sources)} part(s): {[' | '.join(m) for m in missing]}\n"
        f"  question: {case.question}\n"
        f"  top-{K}:\n{_show(chunks, K)}"
    )
