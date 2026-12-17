"""L2 retrieval tests: did the right document come back?

Run:  pytest evals -v            (from backend/)
      pytest evals -k TC05       (one case)

No LLM is involved: we only embed the question and search Pinecone. These tests are
cheap, fast (~0.5 s per case) and deterministic. Same index + same question = same ranking.
"""

import os

import pytest

from evals.dataset import load_cases
from evals.metrics import doc_ids, first_relevant_rank, hit_at_k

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
