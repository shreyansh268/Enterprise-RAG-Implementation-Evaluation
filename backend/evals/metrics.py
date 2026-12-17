"""Retrieval metrics (L2). Pure functions: no network, easy to unit-test.

We score at the *document* level: a chunk counts as relevant when its doc_id is one of
the case's expected_doc_ids. Example ranking for "How much is the Pro plan?":

    rank 1  OLLY-INT-005   (intern FAQ, not relevant)
    rank 2  OLLY-PRD-002   <- first relevant chunk  -> first_relevant_rank = 2
    rank 3  OLLY-PRD-002
    ...
    hit@1 = False, hit@3 = True, hit@5 = True
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def doc_ids(chunks: Iterable) -> list[str]:
    """The doc_id of each retrieved chunk, in rank order."""
    return [c.metadata.get("doc_id", "") for c in chunks]


def first_relevant_rank(ranked_doc_ids: Sequence[str], expected: Iterable[str]) -> int | None:
    """1-based rank of the first chunk from an expected doc, or None if there isn't one."""
    expected = set(expected)
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in expected:
            return rank
    return None


def hit_at_k(ranked_doc_ids: Sequence[str], expected: Iterable[str], k: int) -> bool:
    """True if at least one of the top-k chunks comes from an expected doc."""
    rank = first_relevant_rank(ranked_doc_ids, expected)
    return rank is not None and rank <= k


def reciprocal_rank(ranked_doc_ids: Sequence[str], expected: Iterable[str], k: int | None = None) -> float:
    """1/rank of the first relevant chunk; 0.0 if none (or if it's beyond k).

    rank 1 -> 1.0, rank 2 -> 0.5, rank 3 -> 0.33 ...  Averaged over cases = MRR.
    """
    rank = first_relevant_rank(ranked_doc_ids, expected)
    if rank is None or (k is not None and rank > k):
        return 0.0
    return 1.0 / rank
