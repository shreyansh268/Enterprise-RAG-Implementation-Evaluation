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


# --- Recall: did we retrieve EVERYTHING a complete answer needs? ---------------------------
#
# hit@k and MRR stop at the first relevant chunk. For "How does intern leave compare with
# full-time leave?" that is not enough: the answer needs §3.1 AND §3.2. If only §3.2 comes
# back, the LLM can answer half the question at best.
#
#   recall@k = (required parts found in the top-k) / (required parts)


def source_matches(chunk, source: str) -> bool:
    """`DOC-ID` matches any chunk of that doc.
    `DOC-ID#text` also needs `text` in the chunk's section or text (case-insensitive).

    Chunk text starts with its header ("Doc > Section > Subsection"), so `#3.2 Interns` targets a
    section, and `#in-office day` targets one FAQ Q&A (all FAQ chunks share one section name).
    """
    doc_id, _, needle = source.partition("#")
    m = chunk.metadata
    if m.get("doc_id") != doc_id.strip():
        return False
    if not needle.strip():
        return True
    haystack = f"{m.get('section', '')}\n{getattr(chunk, 'text', '')}".lower()
    return needle.strip().lower() in haystack


def missing_requirements(chunks: Sequence, requirements: Sequence[Sequence[str]], k: int) -> list:
    """The required parts NOT satisfied by any of the top-k chunks."""
    top = list(chunks)[:k]
    return [req for req in requirements
            if not any(source_matches(c, src) for c in top for src in req)]


def first_matching_rank(chunks: Sequence, requirements: Sequence[Sequence[str]]) -> int | None:
    """1-based rank of the first chunk that satisfies ANY required part (section-level relevance)."""
    for rank, chunk in enumerate(chunks, start=1):
        if any(source_matches(chunk, src) for part in requirements for src in part):
            return rank
    return None


def recall_at_k(chunks: Sequence, requirements: Sequence[Sequence[str]], k: int) -> float:
    """Fraction of required parts found in the top-k chunks (1.0 = complete context)."""
    if not requirements:
        return 1.0
    return 1 - len(missing_requirements(chunks, requirements, k)) / len(requirements)
