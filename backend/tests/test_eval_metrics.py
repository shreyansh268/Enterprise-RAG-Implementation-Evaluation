"""Unit tests for the evaluation metrics themselves (offline).

A buggy metric gives you confident, wrong numbers, so the measuring tool gets tested too.
"""

from evals.metrics import first_relevant_rank, hit_at_k

RANKED = ["OLLY-INT-005", "OLLY-PRD-002", "OLLY-PRD-002", "OLLY-FAQ-008", "OLLY-HR-003"]


def test_first_relevant_rank_is_one_based():
    assert first_relevant_rank(RANKED, ["OLLY-INT-005"]) == 1
    assert first_relevant_rank(RANKED, ["OLLY-PRD-002"]) == 2


def test_any_expected_doc_counts():
    assert first_relevant_rank(RANKED, ["OLLY-FAQ-008", "OLLY-PRD-002"]) == 2


def test_no_relevant_doc():
    assert first_relevant_rank(RANKED, ["OLLY-MKT-006"]) is None
    assert first_relevant_rank([], ["OLLY-HR-003"]) is None


def test_hit_at_k_boundaries():
    assert not hit_at_k(RANKED, ["OLLY-PRD-002"], k=1)
    assert hit_at_k(RANKED, ["OLLY-PRD-002"], k=2)       # rank == k counts
    assert hit_at_k(RANKED, ["OLLY-HR-003"], k=5)
    assert not hit_at_k(RANKED, ["OLLY-HR-003"], k=4)
    assert not hit_at_k(RANKED, ["OLLY-MKT-006"], k=5)
