"""Shared fixtures for the live evaluation suite.

pytest picks up fixtures from conftest.py automatically. Test files just name a fixture
as an argument (e.g. `def test_x(retrieve): ...`) and pytest passes it in.

- retriever  one real Retriever (HF embeddings + Pinecone) for the whole session
- retrieve   question -> ranked chunks, cached, so several tests on the same question
             cost a single embedding + search call
- l2_rows    collects per-case results; printed as a table at the end of the run
"""

from __future__ import annotations

from functools import lru_cache

import pytest

from app.config import get_settings
from app.retriever import Retriever

# How deep we fetch. Tests slice this list for hit@1, hit@3, hit@5...
FETCH_K = 10

_L2_ROWS: list[dict] = []


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def retriever(settings):
    if not settings.hf_token or not settings.pinecone_api_key:
        pytest.skip("HF_TOKEN / PINECONE_API_KEY missing in .env")
    return Retriever(settings)


@pytest.fixture(scope="session")
def retrieve(retriever):
    @lru_cache(maxsize=None)
    def _retrieve(question: str) -> tuple:
        # min_score=0: L2 measures *ranking*, so nothing gets dropped here.
        # The MIN_SCORE threshold gets its own tests.
        result = retriever.retrieve(question, top_k=FETCH_K, min_score=0.0)
        return tuple(result.kept)

    return _retrieve


@pytest.fixture(scope="session")
def l2_rows():
    return _L2_ROWS


def pytest_terminal_summary(terminalreporter):
    """Print a per-case retrieval table after the run."""
    if not _L2_ROWS:
        return
    w = terminalreporter.write_line
    terminalreporter.section("L2 retrieval report")
    w(f"{'case':<6}{'category':<15}{'rank':>5}{'top1 score':>12}  expected -> top-3 retrieved")
    for r in sorted(_L2_ROWS, key=lambda r: r["id"]):
        rank = r["rank"] if r["rank"] is not None else "-"
        w(f"{r['id']:<6}{r['category']:<15}{rank:>5}{r['top1_score']:>12.3f}  "
          f"{'/'.join(r['expected'])} -> {', '.join(r['top3'])}")
    k = _L2_ROWS[0]["k"]
    hits = sum(r["hit"] for r in _L2_ROWS)
    w(f"\nhit@{k}: {hits}/{len(_L2_ROWS)} = {hits / len(_L2_ROWS):.2%}")
