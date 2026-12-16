"""Question -> the most relevant chunks.

1. Embed the question (with the BGE query prefix).
2. Ask Pinecone for the top-k nearest chunks (optionally filtered by metadata).
3. Drop anything below MIN_SCORE. If nothing survives, the question is probably
   not covered by the docs, and the pipeline answers "I don't know" without calling the LLM.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import Settings, get_settings
from .embeddings import Embedder
from .vectorstore import VectorStore


@dataclass
class RetrievedChunk:
    id: str
    score: float
    text: str
    metadata: dict

    @property
    def citation(self) -> dict:
        m = self.metadata
        return {
            "id": self.id,
            "doc_id": m.get("doc_id"),
            "title": m.get("title"),
            "section": m.get("section"),
            "source": m.get("source"),
            "page": m.get("page"),
            "score": round(self.score, 4),
        }


@dataclass
class RetrievalResult:
    kept: list[RetrievedChunk]
    dropped: list[RetrievedChunk] = field(default_factory=list)  # below min_score (kept for debugging)
    timings: dict = field(default_factory=dict)


class Retriever:
    def __init__(self, settings: Settings | None = None, embedder: Embedder | None = None,
                 store: VectorStore | None = None):
        self.s = settings or get_settings()
        self.embedder = embedder or Embedder(self.s)
        self.store = store or VectorStore(self.s)

    def retrieve(self, question: str, top_k: int | None = None, min_score: float | None = None,
                 filter: dict | None = None) -> RetrievalResult:
        top_k = top_k or self.s.top_k
        min_score = self.s.min_score if min_score is None else min_score

        t0 = time.perf_counter()
        qvec = self.embedder.embed_query(question)
        t1 = time.perf_counter()
        matches = self.store.query(qvec, top_k=top_k, filter=filter)
        t2 = time.perf_counter()

        chunks = [
            RetrievedChunk(id=m["id"], score=m["score"], text=m["metadata"].pop("text", ""), metadata=m["metadata"])
            for m in matches
        ]
        return RetrievalResult(
            kept=[c for c in chunks if c.score >= min_score],
            dropped=[c for c in chunks if c.score < min_score],
            timings={"embed_ms": (t1 - t0) * 1000, "search_ms": (t2 - t1) * 1000},
        )
