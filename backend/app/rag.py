"""The RAG pipeline: retrieve -> build prompt -> generate.

`RAG.answer()` is the single entry point that the API, the CLI and (in Phase 2) RAGAS
all use. Its result carries exactly what RAGAS needs:
    question  -> user_input
    answer    -> response
    contexts  -> retrieved_contexts
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

from .config import Settings, get_settings
from .llm import LLM
from .prompts import NO_ANSWER, build_messages
from .retriever import RetrievalResult, Retriever

CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class RAGResponse:
    question: str
    answer: str
    contexts: list[str]  # chunk texts given to the LLM, in prompt order
    sources: list[dict]  # citation info per context ([n] = sources[n-1])
    cited: list[int] = field(default_factory=list)  # which [n] the answer actually used
    timings: dict = field(default_factory=dict)
    model: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def cited_numbers(answer: str, n_sources: int) -> list[int]:
    return sorted({int(n) for n in CITATION_RE.findall(answer) if 1 <= int(n) <= n_sources})


class RAG:
    def __init__(self, settings: Settings | None = None, retriever: Retriever | None = None, llm: LLM | None = None):
        self.s = settings or get_settings()
        self.retriever = retriever or Retriever(self.s)
        self.llm = llm or LLM(self.s)

    def _finish(self, question: str, answer: str, retrieval: RetrievalResult, timings: dict) -> RAGResponse:
        sources = [c.citation for c in retrieval.kept]
        return RAGResponse(
            question=question,
            answer=answer,
            contexts=[c.text for c in retrieval.kept],
            sources=sources,
            cited=cited_numbers(answer, len(sources)),
            timings={k: round(v, 1) for k, v in timings.items()},
            model=self.llm.model,
        )

    def answer(self, question: str, history: list[dict] | None = None, filter: dict | None = None,
               top_k: int | None = None) -> RAGResponse:
        """Blocking version: returns the full answer."""
        *_, final = self.stream_answer(question, history, filter, top_k)
        return final[1]

    def stream_answer(self, question: str, history: list[dict] | None = None, filter: dict | None = None,
                      top_k: int | None = None) -> Iterator[tuple[str, object]]:
        """Streaming version. Yields events:
            ("retrieval", RetrievalResult)   once, before generation
            ("token", str)                   many
            ("done", RAGResponse)            once, at the end
        """
        t0 = time.perf_counter()
        retrieval = self.retriever.retrieve(question, top_k=top_k, filter=filter)
        yield "retrieval", retrieval
        timings = dict(retrieval.timings)

        # Nothing relevant? Don't let the LLM improvise.
        if not retrieval.kept:
            yield "token", NO_ANSWER
            timings["total_ms"] = (time.perf_counter() - t0) * 1000
            yield "done", self._finish(question, NO_ANSWER, retrieval, timings)
            return

        messages = build_messages(question, retrieval.kept, history)
        t_llm = time.perf_counter()
        parts: list[str] = []
        for token in self.llm.stream(messages):
            if not parts:
                timings["first_token_ms"] = (time.perf_counter() - t_llm) * 1000
            parts.append(token)
            yield "token", token
        timings["llm_ms"] = (time.perf_counter() - t_llm) * 1000
        timings["total_ms"] = (time.perf_counter() - t0) * 1000

        answer = "".join(parts).strip() or NO_ANSWER
        yield "done", self._finish(question, answer, retrieval, timings)
