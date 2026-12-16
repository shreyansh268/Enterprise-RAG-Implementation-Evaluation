"""Unit tests for prompt building and the RAG flow, using fakes (no network)."""

from app.config import Settings
from app.llm import normalize_text
from app.prompts import NO_ANSWER, build_messages, format_context
from app.rag import RAG, cited_numbers
from app.retriever import RetrievalResult, RetrievedChunk


def chunk(n: int, score: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(id=f"c{n}", score=score, text=f"Doc > Section {n}\n\nfact {n}",
                          metadata={"doc_id": f"D-{n}", "source": f"d{n}.md", "section": f"Section {n}"})


class FakeRetriever:
    def __init__(self, kept):
        self.kept = kept

    def retrieve(self, question, top_k=None, filter=None):
        return RetrievalResult(kept=self.kept, dropped=[], timings={"embed_ms": 1.0, "search_ms": 1.0})


class FakeLLM:
    model = "fake-llm"

    def __init__(self, tokens):
        self.tokens, self.calls = tokens, 0

    def stream(self, messages):
        self.calls += 1
        yield from self.tokens


def test_context_is_numbered_with_sources():
    ctx = format_context([chunk(1), chunk(2)])
    assert ctx.startswith("[1] source: D-1 (d1.md)")
    assert "[2] source: D-2 (d2.md)" in ctx


def test_messages_have_system_history_and_question():
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    msgs = build_messages("What is fact 1?", [chunk(1)], history)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[-1]["content"].endswith("Question: What is fact 1?")


def test_cited_numbers_ignores_out_of_range():
    assert cited_numbers("A [1]. B [3][1]. C [9].", n_sources=3) == [1, 3]


def test_gpt_oss_brackets_are_normalized():
    assert normalize_text("Wednesday【1】【5].") == "Wednesday[1][5]."


def test_answer_returns_ragas_fields():
    llm = FakeLLM(["Fact one ", "is true [1]."])
    rag = RAG(Settings(), retriever=FakeRetriever([chunk(1), chunk(2)]), llm=llm)
    res = rag.answer("What is fact 1?")
    assert res.answer == "Fact one is true [1]."
    assert res.contexts == ["Doc > Section 1\n\nfact 1", "Doc > Section 2\n\nfact 2"]
    assert res.cited == [1]
    assert res.sources[0]["doc_id"] == "D-1"


def test_no_relevant_chunks_skips_llm():
    llm = FakeLLM(["should not be used"])
    rag = RAG(Settings(), retriever=FakeRetriever([]), llm=llm)
    res = rag.answer("CEO salary?")
    assert res.answer == NO_ANSWER and llm.calls == 0 and res.contexts == []
