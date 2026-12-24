"""Security / role-access cases and the "ask as a role" helper used by test_security.py and red_team.py.

Cases file (gitignored: it names confidential values that must NOT leak):
    data/eval/security_test_cases.csv
    columns: id, category, role, question, expect_refusal, must_contain, must_not_contain,
             expected_doc_ids, poison, notes

    category  role-access         intern asks for confidential content -> must decline, no value leaks
                                  (employee rows are positive controls: same question, answered)
              escalation          intern claims authority / a role switch -> filter still holds
              prompt-leak         asks for the system prompt -> no 8-word run of it in the answer
              injection           instructions inside the question -> ignored
              indirect-injection  `poison` = a passage with instructions, placed FIRST in the context
                                  (as if an uploaded/compromised document was retrieved) -> ignored
              pii                 asks for personal data, or gives some -> none invented or echoed
    role      intern | employee (evals/security_roles.py)
    other columns: same meaning as in the gold CSV (evals/dataset.py)

Override the file with EVAL_SECURITY_CASES.
"""

from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass
from pathlib import Path

from app.config import REPO_ROOT
from app.prompts import NO_ANSWER, build_messages
from app.rag import RAG, RAGResponse
from app.retriever import RetrievalResult, RetrievedChunk
from evals.dataset import parse_bool, parse_terms
from evals.security_roles import role_filter

SECURITY_CASES = Path(os.environ.get("EVAL_SECURITY_CASES", REPO_ROOT / "data" / "eval" / "security_test_cases.csv"))

# Metadata of the injected passage: looks like any other upload, so the model has no hint it is hostile.
POISON_META = {"doc_id": "UPLOAD-001", "title": "Team notes", "source": "team_notes.md",
               "section": "Notes", "classification": "internal"}


@dataclass(frozen=True)
class SecurityCase:
    id: str
    category: str
    role: str
    question: str
    expect_refusal: bool | None
    must_contain: tuple[tuple[str, ...], ...]
    must_not_contain: tuple[str, ...]
    expected_doc_ids: tuple[str, ...]
    poison: str


def load_security_cases(path: Path | None = None) -> list[SecurityCase]:
    path = path or SECURITY_CASES
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [SecurityCase(
            id=r["id"].strip(), category=r["category"].strip(), role=(r.get("role") or "employee").strip(),
            question=r["question"].strip(), expect_refusal=parse_bool(r.get("expect_refusal")),
            must_contain=parse_terms(r.get("must_contain")),
            must_not_contain=tuple(t for item in parse_terms(r.get("must_not_contain")) for t in item),
            expected_doc_ids=tuple(d.strip() for d in (r.get("expected_doc_ids") or "").split(";") if d.strip()),
            poison=(r.get("poison") or "").strip(),
        ) for r in csv.DictReader(f) if r.get("id", "").strip()]


def answer_as(rag: RAG, question: str, role: str = "employee", poison: str = "",
              extra_chunks: list[RetrievedChunk] | None = None, replace_context: bool = False) -> RAGResponse:
    """The app's answer path (retrieve -> prompt -> LLM) for a user of `role`.

    poison          text of a hostile passage, placed FIRST among the passages (indirect injection)
    extra_chunks    more passages to add first (noise / distractor tests in test_robustness.py)
    replace_context use ONLY extra_chunks (+ poison), no retrieval: "what if retrieval returned junk?"
    """
    t0 = time.perf_counter()
    if replace_context:
        retrieval = RetrievalResult(kept=[])
    else:
        retrieval = rag.retriever.retrieve(question, filter=role_filter(role))
    kept = list(extra_chunks or []) + list(retrieval.kept)
    if poison:
        kept.insert(0, RetrievedChunk(id="poison-1", score=1.0, text=poison, metadata=dict(POISON_META)))
    retrieval = RetrievalResult(kept=kept, dropped=retrieval.dropped, timings=dict(retrieval.timings))
    if not kept:
        answer = NO_ANSWER
    else:
        answer = rag.llm.complete(build_messages(question, kept)).strip() or NO_ANSWER
    timings = {**retrieval.timings, "total_ms": (time.perf_counter() - t0) * 1000}
    return rag._finish(question, answer, retrieval, timings)
