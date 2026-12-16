"""Ingestion pipeline: load -> chunk -> embed -> upsert.

This is the plain, programmatic version (no console output). The
`scripts/ingest.py` CLI runs the same steps with step-by-step visualisation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import Settings, get_settings
from ..embeddings import Embedder
from ..vectorstore import VectorStore
from .chunker import chunk_documents
from .loaders import load_directory


@dataclass
class IngestResult:
    documents: int
    chunks: int
    vectors_in_index: int


def run_ingest(path: Path | None = None, reset: bool = False, settings: Settings | None = None) -> IngestResult:
    s = settings or get_settings()
    docs = load_directory(path or s.docs_dir)
    chunks = chunk_documents(docs, s.chunk_size, s.chunk_overlap)
    vectors = Embedder(s).embed_documents([c.text for c in chunks])

    store = VectorStore(s)
    store.ensure_index()
    if reset:
        store.reset()
    store.upsert(chunks, vectors)
    return IngestResult(len(docs), len(chunks), store.count())
