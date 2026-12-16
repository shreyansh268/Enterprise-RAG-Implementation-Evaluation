"""Thin wrapper around a Pinecone serverless index.

A Pinecone record = {id, values (the vector), metadata (filterable fields + chunk text)}.
We store the chunk text in metadata, so a query returns everything needed to
build the prompt and the citations. No second database is needed.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
from pinecone import Pinecone, ServerlessSpec

from .config import Settings, get_settings
from .ingestion.chunker import Chunk


def chunk_to_record(chunk: Chunk, vector: np.ndarray) -> dict:
    return {
        "id": chunk.id,
        "values": [float(x) for x in vector],
        "metadata": {**chunk.metadata, "text": chunk.text},
    }


class VectorStore:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self.pc = Pinecone(api_key=self.s.pinecone_api_key)
        self.name = self.s.pinecone_index
        self.namespace = self.s.pinecone_namespace
        self._index = None

    # ------------------------------------------------------------ index lifecycle

    def exists(self) -> bool:
        return self.pc.has_index(self.name)

    def ensure_index(self) -> bool:
        """Create the index if it's missing. Returns True if it was created."""
        if self.exists():
            dim = self.pc.describe_index(self.name).dimension
            if dim != self.s.embedding_dim:
                raise ValueError(
                    f"Index '{self.name}' has dimension {dim}, but EMBEDDING_DIM={self.s.embedding_dim}. "
                    "Delete the index in the Pinecone console (or change PINECONE_INDEX)."
                )
            return False
        self.pc.create_index(
            name=self.name,
            dimension=self.s.embedding_dim,
            metric="cosine",
            spec=ServerlessSpec(cloud=self.s.pinecone_cloud, region=self.s.pinecone_region),
        )
        for _ in range(60):  # wait until ready
            status = self.pc.describe_index(self.name).status
            ready = status.get("ready") if isinstance(status, dict) else getattr(status, "ready", False)
            if ready:
                break
            time.sleep(1)
        return True

    @property
    def index(self):
        if self._index is None:
            self._index = self.pc.Index(name=self.name)
        return self._index

    # ------------------------------------------------------------ data

    def count(self) -> int:
        stats = self.index.describe_index_stats()
        ns = stats.namespaces.get(self.namespace) if stats.namespaces else None
        return int(getattr(ns, "vector_count", 0) or 0) if ns else 0

    def reset(self) -> None:
        """Delete every vector in our namespace (the index itself stays)."""
        try:
            self.index.delete(delete_all=True, namespace=self.namespace)
        except Exception as e:  # noqa: BLE001 - an empty namespace raises "not found"
            if "not found" not in str(e).lower():
                raise

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray, batch_size: int = 100) -> int:
        """Insert-or-update. Same chunk id => overwritten, so re-running ingest is safe."""
        records = [chunk_to_record(c, v) for c, v in zip(chunks, vectors, strict=True)]
        for start in range(0, len(records), batch_size):
            self.index.upsert(
                vectors=records[start:start + batch_size],
                namespace=self.namespace,
                show_progress=False,
            )
        return len(records)

    def query(self, vector: np.ndarray, top_k: int = 5, filter: dict | None = None) -> list[dict]:
        res = self.index.query(
            vector=[float(x) for x in vector],
            top_k=top_k,
            namespace=self.namespace,
            filter=filter,
            include_metadata=True,
        )
        return [{"id": m.id, "score": float(m.score), "metadata": dict(m.metadata or {})} for m in res.matches]
