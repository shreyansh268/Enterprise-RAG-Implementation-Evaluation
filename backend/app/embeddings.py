"""Text -> vector, using a Hugging Face embedding model via the Inference API.

Two kinds of text get embedded:
  * documents (chunks): embedded as-is, once, at ingest time
  * queries (questions): BGE models expect an instruction prefix on queries:
      "Represent this sentence for searching relevant passages: <question>"
    The prefix moves short questions into the same region of vector space as
    the longer passages that answer them.

All vectors are L2-normalised (length = 1). Then
cosine similarity == dot product, and scores are comparable across queries.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import numpy as np
from huggingface_hub import InferenceClient

from .config import Settings, get_settings


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between every row of a and every row of b."""
    return normalize(a) @ normalize(b).T


class Embedder:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self.client = InferenceClient(provider="hf-inference", api_key=self.s.hf_token)
        self.model = self.s.embedding_model
        self.dim = self.s.embedding_dim

    def _call(self, texts: list[str], retries: int = 4) -> np.ndarray:
        """One API call, with exponential backoff (cold model loads return 503, rate limits 429)."""
        for attempt in range(retries + 1):
            try:
                out = self.client.feature_extraction(texts, model=self.model, truncate=True)
                out = np.asarray(out, dtype=np.float32)
                if out.ndim == 3:  # some models return per-token vectors -> mean-pool them
                    out = out.mean(axis=1)
                return normalize(out)
            except Exception:  # noqa: BLE001
                if attempt == retries:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("unreachable")

    def embed_documents(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        on_batch: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        """Embed many chunks in batches: fewer HTTP calls, same result."""
        batches = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start:start + batch_size])
            batches.append(self._call(batch))
            if on_batch:
                on_batch(start + len(batch), len(texts))
        result = np.vstack(batches)
        if result.shape[1] != self.dim:
            raise ValueError(
                f"Model returned {result.shape[1]}-dim vectors but EMBEDDING_DIM={self.dim}. "
                "Update .env and re-ingest with --reset."
            )
        return result

    def query_text(self, question: str) -> str:
        """The exact string embedded for a query (.env loaders strip trailing spaces, so join with one)."""
        prefix = self.s.embedding_query_prefix.strip()
        return f"{prefix} {question}" if prefix else question

    def embed_query(self, question: str) -> np.ndarray:
        return self._call([self.query_text(question)])[0]
