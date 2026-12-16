"""Central configuration, loaded from the repo-root .env file.

Every tunable knob (models, chunk size, top-k...) lives here so that
experiments in Phase 2 (RAGAS) can change behaviour without code edits.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Keys
    hf_token: str = ""
    pinecone_api_key: str = ""

    # Pinecone
    pinecone_index: str = "enterprise-rag"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_namespace: str = "company-docs"

    # Embeddings
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dim: int = 768
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "

    # LLM
    llm_base_url: str = "https://router.huggingface.co/v1"
    llm_model: str = "openai/gpt-oss-20b"
    llm_reasoning_effort: str = "low"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 1024

    # Chunking
    chunk_size: int = 1800
    chunk_overlap: int = 250

    # Retrieval
    top_k: int = 5
    min_score: float = 0.50

    # Paths
    docs_dir: Path = REPO_ROOT / "data" / "docs"
    logs_dir: Path = REPO_ROOT / "logs"


@lru_cache
def get_settings() -> Settings:
    return Settings()
