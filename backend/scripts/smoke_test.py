"""Check that every external service answers before we build on top of it.

Run from backend/:  python -m scripts.smoke_test
"""

import sys

from app.config import get_settings


def check_embeddings(s) -> bool:
    from huggingface_hub import InferenceClient

    print(f"[1/3] Embeddings: {s.embedding_model}")
    try:
        client = InferenceClient(provider="hf-inference", api_key=s.hf_token)
        vec = client.feature_extraction("How many sick leaves do I get?", model=s.embedding_model)
        dim = len(vec) if getattr(vec, "ndim", 1) == 1 else vec.shape[-1]
        status = "OK" if dim == s.embedding_dim else f"MISMATCH (EMBEDDING_DIM={s.embedding_dim})"
        print(f"      dimension = {dim}  -> {status}")
        return dim == s.embedding_dim
    except Exception as e:  # noqa: BLE001 - we want any failure reported
        print(f"      FAILED: {e}")
        return False


def check_llm(s) -> bool:
    from openai import OpenAI

    print(f"[2/3] LLM: {s.llm_model}")
    try:
        client = OpenAI(base_url=s.llm_base_url, api_key=s.hf_token)
        resp = client.chat.completions.create(
            model=s.llm_model,
            messages=[{"role": "user", "content": "Reply with exactly: RAG smoke test OK"}],
            max_tokens=200,
            extra_body={"reasoning_effort": s.llm_reasoning_effort},
        )
        print(f"      reply = {resp.choices[0].message.content!r}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"      FAILED: {e}")
        return False


def check_pinecone(s) -> bool:
    from pinecone import Pinecone

    print("[3/3] Pinecone")
    try:
        pc = Pinecone(api_key=s.pinecone_api_key)
        names = [i.name for i in pc.list_indexes()]
        print(f"      indexes = {names or '(none yet - ingest will create one)'}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"      FAILED: {e}")
        return False


def main() -> None:
    s = get_settings()
    if not s.hf_token or not s.pinecone_api_key:
        sys.exit("Missing HF_TOKEN or PINECONE_API_KEY - copy .env.example to .env and fill it in.")
    results = [check_embeddings(s), check_llm(s), check_pinecone(s)]
    print("\nAll good!" if all(results) else "\nSome checks failed - see above.")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
