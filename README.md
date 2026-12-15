# Enterprise RAG — Company Knowledge Assistant

A Retrieval-Augmented Generation (RAG) chat assistant that answers employee questions
about leave and HR policies, product info and marketing material, using the company's own documents,
with citations.

> Learning project. Phase 1 builds the RAG app; Phase 2 evaluates it with [RAGAS](https://docs.ragas.io).
> Concept notes for each build step are in [`docs/learning/`](docs/learning/).

## Stack
| Layer | Choice |
|---|---|
| Embeddings | `BAAI/bge-base-en-v1.5` via Hugging Face Inference API (768-dim) |
| LLM | `openai/gpt-oss-20b` via Hugging Face router (OpenAI-compatible) |
| Vector DB | Pinecone (free Starter tier) |
| Backend | FastAPI (Python 3.11+) |
| Frontend | Next.js (App Router, Tailwind) |

## Quick start
```bash
# 1. Configure
cp .env.example .env            # add HF_TOKEN and PINECONE_API_KEY

# 2. Backend
cd backend
python -m venv .venv
.venv/Scripts/activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m scripts.smoke_test    # checks HF embeddings, LLM and Pinecone
```

_(More sections are added as the build progresses.)_
