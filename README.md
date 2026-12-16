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

# 3. Ingest documents (put them in data/docs/ first)
python -m scripts.ingest         # load → chunk → embed → Pinecone, with visual explanation
```

### Ingest options
| Command | What it does |
|---|---|
| `python -m scripts.ingest` | Full run with step-by-step visualisation |
| `python -m scripts.ingest --dry-run` | Load, chunk and embed only; nothing is written to Pinecone |
| `python -m scripts.ingest --reset` | Wipe the namespace first (use after changing chunking or the model) |
| `python -m scripts.ingest --query "Who handles POSH complaints?"` | Your own question for the similarity demo |
| `python -m scripts.ingest --quiet` | Minimal output |

### Tests
```bash
python -m pytest            # from backend/
```

_(More sections are added as the build progresses.)_
