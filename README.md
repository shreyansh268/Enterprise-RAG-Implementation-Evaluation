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

### Ask questions from the terminal
| Command | What it does |
|---|---|
| `python -m scripts.ask "How many leave days does an intern get?"` | Shows retrieve → prompt → streamed answer → citations |
| `python -m scripts.ask` | Interactive mode |
| `python -m scripts.ask "..." --full-prompt` | Print the complete prompt sent to the LLM |
| `python -m scripts.ask "..." --top-k 3 --min-score 0.6` | Experiment with retrieval settings |
| `python -m scripts.ask "..." --exclude-confidential` | Metadata filter: skip confidential docs |
| `python -m scripts.ask "..." --quiet` | Answer only |

### Tests
From `backend/`: `python -m evals <layer> [gold|silver] [extra pytest options]`
```bash
python -m evals unit              # unit tests, offline
python -m evals l2                # L2 retrieval (gold set)
python -m evals l3                # L3 answer rules
python -m evals l4                # L4 RAGAS judge (reuses saved answers + scores)
python -m evals all silver        # L2 + L3 + L4 on the 100-case silver set
python -m evals l4 --rescore      # judge again; --regenerate for new answers
```
Each command prints the full pytest command it runs, and every eval run ends with a "Run summary"
(dataset, what was generated / judged / reused, time).

Testing docs: [test strategy](docs/testing/test-strategy.md) · [manual testing guide](docs/testing/manual-testing-guide.md) · [automation setup & first run](docs/testing/automation-setup-and-first-run.md) · [L3 answer rules](docs/testing/automation-l3-answer-rules.md) · [L4 RAGAS judge](docs/testing/automation-l4-ragas.md) · [RAGAS limitations](docs/testing/ragas-limitations.md) · [silver regression set](docs/testing/automation-silver-regression.md) · [system improvements](docs/testing/system-improvements.md)

_(More sections are added as the build progresses.)_
