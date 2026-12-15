# 01 — What is RAG?

**Retrieval-Augmented Generation** = *look things up first, then answer.*

An LLM only knows its training data. It has never seen your company's leave policy.
RAG doesn't retrain the model. At question time it finds the relevant passages
in your documents and pastes them into the prompt, then tells the model to
answer **only** from those passages.

## The two pipelines

```
INGESTION (offline, run when docs change)
  files ──► load text ──► split into chunks ──► embed each chunk ──► store in Pinecone
                                                 (text → vector)      (vector + text + metadata)

QUERY (online, every question)
  question ──► embed ──► similarity search in Pinecone ──► top-k chunks
                                                              │
                         prompt = instructions + chunks + question
                                                              │
                                                     LLM ──► answer with [citations]
```

## Why not just fine-tune?
| | RAG | Fine-tuning |
|---|---|---|
| Docs change | Re-ingest in minutes | Retrain |
| Citations | Yes, we know which chunk was used | No |
| Hallucination control | "Answer only from context" | Hard |
| Cost | Cheap | Expensive |

## Our stack
| Piece | Choice |
|---|---|
| Embedding model | `BAAI/bge-base-en-v1.5` (HF Inference API) — 768-dim vectors |
| Vector DB | Pinecone (free Starter tier, serverless) |
| LLM | `openai/gpt-oss-20b` via HF router (OpenAI-compatible API) |
| Backend | FastAPI (Python) |
| Frontend | Next.js |
| Evaluation (Phase 2) | RAGAS |

## Where RAG fails (and what RAGAS will measure later)
1. **Retrieval misses**: the right chunk isn't in the top-k (*context recall*).
2. **Noisy retrieval**: irrelevant chunks get in the way (*context precision*).
3. **The LLM ignores the context or invents things** (*faithfulness*).
4. **The answer doesn't address the question** (*answer relevancy*).

Every design decision we make (chunk size, top-k, prompt) moves these numbers.
