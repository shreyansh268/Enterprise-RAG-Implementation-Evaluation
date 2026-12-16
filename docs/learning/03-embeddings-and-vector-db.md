# 03 — Embeddings and the vector database

## What is an embedding?
An embedding model maps text to a fixed-length list of numbers (for us, **768 floats**).
The model was trained so that **texts with similar meaning point in similar directions**.

```
"HR Policies > 3.2 Interns | Paid leave | 1 day per month …"
        │  BAAI/bge-base-en-v1.5
        ▼
[+0.0030, +0.0230, +0.0058, -0.0113, … , +0.0353]   ← 768 numbers, L2 norm = 1.0
```

No single dimension means "leave" or "intern". Meaning is spread across all 768,
and only the **direction** of the whole vector matters.

## Cosine similarity
`cos(a, b) = (a · b) / (|a| |b|)`. It ranges from -1 to 1, where 1 means the same direction.
We L2-normalise every vector (length 1), so cosine = plain dot product.

What we measured on the Olly corpus:

|                | intern leave | sick leave FAQ | pricing | brand colours |
|----------------|:-----------:|:--------------:|:-------:|:-------------:|
| intern leave   | 1.00 | **0.69** | 0.56 | 0.49 |
| sick leave FAQ | 0.69 | 1.00 | 0.50 | 0.46 |

The two leave chunks sit closest. Note that even unrelated chunks score around 0.45–0.55:
BGE vectors all share a common "baseline" direction. **Absolute scores are only
meaningful relative to each other**, so `MIN_SCORE` must be tuned per model.

## Asymmetric retrieval: query prefix
Questions are short ("How many leave days does an intern get?"). Passages are long.
BGE was trained with an instruction on the query side:

`Represent this sentence for searching relevant passages: <question>`

Chunks are embedded **without** it. If you leave the prefix off, retrieval quality drops.
Other models use other conventions (`query:` / `passage:` for E5). Always read the model card.

## Batching
127 chunks in batches of 32 = 4 HTTP calls instead of 127. Same vectors, far less latency
and rate-limit pressure. The embedder retries with exponential backoff, because a cold
model returns 503 while it loads.

## Pinecone
| Concept | Our setting |
|---|---|
| **Index** | `enterprise-rag`, serverless (aws/us-east-1), dim 768, metric cosine. The dimension is fixed at creation. |
| **Namespace** | `company-docs`, a partition inside the index. `--reset` wipes only this. |
| **Record** | `{id, values[768], metadata}` |
| **Metadata** | doc_id, title, section, classification, tags… **plus the chunk text**, so one query returns everything needed for the prompt and the citations |
| **Upsert** | Insert or overwrite by id. Chunk ids are deterministic (`<source>-<index>`), so re-running ingest doesn't create duplicates. |
| **Filter** | `{"classification": {"$eq": "internal"}}` keeps confidential docs away from some users |

### Gotchas
- **Stale vectors:** if you change chunking and a doc now gives fewer chunks, the old
  higher-index ids stay behind. Use `--reset` after changing chunking or the model.
- **Changing the embedding model** means a new dimension, which needs a new index. Vectors from different
  models are **not** comparable, even at the same dimension.
- **Eventual consistency:** serverless stats can take a second or two to update after an upsert.

## Retrieval preview (what step 4 will do on every question)
```
Q: How many leave days does an intern get?
  1  0.848  OLLY-HR-003  12. HR FAQ                        ← the exact FAQ Q&A
  2  0.801  OLLY-HR-003  3. Leave policy > 3.2 Interns     ← the source table
  3  0.673  OLLY-HR-003  2. Working hours and attendance
 ...
127 0.306  OLLY-BRD-007 7. Brand FAQ (fonts)              ← least related
```
This shows why FAQ chunks and contextual headers pay off: the top two hits are exactly
the right evidence.
