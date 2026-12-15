# 02 — Loading and chunking

## Why chunk at all?
1. **Embedding models have input limits.** bge-base reads at most 512 tokens and silently cuts off the rest.
2. **One vector = one meaning.** Embed a whole 8-page HR policy and you get a blurry
   "HR-ish" vector that matches everything a little and nothing well. A chunk about
   *intern leave* gives a sharp vector that matches *intern leave* questions.
3. **The LLM context is limited and costs money.** We send the top-5 chunks, not 8 whole files.

## The size trade-off
| Chunks too small | Chunks too big |
|---|---|
| Precise match, but **missing context** ("1 day per month" — of what?) | Context is complete, but the vector is **diluted** and the prompt fills with noise |
| Hurts *context recall* | Hurts *context precision* |

There is no universal best size. That's what Phase 2 (RAGAS) is for: change
`CHUNK_SIZE` / `CHUNK_OVERLAP` in `.env`, re-ingest, and compare the scores.

## Our strategy: structure first, size second
Naive chunking cuts every N characters, often mid-sentence or mid-table. Our
corpus is well-structured Markdown, so we use that structure:

1. **Split by heading (H1–H3).** One section = one topic.
2. **FAQ blocks → one chunk per Q&A.** A Q&A chunk is the ideal retrieval target,
   because the user's question looks almost exactly like the "Q:" line.
3. **Big sections → pack paragraphs** up to `CHUNK_SIZE` (1800 chars ≈ 450 tokens),
   with `CHUNK_OVERLAP` (250 chars) of trailing paragraphs repeated in the next chunk,
   so a fact on the boundary still appears whole in at least one chunk.
4. **Tables are never split.** Half a leave table without its header row is useless.
5. **Contextual header.** Each chunk starts with `HR Policies > 3. Leave policy > 3.2 Interns`.
   That text gets embedded *with* the chunk, so a bare table row still "knows" it's about intern leave.

```
HR Policies > 3. Leave policy > 3.2 Interns      ← contextual header

| Leave type | Days |                            ← table kept whole
| Paid leave | 1 day per month of internship |
...
```

## Metadata travels with every chunk
From the YAML front matter: `doc_id`, `title`, `owner`, `audience`, `classification`,
`version`, `tags`, plus our own `source`, `section`, `chunk_index`, `chunk_type`.
Uses:
- **Citations** in the UI (file + section)
- **Filtering** (e.g. exclude `classification = confidential` for interns)
- **Debugging** retrieval in Phase 2

## Gotcha we avoided: data leakage
The corpus `README.md` contains the golden eval answers. If we had indexed it, the
retriever would "find" the answers in the test sheet, and RAGAS scores would be
falsely perfect. The loaders skip README files.

## Our corpus in numbers
8 docs → 127 chunks (88 section, 39 FAQ). Average ~420 chars, max ~1850 (the glossary table).
The sections are short, so most chunks are well under the size limit. Heading-based
splitting decides the size here, not the character limit.
