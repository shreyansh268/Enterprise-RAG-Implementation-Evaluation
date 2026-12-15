"""Unit tests for loaders + chunker. No network, and no real company docs needed."""

from pathlib import Path

from app.ingestion.chunker import (
    chunk_document,
    hard_split,
    pack_blocks,
    split_faq,
    split_sections,
)
from app.ingestion.loaders import Document, load_directory, parse_front_matter

SAMPLE_MD = """---
doc_id: TEST-HR-001
title: Test HR Policy
classification: internal
version: 1.2
last_updated: 2026-12-15
tags: [hr, leave]
---

# Test HR Policy

Intro paragraph about the policy.

## 1. Leave

### 1.1 Interns

| Leave type | Days |
|---|---|
| Paid | 1 per month |
| Sick | 1 per month |

Unpaid leave needs approval.

## 2. Code sample

```
# not a heading
```

## 3. HR FAQ

**Q: Can I carry forward sick leave?**
A: No.

**Q: When is salary paid?**
A: Last working day.
"""


def make_doc(text: str = SAMPLE_MD) -> Document:
    meta, body = parse_front_matter(text)
    meta = {k: (str(v) if not isinstance(v, (str, list)) else v) for k, v in meta.items()}
    return Document(text=body, metadata={**meta, "source": "test.md"})


# ---------------------------------------------------------------- loaders


def test_front_matter_is_parsed_and_stripped():
    meta, body = parse_front_matter(SAMPLE_MD)
    assert meta["doc_id"] == "TEST-HR-001"
    assert meta["tags"] == ["hr", "leave"]
    assert not body.lstrip().startswith("---")


def test_no_front_matter_returns_text_unchanged():
    meta, body = parse_front_matter("# Hello\n\nworld")
    assert meta == {} and body == "# Hello\n\nworld"


def test_load_directory_skips_readme_and_unsupported(tmp_path: Path):
    (tmp_path / "README.md").write_text("golden answers", encoding="utf-8")
    (tmp_path / "notes.csv").write_text("a,b", encoding="utf-8")
    sub = tmp_path / "hr"
    sub.mkdir()
    (sub / "policy.md").write_text(SAMPLE_MD, encoding="utf-8")
    (sub / "plain.txt").write_text("plain text", encoding="utf-8")

    docs = load_directory(tmp_path)
    sources = sorted(d.metadata["source"] for d in docs)
    assert sources == ["hr/plain.txt", "hr/policy.md"]
    md = next(d for d in docs if d.metadata["source"] == "hr/policy.md")
    assert md.metadata["doc_id"] == "TEST-HR-001"
    assert md.metadata["last_updated"] == "2026-12-15"  # date converted to str for Pinecone


# ---------------------------------------------------------------- sections


def test_sections_track_heading_path_and_ignore_code_fences():
    sections = split_sections(make_doc().text)
    paths = [" > ".join(s.path) for s in sections]
    assert paths == ["", "1. Leave > 1.1 Interns", "2. Code sample", "3. HR FAQ"]
    assert "# not a heading" in sections[2].body


# ---------------------------------------------------------------- chunks


def test_chunks_have_contextual_header_and_metadata():
    chunks = chunk_document(make_doc())
    interns = next(c for c in chunks if c.metadata["section"] == "1. Leave > 1.1 Interns")
    assert interns.text.startswith("Test HR Policy > 1. Leave > 1.1 Interns")
    assert interns.metadata["doc_id"] == "TEST-HR-001"
    assert interns.metadata["classification"] == "internal"


def test_table_is_never_split():
    chunks = chunk_document(make_doc(), chunk_size=40, chunk_overlap=10)
    table_chunks = [c for c in chunks if "| Paid |" in c.text]
    assert len(table_chunks) == 1
    assert "| Sick | 1 per month |" in table_chunks[0].text


def test_faq_is_split_into_one_chunk_per_question():
    chunks = chunk_document(make_doc())
    faq = [c for c in chunks if c.metadata["chunk_type"] == "faq"]
    assert len(faq) == 2
    assert "carry forward" in faq[0].text and "salary" not in faq[0].text


def test_chunk_ids_are_unique_and_deterministic():
    a = [c.id for c in chunk_document(make_doc())]
    b = [c.id for c in chunk_document(make_doc())]
    assert a == b and len(set(a)) == len(a)


def test_split_faq_keeps_intro():
    pieces = split_faq("Intro.\n\n**Q: One?**\nA: 1.\n\n**Q: Two?**\nA: 2.")
    assert pieces == ["Intro.", "**Q: One?**\nA: 1.", "**Q: Two?**\nA: 2."]


def test_pack_blocks_respects_size_and_overlaps():
    blocks = [f"para {i} " + "x" * 80 for i in range(10)]  # ~87 chars each
    pieces = pack_blocks(blocks, size=300, overlap=100)
    assert len(pieces) > 1
    assert all(len(p) <= 300 for p in pieces)
    # the last paragraph of piece N is repeated at the start of piece N+1
    assert pieces[1].startswith(pieces[0].split("\n\n")[-1])


def test_hard_split_handles_giant_paragraph():
    text = "Sentence number one. " * 200
    pieces = hard_split(text, size=500, overlap=50)
    assert all(len(p) <= 500 for p in pieces)
    assert len(pieces) >= 8
