"""Step 2 of ingestion: split documents into retrievable chunks.

Strategy: structure first, size second.
  1. Split Markdown by headings (H1-H3) so that each chunk covers one topic.
  2. FAQ sections are split into one chunk per Q&A pair, because short and precise
     chunks match questions very well.
  3. A section larger than `chunk_size` is packed paragraph by paragraph, with
     overlap. A Markdown table is never split; it stays whole in one chunk.
  4. Every chunk starts with a *contextual header*: "Doc title > Section > Subsection".
     The header gets embedded too, so a chunk that only says "1 day per month"
     still matches a question about intern leave.

Plain text and PDF pages have no headings, so they become one section that is
size-split.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .loaders import Document

HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
FAQ_HEADING_RE = re.compile(r"\bFAQ\b", re.IGNORECASE)
FAQ_QUESTION_RE = re.compile(r"^\*\*Q:", re.MULTILINE)


@dataclass
class Chunk:
    id: str
    text: str  # what gets embedded and shown to the LLM (header + body)
    metadata: dict = field(default_factory=dict)


@dataclass
class Section:
    path: list[str]  # heading trail, e.g. ["3. Leave policy", "3.2 Interns"]
    body: str


# ---------------------------------------------------------------- 1. sections


def split_sections(markdown: str) -> list[Section]:
    """Split Markdown into sections by H1-H3 headings, tracking the heading path.

    The H1 is the document title. It already appears in the header, so it is left out of the path.
    Headings inside ``` code fences are ignored.
    """
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (level, heading text)
    buffer: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append(Section(path=[h for lvl, h in stack if lvl > 1], body=body))
        buffer.clear()

    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2)))
        else:
            buffer.append(line)
    flush()
    return sections


# ---------------------------------------------------------------- 2. blocks


def split_blocks(text: str) -> list[str]:
    """Split text into paragraphs (blank-line separated). Tables are one block."""
    return [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]


def is_table(block: str) -> bool:
    return block.lstrip().startswith("|")


def split_faq(body: str) -> list[str]:
    """Return one string per '**Q: ...' / 'A: ...' pair (plus any intro text)."""
    starts = [m.start() for m in FAQ_QUESTION_RE.finditer(body)]
    if not starts:
        return [body]
    pieces = [body[:starts[0]].strip()] if body[:starts[0]].strip() else []
    bounds = starts + [len(body)]
    pieces += [body[a:b].strip() for a, b in zip(bounds, bounds[1:])]
    return pieces


def hard_split(text: str, size: int, overlap: int) -> list[str]:
    """Last resort for one huge paragraph: sliding window that breaks at sentences."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces, current = [], ""
    for sentence in sentences:
        while len(sentence) > size:  # a single "sentence" longer than the limit
            pieces.append(sentence[:size])
            sentence = sentence[size - overlap:]
        if current and len(current) + 1 + len(sentence) > size:
            pieces.append(current)
            current = current[-overlap:] if overlap else ""
        current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def pack_blocks(blocks: list[str], size: int, overlap: int) -> list[str]:
    """Greedily pack paragraphs into pieces of up to `size` characters.

    When a piece is full, the next one starts with the trailing paragraph(s)
    of the previous piece (up to `overlap` chars). That way a fact that falls on
    the boundary still appears whole in at least one chunk.
    """
    pieces: list[str] = []
    current: list[str] = []

    def length(parts: list[str]) -> int:
        return sum(len(p) for p in parts) + 2 * max(len(parts) - 1, 0)

    for block in blocks:
        # An oversized non-table paragraph gets sentence-split. A table is kept whole even if it's oversized.
        sub_blocks = [block] if is_table(block) or len(block) <= size else hard_split(block, size, overlap)
        for sub in sub_blocks:
            if current and length(current + [sub]) > size:
                pieces.append("\n\n".join(current))
                tail: list[str] = []
                for prev in reversed(current):
                    if length([prev] + tail) > overlap or is_table(prev):
                        break
                    tail.insert(0, prev)
                current = tail if length(tail + [sub]) <= size else []
            current.append(sub)
    if current:
        pieces.append("\n\n".join(current))
    return pieces


# ---------------------------------------------------------------- 3. chunks


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", value).strip("-").lower()


def chunk_document(doc: Document, chunk_size: int = 1800, chunk_overlap: int = 250) -> list[Chunk]:
    title = doc.metadata.get("title", "")
    page = doc.metadata.get("page")
    chunks: list[Chunk] = []

    for section in split_sections(doc.text):
        is_faq = any(FAQ_HEADING_RE.search(h) for h in section.path)
        if is_faq:
            pieces = split_faq(section.body)
        else:
            pieces = pack_blocks(split_blocks(section.body), chunk_size, chunk_overlap)

        section_name = " > ".join(section.path)
        header = " > ".join(p for p in [title, section_name] if p)
        for piece in pieces:
            index = len(chunks)
            id_parts = [doc.metadata.get("source", "doc")] + ([f"p{page}"] if page else []) + [str(index)]
            metadata = {
                **doc.metadata,
                "section": section_name or title,
                "chunk_index": index,
                "chunk_type": "faq" if is_faq else "section",
            }
            chunks.append(
                Chunk(
                    id=_slug("-".join(id_parts)),
                    text=f"{header}\n\n{piece}" if header else piece,
                    metadata=metadata,
                )
            )
    return chunks


def chunk_documents(docs: list[Document], chunk_size: int = 1800, chunk_overlap: int = 250) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, chunk_size, chunk_overlap)]
