"""Step 1 of ingestion: turn files on disk into plain text + metadata.

Every loader returns a list of `Document`s. Markdown is the common format:
DOCX headings and tables are converted to Markdown, so the same heading-aware
chunker works for .md and .docx. PDFs give one Document per page, so
we can cite page numbers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".docx"}

# README files describe a folder (and the Olly one holds the golden eval answers!).
# Indexing them would leak test answers into retrieval, so skip them.
SKIP_FILENAMES = {"readme.md", "readme.txt"}

FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------- markdown / text


def parse_front_matter(text: str) -> tuple[dict, str]:
    """Split YAML front matter (between leading '---' lines) from the body."""
    match = FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return meta, text[match.end():]


def _clean_metadata(meta: dict) -> dict:
    """Pinecone metadata values must be str, number, bool or list[str]."""
    clean = {}
    for key, value in meta.items():
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        elif isinstance(value, list):
            clean[key] = [str(v) for v in value]
        elif value is not None:
            clean[key] = str(value)  # e.g. dates parsed by YAML
    return clean


def load_markdown(path: Path) -> list[Document]:
    raw = path.read_text(encoding="utf-8")
    meta, body = parse_front_matter(raw)
    return [Document(text=body, metadata=_clean_metadata(meta))]


def load_text(path: Path) -> list[Document]:
    return [Document(text=path.read_text(encoding="utf-8"))]


# ---------------------------------------------------------------- pdf


def load_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(path)
    docs = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:  # an empty page usually means a scanned image (needs OCR)
            docs.append(Document(text=text, metadata={"page": page_number}))
    return docs


# ---------------------------------------------------------------- docx


def _docx_table_to_markdown(table) -> str:
    rows = [[cell.text.strip().replace("|", "/") for cell in row.cells] for row in table.rows]
    if not rows:
        return ""
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def load_docx(path: Path) -> list[Document]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(str(path))
    parts: list[str] = []
    # Walk the body in order so tables stay where they appear in the document.
    for element in d.element.body.iterchildren():
        tag = element.tag.split("}")[-1]
        if tag == "p":
            para = Paragraph(element, d)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "").lower() if para.style is not None else ""
            level = re.match(r"heading (\d)", style)
            if style == "title":
                parts.append(f"# {text}")
            elif level:
                parts.append(f"{'#' * min(int(level.group(1)) + 1, 6)} {text}")
            else:
                parts.append(text)
        elif tag == "tbl":
            parts.append(_docx_table_to_markdown(Table(element, d)))

    meta = {}
    if d.core_properties.title:
        meta["title"] = d.core_properties.title
    return [Document(text="\n\n".join(parts), metadata=meta)]


# ---------------------------------------------------------------- dispatch

LOADERS = {".md": load_markdown, ".txt": load_text, ".pdf": load_pdf, ".docx": load_docx}


def load_file(path: Path, root: Path | None = None) -> list[Document]:
    """Load one file and attach source metadata common to every format."""
    docs = LOADERS[path.suffix.lower()](path)
    source = path.relative_to(root).as_posix() if root else path.name
    for doc in docs:
        doc.metadata.setdefault("title", path.stem.replace("_", " ").title())
        doc.metadata.setdefault("doc_id", path.stem)
        doc.metadata["source"] = source
        doc.metadata["file_type"] = path.suffix.lower().lstrip(".")
    return docs


def load_directory(root: Path) -> list[Document]:
    """Recursively load every supported file under `root`."""
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if path.name.lower() in SKIP_FILENAMES:
            continue
        docs.extend(load_file(path, root))
    return docs
