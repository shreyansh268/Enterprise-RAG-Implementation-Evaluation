"""Ingest documents into Pinecone, showing what happens at each step.

Run from backend/ (with the venv active):
    python -m scripts.ingest                     # ingest data/docs with visualisation
    python -m scripts.ingest --reset             # wipe the namespace first (after changing chunking/model)
    python -m scripts.ingest --dry-run           # load + chunk + embed only, no Pinecone writes
    python -m scripts.ingest --query "Who handles POSH complaints?"   # custom similarity demo
    python -m scripts.ingest --quiet             # just do it, minimal output
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from app.config import get_settings
from app.embeddings import Embedder, cosine_similarity
from app.ingestion.chunker import Chunk, chunk_documents
from app.ingestion.loaders import load_directory
from app.vectorstore import VectorStore, chunk_to_record

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles: allow ▁▂▃ blocks

console = Console(highlight=False)
SPARK = "▁▂▃▄▅▆▇█"


# ---------------------------------------------------------------- visual helpers


def sparkline(values: np.ndarray) -> Text:
    """Draw a vector as bars: height = |value|, colour = sign (blue +, red -)."""
    scale = np.abs(values).max() or 1.0
    text = Text()
    for v in values:
        level = int(round(abs(v) / scale * (len(SPARK) - 1)))
        text.append(SPARK[level], style="steel_blue1" if v >= 0 else "indian_red")
    return text


def score_bar(score: float, width: int = 12) -> Text:
    filled = int(round(max(score, 0) * width))
    return Text("█" * filled + "░" * (width - filled), style="grey70")


def short(text: str, n: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def step(n: int, title: str, subtitle: str) -> None:
    console.print()
    console.print(Rule(f"[bold]STEP {n} · {title}[/]", style="grey50", align="left"))
    console.print(f"[grey62]{subtitle}[/]")


def pick(chunks: list[Chunk], needle: str) -> Chunk | None:
    return next((c for c in chunks if needle.lower() in c.text.lower()), None)


# ---------------------------------------------------------------- steps


def show_load(docs) -> None:
    t = Table(box=box.SIMPLE_HEAD, header_style="bold grey85")
    for col in ("doc_id", "title", "classification", "source", "chars"):
        t.add_column(col, justify="right" if col == "chars" else "left")
    for d in docs:
        m = d.metadata
        style = "yellow" if m.get("classification") == "confidential" else None
        t.add_row(m.get("doc_id", ""), m.get("title", ""), m.get("classification", "-"),
                  m["source"], f"{len(d.text):,}", style=style)
    console.print(t)


def show_chunks(chunks: list[Chunk]) -> None:
    per_doc = Counter(c.metadata["doc_id"] for c in chunks)
    faq = Counter(c.metadata["doc_id"] for c in chunks if c.metadata["chunk_type"] == "faq")
    lens = [len(c.text) for c in chunks]
    t = Table(box=box.SIMPLE_HEAD, header_style="bold grey85")
    t.add_column("doc_id"); t.add_column("chunks", justify="right"); t.add_column("of which FAQ", justify="right")
    for doc_id, n in per_doc.items():
        t.add_row(doc_id, str(n), str(faq.get(doc_id, 0)))
    console.print(t)
    console.print(f"[grey62]chunk size (chars): min {min(lens)} · avg {sum(lens)//len(lens)} · max {max(lens)}"
                  f"   (~{sum(lens)//len(lens)//4} tokens avg, 1 token ≈ 4 chars)[/]")

    sample = pick(chunks, "3.2 Interns") or chunks[0]
    meta = {k: v for k, v in sample.metadata.items() if k in ("doc_id", "section", "classification", "chunk_type", "chunk_index")}
    console.print(Panel(sample.text, title=f"[bold]sample chunk[/] · id = {sample.id}",
                        subtitle=json.dumps(meta), border_style="grey50", width=100))


def show_embedding_anatomy(chunk: Chunk, vector: np.ndarray, model: str) -> None:
    console.print(f"\n[bold]What does one embedding look like?[/]  "
                  f"[grey62]chunk '{short(chunk.metadata['section'], 40)}'[/]")
    console.print(f"  text  ({len(chunk.text)} chars)  ──►  [bold]{model}[/]  ──►  vector of [bold]{len(vector)}[/] floats")
    head = ", ".join(f"{x:+.4f}" for x in vector[:6])
    console.print(f"  [grey70][{head}, … , {vector[-1]:+.4f}][/]")
    console.print(f"  min {vector.min():+.4f} · max {vector.max():+.4f} · mean {vector.mean():+.5f} · "
                  f"L2 norm [bold]{np.linalg.norm(vector):.4f}[/] [grey62](normalised → length 1)[/]")
    console.print("  first 96 dims  ", sparkline(vector[:96]))
    console.print("  [grey62]Single numbers mean nothing on their own. Meaning lives in the *direction* of the whole vector.[/]")


def show_similarity_matrix(chunks: list[Chunk], vectors: np.ndarray) -> None:
    picks = [
        ("intern leave", pick(chunks, "3.2 Interns")),
        ("sick leave FAQ", pick(chunks, "carry forward sick leave")),
        ("pricing", pick(chunks, "4. Pricing")),
        ("brand colours", pick(chunks, "2.1 Colours")),
    ]
    picks = [(label, c) for label, c in picks if c is not None]
    if len(picks) < 3:
        return
    idx = [chunks.index(c) for _, c in picks]
    sims = cosine_similarity(vectors[idx], vectors[idx])
    t = Table(title="cosine similarity between chunks (1.0 = same direction)", box=box.SIMPLE_HEAD,
              header_style="bold grey85", title_style="bold")
    t.add_column("")
    for label, _ in picks:
        t.add_column(label, justify="center")
    for i, (label, _) in enumerate(picks):
        cells = []
        for j in range(len(picks)):
            s = sims[i, j]
            style = "bold white" if i == j else ("grey93" if s > 0.7 else "grey70" if s > 0.55 else "grey42")
            cells.append(Text(f"{s:.2f}", style=style))
        t.add_row(label, *cells)
    console.print(t)
    console.print("[grey62]Two leave chunks sit closer together than leave vs brand colours: similar meaning → similar direction.[/]")


def show_query_demo(embedder: Embedder, chunks: list[Chunk], vectors: np.ndarray, question: str, top_k: int) -> None:
    prefixed = embedder.query_text(question)
    console.print(f"\n[bold]Retrieval preview (in memory, no Pinecone yet)[/]")
    console.print(f"  question  : [bold]{question}[/]")
    console.print(f"  embedded as: [grey62]\"{short(prefixed, 110)}\"[/]")
    q = embedder.embed_query(question)
    scores = cosine_similarity(q[None, :], vectors)[0]
    order = np.argsort(-scores)

    t = Table(box=box.SIMPLE_HEAD, header_style="bold grey85")
    for col in ("rank", "score", "", "doc_id", "section", "text"):
        t.add_column(col)
    for rank, i in enumerate(order[:top_k], 1):
        c = chunks[i]
        t.add_row(str(rank), f"{scores[i]:.3f}", score_bar(scores[i]), c.metadata["doc_id"],
                  short(c.metadata["section"], 32), short(c.text.split("\n\n", 1)[-1], 48))
    t.add_row("…", "", "", "", "", "")
    for rank, i in enumerate(order[-2:], len(order) - 1):
        c = chunks[i]
        t.add_row(str(rank), f"{scores[i]:.3f}", score_bar(scores[i]),
                  c.metadata["doc_id"], short(c.metadata["section"], 32), short(c.text.split("\n\n", 1)[-1], 48),
                  style="grey42")
    console.print(t)
    console.print(f"[grey62]This is what the retriever will do for every chat question: embed it, rank all "
                  f"{len(chunks)} chunks by cosine similarity, and keep the top {top_k}.[/]")


def show_record(chunk: Chunk, vector: np.ndarray) -> None:
    rec = chunk_to_record(chunk, vector)
    rec["values"] = [round(v, 4) for v in rec["values"][:4]] + [f"… {len(vector) - 4} more"]
    rec["metadata"]["text"] = short(rec["metadata"]["text"], 60)
    console.print(Panel(json.dumps(rec, indent=2, ensure_ascii=False), title="[bold]one Pinecone record[/]",
                        border_style="grey50", width=100))


# ---------------------------------------------------------------- main


def main() -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description="Ingest documents into Pinecone")
    ap.add_argument("--path", type=Path, default=s.docs_dir, help="folder with documents")
    ap.add_argument("--reset", action="store_true", help="delete all vectors in the namespace first")
    ap.add_argument("--dry-run", action="store_true", help="skip Pinecone (load, chunk, embed only)")
    ap.add_argument("--query", default="How many leave days does an intern get?", help="question for the similarity demo")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--quiet", action="store_true", help="no visualisation")
    args = ap.parse_args()
    explain = not args.quiet
    t0 = time.perf_counter()

    console.print(Panel.fit(
        f"[bold]Enterprise RAG · ingestion[/]\n[grey62]docs: {args.path}\n"
        f"embeddings: {s.embedding_model} ({s.embedding_dim}-dim)\n"
        f"pinecone: {s.pinecone_index} / namespace '{s.pinecone_namespace}'"
        f"{'  [yellow](dry run)[/]' if args.dry_run else ''}[/]",
        border_style="grey50"))

    # 1. LOAD
    step(1, "LOAD", "Read files → plain text + metadata (YAML front matter becomes chunk metadata).")
    docs = load_directory(args.path)
    if not docs:
        sys.exit(f"No supported documents found under {args.path}")
    if explain:
        show_load(docs)
    console.print(f"[green]✓[/] {len(docs)} documents loaded")

    # 2. CHUNK
    step(2, "CHUNK", f"Split by heading; FAQ → one chunk per Q&A; tables kept whole; max {s.chunk_size} chars.")
    chunks = chunk_documents(docs, s.chunk_size, s.chunk_overlap)
    if explain:
        show_chunks(chunks)
    console.print(f"[green]✓[/] {len(chunks)} chunks")

    # 3. EMBED
    step(3, "EMBED", f"Each chunk's text → {s.embedding_dim} numbers, via the HF Inference API, in batches of {args.batch_size}.")
    embedder = Embedder(s)
    with Progress(TextColumn("  embedding"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                  console=console, transient=False) as progress:
        task = progress.add_task("embed", total=len(chunks))
        vectors = embedder.embed_documents(
            [c.text for c in chunks], batch_size=args.batch_size,
            on_batch=lambda done, total: progress.update(task, completed=done),
        )
    console.print(f"[green]✓[/] embedding matrix shape = {vectors.shape}  "
                  f"[grey62]({vectors.nbytes / 1024:.0f} KB as float32)[/]")
    if explain:
        sample = pick(chunks, "3.2 Interns") or chunks[0]
        show_embedding_anatomy(sample, vectors[chunks.index(sample)], s.embedding_model)
        console.print()
        show_similarity_matrix(chunks, vectors)
        show_query_demo(embedder, chunks, vectors, args.query, s.top_k)

    # 4. STORE
    step(4, "STORE", "Upsert {id, vector, metadata+text} into Pinecone (same id → overwrite, so re-runs are safe).")
    if args.dry_run:
        console.print("[yellow]dry run: skipping Pinecone[/]")
    else:
        store = VectorStore(s)
        if store.ensure_index():
            console.print(f"[green]✓[/] created serverless index '{s.pinecone_index}' "
                          f"(dim {s.embedding_dim}, metric cosine, {s.pinecone_cloud}/{s.pinecone_region})")
        else:
            console.print(f"[green]✓[/] index '{s.pinecone_index}' exists")
        before = store.count()
        if args.reset and before:
            store.reset()
            console.print(f"[green]✓[/] reset: deleted {before} vectors from namespace '{s.pinecone_namespace}'")
            before = 0
        if explain:
            show_record(chunks[0], vectors[0])
        store.upsert(chunks, vectors)
        # Serverless stats are eventually consistent, so poll briefly.
        after = before
        for _ in range(20):
            after = store.count()
            if after >= len(chunks):
                break
            time.sleep(1.5)
        console.print(f"[green]✓[/] upserted {len(chunks)} records · vectors in namespace: {before} → [bold]{after}[/]")
        if after > len(chunks):
            console.print(f"[yellow]! {after - len(chunks)} extra vectors: probably stale chunks from an earlier "
                          f"run. Re-run with --reset.[/]")

    console.print(f"\n[bold green]Done[/] in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
