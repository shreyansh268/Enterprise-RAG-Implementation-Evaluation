"""Ask the RAG pipeline a question and watch every stage: retrieve -> augment -> generate.

Run from backend/ (with the venv active):
    python -m scripts.ask "How many leave days does an intern get?"
    python -m scripts.ask                                   # interactive mode (type 'exit' to quit)
    python -m scripts.ask "..." --full-prompt               # print the complete prompt sent to the LLM
    python -m scripts.ask "..." --top-k 3 --min-score 0.6   # experiment with retrieval settings
    python -m scripts.ask "..." --exclude-confidential      # metadata filter (e.g. intern-facing)
    python -m scripts.ask "..." --quiet                     # just the answer
"""

from __future__ import annotations

import argparse
import sys

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from app.config import get_settings
from app.prompts import SYSTEM_PROMPT, build_messages
from app.rag import RAG, RAGResponse
from app.retriever import RetrievalResult

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

console = Console(highlight=False)


def short(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def bar(score: float, width: int = 12) -> Text:
    filled = int(round(max(score, 0) * width))
    return Text("█" * filled + "░" * (width - filled), style="grey70")


def step(n: int, title: str, subtitle: str) -> None:
    console.print()
    console.print(Rule(f"[bold]{n} · {title}[/]", style="grey50", align="left"))
    console.print(f"[grey62]{subtitle}[/]")


# ---------------------------------------------------------------- stage views


def show_retrieval(r: RetrievalResult, top_k: int, min_score: float) -> None:
    step(1, "RETRIEVE", f"Embed the question → Pinecone top-{top_k} by cosine similarity → keep score ≥ {min_score}")
    t = Table(box=box.SIMPLE_HEAD, header_style="bold grey85")
    for col in ("\\[n]", "score", "", "doc_id", "section", "preview"):
        t.add_column(col)
    for n, c in enumerate(r.kept, 1):
        body = c.text.split("\n\n", 1)[-1]
        t.add_row(f"[{n}]", f"{c.score:.3f}", bar(c.score), c.metadata.get("doc_id", ""),
                  short(c.metadata.get("section", ""), 34), short(body, 50))
    for c in r.dropped:
        t.add_row("✗", f"{c.score:.3f}", bar(c.score), c.metadata.get("doc_id", ""),
                  short(c.metadata.get("section", ""), 34), "below MIN_SCORE: not sent to LLM", style="grey42")
    console.print(t)
    console.print(f"[grey62]embed {r.timings['embed_ms']:.0f} ms · search {r.timings['search_ms']:.0f} ms · "
                  f"{len(r.kept)} kept, {len(r.dropped)} dropped[/]")


def show_prompt(question: str, r: RetrievalResult, full: bool) -> None:
    step(2, "AUGMENT", "Build the prompt: grounding rules (system) + numbered passages + question (user).")
    messages = build_messages(question, r.kept)
    user = messages[-1]["content"]
    if not full:  # keep each passage to its first 3 lines
        head, body = user.split("\n\n", 1)  # "Context passages:" / the rest
        passages, question_part = body.rsplit("\n\n=====\n\n", 1)
        parts = passages.split("\n\n---\n\n")
        parts = ["\n".join(p.splitlines()[:5]) + ("\n…" if len(p.splitlines()) > 5 else "") for p in parts]
        user = f"{head}\n\n" + "\n\n---\n\n".join(parts) + f"\n\n=====\n\n{question_part}"
    console.print(Panel(SYSTEM_PROMPT.strip(), title="[bold]system[/]", border_style="grey42", width=110))
    console.print(Panel(user, title="[bold]user[/]", border_style="grey50", width=110,
                        subtitle=None if full else "passages truncated · use --full-prompt"))
    chars = sum(len(m["content"]) for m in messages)
    console.print(f"[grey62]prompt ≈ {chars:,} chars ≈ {chars // 4:,} tokens[/]")


def show_citations(res: RAGResponse) -> None:
    step(4, "CITE", "Map \\[n] markers in the answer back to documents.")
    if not res.sources:
        console.print("[grey62]no sources: nothing passed MIN_SCORE, so the LLM was not called[/]")
        return
    t = Table(box=box.SIMPLE_HEAD, header_style="bold grey85")
    for col in ("\\[n]", "used", "doc_id", "section", "source"):
        t.add_column(col)
    for n, s in enumerate(res.sources, 1):
        used = n in res.cited
        t.add_row(f"[{n}]", "✓" if used else "·", s["doc_id"] or "", s["section"] or "", s["source"] or "",
                  style=None if used else "grey42")
    console.print(t)
    tm = res.timings
    console.print("[grey62]" + " · ".join(f"{k.replace('_ms', '')} {v:.0f} ms" for k, v in tm.items()) + "[/]")


# ---------------------------------------------------------------- run


def run(rag: RAG, question: str, args) -> None:
    s = rag.s
    filter_ = {"classification": {"$ne": "confidential"}} if args.exclude_confidential else None
    if not args.quiet:
        console.print(Panel.fit(f"[bold]Q:[/] {question}", border_style="grey50"))

    answer_text = ""
    result: RAGResponse | None = None
    live: Live | None = None
    for kind, payload in rag.stream_answer(question, filter=filter_):
        if kind == "retrieval":
            if not args.quiet:
                show_retrieval(payload, s.top_k, s.min_score)
                show_prompt(question, payload, args.full_prompt)
                step(3, "GENERATE", f"{s.llm_model} (reasoning_effort={s.llm_reasoning_effort}) streams the answer…")
            live = Live(console=console, refresh_per_second=12, vertical_overflow="visible")
            live.start()
        elif kind == "token":
            answer_text += payload
            live.update(Panel(Markdown(answer_text), title="[bold]answer[/]", border_style="grey62", width=110))
        elif kind == "done":
            result = payload
    if live:
        live.stop()
    if result and not args.quiet:
        show_citations(result)


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the enterprise RAG a question")
    ap.add_argument("question", nargs="*", help="question (omit for interactive mode)")
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--min-score", type=float)
    ap.add_argument("--exclude-confidential", action="store_true")
    ap.add_argument("--full-prompt", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    overrides = {k: v for k, v in {"top_k": args.top_k, "min_score": args.min_score}.items() if v is not None}
    rag = RAG(get_settings().model_copy(update=overrides))

    if args.question:
        run(rag, " ".join(args.question), args)
        return
    console.print("[grey62]Interactive mode: type a question, or 'exit' to quit.[/]")
    while True:
        try:
            q = console.input("\n[bold]you ›[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit", "q"}:
            break
        if q:
            run(rag, q, args)


if __name__ == "__main__":
    main()
