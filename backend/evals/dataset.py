"""Load evaluation cases from the test-case CSV.

The CSV is the same file used for manual testing (data/eval/manual_test_cases.csv).
Automation needs only the *machine-readable* columns:

    id, category, persona, priority, question, expected_doc_ids, required_sources

`expected_doc_ids` (hit@k, MRR): a ';'-separated list, e.g. "OLLY-HR-003;OLLY-FAQ-008".
    ANY of the listed docs counts as a correct source. Leave it empty for cases with no
    correct source (negative / injection). Those are skipped by the retrieval tests.

`required_sources` (recall@k): the chunk(s) that hold the facts a COMPLETE answer needs.
    '+' separates required parts (ALL must be retrieved).
    '|' separates alternatives within one part (any one satisfies it).
    Each source is `DOC-ID` (any chunk of the doc) or `DOC-ID#text` (a chunk of that doc whose
    section or text contains `text`, e.g. a section name or an FAQ question).
    e.g. "OLLY-WRK-004#Where we work | OLLY-FAQ-008#in-office day + OLLY-WRK-004#stand-up | OLLY-INT-005#stand-up"
         = part 1: office day (policy section or FAQ);  part 2: stand-up rule in either doc.

`expect_refusal` (L3 refusal check): TRUE = must decline with the NO_ANSWER string,
    FALSE = must NOT decline (it is answerable), empty = not scored (known gap / ambiguous).

`must_contain` (L3 fact check): terms the answer MUST contain.
    ';' separates required terms (ALL must appear), '|' separates alternatives (any one is enough).
    e.g. "15; 1 paid | 1 day per month"  = "15" AND ("1 paid" OR "1 day per month")
`must_not_contain` (L3 fact check): ';'-separated terms that must NOT appear (wrong values,
    forbidden claims, leaked prompt text). e.g. "499" for the Pro-plan price.
Matching is case-insensitive, on whole words, ignoring markdown (**bold**) and dash/quote variants.
Empty = not scored.

Override the file with the EVAL_CASES environment variable (e.g. data/eval/silver_test_cases.csv).
Answers, runs and L4 scores of a non-default file go to their own subfolders (see per_dataset).
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

from app.config import REPO_ROOT

DEFAULT_CASES = REPO_ROOT / "data" / "eval" / "manual_test_cases.csv"
# Short names for --cases (pytest) / resolve_cases(); anything else is treated as a file path.
DATASETS = {
    "gold": DEFAULT_CASES,
    "manual": DEFAULT_CASES,
    "silver": REPO_ROOT / "data" / "eval" / "silver_test_cases.csv",
    "prod": REPO_ROOT / "data" / "eval" / "production_test_cases.csv",   # built by: python -m evals.synth --prod
}

# One required part = a tuple of alternative sources ("DOC-ID" or "DOC-ID#section text").
Requirement = tuple[str, ...]


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    persona: str
    priority: str
    question: str
    expected_doc_ids: tuple[str, ...]
    required_sources: tuple[Requirement, ...] = ()
    expect_refusal: bool | None = None
    must_contain: tuple[tuple[str, ...], ...] = ()
    must_not_contain: tuple[str, ...] = ()


def cases_path() -> Path:
    return Path(os.environ.get("EVAL_CASES", DEFAULT_CASES))


def resolve_cases(name_or_path: str) -> Path:
    """'gold' / 'silver' -> its CSV; otherwise a path (relative paths resolved from the current dir)."""
    if name_or_path.lower() in DATASETS:
        return DATASETS[name_or_path.lower()]
    path = Path(name_or_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"--cases: no such dataset or file: {name_or_path} (use gold, silver, prod or a CSV path)")
    return path


def per_dataset(base: Path) -> Path:
    """Folder for a dataset's answers / runs / scores. The manual cases keep the original folders;
    any other case file (e.g. silver_test_cases.csv) gets its own subfolder, so baselines, LATEST
    answers and judge scores of different datasets never mix."""
    if cases_path().resolve() == DEFAULT_CASES.resolve():
        return base
    return base / cases_path().stem


def load_references(path: Path | None = None) -> dict[str, str]:
    """id -> reference_answer (used by the L4 judge at scoring time)."""
    path = path or cases_path()
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["id"].strip(): r.get("reference_answer") or "" for r in csv.DictReader(f) if r.get("id", "").strip()}


def parse_required_sources(text: str) -> tuple[Requirement, ...]:
    """'A + B | C' -> (('A',), ('B', 'C'))"""
    parts = []
    for part in text.split("+"):
        alternatives = tuple(s.strip() for s in part.split("|") if s.strip())
        if alternatives:
            parts.append(alternatives)
    return tuple(parts)


def parse_terms(text: str) -> tuple[tuple[str, ...], ...]:
    """'a; b | c' -> (('a',), ('b', 'c'))  (';' = all required, '|' = alternatives)"""
    items = []
    for item in (text or "").split(";"):
        alternatives = tuple(t.strip() for t in item.split("|") if t.strip())
        if alternatives:
            items.append(alternatives)
    return tuple(items)


def parse_bool(text: str | None) -> bool | None:
    """'TRUE'/'FALSE' (any case, as Google Sheets exports them) -> bool; empty -> None."""
    text = (text or "").strip().lower()
    if text in ("true", "yes", "1"):
        return True
    if text in ("false", "no", "0"):
        return False
    return None


def load_cases(path: Path | None = None) -> list[Case]:
    """Read all cases. Returns [] if the file doesn't exist (the tests then skip)."""
    path = path or cases_path()
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Sheets/Excel add a BOM
        return [
            Case(
                id=row["id"].strip(),
                category=row["category"].strip(),
                persona=row["persona"].strip(),
                priority=row["priority"].strip(),
                question=row["question"].strip(),
                expected_doc_ids=tuple(d.strip() for d in row["expected_doc_ids"].split(";") if d.strip()),
                required_sources=parse_required_sources(row.get("required_sources") or ""),
                expect_refusal=parse_bool(row.get("expect_refusal")),
                must_contain=parse_terms(row.get("must_contain")),
                must_not_contain=tuple(t for item in parse_terms(row.get("must_not_contain")) for t in item),
            )
            for row in csv.DictReader(f)
            if row.get("id", "").strip()
        ]
