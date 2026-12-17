"""Load evaluation cases from the test-case CSV.

The CSV is the same file used for manual testing (data/eval/manual_test_cases.csv).
Automation needs only the *machine-readable* columns:

    id, category, persona, priority, question, expected_doc_ids

`expected_doc_ids` is a ';'-separated list, e.g. "OLLY-HR-003;OLLY-FAQ-008".
Any of the listed docs counts as a correct source. Leave it empty for cases with no
correct source (negative / injection). Those are skipped by the retrieval tests.

Override the file with the EVAL_CASES environment variable.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

from app.config import REPO_ROOT

DEFAULT_CASES = REPO_ROOT / "data" / "eval" / "manual_test_cases.csv"


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    persona: str
    priority: str
    question: str
    expected_doc_ids: tuple[str, ...]


def cases_path() -> Path:
    return Path(os.environ.get("EVAL_CASES", DEFAULT_CASES))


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
            )
            for row in csv.DictReader(f)
            if row.get("id", "").strip()
        ]
