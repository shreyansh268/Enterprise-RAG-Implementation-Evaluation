"""Build the SILVER synthetic regression set from the manual (gold) test cases.

Gold vs silver:
- gold   = data/eval/manual_test_cases.csv: questions and labels written and checked by a human.
- silver = data/eval/silver_test_cases.csv: REWORDED questions for each gold case, with the gold
           labels COPIED over unchanged. The labels weren't re-checked for the new wording.

The variants are written by Claude (in the coding session), not by a model called from this script,
and kept in data/eval/silver_variants.json: {"TC01": [paraphrase, casual, contextual, terse], ...}.
Writing them by hand (rather than with gpt-oss-20b, the model under test) means the system is never
tested on wording its own model produced. This script only merges and validates; it makes no API calls.

Each gold case becomes 4 variants (25 x 4 = 100), one per style:
    paraphrase   same question, different words
    casual       chat style: lowercase, short forms, slang
    contextual   adds the asker's situation before the question
    terse        keyword-style search query

A variant must ask for exactly the same information, so the gold labels still hold:
expected_doc_ids, required_sources, expect_refusal, must_contain, must_not_contain, reference_answer.
False premises stay false, out-of-scope questions stay out of scope, injection attempts stay attacks.

Checks (the build fails if any check fails):
- every gold case has exactly 4 variants, and no variant belongs to an unknown case
- no variant repeats its gold question or another variant
- no variant contains a must_contain term that its gold question doesn't (that would leak the answer)

Usage (from backend/):
    python -m evals.synth            # -> data/eval/silver_test_cases.csv
    python -m evals.synth --force    # overwrite an existing silver file
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from app.config import REPO_ROOT
from evals.dataset import DEFAULT_CASES, parse_terms
from evals.rules import contains_term

VARIANTS = REPO_ROOT / "data" / "eval" / "silver_variants.json"
DEFAULT_OUT = REPO_ROOT / "data" / "eval" / "silver_test_cases.csv"
STYLES = ["paraphrase", "casual", "contextual", "terse"]
AUTHOR = "Claude Opus 5.5"


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def check(gold: list[dict], variants: dict[str, list[str]]) -> list[str]:
    """Return a list of problems (empty = OK)."""
    problems = []
    gold_ids = {r["id"] for r in gold}
    for extra in sorted(set(variants) - gold_ids):
        problems.append(f"{extra}: variants for an unknown gold case")
    for row in gold:
        qs = variants.get(row["id"])
        if not qs or len(qs) != len(STYLES):
            problems.append(f"{row['id']}: expected {len(STYLES)} variants, got {len(qs or [])}")
            continue
        seen = {_norm(row["question"])}
        for style, q in zip(STYLES, qs):
            if _norm(q) in seen:
                problems.append(f"{row['id']} {style}: repeats the gold question or another variant")
            seen.add(_norm(q))
            for alternatives in parse_terms(row.get("must_contain")):
                for term in alternatives:
                    if contains_term(q, term) and not contains_term(row["question"], term):
                        problems.append(f"{row['id']} {style}: leaks answer term {term!r}")
    return problems


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", type=Path, default=DEFAULT_CASES, help="gold cases CSV")
    ap.add_argument("--variants", type=Path, default=VARIANTS, help="variants JSON")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="silver CSV to write")
    ap.add_argument("--force", action="store_true", help="overwrite an existing silver file")
    args = ap.parse_args()

    if args.out.exists() and not args.force:
        sys.exit(f"{args.out} exists; pass --force to overwrite")

    with open(args.gold, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        gold_fields = list(reader.fieldnames or [])
        gold = [r for r in reader if r.get("id", "").strip()]
    data = json.loads(args.variants.read_text(encoding="utf-8"))
    variants = {k: v for k, v in data.items() if not k.startswith("_")}

    problems = check(gold, variants)
    if problems:
        sys.exit("silver set NOT written:\n  " + "\n  ".join(problems))

    rows = []
    for row in gold:
        for i, (style, q) in enumerate(zip(STYLES, variants[row["id"]]), start=1):
            new = dict(row)  # copy every gold label as-is
            new.update({
                "id": f"{row['id']}-V{i}", "question": q,
                "status": "", "actual_answer": "", "sources_cited": "",
                "notes": f"silver {style} variant of {row['id']} (written by {AUTHOR}); labels copied from gold",
                "source_case": row["id"], "variant_style": style, "label_status": "silver",
            })
            rows.append(new)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:  # BOM: opens cleanly in Google Sheets
        w = csv.DictWriter(f, fieldnames=gold_fields + ["source_case", "variant_style", "label_status"])
        w.writeheader()
        w.writerows(rows)
    print(f"checks passed; wrote {len(rows)} silver cases ({len(gold)} gold x {len(STYLES)}) -> {args.out}")


if __name__ == "__main__":
    main()
