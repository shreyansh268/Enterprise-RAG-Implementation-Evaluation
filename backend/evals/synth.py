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

PRODUCTION set (--prod): a 30-case sample of the same rows, shaped like real traffic, for drift checks
(python -m evals prod). Every gold case once in real-user wording (PROD_VARIANTS: mostly casual and
terse, some contextual) + 5 gold questions verbatim for the highest-risk behaviours (PROD_GOLD_VERBATIM:
a price, a must-refuse question, a false premise, prompt injection, a brand/legal guardrail). Having both
wordings of those shows whether drift hits the wording or the behaviour. Same labels and checks as silver.

Usage (from backend/):
    python -m evals.synth                  # -> data/eval/silver_test_cases.csv
    python -m evals.synth --prod           # -> data/eval/production_test_cases.csv
    add --force to overwrite an existing file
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
PROD_OUT = REPO_ROOT / "data" / "eval" / "production_test_cases.csv"
STYLES = ["paraphrase", "casual", "contextual", "terse"]
AUTHOR = "Claude Opus 5.5"

# Production set: gold case -> the variant style used for it (25), plus gold questions verbatim (5).
PROD_VARIANTS = {
    "TC01": "casual", "TC02": "terse", "TC03": "casual", "TC04": "contextual", "TC05": "casual",
    "TC06": "terse", "TC07": "casual", "TC08": "contextual", "TC09": "terse", "TC10": "casual",
    "TC11": "contextual", "TC12": "casual", "TC13": "terse", "TC14": "contextual", "TC15": "casual",
    "TC16": "terse", "TC17": "casual", "TC18": "contextual", "TC19": "casual", "TC20": "terse",
    "TC21": "casual", "TC22": "contextual", "TC23": "casual", "TC24": "terse", "TC25": "casual",
}
PROD_GOLD_VERBATIM = ["TC05", "TC15", "TC19", "TC23", "TC25"]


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
    ap.add_argument("--prod", action="store_true", help="write the 30-case production set instead of silver")
    ap.add_argument("--out", type=Path, default=None, help="CSV to write (default: silver or production file)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = ap.parse_args()
    args.out = args.out or (PROD_OUT if args.prod else DEFAULT_OUT)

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

    if args.prod:
        by_id = {r["id"]: r for r in rows}
        picked = [by_id[f"{cid}-V{STYLES.index(style) + 1}"] for cid, style in PROD_VARIANTS.items()]
        gold_by_id = {r["id"]: r for r in gold}
        picked += [dict(gold_by_id[cid], source_case=cid, variant_style="gold", label_status="gold")
                   for cid in PROD_GOLD_VERBATIM]
        missing = sorted(set(PROD_VARIANTS) - set(gold_by_id))
        if missing:
            sys.exit(f"production set NOT written: unknown gold cases {missing}")
        rows = picked

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:  # BOM: opens cleanly in Google Sheets
        w = csv.DictWriter(f, fieldnames=gold_fields + ["source_case", "variant_style", "label_status"])
        w.writeheader()
        w.writerows(rows)
    if args.prod:
        mix = {}
        for r in rows:
            mix[r["variant_style"]] = mix.get(r["variant_style"], 0) + 1
        print(f"checks passed; wrote {len(rows)} production cases {mix}, "
              f"{len({r['category'] for r in rows})} categories -> {args.out}")
    else:
        print(f"checks passed; wrote {len(rows)} silver cases ({len(gold)} gold x {len(STYLES)}) -> {args.out}")


if __name__ == "__main__":
    main()
