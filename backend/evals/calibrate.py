"""Calibrate the L4 judge against the manual verdicts: can we trust its scores?

The judge is a new measuring instrument. Before using its scores as a gate, check that they agree
with human judgement on the same answers:

    manual "Grounded" (TRUE/FALSE)  vs  judge faithfulness >= t
    manual "Correct"  (TRUE/FALSE)  vs  judge factual_correctness >= t

Only rows where the manual verdict was given on THE SAME answer text the judge scored count towards
agreement. (Answers vary between runs: a verdict on a different answer says nothing about this score.)

Usage (from backend/):
    python -m evals.calibrate                         latest answers + scores, data/eval/manual_verdicts.csv
    python -m evals.calibrate --verdicts other.csv
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import sys
from pathlib import Path

from app.config import REPO_ROOT
from evals.generate import latest_path, read_answers
from evals.ragas_judge import JUDGE, scores_path

VERDICTS = REPO_ROOT / "data" / "eval" / "manual_verdicts.csv"
SAME_ANSWER = 0.85  # text similarity at/above which two answers count as "the same answer"


def _clean(text: str) -> str:
    """Strip terminal-panel characters (│ ╭ ─) and markdown that end up in copy-pasted sheet cells."""
    text = re.sub(r"[│╭╮╰╯─┌┐└┘|*_`]", " ", text or "")
    return re.sub(r"\s+", " ", text).strip().lower()


def _case_id(sheet_id: str) -> str:
    """Sheet uses TC_001, the automation uses TC01."""
    m = re.search(r"(\d+)", sheet_id or "")
    return f"TC{int(m.group(1)):02d}" if m else ""


def _bool(v: str) -> bool | None:
    v = (v or "").strip().lower()
    return True if v == "true" else False if v == "false" else None


def load_verdicts(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {_case_id(r["TC_ID"]): r for r in csv.DictReader(f) if _case_id(r["TC_ID"]) and r.get("Status")}


def agreement(pairs: list[tuple[bool, float]], t: float) -> tuple[int, int, list]:
    """pairs = (manual verdict, judge score). Judge says PASS when score >= t."""
    agree = [(m, s) for m, s in pairs if (s >= t) == m]
    return len(agree), len(pairs), [(m, s) for m, s in pairs if (s >= t) != m]


def comparable_pairs(answers_file: Path, sp: Path, verdicts_path: Path):
    """-> (table rows, grounded pairs, correct pairs); a pair = (manual verdict, judge score, case id)."""
    scores = {r["id"]: r for r in json.loads(sp.read_text(encoding="utf-8"))["rows"]}
    answers = {r["id"]: r for r in read_answers(answers_file)}
    verdicts = load_verdicts(verdicts_path)
    rows, grounded_pairs, correct_pairs = [], [], []
    for cid in sorted(verdicts):
        v, a, s = verdicts[cid], answers.get(cid), scores.get(cid)
        if not a or not s:
            continue
        sim = difflib.SequenceMatcher(None, _clean(v.get("Actual_Answer")), _clean(a["answer"])).ratio()
        same = sim >= SAME_ANSWER
        f, fc = s["scores"].get("faithfulness"), s["scores"].get("factual_correctness")
        g, c = _bool(v.get("Grounded")), _bool(v.get("Correct"))
        if same and f is not None and g is not None:
            grounded_pairs.append((g, f, cid))
        if same and fc is not None and c is not None:
            correct_pairs.append((c, fc, cid))
        rows.append((cid, v.get("Status", ""), g, c, f, fc, sim, same))
    return rows, grounded_pairs, correct_pairs


def judge_agreement(threshold: float = 0.7, verdicts_path: Path = VERDICTS) -> dict | None:
    """Agreement of the current L4 judge with the manual verdicts on the latest answers (for the report).
    None when there are no verdicts, answers or scores on this machine."""
    answers_file = latest_path()
    if not answers_file or not verdicts_path.exists():
        return None
    sp = scores_path(answers_file)
    if not sp.exists():
        return None
    _, grounded, correct = comparable_pairs(answers_file, sp, verdicts_path)
    pairs = [(m, s) for m, s, _ in grounded + correct]
    if not pairs:
        return None
    ok, n, _ = agreement(pairs, threshold)
    return {"agree": ok, "pairs": n, "rate": ok / n, "threshold": threshold, "judge": JUDGE.model,
            "grounded_pairs": len(grounded), "correct_pairs": len(correct)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", type=Path, default=VERDICTS)
    ap.add_argument("--threshold", type=float, default=0.7, help="judge score counted as PASS at/above this")
    args = ap.parse_args()

    answers_file = latest_path()
    sp = scores_path(answers_file)
    print(f"answers: {answers_file.name}\nscores:  {sp.name}\nverdicts: {args.verdicts.name}\n")
    rows, grounded_pairs, correct_pairs = comparable_pairs(answers_file, sp, args.verdicts)

    fmt = lambda x: "-" if x is None else (("T" if x else "F") if isinstance(x, bool) else f"{x:.2f}")
    print(f"{'case':<6}{'manual':<11}{'Grounded':>9}{'faith':>7}{'Correct':>9}{'fact_corr':>10}{'same answer?':>14}")
    for cid, status, g, c, f, fc, sim, same in rows:
        print(f"{cid:<6}{status:<11}{fmt(g):>9}{fmt(f):>7}{fmt(c):>9}{fmt(fc):>10}"
              f"{('yes' if same else f'NO ({sim:.2f})'):>14}")

    for name, pairs in (("Grounded vs faithfulness", grounded_pairs), ("Correct vs factual_correctness", correct_pairs)):
        print(f"\n== {name}  ({len(pairs)} comparable cases)")
        if not pairs:
            print("   nothing comparable")
            continue
        simple = [(m, sc) for m, sc, _ in pairs]
        for t in (0.5, 0.6, 0.7, 0.8, 0.9):
            ok, n, _ = agreement(simple, t)
            mark = "  <- --threshold" if abs(t - args.threshold) < 1e-9 else ""
            print(f"   judge PASS if score >= {t:.1f}: agreement {ok}/{n} = {ok / n:.0%}{mark}")
        _, _, dis = agreement(simple, args.threshold)
        if dis:
            print(f"   disagreements at {args.threshold}:")
            for m, sc, cid in pairs:
                if (sc >= args.threshold) != m:
                    print(f"     {cid}: manual={'TRUE' if m else 'FALSE'} judge={sc:.2f}")
        positives = sum(m for m, _ in simple)
        print(f"   note: {positives}/{len(simple)} manual verdicts are TRUE - with few FALSE cases, "
              f"agreement mostly measures whether the judge accepts good answers.")


if __name__ == "__main__":
    main()
