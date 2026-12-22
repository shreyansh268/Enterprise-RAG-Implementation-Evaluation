"""DeepEval vs RAGAS on the same answers and the same judge, and each vs the manual verdicts.

Reads two saved scores files for data/eval/answers/LATEST, makes no judge calls:
    RAGAS     data/eval/l4[/<dataset>]/scores_<answers>__<judge>.json          (python -m evals l4)
    DeepEval  data/eval/l4_deepeval[/<dataset>]/scores_<answers>__<judge>.json (python -m evals.deepeval_judge)

Prints, per metric:
    1. mean and n for each framework, then on the cases BOTH scored (the fair comparison)
    2. agreement: MAD (mean absolute difference), share within 0.2, and pass= (both >= 0.7 or both < 0.7)
    3. the biggest disagreements, case by case, with DeepEval's reason
    4. agreement with the manual verdicts (Grounded vs faithfulness, Correct vs factual_correctness)
Reference-based metrics (factual_correctness, context_recall, context_precision) are flagged when one
framework was scored before the cases CSV last changed: they then used different reference answers.

Usage (from backend/):  python -m evals.compare_frameworks [--threshold 0.7] [--top 8]
"""

from __future__ import annotations

import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

import argparse  # noqa: E402
import difflib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from datetime import datetime  # noqa: E402

from evals import deepeval_judge, ragas_judge  # noqa: E402
from evals.calibrate import SAME_ANSWER, VERDICTS, _bool, _clean, agreement, load_verdicts  # noqa: E402
from evals.dataset import cases_path  # noqa: E402
from evals.generate import latest_path, read_answers  # noqa: E402

METRICS = ragas_judge.METRICS
REFERENCE_METRICS = {"factual_correctness", "context_recall", "context_precision"}
MANUAL = {"faithfulness": "Grounded", "factual_correctness": "Correct"}


def _load(path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _stale(payload: dict) -> bool:
    """Scored before the cases CSV (and so its reference answers) last changed?"""
    scored = datetime.fromisoformat(payload["scored_at"])
    return scored.timestamp() < cases_path().stat().st_mtime


def _mean(vals):
    return sum(vals) / len(vals) if vals else None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.7, help="score counted as PASS at/above this")
    ap.add_argument("--top", type=int, default=8, help="how many disagreements to list")
    args = ap.parse_args()

    answers_file = latest_path()
    rg = _load(ragas_judge.scores_path(answers_file))
    de = _load(deepeval_judge.scores_path(answers_file))
    missing = [n for n, p in (("RAGAS (python -m evals l4)", rg), ("DeepEval (python -m evals.deepeval_judge)", de)) if p is None]
    if missing:
        sys.exit(f"no scores yet for {answers_file.name} from: {', '.join(missing)}")

    t = args.threshold
    print(f"answers: {answers_file.name}   judge: {de['judge']}")
    for name, p in (("RAGAS", rg), ("DeepEval", de)):
        errs = sum(len(r["errors"]) for r in p["rows"])
        print(f"{name:<9} scored {p['scored_at'].replace('T', ' ')}  in {p.get('duration_s', 0) / 60:.1f} min, "
              f"{errs} failed judge calls" + ("   (BEFORE the cases CSV last changed)" if _stale(p) else ""))
    stale_refs = _stale(rg) != _stale(de)
    if stale_refs:
        print("\n!! One framework was scored with older reference answers than the other. Reference-based metrics\n"
              "   (factual_correctness, context_recall, context_precision) are NOT comparable until both are rescored:\n"
              "   python -m evals l4 --rescore   and/or   python -m evals.deepeval_judge --rescore")

    R = {r["id"]: r for r in rg["rows"]}
    D = {r["id"]: r for r in de["rows"]}
    print(f"\n{'metric':<20}{'RAGAS':>8}{'n':>4}{'DeepEval':>10}{'n':>4} | {'both:':<6}{'n':>3}{'RAGAS':>7}{'DeepEval':>9}"
          f"{'MAD':>7}{'≤0.2':>7}{'pass=':>7}")
    disagreements = []
    for m in METRICS:
        rv = [r["scores"][m] for r in rg["rows"] if r["scores"].get(m) is not None]
        dv = [r["scores"][m] for r in de["rows"] if r["scores"].get(m) is not None]
        pairs = [(cid, R[cid]["scores"][m], D[cid]["scores"][m]) for cid in R
                 if cid in D and R[cid]["scores"].get(m) is not None and D[cid]["scores"].get(m) is not None]
        diffs = [abs(a - b) for _, a, b in pairs]
        n = len(pairs)
        flag = "  <- different references" if stale_refs and m in REFERENCE_METRICS else ""
        if n:
            print(f"{m:<20}{_mean(rv):>8.2f}{len(rv):>4}{_mean(dv):>10.2f}{len(dv):>4} | {'':<6}{n:>3}"
                  f"{_mean([a for _, a, _ in pairs]):>7.2f}{_mean([b for _, _, b in pairs]):>9.2f}"
                  f"{_mean(diffs):>7.2f}{sum(d <= 0.2 for d in diffs) / n:>7.0%}"
                  f"{sum((a >= t) == (b >= t) for _, a, b in pairs) / n:>7.0%}{flag}")
        else:
            print(f"{m:<20}{'-':>8}{len(rv):>4}{'-':>10}{len(dv):>4} | no case scored by both")
        disagreements += [(abs(a - b), cid, m, a, b) for cid, a, b in pairs]

    print(f"\nBiggest disagreements (top {args.top}):")
    for d, cid, m, a, b in sorted(disagreements, reverse=True)[: args.top]:
        reason = " ".join((D[cid]["reasons"].get(m) or "").split())[:150]
        print(f"  {cid:<6}{m:<20} RAGAS {a:.2f}  DeepEval {b:.2f}   DeepEval says: {reason}")

    # vs the manual verdicts, only where the verdict was given on the same answer text
    verdicts = load_verdicts(VERDICTS)
    answers = {r["id"]: r for r in read_answers(answers_file)}
    print(f"\nAgreement with the manual verdicts at {t} (only cases whose verdict was given on this same answer):")
    for m, col in MANUAL.items():
        for name, rows in (("RAGAS", R), ("DeepEval", D)):
            pairs = []
            for cid, v in verdicts.items():
                a, s = answers.get(cid), rows.get(cid)
                if not a or not s or s["scores"].get(m) is None or _bool(v.get(col)) is None:
                    continue
                if difflib.SequenceMatcher(None, _clean(v.get("Actual_Answer")), _clean(a["answer"])).ratio() >= SAME_ANSWER:
                    pairs.append((_bool(v[col]), s["scores"][m], cid))
            if not pairs:
                print(f"  {col} vs {m:<20} {name:<9} nothing comparable")
                continue
            ok, n, _ = agreement([(g, sc) for g, sc, _ in pairs], t)
            wrong = [f"{cid}={sc:.2f}" for g, sc, cid in pairs if (sc >= t) != g]
            print(f"  {col} vs {m:<20} {name:<9} {ok}/{n} = {ok / n:.0%}" + (f"   disagrees on {', '.join(wrong)}" if wrong else ""))


if __name__ == "__main__":
    main()
