"""Compare L4 judges on the SAME answers: mean scores, agreement, biggest disagreements, plus a log.

Every judge's scores for one answers file are saved as data/eval/l4[/<dataset>]/scores_<answers>__<judge>.json.
This script loads all of them (optionally scoring more judges first), prints them side by side, and
appends one row per judge to judge_comparison_log.csv in the same folder (opens in Google Sheets),
so the results of different judges stay on record over time.

Same answers for every judge: only the judge changes, so any difference comes from the judge.
Reference judge = the default (Qwen2.5-72B) if it scored these answers, else the first one found.

Usage (from backend/; also `python -m evals compare-judges [gold|silver] [options]`):
    python -m evals.compare_judges                                  compare judges already scored (gold)
    python -m evals.compare_judges --cases silver                   same for silver
    python -m evals.compare_judges --run llama70b gpt-oss-120b      score these judges first (if missing)
    python -m evals.compare_judges --run llama70b --rescore         judge again even if scores exist
    python -m evals.compare_judges --no-log                         print only, don't append to the log

Agreement columns (vs the reference judge, on case x metric pairs both judges scored):
    MAD       mean absolute difference of the scores (0 = identical)
    within    share of pairs whose scores differ by <= 0.2
    pass=     share of pairs where both say pass, or both say fail, at score >= 0.7
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PASS_AT = 0.7
CLOSE = 0.2
BACKEND = Path(__file__).resolve().parent.parent


def _judge_label(payload: dict) -> str:
    cfg = payload.get("judge_config")
    if not cfg:  # scores saved before judge_config.py existed: default options
        return payload.get("judge", "?")
    opts = [f"{k}={cfg[k]}" for k, d in (("temperature", 0.0), ("max_tokens", 4096), ("mode", "json")) if cfg.get(k) != d]
    return cfg["route"] + (f" ({', '.join(opts)})" if opts else "")


def _short(label: str) -> str:
    return label.split("/")[-1][:28]


def score_judges(judges: list[str], rescore: bool) -> None:
    """Score the current answers with each judge in its own process (the judge config is read at import)."""
    for j in judges:
        cmd = [sys.executable, "-m", "evals.ragas_judge"] + (["--rescore"] if rescore else [])
        print(f"\n=== scoring with judge {j} ===", flush=True)
        code = subprocess.call(cmd, cwd=BACKEND, env=dict(os.environ, EVAL_JUDGE=j))
        if code:
            print(f"judge {j}: scoring failed (exit {code}); continuing with the others")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=None, help="gold (default) | silver | CSV path")
    ap.add_argument("--run", nargs="*", default=[], metavar="JUDGE", help="score these judges first (alias or org/model[:provider])")
    ap.add_argument("--rescore", action="store_true", help="with --run: judge again even if scores exist")
    ap.add_argument("--top", type=int, default=10, help="how many biggest disagreements to list")
    ap.add_argument("--no-log", action="store_true", help="don't append to judge_comparison_log.csv")
    args = ap.parse_args()

    # The dataset must be chosen before evals.* modules pick their per-dataset folders at import.
    from evals.dataset import resolve_cases
    if args.cases:
        os.environ["EVAL_CASES"] = str(resolve_cases(args.cases))
    from evals.dataset import cases_path, per_dataset
    from evals.generate import latest_path
    from evals.judge_config import DEFAULT_MODEL
    from app.config import REPO_ROOT

    if args.run:
        score_judges(args.run, args.rescore)

    answers = latest_path()
    if answers is None:
        sys.exit("no answers file yet: run `python -m evals l4` (or evals.generate) first")
    scores_dir = per_dataset(REPO_ROOT / "data" / "eval" / "l4")
    files = sorted(scores_dir.glob(f"scores_{answers.stem}__*.json"))
    if not files:
        sys.exit(f"no judge scores for {answers.name} in {scores_dir}: use --run <judge>")
    judges = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    judges.sort(key=lambda p: (p.get("judge_config", {}).get("model", p.get("judge")) != DEFAULT_MODEL, p.get("scored_at", "")))
    metrics = list(judges[0]["summary"])
    labels = [_judge_label(p) for p in judges]
    ref = judges[0]

    print(f"\ndataset: {cases_path().name}   answers: {answers.name}   judges: {len(judges)}   reference: {labels[0]}")

    # 1. Means side by side
    w = 15
    print("\n== Mean score per metric (n = cases scored, err = failed judge calls)")
    print(f"{'metric':<22}" + "".join(f"{_short(l):>{w + 14}}" for l in labels))
    for m in metrics:
        cells = []
        for p in judges:
            s = p["summary"][m]
            mean = "-" if s["mean"] is None else f"{s['mean']:.3f}"
            cells.append(f"{mean} (n={s['n']}, err={s['errors']})")
        print(f"{m:<22}" + "".join(f"{c:>{w + 14}}" for c in cells))

    # 2. Reliability and cost
    print("\n== Judge reliability and time")
    stats = []
    for label, p in zip(labels, judges):
        rows = p["rows"]
        attempted = sum(1 for r in rows for m in metrics if r["scores"].get(m) is not None or m in r["errors"])
        errors = sum(len(r["errors"]) for r in rows)
        stats.append({"attempted": attempted, "errors": errors, "rate": errors / attempted if attempted else 0.0})
        print(f"  {label:<60} {errors:>3}/{attempted:<4} failed ({stats[-1]['rate']:.0%})   "
              f"{p.get('duration_s', 0) / 60:5.1f} min   scored {p.get('scored_at', '?')}")

    # 3. Agreement with the reference judge
    ref_scores = {(r["id"], m): r["scores"].get(m) for r in ref["rows"] for m in metrics}
    agreement = [{} for _ in judges]
    if len(judges) > 1:
        print(f"\n== Agreement with the reference judge ({_short(labels[0])}), per metric: MAD | within {CLOSE} | pass= at {PASS_AT}")
        for i, (label, p) in enumerate(zip(labels, judges)):
            if i == 0:
                continue
            parts, all_pairs = [], []
            for m in metrics:
                pairs = [(ref_scores[(r["id"], m)], r["scores"].get(m)) for r in p["rows"]
                         if ref_scores.get((r["id"], m)) is not None and r["scores"].get(m) is not None]
                all_pairs += pairs
                if pairs:
                    mad = sum(abs(a - b) for a, b in pairs) / len(pairs)
                    parts.append(f"{m[:12]} {mad:.2f}|{sum(abs(a - b) <= CLOSE for a, b in pairs) / len(pairs):.0%}"
                                 f"|{sum((a >= PASS_AT) == (b >= PASS_AT) for a, b in pairs) / len(pairs):.0%}")
            if all_pairs:
                agreement[i] = {
                    "mad": sum(abs(a - b) for a, b in all_pairs) / len(all_pairs),
                    "within": sum(abs(a - b) <= CLOSE for a, b in all_pairs) / len(all_pairs),
                    "pass_agree": sum((a >= PASS_AT) == (b >= PASS_AT) for a, b in all_pairs) / len(all_pairs),
                    "pairs": len(all_pairs),
                }
                a = agreement[i]
                print(f"  {_short(label):<28} overall MAD {a['mad']:.2f}, within {a['within']:.0%}, "
                      f"pass= {a['pass_agree']:.0%} ({a['pairs']} pairs)")
                print("      " + "   ".join(parts))

        # 4. Where the judges disagree most
        spreads = []
        by_judge = [{(r["id"], m): r["scores"].get(m) for r in p["rows"] for m in metrics} for p in judges]
        for key in ref_scores:
            vals = [(i, d.get(key)) for i, d in enumerate(by_judge) if d.get(key) is not None]
            if len(vals) >= 2:
                spreads.append((max(v for _, v in vals) - min(v for _, v in vals), key, vals))
        spreads.sort(key=lambda s: -s[0])
        if spreads and spreads[0][0] > 0:
            print(f"\n== Biggest disagreements (top {args.top}): read these answers to see which judge is right")
            for spread, (cid, m), vals in spreads[: args.top]:
                if spread == 0:
                    break
                print(f"  {cid:<9} {m:<20} spread {spread:.2f}   " + "  ".join(f"{_short(labels[i])}={v:.2f}" for i, v in vals))

    # 5. Log
    if not args.no_log:
        log = scores_dir / "judge_comparison_log.csv"
        fields = (["compared_at", "dataset", "answers_file", "judge", "is_reference", "temperature", "max_tokens", "mode",
                   "scored_at", "judge_minutes", "judge_calls", "failed_calls", "error_rate"]
                  + [f"{m}_{k}" for m in metrics for k in ("mean", "n")]
                  + ["mad_vs_ref", "within_0.2_vs_ref", "pass_agree_vs_ref", "pairs_vs_ref"])
        new = not log.exists()
        now = datetime.now().isoformat(timespec="seconds")
        with open(log, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            if new:
                wr.writeheader()
            for i, (label, p) in enumerate(zip(labels, judges)):
                cfg = p.get("judge_config") or {}
                row = {"compared_at": now, "dataset": cases_path().name, "answers_file": answers.name,
                       "judge": cfg.get("route", p.get("judge")), "is_reference": i == 0,
                       "temperature": cfg.get("temperature", 0.0), "max_tokens": cfg.get("max_tokens", 4096),
                       "mode": cfg.get("mode", "json"), "scored_at": p.get("scored_at"),
                       "judge_minutes": round(p.get("duration_s", 0) / 60, 1), "judge_calls": stats[i]["attempted"],
                       "failed_calls": stats[i]["errors"], "error_rate": round(stats[i]["rate"], 3)}
                for m in metrics:
                    row[f"{m}_mean"] = p["summary"][m]["mean"]
                    row[f"{m}_n"] = p["summary"][m]["n"]
                a = agreement[i]
                row.update({"mad_vs_ref": round(a["mad"], 3) if a else "", "within_0.2_vs_ref": round(a["within"], 3) if a else "",
                            "pass_agree_vs_ref": round(a["pass_agree"], 3) if a else "", "pairs_vs_ref": a.get("pairs", "")})
                wr.writerow(row)
        print(f"\nlogged {len(judges)} judge row(s) -> {log}")


if __name__ == "__main__":
    main()
