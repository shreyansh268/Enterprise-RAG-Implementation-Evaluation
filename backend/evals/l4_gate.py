"""CI regression gate for L4 (RAGAS judge): compare a fresh scores file with a committed baseline.

Works on the judge's scores file (data/eval/l4[/<dataset>]/scores_*.json), which has per-case scores
but no answer text. A baseline keeps only what the gate needs: the judge config, the mean / n /
errors per metric and the score per case id. No questions, answers or judge error messages: the
repo is public.

    evals/baselines/l4_gold.json     gold set, judge Qwen2.5-72B (the judge the L4 thresholds were set on)
    evals/baselines/l4_silver.json   silver set, judge gpt-oss-120b:cerebras (Qwen fails ~15% of silver calls)

Commands (from backend/):
    python -m evals.l4_gate snapshot SCORES.json [OUT]        scores file -> baseline (default OUT from dataset)
    python -m evals.l4_gate judge-env BASELINE.json           print EVAL_JUDGE_* lines (CI appends them to
                                                              $GITHUB_ENV, so CI uses the baseline's judge)
    python -m evals.l4_gate compare SCORES.json BASELINE.json [--summary-md FILE] [--label NAME]
                                                              exit 1 on a regression

What counts as a regression:
    - a different judge config than the baseline's: scores of different judges are not comparable
    - more than MAX_JUDGE_ERROR_RATE of judge calls failed: the judge is unreliable, scores mean little
    - a metric mean dropping by more than its TOLERANCES entry
Not failing, but reported: factual_correctness (not calibrated: references hold extras), changes in n
(e.g. more refusals = fewer answers to score), and single cases whose score dropped by >= 0.5.

Tolerances come from three gold answer sets judged by Qwen (2026-12-19): the means moved by up to
faithfulness 0.03, answer_relevancy 0.015, factual_correctness 0.025, context_recall 0.0,
context_precision 0.056. Each one also absorbs answer changes, so a drop beyond it is worth a look.
Tighten them once judge variance on identical answers is measured (docs/testing/automation-l4-ragas.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

BASELINES_DIR = Path(__file__).resolve().parent / "baselines"

METRICS = ["faithfulness", "answer_relevancy", "factual_correctness", "context_recall", "context_precision"]
TOLERANCES = {
    "faithfulness": 0.05,
    "answer_relevancy": 0.05,
    "factual_correctness": None,   # report only
    "context_recall": 0.05,
    "context_precision": 0.08,
}
MAX_JUDGE_ERROR_RATE = 0.10       # same limit as test_ragas.test_judge_reliability
CASE_DROP = 0.5                   # list single cases that dropped at least this much
JUDGE_KEYS = ["model", "provider", "temperature", "max_tokens", "mode"]   # what changes the scores
JUDGE_ENV = {"model": "EVAL_JUDGE", "provider": "EVAL_JUDGE_PROVIDER", "temperature": "EVAL_JUDGE_TEMPERATURE",
             "max_tokens": "EVAL_JUDGE_MAX_TOKENS", "mode": "EVAL_JUDGE_MODE",
             "timeout_s": "EVAL_JUDGE_TIMEOUT", "concurrency": "EVAL_JUDGE_CONCURRENCY"}
EPS = 1e-9


def _load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def snapshot(scores: dict) -> dict:
    rows = scores["rows"]
    return {
        "source_scores": scores.get("answers_file"),
        "scored_at": scores.get("scored_at"),
        "snapshotted": datetime.now().isoformat(timespec="seconds"),
        "judge_config": scores["judge_config"],
        "ragas_version": scores.get("ragas_version"),
        "summary": scores["summary"],
        "scores": {r["id"]: {m: r["scores"].get(m) for m in METRICS} for r in sorted(rows, key=lambda r: r["id"])},
        "errors": {r["id"]: sorted(r["errors"]) for r in rows if r["errors"]},
    }


def error_rate(snap: dict) -> tuple[int, int]:
    errors = sum(len(v) for v in snap["errors"].values())
    attempted = sum(1 for case in snap["scores"].values() for v in case.values() if v is not None) + errors
    return errors, attempted


def compare(current: dict, baseline: dict) -> tuple[list[str], list[str], list[str]]:
    """Both arguments are snapshots. -> (report lines, regressions, notes)."""
    lines, regressions, notes = [], [], []

    jc, jb = current["judge_config"], baseline["judge_config"]
    diff = [k for k in JUDGE_KEYS if jc.get(k) != jb.get(k)]
    if diff:
        regressions.append("judge differs from the baseline's, scores are not comparable: "
                           + ", ".join(f"{k} {jb.get(k)} -> {jc.get(k)}" for k in diff))
    if current.get("ragas_version") != baseline.get("ragas_version"):
        notes.append(f"ragas {baseline.get('ragas_version')} -> {current.get('ragas_version')}")

    errors, attempted = error_rate(current)
    rate = errors / attempted if attempted else 0.0
    if rate > MAX_JUDGE_ERROR_RATE:
        regressions.append(f"judge unreliable: {errors}/{attempted} calls failed ({rate:.0%} > {MAX_JUDGE_ERROR_RATE:.0%})")

    lines += ["| metric | baseline | current | delta | n (base -> now) | errors | allowed drop | |",
              "|---|---:|---:|---:|---|---:|---:|---|"]
    for m in METRICS:
        b, c = baseline["summary"].get(m, {}), current["summary"].get(m, {})
        tol = TOLERANCES[m]
        allowed = "report only" if tol is None else f"{tol:.2f}"
        if b.get("mean") is None or c.get("mean") is None:
            lines.append(f"| {m} | {b.get('mean')} | {c.get('mean')} | - | {b.get('n')} -> {c.get('n')} | "
                         f"{c.get('errors')} | {allowed} | |")
            if b.get("mean") is not None:
                regressions.append(f"{m}: no scored cases this run")
            continue
        delta = c["mean"] - b["mean"]
        bad = tol is not None and delta < -(tol + EPS)
        if bad:
            regressions.append(f"{m}: {b['mean']:.3f} -> {c['mean']:.3f} ({delta:+.3f}, allowed -{tol:.2f})")
        mark = "REGRESSION" if bad else ("down, within tolerance" if delta < -EPS else ("up" if delta > EPS else ""))
        lines.append(f"| {m} | {b['mean']:.3f} | {c['mean']:.3f} | {delta:+.3f} | {b['n']} -> {c['n']} | "
                     f"{c.get('errors', 0)} | {allowed} | {mark} |")
        if c["n"] != b["n"]:
            notes.append(f"{m}: scored on {b['n']} -> {c['n']} cases (refusals / errors changed)")

    drops = []
    for cid, now in current["scores"].items():
        before = baseline["scores"].get(cid, {})
        for m in METRICS:
            if now.get(m) is not None and before.get(m) is not None and before[m] - now[m] >= CASE_DROP:
                drops.append((before[m] - now[m], cid, m, before[m], now[m]))
    lines.append("")
    if drops:
        lines += [f"Cases that dropped by {CASE_DROP} or more (not failing on their own; single judge scores are noisy):",
                  "", "| case | metric | baseline | current |", "|---|---|---:|---:|"]
        lines += [f"| {cid} | {m} | {b:.2f} | {n:.2f} |" for _, cid, m, b, n in sorted(drops, reverse=True)[:20]]
        if len(drops) > 20:
            lines.append(f"| ... | {len(drops) - 20} more | | |")
    else:
        lines.append(f"No single case dropped by {CASE_DROP} or more.")
    new = sorted(set(current["scores"]) - set(baseline["scores"]))
    if new:
        notes.append(f"{len(new)} cases not in the baseline: {', '.join(new[:20])}" + (" ..." if len(new) > 20 else ""))
    return lines, regressions, notes


def cmd_snapshot(args) -> int:
    scores = _load(args.scores)
    if "judge_config" not in scores:
        sys.exit(f"{args.scores} has no judge_config (scored by an older version): rescore it")
    snap = snapshot(scores)
    folder = Path(args.scores).parent.name
    name = "prod" if folder == "production_test_cases" else "silver" if "silver" in folder else "gold"
    out = Path(args.out) if args.out else BASELINES_DIR / f"l4_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
    errors, attempted = error_rate(snap)
    print(f"{Path(args.scores).name} -> {out}   judge {snap['judge_config'].get('route')}   "
          f"judge errors {errors}/{attempted}")
    for m in METRICS:
        s = snap["summary"][m]
        print(f"  {m:<22}mean {s['mean']}  n {s['n']}  errors {s['errors']}")
    return 0


def cmd_judge_env(args) -> int:
    cfg = _load(args.baseline)["judge_config"]
    for key, env in JUDGE_ENV.items():
        if cfg.get(key) is not None:
            print(f"{env}={cfg[key]}")
    return 0


def cmd_compare(args) -> int:
    scores = _load(args.scores)
    current, baseline = snapshot(scores), _load(args.baseline)
    lines, regressions, notes = compare(current, baseline)
    errors, attempted = error_rate(current)
    verdict = f"FAILED: {len(regressions)} regression(s)" if regressions else "PASSED: no regression"
    body = [f"## L4 gate: {args.label or Path(args.baseline).stem}: {verdict}", "",
            f"judge `{current['judge_config'].get('route')}`, {errors}/{attempted} judge calls failed, "
            f"took {scores.get('duration_s', 0) / 60:.1f} min. Baseline scored {baseline.get('scored_at')}.", "",
            *lines, ""]
    if regressions:
        body += ["### Regressions", *[f"- {r}" for r in regressions], ""]
    if notes:
        body += ["### Notes", *[f"- {n}" for n in notes], ""]
    body.append("Deliberate change? Commit the `candidate-l4-baseline-*` artifact of this run as the new baseline.")
    text = "\n".join(body)
    print(text)
    if args.summary_md:
        with open(args.summary_md, "a", encoding="utf-8") as f:
            f.write(text + "\n\n")
    return 1 if regressions else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.l4_gate", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot", help="write a baseline from a scores file")
    s.add_argument("scores")
    s.add_argument("out", nargs="?")
    j = sub.add_parser("judge-env", help="print the baseline's judge config as EVAL_JUDGE_* lines")
    j.add_argument("baseline")
    c = sub.add_parser("compare", help="compare a scores file with a baseline; exit 1 on regression")
    c.add_argument("scores")
    c.add_argument("baseline")
    c.add_argument("--summary-md")
    c.add_argument("--label")
    args = p.parse_args(argv)
    return {"snapshot": cmd_snapshot, "judge-env": cmd_judge_env, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
