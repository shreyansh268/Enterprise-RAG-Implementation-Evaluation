"""CI regression gate for L2 + L3: compare an eval run with a committed baseline.

The repo is public, so the run files in data/eval/runs/ (questions, answers, company facts) must
never be committed or printed in CI logs. A baseline here keeps only what the gate needs:
the config, one number per metric, and PASS/FAIL per case id. No questions, no answers.

    evals/baselines/gold.json     baseline for the gold set (data/eval/manual_test_cases.csv)
    evals/baselines/silver.json   baseline for the silver set (data/eval/silver_test_cases.csv)

Commands (from backend/):
    python -m evals.ci_gate snapshot gold            latest local gold run with L2+L3 -> evals/baselines/gold.json
    python -m evals.ci_gate snapshot silver          same for silver
    python -m evals.ci_gate snapshot RUN.json OUT    any run file -> any baseline file
    python -m evals.ci_gate compare RUN.json BASELINE.json [--summary-md FILE]
                                                     exit 1 on a regression (what CI runs)

What counts as a regression:
    L2 (retrieval: hit@k, recall, threshold, MRR)   deterministic: same index + question = same ranking.
        Any metric drop, or any case going PASS -> FAIL, fails the gate.
    L3 (refusal, facts, citations)                  LLM at temperature 0, which is still not fully
        repeatable. A pass rate may drop by up to L3_TOLERANCE (or one case, if that is more) before
        the gate fails; every case that went PASS -> FAIL is listed either way.
    A check in the baseline that did not run at all (e.g. the layer crashed) fails the gate.
Config changes (model, chunk size, MIN_SCORE...) and new cases are reported, not failed: after a
deliberate change, re-run locally and commit a new snapshot.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from app.config import REPO_ROOT
from evals.runs import CONFIG_FIELDS, per_case_checks

BASELINES_DIR = Path(__file__).resolve().parent / "baselines"
RUNS_ROOT = REPO_ROOT / "data" / "eval" / "runs"
RUN_FOLDERS = {"gold": RUNS_ROOT, "silver": RUNS_ROOT / "silver_test_cases",
               "prod": RUNS_ROOT / "production_test_cases"}

L3_CHECKS = ("refusal", "facts", "citations")
L3_TOLERANCE = 0.05   # or one case, whichever is more. gold (19-25 cases): 1 flip passes, 2 fail.
                      # silver (76-100): up to 3-5 flips pass.
EPS = 1e-9


def is_l3(name: str) -> bool:
    return name.split(" ")[0] in L3_CHECKS


def l3_tolerance(metric: str, baseline: dict) -> float:
    """Allowed drop for an L3 pass rate: L3_TOLERANCE, but never less than one case.
    (Gold facts has 19 cases: one non-deterministic answer is already -0.053.)"""
    n = len(baseline["checks"].get(metric.split(" ")[0], {}))
    return max(L3_TOLERANCE, 1 / n if n else 0.0)


def snapshot(run: dict) -> dict:
    """The committed part of a run: config, metric numbers, PASS/FAIL per case id."""
    rows = run["rows"]
    checks = per_case_checks(rows)
    return {
        "source_run": run.get("run_id"),
        "created": run.get("created"),
        "snapshotted": datetime.now().isoformat(timespec="seconds"),
        "config": {k: run["config"].get(k) for k in [*CONFIG_FIELDS, "eval_k", "git_commit"]},
        "summary": run["summary"],
        "checks": {name: dict(sorted(results.items())) for name, results in sorted(checks.items())},
    }


def has_l2_and_l3(run: dict) -> bool:
    rows = run.get("rows", {})
    return bool(rows.get("l2")) and bool(rows.get("l3"))


def latest_full_run(dataset: str) -> Path:
    folder = RUN_FOLDERS[dataset]
    for path in sorted(folder.glob("run_*.json"), reverse=True):
        if has_l2_and_l3(json.loads(path.read_text(encoding="utf-8"))):
            return path
    sys.exit(f"no {dataset} run with both L2 and L3 rows in {folder}.\n"
             f"Run first:  python -m pytest evals/test_retrieval.py evals/test_answers.py -m eval --cases {dataset}")


def compare(current: dict, baseline: dict) -> tuple[list[str], list[str], list[str]]:
    """-> (report lines, regressions, notes). Regressions fail the gate; notes don't."""
    lines, regressions, notes = [], [], []

    cfg_now, cfg_ref = current["config"], baseline["config"]
    changed = [k for k in cfg_ref if k != "git_commit" and cfg_now.get(k) != cfg_ref.get(k)]
    for k in changed:
        notes.append(f"config changed: {k} {cfg_ref.get(k)} -> {cfg_now.get(k)}")

    lines.append("| metric | layer | baseline | current | delta | |")
    lines.append("|---|---|---:|---:|---:|---|")
    for name, ref in baseline["summary"].items():
        if name.startswith("l4 "):
            continue
        now = current["summary"].get(name)
        layer = "L3" if is_l3(name) else "L2"
        if now is None:
            regressions.append(f"{name}: in the baseline but did not run")
            lines.append(f"| {name} | {layer} | {ref:.3f} | - | - | MISSING |")
            continue
        delta = now - ref
        tol = l3_tolerance(name, baseline) if layer == "L3" else 0.0
        bad = delta < -(tol + EPS)
        if bad:
            regressions.append(f"{name}: {ref:.3f} -> {now:.3f} ({delta:+.3f}, allowed -{tol:.2f})")
        mark = "REGRESSION" if bad else ("down, within tolerance" if delta < -EPS else ("up" if delta > EPS else ""))
        lines.append(f"| {name} | {layer} | {ref:.3f} | {now:.3f} | {delta:+.3f} | {mark} |")

    now_checks = per_case_checks(current["rows"])
    flips, new_cases = [], []
    for check, ref_results in baseline["checks"].items():
        now_results = now_checks.get(check)
        if now_results is None:
            regressions.append(f"check '{check}' did not run")
            continue
        for cid, before in ref_results.items():
            ok = now_results.get(cid)
            if ok is None:
                notes.append(f"{cid} {check}: in the baseline, not in this run (case removed?)")
            elif before != ok:
                flips.append((cid, check, ok))
                if not ok and not is_l3(check):
                    regressions.append(f"{cid} {check}: PASS -> FAIL")
        new_cases += [f"{cid} {check}" for cid in now_results if cid not in ref_results]
    if new_cases:
        notes.append(f"{len(new_cases)} new case checks not in the baseline: {', '.join(sorted(new_cases)[:20])}"
                     + (" ..." if len(new_cases) > 20 else ""))

    lines.append("")
    if flips:
        lines.append("| case | check | change |")
        lines.append("|---|---|---|")
        for cid, check, ok in sorted(flips):
            change = "FAIL -> PASS (fixed)" if ok else ("PASS -> FAIL" + ("" if is_l3(check) else " **regression**"))
            lines.append(f"| {cid} | {check} | {change} |")
    else:
        lines.append("Per-case flips: none")
    return lines, regressions, notes


def _load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cmd_snapshot(args) -> int:
    if args.source in RUN_FOLDERS:
        src = latest_full_run(args.source)
        out = Path(args.out) if args.out else BASELINES_DIR / f"{args.source}.json"
    else:
        src = Path(args.source)
        if not args.out:
            sys.exit("snapshot RUN.json needs an output path")
        out = Path(args.out)
    run = _load(src)
    if not has_l2_and_l3(run):
        sys.exit(f"{src} has no L2 and/or L3 rows: run both layers in one session")
    out.parent.mkdir(parents=True, exist_ok=True)
    snap = snapshot(run)
    out.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
    print(f"{src.name} -> {out}")
    for name, value in snap["summary"].items():
        print(f"  {name:<30}{value:.3f}")
    return 0


def cmd_compare(args) -> int:
    run, baseline = _load(args.run), _load(args.baseline)
    lines, regressions, notes = compare(run, baseline)

    title = f"Eval gate: {args.label or Path(args.baseline).stem}"
    verdict = (f"FAILED: {len(regressions)} regression(s)" if regressions else "PASSED: no regression")
    header = [f"## {title}: {verdict}", "",
              f"baseline `{baseline.get('source_run')}` (commit {baseline['config'].get('git_commit')})"
              f" vs this run (commit {run['config'].get('git_commit')})", ""]
    body = [*header, *lines, ""]
    if regressions:
        body += ["### Regressions", *[f"- {r}" for r in regressions], ""]
    if notes:
        body += ["### Notes", *[f"- {n}" for n in notes], ""]
    body += [f"L2 must not drop at all; L3 pass rates may drop by up to {L3_TOLERANCE:.2f} or one case. "
             "Deliberate change? Re-run locally and commit a new snapshot: "
             "`python -m evals.ci_gate snapshot <gold|silver>`."]
    text = "\n".join(body)
    print(text)
    if args.summary_md:
        with open(args.summary_md, "a", encoding="utf-8") as f:
            f.write(text + "\n\n")
    return 1 if regressions else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.ci_gate", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot", help="write a baseline from a run")
    s.add_argument("source", help="gold | silver (latest local run with L2+L3) | path to run_*.json")
    s.add_argument("out", nargs="?", help="output path (default evals/baselines/<dataset>.json)")
    c = sub.add_parser("compare", help="compare a run with a baseline; exit 1 on regression")
    c.add_argument("run")
    c.add_argument("baseline")
    c.add_argument("--summary-md", help="append the markdown report here (e.g. $GITHUB_STEP_SUMMARY)")
    c.add_argument("--label", help="title for the report")
    args = p.parse_args(argv)
    return cmd_snapshot(args) if args.cmd == "snapshot" else cmd_compare(args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
