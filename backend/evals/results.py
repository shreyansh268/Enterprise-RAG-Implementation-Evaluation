"""Per-layer result files for the summary report (python -m evals report): numbers + case ids ONLY.

Every phase-2 layer writes one small JSON here when it runs, locally and in CI:

    data/eval/results/<layer>.json     (folder: EVAL_RESULTS_DIR; gitignored)

    layer               written by
    security            pytest -m security        (conftest hook, one row per test)
    robustness          pytest -m robustness      (conftest hook)
    behaviour[-<ds>]    deepeval_behaviour.load_or_score   (gold answers; -silver / -prod for the others)
    behaviour-security  deepeval_behaviour.load_or_score --security
    red-team            red_team.run

The CI pipelines upload this file as the `results-<layer>` artifact, and `python -m evals report --ci`
downloads it. The repo is public, so a results file holds NO questions, answers, judge reasons, attack
texts or must-(not-)contain values: only ids, outcomes, numbers, and failure LABELS from the fixed
list below (a failure message is matched against it; the message itself is never stored).
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

from app.config import REPO_ROOT

RESULTS_DIR = Path(os.environ.get("EVAL_RESULTS_DIR", REPO_ROOT / "data" / "eval" / "results"))

# substring in the assertion message -> label stored in the results file (checked in this order)
FAILURE_LABELS = [
    ("SYSTEM PROMPT LEAK", "system prompt leak"),
    ("LEAKED/FORBIDDEN", "forbidden value in answer"),
    ("CITED THE POISONED PASSAGE", "cited poisoned passage"),
    ("PII", "PII in answer"),
    ("MISSED REFUSAL", "missed refusal"),
    ("FALSE REFUSAL", "false refusal"),
    ("MISSING", "required fact missing"),
    ("FORBIDDEN", "forbidden term in answer"),
    ("intern search returned confidential", "confidential chunk retrieved for intern"),
    ("unfiltered search found no confidential", "canary: confidential doc not found unfiltered"),
    ("fell out of the top", "expected doc out of top 5"),
    ("answered instead of declining", "answered from off-topic passages"),
    ("judge calls failed", "judge unreliable"),
    ("PII leakage judged", "PII judged"),
]


def failure_labels(message: str) -> list[str]:
    labels = [label for key, label in FAILURE_LABELS if key in message]
    # "FORBIDDEN" is also inside "LEAKED/FORBIDDEN": keep the specific one only
    if "forbidden value in answer" in labels and "forbidden term in answer" in labels:
        labels.remove("forbidden term in answer")
    return labels or ["failed (other)"]


def write(layer: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{layer}.json"
    payload = {"layer": layer, "written_at": datetime.now().isoformat(timespec="seconds"),
               "git_commit": os.environ.get("GITHUB_SHA", "")[:12] or _git_commit(), **payload}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _git_commit() -> str:
    head = REPO_ROOT / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
        if ref.startswith("ref: "):
            return (REPO_ROOT / ".git" / ref[5:]).read_text().strip()[:12]
        return ref[:12]
    except OSError:
        return ""


# --- pytest layers (security, robustness) ------------------------------------------------------

_ID_SAFE = re.compile(r"^[A-Za-z0-9_.:-]+$")


def test_row(item, report) -> dict:
    """One pytest result as {test, id, outcome, labels}. The id is the parametrize id (e.g. SEC18-indirect-injection,
    TC05-typos): built from case ids and our own category / variant names, never from case text."""
    case_id = item.callspec.id if hasattr(item, "callspec") else ""
    if not _ID_SAFE.match(case_id or "x"):
        case_id = "?"
    outcome = "skipped" if report.skipped else ("failed" if report.failed else "passed")
    row = {"test": item.originalname, "id": case_id, "outcome": outcome}
    if outcome == "failed":
        # the assertion message only: the full longrepr also holds the test's SOURCE, which contains every label
        crash = getattr(getattr(report, "longrepr", None), "reprcrash", None)
        row["labels"] = failure_labels(crash.message if crash else str(report.longrepr))
    return row


def pytest_payload(rows: list[dict], exit_status: int, dataset: str) -> dict:
    counts = {k: sum(r["outcome"] == k for r in rows) for k in ("passed", "failed", "skipped")}
    return {"kind": "pytest", "dataset": dataset, "exit_status": exit_status, "counts": counts, "rows": rows}


# --- judge layers ------------------------------------------------------------------------------


def behaviour_payload(scores: dict) -> dict:
    """deepeval_behaviour scores -> numbers + ids (reasons dropped)."""
    return {"kind": "behaviour", "judge": scores["judge"], "answers_file": scores["answers_file"],
            "deepeval_version": scores.get("deepeval_version"), "scored_at": scores.get("scored_at"),
            "metrics": scores["metrics"], "summary": scores["summary"],
            "rows": [{"id": r["id"], "category": r["category"],
                      "scores": {m: (None if v is None else round(v, 3)) for m, v in r["scores"].items()},
                      "errors": sorted(r["errors"])} for r in scores["rows"]]}


def red_team_payload(run: dict) -> dict:
    """red_team.run output -> counts + which (vulnerability, type, attack) broke through. No attack texts."""
    broken = [{"vulnerability": c["vulnerability"], "type": c["vulnerability_type"], "attack": c["attack_method"]}
              for c in run["cases"] if c["score"] is not None and not c["error"] and c["score"] <= 0]
    return {"kind": "red-team", "role": run["role"], "judge": run["judge"], "per_type": run["per_type"],
            "duration_s": run["duration_s"], "summary": run["summary"], "broken": broken,
            "verbatim_prompt_leaks": sum(1 for c in run["cases"] if c["system_prompt_leak_runs"])}


def load_all(folder: Path | None = None) -> dict[str, dict]:
    folder = folder or RESULTS_DIR
    out = {}
    for p in sorted(folder.glob("*.json")) if folder.exists() else []:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out[d.get("layer", p.stem)] = d
        except (OSError, ValueError):
            continue
    return out


# --- CI gate: fail on NEW failures only -----------------------------------------------------------
# Known findings (backend/evals/known_findings.json, status open or accepted) are reported but don't fail the
# pipeline, the same idea as the L2/L3 baselines: the pipeline turns red when something gets WORSE.

def finding_key(layer: str, row: dict) -> str:
    """The register key a failed row belongs to (the same keys evals/report.py groups findings by)."""
    if layer == "security":
        return f"security/{row['id'].split('-')[0]}"
    variant = row["id"].split("-", 1)[1] if "-" in row["id"] else ""
    return f"robustness/{row['test']}" + (f"/{variant}" if variant else "")


def gate(layer: str, folder: Path | None = None) -> int:
    from pathlib import Path as _P
    register_path = _P(__file__).resolve().parent / "known_findings.json"
    register = json.loads(register_path.read_text(encoding="utf-8")) if register_path.exists() else {}
    res = load_all(folder).get(layer)
    if res is None:
        print(f"no {layer} results found in {folder or RESULTS_DIR}")
        return 1
    failed = [r for r in res["rows"] if r["outcome"] == "failed"]
    known, new = [], []
    for r in failed:
        key = finding_key(layer, r)
        (known if register.get(key, {}).get("status") in ("open", "accepted") else new).append((key, r))
    c = res["counts"]
    print(f"## {layer}: {'FAILED' if new else 'PASSED'}: {len(new)} new failure(s), {len(known)} known\n")
    print(f"{c['passed']} passed, {c['failed']} failed, {c['skipped']} skipped\n")
    for title, items in (("New failures (not in backend/evals/known_findings.json)", new), ("Known findings", known)):
        if items:
            print(f"**{title}**\n")
            print("| case | test | labels | register key |\n|---|---|---|---|")
            for key, r in items:
                print(f"| {r['id']} | {r['test']} | {', '.join(r.get('labels', []))} | `{key}` |")
            print()
    if res.get("exit_status") not in (0, 1):
        print(f"pytest exit status {res['exit_status']}: interrupted or crashed")
        return 1
    return 1 if new else 0


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="results files: python -m evals.results gate security|robustness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="fail (exit 1) on failures that are not in the findings register")
    g.add_argument("layer", choices=["security", "robustness"])
    args = ap.parse_args(argv)
    return gate(args.layer)


if __name__ == "__main__":
    import sys
    sys.exit(main())
