"""Save every eval run with its config, and compare it against a baseline.

Why: a metric on its own ("MRR 0.85") says little. A metric compared with the last known-good
run ("MRR 0.85 -> 0.79 after switching chunk size, TC05 and TC11 dropped") is what you act on.

Files (gitignored, they contain company facts):
    data/eval/runs/run_YYYYMMDD_HHMMSS.json   one per `pytest evals` session
    data/eval/runs/baseline.json              the reference run to compare against

Baseline selection: baseline.json if it exists, else the previous run.
Promote the current run to baseline:  $env:EVAL_SET_BASELINE = "1"; python -m pytest evals
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

from app.config import REPO_ROOT
from evals.dataset import per_dataset

RUNS_DIR = per_dataset(Path(os.environ.get("EVAL_RUNS_DIR", REPO_ROOT / "data" / "eval" / "runs")))
BASELINE = RUNS_DIR / "baseline.json"

# Config fields that change results. A diff here explains a diff in the metrics.
CONFIG_FIELDS = ["embedding_model", "pinecone_index", "pinecone_namespace", "chunk_size", "chunk_overlap",
                 "top_k", "min_score", "llm_model", "llm_reasoning_effort"]


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def config_snapshot(settings, eval_k: int) -> dict:
    cfg = {f: getattr(settings, f, None) for f in CONFIG_FIELDS}
    cfg.update({"eval_k": eval_k, "eval_llm_temperature": 0.0, "git_commit": _git_commit()})
    return cfg


def per_case_checks(rows: dict) -> dict[str, dict[str, bool]]:
    """{check name: {case id: passed}}. Used to find cases that flipped PASS <-> FAIL."""
    checks: dict[str, dict[str, bool]] = {}
    for r in rows.get("l2", []):
        checks.setdefault("hit@k", {})[r["id"]] = r["hit"]
    for r in rows.get("recall", []):
        checks.setdefault("recall@k", {})[r["id"]] = r["recall"] == 1.0
    for r in rows.get("threshold", []):
        checks.setdefault(f"threshold_{r['kind']}", {})[r["id"]] = r["ok"]
    for r in rows.get("l3", []):
        checks.setdefault("refusal", {})[r["id"]] = r["ok"]
    for r in rows.get("facts", []):
        checks.setdefault("facts", {})[r["id"]] = r["ok"]
    for r in rows.get("citations", []):
        checks.setdefault("citations", {})[r["id"]] = r["ok"]
    return checks


def summarize(rows: dict, aggregates: dict) -> dict:
    """One number per metric (only for metrics that ran in this session)."""
    out = dict(aggregates)
    for name, results in per_case_checks(rows).items():
        out[f"{name} pass rate"] = round(sum(results.values()) / len(results), 4)
    recall = rows.get("recall", [])
    if recall:
        out["mean recall@k"] = round(sum(r["recall"] for r in recall) / len(recall), 4)
    return out


def save_run(config: dict, summary: dict, rows: dict) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RUNS_DIR / f"run_{stamp}.json"
    payload = {"run_id": path.stem, "created": datetime.now().isoformat(timespec="seconds"),
               "config": config, "summary": summary, "rows": rows}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if os.environ.get("EVAL_SET_BASELINE") == "1":
        BASELINE.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    return path


def load_reference(current: Path) -> dict | None:
    """baseline.json if present (and not just written from this run), else the previous run."""
    if BASELINE.exists() and os.environ.get("EVAL_SET_BASELINE") != "1":
        return json.loads(BASELINE.read_text(encoding="utf-8"))
    previous = sorted(p for p in RUNS_DIR.glob("run_*.json") if p != current)
    return json.loads(previous[-1].read_text(encoding="utf-8")) if previous else None


def compare(current: dict, reference: dict) -> list[str]:
    """Human-readable diff: config changes, metric deltas, per-case flips."""
    lines = []
    cfg_now, cfg_ref = current["config"], reference["config"]
    changed = [k for k in cfg_now if k != "git_commit" and cfg_now.get(k) != cfg_ref.get(k)]
    lines.append("config: " + (", ".join(f"{k} {cfg_ref.get(k)} -> {cfg_now.get(k)}" for k in changed)
                               if changed else "unchanged")
                 + f"   (commit {cfg_ref.get('git_commit')} -> {cfg_now.get('git_commit')})")

    lines.append(f"{'metric':<28}{'reference':>10}{'current':>10}{'delta':>9}")
    for name, now in current["summary"].items():
        ref = reference["summary"].get(name)
        if ref is None:
            lines.append(f"{name:<28}{'-':>10}{now:>10.3f}{'new':>9}")
            continue
        delta = now - ref
        flag = "" if abs(delta) < 1e-9 else ("  ▲" if delta > 0 else "  ▼")
        lines.append(f"{name:<28}{ref:>10.3f}{now:>10.3f}{delta:>+9.3f}{flag}")

    now_checks, ref_checks = per_case_checks(current["rows"]), per_case_checks(reference["rows"])
    flips = []
    for check, results in now_checks.items():
        for cid, ok in sorted(results.items()):
            before = ref_checks.get(check, {}).get(cid)
            if before is not None and before != ok:
                flips.append(f"  {cid:<6}{check:<22}{'PASS' if before else 'FAIL'} -> {'PASS' if ok else 'FAIL'}"
                             + ("   (regression)" if not ok else "   (fixed)"))
    lines.append("per-case flips:" if flips else "per-case flips: none")
    lines.extend(flips)
    return lines
